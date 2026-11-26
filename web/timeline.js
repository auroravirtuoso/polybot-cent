// The timeline: one canvas of stacked chart rows that share a split time axis.
// Left segment = the time before the period (up to 24h), right segment = the period
// itself plus settlement. The bar between them is draggable.

import {
  $, el, clear, clamp, settings, setSetting, saveSettings, on, emit, cssVar, buildLut, withAlpha, niceMax, niceTicks,
  compact, num, usd, cents, price, clock, duration, mmss, bucketLabel, PRICE_SCALE,
} from './util.js';
import { getFrames, SegData, metricIndex } from './api.js';

// ---- geometry ----------------------------------------------------------------------
const GUT_L = 58;        // left gutter: axis of the left segment / price axis
const GUT_R = 72;        // right gutter: axis of the right segment / depth profile
const SPLIT_GAP = 14;    // room for the draggable bar
const TITLE_H = 17;
const ROW_GAP = 6;
const AXIS_H = 26;
const PAD_TOP = 4;
const MIN_SPAN = 2000;   // smallest time range one can zoom to, ms
const BUCKETS = [50, 100, 200, 250, 500, 1000, 2000, 5000, 10000, 15000, 30000, 60000, 120000, 300000, 600000, 900000, 1800000, 3600000];
const PRE_WINDOWS = { '6h': 6 * 3600e3, '1h': 3600e3, '15m': 15 * 60e3, '5m': 5 * 60e3 };

// Sequential ramps, light -> dark. Blue is the documented ramp; orange mirrors it
// step for step (same OKLCH lightness per step, orange hue).
const RAMP_BUY = ['#cde2fb', '#b7d3f6', '#9ec5f4', '#86b6ef', '#6da7ec', '#5598e7', '#3987e5', '#2a78d6', '#256abf', '#1c5cab', '#184f95', '#104281', '#0d366b'];
const RAMP_SELL = ['#fbd7c9', '#f6c3b0', '#f5ae95', '#f09979', '#ee815a', '#e46e41', '#d06137', '#c05328', '#aa4a24', '#973f1b', '#823617', '#702b0f', '#5c230d'];

const METRIC_NAME = { resting: 'resting', placed: 'placed', cancelled: 'cancelled', filled: 'filled' };
const TOKEN_NAME = { up: 'UP', down: 'DOWN' };

function mkSeg(name) {
  return { name, d0: 0, d1: 1, v0: 0, v1: 1, x0: 0, w: 0, data: null, pending: null, pendingKey: '', tailBusy: false, tails: 0, error: null, cache: new Map() };
}

export const tl = {
  market: null,
  offset: 0,                 // server clock minus local clock, ms
  segs: { pre: mkSeg('pre'), live: mkSeg('live') },
  ref: {},                   // the market's reference prices, see setRef
  rows: [],
  cursor: null,              // { seg, t, pinned, rowId, price }
  level: null,               // selected price (bp), charted for both tokens
  priceRange: [0, PRICE_SCALE],
  W: 0,
  H: 0,
};

let plot, overlay, pctx, octx, dpr = 1;
let C = {};                  // theme colours
let lutBuy, lutSell;
let drag = null;
let brush = null;
let hover = null;            // last pointer position {x, y}
let rafMain = 0, rafOver = 0;
let loadTimer = 0;
let playTimer = 0;

export const now = () => Date.now() + tl.offset;
const segList = () => [tl.segs.pre, tl.segs.live];

// ---- colours -----------------------------------------------------------------------

function loadColors() {
  const v = (n) => cssVar(n);
  C = { surface: v('--surface'), sunken: v('--sunken'), text: v('--text'), text2: v('--text-2'), muted: v('--muted'), grid: v('--grid'), axis: v('--axis'), buy: v('--buy'), sell: v('--sell') };
  const s = C.surface.replace('#', '');
  C.dark = s.length === 6 && parseInt(s.slice(0, 2), 16) + parseInt(s.slice(2, 4), 16) + parseInt(s.slice(4, 6), 16) < 384;
  // On a dark surface the ramp flips: "nothing" recedes into the dark, "a lot" is light.
  C.rampBuy = C.dark ? [...RAMP_BUY].reverse() : RAMP_BUY;
  C.rampSell = C.dark ? [...RAMP_SELL].reverse() : RAMP_SELL;
  lutBuy = buildLut(C.rampBuy);
  lutSell = buildLut(C.rampSell);
  for (const s2 of segList()) s2.cache.clear();
}

// ---- time and price scales ---------------------------------------------------------

const xOfT = (seg, t) => seg.x0 + ((t - seg.v0) / (seg.v1 - seg.v0)) * seg.w;
const tOfX = (seg, x) => seg.v0 + ((x - seg.x0) / seg.w) * (seg.v1 - seg.v0);

function pbin() {
  const [lo, hi] = tl.priceRange;
  const fine = tl.segs.pre.data?.hasFine || tl.segs.live.data?.hasFine;
  return fine && hi - lo <= 2000 ? 10 : 100;
}

/** Visible price window of a token's book. The Down window mirrors the Up window. */
function tokenRange(token) {
  const [lo, hi] = tl.priceRange;
  return token === 'up' ? [lo, hi] : [PRICE_SCALE - hi, PRICE_SCALE - lo];
}

// A level of the Up book as seen from a token: Up bid at p == Down ask at 1 - p.
const tokSide = (t, token) => (token === 'up' ? t.side : 1 - t.side);
const tokPrice = (t, token) => (token === 'up' ? t.price : PRICE_SCALE - t.price);

function yOfPrice(row, p) {
  const [lo, hi] = tokenRange(row.token);
  const pb = pbin();
  return row.py + ((hi + pb / 2 - p) / (hi - lo + pb)) * row.h;
}

function priceOfY(row, y) {
  const [lo, hi] = tokenRange(row.token);
  const pb = pbin();
  const p = hi + pb / 2 - ((y - row.py) / row.h) * (hi - lo + pb);
  return clamp(Math.round(p / pb) * pb, Math.ceil(lo / pb) * pb, Math.floor(hi / pb) * pb);
}

function visibleBuckets(seg) {
  const d = seg.data;
  if (!d) return [0, 0];
  const k0 = clamp(Math.floor((seg.v0 - d.t0) / d.bucket), 0, d.loaded);
  const k1 = clamp(Math.ceil((seg.v1 - d.t0) / d.bucket), 0, d.loaded);
  return [k0, k1];
}

// ---- market and views --------------------------------------------------------------

function liveEnd(m) {
  let end = m.end_ms + 180_000;
  if (m.resolved_ms) end = Math.max(m.end_ms + 20_000, m.resolved_ms + 8_000);
  else if (now() > m.end_ms + 150_000) end = now() + 30_000;
  return Math.ceil(end / 10_000) * 10_000;
}

function preStart(m) {
  const guess = m.created_ms ?? m.start_ms - 24 * 3600e3;
  return Math.floor(Math.min(guess, m.start_ms - 60_000) / 60_000) * 60_000;
}

/** Left edge of the "before" view for the chosen window. */
function defaultPreV0() {
  const { pre } = tl.segs;
  const span = PRE_WINDOWS[settings.preWindow];
  if (span) return Math.max(pre.d0, pre.d1 - span);
  // "All": everything since creation - or, when recording began later than that,
  // everything that was recorded (plus a sliver of the blank before it).
  const first = tl.market?.first_ts;
  if (first && first < pre.d1 && first - pre.d0 > 10 * 60e3) {
    const pad = Math.max(5_000, (pre.d1 - first) * 0.04);
    return Math.max(pre.d0, Math.floor((first - pad) / 1000) * 1000);
  }
  return pre.d0;
}

function applyPreWindow() {
  const { pre } = tl.segs;
  pre.v0 = defaultPreV0();
  pre.v1 = pre.d1;
}

function applyPricePreset() {
  if (settings.prices === 'core') tl.priceRange = [500, 9500];
  else if (settings.prices === 'auto') tl.priceRange = fitPrices() || [0, PRICE_SCALE];
  else tl.priceRange = [0, PRICE_SCALE];
  for (const s of segList()) s.cache.clear();
}

/** Price window that contains where the best bid and ask have been, with a margin. */
function fitPrices() {
  let lo = Infinity, hi = -Infinity;
  for (const seg of segList()) {
    const d = seg.data;
    if (!d) continue;
    const [k0, k1] = visibleBuckets(seg);
    for (let k = k0; k < k1; k++) {
      const b = d.sum.bb[k], a = d.sum.ba[k];
      if (b === b) lo = Math.min(lo, b);
      if (a === a) hi = Math.max(hi, a);
    }
  }
  if (!(hi > lo)) return null;
  const pad = Math.max(0.06, (hi - lo) * 0.25);
  return [Math.max(0, Math.floor((lo - pad) * 100) * 100), Math.min(PRICE_SCALE, Math.ceil((hi + pad) * 100) * 100)];
}

/** Show a market. Keeps zoom and selection when it is the same market. */
export function setMarket(m) {
  const same = tl.market && m && tl.market.id === m.id;
  tl.market = m;
  if (!m) {
    for (const s of segList()) resetSeg(s);
    invalidate();
    return;
  }
  const { pre, live } = tl.segs;
  if (!same) {
    for (const s of segList()) resetSeg(s);
    tl.ref = {};
    tl.cursor = null;
    tl.level = null;
    stopPlay();
    pre.d0 = preStart(m);
    pre.d1 = m.start_ms;
    live.d0 = m.start_ms;
    live.d1 = liveEnd(m);
    applyPreWindow();
    live.v0 = live.d0;
    live.v1 = live.d1;
    applyPricePreset();
    emit('level', null);
  } else {
    // Same market, newer metadata: the settlement tail may have moved.
    const end = liveEnd(m);
    if (end !== live.d1) {
      const full = live.v1 === live.d1;
      live.d1 = end;
      if (full) live.v1 = end;
      else live.v1 = Math.min(live.v1, end);
    }
  }
  layout();
  loadAll();
  invalidate();
  emit('focus', focus());
}

function resetSeg(s) {
  s.pending?.abort();
  s.pending = null;
  s.pendingKey = '';
  s.data = null;
  s.error = null;
  s.cache.clear();
}

// ---- data --------------------------------------------------------------------------

function want(seg) {
  const m = tl.market;
  if (!m || seg.w < 24 || !(seg.v1 > seg.v0)) return null;
  const span = seg.v1 - seg.v0;
  const cols = clamp(Math.floor(seg.w * Math.min(dpr, 1.5)), 60, 1400);
  const bucket = BUCKETS.find((b) => span / b <= cols) ?? BUCKETS[BUCKETS.length - 1];
  const t0 = Math.floor(seg.v0 / bucket) * bucket;
  const n = Math.ceil((seg.v1 - t0) / bucket);
  return { t0, bucket, n, key: `${m.id}:${t0}:${bucket}:${n}` };
}

// A price tick reaches the recorder up to 3 s after the second it is stamped with: the
// live steps of that long are fetched again every time. When a price stream stalls, the
// server carries its last value forward for up to 30 s, and the backfill after the
// reconnect then rewrites about a minute: every tenth request reaches back that far.
const PRICE_LAG_MS = 4000;
const PRICE_REDO_MS = 90_000;
const REDO_EVERY = 10;
// A segment's data is final some time after its end: what a stream that stalled in the
// last seconds owes arrives up to half a minute later. Nothing else changes after the
// first 2 s, so the segment is left alone until one last request that reaches back.
const QUIET_MS = 2000;
const SETTLE_MS = 35_000;

const isComplete = (h, d) => !h.live || h.now >= d.t1 + SETTLE_MS;

async function load(seg) {
  const w = want(seg);
  if (!w || seg.data?.key === w.key || seg.pendingKey === w.key) return;
  seg.pending?.abort();
  const ctrl = new AbortController();
  seg.pending = ctrl;
  seg.pendingKey = w.key;
  const id = tl.market.id;
  try {
    const fr = await getFrames(id, w.t0, w.t0 + w.n * w.bucket, w.bucket, null, ctrl.signal);
    if (seg.pendingKey !== w.key || tl.market?.id !== id) return;
    const d = new SegData(fr, w.t0, w.bucket, w.n);
    d.key = w.key;
    d.complete = isComplete(fr.h, d);
    seg.data = d;
    seg.error = null;
    seg.cache.clear();
    layout();
    gotData(fr.h);
  } catch (e) {
    if (e.name !== 'AbortError') seg.error = e.message;
  } finally {
    if (seg.pending === ctrl) {
      seg.pending = null;
      seg.pendingKey = '';
    }
  }
  invalidate();
}

async function tail(seg) {
  const d = seg.data;
  if (!d || d.complete || seg.tailBusy || seg.pending) return;
  const w = want(seg);
  if (!w || w.key !== d.key) return;
  const last = now() >= d.t1 + SETTLE_MS;
  if (!last && d.header.now >= d.t1 + QUIET_MS) return;
  seg.tailBusy = true;
  try {
    const back = last || ++seg.tails % REDO_EVERY === 0 ? PRICE_REDO_MS : PRICE_LAG_MS;
    const since = Math.max(d.t0, d.t0 + (d.loaded - 1) * d.bucket - back);
    const fr = await getFrames(tl.market.id, d.t0, d.t1, d.bucket, since);
    if (seg.data !== d) return;
    const kinds = priceKinds(d);
    d.merge(fr);
    d.complete = isComplete(fr.h, d);
    seg.error = null;
    seg.cache.clear();
    // The first prices of a segment can bring a chart row with them.
    if (priceKinds(d) !== kinds) layout();
    gotData(fr.h);
  } catch (e) {
    seg.error = e.message;
  } finally {
    seg.tailBusy = false;
  }
  invalidate();
}

function gotData(h) {
  tl.offset = h.now - Date.now();
  setRef(h, h.now);
  const { pre } = tl.segs;
  if (tl.market && !tl.market.first_ts && h.meta.first_ts && h.id === tl.market.id) {
    tl.market = h.meta;
    if (pre.v1 === pre.d1 && pre.v0 === pre.d0) {
      applyPreWindow();
      loadSoon();
    }
  }
  if (settings.prices === 'auto') {
    const r = fitPrices();
    if (r && (r[0] !== tl.priceRange[0] || r[1] !== tl.priceRange[1])) {
      tl.priceRange = r;
      for (const s of segList()) s.cache.clear();
    }
  }
  emit('header', h);
  emit('focus', focus());
}

function loadAll() {
  for (const s of segList()) load(s);
}

function loadSoon() {
  clearTimeout(loadTimer);
  loadTimer = setTimeout(loadAll, 140);
}

/** Called once a second: fetch what is new for segments that are still filling. */
export function tick() {
  if (!tl.market) return;
  const m = tl.market;
  if (!m.resolved_ms && now() > tl.segs.live.d1 - 20_000 && now() > m.end_ms) setMarket(m);
  for (const s of segList()) {
    if (s.error && !s.pending) load(s);
    tail(s);
  }
  invalidate();
}

// ---- derived series (cached per segment until its data or the view options change) -

function cached(seg, key, make) {
  let v = seg.cache.get(key);
  if (v === undefined) {
    v = make();
    seg.cache.set(key, v);
  }
  return v;
}

/** Selected metric binned to the price rows of a token's book: buy and sell grids. */
function heatValues(seg, token) {
  return cached(seg, `hv:${token}`, () => {
    const d = seg.data;
    const mi = metricIndex(settings.metric, settings.unit);
    const pb = pbin();
    const [lo, hi] = tokenRange(token);
    const nb = Math.round((hi - lo) / pb) + 1;
    const n = d.n;
    const buy = new Float32Array(n * nb), sell = new Float32Array(n * nb);
    for (const t of d.trackList) {
      const a = t.arr[mi];
      if (!a) continue;
      const p = tokPrice(t, token);
      if (p < lo - pb / 2 || p >= hi + pb / 2) continue;
      const row = (nb - 1 - clamp(Math.round((p - lo) / pb), 0, nb - 1)) * n;
      const dst = tokSide(t, token) === 0 ? buy : sell;
      for (let k = 0; k < d.loaded; k++) {
        const v = a[k];
        if (v) dst[row + k] += v;
      }
    }
    // Robust maximum for the colour scale: the 98.5th percentile of non-empty cells.
    const total = n * nb;
    const stride = Math.max(1, Math.floor(total / 30000));
    const sample = [];
    for (let i = 0; i < total; i += stride) {
      const v = Math.max(buy[i], sell[i]);
      if (v > 0) sample.push(v);
    }
    sample.sort((x, y) => x - y);
    const p985 = sample.length ? sample[Math.min(sample.length - 1, Math.floor(sample.length * 0.985))] : 0;
    return { buy, sell, n, nb, lo, hi, pb, top: p985 };
  });
}

/** Colour-scale maximum. Resting values are comparable across both segments. */
function heatTop(seg, token) {
  if (settings.metric !== 'resting') return heatValues(seg, token).top;
  let top = 0;
  for (const s of segList()) if (s.data) top = Math.max(top, heatValues(s, token).top);
  return top;
}

function heatImage(seg, token) {
  const top = heatTop(seg, token);
  return cached(seg, `hi:${token}:${top}`, () => {
    const hv = heatValues(seg, token);
    const cv = document.createElement('canvas');
    cv.width = Math.max(1, hv.n);
    cv.height = Math.max(1, hv.nb);
    const ctx = cv.getContext('2d');
    const img = ctx.createImageData(cv.width, cv.height);
    const px = new Uint32Array(img.data.buffer);
    const L = Math.log1p(top) || 1;
    const { buy, sell } = hv;
    for (let i = 0; i < px.length; i++) {
      const b = buy[i], s = sell[i];
      if (b === 0 && s === 0) continue;
      const v = b >= s ? b : s;
      const idx = 1 + Math.min(254, (Math.log1p(v) / L) * 254) | 0;
      px[i] = (b >= s ? lutBuy : lutSell)[idx];
    }
    ctx.putImageData(img, 0, 0);
    return cv;
  });
}

/** Per time step: the metric summed over the visible prices, by side. */
function totals(seg, token) {
  return cached(seg, `tot:${token}`, () => {
    const hv = heatValues(seg, token);
    const buy = new Float32Array(hv.n), sell = new Float32Array(hv.n);
    for (let r = 0; r < hv.nb; r++) {
      const o = r * hv.n;
      for (let k = 0; k < hv.n; k++) {
        buy[k] += hv.buy[o + k];
        sell[k] += hv.sell[o + k];
      }
    }
    return { buy, sell };
  });
}

function tradeSeries(seg, token) {
  const d = seg.data;
  const suf = settings.unit === 'orders' ? '_n' : '_sz';
  const pre = token === 'up' ? 'u' : 'd';
  return { buy: d.sum[pre + 'b' + suf], sell: d.sum[pre + 's' + suf] };
}

/** The metric at one price of a token: resting buy orders and resting sell orders. */
function levelSeries(seg, token, p) {
  return cached(seg, `lv:${token}:${p}`, () => {
    const d = seg.data;
    const mi = metricIndex(settings.metric, settings.unit);
    const pb = pbin();
    const buy = new Float32Array(d.n), sell = new Float32Array(d.n);
    for (const t of d.trackList) {
      const a = t.arr[mi];
      if (!a || Math.round(tokPrice(t, token) / pb) * pb !== p) continue;
      const dst = tokSide(t, token) === 0 ? buy : sell;
      for (let k = 0; k < d.loaded; k++) dst[k] += a[k];
    }
    return { buy, sell };
  });
}

function seriesFor(row, seg) {
  if (row.kind === 'totals') return totals(seg, row.token);
  if (row.kind === 'trades') return tradeSeries(seg, row.token);
  if (row.kind === 'level') return levelSeries(seg, row.token, tl.level);
  return null;
}

/** Axis maximum of a two-series row over the visible part of a segment. */
function rowMax(row, seg) {
  return cached(seg, `max:${row.id}:${seg.v0}:${seg.v1}`, () => {
    const s = seriesFor(row, seg);
    const [k0, k1] = visibleBuckets(seg);
    let m = 0;
    for (let k = k0; k < k1; k++) m = Math.max(m, s.buy[k], s.sell[k]);
    return niceMax(m);
  });
}

// A segment has a TWAP when the stream was recorded or spot allows reconstructing it.
const anyTwap = (d) => d.hasTwap || d.hasTwapEst;
const priceKinds = (d) => (d.hasBtc ? 1 : 0) + (anyTwap(d) ? 2 : 0);

/**
 * Keep the market's reference prices - spot at both ends, the price to beat and the
 * final price, as `o` carries them - unless newer ones are known. They come with every
 * data response and, when the charts ask for no more, from the market itself.
 */
export function setRef(o, at) {
  if (at < tl.ref.at) return;
  tl.ref = { at, btc_open: o.btc_open, btc_close: o.btc_close, twap_open: o.twap_open, twap_open_src: o.twap_open_src, twap_close: o.twap_close, twap_close_src: o.twap_close_src };
  invalidate();
}

/**
 * The newest 60 s TWAP of the running period's chart, not older than 30 s:
 * `[value, reconstructed]`. For when the recorder has no current tick of its own.
 */
export function liveTwap() {
  const d = tl.segs.live.data;
  if (!d) return null;
  const t = now();
  for (let k = d.loaded - 1; k >= 0 && t - (d.t0 + (k + 1) * d.bucket) <= 30_000; k--) {
    if (d.twap[k] === d.twap[k]) return [d.twap[k], false];
    if (d.twapEst[k] === d.twapEst[k]) return [d.twapEst[k], true];
  }
  return null;
}

/**
 * The level a price row marks during the period: the price to beat (the TWAP at
 * the start), or for spot, as long as that is unknown, the spot price at the start.
 */
function ruleLevel(kind) {
  const h = tl.ref;
  return h.twap_open ?? (kind === 'btc' ? h.btc_open : null) ?? null;
}

// Series values are 32-bit floats: measured against a level rounded the same way,
// a value equal to the level stays equal (and equal counts as Up).
const vsLevel = (v, level) => v - Math.fround(level);

/**
 * Price scale of a segment, shared by the spot and the TWAP row so that the two
 * charts compare directly: it spans every series shown and the rule drawn.
 */
function btcScale(seg) {
  const rule = seg.name === 'live' ? ruleLevel(settings.showBtc ? 'btc' : 'twap') : null;
  return cached(seg, `btc:${seg.v0}:${seg.v1}:${rule}`, () => {
    const d = seg.data;
    const [k0, k1] = visibleBuckets(seg);
    let lo = Infinity, hi = -Infinity;
    const span = (a) => {
      for (let k = k0; k < k1; k++) {
        const v = a[k];
        if (v === v) {
          lo = Math.min(lo, v);
          hi = Math.max(hi, v);
        }
      }
    };
    if (settings.showBtc) span(d.btc);
    if (settings.showTwap) {
      span(d.twap);
      span(d.twapEst);
    }
    if (rule != null) {
      lo = Math.min(lo, rule);
      hi = Math.max(hi, rule);
    }
    if (!(hi >= lo)) return null;
    const pad = Math.max((hi - lo) * 0.12, hi * 0.00004);
    return { lo: lo - pad, hi: hi + pad };
  });
}

// ---- layout ------------------------------------------------------------------------

function tokensShown() {
  return settings.books === 'both' ? ['up', 'down'] : [settings.books];
}

function buildRows(avail) {
  const rows = [];
  const toks = tokensShown();
  // The BTC rows need a recorded reference price; without one they would stay empty.
  const loaded = segList().filter((s) => s.data);
  const noBtc = loaded.length > 0 && !loaded.some((s) => s.data.hasBtc);
  const noTwap = loaded.length > 0 && !loaded.some((s) => anyTwap(s.data));
  if (settings.showBtc && !noBtc) rows.push({ id: 'btc', kind: 'btc', h: 44 });
  if (settings.showTwap && !noTwap) rows.push({ id: 'twap', kind: 'twap', h: 44 });
  for (const t of toks) {
    rows.push({ id: `book-${t}`, kind: 'book', token: t, h: 0 });
    rows.push({ id: `tot-${t}`, kind: 'totals', token: t, h: 38 });
  }
  for (const t of toks) rows.push({ id: `tr-${t}`, kind: 'trades', token: t, h: 32 });
  if (tl.level != null) for (const t of toks) rows.push({ id: `lv-${t}`, kind: 'level', token: t, h: 46 });
  const fixed = rows.reduce((s, r) => s + r.h + TITLE_H + ROW_GAP, 0) + AXIS_H + PAD_TOP;
  const bookH = clamp(Math.floor((avail - fixed) / toks.length), 96, 560);
  let y = PAD_TOP;
  for (const r of rows) {
    if (r.kind === 'book') r.h = bookH;
    r.y = y;
    r.py = y + TITLE_H;
    y += TITLE_H + r.h + ROW_GAP;
  }
  return { rows, height: y + AXIS_H };
}

export function layout() {
  const scroll = $('#plot-scroll');
  const W = scroll.clientWidth;
  if (W < 80) return;
  dpr = window.devicePixelRatio || 1;
  const pw = W - GUT_L - GUT_R;
  const { pre, live } = tl.segs;
  pre.x0 = GUT_L;
  pre.w = Math.max(0, Math.round((pw - SPLIT_GAP) * settings.split));
  live.x0 = GUT_L + pre.w + SPLIT_GAP;
  live.w = Math.max(0, pw - pre.w - SPLIT_GAP);
  const built = buildRows(scroll.clientHeight);
  tl.rows = built.rows;
  const H = Math.max(built.height, 120);
  if (W !== tl.W || H !== tl.H || plot.width !== Math.round(W * dpr)) {
    tl.W = W;
    tl.H = H;
    for (const cv of [plot, overlay]) {
      cv.width = Math.round(W * dpr);
      cv.height = Math.round(H * dpr);
      cv.style.width = W + 'px';
      cv.style.height = H + 'px';
    }
    $('#plot-wrap').style.height = H + 'px';
  }
  $('#splitter').style.left = pre.x0 + pre.w + SPLIT_GAP / 2 + 'px';
  for (const [seg, id] of [[pre, 'head-pre'], [live, 'head-live']]) {
    const hd = $('#' + id);
    hd.style.left = seg.x0 + 'px';
    hd.style.width = Math.max(0, seg.w) + 'px';
  }
}

// ---- drawing: main canvas ----------------------------------------------------------

export function invalidate() {
  if (!rafMain) rafMain = requestAnimationFrame(() => { rafMain = 0; draw(); });
}

function invalidateOverlay() {
  if (!rafOver) rafOver = requestAnimationFrame(() => { rafOver = 0; drawOverlay(); });
}

function font(ctx, size = 10.5, weight = 400) {
  ctx.font = `${weight} ${size}px system-ui, -apple-system, "Segoe UI", sans-serif`;
}

function hline(ctx, x0, x1, y, color) {
  ctx.fillStyle = color;
  ctx.fillRect(x0, Math.round(y), x1 - x0, 1);
}

function vline(ctx, x, y0, y1, color) {
  ctx.fillStyle = color;
  ctx.fillRect(Math.round(x), y0, 1, y1 - y0);
}

function rowTitle(row) {
  const unit = settings.unit === 'orders' ? 'orders' : 'shares';
  const what = { resting: `resting ${unit}`, placed: `${unit} placed`, cancelled: `${unit} cancelled`, filled: `${unit} filled` }[settings.metric];
  const [lo, hi] = row.token ? tokenRange(row.token) : [0, 0];
  const range = lo === 0 && hi === PRICE_SCALE ? 'all prices' : `prices ${cents(lo)}–${cents(hi)}`;
  const tk = TOKEN_NAME[row.token];
  switch (row.kind) {
    case 'btc': {
      const twap = tl.rows.some((r) => r.kind === 'twap') ? 'TWAP below' : '60 s TWAP';
      const rule = tl.ref.twap_open != null ? 'the price to beat' : 'the spot price at the start of the period';
      return ['BTC / USD · spot', `Chainlink spot price, for context: the ${twap} decides · the rule marks ${rule}`];
    }
    case 'twap': {
      // Short enough to fit a 1600 px window: the numbers are in the tile and the
      // tooltip. A narrower one drops clauses from the end.
      const dashed = segList().some((s) => s.data?.hasTwapEst) ? ' · dashed where rebuilt from spot' : '';
      return ['BTC / USD · 60 s TWAP', `Chainlink 60-second average · decides Up or Down${dashed} · the rule marks the price to beat`];
    }
    case 'book': return [`${tk} order book`, `${what} at each price`];
    case 'totals': return [`${tk} total`, `${what}, ${range} · buy above the line, sell below`];
    case 'trades': return [`${tk} trades`, `${settings.unit === 'orders' ? 'number of trades' : 'shares traded'} per step · takers buying above the line, selling below`];
    case 'level': return [`${tk} at ${cents(tl.level)}`, `${what} at this one price · buy orders and sell orders`];
    default: return ['', ''];
  }
}

function draw() {
  if (!pctx || tl.W === 0) return;
  const ctx = pctx;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = C.surface;
  ctx.fillRect(0, 0, tl.W, tl.H);
  const msg = $('#plot-msg');
  if (!tl.market) {
    msg.hidden = false;
    msg.textContent = 'Waiting for markets…';
    drawOverlay();
    return;
  }
  const empty = segList().every((s) => !s.data || s.data.loaded === 0);
  const failed = segList().map((s) => s.error).find(Boolean);
  msg.hidden = !(empty || failed);
  if (failed) msg.textContent = `Could not load this period: ${failed}`;
  else if (empty) msg.textContent = segList().some((s) => s.pending) ? 'Loading…' : 'Nothing was recorded for this period.';

  for (const row of tl.rows) {
    const [name, desc] = rowTitle(row);
    ctx.textBaseline = 'alphabetic';
    ctx.textAlign = 'left';
    font(ctx, 11.5, 600);
    ctx.fillStyle = C.text;
    ctx.fillText(name, GUT_L, row.y + 13);
    const nw = ctx.measureText(name).width;
    font(ctx, 11);
    ctx.fillStyle = C.muted;
    const legendW = row.kind === 'book' ? drawLegend(ctx, row, GUT_L + nw + 150) : 0;
    const room = tl.W - GUT_R - GUT_L - nw - 10 - legendW;
    font(ctx, 11);
    ctx.fillStyle = C.muted;
    ctx.textAlign = 'left';
    if (room > 90) ctx.fillText(fitDesc(ctx, desc, room), GUT_L + nw + 8, row.y + 13);

    for (const seg of segList()) {
      if (seg.w < 24) continue;
      ctx.save();
      ctx.beginPath();
      ctx.rect(seg.x0, row.py, seg.w, row.h);
      ctx.clip();
      if (seg.data && seg.data.loaded > 0) {
        if (row.kind === 'book') drawBook(ctx, row, seg);
        else if (row.kind === 'btc' || row.kind === 'twap') drawBtc(ctx, row, seg);
        else if (row.kind === 'level') drawLevel(ctx, row, seg);
        else drawMirror(ctx, row, seg);
        drawUnobserved(ctx, row, seg);
      }
      ctx.restore();
      // Frame: a hairline under each plot.
      hline(ctx, seg.x0, seg.x0 + seg.w, row.py + row.h, C.grid);
    }
    drawGutters(ctx, row);
  }
  drawMarkers(ctx);
  drawTimeAxis(ctx);
  updateHeads();
  drawOverlay();
}

function fit(ctx, text, width) {
  if (ctx.measureText(text).width <= width) return text;
  let s = text;
  while (s.length > 4 && ctx.measureText(s + '…').width > width) s = s.slice(0, -1);
  return s + '…';
}

/** A row description cut to `width`: whole clauses go first, from the end, then letters. */
function fitDesc(ctx, desc, width) {
  const parts = desc.split(' · ');
  while (parts.length > 1 && ctx.measureText(parts.join(' · ')).width > width) parts.pop();
  return fit(ctx, parts.join(' · '), width);
}

function drawBook(ctx, row, seg) {
  const d = seg.data;
  const img = heatImage(seg, row.token);
  const x0 = xOfT(seg, d.t0), x1 = xOfT(seg, d.t1);
  // Crisp cells when magnified, averaged when several time steps share a pixel.
  ctx.imageSmoothingEnabled = (x1 - x0) / d.n < 1;
  ctx.drawImage(img, x0, row.py, x1 - x0, row.h);

  // Faint price guides every 25 cents (or finer when zoomed).
  const [lo, hi] = tokenRange(row.token);
  for (const p of niceTicks(lo, hi, 4)) {
    if (p <= lo || p >= hi) continue;
    hline(ctx, seg.x0, seg.x0 + seg.w, yOfPrice(row, p), withAlpha(C.dark ? '#ffffff' : '#000000', 0.06));
  }

  if (settings.showTrades) {
    const want = row.token === 'down' ? 1 : 0;
    for (const t of d.trades) {
      if ((t.flags & 1) !== want) continue;
      const x = xOfT(seg, t.ts);
      if (x < seg.x0 - 8 || x > seg.x0 + seg.w + 8) continue;
      const y = yOfPrice(row, t.price);
      const r = clamp(Math.sqrt(t.size) / 3.2, 1.6, 7);
      ctx.beginPath();
      ctx.arc(x, y, r + 1, 0, 6.2832);
      ctx.fillStyle = C.surface;
      ctx.fill();
      ctx.beginPath();
      ctx.arc(x, y, r, 0, 6.2832);
      ctx.fillStyle = t.flags & 2 ? C.sell : C.buy;
      ctx.fill();
    }
  }

  if (settings.showMid) {
    const [k0, k1] = visibleBuckets(seg);
    const path = new Path2D();
    let pen = false;
    for (let k = Math.max(0, k0 - 1); k < Math.min(d.loaded, k1 + 1); k++) {
      const b = d.sum.bb[k], a = d.sum.ba[k];
      if (b !== b || a !== a) {
        pen = false;
        continue;
      }
      const mid = ((a + b) / 2) * PRICE_SCALE;
      const x = xOfT(seg, d.t0 + (k + 0.5) * d.bucket);
      const y = yOfPrice(row, row.token === 'up' ? mid : PRICE_SCALE - mid);
      if (pen) path.lineTo(x, y);
      else path.moveTo(x, y);
      pen = true;
    }
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.strokeStyle = withAlpha(C.surface, 0.9);
    ctx.lineWidth = 3.5;
    ctx.stroke(path);
    ctx.strokeStyle = C.text;
    ctx.lineWidth = 1.5;
    ctx.stroke(path);
  }

  if (tl.level != null) {
    const [lo2, hi2] = tokenRange(row.token);
    if (tl.level >= lo2 && tl.level <= hi2) {
      const y = yOfPrice(row, tl.level);
      hline(ctx, seg.x0, seg.x0 + seg.w, y, C.text);
    }
  }
}

/** Two series around a centre line: buy grows upward, sell grows downward. */
function drawMirror(ctx, row, seg) {
  const d = seg.data;
  const s = seriesFor(row, seg);
  const max = rowMax(row, seg);
  const mid = row.py + row.h / 2;
  const half = row.h / 2 - 3;
  const [k0, k1] = visibleBuckets(seg);
  stepArea(ctx, seg, d, s.buy, k0, k1, (v) => mid - (v / max) * half, mid, C.buy);
  stepArea(ctx, seg, d, s.sell, k0, k1, (v) => mid + (v / max) * half, mid, C.sell);
  hline(ctx, seg.x0, seg.x0 + seg.w, mid, C.axis);
}

function stepArea(ctx, seg, d, arr, k0, k1, yOf, y0, color) {
  if (k1 <= k0) return;
  const edge = new Path2D();
  const area = new Path2D();
  const xs = xOfT(seg, d.t0 + k0 * d.bucket);
  area.moveTo(xs, y0);
  let x1 = xs;
  for (let k = k0; k < k1; k++) {
    const xa = xOfT(seg, d.t0 + k * d.bucket);
    x1 = xOfT(seg, d.t0 + (k + 1) * d.bucket);
    const y = yOf(arr[k]);
    area.lineTo(xa, y);
    area.lineTo(x1, y);
    if (k === k0) edge.moveTo(xa, y);
    else edge.lineTo(xa, y);
    edge.lineTo(x1, y);
  }
  area.lineTo(x1, y0);
  area.closePath();
  ctx.fillStyle = withAlpha(color, 0.2);
  ctx.fill(area);
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.25;
  ctx.lineJoin = 'round';
  ctx.stroke(edge);
}

function drawLevel(ctx, row, seg) {
  const d = seg.data;
  const s = seriesFor(row, seg);
  const max = rowMax(row, seg);
  const base = row.py + row.h - 1;
  const span = row.h - 6;
  const [k0, k1] = visibleBuckets(seg);
  const yOf = (v) => base - (v / max) * span;
  stepArea(ctx, seg, d, s.buy, k0, k1, yOf, base, C.buy);
  stepArea(ctx, seg, d, s.sell, k0, k1, yOf, base, C.sell);
}

/**
 * A price row: spot, or the 60 s TWAP. The TWAP is solid where the stream was
 * recorded and dashed where it had to be reconstructed from spot.
 */
function drawBtc(ctx, row, seg) {
  const d = seg.data;
  const twap = row.kind === 'twap';
  const sc = (twap ? anyTwap(d) : d.hasBtc) ? btcScale(seg) : null;
  if (!sc) return;
  const yOf = (v) => row.py + 3 + ((sc.hi - v) / (sc.hi - sc.lo)) * (row.h - 6);
  const rule = seg.name === 'live' ? ruleLevel(row.kind) : null;
  const main = twap ? d.twap : d.btc, est = twap ? d.twapEst : null;
  const [k0, k1] = visibleBuckets(seg);
  const line = new Path2D();
  const dash = new Path2D();
  const area = new Path2D();
  const y0 = rule != null ? clamp(yOf(rule), row.py, row.py + row.h) : row.py + row.h;
  let pen = false, wasEst = false, lastX = 0, lastY = 0, firstX = 0;
  for (let k = k0; k < k1; k++) {
    let v = main[k];
    const isEst = v !== v && est !== null;
    if (isEst) v = est[k];
    if (v !== v) continue;
    const x = xOfT(seg, d.t0 + (k + 0.5) * d.bucket);
    const y = yOf(v);
    if (!pen) {
      (isEst ? dash : line).moveTo(x, y);
      area.moveTo(x, y0);
      firstX = x;
    } else if (isEst || wasEst) {
      // The stretch between a recorded and a reconstructed value is dashed too.
      if (!wasEst) dash.moveTo(lastX, lastY);
      dash.lineTo(x, y);
      if (!isEst) line.moveTo(x, y);
    } else {
      line.lineTo(x, y);
    }
    area.lineTo(x, y);
    pen = true;
    wasEst = isEst;
    lastX = x;
    lastY = y;
  }
  if (!pen) return;
  area.lineTo(lastX, y0);
  area.lineTo(firstX, y0);
  area.closePath();
  if (rule != null) {
    ctx.fillStyle = withAlpha(C.text, 0.08);
    ctx.fill(area);
    hline(ctx, seg.x0, seg.x0 + seg.w, yOf(rule), C.axis);
  }
  ctx.strokeStyle = C.text;
  ctx.lineWidth = 1.5;
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  ctx.stroke(line);
  if (est) {
    ctx.lineCap = 'butt';
    ctx.setLineDash([4, 3]);
    ctx.stroke(dash);
    ctx.setLineDash([]);
  }
}

/** Dim the stretches where nothing was recorded (before tracking began, feed gaps). */
function drawUnobserved(ctx, row, seg) {
  const d = seg.data;
  const obs = d.sum.obs;
  const [k0, k1] = visibleBuckets(seg);
  let start = -1;
  for (let k = k0; k <= k1; k++) {
    const blind = k < k1 && obs[k] < 0.5;
    if (blind && start < 0) start = k;
    if (!blind && start >= 0) {
      const xa = xOfT(seg, d.t0 + start * d.bucket), xb = xOfT(seg, d.t0 + k * d.bucket);
      ctx.fillStyle = withAlpha(C.sunken, 0.86);
      ctx.fillRect(xa, row.py, xb - xa, row.h);
      const vis = Math.min(xb, seg.x0 + seg.w) - Math.max(xa, seg.x0);
      if (row.kind === 'book' && vis > 110) {
        font(ctx, 11);
        ctx.fillStyle = C.muted;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText('not recorded', (Math.max(xa, seg.x0) + Math.min(xb, seg.x0 + seg.w)) / 2, row.py + row.h / 2);
      }
      start = -1;
    }
  }
}

function drawGutters(ctx, row) {
  const { pre, live } = tl.segs;
  font(ctx, 10.5);
  ctx.fillStyle = C.muted;
  ctx.textBaseline = 'middle';
  if (row.kind === 'book') {
    const [lo, hi] = tokenRange(row.token);
    ctx.textAlign = 'right';
    for (const p of niceTicks(lo, hi, hi - lo > 4000 ? 4 : 5)) {
      const y = yOfPrice(row, p);
      if (y < row.py + 5 || y > row.py + row.h - 5) continue;
      hline(ctx, GUT_L - 5, GUT_L - 1, y, C.axis);
      ctx.fillStyle = C.muted;
      ctx.fillText(cents(p), GUT_L - 8, y);
    }
    drawProfile(ctx, row);
    return;
  }
  const label = (seg, x, align) => {
    if (seg.w < 24 || !seg.data || seg.data.loaded === 0) return;
    ctx.textAlign = align;
    if (row.kind === 'btc' || row.kind === 'twap') {
      const sc = (row.kind === 'twap' ? anyTwap(seg.data) : seg.data.hasBtc) ? btcScale(seg) : null;
      if (!sc) return;
      ctx.textBaseline = 'top';
      ctx.fillText(compactUsd(sc.hi), x, row.py + 1);
      ctx.textBaseline = 'bottom';
      ctx.fillText(compactUsd(sc.lo), x, row.py + row.h - 1);
      ctx.textBaseline = 'middle';
      return;
    }
    const max = rowMax(row, seg);
    if (row.kind === 'level') {
      ctx.textBaseline = 'top';
      ctx.fillText(compact(max), x, row.py + 1);
      ctx.textBaseline = 'bottom';
      ctx.fillText('0', x, row.py + row.h - 1);
    } else {
      ctx.textBaseline = 'top';
      ctx.fillText(compact(max), x, row.py + 1);
      ctx.textBaseline = 'bottom';
      ctx.fillText(compact(max), x, row.py + row.h - 1);
      ctx.textBaseline = 'middle';
      ctx.fillText('0', x, row.py + row.h / 2);
    }
    ctx.textBaseline = 'middle';
  };
  label(pre, GUT_L - 8, 'right');
  label(live, tl.W - GUT_R + 8, 'left');
}

const compactUsd = (v) => (v >= 10000 ? '$' + (v / 1000).toFixed(v >= 100000 ? 1 : 2) + 'K' : '$' + Math.round(v));

/** Right gutter of a book: the book's shape at the selected moment. */
function drawProfile(ctx, row) {
  const f = focus();
  if (!f) return;
  const mi = metricIndex(settings.metric, settings.unit);
  const pb = pbin();
  const [lo, hi] = tokenRange(row.token);
  const nb = Math.round((hi - lo) / pb) + 1;
  const buy = new Float32Array(nb), sell = new Float32Array(nb);
  let max = 0;
  for (const t of f.d.trackList) {
    const a = t.arr[mi];
    if (!a) continue;
    const v = a[f.k];
    if (!v) continue;
    const p = tokPrice(t, row.token);
    if (p < lo - pb / 2 || p >= hi + pb / 2) continue;
    const b = clamp(Math.round((p - lo) / pb), 0, nb - 1);
    (tokSide(t, row.token) === 0 ? buy : sell)[b] += v;
    max = Math.max(max, buy[b], sell[b]);
  }
  if (!max) return;
  const x0 = tl.W - GUT_R + 8, wmax = GUT_R - 16;
  const cell = row.h / nb;
  const th = Math.max(1, Math.min(8, cell - (cell > 3 ? 1 : 0)));
  const L = Math.log1p(max);
  for (let b = 0; b < nb; b++) {
    const v = Math.max(buy[b], sell[b]);
    if (!v) continue;
    const y = yOfPrice(row, lo + b * pb);
    ctx.fillStyle = buy[b] >= sell[b] ? C.buy : C.sell;
    ctx.fillRect(x0, y - th / 2, Math.max(1, (Math.log1p(v) / L) * wmax), th);
  }
}

function drawMarkers(ctx) {
  const m = tl.market;
  const { live } = tl.segs;
  const mark = (seg, t, color) => {
    if (seg.w < 24 || t <= seg.v0 || t >= seg.v1) return null;
    const x = xOfT(seg, t);
    for (const row of tl.rows) vline(ctx, x, row.py, row.py + row.h, color);
    return x;
  };
  mark(live, m.end_ms, C.axis);
  if (m.resolved_ms) mark(live, m.resolved_ms, C.axis);
  const t = now();
  for (const seg of segList()) {
    if (!m.finalized && !m.resolved_ms) mark(seg, t, withAlpha(C.text, 0.45));
  }
}

const TIME_STEPS = [100, 200, 500, 1e3, 2e3, 5e3, 10e3, 15e3, 30e3, 60e3, 120e3, 300e3, 600e3, 900e3, 1800e3, 3600e3, 7200e3, 3 * 3600e3, 6 * 3600e3, 12 * 3600e3];

function relLabel(ms, step) {
  // Time relative to the start of the period.
  if (ms === 0) return '0:00';
  const a = Math.abs(ms);
  const sign = ms < 0 ? '−' : '';
  if (step >= 3600e3) return `${sign}${a / 3600e3}h`;
  if (step >= 60e3 && a >= 3600e3) {
    const h = Math.floor(a / 3600e3), mn = Math.round((a % 3600e3) / 60e3);
    return `${sign}${h}h${mn ? String(mn).padStart(2, '0') : ''}`;
  }
  if (step >= 60e3 && ms < 0) return `${sign}${Math.round(a / 60e3)}m`;
  if (step < 1000) return `${sign}${Math.floor(a / 60e3)}:${String(Math.floor((a % 60e3) / 1000)).padStart(2, '0')}.${Math.floor((a % 1000) / 100)}`;
  return sign + mmss(a);
}

function drawTimeAxis(ctx) {
  const m = tl.market;
  const y = tl.H - AXIS_H;
  const { live } = tl.segs;
  // Named moments on the right segment take precedence over plain tick labels.
  const tags = [];
  const addTag = (t, text) => {
    if (live.w < 60 || t <= live.v0 || t >= live.v1) return;
    font(ctx, 10.5, 600);
    const w = ctx.measureText(text).width + 10;
    const x = clamp(xOfT(live, t) - w / 2, live.x0, live.x0 + live.w - w);
    if (tags.some((g) => x < g.x + g.w + 4 && g.x < x + w + 4)) return;
    tags.push({ x, w, text });
  };
  if (m.resolved_ms) addTag(m.resolved_ms, m.winner === 'Up' ? '▲ Up wins' : m.winner === 'Down' ? '▼ Down wins' : 'settled');
  else if (now() > live.v0 && now() < live.v1) addTag(now(), 'now');
  addTag(m.end_ms, 'period ends');

  font(ctx, 10.5);
  ctx.textBaseline = 'top';
  for (const seg of segList()) {
    if (seg.w < 24) continue;
    const span = seg.v1 - seg.v0;
    const step = TIME_STEPS.find((s) => (s / span) * seg.w >= 62) ?? TIME_STEPS[TIME_STEPS.length - 1];
    const origin = m.start_ms;
    const first = Math.ceil((seg.v0 - origin) / step) * step;
    ctx.textAlign = 'center';
    for (let r = first; origin + r <= seg.v1; r += step) {
      const x = xOfT(seg, origin + r);
      vline(ctx, clamp(x, seg.x0, seg.x0 + seg.w - 1), y, y + 4, C.axis);
      const text = relLabel(r, step);
      const half = ctx.measureText(text).width / 2 + 3;
      if (x - half < seg.x0 || x + half > seg.x0 + seg.w) continue;
      if (seg === live && tags.some((g) => x + half > g.x && x - half < g.x + g.w)) continue;
      ctx.fillStyle = C.muted;
      ctx.fillText(text, x, y + 7);
    }
  }
  font(ctx, 10.5, 600);
  ctx.textAlign = 'left';
  ctx.fillStyle = C.text2;
  for (const g of tags) ctx.fillText(g.text, g.x + 5, y + 7);
}

function updateHeads() {
  const m = tl.market;
  for (const seg of segList()) {
    const info = $('#info-' + seg.name);
    const btn = $('#reset-' + seg.name);
    const zoomed = seg.name === 'pre' ? seg.v0 !== defaultPreV0() || seg.v1 !== seg.d1 : seg.v0 !== seg.d0 || seg.v1 !== seg.d1;
    btn.hidden = !zoomed;
    const parts = [];
    if (seg.name === 'pre') {
      const partial = !zoomed && settings.preWindow === 'all' && seg.v0 > seg.d0;
      if (partial) parts.push(`recording began ${duration(m.start_ms - m.first_ts)} before it`);
      else if (seg.v1 === seg.d1) parts.push(`the last ${duration(m.start_ms - seg.v0)}`);
      else parts.push(`${duration(m.start_ms - seg.v0)} → ${duration(m.start_ms - seg.v1)} before`);
    } else {
      parts.push(zoomed ? `${mmss(seg.v0 - m.start_ms)} → ${mmss(seg.v1 - m.start_ms)}` : 'and its settlement');
    }
    if (seg.data) parts.push(`${bucketLabel(seg.data.bucket)} steps`);
    if (seg.pending) parts.push('loading…');
    info.textContent = parts.join(' · ');
  }
}

/**
 * Colour key of a book, right-aligned in its title strip: which hue is which side
 * and what the strongest colour stands for. Returns the width it used.
 */
function drawLegend(ctx, row, minX) {
  const seg = tl.segs.live.data?.loaded ? tl.segs.live : tl.segs.pre;
  if (!seg.data?.loaded) return 0;
  const top = heatTop(seg, row.token);
  const unit = settings.unit === 'orders' ? 'orders' : 'shares';
  const scale = top > 0 ? `0 → ${compact(top)}+ ${unit}` : '';
  font(ctx, 11);
  const RAMP = 46, GAP = 6;
  const parts = [['text', 'buy'], ['ramp', C.rampBuy], ['text', 'sell'], ['ramp', C.rampSell], ['text', scale]];
  const widths = parts.map(([kind, v]) => (kind === 'ramp' ? RAMP : ctx.measureText(v).width));
  const total = widths.reduce((a, b) => a + b, 0) + GAP * (parts.length - 1);
  const x1 = tl.W - GUT_R;
  if (x1 - total < minX) return 0;
  let x = x1 - total;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'alphabetic';
  parts.forEach(([kind, v], i) => {
    if (kind === 'ramp') {
      const g = ctx.createLinearGradient(x, 0, x + RAMP, 0);
      v.forEach((c, j) => g.addColorStop(j / (v.length - 1), c));
      ctx.fillStyle = g;
      ctx.fillRect(x, row.y + 6, RAMP, 7);
    } else {
      ctx.fillStyle = C.muted;
      ctx.fillText(v, x, row.y + 13);
    }
    x += widths[i] + GAP;
  });
  return total + 16;
}

// ---- focus: the moment the inspector describes -----------------------------------

/** The selected (or, with no selection, the most telling) moment. */
export function focus() {
  const m = tl.market;
  if (!m) return null;
  const at = (seg, t, extra) => {
    const d = seg.data;
    if (!d || d.loaded === 0) return null;
    const k = d.bucketAt(t);
    return { seg, d, k, t: d.t0 + k * d.bucket, ...extra };
  };
  if (tl.cursor) {
    const f = at(tl.segs[tl.cursor.seg], tl.cursor.t, { pinned: tl.cursor.pinned, auto: false });
    if (f) return f;
  }
  // Nothing selected: now for a running market, the close of the period otherwise.
  const t = Math.min(now(), m.end_ms - 1);
  if (t >= m.start_ms) {
    const f = at(tl.segs.live, t, { pinned: false, auto: true });
    if (f) return f;
  }
  return at(tl.segs.pre, Math.min(now(), m.start_ms - 1), { pinned: false, auto: true });
}

/** The book of a token at a focus point: one entry per price that has anything. */
export function bookAt(f, token) {
  const out = [];
  for (const t of f.d.trackList) {
    const a = t.arr;
    const size = a[0][f.k], cnt = a[1][f.k];
    const flow = a[2] ? [a[2][f.k], a[3][f.k], a[4][f.k], a[5][f.k], a[6][f.k], a[7][f.k]] : null;
    if (!size && !(flow && flow.some((v) => v))) continue;
    out.push({ price: tokPrice(t, token), side: tokSide(t, token), size, cnt, flow });
  }
  out.sort((x, y) => y.price - x.price || x.side - y.side);
  return out;
}

export function selectLevel(p) {
  tl.level = p === tl.level ? null : p;
  for (const s of segList()) s.cache.clear();
  layout();
  invalidate();
  emit('level', tl.level);
}

/** Values of the selected price level at a focus point, for both tokens. */
export function levelAt(f, p) {
  const out = {};
  for (const token of ['up', 'down']) {
    const o = { buy: [0, 0], sell: [0, 0] };
    for (const t of f.d.trackList) {
      if (tokPrice(t, token) !== p) continue;
      const dst = tokSide(t, token) === 0 ? o.buy : o.sell;
      dst[0] += t.arr[1][f.k];
      dst[1] += t.arr[0][f.k];
    }
    out[token] = o;
  }
  return out;
}

// ---- overlay: cursor, brush, tooltip ----------------------------------------------

function drawOverlay() {
  if (!octx) return;
  const ctx = octx;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, tl.W, tl.H);
  const tip = $('#tooltip');
  if (!tl.market) {
    tip.hidden = true;
    return;
  }
  if (brush) {
    const seg = tl.segs[brush.seg];
    const xa = clamp(Math.min(brush.x0, brush.x1), seg.x0, seg.x0 + seg.w);
    const xb = clamp(Math.max(brush.x0, brush.x1), seg.x0, seg.x0 + seg.w);
    ctx.fillStyle = withAlpha(C.text, 0.1);
    ctx.fillRect(xa, PAD_TOP, xb - xa, tl.H - AXIS_H - PAD_TOP);
    vline(ctx, xa, PAD_TOP, tl.H - AXIS_H, C.text2);
    vline(ctx, xb, PAD_TOP, tl.H - AXIS_H, C.text2);
  }
  const f = tl.cursor ? focus() : null;
  if (f && !f.auto) {
    const x = xOfT(f.seg, f.t + f.d.bucket / 2);
    if (x >= f.seg.x0 && x <= f.seg.x0 + f.seg.w) {
      const color = f.pinned ? C.text : withAlpha(C.text, 0.55);
      for (const row of tl.rows) vline(ctx, x, row.py, row.py + row.h, color);
      if (f.pinned && tl.rows.length) {
        // A small marker at the top of the first chart shows that the moment is pinned.
        const top = tl.rows[0].py;
        ctx.fillStyle = C.text;
        ctx.beginPath();
        ctx.moveTo(x - 4.5, top);
        ctx.lineTo(x + 5.5, top);
        ctx.lineTo(x + 0.5, top + 7);
        ctx.closePath();
        ctx.fill();
      }
    }
    // Price guide in the hovered book and its mirror in the other book.
    const hr = tl.rows.find((r) => r.id === tl.cursor.rowId);
    if (hr && hr.kind === 'book' && tl.cursor.price != null) {
      for (const row of tl.rows) {
        if (row.kind !== 'book') continue;
        const p = row.token === hr.token ? tl.cursor.price : PRICE_SCALE - tl.cursor.price;
        const y = yOfPrice(row, p);
        if (y < row.py || y > row.py + row.h) continue;
        hline(ctx, GUT_L, tl.W - GUT_R, y, withAlpha(C.text, row === hr ? 0.55 : 0.3));
      }
    }
  }
  showTooltip(f);
}

function showTooltip(f) {
  const tip = $('#tooltip');
  const row = tl.cursor && tl.rows.find((r) => r.id === tl.cursor.rowId);
  if (!f || f.auto || !hover || !row || drag) {
    tip.hidden = true;
    return;
  }
  clear(tip);
  const m = tl.market;
  const d = f.d, k = f.k;
  tip.append(el('div', { class: 'tt-time', text: clock(f.t, d.bucket < 1000 ? 'ms' : 's') }));
  let rel;
  if (f.t < m.start_ms) rel = `${duration(m.start_ms - f.t)} before the period`;
  else if (f.t < m.end_ms) rel = `${mmss(f.t - m.start_ms)} into the period`;
  else rel = `${mmss(f.t - m.end_ms)} after the period ended`;
  tip.append(el('div', { class: 'tt-rel', text: `${rel} · ${bucketLabel(d.bucket)} step` }));
  const line = (cls, label, value) => el('div', { class: 'tt-row' }, cls ? el('span', { class: `key ${cls}` }) : null, el('span', { class: 'lbl', text: label }), el('b', { text: value }));
  const head = (text) => tip.append(el('div', { class: 'tt-head', text }));
  const tk = TOKEN_NAME[row.token];
  const unit = settings.unit;

  if (d.sum.obs[k] < 0.5) {
    tip.append(el('div', { class: 'tt-note', text: 'Not recorded: the recorder was not watching this market at this time.' }));
  } else if (row.kind === 'book') {
    const p = tl.cursor.price;
    const up = row.token === 'up' ? p : PRICE_SCALE - p;
    const pb = pbin();
    const agg = [null, null];
    for (const t of d.trackList) {
      if (Math.round(t.price / pb) * pb !== Math.round(up / pb) * pb) continue;
      const s = tokSide(t, row.token);
      agg[s] = agg[s] || new Float64Array(8);
      for (let i = 0; i < 8; i++) if (t.arr[i]) agg[s][i] += t.arr[i][k];
    }
    let any = false;
    for (const s of [0, 1]) {
      const a = agg[s];
      if (!a || !a.some((v) => v)) continue;
      any = true;
      head(`${tk} · ${s === 0 ? 'buy' : 'sell'} orders at ${cents(p)}`);
      const cls = s === 0 ? 'buy' : 'sell';
      tip.append(line(cls, 'Resting', `${num(a[1])} orders · ${compact(a[0])} sh`));
      if (a[2]) tip.append(line(cls, 'Placed', `${num(a[2])} · ${compact(a[3])} sh`));
      if (a[4]) tip.append(line(cls, 'Cancelled', `${num(a[4])} · ${compact(a[5])} sh`));
      if (a[6]) tip.append(line(cls, 'Filled', `${num(a[6])} · ${compact(a[7])} sh`));
    }
    if (!any) head(`${tk} at ${cents(p)} · no orders`);
    const other = row.token === 'up' ? 'DOWN' : 'UP';
    tip.append(el('div', { class: 'tt-note', text: `The same orders appear in the ${other} book at ${cents(PRICE_SCALE - p)}.` }));
  } else if (row.kind === 'btc' || row.kind === 'twap') {
    const h = tl.ref;
    const spot = d.btc[k];
    const isEst = d.twap[k] !== d.twap[k];
    const tw = isEst ? d.twapEst[k] : d.twap[k];
    const beat = h.twap_open ?? null;
    const signed = (x) => `${x >= 0 ? '+' : '−'}${usd(Math.abs(x), 2)}`;
    const est = (src) => (src === 'estimate' ? ', estimated' : '');
    if (row.kind === 'btc') {
      head('BTC / USD · spot');
      tip.append(line('ink', 'Spot', spot === spot ? usd(spot, 2) : 'no data'));
      if (tw === tw) tip.append(line(null, isEst ? '60 s TWAP, reconstructed' : '60 s TWAP', usd(tw, 2)));
      const open = h.btc_open;
      if (spot === spot && beat != null) tip.append(line(null, `Spot vs price to beat${est(h.twap_open_src)}`, signed(vsLevel(spot, beat))));
      else if (spot === spot && open != null) tip.append(line(null, f.t < m.start_ms ? 'vs price at period start' : 'since period start', signed(spot - open)));
    } else {
      head('BTC / USD · 60 s TWAP');
      if (tw !== tw) tip.append(line('ink', 'TWAP', 'no data'));
      else tip.append(line(isEst ? 'ink dash' : 'ink', isEst ? 'TWAP, reconstructed' : 'TWAP, recorded', usd(tw, 2)));
      if (spot === spot) tip.append(line(null, 'Spot', usd(spot, 2)));
      if (beat != null) {
        tip.append(line(null, `Price to beat${est(h.twap_open_src)}`, usd(beat, 2)));
        const close = f.t >= m.end_ms ? h.twap_close ?? null : null;
        if (close != null) {
          // The period is over: what counts is the final price, not this moment's.
          tip.append(line(null, `Final price${est(h.twap_close_src)}`, usd(close, 2)));
          // The side these two values give is only as good as they are: where it is not
          // the side the market settled on, the settlement is what counts.
          const side = close >= beat ? 'Up' : 'Down';
          const won = m.winner === 'Up' || m.winner === 'Down' ? m.winner : null;
          const exact = h.twap_open_src === 'stream' && h.twap_close_src === 'stream';
          if (won && won !== side) {
            tip.append(line(null, 'Final vs price to beat', `${exact ? '' : '≈ '}${signed(close - beat)} · settled ${won}`));
            if (!exact) tip.append(el('div', { class: 'tt-note', text: `Too close for reconstructed prices to tell the side: with Polymarket's own values the market settled ${won}.` }));
          } else {
            tip.append(line(null, 'Final vs price to beat', `${signed(close - beat)} · ${side}${exact || won ? '' : ' by this estimate'}`));
          }
        } else if (tw === tw) {
          const diff = vsLevel(tw, beat);
          tip.append(line(null, 'vs price to beat', signed(diff)));
          // A side only while the period runs: before it, nothing is being decided.
          if (f.t >= m.start_ms && f.t < m.end_ms) tip.append(line(null, 'Side', `${diff >= 0 ? 'Up' : 'Down'} as it stands`));
        }
      }
      if (isEst && tw === tw) tip.append(el('div', { class: 'tt-note', text: 'The TWAP stream was not recorded at this time: this value is rebuilt from the recorded spot prices, typically within a few cents, a dollar or more when the price moves fast.' }));
    }
  } else {
    const s = seriesFor(row, f.seg);
    const fmt = (v) => (unit === 'orders' ? num(v) : compact(v) + ' sh');
    if (row.kind === 'trades') {
      head(`${tk} trades in this step`);
      const pre = row.token === 'up' ? 'u' : 'd';
      tip.append(line('buy', 'Takers bought', `${num(d.sum[pre + 'b_n'][k])} · ${compact(d.sum[pre + 'b_sz'][k])} sh`));
      tip.append(line('sell', 'Takers sold', `${num(d.sum[pre + 's_n'][k])} · ${compact(d.sum[pre + 's_sz'][k])} sh`));
    } else {
      head(row.kind === 'level' ? `${tk} at ${cents(tl.level)} · ${rowTitle(row)[1].split(' at this')[0]}` : `${tk} · ${rowTitle(row)[1].split(' · ')[0]}`);
      tip.append(line('buy', 'Buy orders', fmt(s.buy[k])));
      tip.append(line('sell', 'Sell orders', fmt(s.sell[k])));
    }
  }
  tip.hidden = false;
  const tw = tip.offsetWidth, th = tip.offsetHeight;
  let x = hover.x + 16, y = hover.y + 16;
  if (x + tw > tl.W - 4) x = hover.x - tw - 14;
  const scroll = $('#plot-scroll');
  const visBottom = scroll.scrollTop + scroll.clientHeight;
  if (y + th > visBottom - 4) y = Math.max(scroll.scrollTop + 4, hover.y - th - 12);
  tip.style.left = Math.max(4, x) + 'px';
  tip.style.top = y + 'px';
}

// ---- interaction -------------------------------------------------------------------

function hit(x, y) {
  const row = tl.rows.find((r) => y >= r.py && y <= r.py + r.h) || null;
  const seg = segList().find((s) => s.w >= 24 && x >= s.x0 && x <= s.x0 + s.w) || null;
  const zone = seg ? 'plot' : x < GUT_L ? 'left' : x > tl.W - GUT_R ? 'right' : 'gap';
  return { row, seg, zone };
}

function setCursorFrom(x, y, pinned) {
  const h = hit(x, y);
  if (!h.seg || !h.seg.data || !h.seg.data.loaded) return false;
  const t = clamp(tOfX(h.seg, x), h.seg.v0, h.seg.v1 - 1);
  tl.cursor = {
    seg: h.seg.name,
    t,
    pinned,
    rowId: h.row ? h.row.id : tl.cursor?.rowId ?? null,
    price: h.row && h.row.kind === 'book' ? priceOfY(h.row, y) : null,
  };
  return true;
}

function cursorChanged() {
  invalidate();   // the depth profile lives on the main canvas
  emit('focus', focus());
}

function pos(e) {
  const r = overlay.getBoundingClientRect();
  return { x: e.clientX - r.left, y: e.clientY - r.top };
}

function onPointerMove(e) {
  const p = pos(e);
  hover = p;
  if (drag) {
    if (drag.type === 'brush') {
      if (Math.abs(p.x - drag.x0) > 4) brush = { seg: drag.seg, x0: drag.x0, x1: p.x };
      invalidateOverlay();
    } else if (drag.type === 'price') {
      const span = drag.range[1] - drag.range[0];
      const dp = ((p.y - drag.y0) / drag.row.h) * span * (drag.row.token === 'up' ? 1 : -1);
      const lo = clamp(Math.round((drag.range[0] + dp) / 100) * 100, 0, PRICE_SCALE - span);
      tl.priceRange = [lo, lo + span];
      for (const s of segList()) s.cache.clear();
      invalidate();
    }
    return;
  }
  const h = hit(p.x, p.y);
  overlay.style.cursor = h.zone === 'left' && h.row?.kind === 'book' ? 'ns-resize' : h.seg ? 'crosshair' : 'default';
  if (tl.cursor?.pinned) {
    // A pinned moment stays put; the pointer only moves the price guide.
    if (h.row && h.seg) {
      tl.cursor.rowId = h.row.id;
      tl.cursor.price = h.row.kind === 'book' ? priceOfY(h.row, p.y) : null;
    }
    invalidateOverlay();
    return;
  }
  if (setCursorFrom(p.x, p.y, false)) cursorChanged();
  else if (tl.cursor) {
    tl.cursor = null;
    cursorChanged();
  }
}

function onPointerLeave() {
  hover = null;
  if (tl.cursor && !tl.cursor.pinned && !drag) {
    tl.cursor = null;
    cursorChanged();
  } else invalidateOverlay();
}

function onPointerDown(e) {
  if (e.button !== 0) return;
  const p = pos(e);
  const h = hit(p.x, p.y);
  if (h.seg) drag = { type: 'brush', seg: h.seg.name, x0: p.x };
  else if (h.zone === 'left' && h.row?.kind === 'book') drag = { type: 'price', row: h.row, y0: p.y, range: [...tl.priceRange] };
  if (drag) overlay.setPointerCapture(e.pointerId);
  overlay.focus({ preventScroll: true });
}

function onPointerUp(e) {
  if (!drag) return;
  const p = pos(e);
  const d = drag;
  drag = null;
  if (overlay.hasPointerCapture(e.pointerId)) overlay.releasePointerCapture(e.pointerId);
  if (d.type === 'price') {
    setSetting('prices', 'custom');
    return;
  }
  if (brush) {
    const seg = tl.segs[brush.seg];
    const a = clamp(tOfX(seg, Math.min(brush.x0, brush.x1)), seg.v0, seg.v1);
    const b = clamp(tOfX(seg, Math.max(brush.x0, brush.x1)), seg.v0, seg.v1);
    brush = null;
    if (b - a >= MIN_SPAN) zoomTo(seg, a, b);
    invalidateOverlay();
    return;
  }
  // A plain click pins the moment, and in a book also picks the price level.
  const h = hit(p.x, p.y);
  const was = tl.cursor?.pinned ? focus() : null;
  if (!setCursorFrom(p.x, p.y, true)) return;
  const f = focus();
  if (was && f && was.seg === f.seg && was.k === f.k && !(h.row && h.row.kind === 'book')) tl.cursor.pinned = false;
  if (h.row && h.row.kind === 'book') {
    const pr = priceOfY(h.row, p.y);
    if (tl.level !== pr) selectLevel(pr);
  }
  cursorChanged();
}

function zoomTo(seg, a, b) {
  const span = clamp(b - a, MIN_SPAN, seg.d1 - seg.d0);
  seg.v0 = clamp(a, seg.d0, seg.d1 - span);
  seg.v1 = seg.v0 + span;
  seg.cache.clear();
  invalidate();
  loadSoon();
}

function resetZoom(seg) {
  if (seg.name === 'pre') applyPreWindow();
  else {
    seg.v0 = seg.d0;
    seg.v1 = seg.d1;
  }
  seg.cache.clear();
  invalidate();
  loadSoon();
}

function onWheel(e) {
  const p = pos(e);
  const h = hit(p.x, p.y);
  if (!h.seg) return;
  e.preventDefault();
  const dy = e.deltaMode === 1 ? e.deltaY * 30 : e.deltaY;
  const dx = e.deltaMode === 1 ? e.deltaX * 30 : e.deltaX;
  if (e.shiftKey && h.row?.kind === 'book') {
    // Zoom the price axis around the pointer.
    const [lo, hi] = tl.priceRange;
    const span = hi - lo;
    const at = h.row.token === 'up' ? priceOfY(h.row, p.y) : PRICE_SCALE - priceOfY(h.row, p.y);
    const next = clamp(Math.round((span * Math.exp((dy || dx) * 0.002)) / 200) * 200, 600, PRICE_SCALE);
    const frac = (at - lo) / span;
    const nlo = clamp(Math.round((at - frac * next) / 100) * 100, 0, PRICE_SCALE - next);
    tl.priceRange = [nlo, nlo + next];
    for (const s of segList()) s.cache.clear();
    setSetting('prices', next === PRICE_SCALE ? 'full' : 'custom');
    invalidate();
    return;
  }
  const seg = h.seg;
  const span = seg.v1 - seg.v0;
  if (Math.abs(dx) > Math.abs(dy)) {
    const shift = (dx / seg.w) * span;
    zoomTo(seg, seg.v0 + shift, seg.v1 + shift);
    return;
  }
  const t = tOfX(seg, p.x);
  const next = clamp(span * Math.exp(dy * 0.0016), MIN_SPAN, seg.d1 - seg.d0);
  const frac = (t - seg.v0) / span;
  zoomTo(seg, t - frac * next, t - frac * next + next);
}

function onDblClick(e) {
  const p = pos(e);
  const h = hit(p.x, p.y);
  if (h.seg) resetZoom(h.seg);
  else if (h.zone === 'left' && h.row?.kind === 'book') setSetting('prices', 'full');
}

/** Move the selected moment by whole time steps (keyboard, replay). */
export function stepCursor(n) {
  const f = focus();
  if (!f) return false;
  let seg = f.seg, k = f.k + n;
  if (k >= seg.data.loaded && seg.name === 'pre' && tl.segs.live.data?.loaded) {
    seg = tl.segs.live;
    k = 0;
  } else if (k < 0 && seg.name === 'live' && tl.segs.pre.data?.loaded) {
    seg = tl.segs.pre;
    k = seg.data.loaded - 1;
  }
  const moved = k >= 0 && k < seg.data.loaded;
  k = clamp(k, 0, seg.data.loaded - 1);
  const t = seg.data.t0 + k * seg.data.bucket;
  tl.cursor = { seg: seg.name, t, pinned: true, rowId: tl.cursor?.rowId ?? null, price: tl.cursor?.price ?? null };
  // Keep the moment in view.
  if (t < seg.v0 || t >= seg.v1) {
    const span = seg.v1 - seg.v0;
    zoomTo(seg, t - span / 2, t + span / 2);
  }
  cursorChanged();
  return moved;
}

export function unpin() {
  if (!tl.cursor) return;
  tl.cursor = null;
  cursorChanged();
}

function stopPlay() {
  if (!playTimer) return;
  clearInterval(playTimer);
  playTimer = 0;
  emit('play', false);
}

export function togglePlay() {
  if (playTimer) {
    stopPlay();
    return;
  }
  if (!focus()) return;
  // Starting from "now" would have nowhere to go: begin at the left edge instead.
  if (!tl.cursor) {
    const seg = tl.segs.live.data?.loaded ? tl.segs.live : tl.segs.pre;
    tl.cursor = { seg: seg.name, t: seg.v0, pinned: true, rowId: null, price: null };
  }
  playTimer = setInterval(() => {
    if (!stepCursor(1)) stopPlay();
  }, 90);
  emit('play', true);
}

function initSplitter() {
  const sp = $('#splitter');
  const apply = (clientX) => {
    const r = $('#plot-wrap').getBoundingClientRect();
    const pw = tl.W - GUT_L - GUT_R - SPLIT_GAP;
    settings.split = clamp((clientX - r.left - GUT_L - SPLIT_GAP / 2) / pw, 0.12, 0.88);
    layout();
    invalidate();
  };
  sp.addEventListener('pointerdown', (e) => {
    sp.setPointerCapture(e.pointerId);
    sp.classList.add('drag');
    e.preventDefault();
  });
  sp.addEventListener('pointermove', (e) => {
    if (sp.hasPointerCapture(e.pointerId)) apply(e.clientX);
  });
  const done = (e) => {
    if (!sp.hasPointerCapture(e.pointerId)) return;
    sp.releasePointerCapture(e.pointerId);
    sp.classList.remove('drag');
    saveSettings();
    loadAll();
  };
  sp.addEventListener('pointerup', done);
  sp.addEventListener('pointercancel', done);
  sp.addEventListener('dblclick', () => {
    settings.split = 0.42;
    saveSettings();
    layout();
    invalidate();
    loadAll();
  });
  sp.addEventListener('keydown', (e) => {
    if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
    settings.split = clamp(settings.split + (e.key === 'ArrowLeft' ? -0.03 : 0.03), 0.12, 0.88);
    saveSettings();
    layout();
    invalidate();
    loadSoon();
    e.preventDefault();
  });
}

export function initTimeline() {
  plot = $('#plot');
  overlay = $('#overlay');
  pctx = plot.getContext('2d');
  octx = overlay.getContext('2d');
  loadColors();
  overlay.addEventListener('pointermove', onPointerMove);
  overlay.addEventListener('pointerleave', onPointerLeave);
  overlay.addEventListener('pointerdown', onPointerDown);
  overlay.addEventListener('pointerup', onPointerUp);
  overlay.addEventListener('pointercancel', () => { drag = null; brush = null; invalidateOverlay(); });
  overlay.addEventListener('wheel', onWheel, { passive: false });
  overlay.addEventListener('dblclick', onDblClick);
  $('#reset-pre').addEventListener('click', () => resetZoom(tl.segs.pre));
  $('#reset-live').addEventListener('click', () => resetZoom(tl.segs.live));
  initSplitter();
  new ResizeObserver(() => {
    layout();
    invalidate();
    loadSoon();
  }).observe($('#plot-scroll'));
  on('setting', (key) => {
    if (key === 'theme') return;
    if (key === 'preWindow') {
      applyPreWindow();
      loadSoon();
    }
    if (key === 'prices' && settings.prices !== 'custom') applyPricePreset();
    for (const s of segList()) s.cache.clear();
    layout();
    invalidate();
    emit('focus', focus());
  });
  on('theme', () => {
    loadColors();
    invalidate();
  });
  layout();
  invalidate();
}
