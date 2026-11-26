// Start-up, the once-a-second refresh loop, period selection and keyboard shortcuts.

import { $, on, emit, settings, setSetting, dayStart, PERIOD_MS } from './util.js';
import { getJSON } from './api.js';
import { tl, now, initTimeline, setMarket, setRef, liveTwap, tick, stepCursor, unpin, togglePlay, focus, invalidate } from './timeline.js';
import {
  renderList, refreshList, scrollListTo, renderDay, renderRecorder, renderPulse, renderHeader, renderTrades,
  renderQuality, renderExport, initControls, phase, scheduleLadder,
} from './panels.js';

const DAY = 86_400_000;

const app = {
  day: dayStart(Date.now()),   // local day shown in the period list
  list: [],                    // markets of that day, oldest first
  byId: new Map(),
  selected: null,              // market id
  market: null,                // selected market's metadata
  extra: {},                   // question, reference prices, resolution source of the selected market
  header: null,                // latest frames header for the selected market
  pulse: null,
  rev: -1,
  listAt: 0,
  statusAt: 0,
  busy: false,
  refBusy: false,
};

// ---- theme -------------------------------------------------------------------------

function applyTheme() {
  const root = document.documentElement;
  if (settings.theme === 'auto') root.removeAttribute('data-theme');
  else root.dataset.theme = settings.theme;
  $('#theme-btn').title = `Theme: ${settings.theme} (click to change)`;
  emit('theme');
}

/** The period list can be tucked away; by default it is on wide windows only. */
function applyPeriods() {
  const show = settings.periods === 'auto' ? window.innerWidth >= 1180 : settings.periods === 'show';
  document.body.classList.toggle('hide-periods', !show);
}

// ---- period list -------------------------------------------------------------------

async function loadList() {
  const from = app.day, to = app.day + DAY;
  const r = await getJSON(`api/markets?from=${from}&to=${to}`);
  if (from !== app.day) return;
  app.list = r.markets;
  app.byId = new Map(r.markets.map((m) => [m.id, m]));
  app.rev = r.rev;
  app.listAt = Date.now();
  renderDay(app.day, app.day === dayStart(now()));
  renderList(app.list, app.selected);
  // Fresh numbers for the selected market, if it is on this page.
  const m = app.byId.get(app.selected);
  if (m && app.market && !tl.segs.live.tailBusy) adopt(m);
}

function showDay(day, thenSelect) {
  app.day = day;
  renderDay(day, day === dayStart(now()));
  return loadList().then(() => {
    if (thenSelect != null) scrollListTo(thenSelect);
  }).catch(() => {});
}

// ---- selection ---------------------------------------------------------------------

/** Take newer metadata for the selected market and refresh everything that shows it. */
function adopt(m) {
  const prev = app.market;
  app.market = m;
  app.byId.set(m.id, m);
  const idx = app.list.findIndex((x) => x.id === m.id);
  if (idx >= 0) app.list[idx] = m;
  if (!prev || prev.id !== m.id || prev.resolved_ms !== m.resolved_ms || prev.finalized !== m.finalized || prev.created_ms !== m.created_ms) setMarket(m);
  else tl.market = m;
  renderSelected();
}

function hotOf(id) {
  return app.pulse?.hot.find((h) => h.id === id);
}

function renderSelected() {
  const m = app.market;
  const extra = { ...app.extra };
  if (app.pulse?.btc) extra.btc_now = app.pulse.btc[1];
  // The TWAP right now: the recorder's latest tick, or without one (the stream is down
  // or gone) what the chart of the running period has, as a rule reconstructed from spot.
  const tw = app.pulse?.twap ? [app.pulse.twap[1], false] : liveTwap();
  if (tw) [extra.twap_now, extra.twap_now_est] = tw;
  renderHeader(m, extra, m ? hotOf(m.id) : null);
  renderTrades(m);
  renderQuality(m, app.header, extra);
  renderExport(m);
  refreshList(app.list, app.selected);
}

async function select(id, byUser) {
  if (id == null) return;
  if (byUser) {
    const live = app.pulse ? app.pulse.live_id : null;
    setSetting('follow', id === live);
  }
  if (id === app.selected) return;
  app.selected = id;
  app.extra = {};
  app.header = null;
  let m = app.byId.get(id);
  if (!m) {
    try {
      const full = await getJSON(`api/markets/${id}`);
      if (app.selected !== id) return;
      m = toRow(full);
      app.extra = { question: full.question, ...refPrices(full), resolution_source: full.resolution_source };
    } catch {
      app.selected = app.market?.id ?? null;
      return;
    }
  }
  app.market = null;
  adopt(m);
  // Bring the list to the day of this market.
  const day = dayStart(m.start_ms);
  if (day !== app.day) await showDay(day, id);
  else scrollListTo(id);
}

/** Spot and TWAP at both ends of the period, as sent with metadata and with frames (and kept in `tl.ref`). */
function refPrices(o) {
  return {
    btc_open: o.btc_open, btc_close: o.btc_close,
    twap_open: o.twap_open, twap_open_src: o.twap_open_src, twap_close: o.twap_close, twap_close_src: o.twap_close_src,
  };
}

/**
 * The price to beat and the final price come with the chart data, and a chart that is
 * complete - zoomed into a stretch that is over - asks for no more. During the minute
 * after the start and after the end of the period they are asked for directly, until
 * they are there.
 */
async function refreshRef() {
  const m = app.market;
  if (!m || !app.header || app.refBusy) return;
  const t = now();
  const due = (at, v) => t >= at && t < at + 60_000 && v == null;
  if (!due(m.start_ms, app.extra.twap_open) && !due(m.end_ms, app.extra.twap_close)) return;
  app.refBusy = true;
  try {
    const full = await getJSON(`api/markets/${m.id}`);
    if (app.selected !== m.id) return;
    setRef(full, now());
    app.extra = { ...app.extra, ...refPrices(tl.ref) };
    renderSelected();
  } catch { /* asked again in a second */ } finally {
    app.refBusy = false;
  }
}

/** Full metadata (as stored on disk) -> the compact row shape used everywhere. */
function toRow(f) {
  const s = f.stats;
  return {
    id: f.id, start_ms: f.start_ms, end_ms: f.end_ms, created_ms: f.created_ms, first_ts: f.first_ts, last_ts: f.last_ts,
    resolved_ms: f.resolved_ms, winner: f.winner, finalized: f.finalized, events: s.events, adds: s.adds, removes: s.removes,
    fills: s.fills, trades: s.trades, trade_n: s.trade_n, trade_sz: s.trade_sz.map((v) => v / 1e6), notional: s.notional / 1e6,
    gaps: s.gaps, bytes: f.bytes, resolution_source: f.resolution_source,
  };
}

function step(delta) {
  const m = app.market;
  if (!m) return;
  select(m.id + delta * (PERIOD_MS / 1000), true);
}

// ---- refresh loop ------------------------------------------------------------------

async function refresh() {
  if (app.busy) return;
  app.busy = true;
  try {
    const p = await getJSON('api/pulse');
    app.pulse = p;
    tl.offset = p.now - Date.now();
    renderPulse(p);
    const today = dayStart(p.now);
    // New or settled markets change the list; numbers of open markets are refreshed
    // every 15 s, which is plenty for a list.
    if (p.rev !== app.rev || Date.now() - app.listAt > 15_000) await loadList().catch(() => {});
    if (Date.now() - app.statusAt > 30_000) {
      app.statusAt = Date.now();
      getJSON('api/status').then(renderRecorder).catch(() => {});
    }
    if (settings.follow && p.live_known && p.live_id !== app.selected) {
      if (app.day !== today) app.day = today;
      await select(p.live_id, false);
    } else if (app.selected == null) {
      // First load without a live market: show the most recent one we have.
      const fallback = p.live_known ? p.live_id : [...p.hot].reverse().find((h) => h.events > 0)?.id ?? app.list[app.list.length - 1]?.id;
      if (fallback != null) await select(fallback, false);
    }
    tick();
    refreshRef();
    if (app.market) {
      renderSelected();
    }
  } catch (e) {
    renderPulse(null, e);
  } finally {
    app.busy = false;
  }
}

// ---- wiring ------------------------------------------------------------------------

function init() {
  applyTheme();
  applyPeriods();
  window.addEventListener('resize', applyPeriods);
  $('#periods-btn').addEventListener('click', () => {
    setSetting('periods', document.body.classList.contains('hide-periods') ? 'show' : 'hide');
    applyPeriods();
  });
  initControls();
  initTimeline();
  renderHeader(null);

  on('select', (id) => select(id, true));
  on('header', (h) => {
    // Each data response carries the market's latest counters; the reference prices
    // are the newest the timeline has, whichever request brought them.
    if (h.id !== app.selected) return;
    app.header = h;
    app.extra = { ...app.extra, question: h.question, ...refPrices(tl.ref), resolution_source: h.meta.resolution_source };
    adopt(h.meta);
  });
  on('setting', (key) => {
    if (key === 'theme') applyTheme();
    if (key === 'listFilter') renderList(app.list, app.selected);
    if (key === 'follow' && settings.follow && app.pulse?.live_known) select(app.pulse.live_id, false);
  });

  $('#theme-btn').addEventListener('click', () => setSetting('theme', { auto: 'dark', dark: 'light', light: 'auto' }[settings.theme]));
  $('#help-btn').addEventListener('click', () => $('#help').showModal());
  $('#prev-market').addEventListener('click', () => step(-1));
  $('#next-market').addEventListener('click', () => step(1));
  $('#day-prev').addEventListener('click', () => showDay(app.day - DAY));
  $('#day-next').addEventListener('click', () => showDay(app.day + DAY));
  $('#day-label').addEventListener('click', () => {
    setSetting('follow', true);
    showDay(dayStart(now()), app.pulse?.live_id);
    if (app.pulse?.live_known) select(app.pulse.live_id, false);
  });
  $('#play-btn').addEventListener('click', togglePlay);

  document.addEventListener('keydown', (e) => {
    const t = e.target;
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (t instanceof HTMLInputElement || t instanceof HTMLSelectElement || t instanceof HTMLTextAreaElement || $('#help').open) return;
    if (t.closest && t.closest('#splitter')) return;
    switch (e.key) {
      case 'ArrowLeft': stepCursor(e.shiftKey ? -10 : -1); break;
      case 'ArrowRight': stepCursor(e.shiftKey ? 10 : 1); break;
      case 'Escape': unpin(); break;
      case ' ': if (t instanceof HTMLButtonElement) return; togglePlay(); break;
      case '[': step(-1); break;
      case ']': step(1); break;
      case 'l': case 'L': setSetting('follow', !settings.follow); break;
      default: return;
    }
    e.preventDefault();
  });

  // Countdowns in the list and header tick with the clock, not with the network.
  setInterval(() => {
    refreshList(app.list, app.selected);
    if (focus()?.auto) scheduleLadder();
  }, 1000);
  refresh();
  setInterval(refresh, 1000);
  window.addEventListener('focus', invalidate);
  void phase;
}

init();
