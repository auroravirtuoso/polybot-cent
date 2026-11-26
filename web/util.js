// Small shared helpers: DOM, formatting, colour math, persisted settings, event bus.

export const PERIOD_MS = 300_000;
export const PRICE_SCALE = 10_000;

export const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

// ---- DOM ---------------------------------------------------------------------------

export const $ = (sel, root = document) => root.querySelector(sel);

/** Create an element. Text is always set through textContent, never as HTML. */
export function el(tag, attrs = {}, ...children) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === 'class') n.className = v;
    else if (k === 'text') n.textContent = v;
    else if (k === 'style') n.style.cssText = v;
    else if (k.startsWith('on')) n.addEventListener(k.slice(2), v);
    else if (k === 'dataset') Object.assign(n.dataset, v);
    else n.setAttribute(k, v === true ? '' : v);
  }
  for (const c of children.flat()) {
    if (c == null || c === false) continue;
    n.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return n;
}

export function clear(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
  return node;
}

// ---- events ------------------------------------------------------------------------

const listeners = new Map();
export function on(name, fn) {
  if (!listeners.has(name)) listeners.set(name, []);
  listeners.get(name).push(fn);
}
export function emit(name, payload) {
  for (const fn of listeners.get(name) || []) fn(payload);
}

// ---- settings ----------------------------------------------------------------------

const KEY = 'polybot.settings.v1';
const DEFAULTS = {
  split: 0.42,          // fraction of the plot width given to the time before the period
  metric: 'resting',    // resting | placed | cancelled | filled
  unit: 'orders',       // orders | shares
  books: 'both',        // up | down | both
  prices: 'full',       // full | core | auto
  preWindow: 'all',     // all | 6h | 1h | 15m | 5m
  showMid: true,
  showTrades: false,
  showBtc: true,
  showTwap: true,
  theme: 'auto',        // auto | light | dark
  ladderToken: 'up',
  listFilter: 'all',    // all | open | settled
  follow: true,
  periods: 'auto',      // auto | show | hide
};

function loadSettings() {
  try {
    const raw = JSON.parse(localStorage.getItem(KEY) || '{}');
    const out = { ...DEFAULTS };
    for (const k of Object.keys(DEFAULTS)) {
      if (typeof raw[k] === typeof DEFAULTS[k]) out[k] = raw[k];
    }
    out.split = clamp(out.split, 0.12, 0.88);
    return out;
  } catch {
    // Unreadable or blocked storage: start from the defaults.
    return { ...DEFAULTS };
  }
}

export const settings = loadSettings();

export function saveSettings() {
  try {
    localStorage.setItem(KEY, JSON.stringify(settings));
  } catch { /* private mode: settings just do not persist */ }
}

export function setSetting(key, value) {
  if (settings[key] === value) return;
  settings[key] = value;
  saveSettings();
  emit('setting', key);
}

// ---- numbers -----------------------------------------------------------------------

/** 1284 -> "1,284", 12900 -> "12.9K", 4200000 -> "4.2M". */
export function compact(v, digits = 1) {
  if (v == null || !isFinite(v)) return '–';
  const a = Math.abs(v);
  if (a >= 1e9) return trim(v / 1e9, digits) + 'B';
  if (a >= 1e6) return trim(v / 1e6, digits) + 'M';
  if (a >= 1e4) return trim(v / 1e3, digits) + 'K';
  if (a >= 100 || Number.isInteger(v)) return Math.round(v).toLocaleString('en-US');
  return trim(v, a < 10 ? 2 : 1);
}

function trim(v, digits) {
  return v.toFixed(digits).replace(/\.?0+$/, '');
}

/** Full number with thousands separators and up to `d` decimals. */
export function num(v, d = 0) {
  if (v == null || !isFinite(v)) return '–';
  return v.toLocaleString('en-US', { maximumFractionDigits: d });
}

export function usd(v, d = 0) {
  if (v == null || !isFinite(v)) return '–';
  return '$' + v.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
}

/** Price in bp as cents: 5300 -> "53¢", 9990 -> "99.9¢". */
export function cents(bp) {
  if (bp == null || !isFinite(bp)) return '–';
  const c = bp / 100;
  return (Number.isInteger(c) ? c.toString() : c.toFixed(1)) + '¢';
}

/** Price in bp as a decimal: 5300 -> "0.53", 9990 -> "0.999". */
export function price(bp) {
  if (bp == null || !isFinite(bp)) return '–';
  return (bp / PRICE_SCALE).toFixed(bp % 100 === 0 ? 2 : 3);
}

/** "Nice" axis maximum and step for a data maximum. */
export function niceMax(v) {
  if (!(v > 0)) return 1;
  const p = Math.pow(10, Math.floor(Math.log10(v)));
  const m = v / p;
  const step = m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10;
  return step * p;
}

/** Tick values covering [lo, hi] with roughly `count` steps on round numbers. */
export function niceTicks(lo, hi, count = 4) {
  const span = hi - lo;
  if (!(span > 0)) return [lo];
  const raw = span / count;
  const p = Math.pow(10, Math.floor(Math.log10(raw)));
  const m = raw / p;
  const step = (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-6; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return out;
}

// ---- time --------------------------------------------------------------------------

const two = (n) => String(n).padStart(2, '0');

/** Local wall-clock time, "14:05" or "14:05:09" or with milliseconds. */
export function clock(ms, precision = 's') {
  const d = new Date(ms);
  let s = `${two(d.getHours())}:${two(d.getMinutes())}`;
  if (precision !== 'm') s += ':' + two(d.getSeconds());
  if (precision === 'ms') s += '.' + String(d.getMilliseconds()).padStart(3, '0');
  return s;
}

export function dayLabel(ms) {
  return new Date(ms).toLocaleDateString('en-US', { weekday: 'short', month: 'short', day: 'numeric' });
}

/** Start of the local day containing `ms`. */
export function dayStart(ms) {
  const d = new Date(ms);
  d.setHours(0, 0, 0, 0);
  return d.getTime();
}

/** Duration as "23h 52m", "4m 05s", "12s", "350 ms". */
export function duration(ms) {
  const a = Math.abs(ms);
  if (a < 1000) return `${Math.round(a)} ms`;
  const s = Math.floor(a / 1000);
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ${two(s % 60)}s`;
  const h = Math.floor(m / 60);
  if (h < 48) return `${h}h ${two(m % 60)}m`;
  return `${Math.floor(h / 24)}d ${h % 24}h`;
}

/** "m:ss" for the clock inside a period. */
export function mmss(ms) {
  const s = Math.floor(Math.abs(ms) / 1000);
  return `${Math.floor(s / 60)}:${two(s % 60)}`;
}

export function bucketLabel(ms) {
  if (ms < 1000) return `${ms} ms`;
  if (ms < 60_000) return `${ms / 1000} s`;
  if (ms < 3_600_000) return `${ms / 60_000} min`;
  return `${ms / 3_600_000} h`;
}

export function bytes(n) {
  if (!(n >= 0)) return '–';
  if (n < 1e3) return `${n} B`;
  if (n < 1e6) return `${(n / 1e3).toFixed(1)} kB`;
  if (n < 1e9) return `${(n / 1e6).toFixed(1)} MB`;
  return `${(n / 1e9).toFixed(2)} GB`;
}

// ---- colour ------------------------------------------------------------------------

const hex2rgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255);
const lin = (c) => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4));
const gam = (c) => (c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055);

function rgb2oklab([r, g, b]) {
  r = lin(r); g = lin(g); b = lin(b);
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [
    0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
  ];
}

function oklab2rgb([L, a, b]) {
  const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
  const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
  const s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
  return [
    4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
    -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
    -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s,
  ].map((c) => clamp(gam(clamp(c, 0, 1)), 0, 1));
}

/**
 * 256-entry lookup table (packed 0xAABBGGRR for little-endian ImageData) that
 * interpolates the given hex stops in OKLab. Entry 0 is fully transparent.
 */
export function buildLut(stops) {
  const labs = stops.map((h) => rgb2oklab(hex2rgb(h)));
  const lut = new Uint32Array(256);
  for (let i = 1; i < 256; i++) {
    const t = ((i - 1) / 254) * (labs.length - 1);
    const a = Math.min(labs.length - 2, Math.floor(t));
    const f = t - a;
    const lab = [0, 1, 2].map((j) => labs[a][j] + (labs[a + 1][j] - labs[a][j]) * f);
    const [r, g, b] = oklab2rgb(lab).map((c) => Math.round(c * 255));
    lut[i] = (255 << 24) | (b << 16) | (g << 8) | r;
  }
  return lut;
}

/** "#rrggbb" + alpha -> "rgba(...)". */
export function withAlpha(hex, alpha) {
  const [r, g, b] = hex2rgb(hex).map((c) => Math.round(c * 255));
  return `rgba(${r},${g},${b},${alpha})`;
}

/** Read a CSS custom property from the document root. */
export function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}
