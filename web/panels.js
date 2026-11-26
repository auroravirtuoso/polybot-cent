// Everything around the timeline: period list, market header, order-book ladder,
// price-level card, trade table, recording notes and the export menu.

import { $, el, clear, on, emit, settings, setSetting, clamp, compact, num, usd, cents, clock, dayLabel, duration, mmss, bytes, PRICE_SCALE } from './util.js';
import { tl, now, focus, bookAt, levelAt, selectLevel, liveTwap } from './timeline.js';

// ---- market state ------------------------------------------------------------------

/** One of: upcoming, live, settling, settled. */
export function phase(m, t = now()) {
  if (m.resolved_ms || m.finalized) return 'settled';
  if (t < m.start_ms) return 'upcoming';
  if (t < m.end_ms) return 'live';
  return 'settling';
}

function outcome(m) {
  if (m.winner === 'Up') return '▲ Up';
  if (m.winner === 'Down') return '▼ Down';
  return 'ended';
}

function stateText(m) {
  const t = now();
  switch (phase(m, t)) {
    case 'upcoming': return `in ${duration(m.start_ms - t)}`;
    case 'live': return `${mmss(m.end_ms - t)} left`;
    case 'settling': return 'settling…';
    default: return outcome(m);
  }
}

const periodTimes = (m) => `${clock(m.start_ms, 'm')} – ${clock(m.end_ms, 'm')}`;

// ---- period list -------------------------------------------------------------------

let listEls = new Map();   // id -> { row, state, stats }

export function renderList(markets, selected) {
  const box = $('#period-list');
  const keepScroll = box.scrollTop;
  clear(box);
  listEls = new Map();
  const filter = settings.listFilter;
  const shown = markets.filter((m) => {
    const p = phase(m);
    return filter === 'all' || (filter === 'settled' ? p === 'settled' : p !== 'settled');
  });
  if (!shown.length) {
    box.append(el('div', { class: 'period-empty', text: markets.length ? 'No periods match this filter.' : 'Nothing recorded on this day.' }));
    return;
  }
  for (const m of shown) {
    const state = el('span', { class: 'p-state' });
    const stats = el('span', { class: 'p-stats' });
    const row = el('div', { class: 'period', role: 'option', tabindex: '-1', dataset: { id: m.id }, onclick: () => emit('select', m.id) },
      el('span', { class: 'p-time', text: periodTimes(m) }), state, stats);
    listEls.set(m.id, { row, state, stats });
    box.append(row);
  }
  refreshList(markets, selected);
  box.scrollTop = keepScroll;
}

/** Update the texts that change with time without rebuilding the list. */
export function refreshList(markets, selected) {
  for (const m of markets) {
    const e = listEls.get(m.id);
    if (!e) continue;
    const p = phase(m);
    e.row.className = `period ${p}${m.id === selected ? ' sel' : ''}`;
    e.row.setAttribute('aria-selected', m.id === selected ? 'true' : 'false');
    e.state.textContent = stateText(m);
    let s;
    if (!m.events) s = p === 'upcoming' ? 'no orders yet' : 'not recorded';
    else {
      s = `${compact(m.adds)} orders`;
      if (m.trades) s += ` · ${compact(m.trades)} trades · ${usd(m.notional)}`;
    }
    e.stats.textContent = s;
  }
}

export function scrollListTo(id) {
  const e = listEls.get(id);
  if (!e) return;
  const box = $('#period-list');
  const top = e.row.offsetTop - box.offsetTop;
  if (top < box.scrollTop + 40 || top > box.scrollTop + box.clientHeight - 80) box.scrollTop = Math.max(0, top - box.clientHeight / 3);
}

export function renderDay(day, isToday) {
  $('#day-label').textContent = isToday ? `Today, ${new Date(day).toLocaleDateString('en-US', { month: 'short', day: 'numeric' })}` : dayLabel(day);
}

export function renderRecorder(status) {
  const box = clear($('#recorder-foot'));
  if (!status) return;
  const m = status.markets;
  box.append(
    el('div', { text: `${num(m.active)} markets open · ${num(m.archived)} finished` }),
    el('div', { text: `${bytes(status.disk_bytes)} on disk · kept ${status.config.retention_days ? status.config.retention_days + ' days' : 'forever'}` }),
  );
}

// ---- top bar -----------------------------------------------------------------------

let partialSince = 0;

export function renderPulse(p, error) {
  const chip = $('#feed-chip');
  const text = $('#feed-text');
  if (error || !p) {
    chip.className = 'chip bad';
    text.textContent = '✕ Dashboard server unreachable';
    return;
  }
  const f = p.feed;
  const silent = p.now - f.last_rx_ms;
  // Connections are replaced routinely when they run slow; only a lasting shortfall
  // is worth a warning.
  if (f.connected < f.shards) partialSince = partialSince || p.now;
  else partialSince = 0;
  const rate = `${num(f.fps)} msg/s${f.lag_ms != null ? ` · ${num(Math.max(0, f.lag_ms))} ms behind` : ''}`;
  if (f.connected === 0) {
    chip.className = 'chip bad';
    text.textContent = '✕ Feed disconnected · reconnecting';
  } else if (silent > 15_000 || (partialSince && p.now - partialSince > 10_000)) {
    chip.className = 'chip warn';
    text.textContent = `! ${f.connected} of ${f.shards} feed connections · ${rate}`;
  } else {
    chip.className = 'chip ok';
    text.textContent = `✓ Recording · ${rate}`;
  }
  $('#btc-text').textContent = p.btc ? usd(p.btc[1], 2) : 'no price';
  // Without a tick of the recorder's own (the TWAP stream is down or gone), the value
  // the chart of the running period has: as a rule one reconstructed from spot.
  const tw = p.twap ? [p.twap[1], false] : liveTwap();
  $('#twap-text').textContent = tw ? `${tw[1] ? '≈ ' : ''}${usd(tw[0], 2)}` : 'no price';
  $('#clock-text').textContent = clock(p.now);
}

// ---- market header -----------------------------------------------------------------

function tile(label, value, note, cls = '', title = null) {
  return el('div', { class: `tile ${cls}`, title }, el('div', { class: 't-label', text: label }), el('div', { class: 't-value', text: value }), el('div', { class: 't-note', text: note || ' ' }));
}

export function renderHeader(m, extra, hot) {
  const title = $('#market-title');
  const sub = $('#market-sub');
  const chips = clear($('#market-chips'));
  const tiles = clear($('#tiles'));
  if (!m) {
    title.textContent = 'No period selected';
    sub.textContent = '';
    return;
  }
  title.textContent = `${dayLabel(m.start_ms)} · ${periodTimes(m)}`;
  sub.textContent = extra?.question || '';
  const p = phase(m);
  const label = { upcoming: `Starts ${stateText(m)}`, live: `Live · ${stateText(m)}`, settling: 'Period over · settling', settled: m.winner === 'Up' || m.winner === 'Down' ? `${outcome(m)} won` : 'Ended' }[p];
  chips.append(el('span', { class: `chip strong ${p === 'live' ? 'ok' : ''}` }, p === 'live' ? el('span', { class: 'dot' }) : null, label));

  const cancelled = Math.max(0, m.removes - m.fills);
  tiles.append(
    tile('Orders placed', compact(m.adds), m.first_ts ? `recorded since ${clock(m.first_ts, 'm')}` : 'not recorded yet'),
    tile('Orders cancelled', compact(cancelled), m.adds ? `${Math.round((cancelled / m.adds) * 100)}% of those placed` : ''),
    tile('Fills', compact(m.fills), `${num(m.trades)} trades`, 'opt1'),
    tile('Traded', usd(m.notional), `${compact(m.trade_sz.reduce((a, b) => a + b, 0))} shares`),
  );
  // Price of Up: from the live book while the market is open.
  if (hot && hot.bb != null && hot.ba != null && p !== 'settled') {
    tiles.append(tile('Up price now', cents((hot.bb + hot.ba) / 2), `Down ${cents(PRICE_SCALE - (hot.bb + hot.ba) / 2)}`));
  } else if (p === 'settled') {
    tiles.append(tile('Result', m.winner === 'Up' || m.winner === 'Down' ? `${outcome(m)}` : 'Unknown', m.resolved_ms ? `settled ${clock(m.resolved_ms)} · ${duration(m.resolved_ms - m.end_ms)} after the end` : ''));
  } else {
    tiles.append(tile('Up price now', '–', 'no two-sided book'));
  }
  // What decides the market: the 60 s TWAP against its value at the start. A live
  // value only means something while the period runs; after it, only the final one.
  const beat = extra?.twap_open, finalPx = extra?.twap_close;
  const twap = finalPx ?? (p === 'live' ? extra?.twap_now : null);
  const open = extra?.btc_open, close = extra?.btc_close, live = extra?.btc_now;
  const about = ' Estimated: reconstructed from recorded spot prices, typically within a few cents, a dollar or more when the price moves fast.';
  if (beat != null && p !== 'upcoming' && (twap != null || p !== 'live')) {
    const exact = extra.twap_open_src === 'stream' && (finalPx != null ? extra.twap_close_src === 'stream' : !extra.twap_now_est);
    const d = twap != null ? twap - beat : null;
    // The side the two values give is only as good as they are: where it is not the
    // side the market settled on, the settlement is what counts.
    const won = finalPx != null && (m.winner === 'Up' || m.winner === 'Down') ? m.winner : null;
    const side = d == null ? null : d >= 0 ? 'Up' : 'Down';
    const split = won != null && won !== side;
    const est = (is) => (is ? ' (estimated)' : '');
    let cur;
    if (twap == null) cur = now() - m.end_ms < 20_000 ? 'the final price arrives a few seconds after the end' : 'no final price';
    else if (finalPx == null) cur = `60 s TWAP now ${usd(twap, 2)}${est(extra.twap_now_est)}: ${side} as it stands`;
    else {
      cur = `final price ${usd(twap, 2)}${est(extra.twap_close_src === 'estimate')}`;
      if (split) cur += `${exact ? '' : ': too close for reconstructed prices to tell the side'}. The market settled ${won}`;
      else cur += `: ${side}${exact || won ? '' : ' by this estimate'}`;
    }
    // The tile is narrow: "≈" marks an estimate, and the tooltip has the exact numbers
    // and what "estimated" means.
    tiles.append(tile(
      'TWAP vs to beat', d == null ? '–' : `${exact ? '' : '≈ '}${split ? '±' : d >= 0 ? '+' : '−'}${usd(Math.abs(d), 2)}`,
      split ? `settled ${outcome(m)}` : `${usd(beat)} → ${usd(twap)}`, '',
      `Price to beat ${usd(beat, 2)}${est(extra.twap_open_src === 'estimate')}, ${cur}.${exact ? '' : about}`,
    ));
  } else if (beat == null && p === 'live' && extra?.twap_now != null && now() - m.start_ms < 20_000) {
    // The price to beat is the TWAP tick stamped with the start; it is a few seconds behind.
    tiles.append(tile('TWAP vs to beat', '–', 'waiting for the price to beat', '', `60 s TWAP now ${usd(extra.twap_now, 2)}. The price to beat is its value at the start of the period, which arrives a few seconds later.`));
  } else if (open != null && (close != null || live != null) && p !== 'upcoming') {
    const cur = close ?? live;
    const d = cur - open;
    tiles.append(tile(close != null ? 'BTC over the period' : 'BTC since the start', `${d >= 0 ? '+' : '−'}${usd(Math.abs(d), 2)}`, `${usd(open)} → ${usd(cur)}`));
  } else {
    tiles.append(tile('BTC', live != null ? usd(live, 2) : '–', p === 'upcoming' ? 'period has not started' : 'no reference price recorded'));
  }
  const cov = coverage(m);
  tiles.append(tile(cov.label, cov.short, cov.note, 'opt2'));
}

/** How much of a market's life was recorded, worded for a stat tile. */
function coverage(m) {
  if (!m.first_ts) return { label: 'Recording', short: 'None', note: 'no data yet', full: false };
  const born = m.created_ms ?? m.start_ms - 24 * 3600e3;
  const late = m.first_ts - born;
  if (late < 120_000) {
    const note = m.gaps ? `${m.gaps} short interruption${m.gaps > 1 ? 's' : ''}` : 'from creation, no gaps';
    return { label: 'Recording', short: 'Complete', note, full: true };
  }
  const before = m.start_ms - m.first_ts;
  if (before > 0) return { label: 'Recorded from', short: `−${duration(before).replace(/ \d+s$/, '')}`, note: 'before the period; not earlier', full: false };
  return { label: 'Recording', short: 'Partial', note: `began ${mmss(-before)} into the period`, full: false };
}

// ---- ladder ------------------------------------------------------------------------

let ladderRows = [];
let ladderKey = '';
let ladderRaf = 0;

export function scheduleLadder() {
  if (!ladderRaf) ladderRaf = requestAnimationFrame(() => { ladderRaf = 0; renderLadder(); renderLevel(); });
}

function ladderRow() {
  const bBar = el('span', { class: 'bar' }), sBar = el('span', { class: 'bar' });
  const bVal = el('span', { class: 'v' }), sVal = el('span', { class: 'v' });
  const px = el('span', { class: 'px' });
  const row = el('div', { class: 'lrow', role: 'row' }, el('span', { class: 'cell b', role: 'cell' }, bBar, bVal), px, el('span', { class: 'cell s', role: 'cell' }, sBar, sVal));
  row.addEventListener('click', () => {
    if (row.dataset.price) selectLevel(+row.dataset.price);
  });
  return { row, bBar, sBar, bVal, sVal, px };
}

function setValue(node, primary, secondary) {
  clear(node);
  if (primary == null) return;
  node.append(primary, el('small', { text: secondary }));
}

function renderLadder() {
  const f = focus();
  const box = $('#ladder');
  const when = $('#ladder-when');
  const foot = $('#ladder-foot');
  const token = settings.ladderToken;
  $('#ladder-title').textContent = `${token === 'up' ? 'UP' : 'DOWN'} order book`;
  if (!f || !tl.market) {
    clear(box).append(el('div', { class: 'ladder-empty', text: 'No data for this moment.' }));
    ladderRows = [];
    when.textContent = '';
    foot.textContent = '';
    return;
  }
  const m = tl.market;
  const rel = f.t < m.start_ms ? `${duration(m.start_ms - f.t)} before the period` : f.t < m.end_ms ? `${mmss(f.t - m.start_ms)} into the period` : `${mmss(f.t - m.end_ms)} after the end`;
  when.textContent = `${f.auto ? (phase(m) === 'settled' ? 'At the close' : 'Latest') : f.pinned ? 'Pinned' : 'Pointer'} · ${clock(f.t)} · ${rel}`;

  if (f.d.sum.obs[f.k] < 0.5) {
    // Nothing was recorded here; the last known book would only mislead.
    clear(box).append(el('div', { class: 'ladder-empty', text: 'Not recorded at this moment.' }));
    ladderRows = [];
    foot.textContent = '';
    return;
  }

  // One row per price; a price carries buy orders or sell orders (rarely both).
  const flowIdx = { placed: 0, cancelled: 2, filled: 4 }[settings.metric];
  const byPrice = new Map();
  for (const e of bookAt(f, token)) {
    let r = byPrice.get(e.price);
    if (!r) byPrice.set(e.price, (r = { price: e.price, buy: null, sell: null }));
    const cnt = flowIdx == null ? e.cnt : e.flow ? e.flow[flowIdx] : 0;
    const size = flowIdx == null ? e.size : e.flow ? e.flow[flowIdx + 1] : 0;
    if (cnt || size) r[e.side === 0 ? 'buy' : 'sell'] = { cnt, size, resting: e.size };
  }
  const list = [...byPrice.values()].filter((r) => r.buy || r.sell).sort((a, b) => b.price - a.price);
  const orders = settings.unit === 'orders';
  const val = (x) => (orders ? x.cnt : x.size);
  let max = 0;
  for (const r of list) max = Math.max(max, r.buy ? val(r.buy) : 0, r.sell ? val(r.sell) : 0);
  const scale = (v) => (max ? Math.max(3, Math.sqrt(v / max) * 100) : 0);

  // Where the spread goes: between the lowest sell and the highest buy.
  const bestBid = list.filter((r) => r.buy && flowIdx == null).map((r) => r.price)[0];
  const asks = list.filter((r) => r.sell && flowIdx == null).map((r) => r.price);
  const bestAsk = asks[asks.length - 1];
  const items = [];
  let gapDone = false;
  for (const r of list) {
    if (!gapDone && flowIdx == null && bestBid != null && bestAsk != null && r.price <= bestBid) {
      items.push({ gap: `spread ${cents(bestAsk - bestBid)} · mid ${cents((bestAsk + bestBid) / 2)}` });
      gapDone = true;
    }
    items.push(r);
  }
  if (!list.length) {
    clear(box).append(el('div', { class: 'ladder-empty', text: flowIdx == null ? 'The book is empty at this moment.' : `Nothing was ${settings.metric} in this step.` }));
    ladderRows = [];
    foot.textContent = '';
    return;
  }
  if (!ladderRows.length) clear(box);
  while (ladderRows.length < items.length) {
    const r = ladderRow();
    ladderRows.push(r);
    box.append(r.row);
  }
  ladderRows.forEach((r, i) => {
    const it = items[i];
    r.row.hidden = !it;
    if (!it) return;
    if (it.gap) {
      r.row.className = 'lrow gap';
      r.row.dataset.price = '';
      r.px.textContent = it.gap;
      r.bBar.style.width = r.sBar.style.width = '0';
      setValue(r.bVal, null);
      setValue(r.sVal, null);
      return;
    }
    r.row.className = `lrow${it.price === tl.level ? ' sel' : ''}`;
    r.row.dataset.price = it.price;
    r.px.textContent = cents(it.price);
    for (const [side, bar, v] of [['buy', r.bBar, r.bVal], ['sell', r.sBar, r.sVal]]) {
      const x = it[side];
      bar.style.width = x ? scale(val(x)) + '%' : '0';
      if (!x) setValue(v, null);
      else setValue(v, orders ? num(x.cnt) : compact(x.size), orders ? `${compact(x.size)} sh` : `${num(x.cnt)} ord`);
    }
  });

  // Centre the spread when the book moved (but never fight the user's scrolling).
  const key = `${token}:${tl.market.id}:${bestBid}:${bestAsk}`;
  if (key !== ladderKey && !box.matches(':hover')) {
    ladderKey = key;
    const gi = items.findIndex((it) => it.gap);
    if (gi >= 0) box.scrollTop = Math.max(0, gi * 18 - box.clientHeight / 2);
  }
  const sum = (side) => list.reduce((a, r) => (r[side] ? [a[0] + r[side].cnt, a[1] + r[side].size] : a), [0, 0]);
  const [bc, bs] = sum('buy'), [sc, ss] = sum('sell');
  const verb = flowIdx == null ? 'resting' : settings.metric;
  foot.textContent = `${verb}: buy ${num(bc)} orders · ${compact(bs)} sh — sell ${num(sc)} orders · ${compact(ss)} sh`;
}

// ---- selected price level ----------------------------------------------------------

function renderLevel() {
  const card = $('#level-card');
  const p = tl.level;
  const f = focus();
  card.hidden = p == null;
  if (p == null) return;
  $('#level-title').textContent = `Price level ${cents(p)}`;
  const body = clear($('#level-body'));
  if (!f) return;
  const v = levelAt(f, p);
  const row = (name, cls, x) => el('tr', {}, el('td', {}, el('span', { class: `key ${cls}` }), name), el('td', { text: num(x[0]) }), el('td', { text: compact(x[1]) }));
  body.append(
    el('table', { class: 'kv' },
      el('thead', {}, el('tr', {}, el('th', { text: `Resting at ${clock(f.t)}` }), el('th', { text: 'Orders' }), el('th', { text: 'Shares' }))),
      el('tbody', {},
        row('UP buy orders', 'buy', v.up.buy), row('UP sell orders', 'sell', v.up.sell),
        row('DOWN buy orders', 'buy', v.down.buy), row('DOWN sell orders', 'sell', v.down.sell))),
    el('div', { class: 'lv-note', text: `The charts at the bottom of the timeline follow this price from beginning to end. DOWN at ${cents(p)} is the same liquidity as UP at ${cents(PRICE_SCALE - p)}.` }),
  );
}

// ---- trades and recording notes ----------------------------------------------------

export function renderTrades(m) {
  const box = clear($('#trade-table'));
  if (!m) return;
  const names = [['UP bought', 'buy'], ['UP sold', 'sell'], ['DOWN bought', 'buy'], ['DOWN sold', 'sell']];
  const body = el('tbody', {});
  names.forEach(([name, cls], i) => body.append(el('tr', {}, el('td', {}, el('span', { class: `key ${cls}` }), name), el('td', { text: num(m.trade_n[i]) }), el('td', { text: compact(m.trade_sz[i]) }))));
  body.append(el('tr', {}, el('td', { text: 'All trades' }), el('td', { text: num(m.trades) }), el('td', { text: usd(m.notional) })));
  box.append(el('table', { class: 'kv' }, el('thead', {}, el('tr', {}, el('th', { text: 'By the taker' }), el('th', { text: 'Trades' }), el('th', { text: 'Shares' }))), body));
}

export function renderQuality(m, h, extra) {
  const box = clear($('#quality'));
  if (!m) return;
  const p = (...parts) => box.append(el('p', {}, ...parts));
  // What the market resolves on, as Polymarket declares it.
  const src = extra?.resolution_source ?? m.resolution_source;
  const resolves = () => {
    if (!src) return;
    if (src.includes('twap-60s')) p('Resolves on ', el('b', { text: 'Chainlink BTC/USD 60 s TWAP' }), ': Up if the TWAP at the end is at or above the TWAP at the start.');
    else p(el('span', { class: 'q-warn' }, el('b', { text: '! Does not resolve on the 60 s TWAP' }), ` but on ${src}: the TWAP chart does not describe the outcome of this market.`));
  };
  if (!m.first_ts) {
    p('Nothing has been recorded for this period yet.');
    resolves();
    return;
  }
  const cov = coverage(m);
  const born = m.created_ms ?? null;
  if (cov.full) p('Recorded ', el('b', { text: 'from the moment the market was created' }), born ? ` (${dayLabel(born)} ${clock(born, 'm')}).` : '.');
  else p(el('span', { class: 'q-warn' }, 'Recording began ', el('b', { text: `${dayLabel(m.first_ts)} ${clock(m.first_ts)}` }), born ? `, ${duration(m.first_ts - born)} after the market was created.` : '.'), ' Earlier activity is missing; liquidity already resting then counts as one order per price until it turns over.');
  if (m.gaps) p(el('b', { text: `${m.gaps}` }), ` feed interruption${m.gaps > 1 ? 's' : ''} — shaded on the timeline.`);
  const est = h?.est;
  if (est) {
    const all = est.exact + est.base + est.fifo;
    if (all > 0) p(el('b', { text: `${((est.exact / all) * 100).toFixed(1)}%` }), ` of ${compact(all)} cancellations matched a known order exactly — the basis of the order counts.`);
  }
  p(`${num(m.events)} events · ${bytes(m.bytes)} ${m.finalized ? 'compressed on disk' : 'so far'}.`);
  resolves();
}

let exportKey = '';

export function renderExport(m) {
  const box = $('#export-body');
  // Rebuild only when the links would change, so an open menu stays put.
  const key = m ? `${m.id}:${tl.segs.live.data?.key}:${tl.segs.pre.data?.key}` : '';
  if (key === exportKey) return;
  exportKey = key;
  clear(box);
  if (!m) return;
  const link = (title, note, href) => el('a', { href, download: '' }, title, el('small', { text: note }));
  const base = `api/markets/${m.id}/export.csv`;
  box.append(link('Every event (CSV)', 'each order placed, cancelled or filled, and each trade', `${base}?kind=events`));
  for (const [seg, name] of [[tl.segs.live, 'the period'], [tl.segs.pre, 'before the period']]) {
    const d = seg.data;
    if (!d) continue;
    const q = `t0=${d.t0}&t1=${d.t1}&bucket=${d.bucket}`;
    box.append(
      link(`Book by price — ${name}`, `orders and shares at every price, per step, Up and Down · as shown`, `${base}?kind=levels&${q}`),
      link(`Totals per step — ${name}`, `depth, order flow, trades, BTC spot and 60 s TWAP · as shown`, `${base}?kind=summary&${q}`),
    );
  }
}

// ---- controls ----------------------------------------------------------------------

const SEG_CTLS = { 'ctl-metric': 'metric', 'ctl-unit': 'unit', 'ctl-books': 'books', 'ctl-prices': 'prices', 'ctl-pre': 'preWindow', 'ctl-ladder': 'ladderToken', 'list-filter': 'listFilter' };
const CHECKS = { 'ctl-mid': 'showMid', 'ctl-trades': 'showTrades', 'ctl-btc': 'showBtc', 'ctl-twap': 'showTwap', 'follow-live': 'follow' };

function syncControls() {
  for (const [id, key] of Object.entries(SEG_CTLS)) {
    for (const b of $('#' + id).querySelectorAll('button')) b.setAttribute('aria-pressed', String(b.dataset.v === settings[key]));
  }
  for (const [id, key] of Object.entries(CHECKS)) $('#' + id).checked = settings[key];
}

export function initControls() {
  for (const [id, key] of Object.entries(SEG_CTLS)) {
    $('#' + id).addEventListener('click', (e) => {
      const b = e.target.closest('button');
      if (b) setSetting(key, b.dataset.v);
    });
  }
  for (const [id, key] of Object.entries(CHECKS)) $('#' + id).addEventListener('change', (e) => setSetting(key, e.target.checked));
  on('setting', syncControls);
  syncControls();
  $('#level-clear').addEventListener('click', () => selectLevel(tl.level));
  on('focus', scheduleLadder);
  on('level', scheduleLadder);
  on('setting', scheduleLadder);
  on('play', (playing) => {
    const b = $('#play-btn');
    b.textContent = playing ? '❚❚ Pause' : '▶ Replay';
    b.classList.toggle('on', playing);
  });
  // Close the export menu when clicking elsewhere.
  document.addEventListener('click', (e) => {
    const menu = $('#export-menu');
    if (menu.open && !menu.contains(e.target)) menu.open = false;
  });
  void clamp;
}
