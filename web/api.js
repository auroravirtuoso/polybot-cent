// Server API: JSON endpoints and the binary "frames" format.

export async function getJSON(url, signal) {
  const r = await fetch(url, { cache: 'no-store', signal });
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try {
      const j = await r.json();
      if (j && j.error) msg = j.error;
    } catch { /* not JSON */ }
    throw new Error(msg);
  }
  return r.json();
}

/** Index of a per-level series: [size, cnt, add_n, add_sz, can_n, can_sz, fill_n, fill_sz]. */
export function metricIndex(metric, unit) {
  const orders = unit === 'orders';
  switch (metric) {
    case 'placed': return orders ? 2 : 3;
    case 'cancelled': return orders ? 4 : 5;
    case 'filled': return orders ? 6 : 7;
    default: return orders ? 1 : 0;
  }
}

/**
 * Fetch and decode bucketed statistics for one market.
 *
 * Wire format: [u32 LE header length][JSON header][little-endian 4-byte values].
 * Values, in order: summary series, per-track series (size, cnt, then six flow
 * series when the header says so), trades (dt i32, price i32, flags i32, size f32),
 * then the price series the header announces: BTC spot, the recorded 60 s TWAP, and
 * the TWAP reconstructed from spot for the steps that have no recorded value.
 */
export async function getFrames(id, t0, t1, bucket, since, signal) {
  let url = `api/markets/${id}/frames?t0=${t0}&t1=${t1}&bucket=${bucket}`;
  if (since != null) url += `&since=${since}`;
  const r = await fetch(url, { cache: 'no-store', signal });
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try { msg = (await r.json()).error || msg; } catch { /* keep status text */ }
    throw new Error(msg);
  }
  const buf = await r.arrayBuffer();
  const hl = new DataView(buf).getUint32(0, true);
  const h = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hl)));
  const base = 4 + hl;
  const words = (buf.byteLength - base) >> 2;
  const f32 = new Float32Array(buf, base, words);
  const i32 = new Int32Array(buf, base, words);
  const n = h.n;
  let p = 0;
  const take = () => { const a = f32.subarray(p, p + n); p += n; return a; };
  const sum = {};
  for (const name of h.fields) sum[name] = take();
  const tracks = h.tracks.map(([side, price, hasFlow]) => {
    const arr = [take(), take()];
    if (hasFlow) for (let i = 0; i < 6; i++) arr.push(take());
    return { side, price, arr };
  });
  const m = h.ntrades;
  const trades = new Array(m);
  for (let i = 0; i < m; i++) {
    trades[i] = { ts: h.t0 + i32[p + i], price: i32[p + m + i], flags: i32[p + 2 * m + i], size: f32[p + 3 * m + i] };
  }
  p += 4 * m;
  const btc = h.btc ? take() : null;
  const twap = h.twap ? take() : null;
  const twapEst = h.twap_est ? take() : null;
  return { h, sum, tracks, trades, btc, twap, twapEst };
}

const trackKey = (side, price) => side * 65536 + price;

/**
 * All data of one time segment at one resolution. Created from a full response and
 * kept up to date by merging tail responses (`since=`) into it.
 */
export class SegData {
  constructor(fr, t0, bucket, n) {
    this.t0 = t0;
    this.bucket = bucket;
    this.n = n;
    this.fields = fr.h.fields;
    this.sum = {};
    for (const name of this.fields) this.sum[name] = new Float32Array(n);
    for (const name of ['bb', 'ba', 'tr_px']) this.sum[name].fill(NaN);
    this.tracks = new Map();
    this.trackList = [];
    this.trades = [];
    this.btc = new Float32Array(n).fill(NaN);
    this.hasBtc = false;
    this.twap = new Float32Array(n).fill(NaN);
    this.twapEst = new Float32Array(n).fill(NaN);
    this.hasTwap = false;
    this.hasTwapEst = false;
    this.gaps = [];
    this.ticks = [];
    this.loaded = 0;
    this.version = 0;
    this.hasFine = false;
    this.merge(fr);
  }

  get t1() {
    return this.t0 + this.n * this.bucket;
  }

  /** Fold a (full or tail) response into this segment. */
  merge(fr) {
    const h = fr.h;
    const off = Math.round((h.t0 - this.t0) / this.bucket);
    const len = Math.max(0, Math.min(h.n, this.n - off));
    if (off < 0 || off > this.n) return;
    for (const name of this.fields) {
      const src = fr.sum[name];
      if (src) this.sum[name].set(src.subarray(0, len), off);
    }
    const seen = new Set();
    for (const t of fr.tracks) {
      const key = trackKey(t.side, t.price);
      seen.add(key);
      let mine = this.tracks.get(key);
      if (!mine) {
        mine = { side: t.side, price: t.price, arr: [new Float32Array(this.n), new Float32Array(this.n), null, null, null, null, null, null] };
        this.tracks.set(key, mine);
        this.trackList.push(mine);
        if (t.price % 100 !== 0) this.hasFine = true;
      }
      for (let i = 0; i < 8; i++) {
        const src = t.arr[i];
        if (src) {
          if (!mine.arr[i]) mine.arr[i] = new Float32Array(this.n);
          mine.arr[i].set(src.subarray(0, len), off);
        } else if (mine.arr[i]) {
          mine.arr[i].fill(0, off, off + len);
        }
      }
    }
    // A level missing from the response is empty and idle over the response's range.
    for (const [key, mine] of this.tracks) {
      if (seen.has(key)) continue;
      for (const a of mine.arr) if (a) a.fill(0, off, off + len);
    }
    if (fr.btc) {
      this.btc.set(fr.btc.subarray(0, len), off);
      this.hasBtc = true;
    }
    // A step holds a recorded TWAP or a reconstructed one, never both: a series the
    // response leaves out has no value anywhere in its range.
    if (fr.twap) {
      this.twap.set(fr.twap.subarray(0, len), off);
      this.hasTwap = true;
    } else {
      this.twap.fill(NaN, off, off + len);
    }
    if (fr.twapEst) {
      this.twapEst.set(fr.twapEst.subarray(0, len), off);
      this.hasTwapEst = true;
    } else {
      this.twapEst.fill(NaN, off, off + len);
    }
    const from = h.t0;
    this.trades = this.trades.filter((t) => t.ts < from).concat(fr.trades);
    this.gaps = this.gaps.filter((g) => g[1] <= from).concat(h.gaps);
    this.ticks = this.ticks.filter((t) => t[0] < from).concat(h.ticks);
    if (off === 0) this.tick0 = h.tick0;
    this.loaded = Math.max(this.loaded, off + len);
    this.header = h;
    this.version++;
  }

  /** Index of the bucket containing `t`, clamped to the loaded range (-1 if none). */
  bucketAt(t) {
    if (this.loaded === 0) return -1;
    return Math.max(0, Math.min(this.loaded - 1, Math.floor((t - this.t0) / this.bucket)));
  }

  track(side, price) {
    return this.tracks.get(trackKey(side, price));
  }
}
