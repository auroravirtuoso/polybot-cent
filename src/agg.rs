//! Time-bucketed statistics computed by replaying a market's event log.
//!
//! A request names a start time, a bucket width and a bucket count. The result holds,
//! for every bucket,
//! * per price level and side ("track"): resting size and estimated order count at the
//!   end of the bucket, plus the order flow inside it (placements, cancels, fills);
//! * summary series: best bid/ask, depth, flow totals, trades by token and taker side;
//! * the individual trades, the unobserved intervals and tick-size changes.
//!
//! Everything describes the **Up** book. The Down book is its mirror: an Up bid at `p`
//! is a Down ask at `1 - p`, an Up ask at `p` is a Down bid at `1 - p`.

use std::collections::HashMap;

use serde_json::json;

use crate::book::{ASK, BID, Class, EstStats, ReplayState};
use crate::btc::Prices;
use crate::event::{K_LEVEL, K_TRADE};
use crate::fixed::{PRICE_SCALE, price_f, size_f};
use crate::mlog::LogView;

/// Names of the per-bucket summary series, in wire order.
pub const SUM_FIELDS: [&str; 30] = [
    "bb", "ba", "bid_sz", "ask_sz", "bid_cnt", "ask_cnt", "bid_near", "ask_near",
    "b_add_n", "b_add_sz", "b_can_n", "b_can_sz", "b_fill_n", "b_fill_sz",
    "a_add_n", "a_add_sz", "a_can_n", "a_can_sz", "a_fill_n", "a_fill_sz",
    "ub_n", "ub_sz", "us_n", "us_sz", "db_n", "db_sz", "ds_n", "ds_sz",
    "tr_px", "obs",
];
const F_BB: usize = 0;
const F_BA: usize = 1;
const F_BID_SZ: usize = 2;
const F_BID_CNT: usize = 4;
const F_BID_NEAR: usize = 6;
/// First of the six flow series of the bid side; the ask side follows.
const F_FLOW: usize = 8;
/// First of the eight trade series (count, size for Up-buy, Up-sell, Down-buy, Down-sell).
const F_TRADE: usize = 20;
const F_TR_PX: usize = 28;
const F_OBS: usize = 29;

/// "Near the touch": within this many bp of the best price on that side.
pub const NEAR_BP: u16 = 500;
pub const MAX_BUCKETS: usize = 2048;
pub const MAX_TRADES: usize = 20_000;

/// Flow series of a track, in wire order.
pub const FLOW_FIELDS: [&str; 6] = ["add_n", "add_sz", "can_n", "can_sz", "fill_n", "fill_sz"];

pub struct Request {
    /// Start of the first bucket, ms.
    pub t0: i64,
    /// Bucket width, ms.
    pub bucket: i64,
    /// Number of buckets wanted.
    pub n: usize,
    /// Buckets starting after this time are not produced ("now" for a live market).
    pub limit_ts: i64,
}

/// One price level on one side of the Up book.
pub struct Track {
    /// 0 = bid, 1 = ask.
    pub side: u8,
    /// Price in bp.
    pub price: u16,
    /// Resting shares at the end of each bucket.
    pub size: Vec<f32>,
    /// Estimated number of resting orders at the end of each bucket.
    pub cnt: Vec<f32>,
    /// Order flow inside each bucket (see [`FLOW_FIELDS`]); absent when there was none.
    pub flow: Option<Box<[Vec<f32>; 6]>>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TradePt {
    /// Milliseconds after `t0`.
    pub dt: i32,
    /// Price of the traded token, bp.
    pub price: u16,
    /// bit0: Down token, bit1: taker sold, bit2: matched to book removals.
    pub flags: u8,
    /// Shares.
    pub size: f32,
}

pub struct Frames {
    pub t0: i64,
    pub bucket: i64,
    pub n: usize,
    /// `SUM_FIELDS.len()` series of `n` values each.
    pub sum: Vec<Vec<f32>>,
    /// Sorted by side, then price.
    pub tracks: Vec<Track>,
    pub trades: Vec<TradePt>,
    pub trades_truncated: bool,
    /// Unobserved intervals intersecting the range: `(from, to, reason)`.
    pub gaps: Vec<(i64, i64, u8)>,
    /// Tick-size changes inside the range.
    pub ticks: Vec<(i64, u16)>,
    /// Tick size in effect at `t0` (0 when unknown).
    pub tick0: u16,
    /// Estimator diagnostics accumulated from the start of the log to the end of the range.
    pub est: EstStats,
}

struct TrackBuf {
    side: u8,
    price: u16,
    size: Vec<f32>,
    cnt: Vec<f32>,
    flow: Option<Box<[Vec<f32>; 6]>>,
}

struct Builder {
    n: usize,
    index: HashMap<u32, usize>,
    tracks: Vec<TrackBuf>,
}

impl Builder {
    #[inline]
    fn track(&mut self, side: usize, price: u16) -> &mut TrackBuf {
        let key = ((side as u32) << 16) | price as u32;
        let n = self.n;
        let tracks = &mut self.tracks;
        let i = *self.index.entry(key).or_insert_with(|| {
            tracks.push(TrackBuf { side: side as u8, price, size: vec![0.0; n], cnt: vec![0.0; n], flow: None });
            tracks.len() - 1
        });
        &mut self.tracks[i]
    }
}

pub fn aggregate(view: &LogView, req: &Request) -> Frames {
    let w = req.bucket.max(1);
    let t0 = req.t0;
    let wanted = req.n.min(MAX_BUCKETS);
    let n = if req.limit_ts < t0 {
        0
    } else {
        wanted.min(((req.limit_ts - t0) / w) as usize + 1)
    };
    let t_end = t0 + n as i64 * w;
    let mut sum: Vec<Vec<f32>> = (0..SUM_FIELDS.len()).map(|_| vec![0.0f32; n]).collect();
    for f in [F_BB, F_BA, F_TR_PX] {
        sum[f].fill(f32::NAN);
    }
    sum[F_OBS].fill(1.0);

    let mut b = Builder { n, index: HashMap::new(), tracks: Vec::new() };
    let mut trades: Vec<TradePt> = Vec::new();
    let mut trades_truncated = false;
    // Up-equivalent notional and size per bucket, for the trade VWAP.
    let mut px_num = vec![0f64; n];
    let mut px_den = vec![0f64; n];

    let (mut st, it) = view.replay_from(view.dt_of(t0));
    let mut tick0 = 0u16;
    let mut tick0_set = false;
    let mut k = 0usize;
    let mut bucket_end = t0 + w;

    let snapshot = |st: &ReplayState, b: &mut Builder, sum: &mut [Vec<f32>], k: usize| {
        let best = [st.best_bid(), st.best_ask()];
        for side in [BID, ASK] {
            let mut near = 0u64;
            for (&price, lvl) in &st.sides[side] {
                let t = b.track(side, price);
                t.size[k] = size_f(lvl.total);
                t.cnt[k] = lvl.count() as f32;
                let is_near = match (side, best[side]) {
                    (BID, Some(bb)) => price >= bb.saturating_sub(NEAR_BP),
                    (_, Some(ba)) => price <= ba.saturating_add(NEAR_BP),
                    _ => false,
                };
                if is_near {
                    near += lvl.total;
                }
            }
            if let Some(p) = best[side] {
                sum[F_BB + side][k] = price_f(p);
            }
            sum[F_BID_SZ + side][k] = size_f(st.total[side]);
            sum[F_BID_CNT + side][k] = st.orders[side] as f32;
            sum[F_BID_NEAR + side][k] = size_f(near);
        }
    };

    for ev in it {
        let ts = view.base_ts + ev.dt as i64;
        if ts < t0 {
            st.apply(ev);
            continue;
        }
        if !tick0_set {
            tick0 = st.tick_bp;
            tick0_set = true;
        }
        while ts >= bucket_end && k < n {
            snapshot(&st, &mut b, &mut sum, k);
            k += 1;
            bucket_end += w;
        }
        if k >= n {
            break;
        }
        match ev.kind() {
            K_LEVEL => {
                let Some(a) = st.apply(ev) else { continue };
                let (slot, amount) = match a.class {
                    Class::Add => (0, a.new - a.old),
                    Class::Cancel => (2, a.old - a.new),
                    Class::Fill => (4, a.old - a.new),
                    Class::Base | Class::Noop => {
                        // Still make sure the level has a track, so corrections show up.
                        b.track(a.side, a.price);
                        continue;
                    }
                };
                let amount = size_f(amount);
                let t = b.track(a.side, a.price);
                let flow = t.flow.get_or_insert_with(|| Box::new(std::array::from_fn(|_| vec![0.0f32; n])));
                flow[slot][k] += 1.0;
                flow[slot + 1][k] += amount;
                let base = F_FLOW + a.side * 6 + slot;
                sum[base][k] += 1.0;
                sum[base + 1][k] += amount;
            }
            K_TRADE => {
                let cat = (ev.is_down() as usize) * 2 + ev.is_sell() as usize;
                let size = size_f(ev.size);
                sum[F_TRADE + cat * 2][k] += 1.0;
                sum[F_TRADE + cat * 2 + 1][k] += size;
                let p_up = if ev.is_down() { PRICE_SCALE as u16 - ev.price.min(PRICE_SCALE as u16) } else { ev.price };
                px_num[k] += price_f(p_up) as f64 * size as f64;
                px_den[k] += size as f64;
                if trades.len() < MAX_TRADES {
                    let flags = ev.is_down() as u8 | (ev.is_sell() as u8) << 1 | (ev.matched() as u8) << 2;
                    trades.push(TradePt { dt: (ts - t0) as i32, price: ev.price, flags, size });
                } else {
                    trades_truncated = true;
                }
            }
            _ => {
                st.apply(ev);
            }
        }
    }
    if !tick0_set {
        tick0 = st.tick_bp;
    }
    while k < n {
        snapshot(&st, &mut b, &mut sum, k);
        k += 1;
    }
    for i in 0..n {
        if px_den[i] > 0.0 {
            sum[F_TR_PX][i] = (px_num[i] / px_den[i]) as f32;
        }
    }

    // ---- coverage: which parts of the range were actually observed --------------------
    let mut unobserved: Vec<(i64, i64, Option<u8>)> = Vec::new();
    if !view.started {
        unobserved.push((i64::MIN, i64::MAX, None));
    } else {
        unobserved.push((i64::MIN, view.base_ts, None));
        for &(from, to, reason) in &view.gaps {
            unobserved.push((from, to, Some(reason)));
        }
        if let Some((from, reason)) = view.open_gap {
            unobserved.push((from, i64::MAX, Some(reason)));
        }
    }
    let mut gaps = Vec::new();
    for (from, to, reason) in unobserved {
        let (lo, hi) = (from.max(t0), to.min(t_end));
        if lo >= hi {
            continue;
        }
        if let Some(r) = reason {
            gaps.push((from, to.min(req.limit_ts.max(from)), r));
        }
        let first = ((lo - t0) / w) as usize;
        let last = (((hi - 1 - t0) / w) as usize).min(n.saturating_sub(1));
        for (i, obs) in sum[F_OBS].iter_mut().enumerate().take(last + 1).skip(first) {
            let (bs, be) = (t0 + i as i64 * w, t0 + (i as i64 + 1) * w);
            let overlap = (hi.min(be) - lo.max(bs)).max(0);
            *obs = (*obs - overlap as f32 / w as f32).max(0.0);
        }
    }
    let ticks: Vec<(i64, u16)> = view.ticks.iter().copied().filter(|(ts, _)| *ts >= t0 && *ts < t_end).collect();

    let mut tracks: Vec<Track> = b
        .tracks
        .into_iter()
        .map(|t| Track { side: t.side, price: t.price, size: t.size, cnt: t.cnt, flow: t.flow })
        .collect();
    tracks.sort_by_key(|t| (t.side, t.price));

    Frames { t0, bucket: w, n, sum, tracks, trades, trades_truncated, gaps, ticks, tick0, est: st.est }
}

impl Frames {
    /// Serialize as `[u32 LE header length][JSON header][little-endian 4-byte values]`.
    ///
    /// The header describes the layout; `extra` fields are merged into it. Data order:
    /// summary series, tracks (size, cnt, then the six flow series if present), trades
    /// (dt i32, price i32, flags i32, size f32), then the price series that exist: BTC
    /// spot, the recorded TWAP, the reconstructed TWAP.
    pub fn encode(&self, extra: serde_json::Value, prices: &Prices) -> Vec<u8> {
        let series = [&prices.btc, &prices.twap, &prices.twap_est];
        let mut header = json!({
            "v": 1,
            "t0": self.t0,
            "bucket": self.bucket,
            "n": self.n,
            "fields": SUM_FIELDS,
            "flow_fields": FLOW_FIELDS,
            "tracks": self.tracks.iter().map(|t| json!([t.side, t.price, t.flow.is_some() as u8])).collect::<Vec<_>>(),
            "ntrades": self.trades.len(),
            "trades_truncated": self.trades_truncated,
            "gaps": self.gaps,
            "ticks": self.ticks,
            "tick0": self.tick0,
            "near_bp": NEAR_BP,
            "est": {"exact": self.est.exact, "base": self.est.base, "fifo": self.est.fifo},
            "btc": prices.btc.is_some(),
            "twap": prices.twap.is_some(),
            "twap_est": prices.twap_est.is_some(),
        });
        if let (Some(h), serde_json::Value::Object(e)) = (header.as_object_mut(), extra) {
            h.extend(e);
        }
        let mut head = serde_json::to_vec(&header).unwrap_or_default();
        while !(4 + head.len()).is_multiple_of(4) {
            head.push(b' ');
        }
        let floats = self.n * (SUM_FIELDS.len() + self.tracks.iter().map(|t| if t.flow.is_some() { 8 } else { 2 }).sum::<usize>())
            + self.trades.len() * 4
            + series.iter().map(|s| s.as_ref().map_or(0, |s| s.len())).sum::<usize>();
        let mut out = Vec::with_capacity(4 + head.len() + floats * 4);
        out.extend_from_slice(&(head.len() as u32).to_le_bytes());
        out.extend_from_slice(&head);
        let mut put = |vals: &[f32]| {
            for v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
        };
        for s in &self.sum {
            put(s);
        }
        for t in &self.tracks {
            put(&t.size);
            put(&t.cnt);
            if let Some(flow) = &t.flow {
                for f in flow.iter() {
                    put(f);
                }
            }
        }
        for t in &self.trades {
            out.extend_from_slice(&t.dt.to_le_bytes());
        }
        for t in &self.trades {
            out.extend_from_slice(&(t.price as i32).to_le_bytes());
        }
        for t in &self.trades {
            out.extend_from_slice(&(t.flags as i32).to_le_bytes());
        }
        for t in &self.trades {
            out.extend_from_slice(&t.size.to_le_bytes());
        }
        for v in series.into_iter().flatten().flatten() {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::event::GAP_DISCONNECT;
    use crate::mlog::MarketLog;

    const S: u64 = 1_000_000;
    const T0: i64 = 1_794_927_600_000;

    fn field(f: &Frames, name: &str) -> Vec<f32> {
        f.sum[SUM_FIELDS.iter().position(|n| *n == name).unwrap()].clone()
    }

    fn track(f: &Frames, side: u8, price: u16) -> &Track {
        f.tracks.iter().find(|t| t.side == side && t.price == price).unwrap_or_else(|| panic!("no track {side}/{price}"))
    }

    /// A small scripted market: snapshot at T0, activity over the next 5 seconds.
    fn scripted() -> MarketLog {
        let mut log = MarketLog::new();
        log.on_snapshot(T0, &[(4900, 100 * S), (4000, 50 * S)], &[(5100, 70 * S), (9900, 500 * S)]);
        log.on_delta(T0 + 200, false, 4900, 130 * S); // bucket 0: place 30 @ 0.49 bid
        log.on_delta(T0 + 900, false, 4900, 150 * S); // bucket 0: place 20
        log.on_delta(T0 + 1_100, false, 4900, 130 * S); // bucket 1: cancel 20
        log.on_delta(T0 + 1_500, true, 5000, 10 * S); // bucket 1: new ask level 0.50
        log.on_delta(T0 + 2_300, true, 5000, 4 * S); // bucket 2: fill 6 @ 0.50 ...
        log.on_trade(T0 + 2_320, false, false, 5000, 6 * S); // ... by a taker buying Up
        log.on_delta(T0 + 2_600, true, 5000, 0); // bucket 2: cancel the remaining 4
        log.on_trade(T0 + 4_100, true, true, 5200, 3 * S); // bucket 4: Down sold at 0.52 (unmatched)
        log
    }

    #[test]
    fn buckets_snapshot_state_and_accumulate_flow() {
        let log = scripted();
        let f = aggregate(&log.view(), &Request { t0: T0, bucket: 1_000, n: 5, limit_ts: i64::MAX });
        assert_eq!(f.n, 5);
        // Tracks are sorted by side then price; the short-lived 0.50 ask has one too.
        let keys: Vec<(u8, u16)> = f.tracks.iter().map(|t| (t.side, t.price)).collect();
        assert_eq!(keys, vec![(0, 4000), (0, 4900), (1, 5000), (1, 5100), (1, 9900)]);

        let b49 = track(&f, 0, 4900);
        assert_eq!(b49.size, vec![150.0, 130.0, 130.0, 130.0, 130.0]);
        // Base lump + known orders: [100 + 30 + 20] -> the 20 is cancelled.
        assert_eq!(b49.cnt, vec![3.0, 2.0, 2.0, 2.0, 2.0]);
        let flow = b49.flow.as_ref().unwrap();
        assert_eq!(flow[0], vec![2.0, 0.0, 0.0, 0.0, 0.0], "placements");
        assert_eq!(flow[1], vec![50.0, 0.0, 0.0, 0.0, 0.0], "placed shares");
        assert_eq!(flow[2], vec![0.0, 1.0, 0.0, 0.0, 0.0], "cancels");
        assert_eq!(flow[3], vec![0.0, 20.0, 0.0, 0.0, 0.0]);
        assert!(track(&f, 0, 4000).flow.is_none(), "untouched level has no flow arrays");

        let a50 = track(&f, 1, 5000);
        assert_eq!(a50.size, vec![0.0, 10.0, 0.0, 0.0, 0.0]);
        assert_eq!(a50.cnt, vec![0.0, 1.0, 0.0, 0.0, 0.0]);
        let flow = a50.flow.as_ref().unwrap();
        assert_eq!((flow[0][1], flow[1][1]), (1.0, 10.0));
        assert_eq!((flow[4][2], flow[5][2]), (1.0, 6.0), "fill");
        assert_eq!((flow[2][2], flow[3][2]), (1.0, 4.0), "cancel of the rest");

        assert_eq!(field(&f, "bb"), vec![0.49; 5]);
        assert_eq!(field(&f, "ba"), vec![0.51, 0.50, 0.51, 0.51, 0.51]);
        assert_eq!(field(&f, "bid_sz"), vec![200.0, 180.0, 180.0, 180.0, 180.0]);
        assert_eq!(field(&f, "ask_sz"), vec![570.0, 580.0, 570.0, 570.0, 570.0]);
        // Near the touch: bids >= 0.44, asks <= best + 0.05 (the 0.99 wall is excluded).
        assert_eq!(field(&f, "bid_near"), vec![150.0, 130.0, 130.0, 130.0, 130.0]);
        assert_eq!(field(&f, "ask_near"), vec![70.0, 80.0, 70.0, 70.0, 70.0]);
        assert_eq!(field(&f, "bid_cnt"), vec![4.0, 3.0, 3.0, 3.0, 3.0]);
        assert_eq!(field(&f, "b_add_n"), vec![2.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(field(&f, "b_can_sz"), vec![0.0, 20.0, 0.0, 0.0, 0.0]);
        assert_eq!(field(&f, "a_add_n"), vec![0.0, 1.0, 0.0, 0.0, 0.0]);
        assert_eq!(field(&f, "a_fill_sz"), vec![0.0, 0.0, 6.0, 0.0, 0.0]);
        assert_eq!(field(&f, "a_can_n"), vec![0.0, 0.0, 1.0, 0.0, 0.0]);
        assert_eq!(field(&f, "ub_n"), vec![0.0, 0.0, 1.0, 0.0, 0.0]);
        assert_eq!(field(&f, "ub_sz"), vec![0.0, 0.0, 6.0, 0.0, 0.0]);
        assert_eq!(field(&f, "ds_sz"), vec![0.0, 0.0, 0.0, 0.0, 3.0]);
        let px = field(&f, "tr_px");
        assert!(px[0].is_nan() && px[1].is_nan() && px[3].is_nan());
        assert_eq!(px[2], 0.5);
        assert!((px[4] - 0.48).abs() < 1e-6, "Down at 0.52 is Up at 0.48");
        assert_eq!(field(&f, "obs"), vec![1.0; 5]);

        assert_eq!(
            f.trades,
            vec![
                TradePt { dt: 2_320, price: 5000, flags: 0b100, size: 6.0 },
                TradePt { dt: 4_100, price: 5200, flags: 0b011, size: 3.0 },
            ]
        );
        assert_eq!(f.est, EstStats { exact: 2, base: 0, fifo: 0 });
    }

    #[test]
    fn range_starting_mid_log_matches_the_full_range() {
        let log = scripted();
        let v = log.view();
        let full = aggregate(&v, &Request { t0: T0, bucket: 500, n: 10, limit_ts: i64::MAX });
        let part = aggregate(&v, &Request { t0: T0 + 2_000, bucket: 500, n: 6, limit_ts: i64::MAX });
        assert_eq!(part.n, 6);
        for (i, name) in SUM_FIELDS.iter().enumerate() {
            let a: Vec<String> = full.sum[i][4..].iter().map(|v| format!("{v}")).collect();
            let b: Vec<String> = part.sum[i].iter().map(|v| format!("{v}")).collect();
            assert_eq!(a, b, "{name}");
        }
        for t in &part.tracks {
            let f = track(&full, t.side, t.price);
            assert_eq!(f.size[4..], t.size[..], "size {}/{}", t.side, t.price);
            assert_eq!(f.cnt[4..], t.cnt[..]);
        }
        assert_eq!(part.trades.len(), 2);
        assert_eq!(part.trades[0].dt, 320);
    }

    #[test]
    fn live_range_is_truncated_at_now() {
        let log = scripted();
        let v = log.view();
        let f = aggregate(&v, &Request { t0: T0, bucket: 1_000, n: 300, limit_ts: T0 + 2_400 });
        assert_eq!(f.n, 3, "buckets 0..=2; the last one is still filling");
        assert!(f.sum.iter().all(|s| s.len() == 3));
        assert_eq!(field(&f, "ub_n"), vec![0.0, 0.0, 1.0]);
        let none = aggregate(&v, &Request { t0: T0 + 10_000, bucket: 1_000, n: 5, limit_ts: T0 + 5_000 });
        assert_eq!((none.n, none.tracks.len()), (0, 0));
        let capped = aggregate(&v, &Request { t0: T0, bucket: 1, n: 1_000_000, limit_ts: i64::MAX });
        assert_eq!(capped.n, MAX_BUCKETS);
    }

    #[test]
    fn coverage_marks_time_before_start_and_gaps() {
        let mut log = scripted();
        log.mark_gap(T0 + 6_000, GAP_DISCONNECT);
        log.on_snapshot(T0 + 8_500, &[(4900, 130 * S), (4000, 50 * S)], &[(5100, 70 * S), (9900, 500 * S)]);
        log.mark_gap(T0 + 11_000, GAP_DISCONNECT); // still disconnected at the end
        let f = aggregate(&log.view(), &Request { t0: T0 - 2_000, bucket: 1_000, n: 16, limit_ts: T0 + 13_000 });
        assert_eq!(f.n, 16);
        let obs = field(&f, "obs");
        assert_eq!(obs[..2], [0.0, 0.0], "before the first snapshot");
        assert!(obs[2..8].iter().all(|v| *v == 1.0));
        assert_eq!(obs[8..11], [0.0, 0.0, 0.5], "closed gap 6.0s..8.5s");
        assert_eq!(obs[11..13], [1.0, 1.0]);
        assert_eq!(obs[13..], [0.0, 0.0, 0.0], "open gap from 11s");
        assert_eq!(f.gaps[0], (T0 + 6_000, T0 + 8_500, GAP_DISCONNECT));
        assert_eq!(f.gaps[1].0, T0 + 11_000);
        assert_eq!(f.gaps.len(), 2);
        // State before the first snapshot is empty, and carried through the gap.
        assert!(field(&f, "bb")[0].is_nan());
        assert_eq!(field(&f, "bid_sz")[9], 180.0);

        let unstarted = MarketLog::new();
        let g = aggregate(&unstarted.view(), &Request { t0: T0, bucket: 1_000, n: 3, limit_ts: i64::MAX });
        assert_eq!(field(&g, "obs"), vec![0.0; 3]);
        assert!(g.gaps.is_empty() && g.tracks.is_empty());
    }

    #[test]
    fn tick_changes_are_reported() {
        let mut log = MarketLog::new();
        log.on_tick(T0 - 5, 100);
        log.on_snapshot(T0, &[(4900, S)], &[]);
        log.on_tick(T0 + 4_500, 10);
        let v = log.view();
        let f = aggregate(&v, &Request { t0: T0, bucket: 1_000, n: 5, limit_ts: i64::MAX });
        assert_eq!(f.ticks, vec![(T0, 100), (T0 + 4_500, 10)]);
        let mid = aggregate(&v, &Request { t0: T0 + 1_000, bucket: 1_000, n: 2, limit_ts: i64::MAX });
        assert_eq!((mid.tick0, mid.ticks.len()), (100, 0));
        let later = aggregate(&v, &Request { t0: T0 + 4_800, bucket: 100, n: 2, limit_ts: i64::MAX });
        assert_eq!((later.tick0, later.ticks.len()), (10, 0));
    }

    #[test]
    fn wire_format_roundtrip() {
        let log = scripted();
        let f = aggregate(&log.view(), &Request { t0: T0, bucket: 1_000, n: 5, limit_ts: i64::MAX });
        let btc: Vec<f32> = (0..5).map(|i| 64_000.0 + i as f32).collect();
        let twap = vec![f32::NAN, f32::NAN, 63_990.5, 63_991.5, 63_992.5];
        let twap_est = vec![63_988.25, 63_989.25, f32::NAN, f32::NAN, f32::NAN];
        let mut prices = Prices { btc: Some(btc), twap: Some(twap), twap_est: Some(twap_est) };
        let bytes = f.encode(json!({"id": 1_794_927_600i64, "now": T0 + 5_000}), &prices);

        let hl = u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize;
        assert_eq!((4 + hl) % 4, 0);
        let h: serde_json::Value = serde_json::from_slice(&bytes[4..4 + hl]).unwrap();
        assert_eq!((h["v"].as_i64(), h["n"].as_i64(), h["id"].as_i64()), (Some(1), Some(5), Some(1_794_927_600)));
        assert_eq!(h["fields"].as_array().unwrap().len(), SUM_FIELDS.len());
        assert_eq!(h["tracks"][1], json!([0, 4900, 1]));
        assert_eq!(h["tracks"][0], json!([0, 4000, 0]));
        assert_eq!(h["ntrades"], 2);
        assert_eq!([&h["btc"], &h["twap"], &h["twap_est"]], [true, true, true]);

        let data = &bytes[4 + hl..];
        assert_eq!(data.len() % 4, 0);
        let f32_at = |i: usize| f32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap());
        let i32_at = |i: usize| i32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap());
        // Summary block: field 2 (bid_sz), bucket 1.
        assert_eq!(f32_at(2 * 5 + 1), 180.0);
        // Track block starts after the summary; track 0 has size+cnt, track 1 has 8 series.
        let tracks_at = SUM_FIELDS.len() * 5;
        assert_eq!(f32_at(tracks_at), 50.0, "bid 0.40 size, bucket 0");
        let t1 = tracks_at + 2 * 5;
        assert_eq!(f32_at(t1), 150.0, "bid 0.49 size, bucket 0");
        assert_eq!(f32_at(t1 + 2 * 5), 2.0, "bid 0.49 add_n, bucket 0");
        let per_track: usize = f.tracks.iter().map(|t| if t.flow.is_some() { 8 } else { 2 }).sum();
        let trades_at = tracks_at + per_track * 5;
        assert_eq!((i32_at(trades_at), i32_at(trades_at + 1)), (2_320, 4_100));
        assert_eq!(i32_at(trades_at + 2), 5000);
        assert_eq!(i32_at(trades_at + 4 + 1), 0b011);
        assert_eq!(f32_at(trades_at + 6), 6.0);
        let btc_at = trades_at + 8;
        assert_eq!(f32_at(btc_at + 4), 64_004.0);
        // The TWAP follows the spot price, then its reconstruction; they share no bucket.
        let (twap_at, est_at) = (btc_at + 5, btc_at + 10);
        assert!(f32_at(twap_at).is_nan() && f32_at(twap_at + 1).is_nan());
        assert_eq!((f32_at(twap_at + 2), f32_at(twap_at + 4)), (63_990.5, 63_992.5));
        assert_eq!((f32_at(est_at), f32_at(est_at + 1)), (63_988.25, 63_989.25));
        assert!(f32_at(est_at + 2).is_nan() && f32_at(est_at + 4).is_nan());
        assert_eq!(data.len(), (est_at + 5) * 4);

        // A series that does not exist takes no space; the ones after it move up.
        prices.twap = None;
        let bytes = f.encode(json!({}), &prices);
        let hl = u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize;
        let h: serde_json::Value = serde_json::from_slice(&bytes[4..4 + hl]).unwrap();
        assert_eq!([&h["btc"], &h["twap"], &h["twap_est"]], [true, false, true]);
        let data = &bytes[4 + hl..];
        assert_eq!(data.len(), (twap_at + 5) * 4);
        assert_eq!(f32::from_le_bytes(data[twap_at * 4..twap_at * 4 + 4].try_into().unwrap()), 63_988.25);
        let none = f.encode(json!({}), &Prices::default());
        assert_eq!(none.len() - 4 - u32::from_le_bytes(none[..4].try_into().unwrap()) as usize, btc_at * 4);
    }
}
