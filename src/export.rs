//! CSV exports for analysis outside the dashboard.
//!
//! Every function streams its output through `emit` in chunks and stops early when
//! `emit` returns false (the client went away).

use std::fmt::Write as _;

use crate::agg::{FLOW_FIELDS, Frames, SUM_FIELDS};
use crate::book::Class;
use crate::btc::{Prices, SRC_ESTIMATE, SRC_STREAM};
use crate::event::{
    GAP_DESYNC, GAP_DISCONNECT, GAP_RESTART, GAP_START, K_GAP, K_LEVEL, K_RESOLVED, K_TICK, K_TRADE, SRC_SNAPSHOT,
};
use crate::fixed::{PRICE_SCALE, fmt_price, fmt_size};
use crate::mlog::LogView;
use crate::registry::winner_name;
use crate::timeutil::iso_ms;

const CHUNK: usize = 64 * 1024;

struct Out<F: FnMut(Vec<u8>) -> bool> {
    buf: String,
    emit: F,
    open: bool,
}

impl<F: FnMut(Vec<u8>) -> bool> Out<F> {
    fn new(emit: F) -> Self {
        Out { buf: String::with_capacity(CHUNK + 512), emit, open: true }
    }
    /// Call after each row. Returns false when the consumer is gone.
    fn row_done(&mut self) -> bool {
        if self.buf.len() >= CHUNK {
            self.flush();
        }
        self.open
    }
    fn flush(&mut self) {
        if self.open && !self.buf.is_empty() {
            self.open = (self.emit)(std::mem::take(&mut self.buf).into_bytes());
            self.buf = String::with_capacity(CHUNK + 512);
        }
    }
}

/// A single-precision value with 7 significant digits (all it holds) and no
/// trailing zeros; empty for NaN.
fn num(v: f32) -> String {
    if v.is_nan() {
        return String::new();
    }
    if v == 0.0 {
        return "0".to_string();
    }
    let digits = v.abs().log10().floor() as i32 + 1;
    let decimals = (7 - digits).clamp(0, 6) as usize;
    let s = format!("{v:.decimals$}");
    if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s }
}

/// The raw event log: every order-book action on the Up book and every trade.
///
/// Columns: `time_utc, ts_ms, type, token, side, price, size, change, class,
/// est_orders, note`. For `level` rows `size` is the new resting size at that price,
/// `change` the signed difference and `est_orders` the estimated number of resting
/// orders afterwards. For `trade` rows `side` is the taker's side.
pub fn events_csv(view: &LogView, emit: impl FnMut(Vec<u8>) -> bool) {
    let mut out = Out::new(emit);
    out.buf.push_str("time_utc,ts_ms,type,token,side,price,size,change,class,est_orders,note\n");
    let (mut st, it) = view.replay_from(0);
    for ev in it {
        let ts = view.base_ts + ev.dt as i64;
        let _ = write!(out.buf, "{},{},", iso_ms(ts), ts);
        match ev.kind() {
            K_LEVEL => {
                let Some(a) = st.apply(ev) else { continue };
                let class = match a.class {
                    Class::Base if ev.src() == SRC_SNAPSHOT => "snapshot",
                    Class::Base => "resync",
                    Class::Add => "placed",
                    Class::Cancel => "cancelled",
                    Class::Fill => "filled",
                    Class::Noop => "unchanged",
                };
                let (sign, delta) = if a.new >= a.old { ("", a.new - a.old) } else { ("-", a.old - a.new) };
                let _ = writeln!(
                    out.buf,
                    "level,UP,{},{},{},{sign}{},{class},{},",
                    if a.side == 0 { "bid" } else { "ask" },
                    fmt_price(a.price),
                    fmt_size(a.new),
                    fmt_size(delta),
                    a.count
                );
            }
            K_TRADE => {
                let _ = writeln!(
                    out.buf,
                    "trade,{},{},{},{},,{},,",
                    if ev.is_down() { "DOWN" } else { "UP" },
                    if ev.is_sell() { "sell" } else { "buy" },
                    fmt_price(ev.price),
                    fmt_size(ev.size),
                    if ev.matched() { "matched" } else { "unmatched" }
                );
            }
            K_GAP => {
                let (class, note) = match ev.sub() {
                    GAP_START => ("start", "observation of this market begins".to_string()),
                    GAP_DISCONNECT => ("disconnect", format!("feed interrupted: nothing observed for {} ms", ev.size)),
                    GAP_RESTART => ("restart", format!("recorder restarted: nothing observed for {} ms", ev.size)),
                    GAP_DESYNC => ("desync", "book re-synchronised from a snapshot".to_string()),
                    _ => ("gap", String::new()),
                };
                let _ = writeln!(out.buf, "gap,,,,,,{class},,{note}");
            }
            K_TICK => {
                st.apply(ev);
                let _ = writeln!(out.buf, "tick,,,{},,,,,tick size changed", fmt_price(ev.price));
            }
            K_RESOLVED => {
                let _ = writeln!(out.buf, "resolved,,,,,,{},,market resolved", winner_name(ev.sub()));
            }
            _ => {
                let _ = writeln!(out.buf, "unknown,,,,,,,,");
            }
        }
        if !out.row_done() {
            return;
        }
    }
    out.flush();
}

/// Per bucket and price level, for both tokens: resting size, estimated orders and
/// order flow. Only non-empty cells are written.
///
/// A row for token DOWN is the mirror of an UP row: an Up bid at `p` is a Down ask at
/// `1 - p`. `side` is `buy` for resting buy orders (bids) and `sell` for asks.
pub fn levels_csv(f: &Frames, emit: impl FnMut(Vec<u8>) -> bool) {
    let mut out = Out::new(emit);
    out.buf.push_str("bucket_start_utc,bucket_start_ms,token,side,price,resting_size,est_orders");
    for name in ["placed_n", "placed_size", "cancelled_n", "cancelled_size", "filled_n", "filled_size"] {
        out.buf.push(',');
        out.buf.push_str(name);
    }
    out.buf.push('\n');
    debug_assert_eq!(FLOW_FIELDS.len(), 6);
    for k in 0..f.n {
        let ts = f.t0 + k as i64 * f.bucket;
        let iso = iso_ms(ts);
        for t in &f.tracks {
            let flow: [f32; 6] = match &t.flow {
                Some(fl) => std::array::from_fn(|i| fl[i][k]),
                None => [0.0; 6],
            };
            if t.size[k] == 0.0 && flow.iter().all(|v| *v == 0.0) {
                continue;
            }
            let mirror = (PRICE_SCALE as u16).saturating_sub(t.price);
            for (token, side, price) in [
                ("UP", if t.side == 0 { "buy" } else { "sell" }, t.price),
                ("DOWN", if t.side == 0 { "sell" } else { "buy" }, mirror),
            ] {
                let _ = write!(out.buf, "{iso},{ts},{token},{side},{},{},{}", fmt_price(price), num(t.size[k]), num(t.cnt[k]));
                for v in flow {
                    out.buf.push(',');
                    out.buf.push_str(&num(v));
                }
                out.buf.push('\n');
            }
            if !out.row_done() {
                return;
            }
        }
    }
    out.flush();
}

/// One row per bucket with the summary series, the BTC spot price and its 60-second
/// TWAP (when available). `btc_twap_src` tells a recorded TWAP (`stream`) from one
/// reconstructed from the spot price (`estimate`).
pub fn summary_csv(f: &Frames, prices: &Prices, emit: impl FnMut(Vec<u8>) -> bool) {
    let at = |series: &Option<Vec<f32>>, k: usize| series.as_ref().and_then(|s| s.get(k)).copied().filter(|v| !v.is_nan());
    let mut out = Out::new(emit);
    out.buf.push_str("bucket_start_utc,bucket_start_ms");
    for name in SUM_FIELDS {
        out.buf.push(',');
        out.buf.push_str(name);
    }
    out.buf.push_str(",btc_usd,btc_twap_usd,btc_twap_src\n");
    for k in 0..f.n {
        let ts = f.t0 + k as i64 * f.bucket;
        let _ = write!(out.buf, "{},{ts}", iso_ms(ts));
        for s in &f.sum {
            out.buf.push(',');
            out.buf.push_str(&num(s[k]));
        }
        out.buf.push(',');
        if let Some(v) = at(&prices.btc, k) {
            out.buf.push_str(&num(v));
        }
        let twap = at(&prices.twap, k).map(|v| (v, SRC_STREAM)).or_else(|| at(&prices.twap_est, k).map(|v| (v, SRC_ESTIMATE)));
        match twap {
            Some((v, src)) => {
                let _ = writeln!(out.buf, ",{},{src}", num(v));
            }
            None => out.buf.push_str(",,\n"),
        }
        if !out.row_done() {
            return;
        }
    }
    out.flush();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agg::{Request, aggregate};
    use crate::event::{GAP_DISCONNECT, WIN_DOWN};
    use crate::mlog::MarketLog;

    const S: u64 = 1_000_000;
    const T0: i64 = 1_794_927_600_000;

    fn log() -> MarketLog {
        let mut log = MarketLog::new();
        log.on_snapshot(T0, &[(4900, 100 * S)], &[(5100, 70 * S)]);
        log.on_delta(T0 + 200, false, 4900, 130 * S);
        log.on_delta(T0 + 1_100, false, 4900, 100 * S);
        log.on_delta(T0 + 1_300, true, 5100, 64_000_000 - 1);
        log.on_trade(T0 + 1_320, false, false, 5100, 6 * S);
        log.mark_gap(T0 + 2_000, GAP_DISCONNECT);
        log.on_snapshot(T0 + 2_500, &[(4900, 100 * S)], &[(5100, 60 * S)]);
        log.on_tick(T0 + 2_600, 10);
        log.on_resolved(T0 + 3_000, WIN_DOWN);
        log
    }

    fn collect(f: impl FnOnce(&mut dyn FnMut(Vec<u8>) -> bool)) -> String {
        let mut all = Vec::new();
        f(&mut |chunk| {
            all.extend(chunk);
            true
        });
        String::from_utf8(all).unwrap()
    }

    #[test]
    fn events_export_lists_every_action() {
        let v = log().view();
        let csv = collect(|e| events_csv(&v, e));
        let rows: Vec<&str> = csv.lines().collect();
        assert_eq!(rows[0], "time_utc,ts_ms,type,token,side,price,size,change,class,est_orders,note");
        assert_eq!(rows.len(), 1 + v.len());
        assert!(rows.iter().all(|r| r.split(',').count() == 11), "every row has 11 columns");
        assert_eq!(rows[1], "2026-11-17T15:00:00.000Z,1794927600000,gap,,,,,,start,,observation of this market begins");
        assert_eq!(rows[2], "2026-11-17T15:00:00.000Z,1794927600000,level,UP,bid,0.49,100,100,snapshot,1,");
        assert_eq!(rows[4], "2026-11-17T15:00:00.200Z,1794927600200,level,UP,bid,0.49,130,30,placed,2,");
        assert_eq!(rows[5], "2026-11-17T15:00:01.100Z,1794927601100,level,UP,bid,0.49,100,-30,cancelled,1,");
        assert_eq!(rows[6], "2026-11-17T15:00:01.300Z,1794927601300,level,UP,ask,0.51,63.999999,-6.000001,filled,1,");
        assert_eq!(rows[7], "2026-11-17T15:00:01.320Z,1794927601320,trade,UP,buy,0.51,6,,matched,,");
        assert!(rows[8].contains(",gap,") && rows[8].contains("disconnect") && rows[8].contains("for 500 ms"));
        assert!(rows[9].ends_with("level,UP,ask,0.51,60,-3.999999,resync,1,"));
        assert!(rows[10].contains(",tick,,,0.001,"));
        assert!(rows[11].contains(",resolved,") && rows[11].contains(",Down,"));
    }

    #[test]
    fn levels_export_mirrors_the_down_token() {
        let v = log().view();
        let f = aggregate(&v, &Request { t0: T0, bucket: 1_000, n: 2, limit_ts: i64::MAX });
        let csv = collect(|e| levels_csv(&f, e));
        let rows: Vec<&str> = csv.lines().collect();
        assert_eq!(rows[0], "bucket_start_utc,bucket_start_ms,token,side,price,resting_size,est_orders,placed_n,placed_size,cancelled_n,cancelled_size,filled_n,filled_size");
        assert_eq!(rows.len(), 1 + 2 * 2 * 2, "2 buckets x 2 levels x 2 tokens");
        assert_eq!(rows[1], "2026-11-17T15:00:00.000Z,1794927600000,UP,buy,0.49,130,2,1,30,0,0,0,0");
        assert_eq!(rows[2], "2026-11-17T15:00:00.000Z,1794927600000,DOWN,sell,0.51,130,2,1,30,0,0,0,0");
        assert_eq!(rows[3], "2026-11-17T15:00:00.000Z,1794927600000,UP,sell,0.51,70,1,0,0,0,0,0,0");
        assert_eq!(rows[4], "2026-11-17T15:00:00.000Z,1794927600000,DOWN,buy,0.49,70,1,0,0,0,0,0,0");
        assert!(rows[5].starts_with("2026-11-17T15:00:01.000Z,1794927601000,UP,buy,0.49,100,1,0,0,1,30,0,0"));
        // Bucketed values are single-precision: 63.999999 shares is shown as 64.
        assert_eq!(rows[7], "2026-11-17T15:00:01.000Z,1794927601000,UP,sell,0.51,64,1,0,0,0,0,1,6.000001");
    }

    #[test]
    fn summary_export_has_one_row_per_bucket() {
        let v = log().view();
        let f = aggregate(&v, &Request { t0: T0, bucket: 1_000, n: 3, limit_ts: i64::MAX });
        let prices = Prices {
            btc: Some(vec![64_000.5, f32::NAN, 64_002.0]),
            twap: Some(vec![f32::NAN, f32::NAN, 63_990.25]),
            twap_est: Some(vec![63_988.5, f32::NAN, f32::NAN]),
        };
        let csv = collect(|e| summary_csv(&f, &prices, e));
        let rows: Vec<&str> = csv.lines().collect();
        assert_eq!(rows.len(), 4);
        assert!(rows[0].ends_with(",btc_usd,btc_twap_usd,btc_twap_src"));
        assert_eq!(rows[0].split(',').count(), 2 + SUM_FIELDS.len() + 3);
        assert!(rows.iter().all(|r| r.split(',').count() == rows[0].split(',').count()));
        assert!(rows[1].starts_with("2026-11-17T15:00:00.000Z,1794927600000,0.49,0.51,130,70,"));
        assert!(rows[1].ends_with(",64000.5,63988.5,estimate"), "{}", rows[1]);
        assert!(rows[2].ends_with(",,,"), "NaN is written as an empty cell: {}", rows[2]);
        assert!(rows[3].ends_with(",64002,63990.25,stream"), "the recorded TWAP: {}", rows[3]);
        // Without any price the columns are still there.
        let csv = collect(|e| summary_csv(&f, &Prices::default(), e));
        assert!(csv.lines().skip(1).all(|r| r.ends_with(",,,") && r.split(',').count() == 2 + SUM_FIELDS.len() + 3));
    }

    #[test]
    fn numbers_are_written_without_float_noise() {
        assert_eq!(num(1563.34), "1563.34");
        assert_eq!(num(96797.12), "96797.12");
        assert_eq!(num(0.49), "0.49");
        assert_eq!(num(6.000001), "6.000001");
        assert_eq!(num(150.0), "150");
        assert_eq!(num(0.0), "0");
        assert_eq!(num(12_345_678.0), "12345678");
        assert_eq!(num(64150.504), "64150.5");
        assert_eq!(num(f32::NAN), "");
        assert_eq!(num(-2.5), "-2.5");
    }

    #[test]
    fn export_stops_when_the_consumer_disappears() {
        let mut big = MarketLog::new();
        big.on_snapshot(T0, &[(4900, S)], &[]);
        for i in 0..20_000u64 {
            big.on_delta(T0 + i as i64, false, 4900, (2 + i % 7) * S);
        }
        let v = big.view();
        let mut chunks = 0;
        events_csv(&v, |_| {
            chunks += 1;
            false
        });
        assert_eq!(chunks, 1);
        let mut total = 0usize;
        let mut n = 0;
        events_csv(&v, |c| {
            total += c.len();
            n += 1;
            true
        });
        assert!(n > 5 && total > 1_000_000, "{n} chunks, {total} bytes");
    }
}
