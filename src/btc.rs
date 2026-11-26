//! BTC/USD reference prices: Polymarket's real-time data stream of the Chainlink feed.
//!
//! Two series are recorded, each one tick per second: the spot price and its 60-second
//! TWAP. The Up/Down markets resolve on the TWAP (Up iff its value at the period's end
//! is at least its value at the period's start, the "price to beat"); the spot price is
//! what the TWAP is made of. Where the TWAP was not recorded it is reconstructed from
//! the spot ticks.
//!
//! The prices are context for the dashboard only; recording works without them.

use std::collections::VecDeque;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, AtomicU32, AtomicU64, Ordering};
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use parking_lot::{Mutex, RwLock};
use serde::Deserialize;
use serde_json::value::RawValue;
use tokio::sync::watch;
use tokio_tungstenite::tungstenite::Message;

use crate::timeutil::{day_string, now_ms};

pub const RTDS_URL: &str = "wss://ws-live-data.polymarket.com";
const SPOT_TOPIC: &str = "crypto_prices_chainlink";
/// The backfill of the spot stream arrives under a topic of its own.
const SPOT_BACKFILL_TOPIC: &str = "crypto_prices";
const TWAP_TOPIC: &str = "crypto_prices_twap_sixty";
/// Ticks kept in memory (and reloaded at startup): a bit more than two days.
const KEEP_MS: i64 = 50 * 3_600_000;
/// A price older than this is not used for a bucket.
const MAX_STALE_MS: i64 = 30_000;
const DAY_MS: i64 = 86_400_000;
const REC: usize = 16;

/// The TWAP stamped `t` is the mean of 60 consecutive one-second spot ticks, the last
/// of them 3 s before `t` (65% of its points; 2 s for most of the others). Rebuilt
/// from the recorded spot ticks with that fixed lag it is off, for every second the
/// real lag differs, by what spot moved over the window divided by 60: the faster the
/// price, the larger the error. Against three hours of the stream (10775 ticks) a
/// median of 0.00, a mean of 0.26, 1.2 at the 95th percentile, 2.1 at the 99th and
/// 9.8 USD at most (while spot rose 500 USD in a minute); against the 4082 official
/// boundary values of a week a median of 0.00, a mean of 0.24, 1.10 at the 95th
/// percentile and 7.4 USD at most.
const TWAP_WINDOW_S: i64 = 60;
const TWAP_LAG_S: i64 = 3;
/// Longest run of missing spot seconds the reconstruction bridges. A missing second
/// counts as the geometric interpolation of its neighbours, as it does in the stream.
const MAX_HOLE_S: i64 = 10;
/// When the stream has no tick stamped exactly at a period boundary, the next one
/// within this time is the boundary value, provided the stream was also recorded
/// within this time before the boundary: a longer hole is an interruption of the
/// recording (the backfill after a reconnect covers the last minute), not a second
/// the stream skipped.
const BOUNDARY_LATE_MS: i64 = 10_000;
/// How long after a boundary its tick can still arrive (frames are 1-3 s behind).
const BOUNDARY_WAIT_MS: i64 = BOUNDARY_LATE_MS + 5_000;
/// A tick that arrives after newer ones is still put in its place when it is at most
/// this much older than the newest: frames overtake each other, and the backfill after
/// a reconnect (about a minute) brings what the connection before it lost.
const LATE_MS: i64 = 120_000;
/// The second connection of a stream waits this long before it connects, every time:
/// its backfill then covers the seconds the first one misses between its own backfill
/// and its first update, and the two are not replaced by the server at the same moment.
const SPARE_DELAY: Duration = Duration::from_secs(20);
/// A topic the server refuses is asked for again this often.
const REFUSED_RETRY: Duration = Duration::from_secs(300);

/// Where a TWAP value comes from: the recorded stream, or the spot ticks.
pub const SRC_STREAM: &str = "stream";
pub const SRC_ESTIMATE: &str = "estimate";

type Tick = (i64, f64);

#[derive(Default)]
struct Inner {
    /// Sorted by timestamp, strictly increasing.
    ticks: Vec<Tick>,
    /// Ticks not yet written to disk.
    unsaved: Vec<Tick>,
}

/// The recorded ticks of one price stream.
pub struct Ticks {
    dir: Option<PathBuf>,
    inner: RwLock<Inner>,
    /// Recently read day files for requests older than the in-memory window.
    days: Mutex<VecDeque<(i64, Arc<Vec<Tick>>)>>,
    /// Connections that are open right now.
    links: AtomicU32,
    pub connects: AtomicU64,
    pub last_rx_ms: AtomicI64,
}

impl Ticks {
    /// `dir = None` keeps everything in memory only.
    pub fn new(dir: Option<PathBuf>) -> Ticks {
        Ticks {
            dir,
            inner: RwLock::new(Inner::default()),
            days: Mutex::new(VecDeque::new()),
            links: AtomicU32::new(0),
            connects: AtomicU64::new(0),
            last_rx_ms: AtomicI64::new(0),
        }
    }

    /// Load the most recent ticks from disk.
    pub fn load_recent(&self, now: i64) {
        let Some(dir) = &self.dir else { return };
        let mut ticks = Vec::new();
        let mut day = (now - KEEP_MS).div_euclid(DAY_MS) * DAY_MS;
        while day <= now {
            ticks.extend(read_day(dir, day));
            day += DAY_MS;
        }
        ticks.retain(|t| t.0 >= now - KEEP_MS);
        ticks.sort_by_key(|t| t.0);
        ticks.dedup_by_key(|t| t.0);
        self.inner.write().ticks = ticks;
    }

    /// Record a tick. A timestamp that is already recorded is ignored (the first value
    /// stays), and so is a tick that comes more than two minutes late.
    pub fn push(&self, ts: i64, price: f64) {
        if !price.is_finite() || price <= 0.0 {
            return;
        }
        let mut g = self.inner.write();
        match g.ticks.last() {
            Some(l) if l.0 >= ts => {
                if l.0 - ts > LATE_MS {
                    return;
                }
                let Err(at) = g.ticks.binary_search_by_key(&ts, |t| t.0) else { return };
                g.ticks.insert(at, (ts, price));
            }
            _ => g.ticks.push((ts, price)),
        }
        // On disk a late tick follows newer ones: the files are sorted when read.
        g.unsaved.push((ts, price));
        let cutoff = ts - KEEP_MS;
        if g.ticks.len() > 4096 && g.ticks[0].0 < cutoff - 3_600_000 {
            let drop = g.ticks.partition_point(|t| t.0 < cutoff);
            g.ticks.drain(..drop);
        }
    }

    pub fn latest(&self) -> Option<Tick> {
        self.inner.read().ticks.last().copied()
    }

    pub fn len(&self) -> usize {
        self.inner.read().ticks.len()
    }

    /// Whether the stream is being received.
    pub fn connected(&self) -> bool {
        self.links.load(Ordering::Relaxed) > 0
    }

    /// Append unsaved ticks to their day files.
    pub fn flush(&self) {
        let Some(dir) = &self.dir else { return };
        let batch = std::mem::take(&mut self.inner.write().unsaved);
        if batch.is_empty() {
            return;
        }
        let mut i = 0;
        while i < batch.len() {
            let day = batch[i].0.div_euclid(DAY_MS);
            let j = i + batch[i..].iter().take_while(|t| t.0.div_euclid(DAY_MS) == day).count();
            let mut buf = Vec::with_capacity((j - i) * REC);
            for (ts, p) in &batch[i..j] {
                buf.extend_from_slice(&ts.to_le_bytes());
                buf.extend_from_slice(&p.to_le_bytes());
            }
            let path = dir.join(format!("{}.bin", day_string(day * DAY_MS)));
            let res = OpenOptions::new().create(true).append(true).open(&path).and_then(|mut f| f.write_all(&buf));
            if let Err(e) = res {
                tracing::warn!("could not write {}: {e}", path.display());
            }
            i = j;
        }
    }

    /// Ticks with timestamps in `[from, to]`, from memory or from day files.
    fn range(&self, from: i64, to: i64) -> Vec<Tick> {
        {
            let g = self.inner.read();
            if g.ticks.first().is_some_and(|f| f.0 <= from) || self.dir.is_none() {
                let a = g.ticks.partition_point(|t| t.0 < from);
                let b = g.ticks.partition_point(|t| t.0 <= to);
                return g.ticks[a..b].to_vec();
            }
        }
        // Older than the in-memory window: read the day files (small, cached).
        let mut out = Vec::new();
        let mut day = from.div_euclid(DAY_MS) * DAY_MS;
        while day <= to {
            let ticks = self.day(day);
            let a = ticks.partition_point(|t| t.0 < from);
            let b = ticks.partition_point(|t| t.0 <= to);
            out.extend_from_slice(&ticks[a..b]);
            day += DAY_MS;
        }
        // The current day's file may lag behind memory by the unflushed ticks.
        let g = self.inner.read();
        let after = out.last().map_or(from, |l| l.0 + 1);
        let a = g.ticks.partition_point(|t| t.0 < after);
        let b = g.ticks.partition_point(|t| t.0 <= to);
        out.extend_from_slice(&g.ticks[a..b]);
        out
    }

    fn day(&self, day: i64) -> Arc<Vec<Tick>> {
        // Only a day that is over is cached: today's file still grows, and a day yet
        // to come has none.
        let today = now_ms().div_euclid(DAY_MS) * DAY_MS;
        let mut cache = self.days.lock();
        if day < today
            && let Some(hit) = cache.iter().find(|(d, _)| *d == day) {
                return hit.1.clone();
            }
        let mut ticks = self.dir.as_ref().map(|d| read_day(d, day)).unwrap_or_default();
        ticks.sort_by_key(|t| t.0);
        ticks.dedup_by_key(|t| t.0);
        let ticks = Arc::new(ticks);
        if day < today {
            cache.push_back((day, ticks.clone()));
            while cache.len() > 4 {
                cache.pop_front();
            }
        }
        ticks
    }

    /// Last price at or before `ts` (not older than 30 s).
    pub fn at(&self, ts: i64) -> Option<f64> {
        let r = self.range(ts - MAX_STALE_MS, ts);
        r.last().map(|t| t.1)
    }

    /// One value per bucket: the last price before the bucket's end, `NaN` when the
    /// feed had no recent tick. `None` when there is no data for the range at all.
    pub fn series(&self, t0: i64, bucket: i64, n: usize) -> Option<Vec<f32>> {
        if n == 0 {
            return None;
        }
        let end = t0 + bucket * n as i64;
        let ticks = self.range(t0 - MAX_STALE_MS, end);
        if ticks.is_empty() {
            return None;
        }
        let mut out = vec![f32::NAN; n];
        let mut i = 0usize;
        let mut last: Option<Tick> = None;
        for (k, slot) in out.iter_mut().enumerate() {
            let be = t0 + bucket * (k as i64 + 1);
            while i < ticks.len() && ticks[i].0 < be {
                last = Some(ticks[i]);
                i += 1;
            }
            if let Some((ts, p)) = last
                && be - ts <= MAX_STALE_MS.max(bucket) {
                    *slot = p as f32;
                }
        }
        Some(out)
    }

    /// The TWAP as these (spot) ticks imply it, for times in `[from, to]`.
    pub fn twap_estimate(&self, from: i64, to: i64) -> TwapEstimate {
        let reach = (MAX_HOLE_S + 1) * 1000;
        let ticks = self.range(from - (TWAP_LAG_S + TWAP_WINDOW_S) * 1000 - reach, to + reach);
        TwapEstimate::new(ticks, from, to)
    }
}

/// The 60-second TWAP reconstructed from spot ticks. A value is averaged from the
/// ticks when it is asked for: the estimator costs what the ticks cost and nothing for
/// the time it spans, which a request can make as long as it likes.
pub struct TwapEstimate {
    /// The price of every second that has a tick: `(second, price)`, sorted.
    secs: Vec<Tick>,
    /// First and last second an estimate is given for.
    from: i64,
    to: i64,
    /// Latest second an estimate can exist for: the last tick plus the lag (without
    /// ticks, a second before the first one asked for).
    edge: i64,
}

impl TwapEstimate {
    /// `ticks` sorted by time; they should reach a little beyond what `[from, to]`
    /// needs so that holes at the ends can be filled.
    fn new(mut ticks: Vec<Tick>, from: i64, to: i64) -> TwapEstimate {
        // Timestamps are whole seconds; one that is not counts for the second it is
        // in, and the last tick of a second is that second's price.
        for t in &mut ticks {
            t.0 = t.0.div_euclid(1000);
        }
        ticks.dedup_by(|later, kept| {
            let same = later.0 == kept.0;
            if same {
                kept.1 = later.1;
            }
            same
        });
        let (from, to) = (from.div_euclid(1000), to.div_euclid(1000));
        let edge = ticks.last().map_or(from - 1, |l| l.0 + TWAP_LAG_S);
        TwapEstimate { secs: ticks, from, to, edge }
    }

    /// The estimate at `t` (taken at its whole second): the mean of the 60 spot seconds
    /// from `t - 62 s` to `t - 3 s`. `None` when one of them has no price.
    pub fn at(&self, t: i64) -> Option<f64> {
        let s = t.div_euclid(1000);
        if s < self.from || s > self.to {
            return None;
        }
        let (lo, hi) = (s - TWAP_LAG_S - TWAP_WINDOW_S + 1, s - TWAP_LAG_S);
        let first = self.secs.partition_point(|tick| tick.0 < lo);
        // Subtracted from every price before summing, to keep the sum small and exact.
        let base = self.secs.get(first)?.1;
        let mut prev = first.checked_sub(1).map(|i| self.secs[i]);
        let mut total = 0.0f64;
        // First second of the window that is not summed yet.
        let mut next = lo;
        for &(sec, p) in &self.secs[first..] {
            if sec > next {
                // Seconds without a tick: a short hole is filled, a long one has no price.
                let (ps, pp) = prev.filter(|prev| sec - prev.0 - 1 <= MAX_HOLE_S)?;
                let step = (p / pp).ln() / (sec - ps) as f64;
                for h in next..sec.min(hi + 1) {
                    total += pp * (step * (h - ps) as f64).exp() - base;
                }
            }
            if sec <= hi {
                total += p - base;
            }
            if sec >= hi {
                return Some(base + total / TWAP_WINDOW_S as f64);
            }
            prev = Some((sec, p));
            next = sec + 1;
        }
        None
    }
}

/// The TWAP that counts at the period boundary `t` and where it comes from: the
/// recorded tick stamped `t`, or the next one if the stream skipped that second;
/// without either, the reconstruction from `spot`. `None` before `t`, while the
/// boundary tick is still on its way, and when there is no data.
pub fn twap_at(spot: &Ticks, twap: &Ticks, t: i64, now: i64) -> Option<(f64, &'static str)> {
    if now < t {
        return None;
    }
    // While the boundary tick can still arrive - late, or on the other connection -
    // the one after it does not stand in for it.
    let waiting = now < t + BOUNDARY_WAIT_MS;
    let near = twap.range(t - BOUNDARY_LATE_MS, t + BOUNDARY_LATE_MS);
    let before = near.partition_point(|tick| tick.0 < t);
    if let Some(tick) = near.get(before)
        && (tick.0 == t || (before > 0 && !waiting)) {
            return Some((tick.1, SRC_STREAM));
        }
    // The stream was alive just before the boundary: its tick is still to come.
    if waiting && (before > 0 || twap.latest().is_some_and(|l| (t - MAX_STALE_MS..t).contains(&l.0))) {
        return None;
    }
    spot.twap_estimate(t, t).at(t).map(|v| (v, SRC_ESTIMATE))
}

/// The price series that accompany a market's buckets, one value per bucket each;
/// `None` for a series without a single value in the range.
#[derive(Default)]
pub struct Prices {
    /// Spot.
    pub btc: Option<Vec<f32>>,
    /// The recorded TWAP.
    pub twap: Option<Vec<f32>>,
    /// The reconstructed TWAP, only in the buckets the recorded one leaves empty.
    pub twap_est: Option<Vec<f32>>,
}

impl Prices {
    pub fn new(spot: &Ticks, twap: &Ticks, t0: i64, bucket: i64, n: usize) -> Prices {
        let rec = twap.series(t0, bucket, n).filter(|s| s.iter().any(|v| v.is_finite()));
        let missing = |k: &usize| rec.as_ref().is_none_or(|r| r[*k].is_nan());
        let end = |k: usize| t0 + bucket * (k as i64 + 1);
        let mut est = None;
        if let (Some(first), Some(last)) = ((0..n).find(missing), (0..n).rev().find(missing)) {
            let e = spot.twap_estimate(end(first) - 1000, end(last));
            let mut out = vec![f32::NAN; n];
            for k in (first..=last).filter(missing) {
                // The last whole second before the bucket's end; in a bucket that is
                // still filling, the latest second the spot ticks reach.
                let s = (end(k) - 1).div_euclid(1000).min(e.edge) * 1000;
                if end(k) - s <= MAX_STALE_MS.max(bucket)
                    && let Some(v) = e.at(s) {
                        out[k] = v as f32;
                    }
            }
            est = Some(out).filter(|s| s.iter().any(|v| v.is_finite()));
        }
        Prices { btc: spot.series(t0, bucket, n), twap: rec, twap_est: est }
    }
}

fn read_day(dir: &std::path::Path, day: i64) -> Vec<Tick> {
    let path = dir.join(format!("{}.bin", day_string(day)));
    let Ok(bytes) = fs::read(&path) else { return Vec::new() };
    bytes
        .as_chunks::<REC>().0.iter()
        .map(|c| {
            let mut a = [0u8; 8];
            let mut b = [0u8; 8];
            a.copy_from_slice(&c[..8]);
            b.copy_from_slice(&c[8..]);
            (i64::from_le_bytes(a), f64::from_le_bytes(b))
        })
        .filter(|(ts, p)| *ts > 0 && p.is_finite() && *p > 0.0)
        .collect()
}

// ---- feed ------------------------------------------------------------------------------

/// One of the price streams of the RTDS socket.
pub struct Stream {
    /// For log messages.
    name: &'static str,
    topic: &'static str,
    parse: fn(&str) -> Vec<Tick>,
    /// What its absence means, for the warning when the server no longer has it
    /// (empty: no warning, another connection of the stream gives it).
    without: &'static str,
    /// Wait before every connection attempt.
    delay: Duration,
}

pub const SPOT: Stream = Stream {
    name: "BTC price",
    topic: SPOT_TOPIC,
    parse: parse_frame,
    without: "the dashboard shows no BTC price",
    delay: Duration::ZERO,
};
pub const TWAP: Stream = Stream {
    name: "BTC TWAP",
    topic: TWAP_TOPIC,
    parse: parse_twap_frame,
    without: "the dashboard falls back to the estimate from the spot price",
    delay: Duration::ZERO,
};
/// The TWAP once more, on a connection of its own. A connection now and then loses a
/// tick, and every reconnect leaves a hole of a second or two; when that tick is the
/// one at a period boundary, the next one would pass for the price to beat. What one
/// connection loses the other delivers, and `Ticks::push` puts it in its place.
pub const TWAP_SPARE: Stream = Stream { name: "BTC TWAP (second connection)", without: "", delay: SPARE_DELAY, ..TWAP };

impl Stream {
    fn subscribe(&self) -> String {
        format!(r#"{{"action":"subscribe","subscriptions":[{{"topic":"{}","type":"*","filters":"{{\"symbol\":\"btc/usd\"}}"}}]}}"#, self.topic)
    }
}

#[derive(Deserialize)]
struct RtdsMsg {
    #[serde(default)]
    topic: Option<String>,
    #[serde(default)]
    payload: Option<RtdsPayload>,
}

#[derive(Deserialize)]
struct RtdsPayload {
    #[serde(default)]
    symbol: Option<String>,
    #[serde(default)]
    timestamp: Option<i64>,
    #[serde(default)]
    value: Option<Exact>,
    /// Averaging window in seconds; only TWAP frames have one.
    #[serde(default)]
    window_s: Option<i64>,
    /// Backfill sent right after subscribing.
    #[serde(default)]
    data: Option<Vec<RtdsPoint>>,
}

#[derive(Deserialize)]
struct RtdsPoint {
    timestamp: i64,
    value: Exact,
}

/// A price exactly as the stream states it. serde_json's own reading of a number is
/// off by its last binary digit for about 3% of these prices, and the TWAP at a period
/// boundary is meant to equal Polymarket's price to beat to the last digit: the
/// standard library reads the number's text instead.
struct Exact(f64);

impl<'de> Deserialize<'de> for Exact {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Exact, D::Error> {
        let text = <&RawValue>::deserialize(d)?.get();
        text.parse().map(Exact).map_err(serde::de::Error::custom)
    }
}

/// Ticks contained in one RTDS text frame, if `accept` lets its topic and averaging
/// window pass. Both streams can share a socket, so frames are told apart strictly.
fn ticks_of(text: &str, accept: impl Fn(&str, Option<i64>) -> bool) -> Vec<Tick> {
    let Ok(msg) = serde_json::from_str::<RtdsMsg>(text) else { return Vec::new() };
    let (Some(topic), Some(p)) = (msg.topic, msg.payload) else { return Vec::new() };
    if !accept(&topic, p.window_s) {
        return Vec::new();
    }
    if p.symbol.as_deref().is_some_and(|s| !s.eq_ignore_ascii_case("btc/usd")) {
        return Vec::new();
    }
    let mut out: Vec<Tick> = p.data.unwrap_or_default().into_iter().map(|d| (d.timestamp, d.value.0)).collect();
    if let (Some(ts), Some(v)) = (p.timestamp, p.value) {
        out.push((ts, v.0));
    }
    out
}

/// Spot ticks contained in one RTDS text frame.
pub fn parse_frame(text: &str) -> Vec<Tick> {
    ticks_of(text, |topic, window| matches!(topic, SPOT_TOPIC | SPOT_BACKFILL_TOPIC) && window.is_none())
}

/// 60-second TWAP ticks contained in one RTDS text frame.
pub fn parse_twap_frame(text: &str) -> Vec<Tick> {
    ticks_of(text, |topic, window| topic == TWAP_TOPIC && window.is_none_or(|w| w == TWAP_WINDOW_S))
}

/// The server does not serve the subscription: the topic is unknown to it, or it no
/// longer understands the request.
#[derive(Debug)]
struct Refused(String);

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "server answered: {}", self.0)
    }
}

impl std::error::Error for Refused {}

/// The server's message if `text` is its refusal of a subscription.
fn refusal(text: &str) -> Option<String> {
    let v: serde_json::Value = serde_json::from_str(text).ok()?;
    let msg = v.pointer("/body/message").or_else(|| v.get("message"))?.as_str()?;
    (msg.contains("not found") || msg.contains("Invalid request body")).then(|| msg.chars().take(160).collect())
}

/// Keep a price stream connected until shutdown.
pub async fn run(stream: &'static Stream, ticks: Arc<Ticks>, mut shutdown: watch::Receiver<bool>) {
    let mut backoff = Duration::from_millis(500);
    let mut refused = false;
    loop {
        if *shutdown.borrow() {
            return;
        }
        tokio::select! {
            _ = tokio::time::sleep(stream.delay) => {}
            _ = shutdown.changed() => return,
        }
        let started = std::time::Instant::now();
        let res = tokio::select! {
            r = session(stream, &ticks) => r,
            _ = shutdown.changed() => return,
        };
        if started.elapsed() > Duration::from_secs(60) {
            backoff = Duration::from_millis(500);
            refused = false;
        }
        let wait = match res {
            // The legacy price topics are deprecated and may be removed: say so once
            // and look again now and then instead of reconnecting in a loop.
            Err(e) if e.is::<Refused>() => {
                if !refused && !stream.without.is_empty() {
                    let mins = REFUSED_RETRY.as_secs() / 60;
                    tracing::warn!("{} stream is not available ({e}): {}; trying again every {mins} min", stream.name, stream.without);
                }
                refused = true;
                REFUSED_RETRY
            }
            Err(e) => {
                tracing::warn!("{} feed disconnected: {e:#}", stream.name);
                backoff
            }
            Ok(()) => backoff,
        };
        tokio::select! {
            _ = tokio::time::sleep(wait) => {}
            _ = shutdown.changed() => return,
        }
        backoff = (backoff * 2).min(Duration::from_secs(20));
    }
}

/// Counts a connection as open for as long as it lives.
struct Link<'a>(&'a Ticks);

impl<'a> Link<'a> {
    fn open(ticks: &'a Ticks) -> Link<'a> {
        ticks.links.fetch_add(1, Ordering::Relaxed);
        ticks.connects.fetch_add(1, Ordering::Relaxed);
        Link(ticks)
    }
}

impl Drop for Link<'_> {
    fn drop(&mut self) {
        self.0.links.fetch_sub(1, Ordering::Relaxed);
    }
}

async fn session(stream: &Stream, ticks: &Ticks) -> anyhow::Result<()> {
    let (ws, _) = tokio::time::timeout(Duration::from_secs(15), tokio_tungstenite::connect_async(RTDS_URL)).await??;
    let (mut tx, mut rx) = ws.split();
    tx.send(Message::text(stream.subscribe())).await?;
    let _link = Link::open(ticks);
    // Of this connection alone: the store may be fed by another one as well.
    let mut last_rx = now_ms();
    ticks.last_rx_ms.store(last_rx, Ordering::Relaxed);
    let mut ping = tokio::time::interval(Duration::from_secs(5));
    loop {
        tokio::select! {
            msg = rx.next() => match msg {
                Some(Ok(Message::Text(t))) => {
                    last_rx = now_ms();
                    ticks.last_rx_ms.store(last_rx, Ordering::Relaxed);
                    let got = (stream.parse)(t.as_str());
                    if got.is_empty()
                        && let Some(why) = refusal(t.as_str()) {
                            return Err(Refused(why).into());
                        }
                    for (ts, p) in got {
                        ticks.push(ts, p);
                    }
                }
                Some(Ok(Message::Ping(p))) => tx.send(Message::Pong(p)).await?,
                Some(Ok(Message::Close(_))) | None => anyhow::bail!("closed by server"),
                Some(Ok(_)) => {}
                Some(Err(e)) => return Err(e.into()),
            },
            _ = ping.tick() => {
                // The stream ticks every second; silence means the connection is dead.
                if now_ms() - last_rx > 20_000 {
                    anyhow::bail!("no data for 20 s");
                }
                tx.send(Message::text("ping")).await?;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::testutil::TempDir;

    const T: i64 = 1_794_927_600_000;

    #[test]
    fn parses_updates_and_backfill() {
        let update = r#"{"connection_id":"x","payload":{"full_accuracy_value":"64550229502701630000000","symbol":"btc/usd","timestamp":1794928081000,"value":64550.22950270163},"timestamp":1794928082034,"topic":"crypto_prices_chainlink","type":"update"}"#;
        assert_eq!(parse_frame(update), vec![(1_794_928_081_000, 64550.22950270163)]);
        let dump = r#"{"payload":{"data":[{"timestamp":1794928022000,"value":64552.3},{"timestamp":1794928023000,"value":64559.4}],"symbol":"btc/usd"},"topic":"crypto_prices","type":"subscribe"}"#;
        assert_eq!(parse_frame(dump).len(), 2);
        assert!(parse_frame("").is_empty());
        assert!(parse_frame("pong").is_empty());
        assert!(parse_frame(r#"{"payload":{"symbol":"eth/usd","timestamp":1,"value":2.0},"topic":"crypto_prices_chainlink"}"#).is_empty());
        assert!(parse_frame(r#"{"payload":{"symbol":"btc/usd","timestamp":1,"value":2.0},"topic":"comments"}"#).is_empty());
        assert!(parse_frame(r#"{"payload":{"symbol":"btc/usd","timestamp":1,"value":2.0}}"#).is_empty());
        assert!(parse_twap_frame(update).is_empty() && parse_twap_frame(dump).is_empty(), "spot is not TWAP");
    }

    #[test]
    fn twap_frames_are_told_apart_from_spot() {
        // As received: the backfill (cut to two of its 59 points) and an update.
        let dump = r#"{"payload":{"data":[{"full_accuracy_value":"60103038009552633069568","timestamp":1795646011000,"value":60103.038009552634},{"full_accuracy_value":"60103069397157643550720","timestamp":1795646013000,"value":60103.06939715764}],"symbol":"btc/usd","window_s":60},"timestamp":1795646070552,"topic":"crypto_prices_twap_sixty","type":"subscribe"}"#;
        let update = r#"{"connection_id":"gh4T1A627WeIKEibNA==","payload":{"full_accuracy_value":"60139183479541475573760","symbol":"btc/usd","timestamp":1795646400000,"value":60139.183479541476,"window_s":60},"timestamp":1795646400855,"topic":"crypto_prices_twap_sixty","type":"update"}"#;
        let got = parse_twap_frame(dump);
        assert_eq!(got.iter().map(|t| t.0).collect::<Vec<_>>(), vec![1_795_646_011_000, 1_795_646_013_000]);
        assert_eq!((got[0].1, got[1].1), (60103.038009552634, 60103.06939715764));
        assert_eq!(parse_twap_frame(update), vec![(1_795_646_400_000, 60139.183479541476)]);
        assert!(parse_frame(dump).is_empty() && parse_frame(update).is_empty(), "TWAP is not spot");
        // Another averaging window is another series, whatever topic it comes under.
        assert!(parse_twap_frame(&update.replace(r#""window_s":60"#, r#""window_s":30"#)).is_empty());
        assert!(parse_frame(&update.replace("crypto_prices_twap_sixty", "crypto_prices_chainlink")).is_empty());
        assert!(parse_twap_frame(&update.replace("crypto_prices_twap_sixty", "crypto_prices_twap")).is_empty());
        assert!(parse_twap_frame(&update.replace("btc/usd", "eth/usd")).is_empty());
        // The first frame after subscribing is empty.
        assert!(parse_twap_frame("").is_empty());
        assert_eq!(SPOT.subscribe(), r#"{"action":"subscribe","subscriptions":[{"topic":"crypto_prices_chainlink","type":"*","filters":"{\"symbol\":\"btc/usd\"}"}]}"#);
        assert_eq!(TWAP.subscribe(), r#"{"action":"subscribe","subscriptions":[{"topic":"crypto_prices_twap_sixty","type":"*","filters":"{\"symbol\":\"btc/usd\"}"}]}"#);

        // What the server answers when it does not have the topic, or the request is malformed.
        let unknown = r#"{"body":{"message":"leger GetTopics error: rpc error: code = NotFound desc = topic: crypto_prices_twap and type: * not found, status: rpc error: code = NotFound desc = topic: crypto_prices_twap and type: * not found"},"statusCode":401}"#;
        assert!(refusal(unknown).unwrap().starts_with("leger GetTopics error"));
        assert!(refusal(unknown).unwrap().len() <= 160);
        assert_eq!(refusal(r#"{"message": "Invalid request body", "connectionId":"gh4VX884OWeIKEiIxA==", "requestId":"HayEEGDgLPEEvmQ="}"#).as_deref(), Some("Invalid request body"));
        for fine in [update, dump, "", "pong", r#"{"message":"hello"}"#] {
            assert_eq!(refusal(fine), None, "{fine}");
        }
    }

    #[test]
    fn prices_are_read_to_the_last_digit() {
        // As received; serde_json alone reads each of these values one binary digit off.
        let twap = r#"{"connection_id":"gh4j4y_p7WeIKEh2XA==","payload":{"full_accuracy_value":"60104547768333473153024","symbol":"btc/usd","timestamp":1795649411000,"value":60104.547768333476,"window_s":60},"timestamp":1795649412209,"topic":"crypto_prices_twap_sixty","type":"update"}"#;
        let spot = r#"{"connection_id":"gh4j4w8VGWeIKEjRZA==","payload":{"full_accuracy_value":"60106609351311715000000","symbol":"btc/usd","timestamp":1795649405000,"value":60106.609351311716},"timestamp":1795649405904,"topic":"crypto_prices_chainlink","type":"update"}"#;
        assert_eq!(parse_twap_frame(twap), vec![(1_795_649_411_000, 60104.547768333476)]);
        assert_eq!(parse_frame(spot), vec![(1_795_649_405_000, 60106.609351311716)]);
        let dump = r#"{"payload":{"data":[{"timestamp":1795649405000,"value":60106.609351311716},{"timestamp":1795649406000,"value":6.0106609351311716e4}],"symbol":"btc/usd"},"topic":"crypto_prices","type":"subscribe"}"#;
        assert_eq!(parse_frame(dump), vec![(1_795_649_405_000, 60106.609351311716), (1_795_649_406_000, 60106.609351311716)]);
        // Anything but a number is not a price: the frame is ignored.
        for odd in [r#""60106.6""#, "null", "true", "[1]"] {
            assert!(parse_frame(&spot.replace("60106.609351311716", odd)).is_empty(), "{odd}");
        }
    }

    /// A store with one tick per listed second after `T`, priced by `price`.
    fn ticks(secs: impl IntoIterator<Item = i64>, price: impl Fn(i64) -> f64) -> Ticks {
        let t = Ticks::new(None);
        for s in secs {
            t.push(T + s * 1000, price(s));
        }
        t
    }

    #[test]
    fn twap_estimate_is_the_mean_of_sixty_spot_seconds_three_behind() {
        let est = |spot: &Ticks, s: i64| spot.twap_estimate(T + s * 1000, T + s * 1000).at(T + s * 1000);
        // Constant price: the same, exactly. Ticks from 0 s to 100 s serve 62 s .. 103 s.
        let flat = ticks(0..=100, |_| 64_000.25);
        assert_eq!(est(&flat, 62), Some(64_000.25));
        assert_eq!(est(&flat, 103), Some(64_000.25));
        assert_eq!((est(&flat, 61), est(&flat, 104)), (None, None));
        // A ramp of 1 USD per second: seconds s-62 .. s-3 average to the price at s - 32.5.
        let ramp = ticks(0..=300, |s| 64_000.0 + s as f64);
        assert_eq!(est(&ramp, 62), Some(64_029.5));
        assert_eq!(est(&ramp, 300), Some(64_267.5));
        // One estimator serves a whole range; a time within a second counts as that second.
        let e = ramp.twap_estimate(T + 100_000, T + 200_000);
        for s in [100, 101, 150, 200] {
            assert_eq!(e.at(T + s * 1000), Some(64_000.0 + s as f64 - 32.5), "{s}");
        }
        assert_eq!(e.at(T + 150_999), e.at(T + 150_000));
        assert_eq!((e.at(T + 99_000), e.at(T + 201_000)), (None, None), "outside the range it was built for");
        assert_eq!(Ticks::new(None).twap_estimate(T, T + 60_000).at(T), None);
    }

    #[test]
    fn twap_estimate_bridges_short_holes_only() {
        let est = |spot: &Ticks, s: i64| spot.twap_estimate(T + s * 1000, T + s * 1000).at(T + s * 1000);
        // One missing second is worth the geometric mean of its neighbours: 200 here.
        let step = ticks((0..=100).filter(|s| *s != 30), |s| if s < 30 { 100.0 } else { 400.0 });
        let want = (30.0 * 100.0 + 200.0 + 29.0 * 400.0) / 60.0;
        assert!((est(&step, 62).unwrap() - want).abs() < 1e-9, "{:?} vs {want}", est(&step, 62));
        // On a price that grows geometrically the filling is exact, for up to 10 seconds.
        let grow = |s: i64| 60_000.0 * (s as f64 * 1e-5).exp();
        let whole = ticks(-70..=200, grow);
        let ten = ticks((-70..=200).filter(|s| !(21..=30).contains(s)), grow);
        for s in [23, 24, 60, 92, 93, 94] {
            assert!((est(&ten, s).unwrap() - est(&whole, s).unwrap()).abs() < 1e-7, "{s}");
        }
        // Eleven are too many: no estimate while the window touches the hole.
        let eleven = ticks((-70..=200).filter(|s| !(21..=31).contains(s)), grow);
        assert_eq!(est(&eleven, 23), est(&whole, 23));
        assert_eq!((est(&eleven, 24), est(&eleven, 60), est(&eleven, 93)), (None, None, None));
        assert!((est(&eleven, 94).unwrap() - est(&whole, 94).unwrap()).abs() < 1e-7);
        // Timestamps off the whole second count for their second; the last one wins.
        let odd = Ticks::new(None);
        for s in 0..=100 {
            if s == 5 {
                odd.push(T + 5_000, 1.0);
            }
            odd.push(T + s * 1000 + 400, 64_000.25);
        }
        assert_eq!(est(&odd, 62), Some(64_000.25));
    }

    #[test]
    fn boundary_value_is_the_tick_at_the_boundary_or_the_next_one() {
        let spot = ticks(-70..=20, |_| 64_100.0);
        let stream = |secs: &[i64]| ticks(secs.iter().copied(), |s| 63_990.0 + s as f64);
        let late = T + 3_600_000;
        // The tick stamped at the boundary; never the one before it.
        assert_eq!(twap_at(&spot, &stream(&[-1, 0, 1]), T, T + 2_000), Some((63_990.0, SRC_STREAM)));
        assert_eq!(twap_at(&spot, &stream(&[-1, 0, 1]), T, late), Some((63_990.0, SRC_STREAM)));
        // The stream skipped that second: the next tick, up to 10 s later.
        assert_eq!(twap_at(&spot, &stream(&[-1, 2, 3]), T, late), Some((63_992.0, SRC_STREAM)));
        assert_eq!(twap_at(&spot, &stream(&[-10, 10]), T, late), Some((64_000.0, SRC_STREAM)));
        // Later than that (or no stream at all): reconstructed from spot.
        assert_eq!(twap_at(&spot, &stream(&[-1, 11]), T, late), Some((64_100.0, SRC_ESTIMATE)));
        // Recording that only begins after the boundary (a restart, with the stream's
        // backfill starting there) says nothing about the boundary itself ...
        assert_eq!(twap_at(&spot, &stream(&[2, 3, 4]), T, late), Some((64_100.0, SRC_ESTIMATE)));
        assert_eq!(twap_at(&spot, &stream(&[-11, 2, 3]), T, late), Some((64_100.0, SRC_ESTIMATE)));
        // ... unless it begins exactly on it.
        assert_eq!(twap_at(&spot, &stream(&[0, 1]), T, late), Some((63_990.0, SRC_STREAM)));
        assert_eq!(twap_at(&spot, &Ticks::new(None), T, T), Some((64_100.0, SRC_ESTIMATE)));
        assert_eq!(twap_at(&spot, &stream(&[-40]), T, T + 1_000), Some((64_100.0, SRC_ESTIMATE)), "a stream that went silent is not waited for");
        // The boundary frame is 1-3 s behind, and the one after it can overtake it or
        // come without it (it then arrives on the other connection): nothing until
        // it is there, then its value.
        let live = stream(&[-2, -1]);
        assert_eq!(twap_at(&spot, &live, T, T + 1_000), None);
        live.push(T + 1_000, 63_996.5);
        assert_eq!(twap_at(&spot, &live, T, T + 2_000), None);
        live.push(T, 63_995.5);
        assert_eq!(twap_at(&spot, &live, T, T + 2_500), Some((63_995.5, SRC_STREAM)));
        // If it never comes: after 15 s the next tick, and without one the estimate.
        assert_eq!(twap_at(&spot, &stream(&[-2, -1, 1]), T, T + 14_999), None);
        assert_eq!(twap_at(&spot, &stream(&[-2, -1, 1]), T, T + 15_000), Some((63_991.0, SRC_STREAM)));
        assert_eq!(twap_at(&spot, &stream(&[-1, 11]), T, T + 14_999), None);
        assert_eq!(twap_at(&spot, &stream(&[-1, 11]), T, T + 15_000), Some((64_100.0, SRC_ESTIMATE)));
        assert_eq!(twap_at(&spot, &stream(&[-2, -1]), T, T + 14_999), None);
        assert_eq!(twap_at(&spot, &stream(&[-2, -1]), T, T + 15_000), Some((64_100.0, SRC_ESTIMATE)));
        // Nothing before the boundary itself, and nothing without data.
        assert_eq!(twap_at(&spot, &stream(&[-1, 0, 1]), T, T - 1), None);
        assert_eq!(twap_at(&Ticks::new(None), &Ticks::new(None), T, late), None);
        assert_eq!(twap_at(&ticks((-70..=20).filter(|s| !(-30..=-15).contains(s)), |_| 64_000.0), &Ticks::new(None), T, late), None);
    }

    #[test]
    fn price_series_fill_the_twap_from_spot_where_it_was_not_recorded() {
        let spot = ticks(-70..=20, |s| 64_000.0 + s as f64);
        // Recorded from 5 s to 9 s only: 1 s buckets [T, T+1s), ... take the tick before their end.
        let twap = ticks(5..=9, |s| 63_000.0 + s as f64);
        let p = Prices::new(&spot, &twap, T, 1000, 12);
        assert_eq!(p.btc.unwrap()[..3], [64_000.0, 64_001.0, 64_002.0]);
        let (rec, est) = (p.twap.unwrap(), p.twap_est.unwrap());
        assert!(rec[..5].iter().all(|v| v.is_nan()));
        assert_eq!(rec[5..], [63_005.0, 63_006.0, 63_007.0, 63_008.0, 63_009.0, 63_009.0, 63_009.0], "the last tick is carried like the spot price");
        // The estimate only where the recording has nothing: bucket k holds the one at T + k s.
        assert_eq!(est[..5], [63_967.5, 63_968.5, 63_969.5, 63_970.5, 63_971.5]);
        assert!(est[5..].iter().all(|v| v.is_nan()));
        // A recording that covers every bucket needs no estimate, and one without a value in the range is left out.
        let p = Prices::new(&spot, &twap, T + 5_000, 1000, 5);
        assert!(p.twap.is_some() && p.twap_est.is_none());
        let p = Prices::new(&spot, &twap, T - 5_000, 1000, 5);
        assert!(p.twap.is_none());
        assert_eq!(p.twap_est.unwrap(), [63_962.5, 63_963.5, 63_964.5, 63_965.5, 63_966.5]);
        // Wide buckets: the estimate at the last whole second before the bucket's end
        // (T - 1 s, T + 9 s, T + 19 s). Where the spot ticks end, the latest one they
        // give (T + 23 s, three after the last tick), kept for 30 s like the spot price.
        let p = Prices::new(&spot, &Ticks::new(None), T - 10_000, 10_000, 7);
        let est = p.twap_est.unwrap();
        assert_eq!(est[..6], [63_966.5, 63_976.5, 63_986.5, 63_990.5, 63_990.5, 63_990.5]);
        assert!(est[6].is_nan());
        assert!(p.btc.unwrap()[6].is_nan());
        // No spot, no estimate.
        let p = Prices::new(&Ticks::new(None), &Ticks::new(None), T, 1000, 5);
        assert!(p.btc.is_none() && p.twap.is_none() && p.twap_est.is_none());
        assert!(Prices::new(&spot, &twap, T, 1000, 0).twap_est.is_none());
    }

    #[test]
    fn estimate_costs_the_ticks_not_the_time_asked_for() {
        // 2000 steps of 10^10 ms from 1970 on, 634 years: a price per second of that
        // range would be 400 GB. The 91 ticks all lie in step 179.
        let spot = ticks(-70..=20, |s| 64_000.0 + s as f64);
        let p = Prices::new(&spot, &Ticks::new(None), 0, 10_000_000_000, 2000);
        let est = p.twap_est.unwrap();
        let k = (T / 10_000_000_000) as usize;
        assert_eq!(est[k], 63_990.5, "the latest second the ticks reach, T + 23 s");
        assert_eq!(est.iter().filter(|v| v.is_finite()).count(), 1);
        assert_eq!(p.btc.unwrap()[k], 64_020.0);
        let e = spot.twap_estimate(0, T + 1_000_000_000_000);
        assert_eq!((e.at(T), e.at(T + 23_000), e.at(T + 24_000), e.at(1_000)), (Some(63_967.5), Some(63_990.5), None, None));
    }

    #[test]
    fn series_takes_last_tick_before_bucket_end() {
        let btc = Ticks::new(None);
        for i in 0..10 {
            btc.push(T + i * 1000, 64_000.0 + i as f64);
        }
        btc.push(T + 3000, 1.0); // a second already recorded, or one far too late: ignored
        btc.push(T + 8000 - LATE_MS, 1.0);
        btc.push(T + 100_000, f64::NAN);
        assert_eq!(btc.len(), 10);
        assert_eq!(btc.latest(), Some((T + 9000, 64_009.0)));
        // 2 s buckets: [T, T+2s) -> tick at T+1s, ...
        assert_eq!(btc.series(T, 2000, 5).unwrap(), vec![64_001.0, 64_003.0, 64_005.0, 64_007.0, 64_009.0]);
        // Sub-second buckets repeat the latest tick.
        assert_eq!(btc.series(T + 1000, 500, 3).unwrap(), vec![64_001.0, 64_001.0, 64_002.0]);
        assert_eq!(btc.at(T + 4999), Some(64_004.0));
        assert_eq!(btc.at(T - 1), None);
        // Stale: nothing within 30 s before the bucket end.
        let late = btc.series(T + 9000, 10_000, 6).unwrap();
        assert_eq!(late[..3], [64_009.0, 64_009.0, 64_009.0]);
        assert!(late[3].is_nan() && late[5].is_nan());
        assert!(btc.series(T + 10_000_000, 1000, 5).is_none());
        assert!(btc.series(T, 1000, 0).is_none());
    }

    #[test]
    fn late_ticks_are_put_in_their_place() {
        let tmp = TempDir::new("btc-late");
        let all = [100.0, 101.0, 102.0, 103.0, 104.0];
        let t = Ticks::new(Some(tmp.0.clone()));
        for s in [0, 1, 3, 4] {
            t.push(T + s * 1000, 100.0 + s as f64);
        }
        // Overtaken by the frame after it, lost on one connection and delivered by the
        // other, or brought by the backfill after a reconnect.
        t.push(T + 2000, 102.0);
        t.push(T + 2000, 1.0);
        assert_eq!((t.len(), t.latest()), (5, Some((T + 4000, 104.0))));
        assert_eq!(t.series(T, 1000, 5).unwrap(), all);
        t.push(T + 4000 - LATE_MS, 99.0);
        t.push(T + 3999 - LATE_MS, 1.0);
        assert_eq!((t.len(), t.at(T + 4000 - LATE_MS)), (6, Some(99.0)));
        // The file has the ticks as they came; whoever reads it sorts them.
        t.flush();
        assert_eq!(read_day(&tmp.0, T.div_euclid(DAY_MS) * DAY_MS).iter().map(|t| t.1).collect::<Vec<_>>(), [100.0, 101.0, 103.0, 104.0, 102.0, 99.0]);
        let again = Ticks::new(Some(tmp.0.clone()));
        again.load_recent(T + 10_000);
        assert_eq!(again.series(T, 1000, 5).unwrap(), all);
        let fresh = Ticks::new(Some(tmp.0.clone()));
        fresh.push(T + 60_000, 200.0);
        assert_eq!(fresh.series(T, 1000, 5).unwrap(), all);
    }

    #[test]
    fn a_day_yet_to_come_is_read_again_when_it_has_come() {
        let tmp = TempDir::new("btc-days");
        let t = Ticks::new(Some(tmp.0.clone()));
        let today = now_ms().div_euclid(DAY_MS) * DAY_MS;
        let write = |day: i64, price: f64| {
            let rec = [(day + 1000).to_le_bytes(), price.to_le_bytes()].concat();
            fs::write(tmp.0.join(format!("{}.bin", day_string(day))), rec).unwrap();
        };
        // A view that reaches into tomorrow, and back to a day that is over, finds no file for either.
        assert!(t.series(today - DAY_MS, 3_600_000, 72).is_none());
        for (day, price) in [(today - DAY_MS, 1.0), (today, 2.0), (today + DAY_MS, 3.0)] {
            write(day, price);
        }
        // Tomorrow's and today's are read as they are now; the finished day is remembered.
        assert_eq!(t.at(today + DAY_MS + 2000), Some(3.0));
        assert_eq!(t.at(today + 2000), Some(2.0));
        assert_eq!(t.at(today - DAY_MS + 2000), None);
    }

    #[test]
    fn persists_by_day_and_reloads() {
        let tmp = TempDir::new("btc");
        let day2 = (T.div_euclid(DAY_MS) + 1) * DAY_MS;
        {
            let btc = Ticks::new(Some(tmp.0.clone()));
            btc.push(day2 - 2000, 100.0);
            btc.push(day2 - 1000, 101.0);
            btc.push(day2, 102.0);
            btc.flush();
            btc.push(day2 + 1000, 103.0);
            btc.flush();
            btc.flush();
        }
        assert_eq!(fs::metadata(tmp.0.join("2026-11-17.bin")).unwrap().len(), 32);
        assert_eq!(fs::metadata(tmp.0.join("2026-11-18.bin")).unwrap().len(), 32);
        let btc = Ticks::new(Some(tmp.0.clone()));
        btc.load_recent(day2 + 5000);
        assert_eq!(btc.len(), 4);
        assert_eq!(btc.series(day2 - 2000, 1000, 4).unwrap(), vec![100.0, 101.0, 102.0, 103.0]);
        // A request older than what is in memory falls back to the day files.
        let fresh = Ticks::new(Some(tmp.0.clone()));
        fresh.push(day2 + 60_000, 200.0);
        assert_eq!(fresh.series(day2 - 2000, 1000, 4).unwrap(), vec![100.0, 101.0, 102.0, 103.0]);
        assert_eq!(fresh.at(day2 - 500), Some(101.0));
    }
}
