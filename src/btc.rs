//! BTC/USD reference price: Polymarket's real-time data stream of the Chainlink feed
//! (one tick per second), the same source family the Up/Down markets resolve on.
//!
//! The price is context for the dashboard only; recording works without it.

use std::collections::VecDeque;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use parking_lot::{Mutex, RwLock};
use serde::Deserialize;
use tokio::sync::watch;
use tokio_tungstenite::tungstenite::Message;

use crate::timeutil::{day_string, now_ms};

pub const RTDS_URL: &str = "wss://ws-live-data.polymarket.com";
const SUBSCRIBE: &str = r#"{"action":"subscribe","subscriptions":[{"topic":"crypto_prices_chainlink","type":"*","filters":"{\"symbol\":\"btc/usd\"}"}]}"#;
/// Ticks kept in memory (and reloaded at startup): a bit more than two days.
const KEEP_MS: i64 = 50 * 3_600_000;
/// A price older than this is not used for a bucket.
const MAX_STALE_MS: i64 = 30_000;
const DAY_MS: i64 = 86_400_000;
const REC: usize = 16;

type Tick = (i64, f64);

#[derive(Default)]
struct Inner {
    /// Sorted by timestamp, strictly increasing.
    ticks: Vec<Tick>,
    /// Ticks not yet written to disk.
    unsaved: Vec<Tick>,
}

pub struct Btc {
    dir: Option<PathBuf>,
    inner: RwLock<Inner>,
    /// Recently read day files for requests older than the in-memory window.
    days: Mutex<VecDeque<(i64, Arc<Vec<Tick>>)>>,
    pub connected: AtomicBool,
    pub connects: AtomicU64,
    pub last_rx_ms: AtomicI64,
}

impl Btc {
    /// `dir = None` keeps everything in memory only.
    pub fn new(dir: Option<PathBuf>) -> Btc {
        Btc {
            dir,
            inner: RwLock::new(Inner::default()),
            days: Mutex::new(VecDeque::new()),
            connected: AtomicBool::new(false),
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

    /// Record a tick. Out-of-order and duplicate timestamps are ignored.
    pub fn push(&self, ts: i64, price: f64) {
        if !price.is_finite() || price <= 0.0 {
            return;
        }
        let mut g = self.inner.write();
        if g.ticks.last().is_some_and(|l| l.0 >= ts) {
            return;
        }
        g.ticks.push((ts, price));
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
        let today = now_ms().div_euclid(DAY_MS) * DAY_MS;
        let mut cache = self.days.lock();
        if day != today
            && let Some(hit) = cache.iter().find(|(d, _)| *d == day) {
                return hit.1.clone();
            }
        let mut ticks = self.dir.as_ref().map(|d| read_day(d, day)).unwrap_or_default();
        ticks.sort_by_key(|t| t.0);
        ticks.dedup_by_key(|t| t.0);
        let ticks = Arc::new(ticks);
        if day != today {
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
    value: Option<f64>,
    /// Backfill sent right after subscribing.
    #[serde(default)]
    data: Option<Vec<RtdsPoint>>,
}

#[derive(Deserialize)]
struct RtdsPoint {
    timestamp: i64,
    value: f64,
}

/// Ticks contained in one RTDS text frame.
pub fn parse_frame(text: &str) -> Vec<Tick> {
    let Ok(msg) = serde_json::from_str::<RtdsMsg>(text) else { return Vec::new() };
    let Some(p) = msg.payload else { return Vec::new() };
    if msg.topic.as_deref().is_some_and(|t| !t.starts_with("crypto_prices")) {
        return Vec::new();
    }
    if p.symbol.as_deref().is_some_and(|s| !s.eq_ignore_ascii_case("btc/usd")) {
        return Vec::new();
    }
    let mut out: Vec<Tick> = p.data.unwrap_or_default().into_iter().map(|d| (d.timestamp, d.value)).collect();
    if let (Some(ts), Some(v)) = (p.timestamp, p.value) {
        out.push((ts, v));
    }
    out
}

/// Keep the price stream connected until shutdown.
pub async fn run(btc: Arc<Btc>, mut shutdown: watch::Receiver<bool>) {
    let mut backoff = Duration::from_millis(500);
    loop {
        if *shutdown.borrow() {
            return;
        }
        let started = std::time::Instant::now();
        let res = tokio::select! {
            r = session(&btc) => r,
            _ = shutdown.changed() => return,
        };
        btc.connected.store(false, Ordering::Relaxed);
        if let Err(e) = res {
            tracing::warn!("BTC price feed disconnected: {e:#}");
        }
        if started.elapsed() > Duration::from_secs(60) {
            backoff = Duration::from_millis(500);
        }
        tokio::select! {
            _ = tokio::time::sleep(backoff) => {}
            _ = shutdown.changed() => return,
        }
        backoff = (backoff * 2).min(Duration::from_secs(20));
    }
}

async fn session(btc: &Btc) -> anyhow::Result<()> {
    let (ws, _) = tokio::time::timeout(Duration::from_secs(15), tokio_tungstenite::connect_async(RTDS_URL)).await??;
    let (mut tx, mut rx) = ws.split();
    tx.send(Message::text(SUBSCRIBE)).await?;
    btc.connected.store(true, Ordering::Relaxed);
    btc.connects.fetch_add(1, Ordering::Relaxed);
    btc.last_rx_ms.store(now_ms(), Ordering::Relaxed);
    let mut ping = tokio::time::interval(Duration::from_secs(5));
    loop {
        tokio::select! {
            msg = rx.next() => match msg {
                Some(Ok(Message::Text(t))) => {
                    btc.last_rx_ms.store(now_ms(), Ordering::Relaxed);
                    for (ts, p) in parse_frame(t.as_str()) {
                        btc.push(ts, p);
                    }
                }
                Some(Ok(Message::Ping(p))) => tx.send(Message::Pong(p)).await?,
                Some(Ok(Message::Close(_))) | None => anyhow::bail!("closed by server"),
                Some(Ok(_)) => {}
                Some(Err(e)) => return Err(e.into()),
            },
            _ = ping.tick() => {
                // The stream ticks every second; silence means the connection is dead.
                if now_ms() - btc.last_rx_ms.load(Ordering::Relaxed) > 20_000 {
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
    }

    #[test]
    fn series_takes_last_tick_before_bucket_end() {
        let btc = Btc::new(None);
        for i in 0..10 {
            btc.push(T + i * 1000, 64_000.0 + i as f64);
        }
        btc.push(T + 3000, 1.0); // duplicate / out of order: ignored
        btc.push(T + 2500, 1.0);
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
    fn persists_by_day_and_reloads() {
        let tmp = TempDir::new("btc");
        let day2 = (T.div_euclid(DAY_MS) + 1) * DAY_MS;
        {
            let btc = Btc::new(Some(tmp.0.clone()));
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
        let btc = Btc::new(Some(tmp.0.clone()));
        btc.load_recent(day2 + 5000);
        assert_eq!(btc.len(), 4);
        assert_eq!(btc.series(day2 - 2000, 1000, 4).unwrap(), vec![100.0, 101.0, 102.0, 103.0]);
        // A request older than what is in memory falls back to the day files.
        let fresh = Btc::new(Some(tmp.0.clone()));
        fresh.push(day2 + 60_000, 200.0);
        assert_eq!(fresh.series(day2 - 2000, 1000, 4).unwrap(), vec![100.0, 101.0, 102.0, 103.0]);
        assert_eq!(fresh.at(day2 - 500), Some(101.0));
    }
}
