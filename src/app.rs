//! Application state and the background jobs that keep the recording going:
//! discovery of new markets, the disk writer, finalization and retention.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use parking_lot::Mutex;
use tokio::sync::{Semaphore, mpsc, watch};

use crate::btc::Ticks;
use crate::config::Config;
use crate::event::{GAP_RESTART, WIN_UNKNOWN};
use crate::feed::Feed;
use crate::gamma::{Gamma, GammaMarket};
use crate::ingest::NewMarket;
use crate::mlog::{LogView, MarketLog};
use crate::registry::{Market, MarketMeta, PERIOD_MS, Registry, id_from_slug, winner_name};
use crate::store::Store;
use crate::timeutil::now_ms;

/// Markets are created ~23h52m ahead; look a little beyond a full day.
const LOOKAHEAD_MS: i64 = 24 * 3_600_000 + 600_000;
/// Also pick up markets that ended recently and may still be settling.
const LOOKBACK_MS: i64 = 20 * 60_000;
const DISCOVERY_EVERY: Duration = Duration::from_secs(20);
/// Resolution normally arrives ~2m20s after the period ends. Past this, ask Gamma.
const OVERDUE_MS: i64 = 4 * 60_000;
/// Stop waiting for a resolution after this long and close the recording.
const GIVE_UP_MS: i64 = 2 * 3_600_000;

#[derive(Default)]
pub struct JobStatus {
    pub last_ok_ms: AtomicI64,
    pub errors: AtomicU64,
    pub last_error: Mutex<String>,
}

impl JobStatus {
    fn ok(&self) {
        self.last_ok_ms.store(now_ms(), Ordering::Relaxed);
    }
    fn fail(&self, what: &str, e: &anyhow::Error) {
        self.errors.fetch_add(1, Ordering::Relaxed);
        let msg = format!("{e:#}");
        let mut last = self.last_error.lock();
        if *last != msg {
            tracing::warn!("{what}: {msg}");
        }
        *last = msg;
    }
}

pub struct App {
    pub cfg: Config,
    pub reg: Arc<Registry>,
    pub store: Arc<Store>,
    /// BTC/USD spot price.
    pub btc: Arc<Ticks>,
    /// Its 60-second TWAP, which the markets resolve on.
    pub twap: Arc<Ticks>,
    pub feed: Feed,
    pub gamma: Gamma,
    pub started_ms: i64,
    pub discovery: JobStatus,
    pub writer: JobStatus,
    pub bytes_written: AtomicU64,
    pub disk_bytes: AtomicU64,
    /// Feed frames per second, sampled once a second.
    pub frames_per_sec: AtomicU64,
    /// Limits concurrent log replays for the HTTP API.
    pub agg_slots: Arc<Semaphore>,
    /// Period ids Gamma did not return (or returned without what was asked for), with
    /// the time to ask again.
    retry_after: Mutex<HashMap<i64, i64>>,
}

impl App {
    pub fn new(cfg: Config, reg: Arc<Registry>, store: Arc<Store>, btc: Arc<Ticks>, twap: Arc<Ticks>, feed: Feed) -> Result<App> {
        let gamma = Gamma::new(&cfg.gamma_url)?;
        Ok(App {
            cfg,
            reg,
            store,
            btc,
            twap,
            feed,
            gamma,
            started_ms: now_ms(),
            discovery: JobStatus::default(),
            writer: JobStatus::default(),
            bytes_written: AtomicU64::new(0),
            disk_bytes: AtomicU64::new(0),
            frames_per_sec: AtomicU64::new(0),
            agg_slots: Arc::new(Semaphore::new(4)),
            retry_after: Mutex::new(HashMap::new()),
        })
    }

    /// Start recording markets. Returns how many were new.
    pub fn add_markets(&self, items: Vec<(MarketMeta, Option<u16>)>) -> usize {
        let mut added = 0;
        for (meta, tick_bp) in items {
            let Some(m) = self.reg.register(&meta, MarketLog::new()) else { continue };
            if let Some(t) = tick_bp {
                m.log.lock().on_tick(now_ms(), t);
            }
            added += 1;
        }
        if added > 0 {
            // Subscribe them where they belong right away rather than at the next tick.
            self.feed.plan(&self.reg, now_ms());
        }
        added
    }

    /// Frozen log of a finished market, from cache or disk.
    pub fn archived_view(&self, id: i64) -> Result<Arc<LogView>> {
        if let Some(v) = self.reg.cache_get(id) {
            return Ok(v);
        }
        let view = match self.store.read_events(id)? {
            Some(bytes) => MarketLog::load(&bytes).with_context(|| format!("event log of market {id}"))?.0.freeze(),
            None => MarketLog::new().freeze(),
        };
        let view = Arc::new(view);
        self.reg.cache_put(id, view.clone());
        Ok(view)
    }

    // ---- discovery ---------------------------------------------------------------------

    /// Ask Gamma for markets that should exist but are unknown, and for the outcome of
    /// markets whose resolution was missed.
    pub async fn discover(&self) -> Result<()> {
        let now = now_ms();
        let first = (now - LOOKBACK_MS).div_euclid(PERIOD_MS) * 300;
        let last = (now + LOOKAHEAD_MS).div_euclid(PERIOD_MS) * 300;
        let (missing, unsourced): (Vec<i64>, Vec<i64>) = {
            let retry = self.retry_after.lock();
            let due = |id: &i64| retry.get(id).is_none_or(|at| *at <= now);
            let missing = (first..=last).step_by(300).filter(|id| !self.reg.knows(*id) && due(id)).collect();
            // Markets known without their resolution source (announced by the feed, or
            // recorded before it was kept) are asked for in the same request.
            let lacks = |m: &Arc<Market>| due(&m.id) && m.details.lock().resolution_source.is_none();
            (missing, self.reg.active().iter().filter(|m| lacks(m)).map(|m| m.id).collect())
        };
        if !missing.is_empty() || !unsourced.is_empty() {
            let found = self.gamma.by_ids(&[missing.as_slice(), unsourced.as_slice()].concat(), false).await?;
            self.note_sources(&found);
            let items: Vec<(MarketMeta, Option<u16>)> = found.iter().filter_map(|g| Some((g.to_meta()?, g.tick_bp()))).collect();
            let seen: Vec<i64> = items.iter().map(|(m, _)| m.id).collect();
            let added = self.add_markets(items);
            if added > 0 {
                tracing::info!("discovery: recording {added} more market(s), {} active", self.reg.active_count());
            }
            // Ids Gamma does not list: not created yet (ask again soon) or already
            // resolved before we ever saw them (nothing to record; ask rarely).
            let mut retry = self.retry_after.lock();
            retry.retain(|id, _| *id >= first);
            for id in missing.iter().filter(|id| !seen.contains(id)) {
                let wait = if id * 1000 > now { 45_000 } else { 3_600_000 };
                retry.insert(*id, now + wait);
            }
            // A market Gamma names no source for is not worth asking about often. One it
            // does not list yet (the feed announced it a moment ago) is, like a missing one.
            for id in unsourced {
                if self.reg.get_active(id).is_some_and(|m| m.details.lock().resolution_source.is_none()) {
                    let listed = found.iter().any(|g| id_from_slug(&g.slug) == Some(id));
                    let wait = if id * 1000 > now && !listed { 45_000 } else { 3_600_000 };
                    retry.insert(id, now + wait);
                }
            }
        }

        let overdue: Vec<Arc<Market>> = self
            .reg
            .active()
            .into_iter()
            .filter(|m| m.end_ms + OVERDUE_MS < now && m.log.lock().resolved().is_none())
            .collect();
        if !overdue.is_empty() {
            let ids: Vec<i64> = overdue.iter().map(|m| m.id).collect();
            let found = self.gamma.by_ids(&ids, true).await?;
            self.note_sources(&found);
            for g in found {
                let (Some(id), Some(winner)) = (id_from_slug(&g.slug), g.winner()) else { continue };
                if let Some(m) = self.reg.get_active(id) {
                    let ts = g.closed_ms().unwrap_or(now).max(m.end_ms);
                    m.log.lock().on_resolved(ts, winner);
                    self.reg.bump();
                    tracing::info!("market {} resolved {} (from Gamma)", m.slug, winner_name(winner));
                }
            }
            for m in overdue.iter().filter(|m| m.end_ms + GIVE_UP_MS < now) {
                let mut log = m.log.lock();
                if log.resolved().is_none() {
                    tracing::warn!("market {} has no resolution after 2h; closing its recording", m.slug);
                    log.on_resolved(now, WIN_UNKNOWN);
                    self.reg.bump();
                }
            }
        }
        Ok(())
    }

    /// Keep the resolution source Gamma reports for markets recorded without one.
    fn note_sources(&self, found: &[GammaMarket]) {
        let mut filled = false;
        for g in found {
            let (Some(id), Some(source)) = (id_from_slug(&g.slug), g.source()) else { continue };
            let Some(m) = self.reg.get_active(id) else { continue };
            let mut d = m.details.lock();
            if d.resolution_source.is_none() {
                d.resolution_source = Some(source.to_string());
                d.meta_dirty = true;
                filled = true;
            }
        }
        if filled {
            self.reg.bump();
        }
    }

    // ---- persistence -------------------------------------------------------------------

    /// Bring back what a previous run left on disk.
    pub fn recover(&self) -> Result<()> {
        let now = now_ms();
        let alive_until = self.store.read_heartbeat();
        let (mut resumed, mut archived, mut events) = (0usize, 0usize, 0usize);
        for meta in self.store.scan() {
            if meta.finalized {
                self.reg.add_archived(meta);
                archived += 1;
                continue;
            }
            let (mut log, bytes) = match self.store.read_events(meta.id)? {
                None => (MarketLog::new(), 0),
                Some(image) => match MarketLog::load(&image) {
                    Ok((log, good)) => {
                        if good < image.len() {
                            tracing::warn!("market {}: dropping {} torn byte(s) at the end of its log", meta.slug, image.len() - good);
                            // A finished (.gz) log cannot be truncated in place; it is
                            // rewritten when the market is finalized again.
                            let _ = self.store.truncate_events(meta.id, good as u64);
                        }
                        (log, good as u64)
                    }
                    Err(e) => {
                        tracing::error!("market {}: event log unreadable ({e:#}); set aside, starting fresh", meta.slug);
                        self.store.quarantine_events(meta.id);
                        (MarketLog::new(), 0)
                    }
                },
            };
            if let Some(last) = log.last_ts() {
                // Nothing was observed between the previous run's last sign of life
                // and the first snapshot of this run.
                log.mark_gap(alive_until.unwrap_or(last).max(last).min(now), GAP_RESTART);
            }
            events += log.len();
            if let Some(m) = self.reg.register(&meta, log) {
                let mut d = m.details.lock();
                d.bytes = bytes;
                d.meta_dirty = false;
                resumed += 1;
            }
        }
        if resumed + archived > 0 {
            tracing::info!("recovered {archived} finished and {resumed} open market(s) ({events} events) from {}", self.store.root().display());
        }
        Ok(())
    }

    /// Write everything that is pending. Returns the number of bytes appended.
    pub fn flush(&self) -> u64 {
        let mut written = 0u64;
        let mut failed = false;
        for m in self.reg.active() {
            let (bytes, resolved) = {
                let mut log = m.log.lock();
                (log.take_pending(), log.resolved().is_some())
            };
            if !bytes.is_empty() {
                if let Err(e) = self.store.append_events(m.id, &bytes) {
                    m.log.lock().restore_pending(bytes);
                    self.writer.fail("writing event log", &e);
                    failed = true;
                    continue;
                }
                written += bytes.len() as u64;
                m.details.lock().bytes += bytes.len() as u64;
            }
            if m.details.lock().meta_dirty {
                match self.store.write_meta(&m.meta()) {
                    Ok(()) => m.details.lock().meta_dirty = false,
                    Err(e) => {
                        self.writer.fail("writing market metadata", &e);
                        failed = true;
                    }
                }
            }
            if resolved
                && let Err(e) = self.finalize(&m) {
                    self.writer.fail("finalizing market", &e);
                    failed = true;
                }
        }
        self.store.write_heartbeat(now_ms());
        self.bytes_written.fetch_add(written, Ordering::Relaxed);
        if !failed {
            self.writer.ok();
        }
        written
    }

    /// Close a resolved market: compress its log, mark it finished, stop its feed.
    fn finalize(&self, m: &Arc<Market>) -> Result<()> {
        let rest = m.log.lock().take_pending();
        if !rest.is_empty() {
            if let Err(e) = self.store.append_events(m.id, &rest) {
                m.log.lock().restore_pending(rest);
                return Err(e);
            }
            m.details.lock().bytes += rest.len() as u64;
        }
        let size = self.store.finalize_events(m.id)?;
        self.feed.release(m, now_ms());
        let mut meta = m.meta();
        meta.finalized = true;
        meta.bytes = size;
        let view = std::mem::take(&mut *m.log.lock()).freeze();
        meta.est = view.tail_before.est.into();
        let written = self.store.write_meta(&meta);
        tracing::info!(
            "market {} finished: {} wins, {} events ({} placed, {} removed), {} trades, {:.1} kB on disk",
            m.slug,
            meta.winner.as_deref().unwrap_or("?"),
            meta.stats.events,
            meta.stats.adds,
            meta.stats.removes,
            meta.stats.trades,
            size as f64 / 1000.0
        );
        self.reg.retire(m.id, meta, Arc::new(view));
        written
    }

    /// Delete recordings older than the retention period.
    pub fn prune(&self) {
        if self.cfg.retention_days == 0 {
            return;
        }
        let cutoff = now_ms() - self.cfg.retention_days as i64 * 86_400_000;
        match self.store.prune_before(cutoff) {
            Ok(0) => {}
            Ok(days) => {
                let forgotten = self.reg.forget_before(cutoff.div_euclid(86_400_000) * 86_400_000);
                tracing::info!("retention: removed {days} day(s) of recordings ({forgotten} markets) older than {} days", self.cfg.retention_days);
            }
            Err(e) => self.writer.fail("pruning old recordings", &e),
        }
    }
}

/// Follow market announcements from the feed and poll Gamma periodically.
pub async fn discovery_loop(app: Arc<App>, mut announced: mpsc::UnboundedReceiver<NewMarket>, mut shutdown: watch::Receiver<bool>) {
    let mut tick = tokio::time::interval(DISCOVERY_EVERY);
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            _ = tick.tick() => match app.discover().await {
                Ok(()) => app.discovery.ok(),
                Err(e) => app.discovery.fail("market discovery", &e),
            },
            nm = announced.recv() => match nm {
                Some(nm) => {
                    let slug = nm.meta.slug.clone();
                    if app.add_markets(vec![(nm.meta, nm.tick_bp)]) > 0 {
                        tracing::info!("new market announced: {slug}");
                    }
                }
                None => return,
            },
            _ = shutdown.changed() => return,
        }
    }
}

/// Once a second: sample the feed rate for the dashboard. Markets on the redundant
/// connections arrive several times; they are counted once.
pub async fn rate_loop(app: Arc<App>, mut shutdown: watch::Receiver<bool>) {
    let frames = |app: &App| -> Vec<u64> { app.feed.slots().iter().map(|s| s.feed.frames.load(Ordering::Relaxed)).collect() };
    let mut prev = frames(&app);
    let mut tick = tokio::time::interval(Duration::from_secs(1));
    loop {
        tokio::select! {
            _ = tick.tick() => {
                let cur = frames(&app);
                let (mut cold, mut hot) = (0u64, 0u64);
                for (i, s) in app.feed.slots().iter().enumerate() {
                    let d = cur[i].saturating_sub(prev[i]);
                    if s.hot { hot = hot.max(d) } else { cold += d }
                }
                app.frames_per_sec.store(cold + hot, Ordering::Relaxed);
                prev = cur;
            }
            _ = shutdown.changed() => return,
        }
    }
}

/// Dedicated thread for blocking file work. Runs until `stop` is set, then does one
/// last flush so nothing buffered is lost.
pub fn writer_loop(app: Arc<App>, stop: Arc<AtomicBool>) {
    let mut last_prices = Instant::now();
    let mut last_usage: Option<Instant> = None;
    let mut last_prune: Option<Instant> = None;
    loop {
        let stopping = stop.load(Ordering::Relaxed);
        app.flush();
        if stopping || last_prices.elapsed() >= Duration::from_secs(5) {
            app.btc.flush();
            app.twap.flush();
            last_prices = Instant::now();
        }
        if stopping {
            return;
        }
        if last_prune.is_none_or(|t| t.elapsed() >= Duration::from_secs(3600)) {
            app.prune();
            last_prune = Some(Instant::now());
        }
        if last_usage.is_none_or(|t| t.elapsed() >= Duration::from_secs(60)) {
            app.disk_bytes.store(app.store.disk_usage(), Ordering::Relaxed);
            last_usage = Some(Instant::now());
        }
        for _ in 0..10 {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}

/// Fixtures shared by the tests of this module and of the HTTP API.
#[cfg(test)]
pub mod testutil {
    use super::*;
    use clap::Parser;

    pub const ID: i64 = 1_794_927_600;
    pub const S: u64 = 1_000_000;

    pub fn app(dir: &std::path::Path, extra: &[&str]) -> App {
        let _ = rustls::crypto::ring::default_provider().install_default();
        let mut args = vec!["polybot", "--data-dir", dir.to_str().unwrap(), "--no-btc", "--shards", "2"];
        args.extend_from_slice(extra);
        let cfg = Config::try_parse_from(args).unwrap();
        let store = Arc::new(Store::open(dir).unwrap());
        let reg = Arc::new(Registry::new(2));
        App::new(cfg, reg, store, Arc::new(Ticks::new(None)), Arc::new(Ticks::new(None)), Feed::idle()).unwrap()
    }

    pub fn meta(id: i64) -> MarketMeta {
        MarketMeta {
            id,
            slug: format!("btc-updown-5m-{id}"),
            condition_id: format!("0xc{id}"),
            up_token: format!("u{id}"),
            down_token: format!("d{id}"),
            question: "Bitcoin Up or Down?".into(),
            start_ms: id * 1000,
            end_ms: id * 1000 + PERIOD_MS,
            created_ms: Some(id * 1000 - 86_000_000),
            ..Default::default()
        }
    }

    /// A snapshot and some activity, as the feed would deliver it.
    pub fn trade_a_little(app: &App, id: i64, t: i64) {
        let m = app.reg.get_active(id).unwrap();
        let mut log = m.log.lock();
        log.on_snapshot(t, &[(4900, 100 * S)], &[(5100, 80 * S)]);
        log.on_delta(t + 10, false, 4900, 130 * S);
        log.on_delta(t + 20, true, 5100, 70 * S);
        log.on_trade(t + 25, false, false, 5100, 10 * S);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::book::{ASK, BID};
    use crate::event::{GAP_START, K_GAP, K_RESOLVED, WIN_DOWN, WIN_UP};
    use crate::registry::Source;
    use crate::store::testutil::TempDir;

    use super::testutil::*;

    #[test]
    fn a_market_is_recorded_finalized_and_served_from_disk() {
        let tmp = TempDir::new("app-life");
        let a = app(&tmp.0, &[]);
        assert_eq!(a.add_markets(vec![(meta(ID), Some(100)), (meta(ID + 300), None)]), 2);
        assert_eq!(a.add_markets(vec![(meta(ID), None)]), 0, "already known");
        trade_a_little(&a, ID, ID * 1000);

        let written = a.flush();
        assert!(written > 0);
        assert_eq!(a.flush(), 0, "nothing new to write");
        let on_disk = a.store.scan();
        assert_eq!(on_disk.iter().map(|m| (m.id, m.finalized)).collect::<Vec<_>>(), vec![(ID, false), (ID + 300, false)]);
        assert_eq!(on_disk[0].question, "Bitcoin Up or Down?");
        assert_eq!(a.reg.get_active(ID).unwrap().details.lock().bytes, written);

        // Resolution closes the recording at the next flush.
        a.reg.get_active(ID).unwrap().log.lock().on_resolved(ID * 1000 + 440_000, WIN_UP);
        a.flush();
        assert!(a.reg.get_active(ID).is_none());
        let Some(Source::Archived(done)) = a.reg.find(ID) else { panic!("market should be archived") };
        assert!(done.finalized);
        assert_eq!(done.winner.as_deref(), Some("Up"));
        assert_eq!(done.resolved_ms, Some(ID * 1000 + 440_000));
        assert_eq!((done.stats.adds, done.stats.removes, done.stats.fills, done.stats.trades), (1, 1, 1, 1));
        assert!(done.bytes > 0);
        assert!(tmp.0.join(format!("markets/2026-11-17/{ID}.ev.gz")).exists());
        assert!(!tmp.0.join(format!("markets/2026-11-17/{ID}.ev")).exists());
        assert!(a.store.scan().iter().any(|m| m.id == ID && m.finalized));
        a.flush(); // idempotent: nothing left to do
        assert_eq!(a.reg.active_count(), 1);

        // The frozen log is cached; a fresh process reads the same thing from disk.
        let cached = a.archived_view(ID).unwrap();
        let b = app(&tmp.0, &[]);
        b.recover().unwrap();
        assert_eq!((b.reg.active_count(), b.reg.archived_count()), (1, 1));
        let loaded = b.archived_view(ID).unwrap();
        assert!(cached.iter().eq(loaded.iter()));
        assert_eq!(loaded.resolved, Some((ID * 1000 + 440_000, WIN_UP)));
        assert_eq!(loaded.iter().last().unwrap().kind(), K_RESOLVED);
        assert!(loaded.tail.is_empty(), "archived logs are fully sealed");
    }

    #[test]
    fn a_restart_resumes_open_markets_and_records_the_gap() {
        let tmp = TempDir::new("app-restart");
        let t0 = now_ms() - 3_600_000;
        let before = {
            let a = app(&tmp.0, &[]);
            a.add_markets(vec![(meta(ID), Some(100))]);
            trade_a_little(&a, ID, t0);
            a.flush();
            let m = a.reg.get_active(ID).unwrap();
            let log = m.log.lock();
            (log.len(), log.stats.clone(), log.depth())
        };
        // The process was last alive a minute after those events ...
        Store::open(&tmp.0).unwrap().write_heartbeat(t0 + 60_000);
        // ... and died mid-write, leaving a torn record at the end of the file.
        let ev = tmp.0.join(format!("markets/2026-11-17/{ID}.ev"));
        let mut bytes = std::fs::read(&ev).unwrap();
        let clean = bytes.len();
        bytes.extend_from_slice(&[0x00, 0x85]);
        std::fs::write(&ev, &bytes).unwrap();

        let b = app(&tmp.0, &[]);
        b.recover().unwrap();
        assert_eq!(std::fs::metadata(&ev).unwrap().len() as usize, clean, "torn tail removed");
        let m = b.reg.get_active(ID).unwrap();
        {
            let log = m.log.lock();
            assert_eq!((log.len(), log.stats.clone(), log.depth()), before);
            assert!(!log.is_synced(), "needs a fresh snapshot before trusting deltas");
            assert_eq!(log.tick_bp(), 100);
        }
        assert_eq!(m.details.lock().bytes as usize, clean);
        // The feed comes back: a snapshot closes the gap and the log continues.
        let back = now_ms();
        m.log.lock().on_snapshot(back, &[(4900, 130 * S)], &[(5100, 55 * S)]);
        {
            let log = m.log.lock();
            let v = log.view();
            assert_eq!(v.gaps.len(), 1);
            let (from, to, reason) = v.gaps[0];
            assert_eq!(reason, GAP_RESTART);
            assert_eq!((from, to), (t0 + 60_000, back), "the gap runs from the last sign of life to the new snapshot");
            assert_eq!(log.depth(), [130 * S, 55 * S]);
        }
        b.flush();
        let (reloaded, good) = MarketLog::load(&std::fs::read(&ev).unwrap()).unwrap();
        assert_eq!(good, std::fs::metadata(&ev).unwrap().len() as usize);
        assert_eq!(reloaded.len(), m.log.lock().len());
        assert_eq!(reloaded.depth()[BID], 130 * S);
        assert_eq!(reloaded.depth()[ASK], 55 * S);
        let v = reloaded.view();
        assert_eq!(v.iter().filter(|e| e.kind() == K_GAP && e.sub() == GAP_START).count(), 1, "one log, one beginning");
    }

    #[test]
    fn a_market_resolved_just_before_a_crash_is_finalized_on_restart() {
        let tmp = TempDir::new("app-crash");
        {
            let a = app(&tmp.0, &[]);
            a.add_markets(vec![(meta(ID), None)]);
            trade_a_little(&a, ID, ID * 1000);
            a.flush();
            // Resolved and written, but the process dies before finalizing.
            let m = a.reg.get_active(ID).unwrap();
            m.log.lock().on_resolved(ID * 1000 + 400_000, WIN_DOWN);
            let rest = m.log.lock().take_pending();
            a.store.append_events(ID, &rest).unwrap();
        }
        let b = app(&tmp.0, &[]);
        b.recover().unwrap();
        assert_eq!(b.reg.active_count(), 1);
        b.flush();
        let Some(Source::Archived(done)) = b.reg.find(ID) else { panic!("should be finalized after restart") };
        assert_eq!(done.winner.as_deref(), Some("Down"));
        assert_eq!(done.stats.gaps, 0, "no gap is recorded for a market that was already over");
    }

    #[test]
    fn unreadable_logs_are_set_aside() {
        let tmp = TempDir::new("app-corrupt");
        {
            let a = app(&tmp.0, &[]);
            a.add_markets(vec![(meta(ID), None)]);
            a.flush();
            a.store.append_events(ID, b"this is not an event log").unwrap();
        }
        let b = app(&tmp.0, &[]);
        b.recover().unwrap();
        let m = b.reg.get_active(ID).unwrap();
        assert_eq!(m.log.lock().len(), 0);
        assert!(tmp.0.join(format!("markets/2026-11-17/{ID}.ev.corrupt")).exists());
        // Recording starts over in a fresh file.
        trade_a_little(&b, ID, now_ms());
        b.flush();
        assert!(MarketLog::load(&b.store.read_events(ID).unwrap().unwrap()).unwrap().0.len() > 0);
    }

    #[test]
    fn resolution_source_is_filled_in_when_gamma_reports_it() {
        const TWAP: &str = "https://data.chain.link/streams/btc-usd-twap-60s-streams";
        let tmp = TempDir::new("app-source");
        let a = app(&tmp.0, &[]);
        let mut known = meta(ID);
        known.resolution_source = Some("https://data.chain.link/streams/btc-usd".into());
        a.add_markets(vec![(known, None), (meta(ID + 300), None)]);
        a.flush();
        assert_eq!(a.reg.meta(ID + 300).unwrap().resolution_source, None);
        let gamma = |id: i64, source: &str| -> GammaMarket {
            serde_json::from_value(serde_json::json!({"slug": format!("btc-updown-5m-{id}"), "resolutionSource": source})).unwrap()
        };
        let rev = a.reg.rev();
        a.note_sources(&[gamma(ID, TWAP), gamma(ID + 300, TWAP), gamma(ID + 600, TWAP)]);
        assert!(a.reg.rev() > rev);
        assert_eq!(a.reg.meta(ID).unwrap().resolution_source.as_deref(), Some("https://data.chain.link/streams/btc-usd"), "a known source is kept");
        assert_eq!(a.reg.meta(ID + 300).unwrap().resolution_source.as_deref(), Some(TWAP));
        // Nothing new: nothing changes.
        let rev = a.reg.rev();
        a.note_sources(&[gamma(ID + 300, "https://example.com/other"), gamma(ID + 300, "")]);
        assert_eq!(a.reg.rev(), rev);
        assert_eq!(a.reg.meta(ID + 300).unwrap().resolution_source.as_deref(), Some(TWAP));
        // It is written with the metadata and survives a restart and finalization.
        a.flush();
        let b = app(&tmp.0, &[]);
        b.recover().unwrap();
        b.reg.get_active(ID + 300).unwrap().log.lock().on_resolved(now_ms(), WIN_UP);
        b.flush();
        let Some(Source::Archived(done)) = b.reg.find(ID + 300) else { panic!("market should be archived") };
        assert_eq!(done.resolution_source.as_deref(), Some(TWAP));
        assert_eq!(b.store.scan().iter().map(|m| m.resolution_source.is_some()).collect::<Vec<_>>(), vec![true, true]);
    }

    #[test]
    fn retention_drops_old_days_but_never_open_markets() {
        let tmp = TempDir::new("app-prune");
        let a = app(&tmp.0, &["--retention-days", "1"]);
        let today = now_ms().div_euclid(1000) / 300 * 300;
        let old = today - 3 * 86_400;
        a.add_markets(vec![(meta(old), None), (meta(old + 300), None), (meta(today), None)]);
        for id in [old, today] {
            trade_a_little(&a, id, id * 1000);
            a.reg.get_active(id).unwrap().log.lock().on_resolved(id * 1000 + 400_000, WIN_UP);
        }
        a.flush();
        assert_eq!((a.reg.active_count(), a.reg.archived_count()), (1, 2));
        a.prune();
        assert!(a.reg.find(old).is_none(), "three-day-old recording is gone");
        assert!(a.reg.find(today).is_some());
        assert!(a.reg.get_active(old + 300).is_some(), "an open market is kept in memory regardless of age");
        assert!(a.archived_view(today).is_ok());
        let kept = app(&tmp.0, &["--retention-days", "0"]);
        kept.prune(); // 0 = keep forever: must not touch anything
        assert!(kept.store.scan().iter().any(|m| m.id == today));
    }
}
