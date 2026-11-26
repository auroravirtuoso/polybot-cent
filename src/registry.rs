//! In-memory catalogue of every known market: the ones being recorded right now
//! ("active") and the finished ones whose logs live on disk ("archive").

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};

use crate::arb::Arb;
use crate::book::EstStats;
use crate::event::{WIN_DOWN, WIN_UP};
use crate::mlog::{LogStats, LogView, MarketLog};

/// Length of one period.
pub const PERIOD_MS: i64 = 300_000;
pub const SLUG_PREFIX: &str = "btc-updown-5m-";
/// Frozen logs of finished markets kept in memory for quick re-reading.
const CACHE_CAP: usize = 12;

pub fn winner_name(code: u8) -> &'static str {
    match code {
        WIN_UP => "Up",
        WIN_DOWN => "Down",
        _ => "Unknown",
    }
}

/// Period start (unix seconds) encoded in a `btc-updown-5m-<start>` slug.
pub fn id_from_slug(slug: &str) -> Option<i64> {
    let id: i64 = slug.strip_prefix(SLUG_PREFIX)?.parse().ok()?;
    (id > 0 && id % 300 == 0).then_some(id)
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct EstMeta {
    pub exact: u64,
    pub base: u64,
    pub fifo: u64,
}

impl From<EstStats> for EstMeta {
    fn from(e: EstStats) -> Self {
        EstMeta { exact: e.exact, base: e.base, fifo: e.fifo }
    }
}

/// Everything known about a market except its events. Persisted as `<id>.json`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct MarketMeta {
    /// Period start, unix seconds. Unique key.
    pub id: i64,
    pub slug: String,
    pub condition_id: String,
    pub up_token: String,
    pub down_token: String,
    pub question: String,
    pub start_ms: i64,
    pub end_ms: i64,
    /// When Polymarket created the market (~24h before the period).
    pub created_ms: Option<i64>,
    /// When the order book started accepting orders.
    pub accepting_ms: Option<i64>,
    /// The price series the market resolves on, as Gamma names it (a URL).
    pub resolution_source: Option<String>,
    /// First and last recorded event.
    pub first_ts: Option<i64>,
    pub last_ts: Option<i64>,
    pub resolved_ms: Option<i64>,
    /// "Up", "Down" or "Unknown" once resolved.
    pub winner: Option<String>,
    /// The log is complete and compressed on disk.
    pub finalized: bool,
    pub stats: LogStats,
    pub est: EstMeta,
    /// Size of the event log on disk.
    pub bytes: u64,
}

#[derive(Clone, Debug, Default)]
pub struct Details {
    pub question: String,
    pub created_ms: Option<i64>,
    pub accepting_ms: Option<i64>,
    pub resolution_source: Option<String>,
    /// The meta file needs (re)writing.
    pub meta_dirty: bool,
    /// Bytes appended to the event file so far.
    pub bytes: u64,
}

/// A market that is currently being recorded.
pub struct Market {
    pub id: i64,
    pub slug: String,
    pub condition_id: String,
    pub up_token: String,
    pub down_token: String,
    pub start_ms: i64,
    pub end_ms: i64,
    /// Cold feed connection this market uses while it is quiet.
    pub shard: usize,
    pub details: Mutex<Details>,
    /// Which connections deliver this market and how they are merged. Lock before `log`.
    pub arb: Mutex<Arb>,
    pub log: Mutex<MarketLog>,
}

impl Market {
    pub fn meta(&self) -> MarketMeta {
        let d = self.details.lock().clone();
        let log = self.log.lock();
        let resolved = log.resolved();
        MarketMeta {
            id: self.id,
            slug: self.slug.clone(),
            condition_id: self.condition_id.clone(),
            up_token: self.up_token.clone(),
            down_token: self.down_token.clone(),
            question: d.question,
            start_ms: self.start_ms,
            end_ms: self.end_ms,
            created_ms: d.created_ms,
            accepting_ms: d.accepting_ms,
            resolution_source: d.resolution_source,
            first_ts: log.first_ts(),
            last_ts: log.last_ts(),
            resolved_ms: resolved.map(|r| r.0),
            winner: resolved.map(|r| winner_name(r.1).to_string()),
            finalized: false,
            stats: log.stats.clone(),
            est: log.est_stats().into(),
            bytes: d.bytes,
        }
    }

    pub fn tokens(&self) -> [String; 2] {
        [self.up_token.clone(), self.down_token.clone()]
    }
}

/// Where a market's events can be read from.
pub enum Source {
    Live(Arc<Market>),
    Archived(Box<MarketMeta>),
}

pub struct Registry {
    shards: usize,
    active: RwLock<BTreeMap<i64, Arc<Market>>>,
    by_cond: RwLock<HashMap<String, Arc<Market>>>,
    archive: RwLock<BTreeMap<i64, MarketMeta>>,
    cache: Mutex<VecDeque<(i64, Arc<LogView>)>>,
    /// Bumped whenever the set of markets or a market's lifecycle state changes.
    rev: AtomicU64,
}

impl Registry {
    pub fn new(shards: usize) -> Registry {
        Registry {
            shards: shards.max(1),
            active: RwLock::new(BTreeMap::new()),
            by_cond: RwLock::new(HashMap::new()),
            archive: RwLock::new(BTreeMap::new()),
            cache: Mutex::new(VecDeque::new()),
            rev: AtomicU64::new(1),
        }
    }

    pub fn shards(&self) -> usize {
        self.shards
    }

    pub fn rev(&self) -> u64 {
        self.rev.load(Ordering::Relaxed)
    }

    pub fn bump(&self) {
        self.rev.fetch_add(1, Ordering::Relaxed);
    }

    /// Consecutive periods land on different shards, so the live market, the one
    /// settling and the next one never share a connection.
    pub fn shard_of(&self, id: i64) -> usize {
        ((id / 300).rem_euclid(self.shards as i64)) as usize
    }

    /// Start recording a market. Returns `None` when the id is already known.
    pub fn register(&self, meta: &MarketMeta, log: MarketLog) -> Option<Arc<Market>> {
        if self.knows(meta.id) {
            return None;
        }
        let m = Arc::new(Market {
            id: meta.id,
            slug: meta.slug.clone(),
            condition_id: meta.condition_id.clone(),
            up_token: meta.up_token.clone(),
            down_token: meta.down_token.clone(),
            start_ms: meta.start_ms,
            end_ms: meta.end_ms,
            shard: self.shard_of(meta.id),
            details: Mutex::new(Details {
                question: meta.question.clone(),
                created_ms: meta.created_ms,
                accepting_ms: meta.accepting_ms,
                resolution_source: meta.resolution_source.clone(),
                meta_dirty: true,
                bytes: meta.bytes,
            }),
            arb: Mutex::new(Arb::default()),
            log: Mutex::new(log),
        });
        self.active.write().insert(m.id, m.clone());
        self.by_cond.write().insert(m.condition_id.clone(), m.clone());
        self.bump();
        Some(m)
    }

    pub fn knows(&self, id: i64) -> bool {
        self.active.read().contains_key(&id) || self.archive.read().contains_key(&id)
    }

    pub fn get_active(&self, id: i64) -> Option<Arc<Market>> {
        self.active.read().get(&id).cloned()
    }

    pub fn by_condition(&self, condition_id: &str) -> Option<Arc<Market>> {
        self.by_cond.read().get(condition_id).cloned()
    }

    pub fn active(&self) -> Vec<Arc<Market>> {
        self.active.read().values().cloned().collect()
    }

    pub fn active_count(&self) -> usize {
        self.active.read().len()
    }

    pub fn archived_count(&self) -> usize {
        self.archive.read().len()
    }

    /// Register a finished market found on disk at startup.
    pub fn add_archived(&self, meta: MarketMeta) {
        self.archive.write().insert(meta.id, meta);
    }

    /// Move a finished market from the active set to the archive.
    pub fn retire(&self, id: i64, meta: MarketMeta, view: Arc<LogView>) {
        if let Some(m) = self.active.write().remove(&id) {
            self.by_cond.write().remove(&m.condition_id);
        }
        self.archive.write().insert(id, meta);
        self.cache_put(id, view);
        self.bump();
    }

    /// Forget archived markets that started before `before_ms`. Returns how many.
    pub fn forget_before(&self, before_ms: i64) -> usize {
        let mut a = self.archive.write();
        let old: Vec<i64> = a.range(..before_ms / 1000).filter(|(_, m)| m.start_ms < before_ms).map(|(k, _)| *k).collect();
        for id in &old {
            a.remove(id);
        }
        drop(a);
        if !old.is_empty() {
            self.cache.lock().retain(|(id, _)| !old.contains(id));
            self.bump();
        }
        old.len()
    }

    pub fn find(&self, id: i64) -> Option<Source> {
        if let Some(m) = self.get_active(id) {
            return Some(Source::Live(m));
        }
        self.archive.read().get(&id).cloned().map(|m| Source::Archived(Box::new(m)))
    }

    pub fn meta(&self, id: i64) -> Option<MarketMeta> {
        match self.find(id)? {
            Source::Live(m) => Some(m.meta()),
            Source::Archived(meta) => Some(*meta),
        }
    }

    /// Metas of all markets whose period starts in `[from_ms, to_ms)`, oldest first.
    pub fn metas(&self, from_ms: i64, to_ms: i64) -> Vec<MarketMeta> {
        // Ids are period starts in whole seconds: id * 1000 in [from, to).
        let ceil_s = |ms: i64| ms.div_euclid(1000) + (ms.rem_euclid(1000) != 0) as i64;
        let (lo, hi) = (ceil_s(from_ms), ceil_s(to_ms));
        if lo >= hi {
            return Vec::new();
        }
        let live: Vec<Arc<Market>> = self.active.read().range(lo..hi).map(|(_, m)| m.clone()).collect();
        let mut out: Vec<MarketMeta> = self.archive.read().range(lo..hi).map(|(_, m)| m.clone()).collect();
        out.extend(live.iter().map(|m| m.meta()));
        out.sort_by_key(|m| m.id);
        out
    }

    /// `(earliest, latest)` period start (ms) among all known markets.
    pub fn span(&self) -> Option<(i64, i64)> {
        let a = self.active.read();
        let b = self.archive.read();
        let lo = a.keys().next().into_iter().chain(b.keys().next()).min()?;
        let hi = a.keys().next_back().into_iter().chain(b.keys().next_back()).max()?;
        Some((lo * 1000, hi * 1000))
    }

    pub fn cache_get(&self, id: i64) -> Option<Arc<LogView>> {
        let mut c = self.cache.lock();
        let pos = c.iter().position(|(k, _)| *k == id)?;
        let hit = c.remove(pos)?;
        let view = hit.1.clone();
        c.push_back(hit);
        Some(view)
    }

    pub fn cache_put(&self, id: i64, view: Arc<LogView>) {
        let mut c = self.cache.lock();
        c.retain(|(k, _)| *k != id);
        c.push_back((id, view));
        while c.len() > CACHE_CAP {
            c.pop_front();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta(id: i64) -> MarketMeta {
        MarketMeta {
            id,
            slug: format!("{SLUG_PREFIX}{id}"),
            condition_id: format!("0xc{id}"),
            up_token: format!("u{id}"),
            down_token: format!("d{id}"),
            start_ms: id * 1000,
            end_ms: id * 1000 + PERIOD_MS,
            ..Default::default()
        }
    }

    #[test]
    fn slug_ids() {
        assert_eq!(id_from_slug("btc-updown-5m-1794927600"), Some(1_794_927_600));
        assert_eq!(id_from_slug("btc-updown-5m-1794927601"), None);
        assert_eq!(id_from_slug("eth-updown-5m-1794927600"), None);
        assert_eq!(id_from_slug("btc-updown-5m-"), None);
        assert_eq!(id_from_slug("btc-updown-5m--300"), None);
    }

    #[test]
    fn register_lookup_retire() {
        let reg = Registry::new(4);
        let base = 1_794_927_600;
        for i in 0..6 {
            assert!(reg.register(&meta(base + i * 300), MarketLog::new()).is_some());
        }
        assert!(reg.register(&meta(base), MarketLog::new()).is_none(), "duplicate id");
        assert_eq!(reg.active_count(), 6);
        // Neighbouring periods use different shards.
        let shards: Vec<usize> = reg.active().iter().map(|m| m.shard).collect();
        assert!(shards.windows(2).all(|w| w[0] != w[1]), "{shards:?}");
        assert_eq!(reg.by_condition(&format!("0xc{base}")).unwrap().id, base);

        let rev = reg.rev();
        let m = reg.get_active(base).unwrap();
        let view = Arc::new(std::mem::take(&mut *m.log.lock()).freeze());
        let mut done = m.meta();
        done.finalized = true;
        reg.retire(base, done, view);
        assert!(reg.rev() > rev);
        assert_eq!((reg.active_count(), reg.archived_count()), (5, 1));
        assert!(reg.by_condition(&format!("0xc{base}")).is_none());
        assert!(reg.knows(base));
        assert!(matches!(reg.find(base), Some(Source::Archived(m)) if m.finalized));
        assert!(matches!(reg.find(base + 300), Some(Source::Live(_))));
        assert!(reg.find(base - 300).is_none());
        assert!(reg.cache_get(base).is_some());

        // Listing is by period start, half-open, sorted, and mixes both sets.
        let ids: Vec<i64> = reg.metas(base * 1000, (base + 900) * 1000).iter().map(|m| m.id).collect();
        assert_eq!(ids, vec![base, base + 300, base + 600]);
        let ids = |from: i64, to: i64| reg.metas(from, to).iter().map(|m| m.id).collect::<Vec<_>>();
        assert_eq!(ids(base * 1000, base * 1000 + 1), vec![base], "sub-second ranges work");
        assert_eq!(ids(base * 1000 + 1, (base + 300) * 1000), Vec::<i64>::new());
        assert_eq!(ids(base * 1000 - 1, base * 1000), Vec::<i64>::new());
        assert_eq!(ids(base * 1000 + 1, (base + 300) * 1000 + 1), vec![base + 300]);
        assert_eq!(reg.span(), Some((base * 1000, (base + 1500) * 1000)));

        assert_eq!(reg.forget_before((base + 300) * 1000), 1);
        assert!(!reg.knows(base));
        assert!(reg.cache_get(base).is_none());
        assert_eq!(reg.forget_before((base + 3000) * 1000), 0, "active markets are never forgotten");
    }

    #[test]
    fn cache_is_lru() {
        let reg = Registry::new(1);
        for id in 0..(CACHE_CAP as i64 + 3) {
            reg.cache_put(id, Arc::new(MarketLog::new().freeze()));
            reg.cache_get(0); // keep 0 hot
        }
        assert!(reg.cache_get(0).is_some());
        assert!(reg.cache_get(1).is_none());
        assert!(reg.cache_get(CACHE_CAP as i64 + 2).is_some());
    }
}
