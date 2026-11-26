//! On-disk layout and file operations.
//!
//! ```text
//! <data-dir>/
//!   heartbeat                      last time the recorder was alive (ms)
//!   markets/<YYYY-MM-DD>/<id>.json market metadata
//!   markets/<YYYY-MM-DD>/<id>.ev   event log of a market still being recorded
//!   markets/<YYYY-MM-DD>/<id>.ev.gz  event log of a finished market
//!   btc/<YYYY-MM-DD>.bin           BTC/USD spot price ticks
//!   twap/<YYYY-MM-DD>.bin          BTC/USD 60-second TWAP ticks
//! ```
//! `<id>` is the period start in unix seconds; the day is the UTC day of that start.

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;

use crate::registry::MarketMeta;
use crate::timeutil::{day_string, parse_day};

pub struct Store {
    root: PathBuf,
}

impl Store {
    pub fn open(root: impl Into<PathBuf>) -> Result<Store> {
        let root = root.into();
        fs::create_dir_all(root.join("markets")).with_context(|| format!("creating {}", root.display()))?;
        fs::create_dir_all(root.join("btc"))?;
        fs::create_dir_all(root.join("twap"))?;
        Ok(Store { root })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn btc_dir(&self) -> PathBuf {
        self.root.join("btc")
    }

    pub fn twap_dir(&self) -> PathBuf {
        self.root.join("twap")
    }

    fn market_dir(&self, id: i64) -> PathBuf {
        self.root.join("markets").join(day_string(id * 1000))
    }
    fn meta_path(&self, id: i64) -> PathBuf {
        self.market_dir(id).join(format!("{id}.json"))
    }
    fn ev_path(&self, id: i64) -> PathBuf {
        self.market_dir(id).join(format!("{id}.ev"))
    }
    fn gz_path(&self, id: i64) -> PathBuf {
        self.market_dir(id).join(format!("{id}.ev.gz"))
    }

    /// Write a market's metadata atomically (temp file + rename).
    pub fn write_meta(&self, meta: &MarketMeta) -> Result<()> {
        let dir = self.market_dir(meta.id);
        fs::create_dir_all(&dir)?;
        let path = self.meta_path(meta.id);
        let tmp = path.with_extension("json.tmp");
        fs::write(&tmp, serde_json::to_vec(meta)?)?;
        fs::rename(&tmp, &path)?;
        Ok(())
    }

    /// Append encoded records to the market's live event log.
    pub fn append_events(&self, id: i64, bytes: &[u8]) -> Result<()> {
        fs::create_dir_all(self.market_dir(id))?;
        let mut f = OpenOptions::new().create(true).append(true).open(self.ev_path(id))?;
        f.write_all(bytes)?;
        Ok(())
    }

    /// Cut a live event log back to `len` bytes (drops a torn final record).
    pub fn truncate_events(&self, id: i64, len: u64) -> Result<()> {
        let f = OpenOptions::new().write(true).open(self.ev_path(id))?;
        f.set_len(len)?;
        Ok(())
    }

    /// Move an unreadable live log out of the way so a fresh one can be started.
    pub fn quarantine_events(&self, id: i64) {
        let ev = self.ev_path(id);
        if ev.exists() {
            let _ = fs::rename(&ev, ev.with_extension("ev.corrupt"));
        }
    }

    /// Compress the finished log to `<id>.ev.gz` and remove the live file. Idempotent.
    /// Returns the size of the compressed log (0 when the market has no events).
    pub fn finalize_events(&self, id: i64) -> Result<u64> {
        let (ev, gz) = (self.ev_path(id), self.gz_path(id));
        if ev.exists() {
            let raw = fs::read(&ev)?;
            let tmp = gz.with_extension("gz.tmp");
            let mut enc = GzEncoder::new(File::create(&tmp)?, Compression::new(6));
            enc.write_all(&raw)?;
            enc.finish()?.sync_all()?;
            fs::rename(&tmp, &gz)?;
            fs::remove_file(&ev)?;
        }
        Ok(fs::metadata(&gz).map(|m| m.len()).unwrap_or(0))
    }

    /// The (decompressed) event log image, or `None` when the market has no log file.
    pub fn read_events(&self, id: i64) -> Result<Option<Vec<u8>>> {
        let gz = self.gz_path(id);
        if gz.exists() {
            let mut out = Vec::new();
            GzDecoder::new(File::open(&gz)?).read_to_end(&mut out).with_context(|| format!("decompressing {}", gz.display()))?;
            return Ok(Some(out));
        }
        let ev = self.ev_path(id);
        if ev.exists() {
            return Ok(Some(fs::read(&ev)?));
        }
        Ok(None)
    }

    /// All market metadata found on disk. Unreadable files are skipped with a warning.
    pub fn scan(&self) -> Vec<MarketMeta> {
        let mut out = Vec::new();
        for day in self.day_dirs() {
            let Ok(rd) = fs::read_dir(&day) else { continue };
            for e in rd.flatten() {
                let p = e.path();
                if p.extension().and_then(|x| x.to_str()) != Some("json") {
                    continue;
                }
                match fs::read(&p).map_err(anyhow::Error::from).and_then(|b| Ok(serde_json::from_slice::<MarketMeta>(&b)?)) {
                    Ok(m) if m.id > 0 => out.push(m),
                    Ok(_) => {}
                    Err(e) => tracing::warn!("skipping unreadable metadata {}: {e:#}", p.display()),
                }
            }
        }
        out.sort_by_key(|m| m.id);
        out
    }

    fn day_dirs(&self) -> Vec<PathBuf> {
        let mut dirs: Vec<PathBuf> = fs::read_dir(self.root.join("markets"))
            .map(|rd| rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect())
            .unwrap_or_default();
        dirs.sort();
        dirs
    }

    /// Delete market days and price files that ended before `cutoff_ms`. Returns the
    /// number of day directories removed.
    pub fn prune_before(&self, cutoff_ms: i64) -> Result<usize> {
        let mut removed = 0;
        let day_end = |name: &str| parse_day(name).map(|start| start + 86_400_000);
        for dir in self.day_dirs() {
            let Some(end) = dir.file_name().and_then(|n| n.to_str()).and_then(day_end) else { continue };
            if end <= cutoff_ms {
                fs::remove_dir_all(&dir).with_context(|| format!("removing {}", dir.display()))?;
                removed += 1;
            }
        }
        for prices in [self.btc_dir(), self.twap_dir()] {
            let Ok(rd) = fs::read_dir(prices) else { continue };
            for e in rd.flatten() {
                let p = e.path();
                let end = p.file_stem().and_then(|n| n.to_str()).and_then(day_end);
                if end.is_some_and(|end| end <= cutoff_ms) {
                    let _ = fs::remove_file(&p);
                }
            }
        }
        Ok(removed)
    }

    pub fn write_heartbeat(&self, ms: i64) {
        let _ = fs::write(self.root.join("heartbeat"), ms.to_string());
    }

    pub fn read_heartbeat(&self) -> Option<i64> {
        fs::read_to_string(self.root.join("heartbeat")).ok()?.trim().parse().ok()
    }

    /// Total size of everything under the data directory, bytes.
    pub fn disk_usage(&self) -> u64 {
        fn walk(p: &Path) -> u64 {
            let Ok(rd) = fs::read_dir(p) else { return 0 };
            rd.flatten()
                .map(|e| match e.metadata() {
                    Ok(m) if m.is_dir() => walk(&e.path()),
                    Ok(m) => m.len(),
                    Err(_) => 0,
                })
                .sum()
        }
        walk(&self.root)
    }
}

#[cfg(test)]
pub mod testutil {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU32, Ordering};

    /// A unique, empty temporary directory that is removed on drop.
    pub struct TempDir(pub PathBuf);

    impl TempDir {
        pub fn new(tag: &str) -> TempDir {
            static N: AtomicU32 = AtomicU32::new(0);
            let p = std::env::temp_dir().join(format!("polybot-test-{tag}-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
            let _ = std::fs::remove_dir_all(&p);
            std::fs::create_dir_all(&p).unwrap();
            TempDir(p)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::testutil::TempDir;
    use super::*;
    use crate::mlog::MarketLog;

    const ID: i64 = 1_794_927_600; // 2026-11-17T15:00:00Z

    fn meta(id: i64) -> MarketMeta {
        MarketMeta { id, slug: format!("btc-updown-5m-{id}"), start_ms: id * 1000, end_ms: id * 1000 + 300_000, ..Default::default() }
    }

    fn sample_log() -> MarketLog {
        let mut log = MarketLog::new();
        log.on_snapshot(ID * 1000, &[(4900, 5_000_000)], &[(5100, 7_000_000)]);
        for i in 0..500i64 {
            log.on_delta(ID * 1000 + i * 10, i % 2 == 0, if i % 2 == 0 { 5100 } else { 4900 }, (5 + i as u64 % 9) * 1_000_000);
        }
        log
    }

    #[test]
    fn meta_roundtrip_and_scan() {
        let tmp = TempDir::new("meta");
        let store = Store::open(&tmp.0).unwrap();
        let mut m = meta(ID);
        m.question = "Bitcoin Up or Down?".into();
        m.winner = Some("Down".into());
        store.write_meta(&m).unwrap();
        store.write_meta(&meta(ID + 300)).unwrap();
        store.write_meta(&meta(ID + 86_400)).unwrap(); // next UTC day
        assert!(tmp.0.join("markets/2026-11-17").join(format!("{ID}.json")).exists());
        assert!(tmp.0.join("markets/2026-11-18").is_dir());
        // Garbage next to the metadata is ignored.
        fs::write(tmp.0.join("markets/2026-11-17/broken.json"), b"{nope").unwrap();
        let all = store.scan();
        assert_eq!(all.iter().map(|m| m.id).collect::<Vec<_>>(), vec![ID, ID + 300, ID + 86_400]);
        assert_eq!(all[0].winner.as_deref(), Some("Down"));
        assert_eq!(all[0].question, "Bitcoin Up or Down?");
        assert_eq!(all[0].resolution_source, None);
        // Files written before a field existed still load; the field is simply empty.
        let old = r#"{"id":1794928200,"slug":"btc-updown-5m-1794928200","condition_id":"0xc","up_token":"u","down_token":"d","question":"q","start_ms":1794928200000,"end_ms":1794928500000,"created_ms":null,"accepting_ms":null,"first_ts":null,"last_ts":null,"resolved_ms":1794928640000,"winner":"Up","finalized":true,"stats":{"events":7},"est":{"exact":1,"base":0,"fifo":0},"bytes":12}"#;
        fs::write(tmp.0.join("markets/2026-11-17/1794928200.json"), old).unwrap();
        m.id = ID + 900;
        m.resolution_source = Some("https://data.chain.link/streams/btc-usd-twap-60s-streams".into());
        store.write_meta(&m).unwrap();
        let all = store.scan();
        assert_eq!(all.iter().map(|m| m.id).collect::<Vec<_>>(), vec![ID, ID + 300, ID + 600, ID + 900, ID + 86_400]);
        assert_eq!((all[2].winner.as_deref(), all[2].stats.events, all[2].resolution_source.as_deref()), (Some("Up"), 7, None));
        assert_eq!(all[3].resolution_source.as_deref(), Some("https://data.chain.link/streams/btc-usd-twap-60s-streams"));
    }

    #[test]
    fn events_append_finalize_read() {
        let tmp = TempDir::new("events");
        let store = Store::open(&tmp.0).unwrap();
        assert!(store.read_events(ID).unwrap().is_none());
        assert_eq!(store.finalize_events(ID).unwrap(), 0);

        let mut log = sample_log();
        let all = log.take_pending();
        let (a, b) = all.split_at(all.len() / 2);
        store.append_events(ID, a).unwrap();
        store.append_events(ID, b).unwrap();
        assert_eq!(store.read_events(ID).unwrap().unwrap(), all);

        let gz = store.finalize_events(ID).unwrap();
        assert!(gz > 0 && (gz as usize) < all.len(), "compressed {gz} of {}", all.len());
        assert!(!tmp.0.join(format!("markets/2026-11-17/{ID}.ev")).exists());
        assert_eq!(store.finalize_events(ID).unwrap(), gz, "idempotent");
        let back = store.read_events(ID).unwrap().unwrap();
        assert_eq!(back, all);
        let (reloaded, good) = MarketLog::load(&back).unwrap();
        assert_eq!((good, reloaded.len()), (all.len(), log.len()));
    }

    #[test]
    fn torn_tail_is_truncated() {
        let tmp = TempDir::new("torn");
        let store = Store::open(&tmp.0).unwrap();
        let mut log = sample_log();
        let all = log.take_pending();
        store.append_events(ID, &all[..all.len() - 2]).unwrap();
        let image = store.read_events(ID).unwrap().unwrap();
        let (partial, good) = MarketLog::load(&image).unwrap();
        assert!(good < image.len());
        store.truncate_events(ID, good as u64).unwrap();
        assert_eq!(store.read_events(ID).unwrap().unwrap().len(), good);
        assert_eq!(partial.len(), log.len() - 1);
        // A log that cannot be read at all is set aside, not appended to.
        store.quarantine_events(ID);
        assert!(store.read_events(ID).unwrap().is_none());
        assert!(tmp.0.join(format!("markets/2026-11-17/{ID}.ev.corrupt")).exists());
    }

    #[test]
    fn prune_removes_only_whole_days_before_cutoff() {
        let tmp = TempDir::new("prune");
        let store = Store::open(&tmp.0).unwrap();
        for d in 0..4 {
            store.write_meta(&meta(ID + d * 86_400)).unwrap();
            for dir in [store.btc_dir(), store.twap_dir()] {
                fs::write(dir.join(format!("{}.bin", day_string((ID + d * 86_400) * 1000))), b"x").unwrap();
            }
        }
        // Cutoff in the middle of the third day: the first two days are entirely older.
        let cutoff = (ID + 2 * 86_400) * 1000;
        assert_eq!(store.prune_before(cutoff).unwrap(), 2);
        assert_eq!(store.scan().iter().map(|m| m.id).collect::<Vec<_>>(), vec![ID + 2 * 86_400, ID + 3 * 86_400]);
        for dir in [store.btc_dir(), store.twap_dir()] {
            let mut left: Vec<String> = fs::read_dir(dir).unwrap().flatten().map(|e| e.file_name().into_string().unwrap()).collect();
            left.sort();
            assert_eq!(left, vec!["2026-11-19.bin", "2026-11-20.bin"]);
        }
        assert_eq!(store.prune_before(0).unwrap(), 0);
    }

    #[test]
    fn heartbeat_and_usage() {
        let tmp = TempDir::new("hb");
        let store = Store::open(&tmp.0).unwrap();
        assert_eq!(store.read_heartbeat(), None);
        store.write_heartbeat(1_794_927_600_123);
        assert_eq!(store.read_heartbeat(), Some(1_794_927_600_123));
        store.append_events(ID, &[0u8; 1000]).unwrap();
        assert!(store.disk_usage() >= 1000);
    }
}
