//! Developer tools: replay recorded websocket traffic through the ingest pipeline.
//!
//! Capture format (one frame per record): `<recv_ms>\t<raw frame>\n`. The first record
//! is a JSON header `{"_meta": {slug: {"cid", "tokens": [up, down], ...}}}`.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use serde::Deserialize;

use crate::book::{Class, ReplayState};
use crate::ingest::{FeedStats, Ingest};
use crate::mlog::{LogView, MarketLog};
use crate::registry::{MarketMeta, PERIOD_MS, Registry, id_from_slug};

#[derive(Deserialize)]
struct CapMeta {
    cid: String,
    tokens: Vec<String>,
}

#[derive(Deserialize)]
struct CapHeader {
    _meta: BTreeMap<String, CapMeta>,
}

/// Split a capture into `(recv_ms, frame)` records. Frames may contain newlines.
pub fn split_capture(data: &str) -> Vec<(i64, &str)> {
    let mut out: Vec<(i64, &str)> = Vec::new();
    let mut start: Option<(i64, usize)> = None; // (recv_ms, payload offset)
    let mut pos = 0usize;
    for line in data.split_inclusive('\n') {
        let head = line.as_bytes();
        let is_record = head.len() > 14 && head[13] == b'\t' && head[..13].iter().all(|b| b.is_ascii_digit());
        if is_record {
            if let Some((ts, off)) = start.take() {
                out.push((ts, data[off..pos].trim_end_matches('\n')));
            }
            start = Some((line[..13].parse().unwrap_or(0), pos + 14));
        }
        pos += line.len();
    }
    if let Some((ts, off)) = start {
        out.push((ts, data[off..].trim_end_matches('\n')));
    }
    out
}

/// Feed a capture through [`Ingest`]. Returns the registry holding the rebuilt logs.
pub fn ingest_capture(data: &str) -> Result<(Arc<Registry>, FeedStats)> {
    let records = split_capture(data);
    let Some((_, first)) = records.first() else { bail!("empty capture") };
    let header: CapHeader = serde_json::from_str(first).context("capture header")?;
    let reg = Arc::new(Registry::new(4));
    for (slug, m) in &header._meta {
        let id = id_from_slug(slug).with_context(|| format!("bad slug {slug}"))?;
        if m.tokens.len() != 2 {
            bail!("market {slug} needs two tokens");
        }
        let meta = MarketMeta {
            id,
            slug: slug.clone(),
            condition_id: m.cid.clone(),
            up_token: m.tokens[0].clone(),
            down_token: m.tokens[1].clone(),
            start_ms: id * 1000,
            end_ms: id * 1000 + PERIOD_MS,
            ..Default::default()
        };
        if let Some(m) = reg.register(&meta, MarketLog::new()) {
            m.arb.lock().add_source(0);
        }
    }
    let ingest = Ingest::new(reg.clone());
    let stats = FeedStats::default();
    for (recv_ms, frame) in &records[1..] {
        if frame.starts_with("{\"_") {
            continue; // probe bookkeeping records
        }
        ingest.handle_text(0, frame, *recv_ms, &stats);
    }
    Ok((reg, stats))
}

/// FNV-1a over a canonical text rendering of every event, derived flags included.
pub fn digest(view: &LogView) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut line = String::new();
    for e in view.iter() {
        line.clear();
        let _ = writeln!(line, "{},{},{},{},{}", e.dt, e.tag, e.aux, e.price, e.size);
        for b in line.bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// Print a JSON summary per market, for comparison with the Python reference.
pub fn replay_capture(path: &str) -> Result<()> {
    let data = std::fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
    let t0 = std::time::Instant::now();
    let (reg, stats) = ingest_capture(&data)?;
    let ingest_ms = t0.elapsed().as_millis();
    let mut out = serde_json::Map::new();
    for m in reg.active() {
        let log = m.log.lock();
        let view = log.view();
        let t1 = std::time::Instant::now();
        let (mut st, it) = view.replay_from(0);
        let mut classes = [0u64; 5];
        let mut max_queue = 0usize;
        for e in it {
            if let Some(a) = st.apply(e) {
                classes[match a.class {
                    Class::Base => 0,
                    Class::Add => 1,
                    Class::Cancel => 2,
                    Class::Fill => 3,
                    Class::Noop => 4,
                }] += 1;
                if let Some(l) = st.sides[a.side].get(&a.price) {
                    max_queue = max_queue.max(l.orders.len());
                }
            }
        }
        let replay_us = t1.elapsed().as_micros();
        let levels = |s: &ReplayState, side: usize| -> Vec<serde_json::Value> {
            s.sides[side].iter().map(|(p, l)| serde_json::json!([p, l.total, l.count()])).collect()
        };
        out.insert(
            m.slug.clone(),
            serde_json::json!({
                "events": view.len(),
                "digest": format!("{:016x}", digest(&view)),
                "classes": {"base": classes[0], "add": classes[1], "cancel": classes[2], "fill": classes[3], "noop": classes[4]},
                "trades": log.stats.trades,
                "trades_matched": log.stats.trades_matched,
                "trade_n": log.stats.trade_n,
                "trade_sz": log.stats.trade_sz,
                "book_checks": log.stats.book_checks,
                "book_mismatches": log.stats.book_mismatches,
                "est": {"exact": st.est.exact, "base": st.est.base, "fifo": st.est.fifo},
                "max_queue": max_queue,
                "bids": levels(&st, 0),
                "asks": levels(&st, 1),
                "resolved": log.resolved().map(|r| r.1),
                "tick_bp": log.tick_bp(),
                "chunks": view.chunks.len(),
                "replay_us": replay_us,
            }),
        );
    }
    use std::sync::atomic::Ordering::Relaxed;
    eprintln!(
        "ingest: {} frames, {} bytes in {} ms ({} parse errors, {} for unknown markets)",
        stats.frames.load(Relaxed),
        stats.bytes.load(Relaxed),
        ingest_ms,
        stats.parse_errors.load(Relaxed),
        stats.unknown_market.load(Relaxed)
    );
    println!("{}", serde_json::to_string(&serde_json::Value::Object(out))?);
    Ok(())
}

/// Aggregate one market of a capture and write the wire-format frames to `out`.
pub fn frames_capture(path: &str, id: i64, t0: i64, bucket: i64, n: usize, out: &str) -> Result<()> {
    let data = std::fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
    let (reg, _) = ingest_capture(&data)?;
    let m = reg.get_active(id).with_context(|| format!("market {id} not in capture"))?;
    let view = m.log.lock().view();
    let t = std::time::Instant::now();
    let frames = crate::agg::aggregate(&view, &crate::agg::Request { t0, bucket, n, limit_ts: i64::MAX });
    let agg_us = t.elapsed().as_micros();
    let bytes = frames.encode(serde_json::json!({ "id": id }), &crate::btc::Prices::default());
    eprintln!("aggregate: n={} tracks={} trades={} in {} us, {} bytes", frames.n, frames.tracks.len(), frames.trades.len(), agg_us, bytes.len());
    std::fs::write(out, bytes)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capture_records_are_split_on_timestamp_prefix() {
        let data = "1794927974000\t{\"_meta\":{}}\n1794927974001\t{\"a\":\"x\ny\"}\n1794927974002\tPONG\n";
        let r = split_capture(data);
        assert_eq!(r.len(), 3);
        assert_eq!(r[1], (1_794_927_974_001, "{\"a\":\"x\ny\"}"));
        assert_eq!(r[2], (1_794_927_974_002, "PONG"));
        assert!(split_capture("").is_empty());
    }
}
