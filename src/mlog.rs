//! Per-market event log: turns the raw feed (snapshots, deltas, trades) into the
//! normalized, persisted event sequence and keeps it queryable while it grows.
//!
//! Responsibilities
//! * maintain the raw Up book so every delta can be classified and snapshots verified;
//! * decide what a `book` snapshot means (baseline, post-gap resync, or just a check);
//! * attribute trades to the book removals they caused (fills vs cancels);
//! * encode appended events for the disk writer;
//! * seal old events into immutable chunks, each with the replay state that precedes
//!   it, so queries can start from the nearest checkpoint without holding any lock.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::book::{ASK, BID, ReplayState};
use crate::event::{
    self, A_MATCHED, Decoder, Ev, GAP_DESYNC, GAP_START, K_GAP, K_LEVEL, K_RESOLVED, K_TICK,
    K_TRADE, SRC_DELTA, SRC_RESYNC, SRC_SNAPSHOT,
};
use crate::fixed::PRICE_SCALE;

/// Events per sealed chunk (one replay checkpoint per chunk).
pub const CHUNK: usize = 8192;
/// How far back (ms) a trade looks for the book removals it caused. The removal
/// reaches us before its trade message; observed lag is ~20 ms median, <500 ms max.
pub const LOOKBACK_MS: u32 = 1500;
/// Level sizes are rounded to 0.01 shares in the feed, trade sizes are exact.
const TOL: u64 = 10_100;
/// A trade reports the size-weighted average fill price rounded to the tick.
const VWAP_TOL_BP: u128 = 110;
const MAX_GROUPS: usize = 24;
const MAX_SUBSET: usize = 12;
const RING_CAP: usize = 16_384;
/// A snapshot mismatch must persist this long (and this many snapshots) before the
/// book is forcibly resynced. Snapshots are not serialized with the delta stream, so
/// isolated mismatches are normal and heal by themselves.
const DESYNC_MIN_MS: i64 = 3000;
const DESYNC_MIN_RUN: u32 = 3;

/// An immutable run of events plus the replay state right before its first event.
pub struct Chunk {
    pub evs: Box<[Ev]>,
    pub before: ReplayState,
}

#[derive(Clone, Copy)]
struct Removal {
    /// Global event index.
    idx: usize,
    dt: u32,
    price: u16,
    drop: u64,
    used: bool,
}

/// Counters accumulated over the whole log.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct LogStats {
    pub events: u64,
    /// Order placements observed (size increases).
    pub adds: u64,
    /// Removals observed (size decreases), fills included.
    pub removes: u64,
    /// Removals attributed to trades.
    pub fills: u64,
    /// Updates that left a level unchanged.
    pub noops: u64,
    pub snapshot_levels: u64,
    pub resync_levels: u64,
    pub trades: u64,
    /// Trades matched to book removals.
    pub trades_matched: u64,
    /// Trade counts: Up-buy, Up-sell, Down-buy, Down-sell (taker side).
    pub trade_n: [u64; 4],
    /// Traded shares (micro) in the same order.
    pub trade_sz: [u64; 4],
    /// Traded dollars, micro-USDC.
    pub notional: u64,
    /// Data gaps (disconnects, restarts).
    pub gaps: u64,
    pub book_checks: u64,
    pub book_mismatches: u64,
    pub forced_resyncs: u64,
    /// Deltas ignored because the book had no baseline yet.
    pub dropped_unsynced: u64,
}

/// A consistent, lock-free view of a log for queries.
pub struct LogView {
    pub base_ts: i64,
    pub chunks: Vec<Arc<Chunk>>,
    pub tail_before: ReplayState,
    pub tail: Vec<Ev>,
    #[cfg(test)]
    pub last_dt: u32,
    #[cfg(test)]
    pub resolved: Option<(i64, u8)>,
    /// Closed unobserved intervals `(from ms, to ms, reason)`, oldest first.
    pub gaps: Vec<(i64, i64, u8)>,
    /// An interruption that has not ended yet: `(from ms, reason)`.
    pub open_gap: Option<(i64, u8)>,
    /// Tick-size changes `(ms, tick bp)`, oldest first.
    pub ticks: Vec<(i64, u16)>,
    /// False until the first snapshot arrived (nothing has been observed yet).
    pub started: bool,
}

impl LogView {
    pub fn len(&self) -> usize {
        self.chunks.iter().map(|c| c.evs.len()).sum::<usize>() + self.tail.len()
    }

    #[cfg(test)]
    pub fn last_ts(&self) -> i64 {
        self.base_ts + self.last_dt as i64
    }

    /// Clamp an absolute timestamp to this log's `dt` domain.
    pub fn dt_of(&self, ts: i64) -> u32 {
        (ts - self.base_ts).clamp(0, u32::MAX as i64) as u32
    }

    /// Replay state and events from the latest checkpoint that lies strictly before
    /// `dt`. Events earlier than `dt` in the returned stream must still be applied.
    pub fn replay_from(&self, dt: u32) -> (ReplayState, impl Iterator<Item = &Ev>) {
        let mut start = 0usize;
        for (i, c) in self.chunks.iter().enumerate() {
            match c.evs.first() {
                Some(e) if e.dt < dt => start = i,
                _ => break,
            }
        }
        let tail_starts_before = self.tail.first().is_some_and(|e| e.dt < dt);
        let (state, chunk_from) = if tail_starts_before || self.chunks.is_empty() {
            (self.tail_before.clone(), self.chunks.len())
        } else {
            (self.chunks[start].before.clone(), start)
        };
        let it = self.chunks[chunk_from..].iter().flat_map(|c| c.evs.iter()).chain(self.tail.iter());
        (state, it)
    }

    /// All events from the beginning.
    pub fn iter(&self) -> impl Iterator<Item = &Ev> {
        self.chunks.iter().flat_map(|c| c.evs.iter()).chain(self.tail.iter())
    }
}

pub struct MarketLog {
    base_ts: i64,
    has_base: bool,
    last_dt: u32,
    sealed: Vec<Arc<Chunk>>,
    sealed_len: usize,
    tail: Vec<Ev>,
    /// Replay state after all sealed chunks (= before `tail`).
    seal_state: ReplayState,
    /// Raw Up book as last reported by the feed: `[bids, asks]`, price -> size.
    book: [BTreeMap<u16, u64>; 2],
    synced: bool,
    /// Start (ms) and reason of an unobserved interval awaiting its closing snapshot.
    gap_from: Option<(i64, u8)>,
    removals: [VecDeque<Removal>; 2],
    mismatch_run: u32,
    mismatch_first_ts: i64,
    /// Encoded records not yet written to disk.
    pending: Vec<u8>,
    persist: bool,
    tick_bp: u16,
    /// Tick size learned before the first snapshot.
    initial_tick: u16,
    resolved: Option<(i64, u8)>,
    gaps: Vec<(i64, i64, u8)>,
    ticks: Vec<(i64, u16)>,
    pub stats: LogStats,
}

impl Default for MarketLog {
    fn default() -> Self {
        Self::new()
    }
}

impl MarketLog {
    pub fn new() -> MarketLog {
        MarketLog {
            base_ts: 0,
            has_base: false,
            last_dt: 0,
            sealed: Vec::new(),
            sealed_len: 0,
            tail: Vec::new(),
            seal_state: ReplayState::default(),
            book: [BTreeMap::new(), BTreeMap::new()],
            synced: false,
            gap_from: None,
            removals: [VecDeque::new(), VecDeque::new()],
            mismatch_run: 0,
            mismatch_first_ts: 0,
            pending: Vec::new(),
            persist: true,
            tick_bp: 0,
            initial_tick: 0,
            resolved: None,
            gaps: Vec::new(),
            ticks: Vec::new(),
            stats: LogStats::default(),
        }
    }

    /// Rebuild a log from a file image. Returns the log and the number of bytes that
    /// decoded cleanly (shorter than the input when the file has a torn tail).
    pub fn load(bytes: &[u8]) -> Result<(MarketLog, usize)> {
        let mut dec = Decoder::new(bytes)?;
        let mut log = MarketLog::new();
        log.persist = false;
        log.base_ts = dec.base_ts;
        log.has_base = true;
        for ev in dec.by_ref() {
            log.last_dt = ev.dt;
            log.absorb(ev);
        }
        log.persist = true;
        Ok((log, dec.good_len()))
    }

    // ---- accessors -----------------------------------------------------------------------

    pub fn len(&self) -> usize {
        self.sealed_len + self.tail.len()
    }
    pub fn first_ts(&self) -> Option<i64> {
        self.has_base.then_some(self.base_ts)
    }
    pub fn last_ts(&self) -> Option<i64> {
        self.has_base.then_some(self.base_ts + self.last_dt as i64)
    }
    pub fn is_synced(&self) -> bool {
        self.synced
    }
    /// Current tick size in bp (0 when unknown).
    pub fn tick_bp(&self) -> u16 {
        if self.tick_bp != 0 { self.tick_bp } else { self.initial_tick }
    }
    /// `(timestamp ms, winner code)` once the market resolved.
    pub fn resolved(&self) -> Option<(i64, u8)> {
        self.resolved
    }
    pub fn best_bid(&self) -> Option<u16> {
        self.book[BID].keys().next_back().copied()
    }
    pub fn best_ask(&self) -> Option<u16> {
        self.book[ASK].keys().next().copied()
    }
    /// Raw resting size per side, micro-shares.
    #[cfg(test)]
    pub fn depth(&self) -> [u64; 2] {
        [self.book[BID].values().sum(), self.book[ASK].values().sum()]
    }
    /// Estimator quality counters as of the last sealed checkpoint.
    pub fn est_stats(&self) -> crate::book::EstStats {
        self.seal_state.est
    }

    /// Take the bytes that still have to be appended to the log file.
    pub fn take_pending(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.pending)
    }

    /// Put bytes back in front of the queue after a failed write.
    pub fn restore_pending(&mut self, mut bytes: Vec<u8>) {
        bytes.extend_from_slice(&self.pending);
        self.pending = bytes;
    }

    #[cfg(test)]
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    pub fn view(&self) -> LogView {
        LogView {
            base_ts: self.base_ts,
            chunks: self.sealed.clone(),
            tail_before: self.seal_state.clone(),
            tail: self.tail.clone(),
            #[cfg(test)]
            last_dt: self.last_dt,
            #[cfg(test)]
            resolved: self.resolved,
            gaps: self.gaps.clone(),
            open_gap: if self.resolved.is_some() { None } else { self.gap_from },
            ticks: self.ticks.clone(),
            started: self.has_base,
        }
    }

    // ---- feed input ----------------------------------------------------------------------

    /// The feed for this market was interrupted at `from_ms`. Deltas are ignored until
    /// the next snapshot, which is then applied as a resync preceded by a GAP record.
    pub fn mark_gap(&mut self, from_ms: i64, reason: u8) {
        if self.resolved.is_some() {
            return;
        }
        self.synced = false;
        if self.gap_from.is_none() {
            self.gap_from = Some((from_ms, reason));
        }
    }

    /// Take back a `mark_gap`: it turned out that nothing was missed (another
    /// connection continues exactly where the lost one stopped).
    pub fn resume(&mut self) {
        if self.has_base && self.resolved.is_none() {
            self.synced = true;
            self.gap_from = None;
        }
    }

    /// A full Up-book snapshot (`book` event). `bids`/`asks` are `(price bp, size micro)`.
    pub fn on_snapshot(&mut self, ts: i64, bids: &[(u16, u64)], asks: &[(u16, u64)]) {
        if self.resolved.is_some() {
            return;
        }
        let target = [to_map(bids), to_map(asks)];
        if !self.synced {
            let first = !self.has_base;
            let gap = self.gap_from.take();
            if first {
                // Observation starts here, even if the book is still empty.
                self.push(ts, Ev::gap(0, GAP_START, 0));
                if self.initial_tick != 0 {
                    self.push(ts, Ev::tick(0, self.initial_tick));
                }
                self.apply_snapshot(ts, &target, SRC_SNAPSHOT);
            } else {
                if let Some((from_ms, reason)) = gap {
                    // A snapshot carries the time of the book's last change. If the book
                    // is what it was and has not changed since observation stopped,
                    // nothing happened in between and nothing was missed.
                    if self.book != target || ts > from_ms {
                        let ts_c = ts.max(self.base_ts + self.last_dt as i64);
                        let dur = (ts_c - from_ms).max(0) as u64;
                        self.push(ts, Ev::gap(0, reason, dur));
                    }
                }
                self.apply_snapshot(ts, &target, SRC_RESYNC);
            }
            self.synced = true;
            self.mismatch_run = 0;
            return;
        }
        self.stats.book_checks += 1;
        if self.book == target {
            self.mismatch_run = 0;
            return;
        }
        self.stats.book_mismatches += 1;
        if self.mismatch_run == 0 {
            self.mismatch_first_ts = ts;
        }
        self.mismatch_run += 1;
        if self.mismatch_run >= DESYNC_MIN_RUN && ts - self.mismatch_first_ts >= DESYNC_MIN_MS {
            self.stats.forced_resyncs += 1;
            self.push(ts, Ev::gap(0, GAP_DESYNC, 0));
            self.apply_snapshot(ts, &target, SRC_RESYNC);
            self.mismatch_run = 0;
        }
    }

    fn apply_snapshot(&mut self, ts: i64, target: &[BTreeMap<u16, u64>; 2], src: u8) {
        for side in [BID, ASK] {
            let mut prices: Vec<u16> = self.book[side].keys().chain(target[side].keys()).copied().collect();
            prices.sort_unstable();
            prices.dedup();
            for p in prices {
                let cur = self.book[side].get(&p).copied().unwrap_or(0);
                let want = target[side].get(&p).copied().unwrap_or(0);
                if cur != want {
                    self.push(ts, Ev::level(0, side == ASK, src, p, want));
                }
            }
        }
    }

    /// One `price_change` entry for the Up token: the level's new absolute size.
    pub fn on_delta(&mut self, ts: i64, ask: bool, price: u16, size: u64) {
        if self.resolved.is_some() {
            return;
        }
        if !self.synced {
            self.stats.dropped_unsynced += 1;
            return;
        }
        self.push(ts, Ev::level(0, ask, SRC_DELTA, price, size));
    }

    /// A trade (`last_trade_price`). `price` is the traded token's own price.
    pub fn on_trade(&mut self, ts: i64, down: bool, sell: bool, price: u16, size: u64) {
        if self.resolved.is_some() {
            return;
        }
        self.push(ts, Ev::trade(0, down, sell, price, size));
    }

    /// The tick size is `tick_bp` as of `ts`. Before observation starts the value is
    /// remembered and recorded together with the first snapshot.
    pub fn on_tick(&mut self, ts: i64, tick_bp: u16) {
        if self.resolved.is_some() || tick_bp == 0 || tick_bp == self.tick_bp {
            return;
        }
        if !self.has_base {
            self.initial_tick = tick_bp;
            return;
        }
        self.push(ts, Ev::tick(0, tick_bp));
    }

    pub fn on_resolved(&mut self, ts: i64, winner: u8) {
        if self.resolved.is_some() {
            return;
        }
        if !self.synced && self.has_base {
            // The market ended while it was not being observed (the recorder was down
            // or disconnected). Say so, and drop the book as it was last seen: a
            // resolved market has none.
            if let Some((from_ms, reason)) = self.gap_from.take() {
                let ts_c = ts.max(self.base_ts + self.last_dt as i64);
                self.push(ts, Ev::gap(0, reason, (ts_c - from_ms).max(0) as u64));
            }
            self.apply_snapshot(ts, &[BTreeMap::new(), BTreeMap::new()], SRC_RESYNC);
        }
        self.push(ts, Ev::resolved(0, winner));
    }

    // ---- core ------------------------------------------------------------------------------

    /// Stamp, encode and absorb a new event.
    fn push(&mut self, ts: i64, mut ev: Ev) {
        if !self.has_base {
            self.base_ts = ts;
            self.has_base = true;
            if self.persist {
                event::write_header(&mut self.pending, ts);
            }
        }
        // Log time never runs backwards: trade and snapshot messages carry timestamps
        // from a different stage of the exchange pipeline than deltas do.
        let dt = (ts - self.base_ts).clamp(self.last_dt as i64, u32::MAX as i64) as u32;
        ev.dt = dt;
        if self.persist {
            event::encode(&mut self.pending, &ev, self.last_dt);
        }
        self.last_dt = dt;
        self.absorb(ev);
    }

    /// Update all derived state for an event whose `dt` is final, and store it.
    fn absorb(&mut self, ev: Ev) {
        let idx = self.sealed_len + self.tail.len();
        self.stats.events += 1;
        match ev.kind() {
            K_LEVEL => {
                let side = ev.side();
                let old = self.book[side].get(&ev.price).copied().unwrap_or(0);
                if ev.size == 0 {
                    self.book[side].remove(&ev.price);
                } else {
                    self.book[side].insert(ev.price, ev.size);
                }
                self.tail.push(ev);
                match ev.src() {
                    SRC_DELTA => {
                        if ev.size > old {
                            self.stats.adds += 1;
                        } else if ev.size < old {
                            self.stats.removes += 1;
                            let ring = &mut self.removals[side];
                            let horizon = ev.dt.saturating_sub(LOOKBACK_MS);
                            while ring.front().is_some_and(|r| r.dt < horizon) || ring.len() >= RING_CAP {
                                ring.pop_front();
                            }
                            ring.push_back(Removal { idx, dt: ev.dt, price: ev.price, drop: old - ev.size, used: false });
                        } else {
                            self.stats.noops += 1;
                        }
                    }
                    SRC_SNAPSHOT => self.stats.snapshot_levels += 1,
                    _ => self.stats.resync_levels += 1,
                }
            }
            K_TRADE => {
                let cat = (ev.is_down() as usize) * 2 + ev.is_sell() as usize;
                self.stats.trades += 1;
                self.stats.trade_n[cat] += 1;
                self.stats.trade_sz[cat] += ev.size;
                self.stats.notional += (ev.size as u128 * ev.price as u128 / PRICE_SCALE as u128) as u64;
                self.tail.push(ev);
                self.attribute(idx);
            }
            K_GAP => {
                let to = self.base_ts + ev.dt as i64;
                match ev.sub() {
                    GAP_START => {}
                    GAP_DESYNC => {
                        if !self.persist {
                            self.stats.forced_resyncs += 1;
                        }
                    }
                    reason => {
                        self.stats.gaps += 1;
                        self.gaps.push((to - ev.size as i64, to, reason));
                    }
                }
                self.tail.push(ev);
            }
            K_TICK => {
                self.tick_bp = ev.price;
                self.ticks.push((self.base_ts + ev.dt as i64, ev.price));
                self.tail.push(ev);
            }
            K_RESOLVED => {
                self.resolved = Some((self.base_ts + ev.dt as i64, ev.sub()));
                self.tail.push(ev);
            }
            _ => self.tail.push(ev),
        }
        self.maybe_seal();
    }

    /// Find the book removals caused by the trade at global index `idx` and flag them
    /// (and the trade) as matched.
    fn attribute(&mut self, idx: usize) {
        let tpos = idx - self.sealed_len;
        let tr = self.tail[tpos];
        let up = !tr.is_down();
        let buy = !tr.is_sell();
        // The maker order rested on the Up book's ask side when the taker bought Up
        // or sold Down, on the bid side otherwise.
        let side_m = if up == buy { ASK } else { BID };
        let price_m = if up { tr.price } else { (PRICE_SCALE as u16).saturating_sub(tr.price) };
        let need = tr.size;
        let lo = tr.dt.saturating_sub(LOOKBACK_MS);

        let ring = &self.removals[side_m];
        // Candidate ring positions, most recent first.
        let mut cands: Vec<usize> = Vec::new();
        for i in (0..ring.len()).rev() {
            if ring[i].dt < lo {
                break;
            }
            if !ring[i].used {
                cands.push(i);
            }
        }

        let mut chosen: Vec<usize> = Vec::new();
        // 1. One removal of the trade's size at the trade's level.
        if let Some(&i) = cands.iter().find(|&&i| ring[i].price == price_m && ring[i].drop.abs_diff(need) <= TOL) {
            chosen.push(i);
        }
        if chosen.is_empty() {
            // 2. A sweep is matched atomically: all its removals share one timestamp.
            let mut groups: Vec<Vec<usize>> = Vec::new();
            for &i in &cands {
                match groups.last_mut() {
                    Some(g) if ring[g[0]].dt == ring[i].dt => g.push(i),
                    _ => {
                        if groups.len() == MAX_GROUPS {
                            break;
                        }
                        groups.push(vec![i]);
                    }
                }
            }
            let ok = |sub: &[usize]| -> bool {
                let tot: u64 = sub.iter().map(|&i| ring[i].drop).sum();
                if tot.abs_diff(need) > TOL * sub.len() as u64 {
                    return false;
                }
                let num: u128 = sub.iter().map(|&i| ring[i].drop as u128 * ring[i].price as u128).sum();
                num.abs_diff(price_m as u128 * tot as u128) <= VWAP_TOL_BP * tot as u128
            };
            if let Some(g) = groups.iter().find(|g| ok(g)) {
                chosen = g.clone();
            } else {
                // 3. ... possibly mixed with unrelated cancels in the same millisecond.
                'outer: for g in &groups {
                    let n = g.len();
                    if !(2..=MAX_SUBSET).contains(&n) {
                        continue;
                    }
                    let mut masks: Vec<u32> = (1..(1u32 << n) - 1).collect();
                    masks.sort_unstable_by_key(|m| (m.count_ones(), *m));
                    for mask in masks {
                        let sub: Vec<usize> = (0..n).filter(|b| mask >> b & 1 == 1).map(|b| g[b]).collect();
                        if ok(&sub) {
                            chosen = sub;
                            break 'outer;
                        }
                    }
                }
            }
        }
        if chosen.is_empty() {
            return;
        }
        for i in chosen {
            let r = &mut self.removals[side_m][i];
            r.used = true;
            let gi = r.idx;
            if let Some(e) = gi.checked_sub(self.sealed_len).and_then(|p| self.tail.get_mut(p)) {
                e.aux |= A_MATCHED;
                self.stats.fills += 1;
            }
        }
        self.tail[tpos].aux |= A_MATCHED;
        self.stats.trades_matched += 1;
    }

    /// Move events that can no longer change (older than the attribution window) into
    /// immutable chunks.
    fn maybe_seal(&mut self) {
        while self.tail.len() >= 2 * CHUNK {
            let boundary = self.tail[CHUNK - 1].dt;
            if boundary.saturating_add(LOOKBACK_MS + 500) >= self.last_dt {
                break;
            }
            self.seal(CHUNK);
        }
    }

    fn seal(&mut self, n: usize) {
        let rest = self.tail.split_off(n);
        let evs = std::mem::replace(&mut self.tail, rest).into_boxed_slice();
        let before = self.seal_state.clone();
        for e in evs.iter() {
            self.seal_state.apply(e);
        }
        self.sealed_len += evs.len();
        self.sealed.push(Arc::new(Chunk { evs, before }));
    }

    /// Seal everything. Only for logs that will receive no further events.
    pub fn freeze(mut self) -> LogView {
        while self.tail.len() > CHUNK {
            self.seal(CHUNK);
        }
        if !self.tail.is_empty() {
            let n = self.tail.len();
            self.seal(n);
        }
        self.view()
    }
}

fn to_map(levels: &[(u16, u64)]) -> BTreeMap<u16, u64> {
    levels.iter().filter(|(_, s)| *s > 0).copied().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::book::Class;
    use crate::event::{GAP_DISCONNECT, GAP_RESTART, WIN_UP};

    const S: u64 = 1_000_000;
    const T0: i64 = 1_794_927_600_000;

    fn snap(log: &mut MarketLog, ts: i64, bids: &[(u16, u64)], asks: &[(u16, u64)]) {
        let b: Vec<_> = bids.iter().map(|(p, s)| (*p, s * S)).collect();
        let a: Vec<_> = asks.iter().map(|(p, s)| (*p, s * S)).collect();
        log.on_snapshot(ts, &b, &a);
    }

    fn classes(view: &LogView) -> Vec<Class> {
        let (mut st, it) = view.replay_from(0);
        it.filter_map(|e| st.apply(e).map(|a| a.class)).collect()
    }

    #[test]
    fn first_snapshot_is_baseline_then_deltas_are_classified() {
        let mut log = MarketLog::new();
        log.on_delta(T0 - 5, false, 4900, 5 * S); // before any snapshot: ignored
        assert_eq!(log.stats.dropped_unsynced, 1);
        snap(&mut log, T0, &[(4900, 100), (4800, 50)], &[(5100, 70)]);
        log.on_delta(T0 + 10, false, 4900, 120 * S);
        log.on_delta(T0 + 20, false, 4900, 100 * S);
        log.on_delta(T0 + 30, true, 5100, 70 * S);
        assert_eq!(log.stats.snapshot_levels, 3);
        assert_eq!((log.stats.adds, log.stats.removes, log.stats.noops), (1, 1, 1));
        assert_eq!((log.best_bid(), log.best_ask()), (Some(4900), Some(5100)));
        let v = log.view();
        assert_eq!(
            classes(&v),
            vec![Class::Base, Class::Base, Class::Base, Class::Add, Class::Cancel, Class::Noop]
        );
        assert_eq!(v.base_ts, T0);
        assert_eq!(v.last_ts(), T0 + 30);
        // The log opens with the "observation started" marker, which is not a gap.
        let first = v.iter().next().unwrap();
        assert_eq!((first.kind(), first.sub(), first.dt), (K_GAP, GAP_START, 0));
        assert!(v.started && v.gaps.is_empty() && v.open_gap.is_none());
        assert_eq!(log.stats.gaps, 0);
    }

    #[test]
    fn timestamps_are_clamped_monotonic() {
        let mut log = MarketLog::new();
        snap(&mut log, T0, &[(4900, 100)], &[]);
        log.on_delta(T0 + 100, false, 4900, 90 * S);
        log.on_trade(T0 + 40, false, true, 4900, 10 * S); // arrives late with an older stamp
        let dts: Vec<u32> = log.view().iter().map(|e| e.dt).collect();
        assert_eq!(dts, vec![0, 0, 100, 100]);
    }

    #[test]
    fn empty_first_snapshot_still_starts_observation() {
        let mut log = MarketLog::new();
        assert!(!log.view().started);
        snap(&mut log, T0, &[], &[]);
        assert_eq!((log.len(), log.first_ts()), (1, Some(T0)));
        // The very first order of a brand-new market is seen as a placement.
        log.on_delta(T0 + 9_000, false, 4900, 25 * S);
        assert_eq!(classes(&log.view()), vec![Class::Add]);
        assert!(log.view().started);
    }

    #[test]
    fn tick_known_before_start_is_recorded_with_the_first_snapshot() {
        let mut log = MarketLog::new();
        log.on_tick(T0 - 60_000, 100);
        assert_eq!((log.len(), log.tick_bp()), (0, 100));
        snap(&mut log, T0, &[(4900, 1)], &[]);
        log.on_tick(T0 + 5, 100); // unchanged
        log.on_tick(T0 + 9, 10);
        let v = log.view();
        assert_eq!(v.ticks, vec![(T0, 100), (T0 + 9, 10)]);
        let kinds: Vec<u8> = v.iter().map(|e| e.kind()).collect();
        assert_eq!(kinds, vec![K_GAP, K_TICK, K_LEVEL, K_TICK]);
    }

    #[test]
    fn matching_snapshots_only_verify() {
        let mut log = MarketLog::new();
        snap(&mut log, T0, &[(4900, 100)], &[(5100, 70)]);
        let n = log.len();
        snap(&mut log, T0 + 50, &[(4900, 100)], &[(5100, 70)]);
        assert_eq!(log.len(), n);
        assert_eq!((log.stats.book_checks, log.stats.book_mismatches), (1, 0));
    }

    #[test]
    fn transient_snapshot_mismatch_is_tolerated_but_persistent_one_resyncs() {
        let mut log = MarketLog::new();
        snap(&mut log, T0, &[(4900, 100)], &[]);
        // Three mismatches within a few ms: snapshot merely ahead of the delta stream.
        for i in 0..3 {
            snap(&mut log, T0 + 10 + i, &[(4900, 90)], &[]);
        }
        assert_eq!((log.stats.book_mismatches, log.stats.forced_resyncs), (3, 0));
        assert_eq!(log.depth()[BID], 100 * S);
        // The delta arrives; the next snapshot matches and the run resets.
        log.on_delta(T0 + 20, false, 4900, 90 * S);
        snap(&mut log, T0 + 30, &[(4900, 90)], &[]);
        // A mismatch that survives 3 snapshots over 3 s is a real desync.
        snap(&mut log, T0 + 1000, &[(4900, 80)], &[]);
        snap(&mut log, T0 + 2500, &[(4900, 80)], &[]);
        assert_eq!(log.stats.forced_resyncs, 0);
        snap(&mut log, T0 + 4100, &[(4900, 80)], &[(5200, 5)]);
        assert_eq!(log.stats.forced_resyncs, 1);
        assert_eq!(log.depth(), [80 * S, 5 * S]);
        let v = log.view();
        let kinds: Vec<u8> = v.iter().map(|e| e.kind()).collect();
        assert_eq!(kinds, vec![K_GAP, K_LEVEL, K_LEVEL, K_GAP, K_LEVEL, K_LEVEL]);
        assert_eq!(v.iter().filter(|e| e.kind() == K_LEVEL && e.src() == SRC_RESYNC).count(), 2);
        // A desync marker is not a coverage gap.
        assert_eq!(log.stats.gaps, 0);
    }

    #[test]
    fn gap_then_snapshot_becomes_resync_with_gap_record() {
        let mut log = MarketLog::new();
        snap(&mut log, T0, &[(4900, 100), (4800, 40)], &[(5100, 70)]);
        log.on_delta(T0 + 500, false, 4900, 130 * S);
        log.mark_gap(T0 + 1_000, GAP_DISCONNECT);
        log.mark_gap(T0 + 1_200, GAP_DISCONNECT); // the earliest start wins
        log.on_delta(T0 + 1_500, false, 4900, 999 * S);
        assert_eq!(log.stats.dropped_unsynced, 1);
        assert_eq!(log.view().open_gap, Some((T0 + 1_000, GAP_DISCONNECT)));
        // After reconnect: 4900 changed, 4800 vanished, 5100 unchanged, 5000 is new.
        snap(&mut log, T0 + 3_000, &[(4900, 110)], &[(5100, 70), (5000, 5)]);
        assert!(log.is_synced());
        let v = log.view();
        let gap: Vec<&Ev> = v.iter().filter(|e| e.kind() == K_GAP && e.sub() != GAP_START).collect();
        assert_eq!(gap.len(), 1);
        assert_eq!((gap[0].sub(), gap[0].size, gap[0].dt), (GAP_DISCONNECT, 2_000, 3_000));
        assert_eq!(v.gaps, vec![(T0 + 1_000, T0 + 3_000, GAP_DISCONNECT)]);
        let resync: Vec<(bool, u16, u64)> = v
            .iter()
            .filter(|e| e.kind() == K_LEVEL && e.src() == SRC_RESYNC)
            .map(|e| (e.is_ask(), e.price, e.size / S))
            .collect();
        assert_eq!(resync, vec![(false, 4800, 0), (false, 4900, 110), (true, 5000, 5)]);
        assert_eq!(log.stats.gaps, 1);
        assert_eq!(log.depth(), [110 * S, 75 * S]);
    }

    #[test]
    fn a_gap_can_be_taken_back_when_nothing_was_missed() {
        let mut log = MarketLog::new();
        log.resume(); // nothing recorded yet: stays unsynced
        assert!(!log.is_synced());
        snap(&mut log, T0, &[(4900, 100)], &[]);
        log.mark_gap(T0 + 50, GAP_DISCONNECT);
        assert!(!log.is_synced());
        log.resume();
        assert!(log.is_synced());
        log.on_delta(T0 + 60, false, 4900, 110 * S);
        snap(&mut log, T0 + 70, &[(4900, 110)], &[]);
        assert_eq!((log.stats.gaps, log.stats.adds, log.stats.book_checks), (0, 1, 1));
        assert!(log.view().open_gap.is_none());
    }

    #[test]
    fn a_quiet_market_has_no_gap_when_nothing_changed_while_unobserved() {
        let mut log = MarketLog::new();
        snap(&mut log, T0, &[(4900, 100)], &[(5100, 70)]);
        log.on_delta(T0 + 1_000, false, 4900, 120 * S);
        let n = log.len();
        // Observation stops at T0+60s. The snapshot after it shows the same book, last
        // changed at T0+1s: nothing happened in between.
        log.mark_gap(T0 + 60_000, GAP_RESTART);
        snap(&mut log, T0 + 1_000, &[(4900, 120)], &[(5100, 70)]);
        assert!(log.is_synced());
        assert_eq!(log.len(), n, "no gap record, no corrections");
        assert_eq!(log.stats.gaps, 0);
        assert!(log.view().gaps.is_empty() && log.view().open_gap.is_none());
        // Same book but changed since (something came and went): that was missed.
        log.mark_gap(T0 + 120_000, GAP_RESTART);
        snap(&mut log, T0 + 150_000, &[(4900, 120)], &[(5100, 70)]);
        assert_eq!(log.view().gaps, vec![(T0 + 120_000, T0 + 150_000, GAP_RESTART)]);
        assert_eq!(log.stats.resync_levels, 0);
    }

    #[test]
    fn a_market_that_ends_while_unobserved_records_the_gap_and_drops_its_book() {
        let mut log = MarketLog::new();
        snap(&mut log, T0, &[(4900, 100), (4800, 40)], &[(5100, 70)]);
        log.mark_gap(T0 + 10_000, GAP_RESTART);
        // The recorder comes back after the market was settled and learns the outcome.
        log.on_resolved(T0 + 400_000, WIN_UP);
        let v = log.view();
        assert_eq!(v.gaps, vec![(T0 + 10_000, T0 + 400_000, GAP_RESTART)]);
        assert!(v.open_gap.is_none());
        assert_eq!(log.depth(), [0, 0], "the last seen book is not carried past the gap");
        let kinds: Vec<u8> = v.iter().skip(4).map(|e| e.kind()).collect();
        assert_eq!(kinds, vec![K_GAP, K_LEVEL, K_LEVEL, K_LEVEL, K_RESOLVED]);
        assert_eq!(log.resolved(), Some((T0 + 400_000, WIN_UP)));
        // Reloading reproduces it.
        let (again, _) = MarketLog::load(&log.take_pending()).unwrap();
        assert_eq!(again.view().gaps, v.gaps);
        assert_eq!(again.depth(), [0, 0]);

        // A market that was being observed when it resolved needs none of this.
        let mut live = MarketLog::new();
        snap(&mut live, T0, &[(4900, 100)], &[]);
        live.on_delta(T0 + 5, false, 4900, 0);
        live.on_resolved(T0 + 10, WIN_UP);
        assert_eq!((live.stats.gaps, live.stats.resync_levels), (0, 0));
    }

    #[test]
    fn single_fill_is_attributed_to_the_right_removal() {
        let mut log = MarketLog::new();
        snap(&mut log, T0, &[(1500, 300)], &[(1600, 200)]);
        log.on_delta(T0 + 100, false, 1500, 295 * S); // cancel of 5
        log.on_delta(T0 + 110, false, 1500, 293_820_000); // -1.18: the fill (rounded)
        log.on_delta(T0 + 115, false, 1500, 283_820_000); // cancel of 10
        // Taker buys Down at 0.85 == hits the Up bid at 0.15.
        log.on_trade(T0 + 130, true, false, 8500, 1_176_471);
        assert_eq!((log.stats.trades, log.stats.trades_matched, log.stats.fills), (1, 1, 1));
        assert_eq!(log.stats.trade_n, [0, 0, 1, 0]);
        assert_eq!(log.stats.notional, 1_176_471 * 85 / 100);
        let v = log.view();
        assert_eq!(
            classes(&v),
            vec![Class::Base, Class::Base, Class::Cancel, Class::Fill, Class::Cancel]
        );
        assert!(v.iter().any(|e| e.kind() == K_TRADE && e.matched()));
    }

    #[test]
    fn sweep_across_levels_is_attributed_as_a_group() {
        let mut log = MarketLog::new();
        snap(&mut log, T0, &[], &[(5100, 200), (5200, 100), (9900, 50)]);
        log.on_delta(T0 + 90, true, 9900, 45 * S); // unrelated cancel earlier
        // One taker buy of 195.54 Up: 168.07 @ 0.51 and 27.47 @ 0.52, same engine timestamp.
        log.on_delta(T0 + 100, true, 5200, 72_530_000);
        log.on_delta(T0 + 100, true, 5100, 31_930_000);
        log.on_trade(T0 + 196, false, false, 5100, 195_539_808);
        assert_eq!((log.stats.trades_matched, log.stats.fills), (1, 2));
        assert_eq!(
            classes(&log.view()),
            vec![Class::Base, Class::Base, Class::Base, Class::Cancel, Class::Fill, Class::Fill]
        );
    }

    #[test]
    fn subset_of_same_millisecond_removals_is_found() {
        let mut log = MarketLog::new();
        snap(&mut log, T0, &[(4100, 300), (4200, 50)], &[]);
        // Same ms: an unrelated 80 cancel plus the fill pieces 79.84 @ 0.41 and 5 @ 0.42.
        log.on_delta(T0 + 10, false, 4100, 220 * S);
        log.on_delta(T0 + 10, false, 4100, 140_160_000);
        log.on_delta(T0 + 10, false, 4200, 45 * S);
        // Taker buys Down at 0.59 -> Up bid 0.41.
        log.on_trade(T0 + 34, true, false, 5900, 84_830_509);
        assert_eq!((log.stats.trades_matched, log.stats.fills), (1, 2));
        assert_eq!(
            classes(&log.view()),
            vec![Class::Base, Class::Base, Class::Cancel, Class::Fill, Class::Fill]
        );
    }

    #[test]
    fn stale_or_wrong_side_removals_are_not_fills() {
        let mut log = MarketLog::new();
        snap(&mut log, T0, &[(4000, 100)], &[(6000, 100)]);
        log.on_delta(T0, false, 4000, 90 * S); // right size, but 2 s before the trade
        log.on_delta(T0 + 1_990, true, 6000, 90 * S); // right size, wrong side
        log.on_trade(T0 + 2_000, false, true, 4000, 10 * S); // taker sells Up into the bid
        assert_eq!((log.stats.trades_matched, log.stats.fills), (0, 0));
    }

    #[test]
    fn each_removal_is_matched_at_most_once() {
        let mut log = MarketLog::new();
        snap(&mut log, T0, &[(5000, 100)], &[]);
        log.on_delta(T0 + 10, false, 5000, 95 * S);
        log.on_trade(T0 + 20, false, true, 5000, 5 * S);
        log.on_trade(T0 + 21, false, true, 5000, 5 * S);
        assert_eq!((log.stats.trades, log.stats.trades_matched, log.stats.fills), (2, 1, 1));
    }

    #[test]
    fn events_after_resolution_are_ignored() {
        let mut log = MarketLog::new();
        snap(&mut log, T0, &[(5000, 100)], &[]);
        log.on_tick(T0 + 1, 10);
        log.on_tick(T0 + 2, 10); // duplicate
        log.on_resolved(T0 + 10, WIN_UP);
        let n = log.len();
        log.on_delta(T0 + 20, false, 5000, 0);
        log.on_trade(T0 + 20, false, false, 5000, S);
        log.on_resolved(T0 + 30, WIN_UP);
        log.mark_gap(T0 + 40, GAP_DISCONNECT);
        assert_eq!(log.len(), n);
        assert_eq!(log.resolved(), Some((T0 + 10, WIN_UP)));
        assert_eq!(log.tick_bp(), 10);
        assert_eq!(log.view().iter().filter(|e| e.kind() == K_TICK).count(), 1);
        assert_eq!(log.view().ticks, vec![(T0 + 1, 10)]);
        assert_eq!(log.view().open_gap, None, "a resolved market has no open gap");
    }

    /// Deterministic pseudo-random activity, used to exercise sealing and reload.
    fn busy_log(n: usize) -> MarketLog {
        let mut log = MarketLog::new();
        snap(&mut log, T0, &[(4900, 500), (4800, 500)], &[(5100, 500), (5200, 500)]);
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut sizes = [500u64, 500, 500, 500];
        let levels = [(false, 4800u16), (false, 4900), (true, 5100), (true, 5200)];
        let mut ts = T0;
        for i in 0..n {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ts += (x % 7) as i64;
            let l = (x >> 8) as usize % 4;
            let step = 1 + (x >> 16) % 20;
            if (x >> 32).is_multiple_of(2) || sizes[l] <= step {
                sizes[l] += step;
            } else {
                sizes[l] -= step;
                if i % 97 == 0 {
                    // Report the removal as a trade against that level a few ms later.
                    let (ask, p) = levels[l];
                    log.on_delta(ts, ask, p, sizes[l] * S);
                    log.on_trade(ts + 3, false, !ask, p, step * S);
                    continue;
                }
            }
            let (ask, p) = levels[l];
            log.on_delta(ts, ask, p, sizes[l] * S);
        }
        log
    }

    fn final_state(v: &LogView) -> ReplayState {
        let (mut st, it) = v.replay_from(0);
        for e in it {
            st.apply(e);
        }
        st
    }

    #[test]
    fn sealing_keeps_checkpoints_consistent_with_a_full_replay() {
        let log = busy_log(3 * CHUNK + 1234);
        let v = log.view();
        assert!(v.chunks.len() >= 2, "expected sealed chunks, got {}", v.chunks.len());
        assert_eq!(v.len(), log.len());
        let full = final_state(&v);
        // Replaying from every checkpoint must end in the same state as a full replay.
        for dt in [0, 1, v.last_dt / 3, v.last_dt / 2, v.last_dt, u32::MAX] {
            let (mut st, it) = v.replay_from(dt);
            for e in it {
                st.apply(e);
            }
            assert_eq!(st.sides, full.sides, "replay_from({dt})");
            assert_eq!((st.total, st.orders), (full.total, full.orders));
        }
        // And the checkpointed replay never starts after the requested time.
        let mid = v.last_dt / 2;
        let (_, mut it) = v.replay_from(mid);
        assert!(it.next().unwrap().dt < mid);
        // Raw ingest book and replayed book agree.
        assert_eq!(full.total, log.depth());
        assert!(log.stats.trades_matched > 0);
        assert_eq!(log.stats.trades, log.stats.trades_matched);
    }

    #[test]
    fn reload_from_disk_reproduces_the_log() {
        let mut log = busy_log(2 * CHUNK + 777);
        log.mark_gap(T0 + 1, GAP_DISCONNECT);
        let t = log.last_ts().unwrap();
        snap(&mut log, t + 5_000, &[(4900, 123)], &[(5100, 45)]);
        log.on_tick(t + 5_001, 10);
        let bytes = log.take_pending();
        assert_eq!(log.pending_len(), 0);

        let (mut again, good) = MarketLog::load(&bytes).unwrap();
        assert_eq!(good, bytes.len());
        assert_eq!(again.stats, log.stats);
        assert_eq!(again.len(), log.len());
        assert_eq!((again.first_ts(), again.last_ts()), (log.first_ts(), log.last_ts()));
        assert_eq!(again.depth(), log.depth());
        assert_eq!(again.tick_bp(), 10);
        let (a, b) = (log.view(), again.view());
        assert!(a.iter().eq(b.iter()), "events (incl. derived fill flags) differ after reload");
        assert_eq!(final_state(&a).sides, final_state(&b).sides);

        // A reloaded log is unsynced until the feed delivers a snapshot, and appends
        // continue the same file.
        assert!(!again.is_synced());
        let t = again.last_ts().unwrap();
        again.mark_gap(t, GAP_RESTART);
        snap(&mut again, t + 60_000, &[(4900, 123)], &[(5100, 50)]);
        let more = again.take_pending();
        assert!(!more.starts_with(event::MAGIC), "header must not be written twice");
        let mut all = bytes.clone();
        all.extend_from_slice(&more);
        let (third, good) = MarketLog::load(&all).unwrap();
        assert_eq!(good, all.len());
        assert_eq!(third.len(), again.len());
        assert_eq!(third.stats, again.stats);
        assert_eq!(third.stats.gaps, 2);
        assert_eq!(third.view().gaps, again.view().gaps);
        assert_eq!(third.view().ticks, again.view().ticks);
        assert_eq!(third.view().gaps.len(), 2);

        // A torn final record is dropped cleanly.
        let (torn, good) = MarketLog::load(&all[..all.len() - 1]).unwrap();
        assert!(good < all.len() - 1 || torn.len() == third.len() - 1);
        assert_eq!(torn.len(), third.len() - 1);
    }

    #[test]
    fn freeze_seals_everything() {
        let log = busy_log(CHUNK + 10);
        let n = log.len();
        let depth = log.depth();
        let v = log.freeze();
        assert!(v.tail.is_empty());
        assert_eq!(v.len(), n);
        assert_eq!(final_state(&v).total, depth);
    }
}
