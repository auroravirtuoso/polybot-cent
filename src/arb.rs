//! Arbitration between redundant feed connections ("A/B feeds").
//!
//! The exchange delivers a market's book updates in the same order on every
//! connection, but not at the same speed: at any moment one connection can be seconds
//! behind another, and a connection that falls too far behind is dropped by the
//! server together with everything it had not delivered yet. Busy markets are
//! therefore subscribed on several connections at once, and this module merges them:
//! every update is taken from whichever connection delivers it first, exactly once
//! and in order.
//!
//! Updates carry no sequence numbers, so positions are established by content:
//! * each accepted update's fingerprint is remembered in order (`Seq`);
//! * a connection that delivers something already accepted is *behind*: it becomes a
//!   follower at that position and its further updates are recognised as duplicates
//!   one by one;
//! * a connection that delivers something not yet accepted is either the leader (if
//!   it has delivered everything accepted so far) or *ahead* of the leader without us
//!   knowing by how much: its updates wait in a queue until the leader delivers the
//!   first of them, at which point everything queued after it is news;
//! * when no aligned connection is left, a waiting connection whose updates overlap
//!   what was already accepted simply continues the sequence (nothing was missed);
//!   one that is beyond it takes over from its latest book snapshot, recorded as a
//!   gap and a resync, since the updates in between were never seen.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::event::GAP_DISCONNECT;
use crate::mlog::MarketLog;

/// Accepted update fingerprints remembered for aligning connections.
const RING_CAP: usize = 16_384;
/// Updates a not-yet-aligned connection may queue.
const PENDING_CAP: usize = 32_768;
/// With nobody aligned, how long to wait for a connection's first update after its
/// snapshot before trusting the snapshot as the new starting point. The update tells
/// whether the connection is replaying things already recorded (no gap at all) or
/// is beyond them (a real gap).
const TAKEOVER_WAIT_MS: i64 = 2_000;
const TRADE_CAP: usize = 4_096;

/// One message for a market, already parsed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Item {
    Delta { fp: u64, ts: i64, ask: bool, price: u16, size: u64 },
    Trade { fp: u64, ts: i64, down: bool, sell: bool, price: u16, size: u64 },
    Tick { ts: i64, tick_bp: u16 },
    Resolved { ts: i64, winner: u8 },
}

/// FNV-1a over the fields that identify a message.
pub fn fingerprint(parts: &[&[u8]]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for p in parts {
        for b in *p {
            h ^= *b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// The accepted update sequence: fingerprints by position.
#[derive(Default)]
struct Seq {
    base: u64,
    ring: VecDeque<u64>,
    /// Fingerprint -> latest position holding it.
    index: HashMap<u64, u64>,
}

impl Seq {
    fn end(&self) -> u64 {
        self.base + self.ring.len() as u64
    }
    fn get(&self, pos: u64) -> Option<u64> {
        pos.checked_sub(self.base).and_then(|i| self.ring.get(i as usize).copied())
    }
    fn find(&self, fp: u64) -> Option<u64> {
        self.index.get(&fp).copied().filter(|p| *p >= self.base)
    }
    fn push(&mut self, fp: u64) {
        self.index.insert(fp, self.end());
        self.ring.push_back(fp);
        if self.ring.len() > RING_CAP
            && let Some(old) = self.ring.pop_front()
        {
            if self.index.get(&old) == Some(&self.base) {
                self.index.remove(&old);
            }
            self.base += 1;
        }
    }
}

/// Recently accepted trades, for "first copy wins".
#[derive(Default)]
struct Seen {
    ring: VecDeque<u64>,
    set: HashSet<u64>,
}

impl Seen {
    /// True when `fp` was not seen before.
    fn insert(&mut self, fp: u64) -> bool {
        if !self.set.insert(fp) {
            return false;
        }
        self.ring.push_back(fp);
        if self.ring.len() > TRADE_CAP
            && let Some(old) = self.ring.pop_front()
        {
            self.set.remove(&old);
        }
        true
    }
}

struct Snapshot {
    /// Number of queued items when the snapshot arrived: it describes the book after
    /// the first `at` of them.
    at: usize,
    /// Local arrival time.
    rx_ms: i64,
    ts: i64,
    bids: Vec<(u16, u64)>,
    asks: Vec<(u16, u64)>,
}

struct Src {
    slot: u8,
    aligned: bool,
    /// Next position in `Seq` this connection will deliver (meaningful when aligned
    /// and a `Seq` exists).
    pos: u64,
    pending: VecDeque<Item>,
    snap: Option<Snapshot>,
    /// Arrival time of this connection's latest update and how far behind the
    /// exchange clock it was.
    last_rx_ms: i64,
    lag_ms: i64,
}

impl Src {
    /// Exchange time up to which this connection had delivered when it stopped at
    /// `at_ms`: a connection running behind has not seen its last `lag` milliseconds.
    fn observed_until(&self, at_ms: i64) -> i64 {
        if at_ms - self.last_rx_ms < 10_000 { at_ms - self.lag_ms } else { at_ms }
    }
}

/// Diagnostics, accumulated per market.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArbStats {
    /// Updates dropped because another connection had delivered them first.
    pub duplicates: u64,
    /// Connections aligned behind the leader / ahead of it.
    pub joined_behind: u64,
    pub joined_ahead: u64,
    /// Times a connection took over from its snapshot because nobody else was aligned.
    pub takeovers: u64,
    /// Times an aligned connection delivered something inconsistent and had to start over.
    pub diverged: u64,
    /// Queued updates discarded because a connection stayed unaligned for too long.
    pub overflowed: u64,
}

/// Per-market arbitration state. Lock order: `Arb` before the market's log.
#[derive(Default)]
pub struct Arb {
    sources: Vec<Src>,
    /// Present while more than one connection carries the market.
    seq: Option<Seq>,
    trades: Seen,
    pub stats: ArbStats,
}

impl Arb {
    pub fn has_source(&self, slot: u8) -> bool {
        self.sources.iter().any(|s| s.slot == slot)
    }

    pub fn slots(&self) -> Vec<u8> {
        self.sources.iter().map(|s| s.slot).collect()
    }

    pub fn is_aligned(&self, slot: u8) -> bool {
        self.sources.iter().any(|s| s.slot == slot && s.aligned)
    }

    pub fn aligned_count(&self) -> usize {
        self.sources.iter().filter(|s| s.aligned).count()
    }

    /// `(connection, in step)` for every connection carrying this market.
    pub fn sources(&self) -> Vec<(u8, bool)> {
        self.sources.iter().map(|s| (s.slot, s.aligned)).collect()
    }

    fn index_of(&self, slot: u8) -> Option<usize> {
        self.sources.iter().position(|s| s.slot == slot)
    }

    /// Expect this market's data on connection `slot` (a subscription was requested).
    pub fn add_source(&mut self, slot: u8) {
        if self.has_source(slot) {
            return;
        }
        self.sources.push(Src { slot, aligned: false, pos: 0, pending: VecDeque::new(), snap: None, last_rx_ms: 0, lag_ms: 0 });
        if self.sources.len() > 1 && self.seq.is_none() {
            // From now on remember what is accepted, so the newcomer can find its place.
            // Aligned connections are at the head by definition of the single-source mode.
            self.seq = Some(Seq::default());
            for s in &mut self.sources {
                s.pos = 0;
            }
        }
    }

    /// The market is no longer subscribed on `slot`.
    pub fn remove_source(&mut self, slot: u8, at_ms: i64, log: &mut MarketLog) {
        let Some(i) = self.index_of(slot) else { return };
        let was_aligned = self.sources[i].aligned;
        let until = self.sources[i].observed_until(at_ms);
        self.sources.remove(i);
        self.after_loss(was_aligned, until, log);
    }

    /// Connection `slot` broke at `at_ms`; it stays a source and will resubscribe.
    pub fn source_lost(&mut self, slot: u8, at_ms: i64, log: &mut MarketLog) {
        let Some(i) = self.index_of(slot) else { return };
        let was_aligned = self.sources[i].aligned;
        let until = self.sources[i].observed_until(at_ms);
        let s = &mut self.sources[i];
        s.aligned = false;
        s.pending.clear();
        s.snap = None;
        self.after_loss(was_aligned, until, log);
    }

    fn after_loss(&mut self, was_aligned: bool, observed_until: i64, log: &mut MarketLog) {
        if was_aligned && self.aligned_count() == 0 {
            // Nobody is delivering in order any more: whatever comes next starts from
            // a snapshot, and the stretch in between is unobserved. It begins where
            // the lost connection's deliveries ended, but not before the last update
            // that was actually recorded.
            let from = observed_until.max(log.last_ts().unwrap_or(i64::MIN));
            log.mark_gap(from, GAP_DISCONNECT);
            self.recover(from, log);
        }
        self.maybe_drop_seq();
    }

    /// A single aligned connection at the head needs no bookkeeping.
    fn maybe_drop_seq(&mut self) {
        if self.sources.len() == 1
            && self.sources[0].aligned
            && self.seq.as_ref().is_some_and(|q| self.sources[0].pos == q.end())
        {
            self.seq = None;
        }
    }

    /// A full Up-book snapshot arrived on `slot` at local time `rx_ms`.
    pub fn on_snapshot(&mut self, slot: u8, rx_ms: i64, ts: i64, bids: Vec<(u16, u64)>, asks: Vec<(u16, u64)>, log: &mut MarketLog) {
        let Some(i) = self.index_of(slot) else { return };
        let s = &self.sources[i];
        if s.aligned {
            // Only a connection that has delivered everything accepted so far shows
            // the same book as the log; a follower's snapshot is a view of the past.
            if self.seq.as_ref().is_none_or(|q| s.pos == q.end()) {
                log.on_snapshot(ts, &bids, &asks);
            }
            return;
        }
        let at = s.pending.len();
        self.sources[i].snap = Some(Snapshot { at, rx_ms, ts, bids, asks });
        self.recover(rx_ms, log);
    }

    /// Time-based housekeeping: lets a waiting connection take over once it is clear
    /// that no update will tell where it stands.
    pub fn poll(&mut self, now_ms: i64, log: &mut MarketLog) {
        self.recover(now_ms, log);
    }

    /// A book update, trade, tick-size change or resolution arrived on `slot` at
    /// local time `rx_ms`.
    pub fn on_item(&mut self, slot: u8, rx_ms: i64, item: Item, log: &mut MarketLog) {
        let Some(i) = self.index_of(slot) else { return };
        if let Item::Delta { ts, .. } = item {
            let s = &mut self.sources[i];
            s.last_rx_ms = rx_ms;
            s.lag_ms = (rx_ms - ts).max(0);
        }
        self.deliver(i, rx_ms, item, log);
        if self.sources.len() == 1 {
            self.maybe_drop_seq();
        }
    }

    /// Process one item from source `i`, whatever its state.
    fn deliver(&mut self, i: usize, now_ms: i64, item: Item, log: &mut MarketLog) {
        let Item::Delta { fp, .. } = item else {
            if self.sources[i].aligned {
                self.apply_other(item, log);
            } else {
                self.pend(i, item);
            }
            return;
        };
        if self.sources[i].aligned {
            let Some(seq) = &self.seq else {
                Self::apply_delta(item, log); // the only connection
                return;
            };
            let (pos, end) = (self.sources[i].pos, seq.end());
            if pos >= end {
                self.sources[i].pos = end + 1;
                self.accept(item, log);
            } else if seq.get(pos) == Some(fp) {
                self.sources[i].pos = pos + 1;
                self.stats.duplicates += 1;
                self.maybe_drop_seq();
            } else if let Some(q) = seq.find(fp) {
                self.sources[i].pos = q + 1;
                self.stats.duplicates += 1;
            } else {
                // A follower delivered something the leader never did: the streams
                // disagree. Start this connection over.
                self.stats.diverged += 1;
                let s = &mut self.sources[i];
                s.aligned = false;
                s.pending.clear();
                s.snap = None;
                if self.aligned_count() == 0 {
                    let at = log.last_ts().unwrap_or(0);
                    log.mark_gap(at, GAP_DISCONNECT);
                }
                self.pend(i, item);
            }
        } else if let Some(q) = self.seq.as_ref().and_then(|s| s.find(fp)) {
            // Already recorded: this connection continues the accepted sequence. If
            // nobody else was aligned, that proves nothing was missed after all.
            if self.aligned_count() == 0 {
                log.resume();
            }
            self.join_behind(i, q + 1, log);
        } else {
            self.pend(i, item);
            self.recover(now_ms, log);
        }
    }

    fn apply_delta(item: Item, log: &mut MarketLog) {
        if let Item::Delta { ts, ask, price, size, .. } = item {
            log.on_delta(ts, ask, price, size);
        }
    }

    /// Trades are deduplicated by identity; ticks and resolutions are idempotent.
    fn apply_other(&mut self, item: Item, log: &mut MarketLog) {
        match item {
            Item::Trade { fp, ts, down, sell, price, size } => {
                if self.trades.insert(fp) {
                    log.on_trade(ts, down, sell, price, size);
                } else {
                    self.stats.duplicates += 1;
                }
            }
            Item::Tick { ts, tick_bp } => log.on_tick(ts, tick_bp),
            Item::Resolved { ts, winner } => log.on_resolved(ts, winner),
            Item::Delta { .. } => {}
        }
    }

    /// Record a new update, then see whether a waiting connection was already holding it.
    fn accept(&mut self, item: Item, log: &mut MarketLog) {
        let Item::Delta { fp, .. } = item else { return };
        if let Some(seq) = &mut self.seq {
            seq.push(fp);
        }
        Self::apply_delta(item, log);
        for j in 0..self.sources.len() {
            if self.sources[j].aligned {
                continue; // includes connections aligned by a nested join just now
            }
            let hit = self.sources[j].pending.iter().position(|it| matches!(it, Item::Delta { fp: f, .. } if *f == fp));
            if let Some(k) = hit {
                self.join_ahead(j, k, log);
            }
        }
    }

    /// Connection `j` had queued the update that was just accepted, at queue index
    /// `k`: it has delivered everything accepted so far. What it queued after `k`
    /// goes through the normal path: news if nobody delivered it meanwhile,
    /// duplicates otherwise.
    fn join_ahead(&mut self, j: usize, k: usize, log: &mut MarketLog) {
        let items: Vec<Item> = self.sources[j].pending.drain(..).collect();
        let s = &mut self.sources[j];
        s.aligned = true;
        s.snap = None;
        s.pos = self.seq.as_ref().map_or(0, |q| q.end());
        self.stats.joined_ahead += 1;
        for (idx, it) in items.into_iter().enumerate() {
            match it {
                Item::Delta { .. } if idx <= k => {} // accepted from the leader already
                it => self.deliver(j, i64::MIN, it, log),
            }
        }
    }

    /// Connection `i` delivered something accepted earlier: it continues at `pos`.
    fn join_behind(&mut self, i: usize, pos: u64, log: &mut MarketLog) {
        let items: Vec<Item> = self.sources[i].pending.drain(..).collect();
        let s = &mut self.sources[i];
        s.aligned = true;
        s.snap = None;
        s.pos = pos;
        self.stats.joined_behind += 1;
        self.stats.duplicates += 1;
        // Whatever it queued is older than its current position. Queued updates are
        // in the sequence already; queued trades may not have been seen yet.
        for it in items {
            if !matches!(it, Item::Delta { .. }) {
                self.apply_other(it, log);
            }
        }
    }

    fn pend(&mut self, i: usize, item: Item) {
        let s = &mut self.sources[i];
        s.pending.push_back(item);
        if s.pending.len() > PENDING_CAP {
            // Unaligned for implausibly long: forget the oldest half and wait for a
            // fresh snapshot rather than grow without bound.
            let drop = PENDING_CAP / 2;
            s.pending.drain(..drop);
            s.snap = None;
            self.stats.overflowed += drop as u64;
        }
    }

    /// With no aligned connection, let a waiting one take over from its snapshot -
    /// once it is known (or can no longer be found out) where that snapshot stands
    /// relative to what was already accepted.
    fn recover(&mut self, now_ms: i64, log: &mut MarketLog) {
        if self.sources.iter().any(|s| s.aligned) {
            return;
        }
        let fresh = log.first_ts().is_none() || self.seq.is_none();
        let best = self
            .sources
            .iter()
            .enumerate()
            .filter_map(|(j, s)| {
                let sn = s.snap.as_ref()?;
                // An update queued after the snapshot was not found among the accepted
                // ones (it would have joined otherwise): the snapshot is beyond them.
                let beyond = s.pending.iter().skip(sn.at).any(|it| matches!(it, Item::Delta { .. }));
                (fresh || beyond || now_ms - sn.rx_ms >= TAKEOVER_WAIT_MS).then_some((sn.ts, j))
            })
            .max();
        let Some((_, j)) = best else { return };
        let Some(snap) = self.sources[j].snap.take() else { return };
        let items: Vec<Item> = self.sources[j].pending.drain(..).collect();
        // Baseline for a new log, resync (with a gap record) for an interrupted one.
        log.on_snapshot(snap.ts, &snap.bids, &snap.asks);
        let s = &mut self.sources[j];
        s.aligned = true;
        s.pos = self.seq.as_ref().map_or(0, |q| q.end());
        self.stats.takeovers += 1;
        for (idx, it) in items.into_iter().enumerate() {
            match it {
                Item::Delta { .. } if idx < snap.at => {} // already part of the snapshot
                it => self.deliver(j, now_ms, it, log),
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::needless_range_loop, clippy::type_complexity)]
mod tests {
    use super::*;
    use crate::book::{ASK, BID};
    use crate::event::{GAP_START, K_GAP, K_LEVEL, K_TRADE, SRC_DELTA, WIN_UP};
    use std::collections::BTreeMap;

    const T0: i64 = 1_794_927_600_000;
    const S: u64 = 1_000_000;

    /// The true stream of one market: message `k` happens at `T0 + k` ms.
    struct Stream {
        msgs: Vec<Item>,
    }

    impl Stream {
        /// `n` messages; every 40th is a trade, the rest are book updates on a handful
        /// of levels. Sizes are unique per message, so each update is identifiable.
        fn new(n: usize) -> Stream {
            let levels = [(false, 4700u16), (false, 4800), (false, 4900), (true, 5100), (true, 5200), (true, 5300)];
            let mut x: u64 = 0x2545_F491_4F6C_DD1D;
            let mut msgs = Vec::with_capacity(n);
            for k in 0..n {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let ts = T0 + k as i64;
                if k % 40 == 39 {
                    msgs.push(Item::Trade { fp: 0x7000_0000 + k as u64, ts, down: x.is_multiple_of(2), sell: x.is_multiple_of(3), price: 5000, size: (k as u64 + 1) * 1000 });
                } else {
                    let (ask, price) = levels[(x >> 8) as usize % levels.len()];
                    let size = (k as u64 + 1) * S; // unique, so the update can be recognised
                    msgs.push(Item::Delta { fp: fingerprint(&[&ts.to_le_bytes(), &price.to_le_bytes(), &size.to_le_bytes()]), ts, ask, price, size });
                }
            }
            Stream { msgs }
        }

        /// Book after the first `p` messages.
        fn book_at(&self, p: usize) -> (Vec<(u16, u64)>, Vec<(u16, u64)>) {
            let mut sides = [BTreeMap::new(), BTreeMap::new()];
            for m in &self.msgs[..p] {
                if let Item::Delta { ask, price, size, .. } = m {
                    sides[*ask as usize].insert(*price, *size);
                }
            }
            (sides[BID].iter().map(|(p, s)| (*p, *s)).collect(), sides[ASK].iter().map(|(p, s)| (*p, *s)).collect())
        }

        fn depth_at(&self, p: usize) -> [u64; 2] {
            let (b, a) = self.book_at(p);
            [b.iter().map(|x| x.1).sum(), a.iter().map(|x| x.1).sum()]
        }
    }

    enum Ev {
        Add(u8),
        Remove(u8),
        Lost(u8),
        Snap(u8, usize),
        Msg(u8, usize),
    }

    /// A scripted run: connections subscribe at stream positions, deliver with
    /// delays, break and come back. Events are applied in order of arrival time.
    struct Sim<'a> {
        stream: &'a Stream,
        events: Vec<(i64, usize, Ev)>,
    }

    impl<'a> Sim<'a> {
        fn new(stream: &'a Stream) -> Sim<'a> {
            Sim { stream, events: Vec::new() }
        }
        fn push(&mut self, at: i64, ev: Ev) {
            let n = self.events.len();
            self.events.push((at, n, ev));
        }
        /// Connection `slot` subscribes at arrival time `at` when the stream is at
        /// position `from`, then delivers messages `from..to`; message `k` arrives at
        /// `T0 + k + delay(k)` (never before the previous one).
        fn session(&mut self, slot: u8, at: i64, from: usize, to: usize, delay: impl Fn(usize) -> i64) {
            self.push(at, Ev::Snap(slot, from));
            let mut last = at;
            for k in from..to {
                last = last.max(T0 + k as i64 + delay(k));
                self.push(last, Ev::Msg(slot, k));
            }
        }
        fn run(mut self) -> (Arb, MarketLog) {
            self.events.sort_by_key(|e| (e.0, e.1));
            let mut arb = Arb::default();
            let mut log = MarketLog::new();
            for (at, _, ev) in self.events {
                match ev {
                    Ev::Add(s) => arb.add_source(s),
                    Ev::Remove(s) => arb.remove_source(s, at, &mut log),
                    Ev::Lost(s) => arb.source_lost(s, at, &mut log),
                    Ev::Snap(s, p) => {
                        let (b, a) = self.stream.book_at(p);
                        arb.on_snapshot(s, at, T0 + p as i64, b, a, &mut log);
                    }
                    Ev::Msg(s, k) => arb.on_item(s, at, self.stream.msgs[k], &mut log),
                }
                arb.poll(at, &mut log);
            }
            (arb, log)
        }
    }

    /// Stream positions of the updates and trades the log accepted, in log order.
    fn accepted(stream: &Stream, log: &MarketLog) -> (Vec<usize>, Vec<usize>) {
        let v = log.view();
        let mut deltas = Vec::new();
        let mut trades = Vec::new();
        for e in v.iter() {
            if e.kind() == K_LEVEL && e.src() == SRC_DELTA {
                deltas.push((e.size / S) as usize - 1);
            } else if e.kind() == K_TRADE {
                trades.push((e.size / 1000) as usize - 1);
            }
        }
        let _ = stream;
        (deltas, trades)
    }

    fn all_deltas(stream: &Stream, from: usize, to: usize) -> Vec<usize> {
        (from..to).filter(|k| matches!(stream.msgs[*k], Item::Delta { .. })).collect()
    }

    fn all_trades(stream: &Stream, from: usize, to: usize) -> Vec<usize> {
        (from..to).filter(|k| matches!(stream.msgs[*k], Item::Trade { .. })).collect()
    }

    fn gaps(log: &MarketLog) -> usize {
        log.view().iter().filter(|e| e.kind() == K_GAP && e.sub() != GAP_START).count()
    }

    #[test]
    fn one_connection_passes_everything_through() {
        let st = Stream::new(2_000);
        let mut sim = Sim::new(&st);
        sim.push(T0 - 10, Ev::Add(0));
        sim.session(0, T0 - 5, 0, 2_000, |_| 50);
        let (arb, log) = sim.run();
        let (d, t) = accepted(&st, &log);
        assert_eq!(d, all_deltas(&st, 0, 2_000));
        assert_eq!(t, all_trades(&st, 0, 2_000));
        assert_eq!(log.depth(), st.depth_at(2_000));
        assert!(arb.seq.is_none(), "no bookkeeping for a single connection");
        assert_eq!(arb.stats, ArbStats { takeovers: 1, ..Default::default() });
        assert_eq!(gaps(&log), 0);
    }

    #[test]
    fn a_faster_second_connection_takes_the_lead_without_gap_or_duplicate() {
        let st = Stream::new(6_000);
        let mut sim = Sim::new(&st);
        sim.push(T0 - 10, Ev::Add(0));
        sim.session(0, T0 - 5, 0, 6_000, |_| 900); // slow: 900 ms behind
        sim.push(T0 + 1_990, Ev::Add(1));
        sim.session(1, T0 + 2_040, 2_000, 6_000, |_| 40); // joins at position 2000, fast
        let (arb, log) = sim.run();
        let (d, t) = accepted(&st, &log);
        assert_eq!(d, all_deltas(&st, 0, 6_000), "every update exactly once, in order");
        assert_eq!(t, all_trades(&st, 0, 6_000));
        assert_eq!(log.depth(), st.depth_at(6_000));
        assert_eq!(gaps(&log), 0);
        assert_eq!((arb.stats.joined_ahead, arb.stats.joined_behind, arb.stats.takeovers), (1, 0, 1));
        assert!(arb.stats.duplicates > 3_000);
        // The fast connection made the log current long before the slow one caught up:
        // the last update was stamped by the stream at T0 + 5999.
        assert_eq!(log.last_ts(), Some(T0 + 5_999));
    }

    #[test]
    fn a_slower_second_connection_follows_quietly() {
        let st = Stream::new(4_000);
        let mut sim = Sim::new(&st);
        sim.push(T0 - 10, Ev::Add(0));
        sim.session(0, T0 - 5, 0, 4_000, |_| 30);
        sim.push(T0 + 990, Ev::Add(1));
        sim.session(1, T0 + 1_700, 1_000, 4_000, |_| 700);
        let (arb, log) = sim.run();
        let (d, t) = accepted(&st, &log);
        assert_eq!(d, all_deltas(&st, 0, 4_000));
        assert_eq!(t, all_trades(&st, 0, 4_000));
        assert_eq!((arb.stats.joined_behind, arb.stats.joined_ahead), (1, 0));
        assert_eq!(gaps(&log), 0);
        assert!(arb.is_aligned(0) && arb.is_aligned(1));
    }

    #[test]
    fn the_lead_changes_hands_as_delays_vary() {
        let st = Stream::new(20_000);
        let mut sim = Sim::new(&st);
        sim.push(T0 - 10, Ev::Add(0));
        sim.push(T0 - 10, Ev::Add(1));
        sim.push(T0 - 10, Ev::Add(2));
        // Each connection is slow during a different third of every 3-second cycle.
        sim.session(0, T0 - 5, 0, 20_000, |k| if (k / 1000) % 3 == 0 { 1_500 } else { 20 });
        sim.session(1, T0 - 4, 0, 20_000, |k| if (k / 1000) % 3 == 1 { 2_500 } else { 35 });
        sim.session(2, T0 - 3, 0, 20_000, |k| if (k / 1000) % 3 == 2 { 800 } else { 50 });
        let (arb, log) = sim.run();
        let (d, t) = accepted(&st, &log);
        assert_eq!(d, all_deltas(&st, 0, 20_000));
        assert_eq!(t, all_trades(&st, 0, 20_000));
        assert_eq!(log.depth(), st.depth_at(20_000));
        assert_eq!(gaps(&log), 0);
        assert_eq!(arb.stats.diverged, 0);
        assert_eq!(arb.aligned_count(), 3);
    }

    #[test]
    fn losing_one_of_two_connections_loses_nothing() {
        let st = Stream::new(9_000);
        let mut sim = Sim::new(&st);
        sim.push(T0 - 10, Ev::Add(0));
        sim.push(T0 - 10, Ev::Add(1));
        // Connection 0 leads, then dies having delivered up to position 3000 ...
        sim.session(0, T0 - 5, 0, 3_000, |_| 20);
        sim.push(T0 + 3_025, Ev::Lost(0));
        // ... while connection 1 was following 400 ms behind and simply carries on.
        sim.session(1, T0 - 4, 0, 9_000, |_| 400);
        // Connection 0 comes back later (new snapshot at position 5000) and leads again.
        sim.session(0, T0 + 5_030, 5_000, 9_000, |_| 20);
        let (arb, log) = sim.run();
        let (d, t) = accepted(&st, &log);
        assert_eq!(d, all_deltas(&st, 0, 9_000));
        assert_eq!(t, all_trades(&st, 0, 9_000));
        assert_eq!(gaps(&log), 0, "the surviving connection covered the outage");
        assert_eq!(arb.stats.takeovers, 1, "only the initial snapshot");
        assert_eq!(arb.stats.joined_ahead + arb.stats.joined_behind, 2);
        assert_eq!(log.depth(), st.depth_at(9_000));
    }

    #[test]
    fn losing_every_connection_is_a_gap_and_a_resync() {
        let st = Stream::new(8_000);
        let mut sim = Sim::new(&st);
        sim.push(T0 - 10, Ev::Add(0));
        sim.push(T0 - 10, Ev::Add(1));
        sim.session(0, T0 - 5, 0, 3_000, |_| 20);
        sim.session(1, T0 - 4, 0, 2_900, |_| 60);
        sim.push(T0 + 3_050, Ev::Lost(1));
        sim.push(T0 + 3_060, Ev::Lost(0));
        // Both return around position 5000: 2000 messages were seen by nobody.
        sim.session(1, T0 + 5_010, 5_000, 8_000, |_| 15);
        sim.session(0, T0 + 5_200, 5_100, 8_000, |_| 150);
        let (arb, log) = sim.run();
        let (d, t) = accepted(&st, &log);
        let mut want = all_deltas(&st, 0, 3_000);
        want.extend(all_deltas(&st, 5_000, 8_000));
        assert_eq!(d, want, "everything observed, nothing twice, the hole left out");
        let mut want_t = all_trades(&st, 0, 3_000);
        want_t.extend(all_trades(&st, 5_000, 8_000));
        assert_eq!(t, want_t);
        assert_eq!(log.depth(), st.depth_at(8_000), "the resync restored the true book");
        let v = log.view();
        assert_eq!(v.gaps.len(), 1);
        // The last connection broke at T0+3060 running 20 ms behind the exchange.
        assert_eq!((v.gaps[0].0, v.gaps[0].1), (T0 + 3_040, T0 + 5_000), "from the last moment observed to the new snapshot");
        assert_eq!(arb.stats.takeovers, 2);
    }

    #[test]
    fn the_leader_dying_while_another_waits_ahead_resumes_from_its_snapshot() {
        let st = Stream::new(6_000);
        let mut sim = Sim::new(&st);
        sim.push(T0 - 10, Ev::Add(0));
        // The leader lags 2 s and dies after delivering position 1999 (at T0+4000).
        sim.session(0, T0 - 5, 0, 2_000, |_| 2_000);
        // A fast newcomer subscribes at position 3000: it is ahead and has to wait.
        sim.push(T0 + 2_990, Ev::Add(1));
        sim.session(1, T0 + 3_010, 3_000, 6_000, |_| 10);
        sim.push(T0 + 4_010, Ev::Lost(0));
        let (arb, log) = sim.run();
        let (d, _) = accepted(&st, &log);
        let mut want = all_deltas(&st, 0, 2_000);
        want.extend(all_deltas(&st, 3_000, 6_000));
        assert_eq!(d, want, "positions 2000..3000 were never delivered by anyone");
        assert_eq!(log.depth(), st.depth_at(6_000));
        let v = log.view();
        // The leader broke at T0+4010 but was 2 s behind: it had only shown the
        // market up to about T0+2010. The gap is dated in exchange time.
        assert_eq!(v.gaps, vec![(T0 + 2_010, T0 + 3_000, GAP_DISCONNECT)]);
        assert_eq!(arb.stats.takeovers, 2);
        assert_eq!(arb.stats.joined_ahead, 0);
    }

    #[test]
    fn a_returning_connection_that_overlaps_what_was_recorded_leaves_no_gap() {
        let st = Stream::new(7_000);
        let mut sim = Sim::new(&st);
        sim.push(T0 - 10, Ev::Add(0));
        sim.push(T0 - 10, Ev::Add(1));
        // Both connections break after position 3000 ...
        sim.session(0, T0 - 5, 0, 3_000, |_| 20);
        sim.session(1, T0 - 4, 0, 2_500, |_| 30);
        sim.push(T0 + 3_100, Ev::Lost(1));
        sim.push(T0 + 3_110, Ev::Lost(0));
        // ... and one returns on a slow server: its snapshot shows the book as of
        // position 2800, i.e. older than what is already recorded. Its updates overlap
        // the record, so it must simply continue it: no rewind, no gap, no duplicates.
        sim.session(1, T0 + 3_600, 2_800, 7_000, |_| 800);
        let (arb, log) = sim.run();
        let (d, t) = accepted(&st, &log);
        assert_eq!(d, all_deltas(&st, 0, 7_000));
        assert_eq!(t, all_trades(&st, 0, 7_000));
        assert_eq!(gaps(&log), 0);
        assert!(log.view().open_gap.is_none());
        assert_eq!(arb.stats.takeovers, 1, "only the very first snapshot was used");
        assert_eq!(log.depth(), st.depth_at(7_000));
        assert_eq!(log.stats.resync_levels, 0);
    }

    #[test]
    fn a_quiet_market_takes_over_from_its_snapshot_after_a_short_wait() {
        let st = Stream::new(600);
        let mut arb = Arb::default();
        let mut log = MarketLog::new();
        arb.add_source(0);
        arb.add_source(1);
        let (b, a) = st.book_at(0);
        arb.on_snapshot(0, T0, T0, b.clone(), a.clone(), &mut log);
        arb.on_snapshot(1, T0, T0, b, a, &mut log);
        for k in 0..300 {
            arb.on_item(0, T0 + k as i64, st.msgs[k], &mut log);
            arb.on_item(1, T0 + k as i64, st.msgs[k], &mut log);
        }
        arb.source_lost(0, T0 + 400, &mut log);
        arb.source_lost(1, T0 + 400, &mut log);
        assert!(!log.is_synced());
        // Connection 1 is back with a snapshot, but the market is silent: no update
        // arrives that would show where the snapshot stands.
        let (b, a) = st.book_at(450);
        arb.on_snapshot(1, T0 + 5_000, T0 + 5_000, b, a, &mut log);
        arb.poll(T0 + 5_500, &mut log);
        assert!(!log.is_synced(), "still waiting for a hint");
        arb.poll(T0 + 5_000 + TAKEOVER_WAIT_MS, &mut log);
        assert!(log.is_synced(), "no hint came: the snapshot is the new starting point");
        assert_eq!(log.depth(), st.depth_at(450));
        assert_eq!(log.view().gaps, vec![(T0 + 400, T0 + 5_000, GAP_DISCONNECT)]);
        for k in 450..600 {
            arb.on_item(1, T0 + 6_000 + k as i64, st.msgs[k], &mut log);
        }
        assert_eq!(log.depth(), st.depth_at(600));
        assert_eq!(arb.stats.takeovers, 2);
    }

    #[test]
    fn moving_a_market_to_other_connections_is_seamless() {
        let st = Stream::new(8_000);
        let mut sim = Sim::new(&st);
        // Quiet phase on a shared connection.
        sim.push(T0 - 10, Ev::Add(0));
        sim.session(0, T0 - 5, 0, 4_000, |_| 300);
        // The market turns busy: two dedicated connections are added ...
        sim.push(T0 + 2_000, Ev::Add(4));
        sim.push(T0 + 2_000, Ev::Add(5));
        sim.session(4, T0 + 2_030, 2_010, 8_000, |_| 25);
        sim.session(5, T0 + 2_500, 2_100, 8_000, |_| 500);
        // ... and the shared one is dropped once they are aligned.
        sim.push(T0 + 3_000, Ev::Remove(0));
        let (arb, log) = sim.run();
        let (d, t) = accepted(&st, &log);
        assert_eq!(d, all_deltas(&st, 0, 8_000));
        assert_eq!(t, all_trades(&st, 0, 8_000));
        assert_eq!(gaps(&log), 0);
        assert_eq!(arb.slots(), vec![4, 5]);
        assert!(arb.is_aligned(4) && arb.is_aligned(5));
        assert_eq!(log.depth(), st.depth_at(8_000));
    }

    #[test]
    fn messages_from_unsubscribed_connections_are_ignored() {
        let st = Stream::new(300);
        let mut arb = Arb::default();
        let mut log = MarketLog::new();
        arb.add_source(0);
        let (b, a) = st.book_at(0);
        arb.on_snapshot(0, T0, T0, b.clone(), a.clone(), &mut log);
        for k in 0..100 {
            arb.on_item(0, T0 + k as i64, st.msgs[k], &mut log);
            arb.on_item(9, T0 + k as i64, st.msgs[k], &mut log); // not a source of this market
        }
        arb.on_snapshot(9, T0, T0, b, a, &mut log);
        let (d, _) = accepted(&st, &log);
        assert_eq!(d, all_deltas(&st, 0, 100));
        arb.remove_source(0, T0 + 200, &mut log);
        assert!(arb.slots().is_empty());
        for k in 100..200 {
            arb.on_item(0, T0 + k as i64, st.msgs[k], &mut log);
        }
        assert_eq!(accepted(&st, &log).0.len(), d.len(), "nothing accepted after the last source left");
        assert!(!log.is_synced());
        // A new subscription picks the recording up again with a gap.
        arb.add_source(1);
        let (b, a) = st.book_at(250);
        arb.on_snapshot(1, T0 + 250, T0 + 250, b, a, &mut log);
        for k in 250..300 {
            arb.on_item(1, T0 + k as i64, st.msgs[k], &mut log);
        }
        assert_eq!(log.view().gaps, vec![(T0 + 200, T0 + 250, GAP_DISCONNECT)]);
        assert_eq!(log.depth(), st.depth_at(300));
    }

    #[test]
    fn ticks_and_resolution_are_applied_once() {
        let st = Stream::new(1_000);
        let mut arb = Arb::default();
        let mut log = MarketLog::new();
        arb.add_source(0);
        arb.add_source(1);
        let (b, a) = st.book_at(0);
        arb.on_snapshot(0, T0, T0, b.clone(), a.clone(), &mut log);
        arb.on_snapshot(1, T0, T0, b, a, &mut log);
        for k in 0..500 {
            arb.on_item(0, T0 + k as i64, st.msgs[k], &mut log);
        }
        arb.on_item(0, T0 + 500, Item::Tick { ts: T0 + 500, tick_bp: 10 }, &mut log);
        arb.on_item(0, T0 + 600, Item::Resolved { ts: T0 + 600, winner: WIN_UP }, &mut log);
        let n = log.len();
        // The follower repeats all of it later.
        for k in 0..500 {
            arb.on_item(1, T0 + k as i64, st.msgs[k], &mut log);
        }
        arb.on_item(1, T0 + 900, Item::Tick { ts: T0 + 500, tick_bp: 10 }, &mut log);
        arb.on_item(1, T0 + 900, Item::Resolved { ts: T0 + 600, winner: WIN_UP }, &mut log);
        assert_eq!(log.len(), n);
        assert_eq!(log.resolved(), Some((T0 + 600, WIN_UP)));
        assert_eq!(log.tick_bp(), 10);
        assert!(arb.is_aligned(1));
    }

    #[test]
    fn a_follower_snapshot_is_never_used_as_a_consistency_check() {
        let st = Stream::new(400);
        let mut arb = Arb::default();
        let mut log = MarketLog::new();
        arb.add_source(0);
        arb.add_source(1);
        let (b, a) = st.book_at(0);
        arb.on_snapshot(0, T0, T0, b.clone(), a.clone(), &mut log);
        arb.on_snapshot(1, T0, T0, b, a, &mut log);
        for k in 0..200 {
            arb.on_item(0, T0 + k as i64, st.msgs[k], &mut log);
        }
        for k in 0..50 {
            arb.on_item(1, T0 + k as i64, st.msgs[k], &mut log);
        }
        // The follower is at position 50: its snapshots describe an older book.
        for i in 0..5 {
            let (b, a) = st.book_at(50);
            arb.on_snapshot(1, T0 + 5_000 * i, T0 + 5_000 * i, b, a, &mut log);
        }
        assert_eq!((log.stats.book_checks, log.stats.forced_resyncs), (0, 0));
        assert_eq!(log.depth(), st.depth_at(200));
        // The leader's snapshot is a valid check.
        let (b, a) = st.book_at(200);
        arb.on_snapshot(0, T0 + 200, T0 + 200, b, a, &mut log);
        assert_eq!((log.stats.book_checks, log.stats.book_mismatches), (1, 0));
    }

    #[test]
    fn random_outages_never_duplicate_or_reorder() {
        // Three connections with pseudo-random delays and outages. Whatever happens,
        // the accepted updates must be a strictly increasing subsequence of the
        // stream, and with a live connection at the end the book must be right.
        let n = 30_000;
        let st = Stream::new(n);
        for seed in 1..=12u64 {
            let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut rnd = move |m: u64| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x % m
            };
            let mut sim = Sim::new(&st);
            let mut outages = 0;
            for slot in 0..3u8 {
                sim.push(T0 - 20, Ev::Add(slot));
                let mut pos = 0usize;
                let mut free_at = i64::MIN;
                while pos < n {
                    // A session of random length with a random base delay and jitter.
                    let len = 500 + rnd(9_000) as usize;
                    let end = (pos + len).min(n);
                    let base = rnd(4) as i64 * 400 + 10;
                    let jitter = 1 + rnd(300) as i64;
                    let salt = rnd(1_000_000);
                    sim.session(slot, (T0 + pos as i64 + base - 5).max(free_at), pos, end, move |k| base + ((k as u64).wrapping_mul(2_654_435_761).wrapping_add(salt) % jitter as u64) as i64);
                    if end < n {
                        let down = 200 + rnd(1_500) as usize;
                        let lost_at = (T0 + end as i64 + base + jitter + 1).max(free_at + 1);
                        sim.push(lost_at, Ev::Lost(slot));
                        free_at = lost_at + 5;
                        pos = (end + down).min(n);
                        outages += 1;
                        // The last connection standing must make it to the end.
                        if slot == 2 && pos >= n {
                            pos = n - 100;
                        }
                    } else {
                        pos = end;
                    }
                }
            }
            let (arb, log) = sim.run();
            let (d, t) = accepted(&st, &log);
            assert!(d.windows(2).all(|w| w[0] < w[1]), "seed {seed}: updates out of order or duplicated");
            let mut ts = t.clone();
            ts.sort_unstable();
            ts.dedup();
            assert_eq!(ts.len(), t.len(), "seed {seed}: a trade was recorded twice");
            assert_eq!(arb.stats.diverged, 0, "seed {seed}");
            assert_eq!(log.depth(), st.depth_at(n), "seed {seed}: final book");
            assert!(gaps(&log) <= outages, "seed {seed}");
            // With three connections most of the stream should be covered.
            assert!(d.len() * 10 > all_deltas(&st, 0, n).len() * 8, "seed {seed}: only {} of {} updates", d.len(), n);
        }
    }

    #[test]
    fn fingerprints_separate_their_parts() {
        assert_ne!(fingerprint(&[b"ab", b"c"]), fingerprint(&[b"a", b"bc"]));
        assert_ne!(fingerprint(&[b"a"]), fingerprint(&[b"a", b""]));
        assert_eq!(fingerprint(&[b"x", b"y"]), fingerprint(&[b"x", b"y"]));
    }
}
