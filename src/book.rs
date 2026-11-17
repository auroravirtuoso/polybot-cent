//! Replay state: the Up order book rebuilt from the event log, including an estimate of
//! the individual resting orders at every price level.
//!
//! Polymarket publishes only the aggregate size per level, never individual orders.
//! Every `price_change`, however, is one order-book action, so the order structure can
//! be reconstructed from the sequence of size changes:
//!
//! * a size increase is a new order of exactly that size;
//! * a decrease that equals the size of a known order is that order being cancelled;
//! * a decrease matched to a trade is a fill, consuming the oldest orders first
//!   (price-time priority);
//! * size that was already resting when observation began is kept as one "base" lump
//!   whose internal structure is unknown.
//!
//! On real BTC 5m markets ~98% of removals match a known order exactly, which is what
//! makes the per-level order counts trustworthy.

use std::collections::BTreeMap;

use crate::event::{Ev, K_LEVEL, K_TICK, SRC_DELTA};

pub const BID: usize = 0;
pub const ASK: usize = 1;

/// One price level of the Up book.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Lvl {
    /// Resting size, micro-shares.
    pub total: u64,
    /// Part of `total` whose order structure is unknown.
    pub base: u64,
    /// Estimated individual orders (micro-shares), oldest first.
    pub orders: Vec<u64>,
}

impl Lvl {
    /// Estimated number of resting orders. The unknown lump counts as one, so the
    /// figure is a lower bound while `base > 0`.
    #[inline]
    pub fn count(&self) -> u32 {
        self.orders.len() as u32 + (self.base > 0) as u32
    }

    /// Remove `r` micro-shares the way the matching engine would: oldest first.
    fn consume(&mut self, mut r: u64) {
        let take = self.base.min(r);
        self.base -= take;
        r -= take;
        while r > 0 && !self.orders.is_empty() {
            if self.orders[0] <= r {
                r -= self.orders.remove(0);
            } else {
                self.orders[0] -= r;
                r = 0;
            }
        }
    }
}

/// What a LEVEL event did to its level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// Snapshot baseline or post-gap correction: state changed, but not an observed action.
    Base,
    /// An order was placed.
    Add,
    /// An order was cancelled (or removed for an unknown reason).
    Cancel,
    /// Resting size was consumed by a trade.
    Fill,
    /// The update left the size unchanged.
    Noop,
}

/// Result of applying one LEVEL event.
#[derive(Clone, Copy, Debug)]
pub struct Applied {
    pub side: usize,
    pub price: u16,
    pub old: u64,
    pub new: u64,
    pub class: Class,
    /// Estimated order count at the level after the event.
    pub count: u32,
}

/// How removals were explained by the estimator (quality diagnostics).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EstStats {
    /// Cancels that matched a known order's size exactly.
    pub exact: u64,
    /// Cancels taken from the unknown base lump.
    pub base: u64,
    /// Cancels that matched nothing and were removed oldest-first.
    pub fifo: u64,
}

#[derive(Clone, Debug, Default)]
pub struct ReplayState {
    /// `[bids, asks]`, keyed by price in bp. Levels with zero size are removed.
    pub sides: [BTreeMap<u16, Lvl>; 2],
    /// Total resting size per side, micro-shares.
    pub total: [u64; 2],
    /// Estimated resting order count per side.
    pub orders: [u32; 2],
    /// Current tick size in bp (0 until known).
    pub tick_bp: u16,
    pub est: EstStats,
}

impl ReplayState {
    /// Apply one event. Returns what happened for LEVEL events, `None` otherwise.
    pub fn apply(&mut self, ev: &Ev) -> Option<Applied> {
        match ev.kind() {
            K_LEVEL => Some(self.apply_level(ev)),
            K_TICK => {
                self.tick_bp = ev.price;
                None
            }
            _ => None,
        }
    }

    fn apply_level(&mut self, ev: &Ev) -> Applied {
        let side = ev.side();
        let price = ev.price;
        let new = ev.size;
        let lvl = self.sides[side].entry(price).or_default();
        let old = lvl.total;
        let count_before = lvl.count();

        let class = if ev.src() != SRC_DELTA {
            Class::Base
        } else if new > old {
            Class::Add
        } else if new < old {
            if ev.matched() { Class::Fill } else { Class::Cancel }
        } else {
            Class::Noop
        };

        match class {
            Class::Add => lvl.orders.push(new - old),
            Class::Base => {
                if new > old {
                    lvl.base += new - old;
                } else {
                    lvl.consume(old - new);
                }
            }
            Class::Fill => lvl.consume(old - new),
            Class::Cancel => {
                let r = old - new;
                if let Some(pos) = lvl.orders.iter().rposition(|&o| o == r) {
                    lvl.orders.remove(pos);
                    self.est.exact += 1;
                } else if lvl.base >= r {
                    lvl.base -= r;
                    self.est.base += 1;
                } else {
                    lvl.consume(r);
                    self.est.fifo += 1;
                }
            }
            Class::Noop => {}
        }
        lvl.total = new;
        debug_assert_eq!(lvl.base + lvl.orders.iter().sum::<u64>(), lvl.total);

        let count = lvl.count();
        if new == 0 {
            self.sides[side].remove(&price);
        }
        self.total[side] = self.total[side] - old + new;
        self.orders[side] = self.orders[side] - count_before + count;
        Applied { side, price, old, new, class, count }
    }

    /// Highest bid price in bp.
    #[inline]
    pub fn best_bid(&self) -> Option<u16> {
        self.sides[BID].keys().next_back().copied()
    }

    /// Lowest ask price in bp.
    #[inline]
    pub fn best_ask(&self) -> Option<u16> {
        self.sides[ASK].keys().next().copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::event::{A_MATCHED, SRC_RESYNC, SRC_SNAPSHOT};

    const S: u64 = 1_000_000; // one share

    fn lv(ask: bool, src: u8, price: u16, shares: u64) -> Ev {
        Ev::level(0, ask, src, price, shares * S)
    }

    fn fill(ask: bool, price: u16, shares: u64) -> Ev {
        let mut e = lv(ask, SRC_DELTA, price, shares);
        e.aux |= A_MATCHED;
        e
    }

    #[test]
    fn adds_and_exact_cancels_track_individual_orders() {
        let mut st = ReplayState::default();
        st.apply(&lv(false, SRC_DELTA, 5000, 10));
        st.apply(&lv(false, SRC_DELTA, 5000, 35)); // +25
        let a = st.apply(&lv(false, SRC_DELTA, 5000, 40)).unwrap(); // +5
        assert_eq!((a.class, a.count), (Class::Add, 3));
        assert_eq!(st.sides[BID][&5000].orders, vec![10 * S, 25 * S, 5 * S]);

        // Cancelling 25 removes exactly that order, wherever it sits in the queue.
        let c = st.apply(&lv(false, SRC_DELTA, 5000, 15)).unwrap();
        assert_eq!((c.class, c.count), (Class::Cancel, 2));
        assert_eq!(st.sides[BID][&5000].orders, vec![10 * S, 5 * S]);
        assert_eq!(st.est, EstStats { exact: 1, base: 0, fifo: 0 });
        assert_eq!((st.total[BID], st.orders[BID]), (15 * S, 2));
    }

    #[test]
    fn fills_consume_oldest_first() {
        let mut st = ReplayState::default();
        for total in [10, 30, 60] {
            st.apply(&lv(true, SRC_DELTA, 5200, total)); // orders 10, 20, 30
        }
        // A 15-share fill takes the whole first order and half of the second.
        let f = st.apply(&fill(true, 5200, 45)).unwrap();
        assert_eq!((f.class, f.count), (Class::Fill, 2));
        assert_eq!(st.sides[ASK][&5200].orders, vec![15 * S, 30 * S]);
        // Fills never count as estimator matches.
        assert_eq!(st.est, EstStats::default());
    }

    #[test]
    fn unknown_base_is_one_lump_and_is_consumed_first() {
        let mut st = ReplayState::default();
        st.apply(&lv(false, SRC_SNAPSHOT, 4800, 100));
        let a = st.apply(&lv(false, SRC_DELTA, 4800, 130)).unwrap();
        assert_eq!(a.count, 2); // lump + one known order
        // A cancel of 40 matches no known order: it comes out of the lump.
        let c = st.apply(&lv(false, SRC_DELTA, 4800, 90)).unwrap();
        assert_eq!((c.class, c.count), (Class::Cancel, 2));
        assert_eq!(st.sides[BID][&4800].base, 60 * S);
        assert_eq!(st.est.base, 1);
        // The lump is older than every known order, so fills hit it first.
        st.apply(&fill(false, 4800, 20));
        let l = &st.sides[BID][&4800];
        assert_eq!((l.base, l.orders.clone()), (0, vec![20 * S]));
        assert_eq!(l.count(), 1);
    }

    #[test]
    fn unmatched_cancel_falls_back_to_fifo() {
        let mut st = ReplayState::default();
        st.apply(&lv(false, SRC_DELTA, 100, 10));
        st.apply(&lv(false, SRC_DELTA, 100, 30));
        st.apply(&lv(false, SRC_DELTA, 100, 23)); // -7 matches neither 10 nor 20
        assert_eq!(st.sides[BID][&100].orders, vec![3 * S, 20 * S]);
        assert_eq!(st.est.fifo, 1);
    }

    #[test]
    fn emptied_levels_disappear_and_totals_stay_consistent() {
        let mut st = ReplayState::default();
        st.apply(&lv(false, SRC_DELTA, 4900, 10));
        st.apply(&lv(true, SRC_DELTA, 5100, 7));
        assert_eq!((st.best_bid(), st.best_ask()), (Some(4900), Some(5100)));
        let a = st.apply(&lv(false, SRC_DELTA, 4900, 0)).unwrap();
        assert_eq!((a.old, a.new, a.count), (10 * S, 0, 0));
        assert!(st.sides[BID].is_empty());
        assert_eq!((st.best_bid(), st.total[BID], st.orders[BID]), (None, 0, 0));
        assert_eq!((st.total[ASK], st.orders[ASK]), (7 * S, 1));
    }

    #[test]
    fn resync_changes_are_not_actions() {
        let mut st = ReplayState::default();
        st.apply(&lv(false, SRC_DELTA, 5000, 10));
        let up = st.apply(&lv(false, SRC_RESYNC, 5000, 50)).unwrap();
        assert_eq!((up.class, up.count), (Class::Base, 2));
        let down = st.apply(&lv(false, SRC_RESYNC, 5000, 5)).unwrap();
        assert_eq!(down.class, Class::Base);
        // 45 removed oldest-first: the 40 lump, then 5 of the known order.
        assert_eq!(st.sides[BID][&5000].orders, vec![5 * S]);
        let noop = st.apply(&lv(false, SRC_DELTA, 5000, 5)).unwrap();
        assert_eq!(noop.class, Class::Noop);
    }

    #[test]
    fn tick_events_update_tick() {
        let mut st = ReplayState::default();
        assert!(st.apply(&Ev::tick(0, 10)).is_none());
        assert_eq!(st.tick_bp, 10);
    }
}
