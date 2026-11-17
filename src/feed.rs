//! Websocket connections to the CLOB market channel, and the plan of which market is
//! subscribed where.
//!
//! * **Cold connections** share all quiet markets between them (by period index).
//! * **Hot connections** all carry the same few markets: those within a few minutes of
//!   their period, where the action is. The exchange does not deliver equally fast on
//!   every connection (one can be seconds behind another, and a slow one is dropped
//!   by the server), so these markets are received redundantly and merged by
//!   [`crate::arb`]. A hot connection that stays behind while another keeps up is
//!   replaced by a fresh one.
//!
//! Subscriptions are added and removed on the open connections as markets move
//! through their life.

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use futures_util::{SinkExt, StreamExt};
use parking_lot::Mutex;
use serde_json::json;
use tokio::sync::{mpsc, watch};
use tokio_tungstenite::tungstenite::Message;

use crate::ingest::{FeedStats, Ingest, NewMarket};
use crate::registry::{Market, Registry};
use crate::timeutil::now_ms;

pub const CLOB_WS_URL: &str = "wss://ws-subscriptions-clob.polymarket.com/ws/market";
/// A market moves to the hot connections this long before its period starts.
pub const HOT_LEAD_MS: i64 = 180_000;
/// The channel expects a text `PING` every 10 seconds.
const PING_EVERY: Duration = Duration::from_secs(10);
/// No frame at all (not even `PONG`) for this long means the connection is dead.
const STALE_MS: i64 = 30_000;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
const BACKOFF_MIN: Duration = Duration::from_millis(250);
const BACKOFF_MAX: Duration = Duration::from_secs(15);
const PLAN_EVERY: Duration = Duration::from_millis(500);
/// A hot connection this far behind (smoothed), for this long, while another one
/// keeps up, is replaced.
const SLOW_LAG_MS: i64 = 700;
const GOOD_LAG_MS: i64 = 250;
const SLOW_FOR_MS: i64 = 8_000;
/// Minimum time between replacements. For one connection that keeps coming back slow
/// the wait doubles each time, up to the maximum, and resets once it keeps up.
const REROLL_EVERY_MS: i64 = 20_000;
const REROLL_WAIT_MAX_MS: i64 = 160_000;

pub enum SlotCmd {
    Subscribe(Vec<String>),
    Unsubscribe(Vec<String>),
    /// Drop the connection and open a new one.
    Reconnect,
}

#[derive(Default)]
pub struct SlotStatus {
    /// Carries the busy markets redundantly (otherwise: a share of the quiet ones).
    pub hot: bool,
    pub feed: FeedStats,
    pub connected: AtomicBool,
    pub connects: AtomicU64,
    pub disconnects: AtomicU64,
    /// Replaced because it was running behind.
    pub rerolls: AtomicU64,
    pub connected_since_ms: AtomicI64,
    pub subscribed_tokens: AtomicUsize,
    pub last_error: Mutex<String>,
    /// Since when this connection has been continuously too far behind (0 = it is not).
    slow_since_ms: AtomicI64,
    /// When it was last replaced, and how long to wait before replacing it again.
    last_reroll_ms: AtomicI64,
    reroll_wait_ms: AtomicI64,
}

struct Core {
    cmds: Vec<mpsc::UnboundedSender<SlotCmd>>,
    slots: Vec<Arc<SlotStatus>>,
    n_cold: usize,
    last_reroll_ms: AtomicI64,
}

/// Handle to the connections. Cheap to clone.
#[derive(Clone)]
pub struct Feed(Arc<Core>);

impl Feed {
    /// A feed with no connections (commands go nowhere).
    pub fn idle() -> Feed {
        Feed(Arc::new(Core { cmds: Vec::new(), slots: Vec::new(), n_cold: 0, last_reroll_ms: AtomicI64::new(0) }))
    }

    /// Spawn `reg.shards()` cold and `hot` hot connections. Markets announced on the
    /// channel are sent to `new_tx`.
    pub fn start(
        url: String,
        reg: Arc<Registry>,
        hot: usize,
        new_tx: mpsc::UnboundedSender<NewMarket>,
        shutdown: watch::Receiver<bool>,
    ) -> (Feed, Vec<tokio::task::JoinHandle<()>>) {
        let ingest = Arc::new(Ingest::new(reg.clone()));
        let n_cold = reg.shards();
        let mut cmds = Vec::new();
        let mut slots = Vec::new();
        let mut tasks = Vec::new();
        for i in 0..n_cold + hot {
            let (tx, rx) = mpsc::unbounded_channel();
            let status = Arc::new(SlotStatus { hot: i >= n_cold, ..Default::default() });
            cmds.push(tx);
            slots.push(status.clone());
            let ctx = SlotCtx { slot: i as u8, url: url.clone(), reg: reg.clone(), ingest: ingest.clone(), status, new_tx: new_tx.clone() };
            tasks.push(tokio::spawn(run_slot(ctx, rx, shutdown.clone())));
        }
        let feed = Feed(Arc::new(Core { cmds, slots, n_cold, last_reroll_ms: AtomicI64::new(0) }));
        tasks.push(tokio::spawn(plan_loop(feed.clone(), reg, shutdown)));
        (feed, tasks)
    }

    pub fn slots(&self) -> &[Arc<SlotStatus>] {
        &self.0.slots
    }

    fn hot_slots(&self) -> std::ops::Range<u8> {
        self.0.n_cold as u8..self.0.slots.len() as u8
    }

    fn send(&self, slot: u8, cmd: SlotCmd) {
        if let Some(tx) = self.0.cmds.get(slot as usize) {
            let _ = tx.send(cmd);
        }
    }

    fn connected(&self, slot: u8) -> bool {
        self.0.slots.get(slot as usize).is_some_and(|s| s.connected.load(Ordering::Relaxed))
    }

    /// Bring every market's subscriptions in line with its phase. Idempotent; called
    /// twice a second and whenever markets are added.
    pub fn plan(&self, reg: &Registry, now: i64) {
        // Per connection, one message for everything that changed.
        let n = self.0.slots.len();
        let mut subs: Vec<Vec<String>> = vec![Vec::new(); n];
        let mut unsubs: Vec<Vec<String>> = vec![Vec::new(); n];
        let hot_slots = self.hot_slots();
        for m in reg.active() {
            let mut arb = m.arb.lock();
            let mut log = m.log.lock();
            if log.resolved().is_some() {
                continue; // about to be finalized, which releases it
            }
            let cold = m.shard as u8;
            let hot = !hot_slots.is_empty() && now >= m.start_ms - HOT_LEAD_MS;
            if hot {
                for h in hot_slots.clone() {
                    if !arb.has_source(h) {
                        arb.add_source(h);
                        subs[h as usize].extend(m.tokens());
                    }
                }
                // Leave the shared connection once the dedicated ones have taken over:
                // every hot connection that is up must be in step.
                let up: Vec<u8> = hot_slots.clone().filter(|h| self.connected(*h)).collect();
                if arb.has_source(cold) && !up.is_empty() && up.iter().all(|h| arb.is_aligned(*h)) {
                    arb.remove_source(cold, now, &mut log);
                    unsubs[cold as usize].extend(m.tokens());
                }
            } else if !arb.has_source(cold) {
                arb.add_source(cold);
                if (cold as usize) < n {
                    subs[cold as usize].extend(m.tokens());
                }
            }
            arb.poll(now, &mut log);
        }
        for (slot, tokens) in subs.into_iter().enumerate() {
            if !tokens.is_empty() {
                self.send(slot as u8, SlotCmd::Subscribe(tokens));
            }
        }
        for (slot, tokens) in unsubs.into_iter().enumerate() {
            if !tokens.is_empty() {
                self.send(slot as u8, SlotCmd::Unsubscribe(tokens));
            }
        }
        self.reroll_slow(now);
    }

    /// Stop receiving a market everywhere (it is finished).
    pub fn release(&self, m: &Market, now: i64) {
        let mut arb = m.arb.lock();
        let mut log = m.log.lock();
        for slot in arb.slots() {
            arb.remove_source(slot, now, &mut log);
            self.send(slot, SlotCmd::Unsubscribe(m.tokens().to_vec()));
        }
    }

    /// Replace a hot connection that keeps running behind while another keeps up: a
    /// new connection usually lands on a faster server.
    fn reroll_slow(&self, now: i64) {
        let hot: Vec<(u8, &Arc<SlotStatus>)> = self.hot_slots().map(|h| (h, &self.0.slots[h as usize])).collect();
        let live = |s: &SlotStatus| s.connected.load(Ordering::Relaxed) && now - s.feed.last_rx_ms.load(Ordering::Relaxed) < 3_000;
        let healthy = hot.iter().any(|(_, s)| live(s) && s.feed.lag_smooth_ms.load(Ordering::Relaxed) < GOOD_LAG_MS);
        for (h, s) in &hot {
            let lag = s.feed.lag_smooth_ms.load(Ordering::Relaxed);
            if live(s) && lag < GOOD_LAG_MS {
                s.reroll_wait_ms.store(REROLL_EVERY_MS, Ordering::Relaxed);
            }
            let slow = live(s) && lag > SLOW_LAG_MS;
            if !slow {
                s.slow_since_ms.store(0, Ordering::Relaxed);
                continue;
            }
            let since = s.slow_since_ms.load(Ordering::Relaxed);
            if since == 0 {
                s.slow_since_ms.store(now, Ordering::Relaxed);
                continue;
            }
            let wait = s.reroll_wait_ms.load(Ordering::Relaxed).max(REROLL_EVERY_MS);
            let due = now - since >= SLOW_FOR_MS
                && now - s.last_reroll_ms.load(Ordering::Relaxed) >= wait
                && now - self.0.last_reroll_ms.load(Ordering::Relaxed) >= REROLL_EVERY_MS;
            if healthy && due {
                self.0.last_reroll_ms.store(now, Ordering::Relaxed);
                s.last_reroll_ms.store(now, Ordering::Relaxed);
                s.reroll_wait_ms.store((wait * 2).min(REROLL_WAIT_MAX_MS), Ordering::Relaxed);
                s.slow_since_ms.store(0, Ordering::Relaxed);
                s.rerolls.fetch_add(1, Ordering::Relaxed);
                tracing::info!("feed connection {h}: {lag} ms behind for {} s; replacing it", (now - since) / 1000);
                self.send(*h, SlotCmd::Reconnect);
                return;
            }
        }
    }
}

async fn plan_loop(feed: Feed, reg: Arc<Registry>, mut shutdown: watch::Receiver<bool>) {
    let mut tick = tokio::time::interval(PLAN_EVERY);
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            _ = tick.tick() => feed.plan(&reg, now_ms()),
            _ = shutdown.changed() => return,
        }
    }
}

struct SlotCtx {
    slot: u8,
    url: String,
    reg: Arc<Registry>,
    ingest: Arc<Ingest>,
    status: Arc<SlotStatus>,
    new_tx: mpsc::UnboundedSender<NewMarket>,
}

impl SlotCtx {
    /// Markets that are supposed to be received on this connection.
    fn markets(&self) -> Vec<Arc<Market>> {
        self.reg.active().into_iter().filter(|m| m.arb.lock().has_source(self.slot)).collect()
    }
}

async fn run_slot(ctx: SlotCtx, mut cmd_rx: mpsc::UnboundedReceiver<SlotCmd>, mut shutdown: watch::Receiver<bool>) {
    let mut backoff = BACKOFF_MIN;
    loop {
        if *shutdown.borrow() {
            return;
        }
        let tokens: Vec<String> = ctx.markets().iter().flat_map(|m| m.tokens()).collect();
        if tokens.is_empty() {
            // Nothing to receive here yet: wait for the first subscription.
            tokio::select! {
                cmd = cmd_rx.recv() => if cmd.is_none() { return },
                _ = tokio::time::sleep(Duration::from_secs(5)) => {}
                _ = shutdown.changed() => return,
            }
            continue;
        }
        let started = Instant::now();
        let res = session(&ctx, tokens, &mut cmd_rx, &mut shutdown).await;
        let was_connected = ctx.status.connected.swap(false, Ordering::Relaxed);
        let msg = match res {
            Ok(End::Shutdown) => return,
            Ok(End::Replace) => {
                // Deliberate: not a failure, so no growing delay.
                backoff = BACKOFF_MIN;
                "replaced because it was running behind".to_string()
            }
            Err(e) => {
                if was_connected {
                    ctx.status.disconnects.fetch_add(1, Ordering::Relaxed);
                }
                let msg = format!("{e:#}");
                tracing::warn!("feed connection {}: {msg}; reconnecting in {:?}", ctx.slot, backoff);
                msg
            }
        };
        *ctx.status.last_error.lock() = msg;
        // Whatever this connection carried is blind on it from its last frame on;
        // markets that are also received elsewhere are unaffected.
        let last_rx = ctx.status.feed.last_rx_ms.load(Ordering::Relaxed);
        let at = if last_rx > 0 { last_rx } else { now_ms() };
        for m in ctx.markets() {
            let mut arb = m.arb.lock();
            let mut log = m.log.lock();
            arb.source_lost(ctx.slot, at, &mut log);
        }
        ctx.status.feed.lag_smooth_ms.store(0, Ordering::Relaxed);
        if started.elapsed() > Duration::from_secs(60) {
            backoff = BACKOFF_MIN;
        }
        tokio::select! {
            _ = tokio::time::sleep(backoff) => {}
            _ = shutdown.changed() => return,
        }
        backoff = (backoff * 2).min(BACKOFF_MAX);
    }
}

/// Why a connection ended without an error.
enum End {
    Shutdown,
    Replace,
}

/// One connection lifetime.
async fn session(
    ctx: &SlotCtx,
    tokens: Vec<String>,
    cmd_rx: &mut mpsc::UnboundedReceiver<SlotCmd>,
    shutdown: &mut watch::Receiver<bool>,
) -> Result<End> {
    let status = &ctx.status;
    let (ws, _) = match tokio::time::timeout(CONNECT_TIMEOUT, tokio_tungstenite::connect_async(ctx.url.as_str())).await {
        Ok(r) => r?,
        Err(_) => bail!("connect timed out"),
    };
    let (mut tx, mut rx) = ws.split();
    let hello = json!({"assets_ids": tokens, "type": "market", "custom_feature_enabled": true});
    tx.send(Message::text(hello.to_string())).await?;
    let mut subscribed: HashSet<String> = tokens.into_iter().collect();
    status.subscribed_tokens.store(subscribed.len(), Ordering::Relaxed);
    status.connected.store(true, Ordering::Relaxed);
    status.connects.fetch_add(1, Ordering::Relaxed);
    status.connected_since_ms.store(now_ms(), Ordering::Relaxed);
    status.feed.last_rx_ms.store(now_ms(), Ordering::Relaxed);
    tracing::info!("feed connection {} ({}): connected, {} tokens", ctx.slot, if status.hot { "hot" } else { "cold" }, subscribed.len());

    let mut ping = tokio::time::interval(PING_EVERY);
    ping.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            msg = rx.next() => match msg {
                Some(Ok(Message::Text(text))) => {
                    for nm in ctx.ingest.handle_text(ctx.slot, text.as_str(), now_ms(), &status.feed) {
                        let _ = ctx.new_tx.send(nm);
                    }
                }
                Some(Ok(Message::Ping(p))) => tx.send(Message::Pong(p)).await?,
                Some(Ok(Message::Close(frame))) => {
                    let why = frame.map(|f| format!("{} {}", u16::from(f.code), f.reason)).unwrap_or_default();
                    bail!("closed by server ({})", why.trim());
                }
                Some(Ok(_)) => {
                    status.feed.last_rx_ms.store(now_ms(), Ordering::Relaxed);
                }
                Some(Err(e)) => return Err(e.into()),
                None => bail!("connection ended"),
            },
            cmd = cmd_rx.recv() => match cmd {
                Some(SlotCmd::Subscribe(toks)) => {
                    let fresh: Vec<String> = toks.into_iter().filter(|t| subscribed.insert(t.clone())).collect();
                    if !fresh.is_empty() {
                        let m = json!({"assets_ids": fresh, "operation": "subscribe", "custom_feature_enabled": true});
                        tx.send(Message::text(m.to_string())).await?;
                    }
                    status.subscribed_tokens.store(subscribed.len(), Ordering::Relaxed);
                }
                Some(SlotCmd::Unsubscribe(toks)) => {
                    let gone: Vec<String> = toks.into_iter().filter(|t| subscribed.remove(t)).collect();
                    if !gone.is_empty() {
                        let m = json!({"assets_ids": gone, "operation": "unsubscribe"});
                        tx.send(Message::text(m.to_string())).await?;
                    }
                    status.subscribed_tokens.store(subscribed.len(), Ordering::Relaxed);
                }
                Some(SlotCmd::Reconnect) => {
                    let _ = tx.close().await;
                    return Ok(End::Replace);
                }
                None => return Ok(End::Shutdown),
            },
            _ = ping.tick() => {
                let idle = now_ms() - status.feed.last_rx_ms.load(Ordering::Relaxed);
                if idle > STALE_MS {
                    bail!("no data for {} s", idle / 1000);
                }
                tx.send(Message::text("PING")).await?;
            }
            _ = shutdown.changed() => {
                let _ = tx.close().await;
                return Ok(End::Shutdown);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mlog::MarketLog;
    use crate::registry::{MarketMeta, PERIOD_MS};

    const NOW: i64 = 1_794_927_600_000;

    /// A feed whose commands can be inspected: `cold` + `hot` connections, all "up".
    fn feed(cold: usize, hot: usize) -> (Feed, Vec<mpsc::UnboundedReceiver<SlotCmd>>) {
        let mut cmds = Vec::new();
        let mut rxs = Vec::new();
        let mut slots = Vec::new();
        for i in 0..cold + hot {
            let (tx, rx) = mpsc::unbounded_channel();
            cmds.push(tx);
            rxs.push(rx);
            let s = SlotStatus { hot: i >= cold, ..Default::default() };
            s.connected.store(true, Ordering::Relaxed);
            slots.push(Arc::new(s));
        }
        (Feed(Arc::new(Core { cmds, slots, n_cold: cold, last_reroll_ms: AtomicI64::new(0) })), rxs)
    }

    fn market(reg: &Registry, start_ms: i64) -> Arc<Market> {
        let id = start_ms / 1000;
        let meta = MarketMeta {
            id,
            slug: format!("btc-updown-5m-{id}"),
            condition_id: format!("0xc{id}"),
            up_token: format!("u{id}"),
            down_token: format!("d{id}"),
            start_ms,
            end_ms: start_ms + PERIOD_MS,
            ..Default::default()
        };
        reg.register(&meta, MarketLog::new()).unwrap()
    }

    fn drain(rx: &mut mpsc::UnboundedReceiver<SlotCmd>) -> Vec<String> {
        let mut out = Vec::new();
        while let Ok(cmd) = rx.try_recv() {
            out.push(match cmd {
                SlotCmd::Subscribe(t) => format!("+{}", t.join(",")),
                SlotCmd::Unsubscribe(t) => format!("-{}", t.join(",")),
                SlotCmd::Reconnect => "reconnect".to_string(),
            });
        }
        out
    }

    /// Deliver a snapshot on `slot`, as the exchange does right after a subscription.
    fn snapshot(m: &Market, slot: u8, ts: i64) {
        let mut arb = m.arb.lock();
        let mut log = m.log.lock();
        arb.on_snapshot(slot, ts, ts, vec![(4900, 5_000_000)], vec![(5100, 5_000_000)], &mut log);
    }

    #[test]
    fn quiet_markets_share_cold_connections_and_busy_ones_move_to_the_hot_pair() {
        let reg = Registry::new(2);
        let (feed, mut rx) = feed(2, 2);
        let far = market(&reg, NOW + 6 * 3_600_000);
        let soon = market(&reg, NOW + 300_000); // starts in 5 minutes: still quiet
        feed.plan(&reg, NOW);
        let (c_far, c_soon) = (far.shard, soon.shard);
        assert_ne!(c_far, c_soon, "consecutive periods use different cold connections");
        assert_eq!(drain(&mut rx[c_far]), vec![format!("+u{0},d{0}", far.id)]);
        assert_eq!(drain(&mut rx[c_soon]), vec![format!("+u{0},d{0}", soon.id)]);
        assert!(drain(&mut rx[2]).is_empty() && drain(&mut rx[3]).is_empty());
        feed.plan(&reg, NOW + 1_000);
        assert!(rx.iter_mut().all(|r| drain(r).is_empty()), "planning is idempotent");
        snapshot(&soon, c_soon as u8, NOW + 1_000);
        assert!(soon.arb.lock().is_aligned(c_soon as u8));

        // Three minutes before its period the market is added to both hot connections,
        // and stays on the cold one until they have caught up.
        let t = soon.start_ms - HOT_LEAD_MS;
        feed.plan(&reg, t);
        assert_eq!(drain(&mut rx[2]), vec![format!("+u{0},d{0}", soon.id)]);
        assert_eq!(drain(&mut rx[3]), vec![format!("+u{0},d{0}", soon.id)]);
        assert!(drain(&mut rx[c_soon]).is_empty());
        assert_eq!(soon.arb.lock().slots(), vec![c_soon as u8, 2, 3]);
        // Only one hot connection is in step yet: keep the cold one.
        soon.arb.lock().on_item(c_soon as u8, t + 10, crate::arb::Item::Delta { fp: 1, ts: t + 10, ask: false, price: 4900, size: 6_000_000 }, &mut soon.log.lock());
        soon.arb.lock().on_item(2, t + 20, crate::arb::Item::Delta { fp: 1, ts: t + 10, ask: false, price: 4900, size: 6_000_000 }, &mut soon.log.lock());
        feed.plan(&reg, t + 500);
        assert!(drain(&mut rx[c_soon]).is_empty());
        soon.arb.lock().on_item(3, t + 600, crate::arb::Item::Delta { fp: 1, ts: t + 10, ask: false, price: 4900, size: 6_000_000 }, &mut soon.log.lock());
        feed.plan(&reg, t + 1_000);
        assert_eq!(drain(&mut rx[c_soon]), vec![format!("-u{0},d{0}", soon.id)]);
        assert_eq!(soon.arb.lock().slots(), vec![2, 3]);
        assert_eq!(soon.log.lock().stats.gaps, 0, "the move left no gap");
        assert_eq!(soon.log.lock().stats.adds, 1, "and recorded the update once");
        assert_eq!(far.arb.lock().slots(), vec![c_far as u8], "the far market is untouched");

        // When it is over, it is unsubscribed everywhere.
        feed.release(&soon, t + 400_000);
        assert_eq!(drain(&mut rx[2]), vec![format!("-u{0},d{0}", soon.id)]);
        assert_eq!(drain(&mut rx[3]), vec![format!("-u{0},d{0}", soon.id)]);
        assert!(soon.arb.lock().slots().is_empty());
    }

    #[test]
    fn a_market_first_seen_when_already_busy_goes_straight_to_the_hot_pair() {
        let reg = Registry::new(2);
        let (feed, mut rx) = feed(2, 2);
        let live = market(&reg, NOW - 60_000);
        feed.plan(&reg, NOW);
        assert_eq!(live.arb.lock().slots(), vec![2, 3]);
        assert!(drain(&mut rx[live.shard]).is_empty());
        assert_eq!(drain(&mut rx[2]).len(), 1);
    }

    #[test]
    fn without_hot_connections_everything_stays_cold() {
        let reg = Registry::new(3);
        let (feed, mut rx) = feed(3, 0);
        let live = market(&reg, NOW - 60_000);
        feed.plan(&reg, NOW);
        assert_eq!(live.arb.lock().slots(), vec![live.shard as u8]);
        assert_eq!(drain(&mut rx[live.shard]).len(), 1);
    }

    #[test]
    fn a_hot_connection_that_stays_behind_is_replaced() {
        let reg = Registry::new(1);
        let (feed, mut rx) = feed(1, 2);
        let set = |slot: usize, lag: i64, at: i64| {
            feed.slots()[slot].feed.lag_smooth_ms.store(lag, Ordering::Relaxed);
            feed.slots()[slot].feed.last_rx_ms.store(at, Ordering::Relaxed);
        };
        // Both behind: nothing to gain from replacing either.
        for t in (0..20_000).step_by(500) {
            set(1, 2_000, NOW + t);
            set(2, 1_500, NOW + t);
            feed.plan(&reg, NOW + t);
        }
        assert!(drain(&mut rx[1]).is_empty() && drain(&mut rx[2]).is_empty());
        // One keeps up, the other stays behind: after 8 s it is replaced, once.
        let base = NOW + 100_000;
        for t in (0..12_000).step_by(500) {
            set(1, 2_000, base + t);
            set(2, 60, base + t);
            feed.plan(&reg, base + t);
        }
        assert_eq!(drain(&mut rx[1]), vec!["reconnect"]);
        assert!(drain(&mut rx[2]).is_empty());
        assert_eq!(feed.slots()[1].rerolls.load(Ordering::Relaxed), 1);
        // The replacement connection is fine again.
        set(1, 50, base + 12_000);
        set(2, 60, base + 12_000);
        feed.plan(&reg, base + 12_000);
        // A brief spike is not enough.
        let base = NOW + 200_000;
        for t in (0..6_000).step_by(500) {
            set(1, 2_000, base + t);
            set(2, 60, base + t);
            feed.plan(&reg, base + t);
        }
        set(1, 80, base + 6_000);
        feed.plan(&reg, base + 6_000);
        for t in (6_500..12_000).step_by(500) {
            set(1, 2_000, base + t);
            set(2, 60, base + t);
            feed.plan(&reg, base + t);
        }
        assert!(drain(&mut rx[1]).is_empty(), "5.5 s + 5.5 s with a good moment in between");

        // A connection that comes back slow again and again is replaced less and less
        // often: after 8 s, then 40 s later, then 80 s later.
        let base = NOW + 400_000;
        set(1, 50, base - 500);
        set(2, 60, base - 500);
        feed.plan(&reg, base - 500);
        let mut at = Vec::new();
        for t in (0..200_000).step_by(500) {
            set(1, 3_000, base + t);
            set(2, 60, base + t);
            feed.plan(&reg, base + t);
            if !drain(&mut rx[1]).is_empty() {
                at.push(t / 1000);
            }
        }
        assert_eq!(at, vec![8, 48, 128]);
    }
}
