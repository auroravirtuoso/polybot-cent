//! Decodes CLOB market-channel websocket frames and applies them to the market logs.
//!
//! Kept free of any networking so recorded traffic can be replayed through it.

use std::borrow::Cow;
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};

use serde::Deserialize;
use serde_json::value::RawValue;

use crate::arb::{Item, fingerprint};
use crate::event::{WIN_DOWN, WIN_UNKNOWN, WIN_UP};
use crate::fixed::{PRICE_SCALE, parse_price, parse_size};
use crate::registry::{MarketMeta, PERIOD_MS, Registry, id_from_slug};

/// Counters for one websocket connection (or one replay).
#[derive(Default)]
pub struct FeedStats {
    pub frames: AtomicU64,
    pub bytes: AtomicU64,
    pub price_changes: AtomicU64,
    pub books: AtomicU64,
    pub trades: AtomicU64,
    pub other: AtomicU64,
    /// Messages for markets that are not being recorded.
    pub unknown_market: AtomicU64,
    pub parse_errors: AtomicU64,
    /// Local receive time of the most recent frame.
    pub last_rx_ms: AtomicI64,
    /// Receive time minus exchange timestamp of the most recent delta.
    pub lag_ms: AtomicI64,
    /// The same, smoothed over the last few dozen deltas.
    pub lag_smooth_ms: AtomicI64,
}

/// One message of the market channel. All event types share this shape; fields that
/// an event type does not carry stay `None`.
#[derive(Deserialize)]
struct WsMsg<'a> {
    #[serde(borrow, default)]
    event_type: Option<Cow<'a, str>>,
    #[serde(borrow, default)]
    market: Option<Cow<'a, str>>,
    #[serde(borrow, default)]
    asset_id: Option<Cow<'a, str>>,
    #[serde(default, deserialize_with = "de_ts")]
    timestamp: Option<i64>,
    // price_change
    #[serde(borrow, default)]
    price_changes: Option<Vec<PcEntry<'a>>>,
    // book
    #[serde(borrow, default)]
    bids: Option<Vec<LevelMsg<'a>>>,
    #[serde(borrow, default)]
    asks: Option<Vec<LevelMsg<'a>>>,
    // last_trade_price
    #[serde(borrow, default)]
    transaction_hash: Option<Cow<'a, str>>,
    #[serde(borrow, default)]
    price: Option<Cow<'a, str>>,
    #[serde(borrow, default)]
    size: Option<Cow<'a, str>>,
    #[serde(borrow, default)]
    side: Option<Cow<'a, str>>,
    // tick_size_change
    #[serde(borrow, default)]
    new_tick_size: Option<Cow<'a, str>>,
    // market_resolved
    #[serde(borrow, default)]
    winning_asset_id: Option<Cow<'a, str>>,
    #[serde(borrow, default)]
    winning_outcome: Option<Cow<'a, str>>,
    // new_market (decoded lazily: only BTC 5m markets are of interest)
    #[serde(borrow, default)]
    slug: Option<Cow<'a, str>>,
    #[serde(borrow, default)]
    question: Option<&'a RawValue>,
    #[serde(borrow, default)]
    assets_ids: Option<&'a RawValue>,
    #[serde(borrow, default)]
    outcomes: Option<&'a RawValue>,
    #[serde(borrow, default)]
    order_price_min_tick_size: Option<&'a RawValue>,
}

#[derive(Deserialize)]
struct PcEntry<'a> {
    #[serde(borrow)]
    asset_id: Cow<'a, str>,
    #[serde(borrow)]
    price: Cow<'a, str>,
    #[serde(borrow)]
    size: Cow<'a, str>,
    #[serde(borrow)]
    side: Cow<'a, str>,
    /// Hash of the book after this change, as computed by the exchange.
    #[serde(borrow, default)]
    hash: Option<Cow<'a, str>>,
}

#[derive(Deserialize)]
struct LevelMsg<'a> {
    #[serde(borrow)]
    price: Cow<'a, str>,
    #[serde(borrow)]
    size: Cow<'a, str>,
}

/// Millisecond timestamps arrive as strings (`"1794927765014"`); accept numbers too.
fn de_ts<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<i64>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Ts<'a> {
        S(#[serde(borrow)] Cow<'a, str>),
        I(i64),
        F(f64),
    }
    Ok(match Option::<Ts>::deserialize(d)? {
        Some(Ts::S(s)) => s.trim().parse::<i64>().ok(),
        Some(Ts::I(i)) => Some(i),
        Some(Ts::F(f)) => Some(f as i64),
        None => None,
    })
}

/// A `new_market` announcement for a BTC 5m market.
#[derive(Debug, Clone)]
pub struct NewMarket {
    pub meta: MarketMeta,
    pub tick_bp: Option<u16>,
}

pub struct Ingest {
    reg: Arc<Registry>,
}

impl Ingest {
    pub fn new(reg: Arc<Registry>) -> Ingest {
        Ingest { reg }
    }

    /// Handle one text frame received on connection `slot`. Returns BTC 5m markets
    /// announced in it, if any.
    pub fn handle_text(&self, slot: u8, text: &str, recv_ms: i64, stats: &FeedStats) -> Vec<NewMarket> {
        stats.frames.fetch_add(1, Ordering::Relaxed);
        stats.bytes.fetch_add(text.len() as u64, Ordering::Relaxed);
        stats.last_rx_ms.store(recv_ms, Ordering::Relaxed);
        let mut announced = Vec::new();
        let t = text.trim_start();
        match t.as_bytes().first() {
            Some(b'{') => self.handle_obj(slot, t, recv_ms, stats, &mut announced),
            Some(b'[') => match serde_json::from_str::<Vec<&RawValue>>(t) {
                Ok(items) => {
                    for it in items {
                        self.handle_obj(slot, it.get(), recv_ms, stats, &mut announced);
                    }
                }
                Err(_) => {
                    stats.parse_errors.fetch_add(1, Ordering::Relaxed);
                }
            },
            // "PONG" and other keep-alive text.
            _ => {}
        }
        announced
    }

    fn handle_obj(&self, slot: u8, s: &str, recv_ms: i64, stats: &FeedStats, announced: &mut Vec<NewMarket>) {
        let msg: WsMsg = match serde_json::from_str(s) {
            Ok(m) => m,
            Err(_) => {
                stats.parse_errors.fetch_add(1, Ordering::Relaxed);
                return;
            }
        };
        let Some(kind) = msg.event_type.as_deref() else {
            stats.other.fetch_add(1, Ordering::Relaxed);
            return;
        };
        match kind {
            "price_change" => {
                stats.price_changes.fetch_add(1, Ordering::Relaxed);
                self.on_price_change(slot, &msg, recv_ms, stats);
            }
            "book" => {
                stats.books.fetch_add(1, Ordering::Relaxed);
                self.on_book(slot, &msg, recv_ms, stats);
            }
            "last_trade_price" => {
                stats.trades.fetch_add(1, Ordering::Relaxed);
                self.on_trade(slot, &msg, recv_ms, stats);
            }
            "tick_size_change" => {
                stats.other.fetch_add(1, Ordering::Relaxed);
                self.on_tick(slot, &msg, recv_ms, stats);
            }
            "market_resolved" => {
                stats.other.fetch_add(1, Ordering::Relaxed);
                self.on_resolved(slot, &msg, recv_ms, stats);
            }
            "new_market" => {
                stats.other.fetch_add(1, Ordering::Relaxed);
                if let Some(nm) = parse_new_market(&msg) {
                    announced.push(nm);
                }
            }
            _ => {
                stats.other.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn on_price_change(&self, slot: u8, msg: &WsMsg, recv_ms: i64, stats: &FeedStats) {
        let (Some(cond), Some(ts), Some(pcs)) = (msg.market.as_deref(), msg.timestamp, msg.price_changes.as_ref()) else {
            stats.parse_errors.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let Some(m) = self.reg.by_condition(cond) else {
            stats.unknown_market.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let lag = recv_ms - ts;
        stats.lag_ms.store(lag, Ordering::Relaxed);
        let smooth = stats.lag_smooth_ms.load(Ordering::Relaxed);
        stats.lag_smooth_ms.store(smooth + (lag - smooth) / 32, Ordering::Relaxed);
        let mut arb = m.arb.lock();
        let mut log = m.log.lock();
        // Each change is reported once per token; the two entries mirror each other.
        // Use the Up entries, and fall back to mirroring Down entries if a message
        // carries no Up entry at all.
        let has_up = pcs.iter().any(|e| e.asset_id == m.up_token.as_str());
        for e in pcs {
            let is_up = e.asset_id == m.up_token.as_str();
            if has_up != is_up || (!is_up && e.asset_id != m.down_token.as_str()) {
                continue;
            }
            let (Some(price), Some(size)) = (parse_price(&e.price), parse_size(&e.size)) else {
                stats.parse_errors.fetch_add(1, Ordering::Relaxed);
                continue;
            };
            let sell = e.side.eq_ignore_ascii_case("SELL");
            let (ask, price) = if is_up { (sell, price) } else { (!sell, PRICE_SCALE as u16 - price) };
            // Identity of this update across connections: every connection delivers
            // the same updates, and the merge recognises them by content.
            let fp = fingerprint(&[
                &ts.to_le_bytes(),
                &[ask as u8],
                &price.to_le_bytes(),
                &size.to_le_bytes(),
                e.hash.as_deref().unwrap_or("").as_bytes(),
            ]);
            arb.on_item(slot, recv_ms, Item::Delta { fp, ts, ask, price, size }, &mut log);
        }
    }

    fn on_book(&self, slot: u8, msg: &WsMsg, recv_ms: i64, stats: &FeedStats) {
        let (Some(cond), Some(asset), Some(ts)) = (msg.market.as_deref(), msg.asset_id.as_deref(), msg.timestamp) else {
            stats.parse_errors.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let Some(m) = self.reg.by_condition(cond) else {
            stats.unknown_market.fetch_add(1, Ordering::Relaxed);
            return;
        };
        if asset != m.up_token {
            return; // the Down book is the mirror image of the Up book
        }
        let conv = |levels: &Option<Vec<LevelMsg>>| -> Option<Vec<(u16, u64)>> {
            levels.as_deref().unwrap_or(&[]).iter().map(|l| Some((parse_price(&l.price)?, parse_size(&l.size)?))).collect()
        };
        let (Some(bids), Some(asks)) = (conv(&msg.bids), conv(&msg.asks)) else {
            stats.parse_errors.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let mut arb = m.arb.lock();
        let mut log = m.log.lock();
        arb.on_snapshot(slot, recv_ms, ts, bids, asks, &mut log);
    }

    fn on_trade(&self, slot: u8, msg: &WsMsg, recv_ms: i64, stats: &FeedStats) {
        let (Some(cond), Some(asset), Some(ts)) = (msg.market.as_deref(), msg.asset_id.as_deref(), msg.timestamp) else {
            stats.parse_errors.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let Some(m) = self.reg.by_condition(cond) else {
            stats.unknown_market.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let down = if asset == m.up_token {
            false
        } else if asset == m.down_token {
            true
        } else {
            stats.parse_errors.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let parsed = (
            msg.price.as_deref().and_then(parse_price),
            msg.size.as_deref().and_then(parse_size),
            msg.side.as_deref(),
        );
        let (Some(price), Some(size), Some(side)) = parsed else {
            stats.parse_errors.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let sell = side.eq_ignore_ascii_case("SELL");
        let fp = fingerprint(&[
            &ts.to_le_bytes(),
            &[down as u8, sell as u8],
            &price.to_le_bytes(),
            &size.to_le_bytes(),
            msg.transaction_hash.as_deref().unwrap_or("").as_bytes(),
        ]);
        let mut arb = m.arb.lock();
        let mut log = m.log.lock();
        arb.on_item(slot, recv_ms, Item::Trade { fp, ts, down, sell, price, size }, &mut log);
    }

    fn on_tick(&self, slot: u8, msg: &WsMsg, recv_ms: i64, stats: &FeedStats) {
        let (Some(cond), Some(ts), Some(tick_bp)) =
            (msg.market.as_deref(), msg.timestamp, msg.new_tick_size.as_deref().and_then(parse_price))
        else {
            stats.parse_errors.fetch_add(1, Ordering::Relaxed);
            return;
        };
        match self.reg.by_condition(cond) {
            Some(m) => {
                let mut arb = m.arb.lock();
                let mut log = m.log.lock();
                arb.on_item(slot, recv_ms, Item::Tick { ts, tick_bp }, &mut log);
            }
            None => {
                stats.unknown_market.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn on_resolved(&self, slot: u8, msg: &WsMsg, recv_ms: i64, stats: &FeedStats) {
        let (Some(cond), Some(ts)) = (msg.market.as_deref(), msg.timestamp) else {
            stats.parse_errors.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let Some(m) = self.reg.by_condition(cond) else {
            stats.unknown_market.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let by_asset = msg.winning_asset_id.as_deref().and_then(|a| {
            if a == m.up_token {
                Some(WIN_UP)
            } else if a == m.down_token {
                Some(WIN_DOWN)
            } else {
                None
            }
        });
        let by_name = msg.winning_outcome.as_deref().and_then(|o| {
            if o.eq_ignore_ascii_case("up") {
                Some(WIN_UP)
            } else if o.eq_ignore_ascii_case("down") {
                Some(WIN_DOWN)
            } else {
                None
            }
        });
        let winner = by_asset.or(by_name).unwrap_or(WIN_UNKNOWN);
        {
            let mut arb = m.arb.lock();
            let mut log = m.log.lock();
            arb.on_item(slot, recv_ms, Item::Resolved { ts, winner }, &mut log);
        }
        self.reg.bump();
    }
}

fn parse_new_market(msg: &WsMsg) -> Option<NewMarket> {
    let slug = msg.slug.as_deref()?;
    let id = id_from_slug(slug)?;
    let condition_id = msg.market.as_deref()?.to_string();
    let tokens: Vec<String> = serde_json::from_str(msg.assets_ids?.get()).ok()?;
    let outcomes: Vec<String> = serde_json::from_str(msg.outcomes?.get()).ok()?;
    let (up_token, down_token) = split_tokens(&tokens, &outcomes)?;
    let question = msg.question.and_then(|q| serde_json::from_str::<String>(q.get()).ok()).unwrap_or_default();
    let tick_bp = msg
        .order_price_min_tick_size
        .and_then(|t| serde_json::from_str::<serde_json::Value>(t.get()).ok())
        .and_then(|v| match v {
            serde_json::Value::String(s) => parse_price(&s),
            serde_json::Value::Number(n) => parse_price(&n.to_string()),
            _ => None,
        });
    Some(NewMarket {
        meta: MarketMeta {
            id,
            slug: slug.to_string(),
            condition_id,
            up_token,
            down_token,
            question,
            start_ms: id * 1000,
            end_ms: id * 1000 + PERIOD_MS,
            created_ms: msg.timestamp,
            ..Default::default()
        },
        tick_bp,
    })
}

/// Pair the two token ids with their outcomes. Returns `(up, down)`.
pub fn split_tokens(tokens: &[String], outcomes: &[String]) -> Option<(String, String)> {
    if tokens.len() != 2 || outcomes.len() != 2 {
        return None;
    }
    let up = outcomes.iter().position(|o| o.eq_ignore_ascii_case("up"))?;
    let down = outcomes.iter().position(|o| o.eq_ignore_ascii_case("down"))?;
    if up == down || tokens[0] == tokens[1] || tokens.iter().any(|t| t.is_empty()) {
        return None;
    }
    Some((tokens[up].clone(), tokens[down].clone()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::book::BID;
    use crate::event::{K_LEVEL, K_TRADE};
    use crate::mlog::MarketLog;

    const UP: &str = "18474070777352586576357644949982213456151476653824127310159077706158275641990";
    const DN: &str = "81275317158113808612437410054355542972796542969382196533121815238160682001719";
    const CID: &str = "0x71b34594d2ed10785d6b9ccbaeee3a01060b90f38ba5c0bbe65e6a342008e1e8";
    const ID: i64 = 1_794_927_600;

    fn setup() -> (Arc<Registry>, Ingest, FeedStats) {
        let reg = Arc::new(Registry::new(2));
        let meta = MarketMeta {
            id: ID,
            slug: format!("btc-updown-5m-{ID}"),
            condition_id: CID.into(),
            up_token: UP.into(),
            down_token: DN.into(),
            start_ms: ID * 1000,
            end_ms: ID * 1000 + PERIOD_MS,
            ..Default::default()
        };
        reg.register(&meta, MarketLog::new()).unwrap().arb.lock().add_source(0);
        (reg.clone(), Ingest::new(reg), FeedStats::default())
    }

    fn book(asset: &str, ts: i64, bids: &str, asks: &str) -> String {
        format!(
            r#"{{"market":"{CID}","asset_id":"{asset}","timestamp":"{ts}","hash":"89c8","bids":{bids},"asks":{asks},"tick_size":"0.01","event_type":"book","last_trade_price":"0.130"}}"#
        )
    }

    #[test]
    fn real_message_shapes_are_applied() {
        let (reg, ing, st) = setup();
        let m = reg.get_active(ID).unwrap();
        // Initial dump arrives as an array with one book per token.
        let dump = format!(
            "[{},{}]",
            book(UP, 1_000, r#"[{"price":"0.01","size":"7101.78"},{"price":"0.13","size":"1055.3"}]"#, r#"[{"price":"0.99","size":"8193.16"},{"price":"0.14","size":"209.44"}]"#),
            book(DN, 1_000, r#"[{"price":"0.01","size":"8193.16"},{"price":"0.86","size":"209.44"}]"#, r#"[{"price":"0.99","size":"7101.78"},{"price":"0.87","size":"1055.3"}]"#),
        );
        assert!(ing.handle_text(0, &dump, 1_050, &st).is_empty());
        {
            let log = m.log.lock();
            assert!(log.is_synced());
            assert_eq!(log.stats.snapshot_levels, 4, "only the Up book is recorded");
            assert_eq!((log.best_bid(), log.best_ask()), (Some(1300), Some(1400)));
        }
        // A price_change carries the Up entry and its Down mirror.
        let pc = format!(
            r#"{{"market":"{CID}","price_changes":[{{"asset_id":"{UP}","price":"0.13","size":"1060.3","side":"BUY","hash":"h1","best_bid":"0.13","best_ask":"0.14"}},{{"asset_id":"{DN}","price":"0.87","size":"1060.3","side":"SELL","hash":"h2","best_bid":"0.86","best_ask":"0.87"}}],"timestamp":"1010","event_type":"price_change"}}"#
        );
        ing.handle_text(0, &pc, 1_060, &st);
        ing.handle_text(7, &pc.replace("1060.3", "999"), 1_061, &st); // a connection this market is not on
        let trade = format!(
            r#"{{"market":"{CID}","asset_id":"{DN}","price":"0.87","size":"1.149423","fee_rate_bps":"0","side":"BUY","timestamp":"1020","event_type":"last_trade_price","transaction_hash":"0x09"}}"#
        );
        ing.handle_text(0, &trade, 1_070, &st);
        let tick = format!(r#"{{"market":"{CID}","asset_id":"{UP}","old_tick_size":"0.01","new_tick_size":"0.001","timestamp":"1030","event_type":"tick_size_change"}}"#);
        ing.handle_text(0, &tick, 1_080, &st);
        ing.handle_text(0, &tick, 1_081, &st); // the feed repeats it per token
        ing.handle_text(0, "PONG", 1_090, &st);
        ing.handle_text(0, &format!(r#"{{"market":"{CID}","asset_id":"{UP}","best_bid":"0.13","best_ask":"0.14","spread":"0.01","timestamp":"1040","event_type":"best_bid_ask"}}"#), 1_091, &st);
        {
            let log = m.log.lock();
            assert_eq!((log.stats.adds, log.stats.trades, log.tick_bp()), (1, 1, 10));
            assert_eq!(log.stats.trade_n, [0, 0, 1, 0], "taker bought Down");
            assert_eq!(log.depth()[BID], 7_101_780_000 + 1_060_300_000);
            let v = log.view();
            let t = v.iter().find(|e| e.kind() == K_TRADE).unwrap();
            assert_eq!((t.price, t.size, t.is_down(), t.is_sell()), (8700, 1_149_423, true, false));
        }
        assert_eq!(st.lag_ms.load(Ordering::Relaxed), 51);
        assert_eq!(st.parse_errors.load(Ordering::Relaxed), 0);
        assert_eq!(st.frames.load(Ordering::Relaxed), 8);

        let resolved = format!(
            r#"{{"id":"7095710","market":"{CID}","assets_ids":["{UP}","{DN}"],"winning_asset_id":"{DN}","winning_outcome":"Down","event_message":null,"timestamp":"2000","event_type":"market_resolved","tags":[]}}"#
        );
        let rev = reg.rev();
        ing.handle_text(0, &resolved, 2_050, &st);
        assert_eq!(m.log.lock().resolved(), Some((2_000, WIN_DOWN)));
        assert!(reg.rev() > rev);
    }

    #[test]
    fn down_only_changes_are_mirrored() {
        let (reg, ing, st) = setup();
        let m = reg.get_active(ID).unwrap();
        ing.handle_text(0, &book(UP, 1_000, "[]", "[]"), 1_000, &st);
        assert_eq!(m.log.lock().len(), 1, "start marker only");
        let pc = format!(r#"{{"market":"{CID}","price_changes":[{{"asset_id":"{DN}","price":"0.87","size":"12","side":"SELL"}}],"timestamp":1010,"event_type":"price_change"}}"#);
        ing.handle_text(0, &pc, 1_010, &st);
        let log = m.log.lock();
        // Down ask at 0.87 is an Up bid at 0.13.
        assert_eq!((log.best_bid(), log.best_ask()), (Some(1300), None));
        assert_eq!(log.depth(), [12_000_000, 0]);
        let v = log.view();
        assert_eq!(v.iter().filter(|e| e.kind() == K_LEVEL).count(), 1);
    }

    #[test]
    fn unknown_markets_and_garbage_are_counted_not_fatal() {
        let (_reg, ing, st) = setup();
        ing.handle_text(0, r#"{"market":"0xdead","price_changes":[],"timestamp":"1","event_type":"price_change"}"#, 1, &st);
        ing.handle_text(0, r#"{"market":"0xdead","asset_id":"1","bids":[],"asks":[],"timestamp":"1","event_type":"book"}"#, 1, &st);
        assert_eq!(st.unknown_market.load(Ordering::Relaxed), 2);
        ing.handle_text(0, "{not json", 1, &st);
        ing.handle_text(0, "[{]", 1, &st);
        ing.handle_text(0, &format!(r#"{{"market":"{CID}","timestamp":"1","event_type":"price_change"}}"#), 1, &st);
        ing.handle_text(0, &format!(r#"{{"market":"{CID}","asset_id":"{UP}","price":"abc","size":"1","side":"BUY","timestamp":"1","event_type":"last_trade_price"}}"#), 1, &st);
        ing.handle_text(0, &format!(r#"{{"market":"{CID}","asset_id":"777","price":"0.5","size":"1","side":"BUY","timestamp":"1","event_type":"last_trade_price"}}"#), 1, &st);
        assert_eq!(st.parse_errors.load(Ordering::Relaxed), 5);
        ing.handle_text(0, "", 1, &st);
        ing.handle_text(0, r#"{"hello":"world"}"#, 1, &st);
        assert_eq!(st.parse_errors.load(Ordering::Relaxed), 5);
    }

    #[test]
    fn new_market_announcements_are_filtered_to_btc_5m() {
        let (_reg, ing, st) = setup();
        let nm = |slug: &str, outcomes: &str| {
            format!(
                r#"{{"id":"7120613","question":"Bitcoin Up or Down - November 18, 10:00AM-10:05AM ET","market":"0xa70f","slug":"{slug}","description":"line1\nline2 \"quoted\"","assets_ids":["804","951"],"outcomes":{outcomes},"event_message":{{"id":"1"}},"timestamp":"1794928119660","event_type":"new_market","tags":[],"condition_id":"0xa70f","active":false,"clob_token_ids":["804","951"],"order_price_min_tick_size":"0.01","fee_schedule":{{"rate":"0.07"}}}}"#
            )
        };
        let got = ing.handle_text(0, &nm("btc-updown-5m-1795014000", r#"["Up","Down"]"#), 1, &st);
        assert_eq!(got.len(), 1);
        let m = &got[0].meta;
        assert_eq!((m.id, m.up_token.as_str(), m.down_token.as_str()), (1_795_014_000, "804", "951"));
        assert_eq!((m.start_ms, m.end_ms), (1_795_014_000_000, 1_795_014_300_000));
        assert_eq!(m.created_ms, Some(1_794_928_119_660));
        assert_eq!(m.condition_id, "0xa70f");
        assert!(m.question.starts_with("Bitcoin Up or Down"));
        assert_eq!(got[0].tick_bp, Some(100));
        // Outcome order decides which token is Up.
        let swapped = ing.handle_text(0, &nm("btc-updown-5m-1795014000", r#"["Down","Up"]"#), 1, &st);
        assert_eq!(swapped[0].meta.up_token, "951");
        // Other series and malformed outcomes are ignored.
        assert!(ing.handle_text(0, &nm("doge-updown-5m-1795013700", r#"["Up","Down"]"#), 1, &st).is_empty());
        assert!(ing.handle_text(0, &nm("btc-updown-15m-1795014000", r#"["Up","Down"]"#), 1, &st).is_empty());
        assert!(ing.handle_text(0, &nm("btc-updown-5m-1795014000", r#"["Yes","No"]"#), 1, &st).is_empty());
        assert_eq!(st.parse_errors.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn token_pairing() {
        let t = vec!["a".to_string(), "b".to_string()];
        let o = |x: &str, y: &str| vec![x.to_string(), y.to_string()];
        assert_eq!(split_tokens(&t, &o("Up", "Down")), Some(("a".into(), "b".into())));
        assert_eq!(split_tokens(&t, &o("Down", "Up")), Some(("b".into(), "a".into())));
        assert_eq!(split_tokens(&t, &o("Up", "Up")), None);
        assert_eq!(split_tokens(&t[..1], &o("Up", "Down")), None);
        assert_eq!(split_tokens(&["a".to_string(), "a".to_string()], &o("Up", "Down")), None);
    }
}
