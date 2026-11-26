//! Market discovery through Polymarket's Gamma REST API (polymarket.com).
//!
//! BTC 5-minute markets have deterministic slugs, `btc-updown-5m-<period start>`, and
//! are created roughly 24 hours before their period, so discovery is a matter of
//! asking for the slugs that should exist.

use std::time::Duration;

use anyhow::{Context, Result};
use serde::Deserialize;

use crate::event::{WIN_DOWN, WIN_UP};
use crate::fixed::parse_price;
use crate::ingest::split_tokens;
use crate::registry::{MarketMeta, PERIOD_MS, SLUG_PREFIX, id_from_slug};
use crate::timeutil::parse_iso;

pub const GAMMA_URL: &str = "https://gamma-api.polymarket.com";
/// Slugs per request (keeps the URL short and the page uncompressed-size small).
const BATCH: usize = 40;

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GammaMarket {
    pub slug: String,
    #[serde(default)]
    pub condition_id: String,
    /// JSON-encoded array of the two token ids.
    #[serde(default)]
    pub clob_token_ids: Option<String>,
    /// JSON-encoded array of the outcome names, same order as the tokens.
    #[serde(default)]
    pub outcomes: Option<String>,
    #[serde(default)]
    pub outcome_prices: Option<String>,
    #[serde(default)]
    pub question: Option<String>,
    #[serde(default)]
    pub created_at: Option<String>,
    #[serde(default)]
    pub accepting_orders_timestamp: Option<String>,
    #[serde(default)]
    pub closed: Option<bool>,
    #[serde(default)]
    pub closed_time: Option<String>,
    #[serde(default)]
    pub order_price_min_tick_size: Option<f64>,
    /// URL of the price series the market resolves on.
    #[serde(default)]
    pub resolution_source: Option<String>,
}

impl GammaMarket {
    /// Metadata for recording this market, `None` if essential fields are missing.
    pub fn to_meta(&self) -> Option<MarketMeta> {
        let id = id_from_slug(&self.slug)?;
        let tokens: Vec<String> = serde_json::from_str(self.clob_token_ids.as_deref()?).ok()?;
        let outcomes: Vec<String> = serde_json::from_str(self.outcomes.as_deref()?).ok()?;
        let (up_token, down_token) = split_tokens(&tokens, &outcomes)?;
        if self.condition_id.is_empty() {
            return None;
        }
        Some(MarketMeta {
            id,
            slug: self.slug.clone(),
            condition_id: self.condition_id.clone(),
            up_token,
            down_token,
            question: self.question.clone().unwrap_or_default(),
            start_ms: id * 1000,
            end_ms: id * 1000 + PERIOD_MS,
            created_ms: self.created_at.as_deref().and_then(parse_iso),
            accepting_ms: self.accepting_orders_timestamp.as_deref().and_then(parse_iso),
            resolution_source: self.source().map(str::to_string),
            ..Default::default()
        })
    }

    pub fn source(&self) -> Option<&str> {
        self.resolution_source.as_deref().map(str::trim).filter(|s| !s.is_empty())
    }

    pub fn tick_bp(&self) -> Option<u16> {
        let t = self.order_price_min_tick_size?;
        parse_price(&format!("{t:.4}")).filter(|bp| *bp > 0)
    }

    /// Winner code once the market is closed and its outcome prices are final.
    pub fn winner(&self) -> Option<u8> {
        if self.closed != Some(true) {
            return None;
        }
        let prices: Vec<String> = serde_json::from_str(self.outcome_prices.as_deref()?).ok()?;
        let outcomes: Vec<String> = serde_json::from_str(self.outcomes.as_deref()?).ok()?;
        if prices.len() != 2 || outcomes.len() != 2 {
            return None;
        }
        let won = prices.iter().position(|p| p.trim().parse::<f64>().is_ok_and(|v| v >= 0.999))?;
        if outcomes[won].eq_ignore_ascii_case("up") {
            Some(WIN_UP)
        } else if outcomes[won].eq_ignore_ascii_case("down") {
            Some(WIN_DOWN)
        } else {
            None
        }
    }

    pub fn closed_ms(&self) -> Option<i64> {
        self.closed_time.as_deref().and_then(parse_iso)
    }
}

pub struct Gamma {
    client: reqwest::Client,
    base: String,
}

impl Gamma {
    pub fn new(base: &str) -> Result<Gamma> {
        let client = reqwest::Client::builder()
            .user_agent(concat!("polybot/", env!("CARGO_PKG_VERSION")))
            .timeout(Duration::from_secs(20))
            .connect_timeout(Duration::from_secs(10))
            .build()
            .context("building HTTP client")?;
        Ok(Gamma { client, base: base.trim_end_matches('/').to_string() })
    }

    /// Fetch markets by period start. `closed = true` asks for resolved markets, which
    /// Gamma leaves out of the default listing.
    pub async fn by_ids(&self, ids: &[i64], closed: bool) -> Result<Vec<GammaMarket>> {
        let mut out = Vec::new();
        for chunk in ids.chunks(BATCH) {
            let mut url = format!("{}/markets?limit={}", self.base, BATCH * 2);
            if closed {
                url.push_str("&closed=true");
            }
            for id in chunk {
                url.push_str(&format!("&slug={SLUG_PREFIX}{id}"));
            }
            let resp = self.client.get(&url).send().await.context("gamma request")?;
            let status = resp.status();
            if !status.is_success() {
                anyhow::bail!("gamma returned HTTP {status}");
            }
            let page: Vec<GammaMarket> = resp.json().await.context("gamma response")?;
            out.extend(page);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Trimmed from a real response.
    const OPEN: &str = r#"{"id":"7095710","question":"Bitcoin Up or Down - November 17, 10:00AM-10:05AM ET","conditionId":"0x71b3","slug":"btc-updown-5m-1794927600","resolutionSource":"https://data.chain.link/streams/btc-usd-twap-60s-streams","endDate":"2026-11-17T15:05:00Z","outcomes":"[\"Up\", \"Down\"]","outcomePrices":"[\"0.435\", \"0.565\"]","active":true,"closed":false,"createdAt":"2026-11-16T15:07:34.676477Z","orderPriceMinTickSize":0.01,"clobTokenIds":"[\"1847\", \"8127\"]","acceptingOrders":true,"acceptingOrdersTimestamp":"2026-11-16T15:07:49Z","eventStartTime":"2026-11-17T15:00:00Z","feeSchedule":{"rate":0.07}}"#;
    const CLOSED: &str = r#"{"conditionId":"0x168d","slug":"btc-updown-5m-1794925800","outcomes":"[\"Up\", \"Down\"]","outcomePrices":"[\"1\", \"0\"]","closed":true,"closedTime":"2026-11-17 14:36:19+00","orderPriceMinTickSize":0.001,"clobTokenIds":"[\"7426\", \"5463\"]","umaResolutionStatus":"resolved"}"#;

    #[test]
    fn open_market_becomes_meta() {
        let g: GammaMarket = serde_json::from_str(OPEN).unwrap();
        let m = g.to_meta().unwrap();
        assert_eq!(m.id, 1_794_927_600);
        assert_eq!((m.up_token.as_str(), m.down_token.as_str()), ("1847", "8127"));
        assert_eq!((m.start_ms, m.end_ms), (1_794_927_600_000, 1_794_927_900_000));
        // Created 23h52m before the period starts.
        assert_eq!(m.start_ms - m.created_ms.unwrap(), 23 * 3_600_000 + 52 * 60_000 + 25_324);
        assert_eq!(m.accepting_ms, Some(1_794_841_669_000));
        assert_eq!(g.tick_bp(), Some(100));
        assert_eq!(g.winner(), None);
        assert!(m.question.contains("10:00AM-10:05AM"));
        assert_eq!(m.resolution_source.as_deref(), Some("https://data.chain.link/streams/btc-usd-twap-60s-streams"));
        // Absent or blank: unknown.
        let blank: GammaMarket = serde_json::from_str(&OPEN.replace("https://data.chain.link/streams/btc-usd-twap-60s-streams", " ")).unwrap();
        assert_eq!(blank.to_meta().unwrap().resolution_source, None);
        assert_eq!(serde_json::from_str::<GammaMarket>(CLOSED).unwrap().source(), None);
    }

    #[test]
    fn closed_market_reports_winner() {
        let g: GammaMarket = serde_json::from_str(CLOSED).unwrap();
        assert_eq!(g.winner(), Some(WIN_UP));
        assert_eq!(g.closed_ms(), Some(1_794_926_179_000));
        assert_eq!(g.tick_bp(), Some(10));
        let down: GammaMarket = serde_json::from_str(&CLOSED.replace(r#"[\"1\", \"0\"]"#, r#"[\"0\", \"1\"]"#)).unwrap();
        assert_eq!(down.winner(), Some(WIN_DOWN));
        // Closed but prices not final yet.
        let pending: GammaMarket = serde_json::from_str(&CLOSED.replace(r#"[\"1\", \"0\"]"#, r#"[\"0.975\", \"0.025\"]"#)).unwrap();
        assert_eq!(pending.winner(), None);
    }

    #[test]
    fn incomplete_markets_are_rejected() {
        for broken in [
            OPEN.replace("btc-updown-5m-1794927600", "eth-updown-5m-1794927600"),
            OPEN.replace(r#""conditionId":"0x71b3","#, ""),
            OPEN.replace(r#"[\"1847\", \"8127\"]"#, r#"[\"1847\"]"#),
            OPEN.replace(r#"[\"Up\", \"Down\"]"#, r#"[\"Yes\", \"No\"]"#),
        ] {
            let g: GammaMarket = serde_json::from_str(&broken).unwrap();
            assert!(g.to_meta().is_none(), "{broken}");
        }
    }
}
