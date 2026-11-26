//! Command-line options and credentials.

use std::fmt;
use std::net::IpAddr;
use std::path::PathBuf;

use clap::Parser;

/// Records the order books of Polymarket's BTC 5-minute Up/Down markets and serves a
/// dashboard for analysing them.
#[derive(Parser, Debug, Clone)]
#[command(name = "polybot", version, about)]
pub struct Config {
    /// Port the dashboard is served on.
    #[arg(short, long, env = "POLYBOT_PORT", default_value_t = 8080)]
    pub port: u16,

    /// Address to listen on. Use 127.0.0.1 to keep the dashboard local.
    #[arg(long, env = "POLYBOT_BIND", default_value = "0.0.0.0")]
    pub bind: IpAddr,

    /// Directory for recorded data.
    #[arg(long, env = "POLYBOT_DATA_DIR", default_value = "data")]
    pub data_dir: PathBuf,

    /// Delete recordings older than this many days (0 = keep everything).
    #[arg(long, env = "POLYBOT_RETENTION_DAYS", default_value_t = 30)]
    pub retention_days: u32,

    /// Feed connections shared by the quiet markets.
    #[arg(long, env = "POLYBOT_SHARDS", default_value_t = 2, value_parser = clap::value_parser!(u8).range(1..=16))]
    pub shards: u8,

    /// Redundant feed connections for the markets around their period (0 = none).
    /// With two or more, a slow or dropped connection costs no data.
    #[arg(long, env = "POLYBOT_HOT", default_value_t = 2, value_parser = clap::value_parser!(u8).range(0..=4))]
    pub hot: u8,

    /// Do not record the BTC/USD reference prices (spot and TWAP).
    #[arg(long, env = "POLYBOT_NO_BTC")]
    pub no_btc: bool,

    /// Log level: error, warn, info, debug or trace.
    #[arg(long, env = "POLYBOT_LOG", default_value = "info")]
    pub log_level: String,

    /// Serve dashboard files from this directory instead of the built-in copy.
    #[arg(long, env = "POLYBOT_WEB_DIR", hide = true)]
    pub web_dir: Option<PathBuf>,

    #[arg(long, env = "POLYBOT_GAMMA_URL", default_value = crate::gamma::GAMMA_URL, hide = true)]
    pub gamma_url: String,

    #[arg(long, env = "POLYBOT_CLOB_WS_URL", default_value = crate::feed::CLOB_WS_URL, hide = true)]
    pub clob_ws_url: String,
}

/// Polymarket account credentials from the environment (`.env`).
///
/// The recorder and dashboard only read public market data and never use them; they
/// are loaded and sanity-checked so a later trading component finds them in place.
/// Values are never logged or exposed over HTTP.
#[derive(Clone, Default)]
pub struct Credentials {
    pub wallet_address: Option<String>,
    pub private_key: Option<String>,
    pub relayer_api_key: Option<String>,
    pub relayer_api_key_address: Option<String>,
}

impl Credentials {
    pub fn from_env() -> Credentials {
        let get = |k: &str| std::env::var(k).ok().map(|v| v.trim().to_string()).filter(|v| !v.is_empty());
        Credentials {
            wallet_address: get("POLYMARKET_WALLET_ADDRESS"),
            private_key: get("POLYMARKET_PRIVATE_KEY"),
            relayer_api_key: get("POLYMARKET_RELAYER_API_KEY"),
            relayer_api_key_address: get("POLYMARKET_RELAYER_API_KEY_ADDRESS"),
        }
    }

    /// Problems with the supplied values, described without revealing them.
    pub fn problems(&self) -> Vec<String> {
        let mut out = Vec::new();
        for (name, v) in [
            ("POLYMARKET_WALLET_ADDRESS", &self.wallet_address),
            ("POLYMARKET_RELAYER_API_KEY_ADDRESS", &self.relayer_api_key_address),
        ] {
            if let Some(v) = v
                && !is_hex(v, 40) {
                    out.push(format!("{name} is not a 0x-prefixed 20-byte address"));
                }
        }
        if let Some(k) = &self.private_key
            && !is_hex(k, 64) {
                out.push("POLYMARKET_PRIVATE_KEY is not a 32-byte hex key".to_string());
            }
        out
    }

    /// Which credentials are present, e.g. `wallet, private key`.
    pub fn summary(&self) -> String {
        let have: Vec<&str> = [
            ("wallet", self.wallet_address.is_some()),
            ("private key", self.private_key.is_some()),
            ("relayer key", self.relayer_api_key.is_some()),
            ("relayer key address", self.relayer_api_key_address.is_some()),
        ]
        .iter()
        .filter(|(_, present)| *present)
        .map(|(name, _)| *name)
        .collect();
        if have.is_empty() { "none".to_string() } else { have.join(", ") }
    }
}

/// Never print secrets, even through `{:?}`.
impl fmt::Debug for Credentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Credentials({})", self.summary())
    }
}

/// `0x`-optional hex string of exactly `digits` hex digits.
fn is_hex(s: &str, digits: usize) -> bool {
    let h = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")).unwrap_or(s);
    h.len() == digits && h.bytes().all(|b| b.is_ascii_hexdigit())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_and_port_flag() {
        let c = Config::try_parse_from(["polybot"]).unwrap();
        assert_eq!((c.port, c.shards, c.hot, c.retention_days), (8080, 2, 2, 30));
        assert_eq!(c.bind.to_string(), "0.0.0.0");
        let c = Config::try_parse_from(["polybot", "--port", "9123", "--bind", "127.0.0.1", "--retention-days", "0"]).unwrap();
        assert_eq!((c.port, c.retention_days), (9123, 0));
        assert!(c.bind.is_loopback());
        assert_eq!(Config::try_parse_from(["polybot", "-p", "81"]).unwrap().port, 81);
        assert!(Config::try_parse_from(["polybot", "--port", "70000"]).is_err());
        assert!(Config::try_parse_from(["polybot", "--shards", "0"]).is_err());
        assert!(Config::try_parse_from(["polybot", "--hot", "5"]).is_err());
        assert_eq!(Config::try_parse_from(["polybot", "--hot", "0"]).unwrap().hot, 0);
    }

    #[test]
    fn credentials_are_validated_but_never_printed() {
        let c = Credentials {
            wallet_address: Some("0x52908400098527886E0F7030069857D2E4169EE7".into()),
            private_key: Some("4c0883a69102937d6231471b5dbb6204fe5129617082792ae468d01a3f362318".into()),
            relayer_api_key: Some("rk_live_secret".into()),
            relayer_api_key_address: None,
        };
        assert!(c.problems().is_empty());
        assert_eq!(c.summary(), "wallet, private key, relayer key");
        let dbg = format!("{c:?}");
        assert!(!dbg.contains("4c0883") && !dbg.contains("rk_live") && !dbg.contains("52908400"), "{dbg}");

        let bad = Credentials {
            wallet_address: Some("0x1234".into()),
            private_key: Some("not-a-key".into()),
            relayer_api_key: None,
            relayer_api_key_address: Some("52908400098527886E0F7030069857D2E4169EEZ".into()),
        };
        let problems = bad.problems();
        assert_eq!(problems.len(), 3);
        assert!(problems.iter().all(|p| !p.contains("1234") && !p.contains("not-a-key")));
        assert_eq!(Credentials::default().summary(), "none");
    }
}
