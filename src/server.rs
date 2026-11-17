//! HTTP API and dashboard assets.

use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

use axum::body::Body;
use axum::extract::{Path, Query, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};
use tower_http::compression::CompressionLayer;

use crate::agg::{self, MAX_BUCKETS, Request};
use crate::app::App;
use crate::export;
use crate::fixed::PRICE_SCALE;
use crate::mlog::LogView;
use crate::registry::{MarketMeta, PERIOD_MS, Source};
use crate::timeutil::now_ms;

/// Dashboard files, compiled into the binary: `(name, content, MIME type)`.
const ASSETS: &[(&str, &str, &str)] = &[
    ("index.html", include_str!("../web/index.html"), "text/html; charset=utf-8"),
    ("style.css", include_str!("../web/style.css"), "text/css; charset=utf-8"),
    ("main.js", include_str!("../web/main.js"), "text/javascript; charset=utf-8"),
    ("util.js", include_str!("../web/util.js"), "text/javascript; charset=utf-8"),
    ("api.js", include_str!("../web/api.js"), "text/javascript; charset=utf-8"),
    ("timeline.js", include_str!("../web/timeline.js"), "text/javascript; charset=utf-8"),
    ("panels.js", include_str!("../web/panels.js"), "text/javascript; charset=utf-8"),
];
const CSP: &str = "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'";
/// Smallest bucket the API will compute.
const MIN_BUCKET_MS: i64 = 20;
/// Markets returned by one listing request.
const MAX_LISTING: usize = 3000;

type AppState = State<Arc<App>>;

pub fn router(app: Arc<App>) -> Router {
    Router::new()
        .route("/", get(index))
        .route("/{file}", get(file))
        .route("/api/pulse", get(pulse))
        .route("/api/status", get(status))
        .route("/api/markets", get(markets))
        .route("/api/markets/{id}", get(market))
        .route("/api/markets/{id}/frames", get(frames))
        .route("/api/markets/{id}/export.csv", get(export_csv))
        .layer(CompressionLayer::new())
        .with_state(app)
}

struct ApiError(StatusCode, String);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, Json(json!({ "error": self.1 }))).into_response()
    }
}

fn bad(msg: impl Into<String>) -> ApiError {
    ApiError(StatusCode::BAD_REQUEST, msg.into())
}
fn not_found(id: i64) -> ApiError {
    ApiError(StatusCode::NOT_FOUND, format!("market {id} is not recorded"))
}
fn internal(e: impl std::fmt::Display) -> ApiError {
    ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string())
}

// ---- static assets -----------------------------------------------------------------

/// Serve one of the dashboard files. With `--web-dir` they are read from disk on
/// every request, which makes editing the dashboard a matter of reloading the page.
async fn asset(app: &App, name: &str) -> Response {
    let Some((_, embedded, mime)) = ASSETS.iter().find(|(n, _, _)| *n == name) else {
        return ApiError(StatusCode::NOT_FOUND, format!("no such page: {name}")).into_response();
    };
    let body = match &app.cfg.web_dir {
        Some(dir) => match tokio::fs::read_to_string(dir.join(name)).await {
            Ok(s) => s,
            Err(e) => return ApiError(StatusCode::NOT_FOUND, format!("{name}: {e}")).into_response(),
        },
        None => embedded.to_string(),
    };
    (
        [
            (header::CONTENT_TYPE, HeaderValue::from_static(mime)),
            (header::CACHE_CONTROL, HeaderValue::from_static("no-cache")),
            (header::X_CONTENT_TYPE_OPTIONS, HeaderValue::from_static("nosniff")),
            (header::CONTENT_SECURITY_POLICY, HeaderValue::from_static(CSP)),
            (header::REFERRER_POLICY, HeaderValue::from_static("no-referrer")),
        ],
        body,
    )
        .into_response()
}

async fn index(State(app): AppState) -> Response {
    asset(&app, "index.html").await
}

async fn file(State(app): AppState, Path(name): Path<String>) -> Response {
    asset(&app, &name).await
}

// ---- JSON endpoints ----------------------------------------------------------------

/// Compact description of a market for listings.
fn market_row(m: &MarketMeta) -> Value {
    let s = &m.stats;
    json!({
        "id": m.id,
        "start_ms": m.start_ms,
        "end_ms": m.end_ms,
        "created_ms": m.created_ms,
        "first_ts": m.first_ts,
        "last_ts": m.last_ts,
        "resolved_ms": m.resolved_ms,
        "winner": m.winner,
        "finalized": m.finalized,
        "events": s.events,
        "adds": s.adds,
        "removes": s.removes,
        "fills": s.fills,
        "trades": s.trades,
        "trade_n": s.trade_n,
        "trade_sz": s.trade_sz.map(|v| v as f64 / 1e6),
        "notional": s.notional as f64 / 1e6,
        "gaps": s.gaps,
        "bytes": m.bytes,
    })
}

/// Lightweight heartbeat the dashboard polls every second.
async fn pulse(State(app): AppState) -> Json<Value> {
    let now = now_ms();
    let live_id = now.div_euclid(PERIOD_MS) * 300;
    let hot: Vec<Value> = app
        .reg
        .active()
        .iter()
        .filter(|m| m.start_ms > now - 15 * 60_000 && m.start_ms < now + 15 * 60_000)
        .map(|m| {
            let log = m.log.lock();
            json!({
                "id": m.id,
                "bb": log.best_bid(),
                "ba": log.best_ask(),
                "last_ts": log.last_ts(),
                "events": log.stats.events,
                "trades": log.stats.trades,
                "synced": log.is_synced(),
                "winner": log.resolved().map(|r| crate::registry::winner_name(r.1)),
            })
        })
        .collect();
    let slots = app.feed.slots();
    let live = |s: &crate::feed::SlotStatus| s.connected.load(Relaxed) && now - s.feed.last_rx_ms.load(Relaxed) < 5_000;
    let connected = slots.iter().filter(|s| s.connected.load(Relaxed)).count();
    let last_rx = slots.iter().map(|s| s.feed.last_rx_ms.load(Relaxed)).max().unwrap_or(0);
    // How far behind the exchange the recording is: busy markets are taken from the
    // fastest of the redundant connections.
    let hot_lag = slots.iter().filter(|s| s.hot && live(s)).map(|s| s.feed.lag_smooth_ms.load(Relaxed)).min();
    let lag = hot_lag.or_else(|| slots.iter().filter(|s| live(s)).map(|s| s.feed.lag_smooth_ms.load(Relaxed)).max());
    Json(json!({
        "now": now,
        "rev": app.reg.rev(),
        "live_id": live_id,
        "live_known": app.reg.knows(live_id),
        "btc": app.btc.latest().filter(|t| now - t.0 < 30_000).map(|t| json!([t.0, t.1])),
        "hot": hot,
        "feed": {
            "connected": connected,
            "shards": slots.len(),
            "last_rx_ms": last_rx,
            "lag_ms": lag,
            "fps": app.frames_per_sec.load(Relaxed),
        },
        "active": app.reg.active_count(),
        "archived": app.reg.archived_count(),
    }))
}

/// Detailed health and configuration, for the diagnostics panel.
async fn status(State(app): AppState) -> Json<Value> {
    let now = now_ms();
    let shards: Vec<Value> = app
        .feed
        .slots()
        .iter()
        .map(|s| {
            json!({
                "hot": s.hot,
                "connected": s.connected.load(Relaxed),
                "connected_since_ms": s.connected_since_ms.load(Relaxed),
                "connects": s.connects.load(Relaxed),
                "disconnects": s.disconnects.load(Relaxed),
                "replaced": s.rerolls.load(Relaxed),
                "tokens": s.subscribed_tokens.load(Relaxed),
                "frames": s.feed.frames.load(Relaxed),
                "bytes": s.feed.bytes.load(Relaxed),
                "price_changes": s.feed.price_changes.load(Relaxed),
                "books": s.feed.books.load(Relaxed),
                "trades": s.feed.trades.load(Relaxed),
                "parse_errors": s.feed.parse_errors.load(Relaxed),
                "unknown_market": s.feed.unknown_market.load(Relaxed),
                "last_rx_ms": s.feed.last_rx_ms.load(Relaxed),
                "lag_ms": s.feed.lag_ms.load(Relaxed),
                "lag_smooth_ms": s.feed.lag_smooth_ms.load(Relaxed),
                "last_error": s.last_error.lock().clone(),
            })
        })
        .collect();
    let job = |j: &crate::app::JobStatus| json!({"last_ok_ms": j.last_ok_ms.load(Relaxed), "errors": j.errors.load(Relaxed), "last_error": j.last_error.lock().clone()});
    Json(json!({
        "version": env!("CARGO_PKG_VERSION"),
        "now": now,
        "started_ms": app.started_ms,
        "config": {
            "port": app.cfg.port,
            "retention_days": app.cfg.retention_days,
            "shards": app.cfg.shards,
            "hot": app.cfg.hot,
            "btc": !app.cfg.no_btc,
        },
        "markets": {"active": app.reg.active_count(), "archived": app.reg.archived_count(), "span": app.reg.span()},
        "shards": shards,
        "frames_per_sec": app.frames_per_sec.load(Relaxed),
        "btc": {
            "connected": app.btc.connected.load(Relaxed),
            "connects": app.btc.connects.load(Relaxed),
            "last_rx_ms": app.btc.last_rx_ms.load(Relaxed),
            "ticks": app.btc.len(),
            "latest": app.btc.latest(),
        },
        "discovery": job(&app.discovery),
        "writer": job(&app.writer),
        "bytes_written": app.bytes_written.load(Relaxed),
        "disk_bytes": app.disk_bytes.load(Relaxed),
    }))
}

#[derive(Deserialize)]
struct ListQ {
    from: Option<i64>,
    to: Option<i64>,
}

/// Markets whose period starts in `[from, to)` (ms). Defaults to the last 12 hours
/// plus everything upcoming.
async fn markets(State(app): AppState, Query(q): Query<ListQ>) -> Result<Json<Value>, ApiError> {
    let now = now_ms();
    let from = q.from.unwrap_or(now - 12 * 3_600_000);
    let to = q.to.unwrap_or(now + 26 * 3_600_000);
    if to <= from {
        return Err(bad("`to` must be after `from`"));
    }
    if (to - from) / PERIOD_MS > MAX_LISTING as i64 {
        return Err(bad(format!("range too long: at most {MAX_LISTING} periods per request")));
    }
    let rows: Vec<Value> = app.reg.metas(from, to).iter().map(market_row).collect();
    Ok(Json(json!({"now": now, "rev": app.reg.rev(), "span": app.reg.span(), "from": from, "to": to, "markets": rows})))
}

async fn market(State(app): AppState, Path(id): Path<i64>) -> Result<Json<Value>, ApiError> {
    let meta = app.reg.meta(id).ok_or_else(|| not_found(id))?;
    let mut v = serde_json::to_value(&meta).map_err(internal)?;
    if let Some(o) = v.as_object_mut() {
        o.insert("btc_open".into(), json!(app.btc.at(meta.start_ms)));
        o.insert("btc_close".into(), json!(app.btc.at(meta.end_ms).filter(|_| now_ms() >= meta.end_ms)));
        if let Some(m) = app.reg.get_active(id) {
            // How the market is being received: its connections and the merge counters.
            let arb = m.arb.lock();
            let st = arb.stats;
            o.insert(
                "feed".into(),
                json!({
                    "connections": arb.sources().iter().map(|(slot, aligned)| json!({"id": slot, "in_step": aligned})).collect::<Vec<_>>(),
                    "duplicates": st.duplicates,
                    "joined_behind": st.joined_behind,
                    "joined_ahead": st.joined_ahead,
                    "takeovers": st.takeovers,
                    "diverged": st.diverged,
                    "overflowed": st.overflowed,
                }),
            );
        }
    }
    Ok(Json(v))
}

// ---- frames ------------------------------------------------------------------------

#[derive(Deserialize)]
struct FramesQ {
    /// Start of the first bucket, ms.
    t0: i64,
    /// End of the range, ms (exclusive).
    t1: i64,
    /// Bucket width, ms.
    bucket: i64,
    /// Only return buckets from the one containing this time onwards.
    since: Option<i64>,
}

struct Range {
    start: i64,
    bucket: i64,
    n: usize,
    /// Index of the first returned bucket within the full range.
    offset: usize,
    total: usize,
}

fn parse_range(q: &FramesQ) -> Result<Range, ApiError> {
    if q.bucket < MIN_BUCKET_MS {
        return Err(bad(format!("bucket must be at least {MIN_BUCKET_MS} ms")));
    }
    if q.t1 <= q.t0 {
        return Err(bad("t1 must be after t0"));
    }
    let span = q.t1.checked_sub(q.t0).ok_or_else(|| bad("range overflow"))?;
    let total = ((span + q.bucket - 1) / q.bucket) as usize;
    if total > MAX_BUCKETS {
        return Err(bad(format!("too many buckets ({total}); at most {MAX_BUCKETS} per request")));
    }
    let offset = q.since.map_or(0, |s| ((s - q.t0).max(0) / q.bucket) as usize).min(total);
    Ok(Range { start: q.t0 + offset as i64 * q.bucket, bucket: q.bucket, n: total - offset, offset, total })
}

/// A market's log, the time up to which it has data, and its metadata.
fn open_market(app: &App, id: i64) -> Result<(Arc<LogView>, i64, MarketMeta), ApiError> {
    match app.reg.find(id).ok_or_else(|| not_found(id))? {
        Source::Live(m) => {
            let view = Arc::new(m.log.lock().view());
            Ok((view, now_ms(), m.meta()))
        }
        Source::Archived(meta) => Ok((app.archived_view(id).map_err(internal)?, i64::MAX, *meta)),
    }
}

/// Bucketed order-book statistics in the binary frame format (see `agg::Frames::encode`).
async fn frames(State(app): AppState, Path(id): Path<i64>, Query(q): Query<FramesQ>) -> Result<Response, ApiError> {
    let range = parse_range(&q)?;
    if app.reg.find(id).is_none() {
        return Err(not_found(id));
    }
    let _slot = app.agg_slots.acquire().await.map_err(internal)?;
    let app2 = app.clone();
    let bytes = tokio::task::spawn_blocking(move || -> Result<Vec<u8>, ApiError> {
        let app = app2;
        let (view, limit, meta) = open_market(&app, id)?;
        let f = agg::aggregate(&view, &Request { t0: range.start, bucket: range.bucket, n: range.n, limit_ts: limit });
        let btc = app.btc.series(f.t0, f.bucket, f.n);
        let now = now_ms();
        let extra = json!({
            "id": id,
            "now": now,
            "offset": range.offset,
            "total": range.total,
            "live": !meta.finalized,
            "synced": view.started && view.open_gap.is_none(),
            "meta": market_row(&meta),
            "question": meta.question,
            "slug": meta.slug,
            "btc_open": app.btc.at(meta.start_ms),
            "btc_close": app.btc.at(meta.end_ms).filter(|_| now >= meta.end_ms),
            "price_scale": PRICE_SCALE,
        });
        Ok(f.encode(extra, btc.as_deref()))
    })
    .await
    .map_err(internal)??;
    Ok((
        [
            (header::CONTENT_TYPE, HeaderValue::from_static("application/octet-stream")),
            (header::CACHE_CONTROL, HeaderValue::from_static("no-store")),
        ],
        bytes,
    )
        .into_response())
}

// ---- CSV export --------------------------------------------------------------------

#[derive(Deserialize)]
struct ExportQ {
    /// `events` (default), `levels` or `summary`.
    kind: Option<String>,
    t0: Option<i64>,
    t1: Option<i64>,
    bucket: Option<i64>,
}

async fn export_csv(State(app): AppState, Path(id): Path<i64>, Query(q): Query<ExportQ>) -> Result<Response, ApiError> {
    let meta = app.reg.meta(id).ok_or_else(|| not_found(id))?;
    let kind = q.kind.as_deref().unwrap_or("events").to_string();
    let range = match kind.as_str() {
        "events" => None,
        "levels" | "summary" => {
            let (Some(t0), Some(t1), Some(bucket)) = (q.t0, q.t1, q.bucket) else {
                return Err(bad("t0, t1 and bucket are required for this export"));
            };
            Some(parse_range(&FramesQ { t0, t1, bucket, since: None })?)
        }
        other => return Err(bad(format!("unknown export kind `{other}`"))),
    };
    let slot = app.agg_slots.clone().acquire_owned().await.map_err(internal)?;
    let (tx, rx) = tokio::sync::mpsc::channel::<Vec<u8>>(4);
    let app2 = app.clone();
    let kind2 = kind.clone();
    tokio::task::spawn_blocking(move || {
        let _slot = slot;
        let app = app2;
        let Ok((view, limit, _)) = open_market(&app, id) else { return };
        let emit = |chunk: Vec<u8>| tx.blocking_send(chunk).is_ok();
        match range {
            None => export::events_csv(&view, emit),
            Some(r) => {
                let f = agg::aggregate(&view, &Request { t0: r.start, bucket: r.bucket, n: r.n, limit_ts: limit });
                if kind2 == "levels" {
                    export::levels_csv(&f, emit);
                } else {
                    let btc = app.btc.series(f.t0, f.bucket, f.n);
                    export::summary_csv(&f, btc.as_deref(), emit);
                }
            }
        }
    });
    let stream = futures_util::stream::unfold(rx, |mut rx| async move { rx.recv().await.map(|chunk| (Ok::<_, Infallible>(chunk), rx)) });
    let name = format!("attachment; filename=\"{}-{kind}.csv\"", meta.slug);
    Response::builder()
        .header(header::CONTENT_TYPE, "text/csv; charset=utf-8")
        .header(header::CONTENT_DISPOSITION, name)
        .header(header::CACHE_CONTROL, "no-store")
        .body(Body::from_stream(stream))
        .map_err(internal)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::testutil::{ID, app, meta, trade_a_little};
    use crate::event::WIN_UP;
    use crate::store::testutil::TempDir;
    use axum::http::{HeaderMap, Request};
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    async fn get(app: &Arc<App>, uri: &str) -> (StatusCode, HeaderMap, Vec<u8>) {
        let resp = router(app.clone()).oneshot(Request::get(uri).body(Body::empty()).unwrap()).await.unwrap();
        let (status, headers) = (resp.status(), resp.headers().clone());
        let body = resp.into_body().collect().await.unwrap().to_bytes().to_vec();
        (status, headers, body)
    }

    async fn json(app: &Arc<App>, uri: &str) -> (StatusCode, Value) {
        let (status, _, body) = get(app, uri).await;
        (status, serde_json::from_slice(&body).unwrap_or(Value::Null))
    }

    /// Split a frames response into its JSON header and the 4-byte values after it.
    fn decode(body: &[u8]) -> (Value, Vec<f32>) {
        let hl = u32::from_le_bytes(body[..4].try_into().unwrap()) as usize;
        let h: Value = serde_json::from_slice(&body[4..4 + hl]).unwrap();
        let vals = body[4 + hl..].as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
        (h, vals)
    }

    /// One live market (ID + 300) and one finished, archived market (ID).
    fn fixture(tmp: &TempDir) -> Arc<App> {
        let a = app(&tmp.0, &[]);
        a.add_markets(vec![(meta(ID), Some(100)), (meta(ID + 300), None)]);
        trade_a_little(&a, ID, ID * 1000);
        trade_a_little(&a, ID + 300, crate::timeutil::now_ms() - 30_000);
        a.reg.get_active(ID).unwrap().log.lock().on_resolved(ID * 1000 + 440_000, WIN_UP);
        a.flush();
        Arc::new(a)
    }

    #[tokio::test]
    async fn dashboard_files_are_served_and_nothing_else() {
        let tmp = TempDir::new("http-static");
        let a = fixture(&tmp);
        let (status, headers, body) = get(&a, "/").await;
        assert_eq!(status, StatusCode::OK);
        assert!(headers[header::CONTENT_TYPE].to_str().unwrap().starts_with("text/html"));
        assert!(headers.contains_key(header::CONTENT_SECURITY_POLICY));
        assert!(String::from_utf8(body).unwrap().contains("<script type=\"module\" src=\"main.js\">"));
        for (name, _, mime) in ASSETS {
            let (status, headers, body) = get(&a, &format!("/{name}")).await;
            assert_eq!(status, StatusCode::OK, "{name}");
            assert_eq!(headers[header::CONTENT_TYPE].to_str().unwrap(), *mime);
            assert!(!body.is_empty());
        }
        // Every module the page imports must be among the served files.
        for (name, src, _) in ASSETS.iter().filter(|(n, _, _)| n.ends_with(".js")) {
            for import in src.lines().filter(|l| l.contains(" from './")) {
                let file = import.split("'./").nth(1).unwrap().split('\'').next().unwrap();
                assert!(ASSETS.iter().any(|(n, _, _)| *n == file), "{name} imports {file}, which is not served");
            }
        }
        for uri in ["/nope.js", "/..%2FCargo.toml", "/%2e%2e/%2e%2e/etc/passwd", "/api/nope"] {
            assert_eq!(get(&a, uri).await.0, StatusCode::NOT_FOUND, "{uri}");
        }
    }

    #[tokio::test]
    async fn markets_are_listed_and_described() {
        let tmp = TempDir::new("http-list");
        let a = fixture(&tmp);
        let (from, to) = (ID * 1000, (ID + 600) * 1000);
        let (status, v) = json(&a, &format!("/api/markets?from={from}&to={to}")).await;
        assert_eq!(status, StatusCode::OK);
        let rows = v["markets"].as_array().unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!((rows[0]["id"].as_i64(), rows[0]["finalized"].as_bool(), rows[0]["winner"].as_str()), (Some(ID), Some(true), Some("Up")));
        assert_eq!((rows[1]["id"].as_i64(), rows[1]["finalized"].as_bool()), (Some(ID + 300), Some(false)));
        assert_eq!(rows[0]["trades"], 1);
        assert_eq!(rows[0]["trade_sz"], json!([10.0, 0.0, 0.0, 0.0]));
        assert_eq!(rows[0]["notional"], 5.1);
        // The range is half-open on the period start.
        let (_, v) = json(&a, &format!("/api/markets?from={from}&to={}", from + 1)).await;
        assert_eq!(v["markets"].as_array().unwrap().len(), 1);
        assert_eq!(json(&a, "/api/markets?from=5&to=5").await.0, StatusCode::BAD_REQUEST);
        assert_eq!(json(&a, "/api/markets?from=0&to=99999999999999").await.0, StatusCode::BAD_REQUEST);

        let (status, v) = json(&a, &format!("/api/markets/{ID}")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(v["question"], "Bitcoin Up or Down?");
        assert_eq!(v["stats"]["adds"], 1);
        let (status, v) = json(&a, "/api/markets/42").await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert!(v["error"].as_str().unwrap().contains("42"));
        assert_eq!(get(&a, "/api/markets/not-a-number").await.0, StatusCode::BAD_REQUEST);

        let (status, v) = json(&a, "/api/pulse").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!((v["active"].as_i64(), v["archived"].as_i64()), (Some(1), Some(1)));
        let (status, v) = json(&a, "/api/status").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(v["markets"]["active"], 1);
        // Credentials never leave the process.
        let text = v.to_string().to_lowercase();
        assert!(!text.contains("private") && !text.contains("wallet") && !text.contains("relayer"));
    }

    #[tokio::test]
    async fn frames_for_archived_and_live_markets() {
        let tmp = TempDir::new("http-frames");
        let a = fixture(&tmp);
        let t0 = ID * 1000;
        // Archived: read back from the compressed log; all requested buckets exist.
        let (status, headers, body) = get(&a, &format!("/api/markets/{ID}/frames?t0={t0}&t1={}&bucket=1000", t0 + 5_000)).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers[header::CONTENT_TYPE], "application/octet-stream");
        let (h, vals) = decode(&body);
        assert_eq!((h["n"].as_i64(), h["offset"].as_i64(), h["total"].as_i64(), h["live"].as_bool()), (Some(5), Some(0), Some(5), Some(false)));
        assert_eq!(h["meta"]["winner"], "Up");
        assert_eq!(h["tracks"], json!([[0, 4900, 1], [1, 5100, 1]]));
        assert_eq!(h["ntrades"], 1);
        let fields = h["fields"].as_array().unwrap();
        let col = |name: &str| fields.iter().position(|f| f == name).unwrap() * 5;
        assert_eq!(vals[col("bb")], 0.49);
        assert_eq!(vals[col("bid_sz")], 130.0);
        assert_eq!(vals[col("ub_n")], 1.0);
        assert_eq!(vals.len(), fields.len() * 5 + 2 * 8 * 5 + 4);

        // A tail request returns only the buckets from `since` on.
        let (_, _, body) = get(&a, &format!("/api/markets/{ID}/frames?t0={t0}&t1={}&bucket=1000&since={}", t0 + 5_000, t0 + 3_500)).await;
        let (h, _) = decode(&body);
        assert_eq!((h["n"].as_i64(), h["offset"].as_i64(), h["t0"].as_i64()), (Some(2), Some(3), Some(t0 + 3_000)));

        // Live: buckets stop at "now".
        let now = crate::timeutil::now_ms();
        let start = now - 60_000;
        let (_, _, body) = get(&a, &format!("/api/markets/{}/frames?t0={start}&t1={}&bucket=1000", ID + 300, start + 600_000)).await;
        let (h, _) = decode(&body);
        assert_eq!(h["live"], true);
        assert_eq!(h["total"], 600);
        let n = h["n"].as_i64().unwrap();
        assert!((60..=62).contains(&n), "one bucket per second up to now, got {n}");

        for (uri, status) in [
            ("/api/markets/42/frames?t0=0&t1=1000&bucket=1000".to_string(), StatusCode::NOT_FOUND),
            (format!("/api/markets/{ID}/frames?t0={t0}&t1={}&bucket=5", t0 + 1000), StatusCode::BAD_REQUEST),
            (format!("/api/markets/{ID}/frames?t0={t0}&t1={t0}&bucket=1000"), StatusCode::BAD_REQUEST),
            (format!("/api/markets/{ID}/frames?t0={t0}&t1={}&bucket=20", t0 + 3_600_000), StatusCode::BAD_REQUEST),
            (format!("/api/markets/{ID}/frames?t0={t0}&bucket=1000"), StatusCode::BAD_REQUEST),
            (format!("/api/markets/{ID}/frames?t0=-9223372036854775808&t1=9223372036854775807&bucket=1000"), StatusCode::BAD_REQUEST),
        ] {
            assert_eq!(get(&a, &uri).await.0, status, "{uri}");
        }
    }

    #[tokio::test]
    async fn csv_exports() {
        let tmp = TempDir::new("http-csv");
        let a = fixture(&tmp);
        let t0 = ID * 1000;
        let (status, headers, body) = get(&a, &format!("/api/markets/{ID}/export.csv")).await;
        assert_eq!(status, StatusCode::OK);
        assert!(headers[header::CONTENT_TYPE].to_str().unwrap().starts_with("text/csv"));
        assert_eq!(headers[header::CONTENT_DISPOSITION], format!("attachment; filename=\"btc-updown-5m-{ID}-events.csv\""));
        let text = String::from_utf8(body).unwrap();
        assert!(text.starts_with("time_utc,ts_ms,type,"));
        assert!(text.contains(",trade,UP,buy,0.51,10,,matched,,"));
        assert!(text.trim_end().ends_with(",resolved,,,,,,Up,,market resolved"));

        let q = format!("t0={t0}&t1={}&bucket=1000", t0 + 2_000);
        let (status, _, body) = get(&a, &format!("/api/markets/{ID}/export.csv?kind=levels&{q}")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(String::from_utf8(body).unwrap().lines().count(), 1 + 2 * 2 * 2);
        let (status, _, body) = get(&a, &format!("/api/markets/{ID}/export.csv?kind=summary&{q}")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(String::from_utf8(body).unwrap().lines().count(), 3);

        assert_eq!(get(&a, &format!("/api/markets/{ID}/export.csv?kind=levels")).await.0, StatusCode::BAD_REQUEST);
        assert_eq!(get(&a, &format!("/api/markets/{ID}/export.csv?kind=everything")).await.0, StatusCode::BAD_REQUEST);
        assert_eq!(get(&a, "/api/markets/42/export.csv").await.0, StatusCode::NOT_FOUND);
    }
}
