//! polybot: records the order books of Polymarket's BTC 5-minute Up/Down markets
//! from creation to settlement and serves a dashboard to analyse them.

mod agg;
mod app;
mod arb;
mod book;
mod btc;
mod config;
mod devtools;
mod event;
mod export;
mod feed;
mod fixed;
mod gamma;
mod ingest;
mod mlog;
mod registry;
mod server;
mod store;
mod timeutil;

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result};
use clap::Parser;
use tokio::sync::{mpsc, watch};

use crate::app::App;
use crate::btc::Ticks;
use crate::config::{Config, Credentials};
use crate::feed::Feed;
use crate::registry::Registry;
use crate::store::Store;

fn main() -> Result<()> {
    // Developer tools: replay recorded websocket traffic offline.
    let args: Vec<String> = std::env::args().collect();
    if args.len() == 3 && args[1] == "dev-replay" {
        return devtools::replay_capture(&args[2]);
    }
    if args.len() == 8 && args[1] == "dev-frames" {
        return devtools::frames_capture(&args[2], args[3].parse()?, args[4].parse()?, args[5].parse()?, args[6].parse()?, &args[7]);
    }

    // `.env` is optional; real environment variables take precedence over it.
    let dotenv = dotenvy::dotenv();
    let cfg = Config::parse();
    let level = cfg.log_level.parse::<tracing::Level>().unwrap_or(tracing::Level::INFO);
    tracing_subscriber::fmt().with_max_level(level).with_target(false).init();
    if let Err(e) = &dotenv
        && !e.not_found() {
            tracing::warn!("could not read .env: {e}");
        }
    // Both HTTP clients share one TLS stack; pick its crypto backend explicitly.
    let _ = rustls::crypto::ring::default_provider().install_default();

    tokio::runtime::Builder::new_multi_thread().enable_all().build().context("starting async runtime")?.block_on(run(cfg))
}

async fn run(cfg: Config) -> Result<()> {
    tracing::info!("polybot {} starting", env!("CARGO_PKG_VERSION"));
    let creds = Credentials::from_env();
    tracing::info!("credentials in environment: {} (not needed for recording; unused)", creds.summary());
    for p in creds.problems() {
        tracing::warn!("{p}");
    }

    let store = Arc::new(Store::open(&cfg.data_dir)?);
    let reg = Arc::new(Registry::new(cfg.shards as usize));
    let btc = Arc::new(Ticks::new((!cfg.no_btc).then(|| store.btc_dir())));
    let twap = Arc::new(Ticks::new((!cfg.no_btc).then(|| store.twap_dir())));
    btc.load_recent(timeutil::now_ms());
    twap.load_recent(timeutil::now_ms());

    // Bind first: a busy port should fail fast, before any recording starts.
    let addr = SocketAddr::new(cfg.bind, cfg.port);
    let listener = tokio::net::TcpListener::bind(addr).await.with_context(|| format!("cannot listen on {addr}"))?;

    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let (new_tx, new_rx) = mpsc::unbounded_channel();

    // Markets left open by a previous run must be registered before the feed starts,
    // so the first connection already subscribes to them.
    let pre = App::new(cfg.clone(), reg.clone(), store.clone(), btc.clone(), twap.clone(), Feed::idle())?;
    pre.recover()?;
    drop(pre);

    let (feed, mut tasks) = Feed::start(cfg.clob_ws_url.clone(), reg.clone(), cfg.hot as usize, new_tx, shutdown_rx.clone());
    let app = Arc::new(App::new(cfg.clone(), reg, store, btc.clone(), twap.clone(), feed)?);

    tasks.push(tokio::spawn(app::discovery_loop(app.clone(), new_rx, shutdown_rx.clone())));
    tasks.push(tokio::spawn(app::rate_loop(app.clone(), shutdown_rx.clone())));
    if !cfg.no_btc {
        // One connection per stream: the topics are deprecated, and losing one of them
        // must not take the other down. The TWAP decides the markets and is received
        // twice, so that a tick one connection loses is not missing at a period boundary.
        tasks.push(tokio::spawn(btc::run(&btc::SPOT, btc, shutdown_rx.clone())));
        tasks.push(tokio::spawn(btc::run(&btc::TWAP, twap.clone(), shutdown_rx.clone())));
        tasks.push(tokio::spawn(btc::run(&btc::TWAP_SPARE, twap, shutdown_rx.clone())));
    }
    let stop_writer = Arc::new(AtomicBool::new(false));
    let writer = {
        let (app, stop) = (app.clone(), stop_writer.clone());
        std::thread::Builder::new().name("writer".into()).spawn(move || app::writer_loop(app, stop))?
    };

    let retention = if cfg.retention_days == 0 { "kept forever".to_string() } else { format!("kept {} days", cfg.retention_days) };
    tracing::info!("recording to {} ({retention})", cfg.data_dir.display());
    tracing::info!("dashboard: http://{}:{}/", if cfg.bind.is_unspecified() { "<this-host>".to_string() } else { cfg.bind.to_string() }, cfg.port);

    let mut http_shutdown = shutdown_rx.clone();
    let http = tokio::spawn(async move {
        axum::serve(listener, server::router(app))
            .with_graceful_shutdown(async move {
                let _ = http_shutdown.changed().await;
            })
            .await
    });

    wait_for_signal().await;
    tracing::info!("shutting down: flushing recordings");
    let _ = shutdown_tx.send(true);
    for t in tasks {
        let _ = tokio::time::timeout(std::time::Duration::from_secs(5), t).await;
    }
    let _ = tokio::time::timeout(std::time::Duration::from_secs(5), http).await;
    stop_writer.store(true, Ordering::Relaxed);
    let _ = tokio::task::spawn_blocking(move || writer.join()).await;
    tracing::info!("stopped");
    Ok(())
}

async fn wait_for_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        match signal(SignalKind::terminate()) {
            Ok(mut term) => {
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => {}
                    _ = term.recv() => {}
                }
            }
            Err(_) => {
                let _ = tokio::signal::ctrl_c().await;
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}
