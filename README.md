# polybot

Records the order books of Polymarket's **BTC 5-minute Up / Down** markets
(polymarket.com) from the moment each market is created — about 24 hours before its
period — until it is settled, and serves a dashboard for analysing them: how many
orders rest at every price, for Up and Down, buys and sells, at every moment.

One Rust binary: recorder, storage and dashboard server.

## Run

```sh
cargo build --release
cp .env.example .env                  # optional, see "Credentials"
./target/release/polybot --port 8080
```

Open `http://<host>:8080/`. The recorder starts immediately; a market's history is
complete once the bot has been running since that market was created, so the "24 hours
before" side of the dashboard fills in over the first day.

Requirements: a Rust toolchain (1.88 or newer) and a C compiler (for the TLS library).
No database and no other services.

| Option | Default | |
|---|---|---|
| `-p`, `--port` | `8080` | Port of the dashboard |
| `--bind` | `0.0.0.0` | Listen address; `127.0.0.1` keeps the dashboard local |
| `--data-dir` | `data` | Where recordings are stored |
| `--retention-days` | `30` | Delete recordings older than this; `0` keeps everything |
| `--hot` | `2` | Redundant feed connections for the markets around their period |
| `--shards` | `2` | Feed connections shared by the quiet markets |
| `--no-btc` | | Do not record the BTC / USD reference price |
| `--log-level` | `info` | `error`, `warn`, `info`, `debug`, `trace` |

Every option can also be set in the environment or in `.env` (see `.env.example`).
Stop with Ctrl-C or SIGTERM: pending data is flushed first. On restart the bot
continues the recordings it finds. Where something happened while it was away, that
time is marked as a gap (shaded on the timeline); a market whose book provably did not
change in the meantime continues without one.

The dashboard has no login. Anyone who can reach the port can see it; it only shows
public market data, but bind to `127.0.0.1` or firewall the port if that matters.

## What is recorded

For every market, in order and with the exchange's millisecond timestamps:

* every change to the order book (the new size resting at a price),
* every trade (token, taker side, price, size),
* tick-size changes, the resolution, and any interval the recorder could not observe.

Polymarket keeps Up and Down in **one** book: a buy order for Up at 40¢ is the same
order as a sell order for Down at 60¢. Only the Up book is stored; the Down book is its
mirror image and is derived on the fly.

### Orders, not just shares

Polymarket publishes the number of *shares* resting at each price, never the individual
orders. polybot reconstructs the orders from the sequence of changes:

* a size increase is a new order of exactly that size — **placed**;
* a decrease that coincides with a trade at that price is a **fill**;
* any other decrease is a **cancel**, and if it equals the size of a known order, that
  order is the one removed; otherwise the oldest orders are reduced first.

On live markets about 98% of removals match a known order exactly (the dashboard shows
the figure for every period). Liquidity that was already resting when recording began
is counted as one order per price until it has turned over, so order counts are a lower
bound for markets the bot did not see from their creation. Share counts are exact.

### Reliability

The exchange does not deliver equally fast on every connection: one can be seconds
behind another, and a connection that falls too far behind is dropped by the server
together with everything it had not delivered. The markets around their period (from 3
minutes before it until settlement) are therefore received on `--hot` connections at
once and merged update by update — each update is taken from whichever connection
delivers it first, exactly once and in order. A connection that stays behind while
another keeps up is replaced automatically.

Each connection that carries the live market receives roughly 40 GB per day. Use
`--hot 1` to halve the traffic at the price of occasional short gaps, `--hot 3` for
more margin.

## The dashboard

* **Left**: the periods of a day. **Centre**: the selected period. **Right**: the order
  book at the selected moment, the selected price level, trade totals and notes on the
  recording.
* The timeline has two parts with their own time scales: the time **before the period**
  and **the 5 minutes themselves** plus settlement. Drag the bar between them to resize.
* Blue is buy orders, orange is sell orders, everywhere. Up and Down each have their own
  chart.
* *Show* picks what is drawn: orders **resting**, **placed**, **cancelled** or
  **filled** — counted in **orders** or in **shares**.
* Move the pointer over the timeline to read the book at that moment; click to pin it;
  click a price to chart that single price level from beginning to end for Up and Down,
  buys and sells. Drag to zoom into a time range, double-click to zoom out, scroll to
  zoom around the pointer, Shift-scroll over a book to zoom prices.
* Keys: `←` `→` step through time (Shift: ×10), `Space` replay, `Esc` release, `[` `]`
  previous / next period, `L` follow the live period.
* *Export* downloads CSV: every event of the period, or the bucketed view as shown.

## Data and API

```
data/
  markets/<YYYY-MM-DD>/<id>.json     metadata and totals of one market
  markets/<YYYY-MM-DD>/<id>.ev       event log of a market being recorded
  markets/<YYYY-MM-DD>/<id>.ev.gz    event log of a finished market
  btc/<YYYY-MM-DD>.bin               BTC / USD ticks (Chainlink, 1 per second)
```

`<id>` is the period start in unix seconds (the number at the end of the market's slug,
`btc-updown-5m-<id>`). A finished market takes about 1 MB, a day about 0.3 GB.

The dashboard is a client of a small HTTP API that can be used directly:

| | |
|---|---|
| `GET /api/markets?from=<ms>&to=<ms>` | Markets whose period starts in the range |
| `GET /api/markets/<id>` | Metadata, totals and feed state of one market |
| `GET /api/markets/<id>/export.csv` | Every event: orders placed, cancelled, filled; trades |
| `GET /api/markets/<id>/export.csv?kind=levels&t0=&t1=&bucket=` | Orders and shares per price and time step, Up and Down |
| `GET /api/markets/<id>/export.csv?kind=summary&t0=&t1=&bucket=` | Totals per time step (depth, flow, trades, BTC) |
| `GET /api/markets/<id>/frames?t0=&t1=&bucket=` | The same statistics in the compact binary form the dashboard uses |
| `GET /api/status` | Health of the recorder |

Times are milliseconds since the Unix epoch, `bucket` is the step in milliseconds.

## Credentials

`.env.example` lists `POLYMARKET_WALLET_ADDRESS`, `POLYMARKET_PRIVATE_KEY`,
`POLYMARKET_RELAYER_API_KEY` and `POLYMARKET_RELAYER_API_KEY_ADDRESS`. Recording and
the dashboard use public data only: the values are read, checked for shape and not used
for anything yet. They are never logged or served.

## Development

```sh
cargo test                                      # unit and API tests
./target/release/polybot --web-dir web          # serve dashboard files from disk
```

The source is laid out by responsibility: `feed` (connections), `arb` (merging redundant
connections), `ingest` (message decoding), `mlog` (per-market event log), `book` (order
reconstruction), `agg` (time-bucketed statistics), `store` (files), `server` (HTTP),
`web/` (dashboard).
