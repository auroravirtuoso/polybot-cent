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
| `--no-btc` | | Do not record the BTC / USD prices (spot and TWAP) |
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

Next to the markets, two BTC / USD price series, one tick per second each (see "What
decides Up or Down").

Polymarket keeps Up and Down in **one** book: a buy order for Up at 40¢ is the same
order as a sell order for Down at 60¢. Only the Up book is stored; the Down book is its
mirror image and is derived on the fly.

### What decides Up or Down

Not the price at the end of the period against the price at its start. Since
2026-08-14 these markets resolve on Chainlink's **60-second TWAP** of BTC / USD (the
average of the last 60 one-second prices): a market resolves Up if and only if the TWAP
at the end of its period is at least the TWAP at its start, Polymarket's "price to
beat". The spot price is context: at a period boundary it is typically 15 USD away from
the TWAP that counts (up to 200), and comparing spot at the end with spot at the start
picks the actual winner only about 88% of the time.

polybot records both series from Polymarket's public real-time stream: spot in
`data/btc`, the TWAP in `data/twap`. The TWAP is received on two connections at once: a
connection now and then loses a tick, and every reconnect leaves a hole of a second or
two, and if the missing tick were the one at a period boundary, the next one would pass
for the price to beat. The topics polybot uses are the legacy ones, which Polymarket has
deprecated and may switch off; their replacement (`price.crypto.twap`) needs API
credentials and, from 2026-11-30, a Chainlink API key, and is not implemented.

Where no TWAP was recorded — everything before polybot recorded it, outages, the stream
gone — it is reconstructed from the recorded spot ticks (the mean of the 60 seconds
that end 3 s earlier) and marked as an estimate. The estimate is as good as the price
is slow: the stream's own delay varies by a second or two, and each of those seconds
puts the estimate off by what spot moved in a minute, divided by 60. Against three hours
of the stream it was right to the cent for half of the values, off by 0.26 USD on average, by more
than 1.2 for one value in 20, by more than 2.1 for one in 100, and by up to 9.8 while
spot rose 500 USD in a minute. Against the 4082 official boundary values of a week it
was off by 0.24 on average, by more than 1.10 for one in 20, and by 7.4 at most. In
those 2041 markets it named the winner of every one decided by 1 USD or more (99.1% of
them) and the wrong one for 4 of the closer ones: a result reconstructed from spot is
not reliable when it is within a few dollars of the price to beat. The result the
dashboard shows for a settled period is always Polymarket's own.

Each market's metadata keeps the resolution source Polymarket publishes for it; the
dashboard warns when that is not the 60-second TWAP.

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
* Below the BTC spot price is the **60-second TWAP**, the line that decides the period:
  its value at the start is the price to beat, and the period resolves Up if it ends at
  or above it. Both charts share one price scale and mark the price to beat; stretches
  of the TWAP that were reconstructed from spot are drawn dashed.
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
  btc/<YYYY-MM-DD>.bin               BTC / USD spot ticks (Chainlink, 1 per second)
  twap/<YYYY-MM-DD>.bin              BTC / USD 60-second TWAP ticks, same format
```

`<id>` is the period start in unix seconds (the number at the end of the market's slug,
`btc-updown-5m-<id>`). A finished market takes about 1 MB, a day about 0.3 GB.

The dashboard is a client of a small HTTP API that can be used directly:

| | |
|---|---|
| `GET /api/markets?from=<ms>&to=<ms>` | Markets whose period starts in the range |
| `GET /api/markets/<id>` | Metadata, totals, boundary prices and feed state of one market |
| `GET /api/markets/<id>/export.csv` | Every event: orders placed, cancelled, filled; trades |
| `GET /api/markets/<id>/export.csv?kind=levels&t0=&t1=&bucket=` | Orders and shares per price and time step, Up and Down |
| `GET /api/markets/<id>/export.csv?kind=summary&t0=&t1=&bucket=` | Totals per time step (depth, flow, trades, BTC spot and TWAP) |
| `GET /api/markets/<id>/frames?t0=&t1=&bucket=` | The same statistics in the compact binary form the dashboard uses |
| `GET /api/status` | Health of the recorder |

Times are milliseconds since the Unix epoch, `bucket` is the step in milliseconds (20 ms
to one day, at most 2048 steps per request).

A market carries `twap_open` (the price to beat) and `twap_close`, each with a
`..._src` of `stream` (recorded) or `estimate` (reconstructed from spot), next to
`btc_open` / `btc_close` (spot) and `resolution_source`. The frames add the series
`twap` and, for the time steps it does not cover, `twap_est` after `btc`; the summary
CSV has the columns `btc_twap_usd` and `btc_twap_src` after `btc_usd`. A price file is
a sequence of 16-byte records: time (i64, ms) and price (f64), little-endian, in the
order the ticks arrived: one that came late stands after newer ones.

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
