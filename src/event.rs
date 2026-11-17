//! The normalized event record and its compact on-disk encoding.
//!
//! Every market has one append-only log of [`Ev`] records describing the **Up** token's
//! order book plus the trades of both tokens. The Down book is not stored: Polymarket
//! keeps both outcome tokens in one unified book, so the Down book is always the exact
//! mirror of the Up book (a bid for Up at `p` *is* an ask for Down at `1 - p`).
//!
//! On-disk layout: a 14-byte header (`"PBEV1\n"` + base timestamp, i64 LE, ms) followed
//! by records `[tag u8][varint dt-delta ms][payload]`. All integers are LEB128 varints.

use anyhow::{Result, bail};

pub const MAGIC: &[u8; 6] = b"PBEV1\n";
pub const HEADER_LEN: usize = MAGIC.len() + 8;

// ---- record kinds (low 3 bits of `tag`) -------------------------------------------
pub const K_LEVEL: u8 = 0;
pub const K_TRADE: u8 = 1;
pub const K_GAP: u8 = 2;
pub const K_TICK: u8 = 3;
pub const K_RESOLVED: u8 = 4;
const KIND_MASK: u8 = 0x07;

// ---- LEVEL flags ---------------------------------------------------------------------
/// Level is on the ask side of the Up book (otherwise bid).
pub const F_ASK: u8 = 0x08;
const SRC_SHIFT: u8 = 4;
const SRC_MASK: u8 = 0x30;
/// An incremental `price_change` update: one order-book action at this level.
pub const SRC_DELTA: u8 = 0;
/// Part of the first full book snapshot of the market (baseline, not an action).
pub const SRC_SNAPSHOT: u8 = 1;
/// A correction applied after a data gap (reconnect, restart, detected desync).
pub const SRC_RESYNC: u8 = 2;
/// Disk only: the size is stored in micro-shares instead of centi-shares.
const F_MICRO: u8 = 0x40;

// ---- TRADE flags ---------------------------------------------------------------------
/// The traded token is Down (otherwise Up).
pub const F_DOWN: u8 = 0x08;
/// The taker sold (otherwise bought).
pub const F_SELL: u8 = 0x10;

// ---- GAP / RESOLVED sub-codes (bits 3-4) ------------------------------------------
const SUB_SHIFT: u8 = 3;
const SUB_MASK: u8 = 0x18;
pub const GAP_DISCONNECT: u8 = 0;
pub const GAP_RESTART: u8 = 1;
pub const GAP_DESYNC: u8 = 2;
/// Not a gap: marks the moment observation of the market began (first record of a log).
pub const GAP_START: u8 = 3;
pub const WIN_UP: u8 = 0;
pub const WIN_DOWN: u8 = 1;
pub const WIN_UNKNOWN: u8 = 2;

// ---- derived, in-memory only (`aux`) ---------------------------------------------------
/// LEVEL: this removal was matched to a trade, i.e. it is a fill rather than a cancel.
/// TRADE: the trade was matched to book removals.
pub const A_MATCHED: u8 = 0x01;

/// One normalized event. 16 bytes.
///
/// * `LEVEL`: `price` is the level, `size` its new absolute resting size (micro-shares).
/// * `TRADE`: `price` is the traded token's price, `size` the traded shares (micro).
/// * `GAP`: `size` is the length in ms of the unobserved interval that ends at this event.
/// * `TICK`: `price` is the new tick size in bp.
/// * `RESOLVED`: no payload, winner in the tag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Ev {
    pub size: u64,
    /// Milliseconds since the log's base timestamp. Non-decreasing within a log.
    pub dt: u32,
    pub price: u16,
    pub tag: u8,
    pub aux: u8,
}

const _: () = assert!(std::mem::size_of::<Ev>() == 16);

impl Ev {
    pub fn level(dt: u32, ask: bool, src: u8, price: u16, size: u64) -> Ev {
        let tag = K_LEVEL | if ask { F_ASK } else { 0 } | (src << SRC_SHIFT);
        Ev { size, dt, price, tag, aux: 0 }
    }

    pub fn trade(dt: u32, down: bool, sell: bool, price: u16, size: u64) -> Ev {
        let tag = K_TRADE | if down { F_DOWN } else { 0 } | if sell { F_SELL } else { 0 };
        Ev { size, dt, price, tag, aux: 0 }
    }

    pub fn gap(dt: u32, reason: u8, duration_ms: u64) -> Ev {
        Ev { size: duration_ms, dt, price: 0, tag: K_GAP | (reason << SUB_SHIFT), aux: 0 }
    }

    pub fn tick(dt: u32, tick_bp: u16) -> Ev {
        Ev { size: 0, dt, price: tick_bp, tag: K_TICK, aux: 0 }
    }

    pub fn resolved(dt: u32, winner: u8) -> Ev {
        Ev { size: 0, dt, price: 0, tag: K_RESOLVED | (winner << SUB_SHIFT), aux: 0 }
    }

    #[inline]
    pub fn kind(&self) -> u8 {
        self.tag & KIND_MASK
    }
    /// LEVEL: true when the level is on the ask side.
    #[cfg(test)]
    pub fn is_ask(&self) -> bool {
        self.tag & F_ASK != 0
    }
    /// LEVEL: side index, 0 = bid, 1 = ask.
    #[inline]
    pub fn side(&self) -> usize {
        ((self.tag & F_ASK) != 0) as usize
    }
    /// LEVEL: one of `SRC_DELTA`, `SRC_SNAPSHOT`, `SRC_RESYNC`.
    #[inline]
    pub fn src(&self) -> u8 {
        (self.tag & SRC_MASK) >> SRC_SHIFT
    }
    /// TRADE: the traded token is Down.
    #[inline]
    pub fn is_down(&self) -> bool {
        self.tag & F_DOWN != 0
    }
    /// TRADE: the taker sold.
    #[inline]
    pub fn is_sell(&self) -> bool {
        self.tag & F_SELL != 0
    }
    /// GAP reason or RESOLVED winner.
    #[inline]
    pub fn sub(&self) -> u8 {
        (self.tag & SUB_MASK) >> SUB_SHIFT
    }
    #[inline]
    pub fn matched(&self) -> bool {
        self.aux & A_MATCHED != 0
    }
}

// ---- varints ---------------------------------------------------------------------------

#[inline]
pub fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

#[inline]
fn get_varint(buf: &[u8], pos: &mut usize) -> Option<u64> {
    let mut v: u64 = 0;
    let mut shift = 0u32;
    loop {
        let b = *buf.get(*pos)?;
        *pos += 1;
        if shift >= 64 {
            return None;
        }
        v |= ((b & 0x7f) as u64) << shift;
        if b & 0x80 == 0 {
            return Some(v);
        }
        shift += 7;
    }
}

// ---- encoding --------------------------------------------------------------------------

pub fn write_header(out: &mut Vec<u8>, base_ts: i64) {
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&base_ts.to_le_bytes());
}

/// Append one record. `prev_dt` is the `dt` of the previous record (0 for the first).
pub fn encode(out: &mut Vec<u8>, ev: &Ev, prev_dt: u32) {
    let delta = ev.dt.saturating_sub(prev_dt) as u64;
    match ev.kind() {
        K_LEVEL => {
            if ev.size.is_multiple_of(10_000) {
                out.push(ev.tag & !F_MICRO);
                put_varint(out, delta);
                put_varint(out, ev.price as u64);
                put_varint(out, ev.size / 10_000);
            } else {
                out.push(ev.tag | F_MICRO);
                put_varint(out, delta);
                put_varint(out, ev.price as u64);
                put_varint(out, ev.size);
            }
        }
        K_TRADE => {
            out.push(ev.tag);
            put_varint(out, delta);
            put_varint(out, ev.price as u64);
            put_varint(out, ev.size);
        }
        K_GAP => {
            out.push(ev.tag);
            put_varint(out, delta);
            put_varint(out, ev.size);
        }
        K_TICK => {
            out.push(ev.tag);
            put_varint(out, delta);
            put_varint(out, ev.price as u64);
        }
        _ => {
            out.push(ev.tag);
            put_varint(out, delta);
        }
    }
}

/// Streaming decoder over a complete or truncated log file image.
pub struct Decoder<'a> {
    buf: &'a [u8],
    pos: usize,
    dt: u32,
    /// Timestamp (ms) that `dt == 0` refers to.
    pub base_ts: i64,
}

impl<'a> Decoder<'a> {
    pub fn new(buf: &'a [u8]) -> Result<Decoder<'a>> {
        if buf.len() < HEADER_LEN || &buf[..MAGIC.len()] != MAGIC {
            bail!("not a polybot event log (bad header)");
        }
        let mut b = [0u8; 8];
        b.copy_from_slice(&buf[MAGIC.len()..HEADER_LEN]);
        Ok(Decoder { buf, pos: HEADER_LEN, dt: 0, base_ts: i64::from_le_bytes(b) })
    }

    /// Number of bytes that decoded cleanly so far. After iteration stops this is the
    /// length to truncate a torn file to.
    pub fn good_len(&self) -> usize {
        self.pos
    }

    /// True when every byte of the input was consumed by complete records.
    #[cfg(test)]
    pub fn at_end(&self) -> bool {
        self.pos == self.buf.len()
    }

    fn read(&mut self) -> Option<Ev> {
        let mut p = self.pos;
        let tag = *self.buf.get(p)?;
        p += 1;
        let delta = get_varint(self.buf, &mut p)?;
        let dt = (self.dt as u64).checked_add(delta)?;
        if dt > u32::MAX as u64 {
            return None;
        }
        let dt = dt as u32;
        let ev = match tag & KIND_MASK {
            K_LEVEL => {
                let price = get_varint(self.buf, &mut p)?;
                let raw = get_varint(self.buf, &mut p)?;
                if price > u16::MAX as u64 {
                    return None;
                }
                let size = if tag & F_MICRO != 0 { raw } else { raw.checked_mul(10_000)? };
                Ev { size, dt, price: price as u16, tag: tag & !F_MICRO, aux: 0 }
            }
            K_TRADE => {
                let price = get_varint(self.buf, &mut p)?;
                let size = get_varint(self.buf, &mut p)?;
                if price > u16::MAX as u64 {
                    return None;
                }
                Ev { size, dt, price: price as u16, tag, aux: 0 }
            }
            K_GAP => {
                let size = get_varint(self.buf, &mut p)?;
                Ev { size, dt, price: 0, tag, aux: 0 }
            }
            K_TICK => {
                let price = get_varint(self.buf, &mut p)?;
                if price > u16::MAX as u64 {
                    return None;
                }
                Ev { size: 0, dt, price: price as u16, tag, aux: 0 }
            }
            K_RESOLVED => Ev { size: 0, dt, price: 0, tag, aux: 0 },
            _ => return None,
        };
        self.pos = p;
        self.dt = dt;
        Some(ev)
    }
}

impl Iterator for Decoder<'_> {
    type Item = Ev;
    /// Yields records until the input ends or an incomplete/invalid record is met.
    fn next(&mut self) -> Option<Ev> {
        self.read()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Vec<Ev> {
        vec![
            Ev::level(0, false, SRC_SNAPSHOT, 4900, 97_755_350_000),
            Ev::level(0, true, SRC_SNAPSHOT, 5100, 12_000_000),
            Ev::level(17, true, SRC_DELTA, 5100, 0),
            Ev::level(17, false, SRC_DELTA, 10, 148_595_220_000),
            Ev::level(40, false, SRC_DELTA, 5000, 1_054_150_577), // 6-decimal remainder
            Ev::trade(61, true, false, 8700, 1_149_423),
            Ev::trade(61, false, true, 1300, 10_000_000),
            Ev::gap(5_000, GAP_DISCONNECT, 4_321),
            Ev::level(5_000, true, SRC_RESYNC, 9990, 5_000_000),
            Ev::tick(70_000, 10),
            Ev::resolved(86_400_123, WIN_DOWN),
        ]
    }

    fn encode_all(evs: &[Ev], base: i64) -> Vec<u8> {
        let mut out = Vec::new();
        write_header(&mut out, base);
        let mut prev = 0;
        for e in evs {
            encode(&mut out, e, prev);
            prev = e.dt;
        }
        out
    }

    #[test]
    fn roundtrip() {
        let evs = sample();
        let bytes = encode_all(&evs, 1_794_927_600_000);
        let mut d = Decoder::new(&bytes).unwrap();
        assert_eq!(d.base_ts, 1_794_927_600_000);
        let got: Vec<Ev> = d.by_ref().collect();
        assert_eq!(got, evs);
        assert!(d.at_end());
        assert_eq!(d.good_len(), bytes.len());
    }

    #[test]
    fn accessors() {
        let e = Ev::level(1, true, SRC_RESYNC, 42, 7);
        assert_eq!((e.kind(), e.is_ask(), e.side(), e.src()), (K_LEVEL, true, 1, SRC_RESYNC));
        let t = Ev::trade(1, true, true, 42, 7);
        assert_eq!((t.kind(), t.is_down(), t.is_sell()), (K_TRADE, true, true));
        assert_eq!(Ev::gap(1, GAP_DESYNC, 9).sub(), GAP_DESYNC);
        assert_eq!(Ev::resolved(1, WIN_UNKNOWN).sub(), WIN_UNKNOWN);
    }

    #[test]
    fn torn_tail_is_ignored() {
        let evs = sample();
        let bytes = encode_all(&evs, 5);
        // Every possible truncation point must decode a clean prefix of the records.
        for cut in HEADER_LEN..bytes.len() {
            let mut d = Decoder::new(&bytes[..cut]).unwrap();
            let got: Vec<Ev> = d.by_ref().collect();
            assert!(got.len() < evs.len());
            assert_eq!(got[..], evs[..got.len()]);
            assert!(d.good_len() <= cut);
            // Re-decoding the clean prefix yields the same records and consumes it fully.
            let mut d2 = Decoder::new(&bytes[..d.good_len()]).unwrap();
            assert_eq!(d2.by_ref().count(), got.len());
            assert!(d2.at_end());
        }
    }

    #[test]
    fn rejects_foreign_files() {
        assert!(Decoder::new(b"hello").is_err());
        assert!(Decoder::new(b"NOTPB1\n\0\0\0\0\0\0\0\0").is_err());
    }

    #[test]
    fn compact_sizes() {
        // A typical live update: 2-decimal size, small time delta.
        let mut out = Vec::new();
        encode(&mut out, &Ev::level(1_000, false, SRC_DELTA, 5300, 1_055_300_000), 990);
        assert_eq!(out.len(), 1 + 1 + 2 + 3);
    }
}
