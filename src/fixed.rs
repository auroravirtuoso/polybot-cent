//! Exact fixed-point parsing of the decimal strings Polymarket uses for prices and sizes.
//!
//! Floats are never used for stored quantities: a price is an integer number of
//! 1e-4 dollars ("bp"), a size an integer number of 1e-6 shares ("micro").

/// Price scale: 1.0000 dollar == 10_000 bp.
pub const PRICE_SCALE: u32 = 10_000;
/// Size scale: 1 share == 1_000_000 micro-shares.
pub const SIZE_SCALE: u64 = 1_000_000;

/// Parse a non-negative decimal string (`"0.53"`, `".48"`, `"12"`, `"1055.3"`) into an
/// integer with `dec` implied decimals. Digits beyond `dec` are truncated.
///
/// Returns `None` for anything that is not a plain decimal number (signs, exponents,
/// empty strings, overflow).
pub fn parse_fixed(s: &str, dec: u32) -> Option<u64> {
    let s = s.trim();
    if s.is_empty() {
        return None;
    }
    let (int_part, frac_part) = match s.split_once('.') {
        Some((a, b)) => (a, b),
        None => (s, ""),
    };
    if int_part.is_empty() && frac_part.is_empty() {
        return None;
    }
    let mut v: u64 = 0;
    for b in int_part.bytes() {
        if !b.is_ascii_digit() {
            return None;
        }
        v = v.checked_mul(10)?.checked_add((b - b'0') as u64)?;
    }
    let mut taken = 0u32;
    for b in frac_part.bytes() {
        if !b.is_ascii_digit() {
            return None;
        }
        if taken < dec {
            v = v.checked_mul(10)?.checked_add((b - b'0') as u64)?;
            taken += 1;
        }
    }
    while taken < dec {
        v = v.checked_mul(10)?;
        taken += 1;
    }
    Some(v)
}

/// Parse a price string into bp. Prices outside `[0, 1]` are rejected.
pub fn parse_price(s: &str) -> Option<u16> {
    let v = parse_fixed(s, 4)?;
    if v > PRICE_SCALE as u64 {
        return None;
    }
    Some(v as u16)
}

/// Parse a size string into micro-shares.
pub fn parse_size(s: &str) -> Option<u64> {
    parse_fixed(s, 6)
}

/// Price in bp as a float in `[0, 1]`.
#[inline]
pub fn price_f(bp: u16) -> f32 {
    bp as f32 / PRICE_SCALE as f32
}

/// Size in micro-shares as float shares.
#[inline]
pub fn size_f(micro: u64) -> f32 {
    (micro as f64 / SIZE_SCALE as f64) as f32
}

/// Format a price in bp without trailing zeros (`5300 -> "0.53"`, `9990 -> "0.999"`).
pub fn fmt_price(bp: u16) -> String {
    fmt_scaled(bp as u64, 4)
}

/// Format a size in micro-shares without trailing zeros.
pub fn fmt_size(micro: u64) -> String {
    fmt_scaled(micro, 6)
}

fn fmt_scaled(v: u64, dec: u32) -> String {
    let scale = 10u64.pow(dec);
    let int = v / scale;
    let frac = v % scale;
    if frac == 0 {
        return int.to_string();
    }
    let mut f = format!("{:0width$}", frac, width = dec as usize);
    while f.ends_with('0') {
        f.pop();
    }
    format!("{int}.{f}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_plain_decimals() {
        assert_eq!(parse_fixed("0.53", 4), Some(5300));
        assert_eq!(parse_fixed(".48", 4), Some(4800));
        assert_eq!(parse_fixed("1", 4), Some(10_000));
        assert_eq!(parse_fixed("0.999", 4), Some(9990));
        assert_eq!(parse_fixed("1055.3", 6), Some(1_055_300_000));
        assert_eq!(parse_fixed("1.149423", 6), Some(1_149_423));
        assert_eq!(parse_fixed("0", 6), Some(0));
        assert_eq!(parse_fixed("12.", 2), Some(1200));
    }

    #[test]
    fn truncates_extra_digits() {
        assert_eq!(parse_fixed("0.123456789", 6), Some(123_456));
        assert_eq!(parse_fixed("0.00009", 4), Some(0));
    }

    #[test]
    fn rejects_garbage() {
        for s in ["", ".", "-1", "+1", "1e3", "abc", "1.2.3", "0x10", " "] {
            assert_eq!(parse_fixed(s, 4), None, "{s:?}");
        }
        assert_eq!(parse_fixed("99999999999999999999999", 6), None);
    }

    #[test]
    fn price_bounds() {
        assert_eq!(parse_price("1"), Some(10_000));
        assert_eq!(parse_price("1.0001"), None);
        assert_eq!(parse_price("0.001"), Some(10));
    }

    #[test]
    fn formatting_roundtrip() {
        assert_eq!(fmt_price(5300), "0.53");
        assert_eq!(fmt_price(9990), "0.999");
        assert_eq!(fmt_price(10_000), "1");
        assert_eq!(fmt_size(1_055_300_000), "1055.3");
        assert_eq!(fmt_size(1_149_423), "1.149423");
        for s in ["0.53", "0.999", "1055.3", "7.000001"] {
            assert_eq!(fmt_size(parse_size(s).unwrap()), s);
        }
    }
}
