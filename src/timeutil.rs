//! Minimal UTC time helpers (no external time crate needed).

use std::time::{SystemTime, UNIX_EPOCH};

/// Current wall-clock time, milliseconds since the Unix epoch.
pub fn now_ms() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as i64).unwrap_or(0)
}

/// Days since 1970-01-01 -> (year, month, day). Howard Hinnant's `civil_from_days`.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// (year, month, day) -> days since 1970-01-01. Inverse of [`civil_from_days`].
fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let mp = if m > 2 { m - 3 } else { m + 9 } as i64;
    let doy = (153 * mp + 2) / 5 + d as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// UTC calendar date of a millisecond timestamp, as `YYYY-MM-DD`.
pub fn day_string(ms: i64) -> String {
    let (y, m, d) = civil_from_days(ms.div_euclid(86_400_000));
    format!("{y:04}-{m:02}-{d:02}")
}

/// Start (ms) of the UTC day named `YYYY-MM-DD`.
pub fn parse_day(s: &str) -> Option<i64> {
    let mut it = s.split('-');
    let y: i64 = it.next()?.parse().ok()?;
    let m: u32 = it.next()?.parse().ok()?;
    let d: u32 = it.next()?.parse().ok()?;
    if it.next().is_some() || !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    Some(days_from_civil(y, m, d) * 86_400_000)
}

/// `2026-11-17T15:00:00.123Z`
pub fn iso_ms(ms: i64) -> String {
    let (y, mo, d) = civil_from_days(ms.div_euclid(86_400_000));
    let r = ms.rem_euclid(86_400_000);
    let (h, mi, s, f) = (r / 3_600_000, r / 60_000 % 60, r / 1_000 % 60, r % 1_000);
    format!("{y:04}-{mo:02}-{d:02}T{h:02}:{mi:02}:{s:02}.{f:03}Z")
}

/// Parse the timestamp formats the Gamma API emits into epoch milliseconds:
/// `2026-11-17T15:00:00Z`, `2026-11-16T15:07:34.544459Z`, `2026-11-17 14:56:19+00`.
/// Only UTC inputs are accepted (suffix `Z`, `+00`, `+00:00` or none).
pub fn parse_iso(s: &str) -> Option<i64> {
    let s = s.trim();
    let b = s.as_bytes();
    if b.len() < 19 || b[4] != b'-' || b[7] != b'-' || (b[10] != b'T' && b[10] != b' ') || b[13] != b':' || b[16] != b':' {
        return None;
    }
    let num = |a: usize, z: usize| -> Option<i64> { s.get(a..z)?.parse().ok() };
    let (y, mo, d) = (num(0, 4)?, num(5, 7)? as u32, num(8, 10)? as u32);
    let (h, mi, sec) = (num(11, 13)?, num(14, 16)?, num(17, 19)?);
    if !(1..=12).contains(&mo) || !(1..=31).contains(&d) || h > 23 || mi > 59 || sec > 60 {
        return None;
    }
    let mut rest = &s[19..];
    let mut millis = 0i64;
    if let Some(frac) = rest.strip_prefix('.') {
        let digits = frac.bytes().take_while(|c| c.is_ascii_digit()).count();
        if digits == 0 {
            return None;
        }
        let mut scale = 100;
        for c in frac.bytes().take(digits.min(3)) {
            millis += (c - b'0') as i64 * scale;
            scale /= 10;
        }
        rest = &frac[digits..];
    }
    match rest {
        "" | "Z" | "z" | "+00" | "+0000" | "+00:00" | "-00:00" => {}
        _ => return None,
    }
    Some(days_from_civil(y, mo, d) * 86_400_000 + h * 3_600_000 + mi * 60_000 + sec * 1_000 + millis)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn civil_roundtrip() {
        for days in [-719_468, -1, 0, 1, 59, 60, 365, 11_016, 20_774, 30_000, 2_932_896] {
            let (y, m, d) = civil_from_days(days);
            assert_eq!(days_from_civil(y, m, d), days, "{y}-{m}-{d}");
        }
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(11_016), (2000, 2, 29));
    }

    #[test]
    fn formats() {
        // 2026-11-17T15:00:00Z
        let ms = 1_794_927_600_000;
        assert_eq!(day_string(ms), "2026-11-17");
        assert_eq!(iso_ms(ms + 123), "2026-11-17T15:00:00.123Z");
        assert_eq!(parse_day("2026-11-17"), Some(ms - 15 * 3_600_000));
        assert_eq!(parse_day("2026-13-01"), None);
        assert_eq!(day_string(-1), "1969-12-31");
    }

    #[test]
    fn parses_gamma_timestamps() {
        let ms = 1_794_927_600_000;
        assert_eq!(parse_iso("2026-11-17T15:00:00Z"), Some(ms));
        assert_eq!(parse_iso("2026-11-17T15:00:00.544459Z"), Some(ms + 544));
        assert_eq!(parse_iso("2026-11-17T15:00:00.5Z"), Some(ms + 500));
        assert_eq!(parse_iso("2026-11-17 15:00:19+00"), Some(ms + 19_000));
        assert_eq!(parse_iso("2026-11-17T15:00:00+00:00"), Some(ms));
        assert_eq!(parse_iso("2026-11-17T15:00:00"), Some(ms));
        assert_eq!(parse_iso(&iso_ms(ms + 7)), Some(ms + 7));
    }

    #[test]
    fn rejects_non_utc_and_garbage() {
        for s in ["", "2026-11-17", "2026-11-17T15:00:00+02:00", "2026-11-17T25:00:00Z", "not a date at all!!", "2026-11-17T15:00:00.Z"] {
            assert_eq!(parse_iso(s), None, "{s:?}");
        }
    }
}
