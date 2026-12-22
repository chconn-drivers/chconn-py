//! Values as text: dates, decimals, times and UUIDs, shared by the row path
//! and by the JSON text of the Arrow path.

use std::fmt::Write;

/// Year, month and day of `days` since 1970-01-01 (Howard Hinnant's
/// `civil_from_days`).
pub fn civil(days: i64) -> (i64, u8, u8) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u8;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u8;
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

/// The integer text `int` (an optional `-`, then digits) scaled down by
/// `10^scale`, with every scale digit: `-5` at scale 3 is `-0.005`.
pub fn scaled(int: &str, scale: u8) -> String {
    let (sign, digits) = match int.strip_prefix('-') {
        Some(d) => ("-", d),
        None => ("", int),
    };
    let scale = usize::from(scale);
    if scale == 0 {
        return format!("{sign}{digits}");
    }
    let digits = format!("{digits:0>width$}", width = scale + 1);
    let (whole, frac) = digits.split_at(digits.len() - scale);
    format!("{sign}{whole}.{frac}")
}

/// `ticks` at `10^p` a second as `YYYY-MM-DDTHH:MM:SS[.f…]Z`, `p` digits
/// after the point.
pub fn iso_utc(ticks: i64, p: u8) -> String {
    let per_sec = 10i64.pow(u32::from(p));
    let (secs, frac) = (ticks.div_euclid(per_sec), ticks.rem_euclid(per_sec));
    let (y, m, d) = civil(secs.div_euclid(86_400));
    let s = secs.rem_euclid(86_400);
    let mut out = format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}",
        s / 3600,
        s / 60 % 60,
        s % 60
    );
    if p > 0 {
        let _ = write!(out, ".{frac:0>width$}", width = usize::from(p));
    }
    out.push('Z');
    out
}

/// `YYYY-MM-DD` for `days` since the epoch.
pub fn date(days: i64) -> String {
    let (y, m, d) = civil(days);
    format!("{y:04}-{m:02}-{d:02}")
}

/// A `Time` or `Time64(p)` of `ticks` at `10^p` a second, as ClickHouse
/// writes it: `-HHH:MM:SS[.f…]`, at least two digits of hours.
pub fn time(ticks: i64, p: u8) -> String {
    let per_sec = 10u64.pow(u32::from(p));
    let abs = ticks.unsigned_abs();
    let (secs, frac) = (abs / per_sec, abs % per_sec);
    let sign = if ticks < 0 { "-" } else { "" };
    let mut out = format!(
        "{sign}{:02}:{:02}:{:02}",
        secs / 3600,
        secs / 60 % 60,
        secs % 60
    );
    if p > 0 {
        let _ = write!(out, ".{frac:0>width$}", width = usize::from(p));
    }
    out
}

/// A UUID's 16 bytes, in the order of its text, as that text.
pub fn uuid(b: &[u8; 16]) -> String {
    let mut out = String::with_capacity(36);
    for (i, x) in b.iter().enumerate() {
        if matches!(i, 4 | 6 | 8 | 10) {
            out.push('-');
        }
        let _ = write!(out, "{x:02x}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn civil_dates() {
        assert_eq!(civil(0), (1970, 1, 1));
        assert_eq!(civil(19_782), (2024, 2, 29));
        assert_eq!(civil(-25_567), (1900, 1, 1));
        assert_eq!(civil(-1), (1969, 12, 31));
    }

    #[test]
    fn scaled_texts() {
        assert_eq!(scaled("150", 2), "1.50");
        assert_eq!(scaled("-5", 3), "-0.005");
        assert_eq!(scaled("42", 0), "42");
        assert_eq!(
            scaled(&(i128::MIN + 1).to_string(), 38),
            "-1.70141183460469231731687303715884105727"
        );
    }

    #[test]
    fn times_and_instants() {
        assert_eq!(time(-1_500, 3), "-00:00:01.500");
        assert_eq!(time(3_599_999, 0), "999:59:59");
        assert_eq!(time(5, 9), "00:00:00.000000005");
        assert_eq!(iso_utc(-1, 3), "1969-12-31T23:59:59.999Z");
        assert_eq!(iso_utc(0, 0), "1970-01-01T00:00:00Z");
        assert_eq!(date(-25_567), "1900-01-01");
        let mut b = [0u8; 16];
        b[15] = 0xab;
        assert_eq!(uuid(&b), "00000000-0000-0000-0000-0000000000ab");
    }
}
