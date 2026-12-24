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

/// The days since 1970-01-01 of the date `YYYY-MM-DD`.
pub fn parse_date(s: &str) -> Option<i64> {
    let b = s.as_bytes();
    if b.len() != 10 || b[4] != b'-' || b[7] != b'-' {
        return None;
    }
    let (y, m, d) = (digits(&b[..4])?, digits(&b[5..7])?, digits(&b[8..])?);
    // Hinnant's `days_from_civil`, whose inverse tells a date that is none.
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let days = era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468;
    (date(days) == s).then_some(days)
}

/// The seconds and nanoseconds of `HH:MM:SS[.f…]`, any number of hours and
/// up to nine digits of fraction.
fn parse_clock(s: &str) -> Option<(i64, i64)> {
    let (hms, frac) = match s.split_once('.') {
        Some((hms, f)) if (1..=9).contains(&f.len()) => (hms, format!("{f:0<9}")),
        Some(_) => return None,
        None => (s, "0".into()),
    };
    let (h, ms) = hms.as_bytes().split_at_checked(hms.len().checked_sub(6)?)?;
    if !(2..=3).contains(&h.len()) || ms[0] != b':' || ms[3] != b':' {
        return None;
    }
    let (m, s) = (digits(&ms[1..3])?, digits(&ms[4..])?);
    (m < 60 && s < 60).then_some((digits(h)? * 3600 + m * 60 + s, digits(frac.as_bytes())?))
}

/// The seconds and nanoseconds of a `Time`, as [`time`] writes it: both
/// negative after a `-`.
pub fn parse_time(s: &str) -> Option<(i64, i64)> {
    match s.strip_prefix('-') {
        Some(s) => parse_clock(s).map(|(s, n)| (-s, -n)),
        None => parse_clock(s),
    }
}

/// The seconds since the epoch and nanoseconds of the ISO 8601 text
/// `YYYY-MM-DDTHH:MM:SS[.f…]` (or a space for the `T`), and its offset from
/// UTC in seconds: `Z` or `±HH:MM`, `None` without one.
pub fn parse_datetime(s: &str) -> Option<(i64, i64, Option<i64>)> {
    let days = parse_date(s.get(..10)?)?;
    let clock = s[10..].strip_prefix(['T', ' '])?;
    let (clock, offset) = match clock.find(['Z', '+', '-']) {
        None => (clock, None),
        Some(i) => {
            let secs = match &clock.as_bytes()[i..] {
                b"Z" => 0,
                [sign @ (b'+' | b'-'), h @ .., b':', m1, m2] if h.len() == 2 => {
                    let (h, m) = (digits(h)?, digits(&[*m1, *m2])?);
                    let secs = (h < 24 && m < 60).then_some(h * 3600 + m * 60)?;
                    if *sign == b'-' { -secs } else { secs }
                }
                _ => return None,
            };
            (&clock[..i], Some(secs))
        }
    };
    let (secs, nanos) = parse_clock(clock)?;
    (secs < 86_400).then_some((days * 86_400 + secs, nanos, offset))
}

/// The number the ASCII digits `b` write.
fn digits(b: &[u8]) -> Option<i64> {
    b.iter().try_fold(0, |n, c| {
        c.is_ascii_digit().then(|| n * 10 + i64::from(c - b'0'))
    })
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
    fn dates_and_times_are_read_as_written() {
        for d in [-25_567, -1, 0, 58, 59, 60, 19_782, 120_529, 2_932_896] {
            assert_eq!(parse_date(&date(d)), Some(d));
        }
        for s in [
            "2023-02-29",
            "2024-00-01",
            "2024-1-01",
            "+024-01-01",
            "2024-01-01 ",
        ] {
            assert_eq!(parse_date(s), None, "{s}");
        }
        assert_eq!(parse_time(&time(-1_500, 3)), Some((-1, -500_000_000)));
        assert_eq!(parse_time("999:59:59"), Some((3_599_999, 0)));
        for s in [
            "1:00:00",
            "00:00",
            "00:00:60",
            "00:00:00.",
            "0000:00:00",
            "é0:00:00",
            "",
        ] {
            assert_eq!(parse_time(s), None, "{s}");
        }
        assert_eq!(
            parse_datetime(&iso_utc(-1, 9)),
            Some((-1, 999_999_999, Some(0)))
        );
        assert_eq!(
            parse_datetime("1970-01-02 00:00:01"),
            Some((86_401, 0, None))
        );
        assert_eq!(
            parse_datetime("1970-01-02T00:00:01-05:30"),
            Some((86_401, 0, Some(-19_800)))
        );
        for s in [
            "1970-01-02",
            "1970-01-02T24:00:00Z",
            "1970-01-02T00:00:00z",
            "1970-01-02T00:00:00+05",
            "1970-01-02T00:00:00+24:00",
            "1970-01-02T00:00:00ZZ",
            "1970-01-0é",
        ] {
            assert_eq!(parse_datetime(s), None, "{s}");
        }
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
