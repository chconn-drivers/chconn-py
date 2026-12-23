//! `SKIP REGEXP` patterns, matched as the server's RE2 matches them. The
//! `regex` crate shares most of RE2's syntax; what it reads in another way
//! or not at all is written in its own, or refused.

use regex::bytes::Regex;

/// The letters whose other case the crate knows and the server's older
/// Unicode tables do not.
const NEWER_CASES: [(char, char); 7] = [
    ('\u{19b}', '\u{19b}'),
    ('\u{264}', '\u{264}'),
    ('\u{1c89}', '\u{1c8a}'),
    ('\u{a7cb}', '\u{a7cd}'),
    ('\u{a7da}', '\u{a7dc}'),
    ('\u{10d50}', '\u{10d65}'),
    ('\u{10d70}', '\u{10d85}'),
];

pub struct Re2 {
    re: Regex,
    /// It matches the empty path, that of the row's object: all is skipped.
    root: bool,
    any_case: bool,
}

impl Re2 {
    /// `pattern`, to match anywhere in a path (`search`) or a whole path.
    /// An error says what in it is not read as the server reads it.
    pub fn new(pattern: &str, search: bool) -> Result<Re2, String> {
        let (out, any_case) = translate(pattern)?;
        let re = match search {
            true => out,
            false => format!(r"\A(?:{out})\z"),
        };
        let re = Regex::new(&re).map_err(|e| {
            // Below a copy of the pattern.
            e.to_string().lines().last().unwrap_or_default().to_string()
        })?;
        Ok(Re2 {
            root: re.is_match(b""),
            re,
            any_case,
        })
    }

    /// Whether `path` is skipped; an error when the server may differ.
    pub fn matches(&self, path: &str) -> Result<bool, String> {
        if self.root {
            return Ok(true);
        }
        if self.any_case
            && let Some(c) = path
                .chars()
                .find(|c| NEWER_CASES.iter().any(|(a, b)| (a..=b).contains(&c)))
        {
            return Err(format!("the other case of '{c}' is new in Unicode"));
        }
        Ok(self.re.is_match(path.as_bytes()))
    }
}

/// `pattern` in the syntax of the `regex` crate, read as RE2 reads it, and
/// whether a part of it takes any case.
fn translate(pattern: &str) -> Result<(String, bool), String> {
    let mut out = String::new();
    let mut any_case = false;
    let mut s = pattern;
    while let Some(c) = s.chars().next() {
        s = &s[c.len_utf8()..];
        match c {
            '\\' => s = escape(s, &mut out)?,
            '[' => s = class(s, &mut out)?,
            // Not a repetition: plain text.
            '{' if !counted(s) => out.push_str(r"\{"),
            '(' => {
                out.push(c);
                let name = s.strip_prefix("?P<").or_else(|| s.strip_prefix("?<"));
                if let Some((_, rest)) = name.and_then(|s| s.split_once('>')) {
                    // RE2 takes names that the crate does not.
                    s = rest;
                } else if let Some(f) = s.strip_prefix('?') {
                    let flags = &f[..f.find([':', ')']).unwrap_or(f.len())];
                    if !flags.chars().all(|c| "imsU-".contains(c)) {
                        return Err(format!("'(?{flags}'"));
                    }
                    any_case |= flags.contains('i');
                }
            }
            c => out.push(c),
        }
    }
    Ok((out, any_case))
}

/// Whether `s`, after a `{`, is the rest of a repetition: `n}`, `n,}` or
/// `n,m}`, with no spaces and no leading zeros.
fn counted(s: &str) -> bool {
    let number = |n: &str| {
        n.bytes().all(|c| c.is_ascii_digit()) && !n.is_empty() && (n == "0" || !n.starts_with('0'))
    };
    match s.split_once('}').map(|(s, _)| s.split_once(',').ok_or(s)) {
        Some(Ok((n, m))) => number(n) && (m.is_empty() || number(m)),
        Some(Err(n)) => number(n),
        None => false,
    }
}

/// Writes the escape after whose `\` `s` begins; what follows it.
fn escape<'a>(s: &'a str, out: &mut String) -> Result<&'a str, String> {
    let new = match s.chars().next() {
        Some('A') => r"\A",
        Some('z') => r"\z",
        Some('b') => r"(?-u:\b)",
        Some('B') => r"(?-u:\B)",
        // Any byte.
        Some('C') => "(?s-u:.)",
        Some('Q') => {
            let (text, rest) = s[1..].split_once(r"\E").unwrap_or((&s[1..], ""));
            // `a+\Q\E?` is no lazy `a+?`.
            if text.is_empty() && rest.starts_with('?') {
                return Err(r"'\Q\E?'".into());
            }
            text.chars().for_each(|c| literal(c, out));
            return Ok(rest);
        }
        c => match c.and_then(perl) {
            Some(set) => set,
            None => {
                let (c, rest) = escaped(s)?;
                literal(c, out);
                return Ok(rest);
            }
        },
    };
    out.push_str(new);
    Ok(&s[1..])
}

/// The class `\c`: ASCII in RE2, and its `\s` has no `\v`.
fn perl(c: char) -> Option<&'static str> {
    Some(match c {
        'd' => "[0-9]",
        'D' => "[^0-9]",
        's' => r"[\t\n\f\r ]",
        'S' => r"[^\t\n\f\r ]",
        'w' => "[0-9A-Za-z_]",
        'W' => "[^0-9A-Za-z_]",
        _ => return None,
    })
}

fn literal(c: char, out: &mut String) {
    out.push_str(&format!(r"\x{{{:x}}}", c as u32));
}

/// The character that the escape after whose `\` `s` begins stands for,
/// and what follows it.
fn escaped(s: &str) -> Result<(char, &str), String> {
    let c = s.chars().next().ok_or(r"a \ at its end")?;
    let bad = || format!(r"'\{c}'");
    let digits = |s: &str, radix, max| {
        let n = s.chars().take(max).take_while(|c| c.is_digit(radix));
        n.count()
    };
    let code = |s: &str, radix| {
        let n = u32::from_str_radix(s, radix).ok();
        n.and_then(char::from_u32).ok_or_else(bad)
    };
    let rest = &s[c.len_utf8()..];
    let c = match c {
        '0'..='7' => {
            let n = digits(s, 8, 3);
            // One digit but 0 would be a backreference.
            if n == 1 && c != '0' {
                return Err(bad());
            }
            return Ok((code(&s[..n], 8)?, &s[n..]));
        }
        'x' => {
            if let Some((hex, rest)) = rest.strip_prefix('{').and_then(|s| s.split_once('}')) {
                return Ok((code(hex, 16)?, rest));
            }
            if digits(rest, 16, 2) < 2 {
                return Err(bad());
            }
            return Ok((code(&rest[..2], 16)?, &rest[2..]));
        }
        'a' => '\x07',
        'f' => '\x0c',
        'n' => '\n',
        'r' => '\r',
        't' => '\t',
        'v' => '\x0b',
        c if c.is_ascii() && !c.is_ascii_alphanumeric() => c,
        _ => return Err(bad()),
    };
    Ok((c, rest))
}

/// Writes the class after whose `[` `s` begins; what follows it. Only `]`,
/// `\`, a range's `-` and `[:name:]` are special in RE2.
fn class<'a>(mut s: &'a str, out: &mut String) -> Result<&'a str, String> {
    out.push('[');
    if let Some(r) = s.strip_prefix('^') {
        out.push('^');
        s = r;
    }
    let one = |s: &'a str| match s.strip_prefix('\\') {
        Some(s) => escaped(s),
        None => {
            let c = s.chars().next().ok_or("a [ without its ]")?;
            Ok((c, &s[c.len_utf8()..]))
        }
    };
    let mut first = true;
    loop {
        if let Some(r) = s.strip_prefix(']')
            && !first
        {
            out.push(']');
            return Ok(r);
        }
        first = false;
        if s.starts_with("[:")
            && let Some(n) = s[2..].find(":]")
        {
            out.push_str(&s[..n + 4]);
            s = &s[n + 4..];
            continue;
        }
        if let Some(c) = s.strip_prefix('\\').and_then(|s| s.chars().next())
            && let Some(set) = perl(c)
        {
            out.push_str(set);
            s = &s[2..];
            continue;
        }
        let (lo, r) = one(s)?;
        s = r;
        literal(lo, out);
        if let Some(r) = s.strip_prefix('-')
            && !r.is_empty()
            && !r.starts_with(']')
        {
            let (hi, r) = one(r)?;
            s = r;
            out.push('-');
            literal(hi, out);
        }
    }
}
