//! JSON text, read as the server reads it: an object at the top, no key
//! twice in an object, no NaN or Infinity, no number past the range of a
//! double, and no nesting deeper than [`MAX_DEPTH`].

use std::borrow::Cow;
use std::collections::HashSet;

/// The deepest an object or array may be nested, the outermost at depth 1:
/// the server's `input_format_json_max_depth`, and the limit for Python
/// values too.
pub use crate::paths::MAX_DEPTH;

/// A JSON value; a number is its text.
#[derive(Debug, PartialEq)]
pub enum J<'a> {
    Null,
    Bool(bool),
    Num(&'a str),
    Str(Cow<'a, str>),
    Arr(Vec<J<'a>>),
    Obj(Vec<(Cow<'a, str>, J<'a>)>),
}

/// The object `s` holds.
pub fn parse(s: &str) -> Result<Vec<(Cow<'_, str>, J<'_>)>, String> {
    let mut p = Parser {
        s,
        b: s.as_bytes(),
        i: 0,
    };
    // The server skips a byte order mark.
    if s.starts_with('\u{feff}') {
        p.i = 3;
    }
    p.ws();
    if p.peek() != Some(b'{') {
        return Err(p.err("JSON text that is not an object"));
    }
    let v = p.value()?;
    p.ws();
    if p.i != p.b.len() {
        return Err(p.err("text after the JSON object"));
    }
    match v {
        J::Obj(o) => Ok(o),
        _ => unreachable!("an object was seen"),
    }
}

/// An array or object being read, and for an object the key of the value
/// being read.
enum Open<'a> {
    Arr(Vec<J<'a>>),
    Obj(Vec<(Cow<'a, str>, J<'a>)>, Cow<'a, str>, Keys<'a>),
}

/// The keys of an object with more than [`FEW`]; empty for one with fewer,
/// whose keys are compared one by one.
type Keys<'a> = HashSet<Cow<'a, str>>;

/// The most keys that are compared one by one, faster than hashing them.
pub const FEW: usize = 32;

struct Parser<'a> {
    s: &'a str,
    b: &'a [u8],
    i: usize,
}

impl<'a> Parser<'a> {
    fn err(&self, what: &str) -> String {
        format!("{what} at byte {}", self.i)
    }

    fn peek(&self) -> Option<u8> {
        self.b.get(self.i).copied()
    }

    fn ws(&mut self) {
        while let Some(b' ' | b'\t' | b'\n' | b'\r') = self.peek() {
            self.i += 1;
        }
    }

    fn eat(&mut self, c: u8) -> Result<(), String> {
        self.ws();
        if self.peek() != Some(c) {
            return Err(self.err(&format!("expected '{}'", c as char)));
        }
        self.i += 1;
        Ok(())
    }

    fn word(&mut self, w: &str, v: J<'a>) -> Result<J<'a>, String> {
        if !self.b[self.i..].starts_with(w.as_bytes()) {
            return Err(self.err("not JSON"));
        }
        self.i += w.len();
        Ok(v)
    }

    /// The value at the cursor. Arrays and objects are read with a stack
    /// of their own, not by recursion: no nesting can overflow the thread's.
    fn value(&mut self) -> Result<J<'a>, String> {
        let mut open: Vec<Open<'a>> = Vec::new();
        loop {
            // A value starts here: a scalar, or an array or object to open.
            self.ws();
            let mut v = match self.peek() {
                Some(b'{' | b'[') if open.len() >= MAX_DEPTH => {
                    return Err(self.err(&format!("JSON text nested deeper than {MAX_DEPTH}")));
                }
                Some(b'{') => {
                    self.i += 1;
                    self.ws();
                    if self.peek() == Some(b'}') {
                        self.i += 1;
                        J::Obj(Vec::new())
                    } else {
                        let k = self.key(&[], &mut Keys::new())?;
                        open.push(Open::Obj(Vec::new(), k, Keys::new()));
                        continue;
                    }
                }
                Some(b'[') => {
                    self.i += 1;
                    self.ws();
                    if self.peek() == Some(b']') {
                        self.i += 1;
                        J::Arr(Vec::new())
                    } else {
                        open.push(Open::Arr(Vec::new()));
                        continue;
                    }
                }
                Some(b'"') => J::Str(self.string()?),
                Some(b't') => self.word("true", J::Bool(true))?,
                Some(b'f') => self.word("false", J::Bool(false))?,
                Some(b'n') => self.word("null", J::Null)?,
                Some(b'-' | b'0'..=b'9') => self.number()?,
                None => return Err(self.err("unexpected end of JSON text")),
                _ => return Err(self.err("not JSON")),
            };
            // `v` is whole: put it in what is open, closing what it ends.
            loop {
                match open.last_mut() {
                    None => return Ok(v),
                    Some(Open::Arr(a)) => {
                        a.push(v);
                        self.ws();
                        match self.peek() {
                            Some(b',') => {
                                self.i += 1;
                                break;
                            }
                            Some(b']') => {
                                self.i += 1;
                                let Some(Open::Arr(a)) = open.pop() else {
                                    unreachable!("an array is open")
                                };
                                v = J::Arr(a);
                            }
                            _ => return Err(self.err("expected ',' or ']'")),
                        }
                    }
                    Some(Open::Obj(o, k, keys)) => {
                        o.push((std::mem::take(k), v));
                        self.ws();
                        match self.peek() {
                            Some(b',') => {
                                self.i += 1;
                                *k = self.key(o, keys)?;
                                break;
                            }
                            Some(b'}') => {
                                self.i += 1;
                                let Some(Open::Obj(o, ..)) = open.pop() else {
                                    unreachable!("an object is open")
                                };
                                v = J::Obj(o);
                            }
                            _ => return Err(self.err("expected ',' or '}'")),
                        }
                    }
                }
            }
        }
    }

    /// A key at the cursor, not one of `seen`'s, and its ':'. `keys` is kept
    /// from one key of the object to the next.
    fn key(
        &mut self,
        seen: &[(Cow<'a, str>, J<'a>)],
        keys: &mut Keys<'a>,
    ) -> Result<Cow<'a, str>, String> {
        self.ws();
        if self.peek() != Some(b'"') {
            return Err(self.err("expected a key"));
        }
        let at = self.i;
        let k = self.string()?;
        let twice = if seen.len() <= FEW {
            seen.iter().any(|(x, _)| *x == k)
        } else {
            if keys.is_empty() {
                keys.extend(seen.iter().map(|(x, _)| x.clone()));
            }
            !keys.insert(k.clone())
        };
        if twice {
            self.i = at;
            return Err(self.err(&format!("key \"{k}\" given twice")));
        }
        self.eat(b':')?;
        Ok(k)
    }

    /// A number, as JSON writes one; a float must be finite as a double.
    fn number(&mut self) -> Result<J<'a>, String> {
        let start = self.i;
        let digits = |p: &mut Self| {
            let s = p.i;
            while p.peek().is_some_and(|c| c.is_ascii_digit()) {
                p.i += 1;
            }
            p.i - s
        };
        if self.peek() == Some(b'-') {
            self.i += 1;
        }
        let int_at = self.i;
        let n = digits(self);
        if n == 0 || (n > 1 && self.b[int_at] == b'0') {
            self.i = start;
            return Err(self.err("not a JSON number"));
        }
        let mut float = false;
        if self.peek() == Some(b'.') {
            self.i += 1;
            float = true;
            if digits(self) == 0 {
                return Err(self.err("not a JSON number"));
            }
        }
        if let Some(b'e' | b'E') = self.peek() {
            self.i += 1;
            float = true;
            if let Some(b'+' | b'-') = self.peek() {
                self.i += 1;
            }
            if digits(self) == 0 {
                return Err(self.err("not a JSON number"));
            }
        }
        let t = &self.s[start..self.i];
        if float && !t.parse::<f64>().is_ok_and(f64::is_finite) {
            self.i = start;
            return Err(self.err(&format!("{t} is out of range for Float64")));
        }
        Ok(J::Num(t))
    }

    /// A string at the cursor, its escapes read.
    fn string(&mut self) -> Result<Cow<'a, str>, String> {
        self.i += 1;
        let start = self.i;
        let mut out: Option<String> = None;
        loop {
            let Some(c) = self.peek() else {
                return Err(self.err("unexpected end of JSON text in a string"));
            };
            match c {
                b'"' => {
                    let s = match out {
                        Some(o) => Cow::Owned(o),
                        None => Cow::Borrowed(&self.s[start..self.i]),
                    };
                    self.i += 1;
                    return Ok(s);
                }
                b'\\' => {
                    let o = out.get_or_insert_with(|| self.s[start..self.i].to_string());
                    let at = self.i;
                    self.i += 1;
                    let e = self.peek();
                    self.i += 1;
                    match e {
                        Some(b'"') => o.push('"'),
                        Some(b'\\') => o.push('\\'),
                        Some(b'/') => o.push('/'),
                        Some(b'b') => o.push('\u{8}'),
                        Some(b'f') => o.push('\u{c}'),
                        Some(b'n') => o.push('\n'),
                        Some(b'r') => o.push('\r'),
                        Some(b't') => o.push('\t'),
                        Some(b'u') => {
                            let hi = self.hex4()?;
                            let ch = if (0xD800..0xDC00).contains(&hi) {
                                if !self.b[self.i..].starts_with(b"\\u") {
                                    self.i = at;
                                    return Err(self.err("a lone surrogate"));
                                }
                                self.i += 2;
                                let lo = self.hex4()?;
                                if !(0xDC00..0xE000).contains(&lo) {
                                    self.i = at;
                                    return Err(self.err("a lone surrogate"));
                                }
                                0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00)
                            } else if (0xDC00..0xE000).contains(&hi) {
                                self.i = at;
                                return Err(self.err("a lone surrogate"));
                            } else {
                                hi
                            };
                            o.push(char::from_u32(ch).expect("a scalar value"));
                        }
                        _ => {
                            self.i = at;
                            return Err(self.err("not a JSON escape"));
                        }
                    }
                }
                0..0x20 => return Err(self.err("a control character in a string")),
                _ => {
                    let len = self.s[self.i..].chars().next().map_or(1, char::len_utf8);
                    if let Some(o) = &mut out {
                        o.push_str(&self.s[self.i..self.i + len]);
                    }
                    self.i += len;
                }
            }
        }
    }

    fn hex4(&mut self) -> Result<u32, String> {
        let h = self
            .s
            .get(self.i..self.i + 4)
            .and_then(|h| u32::from_str_radix(h, 16).ok())
            .filter(|_| self.b[self.i..self.i + 4].iter().all(u8::is_ascii_hexdigit))
            .ok_or_else(|| self.err("not a JSON escape"))?;
        self.i += 4;
        Ok(h)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_objects_as_the_server() {
        let o =
            parse(r#" {"a": [1, -2.5e3, "x\u00e9\ud83d\ude00\n"], "b": {"c": null, "d": true}} "#)
                .unwrap();
        assert_eq!(o[0].0, "a");
        assert_eq!(
            o[0].1,
            J::Arr(vec![J::Num("1"), J::Num("-2.5e3"), J::Str("xé😀\n".into())])
        );
        assert_eq!(
            o[1].1,
            J::Obj(vec![("c".into(), J::Null), ("d".into(), J::Bool(true))])
        );
        assert_eq!(parse("{}").unwrap(), vec![]);
    }

    #[test]
    fn refuses_what_the_server_refuses() {
        for (s, m) in [
            (r#"{"a":1,"a":2}"#, "given twice"),
            (r#"{"b":{"a":1,"a":{}}}"#, "given twice"),
            (r#"{"a":1e400}"#, "out of range"),
            (r#"{"a":[-1e309]}"#, "out of range"),
            (r#"{"a":NaN}"#, "not JSON"),
            (r#"{"a":Infinity}"#, "not JSON"),
            (r#"{"a":-Infinity}"#, "not a JSON number"),
            (r#"{"a":01}"#, "not a JSON number"),
            (r#"{"a":1.}"#, "not a JSON number"),
            (r#"{"a":"\ud800"}"#, "lone surrogate"),
            (r#"{"a":"\udc00x"}"#, "lone surrogate"),
            (r#"{"a":"\ud800\u0041"}"#, "lone surrogate"),
            (r#"{"a":"\x"}"#, "not a JSON escape"),
            ("{\"a\":\"\t\"}", "control character"),
            (r#"{"a":1} x"#, "text after"),
            (r#"{"a":1"#, "expected ','"),
            ("\u{feff}\u{feff}{}", "not an object"),
            ("[1]", "not an object"),
            ("", "not an object"),
        ] {
            let e = parse(s).unwrap_err();
            assert!(e.contains(m), "{s}: {e}");
        }
    }

    #[test]
    fn nesting_stops_at_the_server_limit() {
        let n = MAX_DEPTH;
        let ok = "{\"a\":".repeat(n) + "1" + &"}".repeat(n);
        assert!(parse(&ok).is_ok());
        let ok = "{\"a\":".to_string() + &"[".repeat(n - 1) + "1" + &"]".repeat(n - 1) + "}";
        assert!(parse(&ok).is_ok());
        let deep = "{\"a\":".repeat(n + 1) + "1" + &"}".repeat(n + 1);
        assert!(parse(&deep).unwrap_err().contains("deeper than 1000"));
        let deep = "[".repeat(100_000);
        let deep = "{\"a\":".to_string() + &deep;
        assert!(parse(&deep).unwrap_err().contains("deeper than 1000"));
    }
}
