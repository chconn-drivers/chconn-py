//! Variant, Dynamic and JSON columns as JSON text, one string per row.
//!
//! Values are written as ClickHouse's JSON output writes them by default,
//! except that 64-bit and wider integers and decimals are always bare
//! numbers, and DateTime and DateTime64 are ISO 8601 instants in UTC
//! (`2024-01-01T00:00:00Z`): the zone a value is shown in would need a time
//! zone database. NaN and infinities are `null`, which JSON has in their
//! place. A Map is an object, its keys as text; a Tuple is an object when
//! every element is named, else an array.

use std::cell::RefCell;
use std::io::Write;
use std::net::{Ipv4Addr, Ipv6Addr};

use chconn::Error;
use chconn::codec::column::{AnyColumn, DynValue, JsonValue, decode_shared};
use chconn::codec::types::ChType;

use crate::paths::{Node, Paths};
use crate::schema::{resolved, variant_members};
use crate::text;

/// Writes the JSON text of rows of column `name`, a column of type `ty`.
pub struct Writer<'a> {
    name: &'a str,
    /// For the declared members of each Variant type met, the index of the
    /// member of each discriminator.
    variants: RefCell<Vec<(Vec<ChType>, Vec<usize>)>>,
}

impl<'a> Writer<'a> {
    pub fn new(name: &'a str) -> Writer<'a> {
        Writer {
            name,
            variants: RefCell::default(),
        }
    }

    /// The member of `Variant(members)` of discriminator `d`.
    fn member<'t>(&self, members: &'t [ChType], d: u8) -> Option<&'t ChType> {
        let mut known = self.variants.borrow_mut();
        let k = known.iter().position(|(m, _)| m == members);
        let k = k.unwrap_or_else(|| {
            let order = variant_members(members);
            let at = |t: &ChType| members.iter().position(|m| std::ptr::eq(m, t));
            let order = order.into_iter().filter_map(at).collect();
            known.push((members.to_vec(), order));
            known.len() - 1
        });
        members.get(*known[k].1.get(usize::from(d))?)
    }

    /// Whether row `i` of a top-level `col` is NULL: a Variant or Dynamic
    /// row of no type.
    pub fn is_null(&self, col: &AnyColumn, i: usize) -> bool {
        match col {
            AnyColumn::Variant(v) => v.discriminator(i).is_none(),
            AnyColumn::Dynamic(d) => matches!(d.get(i), DynValue::Null),
            _ => false,
        }
    }

    /// Appends row `i` of `col`, of type `ty`, to `out` as JSON text.
    pub fn value(
        &self,
        out: &mut Vec<u8>,
        col: &AnyColumn,
        ty: &ChType,
        i: usize,
    ) -> Result<(), Error> {
        use AnyColumn as A;
        use ChType as T;
        let ty = resolved(ty);
        // Writing to a Vec cannot fail.
        let w = |out: &mut Vec<u8>, v: &dyn std::fmt::Display| {
            let _ = write!(out, "{v}");
        };
        match (col, &*ty) {
            (A::Nullable(n), T::Nullable(t)) => {
                if n.nulls()[i] != 0 {
                    out.extend_from_slice(b"null");
                } else {
                    self.value(out, n.inner(), t, i)?;
                }
            }
            (A::I8(c), T::Int8) => w(out, &c.values()[i]),
            (A::I16(c), T::Int16) => w(out, &c.values()[i]),
            (A::I32(c), T::Int32) => w(out, &c.values()[i]),
            (A::I64(c), T::Int64 | T::Interval(_)) => w(out, &c.values()[i]),
            (A::I128(c), T::Int128) => w(out, &c.values()[i]),
            (A::I256(c), T::Int256) => w(out, &c.values()[i]),
            (A::U8(c), T::UInt8) => w(out, &c.values()[i]),
            (A::U16(c), T::UInt16) => w(out, &c.values()[i]),
            (A::U32(c), T::UInt32) => w(out, &c.values()[i]),
            (A::U64(c), T::UInt64) => w(out, &c.values()[i]),
            (A::U128(c), T::UInt128) => w(out, &c.values()[i]),
            (A::U256(c), T::UInt256) => w(out, &c.values()[i]),
            (A::F32(c), T::Float32) => float(out, c.values()[i].is_finite(), &c.values()[i]),
            (A::Bf16(c), T::BFloat16) => {
                let x = c.values()[i].to_f32();
                float(out, x.is_finite(), &x);
            }
            (A::F64(c), T::Float64) => float(out, c.values()[i].is_finite(), &c.values()[i]),
            (A::Bool(c), T::Bool) => {
                out.extend_from_slice(if c.values()[i] != 0 {
                    b"true"
                } else {
                    b"false"
                });
            }
            (A::Str(s), T::String) => self.string(out, s.get(i), i)?,
            (A::FixedStr(f), T::FixedString(_)) => self.string(out, f.get(i), i)?,
            (A::FixedStr(f), T::Ipv6) => {
                let b: [u8; 16] = f
                    .get(i)
                    .try_into()
                    .map_err(|_| self.corrupt("IPv6 width"))?;
                quoted(out, &Ipv6Addr::from(b).to_string());
            }
            (A::U32(c), T::Ipv4) => quoted(out, &Ipv4Addr::from(c.values()[i]).to_string()),
            (A::Uuid(u), T::Uuid) => quoted(out, &text::uuid(&u.get(i))),
            (A::U16(c), T::Date) => quoted(out, &text::date(c.values()[i].into())),
            (A::I32(c), T::Date32) => quoted(out, &text::date(c.values()[i].into())),
            (A::U32(c), T::DateTime(_)) => quoted(out, &text::iso_utc(c.values()[i].into(), 0)),
            (A::I64(c), T::DateTime64(p, _)) => quoted(out, &text::iso_utc(c.values()[i], *p)),
            (A::I32(c), T::Time) => quoted(out, &text::time(c.values()[i].into(), 0)),
            (A::I64(c), T::Time64(p)) => quoted(out, &text::time(c.values()[i], *p)),
            (A::I32(c), T::Decimal(_, s)) => decimal(out, c.values()[i], *s),
            (A::I64(c), T::Decimal(_, s)) => decimal(out, c.values()[i], *s),
            (A::I128(c), T::Decimal(_, s)) => decimal(out, c.values()[i], *s),
            (A::I256(c), T::Decimal(_, s)) => decimal(out, c.values()[i], *s),
            (A::I8(c), T::Enum8(names)) => self.enum_name(out, c.values()[i], names)?,
            (A::I16(c), T::Enum16(names)) => self.enum_name(out, c.values()[i], names)?,
            (A::Nothing(_), T::Nothing) => out.extend_from_slice(b"null"),
            (A::LowCardinality(lc), T::LowCardinality(t)) => {
                let k = lc.keys()[i] as usize;
                match (lc.dict(), &**t) {
                    (A::Nullable(_), T::Nullable(_)) if k == 0 => out.extend_from_slice(b"null"),
                    (A::Nullable(d), T::Nullable(t)) => self.value(out, d.inner(), t, k)?,
                    (d, t) => self.value(out, d, t, k)?,
                }
            }
            (A::Array(a), T::Array(t)) => {
                out.push(b'[');
                for (n, j) in a.range(i).enumerate() {
                    if n > 0 {
                        out.push(b',');
                    }
                    self.value(out, a.inner(), t, j)?;
                }
                out.push(b']');
            }
            (A::Map(m), T::Map(kt, vt)) => {
                out.push(b'{');
                let mut key = Vec::new();
                for (n, j) in m.range(i).enumerate() {
                    if n > 0 {
                        out.push(b',');
                    }
                    key.clear();
                    self.value(&mut key, m.keys(), kt, j)?;
                    // A key is a JSON string: a key that is not one is
                    // written as the text of its JSON.
                    if key.first() == Some(&b'"') {
                        out.extend_from_slice(&key);
                    } else {
                        escape(out, &String::from_utf8_lossy(&key));
                    }
                    out.push(b':');
                    self.value(out, m.values(), vt, j)?;
                }
                out.push(b'}');
            }
            (A::Tuple(t), T::Tuple(elems)) => {
                let cols = t.columns();
                if cols.len() != elems.len() {
                    return Err(self.corrupt("tuple arity"));
                }
                let named = elems.iter().all(|(n, _)| n.is_some());
                out.push(if named { b'{' } else { b'[' });
                for (k, (c, (n, et))) in cols.iter().zip(elems).enumerate() {
                    if k > 0 {
                        out.push(b',');
                    }
                    if let Some(n) = n.as_deref().filter(|_| named) {
                        escape(out, n);
                        out.push(b':');
                    }
                    self.value(out, c, et, i)?;
                }
                out.push(if named { b'}' } else { b']' });
            }
            (A::Variant(v), T::Variant(members)) => match v.discriminator(i) {
                None => out.extend_from_slice(b"null"),
                Some(d) => {
                    let mt = self
                        .member(members, d)
                        .ok_or_else(|| self.corrupt(format!("Variant member {d}")))?;
                    self.value(out, v.variant(d), mt, v.offset(i))?;
                }
            },
            (A::Dynamic(d), T::Dynamic { .. }) => match d.get(i) {
                DynValue::Typed { ty, col, row } => self.value(out, col, ty, row)?,
                DynValue::Shared(b) => self.shared(out, b)?,
                _ => out.extend_from_slice(b"null"),
            },
            (A::Json(_), T::Json(_)) => self.object(out, col, i)?,
            (_, ty) => {
                return Err(Error::Unsupported(format!(
                    "column `{}`: {ty} as JSON text",
                    self.name
                )));
            }
        }
        Ok(())
    }

    /// A value of a Dynamic's shared variant or a JSON's shared data.
    fn shared(&self, out: &mut Vec<u8>, b: &[u8]) -> Result<(), Error> {
        let (ty, col) = decode_shared(b).map_err(|e| self.in_column(e))?;
        self.value(out, &col, &ty, 0)
    }

    /// Row `i` of the JSON column `col`: its typed paths (NULL ones as
    /// `null`), then the other paths that have a value, as nested objects.
    fn object(&self, out: &mut Vec<u8>, col: &AnyColumn, i: usize) -> Result<(), Error> {
        let AnyColumn::Json(j) = col else {
            unreachable!("called for JSON columns only")
        };
        let mut root: Paths<Vec<u8>> = Paths::default();
        for path in j.paths() {
            let mut v = Vec::new();
            // A dynamic path's NULL is `Null`: the path is absent. A typed
            // path is always `Typed`, its NULL written as `null`.
            match j.get(path, i) {
                JsonValue::Typed { ty, col, row } => self.value(&mut v, col, ty, row)?,
                JsonValue::Shared(b) => {
                    let (ty, c) = decode_shared(b).map_err(|e| self.in_column(e))?;
                    if ty == ChType::Nothing {
                        continue;
                    }
                    self.value(&mut v, &c, &ty, 0)?;
                }
                _ => continue,
            }
            root.insert(path, v);
        }
        for (path, b) in j.shared(i) {
            let (ty, c) = decode_shared(b).map_err(|e| self.in_column(e))?;
            if ty == ChType::Nothing {
                continue;
            }
            let mut v = Vec::new();
            self.value(&mut v, &c, &ty, 0)?;
            root.insert(&String::from_utf8_lossy(path), v);
        }
        write_obj(out, &root.into_obj());
        Ok(())
    }

    fn string(&self, out: &mut Vec<u8>, b: &[u8], i: usize) -> Result<(), Error> {
        let s = std::str::from_utf8(b).map_err(|_| {
            Error::Unsupported(format!(
                "column `{}` row {i} has a value that is not valid UTF-8; \
                 binary strings are not supported yet",
                self.name
            ))
        })?;
        escape(out, s);
        Ok(())
    }

    fn enum_name<V: Copy + PartialEq + std::fmt::Display>(
        &self,
        out: &mut Vec<u8>,
        v: V,
        names: &[(String, V)],
    ) -> Result<(), Error> {
        let (n, _) = names
            .iter()
            .find(|(_, x)| *x == v)
            .ok_or_else(|| self.corrupt(format!("{v} is not in the enum")))?;
        escape(out, n);
        Ok(())
    }

    fn corrupt(&self, what: impl std::fmt::Display) -> Error {
        Error::Corrupt(format!("column `{}`: {what}", self.name))
    }

    /// `e`, naming the column.
    fn in_column(&self, e: Error) -> Error {
        match e {
            Error::Unsupported(m) => Error::Unsupported(format!("column `{}`: {m}", self.name)),
            Error::Corrupt(m) => self.corrupt(m),
            e => e,
        }
    }
}

fn float(out: &mut Vec<u8>, finite: bool, v: &dyn std::fmt::Debug) {
    if finite {
        // `Debug` writes the shortest text that reads back as the same
        // value, with an exponent for very large and small ones: valid JSON.
        // A whole number goes without its `.0`, as ClickHouse writes it.
        let start = out.len();
        let _ = write!(out, "{v:?}");
        if out[start..].ends_with(b".0") {
            out.truncate(out.len() - 2);
        }
    } else {
        out.extend_from_slice(b"null");
    }
}

/// The decimal of unscaled value `v` and scale `s` as a bare number,
/// without trailing zeros, as ClickHouse writes it.
fn decimal(out: &mut Vec<u8>, v: impl std::fmt::Display, s: u8) {
    let t = text::scaled(&v.to_string(), s);
    let t = match t.contains('.') {
        true => t.trim_end_matches('0').trim_end_matches('.'),
        false => &t,
    };
    out.extend_from_slice(t.as_bytes());
}

fn quoted(out: &mut Vec<u8>, s: &str) {
    escape(out, s);
}

/// `s` as a JSON string.
fn escape(out: &mut Vec<u8>, s: &str) {
    out.push(b'"');
    for c in s.chars() {
        match c {
            '"' => out.extend_from_slice(b"\\\""),
            '\\' => out.extend_from_slice(b"\\\\"),
            '\n' => out.extend_from_slice(b"\\n"),
            '\r' => out.extend_from_slice(b"\\r"),
            '\t' => out.extend_from_slice(b"\\t"),
            c if u32::from(c) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => {
                let mut b = [0; 4];
                out.extend_from_slice(c.encode_utf8(&mut b).as_bytes());
            }
        }
    }
    out.push(b'"');
}

fn write_obj(out: &mut Vec<u8>, m: &[(String, Node<Vec<u8>>)]) {
    out.push(b'{');
    for (n, (k, node)) in m.iter().enumerate() {
        if n > 0 {
            out.push(b',');
        }
        escape(out, k);
        out.push(b':');
        match node {
            Node::Leaf(v) => out.extend_from_slice(v),
            Node::Obj(o) => write_obj(out, o),
        }
    }
    out.push(b'}');
}

#[cfg(test)]
mod tests {
    use super::*;
    use chconn::codec::types::parse;

    #[test]
    fn escapes_and_objects() {
        let mut out = Vec::new();
        escape(&mut out, "a\"b\\\u{1}é");
        assert_eq!(out, b"\"a\\\"b\\\\\\u0001\xc3\xa9\"");
        let mut m = Paths::default();
        m.insert("a.b", b"1".to_vec());
        m.insert("c", b"\"x\"".to_vec());
        m.insert("c.d", b"2".to_vec());
        out.clear();
        write_obj(&mut out, &m.into_obj());
        assert_eq!(out, br#"{"a":{"b":1},"c":"x","c.d":2}"#);
    }

    #[test]
    fn scalars_as_clickhouse_writes_them() {
        let w = Writer::new("c");
        let one = |t: &str, f: &dyn Fn(&mut AnyColumn)| {
            let ty = parse(t).unwrap();
            let mut c = AnyColumn::for_type(&ty).unwrap();
            f(&mut c);
            let mut out = Vec::new();
            w.value(&mut out, &c, &ty, 0).unwrap();
            String::from_utf8(out).unwrap()
        };
        let num = |c: &mut AnyColumn| match c {
            AnyColumn::F64(c) => c.push(f64::NAN),
            AnyColumn::I64(c) => c.push(-1_500),
            AnyColumn::I32(c) => c.push(-61),
            _ => unreachable!(),
        };
        assert_eq!(one("Float64", &num), "null");
        assert_eq!(one("Time64(3)", &num), "\"-00:00:01.500\"");
        assert_eq!(one("Time", &num), "\"-00:01:01\"");
        assert_eq!(one("Decimal(18, 3)", &num), "-1.5");
        assert_eq!(one("Decimal(18, 2)", &num), "-15");
        assert_eq!(one("DateTime64(3)", &num), "\"1969-12-31T23:59:58.500Z\"");
        assert_eq!(one("IntervalDay", &num), "-1500");
        for (x, text) in [(2.0, "2"), (-0.0, "-0"), (1.5, "1.5"), (1e300, "1e300")] {
            let f = |c: &mut AnyColumn| match c {
                AnyColumn::F64(c) => c.push(x),
                _ => unreachable!(),
            };
            assert_eq!(one("Float64", &f), text);
        }
    }
}
