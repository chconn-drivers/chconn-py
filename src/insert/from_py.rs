//! Python values into columns, one value at a time, on the caller's thread
//! with the GIL held. The target type comes from the server's insert header.

use chconn::codec::column::{AnyColumn, Column};
use chconn::codec::types::ChType;
use pyo3::PyTypeInfo;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyInt, PyString};

/// Why a value was refused: a message for the caller to put after the
/// column and row.
pub type Bad = String;

/// What converting values needs: the Python classes and constants.
pub struct Cx {
    date: Py<PyAny>,
    datetime: Py<PyAny>,
    utc: Py<PyAny>,
    aware_epoch: Py<PyAny>,
    naive_epoch: Py<PyAny>,
    /// The last datetime was naive: try the naive epoch first.
    last_naive: bool,
    decimal: Py<PyAny>,
    /// A context wide enough for any Decimal(76, S) to scale exactly.
    decimal_cx: Py<PyAny>,
    uuid: Py<PyAny>,
    ipv4: Py<PyAny>,
    ipv6: Py<PyAny>,
    /// Scratch for padding a `FixedString` value.
    buf: Vec<u8>,
}

impl Cx {
    pub fn new(py: Python<'_>) -> PyResult<Cx> {
        let dt = py.import("datetime")?;
        let cls = dt.getattr("datetime")?;
        let utc = dt.getattr("timezone")?.getattr("utc")?;
        let dec = py.import("decimal")?;
        let ip = py.import("ipaddress")?;
        // Scaling must be exact: a value with more digits than the context
        // holds raises instead of being rounded.
        let kw = PyDict::new(py);
        kw.set_item("prec", 200)?;
        kw.set_item(
            "traps",
            pyo3::types::PyList::new(
                py,
                [
                    dec.getattr("Inexact")?,
                    dec.getattr("Rounded")?,
                    dec.getattr("InvalidOperation")?,
                ],
            )?,
        )?;
        Ok(Cx {
            date: dt.getattr("date")?.unbind(),
            datetime: cls.clone().unbind(),
            utc: utc.clone().unbind(),
            aware_epoch: cls.call1((1970, 1, 1, 0, 0, 0, 0, utc))?.unbind(),
            naive_epoch: cls.call1((1970, 1, 1))?.unbind(),
            last_naive: false,
            decimal: dec.getattr("Decimal")?.unbind(),
            decimal_cx: dec.getattr("Context")?.call((), Some(&kw))?.unbind(),
            uuid: py.import("uuid")?.getattr("UUID")?.unbind(),
            ipv4: ip.getattr("IPv4Address")?.unbind(),
            ipv6: ip.getattr("IPv6Address")?.unbind(),
            buf: Vec::new(),
        })
    }

    /// Microseconds since the epoch of the `datetime` `v`, naive read as
    /// UTC; `None` when `v` is no datetime. (A timedelta's fields are read
    /// in Rust: dividing it in Python is several times slower.)
    fn micros(&mut self, v: &Bound<'_, PyAny>) -> Option<i64> {
        let py = v.py();
        for _ in 0..2 {
            let epoch = if self.last_naive {
                &self.naive_epoch
            } else {
                &self.aware_epoch
            };
            let Ok(d) = v.sub(epoch.bind(py)) else {
                self.last_naive = !self.last_naive;
                continue;
            };
            let field = |n: &Bound<'_, PyString>| d.getattr(n).ok()?.extract::<i64>().ok();
            let days = field(intern!(py, "days"))?;
            let secs = field(intern!(py, "seconds"))?;
            let us = field(intern!(py, "microseconds"))?;
            return days
                .checked_mul(86_400)?
                .checked_add(secs)?
                .checked_mul(1_000_000)?
                .checked_add(us);
        }
        None
    }
}

/// `v`'s type, with its module unless it is a builtin (`numpy.bool`).
fn type_name(v: &Bound<'_, PyAny>) -> String {
    v.get_type()
        .fully_qualified_name()
        .map_or_else(|_| "?".into(), |n| n.to_string())
}

/// Whether `v` is a NumPy bool, which has no `__index__` in NumPy 2.
fn is_numpy_bool(v: &Bound<'_, PyAny>) -> bool {
    matches!(type_name(v).as_str(), "numpy.bool" | "numpy.bool_")
}

fn expected(what: &str, v: &Bound<'_, PyAny>) -> Bad {
    format!("expected {what}, got {}", type_name(v))
}

pub fn out_of_range(v: impl std::fmt::Display, ty: &ChType) -> Bad {
    format!("{v} is out of range for {ty}")
}

/// `v` through `__index__` (NumPy integer scalars, say); not a `float`.
fn index<'py>(v: &Bound<'py, PyAny>) -> Result<Bound<'py, PyInt>, Bad> {
    if v.is_instance_of::<pyo3::types::PyFloat>() {
        return Err(expected("int", v));
    }
    if is_numpy_bool(v) {
        let b = v.is_truthy().map_err(|e| e.to_string())?;
        return Ok(PyInt::new(v.py(), u8::from(b)));
    }
    // SAFETY: GIL held (`v` is bound); the result is a new reference or
    // null with an error set.
    let i = unsafe { Bound::from_owned_ptr_or_err(v.py(), pyo3::ffi::PyNumber_Index(v.as_ptr())) };
    match i {
        Ok(i) => Ok(i.cast_into::<PyInt>().map_err(|e| e.to_string())?),
        Err(_) => Err(expected("int", v)),
    }
}

/// `v` as an integer of type `T`, range-checked against `ty`: an `int`, a
/// `bool`, or anything with `__index__`.
fn int_as<T: TryFrom<i64> + TryFrom<u64>>(v: &Bound<'_, PyAny>, ty: &ChType) -> Result<T, Bad> {
    let owned;
    let i = match v.cast::<PyInt>() {
        Ok(i) => i,
        Err(_) => {
            owned = index(v)?;
            &owned
        }
    };
    // Not i128: its conversion is slow under the stable ABI.
    let x = match i.extract::<i64>() {
        Ok(x) => T::try_from(x).ok(),
        Err(_) => i.extract::<u64>().ok().and_then(|x| T::try_from(x).ok()),
    };
    x.ok_or_else(|| out_of_range(i, ty))
}

/// `v` as an `int` for a DateTime: an `int`, or anything else with
/// `__index__` (a NumPy integer) that is not a `datetime`.
fn epoch<'py>(v: &Bound<'py, PyAny>, cx: &Cx) -> Option<Bound<'py, PyInt>> {
    if let Ok(i) = v.cast::<PyInt>() {
        return Some(i.clone());
    }
    if v.is_instance(cx.datetime.bind(v.py())).unwrap_or(false) {
        return None;
    }
    index(v).ok()
}

/// The bytes of a `str` (UTF-8) or `bytes` value.
fn bytes_of<'a>(v: &'a Bound<'_, PyAny>) -> Result<&'a [u8], Bad> {
    if let Ok(s) = v.cast::<PyString>() {
        return s.to_str().map(str::as_bytes).map_err(|e| e.to_string());
    }
    if let Ok(b) = v.cast::<PyBytes>() {
        return Ok(b.as_bytes());
    }
    Err(expected("str or bytes", v))
}

/// `v`, or `cls(v)` when `v` is a `str`; it must then be a `cls`.
fn parsed<'py>(
    v: &Bound<'py, PyAny>,
    cls: &Py<PyAny>,
    what: &str,
) -> Result<Bound<'py, PyAny>, Bad> {
    let cls = cls.bind(v.py());
    let v = if v.is_instance_of::<PyString>() {
        cls.call1((v,)).map_err(|e| format!("{v}: {e}"))?
    } else {
        v.clone()
    };
    if !v.is_instance(cls).unwrap_or(false) {
        return Err(expected(what, &v));
    }
    Ok(v)
}

/// The name or value `v` of an enum with `pairs`, as its value.
fn enum_value<T: Copy + PartialEq + std::fmt::Display + TryFrom<i64>>(
    v: &Bound<'_, PyAny>,
    pairs: &[(String, T)],
    ty: &ChType,
) -> Result<T, Bad> {
    if let Ok(s) = v.cast::<PyString>() {
        let s = s.to_str().map_err(|e| e.to_string())?;
        return pairs
            .iter()
            .find(|(n, _)| n == s)
            .map(|&(_, x)| x)
            .ok_or_else(|| format!("'{s}' is not a name of {ty}"));
    }
    let x = int_as::<i64>(v, ty).map_err(|_| expected("str or int", v))?;
    pairs
        .iter()
        .find(|&&(_, e)| T::try_from(x).is_ok_and(|x| x == e))
        .map(|&(_, e)| e)
        .ok_or_else(|| format!("{x} is not a value of {ty}"))
}

/// The `Decimal` or `int` `v` scaled by `10^s`, exact and with at most `p`
/// digits.
fn decimal(v: &Bound<'_, PyAny>, p: u8, s: u8, cx: &Cx, ty: &ChType) -> Result<i128, Bad> {
    let py = v.py();
    let scaled: i128 = if v.is_instance_of::<PyInt>() {
        let x: i128 = v.extract().map_err(|_| out_of_range(v, ty))?;
        x.checked_mul(10i128.pow(u32::from(s)))
            .ok_or_else(|| out_of_range(x, ty))?
    } else if v.is_instance(cx.decimal.bind(py)).unwrap_or(false) {
        let n = v
            .call_method1(intern!(py, "scaleb"), (s, cx.decimal_cx.bind(py)))
            .map_err(|_| format!("{v} has more digits than can be scaled exactly for {ty}"))?;
        let i = PyInt::type_object(py)
            .call1((&n,))
            .map_err(|_| format!("{v} is not a finite number"))?;
        if !n.eq(&i).unwrap_or(false) {
            return Err(format!("{v} has more than {s} decimal places for {ty}"));
        }
        i.extract().map_err(|_| out_of_range(v, ty))?
    } else {
        return Err(expected("Decimal or int", v));
    };
    if scaled.unsigned_abs() >= 10u128.pow(u32::from(p)) {
        return Err(out_of_range(v, ty));
    }
    Ok(scaled)
}

/// Appends the Python value `v` to `col`, a column for type `ty`.
pub fn push(
    col: &mut AnyColumn,
    ty: &ChType,
    v: &Bound<'_, PyAny>,
    cx: &mut Cx,
) -> Result<(), Bad> {
    use AnyColumn as A;
    use ChType as T;
    let py = v.py();
    match (col, ty) {
        (A::Nullable(n), T::Nullable(t)) => {
            if v.is_none() {
                n.push_null();
                return Ok(());
            }
            let mut r = Ok(());
            n.push_with(|c| {
                let before = c.len();
                r = push(c, t, v, cx);
                if r.is_err() {
                    c.truncate(before);
                    c.push_default();
                }
            });
            return r;
        }
        (A::I8(c), T::Int8) => c.push(int_as(v, ty)?),
        (A::I16(c), T::Int16) => c.push(int_as(v, ty)?),
        (A::I32(c), T::Int32) => c.push(int_as(v, ty)?),
        (A::I64(c), T::Int64) => c.push(int_as(v, ty)?),
        (A::U8(c), T::UInt8) => c.push(int_as(v, ty)?),
        (A::U16(c), T::UInt16) => c.push(int_as(v, ty)?),
        (A::U32(c), T::UInt32) => c.push(int_as(v, ty)?),
        (A::U64(c), T::UInt64) => c.push(int_as(v, ty)?),
        (A::Bool(c), T::Bool) => {
            let x: u8 = int_as(v, ty).map_err(|_| expected("bool", v))?;
            if x > 1 {
                return Err(out_of_range(x, ty));
            }
            c.push(x)
        }
        (A::F64(c), T::Float64) => c.push(v.extract().map_err(|_| expected("float", v))?),
        (A::F32(c), T::Float32) => {
            let x: f64 = v.extract().map_err(|_| expected("float", v))?;
            let y = x as f32;
            if y.is_infinite() && x.is_finite() {
                return Err(out_of_range(format!("{x:e}"), ty));
            }
            c.push(y)
        }
        (A::Str(c), T::String) => c.push(bytes_of(v)?),
        // `String` or `Nullable(String)` values: others go as plain values.
        (A::LowCardinality(c), T::LowCardinality(_)) => {
            let ok = if v.is_none() {
                c.push_null()
            } else {
                c.push_bytes(bytes_of(v)?)
            };
            if !ok {
                return Err(expected("str or bytes", v));
            }
        }
        (A::FixedStr(c), T::FixedString(n)) => {
            let b = bytes_of(v)?;
            if b.len() > *n {
                return Err(format!("{} bytes is too long for {ty}", b.len()));
            }
            cx.buf.clear();
            cx.buf.extend_from_slice(b);
            cx.buf.resize(*n, 0);
            c.push(&cx.buf)
        }
        (A::U16(c), T::Date) => c.push(int_as(&days(v, cx)?, ty).map_err(|_| out_of_range(v, ty))?),
        (A::I32(c), T::Date32) => {
            c.push(int_as(&days(v, cx)?, ty).map_err(|_| out_of_range(v, ty))?)
        }
        (A::U32(c), T::DateTime(_)) => {
            let s: i64 = match epoch(v, cx) {
                Some(i) => i.extract().map_err(|_| out_of_range(v, ty))?,
                None => {
                    let us = cx.micros(v).ok_or_else(|| expected("datetime or int", v))?;
                    us.div_euclid(1_000_000)
                }
            };
            c.push(u32::try_from(s).map_err(|_| out_of_range(v, ty))?)
        }
        (A::I64(c), T::DateTime64(p, _)) => {
            if let Some(i) = epoch(v, cx) {
                c.push(int_as(&i, ty)?);
                return Ok(());
            }
            let us = cx.micros(v).ok_or_else(|| expected("datetime or int", v))?;
            let ticks = if *p <= 6 {
                Some(us.div_euclid(10i64.pow(u32::from(6 - p))))
            } else {
                us.checked_mul(10i64.pow(u32::from(p - 6)))
            };
            c.push(ticks.ok_or_else(|| out_of_range(v, ty))?)
        }
        (A::I32(c), T::Decimal(p, s)) => c.push(
            decimal(v, *p, *s, cx, ty)?
                .try_into()
                .map_err(|_| out_of_range(v, ty))?,
        ),
        (A::I64(c), T::Decimal(p, s)) => c.push(
            decimal(v, *p, *s, cx, ty)?
                .try_into()
                .map_err(|_| out_of_range(v, ty))?,
        ),
        (A::I128(c), T::Decimal(p, s)) => c.push(decimal(v, *p, *s, cx, ty)?),
        (A::I8(c), T::Enum8(pairs)) => c.push(enum_value(v, pairs, ty)?),
        (A::I16(c), T::Enum16(pairs)) => c.push(enum_value(v, pairs, ty)?),
        (A::Uuid(c), T::Uuid) => {
            let u = parsed(v, &cx.uuid, "UUID or str")?;
            let b = u.getattr(intern!(py, "bytes")).map_err(|e| e.to_string())?;
            let b: [u8; 16] = b.extract().map_err(|e: PyErr| e.to_string())?;
            c.push(b)
        }
        (A::U32(c), T::Ipv4) => {
            let a = parsed(v, &cx.ipv4, "IPv4Address or str")?;
            let x = PyInt::type_object(py)
                .call1((a,))
                .and_then(|i| i.extract::<u32>())
                .map_err(|e| e.to_string())?;
            c.push(x)
        }
        (A::FixedStr(c), T::Ipv6) => {
            let a = parsed(v, &cx.ipv6, "IPv6Address or str")?;
            let b = a
                .getattr(intern!(py, "packed"))
                .map_err(|e| e.to_string())?;
            c.push(b.cast::<PyBytes>().map_err(|e| e.to_string())?.as_bytes())
        }
        (A::Array(a), T::Array(t)) => {
            if v.is_instance_of::<PyString>()
                || v.is_instance_of::<PyBytes>()
                || v.is_instance_of::<PyDict>()
            {
                return Err(expected("a sequence", v));
            }
            let it = v.try_iter().map_err(|_| expected("a sequence", v))?;
            let mut r = Ok(());
            a.push_with(|c| {
                for x in it {
                    r = x
                        .map_err(|e| e.to_string())
                        .and_then(|x| push(c, t, &x, cx));
                    if r.is_err() {
                        break;
                    }
                }
            });
            return r;
        }
        (A::Map(m), T::Map(kt, vt)) => {
            let d = v.cast::<PyDict>().map_err(|_| expected("dict", v))?;
            for (k, x) in d.iter() {
                push(m.keys_mut(), kt, &k, cx)?;
                push(m.values_mut(), vt, &x, cx)?;
            }
            m.push_row(d.len());
        }
        (A::Tuple(tc), T::Tuple(elems)) => {
            if v.is_instance_of::<PyString>() || v.is_instance_of::<PyBytes>() {
                return Err(expected("tuple", v));
            }
            let items = v
                .try_iter()
                .and_then(|it| it.collect::<PyResult<Vec<_>>>())
                .map_err(|_| expected("tuple", v))?;
            if items.len() != elems.len() {
                return Err(format!("{} values for {ty}", items.len()));
            }
            for ((c, (_, t)), x) in tc.columns_mut().iter_mut().zip(elems).zip(&items) {
                push(c, t, x, cx)?;
            }
        }
        (_, ty) => return Err(format!("{ty} is not supported for inserts")),
    }
    Ok(())
}

/// Days since 1970-01-01 of the `date` `v`; a `datetime`'s UTC date (naive
/// is UTC).
fn days<'py>(v: &Bound<'py, PyAny>, cx: &Cx) -> Result<Bound<'py, PyAny>, Bad> {
    let py = v.py();
    if !v.is_instance(cx.date.bind(py)).unwrap_or(false) {
        return Err(expected("date", v));
    }
    let utc_day;
    let v = if v.is_instance(cx.datetime.bind(py)).unwrap_or(false)
        && !v
            .getattr(intern!(py, "tzinfo"))
            .map_or(true, |t| t.is_none())
    {
        utc_day = v
            .call_method1(intern!(py, "astimezone"), (cx.utc.bind(py),))
            .map_err(|e| e.to_string())?;
        &utc_day
    } else {
        v
    };
    v.call_method0(intern!(py, "toordinal"))
        .and_then(|o| o.sub(719_163))
        .map_err(|e| e.to_string())
}
