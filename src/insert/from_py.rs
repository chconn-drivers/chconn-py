//! Python values into columns, one value at a time, on the caller's thread
//! with the GIL held. The target type comes from the server's insert header.

use std::borrow::Cow;
use std::collections::HashMap;

use chconn::codec::column::{AnyColumn, Column, Dynamic, Json, Variant};
use chconn::codec::types::{ChType, JsonParams, parse};
use chconn::types::{Bf16, I256, U256};
use pyo3::PyTypeInfo;
use pyo3::exceptions::{PyArithmeticError, PyOverflowError, PyTypeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{
    PyBool, PyBytes, PyDict, PyFloat, PyFrozenSet, PyInt, PyList, PyMapping, PySet, PyString,
    PyTuple,
};

use super::json_text::{self, J, MAX_DEPTH};
use super::re2::Re2;
use crate::rows::tzinfo;
use crate::runtime::check;
use crate::schema::{resolved, variant_members};
use crate::text;

/// Why a value was not taken.
#[derive(Debug)]
pub enum Bad {
    /// The value does not fit: a message for the caller to put after the
    /// column and row, and the Python error that said so, if one did.
    Value(String, Option<PyErr>),
    /// A Python error to raise as it is: an interrupt, a `MemoryError`, or
    /// an error of the value's own code.
    Raise(PyErr),
}

impl From<String> for Bad {
    fn from(m: String) -> Bad {
        Bad::Value(m, None)
    }
}

impl Bad {
    /// `e` as why a value does not fit, saying `msg`, when it is a
    /// `TypeError`, `ValueError` or `ArithmeticError`; else to raise.
    pub fn of(e: PyErr, msg: impl FnOnce(&PyErr) -> String) -> Bad {
        let value = Python::attach(|py| {
            e.is_instance_of::<PyTypeError>(py)
                || e.is_instance_of::<PyValueError>(py)
                || e.is_instance_of::<PyArithmeticError>(py)
        });
        if value {
            Bad::Value(msg(&e), Some(e))
        } else {
            Bad::Raise(e)
        }
    }

    /// The message with `f` applied; an error to raise stays as it is.
    pub fn map(self, f: impl FnOnce(String) -> String) -> Bad {
        match self {
            Bad::Value(m, e) => Bad::Value(f(m), e),
            b => b,
        }
    }

    /// The message; an error to raise gives its own text.
    pub fn msg(&self) -> String {
        match self {
            Bad::Value(m, _) => m.clone(),
            Bad::Raise(e) => e.to_string(),
        }
    }
}

/// [`Bad::of`] with the error's own text.
pub fn pyerr(e: PyErr) -> Bad {
    Bad::of(e, |e| e.to_string())
}

/// How the server of the insert, with its settings, reads JSON.
#[derive(Clone, Debug)]
pub struct Rules {
    /// Whether a `SKIP REGEXP` matches anywhere in a path, or only a whole
    /// path.
    pub regexp_search: bool,
    pub dt64_int: Dt64Int,
    /// The server's zone, that of a time without one at a `DateTime` path
    /// without one, whatever the `session_timezone`.
    pub zone: String,
}

/// `numpy.ma`'s class of masked arrays, and what a masked item of one reads
/// as.
pub struct Masked {
    array: Py<PyAny>,
    item: Py<PyAny>,
}

impl Masked {
    /// `None` when the module is not loaded: then nothing is masked.
    pub fn loaded(py: Python<'_>) -> Option<Masked> {
        let modules = py.import(intern!(py, "sys")).ok()?;
        let modules = modules.getattr(intern!(py, "modules")).ok()?;
        let ma = modules.get_item(intern!(py, "numpy.ma")).ok()?;
        Some(Masked {
            array: ma.getattr(intern!(py, "MaskedArray")).ok()?.unbind(),
            item: ma.getattr(intern!(py, "masked")).ok()?.unbind(),
        })
    }

    pub fn is_array(&self, v: &Bound<'_, PyAny>) -> bool {
        v.is_instance(self.array.bind(v.py())).unwrap_or(false)
    }
}

/// What converting values needs: the Python classes and constants.
pub struct Cx {
    rules: Rules,
    /// The values come from JSON text, whose dates and times are strings or
    /// numbers.
    text: bool,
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
    timedelta: Py<PyAny>,
    masked: Option<Masked>,
    /// The JSON `SKIP REGEXP` patterns compiled.
    regexps: HashMap<String, Re2>,
    /// Scratch for padding a `FixedString` value.
    buf: Vec<u8>,
}

impl Cx {
    pub fn new(py: Python<'_>, rules: Rules) -> PyResult<Cx> {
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
            rules,
            text: false,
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
            timedelta: dt.getattr("timedelta")?.unbind(),
            masked: Masked::loaded(py),
            regexps: HashMap::new(),
            buf: Vec::new(),
        })
    }

    /// Finds `numpy.ma` if the data's own code loaded it since.
    pub fn look_for_masked(&mut self, py: Python<'_>) {
        if self.masked.is_none() {
            self.masked = Masked::loaded(py);
        }
    }

    /// Whether `v` is a masked item of a NumPy array, which is a NULL: the
    /// constant `numpy.ma.masked`, or an array of no dimensions.
    fn is_masked(&self, v: &Bound<'_, PyAny>) -> Result<bool, Bad> {
        let Some(m) = &self.masked else {
            return Ok(false);
        };
        if v.is(&m.item) {
            return Ok(true);
        }
        if v.get_type_ptr().cast() != m.array.as_ptr() {
            return Ok(false);
        }
        let dims = v.getattr(intern!(v.py(), "ndim")).map_err(pyerr)?;
        if dims.extract::<usize>().map_err(pyerr)? > 0 {
            return Ok(false);
        }
        let mask = v.getattr(intern!(v.py(), "mask")).map_err(pyerr)?;
        mask.is_truthy().map_err(pyerr)
    }

    fn is_timedelta(&self, v: &Bound<'_, PyAny>) -> bool {
        v.is_instance(self.timedelta.bind(v.py())).unwrap_or(false)
    }

    /// Microseconds of the `timedelta` `v`; `None` past the Int64 range.
    fn delta_micros(&self, v: &Bound<'_, PyAny>) -> Result<Option<i64>, Bad> {
        let py = v.py();
        let field = |n: &Bound<'_, PyString>| -> Result<i64, Bad> {
            v.getattr(n).and_then(|x| x.extract::<i64>()).map_err(pyerr)
        };
        let days = field(intern!(py, "days"))?;
        let secs = field(intern!(py, "seconds"))?;
        let us = field(intern!(py, "microseconds"))?;
        Ok(days
            .checked_mul(86_400)
            .and_then(|s| s.checked_add(secs))
            .and_then(|s| s.checked_mul(1_000_000))
            .and_then(|u| u.checked_add(us)))
    }

    /// Whether `path` matches the JSON `SKIP REGEXP` `re`: anywhere in it,
    /// or as a whole, as the server of the insert does.
    fn regexp_matches(&mut self, re: &str, path: &str) -> Result<bool, Bad> {
        let no = |why| {
            format!(
                "SKIP REGEXP '{re}' at path '{path}': chconn cannot match it as the server \
                 does ({why})"
            )
        };
        if !self.regexps.contains_key(re) {
            let c = Re2::new(re, self.rules.regexp_search).map_err(no)?;
            self.regexps.insert(re.to_string(), c);
        }
        Ok(self.regexps[re].matches(path).map_err(no)?)
    }

    /// The nanoseconds below the microsecond of a pandas `Timestamp`; 0 for
    /// a plain `datetime`, which has none (and is not asked: a missing
    /// attribute costs an exception).
    fn nanos(&self, v: &Bound<'_, PyAny>) -> Result<i64, Bad> {
        if v.get_type_ptr().cast() == self.datetime.as_ptr() {
            return Ok(0);
        }
        below_micros(v, intern!(v.py(), "nanosecond"))
    }

    /// Microseconds since the epoch of the `datetime` `v`, naive read as
    /// UTC; `None` when `v` is no datetime. (A timedelta's fields are read
    /// in Rust: dividing it in Python is several times slower.)
    fn micros(&mut self, v: &Bound<'_, PyAny>) -> Result<Option<i64>, Bad> {
        let py = v.py();
        let mut failed = None;
        for _ in 0..2 {
            let epoch = if self.last_naive {
                &self.naive_epoch
            } else {
                &self.aware_epoch
            };
            let d = match v.sub(epoch.bind(py)) {
                Ok(d) => d,
                // An aware one less a naive one, or a tzinfo's own.
                Err(e) if e.is_instance_of::<PyTypeError>(py) => {
                    self.last_naive = !self.last_naive;
                    failed = Some(e);
                    continue;
                }
                Err(e) => return Err(pyerr(e)),
            };
            let field = |n: &Bound<'_, PyString>| d.getattr(n).ok()?.extract::<i64>().ok();
            let us = || {
                field(intern!(py, "days"))?
                    .checked_mul(86_400)?
                    .checked_add(field(intern!(py, "seconds"))?)?
                    .checked_mul(1_000_000)?
                    .checked_add(field(intern!(py, "microseconds"))?)
            };
            return Ok(us());
        }
        match failed {
            Some(e) if v.is_instance(self.datetime.bind(py)).unwrap_or(false) => Err(pyerr(e)),
            _ => Ok(None),
        }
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
    format!("expected {what}, got {}", type_name(v)).into()
}

pub fn out_of_range(v: impl std::fmt::Display, ty: &ChType) -> Bad {
    format!("{v} is out of range for {ty}").into()
}

/// A function for `map_err` that says `v` is not a `what`, with the Python
/// error as the cause (or raised, when it is not about the value).
fn want<'a>(what: &'a str, v: &'a Bound<'_, PyAny>) -> impl FnOnce(PyErr) -> Bad + 'a {
    move |e| Bad::of(e, |_| expected(what, v).msg())
}

/// The number `i` is as an exact `int` (or a `bool`): a subclass may have
/// operators of its own, which `*`, `>>` and so on would call.
fn plain_int<'py>(i: &Bound<'py, PyInt>) -> Result<Bound<'py, PyInt>, Bad> {
    if i.is_exact_instance_of::<PyInt>() || i.is_instance_of::<PyBool>() {
        return Ok(i.clone());
    }
    let n = PyInt::type_object(i.py())
        .call_method1(intern!(i.py(), "__index__"), (i,))
        .map_err(pyerr)?;
    n.cast_into::<PyInt>().map_err(|e| pyerr(e.into()))
}

/// The `Decimal` `v` as an exact one, for the reason of [`plain_int`].
fn plain_decimal<'py>(v: &Bound<'py, PyAny>, cx: &Cx) -> Result<Bound<'py, PyAny>, Bad> {
    let decimal = cx.decimal.bind(v.py());
    if v.get_type().is(decimal) {
        return Ok(v.clone());
    }
    decimal.call1((v,)).map_err(pyerr)
}

/// `v` as an exact `int`: its number, or what `__index__` gives (of NumPy
/// integer scalars, say); `None` when it has no `__index__` (a `float`, say).
fn as_int<'py>(v: &Bound<'py, PyAny>) -> Result<Option<Bound<'py, PyInt>>, Bad> {
    if let Ok(i) = v.cast::<PyInt>() {
        return plain_int(i).map(Some);
    }
    if is_numpy_bool(v) {
        let b = v.is_truthy().map_err(pyerr)?;
        return Ok(Some(PyInt::new(v.py(), u8::from(b))));
    }
    // SAFETY: GIL held (`v` is bound).
    if v.is_instance_of::<PyFloat>() || unsafe { pyo3::ffi::PyIndex_Check(v.as_ptr()) } == 0 {
        return Ok(None);
    }
    // SAFETY: GIL held; the result is a new reference or null with an
    // error set.
    let i = unsafe { Bound::from_owned_ptr_or_err(v.py(), pyo3::ffi::PyNumber_Index(v.as_ptr())) };
    let i = i.map_err(want("int", v))?;
    plain_int(&i.cast_into::<PyInt>().map_err(|e| pyerr(e.into()))?).map(Some)
}

/// [`as_int`], which must give an `int`.
fn index<'py>(v: &Bound<'py, PyAny>) -> Result<Bound<'py, PyInt>, Bad> {
    as_int(v)?.ok_or_else(|| expected("int", v))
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

/// `v` as the float type `ty` holds it, which `round` gives of a double: an
/// `int` exactly or not at all, any other number rounded.
fn float(
    v: &Bound<'_, PyAny>,
    ty: &ChType,
    cx: &Cx,
    round: impl Fn(f64) -> f64,
) -> Result<f64, Bad> {
    // The common types first: a float's exact type is one comparison, and
    // an int needs no new reference.
    let owned;
    let int = if v.is_exact_instance_of::<PyFloat>() {
        None
    } else if v.is_instance_of::<PyInt>() {
        Some(v)
    } else if v.is_instance_of::<PyFloat>() {
        None
    } else {
        owned = float_int(v)?;
        owned.as_ref()
    };
    if let Some(i) = int {
        let (x, exact) = match i.extract::<i64>() {
            Ok(n) => {
                let x = round(n as f64);
                // 2^63 would saturate to the largest i64.
                (x, x as i64 == n && x < i64::MAX as f64)
            }
            Err(_) => {
                let i = plain_int(i.cast().map_err(|e| pyerr(e.into()))?)?;
                let x = match i.extract() {
                    Ok(x) => round(x),
                    // Past a double, which no float holds exactly.
                    Err(e) if e.is_instance_of::<PyOverflowError>(v.py()) => f64::INFINITY,
                    Err(e) => return Err(pyerr(e)),
                };
                let y = PyFloat::new(v.py(), x);
                (x, y.as_any().eq(i).map_err(pyerr)?)
            }
        };
        if !exact {
            return Err(format!("{ty} cannot hold {i} exactly").into());
        }
        return Ok(x);
    }
    let plain;
    let v = if v.is_exact_instance_of::<PyFloat>()
        || !v.is_instance(cx.decimal.bind(v.py())).unwrap_or(false)
    {
        v
    } else {
        plain = plain_decimal(v, cx)?;
        &plain
    };
    let mut x: f64 = v.extract().map_err(want("float", v))?;
    let mut y = round(x);
    // `x` may already be rounded, and lie on the middle of two values of
    // `ty` where `v` is beside it. The odd one of the doubles around `v`
    // rounds as `v` does.
    if y != x && x.to_bits() & 1 == 0 && x.is_finite() && !v.is_instance_of::<PyFloat>() {
        if v.gt(x).map_err(pyerr)? {
            x = x.next_up();
        } else if v.lt(x).map_err(pyerr)? {
            x = x.next_down();
        }
        y = round(x);
    }
    if y.is_infinite() {
        if x.is_finite() {
            return Err(out_of_range(format!("{x:e}"), ty));
        }
        // A finite number past a double gives infinity too.
        if !v.is_instance_of::<PyFloat>() && !v.eq(x).map_err(pyerr)? {
            return Err(out_of_range(short(v)?, ty));
        }
    }
    Ok(y)
}

/// The `int` that `v`, no `int` itself, gives by `__index__`; `None` for
/// another number (a NumPy array of one float has an `__index__` that fails).
fn float_int<'py>(v: &Bound<'py, PyAny>) -> Result<Option<Bound<'py, PyAny>>, Bad> {
    // SAFETY: GIL held (`v` is bound).
    if unsafe { pyo3::ffi::PyIndex_Check(v.as_ptr()) } == 0 {
        return Ok(None);
    }
    match v.call_method0(intern!(v.py(), "__index__")) {
        Ok(i) => Ok(Some(i)),
        Err(e) if e.is_instance_of::<PyTypeError>(v.py()) => Ok(None),
        Err(e) => Err(pyerr(e)),
    }
}

/// `v` as an `int` for a DateTime: an `int`, or anything else with
/// `__index__` (a NumPy integer) that is not a `datetime`.
fn epoch<'py>(v: &Bound<'py, PyAny>, cx: &Cx) -> Result<Option<Bound<'py, PyInt>>, Bad> {
    if let Ok(i) = v.cast::<PyInt>() {
        return Ok(Some(i.clone()));
    }
    if v.is_instance(cx.datetime.bind(v.py())).unwrap_or(false) {
        return Ok(None);
    }
    as_int(v)
}

/// The bytes of a `str` (UTF-8) or `bytes` value.
fn bytes_of<'a>(v: &'a Bound<'_, PyAny>) -> Result<&'a [u8], Bad> {
    if let Ok(s) = v.cast::<PyString>() {
        return s.to_str().map(str::as_bytes).map_err(pyerr);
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
        cls.call1((v,))
            .map_err(|e| Bad::of(e, |e| format!("{v}: {e}")))?
    } else {
        v.clone()
    };
    if !v.is_instance(cls).unwrap_or(false) {
        return Err(expected(what, &v));
    }
    Ok(v)
}

/// Whether the `IPv6Address` `v` has a scope, as `fe80::1%eth0` has.
fn has_scope(v: &Bound<'_, PyAny>) -> Result<bool, Bad> {
    let scope = v.getattr(intern!(v.py(), "scope_id")).map_err(pyerr)?;
    Ok(!scope.is_none())
}

/// The name or value `v` of an enum with `pairs`, as its value.
fn enum_value<T: Copy + PartialEq + std::fmt::Display + TryFrom<i64>>(
    v: &Bound<'_, PyAny>,
    pairs: &[(String, T)],
    ty: &ChType,
) -> Result<T, Bad> {
    if let Ok(s) = v.cast::<PyString>() {
        let s = s.to_str().map_err(pyerr)?;
        return pairs
            .iter()
            .find(|(n, _)| n == s)
            .map(|&(_, x)| x)
            .ok_or_else(|| format!("'{s}' is not a name of {ty}").into());
    }
    let x = match as_int(v)? {
        Some(i) => int_as::<i64>(&i, ty)?,
        None => return Err(expected("str or int", v)),
    };
    pairs
        .iter()
        .find(|&&(_, e)| T::try_from(x).is_ok_and(|x| x == e))
        .map(|&(_, e)| e)
        .ok_or_else(|| format!("{x} is not a value of {ty}").into())
}

/// The `Decimal` or `int` `v` scaled by `10^s`, exact and with at most `p`
/// digits.
fn decimal(v: &Bound<'_, PyAny>, p: u8, s: u8, cx: &Cx, ty: &ChType) -> Result<i128, Bad> {
    let py = v.py();
    let scaled: i128 = if let Ok(i) = v.cast::<PyInt>() {
        let x: i128 = plain_int(i)?.extract().map_err(|_| out_of_range(v, ty))?;
        x.checked_mul(10i128.pow(u32::from(s)))
            .ok_or_else(|| out_of_range(x, ty))?
    } else if v.is_instance(cx.decimal.bind(py)).unwrap_or(false) {
        let n = plain_decimal(v, cx)?
            .call_method1(intern!(py, "scaleb"), (s, cx.decimal_cx.bind(py)))
            .map_err(|e| {
                Bad::of(e, |_| {
                    format!("{v} has more digits than can be scaled exactly for {ty}")
                })
            })?;
        let i = PyInt::type_object(py)
            .call1((&n,))
            .map_err(|e| Bad::of(e, |_| format!("{v} is not a finite number")))?;
        if !n.eq(&i).unwrap_or(false) {
            return Err(format!("{v} has more than {s} decimal places for {ty}").into());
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
    let ty = &*resolved(ty);
    let none;
    let v = if cx.is_masked(v)? {
        none = v.py().None().into_bound(v.py());
        &none
    } else {
        v
    };
    // Only types that hold others here, so that a deep value recurses
    // through a small frame; the others are in `push_scalar`.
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
        (A::Variant(c), T::Variant(members)) => push_variant(c, ty, members, v, cx)?,
        (A::Dynamic(c), T::Dynamic { .. }) => push_dynamic(c, v, cx)?,
        (A::Json(j), T::Json(params)) => json_row(j, params, v, cx)?,
        (A::Array(a), T::Array(t)) => {
            // A list or tuple, the common case, needs none of the checks.
            let plain = v.is_instance_of::<PyList>() || v.is_instance_of::<PyTuple>();
            if !plain {
                if v.is_instance_of::<PyString>()
                    || v.is_instance_of::<PyBytes>()
                    || v.is_instance_of::<PyDict>()
                {
                    return Err(expected("a sequence", v));
                }
                ordered("a sequence", v)?;
            }
            let len = || v.cast::<PyList>().map(|l| l.len()).ok();
            let before = len();
            let it = v.try_iter().map_err(want("a sequence", v))?;
            let mut r = Ok(());
            a.push_with(|c| {
                for x in it {
                    // An iterator may be slow, or not end.
                    if !plain && let Err(e) = check(v.py()) {
                        r = Err(Bad::Raise(e));
                        break;
                    }
                    r = x.map_err(pyerr).and_then(|x| push(c, t, &x, cx));
                    if r.is_err() {
                        break;
                    }
                }
            });
            if r.is_ok() && len() != before {
                return Err("the list changed while it was read".to_string().into());
            }
            return r;
        }
        (A::Map(m), T::Map(kt, vt)) => {
            let d = v.cast::<PyDict>().map_err(|_| expected("dict", v))?;
            // The items as they are now: converting a value may change `d`.
            let items = d.items();
            for kv in items.iter() {
                let (k, x): (Bound<'_, PyAny>, Bound<'_, PyAny>) = kv.extract().map_err(pyerr)?;
                push(m.keys_mut(), kt, &k, cx)?;
                push(m.values_mut(), vt, &x, cx)?;
            }
            m.push_row(items.len());
        }
        (A::Tuple(tc), T::Tuple(elems)) => {
            if v.is_instance_of::<PyString>() || v.is_instance_of::<PyBytes>() {
                return Err(expected("tuple", v));
            }
            let items = if let Ok(d) = v.cast::<PyDict>() {
                by_name(d, elems, ty)?
            } else {
                if !v.is_instance_of::<PyTuple>() && !v.is_instance_of::<PyList>() {
                    ordered("tuple", v)?;
                }
                v.try_iter()
                    .and_then(|it| {
                        it.map(|x| check(v.py()).and(x))
                            .collect::<PyResult<Vec<_>>>()
                    })
                    .map_err(want("tuple", v))?
            };
            if items.len() != elems.len() {
                return Err(format!("{} values for {ty}", items.len()).into());
            }
            for ((c, (_, t)), x) in tc.columns_mut().iter_mut().zip(elems).zip(&items) {
                push(c, t, x, cx)?;
            }
        }
        (col, ty) => push_scalar(col, ty, v, cx)?,
    }
    Ok(())
}

/// Refuses, where `what` is wanted, a set, which has no order, and a
/// mapping, which would give its keys.
pub fn ordered(what: &str, v: &Bound<'_, PyAny>) -> Result<(), Bad> {
    if v.is_instance_of::<PySet>() || v.is_instance_of::<PyFrozenSet>() {
        return Err(expected(
            &format!("{what}, not a set, which has no order"),
            v,
        ));
    }
    match v.cast::<PyMapping>() {
        Ok(_) => Err(expected(what, v)),
        Err(_) => Ok(()),
    }
}

/// The values of the dict `d` for the named Tuple `ty`, in its order: each
/// element by its name; every name must be a key, and every key a name.
fn by_name<'py>(
    d: &Bound<'py, PyDict>,
    elems: &[(Option<String>, ChType)],
    ty: &ChType,
) -> Result<Vec<Bound<'py, PyAny>>, Bad> {
    if elems.iter().any(|(n, _)| n.is_none()) {
        return Err(format!("a dict for a Tuple without names, {ty}: expected a tuple").into());
    }
    let mut items = Vec::with_capacity(elems.len());
    for (n, _) in elems {
        let n = n.as_deref().expect("named");
        match d.get_item(n).map_err(pyerr)? {
            Some(x) => items.push(x),
            None => return Err(format!("the dict lacks {n} of {ty}").into()),
        }
    }
    if d.len() != elems.len() {
        for k in d.keys() {
            let known = k
                .cast::<PyString>()
                .ok()
                .and_then(|k| k.to_str().ok())
                .is_some_and(|k| elems.iter().any(|(n, _)| n.as_deref() == Some(k)));
            if !known {
                return Err(format!("{ty} has no element {}", short(&k)?).into());
            }
        }
    }
    Ok(items)
}

/// [`push`] for a type that holds no other.
#[inline(never)]
fn push_scalar(
    col: &mut AnyColumn,
    ty: &ChType,
    v: &Bound<'_, PyAny>,
    cx: &mut Cx,
) -> Result<(), Bad> {
    use AnyColumn as A;
    use ChType as T;
    let py = v.py();
    if cx.text
        && let Ok(s) = v.cast::<PyString>()
        && let Some(x) = text_ticks(py, s.to_str().map_err(pyerr)?, ty, cx)?
    {
        let bad = |_| out_of_range(s, ty);
        match col {
            A::U16(c) => c.push(x.try_into().map_err(bad)?),
            A::U32(c) => c.push(x.try_into().map_err(bad)?),
            A::I32(c) => c.push(x.try_into().map_err(bad)?),
            A::I64(c) => c.push(x),
            _ => unreachable!("a column of a date or time"),
        }
        return Ok(());
    }
    // The server takes `true` of JSON text as a number at the other types only.
    if cx.text
        && v.is_instance_of::<PyBool>()
        && matches!(
            ty,
            T::DateTime(_)
                | T::DateTime64(..)
                | T::Time
                | T::Time64(_)
                | T::Decimal(..)
                | T::Enum8(_)
                | T::Enum16(_)
        )
    {
        return Err(expected(&format!("a value of {ty}"), v));
    }
    match (col, ty) {
        (A::I8(c), T::Int8) => c.push(int_as(v, ty)?),
        (A::I16(c), T::Int16) => c.push(int_as(v, ty)?),
        (A::I32(c), T::Int32) => c.push(int_as(v, ty)?),
        (A::I64(c), T::Int64) => c.push(int_as(v, ty)?),
        (A::U8(c), T::UInt8) => c.push(int_as(v, ty)?),
        (A::U16(c), T::UInt16) => c.push(int_as(v, ty)?),
        (A::U32(c), T::UInt32) => c.push(int_as(v, ty)?),
        (A::U64(c), T::UInt64) => c.push(int_as(v, ty)?),
        (A::Bool(c), T::Bool) => {
            let x: u8 = match as_int(v)? {
                Some(i) => int_as(&i, ty)?,
                None => return Err(expected("bool", v)),
            };
            if x > 1 {
                return Err(out_of_range(x, ty));
            }
            c.push(x)
        }
        (A::F64(c), T::Float64) => c.push(float(v, ty, cx, |x| x)?),
        (A::F32(c), T::Float32) => c.push(float(v, ty, cx, |x| f64::from(x as f32))? as f32),
        (A::Str(c), T::String) => c.push(bytes_of(v)?),
        // A dictionary of `String` takes the bytes; of another type (inside
        // Variant and JSON, where the server keeps LowCardinality), the
        // value as its type takes it.
        (A::LowCardinality(c), T::LowCardinality(inner)) => {
            let strings = match c.dict() {
                A::Nullable(n) => matches!(n.inner(), A::Str(_)),
                d => matches!(d, A::Str(_)),
            };
            if v.is_none() {
                if !c.push_null() {
                    return Err(expected(&format!("a value of {ty}"), v));
                }
            } else if !strings {
                let t = match &**inner {
                    T::Nullable(t) => t,
                    t => t,
                };
                let mut bad = None;
                let r = c.push_value(|m| {
                    push(m, t, v, cx).map_err(|b| {
                        bad = Some(b);
                        chconn::Error::Usage(String::new())
                    })
                });
                match (r, bad) {
                    (Ok(()), _) => {}
                    (Err(_), Some(b)) => return Err(b),
                    (Err(e), None) => return Err(e.to_string().into()),
                }
            } else if !c.push_bytes(bytes_of(v)?) {
                return Err(expected("str or bytes", v));
            }
        }
        (A::FixedStr(c), T::FixedString(n)) => {
            let b = bytes_of(v)?;
            if b.len() > *n {
                return Err(format!("{} bytes is too long for {ty}", b.len()).into());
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
            let s: i64 = match epoch(v, cx)? {
                Some(i) => i.extract().map_err(|_| out_of_range(v, ty))?,
                None => {
                    let us = cx
                        .micros(v)?
                        .ok_or_else(|| expected("datetime or int", v))?;
                    us.div_euclid(1_000_000)
                }
            };
            c.push(u32::try_from(s).map_err(|_| out_of_range(v, ty))?)
        }
        (A::I64(c), T::DateTime64(p, _)) if cx.text => c.push(text_number(v, *p, ty, cx)?),
        (A::I64(c), T::DateTime64(p, _)) => {
            if let Some(i) = epoch(v, cx)? {
                c.push(int_as(&i, ty)?);
                return Ok(());
            }
            c.push(dt64_ticks(v, *p, ty, cx)?.0)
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
        (A::I256(c), T::Decimal(p, s)) => {
            let x = big_decimal(v, *p, *s, cx, ty)?;
            c.push(I256(le_bytes(&x, true, ty)?))
        }
        (A::I128(c), T::Int128) => c.push(match int_str(v)? {
            Some(s) => s.parse().map_err(|_| out_of_range(s, ty))?,
            None => index(v)?.extract().map_err(|_| out_of_range(v, ty))?,
        }),
        (A::U128(c), T::UInt128) => c.push(match int_str(v)? {
            Some(s) => s.parse().map_err(|_| out_of_range(s, ty))?,
            None => index(v)?.extract().map_err(|_| out_of_range(v, ty))?,
        }),
        (A::I256(c), T::Int256) => c.push(match int_str(v)? {
            Some(s) => s.parse().map_err(|_| out_of_range(s, ty))?,
            None => I256(le_bytes(&index(v)?, true, ty)?),
        }),
        (A::U256(c), T::UInt256) => c.push(match int_str(v)? {
            Some(s) => s.parse().map_err(|_| out_of_range(s, ty))?,
            None => U256(le_bytes(&index(v)?, false, ty)?),
        }),
        (A::Bf16(c), T::BFloat16) => {
            let x = float(v, ty, cx, |x| f64::from(Bf16::from_f32(x as f32).to_f32()))?;
            c.push(Bf16::from_f32(x as f32))
        }
        (A::I64(c), T::Interval(_)) => c.push(int_as(v, ty)?),
        (A::I32(c), T::Time) => {
            // Within ±999:59:59: fits.
            c.push(time_ticks(v, 0, ty, cx)? as i32)
        }
        (A::I64(c), T::Time64(p)) => c.push(time_ticks(v, *p, ty, cx)?),
        (A::Nothing(c), T::Nothing) => {
            if !v.is_none() {
                return Err(expected("None (Nothing holds no values)", v));
            }
            c.push()
        }
        (A::I8(c), T::Enum8(pairs)) => c.push(enum_value(v, pairs, ty)?),
        (A::I16(c), T::Enum16(pairs)) => c.push(enum_value(v, pairs, ty)?),
        (A::Uuid(c), T::Uuid) => {
            let u = parsed(v, &cx.uuid, "UUID or str")?;
            let b = u.getattr(intern!(py, "bytes")).map_err(pyerr)?;
            let b: [u8; 16] = b.extract().map_err(pyerr)?;
            c.push(b)
        }
        (A::U32(c), T::Ipv4) => {
            let a = parsed(v, &cx.ipv4, "IPv4Address or str")?;
            let x = PyInt::type_object(py)
                .call1((a,))
                .and_then(|i| i.extract::<u32>())
                .map_err(pyerr)?;
            c.push(x)
        }
        (A::FixedStr(c), T::Ipv6) => {
            let a = parsed(v, &cx.ipv6, "IPv6Address or str")?;
            if has_scope(&a)? {
                return Err(format!("{ty} cannot hold the scope of {a}").into());
            }
            let b = a.getattr(intern!(py, "packed")).map_err(pyerr)?;
            c.push(b.cast::<PyBytes>().map_err(|e| pyerr(e.into()))?.as_bytes())
        }
        (_, ty) => return Err(format!("{ty} is not supported for inserts").into()),
    }
    Ok(())
}

/// [`push`] for a Variant: the value goes to the first member, in the order
/// of [`variant_order`], that takes it.
#[inline(never)]
fn push_variant(
    c: &mut Variant,
    ty: &ChType,
    members: &[ChType],
    v: &Bound<'_, PyAny>,
    cx: &mut Cx,
) -> Result<(), Bad> {
    if v.is_none() {
        c.push_null();
        return Ok(());
    }
    // Each member reads the same copy: an iterator is read once.
    let v = &own(v, cx)?;
    let mut ranked = Vec::new();
    for t in variant_members(members) {
        if let Some(f) = fit(v, t, cx)? {
            ranked.push((f, t));
        }
    }
    // Ties go to the member first in the type's order.
    ranked.sort_by(|a, b| a.0.cmp(&b.0));
    let mut tried = Vec::new();
    for (_, t) in ranked {
        let mut bad = None;
        let r = c.push(&t.to_string(), |m| {
            push(m, t, v, cx).map_err(|b| {
                bad = Some(b);
                chconn::Error::Usage(String::new())
            })
        });
        match (r, bad) {
            (Ok(()), _) => return Ok(()),
            (Err(_), Some(Bad::Raise(e))) => return Err(Bad::Raise(e)),
            (Err(_), Some(b)) => tried.push(format!("{t}: {}", b.msg())),
            (Err(e), None) => tried.push(format!("{t}: {e}")),
        }
    }
    Err(match tried.is_empty() {
        true => format!("no member of {ty} holds {} exactly", short(v)?),
        false => format!(
            "no member of {ty} takes {}: {}",
            short(v)?,
            tried.join("; ")
        ),
    }
    .into())
}

/// [`push`] for a Dynamic: the value goes as its type by [`infer`].
#[inline(never)]
fn push_dynamic(c: &mut Dynamic, v: &Bound<'_, PyAny>, cx: &mut Cx) -> Result<(), Bad> {
    if v.is_none() {
        c.push_null();
        return Ok(());
    }
    let v = &own(v, cx)?;
    let t = infer(v, cx)?;
    let mut bad = None;
    let r = c.push(&t.to_string(), |m| {
        push(m, &t, v, cx).map_err(|b| {
            bad = Some(b);
            chconn::Error::Usage(String::new())
        })
    });
    if let Err(e) = r {
        return Err(bad.unwrap_or_else(|| e.to_string().into()));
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
    let day;
    let mut v = v;
    if v.is_instance(cx.datetime.bind(py)).unwrap_or(false) {
        let tz = v.getattr(intern!(py, "tzinfo")).map_err(pyerr)?;
        // Without a zone, or in UTC itself, the day is as it is.
        if !tz.is_none() && !tz.is(&cx.utc) {
            // A zone that gives no offset leaves the time naive.
            let off = v.call_method0(intern!(py, "utcoffset")).map_err(pyerr)?;
            if !off.is_none() {
                day = match v.get_type_ptr().cast() == cx.datetime.as_ptr() {
                    // On the wall clock, so the fields are UTC's.
                    true => v.sub(off),
                    // A pandas `Timestamp` subtracts in its zone.
                    false => v.call_method1(intern!(py, "astimezone"), (cx.utc.bind(py),)),
                }
                .map_err(pyerr)?;
                v = &day;
            }
        }
    }
    v.call_method0(intern!(py, "toordinal"))
        .and_then(|o| o.sub(719_163))
        .map_err(pyerr)
}

/// The text of a `str` `v`, which must be an integer's: `None` for any
/// other value.
fn int_str<'a>(v: &'a Bound<'_, PyAny>) -> Result<Option<&'a str>, Bad> {
    let Ok(s) = v.cast::<PyString>() else {
        return Ok(None);
    };
    let s = s.to_str().map_err(pyerr)?;
    super::from_arrow::int_text(s.as_bytes())
        .map(Some)
        .map_err(Bad::from)
}

/// How the server reads an integer of JSON text at a DateTime64 path. (A
/// number with a fraction or an exponent is seconds on every server.)
#[derive(Clone, Copy, Debug)]
pub enum Dt64Int {
    /// Seconds since the epoch.
    Seconds,
    /// The column's ticks.
    Ticks,
    /// Not known for the server's version.
    Unknown,
}

/// Ticks of `DateTime64(p)` for the number `v` of JSON text: a `Decimal`, of
/// a number with a fraction, is seconds, and an `int` as the server reads it.
fn text_number(v: &Bound<'_, PyAny>, p: u8, ty: &ChType, cx: &Cx) -> Result<i64, Bad> {
    let py = v.py();
    let int = v.is_instance_of::<PyInt>();
    match cx.rules.dt64_int {
        Dt64Int::Ticks if int => return int_as(v, ty),
        Dt64Int::Unknown if int => {
            return Err(format!(
                "the integer {v} for {ty}: servers before 24.9 read it as seconds and \
                 from 25.8 as ticks, and this server's version is between; give the \
                 time as an ISO 8601 string, or seconds with a fraction"
            )
            .into());
        }
        _ => {}
    }
    let d = cx
        .decimal
        .bind(py)
        .call1((v,))
        .map_err(want("a time as a string or number", v))?;
    let ticks = d
        .call_method1(intern!(py, "scaleb"), (p, cx.decimal_cx.bind(py)))
        .map_err(|e| Bad::of(e, |_| out_of_range(v, ty).msg()))?;
    let i = PyInt::type_object(py).call1((&ticks,)).map_err(pyerr)?;
    if !ticks.eq(&i).unwrap_or(false) {
        return Err(format!("{v} seconds has more than {p} decimal places for {ty}").into());
    }
    i.extract().map_err(|_| out_of_range(v, ty))
}

/// The value of the date or time type `ty` for the string `s` of JSON text:
/// a date `YYYY-MM-DD`, a time `[-]HH:MM:SS`, or both as ISO 8601 has them,
/// in the column's zone without a zone of their own. `None` for any other
/// type.
fn text_ticks(py: Python<'_>, s: &str, ty: &ChType, cx: &Cx) -> Result<Option<i64>, Bad> {
    use ChType as T;
    let (p, parsed, form) = match ty {
        T::Date | T::Date32 => {
            return text::parse_date(s)
                .map(Some)
                .ok_or_else(|| format!("'{s}' is not a date YYYY-MM-DD for {ty}").into());
        }
        T::Time => (0, text::parse_time(s), "time [-]HH:MM:SS"),
        T::Time64(p) => (*p, text::parse_time(s), "time [-]HH:MM:SS[.f]"),
        T::DateTime(z) | T::DateTime64(_, z) => {
            let parsed = match text::parse_datetime(s) {
                Some((secs, nanos, Some(offset))) => Some((secs - offset, nanos)),
                Some((secs, nanos, None)) => {
                    let zone = z.as_deref().unwrap_or(&cx.rules.zone);
                    Some((secs - offset(py, secs, zone, s, cx)?, nanos))
                }
                None => None,
            };
            let p = match ty {
                T::DateTime64(p, _) => *p,
                _ => 0,
            };
            (p, parsed, "time YYYY-MM-DDTHH:MM:SS[.f][Z]")
        }
        _ => return Ok(None),
    };
    let (secs, nanos) = parsed.ok_or_else(|| format!("'{s}' is not a {form} for {ty}"))?;
    let per = 10i64.pow(u32::from(9 - p));
    if nanos % per != 0 {
        return Err(format!("'{s}' has a fraction finer than {ty} holds").into());
    }
    let ticks =
        ticks_of(secs, 10i64.pow(u32::from(p)), nanos / per).ok_or_else(|| out_of_range(s, ty))?;
    if matches!(ty, T::Time | T::Time64(_)) {
        time_in_range(ticks, p).ok_or_else(|| out_of_range(s, ty))?;
    }
    Ok(Some(ticks))
}

/// `whole * per + rest`, of which only the sum has to fit: near the lower
/// bound the product alone does not.
fn ticks_of(whole: i64, per: i64, rest: i64) -> Option<i64> {
    i64::try_from(i128::from(whole) * i128::from(per) + i128::from(rest)).ok()
}

/// The offset from UTC, in seconds, of the zone named `zone` at its local
/// time `secs`, which `s` wrote; a time that the zone's clocks skip or show
/// twice is refused.
fn offset(py: Python<'_>, secs: i64, zone: &str, s: &str, cx: &Cx) -> Result<i64, Bad> {
    if zone == "UTC" {
        return Ok(0);
    }
    let at = |fold: u8| -> Result<i64, Bad> {
        let kw = PyDict::new(py);
        let tz = tzinfo(py, zone).map_err(Bad::Raise)?;
        kw.set_item("tzinfo", tz).map_err(pyerr)?;
        kw.set_item("fold", fold).map_err(pyerr)?;
        cx.timedelta
            .bind(py)
            .call1((0, secs))
            .and_then(|d| cx.naive_epoch.bind(py).add(d))
            .and_then(|t| t.call_method("replace", (), Some(&kw)))
            .and_then(|t| t.call_method0("utcoffset"))
            .and_then(|d| d.call_method0("total_seconds"))
            .and_then(|x| x.extract::<f64>())
            .map(|x| x as i64)
            .map_err(pyerr)
    };
    let x = at(0)?;
    if x != at(1)? {
        return Err(format!("'{s}' is no one time in {zone}: give it with its offset").into());
    }
    Ok(x)
}

/// `ticks` of `Time64(p)` when it is within the type's range.
fn time_in_range(ticks: i64, p: u8) -> Option<i64> {
    let end = (MAX_TIME_SECS as u64 + 1) * 10u64.pow(u32::from(p));
    (ticks.unsigned_abs() < end).then_some(ticks)
}

/// The largest `Time`, 999:59:59, in seconds; the server clamps to it.
const MAX_TIME_SECS: i64 = 999 * 3600 + 59 * 60 + 59;

/// The nanoseconds below the microsecond of a pandas `Timedelta`; 0 for a
/// plain `timedelta`.
fn delta_nanos(v: &Bound<'_, PyAny>, cx: &Cx) -> Result<i64, Bad> {
    if v.get_type_ptr().cast() == cx.timedelta.as_ptr() {
        return Ok(0);
    }
    below_micros(v, intern!(v.py(), "nanoseconds"))
}

/// The nanoseconds in the attribute `name` of `v`; 0 without one.
fn below_micros(v: &Bound<'_, PyAny>, name: &Bound<'_, PyString>) -> Result<i64, Bad> {
    match v.getattr_opt(name).map_err(pyerr)? {
        Some(n) => n.extract().map_err(pyerr),
        None => Ok(0),
    }
}

/// `v` as ticks of `Time64(p)`, or seconds of `Time` (`p` 0): a `timedelta`
/// that the ticks hold exactly, or an `int` of ticks; within ±999:59:59 and
/// a fraction of a second below it, as the server keeps.
fn time_ticks(v: &Bound<'_, PyAny>, p: u8, ty: &ChType, cx: &Cx) -> Result<i64, Bad> {
    let ticks = if cx.is_timedelta(v) {
        let us = cx.delta_micros(v)?.ok_or_else(|| out_of_range(v, ty))?;
        let ns = delta_nanos(v, cx)?;
        let (ticks, exact) = if p <= 6 {
            let per = 10i64.pow(u32::from(6 - p));
            (Some(us / per), us % per == 0 && ns == 0)
        } else {
            let per = 10i64.pow(u32::from(9 - p));
            let ticks = us
                .checked_mul(10i64.pow(u32::from(p - 6)))
                .and_then(|t| t.checked_add(ns / per));
            (ticks, ns % per == 0)
        };
        if !exact {
            return Err(format!("{} has a fraction finer than {ty} holds", short(v)?).into());
        }
        ticks.ok_or_else(|| out_of_range(v, ty))?
    } else {
        match as_int(v)? {
            Some(i) => int_as::<i64>(&i, ty)?,
            None => return Err(expected("timedelta or int", v)),
        }
    };
    time_in_range(ticks, p).ok_or_else(|| out_of_range(v, ty))
}

/// The `int` `x` as 32 little-endian bytes, signed or not; out of range for
/// `ty` when it does not fit. (`int`'s own method: a subclass may have
/// another.)
fn le_bytes(x: &Bound<'_, PyInt>, signed: bool, ty: &ChType) -> Result<[u8; 32], Bad> {
    let py = x.py();
    let kw = PyDict::new(py);
    kw.set_item("signed", signed).map_err(pyerr)?;
    let b = PyInt::type_object(py)
        .call_method(intern!(py, "to_bytes"), (x, 32, "little"), Some(&kw))
        .map_err(|e| Bad::of(e, |_| out_of_range(x, ty).msg()))?;
    b.extract::<[u8; 32]>().map_err(pyerr)
}

/// [`decimal`] for a precision above 38: the scaled value as an `int`.
fn big_decimal<'py>(
    v: &Bound<'py, PyAny>,
    p: u8,
    s: u8,
    cx: &Cx,
    ty: &ChType,
) -> Result<Bound<'py, PyInt>, Bad> {
    let py = v.py();
    let ten = PyInt::new(py, 10);
    let pow = |e: u8| -> Result<Bound<'py, PyAny>, Bad> { ten.pow(e, py.None()).map_err(pyerr) };
    let int = v.cast::<PyInt>().ok();
    let scaled = if let Some(i) = int.filter(|i| !i.is_instance_of::<PyBool>()) {
        plain_int(i)?.mul(pow(s)?).map_err(pyerr)?
    } else if v.is_instance(cx.decimal.bind(py)).unwrap_or(false) {
        let n = plain_decimal(v, cx)?
            .call_method1(intern!(py, "scaleb"), (s, cx.decimal_cx.bind(py)))
            .map_err(|e| {
                Bad::of(e, |_| {
                    format!("{v} has more digits than can be scaled exactly for {ty}")
                })
            })?;
        let i = PyInt::type_object(py)
            .call1((&n,))
            .map_err(|e| Bad::of(e, |_| format!("{v} is not a finite number")))?;
        if !n.eq(&i).unwrap_or(false) {
            return Err(format!("{v} has more than {s} decimal places for {ty}").into());
        }
        i
    } else {
        return Err(expected("Decimal or int", v));
    };
    let max = pow(p)?;
    let fits = scaled.abs().and_then(|a| a.lt(max)).map_err(pyerr)?;
    if !fits {
        return Err(out_of_range(v, ty));
    }
    scaled.cast_into::<PyInt>().map_err(|e| pyerr(e.into()))
}

/// `v` shortened for a message; the error of its `__repr__` when that is
/// one to raise.
fn short(v: &Bound<'_, PyAny>) -> Result<String, Bad> {
    let r = match v.repr().map_err(pyerr) {
        Ok(r) => r.to_string(),
        Err(Bad::Raise(e)) => return Err(Bad::Raise(e)),
        Err(_) => "?".into(),
    };
    Ok(match r.char_indices().nth(60) {
        Some((i, _)) => format!("{}…", &r[..i]),
        None => r,
    })
}

/// Ticks of `DateTime64(p)` for the `datetime` `v` (naive read as UTC;
/// a pandas `Timestamp`'s nanoseconds kept), and whether they hold it
/// exactly: a coarser `p` floors it.
fn dt64_ticks(v: &Bound<'_, PyAny>, p: u8, ty: &ChType, cx: &mut Cx) -> Result<(i64, bool), Bad> {
    let us = cx
        .micros(v)?
        .ok_or_else(|| expected("datetime or int", v))?;
    let ns = cx.nanos(v)?;
    if p <= 6 {
        let per = 10i64.pow(u32::from(6 - p));
        Ok((us.div_euclid(per), us % per == 0 && ns == 0))
    } else {
        let per = 10i64.pow(u32::from(9 - p));
        let ticks = ticks_of(us, 10i64.pow(u32::from(p - 6)), ns / per)
            .ok_or_else(|| out_of_range(v, ty))?;
        Ok((ticks, ns % per == 0))
    }
}

/// How well a Variant member holds a value: lower is better, compared item
/// by item; `None` when it cannot hold the value exactly.
type Fit = Option<Vec<u8>>;

/// The worse of two fits of the items of one container.
fn worse(a: Fit, b: Fit) -> Fit {
    match (a, b) {
        (Some(a), Some(b)) => Some(a.max(b)),
        _ => None,
    }
}

/// How well a member of type `t` holds the Python value `v` (see [`Fit`]):
/// only a member that stores `v` exactly fits. Among those, an `int` goes
/// to the narrowest integer, then a Decimal, then a float that holds it
/// exactly; a `str` to an Enum that has it as a name, then String, then a
/// FixedString of its exact length; a `datetime` to the finest DateTime64
/// that holds it, then DateTime; and so on. A container fits by its worst
/// item. A `bool` goes to an integer, and 0 or 1 to Bool, only when no
/// other member fits.
fn fit(v: &Bound<'_, PyAny>, t: &ChType, cx: &mut Cx) -> Result<Fit, Bad> {
    use ChType as T;
    let py = v.py();
    let t = resolved(t);
    let is = |cls: &Py<PyAny>| v.is_instance(cls.bind(py)).unwrap_or(false);
    let ok = |r: Result<(), Bad>, rank: Vec<u8>| -> Result<Fit, Bad> {
        match r {
            Ok(()) => Ok(Some(rank)),
            Err(Bad::Raise(e)) => Err(Bad::Raise(e)),
            Err(_) => Ok(None),
        }
    };
    let text = v.is_instance_of::<PyString>() || v.is_instance_of::<PyBytes>();
    let boolean = v.is_instance_of::<PyBool>() || is_numpy_bool(v);
    let real = v.is_instance_of::<PyFloat>() || type_name(v) == "numpy.float32";
    let int = if boolean || real || text {
        None
    } else {
        as_int(v)?
    };
    let ints = [
        T::Int8,
        T::UInt8,
        T::Int16,
        T::UInt16,
        T::Int32,
        T::UInt32,
        T::Int64,
        T::UInt64,
        T::Int128,
        T::UInt128,
        T::Int256,
        T::UInt256,
    ];
    let width = ints.iter().position(|x| *x == *t);
    Ok(match &*t {
        T::Nullable(_) | T::Nothing if v.is_none() => Some(Vec::new()),
        T::Nullable(inner) => fit(v, inner, cx)?,
        T::LowCardinality(inner) => fit(v, inner, cx)?.map(|mut f| {
            f.push(1);
            f
        }),
        // Integers: the narrowest that holds the value.
        _ if width.is_some() => {
            let w = width.expect("an integer type") as u8;
            match (&int, boolean) {
                (Some(i), _) => ok(int_fits(i, &t), vec![1 + w])?,
                (None, true) => Some(vec![70 + w]),
                _ => None,
            }
        }
        T::Decimal(p, s) => match &int {
            Some(i) if *p > 38 => ok(big_decimal(i, *p, *s, cx, &t).map(drop), vec![13, *p])?,
            Some(i) => ok(decimal(i, *p, *s, cx, &t).map(drop), vec![13, *p])?,
            None if is(&cx.decimal) && *p > 38 => {
                ok(big_decimal(v, *p, *s, cx, &t).map(drop), vec![13, *p])?
            }
            None if is(&cx.decimal) => ok(decimal(v, *p, *s, cx, &t).map(drop), vec![13, *p])?,
            None => None,
        },
        T::Float64 | T::Float32 | T::BFloat16 => {
            let (rank, round): (u8, fn(f64) -> f64) = match &*t {
                T::Float64 => (0, |x| x),
                T::Float32 => (1, |x| f64::from(x as f32)),
                _ => (2, |x| f64::from(Bf16::from_f32(x as f32).to_f32())),
            };
            match &int {
                // Exactly the int, or not at all.
                Some(i) => ok(float(i, &t, cx, round).map(drop), vec![14 + rank])?,
                None if real => {
                    let x: f64 = v.extract().map_err(pyerr)?;
                    (x.is_nan() || round(x) == x).then(|| vec![20 + rank])
                }
                None => None,
            }
        }
        T::Interval(_) => match &int {
            Some(i) => ok(int_fits(i, &T::Int64), vec![17])?,
            None => None,
        },
        T::Bool => match (&int, boolean) {
            (_, true) => Some(vec![0]),
            (Some(i), _) => ok(int_fits(i, &T::UInt8), vec![80])?
                .filter(|_| i.extract::<u8>().is_ok_and(|x| x <= 1)),
            _ => None,
        },
        T::Enum8(pairs) => fit_enum(v, pairs, &int)?,
        T::Enum16(pairs) => fit_enum(v, pairs, &int)?,
        T::String if text => Some(vec![31]),
        T::FixedString(n) if text => (bytes_of(v)?.len() == *n).then(|| vec![33]),
        T::Uuid if is(&cx.uuid) => Some(vec![40]),
        T::Ipv4 if is(&cx.ipv4) => Some(vec![41]),
        T::Ipv6 if is(&cx.ipv6) => (!has_scope(v)?).then(|| vec![42]),
        T::DateTime64(p, _) if is(&cx.datetime) => match dt64_ticks(v, *p, &t, cx) {
            Ok((_, true)) => Some(vec![50, 9 - p]),
            Ok(_) | Err(Bad::Value(..)) => None,
            Err(e) => return Err(e),
        },
        T::DateTime(_) if is(&cx.datetime) => match dt64_ticks(v, 0, &t, cx) {
            Ok((s, true)) if u32::try_from(s).is_ok() => Some(vec![51]),
            Ok(_) | Err(Bad::Value(..)) => None,
            Err(e) => return Err(e),
        },
        T::Date32 | T::Date if is(&cx.date) && !is(&cx.datetime) => {
            let rank = if *t == T::Date32 { 52 } else { 53 };
            let d = days(v, cx)?;
            let fits = match &*t {
                T::Date32 => d.extract::<i32>().is_ok(),
                _ => d.extract::<u16>().is_ok(),
            };
            fits.then(|| vec![rank])
        }
        T::Time64(p) if cx.is_timedelta(v) => {
            ok(time_ticks(v, *p, &t, cx).map(drop), vec![54, 9 - p])?
        }
        T::Time if cx.is_timedelta(v) => ok(time_ticks(v, 0, &t, cx).map(drop), vec![55])?,
        T::Tuple(elems) => {
            let items: Vec<Bound<'_, PyAny>> = if let Ok(tu) = v.cast::<PyTuple>() {
                tu.iter().collect()
            } else if let Ok(d) = v.cast::<PyDict>() {
                match by_name(d, elems, &t) {
                    Ok(items) => items,
                    Err(Bad::Raise(e)) => return Err(Bad::Raise(e)),
                    Err(_) => return Ok(None),
                }
            } else {
                return Ok(None);
            };
            if items.len() != elems.len() {
                return Ok(None);
            }
            let mut f = vec![60];
            for (x, (_, et)) in items.iter().zip(elems) {
                match fit(x, et, cx)? {
                    Some(e) => f.extend(e),
                    None => return Ok(None),
                }
            }
            Some(f)
        }
        T::Array(et) if v.is_instance_of::<PyList>() || v.is_instance_of::<PyTuple>() => {
            let mut f = Some(Vec::new());
            for x in v.try_iter().map_err(pyerr)? {
                f = worse(f, fit(&x.map_err(pyerr)?, et, cx)?);
                if f.is_none() {
                    return Ok(None);
                }
            }
            f.map(|e| [vec![61], e].concat())
        }
        T::Map(kt, vt) if v.is_instance_of::<PyDict>() => {
            let (mut fk, mut fv) = (Some(Vec::new()), Some(Vec::new()));
            for kv in v
                .cast::<PyDict>()
                .map_err(|e| pyerr(e.into()))?
                .items()
                .iter()
            {
                let (k, x): (Bound<'_, PyAny>, Bound<'_, PyAny>) = kv.extract().map_err(pyerr)?;
                fk = worse(fk, fit(&k, kt, cx)?);
                fv = worse(fv, fit(&x, vt, cx)?);
                if fk.is_none() || fv.is_none() {
                    return Ok(None);
                }
            }
            Some([vec![62], fk.unwrap_or_default(), fv.unwrap_or_default()].concat())
        }
        T::Json(_) if v.is_instance_of::<PyDict>() => Some(vec![63]),
        _ => None,
    })
}

/// [`fit`] for an Enum with `pairs`: a `str` that is one of its names
/// first of all; an `int` that is one of its values only when no other
/// member fits.
fn fit_enum<T: Copy + PartialEq + std::fmt::Display + TryFrom<i64>>(
    v: &Bound<'_, PyAny>,
    pairs: &[(String, T)],
    int: &Option<Bound<'_, PyInt>>,
) -> Result<Fit, Bad> {
    if let Ok(s) = v.cast::<PyString>() {
        let s = s.to_str().map_err(pyerr)?;
        return Ok(pairs.iter().any(|(n, _)| n == s).then(|| vec![30]));
    }
    Ok(match int.as_ref().and_then(|i| i.extract::<i64>().ok()) {
        Some(x) => pairs
            .iter()
            .any(|&(_, e)| T::try_from(x).is_ok_and(|x| x == e))
            .then(|| vec![81]),
        None => None,
    })
}

/// Whether the `int` `i` is within the integer type `t`'s range.
fn int_fits(i: &Bound<'_, PyInt>, t: &ChType) -> Result<(), Bad> {
    use ChType as T;
    let ok = match t {
        T::Int8 => i.extract::<i8>().is_ok(),
        T::UInt8 => i.extract::<u8>().is_ok(),
        T::Int16 => i.extract::<i16>().is_ok(),
        T::UInt16 => i.extract::<u16>().is_ok(),
        T::Int32 => i.extract::<i32>().is_ok(),
        T::UInt32 => i.extract::<u32>().is_ok(),
        T::Int64 => i.extract::<i64>().is_ok(),
        T::UInt64 => i.extract::<u64>().is_ok(),
        T::Int128 => i.extract::<i128>().is_ok(),
        T::UInt128 => i.extract::<u128>().is_ok(),
        T::Int256 => return le_bytes(i, true, t).map(drop),
        T::UInt256 => return le_bytes(i, false, t).map(drop),
        _ => false,
    };
    if ok { Ok(()) } else { Err(out_of_range(i, t)) }
}

/// The type of a JSON path or a Dynamic value with no declared type,
/// inferred from the Python value `v` as the server infers JSON input:
/// `str` is String, `bool` Bool, `int` Int64 (UInt64 from 2^63 to 2^64 - 1),
/// `float` Float64, `datetime` DateTime64(6), and a `list` an Array of its
/// items' common type (integers with floats are Float64, non-negative
/// integers with UInt64 ones UInt64; an empty list is Array(String); a list
/// of dicts is Array(JSON) as the server makes it). Beyond JSON: `bytes` is
/// String, `date` Date32, `Decimal` Decimal(P, S) of its digits, `UUID`,
/// `IPv4Address` and `IPv6Address` their types.
fn infer(v: &Bound<'_, PyAny>, cx: &Cx) -> Result<ChType, Bad> {
    let t = infer_raw(v, cx, 0)?;
    if has_mix(&t) {
        return Err(format!(
            "{} mixes negative integers and integers past the Int64 maximum",
            short(v)?
        )
        .into());
    }
    let t = finish(t);
    floats_exact(v, &t)?;
    Ok(t)
}

/// Whether each `int` in `v` that inferred type `t` makes a Float64 (by a
/// list that mixes ints and floats) is one a Float64 holds exactly.
fn floats_exact(v: &Bound<'_, PyAny>, t: &ChType) -> Result<(), Bad> {
    match t {
        ChType::Float64 if !v.is_instance_of::<PyFloat>() => {
            let exact = as_int(v)?
                .and_then(|i| i.extract::<i128>().ok())
                .is_some_and(|x| (x as f64) as i128 == x);
            if !exact {
                return Err(format!("Float64 cannot hold {} exactly", short(v)?).into());
            }
            Ok(())
        }
        ChType::Array(inner) if matches!(**inner, ChType::Float64 | ChType::Array(_)) => {
            if let Ok(l) = v.cast::<PyList>() {
                for x in l.iter() {
                    floats_exact(&x, inner)?;
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Inferred types before [`finish`]: `Int64` for a negative integer is
/// [`Neg`], an item of an empty list [`ChType::Nothing`], negative and
/// UInt64 integers together [`Mix`].
pub const NEG: &str = "-Int64";
pub const MIX: &str = "-Mix";

pub fn other(s: &str) -> ChType {
    ChType::Other(s.into())
}

pub fn has_mix(t: &ChType) -> bool {
    match t {
        ChType::Other(s) => s == MIX,
        ChType::Array(i) => has_mix(i),
        _ => false,
    }
}

/// Replaces the markers of [`infer_raw`] with real types.
pub fn finish(t: ChType) -> ChType {
    match t {
        ChType::Other(s) if s == NEG => ChType::Int64,
        ChType::Nothing => ChType::String,
        ChType::Array(i) => ChType::Array(Box::new(finish(*i))),
        t => t,
    }
}

/// The JSON type of an array of dicts, as the server infers it.
pub fn array_json() -> ChType {
    parse("JSON(max_dynamic_types=16, max_dynamic_paths=256)").expect("a valid type")
}

/// The most lists a value inferred may be nested in: a type holds at most
/// 32 levels.
pub const MAX_LISTS: usize = 31;

/// [`infer`] for `v` inside `lists` lists.
fn infer_raw(v: &Bound<'_, PyAny>, cx: &Cx, lists: usize) -> Result<ChType, Bad> {
    use ChType as T;
    let py = v.py();
    let is = |cls: &Py<PyAny>| v.is_instance(cls.bind(py)).unwrap_or(false);
    if v.is_instance_of::<PyString>() || v.is_instance_of::<PyBytes>() {
        return Ok(T::String);
    }
    if v.is_instance_of::<PyBool>() || is_numpy_bool(v) {
        return Ok(T::Bool);
    }
    if v.is_instance_of::<PyFloat>() {
        return Ok(T::Float64);
    }
    if type_name(v) == "numpy.float32" {
        return Ok(T::Float32);
    }
    if let Some(i) = as_int(v)? {
        if let Ok(x) = i.extract::<i64>() {
            return Ok(if x < 0 { other(NEG) } else { T::Int64 });
        }
        if i.extract::<u64>().is_ok() {
            return Ok(T::UInt64);
        }
        return Err(format!("{} is out of the Int64 and UInt64 ranges", short(v)?).into());
    }
    if is(&cx.datetime) {
        let p = if cx.nanos(v)? == 0 { 6 } else { 9 };
        return Ok(T::DateTime64(p, None));
    }
    if is(&cx.date) {
        return Ok(T::Date32);
    }
    if is(&cx.decimal) {
        return decimal_type(v, cx);
    }
    if is(&cx.uuid) {
        return Ok(T::Uuid);
    }
    if is(&cx.ipv4) {
        return Ok(T::Ipv4);
    }
    if is(&cx.ipv6) {
        return Ok(T::Ipv6);
    }
    // An object, as the server types one in a JSON array.
    if v.is_instance_of::<PyDict>() {
        return Ok(array_json());
    }
    if let Ok(l) = v.cast::<PyList>() {
        if lists == MAX_LISTS {
            return Err(
                format!("lists nested deeper than {MAX_LISTS}, which no type holds").into(),
            );
        }
        if !l.is_empty() && l.iter().all(|x| x.is_instance_of::<PyDict>()) {
            return Ok(T::Array(Box::new(array_json())));
        }
        let mut inner = T::Nothing;
        for x in l.iter() {
            if x.is_none() {
                return Err(format!("{} holds None, which a JSON array cannot", short(v)?).into());
            }
            if x.is_instance_of::<PyDict>() {
                return Err(format!("{} mixes dicts and other values", short(v)?).into());
            }
            let t = infer_raw(&x, cx, lists + 1)?;
            inner = match (common(&inner, &t), &inner, &t) {
                (Some(t), ..) => t,
                (None, T::Decimal(..), T::Decimal(..)) => {
                    return Err(format!(
                        "{}: no Decimal holds both {inner} and {t}, past 76 digits",
                        short(v)?
                    )
                    .into());
                }
                _ => {
                    return Err(format!(
                        "{} mixes values of types {} and {}",
                        short(v)?,
                        finish(inner),
                        finish(t)
                    )
                    .into());
                }
            };
        }
        return Ok(T::Array(Box::new(inner)));
    }
    Err(format!("cannot infer a type for a {}", type_name(v)).into())
}

/// The common type of two inferred types; `None` when there is none.
pub fn common(a: &ChType, b: &ChType) -> Option<ChType> {
    use ChType as T;
    let num = |t: &ChType| match t {
        T::Other(s) if s == NEG => Some(0),
        T::Int64 => Some(1),
        T::UInt64 => Some(2),
        T::Other(s) if s == MIX => Some(3),
        T::Float64 => Some(4),
        _ => None,
    };
    if a == b || *b == T::Nothing {
        return Some(a.clone());
    }
    if *a == T::Nothing {
        return Some(b.clone());
    }
    if let (Some(x), Some(y)) = (num(a), num(b)) {
        return Some(match (x.max(y), x.min(y)) {
            (4, _) => T::Float64,
            (3, _) | (2, 0) => other(MIX),
            (2, _) => T::UInt64,
            (1, _) => T::Int64,
            _ => other(NEG),
        });
    }
    match (a, b) {
        (T::Array(x), T::Array(y)) => Some(T::Array(Box::new(common(x, y)?))),
        // The integer digits of the one with more, the scale of the finer.
        (T::Decimal(p1, s1), T::Decimal(p2, s2)) => {
            let s = *s1.max(s2);
            let p = (p1 - s1).max(p2 - s2) + s;
            (p <= 76).then_some(T::Decimal(p, s))
        }
        _ => None,
    }
}

/// `Decimal(P, S)` holding the `Decimal` `v` exactly.
fn decimal_type(v: &Bound<'_, PyAny>, cx: &Cx) -> Result<ChType, Bad> {
    let t = plain_decimal(v, cx)?
        .call_method0("as_tuple")
        .map_err(pyerr)?;
    let digits = t.getattr("digits").and_then(|d| d.len()).map_err(pyerr)?;
    let exp = t.getattr("exponent").map_err(pyerr)?;
    let exp: i64 = exp
        .extract()
        .map_err(|e| Bad::of(e, |_| format!("{v} is not a finite number")))?;
    let scale = (-exp).max(0);
    let int_digits = (digits as i64 + exp).max(0);
    let p = (int_digits + scale).max(1);
    if p > 76 {
        return Err(format!("{v} has more than the 76 digits a Decimal holds").into());
    }
    Ok(ChType::Decimal(p as u8, scale as u8))
}

/// A row of a JSON column: a `dict`, or a `str` or `bytes` of JSON text
/// holding an object.
pub fn json_row(
    j: &mut Json,
    params: &JsonParams,
    v: &Bound<'_, PyAny>,
    cx: &mut Cx,
) -> Result<(), Bad> {
    // The server takes no string inside JSON text for an object.
    if !cx.text && (v.is_instance_of::<PyString>() || v.is_instance_of::<PyBytes>()) {
        let s = match v.cast::<PyString>() {
            Ok(s) => s.to_str().map_err(pyerr)?,
            Err(_) => {
                std::str::from_utf8(v.cast::<PyBytes>().map_err(|e| pyerr(e.into()))?.as_bytes())
                    .map_err(|_| Bad::from("JSON text that is not UTF-8".to_string()))?
            }
        };
        return json_text_row(j, params, s, v.py(), cx);
    }
    let d = v.cast::<PyDict>().map_err(|_| match cx.text {
        true => expected("a JSON object", v),
        false => expected("dict or str of a JSON object", v),
    })?;
    // A copy, which no code of the caller's can change while it is read.
    let d = own(d.as_any(), cx)?;
    let mut leaves = Vec::new();
    flatten(
        d.cast::<PyDict>().map_err(|e| pyerr(e.into()))?,
        params,
        &mut leaves,
        cx,
    )?;
    json_push(j, &leaves, cx)
}

/// A row of a JSON column from JSON text, read as the server reads it: a
/// number at a typed path of a Decimal type is that decimal exactly; for
/// dates and times see [`text_ticks`] and [`text_number`].
pub fn json_text_row(
    j: &mut Json,
    params: &JsonParams,
    s: &str,
    py: Python<'_>,
    cx: &mut Cx,
) -> Result<(), Bad> {
    let o = json_text::parse(s).map_err(|e| Bad::from(format!("not JSON text: {e}")))?;
    let d = json_obj(py, o, params, cx)?;
    let mut leaves = Vec::new();
    flatten(&d, params, &mut leaves, cx)?;
    let was = std::mem::replace(&mut cx.text, true);
    let r = json_push(j, &leaves, cx);
    cx.text = was;
    r
}

/// Appends a JSON row of `leaves`: a typed path takes its value as its
/// column does, any other path is typed by [`infer`].
fn json_push(
    j: &mut Json,
    leaves: &[(String, Option<ChType>, Bound<'_, PyAny>)],
    cx: &mut Cx,
) -> Result<(), Bad> {
    let mut bad = None;
    let r = j.push_row(|row| {
        for (path, typed, x) in leaves {
            let mut fail = |b: Bad| {
                bad = Some(b.map(|m| format!("path {path}: {m}")));
                chconn::Error::Usage(String::new())
            };
            match typed {
                Some(t) => row.typed(path, |c| push(c, t, x, cx).map_err(&mut fail))?,
                None => {
                    let t = infer(x, cx).map_err(&mut fail)?;
                    let name = t.to_string();
                    row.dynamic(path, &name, |c| push(c, &t, x, cx).map_err(&mut fail))?;
                }
            }
        }
        Ok(())
    });
    match (r, bad) {
        (Ok(()), _) => Ok(()),
        (Err(_), Some(b)) => Err(b),
        (Err(e), None) => Err(e.to_string().into()),
    }
}

/// How the values in a JSON container are read.
enum Ctx<'t> {
    /// The paths of a row's object below `prefix`.
    Row(Option<String>, &'t JsonParams),
    /// A value of the type given, if one is known.
    Typed(Option<&'t ChType>),
}

impl<'t> Ctx<'t> {
    /// How the value at key `k`, or with no key item `i` of an array, is
    /// read.
    fn child(&self, k: Option<&str>, i: usize) -> Ctx<'t> {
        use ChType as T;
        match (self, k) {
            (Ctx::Row(prefix, params), Some(k)) => {
                let path = match prefix {
                    Some(p) => format!("{p}.{k}"),
                    None => k.to_string(),
                };
                match params
                    .typed_paths
                    .binary_search_by(|(p, _)| p.as_str().cmp(&path))
                {
                    Ok(i) => Ctx::Typed(Some(bare(&params.typed_paths[i].1))),
                    Err(_) => Ctx::Row(Some(path), params),
                }
            }
            (Ctx::Typed(Some(T::Json(params))), Some(_)) => Ctx::Row(None, params).child(k, i),
            (Ctx::Typed(Some(t)), k) => Ctx::Typed(match (t, k) {
                (T::Array(t), None) => Some(bare(t)),
                (T::Map(_, t), Some(_)) => Some(bare(t)),
                (T::Tuple(elems), Some(k)) => elems
                    .iter()
                    .find(|(n, _)| n.as_deref() == Some(k))
                    .map(|(_, t)| bare(t)),
                (T::Tuple(elems), None) => elems.get(i).map(|(_, t)| bare(t)),
                _ => None,
            }),
            (Ctx::Row(..), None) | (Ctx::Typed(None), _) => Ctx::Typed(None),
        }
    }
}

/// `t` out of the types that hold its values as they are.
fn bare(t: &ChType) -> &ChType {
    match t {
        ChType::Nullable(t) | ChType::LowCardinality(t) | ChType::SimpleAggregateFunction(_, t) => {
            bare(t)
        }
        t => t,
    }
}

/// The JSON object `o` of a row as a dict, its values read as the server
/// reads them for the typed path they are at, if any (see [`json_scalar`]).
/// Nested arrays and objects are read with a stack of their own.
fn json_obj<'py>(
    py: Python<'py>,
    o: Vec<(Cow<'_, str>, J<'_>)>,
    params: &JsonParams,
    cx: &Cx,
) -> Result<Bound<'py, PyDict>, Bad> {
    enum Items<'a> {
        Arr(std::vec::IntoIter<J<'a>>),
        Obj(std::vec::IntoIter<(Cow<'a, str>, J<'a>)>),
    }
    struct Frame<'py, 'a, 't> {
        out: Bound<'py, PyAny>,
        items: Items<'a>,
        next: usize,
        ctx: Ctx<'t>,
        key: Option<Cow<'a, str>>,
    }
    let put = |out: &Bound<'py, PyAny>, k: Option<&str>, x: Bound<'py, PyAny>| match k {
        Some(k) => out.set_item(k, x).map_err(pyerr),
        None => out
            .cast::<PyList>()
            .map_err(|e| pyerr(e.into()))?
            .append(x)
            .map_err(pyerr),
    };
    let mut stack = vec![Frame {
        out: PyDict::new(py).into_any(),
        items: Items::Obj(o.into_iter()),
        next: 0,
        ctx: Ctx::Row(None, params),
        key: None,
    }];
    loop {
        let f = stack.last_mut().expect("a frame until the top one ends");
        let next = match &mut f.items {
            Items::Arr(it) => it.next().map(|v| (None, v)),
            Items::Obj(it) => it.next().map(|(k, v)| (Some(k), v)),
        };
        let Some((k, v)) = next else {
            let done = stack.pop().expect("the frame read");
            match stack.last() {
                None => return done.out.cast_into::<PyDict>().map_err(|e| pyerr(e.into())),
                Some(up) => put(&up.out, done.key.as_deref(), done.out)?,
            }
            continue;
        };
        let ctx = f.ctx.child(k.as_deref(), f.next);
        f.next += 1;
        match v {
            J::Arr(a) => stack.push(Frame {
                out: PyList::empty(py).into_any(),
                items: Items::Arr(a.into_iter()),
                next: 0,
                ctx,
                key: k,
            }),
            J::Obj(o) => stack.push(Frame {
                out: PyDict::new(py).into_any(),
                items: Items::Obj(o.into_iter()),
                next: 0,
                ctx,
                key: k,
            }),
            v => {
                let hint = match ctx {
                    Ctx::Typed(t) => t,
                    Ctx::Row(..) => None,
                };
                put(&f.out, k.as_deref(), json_scalar(py, v, hint, cx)?)?;
            }
        }
    }
}

/// The JSON scalar `v` as a Python value for a value of type `hint`, if
/// one is known: a number is a `Decimal` for a Decimal type, and for a
/// DateTime64 when it has a fraction or an exponent; else an `int`, or a
/// `float` when it has one of these.
fn json_scalar<'py>(
    py: Python<'py>,
    v: J<'_>,
    hint: Option<&ChType>,
    cx: &Cx,
) -> Result<Bound<'py, PyAny>, Bad> {
    use ChType as T;
    Ok(match v {
        J::Null => py.None().into_bound(py),
        J::Bool(b) => PyBool::new(py, b).to_owned().into_any(),
        J::Str(s) => PyString::new(py, &s).into_any(),
        J::Num(t) => {
            let int = !t.bytes().any(|c| matches!(c, b'.' | b'e' | b'E'));
            match hint {
                Some(T::Decimal(..)) => cx.decimal.bind(py).call1((t,)).map_err(pyerr)?,
                Some(T::DateTime64(..)) if !int => {
                    cx.decimal.bind(py).call1((t,)).map_err(pyerr)?
                }
                _ if int => PyInt::type_object(py).call1((t,)).map_err(pyerr)?,
                _ => PyFloat::new(py, t.parse::<f64>().expect("a checked number")).into_any(),
            }
        }
        J::Arr(_) | J::Obj(_) => unreachable!("read by json_obj"),
    })
}

/// A copy of `v` that no code of the caller's can change: each dict, list
/// and tuple in it copied, an iterator read into a list, and a masked item
/// of a NumPy array made `None`. Nested more
/// than [`MAX_DEPTH`] deep (or holding itself) it is refused. Read with a
/// stack of its own, not by recursion.
fn own<'py>(v: &Bound<'py, PyAny>, cx: &Cx) -> Result<Bound<'py, PyAny>, Bad> {
    let py = v.py();
    /// A container being copied: what it held, how much of it is done, the
    /// copy (a list for a tuple until it is done), and its key in its
    /// parent's copy if that is a dict.
    struct Frame<'py> {
        items: Bound<'py, PyList>,
        next: usize,
        out: Bound<'py, PyAny>,
        dict: bool,
        tuple: bool,
        key: Option<Bound<'py, PyAny>>,
    }
    let open = |x: &Bound<'py, PyAny>, key, depth: usize| -> Result<Option<Frame<'py>>, Bad> {
        let dict = x.is_instance_of::<PyDict>();
        let tuple = x.is_instance_of::<PyTuple>();
        let seq = !(x.is_instance_of::<PyString>() || x.is_instance_of::<PyBytes>())
            && (tuple
                || x.is_instance_of::<PyList>()
                // SAFETY: GIL held.
                || unsafe { pyo3::ffi::PyIter_Check(x.as_ptr()) } != 0);
        if !dict && !seq {
            return Ok(None);
        }
        if depth > MAX_DEPTH {
            return Err(format!("a value nested deeper than {MAX_DEPTH} dicts and lists").into());
        }
        let items = if dict {
            x.cast::<PyDict>().map_err(|e| pyerr(e.into()))?.items()
        } else {
            PyList::type_object(py)
                .call1((x,))
                .map_err(pyerr)?
                .cast_into::<PyList>()
                .map_err(|e| pyerr(e.into()))?
        };
        let out = if dict {
            PyDict::new(py).into_any()
        } else {
            PyList::empty(py).into_any()
        };
        Ok(Some(Frame {
            items,
            next: 0,
            out,
            dict,
            tuple,
            key,
        }))
    };
    let put = |f: &Frame<'py>, key: Option<Bound<'py, PyAny>>, x: Bound<'py, PyAny>| {
        match key {
            Some(k) => f.out.set_item(k, x),
            None => f
                .out
                .cast::<PyList>()
                .map_err(PyErr::from)
                .and_then(|l| l.append(x)),
        }
        .map_err(pyerr)
    };
    let Some(top) = open(v, None, 1)? else {
        return Ok(v.clone());
    };
    let mut stack = vec![top];
    loop {
        let f = stack.last_mut().expect("a frame until the top one ends");
        if f.next == f.items.len() {
            let f = stack.pop().expect("the frame read");
            let done = if f.tuple {
                f.out
                    .cast::<PyList>()
                    .map_err(|e| pyerr(e.into()))?
                    .to_tuple()
                    .into_any()
            } else {
                f.out
            };
            match stack.last() {
                None => return Ok(done),
                Some(up) => put(up, f.key, done)?,
            }
            continue;
        }
        let item = f.items.get_item(f.next).map_err(pyerr)?;
        f.next += 1;
        let (key, x) = if f.dict {
            let (k, x): (Bound<'py, PyAny>, Bound<'py, PyAny>) = item.extract().map_err(pyerr)?;
            (Some(k), x)
        } else {
            (None, item)
        };
        let x = match cx.is_masked(&x)? {
            true => py.None().into_bound(py),
            false => x,
        };
        let depth = stack.len() + 1;
        match open(&x, key.clone(), depth)? {
            Some(child) => stack.push(child),
            None => put(stack.last().expect("the frame read"), key, x)?,
        }
    }
}

/// The leaves of the JSON object `obj`: each path, its typed path's type if
/// it is one, and its value. A `None` leaves the path absent (a typed path
/// then gets NULL or its type's default); paths a `SKIP` names are left
/// out. Nested dicts are read with a stack of their own.
fn flatten<'py>(
    obj: &Bound<'py, PyDict>,
    params: &JsonParams,
    out: &mut Vec<(String, Option<ChType>, Bound<'py, PyAny>)>,
    cx: &mut Cx,
) -> Result<(), Bad> {
    let mut seen = std::collections::HashSet::new();
    let mut stack = vec![(obj.items(), 0usize, None::<String>)];
    while let Some((items, next, prefix)) = stack.last_mut() {
        if *next == items.len() {
            stack.pop();
            continue;
        }
        let (k, x): (Bound<'py, PyAny>, Bound<'py, PyAny>) = items
            .get_item(*next)
            .and_then(|i| i.extract())
            .map_err(pyerr)?;
        *next += 1;
        let k = k
            .cast::<PyString>()
            .map_err(|_| Bad::from(format!("a JSON key must be a str, not {}", type_name(&k))))?
            .to_str()
            .map_err(pyerr)?;
        // An empty key is an empty path segment: {"": {"x": 1}} is `.x`.
        let path = match prefix {
            Some(p) => format!("{p}.{k}"),
            None => k.to_string(),
        };
        if x.is_none() {
            continue;
        }
        let typed = params
            .typed_paths
            .binary_search_by(|(p, _)| p.as_str().cmp(&path))
            .ok()
            .map(|i| params.typed_paths[i].1.clone());
        if typed.is_none() && skipped(&path, params, cx)? {
            continue;
        }
        if let (None, Ok(d)) = (&typed, x.cast::<PyDict>()) {
            stack.push((d.items(), 0, Some(path)));
            continue;
        }
        if !seen.insert(path.clone()) {
            return Err(format!("JSON path {path} is given twice").into());
        }
        out.push((path, typed, x));
    }
    Ok(())
}

/// Whether a `SKIP` or `SKIP REGEXP` of the type names `path`.
pub fn skipped(path: &str, params: &JsonParams, cx: &mut Cx) -> Result<bool, Bad> {
    if params.skip.iter().any(|s| {
        path == s
            || path
                .strip_prefix(s.as_str())
                .is_some_and(|r| r.starts_with('.'))
    }) {
        return Ok(true);
    }
    for re in &params.skip_regexp {
        if cx.regexp_matches(re, path)? {
            return Ok(true);
        }
    }
    Ok(false)
}
