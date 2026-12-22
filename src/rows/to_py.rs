//! Columns as Python values, one object per row, made column by column in
//! tight per-type loops on the caller's thread with the GIL held.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::os::raw::c_char;
use std::ptr;

use chconn::codec::column::{AnyColumn, Column};
use chconn::codec::types::ChType;
use pyo3::exceptions::PyUnicodeDecodeError;
use pyo3::ffi;
use pyo3::prelude::*;

use crate::errors::err;

/// Owned references, released on drop; a taken slot holds null.
pub struct Objs(pub Vec<*mut ffi::PyObject>);

impl Drop for Objs {
    fn drop(&mut self) {
        // SAFETY: an `Objs` lives only on the caller's thread, GIL held.
        for &o in &self.0 {
            unsafe { ffi::Py_XDECREF(o) }
        }
    }
}

/// A new reference to `None`.
fn none() -> *mut ffi::PyObject {
    // SAFETY: GIL held by every caller.
    unsafe {
        let o = ffi::Py_None();
        ffi::Py_INCREF(o);
        o
    }
}

/// `f(arg)`, stealing `arg`: a new reference, or null with an error set.
///
/// # Safety
/// GIL held; `arg` is an owned reference or null with an error set.
unsafe fn call1(f: &Py<PyAny>, arg: *mut ffi::PyObject) -> *mut ffi::PyObject {
    unsafe { call2(f, arg, ptr::null_mut()) }
}

/// `f(a)` or, when `b` is not null, `f(a, b)`; steals both.
///
/// # Safety
/// GIL held; `a` is an owned reference or null with an error set; `b` is an
/// owned reference or null.
unsafe fn call2(f: &Py<PyAny>, a: *mut ffi::PyObject, b: *mut ffi::PyObject) -> *mut ffi::PyObject {
    unsafe {
        if a.is_null() {
            ffi::Py_XDECREF(b);
            return ptr::null_mut();
        }
        let n = if b.is_null() { 1 } else { 2 };
        let args = ffi::PyTuple_New(n);
        if args.is_null() {
            ffi::Py_DECREF(a);
            ffi::Py_XDECREF(b);
            return ptr::null_mut();
        }
        ffi::PyTuple_SetItem(args, 0, a);
        if !b.is_null() {
            ffi::PyTuple_SetItem(args, 1, b);
        }
        let o = ffi::PyObject_Call(f.as_ptr(), args, ptr::null_mut());
        ffi::Py_DECREF(args);
        o
    }
}

/// A new reference to `o`.
fn new_ref(o: &Py<PyAny>) -> *mut ffi::PyObject {
    // SAFETY: GIL held by every caller; `o` is alive.
    unsafe { ffi::Py_INCREF(o.as_ptr()) };
    o.as_ptr()
}

fn bytes(b: &[u8]) -> *mut ffi::PyObject {
    // SAFETY: GIL held by every caller; the call copies `b`.
    unsafe {
        ffi::PyBytes_FromStringAndSize(b.as_ptr().cast::<c_char>(), b.len() as ffi::Py_ssize_t)
    }
}

/// The zone a `DateTime` column's values are shown in.
struct Tz {
    tzinfo: Py<PyAny>,
    /// `tzinfo.fromutc`; `None` for UTC, whose wall time is the instant's.
    fromutc: Option<Py<PyAny>>,
}

/// What one result needs to make its values: the Python classes, and the
/// zone of each `DateTime` in its columns.
pub struct Ctx {
    date: Py<PyAny>,
    datetime: Py<PyAny>,
    decimal: Py<PyAny>,
    uuid: Py<PyAny>,
    ipv4: Py<PyAny>,
    ipv6: Py<PyAny>,
    /// By zone name; a `DateTime` without one is in `server`'s.
    zones: HashMap<String, Tz>,
    server: String,
}

impl Ctx {
    /// The context for columns of types `types`; `server` is the zone of a
    /// `DateTime` without one.
    pub fn new<'a>(
        py: Python<'_>,
        types: impl IntoIterator<Item = &'a ChType>,
        server: String,
    ) -> PyResult<Ctx> {
        let dt = py.import("datetime")?;
        let ip = py.import("ipaddress")?;
        let mut cx = Ctx {
            date: dt.getattr("date")?.unbind(),
            datetime: dt.getattr("datetime")?.unbind(),
            decimal: py.import("decimal")?.getattr("Decimal")?.unbind(),
            uuid: py.import("uuid")?.getattr("UUID")?.unbind(),
            ipv4: ip.getattr("IPv4Address")?.unbind(),
            ipv6: ip.getattr("IPv6Address")?.unbind(),
            zones: HashMap::new(),
            server,
        };
        for ty in types {
            cx.add_zones(py, ty)?;
        }
        Ok(cx)
    }

    /// Adds the zones of the `DateTime`s in `ty`.
    fn add_zones(&mut self, py: Python<'_>, ty: &ChType) -> PyResult<()> {
        match ty {
            ChType::DateTime(z) | ChType::DateTime64(_, z) => {
                let name = z.as_deref().unwrap_or(&self.server).to_string();
                if let Entry::Vacant(slot) = self.zones.entry(name) {
                    let tz = if slot.key() == "UTC" {
                        let utc = py.import("datetime")?.getattr("timezone")?.getattr("utc")?;
                        Tz {
                            tzinfo: utc.unbind(),
                            fromutc: None,
                        }
                    } else {
                        let zi = py.import("zoneinfo")?;
                        let not_found = zi.getattr("ZoneInfoNotFoundError")?;
                        let tz = match zi.call_method1("ZoneInfo", (slot.key(),)) {
                            Ok(tz) => tz,
                            Err(e) if e.is_instance(py, &not_found) => {
                                let msg = format!(
                                    "time zone {:?} is not known to this Python; \
                                     `pip install tzdata` provides it",
                                    slot.key()
                                );
                                let new = err(py, "UnsupportedError", msg);
                                new.set_cause(py, Some(e));
                                return Err(new);
                            }
                            Err(e) => return Err(e),
                        };
                        Tz {
                            fromutc: Some(tz.getattr("fromutc")?.unbind()),
                            tzinfo: tz.unbind(),
                        }
                    };
                    slot.insert(tz);
                }
            }
            ChType::Nullable(t) | ChType::LowCardinality(t) | ChType::Array(t) => {
                self.add_zones(py, t)?;
            }
            ChType::Map(k, v) => {
                self.add_zones(py, k)?;
                self.add_zones(py, v)?;
            }
            ChType::Tuple(elems) => {
                for (_, t) in elems {
                    self.add_zones(py, t)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn zone(&self, z: &Option<String>) -> &Tz {
        &self.zones[z.as_deref().unwrap_or(&self.server)]
    }
}

/// The last value made and its key: sorted data repeats dates and times.
struct Last {
    key: i64,
    obj: *mut ffi::PyObject,
}

impl Last {
    fn new() -> Last {
        Last {
            key: 0,
            obj: ptr::null_mut(),
        }
    }

    /// A new reference to the value for `key`, made by `mk` unless it is the
    /// last one's.
    fn get(&mut self, key: i64, mk: impl FnOnce() -> *mut ffi::PyObject) -> *mut ffi::PyObject {
        // SAFETY: GIL held by every caller; `obj` holds one reference or null.
        unsafe {
            if key == self.key && !self.obj.is_null() {
                ffi::Py_INCREF(self.obj);
                return self.obj;
            }
            let o = mk();
            if !o.is_null() {
                ffi::Py_INCREF(o);
                ffi::Py_XDECREF(self.obj);
                self.obj = o;
                self.key = key;
            }
            o
        }
    }
}

impl Drop for Last {
    fn drop(&mut self) {
        // SAFETY: lives only on the caller's thread, GIL held.
        unsafe { ffi::Py_XDECREF(self.obj) }
    }
}

/// Calls `mk` for each row (`None` where `nulls` says NULL); `mk` returns a
/// new reference, or null with a Python error set.
fn fill(
    py: Python<'_>,
    rows: usize,
    nulls: Option<&[u8]>,
    mut mk: impl FnMut(usize) -> *mut ffi::PyObject,
) -> PyResult<Objs> {
    let mut out = Objs(Vec::with_capacity(rows));
    for i in 0..rows {
        let o = match nulls {
            Some(n) if n[i] != 0 => none(),
            _ => mk(i),
        };
        if o.is_null() {
            return Err(PyErr::fetch(py));
        }
        out.0.push(o);
    }
    Ok(out)
}

/// Column `name`'s `col` of type `ty` as Python values, one per row; rows
/// where `nulls` is set are `None`.
pub fn column(
    py: Python<'_>,
    cx: &Ctx,
    name: &str,
    col: &AnyColumn,
    ty: &ChType,
    nulls: Option<&[u8]>,
) -> PyResult<Objs> {
    use AnyColumn as A;
    use ChType as T;
    let n = col.len();
    // SAFETY (each closure): GIL held; the C calls return a new reference
    // or null with an error set.
    let uint = |v: u64| unsafe { ffi::PyLong_FromUnsignedLongLong(v) };
    let int = |v: i64| unsafe { ffi::PyLong_FromLongLong(v) };
    let float = |v: f64| unsafe { ffi::PyFloat_FromDouble(v) };
    match (col, ty) {
        (A::Nullable(c), T::Nullable(t)) => column(py, cx, name, c.inner(), t, Some(c.nulls())),
        (A::U8(c), T::UInt8) => {
            let v = c.values();
            fill(py, n, nulls, |i| uint(v[i].into()))
        }
        (A::U16(c), T::UInt16) => {
            let v = c.values();
            fill(py, n, nulls, |i| uint(v[i].into()))
        }
        (A::U32(c), T::UInt32) => {
            let v = c.values();
            fill(py, n, nulls, |i| uint(v[i].into()))
        }
        (A::U64(c), T::UInt64) => {
            let v = c.values();
            fill(py, n, nulls, |i| uint(v[i]))
        }
        (A::I8(c), T::Int8) => {
            let v = c.values();
            fill(py, n, nulls, |i| int(v[i].into()))
        }
        (A::I16(c), T::Int16) => {
            let v = c.values();
            fill(py, n, nulls, |i| int(v[i].into()))
        }
        (A::I32(c), T::Int32) => {
            let v = c.values();
            fill(py, n, nulls, |i| int(v[i].into()))
        }
        (A::I64(c), T::Int64) => {
            let v = c.values();
            fill(py, n, nulls, |i| int(v[i]))
        }
        (A::F32(c), T::Float32) => {
            let v = c.values();
            fill(py, n, nulls, |i| float(v[i].into()))
        }
        (A::F64(c), T::Float64) => {
            let v = c.values();
            fill(py, n, nulls, |i| float(v[i]))
        }
        (A::Bool(c), T::Bool) => {
            let v = c.values();
            // SAFETY: as above.
            fill(py, n, nulls, |i| unsafe {
                ffi::PyBool_FromLong(v[i].into())
            })
        }
        (A::Str(s), T::String) => fill(py, n, nulls, |i| {
            let b = s.get(i);
            // SAFETY: as above; the call copies the bytes.
            unsafe {
                ffi::PyUnicode_FromStringAndSize(
                    b.as_ptr().cast::<c_char>(),
                    b.len() as ffi::Py_ssize_t,
                )
            }
        })
        .map_err(|e| {
            if e.is_instance_of::<PyUnicodeDecodeError>(py) {
                err(
                    py,
                    "UnsupportedError",
                    format!(
                        "column `{name}` has a value that is not valid UTF-8; \
                         binary strings are not supported yet"
                    ),
                )
            } else {
                e
            }
        }),
        (A::FixedStr(f), T::FixedString(_)) => fill(py, n, nulls, |i| bytes(f.get(i))),
        (A::FixedStr(f), T::Ipv6) => fill(py, n, nulls, |i| {
            // SAFETY: as above; `call1` steals the bytes.
            unsafe { call1(&cx.ipv6, bytes(f.get(i))) }
        }),
        (A::U32(c), T::Ipv4) => {
            let v = c.values();
            fill(py, n, nulls, |i| unsafe {
                call1(&cx.ipv4, uint(v[i].into()))
            })
        }
        (A::Uuid(u), T::Uuid) => fill(py, n, nulls, |i| {
            // SAFETY: as above. `UUID(None, bytes)`: `bytes` is its second
            // parameter.
            unsafe { call2(&cx.uuid, none(), bytes(&u.get(i))) }
        }),
        (A::U16(c), T::Date) => {
            let v = c.values();
            let mut last = Last::new();
            fill(py, n, nulls, |i| {
                last.get(v[i].into(), || date(cx, v[i].into()))
            })
        }
        (A::I32(c), T::Date32) => {
            let v = c.values();
            let mut last = Last::new();
            fill(py, n, nulls, |i| {
                last.get(v[i].into(), || date(cx, v[i].into()))
            })
        }
        (A::U32(c), T::DateTime(z)) => {
            let (v, tz) = (c.values(), cx.zone(z));
            let mut last = Last::new();
            fill(py, n, nulls, |i| {
                last.get(v[i].into(), || datetime(cx, tz, v[i].into(), 0))
            })
        }
        (A::I64(c), T::DateTime64(p, z)) => {
            let (v, tz) = (c.values(), cx.zone(z));
            let per_sec = 10i64.pow((*p).min(9).into());
            let mut last = Last::new();
            fill(py, n, nulls, |i| {
                last.get(v[i], || {
                    let (s, frac) = (v[i].div_euclid(per_sec), v[i].rem_euclid(per_sec));
                    // Cut to microseconds.
                    let us = (i128::from(frac) * 1_000_000 / i128::from(per_sec)) as u32;
                    datetime(cx, tz, s, us)
                })
            })
        }
        (A::I32(c), T::Decimal(_, s)) => {
            let v = c.values();
            fill(py, n, nulls, |i| decimal(cx, v[i].into(), *s))
        }
        (A::I64(c), T::Decimal(_, s)) => {
            let v = c.values();
            fill(py, n, nulls, |i| decimal(cx, v[i].into(), *s))
        }
        (A::I128(c), T::Decimal(_, s)) => {
            let v = c.values();
            fill(py, n, nulls, |i| decimal(cx, v[i], *s))
        }
        (A::I8(c), T::Enum8(names)) => enums(py, name, c.values(), names, nulls),
        (A::I16(c), T::Enum16(names)) => enums(py, name, c.values(), names, nulls),
        (A::LowCardinality(lc), T::LowCardinality(t)) => {
            // Each dictionary entry becomes one object, shared by its rows.
            let dict = match (lc.dict(), &**t) {
                (A::Nullable(d), T::Nullable(t)) => {
                    let mut v = column(py, cx, name, d.inner(), t, None)?;
                    // Key 0 of a Nullable dictionary is NULL.
                    if let Some(first) = v.0.first_mut() {
                        // SAFETY: GIL held; the slot owns its reference.
                        unsafe { ffi::Py_DECREF(*first) };
                        *first = none();
                    }
                    v
                }
                (d, t) => column(py, cx, name, d, t, None)?,
            };
            let mut out = Objs(Vec::with_capacity(n));
            for &k in lc.keys() {
                let Some(&o) = dict.0.get(k as usize) else {
                    return Err(corrupt(
                        py,
                        name,
                        format!("dictionary key {k} out of range"),
                    ));
                };
                // SAFETY: GIL held; `o` is alive in `dict`.
                unsafe { ffi::Py_INCREF(o) };
                out.0.push(o);
            }
            Ok(out)
        }
        (A::Array(a), T::Array(t)) => {
            let mut items = column(py, cx, name, a.inner(), t, None)?;
            fill(py, n, None, |i| {
                let r = a.range(i);
                // SAFETY: GIL held; `PyList_SetItem` steals each item, whose
                // slot is nulled so `items` does not release it again.
                unsafe {
                    let l = ffi::PyList_New(r.len() as ffi::Py_ssize_t);
                    if !l.is_null() {
                        for (j, slot) in items.0[r].iter_mut().enumerate() {
                            ffi::PyList_SetItem(
                                l,
                                j as ffi::Py_ssize_t,
                                std::mem::replace(slot, ptr::null_mut()),
                            );
                        }
                    }
                    l
                }
            })
        }
        (A::Map(m), T::Map(kt, vt)) => {
            let keys = column(py, cx, name, m.keys(), kt, None)?;
            let values = column(py, cx, name, m.values(), vt, None)?;
            fill(py, n, None, |i| {
                // SAFETY: GIL held; `PyDict_SetItem` takes its own references.
                unsafe {
                    let d = ffi::PyDict_New();
                    if d.is_null() {
                        return d;
                    }
                    for j in m.range(i) {
                        if ffi::PyDict_SetItem(d, keys.0[j], values.0[j]) != 0 {
                            ffi::Py_DECREF(d);
                            return ptr::null_mut();
                        }
                    }
                    d
                }
            })
        }
        (A::Tuple(t), T::Tuple(elems)) => {
            let cols = t.columns();
            if cols.len() != elems.len() {
                return Err(corrupt(py, name, "tuple arity"));
            }
            let mut parts = cols
                .iter()
                .zip(elems)
                .map(|(c, (_, ty))| column(py, cx, name, c, ty, None))
                .collect::<PyResult<Vec<_>>>()?;
            fill(py, n, None, |i| tuple(&mut parts, i))
        }
        _ => Err(err(
            py,
            "UnsupportedError",
            format!("column `{name}`: {ty} in rows"),
        )),
    }
}

/// Row `i` of `cols` as a new tuple, taking each value out of its column.
pub fn tuple(cols: &mut [Objs], i: usize) -> *mut ffi::PyObject {
    // SAFETY: GIL held by every caller; `PyTuple_SetItem` steals each value,
    // whose slot is nulled so its `Objs` does not release it again.
    unsafe {
        let t = ffi::PyTuple_New(cols.len() as ffi::Py_ssize_t);
        if !t.is_null() {
            for (c, col) in cols.iter_mut().enumerate() {
                let o = std::mem::replace(&mut col.0[i], ptr::null_mut());
                ffi::PyTuple_SetItem(t, c as ffi::Py_ssize_t, o);
            }
        }
        t
    }
}

fn corrupt(py: Python<'_>, name: &str, what: impl std::fmt::Display) -> PyErr {
    err(py, "NetworkError", format!("column `{name}`: {what}"))
}

/// Enum values as their names; each name is one object shared by its rows.
/// Enum values are sparse, so they go through a lookup sorted by value.
fn enums<V: Copy + Ord + std::fmt::Display>(
    py: Python<'_>,
    name: &str,
    values: &[V],
    names: &[(String, V)],
    nulls: Option<&[u8]>,
) -> PyResult<Objs> {
    let mut by_value: Vec<(V, usize)> = names.iter().enumerate().map(|(i, n)| (n.1, i)).collect();
    by_value.sort_unstable();
    let strs = names
        .iter()
        .map(|(s, _)| pyo3::types::PyString::new(py, s).into_any().unbind())
        .collect::<Vec<_>>();
    let mut out = Objs(Vec::with_capacity(values.len()));
    for (i, v) in values.iter().enumerate() {
        let o = match nulls {
            Some(n) if n[i] != 0 => none(),
            _ => match by_value.binary_search_by_key(v, |p| p.0) {
                Ok(j) => new_ref(&strs[by_value[j].1]),
                Err(_) => return Err(corrupt(py, name, format!("{v} is not in the enum"))),
            },
        };
        out.0.push(o);
    }
    Ok(out)
}

/// Year, month and day of `days` since 1970-01-01 (Howard Hinnant's
/// `civil_from_days`).
fn civil(days: i64) -> (i64, u8, u8) {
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

/// Year as the two big-endian bytes of a pickle state; `None` outside the
/// years `datetime` holds.
fn year_bytes(y: i64) -> Option<[u8; 2]> {
    (1..=9999).contains(&y).then(|| (y as u16).to_be_bytes())
}

fn out_of_range() -> *mut ffi::PyObject {
    // SAFETY: GIL held by every caller.
    unsafe {
        ffi::PyErr_SetString(
            ffi::PyExc_ValueError,
            c"date or time outside the years datetime holds".as_ptr(),
        );
    }
    ptr::null_mut()
}

/// A new `date` for `days` since the epoch, through the constructor's
/// pickle-state path, which skips argument parsing.
fn date(cx: &Ctx, days: i64) -> *mut ffi::PyObject {
    let (y, m, d) = civil(days);
    let Some([y0, y1]) = year_bytes(y) else {
        return out_of_range();
    };
    // SAFETY: GIL held by every caller; `call1` steals the bytes.
    unsafe { call1(&cx.date, bytes(&[y0, y1, m, d])) }
}

/// A new aware `datetime` for `secs` since the epoch plus `us`
/// microseconds, in `tz`. Built from the UTC fields through the pickle-state
/// path; a zone other than UTC then converts it with `tz.fromutc`.
fn datetime(cx: &Ctx, tz: &Tz, secs: i64, us: u32) -> *mut ffi::PyObject {
    let (y, m, d) = civil(secs.div_euclid(86_400));
    let s = secs.rem_euclid(86_400);
    let Some([y0, y1]) = year_bytes(y) else {
        return out_of_range();
    };
    let [_, u0, u1, u2] = us.to_be_bytes();
    let state = [
        y0,
        y1,
        m,
        d,
        (s / 3600) as u8,
        (s / 60 % 60) as u8,
        (s % 60) as u8,
        u0,
        u1,
        u2,
    ];
    // SAFETY: GIL held by every caller; `call2` steals both arguments.
    unsafe {
        let utc = call2(&cx.datetime, bytes(&state), new_ref(&tz.tzinfo));
        match &tz.fromutc {
            None => utc,
            Some(f) => call1(f, utc),
        }
    }
}

/// A new `Decimal` for `v` with `scale` digits after the point.
fn decimal(cx: &Ctx, v: i128, scale: u8) -> *mut ffi::PyObject {
    let text = decimal_text(v, scale);
    // SAFETY: GIL held by every caller; `call1` steals the string.
    unsafe {
        let s = ffi::PyUnicode_FromStringAndSize(
            text.as_ptr().cast::<c_char>(),
            text.len() as ffi::Py_ssize_t,
        );
        call1(&cx.decimal, s)
    }
}

/// `v` scaled down by `10^scale`, as decimal text with every scale digit.
fn decimal_text(v: i128, scale: u8) -> String {
    let digits = v.unsigned_abs().to_string();
    let scale = scale as usize;
    let mut out = String::with_capacity(digits.len() + scale + 3);
    if v < 0 {
        out.push('-');
    }
    if scale == 0 {
        out.push_str(&digits);
        return out;
    }
    let digits = format!("{digits:0>width$}", width = scale + 1);
    let (int, frac) = digits.split_at(digits.len() - scale);
    out.push_str(int);
    out.push('.');
    out.push_str(frac);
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
    fn decimal_texts() {
        assert_eq!(decimal_text(150, 2), "1.50");
        assert_eq!(decimal_text(-5, 3), "-0.005");
        assert_eq!(decimal_text(42, 0), "42");
        assert_eq!(
            decimal_text(i128::MIN + 1, 38),
            "-1.70141183460469231731687303715884105727"
        );
    }
}
