//! Columns as Python values, one object per row, made column by column in
//! tight per-type loops on the caller's thread with the GIL held.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::ffi::CString;
use std::os::raw::c_char;
use std::ptr;
use std::sync::{Arc, Mutex, PoisonError};

use chconn::codec::column::{AnyColumn, Column, DynValue, JsonValue, decode_shared};
use chconn::codec::types::ChType;
use pyo3::exceptions::PyUnicodeDecodeError;
use pyo3::ffi;
use pyo3::prelude::*;

use crate::errors::err;
use crate::paths::{Node, Paths};
use crate::schema::{resolved, variant_members};
use crate::text::{civil, scaled};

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
    timedelta: Py<PyAny>,
    /// By zone name; a `DateTime` without one is in `server`'s. Loaded when
    /// first needed: a Dynamic or JSON value may be of any zone.
    zones: Mutex<HashMap<String, Arc<Tz>>>,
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
            timedelta: dt.getattr("timedelta")?.unbind(),
            zones: Mutex::new(HashMap::new()),
            server,
        };
        // The zones the columns declare: one this Python lacks fails now.
        for ty in types {
            cx.add_zones(py, ty)?;
        }
        Ok(cx)
    }

    /// Loads the zones of the `DateTime`s in `ty`.
    fn add_zones(&mut self, py: Python<'_>, ty: &ChType) -> PyResult<()> {
        match &*resolved(ty) {
            ChType::DateTime(z) | ChType::DateTime64(_, z) => {
                self.zone(py, z)?;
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
            ChType::Variant(members) => {
                for t in members {
                    self.add_zones(py, t)?;
                }
            }
            ChType::Json(p) => {
                for (_, t) in &p.typed_paths {
                    self.add_zones(py, t)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// The zone of a `DateTime` of zone `z`, loaded on first use.
    fn zone(&self, py: Python<'_>, z: &Option<String>) -> PyResult<Arc<Tz>> {
        let name = z.as_deref().unwrap_or(&self.server);
        let zones = || self.zones.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(tz) = zones().get(name) {
            return Ok(tz.clone());
        }
        let tz = Arc::new(load_zone(py, name)?);
        zones().insert(name.to_string(), tz.clone());
        Ok(tz)
    }
}

/// The `tzinfo` of the zone named `name`.
pub fn tzinfo(py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
    Ok(load_zone(py, name)?.tzinfo)
}

/// The zone named `name`.
fn load_zone(py: Python<'_>, name: &str) -> PyResult<Tz> {
    if name == "UTC" {
        let utc = py.import("datetime")?.getattr("timezone")?.getattr("utc")?;
        return Ok(Tz {
            tzinfo: utc.unbind(),
            fromutc: None,
        });
    }
    let zi = py.import("zoneinfo")?;
    let not_found = zi.getattr("ZoneInfoNotFoundError")?;
    let tz = match zi.call_method1("ZoneInfo", (name,)) {
        Ok(tz) => tz,
        Err(e) if e.is_instance(py, &not_found) => {
            let msg = format!(
                "time zone {name:?} is not known to this Python; \
                 `pip install tzdata` provides it"
            );
            let new = err(py, "UnsupportedError", msg);
            new.set_cause(py, Some(e));
            return Err(new);
        }
        Err(e) => return Err(e),
    };
    Ok(Tz {
        fromutc: Some(tz.getattr("fromutc")?.unbind()),
        tzinfo: tz.unbind(),
    })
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
    let ty = &*resolved(ty);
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
                         query_arrow with strings=\"binary\" returns the bytes of a String"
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
            let (v, tz) = (c.values(), cx.zone(py, z)?);
            let mut last = Last::new();
            fill(py, n, nulls, |i| {
                last.get(v[i].into(), || datetime(cx, &tz, v[i].into(), 0))
            })
        }
        (A::I64(c), T::DateTime64(p, z)) => {
            let (v, tz) = (c.values(), cx.zone(py, z)?);
            let per_sec = 10i64.pow((*p).min(9).into());
            let mut last = Last::new();
            fill(py, n, nulls, |i| {
                last.get(v[i], || {
                    let (s, frac) = (v[i].div_euclid(per_sec), v[i].rem_euclid(per_sec));
                    // Cut to microseconds.
                    let us = (i128::from(frac) * 1_000_000 / i128::from(per_sec)) as u32;
                    datetime(cx, &tz, s, us)
                })
            })
        }
        (A::I32(c), T::Decimal(_, s)) => {
            let v = c.values();
            fill(py, n, nulls, |i| decimal(cx, v[i], *s))
        }
        (A::I64(c), T::Decimal(_, s)) => {
            let v = c.values();
            fill(py, n, nulls, |i| decimal(cx, v[i], *s))
        }
        (A::I128(c), T::Decimal(_, s)) => {
            let v = c.values();
            fill(py, n, nulls, |i| decimal(cx, v[i], *s))
        }
        (A::I256(c), T::Decimal(_, s)) => {
            let v = c.values();
            fill(py, n, nulls, |i| decimal(cx, v[i], *s))
        }
        (A::I128(c), T::Int128) => {
            let v = c.values();
            fill(py, n, nulls, |i| match i64::try_from(v[i]) {
                Ok(x) => int(x),
                Err(_) => big_int(v[i]),
            })
        }
        (A::U128(c), T::UInt128) => {
            let v = c.values();
            fill(py, n, nulls, |i| match u64::try_from(v[i]) {
                Ok(x) => uint(x),
                Err(_) => big_int(v[i]),
            })
        }
        (A::I256(c), T::Int256) => {
            let v = c.values();
            fill(py, n, nulls, |i| big_int(v[i]))
        }
        (A::U256(c), T::UInt256) => {
            let v = c.values();
            fill(py, n, nulls, |i| big_int(v[i]))
        }
        (A::Bf16(c), T::BFloat16) => {
            let v = c.values();
            fill(py, n, nulls, |i| float(v[i].to_f32().into()))
        }
        (A::I64(c), T::Interval(_)) => {
            let v = c.values();
            fill(py, n, nulls, |i| int(v[i]))
        }
        (A::I32(c), T::Time) => {
            let v = c.values();
            fill(py, n, nulls, |i| timedelta(cx, v[i].into(), 0))
        }
        (A::I64(c), T::Time64(p)) => {
            let v = c.values();
            let per_sec = 10i64.pow((*p).min(9).into());
            fill(py, n, nulls, |i| {
                let (s, frac) = (v[i].div_euclid(per_sec), v[i].rem_euclid(per_sec));
                // Cut to microseconds, as a DateTime64's are.
                let us = i128::from(frac) * 1_000_000 / i128::from(per_sec);
                timedelta(cx, s, us as i64)
            })
        }
        (A::Nothing(_), T::Nothing) => fill(py, n, None, |_| none()),
        (A::Variant(v), T::Variant(members)) => {
            let members = variant_members(members);
            let mut parts = Vec::with_capacity(members.len());
            for (d, t) in members.iter().enumerate() {
                let d = u8::try_from(d).map_err(|_| corrupt(py, name, "Variant members"))?;
                parts.push(column(py, cx, name, v.variant(d), t, None)?);
            }
            let mut out = Objs(Vec::with_capacity(n));
            for i in 0..n {
                let o = match (nulls, v.discriminator(i)) {
                    (Some(b), _) if b[i] != 0 => none(),
                    (_, None) => none(),
                    (_, Some(d)) => {
                        match parts.get(usize::from(d)).and_then(|p| p.0.get(v.offset(i))) {
                            // SAFETY: GIL held; `o` is alive in `parts`.
                            Some(&o) => unsafe {
                                ffi::Py_INCREF(o);
                                o
                            },
                            None => return Err(corrupt(py, name, format!("Variant row {i}"))),
                        }
                    }
                };
                out.0.push(o);
            }
            Ok(out)
        }
        (A::Dynamic(d), T::Dynamic { .. }) => {
            let mut members = Members::default();
            let mut out = Objs(Vec::with_capacity(n));
            for i in 0..n {
                let o = match d.get(i) {
                    _ if nulls.is_some_and(|b| b[i] != 0) => none(),
                    DynValue::Typed { ty, col, row } => members.get(py, cx, name, col, ty, row)?,
                    DynValue::Shared(b) => shared(py, cx, name, b)?,
                    _ => none(),
                };
                out.0.push(o);
            }
            Ok(out)
        }
        (A::Json(j), T::Json(params)) => {
            // Each typed path's column, made whole.
            let mut typed = Vec::with_capacity(params.typed_paths.len());
            if n > 0 {
                for (path, t) in &params.typed_paths {
                    let JsonValue::Typed { col, .. } = j.get(path, 0) else {
                        return Err(corrupt(py, name, format!("typed path {path}")));
                    };
                    typed.push(column(py, cx, name, col, t, None)?);
                }
            }
            let dynamic: Vec<&str> = j.paths().skip(params.typed_paths.len()).collect();
            let mut members = Members::default();
            fill(py, n, nulls, |i| {
                let mut row = || -> PyResult<*mut ffi::PyObject> {
                    let mut root = Paths::default();
                    for ((path, _), objs) in params.typed_paths.iter().zip(&typed) {
                        // SAFETY: GIL held; `objs` owns the reference.
                        root.insert(path, unsafe { Owned::new(objs.0[i]) });
                    }
                    for path in &dynamic {
                        let o = match j.get(path, i) {
                            JsonValue::Typed { ty, col, row } => {
                                members.get(py, cx, name, col, ty, row)?
                            }
                            JsonValue::Shared(b) => shared(py, cx, name, b)?,
                            _ => continue,
                        };
                        root.insert(path, Owned(o));
                    }
                    for (path, b) in j.shared(i) {
                        let o = shared(py, cx, name, b)?;
                        // SAFETY: GIL held; `o` is a new reference.
                        if unsafe { o == ffi::Py_None() } {
                            drop(Owned(o));
                            continue;
                        }
                        root.insert(&String::from_utf8_lossy(path), Owned(o));
                    }
                    dict(py, root.into_obj())
                };
                row().unwrap_or_else(|e| {
                    e.restore(py);
                    ptr::null_mut()
                })
            })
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
            fill(py, n, nulls, |i| tuple(&mut parts, i))
        }
        _ => Err(err(
            py,
            "UnsupportedError",
            format!("column `{name}`: {ty} in rows"),
        )),
    }
}

/// An owned reference, released on drop.
struct Owned(*mut ffi::PyObject);

impl Owned {
    /// A new reference to `o`.
    ///
    /// # Safety
    /// GIL held; `o` is alive.
    unsafe fn new(o: *mut ffi::PyObject) -> Owned {
        unsafe { ffi::Py_INCREF(o) };
        Owned(o)
    }

    /// The reference, which the caller now owns.
    fn take(self) -> *mut ffi::PyObject {
        let o = self.0;
        std::mem::forget(self);
        o
    }
}

impl Drop for Owned {
    fn drop(&mut self) {
        // SAFETY: lives only on the caller's thread, GIL held.
        unsafe { ffi::Py_XDECREF(self.0) }
    }
}

/// The paths of `root` as a new dict of nested dicts.
fn dict(py: Python<'_>, root: Vec<(String, Node<Owned>)>) -> PyResult<*mut ffi::PyObject> {
    let d = pyo3::types::PyDict::new(py);
    for (k, node) in root {
        let v = match node {
            Node::Leaf(o) => o.take(),
            Node::Obj(m) => dict(py, m)?,
        };
        // SAFETY: GIL held; `v` is a new reference, owned by the bound.
        let v = unsafe { Bound::from_owned_ptr(py, v) };
        d.set_item(k, v)?;
    }
    Ok(d.into_ptr())
}

/// The values of the member columns of Dynamic rows, each member made whole
/// the first time one of its rows is asked for.
#[derive(Default)]
struct Members {
    made: HashMap<*const AnyColumn, Objs>,
}

impl Members {
    /// A new reference to row `row` of `col`, a member of type `ty`.
    fn get(
        &mut self,
        py: Python<'_>,
        cx: &Ctx,
        name: &str,
        col: &AnyColumn,
        ty: &ChType,
        row: usize,
    ) -> PyResult<*mut ffi::PyObject> {
        let key: *const AnyColumn = col;
        if let Entry::Vacant(e) = self.made.entry(key) {
            e.insert(column(py, cx, name, col, ty, None)?);
        }
        match self.made[&key].0.get(row) {
            // SAFETY: GIL held; `o` is alive in `made`.
            Some(&o) => Ok(unsafe {
                ffi::Py_INCREF(o);
                o
            }),
            None => Err(corrupt(py, name, format!("Dynamic member row {row}"))),
        }
    }
}

/// A new reference to a value of a Dynamic's shared variant or a JSON's
/// shared data; `None` for NULL.
fn shared(py: Python<'_>, cx: &Ctx, name: &str, b: &[u8]) -> PyResult<*mut ffi::PyObject> {
    let (ty, col) = decode_shared(b).map_err(|e| match e {
        chconn::Error::Unsupported(m) => {
            err(py, "UnsupportedError", format!("column `{name}`: {m}"))
        }
        chconn::Error::Corrupt(m) => corrupt(py, name, m),
        e => crate::errors::to_py(e),
    })?;
    let mut v = column(py, cx, name, &col, &ty, None)?;
    Ok(std::mem::replace(&mut v.0[0], ptr::null_mut()))
}

/// A new `int` of the integer `v`, through its text.
fn big_int(v: impl std::fmt::Display) -> *mut ffi::PyObject {
    let text = CString::new(v.to_string()).expect("digits have no NUL");
    // SAFETY: GIL held by every caller; the text is NUL-terminated.
    unsafe { ffi::PyLong_FromString(text.as_ptr(), ptr::null_mut(), 10) }
}

/// A new `timedelta` of `secs` seconds and `us` microseconds.
fn timedelta(cx: &Ctx, secs: i64, us: i64) -> *mut ffi::PyObject {
    // SAFETY: GIL held by every caller; the tuple steals each argument.
    unsafe {
        let args = ffi::PyTuple_New(3);
        if args.is_null() {
            return args;
        }
        for (k, v) in [0, secs, us].into_iter().enumerate() {
            let o = ffi::PyLong_FromLongLong(v);
            if o.is_null() {
                ffi::Py_DECREF(args);
                return o;
            }
            ffi::PyTuple_SetItem(args, k as ffi::Py_ssize_t, o);
        }
        let o = ffi::PyObject_Call(cx.timedelta.as_ptr(), args, ptr::null_mut());
        ffi::Py_DECREF(args);
        o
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

/// A new `Decimal` for the integer `v` with `scale` digits after the point.
fn decimal(cx: &Ctx, v: impl std::fmt::Display, scale: u8) -> *mut ffi::PyObject {
    let text = scaled(&v.to_string(), scale);
    // SAFETY: GIL held by every caller; `call1` steals the string.
    unsafe {
        let s = ffi::PyUnicode_FromStringAndSize(
            text.as_ptr().cast::<c_char>(),
            text.len() as ffi::Py_ssize_t,
        );
        call1(&cx.decimal, s)
    }
}
