//! A result as NumPy arrays: a fixed-width column is one buffer that NumPy
//! takes over, any other an object array of its row values.

use std::collections::HashSet;

use arrow_buffer::ToByteSlice;
use arrow_schema::TimeUnit;
use chconn::codec::column::{AnyColumn, Column};
use chconn::codec::types::ChType;
use chconn::{ColumnHeader, Error};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use super::RowStream;
use super::to_py::column;
use crate::errors::{to_py, usage};
use crate::schema::{resolved, unit};

/// NumPy's NaT.
const NAT: i64 = i64::MIN;

/// Memory for one array, read through `__array_interface__`: the array keeps
/// this object, and so the memory, alive.
#[pyclass(module = "chconn", frozen)]
struct Memory {
    /// Owns what `ptr` points to; not touched again, as arrays write there.
    _bytes: Vec<u8>,
    ptr: usize,
    len: usize,
    dtype: String,
}

impl Memory {
    fn new(mut bytes: Vec<u8>, len: usize, dtype: String) -> Memory {
        let ptr = bytes.as_mut_ptr() as usize;
        Memory {
            _bytes: bytes,
            ptr,
            len,
            dtype,
        }
    }
}

#[pymethods]
impl Memory {
    #[getter]
    fn __array_interface__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("version", 3)?;
        d.set_item("shape", (self.len,))?;
        d.set_item("typestr", &self.dtype)?;
        d.set_item("data", (self.ptr, false))?;
        Ok(d)
    }
}

/// A fixed-width column, as its values' bytes.
struct Fixed {
    dtype: String,
    bytes: Vec<u8>,
    rows: usize,
    /// For a Nullable number, 1 where it is NULL. A date or time has no mask:
    /// its NULL is NaT.
    mask: Option<Vec<u8>>,
}

enum Out {
    Fixed(Fixed),
    Objects(Py<PyList>),
}

/// The NumPy dtype of a type that is not Nullable, and whether it has a NaT;
/// `None` for a type that goes as objects.
fn dtype(t: &ChType) -> Option<(String, bool)> {
    use ChType as T;
    let ticks = |kind: &str, p: u8| {
        let u = match unit(p)?.0 {
            TimeUnit::Second => "s",
            TimeUnit::Millisecond => "ms",
            TimeUnit::Microsecond => "us",
            TimeUnit::Nanosecond => "ns",
        };
        Some((format!("<{kind}8[{u}]"), true))
    };
    let number = |s: &str| Some((s.to_string(), false));
    match t {
        T::Int8 => number("|i1"),
        T::Int16 => number("<i2"),
        T::Int32 => number("<i4"),
        T::Int64 | T::Interval(_) => number("<i8"),
        T::UInt8 => number("|u1"),
        T::UInt16 => number("<u2"),
        T::UInt32 => number("<u4"),
        T::UInt64 => number("<u8"),
        T::Float32 | T::BFloat16 => number("<f4"),
        T::Float64 => number("<f8"),
        T::Bool => number("|b1"),
        T::Date | T::Date32 => Some(("<M8[D]".into(), true)),
        T::DateTime(_) => ticks("M", 0),
        T::DateTime64(p, _) => ticks("M", *p),
        T::Time => ticks("m", 0),
        T::Time64(p) => ticks("m", *p),
        _ => None,
    }
}

impl Out {
    fn new(py: Python<'_>, ty: &ChType) -> Out {
        let ty = resolved(ty);
        let ty = match &*ty {
            ChType::LowCardinality(t) => t,
            t => t,
        };
        let (t, nullable) = match ty {
            ChType::Nullable(t) => (resolved(t), true),
            t => (std::borrow::Cow::Borrowed(t), false),
        };
        match dtype(&t) {
            Some((dtype, nat)) => Out::Fixed(Fixed {
                dtype,
                bytes: Vec::new(),
                rows: 0,
                mask: (nullable && !nat).then(Vec::new),
            }),
            None => Out::Objects(PyList::empty(py).unbind()),
        }
    }
}

impl Fixed {
    /// Appends one block's column.
    fn append(
        &mut self,
        name: &str,
        col: &AnyColumn,
        ty: &ChType,
        nulls: Option<&[u8]>,
    ) -> Result<(), Error> {
        use AnyColumn as A;
        use ChType as T;
        let ty = &*resolved(ty);
        let out = &mut self.bytes;
        let mut raw = |b: &[u8]| out.extend_from_slice(b);
        match (col, ty) {
            (A::Nullable(n), T::Nullable(t)) => {
                if let Some(m) = &mut self.mask {
                    m.extend(n.nulls().iter().map(|&b| u8::from(b != 0)));
                }
                return self.append(name, n.inner(), t, Some(n.nulls()));
            }
            (A::LowCardinality(lc), T::LowCardinality(t)) => {
                return self.append_dict(name, lc.dict(), lc.keys(), t);
            }
            (A::I8(c), T::Int8) => raw(c.values().to_byte_slice()),
            (A::I16(c), T::Int16) => raw(c.values().to_byte_slice()),
            (A::I32(c), T::Int32) => raw(c.values().to_byte_slice()),
            (A::I64(c), T::Int64 | T::Interval(_)) => raw(c.values().to_byte_slice()),
            (A::U8(c), T::UInt8) => raw(c.values()),
            (A::U16(c), T::UInt16) => raw(c.values().to_byte_slice()),
            (A::U32(c), T::UInt32) => raw(c.values().to_byte_slice()),
            (A::U64(c), T::UInt64) => raw(c.values().to_byte_slice()),
            (A::F32(c), T::Float32) => raw(c.values().to_byte_slice()),
            (A::F64(c), T::Float64) => raw(c.values().to_byte_slice()),
            (A::Bool(c), T::Bool) => out.extend(c.values().iter().map(|&b| u8::from(b != 0))),
            (A::Bf16(c), T::BFloat16) => {
                let v: Vec<f32> = c.values().iter().map(|x| x.to_f32()).collect();
                raw(v.to_byte_slice());
            }
            (A::U16(c), T::Date) => {
                let v = c.values().iter().map(|&x| i64::from(x));
                ticks(out, name, ty, v, 1, nulls)?;
            }
            (A::U32(c), T::DateTime(_)) => {
                let v = c.values().iter().map(|&x| i64::from(x));
                ticks(out, name, ty, v, 1, nulls)?;
            }
            (A::I32(c), T::Date32 | T::Time) => {
                let v = c.values().iter().map(|&x| i64::from(x));
                ticks(out, name, ty, v, 1, nulls)?;
            }
            (A::I64(c), T::DateTime64(p, _) | T::Time64(p)) => {
                let factor = unit(*p).map_or(1, |u| u.1);
                ticks(out, name, ty, c.values().iter().copied(), factor, nulls)?;
            }
            _ => {
                return Err(Error::Unsupported(format!(
                    "column `{name}`: {ty} in NumPy"
                )));
            }
        }
        Ok(())
    }

    /// Appends the values of `dict` that `keys` name.
    fn append_dict(
        &mut self,
        name: &str,
        dict: &AnyColumn,
        keys: &[u32],
        ty: &ChType,
    ) -> Result<(), Error> {
        let mut values = Fixed {
            dtype: String::new(),
            bytes: Vec::new(),
            rows: dict.len(),
            mask: None,
        };
        match (dict, ty) {
            (AnyColumn::Nullable(d), ChType::Nullable(t)) => {
                // Key 0 of a Nullable dictionary is NULL.
                let nulls: Vec<u8> = (0..d.len()).map(|i| u8::from(i == 0)).collect();
                values.append(name, d.inner(), t, Some(&nulls))?;
                if let Some(m) = &mut self.mask {
                    m.extend(keys.iter().map(|&k| u8::from(k == 0)));
                }
            }
            (d, t) => values.append(name, d, t, None)?,
        }
        let width = values.bytes.len() / values.rows.max(1);
        self.bytes.reserve(keys.len() * width);
        for &k in keys {
            let at = k as usize * width;
            let v = values.bytes.get(at..at + width).filter(|v| !v.is_empty());
            self.bytes.extend_from_slice(v.ok_or_else(|| {
                Error::Corrupt(format!("column `{name}`: dictionary key {k} out of range"))
            })?);
        }
        Ok(())
    }
}

/// Appends each of `v` times `factor`, and NaT where `nulls` is set.
fn ticks(
    out: &mut Vec<u8>,
    name: &str,
    ty: &ChType,
    v: impl ExactSizeIterator<Item = i64>,
    factor: i64,
    nulls: Option<&[u8]>,
) -> Result<(), Error> {
    out.reserve(v.len() * 8);
    for (i, x) in v.enumerate() {
        let x = if nulls.is_some_and(|n| n[i] != 0) {
            NAT
        } else {
            // DateTime64(7) and (8) reach past what nanoseconds hold.
            x.checked_mul(factor).filter(|&x| x != NAT).ok_or_else(|| {
                Error::Unsupported(format!(
                    "column `{name}` has a {ty} outside the years 1677 to 2262, which does not \
                     fit a NumPy datetime64[ns]; cast it to DateTime64(6) or select it as rows"
                ))
            })?
        };
        out.extend_from_slice(&x.to_le_bytes());
    }
    Ok(())
}

/// The columns of a result, as they are read.
#[pyclass(module = "chconn")]
pub struct Arrays {
    headers: Vec<ColumnHeader>,
    outs: Vec<Out>,
}

impl Arrays {
    pub fn new(py: Python<'_>, s: &RowStream) -> PyResult<Arrays> {
        let mut names = HashSet::new();
        if let Some(h) = s.headers.iter().find(|h| !names.insert(&h.name)) {
            return Err(usage(format!(
                "the result has two columns named `{}`; give one of them another name with AS",
                h.name
            )));
        }
        Ok(Arrays {
            headers: s.headers.clone(),
            outs: s.headers.iter().map(|h| Out::new(py, &h.ty)).collect(),
        })
    }

    /// Appends a block of `s`.
    pub fn append(&mut self, py: Python<'_>, s: &RowStream, cols: &[AnyColumn]) -> PyResult<()> {
        for ((out, col), h) in self.outs.iter_mut().zip(cols).zip(&self.headers) {
            match out {
                Out::Fixed(f) => py
                    .detach(|| {
                        f.rows += col.len();
                        f.append(&h.name, col, &h.ty, None)
                    })
                    .map_err(to_py)?,
                Out::Objects(list) => {
                    for o in &column(py, &s.cx, &h.name, col, &h.ty, None)?.0 {
                        // SAFETY: GIL held; the list takes its own reference
                        // to `o`, which is alive.
                        if unsafe { ffi::PyList_Append(list.as_ptr(), *o) } != 0 {
                            return Err(PyErr::fetch(py));
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

#[pymethods]
impl Arrays {
    /// A dict of column name to array, of what was appended.
    pub fn finish<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let module = py.import("chconn._numpy")?;
        let dict = PyDict::new(py);
        for (out, h) in self.outs.drain(..).zip(&self.headers) {
            let a = match out {
                Out::Fixed(f) => {
                    let mask = f.mask.map(|m| Memory::new(m, f.rows, "|b1".into()));
                    module.call_method1("fixed", (Memory::new(f.bytes, f.rows, f.dtype), mask))?
                }
                Out::Objects(list) => module.call_method1("objects", (list,))?,
            };
            dict.set_item(&h.name, a)?;
        }
        Ok(dict)
    }
}

impl RowStream {
    /// Reads the whole result as a dict of column name to NumPy array.
    pub fn numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let mut arrays = Arrays::new(py, self)?;
        while let Some(cols) = self.next_columns(py)? {
            arrays.append(py, self, &cols)?;
        }
        arrays.finish(py)
    }
}
