//! Copies of values that an iterator gave, for the time after it goes on: it
//! may change them then, and give the same objects again.

use pyo3::PyTypeInfo;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{
    PyByteArray, PyBytes, PyDict, PyFloat, PyInt, PyList, PySet, PyString, PyTuple, PyType,
};

/// Values nested deeper are [`Kept::Unknown`]: one may hold itself.
const DEPTH: usize = 32;

pub enum Kept<'py> {
    /// The value cannot change.
    Same,
    Copy(Bound<'py, PyAny>),
    /// Not known to be constant, nor how to copy it.
    Unknown,
}

pub struct Keeper<'py> {
    py: Python<'py>,
    /// Classes met whose values cannot change.
    constant: Vec<Bound<'py, PyType>>,
}

impl<'py> Keeper<'py> {
    pub fn new(py: Python<'py>) -> Keeper<'py> {
        Keeper {
            py,
            constant: Vec::new(),
        }
    }

    pub fn keep(&mut self, v: &Bound<'py, PyAny>) -> PyResult<Kept<'py>> {
        self.at(v, 0)
    }

    /// `v` or a copy, made by Python's `copy.deepcopy` when it is `Unknown`;
    /// `None` when that refuses it.
    pub fn deep(&mut self, v: Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
        match self.keep(&v)? {
            Kept::Same => Ok(Some(v)),
            Kept::Copy(c) => Ok(Some(c)),
            Kept::Unknown => {
                let copy = self.py.import("copy")?;
                match copy.call_method1("deepcopy", (v,)) {
                    Err(e) if e.is_instance_of::<PyTypeError>(self.py) => Ok(None),
                    r => r.map(Some),
                }
            }
        }
    }

    fn at(&mut self, v: &Bound<'py, PyAny>, depth: usize) -> PyResult<Kept<'py>> {
        if v.is_instance_of::<PyString>()
            || v.is_instance_of::<PyInt>()
            || v.is_instance_of::<PyFloat>()
            || v.is_none()
            || v.is_instance_of::<PyBytes>()
        {
            return Ok(Kept::Same);
        }
        if depth > DEPTH {
            return Ok(Kept::Unknown);
        }
        if let Ok(t) = v.cast::<PyTuple>() {
            return self.tuple(t, depth);
        }
        if let Ok(l) = v.cast_exact::<PyList>() {
            let new = PyList::empty(self.py);
            for x in l.iter() {
                match self.at(&x, depth + 1)? {
                    Kept::Same => new.append(x)?,
                    Kept::Copy(c) => new.append(c)?,
                    Kept::Unknown => return Ok(Kept::Unknown),
                }
            }
            return Ok(Kept::Copy(new.into_any()));
        }
        if let Ok(d) = v.cast_exact::<PyDict>() {
            return Ok(match self.dict(d, depth)? {
                Some(d) => Kept::Copy(d.into_any()),
                None => Kept::Unknown,
            });
        }
        if let Ok(b) = v.cast_exact::<PyByteArray>() {
            return Ok(Kept::Copy(PyByteArray::type_object(self.py).call1((b,))?));
        }
        // Its items are hashable. It is refused later, by its row.
        if let Ok(s) = v.cast_exact::<PySet>() {
            return Ok(Kept::Copy(s.call_method0("copy")?));
        }
        self.other(v, depth)
    }

    fn tuple(&mut self, t: &Bound<'py, PyTuple>, depth: usize) -> PyResult<Kept<'py>> {
        for (i, x) in t.iter().enumerate() {
            match self.at(&x, depth + 1)? {
                Kept::Same => {}
                Kept::Copy(c) if t.is_exact_instance_of::<PyTuple>() => {
                    let mut items: Vec<_> = t.iter().collect();
                    items[i] = c;
                    for x in &mut items[i + 1..] {
                        match self.at(x, depth + 1)? {
                            Kept::Same => {}
                            Kept::Copy(c) => *x = c,
                            Kept::Unknown => return Ok(Kept::Unknown),
                        }
                    }
                    return Ok(Kept::Copy(PyTuple::new(self.py, items)?.into_any()));
                }
                _ => return Ok(Kept::Unknown),
            }
        }
        Ok(Kept::Same)
    }

    /// A copy of `d`; `None` when it has something unknown.
    fn dict(
        &mut self,
        d: &Bound<'py, PyDict>,
        depth: usize,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let new = d.copy()?;
        for (k, x) in d.iter() {
            if !matches!(self.at(&k, depth + 1)?, Kept::Same) {
                return Ok(None);
            }
            match self.at(&x, depth + 1)? {
                Kept::Same => {}
                Kept::Copy(c) => new.set_item(k, c)?,
                Kept::Unknown => return Ok(None),
            }
        }
        Ok(Some(new))
    }

    /// A value of no builtin type.
    fn other(&mut self, v: &Bound<'py, PyAny>, depth: usize) -> PyResult<Kept<'py>> {
        let ty = v.get_type();
        if self.constant.iter().any(|t| t.is(&ty)) {
            return Ok(Kept::Same);
        }
        let is = |module: &str, class: &str| -> PyResult<bool> {
            v.is_instance(&self.py.import(module)?.getattr(class)?)
        };
        let mut constant = is("datetime", "date")?
            || is("datetime", "time")?
            || is("datetime", "timedelta")?
            || is("decimal", "Decimal")?
            || is("uuid", "UUID")?
            || is("ipaddress", "IPv4Address")?
            || is("ipaddress", "IPv6Address")?;
        let modules = self.py.import("sys")?.getattr("modules")?;
        // Not loaded, `v` is none of its classes.
        if !constant && modules.contains("numpy")? {
            if ty.is(&self.py.import("numpy")?.getattr("ndarray")?) {
                if !v.getattr("dtype")?.getattr("hasobject")?.is_truthy()? {
                    return v.call_method0("__copy__").map(Kept::Copy);
                }
                for x in v.getattr("flat")?.try_iter()? {
                    if matches!(self.at(&x?, depth + 1)?, Kept::Unknown) {
                        return Ok(Kept::Unknown);
                    }
                }
                let copy = self.py.import("copy")?;
                return copy.call_method1("deepcopy", (v,)).map(Kept::Copy);
            }
            // A `void` is a view of a row of its array.
            constant = is("numpy", "generic")? && !is("numpy", "void")?
                || modules.contains("numpy.ma")?
                    && v.is(&self.py.import("numpy.ma")?.getattr("masked")?);
        }
        if constant {
            self.constant.push(ty);
            return Ok(Kept::Same);
        }
        if ty.is(&self.py.import("array")?.getattr("array")?) {
            return v.call_method0("__copy__").map(Kept::Copy);
        }
        Ok(Kept::Unknown)
    }
}
