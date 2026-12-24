//! A column given as a buffer of numbers (a NumPy array, an `array.array`):
//! its values are read straight from the buffer, not as Python objects.

use chconn::codec::column::{AnyColumn, Column};
use chconn::codec::types::ChType;
use pyo3::buffer::{ElementType, PyUntypedBuffer};
use pyo3::prelude::*;

use super::from_py::{Bad, Masked, out_of_range};

#[derive(Clone, Copy)]
enum Kind {
    Int,
    UInt,
    Float,
    Bool,
}

/// One value of a buffer.
#[derive(Clone, Copy)]
enum V {
    I(i64),
    U(u64),
    F(f64),
    B(bool),
}

/// A one-dimensional, C-contiguous buffer of integers, floats or bools in
/// native byte order. The buffer is released when this drops.
pub struct Nums {
    buf: PyUntypedBuffer,
    kind: Kind,
    size: usize,
    /// Of a `numpy.ma.MaskedArray`: true where an item is masked.
    mask: Option<Box<Nums>>,
}

impl Nums {
    /// `o`'s buffer, when it is one this path reads; `None` for anything
    /// else (a list, a strided or big-endian array, or one with such a mask, a
    /// NumPy datetime64 or object array).
    pub fn of(o: &Bound<'_, PyAny>) -> Option<Nums> {
        let buf = PyUntypedBuffer::get(o).ok()?;
        if matches!(buf.format().to_bytes().first(), Some(b'<' | b'>' | b'!')) {
            return None;
        }
        let (kind, size) = match ElementType::from_format(buf.format()) {
            ElementType::SignedInteger { bytes } => (Kind::Int, bytes),
            ElementType::UnsignedInteger { bytes } => (Kind::UInt, bytes),
            ElementType::Float { bytes: b @ (4 | 8) } => (Kind::Float, b),
            ElementType::Bool => (Kind::Bool, 1),
            _ => return None,
        };
        if buf.dimensions() != 1
            || !buf.is_c_contiguous()
            || buf.item_size() != size
            || !matches!(size, 1 | 2 | 4 | 8)
        {
            return None;
        }
        let mut n = Nums {
            buf,
            kind,
            size,
            mask: None,
        };
        if Masked::loaded(o.py()).is_some_and(|m| m.is_array(o)) {
            let mask = o.getattr("mask").ok()?;
            // Without a mask it is `nomask`, one false for all.
            if mask.getattr("ndim").ok()?.extract::<usize>().ok()? > 0 {
                let mask = Nums::of(&mask)?;
                if !matches!(mask.kind, Kind::Bool) || mask.len() != n.len() {
                    return None;
                }
                n.mask = Some(Box::new(mask));
            }
        }
        Some(n)
    }

    /// Whether item `i` is masked, which is a NULL and not its value.
    pub fn masked(&self, i: usize) -> bool {
        let mask = self.mask.as_ref();
        mask.is_some_and(|m| matches!(m.get(i), V::B(true)))
    }

    pub fn len(&self) -> usize {
        self.buf.item_count()
    }

    /// Whether this path appends to a column of type `ty`; for other
    /// types the caller reads the values as Python objects.
    pub fn fits(&self, ty: &ChType) -> bool {
        use ChType as T;
        let t = match ty {
            T::Nullable(t) => &**t,
            t => t,
        };
        let int = matches!(
            t,
            T::Int8 | T::Int16 | T::Int32 | T::Int64 | T::UInt8 | T::UInt16 | T::UInt32 | T::UInt64
        );
        match self.kind {
            Kind::Int | Kind::UInt => {
                int || matches!(
                    t,
                    T::Bool | T::Float32 | T::Float64 | T::DateTime(_) | T::DateTime64(..)
                )
            }
            Kind::Bool => int || *t == T::Bool,
            Kind::Float => matches!(t, T::Float32 | T::Float64),
        }
    }

    fn get(&self, i: usize) -> V {
        assert!(i < self.len(), "row {i} of a buffer of {}", self.len());
        // SAFETY: the buffer holds `len` items of `size` bytes, and is held
        // until `self` drops; the reads assume no alignment.
        unsafe {
            let p = self
                .buf
                .buf_ptr()
                .cast::<u8>()
                .cast_const()
                .add(i * self.size);
            match (self.kind, self.size) {
                (Kind::Int, 1) => V::I(p.cast::<i8>().read().into()),
                (Kind::Int, 2) => V::I(p.cast::<i16>().read_unaligned().into()),
                (Kind::Int, 4) => V::I(p.cast::<i32>().read_unaligned().into()),
                (Kind::Int, _) => V::I(p.cast::<i64>().read_unaligned()),
                (Kind::UInt, 1) => V::U(p.read().into()),
                (Kind::UInt, 2) => V::U(p.cast::<u16>().read_unaligned().into()),
                (Kind::UInt, 4) => V::U(p.cast::<u32>().read_unaligned().into()),
                (Kind::UInt, _) => V::U(p.cast::<u64>().read_unaligned()),
                (Kind::Float, 4) => V::F(p.cast::<f32>().read_unaligned().into()),
                (Kind::Float, _) => V::F(p.cast::<f64>().read_unaligned()),
                (Kind::Bool, _) => V::B(p.read() != 0),
            }
        }
    }

    /// Appends item `i` to `col`, a column for `ty`, which [`fits`](Self::fits).
    pub fn push(&self, col: &mut AnyColumn, ty: &ChType, i: usize) -> Result<(), Bad> {
        put(col, ty, self.get(i))
    }
}

/// `v` as an integer of type `T`, range-checked against `ty`.
fn int<T: TryFrom<i64> + TryFrom<u64>>(v: V, ty: &ChType) -> Result<T, Bad> {
    match v {
        V::I(x) => T::try_from(x).map_err(|_| out_of_range(x, ty)),
        V::U(x) => T::try_from(x).map_err(|_| out_of_range(x, ty)),
        V::B(b) => T::try_from(u64::from(b)).map_err(|_| out_of_range(b, ty)),
        V::F(x) => Err(format!("expected int, got float {x}").into()),
    }
}

/// `v` as the float type `ty` holds it, which `round` gives of a double: an
/// integer exactly or not at all.
fn float(v: V, ty: &ChType, round: impl Fn(f64) -> f64) -> Result<f64, Bad> {
    let int = match v {
        V::I(x) => i128::from(x),
        V::U(x) => i128::from(x),
        V::B(b) => i128::from(b),
        V::F(x) => {
            let y = round(x);
            if y.is_infinite() && x.is_finite() {
                return Err(out_of_range(format!("{x:e}"), ty));
            }
            return Ok(y);
        }
    };
    let x = round(int as f64);
    if x as i128 != int {
        return Err(format!("{ty} cannot hold {int} exactly").into());
    }
    Ok(x)
}

fn put(col: &mut AnyColumn, ty: &ChType, v: V) -> Result<(), Bad> {
    use AnyColumn as A;
    use ChType as T;
    match (col, ty) {
        (A::Nullable(n), T::Nullable(t)) => {
            let mut r = Ok(());
            n.push_with(|c| {
                let before = c.len();
                r = put(c, t, v);
                if r.is_err() {
                    c.truncate(before);
                    c.push_default();
                }
            });
            return r;
        }
        (A::I8(c), T::Int8) => c.push(int(v, ty)?),
        (A::I16(c), T::Int16) => c.push(int(v, ty)?),
        (A::I32(c), T::Int32) => c.push(int(v, ty)?),
        (A::I64(c), T::Int64 | T::DateTime64(..)) => c.push(int(v, ty)?),
        (A::U8(c), T::UInt8) => c.push(int(v, ty)?),
        (A::U16(c), T::UInt16) => c.push(int(v, ty)?),
        (A::U32(c), T::UInt32 | T::DateTime(_)) => c.push(int(v, ty)?),
        (A::U64(c), T::UInt64) => c.push(int(v, ty)?),
        (A::Bool(c), T::Bool) => {
            let x: u8 = int(v, ty)?;
            if x > 1 {
                return Err(out_of_range(x, ty));
            }
            c.push(x)
        }
        (A::F64(c), T::Float64) => c.push(float(v, ty, |x| x)?),
        (A::F32(c), T::Float32) => c.push(float(v, ty, |x| f64::from(x as f32))? as f32),
        (_, ty) => return Err(format!("{ty} is not supported for inserts").into()),
    }
    Ok(())
}
