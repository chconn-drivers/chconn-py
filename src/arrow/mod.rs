//! ClickHouse columns to Arrow arrays. With few workers the buffers of a
//! top-level column move when Arrow lays them out the same way; others are
//! copied.

mod json;
mod nested;
mod scalar;

use std::sync::Arc;

use arrow_array::types::Int32Type;
use arrow_array::{ArrayRef, DictionaryArray, Int32Array};
use arrow_buffer::{BooleanBuffer, NullBuffer};
use arrow_schema::{DataType, Field};
use arrow_select::take::take;
use chconn::Error;
use chconn::codec::column::{AnyColumn, Column};
use chconn::codec::types::{ChType, parse};

use crate::schema::{CH_TYPE, resolved};

/// Converts one block's column to an array of `field`'s type, as
/// [`arrow_field`](crate::schema::arrow_field) chose it.
pub fn convert(col: AnyColumn, field: &Field) -> Result<ArrayRef, Error> {
    let name = field.name();
    let ty = field
        .metadata()
        .get(CH_TYPE)
        .ok_or_else(|| Error::Usage(format!("column `{name}` has no {CH_TYPE} metadata")))
        .and_then(|t| parse(t))?;
    if moves() {
        owned(name, col, &ty, field.data_type(), None)
    } else {
        array(name, &col, &ty, field.data_type(), None)
    }
}

/// Whether buffers move into Arrow. That takes the least CPU, but every block
/// is then read into new memory, on the one task that reads the connection.
/// With more than two workers, copying on the others is faster overall: the
/// memory a block was read into is used again for a later one.
fn moves() -> bool {
    crate::runtime::rt().metrics().num_workers() <= 2
}

/// As [`array`], moving the buffers Arrow lays out the same way.
fn owned(
    name: &str,
    col: AnyColumn,
    ty: &ChType,
    dt: &DataType,
    nulls: Option<NullBuffer>,
) -> Result<ArrayRef, Error> {
    let ty = &*resolved(ty);
    match (col, ty) {
        (AnyColumn::Nullable(n), ChType::Nullable(inner)) => {
            let (bytes, values) = n.into_parts();
            let valid = BooleanBuffer::collect_bool(bytes.len(), |i| bytes[i] == 0);
            owned(name, values, inner, dt, Some(NullBuffer::new(valid)))
        }
        (col, _) => match scalar::moved(name, col, ty, dt, nulls)? {
            Ok(a) => Ok(a),
            Err((col, nulls)) => array(name, &col, ty, dt, nulls),
        },
    }
}

/// Column `name` of type `ty` as an array of `dt`, with `nulls` as its
/// validity.
fn array(
    name: &str,
    col: &AnyColumn,
    ty: &ChType,
    dt: &DataType,
    nulls: Option<NullBuffer>,
) -> Result<ArrayRef, Error> {
    let ty = &*resolved(ty);
    match (col, ty) {
        (AnyColumn::Nullable(n), ChType::Nullable(inner)) => {
            let bytes = n.nulls();
            let valid = BooleanBuffer::collect_bool(bytes.len(), |i| bytes[i] == 0);
            array(name, n.inner(), inner, dt, Some(NullBuffer::new(valid)))
        }
        (AnyColumn::LowCardinality(lc), ChType::LowCardinality(inner)) => {
            let (vt, plain) = match dt {
                DataType::Dictionary(_, vt) => (&**vt, false),
                _ => (dt, true),
            };
            let keys = lc.keys();
            // A Nullable dictionary's key 0 is NULL: it becomes a null key, and
            // the dictionary starts after the placeholder there, which would
            // be a second one of the type's default value.
            let (values, vty, key_nulls) = match (lc.dict(), &**inner) {
                (AnyColumn::Nullable(d), ChType::Nullable(vty)) => {
                    let valid = BooleanBuffer::collect_bool(keys.len(), |i| keys[i] != 0);
                    (d.inner(), &**vty, Some(NullBuffer::new(valid)))
                }
                (d, vty) => (d, vty, None),
            };
            let mut values = array(name, values, vty, vt, None)?;
            let first = u32::from(key_nulls.is_some());
            if first == 1 {
                values = values.slice(1.min(values.len()), values.len().saturating_sub(1));
            }
            // Keys index a dictionary of at most 2^32 values, as an Int32.
            let keys: Vec<i32> = keys
                .iter()
                .map(|&k| k.saturating_sub(first) as i32)
                .collect();
            let keys = Int32Array::new(keys.into(), key_nulls);
            let dict = DictionaryArray::<Int32Type>::try_new(keys, values)
                .map_err(|e| Error::Corrupt(format!("column `{name}`: {e}")))?;
            if plain {
                return take(dict.values(), dict.keys(), None)
                    .map_err(|e| Error::Corrupt(format!("column `{name}`: {e}")));
            }
            Ok(Arc::new(dict))
        }
        (AnyColumn::Array(a), ChType::Array(inner)) => nested::list(name, a, inner, dt, col.len()),
        (AnyColumn::Map(m), ChType::Map(k, v)) => nested::map(name, m, k, v, dt, col.len()),
        (AnyColumn::Tuple(t), ChType::Tuple(elems)) => {
            let DataType::Struct(fields) = dt else {
                return Err(mismatch(name, ty, dt));
            };
            nested::tuple(name, t.columns(), elems, fields, col.len())
        }
        _ => scalar::array(name, col, ty, dt, nulls),
    }
}

fn mismatch(name: &str, ty: &ChType, dt: &DataType) -> Error {
    Error::Unsupported(format!("column `{name}`: {ty} as {dt}"))
}
