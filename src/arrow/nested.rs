//! Array, Map and Tuple columns. The children are the flattened inner
//! columns converted once, whole, by the same code as top-level columns.

use std::sync::Arc;

use arrow_array::{ArrayRef, LargeListArray, MapArray, StructArray};
use arrow_buffer::OffsetBuffer;
use arrow_schema::{DataType, Fields};
use chconn::Error;
use chconn::codec::column::{AnyColumn, Array, Map};
use chconn::codec::types::ChType;

use super::{array, mismatch};

pub(super) fn list(
    name: &str,
    col: &Array<AnyColumn>,
    inner_ty: &ChType,
    dt: &DataType,
    rows: usize,
) -> Result<ArrayRef, Error> {
    let DataType::LargeList(item) = dt else {
        return Err(mismatch(
            name,
            &ChType::Array(Box::new(inner_ty.clone())),
            dt,
        ));
    };
    let values = array(name, col.inner(), inner_ty, item.data_type(), None)?;
    let mut offsets = Vec::<i64>::with_capacity(rows + 1);
    offsets.push(0);
    offsets.extend((0..rows).map(|i| col.range(i).end as i64));
    let a = LargeListArray::try_new(
        item.clone(),
        OffsetBuffer::new(offsets.into()),
        values,
        None,
    )
    .map_err(|e| corrupt(name, e))?;
    Ok(Arc::new(a))
}

pub(super) fn map(
    name: &str,
    col: &Map<AnyColumn, AnyColumn>,
    key_ty: &ChType,
    value_ty: &ChType,
    dt: &DataType,
    rows: usize,
) -> Result<ArrayRef, Error> {
    let ty = || ChType::Map(Box::new(key_ty.clone()), Box::new(value_ty.clone()));
    let DataType::Map(entries, _) = dt else {
        return Err(mismatch(name, &ty(), dt));
    };
    let DataType::Struct(fields) = entries.data_type() else {
        return Err(mismatch(name, &ty(), dt));
    };
    let keys = array(name, col.keys(), key_ty, fields[0].data_type(), None)?;
    let values = array(name, col.values(), value_ty, fields[1].data_type(), None)?;
    let structs = StructArray::try_new(fields.clone(), vec![keys, values], None)
        .map_err(|e| corrupt(name, e))?;
    let mut offsets = Vec::<i32>::with_capacity(rows + 1);
    offsets.push(0);
    for i in 0..rows {
        let end = col.range(i).end;
        offsets.push(i32::try_from(end).map_err(|_| Error::Limit {
            what: "map entries in a block",
            value: end as u64,
            max: i32::MAX as u64,
        })?);
    }
    let a = MapArray::try_new(
        entries.clone(),
        OffsetBuffer::new(offsets.into()),
        structs,
        None,
        false,
    )
    .map_err(|e| corrupt(name, e))?;
    Ok(Arc::new(a))
}

pub(super) fn tuple(
    name: &str,
    cols: &[AnyColumn],
    elems: &[(Option<String>, ChType)],
    fields: &Fields,
    rows: usize,
) -> Result<ArrayRef, Error> {
    if cols.len() != fields.len() || elems.len() != fields.len() {
        return Err(Error::Corrupt(format!("column `{name}`: tuple arity")));
    }
    let arrays = cols
        .iter()
        .zip(elems)
        .zip(fields.iter())
        .map(|((c, (_, ty)), f)| array(name, c, ty, f.data_type(), None))
        .collect::<Result<Vec<_>, _>>()?;
    let a = if arrays.is_empty() {
        StructArray::new_empty_fields(rows, None)
    } else {
        StructArray::try_new(fields.clone(), arrays, None).map_err(|e| corrupt(name, e))?
    };
    Ok(Arc::new(a))
}

fn corrupt(name: &str, e: impl std::fmt::Display) -> Error {
    Error::Corrupt(format!("column `{name}`: {e}"))
}
