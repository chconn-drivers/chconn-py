//! Columns of a type that is neither Nullable nor LowCardinality.

use std::sync::Arc;

use arrow_array::builder::make_view;
use arrow_array::types::{
    Decimal256Type, Float32Type, Float64Type, Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type,
    UInt16Type, UInt32Type, UInt64Type,
};
use arrow_array::{
    ArrayRef, ArrowPrimitiveType, BooleanArray, DictionaryArray, FixedSizeBinaryArray,
    LargeBinaryArray, LargeStringArray, NullArray, PrimitiveArray, StringArray, StringViewArray,
    make_array,
};
use arrow_buffer::{BooleanBuffer, Buffer, NullBuffer, OffsetBuffer, ScalarBuffer, i256};
use arrow_schema::DataType;
use chconn::Error;
use chconn::codec::column::{AnyColumn, Column, Str};
use chconn::codec::types::ChType;

use super::json::Writer;
use super::mismatch;
use crate::schema::unit;

pub(super) fn array(
    name: &str,
    col: &AnyColumn,
    ty: &ChType,
    dt: &DataType,
    nulls: Option<NullBuffer>,
) -> Result<ArrayRef, Error> {
    use AnyColumn as A;
    use ChType as T;
    Ok(match (col, ty) {
        (A::I8(c), T::Int8) => prim::<Int8Type>(c.values(), nulls),
        (A::I16(c), T::Int16) => prim::<Int16Type>(c.values(), nulls),
        (A::I32(c), T::Int32) => prim::<Int32Type>(c.values(), nulls),
        (A::I64(c), T::Int64) => prim::<Int64Type>(c.values(), nulls),
        (A::U8(c), T::UInt8) => prim::<UInt8Type>(c.values(), nulls),
        (A::U16(c), T::UInt16) => prim::<UInt16Type>(c.values(), nulls),
        (A::U32(c), T::UInt32 | T::Ipv4) => prim::<UInt32Type>(c.values(), nulls),
        (A::U64(c), T::UInt64) => prim::<UInt64Type>(c.values(), nulls),
        (A::F32(c), T::Float32) => prim::<Float32Type>(c.values(), nulls),
        (A::F64(c), T::Float64) => prim::<Float64Type>(c.values(), nulls),
        (A::Bool(c), T::Bool) => {
            let v = c.values();
            let bits = BooleanBuffer::collect_bool(v.len(), |i| v[i] != 0);
            Arc::new(BooleanArray::new(bits, nulls))
        }
        (A::U16(c), T::Date) => {
            let v: Vec<i32> = c.values().iter().map(|&d| i32::from(d)).collect();
            retype(name, v, dt, nulls)?
        }
        (A::I32(c), T::Date32) => retype(name, c.values().to_vec(), dt, nulls)?,
        (A::U32(c), T::DateTime(_)) => {
            let v: Vec<i64> = c.values().iter().map(|&s| i64::from(s)).collect();
            retype(name, v, dt, nulls)?
        }
        (A::I64(c), T::DateTime64(p, _)) => {
            let (_, factor) = unit(*p).ok_or_else(|| mismatch(name, ty, dt))?;
            let v = if factor == 1 {
                c.values().to_vec()
            } else {
                // DateTime64(7) and (8) reach past what nanoseconds hold,
                // the years 1677 to 2262. (`i` may be an item's of a list or
                // a dictionary, so the error does not name it as a row.)
                let mut out = Vec::with_capacity(c.len());
                for (i, &x) in c.values().iter().enumerate() {
                    let null = nulls.as_ref().is_some_and(|n| n.is_null(i));
                    out.push(match x.checked_mul(factor) {
                        Some(ns) => ns,
                        None if null => 0,
                        None => {
                            return Err(Error::Unsupported(format!(
                                "column `{name}` has a {ty} outside the years 1677 to 2262, which \
                                 does not fit an Arrow timestamp[ns]; cast it to DateTime64(6) \
                                 or select it as rows"
                            )));
                        }
                    });
                }
                out
            };
            retype(name, v, dt, nulls)?
        }
        (A::I32(c), T::Decimal(..)) => {
            let v: Vec<i128> = c.values().iter().map(|&x| i128::from(x)).collect();
            retype(name, v, dt, nulls)?
        }
        (A::I64(c), T::Decimal(..)) => {
            let v: Vec<i128> = c.values().iter().map(|&x| i128::from(x)).collect();
            retype(name, v, dt, nulls)?
        }
        (A::I128(c), T::Decimal(..)) => retype(name, c.values().to_vec(), dt, nulls)?,
        (A::I256(c), T::Decimal(..)) => {
            let v: Vec<i256> = c
                .values()
                .iter()
                .map(|x| i256::from_le_bytes(x.0))
                .collect();
            let a = PrimitiveArray::<Decimal256Type>::new(v.into(), nulls);
            Arc::new(a.with_data_type(dt.clone()))
        }
        (A::I128(c), T::Int128) => decimal_texts(c.values(), dt, nulls),
        (A::U128(c), T::UInt128) => decimal_texts(c.values(), dt, nulls),
        (A::I256(c), T::Int256) => decimal_texts(c.values(), dt, nulls),
        (A::U256(c), T::UInt256) => decimal_texts(c.values(), dt, nulls),
        (A::Bf16(c), T::BFloat16) => {
            let v: Vec<f32> = c.values().iter().map(|x| x.to_f32()).collect();
            own::<Float32Type>(v, nulls)
        }
        (A::I32(c), T::Time) => {
            let v: Vec<i64> = c.values().iter().map(|&s| i64::from(s)).collect();
            retype(name, v, dt, nulls)?
        }
        (A::I64(c), T::Time64(p)) => {
            let (_, factor) = unit(*p).ok_or_else(|| mismatch(name, ty, dt))?;
            // A Time64 is below 1000 hours: scaled to nanoseconds it fits.
            let v = c
                .values()
                .iter()
                .map(|&x| x.saturating_mul(factor))
                .collect();
            retype(name, v, dt, nulls)?
        }
        (A::I64(c), T::Interval(_)) => prim::<Int64Type>(c.values(), nulls),
        (A::Nothing(c), T::Nothing) => Arc::new(NullArray::new(c.len())),
        (A::Variant(_), T::Variant(_))
        | (A::Dynamic(_), T::Dynamic { .. })
        | (A::Json(_), T::Json(_)) => json_texts(name, col, ty, dt, nulls)?,
        (A::Str(s), T::String) => match dt {
            DataType::Utf8View => view(name, s, nulls)?,
            DataType::LargeBinary => large_binary(s, nulls),
            _ => large_utf8(name, s, nulls)?,
        },
        (A::FixedStr(f), T::FixedString(_) | T::Ipv6) => {
            let mut bytes = Vec::new();
            for i in 0..f.len() {
                bytes.extend_from_slice(f.get(i));
            }
            fixed(name, bytes, dt, nulls)?
        }
        (A::Uuid(u), T::Uuid) => {
            let mut bytes = Vec::with_capacity(u.len() * 16);
            for i in 0..u.len() {
                bytes.extend_from_slice(&u.get(i));
            }
            fixed(name, bytes, dt, nulls)?
        }
        (A::I8(c), T::Enum8(names)) => {
            let keys = enum_keys(name, c.values(), names, nulls.as_ref(), |k| {
                i16::try_from(k).ok()
            })?;
            let keys = PrimitiveArray::<Int16Type>::new(keys.into(), nulls);
            enum_dict(name, keys, names)?
        }
        (A::I16(c), T::Enum16(names)) => {
            let keys = enum_keys(name, c.values(), names, nulls.as_ref(), |k| {
                i32::try_from(k).ok()
            })?;
            let keys = PrimitiveArray::<Int32Type>::new(keys.into(), nulls);
            enum_dict(name, keys, names)?
        }
        _ => return Err(mismatch(name, ty, dt)),
    })
}

/// An array made by [`moved`], or what it was given.
type Moved = Result<ArrayRef, (AnyColumn, Option<NullBuffer>)>;

/// The array of a column whose buffers Arrow lays out the same way, made
/// without copying them; the column back for any other.
pub(super) fn moved(
    name: &str,
    col: AnyColumn,
    ty: &ChType,
    dt: &DataType,
    nulls: Option<NullBuffer>,
) -> Result<Moved, Error> {
    use AnyColumn as A;
    use ChType as T;
    Ok(Ok(match (col, ty) {
        (A::I8(c), T::Int8) => own::<Int8Type>(c.into_values(), nulls),
        (A::I16(c), T::Int16) => own::<Int16Type>(c.into_values(), nulls),
        (A::I32(c), T::Int32) => own::<Int32Type>(c.into_values(), nulls),
        (A::I64(c), T::Int64) => own::<Int64Type>(c.into_values(), nulls),
        (A::U8(c), T::UInt8) => own::<UInt8Type>(c.into_values(), nulls),
        (A::U16(c), T::UInt16) => own::<UInt16Type>(c.into_values(), nulls),
        (A::U32(c), T::UInt32 | T::Ipv4) => own::<UInt32Type>(c.into_values(), nulls),
        (A::U64(c), T::UInt64) => own::<UInt64Type>(c.into_values(), nulls),
        (A::F32(c), T::Float32) => own::<Float32Type>(c.into_values(), nulls),
        (A::F64(c), T::Float64) => own::<Float64Type>(c.into_values(), nulls),
        (A::I32(c), T::Date32) => retype(name, c.into_values(), dt, nulls)?,
        (A::I128(c), T::Decimal(..)) => retype(name, c.into_values(), dt, nulls)?,
        // Laid out as Arrow does by ClickHouse 26.8 and later.
        (A::Str(mut s), T::String) => {
            // Laid out as Arrow does by ClickHouse 26.8 and later.
            let binary = *dt == DataType::LargeBinary;
            let same = (binary || *dt == DataType::LargeUtf8 && s.is_utf8())
                && s.offsets_and_bytes().is_some();
            let Some((offsets, bytes)) = same.then(|| s.take_offsets_and_bytes()).flatten() else {
                return Ok(Err((A::Str(s), nulls)));
            };
            // At most 4 GiB of bytes, so the offsets fit an i64.
            let offsets: Vec<i64> = offsets.into_iter().map(|o| o as i64).collect();
            if binary {
                return Ok(Ok(binaries(offsets, bytes, nulls)));
            }
            // SAFETY: the offsets start at 0, do not decrease and end at the
            // bytes' length; every row was checked as UTF-8.
            Arc::new(unsafe {
                LargeStringArray::new_unchecked(
                    OffsetBuffer::new_unchecked(offsets.into()),
                    bytes.into(),
                    nulls,
                )
            })
        }
        (col, _) => return Ok(Err((col, nulls))),
    }))
}

fn own<T: ArrowPrimitiveType>(v: Vec<T::Native>, nulls: Option<NullBuffer>) -> ArrayRef {
    Arc::new(PrimitiveArray::<T>::new(v.into(), nulls))
}

fn prim<T: ArrowPrimitiveType>(v: &[T::Native], nulls: Option<NullBuffer>) -> ArrayRef {
    Arc::new(PrimitiveArray::<T>::new(
        ScalarBuffer::from(Buffer::from_slice_ref(v)),
        nulls,
    ))
}

/// Values of the native width of `dt` (Date32, Timestamp, Decimal128) as an
/// array of `dt`.
fn retype<N: arrow_buffer::ArrowNativeType>(
    name: &str,
    v: Vec<N>,
    dt: &DataType,
    nulls: Option<NullBuffer>,
) -> Result<ArrayRef, Error> {
    let len = v.len();
    let data = arrow_data::ArrayData::builder(dt.clone())
        .len(len)
        .add_buffer(Buffer::from_vec(v))
        .nulls(nulls)
        .build()
        .map_err(|e| Error::Corrupt(format!("column `{name}`: {e}")))?;
    Ok(make_array(data))
}

fn fixed(
    name: &str,
    bytes: Vec<u8>,
    dt: &DataType,
    nulls: Option<NullBuffer>,
) -> Result<ArrayRef, Error> {
    let DataType::FixedSizeBinary(n) = dt else {
        return Err(Error::Corrupt(format!("column `{name}`: not {dt}")));
    };
    let a = FixedSizeBinaryArray::try_new(*n, bytes.into(), nulls)
        .map_err(|e| Error::Corrupt(format!("column `{name}`: {e}")))?;
    Ok(Arc::new(a))
}

/// Each enum value's index in `names`. Enum values are sparse, so they go
/// through a lookup sorted by value. A null row holds the type's zero,
/// which need not be an enum value: its key is 0, under the null.
fn enum_keys<V: Copy + Ord + std::fmt::Display, K: Default>(
    name: &str,
    values: &[V],
    names: &[(String, V)],
    nulls: Option<&NullBuffer>,
    key: impl Fn(usize) -> Option<K>,
) -> Result<Vec<K>, Error> {
    let mut by_value: Vec<(V, usize)> = names.iter().enumerate().map(|(i, n)| (n.1, i)).collect();
    by_value.sort_unstable();
    values
        .iter()
        .enumerate()
        .map(|(i, v)| {
            if nulls.is_some_and(|n| n.is_null(i)) {
                return Ok(K::default());
            }
            by_value
                .binary_search_by_key(v, |p| p.0)
                .ok()
                .and_then(|j| key(by_value[j].1))
                .ok_or_else(|| Error::Corrupt(format!("column `{name}`: {v} is not in the enum")))
        })
        .collect()
}

fn enum_dict<K: arrow_array::types::ArrowDictionaryKeyType, V>(
    name: &str,
    keys: PrimitiveArray<K>,
    names: &[(String, V)],
) -> Result<ArrayRef, Error> {
    let values = StringArray::from_iter_values(names.iter().map(|n| n.0.as_str()));
    let dict = DictionaryArray::<K>::try_new(keys, Arc::new(values))
        .map_err(|e| Error::Corrupt(format!("column `{name}`: {e}")))?;
    Ok(Arc::new(dict))
}

/// Integers as their decimal text.
fn decimal_texts<T: std::fmt::Display>(
    v: &[T],
    dt: &DataType,
    nulls: Option<NullBuffer>,
) -> ArrayRef {
    use std::io::Write;
    let mut bytes = Vec::new();
    let mut offsets = Vec::<i64>::with_capacity(v.len() + 1);
    offsets.push(0);
    for (i, x) in v.iter().enumerate() {
        if !nulls.as_ref().is_some_and(|b| b.is_null(i)) {
            // Writing to a Vec cannot fail.
            let _ = write!(bytes, "{x}");
        }
        offsets.push(bytes.len() as i64);
    }
    texts(dt, offsets, bytes, nulls)
}

/// Each row of a Variant, Dynamic or JSON column as JSON text; a NULL row
/// (of `nulls`, or a Variant or Dynamic of no type) is null.
fn json_texts(
    name: &str,
    col: &AnyColumn,
    ty: &ChType,
    dt: &DataType,
    nulls: Option<NullBuffer>,
) -> Result<ArrayRef, Error> {
    let w = Writer::new(name);
    let n = col.len();
    let mut bytes = Vec::new();
    let mut offsets = Vec::<i64>::with_capacity(n + 1);
    offsets.push(0);
    let mut valid = Vec::with_capacity(n);
    for i in 0..n {
        let null = nulls.as_ref().is_some_and(|b| b.is_null(i)) || w.is_null(col, i);
        if !null {
            w.value(&mut bytes, col, ty, i)?;
        }
        valid.push(!null);
        offsets.push(bytes.len() as i64);
    }
    let nulls = valid.iter().any(|v| !v).then(|| NullBuffer::from(valid));
    Ok(texts(dt, offsets, bytes, nulls))
}

/// Rows of UTF-8 text, row `i` being `bytes[offsets[i]..offsets[i + 1]]`,
/// as a `LargeUtf8` or, when `dt` is one, a `Utf8View` array.
fn texts(dt: &DataType, offsets: Vec<i64>, bytes: Vec<u8>, nulls: Option<NullBuffer>) -> ArrayRef {
    if *dt == DataType::Utf8View {
        let mut data = Vec::new();
        let views = offsets
            .windows(2)
            .map(|w| {
                let row = &bytes[w[0] as usize..w[1] as usize];
                if row.len() <= 12 {
                    make_view(row, 0, 0)
                } else {
                    // At most 4 GiB of text in a block, so the offset fits.
                    let v = make_view(row, 0, data.len() as u32);
                    data.extend_from_slice(row);
                    v
                }
            })
            .collect::<Vec<u128>>();
        let buffers: Vec<Buffer> = if data.is_empty() {
            Vec::new()
        } else {
            vec![data.into()]
        };
        // SAFETY: each view is `make_view` of a row of the text, which every
        // caller made as UTF-8; each long row lies in buffer 0 at its offset.
        let a = unsafe { StringViewArray::new_unchecked(views.into(), buffers.into(), nulls) };
        return Arc::new(a);
    }
    // SAFETY: the offsets start at 0 and grow with `bytes`, UTF-8 text that
    // every caller made.
    let a = unsafe {
        LargeStringArray::new_unchecked(
            OffsetBuffer::new_unchecked(offsets.into()),
            bytes.into(),
            nulls,
        )
    };
    Arc::new(a)
}

/// Checks every row as UTF-8, naming the column on failure (`s` may be a
/// dictionary, or the items of lists, so its rows are not the result's);
/// returns the bytes of the rows longer than `min`.
fn check_utf8(name: &str, s: &Str, min: usize) -> Result<usize, Error> {
    let mut total = 0;
    for i in 0..s.len() {
        let len = s
            .get_str(i)
            .map_err(|_| {
                Error::Unsupported(format!(
                    "column `{name}` has a value that is not valid UTF-8; \
                     strings=\"binary\" returns the bytes"
                ))
            })?
            .len();
        if len > min {
            total += len;
        }
    }
    Ok(total)
}

fn large_utf8(name: &str, s: &Str, nulls: Option<NullBuffer>) -> Result<ArrayRef, Error> {
    // One pass over the offsets, where `check_utf8` looks at every row.
    let total = if s.offsets_and_bytes().is_some() && s.is_utf8() {
        0
    } else {
        check_utf8(name, s, 0)?
    };
    let (offsets, values) = large(s, total);
    // SAFETY: the offsets start at 0 and grow with `values`; every row was
    // checked as UTF-8 above.
    let a = unsafe {
        LargeStringArray::new_unchecked(
            OffsetBuffer::new_unchecked(offsets.into()),
            values.into(),
            nulls,
        )
    };
    Ok(Arc::new(a))
}

fn large_binary(s: &Str, nulls: Option<NullBuffer>) -> ArrayRef {
    let total = match s.offsets_and_bytes() {
        Some(_) => 0,
        None => s.iter().map(<[u8]>::len).sum(),
    };
    let (offsets, values) = large(s, total);
    binaries(offsets, values, nulls)
}

fn binaries(offsets: Vec<i64>, values: Vec<u8>, nulls: Option<NullBuffer>) -> ArrayRef {
    let offsets = OffsetBuffer::new(offsets.into());
    Arc::new(LargeBinaryArray::new(offsets, values.into(), nulls))
}

/// The rows of `s` as 64-bit offsets and the bytes between them, `total` of
/// them when `s` is not laid out so already.
fn large(s: &Str, total: usize) -> (Vec<i64>, Vec<u8>) {
    match s.offsets_and_bytes() {
        // Laid out as Arrow does (ClickHouse 26.8 and later): copied as they
        // are. A Str column holds at most 4 GiB, so the offsets fit an i64.
        Some((offsets, bytes)) => (offsets.iter().map(|&o| o as i64).collect(), bytes.to_vec()),
        None => {
            let mut offsets = Vec::<i64>::with_capacity(s.len() + 1);
            offsets.push(0);
            let mut values = Vec::<u8>::with_capacity(total);
            for row in s.iter() {
                values.extend_from_slice(row);
                offsets.push(values.len() as i64);
            }
            (offsets, values)
        }
    }
}

fn view(name: &str, s: &Str, nulls: Option<NullBuffer>) -> Result<ArrayRef, Error> {
    let total = check_utf8(name, s, 12)?;
    let mut data = Vec::<u8>::with_capacity(total);
    let mut views = Vec::<u128>::with_capacity(s.len());
    for row in s.iter() {
        if row.len() <= 12 {
            views.push(make_view(row, 0, 0));
        } else {
            // A Str column holds at most 4 GiB, so the offset fits a u32.
            views.push(make_view(row, 0, data.len() as u32));
            data.extend_from_slice(row);
        }
    }
    let buffers: Vec<Buffer> = if data.is_empty() {
        Vec::new()
    } else {
        vec![data.into()]
    };
    // SAFETY: every view is built by `make_view` over a row checked as UTF-8,
    // and each long row lies inside buffer 0 at the offset given.
    let a = unsafe { StringViewArray::new_unchecked(views.into(), buffers.into(), nulls) };
    Ok(Arc::new(a))
}
