//! Arrow arrays into columns. The target type comes from the server's insert
//! header; the Arrow type only has to fit it.

use arrow_array::cast::AsArray;
use arrow_array::types::{
    Date32Type, Date64Type, Decimal128Type, Float32Type, Float64Type, Int8Type, Int16Type,
    Int32Type, Int64Type, TimestampMicrosecondType, TimestampMillisecondType,
    TimestampNanosecondType, TimestampSecondType, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
};
use arrow_array::{
    Array, ArrowPrimitiveType, BinaryArray, BinaryViewArray, FixedSizeBinaryArray, Float64Array,
    LargeBinaryArray, LargeStringArray, OffsetSizeTrait, StringArray, StringViewArray,
};
use arrow_buffer::{ArrowNativeType, NullBuffer};
use arrow_schema::{DataType, TimeUnit};
use chconn::codec::column::{AnyColumn, Column, Num};
use chconn::codec::types::ChType;

/// Why rows were refused: the row (from the start of the rows given) when
/// one value is at fault, and a message for the caller to put after the
/// column name.
#[derive(Debug)]
pub struct Bad {
    pub row: Option<usize>,
    pub msg: String,
}

impl Bad {
    fn at(row: usize, msg: String) -> Bad {
        Bad {
            row: Some(row),
            msg,
        }
    }
}

/// The Arrow type cannot become `ty`.
fn no(dt: &DataType, ty: &ChType) -> Bad {
    Bad {
        row: None,
        msg: format!("cannot insert Arrow {dt} into {ty}"),
    }
}

fn out_of_range(v: impl std::fmt::Display, ty: &ChType) -> String {
    format!("{v} is out of range for {ty}")
}

/// Appends rows `off..off + len` of `a` to `col`, a column for type `ty`.
/// With `nan`, for pandas data, whose NaN Arrow sees as null, a null in a
/// non-Nullable Float32/Float64 column is stored as NaN.
pub fn append(
    col: &mut AnyColumn,
    ty: &ChType,
    a: &dyn Array,
    off: usize,
    len: usize,
    nan: bool,
) -> Result<(), Bad> {
    use AnyColumn as A;
    use ChType as T;
    let a = a.slice(off, len);
    let a = a.as_ref();
    let nulls = a.logical_nulls().filter(|n| n.null_count() > 0);
    let nulls = nulls.as_ref();
    let dt = a.data_type();
    if *dt == DataType::Null {
        return each(col, ty, nulls, len, |_, _| {
            unreachable!("a null array has no values")
        });
    }
    match (col, ty) {
        (A::Array(c), T::Array(t)) => {
            no_nulls(nulls, ty)?;
            match dt {
                DataType::List(_) => list::<i32>(c, t, a, nan),
                DataType::LargeList(_) => list::<i64>(c, t, a, nan),
                _ => Err(no(dt, ty)),
            }
        }
        (A::Map(m), T::Map(kt, vt)) => {
            no_nulls(nulls, ty)?;
            let a = a.as_map_opt().ok_or_else(|| no(dt, ty))?;
            let offsets = a.value_offsets();
            for (i, w) in offsets.windows(2).enumerate() {
                let (s, n) = (w[0].as_usize(), (w[1] - w[0]).as_usize());
                let r = append(m.keys_mut(), kt, a.keys(), s, n, nan)
                    .and_then(|()| append(m.values_mut(), vt, a.values(), s, n, nan));
                r.map_err(|b| Bad::at(i, b.msg))?;
                m.push_row(n);
            }
            Ok(())
        }
        (A::Tuple(c), T::Tuple(elems)) => {
            no_nulls(nulls, ty)?;
            let a = a.as_struct_opt().ok_or_else(|| no(dt, ty))?;
            if a.num_columns() != elems.len() {
                return Err(no(dt, ty));
            }
            for ((c, (_, t)), x) in c.columns_mut().iter_mut().zip(elems).zip(a.columns()) {
                append(c, t, x.as_ref(), 0, len, nan)?;
            }
            Ok(())
        }
        // `String` or `Nullable(String)` values: others go as plain values.
        // The dictionary is rebuilt row by row; `push_bytes` de-duplicates.
        (A::LowCardinality(c), T::LowCardinality(_)) => {
            let b = Bytes::of(a).ok_or_else(|| no(dt, ty))?;
            for i in 0..len {
                if nulls.is_some_and(|n| n.is_null(i)) {
                    if !c.push_null() {
                        return Err(Bad::at(i, format!("NULL, but {ty} is not Nullable")));
                    }
                } else if !c.push_bytes(b.get(i)) {
                    return Err(no(dt, ty));
                }
            }
            Ok(())
        }
        (col, ty) => scalar(col, ty, a, nulls, nan),
    }
}

fn list<O: OffsetSizeTrait>(
    c: &mut chconn::codec::column::Array<AnyColumn>,
    t: &ChType,
    a: &dyn Array,
    nan: bool,
) -> Result<(), Bad> {
    let a = a.as_list::<O>();
    for (i, w) in a.value_offsets().windows(2).enumerate() {
        let (s, n) = (w[0].as_usize(), (w[1] - w[0]).as_usize());
        let mut r = Ok(());
        c.push_with(|inner| r = append(inner, t, a.values().as_ref(), s, n, nan));
        r.map_err(|b| Bad::at(i, b.msg))?;
    }
    Ok(())
}

fn no_nulls(nulls: Option<&NullBuffer>, ty: &ChType) -> Result<(), Bad> {
    match nulls.and_then(|n| n.iter().position(|v| !v)) {
        Some(i) => Err(Bad::at(i, format!("NULL, but {ty} is not Nullable"))),
        None => Ok(()),
    }
}

/// Pushes `len` rows to `col`, a `Nullable` column or not, for type `ty`:
/// each null row as NULL, every other row `i` through `put(inner, i)`.
fn each<F>(
    col: &mut AnyColumn,
    ty: &ChType,
    nulls: Option<&NullBuffer>,
    len: usize,
    mut put: F,
) -> Result<(), Bad>
where
    F: FnMut(&mut AnyColumn, usize) -> Result<(), String>,
{
    let AnyColumn::Nullable(n) = col else {
        no_nulls(nulls, ty)?;
        for i in 0..len {
            put(col, i).map_err(|m| Bad::at(i, m))?;
        }
        return Ok(());
    };
    for i in 0..len {
        if nulls.is_some_and(|b| b.is_null(i)) {
            n.push_null();
            continue;
        }
        let mut r = Ok(());
        n.push_with(|c| {
            let before = c.len();
            r = put(c, i);
            if r.is_err() {
                c.truncate(before);
                c.push_default();
            }
        });
        r.map_err(|m| Bad::at(i, m))?;
    }
    Ok(())
}

/// A native type and the column variants that hold it.
trait Native: chconn::codec::column::FixedWidth + ArrowNativeType {
    /// The Arrow type of the same values.
    type P: ArrowPrimitiveType<Native = Self>;
    fn col(c: &mut AnyColumn) -> &mut Num<Self>;
}

macro_rules! native {
    ($t:ty, $p:ty, $($v:ident)|+) => {
        impl Native for $t {
            type P = $p;
            fn col(c: &mut AnyColumn) -> &mut Num<$t> {
                match c {
                    $(AnyColumn::$v(n))|+ => n,
                    _ => unreachable!("the column was made for this type"),
                }
            }
        }
    };
}

native!(i8, Int8Type, I8);
native!(i16, Int16Type, I16);
native!(i32, Int32Type, I32);
native!(i64, Int64Type, I64);
native!(u8, UInt8Type, U8 | Bool);
native!(u16, UInt16Type, U16);
native!(u32, UInt32Type, U32);
native!(u64, UInt64Type, U64);
native!(f32, Float32Type, F32);
native!(f64, Float64Type, F64);

/// [`each`] for a column of `T`, row `i` being `f(i)`.
fn nums<T: Native>(
    col: &mut AnyColumn,
    ty: &ChType,
    nulls: Option<&NullBuffer>,
    len: usize,
    f: impl Fn(usize) -> Result<T, String>,
) -> Result<(), Bad> {
    each(col, ty, nulls, len, |c, i| {
        T::col(c).push(f(i)?);
        Ok(())
    })
}

/// `v` into a column of `T`: one copy when there is neither a null nor a
/// `Nullable` column.
fn copy<T: Native>(
    col: &mut AnyColumn,
    ty: &ChType,
    nulls: Option<&NullBuffer>,
    v: &[T],
) -> Result<(), Bad> {
    if nulls.is_none() && !matches!(col, AnyColumn::Nullable(_)) {
        T::col(col).extend_from_slice(v);
        return Ok(());
    }
    nums(col, ty, nulls, v.len(), |i| Ok(v[i]))
}

/// The values of an integer array, any width.
enum Ints<'a> {
    I8(&'a [i8]),
    I16(&'a [i16]),
    I32(&'a [i32]),
    I64(&'a [i64]),
    U8(&'a [u8]),
    U16(&'a [u16]),
    U32(&'a [u32]),
    U64(&'a [u64]),
}

impl<'a> Ints<'a> {
    fn of(a: &'a dyn Array) -> Option<Ints<'a>> {
        Some(match a.data_type() {
            DataType::Int8 => Ints::I8(a.as_primitive::<Int8Type>().values()),
            DataType::Int16 => Ints::I16(a.as_primitive::<Int16Type>().values()),
            DataType::Int32 => Ints::I32(a.as_primitive::<Int32Type>().values()),
            DataType::Int64 => Ints::I64(a.as_primitive::<Int64Type>().values()),
            DataType::UInt8 => Ints::U8(a.as_primitive::<UInt8Type>().values()),
            DataType::UInt16 => Ints::U16(a.as_primitive::<UInt16Type>().values()),
            DataType::UInt32 => Ints::U32(a.as_primitive::<UInt32Type>().values()),
            DataType::UInt64 => Ints::U64(a.as_primitive::<UInt64Type>().values()),
            _ => return None,
        })
    }

    fn get(&self, i: usize) -> i128 {
        match self {
            Ints::I8(v) => v[i].into(),
            Ints::I16(v) => v[i].into(),
            Ints::I32(v) => v[i].into(),
            Ints::I64(v) => v[i].into(),
            Ints::U8(v) => v[i].into(),
            Ints::U16(v) => v[i].into(),
            Ints::U32(v) => v[i].into(),
            Ints::U64(v) => v[i].into(),
        }
    }
}

/// An integer array of any width into a column of `T`, range-checked.
fn int<T: Native + TryFrom<i128>>(
    col: &mut AnyColumn,
    ty: &ChType,
    a: &dyn Array,
    nulls: Option<&NullBuffer>,
) -> Result<(), Bad> {
    if let Some(p) = a.as_primitive_opt::<T::P>() {
        return copy(col, ty, nulls, p.values());
    }
    let v = Ints::of(a).ok_or_else(|| no(a.data_type(), ty))?;
    nums::<T>(col, ty, nulls, a.len(), |i| {
        let x = v.get(i);
        T::try_from(x).map_err(|_| out_of_range(x, ty))
    })
}

/// The values of a string or binary array, any layout, or of a dictionary
/// of one.
enum Bytes<'a> {
    Utf8(&'a StringArray),
    LargeUtf8(&'a LargeStringArray),
    Utf8View(&'a StringViewArray),
    Binary(&'a BinaryArray),
    LargeBinary(&'a LargeBinaryArray),
    BinaryView(&'a BinaryViewArray),
    Fixed(&'a FixedSizeBinaryArray),
    Dict(Ints<'a>, Box<Bytes<'a>>),
}

impl<'a> Bytes<'a> {
    fn of(a: &'a dyn Array) -> Option<Bytes<'a>> {
        Some(match a.data_type() {
            DataType::Utf8 => Bytes::Utf8(a.as_string()),
            DataType::LargeUtf8 => Bytes::LargeUtf8(a.as_string()),
            DataType::Utf8View => Bytes::Utf8View(a.as_string_view()),
            DataType::Binary => Bytes::Binary(a.as_binary()),
            DataType::LargeBinary => Bytes::LargeBinary(a.as_binary()),
            DataType::BinaryView => Bytes::BinaryView(a.as_binary_view()),
            DataType::FixedSizeBinary(_) => Bytes::Fixed(a.as_fixed_size_binary()),
            DataType::Dictionary(..) => {
                let d = a.as_any_dictionary();
                Bytes::Dict(
                    Ints::of(d.keys())?,
                    Box::new(Bytes::of(d.values().as_ref())?),
                )
            }
            _ => return None,
        })
    }

    /// Row `i`, which is not null.
    fn get(&self, i: usize) -> &'a [u8] {
        match self {
            Bytes::Utf8(a) => a.value(i).as_bytes(),
            Bytes::LargeUtf8(a) => a.value(i).as_bytes(),
            Bytes::Utf8View(a) => a.value(i).as_bytes(),
            Bytes::Binary(a) => a.value(i),
            Bytes::LargeBinary(a) => a.value(i),
            Bytes::BinaryView(a) => a.value(i),
            Bytes::Fixed(a) => a.value(i),
            // A non-null row's key is a valid index.
            Bytes::Dict(keys, values) => values.get(keys.get(i) as usize),
        }
    }
}

/// The value of the enum `pairs` named `name`.
fn enum_value<T: Copy>(name: &[u8], pairs: &[(String, T)], ty: &ChType) -> Result<T, String> {
    pairs
        .iter()
        .find(|(n, _)| n.as_bytes() == name)
        .map(|&(_, v)| v)
        .ok_or_else(|| format!("'{}' is not a name of {ty}", String::from_utf8_lossy(name)))
}

/// Timestamps as ticks, with the number of ticks in a second.
fn timestamps(a: &dyn Array) -> Option<(&[i64], i64)> {
    let DataType::Timestamp(unit, _) = a.data_type() else {
        return None;
    };
    Some(match unit {
        TimeUnit::Second => (a.as_primitive::<TimestampSecondType>().values(), 1),
        TimeUnit::Millisecond => (a.as_primitive::<TimestampMillisecondType>().values(), 1_000),
        TimeUnit::Microsecond => (
            a.as_primitive::<TimestampMicrosecondType>().values(),
            1_000_000,
        ),
        TimeUnit::Nanosecond => (
            a.as_primitive::<TimestampNanosecondType>().values(),
            1_000_000_000,
        ),
    })
}

/// `ticks` at `from` ticks a second as ticks at `to` a second: rounded
/// down; `None` when it does not fit.
fn rescale_ticks(ticks: i64, from: i64, to: i64) -> Option<i64> {
    if to >= from {
        ticks.checked_mul(to / from)
    } else {
        Some(ticks.div_euclid(from / to))
    }
}

/// The decimal `v` at scale `from` as text: `125` at scale 2 is `1.25`.
fn decimal_str(v: i128, scale: i8) -> String {
    if scale <= 0 {
        let zeros = "0".repeat(scale.unsigned_abs().into());
        return if v == 0 {
            "0".into()
        } else {
            format!("{v}{zeros}")
        };
    }
    let digits = format!("{:0>width$}", v.unsigned_abs(), width = scale as usize + 1);
    let (int, frac) = digits.split_at(digits.len() - scale as usize);
    let sign = if v < 0 { "-" } else { "" };
    format!("{sign}{int}.{frac}")
}

/// The decimal `v` at scale `from` as one at scale `to`, exactly.
fn rescale_decimal(v: i128, from: i8, to: u8, ty: &ChType) -> Result<i128, String> {
    let diff = i32::from(to) - i32::from(from);
    let pow = |e: i32| 10i128.checked_pow(e.unsigned_abs());
    if diff >= 0 {
        pow(diff)
            .and_then(|p| v.checked_mul(p))
            .ok_or_else(|| out_of_range(decimal_str(v, from), ty))
    } else {
        match pow(diff) {
            Some(p) if v % p == 0 => Ok(v / p),
            None if v == 0 => Ok(0),
            _ => Err(format!(
                "{} has more than {to} decimal places for {ty}",
                decimal_str(v, from)
            )),
        }
    }
}

/// A column that is neither Array, Map nor Tuple; `ty` may be Nullable.
fn scalar(
    col: &mut AnyColumn,
    ty: &ChType,
    a: &dyn Array,
    nulls: Option<&NullBuffer>,
    nan: bool,
) -> Result<(), Bad> {
    use ChType as T;
    let t = match ty {
        T::Nullable(t) => &**t,
        t => t,
    };
    let dt = a.data_type();
    let len = a.len();
    let no = || no(dt, ty);
    match t {
        T::Float64 | T::Float32 if nan && !matches!(ty, T::Nullable(_)) => {
            let Some(n) = nulls else {
                return scalar(col, ty, a, None, false);
            };
            let v: Vec<f64> = match dt {
                DataType::Float64 => a.as_primitive::<Float64Type>().values().to_vec(),
                DataType::Float32 => {
                    let v = a.as_primitive::<Float32Type>().values();
                    v.iter().map(|&x| f64::from(x)).collect()
                }
                _ => return Err(no()),
            };
            let v: Vec<f64> = v
                .into_iter()
                .enumerate()
                .map(|(i, x)| if n.is_null(i) { f64::NAN } else { x })
                .collect();
            scalar(col, ty, &Float64Array::from(v), None, false)
        }
        T::Int8 => int::<i8>(col, ty, a, nulls),
        T::Int16 => int::<i16>(col, ty, a, nulls),
        T::Int32 => int::<i32>(col, ty, a, nulls),
        T::Int64 => int::<i64>(col, ty, a, nulls),
        T::UInt8 => int::<u8>(col, ty, a, nulls),
        T::UInt16 => int::<u16>(col, ty, a, nulls),
        T::UInt32 | T::Ipv4 => int::<u32>(col, ty, a, nulls),
        T::UInt64 => int::<u64>(col, ty, a, nulls),
        T::Bool => {
            let b = a.as_boolean_opt().ok_or_else(no)?;
            nums::<u8>(col, ty, nulls, len, |i| Ok(u8::from(b.value(i))))
        }
        T::Float64 => match dt {
            DataType::Float64 => copy(col, ty, nulls, a.as_primitive::<Float64Type>().values()),
            DataType::Float32 => {
                let v = a.as_primitive::<Float32Type>().values();
                nums::<f64>(col, ty, nulls, len, |i| Ok(f64::from(v[i])))
            }
            _ => Err(no()),
        },
        T::Float32 => match dt {
            DataType::Float32 => copy(col, ty, nulls, a.as_primitive::<Float32Type>().values()),
            DataType::Float64 => {
                let v = a.as_primitive::<Float64Type>().values();
                nums::<f32>(col, ty, nulls, len, |i| {
                    let y = v[i] as f32;
                    if y.is_infinite() && v[i].is_finite() {
                        return Err(out_of_range(format!("{:e}", v[i]), ty));
                    }
                    Ok(y)
                })
            }
            _ => Err(no()),
        },
        T::Decimal(p, s) => {
            let DataType::Decimal128(_, from) = *dt else {
                return Err(no());
            };
            let v = a.as_primitive::<Decimal128Type>().values();
            let max = 10i128.pow(u32::from(*p));
            each(col, ty, nulls, len, |c, i| {
                let x = rescale_decimal(v[i], from, *s, ty)?;
                let range = || out_of_range(decimal_str(v[i], from), ty);
                if x.unsigned_abs() >= max as u128 {
                    return Err(range());
                }
                match c {
                    AnyColumn::I32(c) => c.push(x.try_into().map_err(|_| range())?),
                    AnyColumn::I64(c) => c.push(x.try_into().map_err(|_| range())?),
                    AnyColumn::I128(c) => c.push(x),
                    _ => unreachable!("a Decimal(P ≤ 38) column"),
                }
                Ok(())
            })
        }
        T::Date | T::Date32 => {
            let days: Box<dyn Fn(usize) -> i64> = match dt {
                DataType::Date32 => {
                    let v = a.as_primitive::<Date32Type>().values();
                    if matches!(t, T::Date32) {
                        return copy(col, ty, nulls, v);
                    }
                    Box::new(|i| i64::from(v[i]))
                }
                DataType::Date64 => {
                    let v = a.as_primitive::<Date64Type>().values();
                    Box::new(|i| v[i].div_euclid(86_400_000))
                }
                _ => return Err(no()),
            };
            if matches!(t, T::Date) {
                nums::<u16>(col, ty, nulls, len, |i| {
                    u16::try_from(days(i)).map_err(|_| out_of_range(days(i), ty))
                })
            } else {
                nums::<i32>(col, ty, nulls, len, |i| {
                    i32::try_from(days(i)).map_err(|_| out_of_range(days(i), ty))
                })
            }
        }
        T::DateTime(_) => {
            let (v, per_sec) = timestamps(a).ok_or_else(no)?;
            nums::<u32>(col, ty, nulls, len, |i| {
                let s = v[i].div_euclid(per_sec);
                u32::try_from(s).map_err(|_| out_of_range(s, ty))
            })
        }
        T::DateTime64(p, _) => {
            let (v, per_sec) = timestamps(a).ok_or_else(no)?;
            let to = 10i64.pow(u32::from(*p));
            if to == per_sec {
                return copy(col, ty, nulls, v);
            }
            nums::<i64>(col, ty, nulls, len, |i| {
                rescale_ticks(v[i], per_sec, to).ok_or_else(|| out_of_range(v[i], ty))
            })
        }
        T::String => {
            let b = Bytes::of(a).ok_or_else(no)?;
            each(col, ty, nulls, len, |c, i| {
                let AnyColumn::Str(c) = c else {
                    unreachable!("a String column")
                };
                c.push(b.get(i));
                Ok(())
            })
        }
        T::FixedString(n) => {
            let b = Bytes::of(a).ok_or_else(no)?;
            let mut buf = Vec::with_capacity(*n);
            each(col, ty, nulls, len, |c, i| {
                let AnyColumn::FixedStr(c) = c else {
                    unreachable!("a FixedString column")
                };
                let v = b.get(i);
                if v.len() > *n {
                    return Err(format!("{} bytes is too long for {ty}", v.len()));
                }
                buf.clear();
                buf.extend_from_slice(v);
                buf.resize(*n, 0);
                c.push(&buf);
                Ok(())
            })
        }
        T::Enum8(pairs) => {
            let b = Bytes::of(a).ok_or_else(no)?;
            nums::<i8>(col, ty, nulls, len, |i| enum_value(b.get(i), pairs, ty))
        }
        T::Enum16(pairs) => {
            let b = Bytes::of(a).ok_or_else(no)?;
            nums::<i16>(col, ty, nulls, len, |i| enum_value(b.get(i), pairs, ty))
        }
        T::Uuid | T::Ipv6 => {
            let f = a
                .as_fixed_size_binary_opt()
                .filter(|f| f.value_length() == 16)
                .ok_or_else(no)?;
            each(col, ty, nulls, len, |c, i| {
                match c {
                    // RFC 4122 byte order, as the read path gives it.
                    AnyColumn::Uuid(c) => c.push(f.value(i).try_into().expect("16 bytes")),
                    AnyColumn::FixedStr(c) => c.push(f.value(i)),
                    _ => unreachable!("a UUID or IPv6 column"),
                }
                Ok(())
            })
        }
        _ => Err(no()),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::builder::{ListBuilder, StringDictionaryBuilder, UInt8Builder};
    use arrow_array::types::Int32Type as K;
    use arrow_array::{
        Decimal128Array, FixedSizeBinaryArray, Int64Array, TimestampMillisecondArray,
        TimestampNanosecondArray, UInt64Array,
    };
    use chconn::codec::types::parse;

    use super::*;

    fn put(ty: &str, a: &dyn Array) -> Result<AnyColumn, Bad> {
        let ty = parse(ty).unwrap();
        let mut c = AnyColumn::for_type(&ty).unwrap();
        append(&mut c, &ty, a, 0, a.len(), false)?;
        Ok(c)
    }

    fn msg(r: Result<AnyColumn, Bad>) -> (Option<usize>, String) {
        let b = r.unwrap_err();
        (b.row, b.msg)
    }

    #[test]
    fn integers_of_any_width_are_range_checked() {
        let c = put("UInt8", &Int64Array::from(vec![0, 255])).unwrap();
        let AnyColumn::U8(c) = c else { panic!() };
        assert_eq!(c.values(), [0, 255]);
        let (row, m) = msg(put("UInt8", &Int64Array::from(vec![1, 256])));
        assert_eq!(row, Some(1));
        assert!(m.contains("256 is out of range for UInt8"), "{m}");
        assert!(put("Int64", &UInt64Array::from(vec![u64::MAX])).is_err());
    }

    #[test]
    fn nulls_only_into_nullable() {
        let a = Int64Array::from(vec![Some(1), None]);
        let (row, m) = msg(put("Int32", &a));
        assert_eq!(row, Some(1));
        assert!(m.contains("NULL") && m.contains("Int32"), "{m}");
        let AnyColumn::Nullable(n) = put("Nullable(Int32)", &a).unwrap() else {
            panic!()
        };
        assert_eq!(n.nulls(), [0, 1]);
    }

    #[test]
    fn a_bad_value_in_a_nullable_column_keeps_the_column_whole() {
        let a = Int64Array::from(vec![Some(1), Some(300)]);
        let ty = parse("Nullable(UInt8)").unwrap();
        let mut c = AnyColumn::for_type(&ty).unwrap();
        assert!(append(&mut c, &ty, &a, 0, 2, false).is_err());
        assert_eq!(c.len(), 2);
        assert!(c.consistent());
    }

    #[test]
    fn with_nan_a_null_float_is_nan_only_when_not_nullable() {
        let a = Float64Array::from(vec![Some(1.0), None]);
        let put_nan = |ty: &str, a: &dyn Array| {
            let ty = parse(ty).unwrap();
            let mut c = AnyColumn::for_type(&ty).unwrap();
            append(&mut c, &ty, a, 0, a.len(), true).map(|()| c)
        };
        let AnyColumn::F64(c) = put_nan("Float64", &a).unwrap() else {
            panic!()
        };
        assert!(c.values()[0] == 1.0 && c.values()[1].is_nan());
        let AnyColumn::F32(c) = put_nan("Float32", &a).unwrap() else {
            panic!()
        };
        assert!(c.values()[1].is_nan());
        let AnyColumn::Nullable(n) = put_nan("Nullable(Float64)", &a).unwrap() else {
            panic!()
        };
        assert_eq!(n.nulls(), [0, 1]);
        let mut b = ListBuilder::new(arrow_array::builder::Float64Builder::new());
        b.append_value([None, Some(2.0)]);
        assert!(put_nan("Array(Float64)", &b.finish()).is_ok());
        assert!(put_nan("Int64", &Int64Array::from(vec![None])).is_err());
        assert!(put("Float64", &a).is_err());
    }

    #[test]
    fn timestamps_are_rescaled_and_floored() {
        let a = TimestampNanosecondArray::from(vec![1_500_000_000, -1]);
        let AnyColumn::I64(c) = put("DateTime64(3)", &a).unwrap() else {
            panic!()
        };
        assert_eq!(c.values(), [1_500, -1]);
        let a = TimestampMillisecondArray::from(vec![1_500]);
        let AnyColumn::I64(c) = put("DateTime64(6)", &a).unwrap() else {
            panic!()
        };
        assert_eq!(c.values(), [1_500_000]);
        let AnyColumn::U32(c) = put("DateTime", &a).unwrap() else {
            panic!()
        };
        assert_eq!(c.values(), [1]);
        let a = TimestampMillisecondArray::from(vec![-1]);
        assert!(msg(put("DateTime", &a)).1.contains("out of range"));
        let a = TimestampMillisecondArray::from(vec![i64::MAX]);
        assert!(msg(put("DateTime64(9)", &a)).1.contains("out of range"));
    }

    #[test]
    fn decimals_rescale_exactly() {
        let a = Decimal128Array::from(vec![125])
            .with_precision_and_scale(5, 2)
            .unwrap();
        let AnyColumn::I64(c) = put("Decimal(12, 4)", &a).unwrap() else {
            panic!()
        };
        assert_eq!(c.values(), [12_500]);
        let m = msg(put("Decimal(9, 1)", &a)).1;
        assert!(m.contains("1.25 has more than 1 decimal places"), "{m}");
        let m = msg(put("Decimal(2, 2)", &a)).1;
        assert!(m.contains("1.25 is out of range"), "{m}");
        assert_eq!(decimal_str(-5, 3), "-0.005");
        assert_eq!(decimal_str(7, -2), "700");
        assert_eq!(rescale_decimal(0, 40, 0, &ChType::Int8), Ok(0));
        assert_eq!(rescale_decimal(5, -1, 0, &ChType::Int8), Ok(50));
    }

    #[test]
    fn uuid_bytes_are_rfc_order_as_read() {
        let id: Vec<u8> = (0..16).collect();
        let a = FixedSizeBinaryArray::try_from_iter([id.clone()].into_iter()).unwrap();
        let AnyColumn::Uuid(c) = put("UUID", &a).unwrap() else {
            panic!()
        };
        assert_eq!(c.get(0).to_vec(), id);
    }

    #[test]
    fn strings_into_fixed_string_and_enum() {
        let mut d = StringDictionaryBuilder::<K>::new();
        d.append_value("b");
        d.append_value("a");
        d.append_value("b");
        let d = d.finish();
        let AnyColumn::FixedStr(c) = put("FixedString(2)", &d).unwrap() else {
            panic!()
        };
        assert_eq!(c.get(0), b"b\0");
        let AnyColumn::I8(c) = put("Enum8('a' = 1, 'b' = -2)", &d).unwrap() else {
            panic!()
        };
        assert_eq!(c.values(), [-2, 1, -2]);
        let a = StringArray::from(vec!["abc"]);
        assert!(msg(put("FixedString(2)", &a)).1.contains("too long"));
        assert!(msg(put("Enum8('a' = 1)", &a)).1.contains("'abc'"));
    }

    #[test]
    fn lists_keep_row_boundaries_and_name_the_row() {
        let mut b = ListBuilder::new(UInt8Builder::new());
        b.append_value([Some(1), Some(2)]);
        b.append_value([]);
        b.append_value([Some(3)]);
        let l = b.finish();
        let AnyColumn::Array(c) = put("Array(UInt8)", &l.slice(1, 2)).unwrap() else {
            panic!()
        };
        assert_eq!((c.range(0), c.range(1)), (0..0, 0..1));
        let mut b = ListBuilder::new(UInt8Builder::new());
        b.append_value([Some(1)]);
        b.append_value([None]);
        let (row, _) = msg(put("Array(UInt8)", &b.finish()));
        assert_eq!(row, Some(1));
    }

    #[test]
    fn an_unmapped_type_names_both() {
        let a: Arc<dyn Array> = Arc::new(StringArray::from(vec!["x"]));
        let (row, m) = msg(put("UInt8", a.as_ref()));
        assert_eq!(row, None);
        assert!(m.contains("Utf8") && m.contains("UInt8"), "{m}");
    }
}
