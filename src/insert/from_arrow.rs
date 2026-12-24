//! Arrow arrays into columns. The target type comes from the server's insert
//! header; the Arrow type only has to fit it.

use std::collections::HashSet;
use std::ops::Range;

use arrow_array::cast::AsArray;
use arrow_array::types::{
    Date32Type, Date64Type, Decimal32Type, Decimal64Type, Decimal128Type, Decimal256Type,
    DurationMicrosecondType, DurationMillisecondType, DurationNanosecondType, DurationSecondType,
    Float32Type, Float64Type, Int8Type, Int16Type, Int32Type, Int64Type, Time32MillisecondType,
    Time32SecondType, Time64MicrosecondType, Time64NanosecondType, TimestampMicrosecondType,
    TimestampMillisecondType, TimestampNanosecondType, TimestampSecondType, UInt8Type, UInt16Type,
    UInt32Type, UInt64Type,
};
use arrow_array::{
    Array, ArrayRef, ArrowPrimitiveType, BinaryArray, BinaryViewArray, FixedSizeBinaryArray,
    Float64Array, LargeBinaryArray, LargeStringArray, StringArray, StringViewArray, StructArray,
};
use arrow_buffer::{ArrowNativeType, NullBuffer, i256};
use arrow_schema::{DataType, Field, TimeUnit};
use chconn::codec::column::{AnyColumn, Column, Dynamic, Json, Num, Variant};
use chconn::codec::types::{ChType, JsonParams};
use chconn::types::{Bf16, I256, U256};
use pyo3::prelude::*;

use super::from_py::{self, Cx, Rules};
use super::json_text::FEW;
use crate::schema::{resolved, variant_members};
use crate::text;

/// Why rows were refused: the row (from the start of the rows given) when
/// one value is at fault, and a message for the caller to put after the
/// column name.
#[derive(Debug)]
pub struct Bad {
    pub row: Option<usize>,
    pub msg: String,
    /// The Python error behind it: its cause, or the error to raise.
    pub py: Option<Box<from_py::Bad>>,
}

impl Bad {
    fn at(row: usize, msg: String) -> Bad {
        Bad {
            row: Some(row),
            msg,
            py: None,
        }
    }

    /// The refusal of row `row` by Python value conversion.
    fn py(row: usize, b: from_py::Bad) -> Bad {
        Bad {
            row: Some(row),
            msg: b.msg(),
            py: Some(Box::new(b)),
        }
    }
}

/// The Arrow type cannot become `ty`.
fn no(dt: &DataType, ty: &ChType) -> Bad {
    Bad {
        row: None,
        msg: format!("cannot insert Arrow {dt} into {ty}"),
        py: None,
    }
}

fn out_of_range(v: impl std::fmt::Display, ty: &ChType) -> String {
    format!("{v} is out of range for {ty}")
}

/// How the rows of an insert are read.
pub struct Opts {
    /// For pandas data, whose NaN Arrow sees as null: a null in a
    /// non-Nullable Float32/Float64 column is stored as NaN.
    nan: bool,
    rules: Rules,
    /// Made for the first JSON row.
    cx: Option<Cx>,
}

impl Opts {
    pub fn new(nan: bool, rules: Rules) -> Opts {
        Opts {
            nan,
            rules,
            cx: None,
        }
    }

    fn cx(&mut self, py: Python<'_>) -> Result<&mut Cx, Bad> {
        if self.cx.is_none() {
            let cx = Cx::new(py, self.rules.clone()).map_err(|e| Bad {
                row: None,
                msg: e.to_string(),
                py: Some(Box::new(from_py::Bad::Raise(e))),
            })?;
            self.cx = Some(cx);
        }
        Ok(self.cx.as_mut().expect("just made"))
    }
}

/// Values of at most this many bytes never fill a block before its rows do.
const SHORT: usize = super::BLOCK_BYTES / super::BLOCK_ROWS;

/// About how many bytes the values of rows `off..off + len` of `a` take, from
/// its offsets, views and keys alone.
pub fn size(a: &dyn Array, off: usize, len: usize) -> usize {
    use DataType as D;
    fn span<O: ArrowNativeType>(offsets: &[O], off: usize, len: usize) -> (usize, usize) {
        let start = offsets[off].as_usize();
        (start, offsets[off + len].as_usize() - start)
    }
    // The low half of a view's first 8 bytes is its length.
    let views = |v: &[u128]| v[off..off + len].iter().map(|v| *v as u32 as usize).sum();
    match a.data_type() {
        D::Utf8 => span(a.as_string::<i32>().value_offsets(), off, len).1,
        D::LargeUtf8 => span(a.as_string::<i64>().value_offsets(), off, len).1,
        D::Binary => span(a.as_binary::<i32>().value_offsets(), off, len).1,
        D::LargeBinary => span(a.as_binary::<i64>().value_offsets(), off, len).1,
        D::Utf8View => views(a.as_string_view().views()),
        D::BinaryView => views(a.as_binary_view().views()),
        D::Map(..) => {
            let a = a.as_map();
            let (start, n) = span(a.value_offsets(), off, len);
            size(a.entries(), start, n)
        }
        D::Struct(_) => {
            let fields = a.as_struct().columns();
            fields.iter().map(|f| size(f, off, len)).sum()
        }
        D::Dictionary(_, v) => match v.primitive_width() {
            Some(w) => len * w,
            None => {
                let a = a.slice(off, len);
                let a = a.as_any_dictionary();
                let values = a.values();
                // Cheaper than looking at each key: too short to matter, as
                // a full block of them is within its bytes.
                if values.len() <= len {
                    let longest = (0..values.len()).map(|i| size(values, i, 1)).max();
                    let longest = longest.unwrap_or(0);
                    if longest <= SHORT {
                        return len * longest;
                    }
                }
                let keys = a.normalized_keys();
                keys.into_iter().map(|k| size(values, k, 1)).sum()
            }
        },
        D::FixedSizeBinary(w) => len * usize::try_from(*w).unwrap_or(0),
        t => match lists(a) {
            Some(_) if len == 0 => 0,
            // The rows of a view may be anywhere, and share items.
            Some((items, range)) if matches!(t, D::ListView(_) | D::LargeListView(_)) => {
                let rows = (off..off + len).map(range);
                rows.map(|r| size(items, r.start, r.len())).sum()
            }
            Some((items, range)) => {
                let start = range(off).start;
                size(items, start, range(off + len - 1).end - start)
            }
            None => len * t.primitive_width().unwrap_or(1),
        },
    }
}

/// Appends rows `off..off + len` of `a` to `col`, a column for type `ty`.
pub fn append(
    col: &mut AnyColumn,
    ty: &ChType,
    a: &dyn Array,
    off: usize,
    len: usize,
    o: &mut Opts,
) -> Result<(), Bad> {
    use AnyColumn as A;
    use ChType as T;
    let ty = &*resolved(ty);
    let a = a.slice(off, len);
    let a = a.as_ref();
    let nulls = a.logical_nulls().filter(|n| n.null_count() > 0);
    let nulls = nulls.as_ref();
    let dt = a.data_type();
    // pyarrow gives an empty list items of the null type.
    if len == 0 && *dt == DataType::Null {
        return Ok(());
    }
    match (&mut *col, ty) {
        (A::Variant(c), T::Variant(members)) => return variant_rows(c, ty, members, a, nulls, o),
        (A::Dynamic(c), T::Dynamic { .. }) => return dynamic_rows(c, ty, a, nulls, o),
        (A::Json(j), T::Json(params)) => {
            no_nulls(nulls, ty)?;
            return json_rows(j, params, ty, a, o);
        }
        (A::Nullable(n), T::Nullable(inner)) if matches!(**inner, T::Json(_)) => {
            for i in 0..len {
                if nulls.is_some_and(|b| b.is_null(i)) {
                    n.push_null();
                    continue;
                }
                let mut r = Ok(());
                n.push_with(|c| r = append(c, inner, a, i, 1, o));
                r.map_err(|b| Bad { row: Some(i), ..b })?;
            }
            return Ok(());
        }
        (A::Nothing(c), T::Nothing) if *dt == DataType::Null => {
            for _ in 0..len {
                c.push();
            }
            return Ok(());
        }
        _ => {}
    }
    if *dt == DataType::Null {
        if let A::LowCardinality(c) = col {
            return match (0..len).find(|_| !c.push_null()) {
                Some(i) => Err(Bad::at(i, format!("NULL, but {ty} is not Nullable"))),
                None => Ok(()),
            };
        }
        return each(col, ty, nulls, len, |_, _| {
            unreachable!("a null array has no values")
        });
    }
    match (col, ty) {
        (A::Array(c), T::Array(t)) => {
            no_nulls(nulls, ty)?;
            let (values, range) = lists(a).ok_or_else(|| no(dt, ty))?;
            for i in 0..len {
                let (s, n) = (range(i).start, range(i).len());
                let mut r = Ok(());
                c.push_with(|inner| r = append(inner, t, values.as_ref(), s, n, o));
                r.map_err(|b| Bad::at(i, b.msg))?;
            }
            Ok(())
        }
        (A::Map(m), T::Map(kt, vt)) => {
            no_nulls(nulls, ty)?;
            let a = a.as_map_opt().ok_or_else(|| no(dt, ty))?;
            let offsets = a.value_offsets();
            for (i, w) in offsets.windows(2).enumerate() {
                let (s, n) = (w[0].as_usize(), (w[1] - w[0]).as_usize());
                let r = append(m.keys_mut(), kt, a.keys(), s, n, o)
                    .and_then(|()| append(m.values_mut(), vt, a.values(), s, n, o));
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
            let fields = by_name(a, elems, ty)?;
            for ((c, (_, t)), x) in c.columns_mut().iter_mut().zip(elems).zip(fields) {
                append(c, t, x, 0, len, o)?;
            }
            Ok(())
        }
        // `String` or `Nullable(String)` values: others go as plain values.
        // The dictionary is rebuilt row by row; `push_bytes` de-duplicates.
        // A dictionary of another type (inside Variant and JSON, where the
        // server keeps LowCardinality): each value as its type takes it.
        (A::LowCardinality(c), T::LowCardinality(inner))
            if !match c.dict() {
                A::Nullable(n) => matches!(n.inner(), A::Str(_)),
                d => matches!(d, A::Str(_)),
            } =>
        {
            let t = match &**inner {
                T::Nullable(t) => &**t,
                t => t,
            };
            for i in 0..len {
                if nulls.is_some_and(|n| n.is_null(i)) {
                    if !c.push_null() {
                        return Err(Bad::at(i, format!("NULL, but {ty} is not Nullable")));
                    }
                    continue;
                }
                one_row(|f| c.push_value(|m| f(m)), t, a, i, o).map_err(|m| Bad::at(i, m))?;
            }
            Ok(())
        }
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
        (col, ty) => scalar(col, ty, a, nulls, o.nan),
    }
}

/// The fields of the struct `a` in the order of the Tuple's `elems`: by
/// name, unless the Tuple has no names or the fields' names are empty or
/// their positions ("1", "2", ..).
fn by_name<'a>(
    a: &'a StructArray,
    elems: &[(Option<String>, ChType)],
    ty: &ChType,
) -> Result<Vec<&'a dyn Array>, Bad> {
    let names = a.column_names();
    let positional = names
        .iter()
        .enumerate()
        .all(|(i, n)| n.is_empty() || *n == (i + 1).to_string());
    if positional || elems.iter().any(|(n, _)| n.is_none()) {
        return Ok(a.columns().iter().map(|x| x.as_ref()).collect());
    }
    let whole = |msg| Bad {
        row: None,
        msg,
        py: None,
    };
    if let Some(n) = (1..names.len()).find_map(|i| names[..i].contains(&names[i]).then(|| names[i]))
    {
        return Err(whole(format!(
            "an Arrow struct with field `{n}` twice, for {ty}"
        )));
    }
    elems
        .iter()
        .map(|(n, _)| {
            let n = n.as_deref().unwrap_or_default();
            a.column_by_name(n)
                .map(|x| x.as_ref())
                .ok_or_else(|| whole(format!("the Arrow struct lacks field `{n}` of {ty}")))
        })
        .collect()
}

/// The items of a list array of any layout, and the range of each row's
/// among them.
fn lists(a: &dyn Array) -> Option<(&ArrayRef, Rows<'_, Range<usize>>)> {
    fn view<'a, O: ArrowNativeType>(starts: &'a [O], sizes: &'a [O]) -> Rows<'a, Range<usize>> {
        Box::new(|i| {
            let s = starts[i].as_usize();
            s..s + sizes[i].as_usize()
        })
    }
    fn offsets<O: ArrowNativeType>(w: &[O]) -> Rows<'_, Range<usize>> {
        Box::new(|i| w[i].as_usize()..w[i + 1].as_usize())
    }
    Some(match a.data_type() {
        DataType::List(_) => {
            let l = a.as_list::<i32>();
            (l.values(), offsets(l.value_offsets()))
        }
        DataType::LargeList(_) => {
            let l = a.as_list::<i64>();
            (l.values(), offsets(l.value_offsets()))
        }
        DataType::ListView(_) => {
            let l = a.as_list_view::<i32>();
            (l.values(), view(l.value_offsets(), l.value_sizes()))
        }
        DataType::LargeListView(_) => {
            let l = a.as_list_view::<i64>();
            (l.values(), view(l.value_offsets(), l.value_sizes()))
        }
        DataType::FixedSizeList(_, n) => {
            let n = n.as_usize();
            let l = a.as_fixed_size_list();
            (l.values(), Box::new(move |i| i * n..(i + 1) * n))
        }
        _ => return None,
    })
}

/// The item field of a list type of any layout.
fn list_item(dt: &DataType) -> Option<&Field> {
    use DataType as D;
    match dt {
        D::List(f)
        | D::LargeList(f)
        | D::ListView(f)
        | D::LargeListView(f)
        | D::FixedSizeList(f, _) => Some(f),
        _ => None,
    }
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

/// The error for `ticks` at `per_sec` ticks a second that `ty` holds only
/// rounded.
fn finer(ticks: i64, per_sec: i64, ty: &ChType) -> String {
    format!("{ticks} ticks of 1/{per_sec} s has a fraction finer than {ty} holds")
}

thread_local! {
    /// Whether values go into a Variant member or a type inferred, which
    /// must hold each one exactly: a Float32 the double, a DateTime64 the ticks, a FixedString
    /// the bytes without padding.
    static EXACT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn exact() -> bool {
    EXACT.get()
}

/// Runs `f`, in which each value is stored exactly or refused.
fn exactly<T>(f: impl FnOnce() -> T) -> T {
    let was = EXACT.replace(true);
    let r = f();
    EXACT.set(was);
    r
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
fn decimal_str(v: i256, scale: i8) -> String {
    if scale <= 0 {
        let zeros = "0".repeat(scale.unsigned_abs().into());
        return if v == i256::ZERO {
            "0".into()
        } else {
            format!("{v}{zeros}")
        };
    }
    text::scaled(&v.to_string(), scale.unsigned_abs())
}

/// The decimal `v` at scale `from` as one at scale `to`, exactly.
fn rescale_decimal(v: i256, from: i8, to: u8, ty: &ChType) -> Result<i256, String> {
    let diff = i32::from(to) - i32::from(from);
    let pow = |e: i32| i256::from_i128(10).checked_pow(e.unsigned_abs());
    // Zero is zero at any scale, even where 10^diff is past 256 bits.
    if v == i256::ZERO {
        return Ok(i256::ZERO);
    }
    if diff >= 0 {
        pow(diff)
            .and_then(|p| v.checked_mul(p))
            .ok_or_else(|| out_of_range(decimal_str(v, from), ty))
    } else {
        match pow(diff) {
            Some(p) if v.checked_rem(p) == Some(i256::ZERO) => {
                Ok(v.checked_div(p).unwrap_or_default())
            }
            _ => Err(format!(
                "{} has more than {to} decimal places for {ty}",
                decimal_str(v, from)
            )),
        }
    }
}

/// Row `i` of an array, by a function.
type Rows<'a, T> = Box<dyn Fn(usize) -> T + 'a>;

/// The values of a decimal array, and their scale.
fn decimals(a: &dyn Array) -> Option<(Rows<'_, i256>, i8)> {
    Some(match *a.data_type() {
        DataType::Decimal32(_, s) => {
            let v = a.as_primitive::<Decimal32Type>().values();
            (Box::new(move |i| i256::from_i128(v[i].into())), s)
        }
        DataType::Decimal64(_, s) => {
            let v = a.as_primitive::<Decimal64Type>().values();
            (Box::new(move |i| i256::from_i128(v[i].into())), s)
        }
        DataType::Decimal128(_, s) => {
            let v = a.as_primitive::<Decimal128Type>().values();
            (Box::new(move |i| i256::from_i128(v[i])), s)
        }
        DataType::Decimal256(_, s) => {
            let v = a.as_primitive::<Decimal256Type>().values();
            (Box::new(move |i| v[i]), s)
        }
        _ => return None,
    })
}

/// The integer `x` as the value of the float type `t`, which must hold it
/// exactly.
fn int_float(x: i128, t: &ChType) -> Result<f64, String> {
    let y = match t {
        ChType::BFloat16 => Bf16::from_f32(x as f32).to_f32().into(),
        ChType::Float32 => f64::from(x as f32),
        _ => x as f64,
    };
    if y as i128 != x {
        return Err(format!("{t} cannot hold {x} exactly"));
    }
    Ok(y)
}

/// Durations, or times of day, as ticks, with the number of ticks in a
/// second.
fn durations(a: &dyn Array) -> Option<(Vec<i64>, i64)> {
    let v32 = |v: &[i32]| v.iter().map(|&x| i64::from(x)).collect();
    Some(match a.data_type() {
        DataType::Duration(TimeUnit::Second) => {
            (a.as_primitive::<DurationSecondType>().values().to_vec(), 1)
        }
        DataType::Duration(TimeUnit::Millisecond) => (
            a.as_primitive::<DurationMillisecondType>()
                .values()
                .to_vec(),
            1_000,
        ),
        DataType::Duration(TimeUnit::Microsecond) => (
            a.as_primitive::<DurationMicrosecondType>()
                .values()
                .to_vec(),
            1_000_000,
        ),
        DataType::Duration(TimeUnit::Nanosecond) => (
            a.as_primitive::<DurationNanosecondType>().values().to_vec(),
            1_000_000_000,
        ),
        DataType::Time32(TimeUnit::Second) => {
            (v32(a.as_primitive::<Time32SecondType>().values()), 1)
        }
        DataType::Time32(TimeUnit::Millisecond) => (
            v32(a.as_primitive::<Time32MillisecondType>().values()),
            1_000,
        ),
        DataType::Time64(TimeUnit::Microsecond) => (
            a.as_primitive::<Time64MicrosecondType>().values().to_vec(),
            1_000_000,
        ),
        DataType::Time64(TimeUnit::Nanosecond) => (
            a.as_primitive::<Time64NanosecondType>().values().to_vec(),
            1_000_000_000,
        ),
        _ => return None,
    })
}

/// The largest `Time`, 999:59:59, in seconds; the server clamps to it.
const MAX_TIME_SECS: i64 = 999 * 3600 + 59 * 60 + 59;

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
        T::Float64 | T::Float32 | T::BFloat16 if dt.is_integer() => {
            let v = Ints::of(a).ok_or_else(no)?;
            // A pandas null is NaN, as below.
            let nan = nan && !matches!(ty, T::Nullable(_)) && *t != T::BFloat16;
            let f = |i| match nulls {
                Some(n) if n.is_null(i) && nan => Ok(f64::NAN),
                _ => int_float(v.get(i), t),
            };
            each(col, ty, nulls.filter(|_| !nan), len, |c, i| {
                match c {
                    AnyColumn::F64(c) => c.push(f(i)?),
                    AnyColumn::F32(c) => c.push(f(i)? as f32),
                    AnyColumn::Bf16(c) => c.push(Bf16::from_f32(f(i)? as f32)),
                    _ => unreachable!("a float column"),
                }
                Ok(())
            })
        }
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
        // Among other members, only its own Arrow form is an address.
        T::Ipv4 if exact() && *dt != DataType::UInt32 => Err(no()),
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
                    if exact() && f64::from(y) != v[i] && !y.is_nan() {
                        return Err(format!("{ty} cannot hold {} exactly", v[i]));
                    }
                    Ok(y)
                })
            }
            _ => Err(no()),
        },
        // The same scale from decimal128 into P ≤ 38, the common case: no
        // rescaling, in i128.
        T::Decimal(p, s)
            if *p <= 38 && matches!(*dt, DataType::Decimal128(_, f) if f == *s as i8) =>
        {
            let v = a.as_primitive::<Decimal128Type>().values();
            let max = 10i128.pow(u32::from(*p));
            each(col, ty, nulls, len, |c, i| {
                let x = v[i];
                let range = || out_of_range(decimal_str(i256::from_i128(x), *s as i8), ty);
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
        T::Decimal(p, s) => {
            let (v, from): (Rows<'_, i256>, i8) = match Ints::of(a) {
                Some(v) => (Box::new(move |i| i256::from_i128(v.get(i))), 0),
                None => decimals(a).ok_or_else(no)?,
            };
            // P ≤ 76, so 10^P fits.
            let max = i256::from_i128(10).wrapping_pow(u32::from(*p));
            each(col, ty, nulls, len, |c, i| {
                let x = rescale_decimal(v(i), from, *s, ty)?;
                let range = || out_of_range(decimal_str(v(i), from), ty);
                if x.checked_abs().is_none_or(|a| a >= max) {
                    return Err(range());
                }
                let small = || x.to_i128().ok_or_else(range);
                match c {
                    AnyColumn::I32(c) => c.push(small()?.try_into().map_err(|_| range())?),
                    AnyColumn::I64(c) => c.push(small()?.try_into().map_err(|_| range())?),
                    AnyColumn::I128(c) => c.push(small()?),
                    AnyColumn::I256(c) => c.push(I256(x.to_le_bytes())),
                    _ => unreachable!("a Decimal column"),
                }
                Ok(())
            })
        }
        T::Int128 | T::UInt128 | T::Int256 | T::UInt256 => wide(col, ty, t, a, nulls),
        T::BFloat16 => {
            let v: Vec<f64> = match dt {
                DataType::Float64 => a.as_primitive::<Float64Type>().values().to_vec(),
                DataType::Float32 => {
                    let v = a.as_primitive::<Float32Type>().values();
                    v.iter().map(|&x| f64::from(x)).collect()
                }
                _ => return Err(no()),
            };
            each(col, ty, nulls, len, |c, i| {
                let y = v[i] as f32;
                if y.is_infinite() && v[i].is_finite() {
                    return Err(out_of_range(format!("{:e}", v[i]), ty));
                }
                let b = Bf16::from_f32(y);
                if exact() && f64::from(b.to_f32()) != v[i] && !y.is_nan() {
                    return Err(format!("{ty} cannot hold {} exactly", v[i]));
                }
                let AnyColumn::Bf16(c) = c else {
                    unreachable!("a BFloat16 column")
                };
                c.push(b);
                Ok(())
            })
        }
        T::Time | T::Time64(_) => {
            let (v, per_sec) = durations(a).ok_or_else(no)?;
            let p = match t {
                T::Time64(p) => *p,
                _ => 0,
            };
            let to = 10i64.pow(u32::from(p));
            each(col, ty, nulls, len, |c, i| {
                if to < per_sec && v[i] % (per_sec / to) != 0 {
                    return Err(finer(v[i], per_sec, ty));
                }
                let x = rescale_ticks(v[i], per_sec, to)
                    .filter(|x| x.unsigned_abs() < (MAX_TIME_SECS as u64 + 1) * to as u64)
                    .ok_or_else(|| out_of_range(v[i], ty))?;
                match c {
                    // Below 1000 hours in seconds: fits.
                    AnyColumn::I32(c) => c.push(x as i32),
                    AnyColumn::I64(c) => c.push(x),
                    _ => unreachable!("a Time column"),
                }
                Ok(())
            })
        }
        T::Interval(_) => int::<i64>(col, ty, a, nulls),
        T::Nothing => each(col, ty, nulls, len, |_, _| {
            Err("a value, but Nothing holds only NULL".into())
        }),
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
                    // What the slot of a null holds does not matter.
                    let whole =
                        |i: usize| v[i] % 86_400_000 == 0 || nulls.is_some_and(|n| n.is_null(i));
                    if let Some(i) = (0..len).find(|&i| exact() && !whole(i)) {
                        return Err(Bad::at(i, finer(v[i], 1000, ty)));
                    }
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
                if exact() && v[i] % per_sec != 0 {
                    return Err(finer(v[i], per_sec, ty));
                }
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
                if exact() && to < per_sec && v[i] % (per_sec / to) != 0 {
                    return Err(finer(v[i], per_sec, ty));
                }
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
                if exact() && v.len() < *n {
                    return Err(format!("{} bytes is shorter than {ty}", v.len()));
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

/// `b` as the decimal text of an integer: an optional `-`, then digits.
pub fn int_text(b: &[u8]) -> Result<&str, String> {
    let digits = b.strip_prefix(b"-").unwrap_or(b);
    if digits.is_empty() || !digits.iter().all(u8::is_ascii_digit) {
        return Err(format!(
            "'{}' is not an integer",
            String::from_utf8_lossy(b)
        ));
    }
    // ASCII, so UTF-8.
    Ok(std::str::from_utf8(b).unwrap_or_default())
}

/// The width of a fixed_size_binary, or of a dictionary of them.
fn binary_width(t: &DataType) -> Option<i32> {
    match t {
        DataType::FixedSizeBinary(w) => Some(*w),
        DataType::Dictionary(_, v) => binary_width(v),
        _ => None,
    }
}

/// An integer array of any width, decimal text, a little-endian
/// fixed_size_binary of the type's width (ClickHouse's own Arrow output),
/// or a decimal of scale 0 (or one that rescales to it exactly) into an
/// Int128, UInt128, Int256 or UInt256 column.
fn wide(
    col: &mut AnyColumn,
    ty: &ChType,
    t: &ChType,
    a: &dyn Array,
    nulls: Option<&NullBuffer>,
) -> Result<(), Bad> {
    let width = match t {
        ChType::Int128 | ChType::UInt128 => 16,
        _ => 32,
    };
    let signed = matches!(t, ChType::Int128 | ChType::Int256);
    let no = || no(a.data_type(), ty);
    // Each row as 32 little-endian bytes, sign-extended.
    let binary = binary_width(a.data_type());
    if let (None, Some(b)) = (binary, Bytes::of(a)) {
        return each(col, ty, nulls, a.len(), |c, i| {
            let s = int_text(b.get(i))?;
            let range = || out_of_range(s, ty);
            match c {
                AnyColumn::I128(c) => c.push(s.parse().map_err(|_| range())?),
                AnyColumn::U128(c) => c.push(s.parse().map_err(|_| range())?),
                AnyColumn::I256(c) => c.push(s.parse().map_err(|_| range())?),
                AnyColumn::U256(c) => c.push(s.parse().map_err(|_| range())?),
                _ => unreachable!("a 128- or 256-bit integer column"),
            }
            Ok(())
        });
    }
    let row: Rows<'_, Result<[u8; 32], String>> = if let Some(v) = Ints::of(a) {
        Box::new(move |i| Ok(i256::from_i128(v.get(i)).to_le_bytes()))
    } else if let (Some(w), Some(f)) = (binary, Bytes::of(a)) {
        if w != width {
            return Err(no());
        }
        Box::new(move |i| {
            let b = f.get(i);
            let fill = if signed && b[b.len() - 1] & 0x80 != 0 {
                0xff
            } else {
                0
            };
            let mut out = [fill; 32];
            out[..b.len()].copy_from_slice(b);
            Ok(out)
        })
    } else if let Some((v, from)) = decimals(a) {
        Box::new(move |i| Ok(rescale_decimal(v(i), from, 0, ty)?.to_le_bytes()))
    } else {
        return Err(no());
    };
    each(col, ty, nulls, a.len(), |c, i| {
        let b = row(i)?;
        let range = || out_of_range(i256::from_le_bytes(b), ty);
        // A fixed_size_binary row is the value's own bytes, unsigned for an
        // unsigned type; any other row is a signed integer.
        let from_binary = binary.is_some();
        let negative = !from_binary && b[31] & 0x80 != 0;
        if !signed && negative {
            return Err(range());
        }
        let (lo, hi) = b.split_at(16);
        let ext = if b[15] & 0x80 != 0 { 0xff } else { 0 };
        match c {
            AnyColumn::I128(c) => {
                if !from_binary && hi.iter().any(|&x| x != ext) {
                    return Err(range());
                }
                c.push(i128::from_le_bytes(lo.try_into().expect("16 bytes")));
            }
            AnyColumn::U128(c) => {
                if !from_binary && hi.iter().any(|&x| x != 0) {
                    return Err(range());
                }
                c.push(u128::from_le_bytes(lo.try_into().expect("16 bytes")));
            }
            AnyColumn::I256(c) => c.push(I256(b)),
            AnyColumn::U256(c) => c.push(U256(b)),
            _ => unreachable!("a 128- or 256-bit integer column"),
        }
        Ok(())
    })
}

/// Pushes row `i` of `a` to a Variant, Dynamic or JSON value of type `t`
/// through `push`, which takes a function that appends one value to a
/// column. On failure, the message of the value's own error.
fn one_row(
    push: impl FnOnce(
        &mut dyn FnMut(&mut AnyColumn) -> Result<(), chconn::Error>,
    ) -> Result<(), chconn::Error>,
    t: &ChType,
    a: &dyn Array,
    i: usize,
    o: &mut Opts,
) -> Result<(), String> {
    let mut bad = None;
    let r = push(&mut |c| {
        append(c, t, a, i, 1, o).map_err(|b| {
            bad = Some(b.msg);
            chconn::Error::Usage(String::new())
        })
    });
    match (r, bad) {
        (Ok(()), _) => Ok(()),
        (Err(_), Some(m)) => Err(m),
        (Err(e), None) => Err(e.to_string()),
    }
}

/// Each row of `a` into the member of `Variant(members)` that holds it
/// exactly: members are tried in the order [`rank`] gives, and the first
/// that holds the value gets it; a null is NULL.
fn variant_rows(
    c: &mut Variant,
    ty: &ChType,
    members: &[ChType],
    a: &dyn Array,
    nulls: Option<&NullBuffer>,
    o: &mut Opts,
) -> Result<(), Bad> {
    let order = variant_order(a.data_type(), members);
    if order.is_empty() && nulls.is_none_or(|n| n.null_count() < a.len()) {
        return Err(no(a.data_type(), ty));
    }
    exactly(|| variant_each(c, ty, &order, a, nulls, o))
}

/// [`variant_rows`] for members in `order`.
fn variant_each(
    c: &mut Variant,
    ty: &ChType,
    order: &[&ChType],
    a: &dyn Array,
    nulls: Option<&NullBuffer>,
    o: &mut Opts,
) -> Result<(), Bad> {
    for i in 0..a.len() {
        if nulls.is_some_and(|n| n.is_null(i)) {
            c.push_null();
            continue;
        }
        let mut tried = Vec::new();
        for t in order {
            let name = t.to_string();
            match one_row(|f| c.push(&name, |m| f(m)), t, a, i, o) {
                Ok(()) => break,
                Err(m) => tried.push(format!("{t}: {m}")),
            }
        }
        if tried.len() == order.len() {
            return Err(Bad::at(
                i,
                format!("no member of {ty} takes it: {}", tried.join("; ")),
            ));
        }
    }
    Ok(())
}

/// The members of `Variant(members)` that may take values of Arrow type
/// `dt`, in the order they are tried.
fn variant_order<'t>(dt: &DataType, members: &'t [ChType]) -> Vec<&'t ChType> {
    use ChType as T;
    // A uint32 is first an IPv4 when no integer member has its width.
    let ipv4 = !variant_members(members)
        .iter()
        .any(|t| matches!(&*resolved(t), T::Int32 | T::UInt32));
    let mut ranked: Vec<(Vec<u8>, &ChType)> = variant_members(members)
        .into_iter()
        .filter_map(|t| rank(t, dt, ipv4).map(|r| (r, t)))
        .collect();
    ranked.sort_by(|a, b| a.0.cmp(&b.0));
    ranked.into_iter().map(|(_, t)| t).collect()
}

/// The place of a member of type `t` among those that may take values of
/// Arrow type `dt`, compared item by item, in the order of `from_py::fit`;
/// `None` when it takes none. A uint32 goes to an IPv4 before the integers
/// if `ipv4`, else after them, as an item always does.
fn rank(t: &ChType, dt: &DataType, ipv4: bool) -> Option<Vec<u8>> {
    use ChType as T;
    use DataType as D;
    let dt = match dt {
        D::Dictionary(_, v) => &**v,
        d => d,
    };
    let int = dt.is_integer();
    let text = matches!(dt, D::Utf8 | D::LargeUtf8 | D::Utf8View);
    let bin = text || matches!(dt, D::Binary | D::LargeBinary | D::BinaryView);
    let fixed = |n: i32| *dt == D::FixedSizeBinary(n);
    let dec = dt.is_decimal();
    // An item that nothing fits is refused when its row is read.
    let item = |t: &ChType, dt: &DataType| rank(t, dt, false).unwrap_or(vec![u8::MAX]);
    let first = match &*resolved(t) {
        T::Nullable(t) => return rank(t, dt, ipv4),
        T::LowCardinality(t) => return rank(t, dt, ipv4).map(|r| [r, vec![1]].concat()),
        T::Decimal(p, _) if int || dec => return Some(vec![15, *p]),
        // The finest first.
        T::DateTime64(p, _) if matches!(dt, D::Timestamp(..)) => return Some(vec![30, 9 - p]),
        T::Time64(p) if matches!(dt, D::Duration(_) | D::Time32(_) | D::Time64(_)) => {
            return Some(vec![34, 9 - p]);
        }
        T::Tuple(elems) => {
            let D::Struct(fields) = dt else { return None };
            let mut r = vec![40];
            for (i, (n, t)) in elems.iter().enumerate() {
                let named = fields.iter().find(|f| n.as_ref() == Some(f.name()));
                if let Some(f) = named.or(fields.get(i)) {
                    r.extend(item(t, f.data_type()));
                }
            }
            return Some(r);
        }
        T::Array(t) => {
            let f = list_item(dt)?;
            return Some([vec![42], item(t, f.data_type())].concat());
        }
        T::Map(k, v) => {
            let D::Map(f, _) = dt else { return None };
            let D::Struct(kv) = f.data_type() else {
                return None;
            };
            let (k, v) = (item(k, kv[0].data_type()), item(v, kv[1].data_type()));
            return Some([vec![43], k, v].concat());
        }
        T::Bool if *dt == D::Boolean => 0,
        T::Ipv4 if ipv4 && *dt == D::UInt32 => 0,
        T::Uuid if fixed(16) => 0,
        T::Ipv6 if fixed(16) => 1,
        T::Int8 if int => 1,
        T::UInt8 if int => 2,
        T::Int16 if int => 3,
        T::UInt16 if int => 4,
        T::Int32 if int => 5,
        T::UInt32 if int => 6,
        T::Int64 if int => 7,
        T::UInt64 if int => 8,
        T::Int128 if int || fixed(16) => 9,
        T::UInt128 if int || fixed(16) => 10,
        T::Int256 if int || fixed(32) => 11,
        T::UInt256 if int || fixed(32) => 12,
        T::Ipv4 if *dt == D::UInt32 => 13,
        // A decimal goes to a Decimal first.
        T::Int128 if dec => 16,
        T::UInt128 if dec => 17,
        T::Int256 if dec => 18,
        T::UInt256 if dec => 19,
        T::Float64 if int || dt.is_floating() => 16,
        T::Float32 if int || dt.is_floating() => 17,
        T::BFloat16 if int || dt.is_floating() => 18,
        T::Interval(_) if int => 19,
        T::Enum8(_) | T::Enum16(_) if text => 19,
        T::String if bin || matches!(dt, D::FixedSizeBinary(_)) => 20,
        T::FixedString(_) if bin || matches!(dt, D::FixedSizeBinary(_)) => 22,
        T::Enum8(_) | T::Enum16(_) if bin => 23,
        T::DateTime(_) if matches!(dt, D::Timestamp(..)) => 31,
        T::Date32 if matches!(dt, D::Date32 | D::Date64) => 32,
        T::Date if matches!(dt, D::Date32 | D::Date64) => 33,
        T::Time if matches!(dt, D::Duration(_) | D::Time32(_) | D::Time64(_)) => 35,
        T::Json(_) if matches!(dt, D::Struct(_)) => 41,
        _ => return None,
    };
    Some(vec![first])
}

/// Whether `dt` has a struct with a field named "" in it.
fn empty_name(dt: &DataType) -> bool {
    use DataType as D;
    match dt {
        D::Struct(f) => f
            .iter()
            .any(|f| f.name().is_empty() || empty_name(f.data_type())),
        D::Map(f, _) => empty_name(f.data_type()),
        D::Dictionary(_, v) => empty_name(v),
        _ => list_item(dt).is_some_and(|f| empty_name(f.data_type())),
    }
}

/// Each row of `a` into a Dynamic column as a value of the ClickHouse type
/// of `a`'s Arrow type (see [`arrow_type`]); a null is NULL.
fn dynamic_rows(
    c: &mut Dynamic,
    ty: &ChType,
    a: &dyn Array,
    nulls: Option<&NullBuffer>,
    o: &mut Opts,
) -> Result<(), Bad> {
    if *a.data_type() == DataType::Null {
        (0..a.len()).for_each(|_| c.push_null());
        return Ok(());
    }
    if empty_name(a.data_type()) {
        return Err(Bad {
            row: None,
            msg: format!(
                "Arrow {} has a struct with an empty field name, which a Tuple in {ty} cannot have",
                a.data_type()
            ),
            py: None,
        });
    }
    let t = arrow_type(a.data_type()).ok_or_else(|| no(a.data_type(), ty))?;
    let name = t.to_string();
    for i in 0..a.len() {
        if nulls.is_some_and(|n| n.is_null(i)) {
            c.push_null();
            continue;
        }
        exactly(|| one_row(|f| c.push(&name, |m| f(m)), &t, a, i, o)).map_err(|m| Bad::at(i, m))?;
    }
    Ok(())
}

/// The ClickHouse type that holds the values of Arrow type `dt`: the same
/// integer and float types, String for any string or binary, FixedString
/// for fixed_size_binary, Date32 for dates, DateTime64 for timestamps (with
/// their zone), Time64 for durations, Decimal, and Array, Map and named
/// Tuple of these. `None` for any other.
fn arrow_type(dt: &DataType) -> Option<ChType> {
    use ChType as T;
    use DataType as D;
    let unit = |u: &TimeUnit| match u {
        TimeUnit::Second => 0,
        TimeUnit::Millisecond => 3,
        TimeUnit::Microsecond => 6,
        TimeUnit::Nanosecond => 9,
    };
    Some(match dt {
        D::Int8 => T::Int8,
        D::Int16 => T::Int16,
        D::Int32 => T::Int32,
        D::Int64 => T::Int64,
        D::UInt8 => T::UInt8,
        D::UInt16 => T::UInt16,
        D::UInt32 => T::UInt32,
        D::UInt64 => T::UInt64,
        D::Float32 => T::Float32,
        D::Float64 => T::Float64,
        D::Boolean => T::Bool,
        D::Utf8 | D::LargeUtf8 | D::Utf8View | D::Binary | D::LargeBinary | D::BinaryView => {
            T::String
        }
        D::FixedSizeBinary(n) => T::FixedString(usize::try_from(*n).ok().filter(|&n| n > 0)?),
        D::Dictionary(_, v) if Bytes::of(&arrow_array::new_empty_array(dt)).is_some() => {
            arrow_type(v)?
        }
        D::Date32 | D::Date64 => T::Date32,
        // A fixed offset is no zone the server knows; the ticks are UTC.
        D::Timestamp(u, Some(tz)) if tz.starts_with(['+', '-']) => {
            T::DateTime64(unit(u), Some("UTC".into()))
        }
        D::Timestamp(u, tz) => T::DateTime64(unit(u), tz.as_deref().map(str::to_string)),
        D::Duration(u) => T::Time64(unit(u)),
        D::Decimal32(p, s) | D::Decimal64(p, s) | D::Decimal128(p, s) | D::Decimal256(p, s)
            if *s >= 0 && s.unsigned_abs() <= *p =>
        {
            T::Decimal(*p, s.unsigned_abs())
        }
        D::Map(f, _) => {
            let D::Struct(kv) = f.data_type() else {
                return None;
            };
            T::Map(
                Box::new(arrow_type(kv.first()?.data_type())?),
                Box::new(arrow_type(kv.get(1)?.data_type())?),
            )
        }
        D::Struct(fields) if !fields.is_empty() => T::Tuple(
            fields
                .iter()
                .map(|f| Some((Some(f.name().clone()), arrow_type(f.data_type())?)))
                .collect::<Option<_>>()?,
        ),
        _ => T::Array(Box::new(arrow_type(list_item(dt)?.data_type())?)),
    })
}

/// Each row of `a` into a JSON column: a string of JSON text holding an
/// object, or a struct, whose fields are paths (a struct field is an object
/// of paths below). A null field leaves its path absent; a NULL row is an
/// error, as the column is not Nullable.
fn json_rows(
    j: &mut Json,
    params: &JsonParams,
    ty: &ChType,
    a: &dyn Array,
    o: &mut Opts,
) -> Result<(), Bad> {
    Python::attach(|py| {
        if let Some(b) = Bytes::of(a) {
            let cx = o.cx(py)?;
            for i in 0..a.len() {
                let s = std::str::from_utf8(b.get(i))
                    .map_err(|_| Bad::at(i, "JSON text that is not UTF-8".into()))?;
                from_py::json_text_row(j, params, s, py, cx).map_err(|b| Bad::py(i, b))?;
            }
            return Ok(());
        }
        let s = a.as_struct_opt().ok_or_else(|| no(a.data_type(), ty))?;
        for i in 0..a.len() {
            let mut leaves = Vec::new();
            struct_leaves(s, i, None, params, o.cx(py)?, &mut leaves)
                .and_then(|()| no_path_twice(&leaves))
                .map_err(|m| Bad::at(i, m))?;
            let nan = std::mem::replace(&mut o.nan, false);
            let r = json_push(j, &leaves, o);
            o.nan = nan;
            r.map_err(|m| Bad::at(i, m))?;
        }
        Ok(())
    })
}

/// A path of a JSON row from Arrow: the path, its typed path's type if it
/// is one, and the array and row of its value.
type Leaf<'a> = (String, Option<ChType>, &'a dyn Array, usize);

/// The leaves of row `i` of the struct `s` below `prefix`, as
/// `from_py::flatten` finds those of a dict.
fn struct_leaves<'a>(
    s: &'a StructArray,
    i: usize,
    prefix: Option<&str>,
    params: &JsonParams,
    cx: &mut Cx,
    out: &mut Vec<Leaf<'a>>,
) -> Result<(), String> {
    for (f, child) in s.fields().iter().zip(s.columns()) {
        let path = match prefix {
            Some(p) => format!("{p}.{}", f.name()),
            None => f.name().clone(),
        };
        if null_at(child, i) {
            continue;
        }
        let typed = params
            .typed_paths
            .binary_search_by(|(p, _)| p.as_str().cmp(&path))
            .ok()
            .map(|k| params.typed_paths[k].1.clone());
        if typed.is_none() && from_py::skipped(&path, params, cx).map_err(|b| b.msg())? {
            continue;
        }
        if let (None, Some(inner)) = (&typed, child.as_struct_opt()) {
            struct_leaves(inner, i, Some(&path), params, cx, out)?;
            continue;
        }
        out.push((path, typed, child.as_ref(), i));
    }
    Ok(())
}

/// Whether row `i` of `a` is null, for a dictionary by its key or by the
/// value it names. (`logical_nulls` finds it for every row at each call.)
fn null_at(a: &dyn Array, i: usize) -> bool {
    a.is_null(i)
        || match a.data_type() {
            DataType::Null => true,
            DataType::Dictionary(..) => {
                let d = a.as_any_dictionary();
                Ints::of(d.keys()).is_some_and(|k| null_at(d.values(), k.get(i) as usize))
            }
            _ => false,
        }
}

/// Refuses `leaves` with a path given twice.
fn no_path_twice(leaves: &[Leaf<'_>]) -> Result<(), String> {
    let mut seen = HashSet::new();
    for (i, (path, ..)) in leaves.iter().enumerate() {
        let twice = if leaves.len() <= FEW {
            leaves[..i].iter().any(|(p, ..)| p == path)
        } else {
            !seen.insert(path.as_str())
        };
        if twice {
            return Err(format!("JSON path {path} is given twice"));
        }
    }
    Ok(())
}

/// Appends a JSON row of `leaves`: a typed path takes its value as its
/// column does, any other path is typed by [`infer`].
fn json_push(j: &mut Json, leaves: &[Leaf<'_>], o: &mut Opts) -> Result<(), String> {
    let mut bad = None;
    let r = j.push_row(|row| {
        for (path, typed, a, i) in leaves {
            let mut fail = |m: String| {
                bad = Some(format!("path {path}: {m}"));
                chconn::Error::Usage(String::new())
            };
            match typed {
                Some(t) => row.typed(path, |c| {
                    append(c, t, *a, *i, 1, o).map_err(|b| fail(b.msg))
                })?,
                None => {
                    let t = infer(*a, *i).map_err(&mut fail)?;
                    let name = t.to_string();
                    row.dynamic(path, &name, |c| {
                        exactly(|| append(c, &t, *a, *i, 1, o)).map_err(|b| fail(b.msg))
                    })?;
                }
            }
        }
        Ok(())
    });
    match (r, bad) {
        (Ok(()), _) => Ok(()),
        (Err(_), Some(m)) => Err(m),
        (Err(e), None) => Err(e.to_string()),
    }
}

/// The type of row `i` of `a` at a JSON path with no declared type, by the
/// rules of `from_py::infer`: an integer is Int64 (UInt64 from 2^63 on), a
/// float Float64, a string or binary String, a bool Bool, a timestamp
/// DateTime64 of its unit, a date Date32, a decimal Decimal, and a list an
/// Array of its items' common type (a list of structs is Array(JSON)).
fn infer(a: &dyn Array, i: usize) -> Result<ChType, String> {
    let t = infer_raw(a, i, 0)?;
    if from_py::has_mix(&t) {
        return Err("a list mixes negative integers and integers past the Int64 maximum".into());
    }
    Ok(from_py::finish(t))
}

fn infer_raw(a: &dyn Array, i: usize, depth: usize) -> Result<ChType, String> {
    use ChType as T;
    use DataType as D;
    let dt = a.data_type();
    if let Some(v) = Ints::of(a) {
        let x = v.get(i);
        return Ok(if x < 0 {
            from_py::other(from_py::NEG)
        } else if x <= i128::from(i64::MAX) {
            T::Int64
        } else {
            T::UInt64
        });
    }
    if Bytes::of(a).is_some() {
        return Ok(T::String);
    }
    Ok(match dt {
        D::Boolean => T::Bool,
        D::Float16 | D::Float32 | D::Float64 => T::Float64,
        D::Timestamp(u, _) => T::DateTime64(precision(u), None),
        D::Date32 | D::Date64 => T::Date32,
        _ if dt.is_decimal() => {
            arrow_type(dt).ok_or_else(|| format!("cannot infer a JSON type for Arrow {dt}"))?
        }
        _ => {
            let Some((values, range)) = lists(a) else {
                return Err(format!("cannot infer a JSON type for Arrow {dt}"));
            };
            if depth == from_py::MAX_LISTS {
                return Err(format!(
                    "lists nested deeper than {}, which no type holds",
                    from_py::MAX_LISTS
                ));
            }
            let range = range(i);
            if range.is_empty() {
                // No value to infer from: the element type says it.
                return Ok(T::Array(Box::new(element_type(values.data_type())?)));
            }
            if values.as_struct_opt().is_some() {
                return Ok(T::Array(Box::new(from_py::array_json())));
            }
            let mut inner = T::Nothing;
            for k in range {
                if null_at(&values, k) {
                    return Err("a list holds a null, which a JSON array cannot".into());
                }
                let t = infer_raw(values.as_ref(), k, depth + 1)?;
                inner = from_py::common(&inner, &t).ok_or_else(|| {
                    format!(
                        "a list mixes values of types {} and {}",
                        from_py::finish(inner.clone()),
                        from_py::finish(t)
                    )
                })?;
            }
            T::Array(Box::new(inner))
        }
    })
}

/// The JSON type of the elements of an empty list of Arrow type `dt`.
fn element_type(dt: &DataType) -> Result<ChType, String> {
    use ChType as T;
    use DataType as D;
    Ok(match dt {
        D::Int8 | D::Int16 | D::Int32 | D::Int64 | D::UInt8 | D::UInt16 | D::UInt32 => T::Int64,
        D::UInt64 => T::UInt64,
        D::Boolean => T::Bool,
        D::Float16 | D::Float32 | D::Float64 => T::Float64,
        D::Utf8 | D::LargeUtf8 | D::Utf8View | D::Binary | D::LargeBinary | D::BinaryView => {
            T::String
        }
        D::Dictionary(_, v) => element_type(v)?,
        D::Struct(_) => from_py::array_json(),
        D::Null => T::String,
        D::Timestamp(u, _) => T::DateTime64(precision(u), None),
        D::Date32 | D::Date64 => T::Date32,
        _ if dt.is_decimal() => {
            arrow_type(dt).ok_or_else(|| format!("cannot infer a JSON type for Arrow {dt}"))?
        }
        _ => match list_item(dt) {
            Some(f) => T::Array(Box::new(element_type(f.data_type())?)),
            None => return Err(format!("cannot infer a JSON type for Arrow {dt}")),
        },
    })
}

/// The DateTime64 precision of a time unit.
fn precision(u: &TimeUnit) -> u8 {
    match u {
        TimeUnit::Second => 0,
        TimeUnit::Millisecond => 3,
        TimeUnit::Microsecond => 6,
        TimeUnit::Nanosecond => 9,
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

    fn opts(nan: bool) -> Opts {
        let rules = Rules {
            regexp_search: true,
            dt64_int: from_py::Dt64Int::Seconds,
            zone: "UTC".into(),
        };
        Opts::new(nan, rules)
    }

    fn put(ty: &str, a: &dyn Array) -> Result<AnyColumn, Bad> {
        let ty = parse(ty).unwrap();
        let mut c = AnyColumn::for_type(&ty).unwrap();
        append(&mut c, &ty, a, 0, a.len(), &mut opts(false))?;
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
        assert!(append(&mut c, &ty, &a, 0, 2, &mut opts(false)).is_err());
        assert_eq!(c.len(), 2);
        assert!(c.consistent());
    }

    #[test]
    fn with_nan_a_null_float_is_nan_only_when_not_nullable() {
        let a = Float64Array::from(vec![Some(1.0), None]);
        let put_nan = |ty: &str, a: &dyn Array| {
            let ty = parse(ty).unwrap();
            let mut c = AnyColumn::for_type(&ty).unwrap();
            append(&mut c, &ty, a, 0, a.len(), &mut opts(true)).map(|()| c)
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
        let d = i256::from_i128;
        assert_eq!(decimal_str(d(-5), 3), "-0.005");
        assert_eq!(decimal_str(d(7), -2), "700");
        assert_eq!(rescale_decimal(d(0), 40, 0, &ChType::Int8), Ok(d(0)));
        assert_eq!(rescale_decimal(d(5), -1, 0, &ChType::Int8), Ok(d(50)));
        // 10^78 is past 256 bits; zero needs no scaling.
        let t = ChType::Decimal(76, 76);
        assert_eq!(rescale_decimal(d(0), -2, 76, &t), Ok(d(0)));
        assert!(rescale_decimal(d(1), -2, 76, &t).is_err());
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
