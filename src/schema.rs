//! The Arrow field for each ClickHouse result column.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

use arrow_schema::{DataType, Field, Fields, TimeUnit};
use chconn::Error;
use chconn::codec::types::ChType;

/// The metadata key that carries a field's ClickHouse type name.
pub const CH_TYPE: &str = "chconn:type";

/// How `String` columns are laid out in Arrow.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Strings {
    /// `LargeUtf8`: one compacting copy.
    Utf8,
    /// `Utf8View`: rows of up to 12 bytes inline, longer ones in one buffer.
    View,
    /// `LargeBinary`: the bytes, not checked as UTF-8.
    Binary,
}

/// The choices a caller has in the Arrow form of a result.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub strings: Strings,
    /// Whether LowCardinality is a dictionary; else its plain values.
    pub dictionary: bool,
}

/// The Arrow field for column `name` of type `ty`, with the `chconn:type`
/// metadata; `tz` is the zone of a `DateTime` without one. A type outside
/// this version's set is [`Error::Unsupported`] naming the column.
pub fn arrow_field(name: &str, ty: &ChType, tz: &str, layout: Layout) -> Result<Field, Error> {
    build(name, ty, tz, layout)
        .ok_or_else(|| Error::Unsupported(format!("column `{name}` of type {ty}")))
}

/// `Ok` when column `name` of type `ty` is in this version's set, which is
/// the same for rows as for Arrow; else [`Error::Unsupported`] naming it.
pub fn supported(name: &str, ty: &ChType) -> Result<(), Error> {
    let layout = Layout {
        strings: Strings::Utf8,
        dictionary: true,
    };
    arrow_field(name, ty, "UTC", layout).map(|_| ())
}

/// `ty` as its values are laid out: a `SimpleAggregateFunction` as its value
/// type, a geo type as its tuples and arrays.
pub fn resolved(ty: &ChType) -> Cow<'_, ChType> {
    match ty {
        ChType::SimpleAggregateFunction(_, inner) => resolved(inner),
        ChType::Geo(k) => Cow::Owned(k.structure()),
        t => Cow::Borrowed(t),
    }
}

/// The members of `Variant(members)` in the order of its column's members:
/// by type name, as the server sorts them.
pub fn variant_members(members: &[ChType]) -> Vec<&ChType> {
    let mut m: Vec<(String, &ChType)> = members.iter().map(|t| (t.to_string(), t)).collect();
    m.sort_by(|a, b| a.0.cmp(&b.0));
    m.into_iter().map(|(_, t)| t).collect()
}

/// [`arrow_field`], recursing into the children of Array, Map and Tuple;
/// `None` when this type or any type inside it is outside this version's set.
fn build(name: &str, ty: &ChType, tz: &str, layout: Layout) -> Option<Field> {
    let (dt, nullable) = match &*resolved(ty) {
        ChType::Nullable(t) => (plain(&resolved(t), tz, layout)?, true),
        ChType::LowCardinality(t) => {
            let (inner, nullable) = match &**t {
                ChType::Nullable(i) => (&**i, true),
                i => (i, false),
            };
            let text = matches!(inner, ChType::String | ChType::FixedString(_));
            if !text && !in_low_cardinality(inner) {
                return None;
            }
            let values = plain(inner, tz, layout)?;
            // Numbers and times stay what they are: a pandas category of them
            // could not be calculated with.
            let dt = if layout.dictionary && text {
                DataType::Dictionary(Box::new(DataType::Int32), Box::new(values))
            } else {
                values
            };
            (dt, nullable)
        }
        ChType::Array(t) => {
            // Arrow-conventional nullable item; the exact type is in the metadata.
            let item = build("item", t, tz, layout)?.with_nullable(true);
            (DataType::LargeList(Arc::new(item)), false)
        }
        ChType::Map(k, v) => {
            let key = build("key", k, tz, layout)?.with_nullable(false);
            let value = build("value", v, tz, layout)?.with_nullable(true);
            let entries = Field::new(
                "entries",
                DataType::Struct(Fields::from(vec![key, value])),
                false,
            );
            (DataType::Map(Arc::new(entries), false), false)
        }
        ChType::Tuple(elems) if !elems.is_empty() => {
            let fields = elems
                .iter()
                .enumerate()
                .map(|(i, (n, t))| {
                    let n = n.clone().unwrap_or_else(|| (i + 1).to_string());
                    build(&n, t, tz, layout)
                })
                .collect::<Option<Vec<_>>>()?;
            (DataType::Struct(Fields::from(fields)), false)
        }
        // These hold NULL without being Nullable.
        t @ (ChType::Variant(_) | ChType::Dynamic { .. } | ChType::Nothing) => {
            (plain(t, tz, layout)?, true)
        }
        t => (plain(t, tz, layout)?, false),
    };
    let meta = HashMap::from([(CH_TYPE.to_string(), ty.to_string())]);
    Some(Field::new(name, dt, nullable).with_metadata(meta))
}

/// Whether a server can have a `LowCardinality` of `t`, one that is not text.
fn in_low_cardinality(t: &ChType) -> bool {
    use ChType as T;
    !matches!(
        t,
        T::Enum8(_) | T::Enum16(_) | T::Nothing | T::Variant(_) | T::Dynamic { .. } | T::Json(_)
    )
}

/// The Arrow type of a type that is neither Nullable nor LowCardinality;
/// `None` when this version does not map it.
fn plain(t: &ChType, tz: &str, layout: Layout) -> Option<DataType> {
    use ChType as T;
    let zone = |z: &Option<String>| Some(z.as_deref().unwrap_or(tz).into());
    Some(match t {
        T::Int8 => DataType::Int8,
        T::Int16 => DataType::Int16,
        T::Int32 => DataType::Int32,
        T::Int64 => DataType::Int64,
        T::UInt8 => DataType::UInt8,
        T::UInt16 => DataType::UInt16,
        T::UInt32 | T::Ipv4 => DataType::UInt32,
        T::UInt64 => DataType::UInt64,
        T::Float32 => DataType::Float32,
        T::Float64 => DataType::Float64,
        T::Bool => DataType::Boolean,
        T::String if layout.strings == Strings::Binary => DataType::LargeBinary,
        T::String => text(layout.strings),
        T::FixedString(n) => DataType::FixedSizeBinary(i32::try_from(*n).ok()?),
        T::Uuid | T::Ipv6 => DataType::FixedSizeBinary(16),
        T::Date | T::Date32 => DataType::Date32,
        T::DateTime(z) => DataType::Timestamp(TimeUnit::Second, zone(z)),
        T::DateTime64(p, z) => DataType::Timestamp(unit(*p)?.0, zone(z)),
        T::Decimal(p @ 1..=38, s) => DataType::Decimal128(*p, i8::try_from(*s).ok()?),
        T::Decimal(p @ 39..=76, s) => DataType::Decimal256(*p, i8::try_from(*s).ok()?),
        // As decimal text: no Arrow integer is this wide, polars cannot load
        // a Decimal256, and pandas cannot load a list of fixed_size_binary,
        // which ClickHouse's own Arrow output gives.
        T::Int128 | T::UInt128 | T::Int256 | T::UInt256 => text(layout.strings),
        T::BFloat16 => DataType::Float32,
        // A duration, not a time of day: a Time may be negative or pass 24 h.
        T::Time => DataType::Duration(TimeUnit::Second),
        T::Time64(p) => DataType::Duration(unit(*p)?.0),
        T::Interval(_) => DataType::Int64,
        T::Nothing => DataType::Null,
        // Each value as JSON text, once every type it declares is in the set.
        T::Variant(m) if m.iter().all(|t| build("member", t, tz, layout).is_some()) => {
            text(layout.strings)
        }
        T::Json(p)
            if p.typed_paths
                .iter()
                .all(|(n, t)| build(n, t, tz, layout).is_some()) =>
        {
            text(layout.strings)
        }
        T::Dynamic { .. } => text(layout.strings),
        T::Enum8(_) => dict_of_names(DataType::Int16),
        T::Enum16(_) => dict_of_names(DataType::Int32),
        _ => return None,
    })
}

/// The type of text under `strings`.
fn text(strings: Strings) -> DataType {
    match strings {
        Strings::Utf8 | Strings::Binary => DataType::LargeUtf8,
        Strings::View => DataType::Utf8View,
    }
}

fn dict_of_names(keys: DataType) -> DataType {
    DataType::Dictionary(Box::new(keys), Box::new(DataType::Utf8))
}

/// The Arrow unit that holds `DateTime64` precision `p`, and the factor
/// that scales a value of precision `p` to it.
pub fn unit(p: u8) -> Option<(TimeUnit, i64)> {
    let (unit, digits) = match p {
        0 => (TimeUnit::Second, 0),
        1..=3 => (TimeUnit::Millisecond, 3),
        4..=6 => (TimeUnit::Microsecond, 6),
        7..=9 => (TimeUnit::Nanosecond, 9),
        _ => return None,
    };
    Some((unit, 10i64.pow(u32::from(digits - p))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use chconn::codec::types::parse;

    fn field(ty: &str) -> Result<Field, Error> {
        let layout = Layout {
            strings: Strings::Utf8,
            dictionary: true,
        };
        arrow_field("c", &parse(ty).unwrap(), "Europe/Berlin", layout)
    }

    #[test]
    fn maps_scalars_and_keeps_the_type_name() {
        let f = field("Nullable(DateTime64(7))").unwrap();
        assert!(f.is_nullable());
        assert_eq!(
            f.data_type(),
            &DataType::Timestamp(TimeUnit::Nanosecond, Some("Europe/Berlin".into()))
        );
        assert_eq!(f.metadata()[CH_TYPE], "Nullable(DateTime64(7))");
        assert_eq!(
            field("Decimal(9, 2)").unwrap().data_type(),
            &DataType::Decimal128(9, 2)
        );
        assert_eq!(
            field("LowCardinality(Nullable(String))")
                .unwrap()
                .data_type(),
            &DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::LargeUtf8))
        );
    }

    #[test]
    fn out_of_scope_names_the_column() {
        for ty in [
            "LowCardinality(Enum8('a' = 1))",
            "Array(LowCardinality(Array(UInt8)))",
            "Map(String, Object('json'))",
            "Variant(UInt8, Object('json'))",
            "JSON(a Object('json'))",
        ] {
            let e = field(ty).unwrap_err();
            assert!(
                matches!(&e, Error::Unsupported(m) if m.contains("`c`")),
                "{ty}: {e}"
            );
        }
    }

    #[test]
    fn low_cardinality_of_no_text_is_its_values() {
        for (ty, dt) in [
            ("LowCardinality(UInt8)", DataType::UInt8),
            ("LowCardinality(Nullable(Date))", DataType::Date32),
            ("LowCardinality(Int128)", DataType::LargeUtf8),
            ("LowCardinality(UUID)", DataType::FixedSizeBinary(16)),
        ] {
            let f = field(ty).unwrap();
            assert_eq!(f.data_type(), &dt, "{ty}");
            assert_eq!(f.is_nullable(), ty.contains("Nullable"), "{ty}");
            assert_eq!(f.metadata()[CH_TYPE], ty);
        }
    }

    #[test]
    fn maps_the_wide_and_dynamic_types() {
        for (ty, dt) in [
            ("Int128", DataType::LargeUtf8),
            ("UInt256", DataType::LargeUtf8),
            ("Decimal(40, 2)", DataType::Decimal256(40, 2)),
            ("BFloat16", DataType::Float32),
            ("Time", DataType::Duration(TimeUnit::Second)),
            ("Time64(7)", DataType::Duration(TimeUnit::Nanosecond)),
            ("IntervalMonth", DataType::Int64),
            ("Nullable(Nothing)", DataType::Null),
            ("SimpleAggregateFunction(sum, UInt64)", DataType::UInt64),
            ("Variant(String, UInt8)", DataType::LargeUtf8),
            ("Dynamic", DataType::LargeUtf8),
            ("JSON(a.b UInt8, SKIP c)", DataType::LargeUtf8),
        ] {
            let f = field(ty).unwrap();
            assert_eq!(f.data_type(), &dt, "{ty}");
            assert_eq!(f.metadata()[CH_TYPE], parse(ty).unwrap().to_string());
        }
        let point = field("Point").unwrap();
        assert!(matches!(point.data_type(), DataType::Struct(f) if f.len() == 2));
        assert_eq!(point.metadata()[CH_TYPE], "Point");
    }

    #[test]
    fn units_scale_odd_precisions() {
        assert_eq!(unit(2), Some((TimeUnit::Millisecond, 10)));
        assert_eq!(unit(7), Some((TimeUnit::Nanosecond, 100)));
        assert_eq!(unit(9), Some((TimeUnit::Nanosecond, 1)));
        assert_eq!(unit(10), None);
    }
}
