//! `Client.insert` and `Client.insert_arrow`: Python rows or columns, or
//! Arrow data, into a table. Values are converted on the caller's thread with
//! the GIL held, one block at a time; each block is then written with the GIL
//! released.

mod from_arrow;
mod from_buffer;
mod from_py;
mod json_text;
mod keep;
mod re2;

use arrow_array::cast::AsArray;
use arrow_array::ffi::{FFI_ArrowArray, FFI_ArrowSchema, from_ffi};
use arrow_array::ffi_stream::{ArrayStreamReader, FFI_ArrowArrayStream};
use arrow_array::{Array, ArrayReader, RecordBatch, StructArray};
use arrow_schema::{ArrowError, DataType};
use chconn::codec::column::{AnyColumn, Column};
use chconn::codec::types::ChType;
use chconn::{ColumnHeader, Conn, Error};
use pyo3::PyTypeInfo;
use pyo3::buffer::PyUntypedBuffer;
use pyo3::exceptions::{PyException, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{
    PyBytes, PyCapsule, PyCapsuleMethods, PyDict, PyIterator, PyList, PyMapping, PyString, PyTuple,
};

use crate::client::QueryOpts;
use crate::driver::{Lease, settle};
use crate::errors::{err, to_py, usage};
use crate::runtime::{block_on_interruptible, check, rt};
use crate::schema::{resolved, supported};
use crate::stream::ArrowStream;
use from_arrow::Opts;
use from_buffer::Nums;
use from_py::{Bad, Cx, Dt64Int, Rules, ordered, push};
use keep::{Keeper, Kept};

/// Set to 0 for an insert with a LowCardinality column whose values are not
/// `String` (`FixedString`, say): the server then asks for the plain type
/// and converts the column it receives.
const LC_NATIVE: &str = "low_cardinality_allow_in_native_format";

/// Rows per block, for rows and for Arrow.
const BLOCK_ROWS: usize = 65_536;
/// A block is cut once its columns hold this many bytes.
const BLOCK_BYTES: usize = 16 << 20;

/// Where the values come from.
enum Source<'py> {
    /// Rows of values in `names` order: tuples or other sequences.
    Rows(Rows<'py>),
    /// Rows as dicts keyed by `names`.
    Dicts(Rows<'py>, Vec<Bound<'py, PyString>>),
    /// One column per name.
    Columns(Vec<Col<'py>>, usize),
}

/// The rows of an insert.
enum Rows<'py> {
    /// A list, and its length at the start.
    List(Bound<'py, PyList>, usize),
    /// Of an iterator: the rows [`Data`] read, until they are used, and the
    /// iterator, until it ends, read one row at a time as the blocks are made.
    Iter(Option<Bound<'py, PyList>>, Option<Bound<'py, PyIterator>>),
}

impl<'py> Rows<'py> {
    fn new(data: &Data, py: Python<'py>) -> PyResult<Rows<'py>> {
        let l = list(data.data.bind(py))?;
        if let Some(it) = &data.rest {
            return Ok(Rows::Iter(Some(l), Some(it.bind(py).clone())));
        }
        let n = l.len();
        Ok(Rows::List(l, n))
    }

    /// The first row, before any is read; `None` when there are none.
    fn first(&self) -> Option<Bound<'py, PyAny>> {
        match self {
            Rows::List(l, _) => l.get_item(0).ok(),
            Rows::Iter(ahead, _) => ahead.as_ref()?.get_item(0).ok(),
        }
    }

    /// Row `row`, the one after the last read; `None` after the last.
    fn next(&mut self, row: usize, cx: &mut Cx) -> PyResult<Option<Bound<'py, PyAny>>> {
        match self {
            Rows::List(_, n) if row >= *n => Ok(None),
            Rows::List(l, _) => l.get_item(row).map(Some),
            Rows::Iter(ahead, rest) => {
                if let Some(l) = ahead {
                    if row < l.len() {
                        return l.get_item(row).map(Some);
                    }
                    *ahead = None;
                }
                let Some(it) = rest else { return Ok(None) };
                // The iterator may be slow, or not end.
                check(it.py())?;
                let next = it.next().transpose()?;
                cx.look_for_masked(it.py());
                if next.is_none() {
                    *rest = None;
                }
                Ok(next)
            }
        }
    }
}

/// The data of an insert. The first block of an iterator's rows is read
/// before the insert takes a connection: the iterator may need one of the
/// same pool, and when its rows end there, it had what it needed.
pub struct Data {
    /// As given, or the list of the rows read.
    data: Py<PyAny>,
    /// The iterator, when it has not ended.
    rest: Option<Py<PyIterator>>,
}

impl Data {
    pub fn read(data: &Bound<'_, PyAny>) -> PyResult<Data> {
        let py = data.py();
        if data.is_instance_of::<PyList>()
            || data.is_instance_of::<PyTuple>()
            || data.cast::<PyMapping>().is_ok()
        {
            return Ok(Data {
                data: data.clone().unbind(),
                rest: None,
            });
        }
        let mut it = data.try_iter()?;
        let rows = PyList::empty(py);
        let mut bytes = 0;
        let mut ended = false;
        let mut keeper = Keeper::new(py);
        while rows.len() < BLOCK_ROWS && bytes < BLOCK_BYTES {
            // The iterator may be slow, or not end.
            check(py)?;
            let Some(row) = it.next().transpose()? else {
                ended = true;
                break;
            };
            let row = as_now(row)?;
            size(&row, 0, &mut bytes)?;
            match keeper.keep(&row)? {
                Kept::Same => rows.append(row)?,
                Kept::Copy(copy) => rows.append(copy)?,
                // Still as it is when the block is made, if the iterator does
                // not go on before.
                Kept::Unknown => {
                    rows.append(row)?;
                    break;
                }
            }
        }
        Ok(Data {
            data: rows.into_any().unbind(),
            rest: (!ended).then(|| it.unbind()),
        })
    }

    /// Whether there is something to insert. Refuses what [`insert`] would
    /// before it takes a connection, for a caller that takes one before it.
    pub fn check(&mut self, py: Python<'_>, column_names: Option<Vec<String>>) -> PyResult<bool> {
        let cols = match source(py, self, column_names)? {
            None => return Ok(false),
            Some((names, Source::Columns(cols, _))) => {
                let d = PyDict::new(py);
                for (name, c) in names.iter().zip(cols) {
                    match c {
                        Col::List(l) => d.set_item(name, l)?,
                        Col::Nums(_, o) => d.set_item(name, o)?,
                    }
                }
                d
            }
            Some(_) => return Ok(true),
        };
        // As lists: a column may be an iterator, which can be read once.
        self.data = cols.into_any().unbind();
        Ok(true)
    }

    /// `e`, the error of taking the insert's connection: says why none may
    /// have come free, when an iterator is still open.
    pub fn no_connection(&self, py: Python<'_>, e: PyErr) -> PyErr {
        if self.rest.is_some() && e.to_string().contains("pool acquire") {
            let msg = "the iterator of the rows did not end in the first block, so it is read while \
                       the insert holds a connection: if it uses the same client, the pool needs a \
                       connection for each (see pool_size)";
            note(py, &e, msg.into());
        }
        e
    }
}

/// `row` with the values it has now, which are not copied: its iterator may
/// give the same list or dict again, with others.
fn as_now(row: Bound<'_, PyAny>) -> PyResult<Bound<'_, PyAny>> {
    if row.is_instance_of::<PyTuple>() || row.is_instance_of::<PyString>() {
        return Ok(row);
    }
    if let Ok(d) = row.cast::<PyDict>() {
        return Ok(d.copy()?.into_any());
    }
    // What is no row is refused later, by its number.
    if ordered("a tuple", &row).is_err() {
        return Ok(row);
    }
    if let Ok(l) = row.cast_exact::<PyList>() {
        return Ok(l.to_tuple().into_any());
    }
    match row.try_iter() {
        Ok(it) => Ok(tuple_of(it)?.into_any()),
        Err(e) if e.is_instance_of::<PyTypeError>(row.py()) => Ok(row),
        Err(e) => Err(e),
    }
}

/// The items of a row that is no tuple or list.
fn tuple_of(it: Bound<'_, PyIterator>) -> PyResult<Bound<'_, PyTuple>> {
    let py = it.py();
    let items = it.map(|x| check(py).and(x)).collect::<PyResult<Vec<_>>>()?;
    PyTuple::new(py, items)
}

/// Adds to `bytes` about what `v` takes in a block, until that is full.
fn size(v: &Bound<'_, PyAny>, depth: usize, bytes: &mut usize) -> PyResult<()> {
    *bytes += 8;
    if *bytes >= BLOCK_BYTES || depth > 32 {
        return Ok(());
    }
    let mut add = |x: &Bound<'_, PyAny>| size(x, depth + 1, bytes);
    if let Ok(t) = v.cast::<PyTuple>() {
        return t.iter().try_for_each(|x| add(&x));
    }
    if let Ok(l) = v.cast::<PyList>() {
        return l.iter().try_for_each(|x| add(&x));
    }
    if let Ok(d) = v.cast::<PyDict>() {
        return d
            .iter()
            .try_for_each(|(k, x)| add(&k).and_then(|()| add(&x)));
    }
    if v.is_instance_of::<PyString>() || v.is_instance_of::<PyBytes>() {
        *bytes += v.len()?;
        return Ok(());
    }
    // SAFETY: GIL held (`v` is bound).
    if unsafe { pyo3::ffi::PySequence_Check(v.as_ptr()) } == 0 {
        return Ok(());
    }
    match other_size(v, depth, bytes) {
        // What cannot be read is refused later, by its row and column.
        Err(e) if e.is_instance_of::<PyException>(v.py()) => Ok(()),
        r => r,
    }
}

/// [`size`] of a sequence that is no list or tuple: an array, say.
fn other_size(v: &Bound<'_, PyAny>, depth: usize, bytes: &mut usize) -> PyResult<()> {
    if let Ok(b) = PyUntypedBuffer::get(v)
        && b.format().to_bytes() != b"O"
    {
        *bytes = bytes.saturating_add(b.len_bytes());
        return Ok(());
    }
    // Item by item, each of which adds to `bytes`, so not many.
    for i in 0..v.len()? {
        if *bytes >= BLOCK_BYTES {
            break;
        }
        size(&v.get_item(i)?, depth + 1, bytes)?;
    }
    Ok(())
}

/// One column of a dict of columns.
enum Col<'py> {
    List(Bound<'py, PyList>),
    /// A buffer of numbers, and the object that gave it, whose items are
    /// read one by one for a type the buffer path does not take.
    Nums(Nums, Bound<'py, PyAny>),
}

impl Col<'_> {
    fn len(&self) -> usize {
        match self {
            Col::List(l) => l.len(),
            Col::Nums(n, _) => n.len(),
        }
    }
}

/// `o`, the values of column `name`, as a list: itself when it is one.
fn column<'py>(name: &str, o: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyList>> {
    if !o.is_instance_of::<PyList>() {
        ordered("a sequence", o).map_err(|b| usage(format!("column `{name}`: {}", b.msg())))?;
        // SAFETY: GIL held (`o` is bound).
        if unsafe { pyo3::ffi::PySequence_Check(o.as_ptr()) } == 0 {
            return iterated(name, o);
        }
    }
    list(o)
}

/// The values that iterating over `o`, which does not hold them itself, gives
/// for column `name`: each as it is then.
fn iterated<'py>(name: &str, o: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyList>> {
    let mut keeper = Keeper::new(o.py());
    let l = PyList::empty(o.py());
    for v in o.try_iter()? {
        // The iterator may be slow, or not end.
        check(o.py())?;
        let v = v?;
        let ty = v.get_type();
        let v = keeper.deep(v)?.ok_or_else(|| {
            usage(format!(
                "column `{name}`, row {}: a value of {ty} from an iterator cannot be copied, and \
                 the iterator may change it: pass a list of the values",
                l.len()
            ))
        })?;
        l.append(v)?;
    }
    Ok(l)
}

/// `o` as a list: itself when it is one.
fn list<'py>(o: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyList>> {
    match o.cast::<PyList>() {
        Ok(l) => Ok(l.clone()),
        Err(_) => Ok(PyList::type_object(o.py()).call1((o,))?.cast_into()?),
    }
}

fn names_of(keys: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    keys.try_iter()?
        .map(|k| {
            k?.extract::<String>()
                .map_err(|_| usage("column names must be str"))
        })
        .collect()
}

/// The column names and the source of `data`; `None` when it has no rows.
fn source<'py>(
    py: Python<'py>,
    of: &Data,
    column_names: Option<Vec<String>>,
) -> PyResult<Option<(Vec<String>, Source<'py>)>> {
    let data = of.data.bind(py);
    if let Ok(d) = data.cast::<PyDict>() {
        if column_names.is_some() {
            return Err(usage("column_names is only for rows of tuples"));
        }
        let names = names_of(d.keys().as_any())?;
        let cols = d
            .values()
            .iter()
            .zip(&names)
            .map(|(c, name)| match Nums::of(&c) {
                Some(n) => Ok(Col::Nums(n, c)),
                None => Ok(Col::List(column(name, &c)?)),
            })
            .collect::<PyResult<Vec<_>>>()?;
        let n = cols.first().map_or(0, |c| c.len());
        for (name, c) in names.iter().zip(&cols) {
            if c.len() != n {
                return Err(usage(format!(
                    "column `{name}` has length {}, but `{}` has length {n}",
                    c.len(),
                    names[0]
                )));
            }
        }
        return Ok((n > 0).then_some((names, Source::Columns(cols, n))));
    }
    if data.cast::<PyMapping>().is_ok() {
        return Err(usage(format!(
            "expected rows or a dict of columns, got {}",
            data.get_type()
        )));
    }
    let rows = Rows::new(of, py)?;
    let Some(first) = rows.first() else {
        return Ok(None);
    };
    if let Ok(d) = first.cast::<PyDict>() {
        if column_names.is_some() {
            return Err(usage("column_names is only for rows of tuples"));
        }
        let names = names_of(d.keys().as_any())?;
        let keys = names.iter().map(|k| PyString::new(py, k)).collect();
        return Ok(Some((names, Source::Dicts(rows, keys))));
    }
    let names = column_names.ok_or_else(|| {
        usage("column_names is required for rows of tuples; or pass dicts, or a dict of columns")
    })?;
    Ok(Some((names, Source::Rows(rows))))
}

/// `name` in backticks, escaped.
fn quote(name: &str) -> String {
    format!("`{}`", name.replace('\\', "\\\\").replace('`', "\\`"))
}

/// `table`, or `db.table` split on the first dot, quoted.
fn quote_table(table: &str) -> String {
    match table.split_once('.') {
        Some((db, t)) => format!("{}.{}", quote(db), quote(t)),
        None => quote(table),
    }
}

fn insert_sql(table: &str, names: &[String]) -> String {
    let cols = names
        .iter()
        .map(|n| quote(n))
        .collect::<Vec<_>>()
        .join(", ");
    format!("INSERT INTO {} ({cols}) VALUES", quote_table(table))
}

/// Why the rows of a block could not be read.
enum Fail {
    /// A value that does not fit its column: a message naming them, and
    /// the Python error that said so.
    Value(String, Option<PyErr>),
    /// The data source failed.
    Source(PyErr),
}

/// The server's insert header, and for each of its columns the index of
/// the data column that feeds it; how the server reads JSON.
struct Header {
    schema: Vec<ColumnHeader>,
    at: Vec<usize>,
    rules: Rules,
}

/// Inserts `data` into `table` on the connection `lease` gives, taken only
/// once there is something to send; the number of rows.
pub fn insert(
    py: Python<'_>,
    lease: impl FnOnce() -> PyResult<Lease>,
    o: QueryOpts,
    table: &str,
    data: &Data,
    column_names: Option<Vec<String>>,
) -> PyResult<usize> {
    let Some((names, mut src)) = source(py, data, column_names)? else {
        return Ok(0);
    };
    let width = names.len();
    let mut cx = None;
    let fill = |h: &Header, cols: &mut [AnyColumn], start: usize| {
        let cx = match &mut cx {
            Some(cx) => cx,
            None => cx.insert(Cx::new(py, h.rules.clone()).map_err(Fail::Source)?),
        };
        let mut row = start;
        while !full(row - start, cols)
            && fill_row(py, &mut src, row, width, &h.at, &h.schema, cols, cx)?
        {
            row += 1;
        }
        Ok(row - start)
    };
    let lease = || lease().map_err(|e| data.no_connection(py, e));
    send(py, lease, o, table, &names, fill)
}

/// Arrow data to insert, read up to its first row before the insert takes a
/// connection: no rows, no insert.
pub struct ArrowData {
    names: Vec<String>,
    /// The first batch with rows.
    first: RecordBatch,
    rest: Batches,
    /// For data from pandas: see [`from_arrow::append`].
    nan: bool,
}

impl ArrowData {
    /// Of an object with `__arrow_c_stream__` or `__arrow_c_array__`; `None`
    /// when it has no rows.
    pub fn read(data: &Bound<'_, PyAny>, nan: bool) -> PyResult<Option<ArrowData>> {
        let object: Option<String> = data
            .py()
            .import("chconn._arrow")?
            .call_method1("object_column", (data,))?
            .extract()?;
        if let Some(name) = object {
            return Err(usage(format!(
                "column `{name}`: a polars Object column has no Arrow form, only the addresses \
                 of its Python objects; cast it, or insert its values as rows"
            )));
        }
        let (names, mut rest) = arrow_source(data)?;
        while let Some(b) = rest.next().transpose()? {
            check(data.py())?;
            if b.num_rows() > 0 {
                return Ok(Some(ArrowData {
                    names,
                    first: b,
                    rest,
                    nan,
                }));
            }
        }
        Ok(None)
    }

    /// Of a pandas or polars DataFrame.
    pub fn of_df(df: &Bound<'_, PyAny>) -> PyResult<Option<ArrowData>> {
        let r = df
            .py()
            .import("chconn._arrow")?
            .call_method1("from_df", (df,))?;
        if r.is_none() {
            return Err(usage(format!(
                "expected a pandas or polars DataFrame, got {}",
                df.get_type()
            )));
        }
        let (data, pandas): (Bound<'_, PyAny>, bool) = r.extract()?;
        ArrowData::read(&data, pandas)
    }
}

/// Inserts `data` into `table`; the number of rows.
pub fn insert_arrow(
    py: Python<'_>,
    lease: impl FnOnce() -> PyResult<Lease>,
    o: QueryOpts,
    table: &str,
    data: ArrowData,
) -> PyResult<usize> {
    let ArrowData {
        names,
        first: mut batch,
        rest: mut batches,
        nan,
    } = data;
    let mut off = 0;
    let mut ended = false;
    let mut opts = None;
    let fill = |h: &Header, cols: &mut [AnyColumn], start: usize| {
        let o = opts.get_or_insert_with(|| Opts::new(nan, h.rules.clone()));
        let mut rows = 0;
        // Rows to take before the block's size is looked at again: a few
        // first, then as many as its size so far says fit.
        let mut step = 256;
        let mut room = BLOCK_BYTES;
        while rows < BLOCK_ROWS && !ended {
            if off == batch.num_rows() {
                check(py).map_err(Fail::Source)?;
                // The producer may need the GIL: read on this thread.
                match batches.next() {
                    Some(b) => {
                        batch = b.map_err(Fail::Source)?;
                        off = 0;
                    }
                    None => ended = true,
                }
                continue;
            }
            let mut k = (BLOCK_ROWS - rows).min(batch.num_rows() - off).min(step);
            // The rows ahead may be longer than those before.
            let ahead = |k| -> usize {
                let sizes = batch.columns().iter();
                sizes.map(|c| from_arrow::size(c, off, k)).sum()
            };
            while k > 1 && ahead(k) > room {
                k /= 2;
            }
            for (c, &i) in h.at.iter().enumerate() {
                let name = &h.schema[c].name;
                from_arrow::append(&mut cols[c], &h.schema[c].ty, batch.column(i), off, k, o)
                    .map_err(|b| {
                        let at = match b.row {
                            Some(r) => format!("column `{name}`, row {}", start + rows + r),
                            None => format!("column `{name}`"),
                        };
                        match b.py.map(|b| *b) {
                            Some(Bad::Raise(e)) => {
                                note(py, &e, at);
                                Fail::Source(e)
                            }
                            Some(Bad::Value(_, cause)) => {
                                Fail::Value(format!("{at}: {}", b.msg), cause)
                            }
                            None => Fail::Value(format!("{at}: {}", b.msg), None),
                        }
                    })?;
            }
            off += k;
            rows += k;
            let bytes: usize = cols.iter().map(Column::encoded_len).sum();
            if bytes >= BLOCK_BYTES {
                break;
            }
            room = BLOCK_BYTES - bytes;
            step = (room / (bytes / rows).max(1)).max(1);
        }
        Ok(rows)
    };
    send(py, lease, o, table, &names, fill)
}

type Batches = Box<dyn Iterator<Item = PyResult<RecordBatch>> + Send>;

/// The column names of Arrow data of type `dt`, a struct.
fn struct_names(dt: &DataType) -> PyResult<Vec<String>> {
    match dt {
        DataType::Struct(fields) => Ok(fields.iter().map(|f| f.name().clone()).collect()),
        _ => Err(usage(format!(
            "Arrow data must be a table or record batch, not {dt}"
        ))),
    }
}

/// The struct array `a`, whose first row is row `start` of the data, as a
/// batch; a null row has no values to insert.
fn batch(a: StructArray, start: usize) -> PyResult<RecordBatch> {
    if a.null_count() > 0
        && let Some(i) = (0..a.len()).find(|&i| a.is_null(i))
    {
        return Err(usage(format!("row {}: NULL, not a struct", start + i)));
    }
    Ok(a.into())
}

/// The column names and the batches of Arrow data `data`.
fn arrow_source(data: &Bound<'_, PyAny>) -> PyResult<(Vec<String>, Batches)> {
    if data.hasattr("__arrow_c_stream__")? {
        let capsule = data.call_method0("__arrow_c_stream__")?;
        let capsule = capsule.cast::<PyCapsule>()?;
        let ptr = capsule.pointer_checked(Some(c"arrow_array_stream"))?;
        // SAFETY: the capsule holds a stream; `from_raw` moves it out and
        // leaves it released, so the capsule's destructor does nothing.
        let mut stream = unsafe { FFI_ArrowArrayStream::from_raw(ptr.as_ptr().cast()) };
        if stream.get_next().is_none() {
            return Err(usage("the Arrow stream has no get_next"));
        }
        // Kept to name the column of an error.
        let mut schema = FFI_ArrowSchema::empty();
        if let Some(get) = stream.get_schema() {
            // SAFETY: the stream's own callback, on the stream; it may be
            // called more than once, and leaves the schema empty on failure.
            unsafe { get(&raw mut stream, &raw mut schema) };
        }
        not_too_deep(&schema)?;
        let reader =
            ArrayStreamReader::try_new(stream).map_err(|e| source_err(data, &schema, e))?;
        let names = struct_names(reader.field().data_type())?;
        let mut rows = 0;
        let data = data.clone().unbind();
        let batches = reader.map(move |a| {
            let a = a.map_err(|e| Python::attach(|py| source_err(data.bind(py), &schema, e)))?;
            let start = rows;
            rows += a.len();
            batch(a.as_struct().clone(), start)
        });
        return Ok((names, Box::new(batches)));
    }
    if data.hasattr("__arrow_c_array__")? {
        let pair = data.call_method0("__arrow_c_array__")?;
        let (schema, array): (Bound<'_, PyCapsule>, Bound<'_, PyCapsule>) = pair.extract()?;
        let sp = schema.pointer_checked(Some(c"arrow_schema"))?;
        let ap = array.pointer_checked(Some(c"arrow_array"))?;
        // SAFETY: the capsules hold a schema and an array. The schema is
        // borrowed (its capsule frees it); the array is moved out and left
        // released.
        let (schema, array) = unsafe {
            (
                &*sp.as_ptr().cast::<FFI_ArrowSchema>(),
                FFI_ArrowArray::from_raw(ap.as_ptr().cast()),
            )
        };
        not_too_deep(schema)?;
        // SAFETY: the array is of the schema, as the capsules' producer says.
        let data = unsafe { from_ffi(array, schema) }.map_err(|e| source_err(data, schema, e))?;
        let names = struct_names(data.data_type())?;
        let batch = batch(StructArray::from(data), 0)?;
        return Ok((names, Box::new(std::iter::once(Ok(batch)))));
    }
    Err(usage(format!(
        "expected Arrow data (an object with __arrow_c_stream__ or __arrow_c_array__), got {}",
        data.get_type()
    )))
}

/// Whether `e`, an error reading Arrow data, is about the type `s` or one
/// inside it: one that arrow-rs does not know, or the one that `e` names.
fn refused(s: &FFI_ArrowSchema, e: &str) -> bool {
    match DataType::try_from(s) {
        Err(_) => true,
        Ok(t) => {
            e.contains(&format!("The datatype \"{t}\""))
                || s.children().chain(s.dictionary()).any(|s| refused(s, e))
        }
    }
}

/// The deepest nesting of an Arrow type taken: arrow-rs reads, slices and
/// frees nested types by recursion, over 2 KB of stack a level.
const MAX_ARROW_DEPTH: usize = 100;

/// Refuses Arrow data whose type `schema` nests a column, or its own
/// dictionary, deeper than [`MAX_ARROW_DEPTH`], before anything reads it by
/// recursion.
fn not_too_deep(schema: &FFI_ArrowSchema) -> PyResult<()> {
    let columns = schema.children().map(|s| (s, true));
    for (top, is_column) in columns.chain(schema.dictionary().map(|s| (s, false))) {
        let mut open = vec![(top, 0)];
        while let Some((s, depth)) = open.pop() {
            if depth > MAX_ARROW_DEPTH {
                let at = match is_column {
                    true => format!("column `{}`: ", top.name().unwrap_or_default()),
                    false => String::new(),
                };
                return Err(usage(format!(
                    "{at}an Arrow type nested deeper than {MAX_ARROW_DEPTH}"
                )));
            }
            open.extend(s.children().chain(s.dictionary()).map(|s| (s, depth + 1)));
        }
    }
    Ok(())
}

/// An error from the Arrow data's producer, or reading what it gave: a
/// chconn stream's own exception (a `KeyboardInterrupt`, say), else one
/// carrying its text and the column of `schema` it is about, if of one.
fn source_err(data: &Bound<'_, PyAny>, schema: &FFI_ArrowSchema, e: ArrowError) -> PyErr {
    if let Some(own) = data
        .cast::<ArrowStream>()
        .ok()
        .and_then(|s| s.get().take_error())
    {
        return PyErr::from_value(own.into_bound(data.py()).into_any());
    }
    let e = e.to_string();
    let at = match schema.children().find(|s| refused(s, &e)) {
        Some(s) => format!("column `{}`: ", s.name().unwrap_or_default()),
        None => String::new(),
    };
    err(
        data.py(),
        "Error",
        format!("reading the Arrow data failed: {at}{e}"),
    )
}

/// Inserts into `table` the columns `names`, whose blocks `fill` appends to
/// the columns given, from the row given; it returns the rows it added, 0
/// at the end.
fn send<F>(
    py: Python<'_>,
    lease: impl FnOnce() -> PyResult<Lease>,
    o: QueryOpts,
    table: &str,
    names: &[String],
    fill: F,
) -> PyResult<usize>
where
    F: FnMut(&Header, &mut [AnyColumn], usize) -> Result<usize, Fail>,
{
    let sql = insert_sql(table, names);
    let mut conn = lease()?;
    let r = run(py, &mut conn, &sql, o, names, fill);
    if r.is_err() {
        // The insert may have stopped part-way: cancel it now, before the
        // connection returns to the pool.
        rt().spawn(settle(conn));
    }
    r
}

/// An error opening the insert; a column the table lacks is a `SchemaError`.
fn open_err(e: Error) -> PyErr {
    match e {
        // NO_SUCH_COLUMN_IN_TABLE
        Error::Server(s) if s.code == 16 => {
            Python::attach(|py| err(py, "SchemaError", s.message.clone()))
        }
        e => to_py(e),
    }
}

/// Whether `f` holds for `ty` or a type anywhere inside it.
fn any(ty: &ChType, f: &impl Fn(&ChType) -> bool) -> bool {
    let ty = &*resolved(ty);
    f(ty)
        || match ty {
            ChType::Nullable(t) | ChType::Array(t) | ChType::LowCardinality(t) => any(t, f),
            ChType::Map(k, v) => any(k, f) || any(v, f),
            ChType::Tuple(elems) => elems.iter().any(|(_, t)| any(t, f)),
            ChType::Variant(members) => members.iter().any(|t| any(t, f)),
            ChType::Json(p) => p.typed_paths.iter().any(|(_, t)| any(t, f)),
            _ => false,
        }
}

/// Whether `ty` has a JSON type inside with a `SKIP REGEXP`.
fn has_skip_regexp(ty: &ChType) -> bool {
    any(
        ty,
        &|t| matches!(t, ChType::Json(p) if !p.skip_regexp.is_empty()),
    )
}

/// Whether `ty` has a JSON type with a typed path of a type that holds a
/// DateTime64, which JSON text may give as a number.
fn has_dt64_path(ty: &ChType) -> bool {
    any(ty, &|t| {
        matches!(t, ChType::Json(_)) && any(t, &|t| matches!(t, ChType::DateTime64(..)))
    })
}

/// The text of the first column of the first row of `sql`, run with those
/// of the insert's settings that decide its other settings' values, and
/// `name`: none of its limits. `None` when it has no rows.
async fn first_text(
    conn: &mut Conn,
    o: &QueryOpts,
    name: &str,
    sql: &str,
) -> Result<Option<String>, Error> {
    let mut q = conn.query(sql);
    for (k, v) in &o.settings {
        if [name, "compatibility", "profile"].contains(&k.as_str()) {
            q = q.setting(k, v);
        }
    }
    if let Some(t) = o.timeout {
        q = q.timeout(t);
    }
    let mut s = q.select_any().await?;
    let mut out = None;
    while s.next().await? {
        if let Some(AnyColumn::Str(c)) = s.columns().first()
            && out.is_none()
            && c.len() > 0
        {
            out = Some(String::from_utf8_lossy(c.get(0)).into_owned());
        }
    }
    Ok(out)
}

/// The server's value of the setting `name`, with the insert's settings;
/// `None` when it has no such setting.
async fn setting(conn: &mut Conn, o: &QueryOpts, name: &str) -> Result<Option<String>, Error> {
    let sql = format!("SELECT value FROM system.settings WHERE name = '{name}'");
    first_text(conn, o, name, &sql).await
}

/// Whether the server, with the insert's settings, skips a JSON path that
/// a `SKIP REGEXP` matches anywhere in it (`true`) or only as a whole. A
/// server without the setting (before 26.1) matches the whole path.
async fn partial_match(conn: &mut Conn, o: &QueryOpts) -> Result<bool, Error> {
    let name = "type_json_use_partial_match_to_skip_paths_by_regexp";
    Ok(setting(conn, o, name).await?.is_some_and(|v| v != "0"))
}

/// How the server, with the insert's settings, reads a JSON integer at a
/// DateTime64 path: as the setting `input_format_read_datetime_number_as_raw_value`
/// says (26.8 on); before it, as seconds up to 24.8 and as ticks from 25.8.
async fn dt64_int(conn: &mut Conn, o: &QueryOpts) -> Result<Dt64Int, Error> {
    use Dt64Int as D;
    let name = "input_format_read_datetime_number_as_raw_value";
    if let Some(v) = setting(conn, o, name).await? {
        return Ok(if v == "0" { D::Seconds } else { D::Ticks });
    }
    let version = first_text(conn, o, "", "SELECT version()")
        .await?
        .unwrap_or_default();
    let mut n = version.split('.').map(|x| x.parse::<u32>().unwrap_or(0));
    let at = (n.next().unwrap_or(0), n.next().unwrap_or(0));
    Ok(if at <= (24, 8) {
        D::Seconds
    } else if at >= (25, 8) {
        D::Ticks
    } else {
        D::Unknown
    })
}

/// Whether `ty` has a LowCardinality column inside whose values are neither
/// `String` nor `Nullable(String)`, which only go as plain values.
fn needs_plain(ty: &ChType) -> bool {
    match &*resolved(ty) {
        ChType::LowCardinality(t) => {
            !matches!(&**t, ChType::String)
                && !matches!(&**t, ChType::Nullable(s) if **s == ChType::String)
        }
        ChType::Nullable(t) | ChType::Array(t) => needs_plain(t),
        ChType::Map(k, v) => needs_plain(k) || needs_plain(v),
        ChType::Tuple(elems) => elems.iter().any(|(_, t)| needs_plain(t)),
        ChType::Variant(members) => members.iter().any(needs_plain),
        ChType::Json(p) => p.typed_paths.iter().any(|(_, t)| needs_plain(t)),
        _ => false,
    }
}

fn run<F>(
    py: Python<'_>,
    conn: &mut Conn,
    sql: &str,
    mut o: QueryOpts,
    names: &[String],
    mut fill: F,
) -> PyResult<usize>
where
    F: FnMut(&Header, &mut [AnyColumn], usize) -> Result<usize, Fail>,
{
    let zone = match conn.server().timezone.as_str() {
        "" => "UTC".to_string(),
        z => z.to_string(),
    };
    let mut ins =
        block_on_interruptible(py, o.apply(conn.query(sql)).insert())?.map_err(open_err)?;
    let plain = ins.schema().iter().any(|h| needs_plain(&h.ty));
    let regexp = ins.schema().iter().any(|h| has_skip_regexp(&h.ty));
    let dt64 = ins.schema().iter().any(|h| has_dt64_path(&h.ty));
    // Read only for the types that need them.
    let mut rules = Rules {
        regexp_search: true,
        dt64_int: Dt64Int::Unknown,
        zone,
    };
    if plain || regexp || dt64 {
        // Cancel this one, and ask again for plain values or after reading
        // how the server reads JSON text.
        drop(ins);
        block_on_interruptible(py, conn.settle())?.map_err(to_py)?;
        if regexp {
            rules.regexp_search =
                block_on_interruptible(py, partial_match(conn, &o))?.map_err(to_py)?;
        }
        if dt64 {
            rules.dt64_int = block_on_interruptible(py, dt64_int(conn, &o))?.map_err(to_py)?;
        }
        if plain {
            o.settings.retain(|(k, _)| k != LC_NATIVE);
            o.settings.push((LC_NATIVE.into(), "0".into()));
        }
        ins = block_on_interruptible(py, o.apply(conn.query(sql)).insert())?.map_err(open_err)?;
    }
    let schema = ins.schema().to_vec();
    // The value index of each header column.
    let mut at = Vec::with_capacity(schema.len());
    for h in &schema {
        supported(&h.name, &h.ty).map_err(to_py)?;
        let i = names.iter().position(|n| *n == h.name).ok_or_else(|| {
            Python::attach(|py| {
                err(
                    py,
                    "SchemaError",
                    format!(
                        "the server asks for column `{}`, which the data lacks",
                        h.name
                    ),
                )
            })
        })?;
        at.push(i);
    }
    let mut cols = schema
        .iter()
        .map(|h| AnyColumn::for_type(&h.ty))
        .collect::<Result<Vec<_>, _>>()
        .map_err(to_py)?;
    let h = Header { schema, at, rules };
    let mut start = 0;
    let mut block = 1;
    loop {
        let rows = match fill(&h, &mut cols, start) {
            Ok(0) => break,
            Ok(rows) => rows,
            Err(Fail::Value(m, cause)) => {
                let e = usage(in_block(m, block, start));
                e.set_cause(py, cause);
                return Err(e);
            }
            Err(Fail::Source(e)) => {
                if start > 0 {
                    note(
                        py,
                        &e,
                        in_block("reading the data failed".into(), block, start),
                    );
                }
                return Err(e);
            }
        };
        let row = start + rows;
        let sent = check(py)
            .and_then(|()| block_on_interruptible(py, ins.write(&cols)))
            .and_then(|r| r.map_err(to_py));
        if let Err(e) = sent {
            if start > 0 {
                let msg = format!("block {block} (rows {start}..{row}) failed");
                note(py, &e, in_block(msg, block, start));
            }
            return Err(e);
        }
        cols.iter_mut().for_each(Column::clear);
        start = row;
        block += 1;
    }
    let n = start;
    let done = block_on_interruptible(py, ins.finish()).and_then(|r| r.map_err(to_py));
    if let Err(e) = done {
        let msg = format!(
            "the insert failed at its end; it is not atomic: the {n} rows sent may be stored"
        );
        note(py, &e, msg);
        return Err(e);
    }
    Ok(n)
}

/// Adds `msg` to `e`'s notes.
fn note(py: Python<'_>, e: &PyErr, msg: String) {
    let _ = e.value(py).call_method1("add_note", (msg,));
}

/// `msg`, saying which block it is about once earlier blocks were sent.
fn in_block(msg: String, block: usize, start: usize) -> String {
    if start == 0 {
        return msg;
    }
    format!(
        "{msg} (block {block}); the insert is not atomic: the {start} rows of earlier blocks \
         were sent and may be stored"
    )
}

/// Whether a block of `rows` rows in `cols` is to be sent as it is.
fn full(rows: usize, cols: &[AnyColumn]) -> bool {
    rows >= BLOCK_ROWS || cols.iter().map(Column::encoded_len).sum::<usize>() >= BLOCK_BYTES
}

/// A value of column `name`, row `row` that was not taken.
fn fail(py: Python<'_>, b: Bad, name: &str, row: usize) -> Fail {
    let at = format!("column `{name}`, row {row}");
    match b {
        Bad::Value(m, cause) => Fail::Value(format!("{at}: {m}"), cause),
        Bad::Raise(e) => {
            note(py, &e, at);
            Fail::Source(e)
        }
    }
}

/// Appends row `row` of `src` to `cols`, `false` when it has no more; on
/// failure, why, naming the column and row.
#[allow(clippy::too_many_arguments)]
fn fill_row(
    py: Python<'_>,
    src: &mut Source<'_>,
    row: usize,
    width: usize,
    at: &[usize],
    schema: &[chconn::ColumnHeader],
    cols: &mut [AnyColumn],
    cx: &mut Cx,
) -> Result<bool, Fail> {
    let e = |e: PyErr| Fail::Source(e);
    let msg = |m: String| Fail::Value(m, None);
    let one = |c: usize, v: &Bound<'_, PyAny>, cols: &mut [AnyColumn], cx: &mut Cx| {
        let h = &schema[c];
        push(&mut cols[c], &h.ty, v, cx).map_err(|b| fail(py, b, &h.name, row))
    };
    match src {
        Source::Columns(_, n) if row >= *n => return Ok(false),
        Source::Columns(src, _) => {
            for (c, &i) in at.iter().enumerate() {
                let v = match &src[i] {
                    Col::Nums(n, _) if n.masked(row) => Ok(py.None().into_bound(py)),
                    Col::Nums(n, _) if n.fits(&schema[c].ty) => {
                        let h = &schema[c];
                        n.push(&mut cols[c], &h.ty, row)
                            .map_err(|b| fail(py, b, &h.name, row))?;
                        continue;
                    }
                    Col::Nums(_, o) => o.get_item(row),
                    Col::List(l) => l.get_item(row),
                };
                one(c, &v.map_err(e)?, cols, cx)?;
            }
        }
        Source::Rows(rows) => {
            let Some(r) = rows.next(row, cx).map_err(e)? else {
                return Ok(false);
            };
            let r = match r.cast_into::<PyTuple>() {
                Ok(t) => t,
                Err(r) => {
                    let r = r.into_inner();
                    if r.is_instance_of::<PyString>() || r.is_instance_of::<PyDict>() {
                        return Err(msg(format!(
                            "row {row}: expected a tuple, got {}",
                            r.get_type()
                        )));
                    }
                    if let Ok(l) = r.cast_exact::<PyList>() {
                        l.to_tuple()
                    } else {
                        if !r.is_instance_of::<PyList>() {
                            ordered("a tuple", &r)
                                .map_err(|b| msg(format!("row {row}: {}", b.msg())))?;
                        }
                        r.try_iter().and_then(tuple_of).map_err(e)?
                    }
                }
            };
            if r.len() != width {
                return Err(msg(format!(
                    "row {row}: {} values for {width} columns",
                    r.len()
                )));
            }
            for (c, &i) in at.iter().enumerate() {
                one(c, &r.get_item(i).map_err(e)?, cols, cx)?;
            }
        }
        Source::Dicts(rows, keys) => {
            let Some(r) = rows.next(row, cx).map_err(e)? else {
                return Ok(false);
            };
            let d = r
                .cast::<PyDict>()
                .map_err(|_| msg(format!("row {row}: expected a dict, got {}", r.get_type())))?;
            if d.len() != width {
                for k in d.keys() {
                    let mut known = false;
                    for n in keys.iter() {
                        known = known || n.as_any().eq(&k).map_err(e)?;
                    }
                    if !known {
                        let k = k.str().map_err(e)?;
                        return Err(msg(format!("row {row} has key {k}, which row 0 lacks")));
                    }
                }
            }
            for (c, &i) in at.iter().enumerate() {
                let v = d.get_item(&keys[i]).map_err(e)?.ok_or_else(|| {
                    msg(format!(
                        "row {row} lacks key '{}', which row 0 has",
                        keys[i]
                    ))
                })?;
                one(c, &v, cols, cx)?;
            }
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quotes_names_and_splits_the_database() {
        assert_eq!(
            insert_sql("db.t.x", &["a`b".into(), "c\\".into()]),
            "INSERT INTO `db`.`t.x` (`a\\`b`, `c\\\\`) VALUES"
        );
        assert_eq!(quote_table("t"), "`t`");
    }

    #[test]
    fn blocks_end_at_65536_rows_or_16_mib() {
        let mut cols = vec![AnyColumn::Str(chconn::codec::column::Str::new())];
        assert!(!full(BLOCK_ROWS - 1, &cols) && full(BLOCK_ROWS, &cols));
        let mib = vec![b'x'; 1 << 20];
        for _ in 0..15 {
            if let AnyColumn::Str(s) = &mut cols[0] {
                s.push(&mib);
            }
        }
        assert!(!full(15, &cols));
        if let AnyColumn::Str(s) = &mut cols[0] {
            s.push(&mib);
        }
        assert!(full(16, &cols));
    }

    #[test]
    fn only_string_lowcardinality_goes_encoded() {
        for (t, plain) in [
            ("LowCardinality(String)", false),
            ("Array(LowCardinality(Nullable(String)))", false),
            ("LowCardinality(FixedString(2))", true),
            ("Nullable(LowCardinality(Nullable(FixedString(2))))", true),
            (
                "Map(LowCardinality(String), Tuple(UInt8, LowCardinality(FixedString(1))))",
                true,
            ),
            ("String", false),
            ("Variant(LowCardinality(FixedString(2)), UInt8)", true),
            ("JSON(a LowCardinality(FixedString(2)))", true),
            (
                "SimpleAggregateFunction(any, LowCardinality(String))",
                false,
            ),
        ] {
            let ty = chconn::codec::types::parse(t).unwrap();
            assert_eq!(needs_plain(&ty), plain, "{t}");
        }
    }

    #[test]
    fn names_the_block_only_after_the_first() {
        assert_eq!(in_block("m".into(), 1, 0), "m");
        let m = in_block("m".into(), 2, 65_536);
        assert!(
            m.contains("block 2") && m.contains("65536 rows") && m.contains("may"),
            "{m}"
        );
    }
}
