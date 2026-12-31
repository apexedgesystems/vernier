//! CSV loading and validation for benchmark results.
//!
//! Handles all CSV variants produced by the benchmarking framework:
//! - Old-format (no stable/cvThreshold columns, has metadata columns)
//! - New-format (with stable/cvThreshold)
//! - GPU-extended (extra GPU columns; CPU rows may be shorter than header)
//!
//! Uses manual field extraction (not serde Deserialize) so that rows shorter
//! than the header are handled gracefully -- missing trailing columns get defaults.
//!
//! Every row needs a test name that is not empty or only whitespace: the name
//! is the row's identity, kept exactly as written, never trimmed.
//!
//! A caller that computes from or presents a numeric column states how it
//! needs the column (`Need`) and loads with `load_csv_strict`: a row that
//! falls short is an error naming the file, line, test, column and value,
//! rather than a default or a NaN that looks like a measurement. A row whose
//! every timing cell is empty, as a run under Nsight Compute leaves it, says
//! so.

use std::collections::HashMap;
use std::path::Path;
use std::str::FromStr;

use super::{cannot, Error};

/* ----------------------------- BenchRow ----------------------------- */

/// One row from a benchmark results CSV.
///
/// Fields match the core columns emitted by PerfCsv.hpp. The columns `bench
/// summary` shows where a file gives them (`cycles`, `repeats`, `wallP10`,
/// `wallP90`, `stable`, `cvThreshold`) are None where the row holds no number
/// of the column's kind; any other numeric column reads 0 there.
#[derive(Debug, Clone)]
pub struct BenchRow {
    pub test: String,
    pub cycles: Option<u32>,
    pub repeats: Option<u32>,
    pub warmup: u32,
    pub threads: u32,
    pub msg_bytes: u32,
    pub wall_median: f64,
    pub wall_p10: Option<f64>,
    pub wall_p90: Option<f64>,
    pub wall_p99: f64,
    pub wall_p999: f64,
    pub wall_min: f64,
    pub wall_max: f64,
    pub wall_mean: f64,
    pub wall_stddev: f64,
    pub wall_cv: f64,
    pub calls_per_second: f64,
    pub stable: Option<u8>,
    pub cv_threshold: Option<f64>,
}

/* ----------------------------- Need ----------------------------- */

/// How a caller needs one numeric column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Need {
    /// Every row holds a finite number in the column; the header must have it.
    Required,
    /// A row may leave the column out: the header lacks it, the row ends
    /// before it, or the field is empty. A value a row does give must be a
    /// finite number of the column's kind.
    IfPresent,
}

/* ----------------------------- Helpers ----------------------------- */

/// Build a column-name-to-index map from the CSV header. A name the header
/// gives more than once is the error: a reader could not tell which of its
/// columns holds the values.
fn header_map(headers: &csv::StringRecord) -> Result<HashMap<String, usize>, String> {
    let mut map = HashMap::new();
    for (i, name) in headers.iter().enumerate() {
        if map.insert(name.to_string(), i).is_some() {
            return Err(name.to_string());
        }
    }
    Ok(map)
}

/// Get a string field from a record by header name. Returns "" if missing.
fn get_str<'a>(
    record: &'a csv::StringRecord,
    hmap: &HashMap<String, usize>,
    name: &str,
) -> &'a str {
    hmap.get(name).and_then(|&i| record.get(i)).unwrap_or("")
}

/// A kind of number a column holds.
trait Number: FromStr + Copy {
    /// What a message calls a value of this kind.
    const KIND: &'static str;

    /// Whether a parsed value can stand for a measurement: NaN and the
    /// infinities parse as `f64` but cannot.
    fn usable(self) -> bool {
        true
    }
}

impl Number for f64 {
    const KIND: &'static str = "a number";

    fn usable(self) -> bool {
        self.is_finite()
    }
}

impl Number for u32 {
    const KIND: &'static str = "a whole number from 0 to 4294967295";
}

impl Number for u8 {
    const KIND: &'static str = "a whole number from 0 to 255";
}

/// What one row holds in one numeric column.
#[derive(Debug, Clone, Copy)]
enum Found<'a> {
    /// A finite number of the column's kind.
    Value,
    /// The header has no such column.
    NoColumn,
    /// The row ends before the column, after this many fields.
    CutOff(usize),
    /// The field is empty.
    Empty,
    /// Text that is not a number of the column's kind, and that kind.
    NotANumber(&'a str, &'static str),
    /// Text that parses to NaN or an infinity.
    NotFinite(&'a str),
}

/// One record's numeric fields, read by column name. Each read notes what the
/// row held, so a caller's needs can be checked once the row is parsed.
struct Fields<'a> {
    record: &'a csv::StringRecord,
    hmap: &'a HashMap<String, usize>,
    found: Vec<(&'static str, Found<'a>)>,
}

impl<'a> Fields<'a> {
    /// The column read as `T`: None where the row holds no number of that
    /// kind, and a NaN or infinity as read.
    fn optional<T: Number>(&mut self, name: &'static str) -> Option<T> {
        let record: &'a csv::StringRecord = self.record;
        let (found, value) = match self.hmap.get(name) {
            None => (Found::NoColumn, None),
            Some(&i) => match record.get(i) {
                None => (Found::CutOff(record.len()), None),
                Some("") => (Found::Empty, None),
                Some(text) => match text.parse::<T>() {
                    Ok(value) if value.usable() => (Found::Value, Some(value)),
                    Ok(value) => (Found::NotFinite(text), Some(value)),
                    Err(_) => (Found::NotANumber(text, T::KIND), None),
                },
            },
        };
        self.found.push((name, found));
        value
    }

    /// The column read as `optional` reads it, `default` where that is None.
    fn number<T: Number>(&mut self, name: &'static str, default: T) -> T {
        self.optional(name).unwrap_or(default)
    }
}

/// What falls short when a row holds `found` in `column` and a caller needs
/// it as `need`, or None when it does not.
fn unmet(column: &str, found: Found<'_>, need: Need, header_len: usize) -> Option<String> {
    match (found, need) {
        (Found::Value, _) => None,
        (Found::NoColumn | Found::CutOff(_) | Found::Empty, Need::IfPresent) => None,
        (Found::NoColumn, Need::Required) => Some(format!("has no {column} column")),
        (Found::CutOff(fields), Need::Required) => Some(format!(
            "has no {column} value: the row ends after {fields} of {header_len} columns"
        )),
        (Found::Empty, Need::Required) => {
            Some(format!("has no {column} value: the field is empty"))
        }
        (Found::NotANumber(text, kind), _) => {
            Some(format!("has {column} '{text}', which is not {kind}"))
        }
        (Found::NotFinite(text), _) => Some(format!(
            "has {column} '{text}', which is not a finite number"
        )),
    }
}

/// A row's timing cells, of those a `BenchRow` reads: the benchmark leaves
/// every one of them empty in a row it did not time, as it does in each row
/// of a run under Nsight Compute (ncu).
const CAPTURE_EMPTY_COLUMNS: [&str; 12] = [
    "wallMedian",
    "wallP10",
    "wallP90",
    "wallP99",
    "wallP999",
    "wallMin",
    "wallMax",
    "wallMean",
    "wallStddev",
    "wallCV",
    "callsPerSecond",
    "stable",
];

/// Whether the row has the shape the benchmark gives a row it did not time:
/// every timing cell the header names (`CAPTURE_EMPTY_COLUMNS`, at least one)
/// is empty, and every other number the row was read for (`found`) is a
/// number or a column the header lacks. The benchmark writes that shape
/// only for a run under Nsight Compute, whose instrumentation adds to what
/// host timers and CUDA events measure, whatever profiled the run and with
/// or without profile columns (ncu started by hand, without --profile,
/// writes none). A row that keeps some timing, or holds a damaged cell
/// besides, does not have it.
fn untimed(
    record: &csv::StringRecord,
    hmap: &HashMap<String, usize>,
    found: &[(&'static str, Found<'_>)],
) -> bool {
    let timing: Vec<usize> = CAPTURE_EMPTY_COLUMNS
        .iter()
        .filter_map(|column| hmap.get(*column).copied())
        .collect();
    !timing.is_empty()
        && timing.iter().all(|&i| record.get(i) == Some(""))
        && found
            .iter()
            .filter(|(name, _)| !CAPTURE_EMPTY_COLUMNS.contains(name))
            .all(|(_, held)| matches!(held, Found::Value | Found::NoColumn))
}

/// What may explain `column`'s emptiness in a row of the untimed shape
/// (`untimed`), or None when the column is no timing cell or the row does
/// not have the shape. The file cannot say what ran, so the note says what
/// the shape is like, and what to do if the run was such a run, not that
/// the row came from one.
fn capture_note(column: &str, untimed: bool) -> Option<&'static str> {
    (untimed && CAPTURE_EMPTY_COLUMNS.contains(&column)).then_some(
        "; every timing cell of the row is empty, as in a run under Nsight Compute (ncu), \
         which the benchmark does not time; if the run was under ncu, time the benchmark in a \
         run without it",
    )
}

/// Why a test name cannot identify a row, or None when it can. The name is
/// only checked: a name with spaces around it is kept, as a different test
/// from the same name without them.
fn unusable_test_name(test: &str) -> Option<String> {
    if test.is_empty() {
        Some("the row has no test name".to_string())
    } else if test.trim().is_empty() {
        Some(format!("test name {test:?} is only whitespace"))
    } else {
        None
    }
}

/// The line of @p bytes that byte @p offset is on, counting from 1, as an
/// editor counts lines: each "\r\n", lone "\r" and lone "\n" before it ends
/// one.
pub(crate) fn line_at(bytes: &[u8], offset: usize) -> u64 {
    let before = &bytes[..offset.min(bytes.len())];
    let crlf = before.windows(2).filter(|pair| pair == b"\r\n").count();
    let ends = before.iter().filter(|&&b| b == b'\r' || b == b'\n').count();
    (ends - crlf) as u64 + 1
}

/// The line a record read from @p bytes starts on. The reader's position for
/// a record is where it stood when the record before it ended, so the line
/// ends it skipped next (the LF of a CRLF, blank lines) come before the
/// record's first byte.
pub(crate) fn record_line(bytes: &[u8], position: &csv::Position) -> u64 {
    let start = position.byte() as usize;
    let skipped = bytes
        .get(start..)
        .unwrap_or_default()
        .iter()
        .take_while(|&&b| b == b'\r' || b == b'\n')
        .count();
    line_at(bytes, start + skipped)
}

/// Where a record of @p bytes, the file at @p path, is, for a message: the
/// file and, when known, the line the record starts on.
fn location(path: &Path, bytes: &[u8], record: &csv::StringRecord) -> String {
    match record.position() {
        Some(pos) => format!("{}, line {}", path.display(), record_line(bytes, pos)),
        None => path.display().to_string(),
    }
}

/// Parse a single CSV record into a BenchRow, with what each numeric column
/// held.
fn parse_row<'a>(
    record: &'a csv::StringRecord,
    hmap: &'a HashMap<String, usize>,
) -> (BenchRow, Vec<(&'static str, Found<'a>)>) {
    let mut fields = Fields {
        record,
        hmap,
        found: Vec::new(),
    };
    let row = BenchRow {
        test: get_str(record, hmap, "test").to_string(),
        cycles: fields.optional("cycles"),
        repeats: fields.optional("repeats"),
        warmup: fields.number("warmup", 0),
        threads: fields.number("threads", 0),
        msg_bytes: fields.number("msgBytes", 0),
        wall_median: fields.number("wallMedian", 0.0),
        wall_p10: fields.optional("wallP10"),
        wall_p90: fields.optional("wallP90"),
        // Absent in pre-v1.0.4 CSVs, which read them as 0.0.
        wall_p99: fields.number("wallP99", 0.0),
        wall_p999: fields.number("wallP999", 0.0),
        wall_min: fields.number("wallMin", 0.0),
        wall_max: fields.number("wallMax", 0.0),
        wall_mean: fields.number("wallMean", 0.0),
        wall_stddev: fields.number("wallStddev", 0.0),
        wall_cv: fields.number("wallCV", 0.0),
        calls_per_second: fields.number("callsPerSecond", 0.0),
        stable: fields.optional("stable"),
        cv_threshold: fields.optional("cvThreshold"),
    };
    (row, fields.found)
}

/* ----------------------------- API ----------------------------- */

/// Load benchmark rows from a CSV file.
///
/// Uses flexible mode and manual field extraction to handle all CSV variants:
/// old/new format, with/without GPU columns, short rows (CPU rows with
/// GPU-extended headers). A numeric field that is missing, empty or not a
/// number gets its default and a NaN or infinity is kept as read;
/// `load_csv_strict` refuses them in the columns a caller names. A row whose
/// test name is empty or only whitespace, and a header that names a column
/// more than once, are errors here too.
pub fn load_csv(path: &Path) -> Result<Vec<BenchRow>, Error> {
    load_csv_strict(path, &[])
}

/// Load benchmark rows, checking every row against the caller's `needs`.
///
/// A file that is not UTF-8 is an error naming the line of its first byte
/// that is not, and a header that names a column more than once an error
/// naming the column and the file. Every row, whatever the needs, must have a
/// test name that is not empty or only whitespace.
///
/// A caller that computes from or presents a numeric column cannot tell the
/// default `load_csv` gives an unreadable field, or a NaN, from a measured
/// value, so it names the column here with how it needs it. A row that falls
/// short is an error naming the file, the line the row starts on, the test,
/// the column and what the field held; an empty timing cell in a row whose
/// every timing cell is empty and whose other numbers are sound, as the
/// benchmark writes a row it did not time, adds that a run under Nsight
/// Compute leaves such a row. Every other column is read as `load_csv` reads
/// it. A line, in a message, is counted as an editor counts it: each CRLF,
/// lone CR or LF ends one, and blank lines count.
pub fn load_csv_strict(path: &Path, needs: &[(&str, Need)]) -> Result<Vec<BenchRow>, Error> {
    let bytes = std::fs::read(path).map_err(|e| csv::Error::from(cannot("read", path, e)))?;
    // Before any field is read: a byte that is not UTF-8 is named by its line.
    if let Err(e) = std::str::from_utf8(&bytes) {
        return Err(Error::Parse(format!(
            "{}, line {}: not valid UTF-8",
            path.display(),
            line_at(&bytes, e.valid_up_to())
        )));
    }
    let mut rdr = csv::ReaderBuilder::new()
        .flexible(true)
        .has_headers(true)
        .from_reader(bytes.as_slice());

    let headers = rdr.headers()?.clone();
    let hmap = header_map(&headers).map_err(|column| {
        Error::Parse(format!(
            "column '{column}' appears more than once in the header of {}",
            path.display()
        ))
    })?;

    // Validate required headers are present
    let required = ["test", "wallMedian", "wallCV", "callsPerSecond"];
    let needed = needs
        .iter()
        .filter(|(_, need)| *need == Need::Required)
        .map(|(column, _)| column);
    for &col in required.iter().chain(needed) {
        if !hmap.contains_key(col) {
            return Err(Error::Parse(format!(
                "missing required column '{}' in {}",
                col,
                path.display()
            )));
        }
    }

    let mut rows = Vec::new();
    for result in rdr.records() {
        let record = result?;
        if let Some(problem) = unusable_test_name(get_str(&record, &hmap, "test")) {
            return Err(Error::Parse(format!(
                "{}: {problem}",
                location(path, &bytes, &record)
            )));
        }
        let (row, found) = parse_row(&record, &hmap);
        for &(column, need) in needs {
            let held = found
                .iter()
                .find(|(name, _)| *name == column)
                .map(|&(_, held)| held)
                .ok_or_else(|| {
                    Error::InvalidArgs(format!("no numeric column '{column}' is read into a row"))
                })?;
            if let Some(problem) = unmet(column, held, need, headers.len()) {
                // A row of the untimed shape holds no other cause in a timing
                // cell: the needed cell itself is empty.
                let note = capture_note(column, untimed(&record, &hmap, &found));
                return Err(Error::Parse(format!(
                    "{}: test '{}' {problem}{}",
                    location(path, &bytes, &record),
                    row.test,
                    note.unwrap_or("")
                )));
            }
        }
        rows.push(row);
    }

    if rows.is_empty() {
        return Err(Error::Parse(format!("no data rows in {}", path.display())));
    }

    Ok(rows)
}

/* ----------------------------- Tests ----------------------------- */

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// @test Parses new-format CSV with stable and cvThreshold columns.
    #[test]
    fn parse_new_format() {
        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        writeln!(tmp, "test,cycles,repeats,warmup,threads,msgBytes,console,nonBlocking,minLevel,wallMedian,wallP10,wallP90,wallMin,wallMax,wallMean,wallStddev,wallCV,callsPerSecond,stable,cvThreshold").unwrap();
        writeln!(tmp, "Foo.Bar,1000,10,1,1,64,0,0,INFO,0.05,0.04,0.06,0.03,0.07,0.05,0.01,0.2,20000000,1,0.10").unwrap();
        tmp.flush().unwrap();

        let rows = load_csv(tmp.path()).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].test, "Foo.Bar");
        assert_eq!(rows[0].stable, Some(1));
        assert_eq!(rows[0].cv_threshold, Some(0.10));
    }

    /// @test Parses old-format CSV without stable/cvThreshold, which read as None.
    #[test]
    fn parse_old_format() {
        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        writeln!(tmp, "test,cycles,repeats,warmup,threads,msgBytes,console,nonBlocking,minLevel,wallMedian,wallP10,wallP90,wallMin,wallMax,wallMean,wallStddev,wallCV,callsPerSecond,timestamp,gitHash,hostname,platform").unwrap();
        writeln!(tmp, "Baz.Qux,5000,5,2,1,64,0,0,INFO,0.10,0.09,0.11,0.08,0.12,0.10,0.01,0.1,10000000,2025-12-22T07:13:11Z,abc123,host,x86_64").unwrap();
        tmp.flush().unwrap();

        let rows = load_csv(tmp.path()).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].test, "Baz.Qux");
        // The old format has neither column.
        assert_eq!(rows[0].stable, None);
        assert_eq!(rows[0].cv_threshold, None);
    }

    /// @test Parses GPU-extended CSV where CPU rows are shorter than header.
    #[test]
    fn parse_gpu_header_short_rows() {
        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        // GPU-extended header with 25 columns
        writeln!(tmp, "test,cycles,repeats,warmup,threads,msgBytes,console,nonBlocking,minLevel,wallMedian,wallP10,wallP90,wallMin,wallMax,wallMean,wallStddev,wallCV,callsPerSecond,timestamp,gitHash,hostname,platform,gpuModel,computeCapability,kernelTimeUs").unwrap();
        // CPU row only has 22 columns (ends at platform)
        writeln!(tmp, "Foo.Cpu,1000,10,1,1,64,0,0,INFO,0.05,0.04,0.06,0.03,0.07,0.05,0.01,0.2,20000000,2025-01-01,abc,host,x86_64").unwrap();
        // GPU row has all 25 columns
        writeln!(tmp, "Foo.Gpu,1000,10,1,1,64,0,0,INFO,0.03,0.02,0.04,0.01,0.05,0.03,0.005,0.15,33333333,2025-01-01,abc,host,x86_64,RTX 5000,8.9,11.7").unwrap();
        tmp.flush().unwrap();

        let rows = load_csv(tmp.path()).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].test, "Foo.Cpu");
        assert_eq!(rows[1].test, "Foo.Gpu");
        // Both should parse correctly
        assert!((rows[0].wall_median - 0.05).abs() < 1e-9);
        assert!((rows[1].wall_median - 0.03).abs() < 1e-9);
    }

    /// @test Empty CSV returns an error.
    #[test]
    fn empty_csv_errors() {
        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        writeln!(tmp, "test,cycles,repeats,warmup,threads,msgBytes,console,nonBlocking,minLevel,wallMedian,wallP10,wallP90,wallMin,wallMax,wallMean,wallStddev,wallCV,callsPerSecond").unwrap();
        tmp.flush().unwrap();

        let result = load_csv(tmp.path());
        assert!(result.is_err());
    }

    /// @test A file that is not there is an error naming it.
    #[test]
    fn missing_file_is_named() {
        let err = load_csv(Path::new("/nonexistent/typo.csv")).unwrap_err();
        assert!(err.to_string().contains("/nonexistent/typo.csv"), "{err}");
        assert!(matches!(err, Error::Csv(_)), "{err:?}");
    }

    /// @test Missing required column returns an error.
    #[test]
    fn missing_column_errors() {
        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        writeln!(tmp, "test,cycles").unwrap();
        writeln!(tmp, "Foo,1000").unwrap();
        tmp.flush().unwrap();

        let result = load_csv(tmp.path());
        assert!(result.is_err());
    }

    /// Write `rows` under the four columns every results CSV carries.
    fn minimal_csv(rows: &[&str]) -> tempfile::NamedTempFile {
        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        writeln!(tmp, "test,wallMedian,wallCV,callsPerSecond").unwrap();
        for row in rows {
            writeln!(tmp, "{row}").unwrap();
        }
        tmp.flush().unwrap();
        tmp
    }

    const MEASURED: [(&str, Need); 2] =
        [("wallMedian", Need::Required), ("wallCV", Need::Required)];

    /// @test A strict column that is not a number names the file, line, test, column and text.
    #[test]
    fn strict_column_not_a_number_errors() {
        let tmp = minimal_csv(&["A,1,0.1,1", "B,1,garbage,1"]);
        let err = load_csv_strict(tmp.path(), &MEASURED).unwrap_err();
        assert_eq!(
            err.to_string(),
            format!(
                "parse error: {}, line 3: test 'B' has wallCV 'garbage', which is not a number",
                tmp.path().display()
            )
        );

        let tmp = minimal_csv(&["A,n/a,0.1,1"]);
        let err = load_csv_strict(tmp.path(), &MEASURED).unwrap_err();
        assert_eq!(
            err.to_string(),
            format!(
                "parse error: {}, line 2: test 'A' has wallMedian 'n/a', which is not a number",
                tmp.path().display()
            )
        );
    }

    /// @test An empty strict column is an error, not a zero.
    #[test]
    fn strict_column_empty_errors() {
        let tmp = minimal_csv(&["A,1,,1"]);
        let err = load_csv_strict(tmp.path(), &MEASURED).unwrap_err();
        assert_eq!(
            err.to_string(),
            format!(
                "parse error: {}, line 2: test 'A' has no wallCV value: the field is empty",
                tmp.path().display()
            )
        );
    }

    /// @test An empty timing cell in a row whose every timing cell is empty,
    /// how the benchmark writes a row it did not time, says what a run
    /// under Nsight Compute leaves, whatever the row's profileTool, blank
    /// included, and also in a file without profile columns (ncu started by
    /// hand, without --profile); an empty cell of any other column, a row
    /// that keeps some of its timing, and a timing cell holding text keep
    /// the plain cause.
    #[test]
    fn strict_column_empty_in_a_capture_says_why() {
        const PROFILED: &str =
            "test,cycles,wallMedian,wallCV,callsPerSecond,profileTool,profileDir";
        const UNPROFILED: &str = "test,cycles,wallMedian,wallCV,callsPerSecond";
        const NEEDS: [(&str, Need); 3] = [
            ("cycles", Need::Required),
            ("wallMedian", Need::Required),
            ("wallCV", Need::Required),
        ];
        const NOTE: &str = "; every timing cell of the row is empty, as in a run under Nsight \
                            Compute (ncu), which the benchmark does not time; if the run was \
                            under ncu, time the benchmark in a run without it";
        for (header, row, cause, noted) in [
            (
                PROFILED,
                "Saxpy.G1,2,,,,nsight,bench-out/b.ncu",
                "has no wallMedian value: the field is empty",
                true,
            ),
            (
                UNPROFILED,
                "Saxpy.G1,2,,,",
                "has no wallMedian value: the field is empty",
                true,
            ),
            (
                PROFILED,
                "Saxpy.G1,2,,,,perf,bench-out/b.perf",
                "has no wallMedian value: the field is empty",
                true,
            ),
            (
                PROFILED,
                "Saxpy.G1,2,,,,,",
                "has no wallMedian value: the field is empty",
                true,
            ),
            (
                PROFILED,
                "Saxpy.G1,2,1,,,nsight,bench-out/b.ncu",
                "has no wallCV value: the field is empty",
                false,
            ),
            (
                PROFILED,
                "Saxpy.G1,,1,0.1,1,nsight,bench-out/b.ncu",
                "has no cycles value: the field is empty",
                false,
            ),
            (
                PROFILED,
                "Saxpy.G1,,,,,nsight,bench-out/b.ncu",
                "has no cycles value: the field is empty",
                false,
            ),
            (
                PROFILED,
                "Saxpy.G1,2,n/a,,,nsight,bench-out/b.ncu",
                "has wallMedian 'n/a', which is not a number",
                false,
            ),
        ] {
            let timed = if header == PROFILED {
                "Cpu.Case,2,1,0.1,1,nsight,bench-out/b.ncu"
            } else {
                "Cpu.Case,2,1,0.1,1"
            };
            let tmp = csv_with(header, &[timed, row]);
            let err = load_csv_strict(tmp.path(), &NEEDS).unwrap_err();
            assert_eq!(
                err.to_string(),
                format!(
                    "parse error: {}, line 3: test 'Saxpy.G1' {cause}{}",
                    tmp.path().display(),
                    if noted { NOTE } else { "" }
                ),
                "{header}: {row}"
            );
        }
    }

    /// @test A row of the untimed shape whose other numbers are damaged, a
    /// non-timing cell not a number, empty, not finite or cut off, keeps the
    /// plain cause, as does a file without timing columns; the same row with
    /// sound numbers says what a run under Nsight Compute leaves.
    #[test]
    fn strict_column_empty_in_a_damaged_row_keeps_the_plain_cause() {
        const HEADER: &str = "test,cycles,wallMedian,wallCV,callsPerSecond,cvThreshold";
        const NEEDS: [(&str, Need); 2] =
            [("wallMedian", Need::Required), ("wallCV", Need::Required)];
        const CAUSE: &str = "has no wallMedian value: the field is empty";
        for (row, noted) in [
            ("Saxpy.G1,2,,,,0.1", true),
            ("Saxpy.G1,x,,,,0.1", false),
            ("Saxpy.G1,,,,,0.1", false),
            ("Saxpy.G1,2,,,,nan", false),
            ("Saxpy.G1,2,,,", false),
        ] {
            let tmp = csv_with(HEADER, &[row]);
            let err = load_csv_strict(tmp.path(), &NEEDS).unwrap_err().to_string();
            assert!(
                err.starts_with(&format!(
                    "parse error: {}, line 2: test 'Saxpy.G1' {CAUSE}",
                    tmp.path().display()
                )),
                "{row}: {err}"
            );
            assert_eq!(err.contains("Nsight Compute"), noted, "{row}: {err}");
        }
        let tmp = csv_with("test,cycles,repeats", &["Saxpy.G1,2,2"]);
        assert_eq!(
            load_csv_strict(tmp.path(), &NEEDS).unwrap_err().to_string(),
            format!(
                "parse error: missing required column 'wallMedian' in {}",
                tmp.path().display()
            )
        );
    }

    /// @test A row that ends before a strict column is an error, not a zero.
    #[test]
    fn strict_column_cut_off_by_a_short_row_errors() {
        let tmp = minimal_csv(&["A,1"]);
        let err = load_csv_strict(tmp.path(), &MEASURED).unwrap_err();
        assert_eq!(
            err.to_string(),
            format!(
                "parse error: {}, line 2: test 'A' has no wallCV value: the row ends after 2 of 4 columns",
                tmp.path().display()
            )
        );
    }

    /// @test A strict column holding 0 loads as the value 0.
    #[test]
    fn strict_column_zero_is_a_value() {
        let tmp = minimal_csv(&["A,1,0,1"]);
        let rows = load_csv_strict(tmp.path(), &MEASURED).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].wall_cv, 0.0);
        assert_eq!(rows[0].wall_median, 1.0);
    }

    /// @test Columns not named strict keep their defaults, as do short GPU-style rows.
    #[test]
    fn strict_columns_leave_the_others_lenient() {
        let tmp = minimal_csv(&["A,1,0.1,garbage"]);
        let rows = load_csv_strict(tmp.path(), &MEASURED).unwrap();
        assert_eq!(rows[0].calls_per_second, 0.0);

        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            tmp,
            "test,wallMedian,wallCV,callsPerSecond,gpuModel,kernelTimeUs"
        )
        .unwrap();
        writeln!(tmp, "Foo.Cpu,0.05,0.2,20000000").unwrap();
        writeln!(tmp, "Foo.Gpu,0.03,0.15,33333333,Generic GPU,11.7").unwrap();
        tmp.flush().unwrap();
        let rows = load_csv_strict(tmp.path(), &MEASURED).unwrap();
        assert_eq!(rows.len(), 2);
    }

    /// @test The lenient loader still gives an unreadable field its default.
    #[test]
    fn lenient_load_defaults_unreadable_fields() {
        let tmp = minimal_csv(&["A,1,garbage,1", "B,1"]);
        let rows = load_csv(tmp.path()).unwrap();
        assert_eq!(rows[0].wall_cv, 0.0);
        assert_eq!(rows[1].wall_cv, 0.0);
    }

    /// Write `rows` under `header`.
    fn csv_with(header: &str, rows: &[&str]) -> tempfile::NamedTempFile {
        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        writeln!(tmp, "{header}").unwrap();
        for row in rows {
            writeln!(tmp, "{row}").unwrap();
        }
        tmp.flush().unwrap();
        tmp
    }

    /// @test A required column holding NaN or an infinity is an error, not a measurement.
    #[test]
    fn strict_column_not_finite_errors() {
        for (row, column, text) in [
            ("A,nan,0.1,1", "wallMedian", "nan"),
            ("A,1,-inf,1", "wallCV", "-inf"),
        ] {
            let tmp = minimal_csv(&[row]);
            let err = load_csv_strict(tmp.path(), &MEASURED).unwrap_err();
            assert_eq!(
                err.to_string(),
                format!(
                    "parse error: {}, line 2: test 'A' has {column} '{text}', which is not a finite number",
                    tmp.path().display()
                )
            );
        }
    }

    /// @test An IfPresent column may be absent from the header, empty, or cut
    /// off, and then reads as None.
    #[test]
    fn if_present_column_may_be_left_out() {
        let needs = [
            ("wallP10", Need::IfPresent),
            ("wallP90", Need::IfPresent),
            ("stable", Need::IfPresent),
            ("cycles", Need::IfPresent),
        ];
        // No wallP90 or cycles column; A leaves wallP10 empty; B stops before stable.
        let tmp = csv_with(
            "test,wallMedian,wallCV,callsPerSecond,wallP10,stable",
            &["A,1,0.1,1,,0", "B,1,0.1,1,0.9"],
        );
        let rows = load_csv_strict(tmp.path(), &needs).unwrap();
        assert_eq!(rows[0].wall_p10, None);
        assert_eq!(rows[0].stable, Some(0));
        assert_eq!(rows[1].wall_p10, Some(0.9));
        assert_eq!(rows[1].stable, None);
        assert_eq!(rows[1].wall_p90, None);
        assert_eq!(rows[1].cycles, None);
    }

    /// @test An IfPresent column must hold a finite number of its kind where a row gives one.
    #[test]
    fn if_present_column_must_be_usable_where_given() {
        for (column, text, problem) in [
            ("wallP10", "garbage", "which is not a number"),
            ("wallP90", "NaN", "which is not a finite number"),
            (
                "cycles",
                "1.5",
                "which is not a whole number from 0 to 4294967295",
            ),
            ("stable", "yes", "which is not a whole number from 0 to 255"),
        ] {
            let tmp = csv_with(
                &format!("test,wallMedian,wallCV,callsPerSecond,{column}"),
                &[&format!("A,1,0.1,1,{text}")],
            );
            let err = load_csv_strict(tmp.path(), &[(column, Need::IfPresent)]).unwrap_err();
            assert_eq!(
                err.to_string(),
                format!(
                    "parse error: {}, line 2: test 'A' has {column} '{text}', {problem}",
                    tmp.path().display()
                )
            );
        }
    }

    /// @test A header that names a column more than once is refused, by the
    /// lenient and the strict loader, naming the column and the file.
    #[test]
    fn repeated_column_is_refused() {
        let tmp = csv_with(
            "test,wallMedian,wallCV,callsPerSecond,wallMedian",
            &["A,1,0.1,1,9"],
        );
        let expected = format!(
            "parse error: column 'wallMedian' appears more than once in the header of {}",
            tmp.path().display()
        );
        for err in [
            load_csv(tmp.path()).unwrap_err(),
            load_csv_strict(tmp.path(), &[("wallMedian", Need::Required)]).unwrap_err(),
        ] {
            assert_eq!(err.to_string(), expected);
        }
    }

    /// @test The lenient loader keeps a NaN as read and defaults text it cannot parse.
    #[test]
    fn lenient_load_keeps_what_it_reads() {
        let tmp = minimal_csv(&["A,nan,inf,garbage"]);
        let rows = load_csv(tmp.path()).unwrap();
        assert!(rows[0].wall_median.is_nan());
        assert_eq!(rows[0].wall_cv, f64::INFINITY);
        assert_eq!(rows[0].calls_per_second, 0.0);
    }

    /// @test A need for a column no row field is read from is an error, not a silent pass.
    #[test]
    fn need_for_an_unread_column_errors() {
        let tmp = minimal_csv(&["A,1,0.1,1"]);
        let err = load_csv_strict(tmp.path(), &[("kernelTimeUs", Need::IfPresent)]).unwrap_err();
        assert!(
            err.to_string().contains("no numeric column 'kernelTimeUs'"),
            "{err}"
        );
    }

    /// @test A row whose test name is empty or only whitespace is an error, loaded
    /// leniently or strictly.
    #[test]
    fn blank_test_name_errors() {
        for (row, problem) in [
            (",1,0.1,1", "the row has no test name"),
            ("\"\",1,0.1,1", "the row has no test name"),
            ("   ,1,0.1,1", "test name \"   \" is only whitespace"),
            ("\t,1,0.1,1", "test name \"\\t\" is only whitespace"),
        ] {
            let tmp = minimal_csv(&["A,1,0.1,1", row]);
            let expected = format!("parse error: {}, line 3: {problem}", tmp.path().display());
            assert_eq!(load_csv(tmp.path()).unwrap_err().to_string(), expected);
            assert_eq!(
                load_csv_strict(tmp.path(), &MEASURED)
                    .unwrap_err()
                    .to_string(),
                expected
            );
        }
    }

    /// @test A test name is kept exactly as written, spaces around it included.
    #[test]
    fn test_name_is_kept_as_written() {
        let tmp = minimal_csv(&[" Padded.Name ,1,0.1,1", "Padded.Name,1,0.1,1"]);
        let rows = load_csv(tmp.path()).unwrap();
        assert_eq!(rows[0].test, " Padded.Name ");
        assert_eq!(rows[1].test, "Padded.Name");
    }

    /// @test A strict column absent from the header is a missing column.
    #[test]
    fn strict_column_absent_from_header_errors() {
        let tmp = minimal_csv(&["A,1,0.1,1"]);
        let err = load_csv_strict(tmp.path(), &[("wallP90", Need::Required)]).unwrap_err();
        assert!(
            err.to_string()
                .contains("missing required column 'wallP90'"),
            "{err}"
        );
    }
}
