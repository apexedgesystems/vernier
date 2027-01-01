use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::RwLock;

use vernier_rust_tools::bench::report::SUMMARY_COLUMNS;
use vernier_rust_tools::bench::{load_csv_strict, BenchRow};

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_bench"))
}

/// Writing a stand-in program and starting a process never overlap. A process
/// started while a thread of this test binary holds a stand-in open for
/// writing inherits that descriptor until it execs, and running the stand-in
/// meanwhile fails with "Text file busy" (ETXTBSY). A writer takes the gate
/// exclusively; every start takes it shared until the child has exec'd.
static START_GATE: RwLock<()> = RwLock::new(());

/// Write an executable stand-in while no process is being started.
fn write_executable(path: &Path, script: &str) {
    use std::os::unix::fs::PermissionsExt;

    let _gate = START_GATE.write().unwrap_or_else(|e| e.into_inner());
    std::fs::write(path, script).expect("write the stand-in");
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).expect("chmod");
}

/// `command.output()`, started while no stand-in is being written.
fn output_of(command: &mut Command) -> Output {
    output_to(command, Stdio::piped(), Stdio::piped())
}

/// `output_of` with the command's stdout and stderr set to @p out and @p err.
fn output_to(command: &mut Command, out: Stdio, err: Stdio) -> Output {
    let child = {
        let _gate = START_GATE.read().unwrap_or_else(|e| e.into_inner());
        command.stdin(Stdio::null()).stdout(out).stderr(err);
        command.spawn().expect("spawn bench")
    };
    child.wait_with_output().expect("wait for bench")
}

/// A pipe whose read end is already closed: an output no one reads, where
/// every write fails.
fn no_one_reads() -> Stdio {
    let (reader, writer) = std::io::pipe().expect("a pipe");
    drop(reader);
    writer.into()
}

fn output_with_stderr_no_one_reads(command: &mut Command) -> Output {
    output_to(command, Stdio::piped(), no_one_reads())
}

/// Give @p command's process @p holder, a pipe's write end, open without
/// close-on-exec: that process and every process it starts inherit it, so
/// the pipe reads its end once all of them have ended (`all_ended`),
/// whatever their process ids. @p holder must stay open until the process
/// has started.
fn inherit(command: &mut Command, holder: &std::io::PipeWriter) {
    use std::os::fd::AsRawFd;
    use std::os::unix::process::CommandExt;

    let fd = holder.as_raw_fd();
    // SAFETY: the closure runs in the child between fork and exec and calls
    // only fcntl(2), which is async-signal-safe; `fd` is open in the child,
    // as the caller keeps `holder` open until the spawn has returned.
    unsafe {
        command.pre_exec(move || {
            if libc::fcntl(fd, libc::F_SETFD, 0) == 0 {
                Ok(())
            } else {
                Err(std::io::Error::last_os_error())
            }
        });
    }
}

/// Whether every process holding @p held's write end has ended within
/// @p within: the pipe then reads its end.
fn all_ended(held: &mut std::io::PipeReader, within: std::time::Duration) -> bool {
    use std::io::Read;
    use std::os::fd::AsRawFd;

    let fd = held.as_raw_fd();
    // SAFETY: fcntl(2) only reads and sets the flags of a descriptor that
    // @p held owns and keeps open through the calls.
    unsafe {
        let flags = libc::fcntl(fd, libc::F_GETFL);
        assert!(flags >= 0, "F_GETFL: {}", std::io::Error::last_os_error());
        let set = libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK);
        assert!(set >= 0, "F_SETFL: {}", std::io::Error::last_os_error());
    }
    let until = std::time::Instant::now() + within;
    let mut chunk = [0u8; 64];
    loop {
        match held.read(&mut chunk) {
            Ok(0) => return true,
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                if std::time::Instant::now() >= until {
                    return false;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            Err(e) => panic!("read the pipe: {e}"),
        }
    }
}

fn run(args: &[&str]) -> (i32, String, String) {
    let out = output_of(Command::new(bin()).args(args));
    let code = out.status.code().unwrap_or(255);
    (
        code,
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn fixture(name: &str) -> String {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("tests/fixtures");
    p.push(name);
    p.to_string_lossy().into_owned()
}

/* ----------------------------- Library ----------------------------- */

/// @test Another crate can load a CSV, take a median and a percentile, compare
/// and ask for a regression by the names under `bench`, all of which the
/// command line itself does not use.
#[test]
fn the_library_offers_its_helpers() {
    use vernier_rust_tools::bench::validate::Row;
    use vernier_rust_tools::bench::{compare_runs, has_regressions, load_csv};
    use vernier_rust_tools::bench::{median, percentile, run_checks};

    let rows = load_csv(Path::new(&fixture("sample_bench.csv"))).expect("load the CSV");
    let medians: Vec<f64> = rows.iter().map(|row| row.wall_median).collect();
    assert_eq!(median(&medians), 0.045);
    assert_eq!(percentile(&medians, 100.0), 0.08);
    let same = compare_runs(&rows, &rows, 5.0).expect("comparable");
    assert!(!has_regressions(&same.results));
    // Named and not called: it starts every tool on this host's PATH.
    let _: fn() -> Vec<Row> = run_checks;
}

/// @test A run through the library names a binary that is not there, before it
/// makes a folder.
#[test]
fn a_library_run_names_a_missing_binary() {
    use vernier_rust_tools::bench::runner::{run_benchmark, RunConfig};
    use vernier_rust_tools::bench::workflow::{profile_all, ProfileAllConfig};

    let tmp = tempfile::tempdir().unwrap();
    let binary = tmp.path().join("Gone_PTEST");
    let folder = tmp.path().join("out");
    let one = run_benchmark(&RunConfig {
        binary: binary.clone(),
        profile: Some("callgrind".to_string()),
        profile_output_dir: Some(folder.clone()),
        ..Default::default()
    });
    let all = profile_all(&ProfileAllConfig {
        binary: binary.clone(),
        profilers: vec!["callgrind".to_string()],
        artifact_root: Some(folder.clone()),
        gtest_filter: None,
        cycles: None,
        repeats: None,
        quick: true,
    });
    let expected = format!("invalid arguments: binary not found: {}", binary.display());
    for result in [one.map(drop), all] {
        assert_eq!(result.expect_err("no such file").to_string(), expected);
    }
    assert!(!folder.exists());
}

/* ----------------------------- Help ----------------------------- */

#[test]
fn help_exits_zero() {
    let (code, out, _) = run(&["--help"]);
    assert_eq!(code, 0);
    assert!(out.contains("Benchmark analysis"));
}

/* ----------------------------- Summary ----------------------------- */

#[test]
fn summary_prints_table() {
    let (code, out, _) = run(&["summary", &fixture("sample_bench.csv")]);
    assert_eq!(code, 0, "summary should exit 0");
    assert!(out.contains("Queue.Throughput"), "should contain test name");
    assert!(out.contains("Queue.Latency"), "should contain all tests");
    assert!(out.contains("3 tests"), "should show test count");
    // Queue.Latency's row of sample_bench.csv: median, P10 and P90 (us), CV,
    // calls per second and the stable verdict, each in its column.
    assert_eq!(
        table_row(&out, "Queue.Latency"),
        "Queue.Latency 0.01200 0.01100 0.01300 8.3% 83333333 yes"
    );
}

/// @test --sort orders the table: the lowest median, the highest CV or the
/// highest throughput first.
#[test]
fn summary_sort_orders_the_rows() {
    let [latency, throughput, lock] = ["Queue.Latency", "Queue.Throughput", "Lock.Contended"];
    for (sort, order) in [
        ("median", [latency, throughput, lock]),
        ("cv", [lock, latency, throughput]),
        ("throughput", [latency, throughput, lock]),
    ] {
        let (code, out, _) = run(&["summary", &fixture("sample_bench.csv"), "--sort", sort]);
        assert_eq!(code, 0);
        let said = format!("sorted by {sort}");
        assert!(out.to_lowercase().contains(&said), "{out}");
        let names = out.lines().filter_map(|line| line.split(' ').next());
        let names: Vec<&str> = names.filter(|name| name.contains('.')).collect();
        assert_eq!(names, order, "{sort}");
    }
}

/// Summary JSON rows by test name.
fn summary_json(csv: &str) -> serde_json::Map<String, serde_json::Value> {
    let (code, out, err) = run(&["summary", csv, "--json"]);
    assert_eq!(code, 0, "{csv}: {err}");
    let parsed: serde_json::Value = serde_json::from_str(&out).expect("valid JSON");
    parsed
        .as_array()
        .expect("an array of rows")
        .iter()
        .map(|row| (row["test"].as_str().expect("test").to_string(), row.clone()))
        .collect()
}

/// @test A value summary cannot show truthfully fails it, as text and as JSON,
/// naming the file, line, test, column and value, with nothing on stdout.
#[test]
fn summary_unreadable_measurement_is_an_error() {
    let modes: [&[&str]; 2] = [&[], &["--json"]];
    for (file, found) in [
        (
            "compare_median_malformed.csv",
            "has wallMedian 'n/a', which is not a number",
        ),
        (
            "compare_median_blank.csv",
            "has no wallMedian value: the field is empty",
        ),
        (
            "compare_median_absent.csv",
            "has no wallMedian value: the row ends after 9 of 20 columns",
        ),
        (
            "compare_cv_malformed.csv",
            "has wallCV 'garbage', which is not a number",
        ),
        (
            "compare_cv_blank.csv",
            "has no wallCV value: the field is empty",
        ),
        (
            "compare_cv_absent.csv",
            "has no wallCV value: the row ends after 16 of 20 columns",
        ),
        (
            "summary_throughput_malformed.csv",
            "has callsPerSecond 'garbage', which is not a number",
        ),
        (
            "summary_throughput_blank.csv",
            "has no callsPerSecond value: the field is empty",
        ),
        (
            "summary_throughput_absent.csv",
            "has no callsPerSecond value: the row ends after 17 of 20 columns",
        ),
        (
            "compare_non_finite.csv",
            "has wallMedian 'nan', which is not a finite number",
        ),
        (
            "summary_cv_infinite.csv",
            "has wallCV 'inf', which is not a finite number",
        ),
        (
            "summary_throughput_infinite.csv",
            "has callsPerSecond '-inf', which is not a finite number",
        ),
        (
            "summary_p10_malformed.csv",
            "has wallP10 'garbage', which is not a number",
        ),
        (
            "summary_p90_not_finite.csv",
            "has wallP90 'NaN', which is not a finite number",
        ),
        (
            "summary_cycles_malformed.csv",
            "has cycles '1.5', which is not a whole number from 0 to 4294967295",
        ),
        (
            "summary_stable_malformed.csv",
            "has stable 'yes', which is not a whole number from 0 to 255",
        ),
    ] {
        let csv = fixture(file);
        let expected = format!("{csv}, line 3: test 'Queue.Latency' {found}");
        for mode in modes {
            let mut args = vec!["summary", csv.as_str()];
            args.extend_from_slice(mode);
            let (code, out, err) = run(&args);
            assert_eq!(code, 1, "{args:?}: {err}");
            assert!(out.is_empty(), "{args:?} printed a summary: {out}");
            assert!(err.contains(&expected), "{args:?}: {err}");
        }
    }
}

/// @test Zeros are values, and a file whose layout or rows leave optional
/// columns out is summarized, as are a GPU CSV's CPU rows, which stop before
/// its GPU columns.
#[test]
fn summary_accepts_zeros_and_left_out_columns() {
    let rows = summary_json(&fixture("compare_cv_zero.csv"));
    assert_eq!(rows["Queue.Latency"]["wall_cv"], 0.0);

    // A median, CV and throughput of 0: summary shows them though compare
    // would refuse the median.
    let zeros = fixture("summary_zeros.csv");
    let rows = summary_json(&zeros);
    for field in ["wall_median", "wall_p10", "wall_cv", "calls_per_second"] {
        assert_eq!(rows["Queue.Latency"][field], 0.0, "{field}");
    }
    let (code, out, err) = run(&["summary", &zeros]);
    assert_eq!(code, 0, "{err}");
    assert!(out.contains("3 tests"), "{out}");

    assert_eq!(summary_json(&fixture("summary_left_out.csv")).len(), 3);

    let rows = summary_json(&fixture("summary_gpu_rows.csv"));
    assert_eq!(rows["Saxpy.Cpu"]["wall_median"], 0.045);
    assert_eq!(rows["Saxpy.Gpu"]["wall_median"], 0.015);

    assert_eq!(
        summary_json(&fixture("sample_bench_old_format.csv")).len(),
        2
    );
}

/// @test An optional column a file leaves out, by its layout (no such
/// column, or the column under another name), by an empty field or by a row
/// that stops before it, shows as "-" in the table and as null in the JSON;
/// a CV is not coloured where the row gives no cvThreshold. A value a file
/// gives is shown.
#[test]
fn summary_marks_absent_optional_columns() {
    // wallQ10 and isStable in place of wallP10 and stable.
    let renamed = fixture("renamed_optional_columns.csv");
    let rows = summary_json(&renamed);
    let at = &rows["Edge.At"];
    assert_eq!(at["wall_p10"], serde_json::Value::Null);
    assert_eq!(at["stable"], serde_json::Value::Null);
    assert_eq!(at["wall_p90"], 1.01);
    assert_eq!(at["cycles"], 10000);
    let (code, out, err) = run(&["summary", &renamed]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(
        table_row(&out, "Edge.At"),
        "Edge.At 1.00000 - 1.01000 1.0% 1000000 -"
    );

    // No cycles, repeats or cvThreshold column; Queue.Latency leaves wallP10
    // empty and stops before stable; Queue.Spread's CV is 25%.
    let left_out = fixture("summary_left_out.csv");
    let rows = summary_json(&left_out);
    let latency = &rows["Queue.Latency"];
    for field in ["wall_p10", "stable", "cycles", "repeats"] {
        assert_eq!(latency[field], serde_json::Value::Null, "{field}");
    }
    assert_eq!(latency["wall_p90"], 0.013);
    assert_eq!(rows["Queue.Throughput"]["wall_p10"], 0.042);
    assert_eq!(rows["Queue.Throughput"]["stable"], true);
    let (code, out, err) = run(&["summary", &left_out]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(
        table_row(&out, "Queue.Latency"),
        "Queue.Latency 0.01200 - 0.01300 8.3% 83333333 -"
    );
    let mut colored = Command::new(bin());
    colored
        .args(["summary", &left_out])
        .env("CLICOLOR_FORCE", "1");
    let out = String::from_utf8_lossy(&output_of(&mut colored).stdout).into_owned();
    let spread = out.lines().find(|line| line.starts_with("Queue.Spread "));
    assert!(
        spread.is_some_and(|line| !line.contains("\x1b[93m")),
        "{spread:?}"
    );

    let rows = summary_json(&fixture("sample_bench_old_format.csv"));
    assert_eq!(rows["Queue.Latency"]["stable"], serde_json::Value::Null);
}

/// A test name that is empty or only whitespace, and what the loader says.
const BLANK_NAMES: [(&str, &str); 2] = [
    ("compare_name_empty.csv", "the row has no test name"),
    (
        "compare_name_blank.csv",
        "test name \"   \" is only whitespace",
    ),
];

/// @test A row with an empty or whitespace-only test name fails summary, as
/// text and as JSON, naming the file and line.
#[test]
fn summary_blank_test_name_is_an_error() {
    let modes: [&[&str]; 2] = [&[], &["--json"]];
    for (file, problem) in BLANK_NAMES {
        let csv = fixture(file);
        let expected = format!("{csv}, line 3: {problem}");
        for mode in modes {
            let mut args = vec!["summary", csv.as_str()];
            args.extend_from_slice(mode);
            let (code, out, err) = run(&args);
            assert_eq!(code, 1, "{args:?}: {err}");
            assert!(out.is_empty(), "{args:?} printed a summary: {out}");
            assert!(err.contains(&expected), "{args:?}: {err}");
        }
    }
}

/// @test An error keeps its documented exit status when bench cannot write
/// its error line: summary refuses a row without a test name with exit 1,
/// also with a stderr no one reads (a pipe whose read end is closed).
#[test]
fn an_error_keeps_its_status_with_a_stderr_no_one_reads() {
    let out = output_with_stderr_no_one_reads(
        Command::new(bin()).args(["summary", &fixture("compare_name_empty.csv")]),
    );
    assert_eq!(out.status.code(), Some(1), "{:?}", out.status);
    assert!(out.stdout.is_empty(), "printed a summary");
}

/// @test A command that prints text keeps its status, its own failure's too,
/// with a stdout no one reads; so do summary, compare and the doctor with
/// their JSON documents, and the doctor under a heaptrack that drops the
/// benchmark's exit status, where bench prints the binary's text.
#[test]
fn a_text_report_keeps_its_status_with_a_stdout_no_one_reads() {
    let rig = route_rig(&["heaptrack"]);
    let dir = rig.dir.path();
    let path = format!("{}/tools:/usr/bin:/bin", dir.display());
    let doctor = doctor_stand_in(dir, DOCTOR_DOC);
    let doctor = doctor.to_str().expect("UTF-8");
    let same = fixture("sample_bench.csv");
    let slower = fixture("sample_bench_regressed.csv");
    let gate = ["--markdown", "--fail-on-regression"];
    for (args, status) in [
        (vec!["compare", &same, &same, "--markdown"], 0),
        ([&["compare", &same, &slower][..], &gate].concat(), 1),
        (vec!["run", "/bin/true", "--csv", &same, "--analyze"], 0),
        (vec!["run", "/bin/false", "--csv", &same, "--analyze"], 1),
        (vec!["profile-summarize", "."], 0),
        (vec!["profile-summarize", "not-there"], 1),
        (vec!["doctor", doctor], 0),
        (vec!["doctor", doctor, "--require", "perf"], 0),
        (vec!["doctor", doctor, "--require", "perf,offcpu"], 1),
        (vec!["doctor", doctor, "--json"], 0),
        (
            vec!["doctor", doctor, "--json", "--require", "perf,offcpu"],
            1,
        ),
        (vec!["summary", &same, "--json"], 0),
        (vec!["compare", &same, &same, "--json"], 0),
        (
            vec!["compare", &same, &slower, "--json", "--fail-on-regression"],
            1,
        ),
        (vec!["init"], 0),
        (vec!["config-validate"], 0),
        (vec!["config-validate", doctor], 1),
    ] {
        let mut command = Command::new(bin());
        command.args(&args).current_dir(dir).env("PATH", &path);
        command.env("FAKE_HEAPTRACK", "drops-status");
        let out = output_to(&mut command, no_one_reads(), Stdio::piped());
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(status), "{args:?}: {err}");
    }
}

/// A header and three rows as summary reads them, the third row's test name
/// empty and the second's wallMedian empty when @p hollow says so, each line
/// ended by @p end, with @p blanks blank lines before the third row.
fn rows_text(end: &str, blanks: usize, hollow: bool) -> String {
    let median = if hollow { "" } else { "0.5" };
    [
        "test,wallMedian,wallCV,callsPerSecond".to_string(),
        "A,0.5,0.1,2".to_string(),
        format!("B,{median},0.1,2"),
    ]
    .into_iter()
    .chain(std::iter::repeat_n(String::new(), blanks))
    .chain([",0.5,0.1,2".to_string()])
    .map(|line| line + end)
    .collect()
}

/// @test summary and compare, on either side, name the line a row starts on,
/// as an editor counts lines: in a file of CRLF line ends, after blank lines
/// before the row, after a record that spans two lines, and for a byte that
/// is not UTF-8, whose line is the line it is on.
#[test]
fn readers_name_the_line_a_row_starts_on() {
    let dir = tempfile::tempdir().expect("tempdir");
    let good = fixture("sample_bench.csv");
    let two_lines = "test,wallMedian,wallCV,callsPerSecond\n\"Two\nLines\",0.5,0.1,2\n,0.5,0.1,2\n";
    let mut not_utf8 = b"test,wallMedian,wallCV,callsPerSecond\r\nA,0.5,0.1,2\r\n\r\n".to_vec();
    not_utf8.extend_from_slice(b"B\xff,0.5,0.1,2\r\n");
    let files: [(&str, Vec<u8>, &str); 7] = [
        (
            "lf.csv",
            rows_text("\n", 0, false).into(),
            "line 4: the row has no test name",
        ),
        (
            "crlf.csv",
            rows_text("\r\n", 0, false).into(),
            "line 4: the row has no test name",
        ),
        (
            "cr.csv",
            rows_text("\r", 0, false).into(),
            "line 4: the row has no test name",
        ),
        (
            "blank.csv",
            rows_text("\n", 2, false).into(),
            "line 6: the row has no test name",
        ),
        (
            "blank_crlf.csv",
            rows_text("\r\n", 2, false).into(),
            "line 6: the row has no test name",
        ),
        (
            "two_lines.csv",
            two_lines.into(),
            "line 4: the row has no test name",
        ),
        ("not_utf8.csv", not_utf8, "line 4: not valid UTF-8"),
    ];
    for (name, bytes, said) in files {
        let path = dir.path().join(name);
        std::fs::write(&path, bytes).expect("write the file");
        let path = path.to_string_lossy().into_owned();
        let expected = format!("{path}, {said}");
        for args in [
            vec!["summary", path.as_str()],
            vec!["compare", good.as_str(), path.as_str()],
            vec!["compare", path.as_str(), good.as_str()],
        ] {
            let (code, _, err) = run(&args);
            assert_eq!(code, 1, "{args:?}: {err}");
            assert!(err.contains(&expected), "{args:?}: {err}");
        }
    }
}

/// @test summary and compare, on either side, name the line of a byte that
/// is not UTF-8 as an editor counts it, after lone CR line ends and after
/// blank lines (a file of CRLF line ends is in the test above). Every file
/// is run before the test fails, so each one's line is shown.
#[test]
fn a_byte_not_utf8_is_named_on_its_line_after_lone_crs_and_blank_lines() {
    let dir = tempfile::tempdir().expect("tempdir");
    let good = fixture("sample_bench.csv");
    let files: [(&str, &[u8], &str); 2] = [
        (
            "not_utf8_cr.csv",
            b"test,wallMedian,wallCV,callsPerSecond\rA,0.5,0.1,2\rB\xff,0.5,0.1,2\r",
            "line 3: not valid UTF-8",
        ),
        (
            "not_utf8_blank.csv",
            b"test,wallMedian,wallCV,callsPerSecond\nA,0.5,0.1,2\n\n\nB\xff,0.5,0.1,2\n",
            "line 5: not valid UTF-8",
        ),
    ];
    let mut wrong = Vec::new();
    for (name, bytes, said) in files {
        let path = dir.path().join(name);
        std::fs::write(&path, bytes).expect("write the file");
        let path = path.to_string_lossy().into_owned();
        let expected = format!("{path}, {said}");
        for args in [
            vec!["summary", path.as_str()],
            vec!["compare", good.as_str(), path.as_str()],
            vec!["compare", path.as_str(), good.as_str()],
        ] {
            let (code, _, err) = run(&args);
            if code != 1 || !err.contains(&expected) {
                wrong.push(format!("{args:?}: exit {code}: {err}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// @test A row a caller needs a value of names the line it starts on, after
/// blank lines and in a file of CRLF line ends.
#[test]
fn a_needed_value_names_the_line_its_row_starts_on() {
    let dir = tempfile::tempdir().expect("tempdir");
    for (name, end) in [("blank.csv", "\n"), ("crlf.csv", "\r\n")] {
        // B, the row with no wallMedian, on line 4: a blank line before it.
        let text = rows_text(end, 0, true).replacen(
            &format!("A,0.5,0.1,2{end}"),
            &format!("A,0.5,0.1,2{end}{end}"),
            1,
        );
        let path = dir.path().join(name);
        std::fs::write(&path, text).expect("write the file");
        let path = path.to_string_lossy().into_owned();
        let (code, _, err) = run(&["summary", &path]);
        assert_eq!(code, 1, "{name}: {err}");
        assert!(
            err.contains(&format!(
                "{path}, line 4: test 'B' has no wallMedian value: the field is empty"
            )),
            "{name}: {err}"
        );
    }
}

/// @test summary's and compare's tables print a test name longer than the
/// widest a format width may be (65535) whole, and exit 0.
#[test]
fn tables_print_a_test_name_of_any_length() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("long.csv");
    let name = "T".repeat(70_000);
    std::fs::write(
        &path,
        format!("test,wallMedian,wallCV,callsPerSecond\n{name},0.5,0.1,2\nShort,0.5,0.1,2\n"),
    )
    .expect("write the file");
    let path = path.to_string_lossy().into_owned();
    for args in [
        vec!["summary", path.as_str()],
        vec!["compare", path.as_str(), path.as_str()],
    ] {
        let (code, out, err) = run(&args);
        assert_eq!(code, 0, "{args:?}: {err}");
        assert!(out.contains(&name), "{args:?}: the name is printed whole");
    }
}

/// @test summary reads a quoted name holding a CR, an LF, a CRLF, a doubled
/// quote, a comma, a NUL or spaces at both edges as written, each row with
/// its own median: the bytes bench-plot's tests read (test_bench_plot.py).
#[test]
fn summary_reads_a_quoted_name_as_written() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("names.csv");
    let path_text = path.to_string_lossy().into_owned();
    for name in [
        "Two\rLines",
        "Two\nLines",
        "Two\r\nLines",
        "say \"x\"",
        "a,b",
        "a\0b",
        " Padded ",
    ] {
        let field = format!("\"{}\"", name.replace('"', "\"\""));
        std::fs::write(
            &path,
            format!(
                "test,wallMedian,wallCV,callsPerSecond,wallMin,wallP10,wallP90,wallMax\r\n\
                 {field},10,0.1,100000,8,9,11,12\r\nOther,20,0.1,50000,18,19,21,22\r\n"
            ),
        )
        .expect("write the file");
        let (code, out, err) = run(&["summary", &path_text, "--json"]);
        assert_eq!(code, 0, "{name:?}: {err}");
        let rows: serde_json::Value = serde_json::from_str(&out).expect("valid JSON");
        let read: Vec<(&str, f64)> = rows
            .as_array()
            .expect("an array")
            .iter()
            .map(|row| {
                let test = row["test"].as_str().expect("a name");
                (test, row["wall_median"].as_f64().expect("a median"))
            })
            .collect();
        assert_eq!(read, [(name, 10.0), ("Other", 20.0)], "{name:?}");
    }
}

/// @test A test name with spaces around it is kept as written in summary.
#[test]
fn summary_keeps_a_padded_test_name() {
    let rows = summary_json(&fixture("compare_name_padded.csv"));
    assert!(rows.contains_key(" Queue.Latency "), "{rows:?}");
    assert!(!rows.contains_key("Queue.Latency"), "{rows:?}");
}

/// @test A CSV without a test column, or whose header names a column twice,
/// is refused by summary and compare, as text and as JSON, naming the column
/// and the file: compared with a run of the same test, a second wallMedian
/// is not read as a regression.
#[test]
fn a_header_without_test_or_naming_a_column_twice_is_an_error() {
    for (csv, good, refusal) in [
        (
            "compare_no_test_column.csv",
            "sample_bench.csv",
            "missing required column 'test' in",
        ),
        (
            "compare_repeated_column.csv",
            "compare_repeated_column_base.csv",
            "column 'wallMedian' appears more than once in the header of",
        ),
    ] {
        let (csv, good) = (fixture(csv), fixture(good));
        let (csv, good) = (csv.as_str(), good.as_str());
        for args in [
            vec!["summary", csv],
            vec!["summary", csv, "--json"],
            vec!["compare", good, csv],
            vec!["compare", csv, good, "--json", "--fail-on-regression"],
        ] {
            let (code, out, err) = run(&args);
            assert_eq!(code, 1, "{args:?}: {err}");
            assert!(out.is_empty(), "{args:?}: {out}");
            assert!(err.contains(&format!("{refusal} {csv}")), "{args:?}: {err}");
        }
    }
}

/// @test summary and compare refuse the rows of a run under Nsight Compute,
/// as text and as JSON, saying what such a run leaves: from bench run's
/// route, whose file has profile columns, and from ncu started by hand
/// without --profile, whose file has none (rows such a run wrote on a
/// GPU).
#[test]
fn summary_and_compare_name_an_ncu_capture() {
    let good = fixture("sample_bench.csv");
    for (file, test) in [
        ("summary_ncu_capture.csv", "Saxpy.EndToEnd"),
        ("summary_ncu_capture_typed.csv", "NsightProfiler.G1"),
    ] {
        let csv = fixture(file);
        let (csv, good) = (csv.as_str(), good.as_str());
        let expected = format!(
            "{csv}, line 2: test '{test}' has no wallMedian value: the field is empty; every \
             timing cell of the row is empty, as in a run under Nsight Compute (ncu), which the \
             benchmark does not time; if the run was under ncu, time the benchmark in a run \
             without it"
        );
        for args in [
            vec!["summary", csv],
            vec!["summary", csv, "--json"],
            vec!["compare", good, csv],
            vec!["compare", csv, good, "--json", "--fail-on-regression"],
        ] {
            let (code, out, err) = run(&args);
            assert_eq!(code, 1, "{args:?}: {err}");
            assert!(out.is_empty(), "{args:?}: {out}");
            assert!(err.contains(&expected), "{args:?}: {err}");
        }
    }
}

/* ----------------------------- Compare ----------------------------- */

/// @test Two identical runs label every test neutral and exit 0.
#[test]
fn compare_identical_all_neutral() {
    let csv = fixture("sample_bench.csv");
    let (code, out, _) = run(&["compare", &csv, &csv]);
    assert_eq!(code, 0);
    assert!(out.contains("neutral"), "identical files should be neutral");
    assert!(!out.contains("REGRESSION"));
    assert!(!out.contains("IMPROVEMENT"));
}

/// @test A slower and a faster median are labelled against the threshold.
#[test]
fn compare_labels_both_directions() {
    let base = fixture("sample_bench.csv");
    let cand = fixture("sample_bench_regressed.csv");
    let (code, out, _) = run(&["compare", &base, &cand]);
    assert_eq!(
        code, 0,
        "a comparison that ran exits 0 without --fail-on-regression"
    );
    // Queue.Latency 0.012 -> 0.024 (+100%), Lock.Contended 0.080 -> 0.070
    // (-12.5%), Queue.Throughput 0.045 -> 0.046 (+2.2%, inside the 5%
    // threshold).
    assert!(out.contains("REGRESSION"), "Queue.Latency is +100%: {out}");
    assert!(
        out.contains("IMPROVEMENT"),
        "Lock.Contended is -12.5%: {out}"
    );
    assert!(out.contains("1 regression(s)"), "{out}");
    assert!(out.contains("1 improvement(s)"), "{out}");
    assert!(out.contains("1 neutral"), "{out}");
    // Queue.Latency's row: baseline and candidate medians (us), their
    // difference and its percentage, both CVs and the label, each in its
    // column.
    assert_eq!(
        table_row(&out, "Queue.Latency"),
        "Queue.Latency 0.01200 0.02400 +0.01200 +100.0% 8.3% 8.3% REGRESSION"
    );
}

/// @test The table shows both CV values and no p-value.
#[test]
fn compare_table_shows_cv_not_p_value() {
    let base = fixture("sample_bench.csv");
    let cand = fixture("sample_bench_regressed.csv");
    let (code, out, _) = run(&["compare", &base, &cand]);
    assert_eq!(code, 0);
    assert!(out.contains("Base CV"), "CV context column missing: {out}");
    assert!(out.contains("Cand CV"), "CV context column missing: {out}");
    assert!(
        !out.to_lowercase().contains("p-value"),
        "the table still presents a p-value: {out}"
    );
    // Queue.Throughput baseline CV 0.0667 -> 6.7%.
    assert!(out.contains("6.7%"), "CV values are not shown: {out}");
}

/// @test The output states the rule the labels come from.
#[test]
fn compare_states_the_labelling_rule() {
    let csv = fixture("sample_bench.csv");
    let (code, out, _) = run(&["compare", &csv, &csv, "--threshold", "3"]);
    assert_eq!(code, 0);
    assert!(
        out.contains("median change against the 3.0% threshold"),
        "the labelling rule is not stated: {out}"
    );
}

/// @test The gate exits 1 and names the flag when a test is a regression.
#[test]
fn compare_fail_on_regression_exits_one() {
    let base = fixture("sample_bench.csv");
    let cand = fixture("sample_bench_regressed.csv");
    let (code, _, err) = run(&["compare", &base, &cand, "--fail-on-regression"]);
    assert_eq!(code, 1, "Queue.Latency is +100%: {err}");
    assert!(err.contains("--fail-on-regression"), "{err}");
    assert!(err.contains("1 regression(s)"), "{err}");
    assert!(err.contains("0 baseline test(s) missing"), "{err}");
}

/// @test A change of exactly the threshold is neutral and passes the gate.
#[test]
fn compare_threshold_boundary_is_neutral() {
    let base = fixture("sample_bench.csv");
    let cand = fixture("sample_bench_regressed.csv");
    // Queue.Latency is exactly +100.0%.
    let (code, out, err) = run(&[
        "compare",
        &base,
        &cand,
        "--threshold",
        "100",
        "--fail-on-regression",
    ]);
    assert_eq!(code, 0, "+100.0% is not beyond a 100% threshold: {err}");
    assert!(!out.contains("REGRESSION"), "{out}");

    let (code, out, _) = run(&[
        "compare",
        &base,
        &cand,
        "--threshold",
        "99.9",
        "--fail-on-regression",
    ]);
    assert_eq!(code, 1, "+100.0% is beyond a 99.9% threshold");
    assert!(out.contains("REGRESSION"), "{out}");
}

/// The one row of a summary or comparison table whose first cell is @p name,
/// every run of spaces one space, none at either end.
fn table_row(out: &str, name: &str) -> String {
    let rows: Vec<String> = out
        .lines()
        .map(|line| line.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|row| row.split(' ').next() == Some(name))
        .collect();
    assert_eq!(rows.len(), 1, "one row for {name}: {out}");
    rows[0].clone()
}

/// Each test's label, as JSON, the table and the Markdown table print it.
/// The three must agree.
fn labels(base: &str, cand: &str, threshold: &str) -> Vec<(String, String)> {
    let (code, out, err) = run(&["compare", base, cand, "--threshold", threshold, "--json"]);
    assert_eq!(code, 0, "advisory comparison exits 0: {err}");
    let parsed: serde_json::Value = serde_json::from_str(&out).expect("valid JSON");
    let json: Vec<(String, String)> = parsed["results"]
        .as_array()
        .expect("results array")
        .iter()
        .map(|r| {
            (
                r["test"].as_str().expect("test").to_string(),
                r["classification"].as_str().expect("label").to_string(),
            )
        })
        .collect();

    let (_, table, _) = run(&["compare", base, cand, "--threshold", threshold]);
    let (_, markdown, _) = run(&[
        "compare",
        base,
        cand,
        "--threshold",
        threshold,
        "--markdown",
    ]);
    for (test, label) in &json {
        let row = table_row(&table, test);
        assert!(row.ends_with(&format!(" {label}")), "{table}");
        let row = markdown
            .lines()
            .find(|line| line.starts_with(&format!("| {test} |")))
            .expect("Markdown row");
        assert!(row.ends_with(&format!(" {label} |")), "{markdown}");
    }
    json
}

fn pairs(expected: &[(&str, &str)]) -> Vec<(String, String)> {
    expected
        .iter()
        .map(|(test, label)| (test.to_string(), label.to_string()))
        .collect()
}

/// @test A median change of exactly the threshold in the CSV's decimals is
/// neutral; a change just past it is labelled, in every format and at the gate.
#[test]
fn compare_decimal_threshold_boundary() {
    let base = fixture("compare_boundary_baseline.csv");
    for (file, down, up, gate) in [
        ("compare_boundary_at.csv", "neutral", "neutral", 0),
        ("compare_boundary_inside.csv", "neutral", "neutral", 0),
        (
            "compare_boundary_outside.csv",
            "IMPROVEMENT",
            "REGRESSION",
            1,
        ),
    ] {
        let cand = fixture(file);
        assert_eq!(
            labels(&base, &cand, "5"),
            pairs(&[("Edge.Down", down), ("Edge.Up", up)]),
            "{file}"
        );
        let (code, _, err) = run(&["compare", &base, &cand, "--fail-on-regression"]);
        assert_eq!(code, gate, "{file}: {err}");
    }

    // 1 -> 1.05 prints as +5.0% and is neutral beside it.
    let (_, out, _) = run(&["compare", &base, &fixture("compare_boundary_at.csv")]);
    let up = table_row(&out, "Edge.Up");
    assert!(up.ends_with(" +5.0% 1.0% 1.0% neutral"), "{out}");
}

/// @test A finite change near the largest double is labelled against a huge
/// threshold, and stays neutral under a larger one.
#[test]
fn compare_huge_change_is_labelled() {
    let base = fixture("compare_huge_baseline.csv");
    let cand = fixture("compare_huge_candidate.csv");
    // 1 -> 1e306 is +1e308%.
    assert_eq!(
        labels(&base, &cand, "8e307"),
        pairs(&[("Scale.Huge", "REGRESSION")])
    );
    let (code, _, err) = run(&[
        "compare",
        &base,
        &cand,
        "--threshold",
        "8e307",
        "--fail-on-regression",
    ]);
    assert_eq!(code, 1, "{err}");

    assert_eq!(
        labels(&base, &cand, "1.5e308"),
        pairs(&[("Scale.Huge", "neutral")])
    );
    let (code, _, err) = run(&[
        "compare",
        &base,
        &cand,
        "--threshold",
        "1.5e308",
        "--fail-on-regression",
    ]);
    assert_eq!(code, 0, "{err}");
}

/// @test A zero threshold labels any change in a reported median and nothing else.
#[test]
fn compare_zero_threshold_labels_every_change() {
    let base = fixture("compare_boundary_baseline.csv");
    assert_eq!(
        labels(&base, &base, "0"),
        pairs(&[("Edge.Down", "neutral"), ("Edge.Up", "neutral")])
    );
    let (code, _, err) = run(&[
        "compare",
        &base,
        &base,
        "--threshold",
        "0",
        "--fail-on-regression",
    ]);
    assert_eq!(code, 0, "{err}");

    let tiny = fixture("compare_boundary_tiny.csv");
    assert_eq!(
        labels(&base, &tiny, "0"),
        pairs(&[("Edge.Down", "IMPROVEMENT"), ("Edge.Up", "REGRESSION")])
    );
    let (code, _, _) = run(&[
        "compare",
        &base,
        &tiny,
        "--threshold",
        "0",
        "--fail-on-regression",
    ]);
    assert_eq!(code, 1, "a 0.0001% rise fails a zero-threshold gate");
    assert_eq!(
        labels(&base, &tiny, "5"),
        pairs(&[("Edge.Down", "neutral"), ("Edge.Up", "neutral")])
    );
}

/// @test A median that rose while the outer quantiles held still is a regression.
#[test]
fn compare_quantile_contradiction_is_a_regression() {
    let base = fixture("compare_quantile_baseline.csv");
    let cand = fixture("compare_quantile_candidate.csv");
    let (code, out, _) = run(&["compare", &base, &cand]);
    assert_eq!(code, 0);
    assert!(out.contains("+20.0%"), "median 100 -> 120 is +20%: {out}");
    assert!(
        out.contains("REGRESSION"),
        "a +20% median change is beyond the 5% threshold: {out}"
    );
    assert!(
        !out.to_lowercase().contains("p-value"),
        "unchanged outer quantiles must not buy a significance claim: {out}"
    );

    let (code, _, err) = run(&["compare", &base, &cand, "--fail-on-regression"]);
    assert_eq!(code, 1, "the gate must fail on a +20% median: {err}");
}

/// @test Two runs with no test in common are an error, not a pass.
#[test]
fn compare_disjoint_inputs_are_an_error() {
    let base = fixture("sample_bench.csv");
    let cand = fixture("compare_disjoint.csv");
    let (base, cand) = (base.as_str(), cand.as_str());
    for args in [
        vec!["compare", base, cand],
        vec!["compare", base, cand, "--fail-on-regression"],
        vec!["compare", base, cand, "--json"],
    ] {
        let (code, out, err) = run(&args);
        assert_eq!(code, 1, "{args:?} exited {code}: {err}");
        assert!(
            err.contains("no tests are present in both runs"),
            "{args:?}: {err}"
        );
        assert!(err.contains("Queue.Latency"), "baseline names: {err}");
        assert!(err.contains("Cache.Warm"), "candidate names: {err}");
        assert!(
            out.trim().is_empty(),
            "{args:?} printed a comparison anyway: {out}"
        );
    }
}

/// @test A baseline median of zero is an input error, not a neutral 0%.
#[test]
fn compare_zero_baseline_median_is_an_error() {
    let base = fixture("compare_zero_median.csv");
    let cand = fixture("sample_bench.csv");
    let (code, out, err) = run(&["compare", &base, &cand]);
    assert_eq!(code, 1, "{err}");
    assert!(err.contains("baseline wallMedian"), "{err}");
    assert!(err.contains("Queue.Latency"), "{err}");
    assert!(err.contains("undefined"), "{err}");
    assert!(out.trim().is_empty(), "{out}");
}

/// @test A candidate median of zero is an invalid measurement.
#[test]
fn compare_zero_candidate_median_is_an_error() {
    let base = fixture("sample_bench.csv");
    let cand = fixture("compare_zero_median.csv");
    let (code, _, err) = run(&["compare", &base, &cand]);
    assert_eq!(code, 1, "{err}");
    assert!(err.contains("candidate wallMedian"), "{err}");
    assert!(err.contains("Queue.Latency"), "{err}");
}

/// @test The same test name twice in one file is an input error.
#[test]
fn compare_duplicate_identity_is_an_error() {
    let dup = fixture("compare_duplicate_test.csv");
    let ok = fixture("sample_bench.csv");

    let (code, out, err) = run(&["compare", &dup, &ok]);
    assert_eq!(code, 1, "{err}");
    assert!(err.contains("duplicate test identity"), "{err}");
    assert!(err.contains("Queue.Latency"), "{err}");
    assert!(err.contains("baseline"), "{err}");
    assert!(out.trim().is_empty(), "{out}");

    let (code, _, err) = run(&["compare", &ok, &dup]);
    assert_eq!(code, 1, "{err}");
    assert!(err.contains("duplicate test identity"), "{err}");
    assert!(err.contains("candidate"), "{err}");
}

/// @test A non-finite measurement is an input error.
#[test]
fn compare_non_finite_measurement_is_an_error() {
    let base = fixture("sample_bench.csv");
    let cand = fixture("compare_non_finite.csv");
    let (code, out, err) = run(&["compare", &base, &cand]);
    assert_eq!(code, 1, "{err}");
    assert!(err.contains("not a finite number"), "{err}");
    assert!(err.contains("Queue.Latency"), "{err}");
    assert!(out.trim().is_empty(), "{out}");
}

/// The ways a comparison can be run: advisory or gated, in each output format.
const COMPARE_MODES: [&[&str]; 6] = [
    &[],
    &["--fail-on-regression"],
    &["--json"],
    &["--json", "--fail-on-regression"],
    &["--markdown"],
    &["--markdown", "--fail-on-regression"],
];

/// @test A measured field the CSV does not hold as a number fails every mode, on either side.
#[test]
fn compare_unreadable_measurement_is_an_error() {
    let good = fixture("sample_bench.csv");
    for (file, found) in [
        (
            "compare_cv_malformed.csv",
            "has wallCV 'garbage', which is not a number",
        ),
        (
            "compare_cv_blank.csv",
            "has no wallCV value: the field is empty",
        ),
        (
            "compare_cv_absent.csv",
            "has no wallCV value: the row ends after 16 of 20 columns",
        ),
        (
            "compare_median_malformed.csv",
            "has wallMedian 'n/a', which is not a number",
        ),
        (
            "compare_median_blank.csv",
            "has no wallMedian value: the field is empty",
        ),
        (
            "compare_median_absent.csv",
            "has no wallMedian value: the row ends after 9 of 20 columns",
        ),
    ] {
        let bad = fixture(file);
        let expected = format!("{bad}, line 3: test 'Queue.Latency' {found}");
        for (base, cand) in [(&good, &bad), (&bad, &good)] {
            for mode in COMPARE_MODES {
                let mut args = vec!["compare", base.as_str(), cand.as_str()];
                args.extend_from_slice(mode);
                let (code, out, err) = run(&args);
                assert_eq!(code, 1, "{args:?}: {err}");
                assert!(out.is_empty(), "{args:?} printed a comparison: {out}");
                assert!(err.contains(&expected), "{args:?}: {err}");
            }
        }
    }
}

/// @test A rise too large to express as a percentage is refused in every mode.
#[test]
fn compare_unrepresentable_change_is_an_error() {
    let small = fixture("compare_extreme_small.csv");
    let large = fixture("compare_extreme_large.csv");
    for mode in COMPARE_MODES {
        let mut args = vec!["compare", small.as_str(), large.as_str()];
        args.extend_from_slice(mode);
        let (code, out, err) = run(&args);
        assert_eq!(code, 1, "{args:?}: {err}");
        assert!(out.is_empty(), "{args:?} printed a comparison: {out}");
        assert!(
            err.contains(
                "wallMedian for test 'Scale.Extreme' goes from 1e-300 in the baseline \
                 to 1e300 in the candidate: the percentage change is too large to represent"
            ),
            "{args:?}: {err}"
        );
    }

    // The same pair the other way round is a fall of exactly 100%.
    let (code, out, err) = run(&["compare", &large, &small, "--json"]);
    assert_eq!(code, 0, "{err}");
    let parsed: serde_json::Value = serde_json::from_str(&out).expect("valid JSON");
    assert_eq!(parsed["results"][0]["delta_pct"], -100.0, "{out}");
    assert_eq!(
        parsed["results"][0]["classification"], "IMPROVEMENT",
        "{out}"
    );
}

/// @test A blank test name fails a comparison on either side or both, advisory
/// or gated, in every format.
#[test]
fn compare_blank_test_name_is_an_error() {
    let good = fixture("sample_bench.csv");
    for (file, problem) in BLANK_NAMES {
        let bad = fixture(file);
        let expected = format!("{bad}, line 3: {problem}");
        for (base, cand) in [(&good, &bad), (&bad, &good), (&bad, &bad)] {
            for mode in COMPARE_MODES {
                let mut args = vec!["compare", base.as_str(), cand.as_str()];
                args.extend_from_slice(mode);
                let (code, out, err) = run(&args);
                assert_eq!(code, 1, "{args:?}: {err}");
                assert!(out.is_empty(), "{args:?} printed a comparison: {out}");
                assert!(err.contains(&expected), "{args:?}: {err}");
            }
        }
    }
}

/// @test A padded test name is its own identity: it matches itself, and against
/// the plain name it is one missing test and one new one.
#[test]
fn compare_keeps_a_padded_test_name() {
    let padded = fixture("compare_name_padded.csv");
    let plain = fixture("sample_bench.csv");

    let (code, out, err) = run(&[
        "compare",
        &padded,
        &padded,
        "--json",
        "--fail-on-regression",
    ]);
    assert_eq!(code, 0, "{err}");
    let parsed: serde_json::Value = serde_json::from_str(&out).expect("valid JSON");
    let names: Vec<&str> = parsed["results"]
        .as_array()
        .expect("results array")
        .iter()
        .map(|r| r["test"].as_str().expect("test"))
        .collect();
    assert!(names.contains(&" Queue.Latency "), "{out}");

    let (code, out, _) = run(&["compare", &plain, &padded, "--json"]);
    assert_eq!(code, 0);
    let parsed: serde_json::Value = serde_json::from_str(&out).expect("valid JSON");
    assert_eq!(
        parsed["baseline_only"],
        serde_json::json!(["Queue.Latency"])
    );
    assert_eq!(
        parsed["candidate_only"],
        serde_json::json!([" Queue.Latency "])
    );
    let (code, _, err) = run(&["compare", &plain, &padded, "--fail-on-regression"]);
    assert_eq!(
        code, 1,
        "the plain name is missing from the candidate: {err}"
    );
}

/// @test A wallCV of 0 is a measured value, not a failed parse: the comparison runs.
#[test]
fn compare_zero_cv_is_a_value() {
    let good = fixture("sample_bench.csv");
    let zero = fixture("compare_cv_zero.csv");
    for (base, cand, field) in [
        (&good, &zero, "candidate_cv"),
        (&zero, &good, "baseline_cv"),
    ] {
        let (code, out, err) = run(&["compare", base, cand, "--json", "--fail-on-regression"]);
        assert_eq!(code, 0, "{err}");
        let parsed: serde_json::Value = serde_json::from_str(&out).expect("valid JSON");
        let latency = parsed["results"]
            .as_array()
            .expect("results array")
            .iter()
            .find(|r| r["test"] == "Queue.Latency")
            .expect("Queue.Latency is compared");
        assert_eq!(latency[field], 0.0, "{out}");
        assert_eq!(latency["classification"], "neutral", "{out}");
    }

    let (code, out, _) = run(&["compare", &good, &zero]);
    assert_eq!(code, 0);
    let row: Vec<&str> = out
        .lines()
        .find(|line| line.starts_with("Queue.Latency"))
        .expect("Queue.Latency row")
        .split_whitespace()
        .collect();
    assert_eq!(row[5..7], ["8.3%", "0.0%"], "Base CV, Cand CV: {out}");
}

/// @test A CSV without the stable and cvThreshold columns still compares.
#[test]
fn compare_older_csv_format_still_compares() {
    let old = fixture("sample_bench_old_format.csv");
    let new = fixture("sample_bench.csv");
    let (code, out, err) = run(&["compare", &old, &new, "--fail-on-regression"]);
    assert_eq!(code, 0, "{err}");
    assert!(out.contains("2 neutral"), "{out}");
}

/// @test A baseline test the candidate does not run is reported and fails the gate.
#[test]
fn compare_missing_baseline_test_fails_the_gate() {
    let base = fixture("sample_bench.csv");
    let cand = fixture("compare_missing_test.csv");

    let (code, out, _) = run(&["compare", &base, &cand]);
    assert_eq!(code, 0, "advisory comparison reports, it does not fail");
    assert!(
        out.contains("Missing from the candidate (1): Lock.Contended"),
        "{out}"
    );

    let (code, _, err) = run(&["compare", &base, &cand, "--fail-on-regression"]);
    assert_eq!(code, 1, "a missing baseline test fails the gate: {err}");
    assert!(err.contains("0 regression(s)"), "{err}");
    assert!(err.contains("1 baseline test(s) missing"), "{err}");
}

/// @test A candidate-only test is reported as new and does not fail the gate.
#[test]
fn compare_new_test_alone_passes_the_gate() {
    let base = fixture("sample_bench.csv");
    let cand = fixture("compare_added_test.csv");

    let (code, out, err) = run(&["compare", &base, &cand, "--fail-on-regression"]);
    assert_eq!(code, 0, "a new test does not fail on its own: {err}");
    assert!(
        out.contains("New in the candidate (1): Queue.Drain"),
        "a new test must not be certified silently: {out}"
    );
}

/// @test A renamed test is reported as one missing plus one new.
#[test]
fn compare_rename_is_missing_plus_new() {
    let base = fixture("sample_bench.csv");
    let cand = fixture("compare_renamed_test.csv");

    let (code, out, _) = run(&["compare", &base, &cand]);
    assert_eq!(code, 0);
    assert!(
        out.contains("Missing from the candidate (1): Lock.Contended"),
        "{out}"
    );
    assert!(
        out.contains("New in the candidate (1): Lock.Uncontended"),
        "{out}"
    );

    let (code, _, err) = run(&["compare", &base, &cand, "--fail-on-regression"]);
    assert_eq!(
        code, 1,
        "the missing half of a rename fails the gate: {err}"
    );
}

/// @test JSON carries the labels, an explicit null p-value and both unmatched lists.
#[test]
fn compare_json_output() {
    let base = fixture("sample_bench.csv");
    let cand = fixture("compare_renamed_test.csv");
    let (code, out, _) = run(&["compare", &base, &cand, "--json"]);
    assert_eq!(code, 0);
    let parsed: serde_json::Value = serde_json::from_str(&out).expect("valid JSON");

    let results = parsed["results"].as_array().expect("results array");
    assert_eq!(results.len(), 2, "two tests are in both runs: {out}");
    assert_eq!(results[0]["test"], "Queue.Latency");
    assert_eq!(results[0]["classification"], "neutral");
    assert!(
        results[0]["p_value"].is_null(),
        "an unavailable p-value must be explicit: {out}"
    );
    assert_eq!(parsed["threshold_pct"], 5.0);
    assert_eq!(
        parsed["baseline_only"].as_array().expect("baseline_only"),
        &vec![serde_json::json!("Lock.Contended")]
    );
    assert_eq!(
        parsed["candidate_only"].as_array().expect("candidate_only"),
        &vec![serde_json::json!("Lock.Uncontended")]
    );
}

/// @test Markdown carries the CV columns, the unmatched lists and the rule.
#[test]
fn compare_markdown_output() {
    let base = fixture("sample_bench.csv");
    let cand = fixture("compare_renamed_test.csv");
    let (code, out, _) = run(&["compare", &base, &cand, "--markdown"]);
    assert_eq!(code, 0);
    assert!(out.contains("| Test |"));
    assert!(out.contains("|---"));
    assert!(out.contains("| Base CV | Cand CV |"), "{out}");
    assert!(
        !out.to_lowercase().contains("p-value"),
        "markdown still presents a p-value: {out}"
    );
    assert!(
        out.contains("Missing from the candidate (1): Lock.Contended"),
        "{out}"
    );
    assert!(
        out.contains("New in the candidate (1): Lock.Uncontended"),
        "{out}"
    );
    assert!(
        out.contains("median change against the 5.0% threshold"),
        "{out}"
    );
}

/// @test A threshold that is not a usable percentage is an error.
#[test]
fn compare_invalid_threshold_is_an_error() {
    let csv = fixture("sample_bench.csv");
    for threshold in ["--threshold=-5", "--threshold=nan"] {
        let (code, out, err) = run(&["compare", &csv, &csv, threshold]);
        assert_eq!(code, 1, "{threshold}: {err}");
        assert!(err.contains("--threshold"), "{threshold}: {err}");
        assert!(out.trim().is_empty(), "{threshold}: {out}");
    }
}

/* ----------------------------- Validate ----------------------------- */

/// @test Without a binary, validate on this host prints the presence-only
/// header and exits 0 whatever it finds.
#[test]
fn validate_runs_successfully() {
    let (code, out, _) = run(&["validate"]);
    assert_eq!(code, 0);
    assert!(out.contains("=== bench validate: profiling tools and settings on this host ==="));
    assert!(out.contains("Presence only"), "{out}");
}

/// Run `bench validate <args>` with PATH set to @p path; returns the exit
/// status, stdout and stderr.
fn run_validate_with_path(path: &Path, args: &[&str]) -> (i32, String, String) {
    let out = output_of(
        Command::new(bin())
            .arg("validate")
            .args(args)
            .env("PATH", path),
    );
    (
        out.status.code().unwrap_or(255),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// The row of `bench validate --json` output labelled @p label.
fn validate_row<'a>(rows: &'a serde_json::Value, label: &str) -> &'a serde_json::Value {
    rows.as_array()
        .expect("an array")
        .iter()
        .find(|r| r["label"] == label)
        .unwrap_or_else(|| panic!("no row {label}: {rows}"))
}

/// @test A tool whose --version starts a process that holds its output and
/// then exits (a bpftrace stand-in):
/// validate returns at once with the tool's version, and that process is
/// gone when it does.
#[test]
#[cfg(target_os = "linux")]
fn validate_version_probe_leaves_nothing_running() {
    let dir = tempfile::tempdir().expect("tempdir");
    let pid_file = dir.path().join("child.pid");
    write_executable(
        &dir.path().join("bpftrace"),
        &format!(
            "#!/bin/sh\n/bin/sleep 60 &\nprintf '%s\\n' \"$!\" > '{}'\nprintf 'bpftrace 1.2.3\\n'\nexit 0\n",
            pid_file.display()
        ),
    );
    let started = std::time::Instant::now();
    let (code, out, err) = run_validate_with_path(dir.path(), &["--json"]);
    let took = started.elapsed();
    let child: u32 = std::fs::read_to_string(&pid_file)
        .expect("the stand-in ran")
        .trim()
        .parse()
        .expect("a process id");
    let alive = still_running(child);
    assert_eq!(code, 0, "{err}");
    assert!(
        !alive,
        "the version probe's process {child} outlived bench validate"
    );
    assert!(took < std::time::Duration::from_secs(5), "{took:?}");
    let rows: serde_json::Value = serde_json::from_str(&out).expect("one JSON array");
    let detail = validate_row(&rows, "bpftrace")["detail"]
        .as_str()
        .unwrap_or_default()
        .to_string();
    assert!(detail.contains("(bpftrace 1.2.3)"), "{detail}");
}

/// @test bench validate started with SIGCHLD ignored, as a process started
/// with it ignored inherits it across exec, under which the system would reap
/// each tool as it exits: the version probe still reads the tool's version,
/// the process the tool left is gone when validate returns, and validate does
/// so at once. `validate_version_probe_leaves_nothing_running` is the same
/// with SIGCHLD at its default action.
#[test]
#[cfg(target_os = "linux")]
fn validate_started_with_sigchld_ignored_keeps_its_probes() {
    use std::os::unix::process::CommandExt;

    let dir = tempfile::tempdir().expect("tempdir");
    let pid_file = dir.path().join("child.pid");
    write_executable(
        &dir.path().join("bpftrace"),
        &format!(
            "#!/bin/sh\n/bin/sleep 60 &\nprintf '%s\\n' \"$!\" > '{}'\nprintf 'bpftrace 1.2.3\\n'\nexit 0\n",
            pid_file.display()
        ),
    );
    let mut command = Command::new(bin());
    command
        .arg("validate")
        .arg("--json")
        .env("PATH", dir.path());
    // SAFETY: the closure runs in the child between fork and exec and calls
    // only sigaction, which is async-signal-safe; a zeroed sigaction is a
    // valid value of the type, given the ignore handler.
    unsafe {
        command.pre_exec(|| {
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = libc::SIG_IGN;
            if libc::sigaction(libc::SIGCHLD, &action, std::ptr::null_mut()) == 0 {
                Ok(())
            } else {
                Err(std::io::Error::last_os_error())
            }
        });
    }
    let started = std::time::Instant::now();
    let out = output_of(&mut command);
    let took = started.elapsed();
    let child: u32 = std::fs::read_to_string(&pid_file)
        .expect("the stand-in ran")
        .trim()
        .parse()
        .expect("a process id");
    let alive = still_running(child);
    let (code, out, err) = (
        out.status.code().unwrap_or(255),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    );
    assert_eq!(code, 0, "{err}");
    assert!(
        !alive,
        "the version probe's process {child} outlived bench validate"
    );
    assert!(took < std::time::Duration::from_secs(5), "{took:?}");
    let rows: serde_json::Value = serde_json::from_str(&out).expect("one JSON array");
    let detail = validate_row(&rows, "bpftrace")["detail"]
        .as_str()
        .unwrap_or_default()
        .to_string();
    assert!(detail.contains("(bpftrace 1.2.3)"), "{detail}");
}

/// @test Without a binary validate reports tool-presence facts: a found
/// tool is OK with its path and the version its --version prints, a file
/// without an execute bit and an absent tool are WARN, perf that does not
/// run is WARN, the gperftools row names the analyzer PATH gives (pprof when
/// there is no google-pprof), Nsight Compute has its own row, and no row is
/// FAIL. The header says access and modes are the doctor's.
#[test]
fn validate_without_binary_reports_facts() {
    let dir = tempfile::tempdir().expect("tempdir");
    let tools = dir.path().join("tools");
    std::fs::create_dir_all(&tools).expect("mkdir");
    write_executable(&tools.join("valgrind"), "#!/bin/sh\necho valgrind-3.99.0\n");
    write_executable(
        &tools.join("ncu"),
        "#!/bin/sh\necho 'NVIDIA (R) Nsight Compute Command Line Profiler'\necho 'Copyright (c) 2018-2099'\necho 'Version 2099.1.0.0 (build 1)'\n",
    );
    write_executable(
        &tools.join("perf"),
        "#!/bin/sh\necho 'WARNING: perf not found for kernel 9.9' >&2\nexit 2\n",
    );
    write_executable(&tools.join("pprof"), "#!/bin/sh\nexit 2\n");
    std::fs::write(tools.join("heaptrack"), "#!/bin/sh\necho heaptrack 9.9\n").expect("write");

    let (code, out, err) = run_validate_with_path(&tools, &[]);
    assert_eq!(code, 0, "{err}");
    assert!(
        out.contains("Presence only: whether each profiler can run here, and in which"),
        "{out}"
    );

    let (code, out, err) = run_validate_with_path(&tools, &["--json"]);
    assert_eq!(code, 0, "{err}");
    let rows: serde_json::Value = serde_json::from_str(&out).expect("one JSON array");
    for row in rows.as_array().expect("an array") {
        assert!(row["status"] == "ok" || row["status"] == "warn", "{row}");
    }
    let t = tools.display();
    let valgrind = validate_row(&rows, "valgrind (callgrind/massif/memcheck/helgrind)");
    assert_eq!(valgrind["status"], "ok");
    assert_eq!(
        valgrind["detail"],
        format!(
            "installed at {t}/valgrind (valgrind-3.99.0); access and modes: bench doctor <binary>"
        )
    );
    let ncu = validate_row(&rows, "Nsight Compute");
    assert_eq!(ncu["status"], "ok");
    assert!(
        ncu["detail"]
            .as_str()
            .unwrap()
            .contains("(Version 2099.1.0.0 (build 1))"),
        "{ncu}"
    );
    let nsys = validate_row(&rows, "Nsight Systems");
    assert_eq!(nsys["status"], "warn");
    assert!(
        nsys["detail"]
            .as_str()
            .unwrap()
            .starts_with("nsys not found on PATH"),
        "{nsys}"
    );
    let heaptrack = validate_row(&rows, "heaptrack");
    assert_eq!(heaptrack["status"], "warn");
    assert!(
        heaptrack["detail"]
            .as_str()
            .unwrap()
            .starts_with(&format!("{t}/heaptrack is not an executable file")),
        "{heaptrack}"
    );
    // The analyzer's row: what jeprof is for, never that it gives profiling.
    let jeprof = validate_row(&rows, "jeprof (reads jemalloc's dumps)");
    assert_eq!(jeprof["status"], "warn");
    assert_eq!(
        jeprof["detail"],
        "jeprof not found on PATH; install it (Debian and Ubuntu: libjemalloc-dev) to read \
         jemalloc's heap dumps; whether jemalloc profiles here: bench doctor <binary> \
         --profile jemalloc"
    );
    let perf = validate_row(&rows, "perf");
    assert_eq!(perf["status"], "warn");
    assert!(
        perf["detail"]
            .as_str()
            .unwrap()
            .starts_with(&format!("{t}/perf does not run")),
        "{perf}"
    );
    let gperf = validate_row(&rows, "gperftools");
    assert_eq!(gperf["status"], "ok");
    assert!(
        gperf["detail"].as_str().unwrap().starts_with(&format!(
            "--profile gperf --profile-analyze runs {t}/pprof;"
        )),
        "{gperf}"
    );
    assert_eq!(validate_row(&rows, "compute-sanitizer")["status"], "warn");

    // With both analyzers, google-pprof is the one the analysis runs, as the
    // benchmark chooses it, wherever PATH puts pprof.
    let later = dir.path().join("later");
    std::fs::create_dir_all(&later).expect("mkdir");
    write_executable(
        &later.join("google-pprof"),
        "#!/bin/sh\necho 'pprof (part of gperftools 9.9)'\n",
    );
    let path = std::env::join_paths([&tools, &later]).expect("join");
    let (code, out, err) = run_validate_with_path(Path::new(&path), &["--json"]);
    assert_eq!(code, 0, "{err}");
    let rows: serde_json::Value = serde_json::from_str(&out).expect("one JSON array");
    assert_eq!(
        validate_row(&rows, "gperftools")["detail"],
        format!(
            "--profile gperf --profile-analyze runs {}/google-pprof (pprof (part of gperftools \
             9.9)); collection needs libprofiler in the binary: bench doctor <binary>",
            later.display()
        )
    );
}

/// @test With a binary validate shows the host facts and the binary's own
/// default-mode rows at advisory severity: a failing row is WARN "not usable
/// here:" with the doctor's message and hint, and the exit is 0.
#[test]
fn validate_with_binary_is_advisory() {
    let dir = tempfile::tempdir().expect("tempdir");
    let bench = doctor_stand_in(dir.path(), DOCTOR_DOC);
    let b = bench.to_string_lossy().into_owned();

    let (code, out, err) = run(&["validate", &b]);
    assert_eq!(code, 0, "{err}");
    assert!(
        out.contains(&format!("=== bench validate: {b} on this host ===")),
        "{out}"
    );
    assert!(
        out.contains(
            "offcpu                         not usable here: missing: bpftrace not found on PATH\n"
        ),
        "{out}"
    );
    assert!(
        out.contains(&format!("\n  {:<37} apt install bpftrace\n", "")),
        "{out}"
    );

    let (code, out, err) = run(&["validate", &b, "--json"]);
    assert_eq!(code, 0, "{err}");
    let rows: serde_json::Value = serde_json::from_str(&out).expect("one JSON array");
    let labels: Vec<&str> = rows
        .as_array()
        .expect("an array")
        .iter()
        .map(|r| r["label"].as_str().unwrap())
        .collect();
    assert_eq!(
        labels,
        [
            "ASLR",
            "FlameGraph",
            "perf_event_paranoid",
            "perf",
            "offcpu"
        ]
    );
    assert_eq!(
        validate_row(&rows, "perf"),
        &serde_json::json!({"label": "perf", "status": "ok", "detail": "perf stat counted"})
    );
    assert_eq!(
        validate_row(&rows, "offcpu"),
        &serde_json::json!({"label": "offcpu", "status": "warn",
            "detail": "not usable here: missing: bpftrace not found on PATH",
            "hint": "apt install bpftrace"})
    );
    let argv = std::fs::read_to_string(dir.path().join("argv.log")).unwrap_or_default();
    assert_eq!(argv, "--profile-check-json\n--profile-check-json\n");
}

/// @test A binary named without a directory is the file in the working
/// directory, for bench validate and bench doctor alike, not a program looked
/// up on PATH.
#[test]
fn validate_and_doctor_start_a_bare_file_name() {
    let dir = tempfile::tempdir().expect("tempdir");
    doctor_stand_in(dir.path(), DOCTOR_DOC);
    for args in [
        vec!["validate", "doctor_bench", "--json"],
        vec!["doctor", "doctor_bench", "--json"],
        vec!["doctor", "doctor_bench"],
    ] {
        let out = output_of(Command::new(bin()).args(&args).current_dir(dir.path()));
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(0), "{args:?}: {err}");
    }
    let argv = std::fs::read_to_string(dir.path().join("argv.log")).unwrap_or_default();
    assert_eq!(
        argv,
        "--profile-check-json\n--profile-check-json\n--profile-check\n"
    );
}

/// @test A binary that is missing, does not start, prints no JSON document
/// (with how it ended and its last stderr line), or prints one without
/// usable backend rows is an operational error: exit 1 with the cause on
/// stderr and nothing on stdout, with or without --json.
#[test]
fn validate_operational_errors_exit_one() {
    let dir = tempfile::tempdir().expect("tempdir");
    let missing = dir.path().join("missing");
    let plain = dir.path().join("plain");
    std::fs::write(&plain, "#!/bin/sh\n").expect("write");
    let unloadable = dir.path().join("unloadable");
    write_executable(
        &unloadable,
        "#!/bin/sh\necho 'error while loading shared libraries: libbench.so' >&2\nexit 127\n",
    );
    let mut cases = vec![
        (missing, "binary not found".to_string()),
        (plain.clone(), format!("{} did not start", plain.display())),
        (
            unloadable.clone(),
            format!(
                "{} --profile-check-json printed no valid doctor document (exit status 127; \
                 stderr: error while loading shared libraries: libbench.so)",
                unloadable.display()
            ),
        ),
    ];
    for (name, doc, cause) in [
        (
            "garbage",
            "not json\n",
            "printed no valid doctor document (exit status 0)",
        ),
        (
            "no_rows",
            "{\"binary\": {}}\n",
            "printed no usable doctor document: it has no \"backends\" array",
        ),
        (
            "bad_status",
            "{\"backends\": [{\"name\": \"perf\", \"status\": \"bogus\"}]}\n",
            "backend row 'perf' has status \"bogus\"",
        ),
    ] {
        let sub = dir.path().join(name);
        std::fs::create_dir_all(&sub).expect("mkdir");
        cases.push((doctor_stand_in(&sub, doc), cause.to_string()));
    }
    for (binary, cause) in cases {
        let b = binary.to_string_lossy().into_owned();
        for json in [false, true] {
            let mut args = vec!["validate", b.as_str()];
            if json {
                args.push("--json");
            }
            let (code, out, err) = run(&args);
            assert_eq!(code, 1, "{args:?}: {err}");
            assert!(err.contains(&cause), "{args:?}: {err}");
            assert!(out.is_empty(), "{args:?}: {out}");
        }
    }
}

/* ----------------------------- GPU Env ----------------------------- */

/// @test gpu-env prints its report and exits 1 without an nvidia-smi.
#[test]
fn gpu_env_exits_1_without_a_gpu() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (code, out, _) = run_without_tools(dir.path(), &["gpu-env"]);
    assert_eq!(code, 1);
    assert!(out.contains("GPU Environment Check"));
    assert!(out.contains("passed"));
}

/// @test On any host gpu-env --json exits 1 where a row says fail, else 0.
#[test]
fn gpu_env_json_output() {
    let (code, out, _) = run(&["gpu-env", "--json"]);
    assert_eq!(code, i32::from(out.contains(r#""status": "fail""#)));
    let parsed: serde_json::Value = serde_json::from_str(&out).expect("valid JSON");
    assert!(parsed.is_array());
    // Should always have at least nvidia-smi, driver, toolkit checks
    assert!(parsed.as_array().unwrap().len() >= 3);
}

/* ----------------------------- GPU Lock ----------------------------- */

#[test]
fn gpu_lock_lock_help() {
    let (code, out, _) = run(&["gpu-lock", "lock", "--help"]);
    assert_eq!(code, 0);
    assert!(out.contains("freq") || out.contains("device"));
}

/* ----------------------------- GPU Monitor ----------------------------- */

/// @test With a stderr no one reads, gpu-monitor snapshot -o loses its
/// "Snapshot saved" line and nothing else: the snapshot is written and the
/// run exits 0. A stand-in nvidia-smi, alone on PATH, reports one GPU.
#[test]
fn gpu_monitor_snapshot_to_a_file_keeps_its_status_with_a_stderr_no_one_reads() {
    let dir = tempfile::tempdir().expect("tempdir");
    let tools = dir.path().join("tools");
    std::fs::create_dir_all(&tools).expect("create tools dir");
    write_executable(
        &tools.join("nvidia-smi"),
        "#!/bin/sh\ncase \"$1\" in\n  --query-gpu) echo '0, Stand-in GPU, 40, 50.5, 100, 1000, \
         2000, 1500, 10, 100, 0, 0, N/A, P8' ;;\n  --query-gpu=*) echo 'Not Active' ;;\nesac\n",
    );
    let path = dir.path().join("snapshot.json");
    let out = output_with_stderr_no_one_reads(
        Command::new(bin())
            .args(["gpu-monitor", "snapshot", "-o"])
            .arg(&path)
            .env("PATH", &tools),
    );
    assert_eq!(out.status.code(), Some(0), "{:?}", out.status);
    let snapshot: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).expect("the snapshot"))
            .expect("the snapshot is JSON");
    assert_eq!(snapshot["devices"][0]["name"], "Stand-in GPU");
}

/* ----------------------------- Flamegraph ----------------------------- */

/// Stand-ins in `dir` for the tools `bench flamegraph` runs: perf, which logs
/// its arguments to `perf.args` and prints a sample line, and the FlameGraph
/// scripts (run with perl), which read their input and print a folded line or
/// an SVG.
fn flamegraph_stand_ins(dir: &Path) {
    write_executable(
        &dir.join("perf"),
        &format!(
            "#!/bin/sh\nprintf '%s\\n' \"$*\" >> '{}'\necho 'main 1 1: cpu-clock:u: work'\n",
            dir.join("perf.args").display()
        ),
    );
    std::fs::write(
        dir.join("stackcollapse-perf.pl"),
        "while (<STDIN>) {}\nprint \"main;work 1\\n\";\n",
    )
    .expect("write stackcollapse-perf.pl");
    std::fs::write(dir.join("difffolded.pl"), "print \"main;work 1 1\\n\";\n")
        .expect("write difffolded.pl");
    std::fs::write(
        dir.join("flamegraph.pl"),
        "while (<STDIN>) {}\nprint \"<svg/>\\n\";\n",
    )
    .expect("write flamegraph.pl");
}

/// A capture as `perf record --threads` writes one: a directory holding the
/// header file `data` and a stream per CPU.
fn threads_capture(dir: &Path, name: &str) -> PathBuf {
    let capture = dir.join(name);
    std::fs::create_dir(&capture).expect("create the capture");
    std::fs::write(capture.join("data"), b"PERFILE2").expect("write the header file");
    std::fs::write(capture.join("data.0"), b"").expect("write a stream");
    capture
}

/// `bench flamegraph <input> --output <svg> [--baseline <baseline>]` with the
/// stand-ins in `tools` first on PATH and as the FlameGraph scripts.
fn flamegraph(tools: &Path, input: &Path, svg: &Path, baseline: Option<&Path>) -> Output {
    let path = format!(
        "{}:{}",
        tools.display(),
        std::env::var("PATH").unwrap_or_default()
    );
    let mut command = Command::new(bin());
    command
        .arg("flamegraph")
        .arg(input)
        .arg("--output")
        .arg(svg)
        .env("FLAMEGRAPH_DIR", tools)
        .env("PATH", path);
    if let Some(baseline) = baseline {
        command.arg("--baseline").arg(baseline);
    }
    output_of(&mut command)
}

/// @test The directory `perf record --threads` writes is a capture to
/// `bench flamegraph` as perf.data is, as the input and as the baseline: each
/// goes to `perf script -i` whole, and the SVG is written.
#[test]
fn flamegraph_reads_a_threads_directory() {
    let tools = tempfile::tempdir().expect("tempdir");
    flamegraph_stand_ins(tools.path());
    let captures = tempfile::tempdir().expect("tempdir");
    let input = threads_capture(captures.path(), "after.data");
    let baseline = threads_capture(captures.path(), "before.data");
    for differential in [false, true] {
        let svg = captures.path().join(format!("flame_{differential}.svg"));
        let out = flamegraph(
            tools.path(),
            &input,
            &svg,
            differential.then_some(baseline.as_path()),
        );
        assert!(
            out.status.success(),
            "differential {differential}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(std::fs::read_to_string(&svg).expect("the SVG"), "<svg/>\n");
    }
    assert_eq!(
        std::fs::read_to_string(tools.path().join("perf.args")).expect("perf's arguments"),
        format!(
            "script -i {}\nscript -i {}\nscript -i {}\n",
            input.display(),
            baseline.display(),
            input.display()
        )
    );
}

/// @test A directory without the header file is no capture: `bench
/// flamegraph` refuses it, naming the two kinds of capture it takes, and runs
/// no perf.
#[test]
fn flamegraph_refuses_a_directory_without_its_header_file() {
    let tools = tempfile::tempdir().expect("tempdir");
    flamegraph_stand_ins(tools.path());
    let captures = tempfile::tempdir().expect("tempdir");
    let streams = captures.path().join("streams.data");
    std::fs::create_dir(&streams).expect("create the directory");
    std::fs::write(streams.join("data.0"), b"").expect("write a stream");
    let out = flamegraph(tools.path(), &streams, &captures.path().join("x.svg"), None);
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains(&format!(
            "input not found: {} (a perf.data file, or the directory perf record --threads \
             writes)",
            streams.display()
        )),
        "{err}"
    );
    assert!(!tools.path().join("perf.args").exists(), "perf ran");
}

/* ----------------------------- Error Cases ----------------------------- */

#[test]
fn summary_missing_file() {
    let (code, _, err) = run(&["summary", "/nonexistent/file.csv"]);
    assert_ne!(code, 0);
    assert!(err.contains("Error"));
}

#[test]
fn compare_missing_file() {
    let (code, _, err) = run(&["compare", "/nonexistent/a.csv", "/nonexistent/b.csv"]);
    assert_ne!(code, 0);
    assert!(err.contains("Error"));
}

#[test]
fn invalid_sort_column() {
    let csv = fixture("sample_bench.csv");
    let (code, _, err) = run(&["summary", &csv, "--sort", "bogus"]);
    assert_ne!(code, 0);
    assert!(err.contains("unknown sort column"));
}

/* ----------------------------- Run: Missing Wrapper ----------------------------- */

/// Run `bench` with a PATH that resolves nothing, from an empty working
/// directory so a relative `bench-out/` cannot land in the source tree.
fn run_without_tools(cwd: &std::path::Path, args: &[&str]) -> (i32, String, String) {
    let empty_path = cwd.join("empty-path");
    std::fs::create_dir_all(&empty_path).expect("create empty PATH dir");
    let out = output_of(
        Command::new(bin())
            .args(args)
            .env("PATH", &empty_path)
            .current_dir(cwd),
    );
    (
        out.status.code().unwrap_or(255),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// @test A wrapped profile whose wrapper is absent fails by naming the wrapper and the profile.
#[test]
fn run_profile_names_missing_wrapper() {
    // The benchmark argument only has to be an existing file: the wrapper is
    // checked before anything is spawned.
    let target = bin().to_string_lossy().into_owned();
    for (profile, program) in [
        ("callgrind", "valgrind"),
        ("massif", "valgrind"),
        ("memcheck", "valgrind"),
        ("helgrind", "valgrind"),
        ("heaptrack", "heaptrack"),
        ("compute-sanitizer", "compute-sanitizer"),
        ("nsight", "nsys"),
        ("ncu", "ncu"),
    ] {
        let dir = tempfile::tempdir().expect("tempdir");
        let (code, _, err) = run_without_tools(dir.path(), &["run", &target, "--profile", profile]);
        assert_ne!(code, 0, "--profile {profile}: exit status");
        assert!(
            err.contains(&format!("'{program}'")),
            "--profile {profile}: stderr should name '{program}': {err}"
        );
        assert!(
            err.contains(&format!("--profile {profile}")),
            "--profile {profile}: stderr should name the profile: {err}"
        );
        assert!(
            !err.contains("No such file or directory"),
            "--profile {profile}: raw OS error leaked: {err}"
        );
    }
}

/// @test A wrapper that PATH finds without an execute bit is named with its
/// path and the request before anything starts: no raw permission error, no
/// artifact directory.
#[test]
fn run_names_a_non_executable_wrapper() {
    let target = bin().to_string_lossy().into_owned();
    let dir = tempfile::tempdir().expect("tempdir");
    let tools = dir.path().join("tools");
    std::fs::create_dir_all(&tools).expect("mkdir");
    let valgrind = tools.join("valgrind");
    std::fs::write(&valgrind, "#!/bin/sh\nexit 0\n").expect("write");
    let out = output_of(
        Command::new(bin())
            .args(["run", &target, "--profile", "massif"])
            .env("PATH", &tools)
            .current_dir(dir.path()),
    );
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert!(
        err.contains(&format!(
            "'valgrind' at {} is not executable; --profile massif runs the benchmark under it",
            valgrind.display()
        )),
        "{err}"
    );
    assert!(!err.contains("Permission denied"), "{err}");
    assert!(!dir.path().join("bench-out").exists());
}

/// @test A missing wrapper leaves no artifact directory behind.
#[test]
fn run_profile_missing_wrapper_creates_no_artifacts() {
    let target = bin().to_string_lossy().into_owned();
    let dir = tempfile::tempdir().expect("tempdir");
    let out_dir = dir.path().join("artifacts");
    let out_arg = out_dir.to_string_lossy().into_owned();
    let (code, _, _) = run_without_tools(
        dir.path(),
        &[
            "run",
            &target,
            "--profile",
            "callgrind",
            "--profile-output-dir",
            &out_arg,
        ],
    );
    assert_ne!(code, 0);
    assert!(
        !out_dir.exists(),
        "artifact directory created for a run that never started"
    );
    assert!(!dir.path().join("bench-out").exists());
}

/// @test --taskset without the taskset program fails by naming it.
#[test]
fn run_taskset_names_missing_program() {
    let target = bin().to_string_lossy().into_owned();
    let dir = tempfile::tempdir().expect("tempdir");
    let (code, _, err) = run_without_tools(dir.path(), &["run", &target, "--taskset", "0"]);
    assert_ne!(code, 0);
    assert!(
        err.contains("'taskset'"),
        "stderr should name taskset: {err}"
    );
    assert!(
        !err.contains("No such file or directory"),
        "raw OS error leaked: {err}"
    );
}

/* ----------------------------- Run: Analyze ----------------------------- */

/// @test bench run --analyze refuses, before printing it, a summary bench summary
/// refuses; the run's own output stays on stdout whether or not the summary follows.
#[test]
fn run_analyze_refuses_an_unreadable_measurement() {
    let dir = tempfile::tempdir().expect("tempdir");
    let written = dir.path().join("results.csv");
    let written_arg = written.to_string_lossy().into_owned();
    for (i, (source, code)) in [("sample_bench.csv", 0), ("compare_cv_malformed.csv", 1)]
        .into_iter()
        .enumerate()
    {
        // A stand-in benchmark that prints a line and copies a fixture to
        // where --csv points.
        let fake = dir.path().join(format!("fake_bench_{i}"));
        let script = format!(
            "#!/bin/sh\necho 'stand-in benchmark ran'\nwhile [ \"$#\" -gt 0 ]; do\n  if [ \"$1\" = --csv ]; then cp '{}' \"$2\"; fi\n  shift\ndone\n",
            fixture(source)
        );
        write_executable(&fake, &script);

        let out = output_of(
            Command::new(bin())
                .args([
                    "run",
                    &fake.to_string_lossy(),
                    "--csv",
                    &written_arg,
                    "--analyze",
                ])
                .current_dir(dir.path()),
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(code), "{source}: {stderr}");
        // The run's own output is not held back when the analysis is refused.
        assert!(stdout.contains("Running: "), "{source}: {stdout}");
        assert!(
            stdout.contains("stand-in benchmark ran"),
            "{source}: {stdout}"
        );
        if code == 0 {
            assert!(stdout.contains("--- Post-run analysis ---"), "{stdout}");
            assert!(stdout.contains("Queue.Latency"), "{stdout}");
        } else {
            assert!(!stdout.contains("Post-run analysis"), "{stdout}");
            assert!(
                stderr.contains(&format!(
                    "{written_arg}, line 3: test 'Queue.Latency' has wallCV 'garbage', which is not a number"
                )),
                "{stderr}"
            );
        }
    }
}

/* ----------------------------- Run: Wrap Folder ----------------------------- */

/// @test A wrapped run tells the benchmark which folder holds the wrap's output.
#[test]
fn run_wrapped_exports_wrap_folder_to_child() {
    // A stand-in for valgrind that records what the runner exported and
    // exits cleanly; built from shell builtins because PATH holds only it.
    let dir = tempfile::tempdir().expect("tempdir");
    let tools = dir.path().join("tools");
    std::fs::create_dir_all(&tools).expect("create tools dir");
    let record = dir.path().join("exported.txt");
    let script = format!(
        "#!/bin/sh\nprintf '%s\\n%s\\n' \"$VERNIER_EXTERNAL_WRAP\" \"$VERNIER_EXTERNAL_WRAP_DIR\" > '{}'\n\
         for a in \"$@\"; do case \"$a\" in --massif-out-file=*) echo heap > \"${{a#*=}}\" ;; esac; done\n",
        record.display()
    );
    let fake = tools.join("valgrind");
    write_executable(&fake, &script);

    let target = bin();
    let stem = target.file_stem().unwrap().to_string_lossy().into_owned();
    let out = output_of(
        Command::new(bin())
            .args(["run", &target.to_string_lossy(), "--profile", "massif"])
            .env("PATH", &tools)
            .current_dir(dir.path()),
    );
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let exported = std::fs::read_to_string(&record).expect("fake valgrind ran");
    let mut lines = exported.lines();
    assert_eq!(lines.next(), Some("massif"));
    assert_eq!(
        lines.next(),
        Some(format!("bench-out/{stem}.massif").as_str()),
        "VERNIER_EXTERNAL_WRAP_DIR must name the folder the wrap writes into"
    );
    assert!(dir.path().join(format!("bench-out/{stem}.massif")).is_dir());
}

/* ----------------------------- Run: Benchmark Exit ----------------------------- */

/// @test bench run names how the benchmark ended -- its status, its signal, or,
/// for status 4, the failed profile request -- and exits 1 itself each time.
#[test]
fn run_reports_the_benchmark_exit_status() {
    let dir = tempfile::tempdir().expect("tempdir");
    for (i, (body, code, expected)) in [
        ("exit 0", 0, ""),
        ("exit 1", 1, "Error: the benchmark exited with status 1\n"),
        (
            "exit 4",
            1,
            "Error: the requested profile failed (the benchmark's report above says why); \
             the benchmark exited with status 4\n",
        ),
        (
            "kill -9 $$",
            1,
            "Error: the benchmark was ended by signal 9\n",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        // A stand-in benchmark that prints a line and ends as the case says.
        let fake = dir.path().join(format!("fake_bench_{i}"));
        let script = format!("#!/bin/sh\necho 'stand-in benchmark ran'\n{body}\n");
        write_executable(&fake, &script);

        let out = output_of(
            Command::new(bin())
                .args(["run", &fake.to_string_lossy()])
                .current_dir(dir.path()),
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(code), "{body}: {stderr}");
        assert!(
            stdout.contains("stand-in benchmark ran"),
            "{body}: {stdout}{stderr}"
        );
        assert!(stderr.ends_with(expected), "{body}: {stderr}");
        assert!(!stderr.contains("parse error"), "{body}: {stderr}");
    }
}

/// Start @p command with SIGCHLD ignored, as a process started with it
/// ignored inherits it across exec.
fn start_with_sigchld_ignored(command: &mut Command) {
    use std::os::unix::process::CommandExt;

    // SAFETY: the closure runs in the child between fork and exec and calls
    // only sigaction, which is async-signal-safe; a zeroed sigaction is a
    // valid value of the type, given the ignore handler.
    unsafe {
        command.pre_exec(|| {
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = libc::SIG_IGN;
            if libc::sigaction(libc::SIGCHLD, &action, std::ptr::null_mut()) == 0 {
                Ok(())
            } else {
                Err(std::io::Error::last_os_error())
            }
        });
    }
}

/// @test bench run and bench doctor started with SIGCHLD ignored, under which
/// the system would reap the benchmark as it exits and leave nothing to
/// wait for: bench run still reports how the benchmark ended, as
/// `run_reports_the_benchmark_exit_status` does with SIGCHLD at its default
/// action, and starts the benchmark with SIGCHLD at its default action; bench
/// doctor exits with its binary's status.
#[test]
#[cfg(target_os = "linux")]
fn run_and_doctor_started_with_sigchld_ignored_read_the_status() {
    let dir = tempfile::tempdir().expect("tempdir");
    let started = |args: &[&str]| {
        let mut command = Command::new(bin());
        command.args(args).current_dir(dir.path());
        start_with_sigchld_ignored(&mut command);
        let out = output_of(&mut command);
        (
            out.status.code(),
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    };

    for (i, (body, code, expected)) in [
        ("exit 0", 0, ""),
        ("exit 1", 1, "Error: the benchmark exited with status 1\n"),
    ]
    .into_iter()
    .enumerate()
    {
        let fake = dir.path().join(format!("fake_bench_{i}"));
        write_executable(
            &fake,
            &format!("#!/bin/sh\necho 'stand-in benchmark ran'\n{body}\n"),
        );
        let (status, stdout, stderr) = started(&["run", &fake.to_string_lossy()]);
        assert_eq!(status, Some(code), "{body}: {stderr}");
        assert!(
            stdout.contains("stand-in benchmark ran"),
            "{body}: {stdout}{stderr}"
        );
        assert!(stderr.ends_with(expected), "{body}: {stderr}");
    }

    // A benchmark that prints its own /proc status, signals ignored included
    // (cat, which leaves them as it found them, unlike a shell).
    let fake = dir.path().join("fake_bench_status");
    write_executable(&fake, "#!/bin/cat /proc/self/status\n");
    let (status, stdout, stderr) = started(&["run", &fake.to_string_lossy()]);
    assert_eq!(status, Some(0), "{stderr}");
    let ignored = stdout
        .lines()
        .find_map(|line| line.strip_prefix("SigIgn:"))
        .and_then(|hex| u64::from_str_radix(hex.trim(), 16).ok())
        .unwrap_or_else(|| panic!("no SigIgn line in {stdout}"));
    assert_eq!(
        ignored & (1 << (libc::SIGCHLD - 1)),
        0,
        "the benchmark started with SIGCHLD ignored"
    );

    let doctor = dir.path().join("doctor_bench");
    write_executable(&doctor, "#!/bin/sh\necho 'text doctor'\nexit 3\n");
    let (status, stdout, stderr) = started(&["doctor", &doctor.to_string_lossy()]);
    assert_eq!(status, Some(3), "{stderr}");
    assert!(stdout.contains("text doctor"), "{stdout}{stderr}");
}

/// @test The Running: line, run by a shell, gives the benchmark the words
/// bench run gave it, each whole. A word that a shell reads as it is written
/// is printed so.
#[test]
fn run_prints_a_command_a_shell_reads_back_word_for_word() {
    let dir = tempfile::tempdir().expect("tempdir");
    let bench = dir.path().join("it's my bench");
    write_executable(&bench, "#!/bin/sh\nprintf '[%s]' \"$@\"\n");
    // A file whose name the filter's wildcard matches.
    std::fs::write(dir.path().join("--gtest_filter=A.b"), "").expect("write");
    let words = [
        "$HOME.csv",
        "",
        "one\tword",
        "--gtest_filter=A.*",
        "a;b&c|d>e#f~g`h`\\",
        "\x1b[1m",
        "--csv=out/run-1.csv",
    ];
    let given = words.map(|word| format!("[{word}]")).concat();
    let read = |command: &mut Command| {
        let out = output_of(command.current_dir(dir.path())).stdout;
        String::from_utf8(out).expect("UTF-8")
    };
    let out = read(
        Command::new(bin())
            .arg("run")
            .arg(&bench)
            .arg("--")
            .args(words),
    );
    let (line, started) = out.split_once('\n').expect("the Running: line");
    assert_eq!(started, given);
    let command = line.strip_prefix("Running: ").expect("the command");
    assert!(command.ends_with(" --csv=out/run-1.csv"), "{command}");
    assert_eq!(read(Command::new("sh").args(["-c", command])), given);
}

/// @test A benchmark is sent SIGTERM when its bench run is killed: a stand-in
/// that waits for a line has ended before the line comes. One started with
/// SIGTERM ignored or blocked runs on.
#[test]
#[cfg(target_os = "linux")]
fn run_that_is_killed_signals_its_benchmark() {
    use std::io::{BufRead, BufReader, Read, Write};

    let dir = tempfile::tempdir().expect("tempdir");
    let fake = dir.path().join("fake_bench");
    write_executable(&fake, "#!/bin/sh\necho started; read line; echo survived\n");
    for (sigterm, after) in [
        ("--default-signal=TERM", ""),
        ("--ignore-signal=TERM", "survived\n"),
        ("--block-signal=TERM", "survived\n"),
    ] {
        let mut bench = {
            let _gate = START_GATE.read().unwrap_or_else(|e| e.into_inner());
            Command::new("env")
                .args([sigterm.as_ref(), bin().as_os_str()])
                .args(["run".as_ref(), fake.as_os_str()])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .expect("spawn bench")
        };
        let mut line_in = bench.stdin.take().expect("a pipe");
        let mut out = BufReader::new(bench.stdout.take().expect("a pipe"));
        let mut seen = String::new();
        while !seen.ends_with("started\n") {
            assert_ne!(out.read_line(&mut seen).expect("read"), 0, "{seen}");
        }
        bench.kill().expect("kill bench");
        bench.wait().expect("wait for bench");
        let _ = line_in.write_all(b"a line\n");
        let mut rest = String::new();
        out.read_to_string(&mut rest).expect("read");
        assert_eq!(rest, after, "{sigterm}");
    }
}

/* ----------------------------- Run: Routes ----------------------------- */

/// A private PATH holding recording stand-ins for wrapper programs, and a
/// stand-in benchmark. Every stand-in appends one line to `log` -- its name,
/// the wrap variable it was given, and its arguments -- and exits 0; a
/// wrapper does not start the benchmark, whose argv is what is under test,
/// but heaptrack, which runs the program after its `-o` value with the
/// command heaptrack 1.3's script runs it with (`"$client" "$@"`), logs the
/// shell it ran under (`heaptrack ran <program> under <bash or sh>`) and ends
/// with that program's status, as heaptrack 1.5 does (`FAKE_HEAPTRACK=
/// drops-status` ends with 0 whatever the program returned, as heaptrack 1.3's
/// script does, or, for a program other than one of the probe's (`/bin/false`,
/// `/bin/true`, `/bin/sh`), with `FAKE_HEAPTRACK_EXIT`, as that script does
/// when its trace compressor fails; `drops-status-unkeyed` runs every program
/// with another command, `drops-status-unkeyed-benchmark` all but the
/// probe's, and `drops-status-inverted` runs each as `! "$client" "$@"`, so a
/// shell reads the inverse of its status). The rig's PATH also holds `bash`.
/// A wrapper writes the output file its arguments name, as the tool would
/// (`FAKE_WRITE=none` writes nothing, `FAKE_WRITE=empty` an empty file), and
/// `nsys stats` prints a summary line (`FAKE_NSYS_STATS=fail` fails instead,
/// `no-kernels` prints what nsys printed for a report without kernels),
/// and `callgrind_annotate` one line naming its profile (`FAKE_ANNOTATE=fail`
/// fails instead). `FAKE_NSYS_STATS=leave`: each `nsys stats` also leaves a
/// process holding its output, its pid added to `nsys_left.pids`;
/// `FAKE_NSYS_STATS=wait`: the first one waits on a process it started (pids
/// in `nsys_stats.pid` and `nsys_started.pid`). valgrind reads its output option's value as valgrind does
/// (valgrind 3.18.1, recorded runs): `%%` is one `%`, `%p` its process id,
/// and any other `%` is refused with status 1. compute-sanitizer is
/// `SANITIZER_STAND_IN`. ncu's report holds the list its `--metrics` was
/// given, and `ncu --import` prints the per-kernel summary in ncu's columns,
/// a row for each name of that list but those `FAKE_NCU_LACKS` names (a comma
/// list), which ncu leaves out without a word; `FAKE_NCU_IMPORT=fail` fails
/// as ncu does for a file it cannot open, `no-summary` prints nothing,
/// `garbled` a record longer than its header, and `gone` has the capture
/// remove ncu, so the import cannot start.
struct RouteRig {
    dir: tempfile::TempDir,
    log: std::path::PathBuf,
    bench: std::path::PathBuf,
}

/// A compute-sanitizer stand-in (bash, for its pattern replacement) that
/// writes the report `FAKE_SANITIZER` names, in the real tool's words
/// (compute-sanitizer 2025.4.0, recorded runs; racecheck's warning lines take
/// the form of its recorded error lines), and ends as the tool does: errors
/// found end with its `--error-exitcode` value (0 without one, the tool's
/// default), otherwise with the benchmark's own status. It reads its
/// `--log-file` value as the tool does: a relative name is first joined to
/// its working directory, then `%%` is one `%` and any other `%` is refused,
/// with status 255 and no report.
const SANITIZER_STAND_IN: &str = r#"#!/bin/bash
echo "compute-sanitizer wrap=$VERNIER_EXTERNAL_WRAP $*" >> '{log}'
log=""
ec=0
prev=""
for a in "$@"; do
  [ "$prev" = --log-file ] && log="$a"
  [ "$prev" = --error-exitcode ] && ec="$a"
  prev="$a"
done
[[ -n "$log" && "$log" != /* ]] && log="$(pwd -P)/$log"
if [[ "${log//\%\%/}" == *%* ]]; then
  echo "fake compute-sanitizer: a '%' macro in the log path $log" >&2
  exit 255
fi
log="${log//\%\%/%}"
report() { printf '========= %s\n' 'COMPUTE-SANITIZER' "$@" > "$log"; }
case "${FAKE_SANITIZER:-clean}" in
  clean) report 'ERROR SUMMARY: 0 errors'; exit 0 ;;
  findings) report 'Invalid __global__ write of size 4 bytes' 'ERROR SUMMARY: 1 error'; exit "$ec" ;;
  app-fail) report 'Target application returned an error' 'ERROR SUMMARY: 0 errors'; exit 1 ;;
  app-fail-findings)
    report 'Invalid __global__ write of size 4 bytes' 'Target application returned an error' \
      'ERROR SUMMARY: 3 errors'
    [ "$ec" = 0 ] && exit 1
    exit "$ec" ;;
  collision) report 'Target application returned an error' 'ERROR SUMMARY: 0 errors'; exit 5 ;;
  abnormal)
    report "Error: process didn't terminate successfully" 'Target application returned an error' \
      'ERROR SUMMARY: 0 errors'
    exit 9 ;;
  race-clean) report 'RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)'; exit 0 ;;
  race-findings)
    report 'Error: Race reported between Write access at k(int *, int)+0x70' \
      '    and Write access at k(int *, int)+0x70 [63 hazards]' '' \
      'RACECHECK SUMMARY: 1 hazard displayed (1 error, 0 warnings)'
    exit "$ec" ;;
  race-warnings)
    report 'Warning: Race reported between Read access at k(int *, int)+0x60' \
      '    and Write access at k(int *, int)+0x70 [2 hazards]' '' \
      'RACECHECK SUMMARY: 1 hazard displayed (0 errors, 1 warning)'
    exit 0 ;;
  race-warnings-findings)
    report 'Error: Race reported between Write access at k(int *, int)+0x70' \
      '    and Write access at k(int *, int)+0x70 [63 hazards]' '' \
      'Warning: Race reported between Read access at k(int *, int)+0x60' \
      '    and Write access at k(int *, int)+0x70 [2 hazards]' '' \
      'RACECHECK SUMMARY: 2 hazards displayed (1 error, 1 warning)'
    exit "$ec" ;;
  print-limit)
    report 'Invalid __global__ write of size 4 bytes' 'ERROR SUMMARY: 259 errors' \
      'ERROR SUMMARY: 159 errors were not printed. Use --print-limit option to adjust the number of printed errors'
    exit "$ec" ;;
  startup) report 'Error: Target application terminated before first instrumented API call'; exit 255 ;;
  truncated) report 'Invalid __global__ write of size 4 bytes'; exit "${FAKE_SANITIZER_EXIT:-5}" ;;
  no-report) exit 5 ;;
esac
"#;

/// What nsys 2025.3.2 printed for `nsys stats --report cuda_gpu_kern_sum
/// --format csv` on the export of a report without kernels
/// (fixtures/nsight/README.md): the stand-in nsys replays it for every summary
/// under `FAKE_NSYS_STATS=no-kernels`.
const NO_KERNELS_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/nsight/nsys_stats_no_kernels.out"
);

fn route_rig(programs: &[&str]) -> RouteRig {
    let dir = tempfile::tempdir().expect("tempdir");
    let tools = dir.path().join("tools");
    std::fs::create_dir_all(&tools).expect("create tools dir");
    let log = dir.path().join("argv.log");
    let write = |path: &std::path::Path, name: &str| {
        let script = format!(
            r#"#!/bin/sh
echo "{name} wrap=$VERNIER_EXTERNAL_WRAP $*" >> '{log}'
# heaptrack's options that keep its viewer closed; without them it opens the
# heaptrack_gui beside it once it has recorded, as its script does at its end.
if [ "{name}" = heaptrack ]; then
  viewer="${{0%/*}}/heaptrack_gui"
  interpreter="${{FAKE_HEAPTRACK_INTERPRETER:-$0}}"
  case "$1" in
    --help) echo "$FAKE_HEAPTRACK_HELP"; exit 0 ;;
    --record-only) viewer=""; shift ;;
    --raw) viewer=""; raw=.raw; shift; echo "  gzip -dc < trace | $interpreter | gzip -c > trace" ;;
  esac
  if [ -z "$raw" ] && [ ! -f "$interpreter" ]; then
    echo "Could not find heaptrack interpreter executable: $interpreter"
    exit 1
  fi
fi
if [ "{name}" = nsys ] && [ "$1" = stats ]; then
  if [ "$FAKE_NSYS_STATS" = fail ]; then echo "fake nsys: cannot export the report" >&2; exit 1; fi
  if [ "$FAKE_NSYS_STATS" = no-kernels ]; then /bin/cat '{no_kernels}'; exit 0; fi
  if [ "$FAKE_NSYS_STATS" = leave ]; then /bin/sleep 60 & echo $! >> nsys_left.pids; fi
  if [ "$FAKE_NSYS_STATS" = wait ]; then
    /bin/sleep 60 &
    echo $! > nsys_started.pid
    echo $$ > nsys_stats.pid
    wait
  fi
  echo "fake summary"
  exit 0
fi
if [ "{name}" = callgrind_annotate ]; then
  if [ "$FAKE_ANNOTATE" = fail ]; then echo "fake annotate: cannot read the profile" >&2; exit 1; fi
  echo "fake annotation of $2"
  exit 0
fi
if [ "{name}" = ncu ] && [ "$1" = --import ]; then
  case "$FAKE_NCU_IMPORT" in
    fail) echo "==ERROR== The file does not exist or is not a regular file." >&2; exit 1 ;;
    no-summary) exit 0 ;;
    garbled) printf '"ID","Kernel Name","Metric Name"\n"0","k","m","extra"\n'; exit 0 ;;
  esac
  echo '"ID","Kernel Name","Section Name","Metric Name","Metric Unit","Minimum","Maximum","Average"'
  list=""
  while IFS= read -r line; do
    case "$line" in metrics=*) list="${{line#metrics=}}" ;; esac
  done < "$2"
  IFS=,
  for m in $list; do
    case ",$FAKE_NCU_LACKS," in *",$m,"*) continue ;; esac
    echo "\"0\",\"k(int)\",\"Command line profiler metrics\",\"$m\",\"%\",\"1.00\",\"1.00\",\"1.00\""
  done
  exit 0
fi
[ "$FAKE_WRITE" = none ] && [ "{name}" != heaptrack ] && exit 0
out=""
prev=""
metrics=""
for a in "$@"; do
  case "$a" in
    --callgrind-out-file=*|--massif-out-file=*|--log-file=*) out="${{a#*=}}" ;;
  esac
  case "$prev" in
    --log-file) out="$a" ;;
    --metrics) metrics="$a" ;;
    -o) case "{name}" in nsys) out="$a.nsys-rep" ;; ncu) out="$a.ncu-rep" ;; heaptrack) out="$a$raw.gz" ;; esac ;;
  esac
  prev="$a"
done
# valgrind, nsys and ncu read '%' in their output option as the tools do:
# '%%' is one '%' and '%p' the process id, except that ncu refuses a macro
# in the folder part; nsys that cannot create its report says so and exits 0.
case "{name}" in valgrind | nsys | ncu) [ -n "$out" ] && macros=yes ;; esac
if [ "$macros" = yes ]; then
  rest="$out"
  out=""
  while [ -n "$rest" ]; do
    case "$rest" in
      *%*)
        out="$out${{rest%%\%*}}"
        rest="${{rest#*%}}"
        case "{name}:$rest" in
          "{name}:%"*) out="$out%"; rest="${{rest#%}}" ;;
          ncu:*) echo "==ERROR== Macro '%${{rest%"${{rest#?}}"}}' can only be used in the file name and not in the file path." >&2; exit 1 ;;
          "{name}:p"*) out="$out$$"; rest="${{rest#p}}" ;;
          valgrind:*) echo "==$$== Expected 'p' or 'q' or '%' after '%'" >&2; exit 1 ;;
          *) echo "{name}: this stand-in reads only %p and %% in its output option" >&2; exit 1 ;;
        esac ;;
      *) out="$out$rest"; rest="" ;;
    esac
  done
  if [ ! -d "${{out%/*}}" ]; then
    case "{name}" in
      nsys) echo "Failed to create '$out': No such file or directory." >&2; exit 0 ;;
      ncu) echo "==ERROR== Unable to write to file $out." >&2; exit 1 ;;
    esac
  fi
fi
# heaptrack replaces %h and %p in -o with the host name and its process id,
# with no escape, and creates the folders the result names, as its script does.
if [ "{name}" = heaptrack ] && [ -n "$out" ]; then
  rest="$out"
  out=""
  while :; do
    case "$rest" in
      *%[hp]*)
        pre="${{rest%%\%[hp]*}}"
        rest="${{rest#"$pre"}}"
        case "$rest" in
          %h*) out="$out${{pre}}stand-in-host"; rest="${{rest#%h}}" ;;
          *) out="$out$pre$$"; rest="${{rest#%p}}" ;;
        esac ;;
      *) out="$out$rest"; break ;;
    esac
  done
  /bin/mkdir -p "${{out%/*}}"
fi
if [ -n "$out" ] && [ "$FAKE_WRITE" != none ]; then
  if [ "$FAKE_WRITE" = empty ]; then : > "$out"; else echo "fake {name} output" > "$out"; fi || exit
  if [ -n "$metrics" ] && [ "$FAKE_WRITE" != empty ]; then echo "metrics=$metrics" >> "$out"; fi
fi
if [ "{name}" = ncu ] && [ "$FAKE_NCU_IMPORT" = gone ]; then /bin/rm -f "$0"; fi
if [ "{name}" = heaptrack ] && [ "$1" = -o ]; then
  shift 2
  client="$1"
  shift
  if [ -n "${{BASH_VERSION:-}}" ]; then shell=bash; else shell=sh; fi
  echo "heaptrack ran $client under $shell" >> '{log}'
  if [ -x "$viewer" ]; then trap '"$viewer" "$out"' EXIT; fi
  case "$client" in /bin/false | /bin/true | /bin/sh) probe=yes ;; *) probe=no ;; esac
  case "$FAKE_HEAPTRACK:$probe" in
    drops-status-unkeyed:* | drops-status-unkeyed-benchmark:no)
      program=$client
      "$program" "$@"
      exit 0 ;;
    drops-status-inverted:*)
      ! "$client" "$@"
      exit 0 ;;
  esac
  "$client" "$@"
  status=$?
  case "$FAKE_HEAPTRACK" in
    drops-status*)
      [ "$probe" = yes ] && exit 0
      exit "${{FAKE_HEAPTRACK_EXIT:-0}}" ;;
  esac
  exit "$status"
fi
"#,
            log = log.display(),
            no_kernels = NO_KERNELS_FIXTURE
        );
        write_executable(path, &script);
    };
    for program in programs {
        if *program == "compute-sanitizer" {
            let script = SANITIZER_STAND_IN.replace("{log}", &log.display().to_string());
            write_executable(&tools.join(program), &script);
        } else {
            write(&tools.join(program), program);
        }
    }
    std::os::unix::fs::symlink("/bin/bash", tools.join("bash")).expect("link bash");
    let bench = dir.path().join("fake_bench");
    write(&bench, "bench");
    RouteRig { dir, log, bench }
}

/// Run `bench run <rig's benchmark> <args>` with PATH set to the rig's
/// stand-ins; returns the exit status, stderr and the stand-ins' log.
fn run_rig(rig: &RouteRig, args: &[&str]) -> (i32, String, String) {
    let (code, _, err, log) = run_rig_env(rig, args, &[]);
    (code, err, log)
}

/// `run_rig` with extra environment for the stand-ins; also returns stdout.
fn run_rig_env(
    rig: &RouteRig,
    args: &[&str],
    env: &[(&str, &str)],
) -> (i32, String, String, String) {
    let mut command = Command::new(bin());
    command
        .arg("run")
        .arg(&rig.bench)
        .args(args)
        .env("PATH", rig.dir.path().join("tools"))
        .current_dir(rig.dir.path());
    for (k, v) in env {
        command.env(k, v);
    }
    let out = output_of(&mut command);
    (
        out.status.code().unwrap_or(255),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
        std::fs::read_to_string(&rig.log).unwrap_or_default(),
    )
}

/// @test --profile nsys runs under nsys exactly as --profile nsight does, and
/// the benchmark is told nsight, the canonical name.
#[test]
fn run_nsys_alias_wraps_like_nsight() {
    for spelling in ["nsys", "nsight"] {
        let rig = route_rig(&["nsys"]);
        let (code, err, log) = run_rig(&rig, &["--profile", spelling]);
        assert_eq!(code, 0, "{spelling}: {err}");
        let mut lines = log.lines();
        assert_eq!(
            lines.next().unwrap_or(""),
            format!(
                "nsys wrap=nsight profile -o bench-out/fake_bench.nsight/profile -t cuda,nvtx \
                 --force-overwrite true {} --profile nsight",
                rig.bench.display()
            ),
            "{spelling}"
        );
        // Then the four summaries, from this run's report and its export.
        let stats: Vec<&str> = lines.collect();
        assert_eq!(stats.len(), 4, "{spelling}: {log}");
        assert!(
            stats.iter().all(|l| l.starts_with("nsys wrap= stats ")
                && l.contains(" bench-out/fake_bench.nsight/profile.")),
            "{spelling}: {log}"
        );
    }
}

/// @test The four summaries come from one SQLite export: the first nsys
/// stats exports the report anew, the other three read that export itself.
#[test]
fn run_nsight_exports_once() {
    let rig = route_rig(&["nsys"]);
    let (code, err, log) = run_rig(&rig, &["--profile", "nsight"]);
    assert_eq!(code, 0, "{err}");
    let stats: Vec<&str> = log
        .lines()
        .filter(|l| l.starts_with("nsys wrap= stats "))
        .collect();
    let folder = "bench-out/fake_bench.nsight";
    assert_eq!(
        stats,
        vec![
            format!(
                "nsys wrap= stats --force-export=true --report cuda_gpu_kern_sum \
                 {folder}/profile.nsys-rep"
            ),
            format!("nsys wrap= stats --report cuda_api_sum {folder}/profile.sqlite"),
            format!("nsys wrap= stats --report cuda_gpu_mem_size_sum {folder}/profile.sqlite"),
            format!("nsys wrap= stats --report cuda_gpu_mem_time_sum {folder}/profile.sqlite"),
        ],
        "{log}"
    );
}

/// @test An explicit --profile-test-timeout 0 reaches the benchmark as 0 (the
/// watchdog off); an omitted one is not forwarded, so the binary decides.
#[test]
fn run_forwards_an_explicit_zero_timeout() {
    let rig = route_rig(&[]);
    let (code, err, _) = run_rig(&rig, &["--profile", "perf", "--profile-test-timeout", "0"]);
    assert_eq!(code, 0, "{err}");
    let (code, err, log) = run_rig(&rig, &["--profile", "perf"]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(
        log,
        "bench wrap= --profile perf --profile-test-timeout 0\nbench wrap= --profile perf\n"
    );
}

/// @test massif's modes reach valgrind.
#[test]
fn run_massif_modes_reach_valgrind() {
    for (mode, flag) in [("pages", "--pages-as-heap=yes"), ("stacks", "--stacks=yes")] {
        let rig = route_rig(&["valgrind"]);
        let (code, err, log) = run_rig(&rig, &["--profile", "massif", "--profile-args", mode]);
        assert_eq!(code, 0, "{mode}: {err}");
        assert_eq!(
            log,
            format!(
                "valgrind wrap=massif --tool=massif --fair-sched=try {flag} \
                 --massif-out-file=bench-out/fake_bench.massif/massif.out {} --profile massif \
                 --profile-args {mode}\n",
                rig.bench.display()
            )
        );
    }
}

/// @test memcheck's track-origins reaches valgrind; the leak check stays full.
#[test]
fn run_memcheck_track_origins() {
    let rig = route_rig(&["valgrind"]);
    let (code, err, log) = run_rig(
        &rig,
        &["--profile", "memcheck", "--profile-args", "track-origins"],
    );
    assert_eq!(code, 0, "{err}");
    assert_eq!(
        log,
        format!(
            "valgrind wrap=memcheck --tool=memcheck --fair-sched=try --leak-check=full \
             --error-exitcode=0 \
             --track-origins=yes --log-file=bench-out/fake_bench.memcheck/memcheck.log {} \
             --profile memcheck --profile-args track-origins\n",
            rig.bench.display()
        )
    );
}

/// @test helgrind's drd mode runs valgrind's DRD tool, into helgrind's folder.
#[test]
fn run_helgrind_drd() {
    let rig = route_rig(&["valgrind"]);
    let (code, err, log) = run_rig(&rig, &["--profile", "helgrind", "--profile-args", "drd"]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(
        log,
        format!(
            "valgrind wrap=helgrind --tool=drd --fair-sched=try \
             --log-file=bench-out/fake_bench.helgrind/helgrind.log \
             {} --profile helgrind --profile-args drd\n",
            rig.bench.display()
        )
    );
}

/// @test A mode given after `--` is the request's: the wrap runs it, and the
/// benchmark receives the request once, so the tool and the benchmark agree.
#[test]
fn run_forwarded_mode_selects_the_wrap() {
    let rig = route_rig(&["valgrind"]);
    let (code, err, log) = run_rig(
        &rig,
        &["--profile", "helgrind", "--", "--profile-args", "drd"],
    );
    assert_eq!(code, 0, "{err}");
    assert_eq!(
        log,
        format!(
            "valgrind wrap=helgrind --tool=drd --fair-sched=try \
             --log-file=bench-out/fake_bench.helgrind/helgrind.log \
             {} --profile helgrind --profile-args drd\n",
            rig.bench.display()
        )
    );
}

/// @test A whole request after `--`, profile, mode and output folder, is
/// routed as if bench run had been given it, and the benchmark's other
/// arguments follow it unchanged.
#[test]
fn run_forwarded_request_is_routed() {
    let rig = route_rig(&["valgrind"]);
    let (code, err, log) = run_rig(
        &rig,
        &[
            "--",
            "--profile",
            "massif",
            "--profile-args",
            "pages",
            "--artifact-root",
            "out",
            "--repeats",
            "2",
        ],
    );
    assert_eq!(code, 0, "{err}");
    assert_eq!(
        log,
        format!(
            "valgrind wrap=massif --tool=massif --fair-sched=try --pages-as-heap=yes \
             --massif-out-file=out/fake_bench.massif/massif.out {} --profile massif \
             --profile-args pages --profile-output-dir out --repeats 2\n",
            rig.bench.display()
        )
    );
}

/// @test A routed field given to bench run and again after `--` with another
/// value, or twice after `--`, is refused before anything starts or is
/// created.
#[test]
fn run_refuses_a_forwarded_field_that_conflicts() {
    for (args, expected) in [
        (
            &[
                "--profile",
                "massif",
                "--profile-args",
                "pages",
                "--",
                "--profile-args",
                "stacks",
            ][..],
            "--profile-args is given more than once with different values ('pages' to bench run, \
             'stacks' after --); give it once",
        ),
        (
            &["--profile", "massif", "--", "--profile", "memcheck"][..],
            "--profile is given more than once with different values ('massif' to bench run, \
             'memcheck' after --); give it once",
        ),
    ] {
        let rig = route_rig(&["valgrind"]);
        let (code, err, log) = run_rig(&rig, args);
        assert_eq!(code, 1, "{args:?}: {err}");
        assert!(
            err.contains(&format!("Error: invalid arguments: {expected}")),
            "{args:?}: {err}"
        );
        assert_eq!(log, "", "{args:?}: something was started");
        assert!(
            !rig.dir.path().join("bench-out").exists(),
            "{args:?}: a folder was created"
        );
    }
}

/// @test compute-sanitizer's tools reach it.
#[test]
fn run_compute_sanitizer_tools() {
    for tool in ["racecheck", "synccheck", "initcheck"] {
        let rig = route_rig(&["compute-sanitizer"]);
        let (code, err, log) = run_rig(
            &rig,
            &["--profile", "compute-sanitizer", "--profile-args", tool],
        );
        assert_eq!(code, 0, "{tool}: {err}");
        assert!(
            log.starts_with(&format!(
                "compute-sanitizer wrap=compute-sanitizer --tool={tool} --error-exitcode 5 \
                 --log-file {}/bench-out/fake_bench.compute-sanitizer/sanitizer.log {}",
                whole_dir(&rig),
                rig.bench.display()
            )),
            "{tool}: {log}"
        );
    }
}

/// @test nsight's compute mode runs under ncu, into nsight's folder, and nsys
/// is not started.
#[test]
fn run_nsight_compute_mode_uses_ncu() {
    let rig = route_rig(&["nsys", "ncu"]);
    let (code, err, log) = run_rig(&rig, &["--profile", "nsight", "--profile-args", "compute"]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(
        log,
        format!(
            "ncu wrap=nsight -o bench-out/fake_bench.nsight/kernel_profile -f --target-processes \
             all {} --profile nsight --profile-args compute\n",
            rig.bench.display()
        )
    );
}

/// The metrics a kernel replay collects, as ncu is given them.
const REPLAY_METRICS: &str = "sm__throughput.avg.pct_of_peak_sustained_elapsed,\
     sm__warps_active.avg.pct_of_peak_sustained_active,\
     dram__throughput.avg.pct_of_peak_sustained_elapsed,\
     l1tex__throughput.avg.pct_of_peak_sustained_elapsed,\
     lts__throughput.avg.pct_of_peak_sustained_elapsed,\
     smsp__thread_inst_executed_per_inst_executed.pct,\
     smsp__sass_average_branch_targets_threads_uniform.pct,\
     launch__registers_per_thread,\
     smsp__inst_executed_pipe_alu.avg.pct_of_peak_sustained_elapsed,\
     smsp__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed,\
     smsp__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed";

/// @test ncu is given what the request selects after bench run's own
/// options (the set, each section, then one --metrics with every name), and
/// the benchmark the request as given; a selection under nsight runs ncu
/// into nsight's folder; a kernel replay runs ncu with the replay metrics
/// into kernel_replay, whose report bench run checks and names. A request
/// that names metrics then has its report read back once, with the summary
/// bench nsight-parse reads, and without the wrap's variable; one that names
/// none (sections alone) has not.
#[test]
fn run_ncu_passes_the_selection_and_runs_a_replay() {
    for (profile, args, folder, report, options, reads_back) in [
        (
            "ncu",
            "--metrics dram__bytes.sum,lts__t_bytes.sum --section LaunchStats --set full",
            "ncu",
            "kernel_profile",
            "--set full --section LaunchStats --metrics dram__bytes.sum,lts__t_bytes.sum"
                .to_string(),
            true,
        ),
        (
            "nsight",
            "--section=Occupancy",
            "nsight",
            "kernel_profile",
            "--section Occupancy".to_string(),
            false,
        ),
        (
            "ncu",
            "replay",
            "ncu",
            "kernel_replay",
            format!("--metrics {REPLAY_METRICS}"),
            true,
        ),
        (
            "nsight",
            "compute,replay",
            "nsight",
            "kernel_replay",
            format!("--metrics {REPLAY_METRICS}"),
            true,
        ),
    ] {
        let rig = route_rig(&["nsys", "ncu"]);
        let (code, stdout, err, log) =
            run_rig_env(&rig, &["--profile", profile, "--profile-args", args], &[]);
        assert_eq!(code, 0, "{profile} {args}: {err}");
        let rep = format!("bench-out/fake_bench.{folder}/{report}");
        let mut expected = format!(
            "ncu wrap={profile} -o {rep} -f --target-processes all {options} {} --profile \
             {profile} --profile-args {args}\n",
            rig.bench.display(),
        );
        if reads_back {
            expected +=
                &format!("ncu wrap= --import {rep}.ncu-rep --csv --print-summary per-kernel\n");
        }
        assert_eq!(log, expected, "{profile} {args}");
        assert!(
            stdout.contains(&format!("[bench] {profile} wrote {rep}.ncu-rep (")),
            "{profile} {args}: {stdout}"
        );
        assert!(
            !stdout.contains("[bench] the report"),
            "{profile} {args}: the report holds every metric: {stdout}"
        );
    }
}

/// The lines of @p stdout after the one naming the report @p profile's wrap
/// wrote.
fn lines_after_the_report(stdout: &str, profile: &str) -> Vec<String> {
    stdout
        .lines()
        .skip_while(|line| !line.starts_with(&format!("[bench] {profile} wrote ")))
        .skip(1)
        .map(str::to_string)
        .collect()
}

/// @test After a run under ncu that names metrics, bench run names each one
/// asked for that the report holds nothing for, one line each after the line
/// naming the report, in the order asked and each once: one the GPU does not
/// report (the replay's DRAM throughput, as on the Jetson AGX Thor), two, a
/// name of the user's own --metrics that ncu does not know, which reads the
/// same, and the only name asked for, which leaves the summary no row; none
/// when the report holds every one. The check reads the report, not a list of
/// the chip's metrics: the launch attribute among the replay's metrics is not
/// named while the report holds it.
#[test]
fn run_names_each_metric_the_report_holds_nothing_for() {
    let dram = "dram__throughput.avg.pct_of_peak_sustained_elapsed";
    let lsu = "smsp__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed";
    let made_up = "vernier__no_such_metric.sum";
    let own = format!("--metrics sm__throughput.avg.pct_of_peak_sustained_elapsed,{made_up}");
    let alone = format!("--metrics {made_up},{made_up}");
    for (profile, args, lacks, named) in [
        ("ncu", "replay", dram.to_string(), vec![dram]),
        ("nsight", "replay", format!("{lsu},{dram}"), vec![dram, lsu]),
        ("ncu", own.as_str(), made_up.to_string(), vec![made_up]),
        ("ncu", alone.as_str(), made_up.to_string(), vec![made_up]),
        ("ncu", "replay", String::new(), vec![]),
    ] {
        let rig = route_rig(&["nsys", "ncu"]);
        let (code, stdout, err, _) = run_rig_env(
            &rig,
            &["--profile", profile, "--profile-args", args],
            &[("FAKE_NCU_LACKS", &lacks)],
        );
        assert_eq!(code, 0, "{args} lacking {lacks}: {err}");
        let expected: Vec<String> = named
            .iter()
            .map(|metric| {
                format!(
                    "[bench] the report holds nothing for {metric}: ncu reported nothing for it \
                     on this GPU"
                )
            })
            .collect();
        let after = lines_after_the_report(&stdout, profile);
        assert_eq!(after, expected, "{args} lacking {lacks}: {stdout}");
        assert!(
            !after
                .iter()
                .any(|line| line.contains("launch__registers_per_thread")),
            "{args} lacking {lacks}: {stdout}"
        );
    }
}

/// @test A report bench run cannot read back gets one line saying that the
/// metrics asked for were not checked, and why: ncu failing to read it, ncu
/// gone, no summary, a summary that cannot be read. The run ends with the
/// status it ends with when the check is made (0), and the report stays.
#[test]
fn run_says_when_the_report_was_not_checked() {
    for (how, why) in [
        (
            "fail",
            "ncu --import exited with status 1: ==ERROR== The file does not exist or is not a \
             regular file.",
        ),
        ("gone", "ncu could not be started: "),
        (
            "no-summary",
            "ncu printed no per-kernel summary (no output)",
        ),
        (
            "garbled",
            "its summary cannot be read: line 2 of its output has 4 fields for 3 columns",
        ),
    ] {
        let rig = route_rig(&["nsys", "ncu"]);
        let (code, stdout, err, _) = run_rig_env(
            &rig,
            &["--profile", "ncu", "--profile-args", "replay"],
            &[("FAKE_NCU_IMPORT", how)],
        );
        assert_eq!(code, 0, "{how}: {err}");
        let after = lines_after_the_report(&stdout, "ncu");
        assert_eq!(after.len(), 1, "{how}: {stdout}");
        assert!(
            after[0].starts_with(&format!(
                "[bench] the report was not checked for the metrics asked for: {why}"
            )),
            "{how}: {stdout}"
        );
        assert!(
            rig.dir
                .path()
                .join("bench-out/fake_bench.ncu/kernel_replay.ncu-rep")
                .is_file(),
            "{how}"
        );
    }
}

/// @test A word the tool does not take, a combination the tool cannot run,
/// an ncu option outside the supported subset and a malformed ncu list are
/// refused before anything starts or is created.
#[test]
fn run_refuses_unknown_modes_and_ncu_options() {
    for (profile, args, expected) in [
        (
            "ncu",
            "--kernel-name k",
            "'--kernel-name' is not an option bench run passes to ncu; it passes --set, \
             --section and --metrics (the report, its overwrite and --target-processes are \
             bench run's own)",
        ),
        (
            "nsight",
            "heap",
            "'heap' is not a mode of nsight; it takes compute, ncu, replay, --set NAME, \
             --section NAME and --metrics NAMES",
        ),
        (
            "ncu",
            "--metrics",
            "--metrics takes one or more metric names",
        ),
        (
            "ncu",
            "--section regex:Memory.*",
            "'regex:Memory.*' is not a section's identifier (letters, digits and '_'); bench \
             run passes ncu no regular expression or metric group",
        ),
        (
            "ncu",
            "replay --set full",
            "replay collects its own metric list; give replay alone, or name what to collect \
             without it",
        ),
        (
            "massif",
            "heap",
            "'heap' is not a mode of massif; its modes are pages, stacks",
        ),
        (
            "massif",
            "pages,stacks",
            "valgrind's massif cannot combine pages",
        ),
        (
            "callgrind",
            "instr",
            "'instr' is not a mode of callgrind, which takes none",
        ),
        (
            "compute-sanitizer",
            "memcheck racecheck",
            "compute-sanitizer runs one tool at a time",
        ),
    ] {
        let rig = route_rig(&["valgrind", "nsys", "ncu", "compute-sanitizer"]);
        let (code, err, log) = run_rig(&rig, &["--profile", profile, "--profile-args", args]);
        assert_eq!(code, 1, "{profile} {args}: {err}");
        assert!(
            err.contains(&format!(
                "Error: invalid arguments: --profile {profile} --profile-args '{args}': {expected}"
            )),
            "{profile} {args}: {err}"
        );
        assert_eq!(log, "", "{profile} {args}: something was started");
        assert!(
            !rig.dir.path().join("bench-out").exists(),
            "{profile} {args}: a folder was created"
        );
    }
}

/// @test bench run --analyze is refused before anything starts or is
/// created for a run under Nsight Compute, whichever way the request reaches
/// ncu (after `--` too); under Nsight Systems the run starts under nsys, and
/// --analyze without --csv only warns.
#[test]
fn run_analyze_is_refused_under_ncu() {
    for (args, request) in [
        (
            &["--profile", "ncu", "--csv", "out.csv", "--analyze"][..],
            "--profile ncu",
        ),
        (
            &[
                "--profile",
                "nsight",
                "--profile-args",
                "replay",
                "--analyze",
            ],
            "--profile nsight --profile-args 'replay'",
        ),
        (
            &[
                "--analyze",
                "--",
                "--profile",
                "ncu",
                "--profile-args",
                "--set full",
            ],
            "--profile ncu --profile-args '--set full'",
        ),
    ] {
        let rig = route_rig(&["nsys", "ncu"]);
        let (code, err, log) = run_rig(&rig, args);
        assert_eq!(code, 1, "{args:?}: {err}");
        assert!(
            err.contains(&format!(
                "Error: invalid arguments: --analyze summarises the run's timing, and {request} \
                 runs the benchmark under Nsight Compute (ncu), a profiling capture that leaves \
                 the timing cells empty; drop --analyze, or time the benchmark in a run without \
                 ncu"
            )),
            "{args:?}: {err}"
        );
        assert_eq!(log, "", "{args:?}: something was started");
        assert!(
            !rig.dir.path().join("bench-out").exists(),
            "{args:?}: a folder was created"
        );
    }
    let rig = route_rig(&["nsys", "ncu"]);
    let (code, err, log) = run_rig(&rig, &["--profile", "nsight", "--analyze"]);
    assert_eq!(code, 0, "{err}");
    assert!(log.starts_with("nsys wrap=nsight profile "), "{log}");
    assert!(err.contains("--analyze requires --csv"), "{err}");
}

/// @test --profile-args may start with a hyphen, and reaches the benchmark
/// as one argument.
#[test]
fn run_profile_args_may_start_with_a_hyphen() {
    // After a space, and attached with '='.
    for args in [
        &["--profile", "perf", "--profile-args", "-e cycles"][..],
        &["--profile", "perf", "--profile-args=-e cycles"][..],
    ] {
        let rig = route_rig(&[]);
        let (code, err, log) = run_rig(&rig, args);
        assert_eq!(code, 0, "{args:?}: {err}");
        // The stand-in benchmark logs its own arguments only.
        assert_eq!(
            log, "bench wrap= --profile perf --profile-args -e cycles\n",
            "{args:?}"
        );
    }
}

/* ----------------------------- Run: Completion ----------------------------- */

/// @test An output folder that cannot be created stops the run before
/// anything starts, naming the folder.
#[test]
fn run_refuses_an_output_folder_it_cannot_create() {
    let rig = route_rig(&["valgrind"]);
    let blocker = rig.dir.path().join("not-a-folder");
    std::fs::write(&blocker, "a file where the output root should be").expect("write blocker");
    let root = blocker.join("out");
    let (code, err, log) = run_rig(
        &rig,
        &[
            "--profile",
            "massif",
            "--profile-output-dir",
            &root.to_string_lossy(),
        ],
    );
    assert_eq!(code, 1, "{err}");
    assert!(
        err.contains(&format!(
            "Error: I/O error: cannot create the output folder {}",
            root.join("fake_bench.massif").display()
        )),
        "{err}"
    );
    assert_eq!(log, "", "something was started: {log}");
}

/// @test A wrapped run that exits 0 without its output, or with it empty,
/// fails by naming the file; with it, the run says what was written.
#[test]
fn run_wrapped_output_is_checked_after_exit() {
    let out = "bench-out/fake_bench.massif/massif.out";
    for (write, code, expected) in [
        (
            "none",
            1,
            format!("Error: --profile massif failed: completion: {out} was not written"),
        ),
        (
            "empty",
            1,
            format!("Error: --profile massif failed: completion: {out} is empty"),
        ),
        ("full", 0, format!("[bench] massif wrote {out} (")),
    ] {
        let rig = route_rig(&["valgrind"]);
        let (rc, stdout, err, log) =
            run_rig_env(&rig, &["--profile", "massif"], &[("FAKE_WRITE", write)]);
        assert_eq!(rc, code, "{write}: {err}");
        assert!(
            stdout.contains(&expected) || err.contains(&expected),
            "{write}: {stdout}{err}"
        );
        assert!(
            log.starts_with("valgrind "),
            "{write}: the wrap did not run: {log}"
        );
    }
}

/// @test heaptrack's output is found under the suffix its build chose.
#[test]
fn run_heaptrack_output_is_found_by_suffix() {
    let rig = route_rig(&["heaptrack"]);
    let (rc, stdout, err, _) = run_rig_env(&rig, &["--profile", "heaptrack"], &[]);
    assert_eq!(rc, 0, "{err}");
    assert!(
        stdout.contains("[bench] heaptrack wrote bench-out/fake_bench.heaptrack/run.gz ("),
        "{stdout}"
    );
}

/// The rig's stand-in benchmark replaced by one that logs its arguments and
/// exits 4, as a benchmark whose tests passed and whose profile failed does.
fn failing_bench(rig: &RouteRig) {
    write_executable(
        &rig.bench,
        &format!(
            "#!/bin/sh\necho \"bench $*\" >> '{}'\nexit 4\n",
            rig.log.display()
        ),
    );
}

/// The rig's stand-in benchmark replaced by one that ends as a benchmark can:
/// it logs its arguments (`bench <args>`) and exits with `FAKE_BENCH_STATUS`
/// (0 when unset). `FAKE_BENCH_END` ends it after it has printed the line
/// GoogleTest ends a run whose tests passed with: `kill` by SIGKILL, as a
/// crash in its cleanup or a kill from outside ends it, `exit-3` with status
/// 3, as a destructor or an exit handler can.
fn ending_bench(rig: &RouteRig) {
    write_executable(
        &rig.bench,
        &format!(
            r#"#!/bin/sh
echo "bench $*" >> '{log}'
case "${{FAKE_BENCH_END:-}}" in
  kill) echo "[  PASSED  ] 1 test."; kill -KILL $$ ;;
  exit-3) echo "[  PASSED  ] 1 test."; exit 3 ;;
esac
exit "${{FAKE_BENCH_STATUS:-0}}"
"#,
            log = rig.log.display(),
        ),
    );
}

/// What a run whose benchmark failed says of the trace the rig's heaptrack
/// wrote.
const HEAPTRACK_KEPT: &str =
    "[bench] heaptrack's output is kept: bench-out/fake_bench.heaptrack/run.gz (22 bytes)\n";

/// The names in the heaptrack wrap's folder of the rig, sorted.
fn heaptrack_folder(rig: &RouteRig) -> Vec<String> {
    let mut names: Vec<String> =
        std::fs::read_dir(rig.dir.path().join("bench-out/fake_bench.heaptrack"))
            .map(|entries| {
                entries
                    .filter_map(|e| e.ok())
                    .map(|e| e.file_name().to_string_lossy().into_owned())
                    .collect()
            })
            .unwrap_or_default();
    names.sort();
    names
}

/// `bench run --profile heaptrack` on the rig under a heaptrack that drops
/// the benchmark's exit status, as heaptrack 1.3's script does, with @p env.
fn run_heaptrack_dropping(rig: &RouteRig, env: &[(&str, &str)]) -> (i32, String, String, String) {
    let mut all = vec![("FAKE_HEAPTRACK", "drops-status")];
    all.extend_from_slice(env);
    run_rig_env(rig, &["--profile", "heaptrack"], &all)
}

/// What bench run prints before a run under a heaptrack that drops the
/// benchmark's exit status, once the shell's report of it is confirmed.
const DROPPED_STATUS_NOTE: &str = "[bench] heaptrack does not pass the benchmark's exit status \
     through (heaptrack -o <private folder>/probe /bin/false exited 0): it runs under bash, whose \
     trap takes the benchmark's status from the shell that waits on it (checked: /bin/false 1, \
     /bin/true 0, a program ended by SIGKILL 137)";

/// The start of bench run's refusal of a heaptrack that drops the benchmark's
/// exit status, on its error line.
const DROPPED_STATUS_REFUSAL: &str = "Error: tool not found: heaptrack exits 0 for a program \
     that fails (heaptrack -o <private folder>/probe /bin/false exited 0), and ";

/// @test Under a heaptrack that drops the benchmark's exit status, a
/// benchmark that passes passes the run, its trace reported: the positive
/// control beside the cases below.
#[test]
fn run_heaptrack_that_drops_the_status_passes_a_benchmark_that_passes() {
    let rig = route_rig(&["heaptrack"]);
    ending_bench(&rig);
    let (rc, stdout, err, _) = run_heaptrack_dropping(&rig, &[]);
    assert_eq!(rc, 0, "{stdout}{err}");
    assert!(
        stdout.contains("[bench] heaptrack wrote bench-out/fake_bench.heaptrack/run.gz ("),
        "{stdout}"
    );
}

/// @test Under a heaptrack that ends with 0 whatever its program returned, as
/// heaptrack 1.3's script does, bench run runs heaptrack's script under bash
/// with a trap that takes the status of the program it starts from the shell
/// that waits on it: its probe, `heaptrack -o <private folder>/probe
/// /bin/false`, shows what heaptrack does, three runs under bash show the trap
/// reports /bin/false's 1, /bin/true's 0 and a SIGKILL's 137, and bench run
/// says so and runs the benchmark the same way. The folder holds the trace
/// alone.
#[test]
fn run_heaptrack_that_drops_the_status_takes_it_from_heaptracks_shell() {
    let rig = route_rig(&["heaptrack"]);
    ending_bench(&rig);
    let (rc, stdout, err, log) = run_heaptrack_dropping(&rig, &[]);
    assert_eq!(rc, 0, "{stdout}{err}");
    assert!(stdout.contains(DROPPED_STATUS_NOTE), "{stdout}");
    let ran: Vec<&str> = log
        .lines()
        .filter(|l| l.starts_with("heaptrack ran "))
        .collect();
    assert_eq!(
        ran,
        [
            "heaptrack ran /bin/false under sh",
            "heaptrack ran /bin/false under bash",
            "heaptrack ran /bin/true under bash",
            "heaptrack ran /bin/sh under bash",
            &*format!("heaptrack ran {} under bash", rig.bench.display()),
        ],
        "{log}"
    );
    let tools = rig.dir.path().join("tools");
    let running = stdout
        .lines()
        .find(|l| l.starts_with("Running: "))
        .unwrap_or_default();
    assert!(
        running.starts_with("Running: BASH_ENV=")
            && running.contains(" VERNIER_HEAPTRACK_STATUS=")
            && running.ends_with(&format!(
                " bash {}/heaptrack -o bench-out/fake_bench.heaptrack/run {} --profile heaptrack",
                tools.display(),
                rig.bench.display()
            )),
        "{running}"
    );
    assert_eq!(heaptrack_folder(&rig), ["run.gz"]);
}

/// @test Under a heaptrack that drops the benchmark's exit status, a
/// benchmark that reports its tests passed and is then killed fails the run
/// with the status its shell saw, beside the positive control.
#[test]
fn run_heaptrack_that_drops_the_status_fails_a_benchmark_killed_after_it_reported_success() {
    let rig = route_rig(&["heaptrack"]);
    ending_bench(&rig);
    let (rc, stdout, err, _) = run_heaptrack_dropping(&rig, &[("FAKE_BENCH_END", "kill")]);
    assert_eq!(rc, 1, "{stdout}{err}");
    assert!(stdout.contains("[  PASSED  ] 1 test."), "{stdout}");
    assert!(
        err.contains("Error: the benchmark exited with status 137\n"),
        "{err}"
    );
    assert!(!stdout.contains("heaptrack wrote"), "{stdout}");
    let (rc, _, err, _) = run_heaptrack_dropping(&rig, &[]);
    assert_eq!(rc, 0, "the positive control: {err}");
}

/// @test Under a heaptrack that drops the benchmark's exit status, a
/// benchmark that reports its tests passed and then exits 3 fails the run
/// with 3, beside the positive control.
#[test]
fn run_heaptrack_that_drops_the_status_fails_a_benchmark_that_exits_non_zero_after_it_reported_success(
) {
    let rig = route_rig(&["heaptrack"]);
    ending_bench(&rig);
    let (rc, stdout, err, _) = run_heaptrack_dropping(&rig, &[("FAKE_BENCH_END", "exit-3")]);
    assert_eq!(rc, 1, "{stdout}{err}");
    assert!(stdout.contains("[  PASSED  ] 1 test."), "{stdout}");
    assert!(
        err.contains("Error: the benchmark exited with status 3\n"),
        "{err}"
    );
    assert!(!stdout.contains("heaptrack wrote"), "{stdout}");
    let (rc, _, err, _) = run_heaptrack_dropping(&rig, &[]);
    assert_eq!(rc, 0, "the positive control: {err}");
}

/// @test Under a heaptrack that drops the benchmark's exit status, the
/// benchmark's own status fails the run: 1 for a failed test, 2 for the
/// watchdog's stop, 3 for an ABI mismatch, each named, as is the trace kept.
#[test]
fn run_heaptrack_that_drops_the_status_fails_with_the_benchmarks_status() {
    let rig = route_rig(&["heaptrack"]);
    ending_bench(&rig);
    for status in ["1", "2", "3"] {
        let (rc, stdout, err, _) = run_heaptrack_dropping(&rig, &[("FAKE_BENCH_STATUS", status)]);
        assert_eq!(rc, 1, "{status}: {stdout}{err}");
        assert!(
            err.contains(&format!(
                "Error: the benchmark exited with status {status}\n"
            )),
            "{status}: {err}"
        );
        assert!(stdout.contains(HEAPTRACK_KEPT), "{status}: {stdout}");
        assert!(!stdout.contains("heaptrack wrote"), "{status}: {stdout}");
    }
}

/// @test Under a heaptrack that drops the benchmark's exit status, a failed
/// profile (status 4) fails the run as a profile failure.
#[test]
fn run_heaptrack_that_drops_the_status_fails_a_failed_profile() {
    let rig = route_rig(&["heaptrack"]);
    ending_bench(&rig);
    let (rc, stdout, err, _) = run_heaptrack_dropping(&rig, &[("FAKE_BENCH_STATUS", "4")]);
    assert_eq!(rc, 1, "{stdout}{err}");
    assert!(
        err.contains(
            "Error: the requested profile failed (the benchmark's report above says why); \
             the benchmark exited with status 4"
        ),
        "{err}"
    );
    assert!(!stdout.contains("heaptrack wrote"), "{stdout}");
}

/// @test A heaptrack that drops its program's status, run by a shell that
/// does not report that program's status (it starts the program otherwise
/// than the trap expects), is refused before anything is created or the
/// benchmark started: the benchmark's status could not be known. The refusal
/// names what the check saw and the remedy.
#[test]
fn run_heaptrack_whose_shell_reports_no_status_is_refused() {
    let rig = route_rig(&["heaptrack"]);
    ending_bench(&rig);
    let (rc, stdout, err, log) = run_rig_env(
        &rig,
        &["--profile", "heaptrack"],
        &[("FAKE_HEAPTRACK", "drops-status-unkeyed")],
    );
    assert_eq!(rc, 1, "{stdout}{err}");
    assert!(
        err.contains(&format!(
            "{DROPPED_STATUS_REFUSAL}the shell that runs it under bash did not report the \
             status of the program it started (/bin/false: no status, not 1), so whether a \
             benchmark passed under it cannot be known. Use a heaptrack that passes the exit \
             status of the program it runs through, as heaptrack 1.5.0 does, or run the \
             benchmark under heaptrack by hand and read whether it passed in its own output; \
             bench doctor <binary> --profile heaptrack checks it\n"
        )),
        "{err}"
    );
    assert!(!log.contains("bench "), "the benchmark ran: {log}");
    assert!(
        !rig.dir.path().join("bench-out").exists(),
        "nothing may be created"
    );
}

/// @test A heaptrack that drops its program's status, run by a shell that
/// reports a status other than its program's, is refused, naming the status
/// the shell reported.
#[test]
fn run_heaptrack_whose_shell_reports_a_wrong_status_is_refused() {
    let rig = route_rig(&["heaptrack"]);
    ending_bench(&rig);
    let (rc, stdout, err, log) = run_rig_env(
        &rig,
        &["--profile", "heaptrack"],
        &[("FAKE_HEAPTRACK", "drops-status-inverted")],
    );
    assert_eq!(rc, 1, "{stdout}{err}");
    assert!(
        err.contains(&format!(
            "{DROPPED_STATUS_REFUSAL}the shell that runs it under bash did not report the \
             status of the program it started (/bin/false: 0, not 1)"
        )),
        "{err}"
    );
    assert!(!log.contains("bench "), "the benchmark ran: {log}");
}

/// @test A heaptrack that records nothing is refused before anything is
/// created or the benchmark started, so that its own status is not given as
/// the benchmark's: one that lacks its library, which exits 1 and starts
/// nothing, and one that leaves an empty trace.
#[test]
fn run_heaptrack_that_records_nothing_is_refused() {
    for lacks_its_library in [true, false] {
        let rig = route_rig(&["heaptrack"]);
        if lacks_its_library {
            write_executable(
                &rig.dir.path().join("tools/heaptrack"),
                "#!/bin/sh\necho 'Could not find heaptrack preload library'\nexit 1\n",
            );
        }
        let (rc, stdout, err, log) = run_rig_env(
            &rig,
            &["--profile", "heaptrack"],
            &[("FAKE_WRITE", "empty")],
        );
        assert_eq!(rc, 1, "{stdout}{err}");
        assert!(
            err.contains(
                "Error: tool not found: heaptrack records nothing here (heaptrack -o <private \
                 folder>/probe /bin/false exited with status 1 and wrote no trace). Run it by \
                 hand to see why; bench doctor <binary> --profile heaptrack checks it\n"
            ),
            "{err}"
        );
        assert!(!log.contains("bench "), "the benchmark ran: {log}");
        assert!(
            !rig.dir.path().join("bench-out").exists(),
            "nothing may be created"
        );
    }
}

/// @test A heaptrack that lacks its interpreter is refused the same way where
/// a viewer has the probe take --raw, which skips heaptrack's look for it.
#[test]
fn run_heaptrack_without_its_interpreter_is_refused_with_a_viewer_too() {
    let rig = route_rig(&["heaptrack", "heaptrack_gui"]);
    let (rc, stdout, err, log) = run_rig_env(
        &rig,
        &["--profile", "heaptrack"],
        &[
            ("FAKE_HEAPTRACK_HELP", "--raw"),
            ("FAKE_HEAPTRACK_INTERPRETER", "/nowhere/heaptrack_interpret"),
        ],
    );
    assert_eq!(rc, 1, "{stdout}{err}");
    assert!(
        err.contains(
            "heaptrack records nothing here (heaptrack -o <private folder>/probe /bin/false \
             exited with status 1 and wrote no trace)"
        ),
        "{err}"
    );
    assert!(!log.contains("heaptrack_gui"), "a viewer opened: {log}");
}

/// @test With heaptrack's viewer installed beside it, no probe of bench doctor,
/// for its text or its JSON document, or of bench run opens it: each takes the
/// option that keeps it closed, --record-only, or --raw where heaptrack's
/// --help names that alone, as 1.3's does. The run itself keeps heaptrack's own
/// behaviour: the viewer opens on its trace.
#[test]
fn no_probe_opens_heaptracks_viewer() {
    for (help, mode, option) in [
        ("--raw --record-only", "", "--record-only"),
        ("--raw", "drops-status", "--raw"),
    ] {
        let rig = route_rig(&["heaptrack", "heaptrack_gui"]);
        let bench = doctor_stand_in(rig.dir.path(), HEAPTRACK_DOC);
        let env = [("FAKE_HEAPTRACK_HELP", help), ("FAKE_HEAPTRACK", mode)];
        let path = format!("{}/tools:/usr/bin:/bin", rig.dir.path().display());
        for form in [&[][..], &["--json"]] {
            let mut command = Command::new(bin());
            command.arg("doctor").arg(&bench).args(form).envs(env);
            let out = output_of(command.env("PATH", &path));
            assert_eq!(out.status.code(), Some(0), "{option}: {form:?}");
        }
        let (rc, stdout, err, log) = run_rig_env(&rig, &["--profile", "heaptrack"], &env);
        assert_eq!(rc, 0, "{option}: {stdout}{err}");
        let started = |name: &str| -> Vec<&str> {
            log.lines().filter(|line| line.starts_with(name)).collect()
        };
        assert_eq!(
            started("heaptrack_gui "),
            ["heaptrack_gui wrap=heaptrack bench-out/fake_bench.heaptrack/run.gz"],
            "{option}: {log}"
        );
        assert!(
            started("heaptrack wrap= ").iter().all(|line| {
                line.ends_with("--help")
                    || line.starts_with(&format!("heaptrack wrap= {option} -o "))
            }),
            "{option}: {log}"
        );
    }
}

/// @test Without bash on PATH, a heaptrack that drops its program's status is
/// refused before anything is created, naming bash.
#[test]
fn run_heaptrack_that_drops_the_status_without_bash_is_refused() {
    let rig = route_rig(&["heaptrack"]);
    ending_bench(&rig);
    std::fs::remove_file(rig.dir.path().join("tools/bash")).expect("unlink bash");
    let (rc, stdout, err, log) = run_heaptrack_dropping(&rig, &[]);
    assert_eq!(rc, 1, "{stdout}{err}");
    assert!(
        err.contains(&format!(
            "{DROPPED_STATUS_REFUSAL}bash, under which bench run takes the benchmark's status \
             from the shell that waits on it, is not on PATH. Install bash, or use a heaptrack \
             that passes the exit status of the program it runs through, as heaptrack 1.5.0 \
             does; bench doctor <binary> --profile heaptrack checks it\n"
        )),
        "{err}"
    );
    assert!(!log.contains("bench "), "the benchmark ran: {log}");
    assert!(
        !rig.dir.path().join("bench-out").exists(),
        "nothing may be created"
    );
}

/// @test Under a heaptrack that drops the benchmark's exit status, a run whose
/// shell reports no status for the benchmark (the check's programs reported,
/// the benchmark started otherwise) fails as a run whose status is not known,
/// naming heaptrack's own end and the trace, which is kept.
#[test]
fn run_heaptrack_that_drops_the_status_names_a_benchmark_whose_status_was_not_reported() {
    let rig = route_rig(&["heaptrack"]);
    ending_bench(&rig);
    let (rc, stdout, err, _) = run_rig_env(
        &rig,
        &["--profile", "heaptrack"],
        &[("FAKE_HEAPTRACK", "drops-status-unkeyed-benchmark")],
    );
    assert_eq!(rc, 1, "{stdout}{err}");
    assert!(
        err.lines().any(|line| line
            == "Error: the shell that ran the benchmark under heaptrack reported no status for \
                it, so whether it passed is not known. heaptrack, which does not pass the \
                benchmark's exit status through, exited with status 0; heaptrack's output is \
                kept: bench-out/fake_bench.heaptrack/run.gz (22 bytes)"),
        "{err}"
    );
    assert!(!stdout.contains("heaptrack wrote"), "{stdout}");
}

/// @test Under a heaptrack that drops the benchmark's exit status, heaptrack's
/// own failure after a benchmark that exited 0 fails the run as a failed
/// collection, naming heaptrack's status and the trace.
#[test]
fn run_heaptrack_that_drops_the_status_fails_when_heaptrack_fails() {
    let rig = route_rig(&["heaptrack"]);
    ending_bench(&rig);
    let (rc, stdout, err, _) = run_heaptrack_dropping(&rig, &[("FAKE_HEAPTRACK_EXIT", "2")]);
    assert_eq!(rc, 1, "{stdout}{err}");
    assert!(
        err.contains(
            "Error: --profile heaptrack failed: collection: heaptrack exited with status 2 after \
             the benchmark exited with status 0; heaptrack's output is kept: \
             bench-out/fake_bench.heaptrack/run.gz (22 bytes)"
        ),
        "{err}"
    );
    assert!(!stdout.contains("heaptrack wrote"), "{stdout}");
}

/// @test Under a heaptrack that passes its program's status through, as
/// heaptrack 1.5 does, bench run runs heaptrack as the route names it, under
/// no bash and with no trap, the folder holds the trace alone, and heaptrack's
/// status, the benchmark's, decides the run: a benchmark killed after it
/// reported success fails it as under one that drops the status.
#[test]
fn run_heaptrack_that_passes_the_status_runs_as_the_route_names_it() {
    let rig = route_rig(&["heaptrack"]);
    ending_bench(&rig);
    let (rc, stdout, err, log) = run_rig_env(&rig, &["--profile", "heaptrack"], &[]);
    assert_eq!(rc, 0, "{stdout}{err}");
    assert!(
        !stdout.contains("does not pass the benchmark's exit status"),
        "{stdout}"
    );
    let running = stdout
        .lines()
        .find(|l| l.starts_with("Running: "))
        .unwrap_or_default();
    assert_eq!(
        running,
        format!(
            "Running: heaptrack -o bench-out/fake_bench.heaptrack/run {} --profile heaptrack",
            rig.bench.display()
        )
    );
    let ran: Vec<&str> = log
        .lines()
        .filter(|l| l.starts_with("heaptrack ran "))
        .collect();
    assert_eq!(
        ran,
        [
            "heaptrack ran /bin/false under sh",
            &*format!("heaptrack ran {} under sh", rig.bench.display()),
        ],
        "{log}"
    );
    assert_eq!(heaptrack_folder(&rig), ["run.gz"]);
    let (rc, stdout, err, _) = run_rig_env(
        &rig,
        &["--profile", "heaptrack"],
        &[("FAKE_BENCH_END", "kill")],
    );
    assert_eq!(rc, 1, "{stdout}{err}");
    assert!(
        err.contains("Error: the benchmark exited with status 137\n"),
        "{err}"
    );
    assert!(stdout.contains(HEAPTRACK_KEPT), "{stdout}");
}

/// @test A heaptrack that passes its program's status through, as heaptrack
/// 1.5 does, passes the probe and runs the benchmark: a benchmark that exits 4
/// under it fails the run with that status, and its trace is not reported as
/// a capture.
#[test]
fn run_heaptrack_passes_the_benchmarks_status_on() {
    let rig = route_rig(&["heaptrack"]);
    failing_bench(&rig);
    let (rc, stdout, err, log) = run_rig_env(&rig, &["--profile", "heaptrack"], &[]);
    assert_eq!(rc, 1, "{stdout}{err}");
    assert!(
        err.contains(
            "Error: the requested profile failed (the benchmark's report above says why); \
             the benchmark exited with status 4"
        ),
        "{err}"
    );
    assert!(!stdout.contains("heaptrack wrote"), "{stdout}");
    assert!(
        log.lines()
            .any(|l| l.starts_with("bench --profile heaptrack")),
        "the benchmark did not run: {log}"
    );
}

/// @test A previous run's output cannot stand for this run's: the wrap's own
/// files are removed from its folder before the run, and nothing else is.
#[test]
fn run_wrapped_stale_output_fails() {
    let rig = route_rig(&["valgrind"]);
    let folder = rig.dir.path().join("bench-out/fake_bench.massif");
    std::fs::create_dir_all(&folder).expect("create the wrap folder");
    std::fs::write(folder.join("massif.out"), "a previous run's profile").expect("stale");
    std::fs::write(folder.join("massif.out.old"), "kept").expect("neighbour");
    std::fs::write(folder.join("notes.txt"), "kept").expect("neighbour");
    std::fs::write(rig.dir.path().join("bench-out/massif.out"), "kept").expect("outside");
    let (rc, stdout, err, _) =
        run_rig_env(&rig, &["--profile", "massif"], &[("FAKE_WRITE", "none")]);
    assert_eq!(rc, 1, "{err}");
    assert!(
        stdout
            .contains("[bench] removed bench-out/fake_bench.massif/massif.out from a previous run"),
        "{stdout}"
    );
    assert!(
        err.contains("completion: bench-out/fake_bench.massif/massif.out was not written"),
        "{err}"
    );
    assert!(
        !folder.join("massif.out").exists(),
        "the stale file stands for this run"
    );
    for kept in [
        folder.join("massif.out.old"),
        folder.join("notes.txt"),
        rig.dir.path().join("bench-out/massif.out"),
    ] {
        assert!(kept.exists(), "{} was removed", kept.display());
    }
}

/// @test A failing nsys stats fails the run as an analysis failure naming
/// the summary, and keeps the report.
#[test]
fn run_nsight_stats_failure_is_reported() {
    let rig = route_rig(&["nsys"]);
    let (rc, _, err, _) = run_rig_env(
        &rig,
        &["--profile", "nsight"],
        &[("FAKE_NSYS_STATS", "fail")],
    );
    assert_eq!(rc, 1, "{err}");
    assert!(
        err.contains(
            "Error: --profile nsight failed: analysis: nsys stats --report cuda_gpu_kern_sum \
             exited with status 1: fake nsys: cannot export the report; the report is kept at \
             bench-out/fake_bench.nsight/profile.nsys-rep"
        ),
        "{err}"
    );
    assert!(rig
        .dir
        .path()
        .join("bench-out/fake_bench.nsight/profile.nsys-rep")
        .is_file());
}

/// @test A capture whose summaries hold no CUDA data, as nsys says of a
/// report without kernels, warns once per summary, naming it, nsys's
/// `SKIPPED:` line and the troubleshooting step; the run still exits 0 and
/// writes every summary.
#[test]
fn run_nsight_capture_without_cuda_data_warns() {
    let rig = route_rig(&["nsys"]);
    let (rc, out, err, _) = run_rig_env(
        &rig,
        &["--profile", "nsight"],
        &[("FAKE_NSYS_STATS", "no-kernels")],
    );
    assert_eq!(rc, 0, "{err}");
    let warnings: Vec<&str> = out
        .lines()
        .filter(|l| l.starts_with("[nsight] warning:"))
        .collect();
    const SUMMARIES: [&str; 4] = [
        "cuda_gpu_kern_sum",
        "cuda_api_sum",
        "cuda_gpu_mem_size_sum",
        "cuda_gpu_mem_time_sum",
    ];
    let expected: Vec<String> = SUMMARIES
        .iter()
        .map(|report| {
            format!(
                "[nsight] warning: {report} has no rows for \
                 bench-out/fake_bench.nsight/profile.nsys-rep: SKIPPED: \
                 /tmp/nsight_fixture/export/no_kernels.sqlite does not contain CUDA kernel data.; \
                 see \"nsys runs but the report has no GPU activity\" in TROUBLESHOOTING.md"
            )
        })
        .collect();
    assert_eq!(warnings, expected, "{out}");
    let folder = rig.dir.path().join("bench-out/fake_bench.nsight");
    for report in SUMMARIES {
        assert!(
            std::fs::read_to_string(folder.join(format!("{report}.txt")))
                .unwrap_or_default()
                .contains("SKIPPED:"),
            "{report}"
        );
    }
    assert!(
        out.contains("[nsight] wrote the nsys stats summaries into"),
        "{out}"
    );
}

/// @test An `nsys stats` that leaves a process holding its output and exits:
/// bench run returns at once instead of waiting on it, ends each one itself
/// (this test only looks at them), says so, and writes every summary.
#[test]
fn run_nsight_stats_leaving_a_process() {
    let rig = route_rig(&["nsys"]);
    let run = run_rig_bounded(
        &rig,
        &["--profile", "nsight"],
        &[("FAKE_NSYS_STATS", "leave")],
        Sigint::Default,
        std::time::Duration::from_secs(30),
        |_| {},
    );
    let pids = std::fs::read_to_string(rig.dir.path().join("nsys_left.pids")).unwrap_or_default();
    let running: Vec<&str> = pids
        .lines()
        .filter(|pid| pid.parse().is_ok_and(still_running))
        .collect();
    assert!(
        run.returned && run.elapsed < std::time::Duration::from_secs(10),
        "bench run waited on what nsys stats left: returned {} after {:?}",
        run.returned,
        run.elapsed
    );
    assert_eq!(pids.lines().count(), 4, "{pids}");
    assert!(running.is_empty(), "still running: {running:?}");
    assert_eq!(run.code, Some(0), "{}", run.stderr);
    for report in [
        "cuda_gpu_kern_sum",
        "cuda_api_sum",
        "cuda_gpu_mem_size_sum",
        "cuda_gpu_mem_time_sum",
    ] {
        assert!(
            run.stderr.contains(&format!(
                "[bench] nsys stats --report {report} exited and left 1 process of its own \
                 running; bench run ended it"
            )),
            "{}",
            run.stderr
        );
        assert_eq!(
            std::fs::read_to_string(
                rig.dir
                    .path()
                    .join(format!("bench-out/fake_bench.nsight/{report}.txt"))
            )
            .unwrap_or_default(),
            "fake summary\n",
            "{report}"
        );
    }
}

/// @test With a stderr no one reads, bench run's notes on the way are lost
/// and nothing else changes: a short name that two builds match runs the
/// first, `--analyze` without `--csv` still runs the benchmark, and what
/// `nsys stats` leaves running is still ended, every summary written. Each
/// run exits 0, as its benchmark does.
#[test]
fn run_keeps_its_status_with_a_stderr_no_one_reads() {
    let rig = route_rig(&["nsys"]);
    for tree in ["a", "b"] {
        let dir = rig.dir.path().join(format!("build/{tree}/bin/ptests"));
        std::fs::create_dir_all(&dir).expect("create a build tree");
        write_executable(
            &dir.join("Short_PTEST"),
            &format!("#!/bin/sh\necho \"{tree} $*\" >> '{}'\n", rig.log.display()),
        );
    }
    let bench = rig.bench.to_string_lossy().into_owned();
    let start = |args: &[&str]| {
        let mut command = Command::new(bin());
        command
            .args(args)
            .env("PATH", rig.dir.path().join("tools"))
            .current_dir(rig.dir.path());
        command
    };
    let mut nsight = start(&["run", &bench, "--profile", "nsight"]);
    nsight.env("FAKE_NSYS_STATS", "leave");
    let (mut held, holder) = std::io::pipe().expect("a pipe");
    inherit(&mut nsight, &holder);
    for mut command in [
        start(&["run", "Short"]),
        start(&["run", "build/a/bin/ptests/Short_PTEST", "--analyze"]),
        nsight,
    ] {
        let out = output_with_stderr_no_one_reads(&mut command);
        assert_eq!(out.status.code(), Some(0), "{command:?}: {:?}", out.status);
    }
    drop(holder);
    let log = std::fs::read_to_string(&rig.log).unwrap_or_default();
    assert!(log.starts_with("a \na \n"), "{log}");
    assert!(
        all_ended(&mut held, std::time::Duration::from_secs(20)),
        "a process the nsight run started still runs"
    );
    for report in [
        "cuda_gpu_kern_sum",
        "cuda_api_sum",
        "cuda_gpu_mem_size_sum",
        "cuda_gpu_mem_time_sum",
    ] {
        let summary = rig
            .dir
            .path()
            .join(format!("bench-out/fake_bench.nsight/{report}.txt"));
        assert_eq!(
            std::fs::read_to_string(summary).unwrap_or_default(),
            "fake summary\n",
            "{report}"
        );
    }
}

/// @test bench run interrupted while `nsys stats` runs (SIGINT sent to bench
/// run alone, at its default action): nsys stats and the process it started
/// are ended, and bench run ends by that signal.
#[test]
fn run_nsight_stats_interrupted() {
    let rig = route_rig(&["nsys"]);
    let stats = rig.dir.path().join("nsys_stats.pid");
    let run = run_rig_bounded(
        &rig,
        &["--profile", "nsight"],
        &[("FAKE_NSYS_STATS", "wait")],
        Sigint::Default,
        std::time::Duration::from_secs(30),
        |bench| {
            pid_written(&stats);
            let out =
                output_of(Command::new("/bin/sh").args(["-c", &format!("kill -INT {bench}")]));
            assert!(out.status.success(), "kill -INT {bench} failed");
        },
    );
    let stats = pid_written(&stats);
    let started = pid_written(&rig.dir.path().join("nsys_started.pid"));
    let (stats_running, started_running) = (still_running(stats), still_running(started));
    assert!(
        run.returned && run.elapsed < std::time::Duration::from_secs(10),
        "bench run did not end on SIGINT: returned {} after {:?}",
        run.returned,
        run.elapsed
    );
    assert_eq!(run.signal, Some(2), "{}", run.stderr);
    assert!(
        !stats_running && !started_running,
        "still running: nsys stats {stats} {stats_running}, its process {started} \
         {started_running}"
    );
}

/* ----------------------------- Run: Callgrind Analysis ----------------------------- */

/// @test --profile-analyze, given to bench run or forwarded after `--`,
/// annotates the callgrind profile after valgrind has written it, and the
/// benchmark is asked for the analysis once.
#[test]
fn run_callgrind_analyze_after_exit() {
    for forwarded in [false, true] {
        let rig = route_rig(&["valgrind", "callgrind_annotate"]);
        let args: &[&str] = if forwarded {
            &["--profile", "callgrind", "--", "--profile-analyze"]
        } else {
            &["--profile", "callgrind", "--profile-analyze"]
        };
        let (rc, stdout, err, log) = run_rig_env(&rig, args, &[]);
        assert_eq!(rc, 0, "{args:?}: {err}");
        let lines: Vec<&str> = log.lines().collect();
        assert_eq!(lines.len(), 2, "{args:?}: {log}");
        assert!(
            lines[0].starts_with("valgrind wrap=callgrind --tool=callgrind")
                && lines[0].ends_with("--profile callgrind --profile-analyze"),
            "{args:?}: the benchmark is asked for the analysis once: {log}"
        );
        assert_eq!(
            lines[1],
            "callgrind_annotate wrap= --auto=yes \
             bench-out/fake_bench.callgrind/callgrind.out",
            "{args:?}: annotated after the run: {log}"
        );
        assert!(
            stdout.contains(
                "--- callgrind_annotate bench-out/fake_bench.callgrind/callgrind.out \
                 (first 40 lines) ---\n\nfake annotation of \
                 bench-out/fake_bench.callgrind/callgrind.out\n"
            ),
            "{args:?}: {stdout}"
        );
    }
}

/// @test A failing or missing callgrind_annotate fails the run as an
/// analysis failure, and the profile is kept.
#[test]
fn run_callgrind_analyze_failure() {
    let profile = "bench-out/fake_bench.callgrind/callgrind.out";
    let rig = route_rig(&["valgrind", "callgrind_annotate"]);
    let (rc, _, err, _) = run_rig_env(
        &rig,
        &["--profile", "callgrind", "--profile-analyze"],
        &[("FAKE_ANNOTATE", "fail")],
    );
    assert_eq!(rc, 1, "{err}");
    assert!(
        err.contains(&format!(
            "Error: --profile callgrind failed: analysis: {} exited with status 1: fake annotate: \
             cannot read the profile; the profile is kept at {profile}",
            rig.dir.path().join("tools/callgrind_annotate").display()
        )),
        "{err}"
    );
    assert!(rig.dir.path().join(profile).is_file());

    // No profile: the run fails at completion, and nothing is annotated.
    let rig = route_rig(&["valgrind", "callgrind_annotate"]);
    let (rc, _, err, log) = run_rig_env(
        &rig,
        &["--profile", "callgrind", "--profile-analyze"],
        &[("FAKE_WRITE", "none")],
    );
    assert_eq!(rc, 1, "{err}");
    assert!(
        err.contains(&format!("completion: {profile} was not written")),
        "{err}"
    );
    assert!(
        !log.contains("callgrind_annotate"),
        "annotated a missing profile: {log}"
    );

    let rig = route_rig(&["valgrind"]);
    let (rc, _, err, _) = run_rig_env(&rig, &["--profile", "callgrind", "--profile-analyze"], &[]);
    assert_eq!(rc, 1, "{err}");
    assert!(
        err.contains(&format!(
            "analysis: callgrind_annotate is not on PATH (it ships with valgrind); the profile \
             is kept at {profile}"
        )),
        "{err}"
    );
    assert!(rig.dir.path().join(profile).is_file());
}

/// How a bounded `bench run` ended.
struct BoundedRun {
    /// False when bench run had not returned within the bound and was killed.
    returned: bool,
    elapsed: std::time::Duration,
    code: Option<i32>,
    signal: Option<i32>,
    stdout: String,
    stderr: String,
}

/// The SIGINT action a bounded run's `bench run` starts with. A child keeps
/// an ignored action across exec, so without this the test would run bench
/// with whatever this test process inherited: a background job of a
/// non-interactive shell starts with SIGINT ignored.
#[derive(Clone, Copy)]
enum Sigint {
    /// The default action: the signal ends the process.
    Default,
    /// Ignored, as such a background job starts.
    Ignored,
}

/// Give SIGINT the action @p sigint in the process @p command starts.
fn start_with_sigint(command: &mut Command, sigint: Sigint) {
    use std::os::unix::process::CommandExt;

    let handler = match sigint {
        Sigint::Default => libc::SIG_DFL,
        Sigint::Ignored => libc::SIG_IGN,
    };
    // SAFETY: the closure runs in the child between fork and exec and calls
    // only sigaction, which is async-signal-safe; a zeroed sigaction is a
    // valid value of the type, given the default or the ignore handler.
    unsafe {
        command.pre_exec(move || {
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = handler;
            if libc::sigaction(libc::SIGINT, &action, std::ptr::null_mut()) == 0 {
                Ok(())
            } else {
                Err(std::io::Error::last_os_error())
            }
        });
    }
}

/// `bench run <rig's benchmark> <args>` with PATH set to the rig's stand-ins,
/// @p env added and SIGINT's action @p sigint, given @p bound to return; past
/// it, bench run is killed and the result says so. @p during runs once bench
/// run has started, with its process id.
fn run_rig_bounded(
    rig: &RouteRig,
    args: &[&str],
    env: &[(&str, &str)],
    sigint: Sigint,
    bound: std::time::Duration,
    during: impl FnOnce(u32),
) -> BoundedRun {
    use std::os::unix::process::ExitStatusExt;

    let out_path = rig.dir.path().join("bench.stdout");
    let err_path = rig.dir.path().join("bench.stderr");
    let mut command = Command::new(bin());
    command
        .arg("run")
        .arg(&rig.bench)
        .args(args)
        .env("PATH", rig.dir.path().join("tools"))
        .current_dir(rig.dir.path())
        .stdin(Stdio::null())
        .stdout(std::fs::File::create(&out_path).expect("bench stdout file"))
        .stderr(std::fs::File::create(&err_path).expect("bench stderr file"));
    for (k, v) in env {
        command.env(k, v);
    }
    start_with_sigint(&mut command, sigint);
    let started = std::time::Instant::now();
    let mut child = {
        let _gate = START_GATE.read().unwrap_or_else(|e| e.into_inner());
        command.spawn().expect("spawn bench")
    };
    during(child.id());
    let mut returned = true;
    let status = loop {
        if let Some(status) = child.try_wait().expect("wait for bench") {
            break status;
        }
        if started.elapsed() >= bound {
            returned = false;
            let _ = child.kill();
            break child.wait().expect("reap bench");
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    };
    BoundedRun {
        returned,
        elapsed: started.elapsed(),
        code: status.code(),
        signal: status.signal(),
        stdout: std::fs::read_to_string(&out_path).unwrap_or_default(),
        stderr: std::fs::read_to_string(&err_path).unwrap_or_default(),
    }
}

/// Whether process @p pid still runs: listed in /proc and neither a zombie
/// nor dead. Read only; this file never signals a process a stand-in started.
fn still_running(pid: u32) -> bool {
    let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) else {
        return false;
    };
    let state = stat
        .rsplit_once(')')
        .and_then(|(_, rest)| rest.split_whitespace().next())
        .unwrap_or("");
    !matches!(state, "" | "Z" | "X")
}

/// The process id a stand-in wrote to @p path, waiting up to 10 s for it.
fn pid_written(path: &Path) -> u32 {
    let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        if let Some(pid) = std::fs::read_to_string(path)
            .ok()
            .and_then(|text| text.trim().parse().ok())
        {
            return pid;
        }
        assert!(
            std::time::Instant::now() < until,
            "{} was not written",
            path.display()
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

/// @test A callgrind_annotate that starts a process holding its output and
/// exits: bench run returns at once instead of waiting on that process, ends
/// it itself (this test only looks at it), prints the annotation and says
/// what it ended.
#[test]
fn run_callgrind_analyze_annotator_leaves_a_process() {
    let rig = route_rig(&["valgrind", "callgrind_annotate"]);
    let left = rig.dir.path().join("left.pid");
    write_executable(
        &rig.dir.path().join("tools/callgrind_annotate"),
        &format!(
            "#!/bin/sh\necho \"fake annotation of $2\"\n/bin/sleep 60 &\necho $! > '{}'\nexit 0\n",
            left.display()
        ),
    );
    let run = run_rig_bounded(
        &rig,
        &["--profile", "callgrind", "--profile-analyze"],
        &[],
        Sigint::Default,
        std::time::Duration::from_secs(20),
        |_| {},
    );
    let left = pid_written(&left);
    let left_running = still_running(left);
    assert!(
        run.returned && run.elapsed < std::time::Duration::from_secs(10),
        "bench run waited on the annotator's process: returned {} after {:?}",
        run.returned,
        run.elapsed
    );
    assert!(
        !left_running,
        "the annotator's process {left} still runs after bench run returned"
    );
    assert_eq!(run.code, Some(0), "{}", run.stderr);
    assert!(
        run.stdout
            .contains("fake annotation of bench-out/fake_bench.callgrind/callgrind.out"),
        "{}",
        run.stdout
    );
    assert!(
        run.stderr.contains(&format!(
            "[bench] {} exited and left 1 process of its own running; bench run ended it",
            rig.dir.path().join("tools/callgrind_annotate").display()
        )),
        "{}",
        run.stderr
    );
}

/// @test bench run interrupted while callgrind_annotate runs (SIGINT sent
/// to bench run alone, which starts with SIGINT's default action whatever
/// this test inherited): the annotator and the process it started are ended
/// by bench run, which then ends by that signal.
#[test]
fn run_callgrind_analyze_interrupted() {
    let rig = route_rig(&["valgrind", "callgrind_annotate"]);
    let annotator = rig.dir.path().join("annotator.pid");
    let started = rig.dir.path().join("started.pid");
    write_executable(
        &rig.dir.path().join("tools/callgrind_annotate"),
        &format!(
            "#!/bin/sh\n/bin/sleep 60 &\necho $! > '{}'\necho $$ > '{}'\nwait\n",
            started.display(),
            annotator.display()
        ),
    );
    let run = run_rig_bounded(
        &rig,
        &["--profile", "callgrind", "--profile-analyze"],
        &[],
        Sigint::Default,
        std::time::Duration::from_secs(20),
        |bench| {
            pid_written(&annotator);
            let out =
                output_of(Command::new("/bin/sh").args(["-c", &format!("kill -INT {bench}")]));
            assert!(out.status.success(), "kill -INT {bench} failed");
        },
    );
    let (annotator, started) = (pid_written(&annotator), pid_written(&started));
    let (annotator_running, started_running) = (still_running(annotator), still_running(started));
    assert!(
        run.returned && run.elapsed < std::time::Duration::from_secs(10),
        "bench run did not end on SIGINT: returned {} after {:?}",
        run.returned,
        run.elapsed
    );
    assert_eq!(
        run.signal,
        Some(2),
        "bench run did not end by SIGINT: {}",
        run.stderr
    );
    assert!(
        !annotator_running && !started_running,
        "still running after bench run ended: annotator {annotator} {annotator_running}, \
         its process {started} {started_running}"
    );
}

/// @test bench run started with SIGINT ignored, as a background job of a
/// non-interactive shell starts, leaves it ignored: SIGINT sent while
/// callgrind_annotate runs does not end the run, and the annotation ends by
/// itself, well within its bound, and is printed.
#[test]
fn run_callgrind_analyze_inherited_ignore_stays() {
    let rig = route_rig(&["valgrind", "callgrind_annotate"]);
    let annotator = rig.dir.path().join("annotator.pid");
    write_executable(
        &rig.dir.path().join("tools/callgrind_annotate"),
        &format!(
            "#!/bin/sh\necho $$ > '{}'\n/bin/sleep 2\necho \"fake annotation of $2\"\nexit 0\n",
            annotator.display()
        ),
    );
    let run = run_rig_bounded(
        &rig,
        &["--profile", "callgrind", "--profile-analyze"],
        &[],
        Sigint::Ignored,
        std::time::Duration::from_secs(20),
        |bench| {
            pid_written(&annotator);
            let out =
                output_of(Command::new("/bin/sh").args(["-c", &format!("kill -INT {bench}")]));
            assert!(out.status.success(), "kill -INT {bench} failed");
        },
    );
    let annotator = pid_written(&annotator);
    let annotator_running = still_running(annotator);
    assert!(
        run.returned && run.elapsed < std::time::Duration::from_secs(10),
        "the annotation did not end within its time: returned {} after {:?}",
        run.returned,
        run.elapsed
    );
    assert_eq!(run.signal, None, "an ignored SIGINT ended bench run");
    assert_eq!(run.code, Some(0), "{}", run.stderr);
    assert!(
        run.stdout
            .contains("fake annotation of bench-out/fake_bench.callgrind/callgrind.out"),
        "{}",
        run.stdout
    );
    assert!(!annotator_running, "the annotator {annotator} still runs");
}

/* ----------------------------- Run: The Benchmark's Own Path ----------------------------- */

/// A route rig with `mybench` in its working directory, a stand-in benchmark
/// that logs "local <args>"; with @p impostor, another `mybench` first on
/// PATH logs "impostor <args>". The local one is executable unless
/// @p local_executable is false.
fn bare_name_rig(programs: &[&str], impostor: bool, local_executable: bool) -> RouteRig {
    let rig = route_rig(programs);
    let local = rig.dir.path().join("mybench");
    write_executable(
        &local,
        &format!("#!/bin/sh\necho \"local $*\" >> '{}'\n", rig.log.display()),
    );
    if !local_executable {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&local, std::fs::Permissions::from_mode(0o644)).expect("chmod");
    }
    if impostor {
        write_executable(
            &rig.dir.path().join("tools/mybench"),
            &format!(
                "#!/bin/sh\necho \"impostor $*\" >> '{}'\n",
                rig.log.display()
            ),
        );
    }
    rig
}

/// `bench <command> mybench <args>` in the rig's folder, PATH its stand-ins:
/// the exit status, stdout, stderr and the stand-ins' log.
fn run_bare_name(rig: &RouteRig, command: &str, args: &[&str]) -> (i32, String, String, String) {
    let out = output_of(
        Command::new(bin())
            .arg(command)
            .arg("mybench")
            .args(args)
            .env("PATH", rig.dir.path().join("tools"))
            .current_dir(rig.dir.path()),
    );
    (
        out.status.code().unwrap_or(255),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
        std::fs::read_to_string(&rig.log).unwrap_or_default(),
    )
}

/// @test A benchmark named without a directory is the working directory's,
/// as `bench doctor` reads it: `bench run mybench` starts `./mybench` when
/// nothing of that name is on PATH, and when another `mybench` is.
#[test]
fn run_bare_name_is_the_working_directorys() {
    for impostor in [false, true] {
        let rig = bare_name_rig(&[], impostor, true);
        let (code, stdout, err, log) = run_bare_name(&rig, "run", &["--cycles", "1"]);
        assert_eq!(code, 0, "impostor {impostor}: {err}");
        assert!(
            stdout.contains("Running: ./mybench --cycles 1"),
            "impostor {impostor}: {stdout}"
        );
        assert_eq!(log, "local --cycles 1\n", "impostor {impostor}");
    }
}

/// @test The taskset and wrapped routes and `bench profile-all` hand the
/// tools `./mybench`, which no tool looks up on PATH, with an impostor there.
#[test]
fn run_bare_name_reaches_every_route() {
    let rig = bare_name_rig(&["taskset", "valgrind"], true, true);
    let (code, _, err, log) = run_bare_name(&rig, "run", &["--taskset", "0"]);
    assert_eq!(code, 0, "{err}");
    assert!(
        log.starts_with("taskset wrap= -c 0 ./mybench"),
        "taskset: {log}"
    );
    let rig = bare_name_rig(&["taskset", "valgrind"], true, true);
    let (code, _, err, log) = run_bare_name(&rig, "run", &["--profile", "massif"]);
    assert_eq!(code, 0, "{err}");
    assert!(
        log.starts_with("valgrind wrap=massif --tool=massif") && log.contains(" ./mybench "),
        "wrapped: {log}"
    );
    let rig = bare_name_rig(&["taskset", "valgrind"], true, true);
    let out = rig.dir.path().join("out");
    let (code, _, err, log) = run_bare_name(
        &rig,
        "profile-all",
        &[
            "--profilers",
            "massif",
            "--out",
            out.to_str().expect("UTF-8"),
        ],
    );
    assert_eq!(code, 0, "{err}");
    assert!(
        log.starts_with("valgrind wrap=massif --tool=massif") && log.contains(" ./mybench "),
        "profile-all: {log}"
    );
    assert!(!log.contains("impostor"), "{log}");
}

/// @test A working-directory benchmark without an execute bit is refused
/// before anything starts, naming it; the `mybench` on PATH is not run in
/// its place.
#[test]
fn run_bare_name_not_executable_is_refused() {
    let rig = bare_name_rig(&[], true, false);
    let (code, _, err, log) = run_bare_name(&rig, "run", &[]);
    assert_eq!(code, 1, "{err}");
    assert!(
        err.contains("invalid arguments: ./mybench is not executable"),
        "{err}"
    );
    assert_eq!(log, "", "something ran: {log}");
    let (code, _, err, log) = run_bare_name(&rig, "profile-all", &["--profilers", "massif"]);
    assert_eq!(code, 1, "{err}");
    assert!(
        err.contains("invalid arguments: ./mybench is not executable"),
        "{err}"
    );
    assert_eq!(log, "", "something ran: {log}");
}

/* ----------------------------- Run: Sampling Rate ----------------------------- */

/// The variables a sampling-rate stand-in records: the start-up setting, and
/// everything a wrap or a capture started at launch would add.
const STARTUP_VARIABLES: &str =
    "CPUPROFILE_FREQUENCY|CPUPROFILE|HEAPPROFILE|VERNIER_EXTERNAL_WRAP|\
                                 VERNIER_EXTERNAL_WRAP_DIR|LD_PRELOAD|MALLOC_CONF";

/// A private directory with a stand-in benchmark and, in its `tools/`, a
/// stand-in valgrind. Each start of either appends to `record` a line naming
/// it, then each of STARTUP_VARIABLES it was given as NAME=value (sorted; an
/// unset one is absent), then its arguments, and exits 0; valgrind writes
/// the massif output its arguments name, as the tool would.
struct RateRig {
    dir: tempfile::TempDir,
    record: PathBuf,
    bench: PathBuf,
}

fn rate_rig() -> RateRig {
    let dir = tempfile::tempdir().expect("tempdir");
    let record = dir.path().join("record.log");
    let tools = dir.path().join("tools");
    std::fs::create_dir_all(&tools).expect("create the tools dir");
    let recorder = |name: &str| {
        format!(
            "#!/bin/sh\n{{ echo \"== {name}\"; env | grep -E '^({STARTUP_VARIABLES})=' | \
             LC_ALL=C sort; echo \"argv=$*\"; }} >> '{}'\n",
            record.display()
        )
    };
    let bench = dir.path().join("fake_bench");
    write_executable(&bench, &recorder("bench"));
    let valgrind = recorder("valgrind")
        + "for a in \"$@\"; do case \"$a\" in --massif-out-file=*) echo fake > \"${a#*=}\" ;; \
           esac; done\n";
    write_executable(&tools.join("valgrind"), &valgrind);
    RateRig { dir, record, bench }
}

/// `bench <command> <rig's benchmark> <args>` in the rig, with its stand-ins
/// first on PATH, every STARTUP_VARIABLES removed and then @p env added;
/// returns the exit status, stdout, stderr and the record.
fn run_rate_command(
    rig: &RateRig,
    command: &str,
    args: &[&str],
    env: &[(&str, &str)],
) -> (i32, String, String, String) {
    let mut cmd = Command::new(bin());
    cmd.arg(command)
        .arg(&rig.bench)
        .args(args)
        .env(
            "PATH",
            format!("{}:/usr/bin:/bin", rig.dir.path().join("tools").display()),
        )
        .current_dir(rig.dir.path());
    for name in STARTUP_VARIABLES.split('|') {
        cmd.env_remove(name);
    }
    for (k, v) in env {
        cmd.env(k, v);
    }
    let out = output_of(&mut cmd);
    (
        out.status.code().unwrap_or(255),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
        std::fs::read_to_string(&rig.record).unwrap_or_default(),
    )
}

/// `run_rate_command` for `bench run`.
fn run_rate(rig: &RateRig, args: &[&str], env: &[(&str, &str)]) -> (i32, String, String, String) {
    run_rate_command(rig, "run", args, env)
}

/// @test --profile gperf --profile-frequency starts the benchmark with
/// CPUPROFILE_FREQUENCY set to the rate's canonical value and the flag given
/// once, and adds nothing else: no wrap metadata, no CPUPROFILE, no folder.
/// The Running: line shows the setting.
#[test]
fn run_rate_starts_the_benchmark_with_it() {
    let rig = rate_rig();
    let (code, out, err, record) = run_rate(
        &rig,
        &[
            "--profile",
            "gperf",
            "--profile-frequency",
            "0250",
            "--",
            "--gtest_filter=A.*",
        ],
        &[],
    );
    assert_eq!(code, 0, "{err}");
    assert_eq!(
        record,
        "== bench\nCPUPROFILE_FREQUENCY=250\nargv=--profile gperf --profile-frequency 250 \
         --gtest_filter=A.*\n"
    );
    assert!(
        out.contains("Running: CPUPROFILE_FREQUENCY=250 ")
            && out.contains(" --profile gperf --profile-frequency 250 '--gtest_filter=A.*'"),
        "{out}"
    );
    assert!(
        !rig.dir.path().join("bench-out").exists(),
        "a folder was created for a profile bench run does not wrap"
    );
}

/// @test The rate given after `--`, where the benchmark reads it, is the
/// request's: the benchmark starts with the variable and gets the flag once.
#[test]
fn run_forwarded_rate_is_the_requests() {
    let rig = rate_rig();
    let (code, _, err, record) = run_rate(
        &rig,
        &[
            "--profile",
            "gperf",
            "--",
            "--profile-frequency",
            "1000",
            "--cycles",
            "5",
        ],
        &[],
    );
    assert_eq!(code, 0, "{err}");
    assert_eq!(
        record,
        "== bench\nCPUPROFILE_FREQUENCY=1000\nargv=--profile gperf --profile-frequency 1000 \
         --cycles 5\n"
    );
}

/// @test Without a request bench run sets nothing: an inherited
/// CPUPROFILE_FREQUENCY reaches the benchmark untouched, and none stays
/// none; a request replaces the inherited value for the benchmark.
#[test]
fn run_inherited_rate_passes_and_a_request_overrides_it() {
    let rig = rate_rig();
    let (code, out, err, record) = run_rate(&rig, &["--profile", "gperf"], &[]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(record, "== bench\nargv=--profile gperf\n");
    assert!(!out.contains("CPUPROFILE_FREQUENCY"), "{out}");

    let rig = rate_rig();
    let (code, out, err, record) = run_rate(
        &rig,
        &["--profile", "gperf"],
        &[("CPUPROFILE_FREQUENCY", "250")],
    );
    assert_eq!(code, 0, "{err}");
    assert_eq!(
        record,
        "== bench\nCPUPROFILE_FREQUENCY=250\nargv=--profile gperf\n"
    );
    assert!(!out.contains("CPUPROFILE_FREQUENCY"), "{out}");

    let rig = rate_rig();
    let (code, _, err, record) = run_rate(
        &rig,
        &["--profile", "gperf", "--profile-frequency", "1000"],
        &[("CPUPROFILE_FREQUENCY", "250")],
    );
    assert_eq!(code, 0, "{err}");
    assert_eq!(
        record,
        "== bench\nCPUPROFILE_FREQUENCY=1000\nargv=--profile gperf --profile-frequency 1000\n"
    );
}

/// @test A rate that cannot apply starts nothing and creates nothing: one
/// that is not a whole number from 1 to 4000, the "=" spelling after `--`,
/// two different rates, a rate with no profiler (none given, or cupti) and
/// one for a profile that takes none, wrapped (massif) or not (perf,
/// jemalloc's environment wrap).
#[test]
fn run_refuses_a_rate_that_cannot_apply() {
    for (args, expected) in [
        (
            &["--profile", "gperf", "--profile-frequency", "abc"][..],
            "--profile-frequency: 'abc' is not a whole number of Hz from 1 to 4000",
        ),
        (
            &["--profile", "gperf", "--profile-frequency", "4001"][..],
            "--profile-frequency: '4001' is not a whole number of Hz from 1 to 4000",
        ),
        (
            &["--profile", "gperf", "--profile-frequency", "-5"][..],
            "--profile-frequency: '-5' is not a whole number of Hz from 1 to 4000",
        ),
        (
            &["--profile", "gperf", "--", "--profile-frequency=1000"][..],
            "--profile-frequency=1000 after --: give it as --profile-frequency 1000",
        ),
        (
            &[
                "--profile",
                "gperf",
                "--profile-frequency",
                "250",
                "--",
                "--profile-frequency",
                "1000",
            ][..],
            "--profile-frequency is given more than once with different values",
        ),
        (
            &["--profile-frequency", "250"][..],
            "--profile-frequency 250 cannot apply: no profiler is selected",
        ),
        (
            &["--profile", "cupti", "--profile-frequency", "250"][..],
            "--profile-frequency 250 cannot apply: no profiler is selected",
        ),
        (
            &["--profile", "perf", "--profile-frequency", "250"][..],
            "--profile perf does not take it",
        ),
        (
            &["--profile", "massif", "--profile-frequency", "250"][..],
            "--profile massif does not take it",
        ),
        (
            &["--profile", "jemalloc", "--profile-frequency", "250"][..],
            "--profile jemalloc does not take it",
        ),
    ] {
        let rig = rate_rig();
        let (code, _, err, record) = run_rate(&rig, args, &[]);
        assert_eq!(code, 1, "{args:?}: {err}");
        assert!(err.contains(expected), "{args:?}: {err}");
        assert_eq!(record, "", "{args:?}: something was started");
        assert!(
            !rig.dir.path().join("bench-out").exists(),
            "{args:?}: a folder was created"
        );
    }
}

/// @test The wraps keep their metadata and folder, and bench run gives them
/// no rate: massif's valgrind is told its wrap and folder and nothing else,
/// and an inherited CPUPROFILE_FREQUENCY reaches it untouched; jemalloc's
/// environment wrap, where the loader can preload the library, keeps its
/// preload, configuration and wrap variables.
#[test]
fn run_wraps_keep_their_metadata_and_get_no_rate() {
    let rig = rate_rig();
    let (code, _, err, record) = run_rate(&rig, &["--profile", "massif"], &[]);
    assert_eq!(code, 0, "{err}");
    assert!(
        record.starts_with(
            "== valgrind\nVERNIER_EXTERNAL_WRAP=massif\nVERNIER_EXTERNAL_WRAP_DIR=bench-out/\
             fake_bench.massif\nargv=--tool=massif "
        ),
        "{record}"
    );
    assert!(rig
        .dir
        .path()
        .join("bench-out/fake_bench.massif/massif.out")
        .is_file());

    let rig = rate_rig();
    let (code, _, err, record) = run_rate(
        &rig,
        &["--profile", "massif"],
        &[("CPUPROFILE_FREQUENCY", "250")],
    );
    assert_eq!(code, 0, "{err}");
    assert!(
        record.starts_with("== valgrind\nCPUPROFILE_FREQUENCY=250\nVERNIER_EXTERNAL_WRAP=massif\n"),
        "{record}"
    );

    let rig = rate_rig();
    let (_, _, _, record) = run_rate(&rig, &["--profile", "jemalloc"], &[]);
    if !record.contains("LD_PRELOAD=libjemalloc.so.2") {
        eprintln!("skipped jemalloc's wrap: the loader cannot preload libjemalloc.so.2 here");
        return;
    }
    // The benchmark's own start: the lines before its first argv line.
    let first: Vec<&str> = record
        .lines()
        .take_while(|line| !line.starts_with("argv="))
        .collect();
    assert_eq!(first[0], "== bench", "{record}");
    let names: Vec<&str> = first[1..]
        .iter()
        .map(|line| line.split('=').next().unwrap_or(""))
        .collect();
    assert_eq!(
        names,
        [
            "LD_PRELOAD",
            "MALLOC_CONF",
            "VERNIER_EXTERNAL_WRAP",
            "VERNIER_EXTERNAL_WRAP_DIR"
        ],
        "{record}"
    );
    assert!(
        first.contains(&"VERNIER_EXTERNAL_WRAP=jemalloc")
            && first.contains(&"VERNIER_EXTERNAL_WRAP_DIR=bench-out/fake_bench.jemalloc")
            && first.iter().any(|l| l.starts_with("MALLOC_CONF=prof:true,")
                && l.ends_with("prof_prefix:bench-out/fake_bench.jemalloc/jeprof")),
        "{record}"
    );
}

/// @test bench doctor gives the benchmark the start-up setting bench run
/// would, so its row answers for that start, by either spelling; a rate for
/// a profile that takes none is refused before the benchmark starts.
#[test]
fn doctor_starts_the_benchmark_as_bench_run_would() {
    let rig = rate_rig();
    let (code, _, err, record) = run_rate_command(
        &rig,
        "doctor",
        &["--profile", "gperf", "--profile-frequency", "250"],
        &[],
    );
    assert_eq!(code, 0, "{err}");
    assert_eq!(
        record,
        "== bench\nCPUPROFILE_FREQUENCY=250\nargv=--profile-check --profile gperf \
         --profile-frequency 250\n"
    );

    let rig = rate_rig();
    let (code, _, err, record) = run_rate_command(
        &rig,
        "doctor",
        &["--profile", "gperf", "--", "--profile-frequency", "1000"],
        &[],
    );
    assert_eq!(code, 0, "{err}");
    assert_eq!(
        record,
        "== bench\nCPUPROFILE_FREQUENCY=1000\nargv=--profile-check --profile gperf \
         --profile-frequency 1000\n"
    );

    let rig = rate_rig();
    let (code, _, err, record) = run_rate_command(
        &rig,
        "doctor",
        &["--profile", "perf", "--profile-frequency", "250"],
        &[],
    );
    assert_eq!(code, 1, "{err}");
    assert!(err.contains("--profile perf does not take it"), "{err}");
    assert_eq!(record, "", "the benchmark was started");
}

/* ----------------------------- Run: Project Defaults ----------------------------- */

/// Write @p text as the `.bench.yaml` of the folder bench runs from in @p rig.
fn bench_yaml(rig: &RouteRig, text: &str) {
    std::fs::write(rig.dir.path().join(".bench.yaml"), text).expect("write .bench.yaml");
}

/// Fail unless no folder above @p dir holds a `.bench.yaml`: bench looks for
/// one from the working directory up, and a stray one there would decide
/// what these tests check.
fn no_bench_yaml_above(dir: &Path) {
    let found = vernier_rust_tools::bench::config::find(dir);
    assert!(
        found.is_none(),
        "{found:?} would be read as this test's .bench.yaml; move it away to run these tests"
    );
}

/// @test bench run gives the benchmark the project's default filter, once.
#[test]
fn run_passes_the_configured_filter() {
    let rig = route_rig(&[]);
    bench_yaml(&rig, "gtest_filter: \"Join.*\"\n");
    let (code, err, log) = run_rig(&rig, &[]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(log, "bench wrap= --gtest_filter=Join.*\n");
}

/// @test A filter given after `--` takes precedence over the configured one,
/// which the benchmark is then not given at all.
#[test]
fn run_command_line_filter_takes_precedence() {
    let rig = route_rig(&[]);
    bench_yaml(&rig, "gtest_filter: \"Join.*\"\n");
    let (code, err, log) = run_rig(&rig, &["--", "--gtest_filter=Other.*"]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(log, "bench wrap= --gtest_filter=Other.*\n");
}

/// @test The configured filter goes after the profile request and before
/// the arguments after `--`, which the file's other defaults precede too, and
/// the Running line shows it.
#[test]
fn run_configured_filter_goes_before_the_forwarded_arguments() {
    let rig = route_rig(&[]);
    bench_yaml(&rig, "cycles: 7\ngtest_filter: \"Join.*\"\n");
    let (code, out, err, log) =
        run_rig_env(&rig, &["--profile", "perf", "--", "--repeats", "2"], &[]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(
        log,
        "bench wrap= --cycles 7 --profile perf --gtest_filter=Join.* --repeats 2\n"
    );
    assert!(
        out.contains(" --profile perf '--gtest_filter=Join.*' --repeats 2"),
        "{out}"
    );
}

/// @test Without a configured filter, no file or a file without the key,
/// bench run gives the benchmark none.
#[test]
fn run_without_a_configured_filter_passes_none() {
    let rig = route_rig(&[]);
    no_bench_yaml_above(rig.dir.path());
    let (code, err, _) = run_rig(&rig, &[]);
    assert_eq!(code, 0, "{err}");
    bench_yaml(&rig, "cycles: 7\n");
    let (code, err, log) = run_rig(&rig, &[]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(log, "bench wrap= \nbench wrap= --cycles 7\n");
}

/// @test bench run gives the benchmark the file's target_time, as written,
/// when --target-time is not given, and the command line's when it is.
#[test]
fn run_passes_the_configured_target_time() {
    let rig = route_rig(&[]);
    bench_yaml(&rig, "target_time: 250ms\n");
    let (code, err, _) = run_rig(&rig, &[]);
    assert_eq!(code, 0, "{err}");
    let (code, err, log) = run_rig(&rig, &["--target-time", "1s"]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(
        log,
        "bench wrap= --target-time 250ms\nbench wrap= --target-time 1s\n"
    );
}

/// @test A --quick given to bench run or after `--` takes precedence over
/// the file's cycles, repeats and target_time: the benchmark gets --quick and
/// none of them, while the file's filter, which is no size, still applies. A
/// --cycles given beside --quick on the command line reaches the benchmark
/// too, which then runs that many cycles and quick's other sizes. A CSV named
/// --quick is no --quick: that run gets the file's sizes, as with any path.
#[test]
fn run_quick_takes_precedence_over_the_files_sizes() {
    let rig = route_rig(&[]);
    bench_yaml(
        &rig,
        "cycles: 10000\nrepeats: 10\ntarget_time: 100ms\ngtest_filter: \"Join.*\"\n",
    );
    let (code, err, _) = run_rig(&rig, &["--quick"]);
    assert_eq!(code, 0, "{err}");
    let (code, err, _) = run_rig(&rig, &["--", "--quick"]);
    assert_eq!(code, 0, "{err}");
    let (code, err, _) = run_rig(&rig, &["--quick", "--cycles", "7"]);
    assert_eq!(code, 0, "{err}");
    let (code, err, _) = run_rig(&rig, &["--", "--csv", "--quick"]);
    assert_eq!(code, 0, "{err}");
    let (code, err, log) = run_rig(&rig, &["--", "--csv", "run.csv"]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(
        log,
        "bench wrap= --quick --gtest_filter=Join.*\n\
         bench wrap= --gtest_filter=Join.* --quick\n\
         bench wrap= --quick --cycles 7 --gtest_filter=Join.*\n\
         bench wrap= --csv --quick --cycles 10000 --target-time 100ms --repeats 10 --gtest_filter=Join.*\n\
         bench wrap= --csv run.csv --cycles 10000 --target-time 100ms --repeats 10 --gtest_filter=Join.*\n"
    );
}

/// @test The file's profile_output_dir is a default: bench run gives it to
/// the benchmark when no output folder is given, and an output folder given
/// after `--` (here as the binary's --artifact-root, which bench run takes
/// as if given to it) takes precedence over it, once, instead of being
/// refused as a second value.
#[test]
fn run_output_folder_after_the_separator_takes_precedence_over_the_files() {
    let rig = route_rig(&[]);
    bench_yaml(&rig, "profile_output_dir: from-yaml\n");
    let (code, err, _) = run_rig(&rig, &["--profile", "perf"]);
    assert_eq!(code, 0, "{err}");
    let (code, err, log) = run_rig(
        &rig,
        &["--profile", "perf", "--", "--artifact-root", "other"],
    );
    assert_eq!(code, 0, "{err}");
    let project = rig_file(&rig).parent().expect("a folder").to_path_buf();
    assert_eq!(
        log,
        format!(
            "bench wrap= --profile perf --profile-output-dir {}/from-yaml\n\
             bench wrap= --profile perf --profile-output-dir other\n",
            project.display()
        )
    );
}

/// `bench <args>` run from @p dir with @p rig's stand-ins on PATH; returns
/// the exit status and stderr.
fn bench_in(rig: &RouteRig, dir: &Path, args: &[&str]) -> (i32, String) {
    let out = output_of(
        Command::new(bin())
            .args(args)
            .env("PATH", rig.dir.path().join("tools"))
            .current_dir(dir),
    );
    (
        out.status.code().unwrap_or(255),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// @test A relative profile_output_dir is read from the folder of the
/// .bench.yaml that names it, wherever bench run runs from below it; a
/// folder given on the command line is read from the working directory.
#[test]
fn run_reads_the_files_output_folder_from_the_files_folder() {
    let rig = route_rig(&[]);
    bench_yaml(&rig, "profile_output_dir: bench-out\n");
    let sub = rig.dir.path().join("sub");
    std::fs::create_dir(&sub).expect("the subfolder");
    let bench = rig.bench.display().to_string();
    for (dir, extra) in [
        (&sub, &[][..]),
        (&rig.dir.path().to_path_buf(), &[][..]),
        (&sub, &["--profile-output-dir", "mine"][..]),
    ] {
        let args = [&["run", &bench, "--profile", "perf"][..], extra].concat();
        let (code, err) = bench_in(&rig, dir, &args);
        assert_eq!(code, 0, "{args:?}: {err}");
    }
    let project = rig_file(&rig).parent().expect("a folder").to_path_buf();
    assert_eq!(
        std::fs::read_to_string(&rig.log).unwrap_or_default(),
        format!(
            "bench wrap= --profile perf --profile-output-dir {0}/bench-out\n\
             bench wrap= --profile perf --profile-output-dir {0}/bench-out\n\
             bench wrap= --profile perf --profile-output-dir mine\n",
            project.display()
        )
    );
}

/// @test profile-all reads the file's relative profile_output_dir from the
/// file's folder too, and an --out given on the command line from the
/// working directory.
#[test]
fn profile_all_reads_the_files_output_folder_from_the_files_folder() {
    let rig = profile_all_rig();
    bench_yaml(&rig, "profile_output_dir: bench-out\n");
    let sub = rig.dir.path().join("sub");
    std::fs::create_dir(&sub).expect("the subfolder");
    let bench = rig.bench.display().to_string();
    for extra in [&[][..], &["--out", "mine"][..]] {
        let args = [&["profile-all", &bench, "--profilers", "perf"][..], extra].concat();
        let (code, err) = bench_in(&rig, &sub, &args);
        assert_eq!(code, 0, "{args:?}: {err}");
    }
    let project = rig_file(&rig).parent().expect("a folder").to_path_buf();
    assert_eq!(
        std::fs::read_to_string(&rig.log).unwrap_or_default(),
        format!(
            "bench --profile perf --profile-output-dir {}/bench-out/perf\n\
             bench --profile perf --profile-output-dir mine/perf\n",
            project.display()
        )
    );
}

/// @test config-validate knows target_time: it is no unrecognized key.
#[test]
fn config_validate_knows_target_time() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join(".bench.yaml");
    std::fs::write(&path, "target_time: 250ms\n").expect("write .bench.yaml");
    let (code, out, err) = run(&["config-validate", &path.display().to_string()]);
    assert_eq!(code, 0, "{err}");
    assert!(
        !out.contains("unrecognized") && !out.contains("target_time"),
        "{out}"
    );
}

/// `bench config-validate` run in @p dir, which finds its file from there
/// up; returns the exit status, stdout and stderr.
fn config_validate_in(dir: &Path) -> (i32, String, String) {
    let out = output_of(Command::new(bin()).arg("config-validate").current_dir(dir));
    (
        out.status.code().unwrap_or(255),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// The `.bench.yaml` of @p rig as bench names it: in the folder the working
/// directory resolves to.
fn rig_file(rig: &RouteRig) -> PathBuf {
    std::fs::canonicalize(rig.dir.path())
        .expect("the rig's folder")
        .join(".bench.yaml")
}

/// @test A .bench.yaml holding a value of the wrong kind stops bench run
/// before anything starts, naming the file and, for each problem, its line,
/// the key and what the key takes. config-validate lists the same problems,
/// and ends with the same error.
#[test]
fn run_stops_on_a_bench_yaml_it_cannot_use() {
    let rig = route_rig(&[]);
    bench_yaml(
        &rig,
        "cycles: many\ngtest_filter: \"Join.*\"\nbin_roots: out\n",
    );
    let expected = format!(
        "Error: {} cannot be used: line 1: cycles: expected a whole number from 1 to \
         2147483647, got 'many'; line 3: bin_roots: expected a list ([\"a\", \"b\"], or one \
         '- item' line each), got 'out'\n",
        rig_file(&rig).display()
    );
    let (code, err, log) = run_rig(&rig, &[]);
    assert_eq!(code, 1, "{err}");
    assert_eq!(err, expected);
    assert_eq!(log, "", "the benchmark was started");

    let (code, out, err) = config_validate_in(rig.dir.path());
    assert_eq!(code, 1, "{out}{err}");
    assert_eq!(err, expected);
    for line in [
        "  [FAIL] line 1: cycles: expected a whole number from 1 to 2147483647, got 'many'\n",
        "  [FAIL] line 3: bin_roots: expected a list ([\"a\", \"b\"], or one '- item' line each), \
         got 'out'\n",
        "  2 fail(s).\n",
    ] {
        assert!(out.contains(line), "{line:?} not in {out}");
    }
}

/// @test A .bench.yaml that cannot be read stops bench run before anything
/// starts, and config-validate, with the same error naming the file.
#[test]
fn run_stops_on_a_bench_yaml_it_cannot_read() {
    let rig = route_rig(&[]);
    std::fs::write(rig.dir.path().join(".bench.yaml"), b"cycles: \xff\n")
        .expect("write .bench.yaml");
    let (code, err, log) = run_rig(&rig, &[]);
    assert_eq!(code, 1, "{err}");
    assert!(
        err.starts_with(&format!(
            "Error: {} cannot be read: ",
            rig_file(&rig).display()
        )),
        "{err}"
    );
    assert_eq!(log, "", "the benchmark was started");
    let (code, out, validate_err) = config_validate_in(rig.dir.path());
    assert_eq!(code, 1, "{out}");
    assert_eq!(validate_err, err);
}

/// @test profile-all stops on a .bench.yaml it cannot use as bench run does:
/// no profile run starts and its output folder is not made.
#[test]
fn profile_all_stops_on_a_bench_yaml_it_cannot_use() {
    let rig = profile_all_rig();
    bench_yaml(&rig, "repeats: 0\n");
    let (code, err, log) = run_profile_all(&rig, "perf", None, &[]);
    assert_eq!(code, 1, "{err}");
    assert_eq!(
        err,
        format!(
            "Error: {} cannot be used: line 1: repeats: expected a whole number from 1 to \
             2147483647, got '0'\n",
            rig_file(&rig).display()
        )
    );
    assert_eq!(log, "", "a profile run was started");
    assert!(
        !rig.dir.path().join("out").exists(),
        "the output folder was made"
    );
}

/// @test The numeric options of bench run, and bench profile-all's
/// `--cycles` and `--repeats`, read their values with the library's
/// `count_option` and the others, whose tests give those every value of the
/// numeric-flag table (`tests/fixtures/numeric_flags.tsv`): a value an option
/// takes reaches the benchmark as that reading passes it on, a count as its
/// number and a duration as written; a value it refuses stops bench before
/// anything starts, with one line naming the option and the value. After
/// `--`, a value is the user's own word to the benchmark, passed as written.
#[test]
fn numeric_options_reach_the_benchmark_as_read() {
    let (run, all) = (route_rig(&[]), profile_all_rig());
    let out = all.dir.path().join("out");
    // Each option, a value it takes and what the benchmark is given for it,
    // and a value it refuses.
    let cases = [
        ("run", "--cycles", "007", "7", "0"),
        ("run", "--repeats", "2147483647", "2147483647", "2147483648"),
        ("run", "--target-time", ".5s", ".5s", "0.5us"),
        ("run", "--profile-test-timeout", "0", "0", "-0"),
        ("profile-all", "--cycles", "010", "10", "1e3"),
        ("profile-all", "--repeats", "3", "3", ""),
    ];
    for (command, option, taken, passed, refused) in cases {
        for (input, wanted) in [(taken, Some(passed)), (refused, None)] {
            let rig = if command == "run" { &run } else { &all };
            let _ = std::fs::remove_file(&rig.log);
            let _ = std::fs::remove_dir_all(&out);
            let (code, err, log) = if command == "run" {
                run_rig(rig, &[option, input])
            } else {
                let given = output_of(
                    Command::new(bin())
                        .arg("profile-all")
                        .arg(&rig.bench)
                        .args(["--profilers", "perf", "--out"])
                        .arg(&out)
                        .args([option, input])
                        .env("PATH", rig.dir.path().join("tools"))
                        .current_dir(rig.dir.path()),
                );
                (
                    given.status.code().unwrap_or(255),
                    String::from_utf8_lossy(&given.stderr).into_owned(),
                    std::fs::read_to_string(&rig.log).unwrap_or_default(),
                )
            };
            let case = format!("{command} {option} '{input}'");
            if let Some(passed) = wanted {
                // The value the benchmark was started with.
                let started = log
                    .lines()
                    .find(|l| l.starts_with("bench "))
                    .and_then(|line| {
                        let words: Vec<&str> = line.split(' ').collect();
                        let at = words.iter().position(|w| *w == option)?;
                        words.get(at + 1).map(|word| word.to_string())
                    });
                assert_eq!(code, 0, "{case}: {err}");
                assert_eq!(started.as_deref(), Some(passed), "{case}: {log}");
            } else {
                let got = if input.is_empty() {
                    "an empty value".to_string()
                } else {
                    format!("'{input}'")
                };
                assert_eq!(code, 1, "{case}: {err}");
                assert!(
                    err.starts_with(&format!("Error: invalid arguments: {option}: expected "))
                        && err.ends_with(&format!(", got {got}\n"))
                        && err.lines().count() == 1,
                    "{case}: {err}"
                );
                assert!(log.is_empty(), "{case}: the benchmark was started: {log}");
                assert!(!out.exists(), "{case}: the output folder was made");
            }
        }
    }

    let rig = route_rig(&[]);
    let (code, err, log) = run_rig(&rig, &["--", "--cycles", "+5"]);
    assert_eq!(code, 0, "{err}");
    assert!(log.contains(" --cycles +5"), "{log}");
}

/// @test What config-validate only warns about does not stop a run: a key
/// the project adds, and low repeats. config-validate exits 0 on them.
#[test]
fn a_bench_yaml_with_only_warnings_is_used() {
    let rig = route_rig(&[]);
    bench_yaml(&rig, "repeats: 2\nowner: team-a\n");
    let (code, err, log) = run_rig(&rig, &[]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(log, "bench wrap= --repeats 2\n");
    let (code, out, err) = config_validate_in(rig.dir.path());
    assert_eq!(code, 0, "{out}{err}");
    assert!(out.contains("  [WARN] repeats=2 is low"), "{out}");
    assert!(
        out.contains("  [WARN] unrecognized keys preserved as extras: [\"owner\"]"),
        "{out}"
    );
    assert!(!out.contains("[FAIL]"), "{out}");
}

/// A project folder whose `.bench.yaml` names `bin_roots: ["out/*"]` and
/// `bin_subdirs: ["bin/ptests"]`, with a stand-in `out/x/bin/ptests/Short_PTEST`
/// that logs "found <args>", and a working folder `sub` below it holding a
/// decoy `out/x/bin/ptests/Short_PTEST` (logs "decoy <args>"), which a root
/// read relative to the working folder would find, and
/// `alt/y/bin/ptests/Short_PTEST` (logs "env <args>").
struct RootsRig {
    dir: tempfile::TempDir,
    log: PathBuf,
}

fn roots_rig() -> RootsRig {
    let dir = tempfile::tempdir().expect("tempdir");
    let log = dir.path().join("argv.log");
    for (place, mark) in [
        ("out/x/bin/ptests", "found"),
        ("sub/out/x/bin/ptests", "decoy"),
        ("sub/alt/y/bin/ptests", "env"),
    ] {
        let folder = dir.path().join(place);
        std::fs::create_dir_all(&folder).expect("the folder");
        write_executable(
            &folder.join("Short_PTEST"),
            &format!("#!/bin/sh\necho \"{mark} $*\" >> '{}'\n", log.display()),
        );
    }
    std::fs::write(
        dir.path().join(".bench.yaml"),
        "bin_roots: [\"out/*\"]\nbin_subdirs: [\"bin/ptests\"]\n",
    )
    .expect("write .bench.yaml");
    RootsRig { dir, log }
}

/// `bench <args>` run from the rig's `sub` folder, with the lookup's two
/// environment variables unset unless @p env sets them; returns the exit
/// status, stderr and the stand-ins' log.
fn run_in_sub(rig: &RootsRig, args: &[&str], env: &[(&str, &str)]) -> (i32, String, String) {
    let mut command = Command::new(bin());
    command
        .args(args)
        .current_dir(rig.dir.path().join("sub"))
        .env_remove("VERNIER_BENCH_BIN_ROOTS")
        .env_remove("VERNIER_BENCH_BIN_SUBDIRS");
    for (k, v) in env {
        command.env(k, v);
    }
    let out = output_of(&mut command);
    (
        out.status.code().unwrap_or(255),
        String::from_utf8_lossy(&out.stderr).into_owned(),
        std::fs::read_to_string(&rig.log).unwrap_or_default(),
    )
}

/// @test A short name is looked for under .bench.yaml's bin_roots, in its
/// bin_subdirs, a relative root being relative to the file's folder: run
/// from a folder below the file, bench run starts the binary under the
/// file's root, not the decoy under the working folder.
#[test]
fn run_finds_a_short_name_under_the_configured_roots() {
    let rig = roots_rig();
    let (code, err, log) = run_in_sub(&rig, &["run", "Short"], &[]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(log, "found \n");
}

/// @test VERNIER_BENCH_BIN_ROOTS takes precedence over the file's
/// bin_roots, read relative to the working folder, while the file's
/// bin_subdirs still apply.
#[test]
fn run_environment_roots_take_precedence_over_the_files() {
    let rig = roots_rig();
    let (code, err, log) = run_in_sub(
        &rig,
        &["run", "Short"],
        &[("VERNIER_BENCH_BIN_ROOTS", "alt/*")],
    );
    assert_eq!(code, 0, "{err}");
    assert_eq!(log, "env \n");
}

/// @test profile-all looks a short name up as bench run does.
#[test]
fn profile_all_finds_a_short_name_as_run_does() {
    let rig = roots_rig();
    let (code, err, log) = run_in_sub(
        &rig,
        &["profile-all", "Short", "--profilers", "perf", "--out", "o"],
        &[],
    );
    assert_eq!(code, 0, "{err}");
    assert_eq!(log, "found --profile perf --profile-output-dir o/perf\n");
}

/// @test A short name found nowhere is an error naming the roots and the
/// subfolders searched, and where each came from.
#[test]
fn run_names_where_it_looked_for_a_short_name() {
    let rig = roots_rig();
    let (code, err, log) = run_in_sub(&rig, &["run", "Missing"], &[]);
    assert_eq!(code, 1, "{err}");
    assert_eq!(log, "", "something was started");
    let project = std::fs::canonicalize(rig.dir.path()).expect("the project folder");
    let file = project.join(".bench.yaml");
    assert!(
        err.contains(&format!(
            "no binary matching 'Missing' under {}/out/* (bin_roots of {}), in bin/ptests \
             (bin_subdirs of {})",
            project.display(),
            file.display(),
            file.display()
        )),
        "{err}"
    );
}

/// @test bench run takes a short name from the first root bin_roots lists
/// with a match, saying nothing of the later roots; among several matches
/// under one root it takes the first in sorted order, and says so.
#[test]
fn run_takes_a_short_name_from_the_first_listed_root_with_one() {
    let dir = tempfile::tempdir().expect("tempdir");
    let log = dir.path().join("argv.log");
    for (place, name) in [
        ("rel", "Short_PTEST"),
        ("dbg", "Short_PTEST"),
        ("dbg", "Twice_PTEST"),
        ("out/a", "Twice_PTEST"),
        ("out/b", "Twice_PTEST"),
    ] {
        let folder = dir.path().join(place).join("bin/ptests");
        std::fs::create_dir_all(&folder).expect("the folder");
        write_executable(
            &folder.join(name),
            &format!("#!/bin/sh\necho \"{place} $*\" >> '{}'\n", log.display()),
        );
    }
    std::fs::write(
        dir.path().join(".bench.yaml"),
        "bin_roots: [\"rel\", \"out/*\", \"dbg\"]\nbin_subdirs: [\"bin/ptests\"]\n",
    )
    .expect("write .bench.yaml");
    let project = std::fs::canonicalize(dir.path()).expect("the project folder");
    let mut said = Vec::new();
    for name in ["Short", "Twice"] {
        let out = output_of(
            Command::new(bin())
                .args(["run", name])
                .current_dir(dir.path())
                .env_remove("VERNIER_BENCH_BIN_ROOTS")
                .env_remove("VERNIER_BENCH_BIN_SUBDIRS"),
        );
        let err = String::from_utf8_lossy(&out.stderr).into_owned();
        assert_eq!(out.status.code(), Some(0), "{name}: {err}");
        said.push(err);
    }
    assert_eq!(
        std::fs::read_to_string(&log).unwrap_or_default(),
        "rel \nout/a \n"
    );
    assert!(!said[0].contains("matched"), "{}", said[0]);
    assert!(
        said[1].contains(&format!(
            "[bench] 'Twice' matched 2 binaries under {}/out/*; picking '{}/out/a/bin/ptests/\
             Twice_PTEST'",
            project.display(),
            project.display()
        )),
        "{}",
        said[1]
    );
}

/* ----------------------------- Profile-all ----------------------------- */

/// A route rig whose stand-in benchmark logs its argv and ends with the status
/// `FAKE_EXIT_<tool>` names for the `--profile <tool>` it is given, else
/// `FAKE_EXIT`, else 0. The rig's valgrind stand-in writes callgrind's output
/// (`FAKE_WRITE=none`: nothing).
fn profile_all_rig() -> RouteRig {
    let rig = route_rig(&["valgrind"]);
    let script = format!(
        r#"#!/bin/sh
echo "bench $*" >> '{log}'
tool=""
prev=""
for a in "$@"; do
  [ "$prev" = --profile ] && tool="$a"
  prev="$a"
done
eval "code=\${{FAKE_EXIT_$tool:-\${{FAKE_EXIT:-0}}}}"
exit "$code"
"#,
        log = rig.log.display()
    );
    write_executable(&rig.bench, &script);
    rig
}

/// Run `bench profile-all` on the rig's benchmark with its stand-ins on PATH,
/// into `<rig>/out` (or `out`, when given); returns the exit status, stderr
/// and the stand-ins' log.
fn run_profile_all(
    rig: &RouteRig,
    profilers: &str,
    out: Option<&Path>,
    env: &[(&str, &str)],
) -> (i32, String, String) {
    let default_out = rig.dir.path().join("out");
    let out = out.unwrap_or(&default_out);
    let mut command = Command::new(bin());
    command
        .args(["profile-all"])
        .arg(&rig.bench)
        .args(["--profilers", profilers, "--out"])
        .arg(out)
        .env("PATH", rig.dir.path().join("tools"))
        .current_dir(rig.dir.path());
    for (k, v) in env {
        command.env(k, v);
    }
    let output = output_of(&mut command);
    (
        output.status.code().unwrap_or(255),
        String::from_utf8_lossy(&output.stderr).into_owned(),
        std::fs::read_to_string(&rig.log).unwrap_or_default(),
    )
}

/// @test profile-all gives each run the file's cycles and repeats. A --quick
/// takes precedence over them, as for bench run; a --cycles given beside it
/// reaches each run too.
#[test]
fn profile_all_quick_takes_precedence_over_the_files_sizes() {
    let rig = profile_all_rig();
    bench_yaml(&rig, "cycles: 10000\nrepeats: 10\n");
    let out = rig.dir.path().join("out");
    for extra in [&[][..], &["--quick"], &["--quick", "--cycles", "7"]] {
        let given = output_of(
            Command::new(bin())
                .arg("profile-all")
                .arg(&rig.bench)
                .args(["--profilers", "perf", "--out"])
                .arg(&out)
                .args(extra)
                .env("PATH", rig.dir.path().join("tools"))
                .current_dir(rig.dir.path()),
        );
        assert!(
            given.status.success(),
            "{extra:?}: {}",
            String::from_utf8_lossy(&given.stderr)
        );
    }
    let perf = out.join("perf").display().to_string();
    assert_eq!(
        std::fs::read_to_string(&rig.log).unwrap_or_default(),
        format!(
            "bench --cycles 10000 --repeats 10 --profile perf --profile-output-dir {perf}\n\
             bench --quick --profile perf --profile-output-dir {perf}\n\
             bench --quick --cycles 7 --profile perf --profile-output-dir {perf}\n"
        )
    );
}

/// @test With a stderr no one reads, profile-all's progress, failure and
/// summary lines are lost and nothing else changes: every profiler runs in
/// turn, and profile-all exits 0 when each completes and 1 when one fails.
#[test]
fn profile_all_keeps_its_status_with_a_stderr_no_one_reads() {
    let rig = profile_all_rig();
    for (fail, expected) in [("0", 0), ("4", 1)] {
        let out = output_with_stderr_no_one_reads(
            Command::new(bin())
                .arg("profile-all")
                .arg(&rig.bench)
                .args(["--profilers", "gperf,perf", "--out", "out"])
                .env("PATH", rig.dir.path().join("tools"))
                .env("FAKE_EXIT_perf", fail)
                .current_dir(rig.dir.path()),
        );
        assert_eq!(
            out.status.code(),
            Some(expected),
            "perf exiting {fail}: {:?}",
            out.status
        );
    }
    let log = std::fs::read_to_string(&rig.log).unwrap_or_default();
    let runs: Vec<&str> = log
        .lines()
        .map(|line| {
            line.split_once(" --profile-output-dir")
                .map_or(line, |(run, _)| run)
        })
        .collect();
    assert_eq!(
        runs,
        [
            "bench --profile gperf",
            "bench --profile perf",
            "bench --profile gperf",
            "bench --profile perf"
        ],
        "{log}"
    );
}

/// The lines of profile-all's summary, one per run, as printed.
fn profile_all_summary(stderr: &str) -> Vec<String> {
    stderr
        .lines()
        .skip_while(|l| *l != "=== bench profile-all: summary ===")
        .skip(1)
        .take_while(|l| l.starts_with("  "))
        .map(str::to_string)
        .collect()
}

/// @test profile-all runs every profiler and, when each completes, exits 0
/// after one summary line per run naming its folder.
#[test]
fn profile_all_all_succeed() {
    let rig = profile_all_rig();
    let (code, err, log) = run_profile_all(&rig, "gperf,perf,callgrind", None, &[]);
    assert_eq!(code, 0, "{err}");
    let out = rig.dir.path().join("out");
    assert_eq!(
        profile_all_summary(&err),
        [
            format!("  gperf      completed  {}", out.join("gperf").display()),
            format!("  perf       completed  {}", out.join("perf").display()),
            format!(
                "  callgrind  completed  {}",
                out.join("callgrind").display()
            ),
        ],
        "{err}"
    );
    assert!(!err.contains("Error:"), "{err}");
    assert!(
        log.contains("--profile gperf") && log.contains("--profile perf"),
        "{log}"
    );
    assert!(
        log.contains("valgrind wrap=callgrind --tool=callgrind"),
        "{log}"
    );
}

/// @test profile-all gives each run the filter as bench run gives it: the
/// file's `gtest_filter` without `--filter`, and `--filter` over the file's.
#[test]
fn profile_all_takes_the_filter_as_run_does() {
    let rig = profile_all_rig();
    bench_yaml(&rig, "gtest_filter: \"Join.*\"\n");
    let out = rig.dir.path().join("out");
    let (code, err, log) = run_profile_all(&rig, "gperf,perf", None, &[]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(
        log,
        format!(
            "bench --profile gperf --profile-output-dir {} --gtest_filter=Join.*\n\
             bench --profile perf --profile-output-dir {} --gtest_filter=Join.*\n",
            out.join("gperf").display(),
            out.join("perf").display()
        )
    );
    let given = output_of(
        Command::new(bin())
            .arg("profile-all")
            .arg(&rig.bench)
            .args(["--profilers", "perf", "--filter", "Cli.*", "--out"])
            .arg(&out)
            .env("PATH", rig.dir.path().join("tools"))
            .current_dir(rig.dir.path()),
    );
    assert!(
        given.status.success(),
        "{}",
        String::from_utf8_lossy(&given.stderr)
    );
    let log = std::fs::read_to_string(&rig.log).unwrap_or_default();
    assert_eq!(
        log.lines().last(),
        Some(
            format!(
                "bench --profile perf --profile-output-dir {} --gtest_filter=Cli.*",
                out.join("perf").display()
            )
            .as_str()
        )
    );
}

/// @test A profiler that fails does not stop the others; the summary names it
/// with its reason, and profile-all exits 1 naming how many of how many failed.
#[test]
fn profile_all_mixed() {
    let rig = profile_all_rig();
    let (code, err, log) = run_profile_all(
        &rig,
        "gperf,perf,callgrind",
        None,
        &[("FAKE_EXIT_perf", "4")],
    );
    assert_eq!(code, 1, "{err}");
    let out = rig.dir.path().join("out");
    assert_eq!(
        profile_all_summary(&err),
        [
            format!("  gperf      completed  {}", out.join("gperf").display()),
            format!(
                "  perf       failed     {} -- the requested profile failed (the benchmark's \
                 report above says why); the benchmark exited with status 4",
                out.join("perf").display()
            ),
            format!(
                "  callgrind  completed  {}",
                out.join("callgrind").display()
            ),
        ],
        "{err}"
    );
    assert!(
        err.ends_with("Error: 1 of 3 profile runs failed: perf\n"),
        "{err}"
    );
    assert!(
        log.contains("valgrind wrap=callgrind"),
        "callgrind ran after perf failed: {log}"
    );
}

/// @test When every profiler fails, each is still run and reported, and
/// profile-all exits 1.
#[test]
fn profile_all_all_fail() {
    let rig = profile_all_rig();
    let (code, err, log) = run_profile_all(
        &rig,
        "gperf,perf,callgrind",
        None,
        &[("FAKE_EXIT", "1"), ("FAKE_WRITE", "none")],
    );
    assert_eq!(code, 1, "{err}");
    let out = rig.dir.path().join("out");
    let callgrind = out.join("callgrind");
    let profile = callgrind.join("fake_bench.callgrind").join("callgrind.out");
    assert_eq!(
        profile_all_summary(&err),
        [
            format!(
                "  gperf      failed     {} -- the benchmark exited with status 1",
                out.join("gperf").display()
            ),
            format!(
                "  perf       failed     {} -- the benchmark exited with status 1",
                out.join("perf").display()
            ),
            format!(
                "  callgrind  failed     {} -- --profile callgrind failed: completion: {} was \
                 not written",
                callgrind.display(),
                profile.display()
            ),
        ],
        "{err}"
    );
    assert!(
        err.ends_with("Error: 3 of 3 profile runs failed: gperf, perf, callgrind\n"),
        "{err}"
    );
    assert_eq!(log.matches("--profile gperf").count(), 1, "{log}");
    assert_eq!(log.matches("--profile perf").count(), 1, "{log}");
}

/// @test A folder profile-all cannot create fails that run, not the others'
/// turn: every profiler is reported.
#[test]
fn profile_all_reports_a_folder_it_cannot_create() {
    let rig = profile_all_rig();
    let blocker = rig.dir.path().join("not-a-folder");
    std::fs::write(&blocker, "a regular file").expect("write the blocker");
    let root = blocker.join("out");
    let (code, err, log) = run_profile_all(&rig, "gperf,perf", Some(&root), &[]);
    assert_eq!(code, 1, "{err}");
    let summary = profile_all_summary(&err);
    assert_eq!(summary.len(), 2, "{err}");
    for (line, tool) in summary.iter().zip(["gperf", "perf"]) {
        assert!(
            line.contains(&format!(
                "failed     {} -- I/O error: cannot create the output folder {}",
                root.join(tool).display(),
                root.join(tool).display()
            )),
            "{line}"
        );
    }
    assert!(
        log.is_empty(),
        "nothing may start without its folder: {log}"
    );
    assert!(
        err.ends_with("Error: 2 of 2 profile runs failed: gperf, perf\n"),
        "{err}"
    );
}

/* ----------------------------- Run: Compute Sanitizer ----------------------------- */

/// The report path of a compute-sanitizer run of the rig's benchmark.
const SANITIZER_REPORT: &str = "bench-out/fake_bench.compute-sanitizer/sanitizer.log";

/// Run `bench run --profile compute-sanitizer` on a rig whose stand-in writes
/// the report `scenario` names; returns the exit status, stdout, stderr and
/// the stand-ins' log.
fn run_sanitizer(scenario: &str, extra: &[(&str, &str)]) -> (i32, String, String, String) {
    let rig = route_rig(&["compute-sanitizer"]);
    let mut env = vec![("FAKE_SANITIZER", scenario)];
    env.extend_from_slice(extra);
    run_rig_env(&rig, &["--profile", "compute-sanitizer"], &env)
}

/// @test A clean application with no findings passes: the tool's report counts
/// no errors and the run prints where it is.
#[test]
fn run_compute_sanitizer_clean() {
    let (code, stdout, err, log) = run_sanitizer("clean", &[]);
    assert_eq!(code, 0, "{err}");
    assert!(
        stdout.contains(&format!(
            "[bench] compute-sanitizer wrote {SANITIZER_REPORT} ("
        )),
        "{stdout}"
    );
    assert!(log.contains("--error-exitcode 5"), "{log}");
}

/// @test A successful application with a reported invalid access fails the
/// run, the count taken from the report's summary, and names the report.
#[test]
fn run_compute_sanitizer_findings() {
    let (code, _, err, _) = run_sanitizer("findings", &[]);
    assert_eq!(code, 1, "{err}");
    assert!(
        err.ends_with(&format!(
            "Error: compute-sanitizer reported 1 error in the benchmark; the report is \
             {SANITIZER_REPORT} (the tool exited with status 5)\n"
        )),
        "{err}"
    );
}

/// @test The line the print limit adds after the total does not stand for
/// it: a report of 259 errors, 159 of them not printed, fails the run with
/// 259 (the Compute Sanitizer walkthrough's report case).
#[test]
fn run_compute_sanitizer_print_limit() {
    let (code, _, err, _) = run_sanitizer("print-limit", &[]);
    assert_eq!(code, 1, "{err}");
    assert!(
        err.ends_with(&format!(
            "Error: compute-sanitizer reported 259 errors in the benchmark; the report is \
             {SANITIZER_REPORT} (the tool exited with status 5)\n"
        )),
        "{err}"
    );
}

/// @test racecheck summarizes in words of its own: a clean racecheck run
/// passes, and one with a reported hazard fails with the summary's error
/// count, as the other tools' runs do.
#[test]
fn run_compute_sanitizer_racecheck() {
    let run = |scenario: &str| {
        let rig = route_rig(&["compute-sanitizer"]);
        run_rig_env(
            &rig,
            &[
                "--profile",
                "compute-sanitizer",
                "--profile-args",
                "racecheck",
            ],
            &[("FAKE_SANITIZER", scenario)],
        )
    };
    let (code, stdout, err, log) = run("race-clean");
    assert_eq!(code, 0, "{err}");
    assert!(
        stdout.contains(&format!(
            "[bench] compute-sanitizer wrote {SANITIZER_REPORT} ("
        )),
        "{stdout}"
    );
    assert!(log.contains("--tool=racecheck --error-exitcode 5"), "{log}");
    let (code, _, err, _) = run("race-findings");
    assert_eq!(code, 1, "{err}");
    assert!(
        err.ends_with(&format!(
            "Error: compute-sanitizer reported 1 error in the benchmark; the report is \
             {SANITIZER_REPORT} (the tool exited with status 5)\n"
        )),
        "{err}"
    );
}

/// @test racecheck's warnings are not errors: a run whose summary counts
/// warnings and no errors (the tool ending with the benchmark's status) passes;
/// with one error beside them, the tool ends with the reserved status and the
/// run fails with the summary's error count alone.
#[test]
fn run_compute_sanitizer_racecheck_warnings() {
    let run = |scenario: &str| {
        let rig = route_rig(&["compute-sanitizer"]);
        run_rig_env(
            &rig,
            &[
                "--profile",
                "compute-sanitizer",
                "--profile-args",
                "racecheck",
            ],
            &[("FAKE_SANITIZER", scenario)],
        )
    };
    let (code, stdout, err, _) = run("race-warnings");
    assert_eq!(code, 0, "{err}");
    assert!(
        stdout.contains(&format!(
            "[bench] compute-sanitizer wrote {SANITIZER_REPORT} ("
        )),
        "{stdout}"
    );
    let (code, _, err, _) = run("race-warnings-findings");
    assert_eq!(code, 1, "{err}");
    assert!(
        err.ends_with(&format!(
            "Error: compute-sanitizer reported 1 error in the benchmark; the report is \
             {SANITIZER_REPORT} (the tool exited with status 5)\n"
        )),
        "{err}"
    );
}

/// @test A failing application keeps its own status when the tool finds
/// nothing; when the tool also finds errors, it returns its own status in
/// place of the application's, and the run says both.
#[test]
fn run_compute_sanitizer_application_failure() {
    let (code, _, err, _) = run_sanitizer("app-fail", &[]);
    assert_eq!(code, 1, "{err}");
    assert!(
        err.ends_with("Error: the benchmark exited with status 1\n"),
        "{err}"
    );
    let (code, _, err, _) = run_sanitizer("app-fail-findings", &[]);
    assert_eq!(code, 1, "{err}");
    assert!(
        err.ends_with(&format!(
            "Error: compute-sanitizer reported 3 errors in the benchmark; the report is \
             {SANITIZER_REPORT} (the tool exited with status 5); the report also says the \
             benchmark returned an error, whose status the tool does not pass on\n"
        )),
        "{err}"
    );
}

/// @test A tool that fails before the benchmark ran to its end is a
/// collection failure in the tool's own words, not the benchmark's status.
#[test]
fn run_compute_sanitizer_startup_failure() {
    let (code, _, err, _) = run_sanitizer("startup", &[]);
    assert_eq!(code, 1, "{err}");
    assert!(
        err.ends_with(&format!(
            "Error: --profile compute-sanitizer failed: collection: compute-sanitizer \
             reported its own error, \"Error: Target application terminated before first \
             instrumented API call\" (the tool exited with status 255); the report is \
             {SANITIZER_REPORT}\n"
        )),
        "{err}"
    );
}

/// @test An absent or truncated report is named by its path and nothing is
/// counted, whatever the tool's status.
#[test]
fn run_compute_sanitizer_report_missing() {
    let (code, _, err, _) = run_sanitizer("no-report", &[]);
    assert_eq!(code, 1, "{err}");
    assert!(
        err.ends_with(&format!(
            "Error: --profile compute-sanitizer failed: completion: compute-sanitizer exited \
             with status 5 and wrote no report at {SANITIZER_REPORT}: nothing can be counted\n"
        )),
        "{err}"
    );
    for status in ["5", "0"] {
        let (code, _, err, _) = run_sanitizer("truncated", &[("FAKE_SANITIZER_EXIT", status)]);
        assert_eq!(code, 1, "exit {status}: {err}");
        assert!(
            err.ends_with(&format!(
                "Error: --profile compute-sanitizer failed: completion: compute-sanitizer \
                 exited with status {status}, and its report {SANITIZER_REPORT} holds no \
                 error summary: it is incomplete, and nothing in it is counted\n"
            )),
            "exit {status}: {err}"
        );
        assert!(!err.contains("reported"), "exit {status}: {err}");
    }
}

/// @test An application that returns the reserved status itself is reported
/// by its own status, never as a finding.
#[test]
fn run_compute_sanitizer_status_collision() {
    let (code, stdout, err, _) = run_sanitizer("collision", &[]);
    assert_eq!(code, 1, "{err}");
    assert!(
        err.ends_with("Error: the benchmark exited with status 5\n"),
        "{err}"
    );
    assert!(
        stdout.contains(&format!(
            "[bench] compute-sanitizer's report {SANITIZER_REPORT} counts no errors: status 5 \
             is the benchmark's own"
        )),
        "{stdout}"
    );
    assert!(!err.contains("reported"), "{err}");
}

/// @test A benchmark that did not end normally under the tool is reported in
/// the report's words, not as a plain status.
#[test]
fn run_compute_sanitizer_abnormal_end() {
    let (code, _, err, _) = run_sanitizer("abnormal", &[]);
    assert_eq!(code, 1, "{err}");
    assert!(
        err.ends_with(&format!(
            "Error: the benchmark did not end normally under compute-sanitizer, whose report \
             says \"Error: process didn't terminate successfully\" (the tool exited with status \
             9); the report is {SANITIZER_REPORT}\n"
        )),
        "{err}"
    );
}

/// @test An output folder holding '%' reaches the tool with each '%' doubled,
/// and the report lands in the folder as named.
#[test]
fn run_compute_sanitizer_log_path_with_percent() {
    let rig = route_rig(&["compute-sanitizer"]);
    let (code, stdout, err, log) = run_rig_env(
        &rig,
        &[
            "--profile",
            "compute-sanitizer",
            "--profile-output-dir",
            "out%p",
        ],
        &[],
    );
    assert_eq!(code, 0, "{err}");
    assert!(
        log.contains(&format!(
            "--log-file {}/out%%p/fake_bench.compute-sanitizer/sanitizer.log",
            whole_dir(&rig)
        )),
        "{log}"
    );
    let report = rig
        .dir
        .path()
        .join("out%p/fake_bench.compute-sanitizer/sanitizer.log");
    assert!(report.is_file(), "{stdout}{err}");
    assert!(
        stdout.contains(
            "[bench] compute-sanitizer wrote out%p/fake_bench.compute-sanitizer/sanitizer.log ("
        ),
        "{stdout}"
    );
}

/// The rig's directory as the runner names it whole, from its working
/// directory: the physical path, each '%' doubled.
fn whole_dir(rig: &RouteRig) -> String {
    std::fs::canonicalize(rig.dir.path())
        .expect("the rig's directory")
        .display()
        .to_string()
        .replace('%', "%%")
}

/// @test Run from a working directory whose path holds a '%', the report
/// lands where it should: the tool joins a relative log name to that
/// directory before it reads '%' macros, so `bench run` names the log whole,
/// each '%' doubled.
#[test]
fn run_compute_sanitizer_from_a_percent_directory() {
    let rig = route_rig(&["compute-sanitizer"]);
    let work = rig.dir.path().join("run-%p-dir");
    std::fs::create_dir(&work).expect("the working directory");
    let out = output_of(
        Command::new(bin())
            .args(["run", &rig.bench.to_string_lossy()])
            .args(["--profile", "compute-sanitizer"])
            .env("PATH", rig.dir.path().join("tools"))
            .current_dir(&work),
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let log = std::fs::read_to_string(&rig.log).unwrap_or_default();
    assert_eq!(out.status.code(), Some(0), "{stdout}{stderr}{log}");
    assert!(
        log.contains(&format!(
            "--log-file {}/run-%%p-dir/bench-out/fake_bench.compute-sanitizer/sanitizer.log ",
            whole_dir(&rig)
        )),
        "{log}"
    );
    assert!(
        work.join("bench-out/fake_bench.compute-sanitizer/sanitizer.log")
            .is_file(),
        "{stdout}{stderr}"
    );
}

/// @test An output folder holding '%' reaches valgrind with each '%' doubled
/// in its output option, for each valgrind route, and the output lands in
/// the folder as named.
#[test]
fn run_valgrind_output_folder_with_percent() {
    for (tool, option, file) in [
        ("callgrind", "--callgrind-out-file=", "callgrind.out"),
        ("massif", "--massif-out-file=", "massif.out"),
        ("memcheck", "--log-file=", "memcheck.log"),
        ("helgrind", "--log-file=", "helgrind.log"),
    ] {
        for (folder, spelled) in [("out%p", "out%%p"), ("a%x", "a%%x")] {
            let rig = route_rig(&["valgrind"]);
            let (code, stdout, err, log) = run_rig_env(
                &rig,
                &["--profile", tool, "--profile-output-dir", folder],
                &[],
            );
            assert_eq!(code, 0, "{tool} {folder}: {err}");
            assert!(
                log.contains(&format!("{option}{spelled}/fake_bench.{tool}/{file} ")),
                "{tool} {folder}: {log}"
            );
            let output = format!("{folder}/fake_bench.{tool}/{file}");
            assert!(
                rig.dir.path().join(&output).is_file(),
                "{tool} {folder}: {stdout}{err}"
            );
            assert!(
                stdout.contains(&format!("[bench] {tool} wrote {output} (")),
                "{tool} {folder}: {stdout}"
            );
        }
    }
}

/// @test An output folder holding '%' reaches nsys and ncu with each '%'
/// doubled in -o, for nsight's nsys route (also spelled nsys), its compute
/// mode and the ncu route, and the report lands in the folder as named.
#[test]
fn run_nsight_output_folder_with_percent() {
    for (profile, mode, tool, file) in [
        ("nsight", None, "nsight", "profile.nsys-rep"),
        ("nsys", None, "nsight", "profile.nsys-rep"),
        (
            "nsight",
            Some("compute"),
            "nsight",
            "kernel_profile.ncu-rep",
        ),
        ("ncu", None, "ncu", "kernel_profile.ncu-rep"),
    ] {
        for (folder, spelled) in [("out%p", "out%%p"), ("a%%b", "a%%%%b")] {
            let rig = route_rig(&["nsys", "ncu"]);
            let mut args = vec!["--profile", profile, "--profile-output-dir", folder];
            if let Some(mode) = mode {
                args.extend(["--profile-args", mode]);
            }
            let what = format!("{profile} {mode:?} {folder}");
            let (code, stdout, err, log) = run_rig_env(&rig, &args, &[]);
            assert_eq!(code, 0, "{what}: {err}");
            let stem = file.split('.').next().unwrap_or_default();
            assert!(
                log.contains(&format!(" -o {spelled}/fake_bench.{tool}/{stem} ")),
                "{what}: {log}"
            );
            let output = format!("{folder}/fake_bench.{tool}/{file}");
            assert!(
                rig.dir.path().join(&output).is_file(),
                "{what}: {stdout}{err}"
            );
            assert!(
                stdout.contains(&format!("[bench] {tool} wrote {output} (")),
                "{what}: {stdout}"
            );
        }
    }
}

/// @test heaptrack replaces %h and %p in -o and has no escape for them: an
/// output folder holding either is refused before anything starts or is
/// created, naming the folder, and one holding any other '%' reaches
/// heaptrack as it is and gets the trace.
#[test]
fn run_heaptrack_output_folder_with_percent() {
    for (folder, held) in [("out%h", "%h"), ("out%p", "%p")] {
        let rig = route_rig(&["heaptrack"]);
        let (code, err, log) = run_rig(
            &rig,
            &["--profile", "heaptrack", "--profile-output-dir", folder],
        );
        assert_eq!(code, 1, "{folder}: {err}");
        assert!(
            err.contains(&format!(
                "Error: invalid arguments: --profile heaptrack: heaptrack replaces %h (the host \
                 name) and %p (its process id) in its -o value and has no escape for them, so \
                 it cannot write into {folder}/fake_bench.heaptrack, which holds {held}; choose \
                 a --profile-output-dir without %h or %p"
            )),
            "{folder}: {err}"
        );
        assert_eq!(log, "", "{folder}: nothing may start");
        let created: Vec<_> = std::fs::read_dir(rig.dir.path())
            .expect("the rig's folder")
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n != "tools" && n != "fake_bench")
            .collect();
        assert!(
            created.is_empty(),
            "{folder}: nothing may be created: {created:?}"
        );
    }
    let rig = route_rig(&["heaptrack"]);
    let folder = "a%%b%x";
    let (code, stdout, err, log) = run_rig_env(
        &rig,
        &["--profile", "heaptrack", "--profile-output-dir", folder],
        &[],
    );
    assert_eq!(code, 0, "{err}");
    assert!(
        log.contains(&format!(" -o {folder}/fake_bench.heaptrack/run ")),
        "{log}"
    );
    let output = format!("{folder}/fake_bench.heaptrack/run.gz");
    assert!(rig.dir.path().join(&output).is_file(), "{stdout}{err}");
    assert!(
        stdout.contains(&format!("[bench] heaptrack wrote {output} (")),
        "{stdout}"
    );
}

/* ----------------------------- Doctor ----------------------------- */

/// A doctor document with one backend that is ready and one that is not.
const DOCTOR_DOC: &str = r#"{"binary": {"frameInfo": "ok"}, "backendScope": "default-mode", "backends": [{"name": "perf", "status": "ok", "message": "perf stat counted", "hint": ""}, {"name": "offcpu", "status": "fail", "message": "missing: bpftrace not found on PATH", "hint": "apt install bpftrace"}]}
"#;

/// A stand-in benchmark whose doctor prints @p doc, kept in `doc.json` beside
/// it, for --profile-check-json and `text.txt`, a line of text, for
/// --profile-check, and appends its arguments to `argv.log`; returns its path.
fn doctor_stand_in(dir: &Path, doc: &str) -> PathBuf {
    let doc_file = dir.join("doc.json");
    let text_file = dir.join("text.txt");
    std::fs::write(&doc_file, doc).expect("write the document");
    std::fs::write(&text_file, "text doctor\n").expect("write the text");
    let bench = dir.join("doctor_bench");
    write_executable(
        &bench,
        &format!(
            "#!/bin/sh\necho \"$*\" >> '{}'\ncase \"$*\" in\n  *--profile-check-json*) cat '{}' ;;\n  *--profile-check*) cat '{}' ;;\nesac\n",
            dir.join("argv.log").display(),
            doc_file.display(),
            text_file.display()
        ),
    );
    bench
}

/// Run `bench doctor <args>`; returns the exit status, stdout and stderr.
fn run_doctor(args: &[&str]) -> (i32, String, String) {
    let mut all = vec!["doctor"];
    all.extend_from_slice(args);
    run(&all)
}

/// @test With --json and --require, stdout is the binary's document and
/// nothing else, whether the requirements are met (exit 0) or not (exit 1);
/// the verdict goes to stderr.
#[test]
fn doctor_json_require_is_one_document() {
    let dir = tempfile::tempdir().expect("tempdir");
    let bench = doctor_stand_in(dir.path(), DOCTOR_DOC);
    let b = bench.to_string_lossy().into_owned();
    for (require, code, verdict) in [
        ("perf", 0, "[require] perf: OK\n"),
        (
            "perf,offcpu",
            1,
            "[require] offcpu: NOT READY (missing: bpftrace not found on PATH)\n",
        ),
    ] {
        let (rc, out, err) = run_doctor(&[&b, "--json", "--require", require]);
        assert_eq!(rc, code, "--require {require}: {err}");
        assert_eq!(
            out, DOCTOR_DOC,
            "--require {require}: stdout is the document"
        );
        let parsed: serde_json::Value =
            serde_json::from_str(&out).expect("stdout parses as one JSON document");
        assert_eq!(parsed["backends"][0]["name"], "perf");
        assert!(err.contains(verdict), "--require {require}: {err}");
    }
}

/// @test With a stderr no one reads, doctor --json --require loses its
/// verdict lines and nothing else: stdout is the binary's document, and the
/// status is 0 when the requirements are met and 1 when they are not.
#[test]
fn doctor_json_require_keeps_its_status_with_a_stderr_no_one_reads() {
    let dir = tempfile::tempdir().expect("tempdir");
    let bench = doctor_stand_in(dir.path(), DOCTOR_DOC);
    for (require, code) in [("perf", 0), ("perf,offcpu", 1)] {
        let mut command = Command::new(bin());
        command
            .arg("doctor")
            .arg(&bench)
            .args(["--json", "--require", require]);
        let out = output_with_stderr_no_one_reads(&mut command);
        assert_eq!(
            out.status.code(),
            Some(code),
            "--require {require}: {:?}",
            out.status
        );
        assert_eq!(
            String::from_utf8_lossy(&out.stdout),
            DOCTOR_DOC,
            "--require {require}"
        );
    }
}

/// @test --json alone prints the document and exits with the binary's status;
/// a binary that a signal ends gives 1.
#[test]
fn doctor_json_prints_the_document() {
    let dir = tempfile::tempdir().expect("tempdir");
    let bench = dir.path().join("doctor_bench");
    let script = "#!/bin/sh\n[ $1 = --profile-check ] && kill -9 $$\ncat <<E\n";
    write_executable(&bench, &format!("{script}{DOCTOR_DOC}E\nexit 3\n"));
    let (rc, out, err) = run_doctor(&[&bench.to_string_lossy(), "--json"]);
    assert_eq!(rc, 3, "{err}");
    assert_eq!(out, DOCTOR_DOC);
    assert_eq!(run_doctor(&[&bench.to_string_lossy()]).0, 1);
}

/// @test A binary whose doctor prints no valid document is an error on
/// stderr, and nothing reaches stdout.
#[test]
fn doctor_unparseable_document_is_an_error() {
    let dir = tempfile::tempdir().expect("tempdir");
    let bench = doctor_stand_in(dir.path(), "[doctor] not a document\n");
    let b = bench.to_string_lossy().into_owned();
    for args in [
        vec![b.as_str(), "--json"],
        vec![b.as_str(), "--require", "perf"],
    ] {
        let (rc, out, err) = run_doctor(&args);
        assert_eq!(rc, 1, "{args:?}: {err}");
        assert_eq!(out, "", "{args:?}: stdout");
        assert!(
            err.contains("--profile-check-json printed no valid doctor document"),
            "{args:?}: {err}"
        );
    }
}

/// @test Without --json, the --require verdict is the output, on stdout.
#[test]
fn doctor_require_without_json_prints_the_verdict() {
    let dir = tempfile::tempdir().expect("tempdir");
    let bench = doctor_stand_in(dir.path(), DOCTOR_DOC);
    let (rc, out, _) = run_doctor(&[&bench.to_string_lossy(), "--require", "offcpu"]);
    assert_eq!(rc, 1);
    assert!(
        out.starts_with("[require] offcpu: NOT READY"),
        "the verdict on stdout: {out}"
    );
    assert!(!out.contains("\"backends\""), "{out}");
}

/// @test bench doctor passes a profile request to the binary as bench run
/// does: the canonical --profile, its mode (which may start with '-'), the
/// analysis, and the arguments after --.
#[test]
fn doctor_forwards_the_request() {
    let dir = tempfile::tempdir().expect("tempdir");
    let bench = doctor_stand_in(dir.path(), DOCTOR_DOC);
    let b = bench.to_string_lossy().into_owned();
    let (rc, _, err) = run_doctor(&[
        &b,
        "--profile",
        "nsys",
        "--profile-args",
        "-e cycles",
        "--profile-analyze",
        "--",
        "--gtest_filter=A.B",
    ]);
    assert_eq!(rc, 0, "{err}");
    let (rc, out, err) = run_doctor(&[&b, "--json", "--profile", "massif", "--", "--x"]);
    assert_eq!(rc, 0, "{err}");
    assert_eq!(out, DOCTOR_DOC);
    let argv = std::fs::read_to_string(dir.path().join("argv.log")).unwrap_or_default();
    assert_eq!(
        argv,
        "--profile-check --profile nsight --profile-args -e cycles --profile-analyze \
         --gtest_filter=A.B\n--profile-check-json --profile massif --x\n"
    );
}

/// @test --require judges the requested backend by the request's own row:
/// a default mode that is ready does not meet a requested mode that is not.
/// Other backends keep their default-mode rows.
#[test]
fn doctor_require_uses_the_selected_row() {
    let dir = tempfile::tempdir().expect("tempdir");
    let doc = DOCTOR_DOC.trim_end().trim_end_matches('}').to_string()
        + r#", "selected": {"name": "perf", "profileArgs": "record", "status": "fail", "message": "denied: perf record", "hint": "lower paranoid"}}"#
        + "\n";
    let bench = doctor_stand_in(dir.path(), &doc);
    let b = bench.to_string_lossy().into_owned();
    let (rc, out, _) = run_doctor(&[&b, "--require", "perf"]);
    assert_eq!(rc, 0, "without --profile, perf's default-mode row: {out}");
    let (rc, out, _) = run_doctor(&[
        &b,
        "--profile",
        "perf",
        "--profile-args",
        "record",
        "--require",
        "perf",
    ]);
    assert_eq!(rc, 1, "{out}");
    assert!(
        out.contains(
            "[require] perf (--profile perf --profile-args 'record'): NOT READY (denied: perf record)"
        ),
        "{out}"
    );
    let (rc, out, _) = run_doctor(&[&b, "--profile", "perf", "--require", "offcpu"]);
    assert_eq!(rc, 1, "{out}");
    assert!(out.contains("[require] offcpu: NOT READY"), "{out}");
}

/// @test A binary that reports no selected row cannot meet a requirement on
/// the requested backend, and says why.
#[test]
fn doctor_require_old_binary_is_unmet() {
    let dir = tempfile::tempdir().expect("tempdir");
    let bench = doctor_stand_in(dir.path(), DOCTOR_DOC);
    let (rc, out, _) = run_doctor(&[
        &bench.to_string_lossy(),
        "--profile",
        "perf",
        "--require",
        "perf",
    ]);
    assert_eq!(rc, 1, "{out}");
    assert!(
        out.contains(
            "[require] perf: this binary does not report selected requests; rebuild it \
             against this vernier, or drop --profile"
        ),
        "{out}"
    );
}

/// @test The doctor checks the request bench run would make of the same
/// arguments: a profile given after `--` selects the row it judges, and one
/// that conflicts with --profile is refused before the binary runs, with
/// nothing on stdout.
#[test]
fn doctor_checks_the_request_bench_run_makes() {
    let dir = tempfile::tempdir().expect("tempdir");
    let doc = DOCTOR_DOC.trim_end().trim_end_matches('}').to_string()
        + r#", "selected": {"name": "gperf", "profileArgs": "", "status": "ok", "message": "gperftools profiles cpu", "hint": ""}}"#
        + "\n";
    let bench = doctor_stand_in(dir.path(), &doc);
    let b = bench.to_string_lossy().into_owned();
    let (rc, out, err) = run_doctor(&[&b, "--require", "gperf", "--", "--profile", "gperf"]);
    assert_eq!(rc, 0, "{out}{err}");
    assert_eq!(out, "[require] gperf (--profile gperf): OK\n");
    let (rc, out, err) = run_doctor(&[
        &b,
        "--profile",
        "perf",
        "--require",
        "perf",
        "--json",
        "--",
        "--profile",
        "gperf",
    ]);
    assert_eq!(rc, 1, "{err}");
    assert_eq!(out, "", "nothing on stdout");
    assert!(
        err.contains(
            "Error: invalid arguments: --profile is given more than once with different values \
             ('perf' to bench doctor, 'gperf' after --); give it once"
        ),
        "{err}"
    );
    let argv = std::fs::read_to_string(dir.path().join("argv.log")).unwrap_or_default();
    assert_eq!(
        argv, "--profile-check-json --profile gperf\n",
        "the refused request reached the binary"
    );
}

/// @test A binary whose selected row answers another request (here gperf's
/// for --profile perf) does not meet the requirement on the requested
/// backend, whatever that row's status; stdout stays the binary's one
/// document. The control: a row that answers the request meets it.
#[test]
fn doctor_require_needs_the_requests_own_row() {
    for (name, code, verdict) in [
        (
            "gperf",
            1,
            "[require] perf (--profile perf): NOT READY (the binary's selected row answers \
             --profile gperf, not this request)\n",
        ),
        ("perf", 0, "[require] perf (--profile perf): OK\n"),
    ] {
        let dir = tempfile::tempdir().expect("tempdir");
        let doc = DOCTOR_DOC.trim_end().trim_end_matches('}').to_string()
            + &format!(
                r#", "selected": {{"name": "{name}", "profileArgs": "", "status": "ok", "message": "{name} selected", "hint": ""}}}}"#
            )
            + "\n";
        let bench = doctor_stand_in(dir.path(), &doc);
        let (rc, out, err) = run_doctor(&[
            &bench.to_string_lossy(),
            "--profile",
            "perf",
            "--require",
            "perf",
            "--json",
        ]);
        assert_eq!(rc, code, "selected {name}: {err}");
        assert_eq!(out, doc, "selected {name}: stdout is the document");
        assert!(err.contains(verdict), "selected {name}: {err}");
    }
}

/// A doctor document whose heaptrack rows, the default mode's and the
/// request's, are ready, and whose other row is not.
const HEAPTRACK_DOC: &str = r#"{"backends": [{"name": "heaptrack", "status": "ok", "message": "heaptrack records", "hint": ""}, {"name": "offcpu", "status": "fail", "message": "missing", "hint": ""}], "backendFailures": 1, "selected": {"name": "heaptrack", "profileArgs": "", "status": "ok", "message": "heaptrack records", "hint": ""}}
"#;

/// @test The doctor judges heaptrack as bench run uses it here. Where heaptrack
/// drops the benchmark's exit status, the text, both JSON rows and --require
/// say how bench run takes it from heaptrack's shell, or fail with the refusal
/// bench run gives, which the text's count and the document's both hold. Where
/// heaptrack passes the status through, or the binary's heaptrack row fails
/// already, the binary's own words stand alone.
#[test]
fn doctor_judges_heaptrack_as_bench_run_uses_it() {
    const TAKEN: &str = "runs under bash, whose trap takes the benchmark's status from the shell \
         that waits on it (checked: /bin/false 1, /bin/true 0, a program ended by SIGKILL 137)";
    const REFUSED: &str = "unusable: heaptrack exits 0 for a program that fails (heaptrack -o \
         <private folder>/probe /bin/false exited 0), and the shell that runs it under bash did \
         not report the status of the program it started (/bin/false: no status, not 1), so \
         whether a benchmark passed under it cannot be known";
    const REMEDY: &str = "Use a heaptrack that passes the exit status of the program it runs \
         through, as heaptrack 1.5.0 does, or run the benchmark under heaptrack by hand and read \
         whether it passed in its own output.";
    let text = |tag: &str, fails: u32| {
        format!(
            "  {tag} heaptrack  heaptrack records\n  [FAIL] offcpu     missing\n\n  \
             2 backend(s), {fails} fail.\n\n"
        )
    };
    let rig = route_rig(&["heaptrack"]);
    let bench = doctor_stand_in(rig.dir.path(), HEAPTRACK_DOC);
    let write = |name: &str, text: &str| {
        std::fs::write(rig.dir.path().join(name), text).expect("write what the doctor prints")
    };
    write("text.txt", &text("[OK]  ", 1));
    let path = format!("{}/tools:/usr/bin:/bin", rig.dir.path().display());
    let doctor = |mode: &str, args: &[&str]| {
        let mut command = Command::new(bin());
        command.arg("doctor").arg(&bench).args(args);
        let out = output_of(command.env("PATH", &path).env("FAKE_HEAPTRACK", mode));
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        (out.status.code(), stdout)
    };
    let ok = |stdout: &str| (Some(0), stdout.to_string());

    assert_eq!(doctor("", &[]), ok(&text("[OK]  ", 1)));
    assert_eq!(doctor("", &["--json"]), ok(HEAPTRACK_DOC));
    let met = ok("[require] heaptrack: OK\n");
    assert_eq!(doctor("", &["--require", "heaptrack"]), met);

    let unmet = format!(
        "[require] heaptrack: NOT READY ({REFUSED})\n          {REMEDY}\n\
         [require] 1 requirement(s) unmet\n"
    );
    for (mode, row, required, status, message, hint, failures) in [
        (
            "drops-status",
            format!("[OK]   heaptrack  it {TAKEN}"),
            met,
            "ok",
            format!("heaptrack records; under bench run it {TAKEN}"),
            "",
            1,
        ),
        (
            "drops-status-unkeyed",
            format!("[FAIL] heaptrack  {REFUSED}\n             {REMEDY}"),
            (Some(1), unmet),
            "fail",
            REFUSED.to_string(),
            REMEDY,
            2,
        ),
    ] {
        let text = text("[OK]  ", failures);
        let added = format!("{text}  Under bench run:\n  {row}\n\n");
        assert_eq!(doctor(mode, &[]), ok(&added), "{mode}");
        assert_eq!(
            doctor(mode, &["--require", "heaptrack"]),
            required,
            "{mode}"
        );
        let (code, json) = doctor(mode, &["--json"]);
        assert_eq!(code, Some(0), "{mode}");
        let doc: serde_json::Value = serde_json::from_str(&json).expect("one document");
        for row in [&doc["backends"][0], &doc["selected"]] {
            assert_eq!(row["status"], status, "{mode}");
            assert_eq!(row["message"], *message, "{mode}");
            assert_eq!(row["hint"], hint, "{mode}");
        }
        assert_eq!(doc["backendFailures"], failures, "{mode}");
    }

    let failing = HEAPTRACK_DOC
        .replace(r#""status": "ok""#, r#""status": "fail""#)
        .replace(r#""backendFailures": 1"#, r#""backendFailures": 2"#);
    write("doc.json", &failing);
    write("text.txt", &text("[FAIL]", 2));
    assert_eq!(doctor("drops-status-unkeyed", &[]), ok(&text("[FAIL]", 2)));
    assert_eq!(doctor("drops-status-unkeyed", &["--json"]), ok(&failing));
}

/// `bench validate <args>` with PATH set to @p path and SIGINT at its default
/// action, given @p bound to return; past it, validate is killed and the
/// result says so. @p during runs once validate has started, with its pid.
fn run_validate_bounded(
    path: &Path,
    args: &[&str],
    bound: std::time::Duration,
    during: impl FnOnce(u32),
) -> BoundedRun {
    use std::os::unix::process::ExitStatusExt;

    let mut command = Command::new(bin());
    command
        .arg("validate")
        .args(args)
        .env("PATH", path)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    start_with_sigint(&mut command, Sigint::Default);
    let started = std::time::Instant::now();
    let mut child = {
        let _gate = START_GATE.read().unwrap_or_else(|e| e.into_inner());
        command.spawn().expect("spawn bench validate")
    };
    during(child.id());
    let mut returned = true;
    let status = loop {
        if let Some(status) = child.try_wait().expect("wait for bench validate") {
            break status;
        }
        if started.elapsed() >= bound {
            returned = false;
            let _ = child.kill();
            break child.wait().expect("reap bench validate");
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    };
    BoundedRun {
        returned,
        elapsed: started.elapsed(),
        code: status.code(),
        signal: status.signal(),
        stdout: String::new(),
        stderr: String::new(),
    }
}

/// @test SIGINT to bench validate while a version probe runs ends the
/// probe's process group, the tool and the process it started, and then
/// validate itself by SIGINT: the probe runs in a group of its own, which a
/// terminal's Ctrl-C does not reach.
#[test]
#[cfg(target_os = "linux")]
fn validate_interrupted_ends_the_version_probe() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (tool, started) = (dir.path().join("tool.pid"), dir.path().join("started.pid"));
    write_executable(
        &dir.path().join("bpftrace"),
        &format!(
            "#!/bin/sh\n/bin/sleep 60 &\necho $! > '{}'\necho $$ > '{}'\nwait\n",
            started.display(),
            tool.display()
        ),
    );
    let run = run_validate_bounded(
        dir.path(),
        &[],
        std::time::Duration::from_secs(20),
        |bench| {
            pid_written(&tool);
            let out =
                output_of(Command::new("/bin/sh").args(["-c", &format!("kill -INT {bench}")]));
            assert!(out.status.success(), "kill -INT {bench} failed");
        },
    );
    let (tool, started) = (pid_written(&tool), pid_written(&started));
    let (tool_running, started_running) = (still_running(tool), still_running(started));
    assert!(
        run.returned && run.elapsed < std::time::Duration::from_secs(10),
        "bench validate did not end on SIGINT: returned {} after {:?}",
        run.returned,
        run.elapsed
    );
    assert_eq!(run.signal, Some(2), "bench validate did not end by SIGINT");
    assert!(
        !tool_running && !started_running,
        "still running after bench validate ended: the tool {tool} {tool_running}, its process \
         {started} {started_running}"
    );
}

/* ----------------------------- Measurement Rows ----------------------------- */

/// Each test's last row in the measurement-rows fixture's CSV, and the name its
/// case gave that row when a test published only its last measurement.
const LAST_ROW_OF_EACH_TEST: [(&str, &str); 8] = [
    ("Rows.SeparateCases/1024", "Rows.SeparateCases/1024"),
    ("Rows.OneCaseThreeLabels/1024", "Rows.OneCaseThreeLabels"),
    (
        "Rows.SingleThenContention/contention",
        "Rows.SingleThenContention",
    ),
    ("Rows.RepeatedLabel/x#2", "Rows.RepeatedLabel"),
    ("Rows.EmptyLabels/#2", "Rows.EmptyLabels"),
    ("Rows.LabelWithComma/c", "Rows.LabelWithComma"),
    ("Rows.OneMeasurement", "Rows.OneMeasurement"),
    (
        "Rows.SecondMeasurementThrows",
        "Rows.SecondMeasurementThrows",
    ),
];

/// The JSON `bench <args>` printed and what it wrote to stderr, once it has
/// exited with `code`.
fn bench_json(args: &[&str], code: i32) -> (serde_json::Value, String) {
    let (actual, out, err) = run(args);
    assert_eq!(actual, code, "bench {args:?}: {err}");
    let json = serde_json::from_str(&out).unwrap_or_else(|e| panic!("bench {args:?}: {e}"));
    (json, err)
}

/// A summary column, its field in `bench summary --json` and its field in the
/// row the summary loads.
type SummaryField = (
    &'static str,
    Option<&'static str>,
    fn(&BenchRow) -> Option<f64>,
);

/// Where a summary gives each column of SUMMARY_COLUMNS: its field in `bench
/// summary --json` (none for cvThreshold, which only sets the table's CV
/// colour) and in the row the summary loads.
const SUMMARY_FIELDS: [SummaryField; 9] = [
    ("wallMedian", Some("wall_median"), |r| Some(r.wall_median)),
    ("wallCV", Some("wall_cv"), |r| Some(r.wall_cv)),
    ("callsPerSecond", Some("calls_per_second"), |r| {
        Some(r.calls_per_second)
    }),
    ("wallP10", Some("wall_p10"), |r| r.wall_p10),
    ("wallP90", Some("wall_p90"), |r| r.wall_p90),
    ("stable", Some("stable"), |r| r.stable.map(f64::from)),
    ("cvThreshold", None, |r| r.cv_threshold),
    ("cycles", Some("cycles"), |r| r.cycles.map(f64::from)),
    ("repeats", Some("repeats"), |r| r.repeats.map(f64::from)),
];

/// The strings of a JSON array, or the `member` of each of its objects, sorted.
fn sorted_strings(array: &serde_json::Value, member: Option<&str>) -> Vec<String> {
    let items = array
        .as_array()
        .unwrap_or_else(|| panic!("not an array: {array}"));
    let mut strings: Vec<String> = items
        .iter()
        .map(|item| member.map_or(item, |name| &item[name]))
        .map(|value| {
            value
                .as_str()
                .unwrap_or_else(|| panic!("not a string: {value}"))
        })
        .map(str::to_string)
        .collect();
    strings.sort();
    strings
}

/// @test bench summary and bench compare read every row the measurement-rows
/// fixture writes under the name its CSV gives it; every column a summary
/// reads is in the fixture's header and each row's summary gives its cells;
/// and a baseline written one row per test compares as a migration: the case
/// names missing, the row names new.
#[test]
#[ignore = "runs the measurement-rows fixture, which CTest names in MEASUREMENT_ROWS_PROBE"]
fn measurement_rows_cli_agreement() {
    let probe = std::env::var("MEASUREMENT_ROWS_PROBE").expect("MEASUREMENT_ROWS_PROBE");
    let dir = tempfile::tempdir().expect("tempdir");
    let path = |name: &str| dir.path().join(name).to_string_lossy().into_owned();
    let (rows, baseline) = (path("rows.csv"), path("one_row_per_test.csv"));
    let fixture = Command::new(&probe)
        .args("--threads 4 --cycles 50 --repeats 3 --csv".split(' '))
        .arg(&rows)
        .output()
        .unwrap_or_else(|e| panic!("run {probe}: {e}"));
    let stderr = String::from_utf8_lossy(&fixture.stderr);
    assert!(fixture.status.success(), "{probe}: {stderr}");

    // The rows as a CSV reader reads them: one for each measurement the
    // fixture reports completing, each under a name of its own.
    let mut reader = csv::Reader::from_path(&rows).expect("open the fixture's CSV");
    let header = reader.headers().expect("its header").clone();
    let records: Vec<csv::StringRecord> = reader.records().map(|r| r.expect("a row")).collect();
    let completed = String::from_utf8_lossy(&fixture.stdout)
        .matches("[rows-probe] ")
        .count();
    assert_eq!(
        records.len(),
        completed,
        "rows against completed measurements"
    );
    let mut names: Vec<String> = records.iter().map(|row| row[0].to_string()).collect();
    names.sort();
    let mut distinct = names.clone();
    distinct.dedup();
    assert_eq!(distinct, names, "a name the CSV repeats");
    let none: Vec<String> = Vec::new();

    // bench summary reads every row under its name, and bench compare of the
    // run against itself pairs every row.
    let (summary, _) = bench_json(&["summary", "--json", &rows], 0);
    assert_eq!(sorted_strings(&summary, Some("test")), names);

    // Every column a summary reads, as the library lists them, is in the
    // header the native writer wrote, and each row's summary holds the row's
    // own cell for it: in the JSON, and in the rows bench summary loads.
    let loaded = load_csv_strict(Path::new(&rows), &SUMMARY_COLUMNS).expect("load the CSV");
    assert_eq!(
        loaded.len(),
        records.len(),
        "rows loaded against rows written"
    );
    for (name, _) in SUMMARY_COLUMNS {
        let at = header
            .iter()
            .position(|column| column == name)
            .unwrap_or_else(|| panic!("the native header has no {name} column: {header:?}"));
        let (_, json_field, field) = SUMMARY_FIELDS
            .iter()
            .find(|(column, _, _)| *column == name)
            .unwrap_or_else(|| panic!("SUMMARY_FIELDS has no entry for {name}"));
        for (record, row) in records.iter().zip(&loaded) {
            let test = &record[0];
            let cell: f64 = record[at]
                .parse()
                .unwrap_or_else(|e| panic!("{test}'s {name} cell {:?}: {e}", &record[at]));
            assert_eq!(row.test, *test, "rows loaded out of order");
            assert_eq!(field(row), Some(cell), "{test}'s {name} as loaded");
            if let Some(json_field) = json_field {
                let entry = summary
                    .as_array()
                    .and_then(|entries| entries.iter().find(|entry| entry["test"] == *test))
                    .unwrap_or_else(|| panic!("no summary entry for {test}"));
                let value = &entry[json_field];
                let number = value.as_f64().or(value.as_bool().map(f64::from));
                assert_eq!(
                    number,
                    Some(cell),
                    "{test}'s {name} as {json_field}: {value}"
                );
            }
        }
    }
    assert_eq!(
        SUMMARY_FIELDS.len(),
        SUMMARY_COLUMNS.len(),
        "an entry for no summary column"
    );
    let (itself, _) = bench_json(&["compare", "--json", &rows, &rows], 0);
    assert_eq!(sorted_strings(&itself["results"], Some("test")), names);
    assert_eq!(sorted_strings(&itself["baseline_only"], None), none);
    assert_eq!(sorted_strings(&itself["candidate_only"], None), none);

    // A baseline in the one-row-per-test shape: each test's last row, under
    // its case's name.
    let mut writer = csv::Writer::from_path(&baseline).expect("create the baseline");
    writer.write_record(&header).expect("write its header");
    for (row, case) in LAST_ROW_OF_EACH_TEST {
        let record = records.iter().find(|record| &record[0] == row);
        let record = record.unwrap_or_else(|| panic!("no row {row} in the fixture's CSV"));
        let mut renamed = csv::StringRecord::from(vec![case]);
        renamed.extend(record.iter().skip(1));
        writer.write_record(&renamed).expect("write a row");
    }
    writer.flush().expect("write the baseline");
    let cases: Vec<&str> = LAST_ROW_OF_EACH_TEST
        .iter()
        .map(|(_, case)| *case)
        .collect();
    let mut missing: Vec<String> = cases.iter().map(|case| case.to_string()).collect();
    missing.retain(|case| !names.contains(case));
    missing.sort();
    let mut new = names.clone();
    new.retain(|name| !cases.contains(&name.as_str()));

    let gate = [
        "compare",
        "--json",
        "--fail-on-regression",
        &baseline,
        &rows,
    ];
    let (migration, err) = bench_json(&gate, 1);
    assert!(
        err.contains("baseline test(s) missing from the candidate"),
        "{err}"
    );
    assert_eq!(sorted_strings(&migration["baseline_only"], None), missing);
    assert_eq!(sorted_strings(&migration["candidate_only"], None), new);
}

/// @test The CLI and a real benchmark agree on a profile request: bench run
/// gives the fixture's row the profiler and the folder that holds its profile,
/// and bench doctor --require exits 0 with the request's row ready.
#[test]
#[ignore = "runs the measurement-rows fixture, which CTest names in MEASUREMENT_ROWS_PROBE"]
fn measurement_rows_real_runs() {
    let probe = std::env::var("MEASUREMENT_ROWS_PROBE").expect("MEASUREMENT_ROWS_PROBE");
    let dir = tempfile::tempdir().expect("tempdir");
    let mut bench = Command::new(bin());
    bench
        .args(["run", &probe, "--csv", "rows.csv", "--profile", "gperf"])
        .args(["--profile-output-dir", "profiles", "--"])
        .args("--gtest_filter=Rows.OneMeasurement --cycles 50 --repeats 3".split(' '))
        .current_dir(&dir);
    let out = output_of(&mut bench);
    assert!(out.status.success(), "{out:?}");

    let mut reader = csv::Reader::from_path(dir.path().join("rows.csv")).expect("open the CSV");
    let rows: Vec<HashMap<String, String>> = reader
        .deserialize()
        .map(|row| row.expect("a row"))
        .collect();
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(rows[0]["profileTool"], "gperf");
    let folder = Path::new(&rows[0]["profileDir"]);
    assert!(folder.starts_with("profiles"), "{folder:?}");
    let profile = std::fs::metadata(dir.path().join(folder).join("cpu.prof"));
    assert!(profile.expect("the profile").len() > 0);

    let doctor = ["doctor", &probe, "--profile", "gperf"];
    let (document, _) = bench_json(
        &[&doctor[..], &["--require", "gperf", "--json"]].concat(),
        0,
    );
    assert_eq!(document["selected"]["name"], "gperf");
    assert_eq!(document["selected"]["status"], "ok");
}

/* ----------------------------- Run: jemalloc ----------------------------- */

/// A jemalloc rig: a stand-in benchmark that writes the dumps a test names
/// (`FAKE_DUMPS`) under the prefix MALLOC_CONF gives it and logs what it was
/// given, a PATH folder of stand-ins, and a library folder for
/// LD_LIBRARY_PATH.
struct JemallocRig {
    dir: tempfile::TempDir,
    tools: PathBuf,
    lib: PathBuf,
    log: PathBuf,
    bench: PathBuf,
}

/// The stand-in benchmark: `own` writes a heap profile of itself named after
/// its own process id, `zero` the same with nothing sampled, `empty` an empty
/// one, `other` a profile of another process (git's, as a child would leave),
/// `foreign` a profile under its own id that maps another program.
const JEMALLOC_STAND_IN: &str = r#"#!/bin/sh
echo "bench pid=$$ LD_PRELOAD=$LD_PRELOAD MALLOC_CONF=$MALLOC_CONF wrap=$VERNIER_EXTERNAL_WRAP dir=$VERNIER_EXTERNAL_WRAP_DIR $*" >> '{log}'
prefix=${MALLOC_CONF##*prof_prefix:}
self=$(/bin/readlink -f "$0")
profile() {
  printf 'heap_v2/524288\n  t*: 1: 82338 [%s: %s]\n\nMAPPED_LIBRARIES:\n55d0c1a00000-55d0c1a2f000 r-xp 00000000 fd:01 1048601 %s\n' "$3" "$(($3 * 6000))" "$2" > "$1"
}
for kind in $FAKE_DUMPS; do
  case "$kind" in
    own) profile "$prefix.$$.0.f.heap" "$self" 2287 ;;
    zero) profile "$prefix.$$.0.f.heap" "$self" 0 ;;
    empty) : > "$prefix.$$.0.f.heap" ;;
    other) profile "$prefix.$(($$ + 2)).0.f.heap" /usr/bin/git 3 ;;
    foreign) profile "$prefix.$$.0.f.heap" /usr/bin/git 3 ;;
  esac
done
exit 0
"#;

/// The C library this test program runs on, as its memory map names it.
fn c_library() -> PathBuf {
    let maps = std::fs::read_to_string("/proc/self/maps").expect("this process's map");
    maps.lines()
        .filter_map(|l| l.find('/').map(|at| PathBuf::from(&l[at..])))
        .find(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("libc.so"))
        })
        .expect("the C library is mapped")
}

/// A rig whose `libjemalloc.so.2` the loader preloads (@p loadable: the C
/// library under that name, loaded already, so the preload changes nothing)
/// or refuses (a file that is not a library).
fn jemalloc_rig(loadable: bool) -> JemallocRig {
    let dir = tempfile::tempdir().expect("tempdir");
    let tools = dir.path().join("tools");
    let lib = dir.path().join("lib");
    std::fs::create_dir_all(&tools).expect("create tools dir");
    std::fs::create_dir_all(&lib).expect("create lib dir");
    if loadable {
        std::os::unix::fs::symlink(c_library(), lib.join("libjemalloc.so.2")).expect("symlink");
    } else {
        std::fs::write(lib.join("libjemalloc.so.2"), "not a library\n").expect("write");
    }
    let log = dir.path().join("bench.log");
    let bench = dir.path().join("fake_bench");
    write_executable(
        &bench,
        &JEMALLOC_STAND_IN.replace("{log}", &log.display().to_string()),
    );
    JemallocRig {
        dir,
        tools,
        lib,
        log,
        bench,
    }
}

/// `bench run <rig's benchmark> --profile jemalloc <args>` with the rig's PATH
/// and LD_LIBRARY_PATH and @p dumps for the stand-in: the exit status,
/// stdout, stderr and the stand-in's log.
fn run_jemalloc_rig(
    rig: &JemallocRig,
    args: &[&str],
    dumps: &str,
) -> (i32, String, String, String) {
    let out = output_of(
        Command::new(bin())
            .arg("run")
            .arg(&rig.bench)
            .args(["--profile", "jemalloc"])
            .args(args)
            .env("PATH", &rig.tools)
            .env("LD_LIBRARY_PATH", &rig.lib)
            .env("FAKE_DUMPS", dumps)
            .env_remove("MALLOC_CONF")
            .env_remove("LD_PRELOAD")
            .current_dir(rig.dir.path()),
    );
    (
        out.status.code().unwrap_or(255),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
        std::fs::read_to_string(&rig.log).unwrap_or_default(),
    )
}

/// @test A library the loader cannot preload, a mode word and a folder
/// holding ',' are refused before anything is created or started: the
/// benchmark never runs and no folder appears.
#[test]
fn run_jemalloc_refusals_start_nothing() {
    let rig = jemalloc_rig(false);
    let (code, _, err, log) = run_jemalloc_rig(&rig, &[], "own");
    assert_eq!(code, 1, "{err}");
    assert!(
        err.contains(
            "Error: tool not found: the loader cannot preload libjemalloc.so.2 (\"ERROR: ld.so: \
             object 'libjemalloc.so.2' from LD_PRELOAD cannot be preloaded ("
        ),
        "{err}"
    );
    assert!(
        err.contains("Use a jemalloc built with profiling (configure --enable-prof;"),
        "{err}"
    );
    assert!(
        !err.contains("jeprof"),
        "the analyzer offered for collection: {err}"
    );
    assert_eq!(log, "", "the benchmark ran");
    assert!(
        !rig.dir.path().join("bench-out").exists(),
        "a folder was created"
    );

    let rig = jemalloc_rig(true);
    for (args, words) in [
        (
            vec!["--profile-args", "x"],
            "--profile jemalloc --profile-args 'x': 'x' is not a mode of jemalloc, which takes \
             none",
        ),
        (
            vec!["--profile-output-dir", "out,x"],
            "it cannot write into out,x/fake_bench.jemalloc, which holds ','",
        ),
    ] {
        let (code, _, err, log) = run_jemalloc_rig(&rig, &args, "own");
        assert_eq!(code, 1, "{words}: {err}");
        assert!(err.contains(words), "{words}: {err}");
        assert_eq!(log, "", "{words}: the benchmark ran");
        assert!(!rig.dir.path().join("bench-out").exists(), "{words}");
        assert!(!rig.dir.path().join("out,x").exists(), "{words}");
    }
}

/// @test bench run preloads jemalloc with its profiling options into the wrap
/// folder, takes the benchmark's own exit dump and names any other process's,
/// prints that dump with its size, no count of samples, and the jeprof
/// command, and says jeprof is missing only when it is.
#[test]
fn run_jemalloc_takes_the_benchmarks_own_dump() {
    let rig = jemalloc_rig(true);
    let (code, stdout, err, log) = run_jemalloc_rig(&rig, &[], "own other");
    assert_eq!(code, 0, "{err}");
    let pid = log
        .split_whitespace()
        .find_map(|w| w.strip_prefix("pid="))
        .expect("the stand-in logged its process id")
        .to_string();
    assert!(
        log.starts_with(&format!(
            "bench pid={pid} LD_PRELOAD=libjemalloc.so.2 MALLOC_CONF=prof:true,prof_final:true,\
             prof_accum:true,prof_prefix:bench-out/fake_bench.jemalloc/jeprof wrap=jemalloc \
             dir=bench-out/fake_bench.jemalloc --profile jemalloc"
        )),
        "{log}"
    );
    let dump = format!("bench-out/fake_bench.jemalloc/jeprof.{pid}.0.f.heap");
    let size = std::fs::metadata(rig.dir.path().join(&dump))
        .expect("the benchmark's dump")
        .len();
    assert!(
        stdout.lines().any(|l| l
            == format!("[bench] jemalloc wrote {dump} ({size} bytes) when the benchmark exited")),
        "{stdout}"
    );
    let other: u32 = pid.parse::<u32>().expect("a process id") + 2;
    assert!(
        stdout.contains(&format!(
            "[bench] jemalloc: bench-out/fake_bench.jemalloc/jeprof.{other}.0.f.heap is not the \
             benchmark's exit dump (the benchmark is process {pid}); it is not this run's profile"
        )),
        "{stdout}"
    );
    assert!(
        stdout.contains(&format!(
            "[bench] Read it: jeprof --text --alloc_space {} {dump}",
            rig.bench.display()
        )),
        "{stdout}"
    );
    assert!(
        stdout.contains("[bench] jeprof is not on PATH: reading the dump needs it"),
        "{stdout}"
    );

    write_executable(&rig.tools.join("jeprof"), "#!/bin/sh\nexit 0\n");
    let (code, stdout, err, _) = run_jemalloc_rig(&rig, &[], "own");
    assert_eq!(code, 0, "{err}");
    assert!(stdout.contains("[bench] Read it: jeprof"), "{stdout}");
    assert!(!stdout.contains("jeprof is not on PATH"), "{stdout}");
}

/// @test The completion check fails, after the benchmark exited 0, for no
/// dump of the benchmark (also when the folder holds a previous run's dump,
/// removed before the run, or another process's), an empty one and one of
/// another program; a run that sampled nothing passes, with the line any run
/// prints.
#[test]
fn run_jemalloc_completion_failures() {
    let rig = jemalloc_rig(true);
    let folder = rig.dir.path().join("bench-out/fake_bench.jemalloc");
    std::fs::create_dir_all(&folder).expect("create the folder");
    std::fs::write(folder.join("jeprof.1.0.f.heap"), "a previous run's dump\n").expect("write");
    let (code, stdout, err, _) = run_jemalloc_rig(&rig, &[], "");
    assert_eq!(code, 1, "{stdout}{err}");
    assert!(
        stdout.contains(
            "[bench] removed bench-out/fake_bench.jemalloc/jeprof.1.0.f.heap from a \
                         previous run"
        ),
        "{stdout}"
    );
    assert!(
        err.contains(
            "Error: --profile jemalloc failed: completion: jemalloc wrote no exit dump \
                      of the benchmark (process "
        ),
        "{err}"
    );
    for (dumps, words) in [
        (
            "other",
            "; the folder holds only other dumps: bench-out/fake_bench.jemalloc/jeprof.",
        ),
        ("empty", ".0.f.heap is empty"),
        ("foreign", ".0.f.heap does not map the benchmark, "),
    ] {
        let (code, stdout, err, _) = run_jemalloc_rig(&rig, &[], dumps);
        assert_eq!(code, 1, "{dumps}: {stdout}{err}");
        assert!(
            err.contains("Error: --profile jemalloc failed: completion: ") && err.contains(words),
            "{dumps}: {err}"
        );
    }
    let (code, stdout, err, _) = run_jemalloc_rig(&rig, &[], "zero");
    assert_eq!(code, 0, "{err}");
    assert!(
        stdout.lines().any(|l| l
            .starts_with("[bench] jemalloc wrote bench-out/fake_bench.jemalloc/jeprof.")
            && l.ends_with(" bytes) when the benchmark exited")),
        "{stdout}"
    );
}

/// @test Where a jemalloc that profiles can be preloaded (the test checks so
/// itself), a real program run by bench run leaves its own exit dump, which
/// bench run takes: /bin/true stands for the benchmark.
#[test]
fn run_jemalloc_real_library_profiles_a_real_program() {
    let check = tempfile::tempdir().expect("tempdir");
    let probe = output_of(
        Command::new("/bin/true")
            .env("LD_PRELOAD", "libjemalloc.so.2")
            .env(
                "MALLOC_CONF",
                format!(
                    "prof:true,prof_final:true,prof_prefix:{}/check",
                    check.path().display()
                ),
            ),
    );
    let wrote = std::fs::read_dir(check.path())
        .map(|entries| entries.count() > 0)
        .unwrap_or(false);
    if !wrote {
        eprintln!(
            "skipped: no jemalloc that profiles can be preloaded here: {}",
            String::from_utf8_lossy(&probe.stderr).trim()
        );
        return;
    }
    let dir = tempfile::tempdir().expect("tempdir");
    let out = output_of(
        Command::new(bin())
            .args(["run", "/bin/true", "--profile", "jemalloc"])
            .env_remove("MALLOC_CONF")
            .env_remove("LD_PRELOAD")
            .current_dir(dir.path()),
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "{stdout}{stderr}");
    assert!(
        stdout.lines().any(|l| l
            .starts_with("[bench] jemalloc wrote bench-out/true.jemalloc/jeprof.")
            && l.contains(".0.f.heap (")
            && l.ends_with(" bytes) when the benchmark exited")),
        "{stdout}"
    );
}
