//! `bench run` and `bench doctor` with a real benchmark: the measurement-rows
//! fixture (`src/bench/utst/measurement_rows`), started through the CLI as a
//! user starts a benchmark. CTest runs the one test here as
//! `MeasurementRows.RealRuns`, a component test, and names the fixture in
//! `MEASUREMENT_ROWS_PROBE`; a plain `cargo test` leaves it out.

use std::path::Path;
use std::process::{Command, Output, Stdio};

/// The fixture's case each run measures, and its size: built with the
/// profiler guard, so a requested profiler attaches to it, and asserting
/// nothing about its timing, so a loaded host cannot fail it.
const CASE: &[&str] = &[
    "--gtest_filter=Rows.OneMeasurement",
    "--cycles",
    "50",
    "--repeats",
    "3",
];

/// `bench <args>` started from @p dir, with PATH set to @p path when one is
/// given; how it ended and what it printed.
fn bench(dir: &Path, args: &[&str], path: Option<&Path>) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_bench"));
    command.args(args).current_dir(dir).stdin(Stdio::null());
    if let Some(path) = path {
        command.env("PATH", path);
    }
    command
        .output()
        .unwrap_or_else(|e| panic!("start bench {args:?}: {e}"))
}

/// How @p out ended and what it printed, for an assertion's message.
fn printed(out: &Output) -> String {
    format!(
        "{}\nstdout:\n{}\nstderr:\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

/// @test The CLI with a real benchmark, the fixture's guarded case.
/// `bench run --profile gperf` gives the case's row the profiler's name and
/// its profile's folder, a folder under the one requested that holds a
/// non-empty `cpu.prof`. `bench doctor --require gperf` exits 0 with gperf's
/// row selected and ready, and exits 1 with that row not ready when the
/// request needs an analyzer and PATH holds none. An unknown profiler fails
/// the run, exit 1, with the benchmark's message naming it. Where libbench
/// was built without gperftools (`MEASUREMENT_ROWS_GPERF` is not 1), the test
/// says so and ends, and CTest reports it skipped.
#[test]
#[ignore = "runs the measurement-rows fixture, which CTest names in MEASUREMENT_ROWS_PROBE"]
fn measurement_rows_real_runs() {
    let probe = std::env::var("MEASUREMENT_ROWS_PROBE").expect("MEASUREMENT_ROWS_PROBE");
    if std::env::var("MEASUREMENT_ROWS_GPERF").expect("MEASUREMENT_ROWS_GPERF") != "1" {
        println!(
            "MeasurementRows.RealRuns skipped: libbench was built without gperftools, \
             which --profile gperf needs"
        );
        return;
    }
    let dir = tempfile::tempdir().expect("tempdir");
    // An empty project file, so no .bench.yaml above the folder applies.
    std::fs::write(dir.path().join(".bench.yaml"), "").expect("write .bench.yaml");
    let at = |name: &str| dir.path().join(name).to_string_lossy().into_owned();
    let (rows, profiles) = (at("rows.csv"), at("profiles"));

    // A profiled run records the profiler and its profile's folder in the row.
    let mut args = vec!["run", probe.as_str(), "--csv", rows.as_str()];
    args.extend([
        "--profile",
        "gperf",
        "--profile-output-dir",
        profiles.as_str(),
    ]);
    args.push("--");
    args.extend(CASE);
    let run = bench(dir.path(), &args, None);
    assert!(run.status.success(), "bench {args:?}: {}", printed(&run));
    let mut reader = csv::Reader::from_path(&rows).expect("open the run's CSV");
    let header = reader.headers().expect("its header").clone();
    let column = |name: &str| {
        header
            .iter()
            .position(|cell| cell == name)
            .unwrap_or_else(|| panic!("no {name} column in {header:?}"))
    };
    let (tool, folder) = (column("profileTool"), column("profileDir"));
    let records: Vec<csv::StringRecord> = reader.records().map(|r| r.expect("a row")).collect();
    assert_eq!(records.len(), 1, "one row for the case's one measurement");
    let row = &records[0];
    assert_eq!(&row[0], "Rows.OneMeasurement", "{row:?}");
    assert_eq!(&row[tool], "gperf", "{row:?}");
    let recorded = Path::new(&row[folder]);
    assert!(
        recorded.starts_with(&profiles),
        "the row's profile folder {recorded:?} is not under the one requested, {profiles}"
    );
    let profile = recorded.join("cpu.prof");
    let size = std::fs::metadata(&profile).map_or(0, |m| m.len());
    assert!(size > 0, "{profile:?} is missing or empty");

    // The doctor answers for the request bench run made: gperf's row is the
    // selected one, ready; and not ready when the request needs a tool that
    // is not there (--profile-analyze runs google-pprof or pprof, and PATH
    // then holds neither).
    let doctor = |extra: &[&str], path: Option<&Path>| {
        let mut args = vec!["doctor", probe.as_str(), "--profile", "gperf"];
        args.extend(extra);
        args.extend(["--require", "gperf", "--json"]);
        let out = bench(dir.path(), &args, path);
        let document: serde_json::Value = serde_json::from_slice(&out.stdout)
            .unwrap_or_else(|e| panic!("bench {args:?}: {e}: {}", printed(&out)));
        let selected = document["selected"].clone();
        (out, selected)
    };
    let (ready, selected) = doctor(&[], None);
    assert_eq!(ready.status.code(), Some(0), "{}", printed(&ready));
    assert_eq!(selected["name"], "gperf", "{selected}");
    assert_eq!(selected["status"], "ok", "{selected}");
    let empty = dir.path().join("empty-path");
    std::fs::create_dir(&empty).expect("create an empty PATH folder");
    let (missing, selected) = doctor(&["--profile-analyze"], Some(&empty));
    assert_eq!(missing.status.code(), Some(1), "{}", printed(&missing));
    assert_eq!(selected["name"], "gperf", "{selected}");
    assert_ne!(selected["status"], "ok", "{selected}");

    // An unknown profiler fails the run, in the benchmark's own words.
    let mut args = vec!["run", probe.as_str(), "--profile", "nosuchprofiler", "--"];
    args.extend(CASE);
    let unknown = bench(dir.path(), &args, None);
    assert_eq!(unknown.status.code(), Some(1), "{}", printed(&unknown));
    let stderr = String::from_utf8_lossy(&unknown.stderr);
    assert!(
        stderr.contains("unknown profiler 'nosuchprofiler'"),
        "{}",
        printed(&unknown)
    );
    assert!(
        stderr.contains("exited with status 4"),
        "{}",
        printed(&unknown)
    );
}
