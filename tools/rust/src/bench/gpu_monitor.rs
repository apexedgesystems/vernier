//! GPU state monitoring: structured snapshots and diff detection.
//!
//! Captures GPU state (temperature, power, clocks, memory, throttle reasons)
//! as structured JSON. Designed to bracket benchmark runs so environmental
//! drift can be detected.
//!
//! Modes:
//!   - `bench gpu-monitor snapshot`              --> JSON to stdout
//!   - `bench gpu-monitor snapshot -o before.json` --> JSON to file
//!   - `bench gpu-monitor diff before.json after.json` --> highlights changes
//!
//! A reading (a finite number, the throttle reasons, the performance state) is
//! null where nvidia-smi could not give it, and a file may leave it out. One
//! that `diff` compares and only one snapshot holds shows there as unreadable,
//! at info level.

use std::path::Path;
use std::process::Command;

use anstream::println;
use serde::{Deserialize, Serialize};

use super::gpu_lock::failure;
use super::{cannot, Error};

/// The throttle reasons a diff leaves out, an idle GPU (0x1) and a display's
/// clock request (0x100): neither says that the GPU was held back.
const IDLE_REASONS: u64 = 0x1 | 0x100;

/// How a diff shows a reading its snapshot does not hold.
const UNREADABLE: &str = "unreadable";

/* ----------------------------- Types ----------------------------- */

/// Full GPU state snapshot (per-device).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuSnapshot {
    /// ISO 8601 timestamp when the snapshot was taken.
    pub timestamp: String,

    /// Per-device state.
    pub devices: Vec<DeviceState>,
}

/// State of a single GPU device.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviceState {
    pub index: u32,
    pub name: String,

    // Thermal
    pub temperature_c: Option<f64>,

    // Power: the draw, and the limit in force, else the default limit
    pub power_draw_w: Option<f64>,
    pub power_limit_w: Option<f64>,

    // Clocks (MHz)
    pub clock_graphics_mhz: Option<f64>,
    pub clock_mem_mhz: Option<f64>,
    pub clock_max_graphics_mhz: Option<f64>,

    // Memory (MiB)
    pub memory_used_mib: Option<f64>,
    pub memory_total_mib: Option<f64>,

    // Utilization (%)
    pub gpu_utilization_pct: Option<f64>,
    pub memory_utilization_pct: Option<f64>,

    // Throttle
    pub throttle_reasons: Option<String>,

    // Performance state (P0-P12)
    pub pstate: Option<String>,
}

/// A single field difference between two snapshots.
#[derive(Debug, Clone, Serialize)]
pub struct FieldDiff {
    pub device: u32,
    pub field: String,
    pub before: String,
    pub after: String,
    pub severity: DiffSeverity,
}

/// How concerning is this diff?
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum DiffSeverity {
    Info,
    Warning,
}

/* ----------------------------- API ----------------------------- */

/// Capture a GPU state snapshot right now.
pub fn take_snapshot() -> Result<GpuSnapshot, Error> {
    snapshot_with(|args| answer_of("nvidia-smi", args))
}

/// The answer of @p program, nvidia-smi in a run, to one query.
fn answer_of(program: &str, args: &[&str]) -> Result<String, Error> {
    let output = Command::new(program).args(args).output().map_err(|e| {
        std::io::Error::new(e.kind(), format!("{program} could not be started: {e}"))
    })?;
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    if output.status.success() {
        return Ok(stdout);
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    let said = failure(&stdout, &stderr, output.status);
    Err(Error::ToolNotFound(format!("{program} failed: {said}")))
}

/// A snapshot from the answers of @p smi, nvidia-smi in a run.
fn snapshot_with(smi: impl Fn(&[&str]) -> Result<String, Error>) -> Result<GpuSnapshot, Error> {
    let query = [
        "index",
        "name",
        "temperature.gpu",
        "power.draw",
        "power.limit",
        "power.default_limit",
        "clocks.current.graphics",
        "clocks.current.memory",
        "clocks.max.graphics",
        "memory.used",
        "memory.total",
        "utilization.gpu",
        "utilization.memory",
        "pstate",
    ]
    .join(",");

    let text = smi(&["--query-gpu", &query, "--format=csv,noheader,nounits"])?;
    let mut devices = Vec::new();

    for line in text.lines() {
        let fields: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        let (14, Ok(index)) = (fields.len(), fields[0].parse()) else {
            lossy_eprintln!(
                "[bench] gpu-monitor: left out a row nvidia-smi gave that is no device's: {line}"
            );
            continue;
        };

        devices.push(DeviceState {
            index,
            name: fields[1].to_string(),
            temperature_c: number(fields[2]),
            power_draw_w: number(fields[3]),
            power_limit_w: number(fields[4]).or(number(fields[5])),
            clock_graphics_mhz: number(fields[6]),
            clock_mem_mhz: number(fields[7]),
            clock_max_graphics_mhz: number(fields[8]),
            memory_used_mib: number(fields[9]),
            memory_total_mib: number(fields[10]),
            gpu_utilization_pct: number(fields[11]),
            memory_utilization_pct: number(fields[12]),
            throttle_reasons: None,
            pstate: reading(fields[13]),
        });
    }

    // Also query throttle reasons separately: nvidia-smi refuses a whole query
    // that names a field it does not know, and older drivers know the reasons
    // by the second name only.
    let ask = |field| smi(&[field, "--format=csv,noheader"]);
    let reasons = ask("--query-gpu=index,clocks_event_reasons.active")
        .or_else(|_| ask("--query-gpu=index,clocks_throttle_reasons.active"))
        .unwrap_or_default();
    for dev in &mut devices {
        let index = format!("{},", dev.index);
        let row = reasons.lines().find_map(|row| row.strip_prefix(&index));
        dev.throttle_reasons = row.and_then(reading);
    }

    let timestamp = chrono_now();

    Ok(GpuSnapshot { timestamp, devices })
}

/// The number in @p cell, or None where nvidia-smi gives no finite one.
fn number(cell: &str) -> Option<f64> {
    cell.parse().ok().filter(|value: &f64| value.is_finite())
}

/// The text of @p cell, or None where nvidia-smi could give none: an empty
/// cell, or an answer in brackets (`[N/A]`, `[Not Supported]`).
fn reading(cell: &str) -> Option<String> {
    let cell = cell.trim();
    (!cell.is_empty() && !cell.starts_with('[')).then(|| cell.to_string())
}

/// Load a snapshot from a JSON file.
pub fn load_snapshot(path: &Path) -> Result<GpuSnapshot, Error> {
    let contents = std::fs::read_to_string(path).map_err(|e| cannot("read", path, e))?;
    serde_json::from_str(&contents)
        .map_err(|e| Error::Parse(format!("invalid snapshot JSON in {}: {e}", path.display())))
}

/// Save a snapshot to a JSON file.
pub fn save_snapshot(snapshot: &GpuSnapshot, path: &Path) -> Result<(), Error> {
    let json = serde_json::to_string_pretty(snapshot).map_err(|e| Error::Parse(e.to_string()))?;
    std::fs::write(path, json).map_err(|e| cannot("write", path, e))?;
    Ok(())
}

/// Compare two snapshots and return per-field diffs.
pub fn diff_snapshots(before: &GpuSnapshot, after: &GpuSnapshot) -> Vec<FieldDiff> {
    let mut diffs = Vec::new();

    for b_dev in &before.devices {
        let Some(a_dev) = after.devices.iter().find(|d| d.index == b_dev.index) else {
            diffs.push(FieldDiff {
                device: b_dev.index,
                field: "device".into(),
                before: b_dev.name.clone(),
                after: "(missing)".into(),
                severity: DiffSeverity::Warning,
            });
            continue;
        };

        // Temperature drift
        diff_float(
            &mut diffs,
            b_dev.index,
            "temperature_c",
            b_dev.temperature_c,
            a_dev.temperature_c,
            5.0, // 5 C or more is a warning
        );

        // Power draw change
        diff_float(
            &mut diffs,
            b_dev.index,
            "power_draw_w",
            b_dev.power_draw_w,
            a_dev.power_draw_w,
            10.0, // 10 W or more is a warning
        );

        // Clock speed changes
        diff_float(
            &mut diffs,
            b_dev.index,
            "clock_graphics_mhz",
            b_dev.clock_graphics_mhz,
            a_dev.clock_graphics_mhz,
            50.0, // 50 MHz or more is a warning
        );

        diff_float(
            &mut diffs,
            b_dev.index,
            "clock_mem_mhz",
            b_dev.clock_mem_mhz,
            a_dev.clock_mem_mhz,
            50.0,
        );

        // Memory usage change
        diff_float(
            &mut diffs,
            b_dev.index,
            "memory_used_mib",
            b_dev.memory_used_mib,
            a_dev.memory_used_mib,
            100.0, // 100 MiB or more is a warning
        );

        // Utilization change
        diff_float(
            &mut diffs,
            b_dev.index,
            "gpu_utilization_pct",
            b_dev.gpu_utilization_pct,
            a_dev.gpu_utilization_pct,
            20.0,
        );

        // P-state change
        let (before, after) = (&b_dev.pstate, &a_dev.pstate);
        if before != after {
            diffs.push(text_diff(b_dev.index, "pstate", before, after));
        }

        // Throttle reasons change
        let (before, after) = (&b_dev.throttle_reasons, &a_dev.throttle_reasons);
        if !same_reasons(before, after) {
            diffs.push(text_diff(b_dev.index, "throttle_reasons", before, after));
        }
    }

    // Check for new devices in after
    for a_dev in &after.devices {
        if !before.devices.iter().any(|d| d.index == a_dev.index) {
            diffs.push(FieldDiff {
                device: a_dev.index,
                field: "device".into(),
                before: "(missing)".into(),
                after: a_dev.name.clone(),
                severity: DiffSeverity::Warning,
            });
        }
    }

    diffs
}

/// Print diffs to the terminal with colored output.
pub fn print_diff(before: &GpuSnapshot, after: &GpuSnapshot, diffs: &[FieldDiff]) {
    println!();
    println!("=== GPU State Diff ===");
    println!();
    println!("  Before: {}", before.timestamp);
    println!("  After:  {}", after.timestamp);
    println!();

    if diffs.is_empty() {
        println!("  No significant changes detected.");
        println!();
        return;
    }

    for d in diffs {
        let color = match d.severity {
            DiffSeverity::Info => "\x1b[94m",    // blue
            DiffSeverity::Warning => "\x1b[93m", // yellow
        };
        let tag = match d.severity {
            DiffSeverity::Info => "INFO",
            DiffSeverity::Warning => "WARN",
        };

        println!(
            "  {color}[{tag:>4}]\x1b[0m GPU {} {:<24} {} -> {}",
            d.device, d.field, d.before, d.after
        );
    }

    let warn_count = diffs
        .iter()
        .filter(|d| d.severity == DiffSeverity::Warning)
        .count();
    let info_count = diffs.len() - warn_count;

    println!();
    println!(
        "  {} change(s): {} warning(s), {} info",
        diffs.len(),
        warn_count,
        info_count
    );

    if warn_count > 0 {
        println!();
        println!("  Environment changed during benchmark run. Results may not be comparable.");
    }
    println!();
}

/* ----------------------------- Helpers ----------------------------- */

/// The entry of a text reading that changed: a warning, or info where one of
/// the snapshots does not hold it.
fn text_diff(
    device: u32,
    field: &str,
    before: &Option<String>,
    after: &Option<String>,
) -> FieldDiff {
    let shown = |text: &Option<String>| text.clone().unwrap_or(UNREADABLE.into());
    FieldDiff {
        device,
        field: field.into(),
        before: shown(before),
        after: shown(after),
        severity: if before.is_some() && after.is_some() {
            DiffSeverity::Warning
        } else {
            DiffSeverity::Info
        },
    }
}

/// Whether two throttle bitmasks hold the same reasons, `IDLE_REASONS` left
/// out; text that is no hexadecimal number is compared as written.
fn same_reasons(before: &Option<String>, after: &Option<String>) -> bool {
    let mask = |text: &Option<String>| {
        let digits = text.as_deref()?.strip_prefix("0x")?;
        Some(u64::from_str_radix(digits, 16).ok()? & !IDLE_REASONS)
    };
    match (mask(before), mask(after)) {
        (Some(before), Some(after)) => before == after,
        _ => before == after,
    }
}

/// Compare two float fields and add a diff entry if they differ significantly,
/// or, at info level, if only one snapshot holds the value.
fn diff_float(
    diffs: &mut Vec<FieldDiff>,
    device: u32,
    field: &str,
    before: Option<f64>,
    after: Option<f64>,
    warn_threshold: f64,
) {
    let delta = before.zip(after).map(|(b, a)| (a - b).abs());
    if before == after || delta.is_some_and(|delta| delta < 0.01) {
        return; // No meaningful change
    }

    let severity = if delta.is_some_and(|delta| delta >= warn_threshold) {
        DiffSeverity::Warning
    } else {
        DiffSeverity::Info
    };

    let shown = |value: Option<f64>| value.map_or(UNREADABLE.into(), |v| format!("{v:.1}"));
    diffs.push(FieldDiff {
        device,
        field: field.to_string(),
        before: shown(before),
        after: shown(after),
        severity,
    });
}

/// Simple ISO 8601 timestamp without pulling in the chrono crate.
fn chrono_now() -> String {
    let output = Command::new("date")
        .args(["+%Y-%m-%dT%H:%M:%S%z"])
        .output()
        .ok();

    match output {
        Some(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).trim().to_string(),
        _ => "unknown".to_string(),
    }
}

/* ----------------------------- Tests ----------------------------- */

#[cfg(test)]
mod tests {
    use super::*;

    fn make_device(index: u32, temp: f64, clock: f64, pstate: &str) -> DeviceState {
        DeviceState {
            index,
            name: format!("GPU {index}"),
            temperature_c: Some(temp),
            power_draw_w: Some(50.0),
            power_limit_w: Some(300.0),
            clock_graphics_mhz: Some(clock),
            clock_mem_mhz: Some(5000.0),
            clock_max_graphics_mhz: Some(2100.0),
            memory_used_mib: Some(1024.0),
            memory_total_mib: Some(8192.0),
            gpu_utilization_pct: Some(50.0),
            memory_utilization_pct: Some(25.0),
            throttle_reasons: Some("0x0000000000000000".into()),
            pstate: Some(pstate.into()),
        }
    }

    fn make_snapshot(devices: Vec<DeviceState>) -> GpuSnapshot {
        GpuSnapshot {
            timestamp: "2026-03-21T12:00:00-0500".into(),
            devices,
        }
    }

    /// The entries of a diff between two states of one device.
    fn diff_of(before: &DeviceState, after: &DeviceState) -> Vec<FieldDiff> {
        let one = |device: &DeviceState| make_snapshot(vec![device.clone()]);
        diff_snapshots(&one(before), &one(after))
    }

    /// @test Identical snapshots produce no diffs.
    #[test]
    fn identical_no_diffs() {
        let snap = make_snapshot(vec![make_device(0, 45.0, 1800.0, "P0")]);
        let diffs = diff_snapshots(&snap, &snap);
        assert!(diffs.is_empty());
    }

    /// @test A reading that moved, up or down, by its threshold in the README's
    /// table is a warning, and one that moved by less is an info entry.
    #[test]
    fn each_reading_warns_from_its_threshold() {
        let before = make_device(0, 45.0, 1800.0, "P0");
        let severities = |share: f64| {
            let after = DeviceState {
                temperature_c: Some(45.0 + share * 5.0),
                power_draw_w: Some(50.0 + share * 10.0),
                clock_graphics_mhz: Some(1800.0 - share * 50.0),
                clock_mem_mhz: Some(5000.0 - share * 50.0),
                memory_used_mib: Some(1024.0 + share * 100.0),
                gpu_utilization_pct: Some(50.0 - share * 20.0),
                ..before.clone()
            };
            let diffs = diff_of(&before, &after);
            diffs.iter().map(|d| d.severity).collect::<Vec<_>>()
        };
        assert_eq!(severities(1.0), [DiffSeverity::Warning; 6]);
        assert_eq!(severities(0.9), [DiffSeverity::Info; 6]);
    }

    /// @test P-state change triggers warning.
    #[test]
    fn pstate_change_warning() {
        let before = make_snapshot(vec![make_device(0, 45.0, 1800.0, "P0")]);
        let after = make_snapshot(vec![make_device(0, 45.0, 1800.0, "P2")]);
        let diffs = diff_snapshots(&before, &after);
        let ps_diff = diffs.iter().find(|d| d.field == "pstate").unwrap();
        assert_eq!(ps_diff.severity, DiffSeverity::Warning);
        assert_eq!(ps_diff.before, "P0");
        assert_eq!(ps_diff.after, "P2");
    }

    /// @test A device only one of the snapshots has is a warning naming it.
    #[test]
    fn a_device_only_one_snapshot_has_is_a_warning() {
        let one = make_snapshot(vec![make_device(0, 45.0, 1800.0, "P0")]);
        let mut both = one.clone();
        both.devices.push(make_device(1, 42.0, 1700.0, "P0"));
        for (before, after, shown) in [
            (&both, &one, ("GPU 1", "(missing)")),
            (&one, &both, ("(missing)", "GPU 1")),
        ] {
            let diffs = diff_snapshots(before, after);
            assert_eq!(diffs.len(), 1);
            let d = &diffs[0];
            assert_eq!((d.device, d.field.as_str()), (1, "device"));
            assert_eq!((d.before.as_str(), d.after.as_str()), shown);
            assert_eq!(d.severity, DiffSeverity::Warning);
        }
    }

    /// @test A reading only one snapshot holds is an info entry saying
    /// unreadable, either way round; one neither holds is no entry.
    #[test]
    fn a_reading_only_one_snapshot_holds_is_info_saying_unreadable() {
        let held = make_device(0, 45.0, 1800.0, "P0");
        let unread = DeviceState {
            power_draw_w: None,
            throttle_reasons: None,
            pstate: None,
            ..held.clone()
        };
        let shown = |before, after| {
            let diffs = diff_of(before, after);
            assert!(diffs.iter().all(|d| d.severity == DiffSeverity::Info));
            let entry = |d: &FieldDiff| format!("{}: {} -> {}", d.field, d.before, d.after);
            diffs.iter().map(entry).collect::<Vec<_>>()
        };
        assert_eq!(
            shown(&unread, &held),
            [
                "power_draw_w: unreadable -> 50.0",
                "pstate: unreadable -> P0",
                "throttle_reasons: unreadable -> 0x0000000000000000",
            ]
        );
        assert_eq!(
            shown(&held, &unread),
            [
                "power_draw_w: 50.0 -> unreadable",
                "pstate: P0 -> unreadable",
                "throttle_reasons: 0x0000000000000000 -> unreadable",
            ]
        );
        assert!(diff_of(&unread, &unread).is_empty());
    }

    /// @test A change in the GPU-idle and display-clock throttle bits alone is
    /// no change; one in another bit, or in text that is no mask, is a warning.
    #[test]
    fn the_idle_and_display_bits_alone_are_no_change() {
        let severities = |before: &str, after: &str| {
            let with = |reasons: &str| DeviceState {
                throttle_reasons: Some(reasons.into()),
                ..make_device(0, 45.0, 1800.0, "P0")
            };
            let diffs = diff_of(&with(before), &with(after));
            diffs.iter().map(|d| d.severity).collect::<Vec<_>>()
        };
        let warned = [DiffSeverity::Warning];
        assert_eq!(severities("0x0000000000000101", "0x0000000000000000"), []);
        assert_eq!(
            severities("0x0000000000000004", "0x0000000000000001"),
            warned
        );
        assert_eq!(severities("Active", "Not Active"), warned);
    }

    /// @test Snapshot serializes to valid JSON and round-trips.
    #[test]
    fn snapshot_json_roundtrip() {
        let snap = make_snapshot(vec![make_device(0, 45.0, 1800.0, "P0")]);
        let json = serde_json::to_string_pretty(&snap).unwrap();
        let parsed: GpuSnapshot = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.devices.len(), 1);
        assert_eq!(parsed.devices[0].index, 0);
        assert_eq!(parsed.devices[0].temperature_c, Some(45.0));
    }

    /// @test A snapshot file with null for a reading, or without it, loads
    /// with none; one without a device's index or name does not load.
    #[test]
    fn a_snapshot_loads_without_its_readings() {
        let load = |device: &str| {
            let file = format!(r#"{{"timestamp": "t", "devices": [{device}]}}"#);
            serde_json::from_str::<GpuSnapshot>(&file)
        };
        let loaded = load(r#"{"index": 0, "name": "G", "power_draw_w": null}"#).expect("loads");
        let d = &loaded.devices[0];
        assert_eq!((d.power_draw_w, d.temperature_c), (None, None));
        assert_eq!((&d.throttle_reasons, &d.pstate), (&None, &None));
        assert!(load(r#"{"name": "G"}"#).is_err());
        assert!(load(r#"{"index": 0}"#).is_err());
    }

    /// @test A file that is not there, is no snapshot or cannot be written is
    /// an error naming it, of the kind it always was.
    #[test]
    fn a_file_that_does_not_load_or_save_is_named() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("after.json");
        let load = || load_snapshot(&path).expect_err("no snapshot");
        let missing = load();
        std::fs::write(&path, "test,wallMedian\n").expect("write");
        let other = load();
        let unwritten = save_snapshot(&make_snapshot(vec![]), &path.join("a.json")).unwrap_err();
        assert!(matches!(missing, Error::Io(_)), "{missing:?}");
        assert!(matches!(other, Error::Parse(_)), "{other:?}");
        assert!(matches!(unwritten, Error::Io(_)), "{unwritten:?}");
        for err in [missing, other, unwritten] {
            let err = err.to_string();
            assert!(err.contains(path.to_str().expect("UTF-8")), "{err}");
        }
    }

    /// The main query's fields, in the order the snapshot reads them.
    const FIELDS: &str = "index,name,temperature.gpu,power.draw,power.limit,power.default_limit,\
         clocks.current.graphics,clocks.current.memory,clocks.max.graphics,memory.used,\
         memory.total,utilization.gpu,utilization.memory,pstate";

    /// A device's row with no power limit in force, and a default one of 80 W.
    const ROW: &str = "0, G, 45, 9, [N/A], 80.00, 1680, 7001, 3105, 15, 16376, 0, 0, P8\n";

    /// The snapshot of a driver that gives @p main to the main query, and to
    /// the throttle reasons' two @p event and @p throttle (None: refused).
    fn snapshot_of(main: &str, event: Option<&str>, throttle: Option<&str>) -> GpuSnapshot {
        let smi = |args: &[&str]| {
            let answer = match args {
                ["--query-gpu", FIELDS, "--format=csv,noheader,nounits"] => Some(main),
                ["--query-gpu=index,clocks_event_reasons.active", _] => event,
                ["--query-gpu=index,clocks_throttle_reasons.active", _] => throttle,
                _ => panic!("asked {args:?}"),
            };
            answer.map(String::from).ok_or(Error::Parse("no".into()))
        };
        snapshot_with(smi).expect("a snapshot")
    }

    /// @test Each reading is read from its place in the query and written under
    /// its name.
    #[test]
    fn each_field_is_read_from_its_place_in_the_query() {
        let row = "3, G, 41, 42.5, 43.5, 44.5, 1001, 1002, 1003, 1004, 1005, 6, 7, P2\n";
        let snapshot = snapshot_of(row, Some("3, 0x0000000000000004\n"), None);
        assert_eq!(
            serde_json::to_value(&snapshot.devices).unwrap(),
            serde_json::json!([{
                "index": 3, "name": "G", "temperature_c": 41.0,
                "power_draw_w": 42.5, "power_limit_w": 43.5,
                "clock_graphics_mhz": 1001.0, "clock_mem_mhz": 1002.0,
                "clock_max_graphics_mhz": 1003.0,
                "memory_used_mib": 1004.0, "memory_total_mib": 1005.0,
                "gpu_utilization_pct": 6.0, "memory_utilization_pct": 7.0,
                "throttle_reasons": "0x0000000000000004", "pstate": "P2"
            }])
        );
    }

    /// @test Each reading nvidia-smi cannot give is none, not 0, and so is each
    /// of the ten numbers where it gives one that is not finite.
    #[test]
    fn a_reading_nvidia_smi_cannot_give_is_none() {
        for (cell, none) in [
            ("[N/A]", 12),
            ("[Not Supported]", 12),
            ("", 12),
            ("NaN", 10),
            ("1e999", 10),
        ] {
            let row = format!("0, G{}", format!(", {cell}").repeat(12));
            let snapshot = snapshot_of(&row, Some(&format!("0, {cell}")), None);
            let device = format!("{:?}", snapshot.devices[0]);
            assert_eq!(device.matches("None").count(), none, "{device}");
        }
    }

    /// @test The power limit is the one in force, else the default one, each
    /// where nvidia-smi gives a finite number for it.
    #[test]
    fn the_power_limit_is_the_one_in_force_or_the_default() {
        for (cells, limit) in [
            ("175, 80.00", Some(175.0)),
            ("[N/A], 80.00", Some(80.0)),
            ("NaN, 80.00", Some(80.0)),
            ("1e999, 80.00", Some(80.0)),
            ("NaN, [N/A]", None),
        ] {
            let row = ROW.replace("[N/A], 80.00", cells);
            let device = &snapshot_of(&row, None, None).devices[0];
            assert_eq!(device.power_limit_w, limit, "{cells}");
        }
    }

    /// @test Where the driver refuses the event-reasons field the reasons are
    /// the throttle-reasons field's, and null where it refuses both.
    #[test]
    fn the_throttle_reasons_come_from_the_field_the_driver_knows() {
        for (answer, reasons) in [(Some("0, 0x08\n"), Some("0x08")), (None, None)] {
            let snapshot = snapshot_of(ROW, None, answer);
            assert_eq!(snapshot.devices[0].throttle_reasons.as_deref(), reasons);
        }
    }

    /// @test A row whose index is not a number, or that has not one cell for
    /// each field, is left out, not read as GPU 0; the reasons of the others
    /// stay their own.
    #[test]
    fn a_row_that_is_no_devices_is_left_out() {
        let main = format!("[N/A], G, 45, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, P0\n1, G, 45\n{ROW}");
        let devices = snapshot_of(&main, Some("1, 0x04\n0, 0x08\n"), None).devices;
        assert_eq!(devices.len(), 1);
        assert_eq!(devices[0].index, 0);
        assert_eq!(devices[0].throttle_reasons.as_deref(), Some("0x08"));
    }

    /// @test A query nvidia-smi does not answer is an error naming it, with
    /// what it said where it ran and failed.
    #[test]
    fn a_query_without_an_answer_says_why() {
        let absent = answer_of("/nonexistent/nvidia-smi", &[]).unwrap_err();
        assert!(matches!(absent, Error::Io(_)), "{absent:?}");
        let absent = absent.to_string();
        assert!(absent.contains("/nonexistent/nvidia-smi"), "{absent}");
        let failed = answer_of("sh", &["-c", "echo no driver; exit 9"]).unwrap_err();
        assert!(matches!(failed, Error::ToolNotFound(_)), "{failed:?}");
        let failed = failed.to_string();
        assert!(failed.ends_with("sh failed: no driver"), "{failed}");
    }

    /// @test diff_float ignores negligible changes.
    #[test]
    fn diff_float_ignores_tiny() {
        let mut diffs = Vec::new();
        diff_float(&mut diffs, 0, "test", Some(100.0), Some(100.005), 5.0);
        assert!(diffs.is_empty());
    }
}
