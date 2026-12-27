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
//! A reading (a number, the throttle reasons, the performance state) is null
//! where nvidia-smi could not give it, and a file may leave it out. `diff`
//! shows one that only one snapshot holds as unreadable, at info level.

use std::path::Path;
use std::process::Command;

use anstream::println;
use serde::{Deserialize, Serialize};

use super::gpu_lock::failure;
use super::Error;

/* ----------------------------- Constants ----------------------------- */

/// The fields of the snapshot's main query, in the order `parse_devices`
/// reads them.
const FIELDS: [&str; 14] = [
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
];

/// The throttle reasons' field, by the name current drivers give it, then by
/// the name drivers before it know. nvidia-smi refuses a whole query that
/// names a field it does not know, so the reasons are asked for apart from
/// the main query, by each name in turn until one is answered.
const REASON_FIELDS: [&str; 2] = [
    "clocks_event_reasons.active",
    "clocks_throttle_reasons.active",
];

/// The throttle-reason bits a diff leaves out: GpuIdle (0x1), set whenever
/// the GPU has nothing to run, and DisplayClockSetting (0x100), a display's
/// clock request. Neither says that the GPU was held back from work.
const IDLE_REASONS: u64 = 0x1 | 0x100;

/// How a diff shows a value its snapshot could not read.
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

/// State of a single GPU device. Each reading (the numbers, the throttle
/// reasons, the performance state) is None where nvidia-smi could not read
/// it, written as null, and None where a file does not hold it. The index
/// and the name identify the device and are required.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviceState {
    pub index: u32,
    pub name: String,

    // Thermal
    pub temperature_c: Option<f64>,

    // Power: the draw, and the limit in force (power.limit), or the default
    // limit (power.default_limit) where nvidia-smi gives none in force.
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

    // Throttle: the reasons' bitmask as nvidia-smi prints it (REASON_FIELDS)
    pub throttle_reasons: Option<String>,

    // Performance state (P0-P12), as nvidia-smi prints it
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
    snapshot_with(&mut |args| answer_of("nvidia-smi", args))
}

/// What one nvidia-smi query gave: its output, or why there is none (no
/// driver, a GPU it cannot read, a field it does not know).
type Answer = Result<String, Error>;

/// The answer of @p program, nvidia-smi in a run, to one query with @p args.
fn answer_of(program: &str, args: &[&str]) -> Answer {
    let output = Command::new(program)
        .args(args)
        .output()
        .map_err(|e| Error::ToolNotFound(format!("{program} could not be started: {e}")))?;
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    if output.status.success() {
        return Ok(stdout);
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    let said = failure(&stdout, &stderr, output.status);
    Err(Error::Io(std::io::Error::other(format!(
        "{program} failed: {said}"
    ))))
}

/// A snapshot from what @p query answers (nvidia-smi in a run): the main
/// query of `FIELDS`, then the throttle reasons by each of `REASON_FIELDS`
/// in turn until one is answered. With neither answered, each device's
/// reasons are None.
fn snapshot_with(query: &mut dyn FnMut(&[&str]) -> Answer) -> Result<GpuSnapshot, Error> {
    let fields = FIELDS.join(",");
    let text = query(&["--query-gpu", &fields, "--format=csv,noheader,nounits"])?;
    let mut devices = parse_devices(&text);
    for field in REASON_FIELDS {
        let ask = format!("--query-gpu=index,{field}");
        if let Ok(reasons) = query(&[&ask, "--format=csv,noheader"]) {
            apply_reasons(&mut devices, &reasons);
            break;
        }
    }
    Ok(GpuSnapshot {
        timestamp: chrono_now(),
        devices,
    })
}

/// The devices of the main query's output @p text, one line each, read by
/// `FIELDS`. A line that is no device's row (not one cell for each field,
/// or an index that is not a number) is left out, and stderr names it.
fn parse_devices(text: &str) -> Vec<DeviceState> {
    let mut devices = Vec::new();
    for line in text.lines().filter(|line| !line.trim().is_empty()) {
        let cells: Vec<&str> = line.split(',').map(str::trim).collect();
        let index = if cells.len() == FIELDS.len() {
            cells[0].parse::<u32>().ok()
        } else {
            None
        };
        let Some(index) = index else {
            lossy_eprintln!(
                "[bench] gpu-monitor: left out a row nvidia-smi gave that is no device's: {line}"
            );
            continue;
        };
        devices.push(DeviceState {
            index,
            name: cells[1].to_string(),
            temperature_c: number(cells[2]),
            power_draw_w: number(cells[3]),
            power_limit_w: number(cells[4]).or_else(|| number(cells[5])),
            clock_graphics_mhz: number(cells[6]),
            clock_mem_mhz: number(cells[7]),
            clock_max_graphics_mhz: number(cells[8]),
            memory_used_mib: number(cells[9]),
            memory_total_mib: number(cells[10]),
            gpu_utilization_pct: number(cells[11]),
            memory_utilization_pct: number(cells[12]),
            throttle_reasons: None,
            pstate: reading(cells[13]).map(str::to_string),
        });
    }
    devices
}

/// Give each device of @p devices the throttle reasons the reasons query's
/// output @p text holds for its index, a line `<index>, <reasons>` each;
/// reasons nvidia-smi cannot read are None.
fn apply_reasons(devices: &mut [DeviceState], text: &str) {
    for line in text.lines() {
        let Some((index, reasons)) = line.split_once(',') else {
            continue;
        };
        let Ok(index) = index.trim().parse::<u32>() else {
            continue;
        };
        if let Some(device) = devices.iter_mut().find(|d| d.index == index) {
            device.throttle_reasons = reading(reasons).map(str::to_string);
        }
    }
}

/// The value nvidia-smi gives in @p cell, or None where it gives none: an
/// empty cell, or an answer in brackets (`[N/A]`, `[Not Supported]`).
fn reading(cell: &str) -> Option<&str> {
    let cell = cell.trim();
    (!cell.is_empty() && !cell.starts_with('[')).then_some(cell)
}

/// The number @p cell holds, or None where it holds none.
fn number(cell: &str) -> Option<f64> {
    reading(cell)?.parse().ok()
}

/// Load a snapshot from a JSON file.
pub fn load_snapshot(path: &Path) -> Result<GpuSnapshot, Error> {
    let contents = std::fs::read_to_string(path)
        .map_err(|e| Error::InvalidArgs(format!("cannot read {}: {e}", path.display())))?;
    serde_json::from_str(&contents)
        .map_err(|e| Error::Parse(format!("invalid snapshot JSON in {}: {e}", path.display())))
}

/// Save a snapshot to a JSON file.
pub fn save_snapshot(snapshot: &GpuSnapshot, path: &Path) -> Result<(), Error> {
    let json = serde_json::to_string_pretty(snapshot).map_err(|e| Error::Parse(e.to_string()))?;
    std::fs::write(path, json)
        .map_err(|e| Error::InvalidArgs(format!("cannot write {}: {e}", path.display())))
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
        diff_value(
            &mut diffs,
            b_dev.index,
            "temperature_c",
            b_dev.temperature_c,
            a_dev.temperature_c,
            5.0, // 5 C or more is a warning
        );

        // Power draw change
        diff_value(
            &mut diffs,
            b_dev.index,
            "power_draw_w",
            b_dev.power_draw_w,
            a_dev.power_draw_w,
            10.0, // 10 W or more is a warning
        );

        // Clock speed changes
        diff_value(
            &mut diffs,
            b_dev.index,
            "clock_graphics_mhz",
            b_dev.clock_graphics_mhz,
            a_dev.clock_graphics_mhz,
            50.0, // 50 MHz or more is a warning
        );

        diff_value(
            &mut diffs,
            b_dev.index,
            "clock_mem_mhz",
            b_dev.clock_mem_mhz,
            a_dev.clock_mem_mhz,
            50.0,
        );

        // Memory usage change
        diff_value(
            &mut diffs,
            b_dev.index,
            "memory_used_mib",
            b_dev.memory_used_mib,
            a_dev.memory_used_mib,
            100.0, // 100 MiB or more is a warning
        );

        // Utilization change
        diff_value(
            &mut diffs,
            b_dev.index,
            "gpu_utilization_pct",
            b_dev.gpu_utilization_pct,
            a_dev.gpu_utilization_pct,
            20.0,
        );

        // P-state change
        diff_text(
            &mut diffs,
            b_dev.index,
            "pstate",
            b_dev.pstate.as_deref(),
            a_dev.pstate.as_deref(),
            |before, after| before == after,
        );

        // Throttle reasons change, the bits that say nothing of a held-back
        // GPU left out (IDLE_REASONS)
        diff_text(
            &mut diffs,
            b_dev.index,
            "throttle_reasons",
            b_dev.throttle_reasons.as_deref(),
            a_dev.throttle_reasons.as_deref(),
            same_reasons,
        );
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

/// Compare a field two snapshots hold as numbers (`diff_float`); a value one
/// of them could not read is an info entry, shown as unreadable, and a field
/// neither could read is no entry.
fn diff_value(
    diffs: &mut Vec<FieldDiff>,
    device: u32,
    field: &str,
    before: Option<f64>,
    after: Option<f64>,
    warn_threshold: f64,
) {
    let shown =
        |value: Option<f64>| value.map_or_else(|| UNREADABLE.to_string(), |v| format!("{v:.1}"));
    match (before, after) {
        (Some(before), Some(after)) => {
            diff_float(diffs, device, field, before, after, warn_threshold)
        }
        (None, None) => {}
        (before, after) => diffs.push(FieldDiff {
            device,
            field: field.to_string(),
            before: shown(before),
            after: shown(after),
            severity: DiffSeverity::Info,
        }),
    }
}

/// Compare a field two snapshots hold as text: values that differ by
/// @p same are a warning, shown as written; a value one of them could not
/// read is an info entry, shown as unreadable; a field neither could read is
/// no entry.
fn diff_text(
    diffs: &mut Vec<FieldDiff>,
    device: u32,
    field: &str,
    before: Option<&str>,
    after: Option<&str>,
    same: fn(&str, &str) -> bool,
) {
    let severity = match (before, after) {
        (Some(before), Some(after)) if same(before, after) => return,
        (None, None) => return,
        (Some(_), Some(_)) => DiffSeverity::Warning,
        _ => DiffSeverity::Info,
    };
    diffs.push(FieldDiff {
        device,
        field: field.to_string(),
        before: before.unwrap_or(UNREADABLE).to_string(),
        after: after.unwrap_or(UNREADABLE).to_string(),
        severity,
    });
}

/// Whether two throttle-reason bitmasks hold the same reasons once the bits
/// that say nothing of a held-back GPU (`IDLE_REASONS`) are left out. Masks
/// that are not hexadecimal numbers are compared as written.
fn same_reasons(before: &str, after: &str) -> bool {
    let mask = |text: &str| {
        let text = text.trim();
        let digits = text
            .strip_prefix("0x")
            .or_else(|| text.strip_prefix("0X"))?;
        u64::from_str_radix(digits, 16).ok()
    };
    match (mask(before), mask(after)) {
        (Some(before), Some(after)) => before & !IDLE_REASONS == after & !IDLE_REASONS,
        _ => before == after,
    }
}

/// Compare two float fields and add a diff entry if they differ significantly.
fn diff_float(
    diffs: &mut Vec<FieldDiff>,
    device: u32,
    field: &str,
    before: f64,
    after: f64,
    warn_threshold: f64,
) {
    let delta = (after - before).abs();
    if delta < 0.01 {
        return; // No meaningful change
    }

    let severity = if delta >= warn_threshold {
        DiffSeverity::Warning
    } else {
        DiffSeverity::Info
    };

    diffs.push(FieldDiff {
        device,
        field: field.to_string(),
        before: format!("{before:.1}"),
        after: format!("{after:.1}"),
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
    /// an error naming it.
    #[test]
    fn a_file_that_does_not_load_or_save_is_named() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("after.json");
        let named = || {
            let err = load_snapshot(&path).expect_err("no snapshot").to_string();
            assert!(err.contains(path.to_str().expect("UTF-8")), "{err}");
        };
        named();
        std::fs::write(&path, "test,wallMedian\n").expect("write");
        named();
        let unwritten = save_snapshot(&make_snapshot(vec![]), &path.join("a.json")).unwrap_err();
        assert!(
            unwritten.to_string().contains("after.json/a.json"),
            "{unwritten}"
        );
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
        let mut smi = |args: &[&str]| {
            let answer = match args {
                ["--query-gpu", FIELDS, "--format=csv,noheader,nounits"] => Some(main),
                ["--query-gpu=index,clocks_event_reasons.active", _] => event,
                ["--query-gpu=index,clocks_throttle_reasons.active", _] => throttle,
                _ => panic!("asked {args:?}"),
            };
            answer.map(String::from).ok_or(Error::Parse("no".into()))
        };
        snapshot_with(&mut smi).expect("a snapshot")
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

    /// @test Each reading nvidia-smi cannot give is null, not 0; without a power
    /// limit in force the limit is the default one.
    #[test]
    fn a_reading_nvidia_smi_cannot_give_is_null() {
        for cell in ["[N/A]", "[Not Supported]", ""] {
            let row = format!("0, G{}", format!(", {cell}").repeat(12));
            let snapshot = snapshot_of(&row, Some(&format!("0, {cell}")), None);
            let device = serde_json::to_value(&snapshot.devices[0]).unwrap();
            let values = device.as_object().unwrap().values();
            assert_eq!(values.filter(|v| v.is_null()).count(), 12, "{device}");
        }
        let limit = snapshot_of(ROW, None, None).devices[0].power_limit_w;
        assert_eq!(limit, Some(80.0));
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
        let said = |program, args: &[&str]| answer_of(program, args).unwrap_err().to_string();
        let absent = said("/nonexistent/nvidia-smi", &[]);
        assert!(absent.contains("/nonexistent/nvidia-smi"), "{absent}");
        let failed = said("sh", &["-c", "echo no driver; exit 9"]);
        assert!(failed.ends_with("sh failed: no driver"), "{failed}");
    }

    /// @test diff_float ignores negligible changes.
    #[test]
    fn diff_float_ignores_tiny() {
        let mut diffs = Vec::new();
        diff_float(&mut diffs, 0, "test", 100.0, 100.005, 5.0);
        assert!(diffs.is_empty());
    }
}
