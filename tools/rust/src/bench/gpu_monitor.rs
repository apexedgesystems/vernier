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
//! The readings, each number, the throttle reasons and the performance
//! state, are null in a snapshot where nvidia-smi could not read them (an
//! empty cell, an answer in brackets such as `[N/A]` or `[Not Supported]`,
//! a number that is not finite) and where a snapshot file does not hold
//! them. For each reading it compares, `diff` reports one that one snapshot
//! holds and the other could not read as unreadable, at info level, and one
//! that neither could read not at all. A device's index and name identify
//! its row and are required.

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

/// The number @p cell holds, or None where it holds no finite number.
fn number(cell: &str) -> Option<f64> {
    reading(cell)?
        .parse::<f64>()
        .ok()
        .filter(|value| value.is_finite())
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

    /// The snapshot nvidia-smi's answers give: @p main to the main query,
    /// and to each reasons query the answer @p reasons pairs with its field
    /// (None: refused, as a field the driver does not know is). Returns the
    /// snapshot and each query asked, its arguments joined by spaces.
    fn snapshot_of(main: &str, reasons: &[(&str, Option<&str>)]) -> (GpuSnapshot, Vec<String>) {
        let mut asked = Vec::new();
        let snapshot = snapshot_with(&mut |args: &[&str]| {
            asked.push(args.join(" "));
            if args[0] == "--query-gpu" {
                return Ok(main.to_string());
            }
            reasons
                .iter()
                .find(|(field, _)| args[0].ends_with(field))
                .and_then(|(_, answer)| answer.map(str::to_string))
                .ok_or_else(|| Error::Parse("refused".into()))
        })
        .expect("a snapshot");
        (snapshot, asked)
    }

    /// The main query's answer for one device that gives no power draw and
    /// no power limit in force (`[N/A]` in both cells), and a default limit
    /// of 80 W.
    const UNREAD_POWER: &str = "0, NVIDIA RTX 5000 Ada Generation Laptop GPU, 45, [N/A], [N/A], \
                          80.00, 1680, 7001, 3105, 15, 16376, 0, 0, P8\n";

    fn make_snapshot(devices: Vec<DeviceState>) -> GpuSnapshot {
        GpuSnapshot {
            timestamp: "2026-03-21T12:00:00-0500".into(),
            devices,
        }
    }

    /// Spellings Rust's float parser takes for a value that is not finite:
    /// an infinity or NaN in any case, with a sign or without, and a number
    /// too large for an f64, which it reads as an infinity.
    const NOT_FINITE: [&str; 9] = [
        "inf",
        "-inf",
        "+Infinity",
        "INF",
        "nan",
        "NaN",
        "-nan",
        "1e309",
        "-1e400",
    ];

    /// A row of the main query with a different finite number in each of
    /// its number cells.
    const FINITE_ROW: &str = "3, G, 41, 42.5, 43.5, 44.5, 1001, 1002, 1003, 1004, 1005, 6, 7, P2";

    /// Each field `number()` reads, by its name in the JSON, with the cells
    /// of a row of `FIELDS` it is read from: power_limit_w from power.limit,
    /// or from power.default_limit where power.limit holds no number.
    const NUMBER_CELLS: [(&str, &[usize]); 10] = [
        ("temperature_c", &[2]),
        ("power_draw_w", &[3]),
        ("power_limit_w", &[4, 5]),
        ("clock_graphics_mhz", &[6]),
        ("clock_mem_mhz", &[7]),
        ("clock_max_graphics_mhz", &[8]),
        ("memory_used_mib", &[9]),
        ("memory_total_mib", &[10]),
        ("gpu_utilization_pct", &[11]),
        ("memory_utilization_pct", &[12]),
    ];

    /// Each number of @p device, by its name in the JSON, in the order of
    /// `NUMBER_CELLS`.
    fn numbers(device: &DeviceState) -> [(&'static str, Option<f64>); 10] {
        [
            ("temperature_c", device.temperature_c),
            ("power_draw_w", device.power_draw_w),
            ("power_limit_w", device.power_limit_w),
            ("clock_graphics_mhz", device.clock_graphics_mhz),
            ("clock_mem_mhz", device.clock_mem_mhz),
            ("clock_max_graphics_mhz", device.clock_max_graphics_mhz),
            ("memory_used_mib", device.memory_used_mib),
            ("memory_total_mib", device.memory_total_mib),
            ("gpu_utilization_pct", device.gpu_utilization_pct),
            ("memory_utilization_pct", device.memory_utilization_pct),
        ]
    }

    /// The one device of `FINITE_ROW` with @p text in each of @p cells.
    fn device_with(cells: &[usize], text: &str) -> DeviceState {
        let mut row: Vec<&str> = FINITE_ROW.split(", ").collect();
        for &cell in cells {
            row[cell] = text;
        }
        let mut devices = parse_devices(&row.join(", "));
        assert_eq!(devices.len(), 1, "{row:?}");
        devices.remove(0)
    }

    /// Each entry of @p diffs as (field, before, after, severity).
    fn entries(diffs: &[FieldDiff]) -> Vec<(String, String, String, DiffSeverity)> {
        diffs
            .iter()
            .map(|d| {
                (
                    d.field.clone(),
                    d.before.clone(),
                    d.after.clone(),
                    d.severity,
                )
            })
            .collect()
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
            let mut after = before.clone();
            for (reading, change) in [
                (&mut after.temperature_c, 5.0),
                (&mut after.power_draw_w, 10.0),
                (&mut after.clock_graphics_mhz, -50.0),
                (&mut after.clock_mem_mhz, -50.0),
                (&mut after.memory_used_mib, 100.0),
                (&mut after.gpu_utilization_pct, -20.0),
            ] {
                *reading = reading.map(|value| value + share * change);
            }
            let diffs = diff_snapshots(
                &make_snapshot(vec![before.clone()]),
                &make_snapshot(vec![after]),
            );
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

    /// @test A value nvidia-smi answers `[N/A]` is null in the snapshot's
    /// JSON, not 0.0; the power limit is the one in force, or else the
    /// default limit.
    #[test]
    fn a_value_nvidia_smi_cannot_read_is_null() {
        let (snapshot, _) = snapshot_of(UNREAD_POWER, &[("clocks_event_reasons.active", None)]);
        let device = &snapshot.devices[0];
        assert_eq!(device.power_draw_w, None);
        assert_eq!(device.power_limit_w, Some(80.0));
        let json = serde_json::to_value(&snapshot).expect("json");
        assert!(json["devices"][0]["power_draw_w"].is_null(), "{json}");
        assert_eq!(json["devices"][0]["power_limit_w"], 80.0);
        let (snapshot, _) = snapshot_of(&UNREAD_POWER.replace("[N/A], 80.00", "95.50, 80.00"), &[]);
        assert_eq!(snapshot.devices[0].power_limit_w, Some(95.5));
    }

    /// @test A query nvidia-smi does not answer is an error naming it, with
    /// what it said where it ran and failed.
    #[test]
    fn a_query_without_an_answer_says_why() {
        let absent = answer_of("/nonexistent/nvidia-smi", &[])
            .unwrap_err()
            .to_string();
        assert!(absent.contains("/nonexistent/nvidia-smi"), "{absent}");
        let failed = answer_of("sh", &["-c", "echo no driver; exit 9"]);
        let failed = failed.unwrap_err().to_string();
        assert!(failed.ends_with("sh failed: no driver"), "{failed}");
    }

    /// @test The main query asks for each field in its order and each is
    /// read from its place: a line of a different number in every cell
    /// gives each number to its own field. It asks no operation mode.
    #[test]
    fn each_field_is_read_from_its_place_in_the_query() {
        let line = "3, G, 41, 42.5, 43.5, 44.5, 1001, 1002, 1003, 1004, 1005, 6, 7, P2\n";
        let (snapshot, asked) = snapshot_of(line, &[]);
        assert_eq!(
            asked[0],
            "--query-gpu index,name,temperature.gpu,power.draw,power.limit,power.default_limit,\
             clocks.current.graphics,clocks.current.memory,clocks.max.graphics,memory.used,\
             memory.total,utilization.gpu,utilization.memory,pstate --format=csv,noheader,nounits"
        );
        let d = &snapshot.devices[0];
        assert_eq!(
            (d.index, d.name.as_str(), d.pstate.as_deref()),
            (3, "G", Some("P2"))
        );
        assert_eq!(
            [
                d.temperature_c,
                d.power_draw_w,
                d.power_limit_w,
                d.clock_graphics_mhz,
                d.clock_mem_mhz,
                d.clock_max_graphics_mhz,
                d.memory_used_mib,
                d.memory_total_mib,
                d.gpu_utilization_pct,
                d.memory_utilization_pct,
            ],
            [41.0, 42.5, 43.5, 1001.0, 1002.0, 1003.0, 1004.0, 1005.0, 6.0, 7.0].map(Some)
        );
        assert!(
            asked.iter().all(|q| !q.contains("gpu_operation_mode")),
            "{asked:?}"
        );
    }

    /// @test The throttle reasons come from the event-reasons field, or,
    /// where the driver refuses that field, from the throttle-reasons field;
    /// where it refuses both they are null, never another field's value.
    #[test]
    fn the_throttle_reasons_come_from_the_field_the_driver_knows() {
        let event = "clocks_event_reasons.active";
        let throttle = "clocks_throttle_reasons.active";
        let reasons_of = |answers: &[(&str, Option<&str>)]| {
            let (snapshot, asked) = snapshot_of(UNREAD_POWER, answers);
            (snapshot.devices[0].throttle_reasons.clone(), asked.len())
        };
        assert_eq!(
            reasons_of(&[(event, Some("0, 0x0000000000000004\n"))]),
            (Some("0x0000000000000004".into()), 2)
        );
        assert_eq!(
            reasons_of(&[(event, None), (throttle, Some("0, 0x0000000000000008\n"))]),
            (Some("0x0000000000000008".into()), 3)
        );
        assert_eq!(reasons_of(&[(event, None), (throttle, None)]), (None, 3));
        assert_eq!(reasons_of(&[(event, Some("0, [N/A]\n"))]), (None, 2));
    }

    /// @test An answer in brackets from the throttle-reasons field, which a
    /// driver that refuses the event-reasons field answers instead, is
    /// null, as one from the event-reasons field is.
    #[test]
    fn a_bracketed_answer_from_the_throttle_reasons_field_is_null() {
        let event = "clocks_event_reasons.active";
        let throttle = "clocks_throttle_reasons.active";
        for answer in ["0, [N/A]\n", "0, [Not Supported]\n"] {
            let (snapshot, asked) =
                snapshot_of(UNREAD_POWER, &[(event, None), (throttle, Some(answer))]);
            assert_eq!(asked.len(), 3, "{asked:?}");
            assert_eq!(snapshot.devices[0].throttle_reasons, None, "{answer:?}");
        }
    }

    /// @test A number cell that holds a float Rust's parser takes but that is
    /// not finite (an infinity, a NaN, a number too large for an f64) is
    /// null, as `[N/A]` is, in each field `number()` reads; the other fields
    /// keep their numbers. A power limit in force that is not finite gives
    /// way to the default limit, as a missing one does.
    #[test]
    fn a_number_cell_that_is_not_finite_is_null() {
        let finite = numbers(&device_with(&[], ""));
        for text in NOT_FINITE {
            assert!(
                text.parse::<f64>().is_ok_and(|value| !value.is_finite()),
                "{text} is a float that is not finite"
            );
            for (field, cells) in NUMBER_CELLS {
                let read = numbers(&device_with(cells, text));
                let expected = finite.map(|(f, v)| (f, if f == field { None } else { v }));
                assert_eq!(read, expected, "{field} = {text}");
            }
            assert_eq!(device_with(&[4], text).power_limit_w, Some(44.5), "{text}");
            assert_eq!(device_with(&[5], text).power_limit_w, Some(43.5), "{text}");
        }
    }

    /// @test A snapshot holding a value that was not finite is written with
    /// null in its field and reads back as it was written, every number the
    /// same, in each field `number()` reads.
    #[test]
    fn a_value_that_is_not_finite_is_written_and_read_back_as_null() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("snapshot.json");
        for text in NOT_FINITE {
            for (field, cells) in NUMBER_CELLS {
                let written = make_snapshot(vec![device_with(cells, text)]);
                save_snapshot(&written, &path).expect("save");
                let file: serde_json::Value =
                    serde_json::from_str(&std::fs::read_to_string(&path).expect("read"))
                        .expect("JSON");
                assert!(file["devices"][0][field].is_null(), "{field} = {text}");
                let read = load_snapshot(&path).expect("load");
                assert_eq!(
                    numbers(&read.devices[0]),
                    numbers(&written.devices[0]),
                    "{field} = {text}"
                );
            }
        }
    }

    /// @test A value that was not finite diffs as any unreadable value does:
    /// against a number, the entry `[N/A]` gives (info, shown as
    /// unreadable, in each field the diff compares); against itself, none.
    #[test]
    fn a_value_that_is_not_finite_diffs_as_any_unreadable_value() {
        let finite = make_snapshot(vec![device_with(&[], "")]);
        let compared = [
            ("temperature_c", "41.0"),
            ("power_draw_w", "42.5"),
            ("clock_graphics_mhz", "1001.0"),
            ("clock_mem_mhz", "1002.0"),
            ("memory_used_mib", "1004.0"),
            ("gpu_utilization_pct", "6.0"),
        ];
        for text in NOT_FINITE {
            for (field, cells) in NUMBER_CELLS {
                let odd = make_snapshot(vec![device_with(cells, text)]);
                let unread = make_snapshot(vec![device_with(cells, "[N/A]")]);
                let diffs = entries(&diff_snapshots(&odd, &finite));
                assert_eq!(
                    diffs,
                    entries(&diff_snapshots(&unread, &finite)),
                    "{field} = {text}"
                );
                let expected = compared
                    .iter()
                    .filter(|(f, _)| *f == field)
                    .map(|(f, value)| {
                        (
                            f.to_string(),
                            UNREADABLE.to_string(),
                            value.to_string(),
                            DiffSeverity::Info,
                        )
                    })
                    .collect::<Vec<_>>();
                assert_eq!(diffs, expected, "{field} = {text}");
                assert!(
                    diff_snapshots(&odd, &odd).is_empty(),
                    "{field} = {text} against itself"
                );
            }
        }
    }

    /// The answers nvidia-smi gives for a performance state it could not
    /// read: an empty cell, and answers in brackets.
    const UNREAD_STATES: [&str; 3] = ["[N/A]", "[Not Supported]", ""];

    /// The performance state of `FINITE_ROW`'s device with @p text in its
    /// pstate cell, as the snapshot's JSON holds it.
    fn written_state(text: &str) -> serde_json::Value {
        serde_json::to_value(device_with(&[13], text)).expect("JSON")["pstate"].clone()
    }

    /// A diff entry of the performance state, as `entries` gives it.
    fn state_entry(
        before: &str,
        after: &str,
        severity: DiffSeverity,
    ) -> (String, String, String, DiffSeverity) {
        ("pstate".into(), before.into(), after.into(), severity)
    }

    /// @test A performance state nvidia-smi could not read (an empty cell,
    /// an answer in brackets) is null in the snapshot, as each number is; a
    /// state it gives is kept as it gives it.
    #[test]
    fn a_performance_state_nvidia_smi_cannot_read_is_null() {
        for text in UNREAD_STATES {
            assert!(written_state(text).is_null(), "{text:?}");
        }
        assert_eq!(written_state("P8"), "P8");
        let (snapshot, _) = snapshot_of(&UNREAD_POWER.replace("P8", "[Not Supported]"), &[]);
        let json = serde_json::to_value(&snapshot).expect("JSON");
        assert!(json["devices"][0]["pstate"].is_null(), "{json}");
    }

    /// @test A snapshot whose performance state nvidia-smi could not read is
    /// written with null in the field, and reads back as it was written.
    #[test]
    fn a_performance_state_that_is_null_is_written_and_read_back_as_null() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("snapshot.json");
        let written = make_snapshot(vec![device_with(&[13], "[Not Supported]")]);
        save_snapshot(&written, &path).expect("save");
        let file: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).expect("read")).expect("JSON");
        assert!(file["devices"][0]["pstate"].is_null(), "{file}");
        let read = load_snapshot(&path).expect("load");
        assert_eq!(
            serde_json::to_value(&read).expect("JSON"),
            serde_json::to_value(&written).expect("JSON")
        );
    }

    /// @test A performance state one snapshot could not read and the other
    /// holds is an info entry, shown as unreadable, either way round.
    #[test]
    fn a_performance_state_one_snapshot_could_not_read_diffs_as_unreadable() {
        let held = make_snapshot(vec![device_with(&[], "")]);
        for text in UNREAD_STATES {
            let unread = make_snapshot(vec![device_with(&[13], text)]);
            assert_eq!(
                entries(&diff_snapshots(&unread, &held)),
                [state_entry(UNREADABLE, "P2", DiffSeverity::Info)],
                "{text:?} -> P2"
            );
            assert_eq!(
                entries(&diff_snapshots(&held, &unread)),
                [state_entry("P2", UNREADABLE, DiffSeverity::Info)],
                "P2 -> {text:?}"
            );
        }
    }

    /// @test A performance state neither snapshot could read is no entry,
    /// whatever each answered.
    #[test]
    fn a_performance_state_neither_snapshot_could_read_is_no_entry() {
        for before in UNREAD_STATES {
            for after in UNREAD_STATES {
                let diffs = diff_snapshots(
                    &make_snapshot(vec![device_with(&[13], before)]),
                    &make_snapshot(vec![device_with(&[13], after)]),
                );
                assert!(
                    diffs.is_empty(),
                    "{before:?} -> {after:?}: {:?}",
                    entries(&diffs)
                );
            }
        }
    }

    /// @test A performance state both snapshots hold is a warning where it
    /// changed, shown as nvidia-smi gives it, and no entry where it did not.
    #[test]
    fn a_performance_state_both_snapshots_hold_diffs_as_a_change() {
        let p0 = make_snapshot(vec![device_with(&[13], "P0")]);
        let p2 = make_snapshot(vec![device_with(&[], "")]);
        assert_eq!(
            entries(&diff_snapshots(&p0, &p2)),
            [state_entry("P0", "P2", DiffSeverity::Warning)]
        );
        assert!(diff_snapshots(&p2, &p2).is_empty());
    }

    /// @test A snapshot file that does not hold a device's performance state
    /// loads with none, written back as null, as a file without a number
    /// does; one that holds a state loads it as written.
    #[test]
    fn a_snapshot_file_without_a_performance_state_loads_with_none() {
        let dir = tempfile::tempdir().expect("tempdir");
        for (name, state) in [("without", None), ("with", Some("P8"))] {
            let mut device = serde_json::json!({"index": 0, "name": "G"});
            if let Some(state) = state {
                device["pstate"] = state.into();
            }
            let path = dir.path().join(format!("{name}.json"));
            let file = serde_json::json!({"timestamp": "t", "devices": [device]});
            std::fs::write(&path, file.to_string()).expect("write");
            let loaded = load_snapshot(&path).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(
                serde_json::to_value(&loaded.devices[0]).expect("JSON")["pstate"],
                state.map_or(serde_json::Value::Null, serde_json::Value::from),
                "{name}"
            );
        }
    }

    /// @test A snapshot file whose device has no index or no name does not
    /// load: they identify the device, and are no readings.
    #[test]
    fn a_snapshot_file_without_an_index_or_a_name_does_not_load() {
        let dir = tempfile::tempdir().expect("tempdir");
        for missing in ["index", "name"] {
            let mut device = serde_json::json!({"index": 0, "name": "G", "pstate": "P8"});
            device.as_object_mut().expect("an object").remove(missing);
            let path = dir.path().join(format!("{missing}.json"));
            let file = serde_json::json!({"timestamp": "t", "devices": [device]});
            std::fs::write(&path, file.to_string()).expect("write");
            let refused = load_snapshot(&path).expect_err(missing).to_string();
            assert!(
                refused.contains(&format!("missing field `{missing}`")),
                "{refused}"
            );
        }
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

    /// @test A row whose index is not a number, or that has not one cell for
    /// each field, is left out, not read as GPU 0.
    #[test]
    fn a_row_that_is_no_devices_is_left_out() {
        let main =
            format!("{UNREAD_POWER}[N/A], G, 45, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, P0\n1, G, 45\n");
        let (snapshot, _) = snapshot_of(&main, &[]);
        assert_eq!(
            snapshot.devices.iter().map(|d| d.index).collect::<Vec<_>>(),
            [0]
        );
    }

    /// @test A change in the GPU-idle or display-clock throttle bit alone is
    /// no change; a change in another bit is a warning, and masks that are
    /// not hexadecimal are compared as written.
    #[test]
    fn the_idle_and_display_bits_alone_are_no_change() {
        let reasons = |before: &str, after: &str| {
            let mut b = make_device(0, 45.0, 1800.0, "P0");
            let mut a = b.clone();
            b.throttle_reasons = Some(before.into());
            a.throttle_reasons = Some(after.into());
            diff_snapshots(&make_snapshot(vec![b]), &make_snapshot(vec![a]))
                .into_iter()
                .map(|d| (d.field, d.severity))
                .collect::<Vec<_>>()
        };
        for (before, after) in [
            ("0x0000000000000001", "0x0000000000000000"),
            ("0x0000000000000100", "0x0000000000000000"),
            ("0x0000000000000101", "0x0000000000000001"),
        ] {
            assert!(reasons(before, after).is_empty(), "{before} -> {after}");
        }
        let warned = vec![("throttle_reasons".to_string(), DiffSeverity::Warning)];
        assert_eq!(reasons("0x0000000000000004", "0x0000000000000001"), warned);
        assert_eq!(reasons("Active", "Not Active"), warned);
    }

    /// @test A value one snapshot holds and the other could not read is an
    /// info entry saying unreadable; a value neither could read is none.
    #[test]
    fn a_value_one_snapshot_could_not_read_is_info_saying_unreadable() {
        let before = make_device(0, 45.0, 1800.0, "P0");
        let mut after = before.clone();
        let mut unread = before.clone();
        unread.power_draw_w = None;
        unread.throttle_reasons = None;
        after.power_draw_w = Some(45.0);
        let diffs = diff_snapshots(
            &make_snapshot(vec![unread.clone()]),
            &make_snapshot(vec![after]),
        );
        let shown = diffs
            .iter()
            .map(|d| {
                (
                    d.field.as_str(),
                    d.before.as_str(),
                    d.after.as_str(),
                    d.severity,
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(
            shown,
            [
                ("power_draw_w", "unreadable", "45.0", DiffSeverity::Info),
                (
                    "throttle_reasons",
                    "unreadable",
                    "0x0000000000000000",
                    DiffSeverity::Info
                ),
            ]
        );
        assert!(diff_snapshots(
            &make_snapshot(vec![unread.clone()]),
            &make_snapshot(vec![unread])
        )
        .is_empty());
    }

    /// @test A snapshot file whose every value is a number loads with each
    /// value; one holding nulls, or missing a field, loads them as None.
    #[test]
    fn snapshot_files_with_numbers_and_with_nulls_load() {
        let dir = tempfile::tempdir().expect("tempdir");
        let numbers = dir.path().join("numbers.json");
        std::fs::write(
            &numbers,
            r#"{"timestamp": "2026-03-21T12:00:00-0500", "devices": [{"index": 0,
            "name": "G", "temperature_c": 50.0, "power_draw_w": 45.0, "power_limit_w": 80.0,
            "clock_graphics_mhz": 1680.0, "clock_mem_mhz": 7001.0,
            "clock_max_graphics_mhz": 3105.0, "memory_used_mib": 15.0,
            "memory_total_mib": 16376.0, "gpu_utilization_pct": 0.0,
            "memory_utilization_pct": 0.0, "throttle_reasons": "0x0000000000000001",
            "pstate": "P8"}]}"#,
        )
        .expect("write");
        let loaded = load_snapshot(&numbers).expect("loads");
        let d = &loaded.devices[0];
        assert_eq!((d.temperature_c, d.power_draw_w), (Some(50.0), Some(45.0)));
        assert_eq!(d.throttle_reasons.as_deref(), Some("0x0000000000000001"));
        let nulls = dir.path().join("nulls.json");
        std::fs::write(
            &nulls,
            r#"{"timestamp": "t", "devices": [{"index": 0, "name": "G",
            "temperature_c": null, "power_draw_w": null, "throttle_reasons": null,
            "pstate": "P8"}]}"#,
        )
        .expect("write");
        let loaded = load_snapshot(&nulls).expect("loads");
        let d = &loaded.devices[0];
        assert_eq!(
            (
                d.temperature_c,
                d.power_limit_w,
                d.throttle_reasons.as_deref()
            ),
            (None, None, None)
        );
    }

    /// @test diff_float ignores negligible changes.
    #[test]
    fn diff_float_ignores_tiny() {
        let mut diffs = Vec::new();
        diff_float(&mut diffs, 0, "test", 100.0, 100.005, 5.0);
        assert!(diffs.is_empty());
    }
}
