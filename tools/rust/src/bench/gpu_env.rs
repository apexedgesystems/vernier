//! GPU environment validation: device discovery, driver/toolkit checks,
//! clock state, and profiler availability.
//!
//! All checks shell out to `nvidia-smi` and toolkit CLIs rather than linking
//! against CUDA libraries, so the binary works on any machine -- checks simply
//! report "not found" when the tools are absent.

use std::process::Command;

use anstream::println;

use super::gpu_topo::{nvidia_smi_topo_matrix, TopoMatrix};
use super::{find_in_path, CheckResult, CheckStatus};

/* ----------------------------- API ----------------------------- */

/// Run all GPU environment checks. Returns a list of results.
pub fn run_checks() -> Vec<CheckResult> {
    let mut results = vec![
        check_nvidia_smi(),
        check_nvidia_driver(),
        check_cuda_toolkit(),
        check_nsys_trace_compat(),
    ];
    results.extend(check_gpu_devices());
    results.push(check_persistence_mode());
    results.push(check_clock_state());
    results.push(check_ecc_mode());
    results.push(check_power_state());
    results.push(check_thermal_state());
    results.push(check_nsight(
        "Nsight Systems",
        "nsys",
        "GPU timeline profiling",
    ));
    results.push(check_nsight(
        "Nsight Compute",
        "ncu",
        "kernel-level profiling",
    ));
    results.extend(check_p2p_access());

    results
}

/// Print GPU validation results with colored output.
pub fn print_results(results: &[CheckResult]) {
    println!();
    println!("=== GPU Environment Check ===");
    println!();

    let mut pass_count = 0;
    let mut warn_count = 0;
    let mut fail_count = 0;

    for r in results {
        let (tag, color) = match r.status {
            CheckStatus::Ok => {
                pass_count += 1;
                ("OK", "\x1b[92m")
            }
            CheckStatus::Warn => {
                warn_count += 1;
                ("WARN", "\x1b[93m")
            }
            CheckStatus::Fail => {
                fail_count += 1;
                ("FAIL", "\x1b[91m")
            }
        };
        println!("  {color}[{tag:>4}]\x1b[0m {:<30} {}", r.label, r.detail);
    }

    println!();
    println!("  ---");
    println!(
        "  {} passed, {} warnings, {} failures",
        pass_count, warn_count, fail_count
    );

    if fail_count > 0 {
        println!();
        println!("  GPU environment has issues that will prevent GPU benchmarking.");
    } else if warn_count > 0 {
        println!();
        println!("  GPU environment is mostly ready. Address warnings for reproducible results.");
    } else {
        println!();
        println!("  GPU environment is ready for benchmarking.");
    }
    println!();
}

/// Returns true if any check failed.
pub fn has_failures(results: &[CheckResult]) -> bool {
    results.iter().any(|r| r.status == CheckStatus::Fail)
}

/* ----------------------------- Helpers ----------------------------- */

/// Run nvidia-smi with a query and return trimmed stdout, or None on failure.
fn smi_query(query: &str) -> Option<String> {
    let output = Command::new("nvidia-smi")
        .args(["--query-gpu", query, "--format=csv,noheader,nounits"])
        .output()
        .ok()?;

    if !output.status.success() {
        return None;
    }

    let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if text.is_empty() {
        None
    } else {
        Some(text)
    }
}

/// Run nvidia-smi with a query and return per-GPU lines.
fn smi_query_lines(query: &str) -> Vec<String> {
    smi_query(query)
        .map(|s| s.lines().map(|l| l.trim().to_string()).collect())
        .unwrap_or_default()
}

/// Run a command and capture its stdout.
fn cmd_stdout(program: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(program).args(args).output().ok()?;

    if !output.status.success() {
        return None;
    }

    let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if text.is_empty() {
        None
    } else {
        Some(text)
    }
}

/* ----------------------------- Individual Checks ----------------------------- */

fn check_nvidia_smi() -> CheckResult {
    match find_in_path("nvidia-smi") {
        Some(path) => {
            // Verify it actually runs
            match Command::new("nvidia-smi").arg("--version").output() {
                Ok(output) if output.status.success() => CheckResult {
                    label: "nvidia-smi".into(),
                    status: CheckStatus::Ok,
                    detail: format!("found at {}", path.display()),
                },
                _ => CheckResult {
                    label: "nvidia-smi".into(),
                    status: CheckStatus::Fail,
                    detail: format!("found at {} but failed to execute", path.display()),
                },
            }
        }
        None => CheckResult {
            label: "nvidia-smi".into(),
            status: CheckStatus::Fail,
            detail: "not found in PATH; install NVIDIA driver".into(),
        },
    }
}

fn check_nvidia_driver() -> CheckResult {
    match smi_query("driver_version") {
        Some(version) => CheckResult {
            label: "NVIDIA driver".into(),
            status: CheckStatus::Ok,
            detail: format!("version {version}"),
        },
        None => CheckResult {
            label: "NVIDIA driver".into(),
            status: CheckStatus::Fail,
            detail: "cannot query driver version; is nvidia-smi working?".into(),
        },
    }
}

fn check_cuda_toolkit() -> CheckResult {
    // Check nvcc first (CUDA toolkit compiler)
    if let Some(out) = cmd_stdout("nvcc", &["--version"]) {
        // Parse version from output like "Cuda compilation tools, release 12.8, V12.8.89"
        if let Some(line) = out.lines().find(|l| l.contains("release")) {
            return CheckResult {
                label: "CUDA toolkit".into(),
                status: CheckStatus::Ok,
                detail: line.trim().to_string(),
            };
        }
        return CheckResult {
            label: "CUDA toolkit".into(),
            status: CheckStatus::Ok,
            detail: "nvcc found".into(),
        };
    }

    // Fall back to nvidia-smi banner output which contains "CUDA Version: X.Y"
    if let Some(banner) = cmd_stdout("nvidia-smi", &[]) {
        if let Some(cuda_ver) = banner.lines().find_map(|l| l.split("CUDA Version:").nth(1)) {
            let version = cuda_ver
                .trim()
                .trim_end_matches(|c: char| !c.is_ascii_digit() && c != '.');
            return CheckResult {
                label: "CUDA toolkit".into(),
                status: CheckStatus::Warn,
                detail: format!(
                    "nvcc not found; driver supports CUDA {version}. Install CUDA toolkit for compilation"
                ),
            };
        }
    }

    CheckResult {
        label: "CUDA toolkit".into(),
        status: CheckStatus::Fail,
        detail: "neither nvcc nor CUDA-capable driver found".into(),
    }
}

fn check_gpu_devices() -> Vec<CheckResult> {
    let names = smi_query_lines("name");
    let memories = smi_query_lines("memory.total");
    let computes = smi_query_lines("compute_cap");

    if names.is_empty() {
        return vec![CheckResult {
            label: "GPU devices".into(),
            status: CheckStatus::Fail,
            detail: "no GPU devices detected".into(),
        }];
    }

    let mut results = Vec::new();
    results.push(CheckResult {
        label: "GPU devices".into(),
        status: CheckStatus::Ok,
        detail: format!("{} device(s) detected", names.len()),
    });

    for (i, name) in names.iter().enumerate() {
        let mem = memories
            .get(i)
            .map(|m| format!("{m} MiB"))
            .unwrap_or_default();
        let cc = computes
            .get(i)
            .map(|c| format!("SM {c}"))
            .unwrap_or_default();

        let parts: Vec<&str> = [name.as_str(), mem.as_str(), cc.as_str()]
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect();

        results.push(CheckResult {
            label: format!("  GPU {i}"),
            status: CheckStatus::Ok,
            detail: parts.join(", "),
        });
    }

    results
}

fn check_persistence_mode() -> CheckResult {
    match smi_query("persistence_mode") {
        Some(mode) => {
            let lines: Vec<&str> = mode.lines().collect();
            let all_enabled = lines
                .iter()
                .all(|l| l.trim().eq_ignore_ascii_case("enabled"));

            if all_enabled {
                CheckResult {
                    label: "persistence mode".into(),
                    status: CheckStatus::Ok,
                    detail: "enabled (GPU stays initialized between runs)".into(),
                }
            } else {
                CheckResult {
                    label: "persistence mode".into(),
                    status: CheckStatus::Warn,
                    detail: "disabled; run 'sudo nvidia-smi -pm 1' to avoid cold-start overhead"
                        .into(),
                }
            }
        }
        None => CheckResult {
            label: "persistence mode".into(),
            status: CheckStatus::Warn,
            detail: "cannot query persistence mode".into(),
        },
    }
}

fn check_clock_state() -> CheckResult {
    let graphics = smi_query_lines("clocks.current.graphics");
    let max_graphics = smi_query_lines("clocks.max.graphics");

    if graphics.is_empty() || max_graphics.is_empty() {
        return CheckResult {
            label: "GPU clocks".into(),
            status: CheckStatus::Warn,
            detail: "cannot query clock speeds".into(),
        };
    }

    // Check first GPU (primary benchmark target)
    let current: f64 = graphics[0].parse().unwrap_or(0.0);
    let max: f64 = max_graphics[0].parse().unwrap_or(0.0);

    if max > 0.0 && current > 0.0 {
        let ratio = current / max;
        if ratio > 0.95 {
            CheckResult {
                label: "GPU clocks".into(),
                status: CheckStatus::Ok,
                detail: format!("{current:.0}/{max:.0} MHz (at max)"),
            }
        } else if ratio > 0.5 {
            CheckResult {
                label: "GPU clocks".into(),
                status: CheckStatus::Warn,
                detail: format!(
                    "{current:.0}/{max:.0} MHz; clocks not locked. \
                     Lock with 'sudo nvidia-smi -lgc {max:.0},{max:.0}' for stable benchmarks"
                ),
            }
        } else {
            CheckResult {
                label: "GPU clocks".into(),
                status: CheckStatus::Warn,
                detail: format!(
                    "{current:.0}/{max:.0} MHz (idle). \
                     Clocks will boost under load but may cause variance"
                ),
            }
        }
    } else {
        CheckResult {
            label: "GPU clocks".into(),
            status: CheckStatus::Warn,
            detail: format!("current={current:.0} MHz, max={max:.0} MHz"),
        }
    }
}

fn check_ecc_mode() -> CheckResult {
    match smi_query("ecc.mode.current") {
        Some(mode) => {
            let first = mode.lines().next().unwrap_or("").trim();
            if first.eq_ignore_ascii_case("enabled") {
                CheckResult {
                    label: "ECC memory".into(),
                    status: CheckStatus::Warn,
                    detail: "enabled (reduces memory bandwidth ~6%; disable for max throughput benchmarks)".into(),
                }
            } else if first.eq_ignore_ascii_case("disabled") {
                CheckResult {
                    label: "ECC memory".into(),
                    status: CheckStatus::Ok,
                    detail: "disabled (max memory bandwidth available)".into(),
                }
            } else if first.contains("[N/A]") || first.eq_ignore_ascii_case("n/a") {
                CheckResult {
                    label: "ECC memory".into(),
                    status: CheckStatus::Ok,
                    detail: "not applicable (consumer GPU)".into(),
                }
            } else {
                CheckResult {
                    label: "ECC memory".into(),
                    status: CheckStatus::Ok,
                    detail: format!("mode: {first}"),
                }
            }
        }
        None => CheckResult {
            label: "ECC memory".into(),
            status: CheckStatus::Ok,
            detail: "not supported on this GPU".into(),
        },
    }
}

fn check_power_state() -> CheckResult {
    let draw = smi_query_lines("power.draw");

    if draw.is_empty() {
        return CheckResult {
            label: "power state".into(),
            status: CheckStatus::Warn,
            detail: "cannot query power draw".into(),
        };
    }

    let current: f64 = draw[0].parse().unwrap_or(0.0);

    // Try power.limit first, fall back to power.default_limit, then power.max_limit
    let limit = smi_query_lines("power.limit");
    let default_limit = smi_query_lines("power.default_limit");
    let max_limit = smi_query_lines("power.max_limit");

    let max: f64 = limit
        .first()
        .and_then(|s| s.parse().ok())
        .or_else(|| default_limit.first().and_then(|s| s.parse().ok()))
        .or_else(|| max_limit.first().and_then(|s| s.parse().ok()))
        .unwrap_or(0.0);

    if max > 0.0 && current > 0.0 {
        let headroom = ((max - current) / max) * 100.0;
        if headroom < 5.0 {
            CheckResult {
                label: "power state".into(),
                status: CheckStatus::Warn,
                detail: format!(
                    "{current:.1}/{max:.1} W (near limit; may throttle under sustained load)"
                ),
            }
        } else {
            CheckResult {
                label: "power state".into(),
                status: CheckStatus::Ok,
                detail: format!("{current:.1}/{max:.1} W ({headroom:.0}% headroom)"),
            }
        }
    } else {
        CheckResult {
            label: "power state".into(),
            status: CheckStatus::Warn,
            detail: format!("draw={current:.1} W, limit={max:.1} W"),
        }
    }
}

fn check_thermal_state() -> CheckResult {
    let temps = smi_query_lines("temperature.gpu");
    let tlimit = smi_query_lines("temperature.gpu.tlimit");

    if temps.is_empty() {
        return CheckResult {
            label: "thermal state".into(),
            status: CheckStatus::Warn,
            detail: "cannot query GPU temperature".into(),
        };
    }

    let current: f64 = temps[0].parse().unwrap_or(0.0);

    // temperature.gpu.tlimit is the delta (degrees of headroom to throttle point),
    // NOT the absolute threshold. If available, margin = tlimit value directly.
    // Otherwise fall back to a conservative 83C default threshold.
    let margin: f64 = tlimit
        .first()
        .and_then(|s| s.parse().ok())
        .unwrap_or(83.0 - current);

    let threshold = current + margin;

    if margin > 20.0 {
        CheckResult {
            label: "thermal state".into(),
            status: CheckStatus::Ok,
            detail: format!("{current:.0}C (throttle at {threshold:.0}C, {margin:.0}C headroom)"),
        }
    } else if margin > 5.0 {
        CheckResult {
            label: "thermal state".into(),
            status: CheckStatus::Warn,
            detail: format!(
                "{current:.0}C (throttle at {threshold:.0}C, only {margin:.0}C headroom; \
                 sustained benchmarks may throttle)"
            ),
        }
    } else {
        CheckResult {
            label: "thermal state".into(),
            status: CheckStatus::Warn,
            detail: format!(
                "{current:.0}C (throttle at {threshold:.0}C; GPU is hot, \
                 results will be unreliable)"
            ),
        }
    }
}

/// The Nsight tool @p program, shown as @p label: its version, or that it is
/// not there, or does not run, and so gives no @p purpose.
fn check_nsight(label: &str, program: &str, purpose: &str) -> CheckResult {
    let version = cmd_stdout(program, &["--version"]);
    let (status, detail) = match (&version, find_in_path(program)) {
        (Some(out), _) => {
            let line = out.lines().find(|l| l.to_lowercase().contains("version"));
            (CheckStatus::Ok, line.unwrap_or(out).trim().to_string())
        }
        (None, Some(path)) => (
            CheckStatus::Warn,
            format!("{} does not run: its --version failed", path.display()),
        ),
        (None, None) => (
            CheckStatus::Warn,
            format!("{program} not found; install CUDA toolkit for {purpose}"),
        ),
    };
    CheckResult {
        label: label.into(),
        status,
        detail,
    }
}

fn check_p2p_access() -> Vec<CheckResult> {
    let names = smi_query_lines("name");

    // P2P only relevant for multi-GPU
    if names.len() < 2 {
        return vec![];
    }

    let (status, detail) = match nvidia_smi_topo_matrix() {
        Ok(matrix) => (CheckStatus::Ok, p2p_detail(&matrix)),
        Err(_) => (CheckStatus::Warn, "cannot query GPU topology"),
    };
    vec![CheckResult {
        label: "P2P topology".into(),
        status,
        detail: detail.into(),
    }]
}

/// The link between the GPUs of @p matrix, which does not say whether one can
/// reach the other's memory.
fn p2p_detail(matrix: &TopoMatrix) -> &'static str {
    if matrix.has_link(&["NV"]) {
        "NVLink between GPUs; peer access was not checked"
    } else if matrix.has_link(&["PIX", "PXB", "PHB"]) {
        "PCIe between GPUs, no NVLink; peer access was not checked"
    } else {
        "P2P topology queried; check 'nvidia-smi topo -m' for details"
    }
}

/// Parse a CUDA `major.minor` from strings like "release 13.1, V13.1.115",
/// "CUDA Version: 13.0", or "13.1" (the patch component, if any, is ignored).
fn parse_cuda_version(text: &str) -> Option<(u32, u32)> {
    for token in text.split(|c: char| !(c.is_ascii_digit() || c == '.')) {
        let mut parts = token.split('.');
        if let (Some(major), Some(minor)) = (parts.next(), parts.next()) {
            if let (Ok(major), Ok(minor)) = (major.parse::<u32>(), minor.parse::<u32>()) {
                return Some((major, minor));
            }
        }
    }
    None
}

/// Compare the local CUDA toolkit (nvcc) against the CUDA version the driver
/// provides (nvidia-smi): a toolkit ahead of the driver can leave an nsys
/// report without CUDA activity. Neither version says which toolkit built a
/// benchmark, and nothing is traced.
fn check_nsys_trace_compat() -> CheckResult {
    let toolkit = cmd_stdout("nvcc", &["--version"])
        .and_then(|out| {
            out.lines()
                .find(|l| l.contains("release"))
                .map(str::to_string)
        })
        .and_then(|line| parse_cuda_version(&line));

    let driver = cmd_stdout("nvidia-smi", &[])
        .and_then(|banner| {
            banner
                .lines()
                .find_map(|l| l.split("CUDA Version:").nth(1).map(str::to_string))
        })
        .and_then(|s| parse_cuda_version(&s));

    nsys_trace_compat(toolkit, driver)
}

/// The row for a CUDA toolkit and a driver's CUDA, each (major, minor), or
/// None where it could not be read.
fn nsys_trace_compat(toolkit: Option<(u32, u32)>, driver: Option<(u32, u32)>) -> CheckResult {
    let label = "nsys trace compatibility".to_string();
    match (toolkit, driver) {
        (Some(t), Some(d)) if t > d => CheckResult {
            label,
            status: CheckStatus::Warn,
            detail: format!(
                "CUDA toolkit {}.{} is newer than the driver's CUDA {}.{}: an nsys report may \
                 hold no CUDA activity; no trace was tried (see \"GPU-side backends\" in \
                 GPU_GUIDE.md)",
                t.0, t.1, d.0, d.1
            ),
        },
        (Some(t), Some(d)) => CheckResult {
            label,
            status: CheckStatus::Ok,
            detail: format!(
                "CUDA toolkit {}.{} is no newer than the driver's CUDA {}.{}; no trace was tried",
                t.0, t.1, d.0, d.1
            ),
        },
        (None, _) => CheckResult {
            label,
            status: CheckStatus::Ok,
            detail: "no local CUDA toolkit (nvcc); toolkit/driver skew check not applicable".into(),
        },
        (Some(_), None) => CheckResult {
            label,
            status: CheckStatus::Warn,
            detail: "cannot read the driver's CUDA version from nvidia-smi to compare".into(),
        },
    }
}

/* ----------------------------- Tests ----------------------------- */

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::gpu_topo::parse_topo_matrix;

    /// @test CUDA version strings parse to (major, minor), patch ignored.
    #[test]
    fn parse_cuda_version_forms() {
        assert_eq!(
            parse_cuda_version("Cuda compilation tools, release 13.1, V13.1.115"),
            Some((13, 1))
        );
        assert_eq!(parse_cuda_version("CUDA Version: 13.0"), Some((13, 0)));
        assert_eq!(parse_cuda_version("13.2"), Some((13, 2)));
        assert_eq!(parse_cuda_version("no version here"), None);
    }

    /// @test A toolkit newer than the driver's CUDA is a warning, as is a driver
    /// whose CUDA cannot be read; an older or equal one, or none, is OK. The
    /// two versions are all the row says it knows: no trace was tried.
    #[test]
    fn a_toolkit_newer_than_the_driver_is_a_warning() {
        let (warn, ok) = (CheckStatus::Warn, CheckStatus::Ok);
        for (toolkit, driver, status, says) in [
            (Some((13, 1)), Some((13, 0)), warn, "no trace was tried"),
            (Some((13, 0)), Some((13, 0)), ok, "no trace was tried"),
            (Some((12, 9)), Some((13, 0)), ok, "no trace was tried"),
            (Some((13, 0)), None, warn, "cannot read the driver's"),
            (None, Some((13, 0)), ok, "no local CUDA toolkit"),
        ] {
            let row = nsys_trace_compat(toolkit, driver);
            assert_eq!(row.status, status, "{toolkit:?} on {driver:?}");
            assert!(row.detail.contains(says), "{}", row.detail);
        }
    }

    /// @test An Nsight tool that is on PATH and does not run is a warning
    /// that says so (`false --version` exits 1).
    #[test]
    fn an_nsight_tool_that_does_not_run_is_a_warning() {
        let row = check_nsight("Nsight Systems", "false", "profiling");
        assert_eq!(row.status, CheckStatus::Warn, "{}", row.detail);
        assert!(row.detail.contains("does not run"), "{}", row.detail);
    }

    /// @test cmd_stdout returns None for nonexistent commands.
    #[test]
    fn cmd_stdout_missing_program() {
        assert!(cmd_stdout("__nonexistent_program_vernier__", &["--version"]).is_none());
    }

    /// @test has_failures detects failures correctly.
    #[test]
    fn has_failures_logic() {
        let ok_only = vec![CheckResult {
            label: "test".into(),
            status: CheckStatus::Ok,
            detail: "ok".into(),
        }];
        assert!(!has_failures(&ok_only));

        let with_fail = vec![
            CheckResult {
                label: "a".into(),
                status: CheckStatus::Ok,
                detail: "ok".into(),
            },
            CheckResult {
                label: "b".into(),
                status: CheckStatus::Fail,
                detail: "bad".into(),
            },
        ];
        assert!(has_failures(&with_fail));
    }

    /// @test The P2P row names the link between the GPUs, not one the legend
    /// under the matrix names, which holds every kind.
    #[test]
    fn p2p_detail_reads_the_links_not_the_legend() {
        for (link, detail) in [
            ("NV2", "NVLink between GPUs; peer access was not checked"),
            (
                "PHB",
                "PCIe between GPUs, no NVLink; peer access was not checked",
            ),
        ] {
            let topo = format!(
                "\tGPU0\tGPU1\tCPU Affinity\n\
                 GPU0\t X \t{link}\t0-21\n\
                 GPU1\t{link}\t X \t0-21\n\n\
                 Legend:\n\n  PHB  = Connection traversing PCIe\n  NV#  = Connection traversing NVLinks\n"
            );
            let matrix = parse_topo_matrix(&topo).expect("a matrix");
            assert_eq!(p2p_detail(&matrix), detail, "{link}");
        }
    }
}
