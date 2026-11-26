//! GPU/CPU affinity mapper.
//!
//! `nvidia-smi topo -m` reports the PCIe/NVLink interconnect between every
//! pair of GPUs and the kernel-reported CPU affinity for each GPU. Each PCIe
//! device also exposes its NUMA node at `/sys/bus/pci/devices/<bdf>/numa_node`,
//! and `/sys/devices/system/node/nodeN/cpulist` enumerates the CPUs in that
//! node. Cross-referencing the three produces a precise "for benchmarks on
//! GPU i, pin host threads to cores X-Y" recommendation.
//!
//! All discovery shells out to nvidia-smi + reads /sys; no CUDA link.
//! When the inputs are unavailable (no GPU, /sys masked), a single Warn
//! entry is emitted explaining what was missing.
//!
//! Output:
//!  - `print_results` -- ANSI-colored table for terminals
//!  - `print_results_json` -- machine-readable for CI

use std::fs;
use std::path::Path;
use std::process::Command;

use serde::Serialize;

/* ----------------------------- Constants ----------------------------- */

/// The sysfs tree discovery reads a device's NUMA node and a node's CPUs in.
const SYSFS: &str = "/sys";

/// `recommended_cpu_source` when the CPUs are those of the device's NUMA
/// node in sysfs.
const FROM_NUMA_NODE: &str = "numa_node";

/// `recommended_cpu_source` when the CPUs are the CPU Affinity cell of
/// `nvidia-smi topo -m`, taken where the device has no NUMA node.
const FROM_CPU_AFFINITY: &str = "cpu_affinity";

/* ----------------------------- Types ----------------------------- */

/// Per-GPU topology and CPU-affinity recommendation row.
///
/// Captures everything `bench gpu-topo` needs to recommend a CPU pin
/// list for a given device: PCI / NUMA placement, the affinity mask
/// reported by `nvidia-smi topo -m`, and peer-to-peer links to other
/// GPUs on the host.
#[derive(Debug, Clone, Serialize)]
pub struct GpuTopology {
    pub gpu_index: u32,
    pub gpu_name: String,
    pub pci_bus_id: String,
    pub numa_node: Option<i32>,
    pub cpu_affinity_raw: Option<String>, // "0-15,128-143" style from nvidia-smi topo -m
    pub recommended_cpu_list: Option<String>,
    /// Where `recommended_cpu_list` comes from: `numa_node`, the CPUs of the
    /// device's NUMA node (`/sys/devices/system/node/nodeN/cpulist`), or
    /// `cpu_affinity`, the CPU Affinity cell of `nvidia-smi topo -m`, taken
    /// where the device has no NUMA node (-1). None when there is no list.
    pub recommended_cpu_source: Option<&'static str>,
    pub peers: Vec<PeerLink>,
}

/// Where a GPU sits and the CPUs recommended for it (`placement`).
#[derive(Debug, PartialEq, Eq)]
struct Placement {
    numa_node: Option<i32>,
    cpus: Option<String>,
    source: Option<&'static str>,
}

/// One entry in `GpuTopology::peers` -- the link to another GPU on the host.
#[derive(Debug, Clone, Serialize)]
pub struct PeerLink {
    pub peer_index: u32,
    pub link_type: String, // "NV1", "PIX", "SYS", etc. -- nvidia-smi notation
}

/// Whole-host topology report returned by `discover()`.
///
/// `warnings` accumulates non-fatal diagnostics (missing nvidia-smi,
/// PCI sysfs paths that didn't resolve) so callers can surface them
/// without crashing.
#[derive(Debug, Clone, Serialize)]
pub struct TopologyReport {
    pub gpus: Vec<GpuTopology>,
    pub warnings: Vec<String>,
}

/* ----------------------------- API ----------------------------- */

/// Discover GPU topology and CPU affinity recommendations.
pub fn discover() -> TopologyReport {
    let mut warnings = Vec::new();

    let bus_ids = match nvidia_smi_bus_ids() {
        Some(ids) if !ids.is_empty() => ids,
        Some(_) => {
            warnings.push("nvidia-smi reports zero GPUs; recommendations limited.".to_string());
            Vec::new()
        }
        None => {
            warnings.push("nvidia-smi unavailable or failed; recommendations limited.".to_string());
            return TopologyReport {
                gpus: Vec::new(),
                warnings,
            };
        }
    };

    let topo_matrix = nvidia_smi_topo_matrix();
    if topo_matrix.is_none() {
        warnings.push("nvidia-smi topo -m failed; peer-link annotations omitted.".to_string());
    }

    let gpus = bus_ids
        .iter()
        .enumerate()
        .map(|(i, bus)| {
            let idx = i as u32;
            let (affinity, peers) = topo_matrix
                .as_ref()
                .map(|m| (m.cpu_affinity_for(idx), m.peers_for(idx)))
                .unwrap_or((None, Vec::new()));
            let placed = placement(Path::new(SYSFS), bus, affinity.as_deref());
            GpuTopology {
                gpu_index: idx,
                gpu_name: nvidia_smi_name(idx).unwrap_or_else(|| "?".into()),
                pci_bus_id: bus.clone(),
                numa_node: placed.numa_node,
                cpu_affinity_raw: affinity,
                recommended_cpu_list: placed.cpus,
                recommended_cpu_source: placed.source,
                peers,
            }
        })
        .collect();

    TopologyReport { gpus, warnings }
}

/// Render the report as a human-readable table.
pub fn print_results(report: &TopologyReport) {
    println!();
    println!("=== GPU / CPU Affinity Topology ===");
    println!();

    if report.gpus.is_empty() {
        for w in &report.warnings {
            println!("  \x1b[93m[WARN]\x1b[0m {w}");
        }
        return;
    }

    println!(
        "  {:<4} {:<28} {:<14} {:<6} {:<18} Recommended CPUs",
        "GPU", "Name", "Bus ID", "NUMA", "Affinity (nv-smi)"
    );
    println!("  {}", "-".repeat(98));
    for g in &report.gpus {
        let numa = g
            .numa_node
            .map(|n| n.to_string())
            .unwrap_or_else(|| "-".into());
        let aff = g.cpu_affinity_raw.clone().unwrap_or_else(|| "-".into());
        let rec = g.recommended_cpu_list.clone().unwrap_or_else(|| "-".into());
        println!(
            "  {:<4} {:<28} {:<14} {:<6} {:<18} {}",
            g.gpu_index,
            truncate(&g.gpu_name, 28),
            truncate(&g.pci_bus_id, 14),
            numa,
            truncate(&aff, 18),
            rec,
        );
    }

    let any_peers = report.gpus.iter().any(|g| !g.peers.is_empty());
    if any_peers {
        println!();
        println!("  Peer links:");
        for g in &report.gpus {
            if g.peers.is_empty() {
                continue;
            }
            let summary = g
                .peers
                .iter()
                .map(|p| format!("GPU{}={}", p.peer_index, p.link_type))
                .collect::<Vec<_>>()
                .join("  ");
            println!("    GPU{}: {}", g.gpu_index, summary);
        }
    }

    if !report.warnings.is_empty() {
        println!();
        for w in &report.warnings {
            println!("  \x1b[93m[WARN]\x1b[0m {w}");
        }
    }
    println!();
    println!(
        "  Tip: pin worker threads to a NUMA-affine CPU range when running\n        \
         per-GPU workloads, e.g. `taskset -c <recommended-cpus> ./your_test`."
    );
    println!();
}

/// Machine-readable JSON output.
pub fn print_results_json(report: &TopologyReport) {
    match serde_json::to_string_pretty(report) {
        Ok(s) => println!("{s}"),
        Err(e) => lossy_eprintln!("(failed to serialize topology: {e})"),
    }
}

/* ----------------------------- Discovery helpers ----------------------------- */

fn nvidia_smi_bus_ids() -> Option<Vec<String>> {
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=pci.bus_id", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    Some(
        text.lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect(),
    )
}

fn nvidia_smi_name(idx: u32) -> Option<String> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name",
            "--format=csv,noheader",
            "-i",
            &idx.to_string(),
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// Parse the GPUs * GPUs matrix from `nvidia-smi topo -m`. Each row also has
/// a "CPU Affinity" column (and on newer drivers, "NUMA Affinity").
struct TopoMatrix {
    gpus: usize,
    rows: Vec<Vec<String>>, // peer link table cells
    cpu_affinity: Vec<String>,
}

impl TopoMatrix {
    fn cpu_affinity_for(&self, gpu: u32) -> Option<String> {
        self.cpu_affinity.get(gpu as usize).cloned()
    }
    fn peers_for(&self, gpu: u32) -> Vec<PeerLink> {
        let i = gpu as usize;
        if i >= self.gpus {
            return Vec::new();
        }
        self.rows[i]
            .iter()
            .enumerate()
            .filter_map(|(j, cell)| {
                if j == i || cell == "X" || cell.is_empty() {
                    None
                } else {
                    Some(PeerLink {
                        peer_index: j as u32,
                        link_type: cell.clone(),
                    })
                }
            })
            .collect()
    }
}

fn nvidia_smi_topo_matrix() -> Option<TopoMatrix> {
    let out = Command::new("nvidia-smi")
        .args(["topo", "-m"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    parse_topo_matrix(&text)
}

fn parse_topo_matrix(text: &str) -> Option<TopoMatrix> {
    // Format (example):
    //         GPU0    GPU1    CPU Affinity    NUMA Affinity
    //   GPU0  X       NV1     0-15            0
    //   GPU1  NV1     X       16-31           1
    //   ...
    // Lines beyond the GPU rows describe NICs etc.; we ignore them.
    let mut lines = text.lines();
    let header = lines.find(|l| l.contains("GPU0"))?;
    let columns: Vec<&str> = header.split_whitespace().collect();
    let gpu_count = columns.iter().take_while(|c| c.starts_with("GPU")).count();
    if gpu_count == 0 {
        return None;
    }
    let aff_col = columns.iter().position(|c| *c == "CPU")?;
    // CPU column is "CPU Affinity"; absolute index is 1 (label) + aff_col
    let mut rows = Vec::with_capacity(gpu_count);
    let mut cpu_affinity = Vec::with_capacity(gpu_count);
    for _ in 0..gpu_count {
        let line = loop {
            match lines.next() {
                Some(l) if l.trim_start().starts_with("GPU") => break l,
                Some(_) => continue,
                None => return None,
            }
        };
        let cells: Vec<&str> = line.split_whitespace().collect();
        if cells.len() < 1 + gpu_count + 1 {
            return None;
        }
        let peer_cells: Vec<String> = cells[1..1 + gpu_count]
            .iter()
            .map(|s| s.to_string())
            .collect();
        rows.push(peer_cells);
        // "CPU Affinity" cell sits at index 1 + gpu_count (the header gpu_count GPUs + name col)
        let aff_cell_idx = 1 + gpu_count;
        cpu_affinity.push(
            cells
                .get(aff_cell_idx)
                .map(|s| s.to_string())
                .unwrap_or_default(),
        );
    }
    let _ = aff_col; // header position retained for future use; we index by structure above
    Some(TopoMatrix {
        gpus: gpu_count,
        rows,
        cpu_affinity,
    })
}

/// Where the GPU nvidia-smi calls @p bus_id sits and the CPUs recommended
/// for it, read from the sysfs tree at @p sysfs: its NUMA node, and that
/// node's CPUs. Where the device has no NUMA node (-1, as on a host of one
/// node), the CPUs are @p affinity, the CPU Affinity cell `nvidia-smi topo
/// -m` gives the GPU, when that cell is a CPU list.
fn placement(sysfs: &Path, bus_id: &str, affinity: Option<&str>) -> Placement {
    let numa_node = read_numa_node(sysfs, bus_id);
    let (cpus, source) = match numa_node {
        Some(-1) => match affinity.filter(|cell| is_cpu_list(cell)) {
            Some(cell) => (Some(cell.to_string()), Some(FROM_CPU_AFFINITY)),
            None => (None, None),
        },
        Some(node) => match read_cpu_list(sysfs, node) {
            Some(list) => (Some(list), Some(FROM_NUMA_NODE)),
            None => (None, None),
        },
        None => (None, None),
    };
    Placement {
        numa_node,
        cpus,
        source,
    }
}

/// The NUMA node sysfs at @p sysfs gives the PCI device nvidia-smi calls
/// @p bus_id: -1 for a device on no node.
fn read_numa_node(sysfs: &Path, bus_id: &str) -> Option<i32> {
    let device = normalize_bus_id(bus_id)?;
    let path = sysfs.join("bus/pci/devices").join(device).join("numa_node");
    let raw = fs::read_to_string(path).ok()?;
    raw.trim().parse::<i32>().ok()
}

/// The name sysfs gives the PCI device nvidia-smi calls @p bus_id.
/// nvidia-smi prints `00000000:3B:00.0`: the domain in eight hexadecimal
/// digits, then the bus, the device and the function, in upper case. sysfs
/// names the device `0000:3b:00.0`: the domain in at least four digits, all
/// in lower case. None when @p bus_id is not of that form.
fn normalize_bus_id(bus_id: &str) -> Option<String> {
    let hex = |field: &str, digits: usize| -> Option<u32> {
        if field.is_empty() || field.len() > digits {
            return None;
        }
        u32::from_str_radix(field, 16).ok()
    };
    let (domain, rest) = bus_id.trim().split_once(':')?;
    let (bus, rest) = rest.split_once(':')?;
    let (device, function) = rest.split_once('.')?;
    let domain = hex(domain, 8)?;
    let bus = hex(bus, 2)?;
    let device = hex(device, 2)?;
    let function = hex(function, 1)?;
    Some(format!("{domain:04x}:{bus:02x}:{device:02x}.{function:x}"))
}

/// The CPUs of NUMA node @p numa, as sysfs at @p sysfs lists them.
fn read_cpu_list(sysfs: &Path, numa: i32) -> Option<String> {
    if numa < 0 {
        return None;
    }
    let path = sysfs.join(format!("devices/system/node/node{numa}/cpulist"));
    fs::read_to_string(path).ok().map(|s| s.trim().to_string())
}

/// Whether @p cell is a CPU list: CPU numbers and ranges of them, joined by
/// commas (`0-15,128-143`), as `taskset -c` takes them. A link type or
/// `N/A` is not.
fn is_cpu_list(cell: &str) -> bool {
    let number = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    !cell.is_empty()
        && cell.split(',').all(|part| match part.split_once('-') {
            Some((first, last)) => number(first) && number(last),
            None => number(part),
        })
}

fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(n.saturating_sub(1)).collect();
        out.push('+');
        out
    }
}

/* ----------------------------- Tests ----------------------------- */

#[cfg(test)]
mod tests {
    use super::*;

    /// A sysfs tree under a temporary folder holding PCI device @p device
    /// on NUMA node @p node, and node @p node's CPUs @p cpus when given.
    fn sysfs_with(device: &str, node: &str, cpus: Option<&str>) -> tempfile::TempDir {
        let root = tempfile::tempdir().expect("tempdir");
        let dir = root.path().join("bus/pci/devices").join(device);
        fs::create_dir_all(&dir).expect("device folder");
        fs::write(dir.join("numa_node"), format!("{node}\n")).expect("numa_node");
        if let Some(cpus) = cpus {
            let node_dir = root.path().join(format!("devices/system/node/node{node}"));
            fs::create_dir_all(&node_dir).expect("node folder");
            fs::write(node_dir.join("cpulist"), format!("{cpus}\n")).expect("cpulist");
        }
        root
    }

    /// @test nvidia-smi's bus id becomes the name sysfs gives the device:
    /// the domain in four digits and every digit in lower case, a domain
    /// other than 0 kept; text of another form gives none.
    #[test]
    fn normalize_bus_id_gives_the_name_sysfs_gives_the_device() {
        for (id, name) in [
            ("00000000:3B:00.0", "0000:3b:00.0"),
            ("00000000:01:00.0", "0000:01:00.0"),
            ("00000001:3B:00.0", "0001:3b:00.0"),
            ("00010000:AF:1F.7", "10000:af:1f.7"),
            ("0000:3b:00.0", "0000:3b:00.0"),
        ] {
            assert_eq!(normalize_bus_id(id).as_deref(), Some(name), "{id}");
        }
        for id in [
            "",
            "N/A",
            "00000000:3B",
            "00000000:3B:00",
            "0000000000:3B:00.0",
        ] {
            assert_eq!(normalize_bus_id(id), None, "{id:?}");
        }
    }

    /// @test A GPU whose bus id nvidia-smi prints in upper case is found in
    /// sysfs by its lower-case name: its NUMA node, and that node's CPUs as
    /// the recommendation, named as the node's.
    #[test]
    fn placement_reads_the_numa_node_of_an_upper_case_bus_id() {
        let sysfs = sysfs_with("0000:3b:00.0", "1", Some("16-31"));
        assert_eq!(
            placement(sysfs.path(), "00000000:3B:00.0", Some("0-63")),
            Placement {
                numa_node: Some(1),
                cpus: Some("16-31".into()),
                source: Some(FROM_NUMA_NODE),
            }
        );
    }

    /// @test Where the device has no NUMA node (-1), the recommendation is
    /// topo -m's CPU Affinity cell, named as the affinity; a cell that is no
    /// CPU list, or none, gives no recommendation.
    #[test]
    fn placement_takes_the_cpu_affinity_where_the_device_has_no_numa_node() {
        let sysfs = sysfs_with("0000:01:00.0", "-1", None);
        let placed = |affinity| placement(sysfs.path(), "00000000:01:00.0", affinity);
        assert_eq!(
            placed(Some("0-15,128-143")),
            Placement {
                numa_node: Some(-1),
                cpus: Some("0-15,128-143".into()),
                source: Some(FROM_CPU_AFFINITY),
            }
        );
        for cell in [
            None,
            Some("PXB"),
            Some("N/A"),
            Some(""),
            Some("0-"),
            Some("1,,2"),
        ] {
            assert_eq!(
                placed(cell),
                Placement {
                    numa_node: Some(-1),
                    cpus: None,
                    source: None,
                },
                "{cell:?}"
            );
        }
    }

    /// @test A device sysfs does not hold, and a node whose CPUs it does not
    /// list, give no recommendation and no source.
    #[test]
    fn placement_without_the_sysfs_entries_recommends_nothing() {
        let sysfs = sysfs_with("0000:01:00.0", "2", None);
        assert_eq!(
            placement(sysfs.path(), "00000000:3B:00.0", Some("0-63")),
            Placement {
                numa_node: None,
                cpus: None,
                source: None,
            }
        );
        assert_eq!(
            placement(sysfs.path(), "00000000:01:00.0", Some("0-63")),
            Placement {
                numa_node: Some(2),
                cpus: None,
                source: None,
            }
        );
    }

    /// @test The JSON names the recommendation's source beside the list, and
    /// gives null for both where there is none.
    #[test]
    fn the_json_names_where_the_recommended_cpus_come_from() {
        let gpu = |cpus: Option<&str>, source| GpuTopology {
            gpu_index: 0,
            gpu_name: "G".into(),
            pci_bus_id: "00000000:01:00.0".into(),
            numa_node: Some(-1),
            cpu_affinity_raw: Some("0-21".into()),
            recommended_cpu_list: cpus.map(str::to_string),
            recommended_cpu_source: source,
            peers: Vec::new(),
        };
        let json = serde_json::to_value(gpu(Some("0-21"), Some(FROM_CPU_AFFINITY))).expect("json");
        assert_eq!(json["recommended_cpu_list"], "0-21");
        assert_eq!(json["recommended_cpu_source"], "cpu_affinity");
        let json = serde_json::to_value(gpu(None, None)).expect("json");
        assert!(json["recommended_cpu_list"].is_null());
        assert!(json["recommended_cpu_source"].is_null());
    }
}
