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

use anstream::println;
use serde::Serialize;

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
    pub recommended_cpu_list: Option<String>, // the node's CPUs, or the affinity on no node
    pub peers: Vec<PeerLink>,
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
    if let Err(why) = &topo_matrix {
        warnings.push(format!(
            "nvidia-smi topo -m {why}; peer-link annotations omitted."
        ));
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
            let (numa_node, recommended_cpu_list) =
                placement(Path::new("/sys"), bus, affinity.as_deref());
            GpuTopology {
                gpu_index: idx,
                gpu_name: nvidia_smi_name(idx).unwrap_or_else(|| "?".into()),
                pci_bus_id: bus.clone(),
                numa_node,
                cpu_affinity_raw: affinity,
                recommended_cpu_list,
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

/// Machine-readable JSON output: the report, and with each GPU's CPU list
/// where that comes from, as `recommended_cpu_source`.
pub fn print_results_json(report: &TopologyReport) {
    let mut json = serde_json::json!(report);
    for (gpu, row) in report.gpus.iter().enumerate() {
        json["gpus"][gpu]["recommended_cpu_source"] =
            cpu_source(row.numa_node, row.recommended_cpu_list.as_deref()).into();
    }
    println!("{json:#}");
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
pub(super) struct TopoMatrix {
    gpus: usize,
    rows: Vec<Vec<String>>, // peer link table cells
    cpu_affinity: Vec<String>,
}

impl TopoMatrix {
    /// Whether a link between two of the GPUs is of one of @p kinds, by its
    /// first letters (`NV` for NVLink: `NV1`, `NV2`, ...).
    pub(super) fn has_link(&self, kinds: &[&str]) -> bool {
        self.rows
            .iter()
            .flatten()
            .any(|cell| kinds.iter().any(|kind| cell.starts_with(kind)))
    }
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

/// The matrix `nvidia-smi topo -m` prints, or why there is none, as words
/// that follow the command's name.
pub(super) fn nvidia_smi_topo_matrix() -> Result<TopoMatrix, &'static str> {
    match Command::new("nvidia-smi").args(["topo", "-m"]).output() {
        Ok(out) if out.status.success() => parse_topo_matrix(&String::from_utf8_lossy(&out.stdout))
            .ok_or("printed no matrix bench can read"),
        _ => Err("failed"),
    }
}

pub(super) fn parse_topo_matrix(text: &str) -> Option<TopoMatrix> {
    // Format (example), the cells separated by tabs, some of them empty, and
    // the header underlined by terminal escapes, into a pipe as well:
    //         GPU0    GPU1    NIC0    CPU Affinity    NUMA Affinity
    //   GPU0  X       NV1     PXB     0-15            0
    //   GPU1  NV1     X       SYS     16-31           1
    //   ...
    // Lines beyond the GPU rows describe NICs etc.; we ignore them.
    let text = text.replace("\x1b[4m", "").replace("\x1b[0m", "");
    let mut lines = text
        .lines()
        .map(|line| line.split('\t').map(str::trim).collect::<Vec<_>>());
    let header = lines.find(|cells| cells.get(1) == Some(&"GPU0"))?;
    let gpu_count = header[1..]
        .iter()
        .take_while(|cell| cell.starts_with("GPU"))
        .count();
    let aff_col = header.iter().position(|cell| *cell == "CPU Affinity")?;
    let mut rows = Vec::with_capacity(gpu_count);
    let mut cpu_affinity = Vec::with_capacity(gpu_count);
    for _ in 0..gpu_count {
        let cells = lines.find(|cells| cells[0].starts_with("GPU"))?;
        let peers = cells.get(1..1 + gpu_count)?;
        rows.push(peers.iter().map(|cell| cell.to_string()).collect());
        cpu_affinity.push(cells.get(aff_col)?.to_string());
    }
    Some(TopoMatrix {
        gpus: gpu_count,
        rows,
        cpu_affinity,
    })
}

/// The NUMA node @p sysfs gives the GPU nvidia-smi calls @p bus_id, and the
/// CPUs recommended for it: the node's or, on no node (-1, as on a host of
/// one node), @p affinity, the matrix's cell for the GPU, when that is a CPU
/// list.
fn placement(sysfs: &Path, bus_id: &str, affinity: Option<&str>) -> (Option<i32>, Option<String>) {
    let node = read_numa_node(sysfs, bus_id);
    let cpus = match node {
        Some(-1) => affinity
            .filter(|cell| is_cpu_list(cell))
            .map(str::to_string),
        Some(node) => read_cpu_list(sysfs, node),
        None => None,
    };
    (node, cpus)
}

/// Where `placement` took @p list from, None without a list.
fn cpu_source(node: Option<i32>, list: Option<&str>) -> Option<&'static str> {
    list.map(|_| match node {
        Some(-1) => "cpu_affinity",
        _ => "numa_node",
    })
}

fn read_numa_node(sysfs: &Path, bus_id: &str) -> Option<i32> {
    let device = normalize_bus_id(bus_id)?;
    let path = sysfs.join("bus/pci/devices").join(device).join("numa_node");
    let raw = fs::read_to_string(path).ok()?;
    raw.trim().parse::<i32>().ok()
}

/// nvidia-smi: "00000000:3B:00.0"; sysfs: "0000:3b:00.0", the domain in at
/// least four digits and all of it in lower case.
fn normalize_bus_id(bus_id: &str) -> Option<String> {
    let (domain, rest) = bus_id.split_once(':')?;
    let domain = u32::from_str_radix(domain, 16).ok()?;
    Some(format!("{domain:04x}:{}", rest.to_lowercase()))
}

fn read_cpu_list(sysfs: &Path, numa: i32) -> Option<String> {
    let path = sysfs.join(format!("devices/system/node/node{numa}/cpulist"));
    fs::read_to_string(path).ok().map(|s| s.trim().to_string())
}

/// Whether @p cell is a CPU list such as `0-15,128-143`, not `N/A` or a link.
fn is_cpu_list(cell: &str) -> bool {
    let digit_or_join = |c: char| c.is_ascii_digit() || c == '-' || c == ',';
    !cell.is_empty() && cell.chars().all(digit_or_join)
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

    /// @test The matrix is read through the header's underline, and the CPU
    /// affinity by the header's place for it, past the network cards' columns.
    #[test]
    fn topo_matrix_reads_what_the_driver_prints() {
        // As driver 580 prints it on a host with one GPU.
        let one = parse_topo_matrix(
            "\t\x1b[4mGPU0\tCPU Affinity\tNUMA Affinity\tGPU NUMA ID\x1b[0m\n\
             GPU0\t X \t0-21\t0\t\tN/A\n",
        )
        .expect("an underlined matrix");
        assert_eq!(one.cpu_affinity_for(0).as_deref(), Some("0-21"));
        assert!(one.peers_for(0).is_empty());

        let two = parse_topo_matrix(
            "\tGPU0\tGPU1\tNIC0\tCPU Affinity\tNUMA Affinity\n\
             GPU0\t X \tNV2\tPXB\t0-63\t0\n\
             GPU1\tNV2\t X \tSYS\t64-127\t1\n\
             NIC0\tPXB\tSYS\t X \n",
        )
        .expect("a matrix with a network card");
        for (gpu, cpus) in [(0, "0-63"), (1, "64-127")] {
            assert_eq!(two.cpu_affinity_for(gpu).as_deref(), Some(cpus));
            assert_eq!(two.peers_for(gpu)[0].link_type, "NV2");
        }
    }

    /// @test The recommended CPUs are those of the GPU's NUMA node, the GPU found
    /// by the name sysfs gives it, or on no node its CPU affinity, when that is
    /// a CPU list. A GPU sysfs does not hold, or a node without CPUs, has none.
    #[test]
    fn the_recommended_cpus_are_the_numa_nodes_or_the_affinity() {
        let sysfs = tempfile::tempdir().expect("tempdir");
        for (file, text) in [
            ("bus/pci/devices/0000:3b:00.0/numa_node", "1\n"),
            ("devices/system/node/node1/cpulist", "16-31\n"),
            ("bus/pci/devices/10000:af:1f.7/numa_node", "2\n"),
            ("bus/pci/devices/0000:01:00.0/numa_node", "-1\n"),
        ] {
            let path = sysfs.path().join(file);
            fs::create_dir_all(path.parent().expect("a folder")).expect("mkdir");
            fs::write(path, text).expect("write");
        }
        for (bus_id, affinity, node, cpus) in [
            (
                "00000000:3B:00.0",
                "0-63",
                Some(1),
                Some(("16-31", "numa_node")),
            ),
            ("00010000:AF:1F.7", "0-63", Some(2), None),
            (
                "00000000:01:00.0",
                "0-15,128",
                Some(-1),
                Some(("0-15,128", "cpu_affinity")),
            ),
            ("00000000:01:00.0", "PXB", Some(-1), None),
            ("00000000:01:00.0", "N/A", Some(-1), None),
            ("00000000:01:00.0", "", Some(-1), None),
            ("00000000:02:00.0", "0-63", None, None),
            ("N/A", "0-63", None, None),
        ] {
            let (found, list) = placement(sysfs.path(), bus_id, Some(affinity));
            let list = list.as_deref();
            let recommended = list.zip(cpu_source(found, list));
            assert_eq!((found, recommended), (node, cpus), "{bus_id} {affinity}");
        }
    }
}
