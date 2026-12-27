//! What `bench gpu-topo` exits with.

use std::{fs, os::unix::fs::PermissionsExt, process::Command};

/// @test gpu-topo prints its report either way, and exits 1 where it finds no
/// GPU and 0 where nvidia-smi lists one.
#[test]
fn gpu_topo_exits_1_without_a_gpu() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut topo = Command::new(env!("CARGO_BIN_EXE_bench"));
    topo.args(["gpu-topo", "--json"]).env("PATH", dir.path());
    let mut gpus_and_status = || {
        let out = topo.output().expect("bench runs");
        let report: serde_json::Value = serde_json::from_slice(&out.stdout).expect("a report");
        (report["gpus"].as_array().map(Vec::len), out.status.code())
    };
    assert_eq!(gpus_and_status(), (Some(0), Some(1)));

    let smi = dir.path().join("nvidia-smi");
    fs::write(&smi, "#!/bin/sh\necho 00000000:01:00.0\n").expect("write");
    fs::set_permissions(&smi, PermissionsExt::from_mode(0o755)).expect("chmod");
    assert_eq!(gpus_and_status(), (Some(1), Some(0)));
}
