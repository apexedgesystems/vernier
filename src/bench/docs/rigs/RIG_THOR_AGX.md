# Reference Rig: NVIDIA Jetson AGX Thor Developer Kit

**Used by:** GPU walkthroughs
**See also:** [Reference Rigs](README.md)

---

## Table of Contents

1. [Hardware and Software](#1-hardware-and-software)
2. [One-Time Setup](#2-one-time-setup)
3. [Build](#3-build)
4. [Running a Measurement](#4-running-a-measurement)
5. [Rig-Specific Behavior](#5-rig-specific-behavior)
6. [Verify Your Rig](#6-verify-your-rig)

---

## 1. Hardware and Software

| Item      | Value                                                                          |
| --------- | ------------------------------------------------------------------------------ |
| Board     | NVIDIA Jetson AGX Thor Developer Kit                                           |
| CPU       | 14 cores, aarch64, 2601 MHz max; 64 KiB L1d and 1 MiB L2 per core              |
| GPU       | "NVIDIA Thor", compute capability 11.0, driver 580.00                          |
| Memory    | 122 GiB, shared by the CPU and the GPU                                         |
| OS        | Ubuntu 24.04.4 LTS, Linux 6.8.12-tegra, L4T R38 revision 2.2                   |
| CUDA      | 13.0 (V13.0.88) in `/usr/local/cuda`                                           |
| Nsight    | Nsight Systems 2025.3.2, Nsight Compute CLI 2025.3.1                           |
| Compiler  | g++ 13.3.0, cmake 3.31.5                                                       |
| Profilers | valgrind 3.22.0, heaptrack 1.5.0, bpftrace 0.20.2, perf 6.8.12, gperftools 2.0 |

## 2. One-Time Setup

**CUDA on PATH.** The toolkit is installed but not on the default PATH:

```bash
export PATH=/usr/local/cuda/bin:$PATH
```

**perf.** Vendor kernels ship no matching `linux-tools` package, and the
distribution's `/usr/bin/perf` is a shim that refuses to run. Install a
generic perf build and put it first on PATH (`/usr/local/bin/perf` on this
rig). With `kernel.perf_event_paranoid=2`, the default, the user-space
counters Vernier collects work without any sysctl change.

**Kernel-probe backends** (`offcpu`, `bpftrace`). These attach scheduler
tracepoints and need root. Either run as root, or grant your user
passwordless sudo for `bpftrace` and `kill` and set `BENCH_SUDO=1`; only
the tracer is elevated, and the test and its output files stay yours.

**Nsight Compute.** GPU performance counters are restricted to
administrators on Jetson, so `--profile ncu` runs under `sudo`.

**valgrind.** The valgrind backends run its tools, and Vernier is built with
its headers where it is installed: `sudo apt install valgrind`.

**Rust toolchain.** Needed once to build the `bench` CLI (`cargo` on PATH).

**Python tools.** The build (tools on) makes the Python tools, `bench-plot` for
plotting, only when it finds Poetry and pip on `PATH`; otherwise it makes the
Rust `bench` CLI alone. `bench` reads Nsight reports into CSV itself
(`bench nsight-parse`, walkthrough 11) with this board's `nsys` and `ncu`
and needs no Python; `bench-plot` is optional.

## 3. Build

Release, native on the board, with the GPU architecture stated: left
unstated, Vernier builds GPU code for architecture `89`, which this board
could only run through driver JIT compilation. `CUDA_ARCHS` is Vernier's
shorthand for the standard `CMAKE_CUDA_ARCHITECTURES`; either works, and
configuration stops if both are given with different values:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DVERNIER_BUILD_GPU=ON -DCUDA_ARCHS=110 \
  -DVERNIER_BUILD_TOOLS=ON -DPROJECT_BUILD_DOCS=OFF
cmake --build build -j$(nproc)
source build/.env          # puts the bench CLI on PATH
```

A build directory first configured by Vernier 1.0.3 or earlier holds a
cached `CMAKE_CUDA_ARCHITECTURES` that the compiler chose (`75` on this
board), next to `CUDA_ARCHS=110`. The two differ, so the first configure
after an update stops with "Conflicting CUDA architectures". Clear the stale
value once, or start from an empty build directory:

```bash
cmake -S . -B build -UCMAKE_CUDA_ARCHITECTURES
# -- [cuda] architectures: 110 (from CUDA_ARCHS)
```

Check that the GPU code was compiled for this board:

```bash
grep -rho "generate-code=[^ ]*" build/src/bench/CMakeFiles/*/flags.make | sort -u
```

It prints the architecture the build compiled for, `compute_110`, with the
closing quote of the flag it was cut from:

```
generate-code=arch=compute_110,code=[compute_110,sm_110]"
```

On this rig a first build at `-j4`, the Rust CLI included, takes about five
and a half minutes. `ctest --test-dir build` runs the tests here: each one
passes or skips saying why.

## 4. Running a Measurement

Lock the clocks for the measurement and restore them afterwards, in the
same script. The clocks are locked only after their state has been saved.
`jetson_clocks` also turns GPU persistence mode on, and `--restore` leaves it
on, so the script records the mode first and turns it back off afterwards only
if it was off. Each restoration is attempted even when the other fails, each
failure is reported, and the saved state file stays for a restore by hand. The
state is saved in a folder of the run's own, removed once both are restored,
so a run never removes or reuses another run's saved state. The script exits
with the measurement's own status when the measurement failed, and otherwise
fails if any restoration did:

```bash
set -euo pipefail
STATE_DIR=$(mktemp -d)                    # this run's own folder
STATE=$STATE_DIR/jetson_clocks.state
PERSISTENCE=$(nvidia-smi --query-gpu=persistence_mode --format=csv,noheader | head -1)
sudo jetson_clocks --store "$STATE"       # no snapshot, no lock: set -e stops here
restore() {
  local status=$? failed=0                # status: how the script was ending
  if ! sudo jetson_clocks --restore "$STATE"; then
    echo "clock restore FAILED: run 'sudo jetson_clocks --restore $STATE'" >&2
    failed=1
  fi
  if [ "$PERSISTENCE" = "Disabled" ] && ! sudo nvidia-smi -pm 0 > /dev/null; then
    echo "persistence mode restore FAILED: run 'sudo nvidia-smi -pm 0'" >&2
    failed=1
  fi
  [ "$failed" -ne 0 ] || rm -rf -- "$STATE_DIR"   # restored: the snapshot goes
  if [ "$status" -ne 0 ]; then
    exit "$status"                        # the measurement's failure comes first
  fi
  exit "$failed"
}
trap restore EXIT
sudo jetson_clocks

taskset -c 13 ./build/bin/ptests/<Test> --repeats 10 --csv out.csv
```

- **Clocks.** Left to the governor, short tests run partly at a low clock.
  Locking took one 6-microsecond case from 7.7% to 0.7% CV.
- **Core.** Pin the host thread to the last core. Unpinned, small
  operations jitter at 18-21% CV; pinned, 1-3%.
- **Settle.** After a multi-threaded run, wait a few seconds before a
  single-threaded one.
- **One at a time.** Do not measure while anything else is running on the
  board.

## 5. Rig-Specific Behavior

- **Shared memory.** The CPU and GPU share physical memory, so a
  host-to-device copy is a memory-to-memory copy (about 75 GB/s here), not
  a PCIe transfer. Walkthrough numbers that involve transfers are smaller
  on this rig than on a discrete GPU, and each walkthrough says which ones.
- **Two bands for work that waits on the GPU.** With the clocks locked, the
  end-to-end time of work that alternates host copies with short GPU work
  moves between two bands from run to run, while kernel-only rows hold still:
  walkthrough 11's `G1` (SAXPY through pinned buffers) read about 635 us or
  about 880 us a call. On an Nsight Systems timeline of the slow band the GPU
  starts each call's first copy about 217 us after the host queued it, against
  about 16 us, and the copies and the kernel take as long as ever: an observed
  delay from submission to the first GPU operation. That an idle or power state
  of the GPU causes it is an inference, not a measured state; no clock this
  procedure locks changed between the bands. Walkthroughs report every run and
  keep their reference selection rule; they do not retry a run until it is
  fast, and do not warm the GPU up to hide the slow band.
- **jemalloc.** The distribution's jemalloc (Ubuntu's `libjemalloc2`
  5.3.0 for arm64) is built without profiling: it rejects `prof:true`, and
  the doctor fails `jemalloc`, naming the library. The jemalloc walkthrough
  runs on the [Raspberry Pi 4](RIG_PI4.md) with a jemalloc built with
  profiling.
- **Energy.** RAPL is Intel-only and is not available here.
- **Off-CPU stacks of threads that have exited.** This rig's bpftrace
  (0.20.2) names a user stack only while the thread it was taken on still
  exists: a thread that has exited when bpftrace prints its maps leaves its
  stacks as raw addresses, the same frames that read as names on a thread
  still running. `contentionRun()` joins its worker threads at the end of
  each repeat, before the off-CPU tracer prints, so in an off-CPU capture
  here bpftrace names only the test's own thread, and the off-CPU backend
  names the other threads' frames from the objects the benchmark has loaded.
  Walkthrough 16's check, `OffCpu.CapturesTheLockWait`, finds the waits in
  the lock and passes. The off-CPU walkthrough runs on the
  [Raspberry Pi 4](RIG_PI4.md), whose bpftrace (0.23.2) names them.

## 6. Verify Your Rig

```bash
BENCH_SUDO=1 bench doctor build/bin/ptests/BenchmarkGPU_PTEST
```

Expected on this rig, the binary's readiness section above it left out:

```
=== Profiler Backend Doctor (default mode of each backend) ===

  [FAIL] bpftrace   unsupported: script 'write_latency': /tmp/vernier_probe_fjqgvy/probe0.bt:1-18: ERROR: tracepoint not found: syscalls:sys_enter_write
             The kernel lacks a probe the script uses (bpftrace's message names it), or tracefs is not mounted: mount -t tracefs tracefs /sys/kernel/tracing.
  [OK]   callgrind  valgrind starts callgrind (probe: /usr/bin/valgrind --tool=callgrind --callgrind-out-file=/dev/null /bin/true)
  [WARN] compute-sanitizer unverified: /usr/local/cuda/bin/compute-sanitizer runs here (Version 2025.3.1.0 (build 36400806) (public-release)); whether its memcheck checks the benchmark's kernels is not checked before the run
  [OK]   gperf      gperftools profiles cpu (built: cpu); analyzer /usr/bin/google-pprof
  [OK]   heaptrack  heaptrack records /bin/true (probe: /usr/bin/heaptrack -o <private directory>/probe /bin/true, which wrote probe.zst)
  [OK]   helgrind   valgrind starts helgrind (probe: /usr/bin/valgrind --tool=helgrind --log-file=/dev/null /bin/true)
  [FAIL] jemalloc   missing: /usr/lib/aarch64-linux-gnu/libjemalloc.so.2 is built without profiling: preloaded with bench run's options, it rejects them ("<jemalloc>: Invalid conf pair: prof:true")
             Use a jemalloc built with profiling (configure --enable-prof; Debian's and Ubuntu's libjemalloc2 have it on amd64 and i386, not on arm64), with its library folder first on LD_LIBRARY_PATH when it is not the system's; or profile the heap with --profile heaptrack.
  [OK]   massif     valgrind starts massif (probe: /usr/bin/valgrind --tool=massif --massif-out-file=/dev/null /bin/true)
  [OK]   memcheck   valgrind starts memcheck (probe: /usr/bin/valgrind --tool=memcheck --leak-check=full --error-exitcode=0 --log-file=/dev/null /bin/true)
  [WARN] ncu        unverified: /usr/local/cuda/bin/ncu runs here (Version 2025.3.1.0 (build 36398880) (public-release)); no row of the run is timed: its timing cells stay empty, as ncu's instrumentation adds to what the benchmark measures; whether it captures the benchmark's GPU work is not checked before the run; the driver gives GPU performance counters to root only (RmProfilingAdminOnly: 1 in /proc/driver/nvidia/params), and this process is not root
  [WARN] nsight     unverified: /usr/local/cuda/bin/nsys runs here (NVIDIA Nsight Systems version 2025.3.2.474-253236389321v0); whether it captures the benchmark's GPU work is not checked before the run
  [OK]   offcpu     the off-CPU script, with a 5 s self-exit added, stayed running for the 1500 ms start grace through sudo -n (BENCH_SUDO=1) and stopped on SIGINT through sudo -n kill (probe with /usr/bin/bpftrace), and a copy with unbuffered output armed on this process's arm thread (pid 611091, thread 611206); not checked: the grant for the run's own command (/usr/bin/bpftrace -B none -e <the off-CPU script> <benchmark pid>), SIGTERM and SIGKILL through sudo, and the run's capture
  [OK]   perf       perf stat counted cpu-cycles,instructions,branches,branch-misses,cache-misses on this process (probe with /usr/local/bin/perf); kernel.perf_event_paranoid=2 limits this user to user-space events
  [FAIL] rapl       unsupported: rapl reads Intel's RAPL energy registers, and /proc/cpuinfo names no CPU vendor here
  [FAIL] rocprof    missing: rocprof not found on PATH
             Install ROCm's rocprofiler (apt install rocprofiler on Debian and Ubuntu).

  15 backend(s), 4 fail.

  Each row checks one backend's default mode for this user and environment.
  A run checks its own --profile request when its profiler is created, and
  only cases built with the profiler guard create one. Add --profile <name>
  [--profile-args <args>] to --profile-check to check one request.
  --require accepts only [OK]; a run may proceed with a [WARN] caveat.
```

Four backends fail here. The `bpftrace` row runs the backend's default
script, `write_latency`, whose `syscalls` tracepoints this rig's kernel does
not have. `jemalloc` fails because the distribution's jemalloc is built
without profiling (see [Rig-Specific Behavior](#5-rig-specific-behavior)).
`rapl` is Intel-only and `rocprof` is AMD's. The GPU rows are `unverified`:
the doctor runs each tool's `--version`, and cannot see before a run whether
the tool captures the benchmark's GPU work; `ncu`'s row also says that no
row of the run is timed, and names the driver's setting that keeps the
counters for root (see
[walkthrough 11](../../demo/docs/11_NSIGHT_PROFILER.md#if-it-does-not-match)).
Without `BENCH_SUDO=1`, `bpftrace` and `offcpu` fail as `denied:`, quoting
bpftrace: `ERROR: bpftrace currently only supports running as the root
user.`
