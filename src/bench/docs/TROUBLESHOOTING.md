# Troubleshooting Guide

**Namespace:** `vernier::bench`
**Platform:** Linux-only
**C++ Standard:** C++20 (C++23 used when available)

Solutions to common issues when using the benchmarking framework. This guide covers measurement problems, build issues, profiling, containers, and more.

The C++ blocks here are fragments: statements of a test's body, or of the code
it calls. The CPU guide's
[Your First Benchmark](CPU_GUIDE.md#your-first-benchmark) is a whole test file.

---

## Table of Contents

- [Measurement Issues](#measurement-issues)
- [Build Issues](#build-issues)
- [Runtime Issues](#runtime-issues)
- [GPU Issues](#gpu-issues)
- [Profiler Issues](#profiler-issues)
- [Container Issues](#container-issues)
- [Analysis Tool Issues](#analysis-tool-issues)
- [Performance Debugging](#performance-debugging)

---

## Measurement Issues

### High Jitter (CV% > 10%)

**Symptoms:**

- Large spread between p10/median/p90
- High standard deviation in results
- `wallCV` column shows values >0.10

**Root causes:**

- Process migrating between CPU cores
- Background processes interfering
- Thermal throttling
- Measurement overhead dominating (workload too small)

**Solutions:**

**1. Enable CPU pinning** (most effective):

```bash
taskset -c 2-9 ./MyComponent_PTEST --csv results.csv

# Or use the bench run command
bench run ./MyComponent_PTEST --taskset 2-9
```

**2. Increase warmup iterations**:

```bash
./MyComponent_PTEST --warmup 10 --csv results.csv
```

**3. Close background processes**:

```bash
# Check CPU usage
top

# Stop a service that top shows using the CPU for the run, then start it again
sudo systemctl stop <service>
./MyComponent_PTEST --csv results.csv
sudo systemctl start <service>
```

**4. Check for thermal throttling**:

```bash
# Monitor temperatures
sensors
watch -n 1 sensors

# For GPU
watch -n 1 nvidia-smi
```

**5. Increase cycles to amortize overhead**:

```bash
./MyComponent_PTEST --cycles 20000 --csv results.csv
```

**When high CV% is acceptable:**

- Small payloads (<64B): CV up to 20% is normal
- Quick mode: Higher variance expected
- I/O operations: Inherently variable

---

### Inconsistent Results Between Runs

**Symptoms:**

- Different median latencies across executions
- Results vary by >5% run-to-run

**Solutions:**

**1. Use explicit warmup**:

```bash
# Instead of auto-scaling
./MyComponent_PTEST --warmup 3 --csv run1.csv
./MyComponent_PTEST --warmup 3 --csv run2.csv
```

**2. Increase repeats for confidence**:

```bash
./MyComponent_PTEST --repeats 30 --csv baseline.csv
```

**3. Don't use --quick for baselines**:

```bash
# BAD: for baselines
./MyComponent_PTEST --quick --csv baseline.csv

# GOOD: for baselines
./MyComponent_PTEST --cycles 20000 --repeats 30 --csv baseline.csv
```

**4. Use fixed seeds for random data**:

```cpp
// GOOD: Deterministic
std::mt19937 rng(42);

// BAD: Non-deterministic
std::random_device rd;
std::mt19937 rng(rd());
```

**5. Check system load**:

```bash
uptime  # Check load average
top     # Check for CPU hogs
```

---

### Results Don't Make Sense

**Symptoms:**

- Optimization made things slower
- Performance inconsistent with expectations

**Debugging steps:**

**1. Verify correctness first**:

```cpp
// Always validate results before trusting performance
ASSERT_EQ(result, expected) << "Incorrect computation!";
```

**2. Check compiler didn't optimize away code**:

```cpp
// BAD: Compiler might remove this
int sum = 0;
for (int i = 0; i < N; ++i) {
  sum += data[i];
}
// sum never used!

// GOOD: Force compiler to compute
int sum = 0;
for (int i = 0; i < N; ++i) {
  sum += data[i];
}
volatile int sink = sum;  // Tell compiler: sum is used
```

**3. Profile to find hotspots** (`record` makes perf write the `perf.data` a
flamegraph needs; the default `--profile perf` writes only counter totals):

```bash
./MyComponent_PTEST --profile perf --profile-args "record -g" --target-time 250ms
bench flamegraph MyComponent.Test.perf/perf.data \
    --output hotspots.svg
```

**4. Compare before/after**:

```bash
./MyComponent_PTEST --csv before.csv
# Make changes
./MyComponent_PTEST --csv after.csv
bench compare before.csv after.csv
```

**5. Check warmup is sufficient**:

```bash
# Each row's warmup column, by name (the CSV schema says what it counts)
python3 -c '
import csv, sys
path, *cols = sys.argv[1:]
out = csv.writer(sys.stdout)
out.writerow(cols)
for row in csv.DictReader(open(path, newline="")):
    if None in row or None in row.values():
        sys.exit(f"{path}: a row whose cells do not match the header")
    out.writerow([row[c] for c in cols])
' results.csv test warmup
```

---

## Build Issues

### CMake Can't Find GoogleTest

**Symptoms:**

```
Could NOT find GTest (missing: GTEST_LIBRARY GTEST_INCLUDE_DIR)
```

**Solutions:**

**Ubuntu/Debian:**

```bash
sudo apt-get install libgtest-dev
cd /usr/src/gtest
sudo cmake .
sudo make
sudo cp lib/*.a /usr/lib
```

**macOS:**

```bash
brew install googletest
```

**From source:**

```bash
git clone https://github.com/google/googletest.git
cd googletest
cmake -B build -S . -DCMAKE_INSTALL_PREFIX=/usr/local
cmake --build build
sudo cmake --install build
```

---

### CUDA Not Found During Build

**Symptoms:**

```
Could not find CUDA toolkit
```

**Solutions:**

**1. Install CUDA Toolkit**:

```bash
# Ubuntu
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.0-1_all.deb
sudo dpkg -i cuda-keyring_1.0-1_all.deb
sudo apt-get update
sudo apt-get install cuda-toolkit-12-0
```

**2. Set CUDA path**:

```bash
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
```

**3. Specify CUDA architecture**:

```bash
cmake -B build -S . -DCMAKE_CUDA_ARCHITECTURES="75;80;89"
```

**4. Skip GPU tests** (CPU-only build):

```bash
# GPU tests automatically skipped if CUDA not found
cmake -B build -S .
```

---

### Compilation Errors in GPU Code

**Common issues:**

**1. Architecture mismatch**:

```
warning: arch compute_XX not supported
```

**Solution:**

```bash
# Check your GPU capability
nvidia-smi --query-gpu=compute_cap --format=csv

# Build for your GPU
cmake -B build -S . -DCMAKE_CUDA_ARCHITECTURES="89"
```

**2. NVML symbols undefined**:

```
undefined reference to `nvmlInit_v2'
```

**Solution:**

```bash
# Ensure NVML symlink exists
ls -la /usr/local/cuda/targets/x86_64-linux/lib/libnvidia-ml.so

# If missing, NVML features will be disabled (non-fatal)
```

---

## Runtime Issues

### "ABI mismatch" and Exit Status 3

**Symptoms:** the benchmark prints one line and exits with status 3 before
any profiler is constructed:

```
[bench] ABI mismatch: this benchmark and the libbench it loaded were built from different vernier headers (sizeof(PerfConfig): benchmark 272, library 240). Rebuild the benchmark against this libbench, or load the libbench that matches the benchmark's headers. Exiting.
```

The parentheses list each value that differs: `ABI version`,
`sizeof(PerfConfig)`, `sizeof(Stats)`, and for `libbench_cuda` also
`sizeof(PerfGpuConfig)`.

**Cause:** the benchmark was compiled from the vernier headers of another
build than the `libbench` or `libbench_cuda` it loaded, for example an
installed package next to newer headers, or a stale copy of the library found
first on the library path. The two sides exchange `PerfConfig`, `Stats` and
`PerfGpuConfig` objects, so the run stops instead of reading them with the
wrong layout.

**Fix:** rebuild the benchmark against the headers that ship with the library
it loads, or have it load the library it was built with. `ldd` shows which
file the loader picked:

```bash
ldd ./build/native-linux-release/bin/ptests/BenchmarkCPU_PTEST | grep libbench
```

---

### "--profile ... failed" and Exit Status 4

**Symptoms:** the tests pass, but the benchmark exits with status 4 and ends
with a report of the profile request that failed, here a misspelled name:

```
[profile] --profile perff failed; the run exits with status 4:
[profile]   perff: unknown profiler 'perff'
```

Earlier in the run a `[FAIL] Profiler 'perff'` line reported the same failure
with its remedy (for an unknown name, the list of available profilers).
Through `bench run`, the same report is followed by `bench`'s own last line,
and `bench` exits 1:

```
Error: the requested profile failed (the benchmark's report above says why); the benchmark exited with status 4
```

**Cause:** the run was given `--profile` and did not get that profile: the
name is unknown, the tool cannot collect in this environment, or a requested
analysis (`--profile-analyze`) could not run or failed. The tests still ran and
their results are valid, but the requested profile is missing or incomplete,
so the run does not pass. When tests fail as well, the run exits with their
status and the report still lists the profile failure.

**Fix:** apply the remedy printed with the `[FAIL]` line, and check the
request before the next run: `--profile-check` with the same `--profile`
options prints the same verdict. `--profile cupti` records no failure of its
own, even where CUPTI is unavailable, and neither does a run without
`--profile`: either exits 4 only when another failure is recorded, as when a
profiler the benchmark constructs itself reports one, or when a GPU benchmark
is given `--capture-um` where CUPTI cannot record the unified-memory counters
(a GPU whose CUPTI refuses them, as the Jetson AGX Thor's does; an Nsight
session; `VERNIER_DISABLE_CUPTI=1`; a build without CUPTI), a measurement's
records are incomplete or a multi-GPU measurement's counters' window could not
make the caller's device current again
([GPU guide](GPU_GUIDE.md#unified-memory-counters)), or when a measurement has
nothing to compare with `--min-speedup` or `--max-transfer-overhead`, or a GPU
benchmark given one makes no GPU measurement
([GPU guide](GPU_GUIDE.md#requiring-a-speedup-or-a-transfer-overhead)), and the
tests passed; when tests fail, their status stands. The report then reads
`[profile] a profile failed`, `[profile] a limit was not checked` or, for both,
`[profile] a profile failed and a limit was not checked`, and lists each.
`bench run` ends with the `Error:` line above where the run asked for a profile,
even one that succeeded beside a limit that was not checked, and otherwise with
`Error: the benchmark exited with status 4`. A benchmark with its own `main()`
returns this status from `ProfilerRegistry::finishRun()`, called after
`RUN_ALL_TESTS()` as in [the advanced guide](ADVANCED_GUIDE.md#perf_main-macro).

---

### "libbench.so.1: cannot open shared object file"

**Symptoms:** a benchmark built against an earlier release does not start;
nothing from vernier is printed and the exit status is 127:

```
./MyComponent_PTEST: error while loading shared libraries: libbench.so.1: cannot open shared object file: No such file or directory
```

**Cause:** the benchmark was linked against the `.so.1` bench libraries. The
current ones are `libbench.so.2` and `libbench_cuda.so.2`: the layout they
share with the benchmark changed, and there is no `libbench.so.1` link to
them, so an old binary stops at the loader instead of running against an
incompatible layout.

**Fix:** rebuild the benchmark against the current headers and libraries. To
keep running the old binary as it is, keep the earlier release's
`libbench.so.1` where its loader looks; both versions can be installed in one
directory. See [Library versions](../../../README.md#library-versions).

---

### CSV File Not Generated

**Symptoms:** No CSV after test completes.

**Solutions:**

**1. Ensure --csv flag is passed**:

```bash
./MyComponent_PTEST --csv results.csv
```

**2. Check directory permissions**:

```bash
ls -ld .
# Should show write permissions

mkdir -p results/
./MyComponent_PTEST --csv results/output.csv
```

**3. Verify PERF_MAIN() is used**:

```cpp
// GOOD: Automatic CSV listener
PERF_MAIN()

// BAD: Manual main() needs explicit listener setup
int main(int argc, char** argv) {
  // Missing CSV listener installation!
}
```

**4. Check for early exit**:

```bash
# Run with verbose output
./MyComponent_PTEST --csv results.csv --gtest_print_time=1
```

---

### Segmentation Fault

**Common causes:**

**1. Buffer overflow**:

```cpp
// Check bounds
std::vector<int> data(100);
for (int i = 0; i <= 100; ++i) {  // BAD: Off-by-one!
  data[i] = i;
}
```

**2. Invalid pointer in lambda**:

```cpp
// BAD: data goes out of scope
{
  auto data = prepareData();
} // data destroyed here
perf.throughputLoop([&]{
  process(data.data());  // BAD: data is invalid!
}, "op");

// GOOD: data outlives lambda
auto data = prepareData();
perf.throughputLoop([&]{
  process(data.data());  // GOOD: data still valid
}, "op");
```

**3. Race condition in multi-threaded test**:

```cpp
// BAD: No synchronization
int counter = 0;
perf.contentionRun([&]{
  counter++;  // BAD: Data race!
});

// GOOD: Proper synchronization
std::atomic<int> counter{0};
perf.contentionRun([&]{
  counter.fetch_add(1);  // GOOD: Thread-safe
});
```

---

### Test Hangs / Never Completes

**Common causes:**

**1. Deadlock in contention test**:

```cpp
// Check lock ordering
// Avoid nested locks without careful design
std::mutex m1, m2;
perf.contentionRun([&]{
  std::lock_guard<std::mutex> lock1(m1);
  std::lock_guard<std::mutex> lock2(m2);  // Potential deadlock!
});
```

**2. Infinite loop**:

```cpp
// Verify loop terminates
perf.throughputLoop([&]{
  while (condition) {  // Does this always terminate?
    work();
  }
}, "op");
```

**3. Profiler hanging**:

```bash
# Try without profiler
./MyComponent_PTEST --csv results.csv

# If that works, profiler is the issue
```

**4. Drain loops in concurrency tests**:

A `while (counter < N) yield()` pattern hangs under profiler overhead when
task rejections prevent the counter from ever reaching N. Read the test
source before running with `--profile` and exclude these via
`--gtest_filter=-*DrainLoop*`.

**5. Blocking `recv` / batch-receive tests**:

Tests that call a blocking `recv()`, `recvfrom()`, or batch-receive waiting
for N frames hang when fewer frames arrive than expected. These pass
interactively (the operator can Ctrl-C) but deadlock under `--repeats N`
because the framework waits indefinitely. Exclude with `--gtest_filter`
before any profiler or `--repeats` run.

**Built-in watchdog:**

Under `--profile X`, vernier arms a watchdog around each measured loop
(the repeats of `measured()` and `throughputLoop()`). A loop that runs longer
than 300 s stops the run with exit status 2 and a diagnostic naming the test and
the profile tool. `--profile-test-timeout <seconds>` changes the limit, and
`--profile-test-timeout 0` switches the watchdog off; a value that is not a
whole number of seconds from 0 (a negative number, `30s`, text) stops the run
before any test with exit status 2 and the accepted range. It is not armed
without `--profile`, and it does not cover warmup, `--target-time`
calibration, the profiler's own start and stop, `contentionRun()` or GPU
measurements; an external `timeout` bounds those. The watchdog uses no
`alarm()`, no SIGALRM and no interval timer, so a benchmark's own `alarm()`
and SIGALRM handler, and gperftools sampling on the real-time timer
(`CPUPROFILE_REALTIME`), work under `--profile`.

A benchmark that has started no thread of its own is measured
single-threaded: on Linux with glibc 2.34 or later the watchdog is a POSIX
timer that signals the measuring thread with a real-time signal it takes
while that signal's disposition is the default (the first free one from
`SIGRTMIN` + 4); the signal stays the watchdog's for the life of the
process, so after the first arming, sending it to the process, which its
default action would end, does nothing. It starts no thread, so the C
library and libstdc++ keep their single-threaded paths, as with
`--profile-test-timeout 0`. One gap the watchdog's thread does not have: a
single-threaded benchmark that blocks the watchdog's signal, or takes its
disposition, inside its measured loop is not ended.

A benchmark that has started threads of its own gains one more, the
watchdog's: started by the first measured loop under `--profile`, parked
between loops, kept until the process ends. Its allocator and atomic
operations are on their multi-threaded paths with or without it: under
`heaptrack`, `bpftrace` and `offcpu`, which start a thread, in a CUDA
benchmark, whose runtime starts its own (`nsight`, `ncu`,
`compute-sanitizer`), and in `contentionRun()`, whose workers are threads.
`memcheck`'s leak check reports one block possibly lost, allocated as the
watchdog's thread started. Under valgrind, the wrap `bench run` writes asks
for valgrind's fair scheduler (`--fair-sched=try`), and so does the wrap a
benchmark prints when nothing wraps it; a wrap written by hand should too.
valgrind runs one thread at a time, and its default scheduler lets a thread
that computes keep the others from running, the watchdog's among them, so a
hung loop can be ended late or not at all; the fair scheduler takes the
threads in turn. On a Jetson AGX Thor, a hung loop beside a thread of its own,
so on the watchdog's thread, was ended 1.05 to 1.29 s after it started, with a
1 s timeout, in all 36 runs under callgrind and memcheck with the fair
scheduler, and late or not at all in all 36 with the default one. Two
four-thread contention cases there counted 0.9 to 2.5 billion instructions a
run under callgrind with the default scheduler, varying from run to run, and
4.9 to 5.1 million with the fair one; a single-threaded benchmark's counts and
time were the same with either. These are those runs, not limits. `try` keeps
the default where valgrind has no fair scheduler for the platform, where `yes`
would refuse to start. valgrind reads `VALGRIND_OPTS` and its `.valgrindrc`
files before the command line, so a `--fair-sched` given there does not change
the wrap's. A benchmark that starts no thread of its own gets the thread too
where its measuring thread blocks the timer's signal when the loop starts, and
on another C library or an older glibc; it then leaves the C library's
single-threaded paths (glibc's `malloc` and `free` take their locks).
`--profile-test-timeout 0` arms nothing: no timer, no signal handler, no
thread.

**Debug:**

```bash
# External timeout (always available)
timeout 60s ./MyComponent_PTEST --csv results.csv

# Attach debugger to find what is blocking
gdb -p $(pgrep MyComponent_PTEST)
(gdb) bt
```

---

## GPU Issues

### GPU Not Detected

**Symptoms:**

```
CUDA error: no CUDA-capable device is detected
```

**Solutions:**

**1. Check GPU is present**:

```bash
nvidia-smi
lspci | grep -i nvidia
```

**2. Verify CUDA driver**:

```bash
cat /proc/driver/nvidia/version
nvidia-smi
```

**3. Set correct device**:

```bash
# If multiple GPUs
./MyKernel_GPU_PTEST --gpu-device 1
```

**4. Check permissions**:

```bash
# Ensure user has access to GPU
ls -l /dev/nvidia*
# Should be accessible by your user/group
```

---

### Low GPU Speedup (<2x vs CPU)

**Possible causes:**

**1. Workload too small**:

```cpp
// BAD: Too small for GPU
const int N = 64;

// GOOD: Large enough for GPU benefit
const int N = 1024 * 1024;
```

**2. The copies take most of each round trip**:

```bash
# One launch, the two copy medians and the round trip, by column name. A CSV
# reader keeps a quoted test name (a measurement's label may hold a comma)
# in one column, where splitting lines at commas would shift the columns
python3 -c '
import csv, sys
path, *cols = sys.argv[1:]
out = csv.writer(sys.stdout)
out.writerow(cols)
for row in csv.DictReader(open(path, newline="")):
    if None in row or None in row.values():
        sys.exit(f"{path}: a row whose cells do not match the header")
    out.writerow([row[c] for c in cols])
' results.csv test kernelTimeUs transferTimeUs wallMedian
```

`kernelTimeUs` is one launch, `transferTimeUs` the two copy medians and
`wallMedian` the round trip, each a median of its own, so the first two need
not add up to the third and their ratio is not a share of one round trip. An
Nsight Systems timeline shows which takes most of each round trip (the GPU
guide's [Transfer Overhead](GPU_GUIDE.md#transfer-overhead)). If it is the
copies, keep the data on the GPU longer or use Unified Memory.

**3. The launch shape**:

The `occupancy` column is the launch shape's estimate, not how busy the GPU
was ([Occupancy](GPU_GUIDE.md#occupancy)). Compare block sizes by their times
in one test (the GPU guide's [Block Size Sweep](GPU_GUIDE.md#block-size-sweep)),
and measure the occupancy a kernel achieves with Nsight Compute.

**4. The SM clock fell**:

A row's `throttling` cell is 1 when NVML's SM clock fell more than 10% from
the measured window's start to its end, and empty unless NVML reported both
and the maximum SM clock. It says the clock changed, not why: the GPU guide's
[High CV%](GPU_GUIDE.md#high-cv-unstable-results) item 2 shows how to find
out.

**Debug steps:**

```bash
# Profile to identify bottleneck (bench run starts it under nsys)
bench run ./MyKernel_GPU_PTEST --profile nsight -- --gtest_filter="*CpuVsGpu*"

# The GPU columns this section reads, by name (the reader of item 2)
python3 -c '
import csv, sys
path, *cols = sys.argv[1:]
out = csv.writer(sys.stdout)
out.writerow(cols)
for row in csv.DictReader(open(path, newline="")):
    if None in row or None in row.values():
        sys.exit(f"{path}: a row whose cells do not match the header")
    out.writerow([row[c] for c in cols])
' results.csv test transferTimeUs occupancy speedupVsCpu
```

---

### NVML Warnings

**Symptoms:** a `[gpu]` line naming the NVML cells that stay empty, once per
run, for example

```
[gpu] NVML did not initialize (<NVML's reason>): smClockMHz, throttling, powerDrawW, powerLimitW, temperatureC and temperatureDeltaC stay empty.
[gpu] NVML reported no power limit (Not Supported): powerLimitW stays empty.
```

A line saying that Vernier publishes NVML's endpoint power reading only for a
measured window of 1.5 s or more is not one of these: NVML reported the
reading, the window was shorter, and `powerDrawW` stays empty by Vernier's
own rule ([Power and Thermal Columns](API_REFERENCE.md#power-and-thermal-columns));
a window of 1.5 s or more fills it.

**Impact:**

- Non-fatal - tests still run
- The cells the line names stay empty; in `result.stats.clocks` and
  `powerThermal` those readings are 0, so read `isThrottling()` only when its
  three clocks are above 0 (the GPU guide's
  [High CV%](GPU_GUIDE.md#high-cv-unstable-results) item 2)

**Solutions:**

**1. Install NVIDIA utils**:

```bash
sudo apt-get install nvidia-utils
```

**2. Check NVML symlink**:

```bash
ls -la /usr/local/cuda/targets/x86_64-linux/lib/libnvidia-ml.so
```

**3. Ignore if not needed** - NVML is optional

---

### CUDA Out of Memory

**Symptoms:**

```
CUDA error: out of memory
```

**Solutions:**

**1. Check available memory**:

```cpp
size_t free, total;
cudaMemGetInfo(&free, &total);
std::printf("GPU: %.1f / %.1f MB\n", free/1e6, total/1e6);
```

**2. Reduce problem size**:

```cpp
const int N = 512 * 1024;  // Instead of 4M
```

**3. Free memory between tests**:

```cpp
cudaFree(d_data);
cudaDeviceReset();  // Nuclear option
```

**4. Use Unified Memory** (trades speed for capacity): allocate the test's
buffers with `cudaMallocManaged()` in place of `cudaMalloc()`.
`--gpu-memory unified` changes the allocation only of a test that reads the
selected strategy, such as `GpuMemoryStrategies.SelectedStrategy` (see
[GPU Memory Strategy Selection](ADVANCED_GUIDE.md#gpu-memory-strategy-selection)).

```cpp
cudaMallocManaged(&d_data, N * sizeof(float));  // in place of cudaMalloc()
```

---

## Profiler Issues

### `bench run`: "tool not found: ... is not on PATH"

**Symptoms:** `bench run` exits with status 1 before it starts the benchmark
or creates an output folder:

```
Error: tool not found: 'nsys' is not on PATH; --profile nsight runs the benchmark under it. Install nsys, or run `bench doctor` to see which profilers this machine can use
```

**Cause:** these profiles run the benchmark under an external program that
must be on `PATH`: `callgrind`, `massif`, `memcheck` and `helgrind`
(`valgrind`), `heaptrack`, `compute-sanitizer`, `nsight` (`nsys`) and `ncu`.
`--taskset` needs `taskset` the same way. `bench profile-all` reports the same
line for that profiler, runs the others, and exits 1 after its summary.

**Fix:** install the named program, or add the directory that holds it to
`PATH`. `bench doctor <binary>` lists each profiler backend the binary has and
whether its tool is available.

---

### A Profile That Runs Under Its Tool Fails Without It

**Symptoms:** a benchmark run directly with `--profile callgrind`, `massif`,
`memcheck`, `helgrind`, `heaptrack`, `nsight` (or `nsys`), `ncu`,
`compute-sanitizer` or `rocprof` runs its tests and exits with status 4.
When its first case creates the profiler, it prints:

```
[FAIL] Profiler 'massif': missing: massif collects only when valgrind's massif runs the process, and valgrind does not run this one
   Wrap it: valgrind --tool=massif --fair-sched=try --massif-out-file=./massif.out <this-binary> --profile massif [...]; or run it with bench run --profile massif, which wraps it.
   Nothing is collected for this request; the run will fail (exit status 4 if the tests pass).
```

**Cause:** these tools record a process only when they start it, and nothing
started this one under the tool, so nothing was collected. A process that
runs under another tool than the requested one fails the same way, naming
both (`--profile ncu needs ncu, and this process runs under nsys`).

**Fix:** run it as the line says: `bench run <binary> --profile <name>`
starts the binary under the tool (every name above but `rocprof`, a kernel
replay included), or start it yourself with the printed command. Under the
tool, the valgrind tools and heaptrack are confirmed from the process's own
memory map. nsys, ncu, compute-sanitizer and rocprof cannot
be confirmed from inside the process: the run proceeds with a `[WARN] ...
unverified:` line that says so, and the tool's report is the evidence.

---

### perf Not Working

**Symptoms:**

```
perf: command not found
```

or Ubuntu's `perf` launcher finds no build for the running kernel:

```
WARNING: perf not found for kernel 6.8.0-138
```

**Solutions:**

**1. Install perf** for the running kernel:

```bash
sudo apt-get install linux-tools-generic linux-tools-$(uname -r)
```

A package for the running kernel may not exist (a vendor kernel, for example);
then install a generic perf build and put it first on `PATH`, as the
[Thor rig](rigs/RIG_THOR_AGX.md) does. In a container, see
[Perf Doesn't Work in Container](#perf-doesnt-work-in-container).

**2. Check permissions** (a `perf` that runs can still be refused). The
doctor's perf row says so, quoting perf:

```
[FAIL] perf       denied: perf stat cannot open the counters as this user: Access to performance monitoring and observability operations is limited.
```

`kernel.perf_event_paranoid` at 2 lets a user count user-space events, which
is what the perf backend asks for; above 2 (some distributions default to 3
or 4), lower it, or run as root:

```bash
# Option 1: Lower the paranoid level
sudo sysctl -w kernel.perf_event_paranoid=2

# Option 2: Run as root
sudo ./MyComponent_PTEST --profile perf
```

**3. Check what perf wrote**: the default mode's `stat.txt` holds perf's
output, the counts or its error message; a `--profile-args "record ..."` run
writes `perf.data`. A run whose perf ended early, had not ended 5 s after
SIGINT, left an error message instead of counts, or left no confirmed
`perf.data` reports `[FAIL] Profiler 'perf' (<test>)`, with perf's own last
words where they can say why, and exits with status 4:

```bash
cat MyComponent.Test.perf/stat.txt
perf report -i MyComponent.Test.perf/perf.data --stdio
```

---

### bpftrace Requires Root

**Symptoms:** `--profile bpftrace` or `--profile offcpu` fails, and the
doctor's `bpftrace` and `offcpu` rows quote bpftrace:

```
ERROR: bpftrace currently only supports running as the root user.
```

**Cause:** bpftrace refuses every effective user but root, whatever
capabilities the user has, so `CAP_BPF` on the benchmark does not help.

**Solutions:**

**1. Run only the tracer as root**: give your user passwordless sudo for
`bpftrace` and `kill` and set `BENCH_SUDO=1`. The backend then runs bpftrace,
and the `kill` that stops it, through `sudo -n`; the test and its output files
stay yours. [BPF Scripts](BPF_SCRIPTS.md) says what the sudoers grant must
allow.

```bash
BENCH_SUDO=1 ./MyComponent_PTEST --profile bpftrace --bpf cpu_migrations
```

**2. Run the benchmark as root**:

```bash
sudo ./MyComponent_PTEST --profile bpftrace --bpf cpu_migrations
```

**3. Skip if unavailable**:

```bash
# bpftrace is optional
./MyComponent_PTEST --csv results.csv
```

---

### Nsight Not Generating Reports

**Symptoms:** No `.nsys-rep` or `.ncu-rep` files.

**Solutions:**

**1. Start the process under the tool.** nsys and ncu record a process only
when they start it. Run directly with `--profile nsight` (or `nsys`, or
`ncu`), a benchmark fails (exit status 4 when its tests pass) and prints the
command that captures it:

```
[FAIL] Profiler 'nsight': missing: nsight collects only when nsys starts the process, and nsys did not start this one
   Wrap it: nsys profile -o ./profile -t cuda,nvtx --force-overwrite true <this-binary> --profile nsight [...]; or run it with bench run --profile nsight, which wraps it and writes the summary reports.
```

`bench run <binary> --profile nsight` starts it under nsys, and under ncu for
`--profile ncu`, `--profile-args compute`, a kernel replay
(`--profile-args replay`) or a selection of ncu's options (`--set`,
`--section`, `--metrics`; see
[tools/README.md](../../../tools/README.md#run---execute-benchmark-binary)).

**2. Check that the mode's tool runs here.** Each mode needs one program:
nsys for Nsight Systems, ncu for the compute modes and `--profile ncu`.
`bench doctor <binary> --profile nsight --profile-args compute` reports that
program's row, `unverified` when it runs (the doctor cannot see whether it
captures the benchmark's GPU work) and `missing` when it is not on `PATH`.

**3. Check the artifact directory**. Under `bench run` the whole run's data
is in one folder named after the binary, and no per-test folder is created. A
wrap typed by hand writes its report where its `-o` says, and the benchmark
also creates a folder for each profiled test, named after the test, which the
report does not go into:

```bash
# bench run ./test --profile nsight
ls -la bench-out/test.nsight/

# nsys profile -o ./profile ... ./test --profile nsight
ls -la profile.nsys-rep Suite.Case.nsight/
```

`--profile ncu` writes `.ncu` folders in place of `.nsight` in both cases.

**4. `nsys` runs but the report has no GPU activity**: nsys completes without
error and writes a `.nsys-rep`, yet `nsys stats --report cuda_gpu_kern_sum`
reports "does not contain CUDA kernel data" and `bench nsight-parse` writes 0
rows. `bench run --profile nsight` warns for each summary that came back
empty, and the run goes on:

```text
[nsight] warning: cuda_gpu_kern_sum has no rows for bench-out/test.nsight/profile.nsys-rep: SKIPPED: bench-out/test.nsight/profile.sqlite does not contain CUDA kernel data.; see "nsys runs but the report has no GPU activity" in TROUBLESHOOTING.md
```

Two distinct, fixable causes:

- **Build toolkit ahead of the driver.** A binary built with a CUDA toolkit
  whose minor version is higher than the CUDA the driver provides (the "CUDA
  Version" `nvidia-smi` reports) still runs via minor-version forward
  compatibility, but nsys may not trace its CUDA activity (the
  [GPU guide](GPU_GUIDE.md#gpu-side-backends) says what has been tried). Build
  with a toolkit whose CUDA is `<=` the driver's, or upgrade the driver. `ncu`
  and the in-process CUPTI columns use other interfaces and keep working, which
  is the tell-tale: GPU benchmarks and CSV metrics succeed while the nsys
  timeline is empty.

- **Another CUPTI client holds the single client slot.** CUPTI allows one
  client per process. The in-process CUPTI collector (the automatic GPU CSV
  columns) stands down by itself inside an nsys or ncu session, and says so:

  ```
  [gpu] in-process CUPTI collection disabled for this run (external Nsight session or VERNIER_DISABLE_CUPTI); CUPTI CSV columns will be empty.
  ```

  Under a tool it does not recognize as a session, set
  `VERNIER_DISABLE_CUPTI=1` so the collector stands down.

**5. ncu prints `ERR_NVGPUCTRPERM`.** The driver gives the GPU performance
counters to root only, and the tests pass with no kernel profiled; `bench run`
then ends with `Error: the benchmark exited with status 1`. The doctor's ncu
row names the setting when it is on and the process is not root
(`the driver gives GPU performance counters to root only (RmProfilingAdminOnly: 1 in /proc/driver/nvidia/params)`).
Run ncu as root, keeping your `PATH`, and give the output back to your user:

```bash
sudo env PATH="$PATH" bench run ./test --profile ncu --cycles 3 --repeats 1 -- \
  --gtest_filter="*Specific*"
sudo chown -R "$(id -u):$(id -g)" bench-out
```

If you need only a kernel's registers, shared memory and launch count, the
in-process CUPTI columns hold them without nsys or ncu, where CUPTI is
available
([CUPTI In-Process Kernel Metrics](API_REFERENCE.md#cupti-in-process-kernel-metrics));
the kernel's time is the harness's `kernelTimeUs`, from CUDA events. For
occupancy, warp stalls, cache and roofline, use `ncu`
([Using Nsight Compute](GPU_GUIDE.md#using-nsight-compute)).

---

### RAPL Energy Measurement Fails

**Symptoms:** a run with `--profile rapl` exits with status 4 once its tests
pass, prints one of these notices, and writes no `<Test>.rapl/` folder;
`bench doctor <binary> --profile rapl` shows the same row:

```
[FAIL] Profiler 'rapl': denied: cannot open /dev/cpu/0/msr: Permission denied
[FAIL] Profiler 'rapl': missing: cannot open /dev/cpu/0/msr: No such file or directory; the msr driver provides it
[FAIL] Profiler 'rapl': unsupported: rapl reads Intel's RAPL energy registers, and /proc/cpuinfo names no CPU vendor here
```

**`denied`: the process may not read the device.** Run as root, or give the
process both CAP_SYS_RAWIO, which the msr driver checks, and read permission
on `/dev/cpu/0/msr`, which the capability does not grant (the device is
`crw------- root root` by default). Vernier does not raise its privileges for
RAPL.

```bash
sudo ./MyComponent_PTEST --profile rapl
```

A file capability on the benchmark (`setcap cap_sys_rawio=ep`) is not
enough alone: the device's mode still refuses an ordinary user. Given that
capability, a copy of walkthrough 08's demo loads its libraries and is refused
`denied`
([Validate the Energy Steps](../demo/docs/08_RAPL_PROFILER.md#validate-the-energy-steps)).

**`missing`: no device.** The msr driver is not loaded, or a container was
started without the device:

```bash
sudo modprobe msr
ls -l /dev/cpu/0/msr
```

In a container, pass the device in (`--device /dev/cpu/0/msr`); the process
inside still needs the access above
([Docker setup](DOCKER_SETUP.md#rapl-energy-profiling)).

**`unsupported`: no RAPL here.** The CPU is not Intel's (an ARM board, an AMD
CPU), is one of the Silvermont and Airmont Atoms, whose energy unit rapl does
not decode, or does not implement the register read (the notice says which).
RAPL cannot measure on such a machine.

**A counter that did not advance** over a window is not a failure: its
section of `energy.txt` says so, and that window's energy is zero.

---

## Container Issues

### Container Validation Fails

**Symptoms:** a profile lane's check in a container,
`bench doctor <binary> --require <backends>`, exits 1:

```
[require] perf: NOT READY (denied: perf stat cannot open the counters as this user: Access to performance monitoring and observability operations is limited.)
```

**Solutions:**

**See every profiler's row, with its remedy** (advisory: it exits 0 whatever
it finds):

```bash
docker run --rm mybench:latest bash -c \
  "source build/native-linux-debug/.env && bench validate build/native-linux-debug/bin/ptests/MyComponent_PTEST"
```

**Common fixes:**

**1. A tool is not in the image** (`missing: ... not found on PATH`): install
it when the image is built (valgrind, heaptrack, bpftrace).

**2. FlameGraph tools not found** (`bench validate`'s FlameGraph row):

```dockerfile
RUN git clone https://github.com/brendangregg/FlameGraph.git /opt/FlameGraph
ENV PATH="/opt/FlameGraph:${PATH}"
ENV FLAMEGRAPH_DIR="/opt/FlameGraph"
```

**3. Perf not available or refused**: see
[Perf Doesn't Work in Container](#perf-doesnt-work-in-container).

The [Docker Setup Guide](DOCKER_SETUP.md#container-validation) shows both
checks and a smoke test.

---

### Perf Doesn't Work in Container

**Problem:** perf fails or produces empty data.

**Solutions:**

**1. Give the image a perf for the host's kernel.** On Ubuntu, `perf` runs
the build for the running kernel, and a container runs on the host's kernel.
The dev images install that build when they are built; rebuild them on the
host that runs the container after a kernel change, and in place of an image
pulled from the registry:

```bash
make docker-dev        # or: make docker-dev-cuda
```

`docker compose run` and the `compose-*` targets do not rebuild the image. A
package for the host's kernel may not exist: the build then prints
`WARN: linux-tools-<release> unavailable; perf may not match the host kernel`.
Details, and images of your own:
[Docker Setup Guide](DOCKER_SETUP.md#perf-profiling).

**2. Access is a separate question**, and a rebuild does not change it: the
host's `kernel.perf_event_paranoid`, `CAP_PERFMON` and the container's policy
decide. On the tested host, at `perf_event_paranoid=4`, `perf stat` in the
privileged `dev` service works when run as root (uid 0) and is refused for the
image's non-root user (uid 1001). For user profiling, lower the level on the
host to 2, which lets a user count the user-space events the perf backend asks
for ([perf Not Working](#perf-not-working)):

```bash
sudo sysctl -w kernel.perf_event_paranoid=2
```

---

### GPU Not Visible in Container

**Problem:** nvidia-smi fails.

**Solutions:**

**1. Install NVIDIA Container Toolkit** (on host):

```bash
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | \
    sudo tee /etc/apt/sources.list.d/nvidia-docker.list
sudo apt-get update
sudo apt-get install -y nvidia-docker2
sudo systemctl restart docker
```

**2. Use --gpus flag**:

```bash
docker run --rm --gpus all mybench-gpu:latest nvidia-smi
```

**3. Test with CUDA base image**:

```bash
docker run --rm --gpus all nvidia/cuda:12.0-base nvidia-smi
```

---

### High Variance in Container

**Problem:** Results inconsistent.

**Solutions:**

**1. Pin CPUs**:

```bash
docker run --rm --cpuset-cpus="2-9" mybench:latest
```

**2. Set resource limits**:

```bash
docker run --rm \
    --memory=4g \
    --cpu-shares=2048 \
    mybench:latest
```

**3. Use dedicated runners** (not shared CI):

- Avoid shared runners for benchmarking
- Use self-hosted runners with dedicated hardware

---

### `timeout` Drops Env Vars

**Problem:** Wrapping a profile command with `timeout` silently swallows your
env vars.

```bash
# BAD: timeout treats CPUPROFILE_FREQUENCY as the command name
timeout 120 CPUPROFILE_FREQUENCY=1000 ./MyTest --profile gperf
# -> "timeout: cannot run CPUPROFILE_FREQUENCY=1000: No such file or directory"
```

**Fix:** insert `env` so `timeout` sees a real command:

```bash
timeout 120 env CPUPROFILE_FREQUENCY=1000 ./MyTest --profile gperf
```

The same trap applies to `nice`, `taskset`, and any other wrapper that takes a
command as its first positional argument.

---

### CSV / Profile Artifacts Vanish on Container Exit

**Problem:** `--csv results.csv` or `--profile gperf` writes inside the
container; when the container exits, the files are gone.

**Built-in detection:** when vernier detects it is running in a container and
`--csv` points outside the workspace mount, it prints a warning naming the
offending path. Heed the warning.

**Fix:** write under a host-mounted path:

```bash
# BAD (path inside container fs):
docker compose run --rm -T dev ./MyTest --csv /tmp/results.csv

# GOOD (under the workspace mount):
docker compose run --rm -T dev ./MyTest \
    --csv /home/$USER/workspace/results.csv

# Same for --profile-output-dir (or --artifact-root):
docker compose run --rm -T dev ./MyTest --profile gperf \
    --profile-output-dir /home/$USER/workspace/profile-out/
```

---

### Profile Artifacts Land in CWD; Move Immediately

**Problem:** without `--profile-output-dir`, each `--profile X` run drops a
`<TestName>.<tool>/` directory in the current working directory. After a few
runs the project root is polluted with stale artifacts that git complains
about.

**Built-in fix:** pass `--profile-output-dir <path>` (or its alias
`--artifact-root <path>`):

```bash
./MyTest --profile gperf --profile-output-dir bench-out/2026-05-24/
```

A direct run writes each profiled test's artifacts to a `<Test>.<tool>/`
subdirectory of that root (`.bpf` for bpftrace). A tool started by hand
around the whole process writes its file where its own output option says,
and the `<Test>.<tool>/` folders the run creates stay empty. A `/` in a
parameterized test's name is written `+2F` and a `+` as `+2B`, so
`Parts/Join.V0/n1000` gets
`Parts+2FJoin.V0+2Fn1000.gperf/`. Under `bench run`, a profiler that
`bench run` wraps around the whole process (the valgrind tools, heaptrack,
compute-sanitizer, nsight, ncu, and jemalloc) writes one `<binary>.<tool>/`
folder for the run instead, and no per-test folders; its root is
`--profile-output-dir`, else `bench-out/`. For
multi-tool runs (`--profile gperf` then `--profile callgrind`), reuse the same
root: the tool is part of every folder name, so their artifacts stay apart.

---

## Analysis Tool Issues

### Python Import Errors

**Symptoms:**

```
ModuleNotFoundError: No module named 'pandas'
```

**Solution:**

```bash
pip install pandas matplotlib seaborn scipy
```

---

### Flamegraph Generation Fails

**Symptoms:**

```
Error: invalid arguments: input not found: MyComponent.Test.perf/perf.data (a perf.data file, or the directory perf record --threads writes)
```

or, when `perf.data` holds no samples,

```
Error: parse error: flamegraph.pl failed
```

or

```
Error: tool not found: FlameGraph scripts not found; set $FLAMEGRAPH_DIR or clone to ~/FlameGraph
```

**Solutions:**

**1. Record call stacks, for long enough**: `--profile perf` on its own runs
`perf stat` and writes only `stat.txt`. A flamegraph needs the `perf.data` that
record mode writes, with samples in it. The measured phase starts once perf is
sampling, but a phase of a few milliseconds holds few samples (with none, a
`[perf] caveat:` line on stderr names the file, and `perf report` says it has
no samples); `--target-time` lengthens the phase:

```bash
./MyComponent_PTEST --profile perf --profile-args "record -g" --target-time 250ms \
    --artifact-root artifacts/
ls -lh artifacts/MyComponent.Test.perf/perf.data
```

**2. Install FlameGraph tools**: `bench flamegraph` looks in `$FLAMEGRAPH_DIR`,
then `~/FlameGraph`, `/usr/local/FlameGraph` and `/opt/FlameGraph`, then for
`flamegraph.pl` on `PATH`:

```bash
git clone https://github.com/brendangregg/FlameGraph.git
export PATH=$PWD/FlameGraph:$PATH
export FLAMEGRAPH_DIR=$PWD/FlameGraph
```

**3. Check perf.data is valid**:

```bash
perf report -i artifacts/MyComponent.Test.perf/perf.data --stdio
```

---

### CSV Parsing Errors

**Symptoms:** `bench summary` (or `bench compare`) stops with a parse error
that names the file, the test and the column it could not read, and exits 1:

```
Error: parse error: bad.csv, line 2: test 'ReadinessFixture.First' has wallCV 'garbage', which is not a number
```

**Solutions:**

**1. Fix or regenerate the named value**: the error names the test and the
column; a CSV the harness writes (`--csv`) holds numbers in every timing
column, so a value like this one was edited or cut short. Rerun the benchmark
with `--csv` to write the file again.

**2. Check file isn't empty**:

```bash
wc -l results.csv
# Should be >1 line
```

**3. Inspect CSV**:

```bash
head results.csv
# Should have headers and data
```

---

## Performance Debugging

### "Why is my code slow?"

**Systematic debugging approach:**

**1. Measure first**:

```bash
./test --csv baseline.csv
```

**2. Profile to find hotspots**:

```bash
./test --profile perf --profile-args "record -g" --target-time 250ms
bench flamegraph MyComponent.Test.perf/perf.data
```

**3. Check memory bandwidth**:

```cpp
// Add memory profile to see if memory-bound
auto result = perf.throughputLoop([&]{ work(); }, "op",
    MemoryProfile{read_bytes, write_bytes, 0});
// Framework prints bandwidth utilization
```

**4. Try optimizations**:

- Reduce cache misses (improve data layout)
- Vectorization (use aligned data, enable AVX)
- Parallelize (use contentionRun for multi-threaded)

**5. Measure again**:

```bash
./test --csv optimized.csv
bench compare baseline.csv optimized.csv
```

---

### "My optimization made things worse!"

**Check:**

**1. Correctness**:

```cpp
ASSERT_EQ(result, expected) << "Wrong answer!";
```

**2. Compiler didn't break something**:

```bash
# Try different optimization levels
cmake -B build -S . -DCMAKE_BUILD_TYPE=Debug
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
```

**3. Warmup is sufficient**:

```bash
./test --warmup 10 --csv results.csv
```

**4. Compare with differential flamegraph**: record each version into its own
root, then diff the two captures of the same test:

```bash
./test --profile perf --profile-args "record -g" --target-time 250ms --profile-output-dir baseline
# rebuild with the change, then:
./test --profile perf --profile-args "record -g" --target-time 250ms --profile-output-dir optimized
bench flamegraph optimized/MyComponent.Test.perf/perf.data \
    --baseline baseline/MyComponent.Test.perf/perf.data
```

---

## Getting More Help

### Where to Look

**1. Check documentation first:**

- [CPU Guide](CPU_GUIDE.md) - CPU benchmarking
- [GPU Guide](GPU_GUIDE.md) - GPU benchmarking
- [API Reference](API_REFERENCE.md) - Complete API
- **CLI Tools:** `tools/README.md` - CLI tools reference

**2. Search issues:** Check if someone else had the same problem

**3. Create detailed issue:**
Include:

- Full error message
- Minimal reproducible example
- System info (OS, compiler, GPU)
- What you've already tried

---

## Quick Diagnosis Checklist

**Measurement unstable?**

- [ ] Try `taskset -c 2-9 ./test`
- [ ] Increase `--warmup`
- [ ] Check `wallCV` in CSV

**Results don't make sense?**

- [ ] Verify correctness first
- [ ] Check warmup is sufficient
- [ ] Profile with `--profile perf`
- [ ] Use `volatile` sink to prevent dead code elimination

**GPU not faster?**

- [ ] Compare `kernelTimeUs` with `transferTimeUs`, then take an Nsight
      Systems timeline for the copies' share
- [ ] Compare block sizes by their times (the occupancy column is an
      estimate)
- [ ] Ensure workload is large enough

**CSV not generated?**

- [ ] Confirm `--csv` flag
- [ ] Check `PERF_MAIN()` is used
- [ ] Verify directory permissions

**Build failing?**

- [ ] Check GoogleTest installed
- [ ] For GPU: Verify CUDA toolkit
- [ ] Check CMake version >= 3.24

**Profiler not working?**

- [ ] Check profiler is installed
- [ ] Verify permissions (sudo/capabilities)
- [ ] Try without profiler first

---

**Still stuck?** See the guides linked above or create an issue with details!
