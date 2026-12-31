# Benchmarking Demos

**Location:** `src/bench/demo/`
**Platform:** Linux on x86_64 and aarch64; the GPU demos need an NVIDIA GPU
with CUDA, and the RAPL demo an Intel CPU. The reference rigs the walkthroughs
are captured on, a Raspberry Pi 4 (CPU) and a Jetson AGX Thor (GPU), are both
aarch64 ([section 7](#7-reference-rigs-and-the-demo-contract)).

Self-contained demonstrations of the Vernier benchmarking framework. Each demo
is a runnable executable paired with a step-by-step walkthrough. Start with
walkthrough 01, then pick the walkthrough that answers your question; the
[Learning Path](#6-learning-path) groups them.

---

## Table of Contents

1. [Getting Started](#1-getting-started)
2. [CPU Demos](#2-cpu-demos)
3. [GPU Demos](#3-gpu-demos)
4. [Running Demos](#4-running-demos)
5. [Shared Workloads](#5-shared-workloads)
6. [Learning Path](#6-learning-path)
7. [Reference Rigs and the Demo Contract](#7-reference-rigs-and-the-demo-contract)
8. [See Also](#8-see-also)

---

## 1. Getting Started

Build Release first: the
[Raspberry Pi 4 rig document](../docs/rigs/RIG_PI4.md) has the build command
the output below came from, and [docs/rigs/README.md](../docs/rigs/README.md)
covers other machines.

Demo 01 joins 1,000 words two ways. Measure it, then read the rows it wrote:

```bash
source build/.env     # puts the bench CLI on PATH
taskset -c 3 ./build/bin/ptests/BenchDemo_01_BasicWorkflow \
  --target-time 50ms --repeats 10 --csv run1.csv
bench summary run1.csv
```

Captured on the [Raspberry Pi 4 rig](../docs/rigs/RIG_PI4.md), Release build.
The two result lines, without GoogleTest's framing, the harness's calibration
lines and the end-of-run table:

```
[BasicWorkflow.JoinV0]  1000.531 us/call  CV=0.1%  ~999 calls/s  (p10=999.845 p90=1001.631 sd=0.879)
[BasicWorkflow.JoinV1]  20.003 us/call  CV=0.1%  ~50.0K calls/s  (p10=19.975 p90=20.022 sd=0.023)
```

Then the CSV, read back:

```
Test                   Median (us)       P10       P90        CV       Calls/sec  Stable
--------------------  ------------  --------  --------  --------  --------------  ------
BasicWorkflow.JoinV0    1000.53000  999.84500  1001.63000      0.1%             999  yes
BasicWorkflow.JoinV1      20.00320  19.97520  20.02200      0.1%           49992  yes

  2 tests, sorted by name
```

Reserving the result once instead of copying it per part is 50 times faster
in this capture. The framework measured both versions, wrote the CSV, and
`bench summary` read it back. Every demo follows the same pattern: measure two
versions or cases of one thing, then compare them.

Open [docs/01_BASIC_WORKFLOW.md](docs/01_BASIC_WORKFLOW.md) for the full
walkthrough: how to read those lines, what reproduces on another machine, how
to compare two runs, and how to measure your own code the same way.

---

## 2. CPU Demos

| #   | Demo                | Concept                                        | Measures                                                    | Against                                      | Walkthrough                                               |
| --- | ------------------- | ---------------------------------------------- | ----------------------------------------------------------- | -------------------------------------------- | --------------------------------------------------------- |
| 01  | Basic Workflow      | Measure-export-analyze cycle                   | join V0 (copy per part)                                     | join V1 (reserve, append)                    | [01_BASIC_WORKFLOW.md](docs/01_BASIC_WORKFLOW.md)         |
| 02  | perf Profiler       | Hardware counters: instructions, branch misses | join V0 (copy per part); filter with a branch, random input | join V1 (reserve, append); filter branchless | [02_PERF_PROFILER.md](docs/02_PERF_PROFILER.md)           |
| 03  | gperftools Profiler | Which function has the time                    | join V0 (copy per part)                                     | join V1 (reserve, append)                    | [03_GPERF_PROFILER.md](docs/03_GPERF_PROFILER.md)         |
| 04  | Cache-Friendly Data | Cache lines fetched from two data layouts      | x + y + z over an array of structs                          | the same sum over a struct of arrays         | [04_CACHE_FRIENDLY.md](docs/04_CACHE_FRIENDLY.md)         |
| 06  | Thread Scaling      | What a call costs while other threads make it  | join, one lock held for the whole call                      | join, a total per thread                     | [06_THREAD_SCALING.md](docs/06_THREAD_SCALING.md)         |
| 07  | Callgrind Profiler  | Exact instruction counts, per line             | join V0 (copy per part)                                     | join V1 (reserve, append)                    | [07_CALLGRIND_PROFILER.md](docs/07_CALLGRIND_PROFILER.md) |
| 08  | RAPL Profiler       | The energy a call costs, for the package       | join V0 (copy per part)                                     | join V1 (reserve, append)                    | [08_RAPL_PROFILER.md](docs/08_RAPL_PROFILER.md)           |
| 09  | bpftrace Profiler   | What the kernel did while a test ran           | write() per line; join, one lock held for the call          | one write() for the text; a total per thread | [09_BPFTRACE_PROFILER.md](docs/09_BPFTRACE_PROFILER.md)   |
| 11  | Massif Profiler     | Peak heap, and who owns it                     | join V0 (old and new live)                                  | join V1 (one buffer)                         | [14_MASSIF_PROFILER.md](docs/14_MASSIF_PROFILER.md)       |
| 12  | Memcheck Profiler   | A memory error a timer cannot see              | join with an off-by-one                                     | join V1 (correct)                            | [15_MEMCHECK_PROFILER.md](docs/15_MEMCHECK_PROFILER.md)   |
| 13  | Off-CPU Profiler    | Where threads go to sleep, and for how long    | join, one lock held for the whole call                      | join, a total per thread                     | [16_OFFCPU_PROFILER.md](docs/16_OFFCPU_PROFILER.md)       |
| 14  | Helgrind Profiler   | Data races, and the lock that fixes one        | join length added to one total, no lock (a race)            | the same under a mutex (correct, serialized) | [20_HELGRIND_PROFILER.md](docs/20_HELGRIND_PROFILER.md)   |
| 15  | Heaptrack Profiler  | Who allocates, and how often                   | join V0 (2 allocs per part)                                 | join V1 (1 alloc per call)                   | [21_HEAPTRACK_PROFILER.md](docs/21_HEAPTRACK_PROFILER.md) |
| 16  | jemalloc Profiler   | Which function the allocated bytes come from   | join V0 (copy per part)                                     | join V1 (one allocation per call)            | [22_JEMALLOC_PROFILER.md](docs/22_JEMALLOC_PROFILER.md)   |

The `#` column is the program's number (`BenchDemo_NN_*`). A walkthrough's
number is its file name's, which runs across CPU and GPU, so the two differ for
CPU demos 11 to 16 and for every GPU demo; the rest of this page numbers by
walkthrough.

CPU demo 04 carries its own data, one set of particles in two layouts; the
others use the [shared examples](#shared-examples).

---

## 3. GPU Demos

Requires NVIDIA GPU with CUDA support.

| #   | Demo               | Concept                                       | Measures                                             | Against                                             | Walkthrough                                               |
| --- | ------------------ | --------------------------------------------- | ---------------------------------------------------- | --------------------------------------------------- | --------------------------------------------------------- |
| 01  | GPU Basic Workflow | CPU vs GPU, and what transfers cost           | CPU loop over 1M floats                              | Same kernel, with and without its transfers         | [10_GPU_BASIC_WORKFLOW.md](docs/10_GPU_BASIC_WORKFLOW.md) |
| 02  | Nsight Profiler    | Where GPU time goes, and what limits a kernel | SAXPY G0: allocate per call, 1 thread/block          | SAXPY G1: buffers once, 256 threads/block           | [11_NSIGHT_PROFILER.md](docs/11_NSIGHT_PROFILER.md)       |
| 03  | Shared Memory Opt  | Bank conflicts, counted by Nsight Compute     | Transpose through a 32-wide shared tile              | The same tile with each row padded by one float     | [12_SHARED_MEMORY_OPT.md](docs/12_SHARED_MEMORY_OPT.md)   |
| 04  | Compute Sanitizer  | A kernel past the end of its buffer           | SAXPY kernel without its guard (under the tool only) | The shared SAXPY kernel                             | [17_COMPUTE_SANITIZER.md](docs/17_COMPUTE_SANITIZER.md)   |
| 05  | NVTX Annotation    | Named ranges on an Nsight Systems timeline    | SAXPY G1 as it is: the test's range only             | G1 in three named phases: copy_in, kernel, copy_out | [13_NVTX_ANNOTATION.md](docs/13_NVTX_ANNOTATION.md)       |

Binary names: `BenchDemo_Gpu_NN_*`.

GPU demos 01, 02, 04 and 05 (walkthroughs 10, 11, 17 and 13) measure the
shared SAXPY example (see [Shared Examples](#shared-examples)); GPU demo 03
(walkthrough 12) carries its own kernels.

Two GPU topics have a walkthrough but no dedicated demo binary:

| Profiler                 | Wraps                      | When to use                                                       | Walkthrough                                                   |
| ------------------------ | -------------------------- | ----------------------------------------------------------------- | ------------------------------------------------------------- |
| rocprof (AMD)            | AMD GPU + HIP kernels      | Wraps an AMD GPU run; not validated on AMD hardware               | [18_ROCPROF_PROFILER.md](docs/18_ROCPROF_PROFILER.md)         |
| CUPTI and NVML (in-proc) | Demo 02's two kernel tests | What each GPU column of a kernel test's row holds, and its source | [19_CUPTI_KERNEL_METRICS.md](docs/19_CUPTI_KERNEL_METRICS.md) |

---

## 4. Running Demos

All demos are built as performance test executables (ptests). Run them from a
Release build: the one in [Getting Started](#1-getting-started), or in the
`dev` container, `docker compose run --rm -T dev make release`:

```bash
# Run a demo
docker compose run --rm -T dev \
  ./build/native-linux-release/bin/ptests/BenchDemo_01_BasicWorkflow --quick

# Export results to CSV and analyze
docker compose run --rm -T dev bash -c '
  cd build/native-linux-release
  ./bin/ptests/BenchDemo_01_BasicWorkflow --csv results.csv
  source .env
  bench summary results.csv
'

# Run a specific test within a demo
docker compose run --rm -T dev \
  ./build/native-linux-release/bin/ptests/BenchDemo_02_PerfProfiler \
  --gtest_filter="PerfProfiler.FilterBranchless"
```

The container's Debug build (`make debug`, where the tests run) puts the same
programs under `build/native-linux-debug/bin/ptests/`; its timings are a Debug
build's, not comparable with the walkthroughs'.

### CLI Flags

| Flag                       | Purpose                                                                                                                                                                                                                                                                        |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `--quick`                  | Fast iteration (fewer cycles/repeats)                                                                                                                                                                                                                                          |
| `--csv FILE`               | Export results to CSV                                                                                                                                                                                                                                                          |
| `--repeats N`              | Number of measurement repeats                                                                                                                                                                                                                                                  |
| `--cycles N`               | Iterations per repeat                                                                                                                                                                                                                                                          |
| `--threads N`              | Thread count for contention tests                                                                                                                                                                                                                                              |
| `--target-time DUR`        | `throughputLoop` and `contentionRun` only: size each repeat to about this long instead of a fixed cycle count (`us`, `ms`, `s`). `measured()` and GPU kernel tests keep `--cycles`                                                                                             |
| `--warmup N`               | Untimed warmup calls before timing (default 1; `0` lets the framework choose)                                                                                                                                                                                                  |
| `--msg-bytes N`            | Payload size per call; sets the CV threshold used for the stability flag                                                                                                                                                                                                       |
| `--profile <backend>`      | Attach a registered backend: `perf`, `gperf`, `callgrind`, `massif`, `memcheck`, `helgrind`, `heaptrack`, `jemalloc`, `offcpu`, `bpftrace`, `rapl`, `nsight` (alias `nsys`), `ncu`, `compute-sanitizer`, `rocprof`. `bench doctor <binary>` reports which work on this machine |
| `--profile-args STR`       | Backend-specific arguments                                                                                                                                                                                                                                                     |
| `--profile-output-dir DIR` | Route profile artifacts to a custom root                                                                                                                                                                                                                                       |
| `--profile-test-timeout N` | Watchdog seconds under `--profile` (300 when omitted; 0 turns it off)                                                                                                                                                                                                          |
| `--gtest_filter=PATTERN`   | Run specific tests only                                                                                                                                                                                                                                                        |
| `--gpu-device N`           | GPU tests: device index (default 0)                                                                                                                                                                                                                                            |
| `--gpu-warmup N`           | GPU tests: untimed kernel launches before timing                                                                                                                                                                                                                               |

---

## 5. Shared Workloads

### Shared Examples

Code a walkthrough teaches from lives in its own directory, as
`examples/<name>/{inc,src,utst}` with a `CMakeLists.txt` of its own: a small
library the demo links, and unit tests that hold the example's versions to
the same answers, registered under the `demo` label
(`ctest --test-dir build -L demo`). An example's performance tests are in its
`ptst` directory; CTest does not register them, so run them on the rig
yourself. The first is [examples/join](examples/join/inc/Join.hpp), and the
table below names the walkthroughs whose demos use each example.

| Example                                  | Versions                                                                                                                                           | Used In (walkthroughs)                             |
| ---------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| [join](examples/join/inc/Join.hpp)       | V0, rebuilds the string through temporaries for every part; V1, measures, reserves once, appends in place                                          | 01, 02, 03, 06, 07, 08, 09, 14, 15, 16, 20, 21, 22 |
| [filter](examples/filter/inc/Filter.hpp) | branchy, keeps the values above a threshold with a conditional store per value; branchless, stores every value and advances the cursor by the test | 02                                                 |
| [saxpy](examples/saxpy/inc/Saxpy.hpp)    | CPU loop; G0, one thread per block with per-call allocation; G1, buffers once at 256 threads                                                       | 10, 11, 13, 17, 19                                 |

The saxpy library and its device tests are built only where the GPU demos are;
its host tests on a stand-in runtime are built everywhere.

---

## 6. Learning Path

Walkthroughs are numbered by their file name in `docs/`.

**Getting started:**

1. [01](docs/01_BASIC_WORKFLOW.md) -- the measure, export, compare workflow

**Profiling tools:**

2. [02](docs/02_PERF_PROFILER.md) -- hardware counters with perf: instructions, then branch misses
3. [03](docs/03_GPERF_PROFILER.md) -- function-level hotspots with gperftools
4. [07](docs/07_CALLGRIND_PROFILER.md) -- exact instruction counts with Callgrind

**Branches and threads:**

5. [02, second example](docs/02_PERF_PROFILER.md#the-second-example-a-filter) -- branch prediction and branchless code
6. [06](docs/06_THREAD_SCALING.md) -- contention between threads, measured with `contentionRun()`
7. [16](docs/16_OFFCPU_PROFILER.md) -- off-CPU profiling: where threads block
8. [20](docs/20_HELGRIND_PROFILER.md) -- data races with Helgrind

**Memory:**

9. [21](docs/21_HEAPTRACK_PROFILER.md) -- ranked allocation sites with heaptrack
10. [14](docs/14_MASSIF_PROFILER.md) -- heap size over time with Massif
11. [15](docs/15_MEMCHECK_PROFILER.md) -- leaks and invalid access with Memcheck
12. [22](docs/22_JEMALLOC_PROFILER.md) -- the bytes allocated, by function, sampled by jemalloc

**System and energy:**

13. [09](docs/09_BPFTRACE_PROFILER.md) -- system calls and wakeups traced with bpftrace, then a script of your own
14. [08](docs/08_RAPL_PROFILER.md) -- the energy a call costs, with Intel RAPL (an Intel laptop, outside the reference rigs)

**GPU (requires an NVIDIA GPU):**

15. [10](docs/10_GPU_BASIC_WORKFLOW.md) -- CPU vs GPU, kernel time vs transfers
16. [11](docs/11_NSIGHT_PROFILER.md) -- Nsight Systems and Nsight Compute
17. [13](docs/13_NVTX_ANNOTATION.md) -- named NVTX ranges: where a call's time goes on an Nsight Systems timeline
18. [19](docs/19_CUPTI_KERNEL_METRICS.md) -- the GPU columns of a kernel test, and where each comes from
19. [17](docs/17_COMPUTE_SANITIZER.md) -- a kernel past the end of its buffer, found by Compute Sanitizer
20. [12](docs/12_SHARED_MEMORY_OPT.md) -- shared-memory bank conflicts, read from Nsight Compute's counter (advanced)

**Applied patterns (optional):**

21. [04](docs/04_CACHE_FRIENDLY.md) -- one sum over two data layouts, and the cache lines it reads from each

---

## 7. Reference Rigs and the Demo Contract

A walkthrough names the machine its output was captured on, in a
`Reference rig` line at its top, and links the rig document instead of
repeating the setup. A walkthrough whose `Reference rig` line names no rig
names the machine its output comes from instead. See
[docs/rigs/README.md](../docs/rigs/README.md).

| Rig                                                    | Walkthroughs |
| ------------------------------------------------------ | ------------ |
| [Raspberry Pi 4](../docs/rigs/RIG_PI4.md)              | CPU          |
| [NVIDIA Jetson AGX Thor](../docs/rigs/RIG_THOR_AGX.md) | GPU          |

A walkthrough meets this contract:

- **A named rig and a Release build.** Commands are run as written, and
  output blocks are pasted from those runs; the header names the third-party
  tools whose output the page reads, at their versions.
- **A test that asserts its own effect.** A test fails if the slow and
  fast variants stop differing in what the walkthrough shows: the demo's
  own performance test, or the unit tests of the example it measures when
  a check inside the demo would change what the demo shows. The
  walkthrough names its test, and cannot drift silently.
- **A statement of what reproduces.** Ratios and the profiler's finding
  should match on the same rig; absolute times differ elsewhere.
- **Something runs it.** The walkthrough names its test and the command or
  `ctest` label that runs it. An assertion nothing runs protects nothing.

New walkthroughs start from [docs/TEMPLATE.md](docs/TEMPLATE.md).

---

## 8. See Also

- [docs/CPU_GUIDE.md](../docs/CPU_GUIDE.md) -- CPU benchmarking reference
- [docs/GPU_GUIDE.md](../docs/GPU_GUIDE.md) -- GPU benchmarking reference
- [docs/rigs/README.md](../docs/rigs/README.md) -- reference rigs
- [tools/README.md](../../../tools/README.md) -- CLI tools reference
