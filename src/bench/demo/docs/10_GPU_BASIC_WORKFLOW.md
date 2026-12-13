# Demo 10: GPU Basic Workflow

**Reference rig:** [NVIDIA Jetson AGX Thor](../../docs/rigs/RIG_THOR_AGX.md)
**Build:** Release
**Example:** `saxpy` (see [Shared Examples](../README.md#shared-examples))

## Overview

The first GPU measurement: a GPU function timed the way a CPU function is,
the same kernel timed on its own, and both compared with a CPU loop. On this
rig the kernel alone is about nine times faster than the loop; with its copies
in and out, the round trip is barely faster than the loop with the clocks
locked, and slower than it with the clocks left to the governor. That gap is
what this walkthrough teaches you to see.

## What the GPU Harness Measures

A GPU benchmark is a GoogleTest test that builds a `PerfGpuCase` with
`PERF_GPU_GUARD(perf)` and asks it for a CPU baseline, a kernel measurement,
or both:

- `perf.cpuBaseline(fn)` times `fn` like any CPU benchmark and records the
  median as the suite's baseline.
- `perf.cudaKernel(launch)` times the launches, and each
  `.withHostToDevice(...)` / `.withDeviceToHost(...)` adds a copy to time
  around them. Every repeat records one CUDA event pair around the
  host-to-device copies, one around `--cycles` launches, and one around the
  device-to-host copies. A leg with no copies declared is not timed.

**In Vernier:** the console line and the CSV row of each test. For a GPU test
the columns mean:

| Column                                         | Unit                                                      |
| ---------------------------------------------- | --------------------------------------------------------- |
| `kernelTimeUs`                                 | one launch (the launch events divided by the cycle count) |
| `transferTimeUs`                               | both copy legs of one repeat, host-to-device plus back    |
| `wallMedian`, the console `us/call`, `calls/s` | one round trip: one copy in, one launch, one copy out     |
| `speedupVsCpu`                                 | the suite's CPU baseline median divided by `wallMedian`   |

The CSV carries more GPU columns than these (the device, bytes moved,
bandwidth, occupancy, clocks, power and temperature, the in-process CUPTI
launch metrics, multi-GPU and unified-memory fields), and its header row names
them all. On this rig the clock, power and temperature cells are 0 or empty.

So the wall time of a test with transfers is what a call would cost if every
call copied its data in and out, and the wall time of a kernel-only test is its
kernel time. A GPU test is compared against the baseline its own test measured,
or against its suite's baseline while exactly one test of the suite has
recorded one; otherwise `speedupVsCpu` is an empty cell.

**Needs:** a CUDA device, the toolkit on `PATH`, and a GPU build: see the
rig's [setup](../../docs/rigs/RIG_THOR_AGX.md#2-one-time-setup) and
[build](../../docs/rigs/RIG_THOR_AGX.md#3-build).

## The Example

SAXPY, `y = a*x + y` over 1,048,576 floats: one multiply and one add per
element, every element independent, so nothing about the arithmetic can be
slow. The CPU reference
([`SaxpyCpu.cpp`](../examples/saxpy/src/SaxpyCpu.cpp)):

```cpp
void saxpyCpu(float a, const std::vector<float>& x, std::vector<float>& y) {
  const std::size_t N = x.size();
  const float* __restrict__ px = x.data();
  float* __restrict__ py = y.data();
  for (std::size_t i = 0; i < N; ++i) {
    py[i] = a * px[i] + py[i];
  }
}
```

and the kernel, one element per thread
([`SaxpyKernel.cu`](../examples/saxpy/src/SaxpyKernel.cu)):

```cpp
__global__ void saxpyKernel(float a, const float* x, float* y, std::size_t n) {
  const std::size_t I = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (I < n) {
    y[I] = a * x[I] + y[I];
  }
}
```

The example also carries two ways of driving that kernel end to end, `G0`
(allocate and copy on every call, one thread per block) and `G1` (buffers once,
256 threads per block); its unit test, `TestDemoSaxpy`, holds both to the CPU
loop within one part in a million. This walkthrough does not time them: the
demo gives the harness the bare launch and lets it time the copies.

The demo ([`01_GpuBasicWorkflow_Demo.cu`](../gpu/01_GpuBasicWorkflow_Demo.cu))
has three tests. `CpuBaseline` times the loop. `GpuWithTransfers` times the
launch with both vectors copied in and `y` copied out:

```cpp
  const ub::PerfGpuResult RESULT = perf.cudaKernel(LAUNCH, "saxpy_gpu_with_transfers")
                                       .withHostToDevice(X.data(), device.x(), BYTES)
                                       .withHostToDevice(y.data(), device.y(), BYTES)
                                       .withDeviceToHost(device.y(), y.data(), BYTES)
                                       .withLaunchConfig(GRID, BLOCK)
                                       .measure();
```

`GpuKernelOnly` copies the data to the device once, outside the measurement,
and times the launch with no copies declared.

Each test asserts the effect it demonstrates, with a bound well inside what
this rig measures: the copies of a round trip cost more than 2.5 times the
kernel (6.39 to 6.77 over sixteen runs with the clocks locked), and the kernel
alone beats the CPU loop by more than 3x (8.75x to 9.34x over the same runs).
The speedup of the round trip with its copies is not asserted, because its
direction depends on the clocks and on the memory system (below).

## Step 1: Measure

Run the demo inside the rig document's
[measurement procedure](../../docs/rigs/RIG_THOR_AGX.md#4-running-a-measurement):
the clocks locked with `jetson_clocks` and restored afterwards, the host thread
on core 13. From the source tree, after the rig's build:

```bash
taskset -c 13 ./build/bin/ptests/BenchDemo_Gpu_01_GpuBasicWorkflow --repeats 10 --csv gpu_basic_workflow.csv
```

The CSV lands in the working directory, under the name given; the demo writes
nothing else. Captured output:

```
[==========] Running 3 tests from 1 test suite.
[----------] Global test environment set-up.
[----------] 3 tests from GpuBasicWorkflow
[ RUN      ] GpuBasicWorkflow.CpuBaseline
[GpuBasicWorkflow.CpuBaseline]  184.240 us/call  CV=0.2%  ~5.4K calls/s  (p10=184.119 p90=184.599 sd=0.399)
[       OK ] GpuBasicWorkflow.CpuBaseline (20465 ms)
[ RUN      ] GpuBasicWorkflow.GpuWithTransfers
[gpu] NVML reported no SM clock, maximum SM clock, power draw, power limit or GPU temperature (Not Supported): smClockMHz, throttling, powerDrawW, powerLimitW, temperatureC and temperatureDeltaC stay empty.
[GpuBasicWorkflow.GpuWithTransfers]  154.405 us/call  CV=4.4%  ~6.5K calls/s  (p10=152.346 p90=158.404 sd=6.855)
[       OK ] GpuBasicWorkflow.GpuWithTransfers (2104 ms)
[ RUN      ] GpuBasicWorkflow.GpuKernelOnly
[GpuBasicWorkflow.GpuKernelOnly]  20.573 us/call  CV=0.0%  ~48.6K calls/s  (p10=20.565 p90=20.587 sd=0.009)
[       OK ] GpuBasicWorkflow.GpuKernelOnly (2101 ms)
[----------] 3 tests from GpuBasicWorkflow (24671 ms total)

[----------] Global test environment tear-down
[==========] 3 tests from 1 test suite ran. (24671 ms total)
[  PASSED  ] 3 tests.

===================================================================================
Test                                Median (us)     CV%     Calls/s  Status
-----------------------------------------------------------------------------------
GpuBasicWorkflow.CpuBaseline            184.240    0.2%        5.4K  OK
GpuBasicWorkflow.GpuWithTransfers       154.405    4.4%        6.5K  OK
GpuBasicWorkflow.GpuKernelOnly           20.573    0.0%       48.6K  OK
-----------------------------------------------------------------------------------
3 tests | 3 stable | 0 unstable
```

What to read: the median of each line, then its CV. The round trip with its
copies reads 154.4 us against 184.2 us for the loop; the kernel alone reads
20.6 us.

## Step 2: Read the GPU Columns

`bench summary` prints the timing columns of the CSV:

```bash
source build/.env
bench summary gpu_basic_workflow.csv
```

```
Test                                Median (us)       P10       P90        CV       Calls/sec  Stable
---------------------------------  ------------  --------  --------  --------  --------------  ------
GpuBasicWorkflow.CpuBaseline          184.24000  184.11900  184.59900      0.2%            5428  yes
GpuBasicWorkflow.GpuKernelOnly         20.57290  20.56480  20.58710      0.0%           48608  yes
GpuBasicWorkflow.GpuWithTransfers     154.40500  152.34600  158.40400      4.4%            6476  yes

  3 tests, sorted by name
```

It does not print the GPU columns. They are in the CSV, and can be read by
name:

```bash
awk -F, 'NR == 1 { for (i = 1; i <= NF; i++) col[$i] = i; print "test kernelTimeUs transferTimeUs h2dBytes d2hBytes speedupVsCpu"; next }
         { print $col["test"], $col["kernelTimeUs"], $col["transferTimeUs"], $col["h2dBytes"], $col["d2hBytes"], $col["speedupVsCpu"] }' \
  gpu_basic_workflow.csv | column -t
```

```
test                               kernelTimeUs  transferTimeUs  h2dBytes  d2hBytes  speedupVsCpu
GpuBasicWorkflow.CpuBaseline
GpuBasicWorkflow.GpuWithTransfers  20.563509     133.296002      8388608   4194304   1.193225
GpuBasicWorkflow.GpuKernelOnly     20.572926     0.000000        0         0         8.955451
```

The baseline row has no GPU values; its GPU cells are empty, not zero.

## Step 3: Where the Time Goes

The round trip of `GpuWithTransfers` is its three legs: 133.30 us of copies
(8 MiB in, `x` and `y`; 4 MiB out, `y`) and 20.56 us of kernel, 153.86 us in
all, against a wall median of 154.41 us. The two agree without being equal,
because each is the median of its own ten samples. The copies are 87% of the
round trip: the kernel is cheap, and moving its data is not.

On this rig the CPU and the GPU share DRAM, so a "transfer" is a copy from one
place in the same memory to another, at about 94 GB/s here
(`memBandwidthGBs` in the CSV). **These transfer costs are specific to this
rig.** A discrete GPU moves the same bytes over PCIe, at a cost of its own
against a kernel of its own; this page does not measure one.

## Step 4: The Kernel on Its Own

`GpuKernelOnly` declares no copies, so no transfer is timed: its
`transferTimeUs` is 0.000000 and its wall time is its kernel time, 20.58 us.
With the clocks locked, the reference run reads:

| Test               | `speedupVsCpu`, clocks locked |
| ------------------ | ----------------------------- |
| `GpuKernelOnly`    | 8.96x                         |
| `GpuWithTransfers` | 1.19x                         |

The kernel is nine times faster than the loop; a call that copies its data in
and out is not. With the clocks left to the governor the kernel alone still
reads 8.86x to 9.03x (six runs), but the round trip with its copies reads
0.35x to 0.96x: slower than the CPU loop. Every speedup on this page is stated
with its clock procedure for that reason. The round trip is also the noisiest
of the three measurements. Across the sixteen locked runs, the round trip's
own CV reached 5.2%; it was 4.4% in Step 1's run. A single run can therefore
land a few percent outside any range stated here.

## What Should Reproduce

| Reading                            | On this rig                                                                                                                  | Elsewhere                                                   |
| ---------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------- |
| kernel alone vs the CPU loop       | 8.96x, clocks locked (8.75x to 9.34x over sixteen runs)                                                                      | the kernel wins by a wide margin                            |
| round trip with copies vs the loop | 1.19x, clocks locked (1.14x to 1.23x over sixteen runs, wall 153.1 to 159.7 us); 0.35x to 0.96x, clocks left to the governor | may go either way: it depends on what the copies cost there |
| copies / kernel in one round trip  | 6.48 (6.39 to 6.77, clocks locked)                                                                                           | depends on what moving the bytes costs there                |
| absolute times                     | 184.2 / 154.4 / 20.6 us                                                                                                      | will differ                                                 |

The demo fails if the copies stop costing 2.5 times the kernel, if the kernel
stops beating the loop by 3x, or if the `y` a GPU test computes is not
`a*x + y` applied once per call.

## If It Does Not Match

- **The clocks were not locked.** The GPU readings move and the round trip
  with copies can drop below the CPU loop. A run with the clocks left to the
  governor, compared against the reference:

  ```
  Test                                   Baseline     Candidate       Delta         %   Base CV   Cand CV        Result
  ---------------------------------  ------------  ------------  ----------  --------  --------  --------  ------------
  GpuBasicWorkflow.CpuBaseline          187.23500     184.83500    -2.40000     -1.3%      0.1%      0.3%  neutral
  GpuBasicWorkflow.GpuKernelOnly         20.57670      20.66780    +0.09110     +0.4%      0.0%      0.2%  neutral
  GpuBasicWorkflow.GpuWithTransfers     155.86800     198.08800   +42.22000    +27.1%      1.2%     53.8%  REGRESSION

    1 regression(s)  2 neutral

    Labels compare the median change against the 5.0% threshold.
    They describe the difference between two runs, not a significance test;
    the CV of each run is its own spread, not the spread between the runs.
  ```

  In that run, the first of six with the clocks left to the governor, the
  round trip's own CV was 53.8% (`Cand CV`); all six read `REGRESSION` for it,
  from +24.9% to +231.4%. Lock the clocks as the rig document says and run
  again. With the clocks locked, a round trip a few percent away from the
  reference is within what this rig produces: across the sixteen locked runs,
  the round trip's own CV reached 5.2%, and every one of them read `neutral` on
  all three rows.

- **The speedup check was skipped.** `GpuKernelOnly` takes its speedup from
  `CpuBaseline`, which has to run first in the same process. A run filtered to
  one GPU test still measures it and writes its CSV row, then skips the
  comparison and says why. The run passes no test, lists this one as skipped,
  and exits 0:

  ```
  no CPU baseline in this run: run the whole suite for the speedup
  ...
  [  PASSED  ] 0 tests.
  [  SKIPPED ] 1 test, listed below:
  [  SKIPPED ] GpuBasicWorkflow.GpuKernelOnly
  ```

- **No device is visible.** With `CUDA_VISIBLE_DEVICES` empty, every test of
  the demo, the baseline included, fails before it measures anything, because
  the GPU harness needs a device to set up any of its tests:

  ```
  C++ exception with description "no CUDA-capable device is detected" thrown in the test body.
  ```

  The run exits 1. `TestDemoSaxpy` instead runs its CPU-loop checks and skips
  the GPU cases, and exits 0.

## Check Against the Reference

```bash
bench compare src/bench/demo/reference/thor/10_gpu_basic_workflow.csv gpu_basic_workflow.csv
```

Step 1's run against the reference, clocks locked:

```
Test                                   Baseline     Candidate       Delta         %   Base CV   Cand CV        Result
---------------------------------  ------------  ------------  ----------  --------  --------  --------  ------------
GpuBasicWorkflow.CpuBaseline          187.23500     184.24000    -2.99500     -1.6%      0.1%      0.2%  neutral
GpuBasicWorkflow.GpuKernelOnly         20.57670      20.57290    -0.00380     -0.0%      0.0%      0.0%  neutral
GpuBasicWorkflow.GpuWithTransfers     155.86800     154.40500    -1.46300     -0.9%      1.2%      4.4%  neutral

  3 neutral

  Labels compare the median change against the 5.0% threshold.
  They describe the difference between two runs, not a significance test;
  the CV of each run is its own spread, not the spread between the runs.
```

`bench compare` labels a test `REGRESSION` when its median is more than the
threshold (5% unless `--threshold` says otherwise) above the reference's,
`IMPROVEMENT` when it is more than that below it, and `neutral` otherwise. The
labels describe the difference between two runs and are not a significance
test; the two CV columns are each run's own spread, not the spread between the
runs.

The reference CSV is a run of Step 1's command with the clocks locked, made
just before Step 1's run. Its `gitHash` column reads `unknown`, which the
harness records when `git describe` fails in the directory the run starts in,
as it does outside a git checkout; its `hostname` column holds `kalex`, this
board's host name.

## See Also

- [GPU Guide](../../docs/GPU_GUIDE.md) -- the GPU harness in full
- [Reference Rig: NVIDIA Jetson AGX Thor](../../docs/rigs/RIG_THOR_AGX.md)
- [Shared Examples](../README.md#shared-examples) -- the SAXPY example and its tests
