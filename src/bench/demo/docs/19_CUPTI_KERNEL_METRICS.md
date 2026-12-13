# Demo 19: GPU Kernel Metrics

**Reference rig:** [NVIDIA Jetson AGX Thor](../../docs/rigs/RIG_THOR_AGX.md)
**Build:** Release
**Example:** `saxpy`, through demo 02's two kernel tests (see [Shared Examples](../README.md#shared-examples))
**Tools:** Nsight Systems 2025.3.2, CUDA 13.0 (`cuobjdump`, CUPTI)

## Overview

A GPU kernel test writes one CSV row, and its GPU columns come from four
places: CUDA events around the launches, CUPTI's records of an untimed batch
of the same launch, an estimate the harness makes from the launch shape, and
NVML's readings of the device. They cover different things, and each can be
missing for its own reason. This walkthrough reads the rows of the SAXPY
kernel at one and at 256 threads per block, column by column: where each value
comes from, what it covers, and what an empty cell means. On this rig NVML
answers none of the readings the harness asks for, so its cells are empty, and
the run says so.

## What a GPU Kernel Test Records

A kernel test hands the harness a launch, and measures it with
`perf.cudaKernel(launch).withLaunchConfig(grid, block).measure()`:

- **CUDA events.** In each of `--repeats` repeats the harness records an
  event on the test's stream, makes `--cycles` launches, and records a second
  event. The time between the two, divided by the cycle count, is one sample
  of the time per launch.
- **CUPTI**, the profiling interface NVIDIA's tools use, records the kernels of
  an untimed batch the harness launches after the measured repeats, one call
  per cycle and at most 1,000, with the registers and shared memory each launch
  was given; it records none of the measured launches.
- **NVML**, the driver's management library, is read once just before the
  measured repeats and once just after them: clocks, power and temperature.
- **The occupancy estimate**, computed by the harness from the launch
  configuration that `withLaunchConfig` declares and the device's limits.

The test's warmup runs before all of this.

**In Vernier:** no flag. Every kernel test of a GPU build does this, and
`--csv` writes the row. A cell its source cannot fill (a build without
CUPTI, CUPTI standing down for an Nsight session, NVML that does not answer)
is empty, never 0, and the run says so on stderr: CUPTI standing down and
what else holds for the whole run once per process, and what concerns one
measurement with the test's name.

**Needs:** a CUDA device, the toolkit on `PATH`, and a GPU build: see the
rig's [setup](../../docs/rigs/RIG_THOR_AGX.md#2-one-time-setup) and
[build](../../docs/rigs/RIG_THOR_AGX.md#3-build). CUPTI and NVML are optional;
`-DVERNIER_USE_CUPTI=OFF` and `-DVERNIER_USE_NVML=OFF` build without them.

## The Example

Demo 02 ([`02_NsightProfiler_Demo.cu`](../gpu/02_NsightProfiler_Demo.cu)),
walkthrough 11's demo, times the bare SAXPY kernel in the launch shapes of the
example's two GPU versions: `NsightProfiler.KernelOneThreadPerBlock`, 1,048,576
blocks of one thread, and `NsightProfiler.Kernel256ThreadsPerBlock`, 4,096
blocks of 256, both over 1,048,576 floats already on the device. Both tests go
through one function:

```cpp
ub::PerfGpuResult measureKernelShape(ub::PerfGpuCase& perf, const DeviceVectors& device,
                                     int threadsPerBlock, const char* label) {
  const auto LAUNCH = [&device, threadsPerBlock](cudaStream_t s) {
    ubd::launchSaxpy(A, device.x(), device.y(), N, threadsPerBlock, s);
  };
  perf.cudaWarmup(LAUNCH);
  return perf.cudaKernel(LAUNCH, label)
      .withLaunchConfig(gridFor(threadsPerBlock), dim3(threadsPerBlock))
      .measure();
}
```

and the kernel is the example's, one element per thread
([`SaxpyKernel.cu`](../examples/saxpy/src/SaxpyKernel.cu)):

```cpp
__global__ void saxpyKernel(float a, const float* x, float* y, std::size_t n) {
  const std::size_t I = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (I < n) {
    y[I] = a * x[I] + y[I];
  }
}
```

The tests declare no transfer, so each row is the kernel alone. Walkthrough 11
profiles these two shapes; this one reads what their CSV rows say.

## Step 1: Measure

Run the two kernel tests inside the rig document's
[measurement procedure](../../docs/rigs/RIG_THOR_AGX.md#4-running-a-measurement):
the clocks locked with `jetson_clocks` and restored afterwards, the host thread
on core 13. From the source tree, after the rig's build:

```bash
taskset -c 13 ./build/bin/ptests/BenchDemo_Gpu_02_NsightProfiler --gtest_filter='NsightProfiler.Kernel*' --cycles 20 --repeats 10 --csv kernel_metrics.csv
```

The CSV lands in the working directory, under the name given; the demo writes
nothing else. Captured output:

```
Note: Google Test filter = NsightProfiler.Kernel*
[==========] Running 2 tests from 1 test suite.
[----------] Global test environment set-up.
[----------] 2 tests from NsightProfiler
[ RUN      ] NsightProfiler.KernelOneThreadPerBlock
[gpu] NVML reported no SM clock, maximum SM clock, power draw, power limit or GPU temperature (Not Supported): smClockMHz, throttling, powerDrawW, powerLimitW, temperatureC and temperatureDeltaC stay empty.
[NsightProfiler.KernelOneThreadPerBlock]  2994.106 us/call  CV=0.0%  ~334 calls/s  (p10=2993.820 p90=2994.732 sd=0.495)
[       OK ] NsightProfiler.KernelOneThreadPerBlock (881 ms)
[ RUN      ] NsightProfiler.Kernel256ThreadsPerBlock
[NsightProfiler.Kernel256ThreadsPerBlock]  20.622 us/call  CV=0.7%  ~48.5K calls/s  (p10=20.561 p90=20.870 sd=0.151)
[       OK ] NsightProfiler.Kernel256ThreadsPerBlock (28 ms)
[----------] 2 tests from NsightProfiler (909 ms total)

[----------] Global test environment tear-down
[==========] 2 tests from 1 test suite ran. (909 ms total)
[  PASSED  ] 2 tests.

=========================================================================================
Test                                      Median (us)     CV%     Calls/s  Status
-----------------------------------------------------------------------------------------
NsightProfiler.KernelOneThreadPerBlock       2994.106    0.0%         334  OK
NsightProfiler.Kernel256ThreadsPerBlock        20.622    0.7%       48.5K  OK
-----------------------------------------------------------------------------------------
2 tests | 2 stable | 0 unstable
```

What to read: the `[gpu]` line first. It holds for the whole run, so it is
printed once, at the first measurement, and it names the six NVML cells that
stay empty in both rows and why: NVML on this rig answers `Not Supported` to
each reading. Then the medians: 2,994.1 us per launch at one thread per block,
20.62 us at 256, 145.2 times as long.

## Step 2: Read the GPU Columns

The GPU columns of both rows, by name, one column per line (`-` is an empty
cell):

```bash
awk -F, -v cols=test,wallMedian,kernelTimeUs,transferTimeUs,h2dBytes,d2hBytes,occupancy,cuptiKernelLaunches,cuptiRegistersMedian,cuptiRegistersMax,cuptiStaticSmemBytes,cuptiDynamicSmemBytes,smClockMHz,throttling,powerDrawW,powerLimitW,temperatureC,temperatureDeltaC,speedupVsCpu,memBandwidthGBs '
  NR == 1 { for (i = 1; i <= NF; i++) col[$i] = i; next }
  { for (i = 1; i <= NF; i++) cell[NR, i] = ($i == "" ? "-" : $i) }
  END { n = split(cols, name, ",")
        for (k = 1; k <= n; k++) { line = name[k]; for (r = 2; r <= NR; r++) line = line " " cell[r, col[name[k]]]; print line } }' \
  kernel_metrics.csv | column -t
```

```
test                   NsightProfiler.KernelOneThreadPerBlock  NsightProfiler.Kernel256ThreadsPerBlock
wallMedian             2994.11                                 20.6216
kernelTimeUs           2994.105530                             20.621600
transferTimeUs         0.000000                                0.000000
h2dBytes               0                                       0
d2hBytes               0                                       0
occupancy              0.500000                                1.000000
cuptiKernelLaunches    20                                      20
cuptiRegistersMedian   16                                      16
cuptiRegistersMax      16                                      16
cuptiStaticSmemBytes   0                                       0
cuptiDynamicSmemBytes  0                                       0
smClockMHz             -                                       -
throttling             -                                       -
powerDrawW             -                                       -
powerLimitW            -                                       -
temperatureC           -                                       -
temperatureDeltaC      -                                       -
speedupVsCpu           -                                       -
memBandwidthGBs        -                                       -
```

The header row names the rest: the device and its compute capability, the
multi-GPU columns, which a single-GPU test leaves empty except `deviceId`, the
device it ran on, and `deviceCount`, 1, and the unified-memory columns, empty
in a run without `--capture-um`.

## Where Each Column Comes From

| Column                                          | Source                                                                                                                                            | What it covers                                                                                             | Here                                                       |
| ----------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------- |
| `kernelTimeUs`                                  | CUDA events before the first and after the last of `--cycles` launches, divided by the cycle count; the median of the `--repeats` samples         | the stream from the first launch to the end of the last, per launch: the kernels and any time between them | 2,994.1 and 20.62 us                                       |
| `wallMedian`                                    | the same samples, plus each repeat's copy legs                                                                                                    | one call: the copies in, one launch, the copies out                                                        | the kernel time, to the printed digits: no copies declared |
| `transferTimeUs`, `h2dBytes`, `d2hBytes`        | event pairs around the copies the test declares, and their bytes                                                                                  | declared copies only                                                                                       | 0: none declared, so none timed                            |
| `occupancy`                                     | the harness's estimate (below)                                                                                                                    | the launch configuration and the device's limits, not the run                                              | 0.5 and 1.0                                                |
| `cuptiKernelLaunches`                           | CUPTI's records of an untimed batch the harness launches after the measured repeats                                                               | one call per cycle, at most 1,000; not the timed launches or the warmup                                    | 20: one call for each of the 20 cycles                     |
| `cuptiRegistersMedian`, `cuptiRegistersMax`     | the records' registers per thread                                                                                                                 | what each thread was allocated at launch                                                                   | 16; the compiler's count is 10 (Step 3)                    |
| `cuptiStaticSmemBytes`, `cuptiDynamicSmemBytes` | the records' static and dynamic shared memory per block                                                                                           | the kernel's `__shared__` arrays, and what the launch asked for                                            | 0: the kernel declares none and the launch asks for none   |
| `smClockMHz`, `throttling`                      | NVML: the SM clock at the end of the measured repeats; whether it fell more than 10% from start to end (only when the maximum clock was read too) | two instants, not the window between them                                                                  | empty: `Not Supported`                                     |
| `powerDrawW`, `powerLimitW`                     | NVML: the power reading at the end of the measured repeats, for a window of 1.5 s or more; the power limit                                        | the endpoint reading, not the energy the measurement used                                                  | empty: `Not Supported`                                     |
| `temperatureC`, `temperatureDeltaC`             | NVML: the GPU temperature at the end, and end minus start                                                                                         | two instants                                                                                               | empty: `Not Supported`                                     |
| `speedupVsCpu`                                  | a CPU baseline the test or its suite measured, over `wallMedian` ([walkthrough 10](10_GPU_BASIC_WORKFLOW.md))                                     | tests with a baseline                                                                                      | empty: these tests have none                               |
| `memBandwidthGBs`                               | the declared copies' bytes over their time                                                                                                        | declared copies only                                                                                       | empty: none declared                                       |

**An empty cell is a statement, not a zero.** A source that has nothing for a
cell leaves it empty. Where something stops a source (a build without it, a
device that does not answer, a test without a launch configuration), the run
names the cells in a `[gpu] ... stay empty.` line: once per process for what
holds for the whole run, as Step 1's NVML line does, and with the test's name
for one measurement. Cells a test has nothing to measure for (a speedup
without a baseline, a bandwidth without a transfer) are empty without a line.
The copy cells are the exception: a test that declares no copy gets 0 in
`transferTimeUs`, `h2dBytes` and `d2hBytes`, the time and bytes of no copies,
and the harness times nothing for them.

**`kernelTimeUs` is measured.** The events time the test's stream, so the
cell includes whatever the stream does between one kernel and the next; for
a 3 ms kernel that is nothing to speak of, and Step 4 shows it for a 22 us
one. It is the time per launch when launches run back to back, which is how
the test runs them.

**`occupancy` is not measured.** The harness divides the warps that blocks of
this shape can keep resident on an SM by the warps an SM can hold. An SM of
this GPU holds 1,536 threads (48 warps) and at most 24 blocks, limits
walkthrough 11's Nsight Compute report reads too. One thread per block is one
warp per block, and 24 blocks are 24 warps: 0.5. Blocks of 256 threads are 8
warps each, and 6 of them fill the 1,536 threads: 48 warps, 1.0.
The estimate counts the warps an SM holds, a block's threads rounded up to
whole warps, the SM's block limit and the dynamic shared memory the launch
declares, taken in 128-byte units with the runtime's reserve for each block;
it counts no registers and no static shared memory, and it knows nothing of
how the kernel then runs. Nsight Compute measures the
occupancy a kernel achieves; walkthrough 11 reads it for these two shapes
([Step 4 there](11_NSIGHT_PROFILER.md#step-4-what-limits-the-kernel-nsight-compute)),
below the estimate in both. In code the estimate is
`OccupancyMetrics::achievedOccupancy`; despite the name, it is this estimate.

**The `cupti*` cells are records of an untimed batch.** After the measured
repeats the harness calls the test's launch once more for each cycle, at most
1,000 times, and CUPTI records the kernels of that batch: 20 launches here,
the timed launches and the warmup excluded. The registers are what each thread
was given at launch: 16 per thread, where the kernel compiles to 10 (Step 3).
Turning the collector off changes the times by little here. With it off (the
override in [If It Does Not Match](#if-it-does-not-match)), the kernel read
2,995.9 us at one thread per block and 20.58 us at 256; with it on, the five
locked runs [What Should Reproduce](#what-should-reproduce) counts read
2,987.8 to 2,994.1 us and 20.58 to 20.62 us. The one-thread kernel with it off
is 1.8 us above the slowest of them, less than the 6.3 us they spread over.

**The NVML cells are readings at the window's ends.** NVML is read once at
each end of the measured repeats: the clock and temperature cells are the
end's readings, and `powerDrawW` is the endpoint reading, NVML's power reading
taken at the end, not an energy trace or an average over the window. Vernier
publishes it only for a window of 1.5 s or more, a rule of its own. On this
rig NVML finds the device, which it looks up by the CUDA device's UUID, and
answers `Not Supported` to every reading, so all six cells are empty. On a GPU
whose NVML answers, they are filled, the power draw only for a long enough
window. Step 1's windows are shorter: 200 launches of 2,994 us, about 0.6 s,
at one thread per block, and about 4 ms at 256. On such a GPU its `powerDrawW`
stays empty, and the run says so once, in a `[gpu]` line of its own.

## Step 3: The Registers as Compiled

```bash
cuobjdump --dump-resource-usage ./build/bin/ptests/BenchDemo_Gpu_02_NsightProfiler
```

Captured output, with the lines above the kernel's entry cut:

```
...
Resource usage:
 Common:
  GLOBAL:0
 Function _ZN7vernier5bench4demo47_GLOBAL__N__c239d6f4_14_SaxpyKernel_cu_2e849e8111saxpyKernelEfPKfPfm:
  REG:10 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:928 TEXTURE:0 SURFACE:0 SAMPLER:0
```

The compiler gave the kernel 10 registers per thread and no shared memory
(`REG:10`, `SHARED:0`); the CSV says 16. The two counts come from different
places, and neither API says how one follows from the other. CUDA documents
the compiled count, which a program reads as `cudaFuncAttributes::numRegs`, as
the registers each thread of the function uses; CUPTI documents its record's
`registersPerThread`, whose median and maximum over the batch's launches are
`cuptiRegistersMedian` and `cuptiRegistersMax`, as the registers each thread
executing the kernel requires. In this Release build on this GPU, the 10
compiled registers read 16, the count rounded up to a multiple of 8. Read the
column as CUPTI's count for the launch, and the compiler's report for the
count the code needs.

## Step 4: Against Nsight Systems' Kernel Durations

The events time the stream; Nsight Systems records each kernel's own start
and end. With the clocks still locked, run each shape under it:

```bash
source build/.env
bench run ./build/bin/ptests/BenchDemo_Gpu_02_NsightProfiler --profile nsight -- \
  --gtest_filter=NsightProfiler.KernelOneThreadPerBlock --cycles 20 --repeats 3
```

Captured output, with GoogleTest's opening and closing lines cut, and the
lines nsys prints as it writes the report:

```
Running: nsys profile -o bench-out/BenchDemo_Gpu_02_NsightProfiler.nsight/profile -t cuda,nvtx --force-overwrite true ./build/bin/ptests/BenchDemo_Gpu_02_NsightProfiler --profile nsight --gtest_filter=NsightProfiler.KernelOneThreadPerBlock --cycles 20 --repeats 3
...
[ RUN      ] NsightProfiler.KernelOneThreadPerBlock

[WARN] Profiler 'nsight': unverified: nsys started this process and writes its report when the process exits; whether it captured the benchmark's GPU work is not checked from inside the process

[nsight] this process runs under nsys, which writes the report when the process exits.
[gpu] in-process CUPTI collection disabled for this run (external Nsight session or VERNIER_DISABLE_CUPTI); CUPTI CSV columns will be empty.
[gpu] NVML reported no SM clock, maximum SM clock, power draw, power limit or GPU temperature (Not Supported): smClockMHz, throttling, powerDrawW, powerLimitW, temperatureC and temperatureDeltaC stay empty.
[NsightProfiler.KernelOneThreadPerBlock]  2888.096 us/call  CV=0.1%  ~346 calls/s  (p10=2887.758 p90=2890.579 sd=1.572)
[       OK ] NsightProfiler.KernelOneThreadPerBlock (412 ms)
...
[bench] nsight wrote bench-out/BenchDemo_Gpu_02_NsightProfiler.nsight/profile.nsys-rep (127340 bytes)
[nsight] wrote the nsys stats summaries into bench-out/BenchDemo_Gpu_02_NsightProfiler.nsight
```

Under `nsys` the in-process CUPTI collector stands down, and says so:
registered beside `nsys`, it would keep `nsys` from recording the kernels. The
kernels as the GPU ran them,
`bench-out/BenchDemo_Gpu_02_NsightProfiler.nsight/cuda_gpu_kern_sum.txt`, with
the lines above the table cut (`nsys stats` naming the SQLite file it exports
and the report script it runs, and the report's title):

```
...
 Time (%)  Total Time (ns)  Instances   Avg (ns)     Med (ns)    Min (ns)   Max (ns)   StdDev (ns)                                             Name
 --------  ---------------  ---------  -----------  -----------  ---------  ---------  -----------  ------------------------------------------------------------------------------------------
    100.0      205,293,440         71  2,891,456.9  2,888,992.0  2,858,272  3,239,616     43,174.6  vernier::bench::demo::<unnamed>::saxpyKernel(float, const float *, float *, unsigned long)
```

The same command with `--gtest_filter=NsightProfiler.Kernel256ThreadsPerBlock`
removes the report and the summaries the run before left, saying so, and
writes the other shape's in their place. Its output, cut to those lines and
the result line:

```
[bench] removed bench-out/BenchDemo_Gpu_02_NsightProfiler.nsight/profile.nsys-rep from a previous run
[bench] removed bench-out/BenchDemo_Gpu_02_NsightProfiler.nsight/profile.sqlite from a previous run
[bench] removed bench-out/BenchDemo_Gpu_02_NsightProfiler.nsight/cuda_gpu_kern_sum.txt from a previous run
[bench] removed bench-out/BenchDemo_Gpu_02_NsightProfiler.nsight/cuda_api_sum.txt from a previous run
[bench] removed bench-out/BenchDemo_Gpu_02_NsightProfiler.nsight/cuda_gpu_mem_size_sum.txt from a previous run
[bench] removed bench-out/BenchDemo_Gpu_02_NsightProfiler.nsight/cuda_gpu_mem_time_sum.txt from a previous run
...
[NsightProfiler.Kernel256ThreadsPerBlock]  24.816 us/call  CV=0.5%  ~40.3K calls/s  (p10=24.694 p90=24.952 sd=0.131)
...
```

Its `cuda_gpu_kern_sum.txt`, cut the same way:

```
...
 Time (%)  Total Time (ns)  Instances  Avg (ns)  Med (ns)  Min (ns)  Max (ns)  StdDev (ns)                                             Name
 --------  ---------------  ---------  --------  --------  --------  --------  -----------  ------------------------------------------------------------------------------------------
    100.0        1,618,912         71  22,801.6  22,432.0    22,336    40,288      2,250.6  vernier::bench::demo::<unnamed>::saxpyKernel(float, const float *, float *, unsigned long)
```

Each test ran 71 kernels: 11 warmup launches and the 60 measured (20 cycles
times 3 repeats). Within each run:

| Shape                 | events, per launch | Nsight Systems, median kernel | difference |
| --------------------- | ------------------ | ----------------------------- | ---------- |
| one thread per block  | 2,888.1 us         | 2,889.0 us                    | 0.03%      |
| 256 threads per block | 24.82 us           | 22.43 us                      | 2.4 us     |

For the 3 ms kernel the two agree. For the 22 us kernel the events also hold
the time on the stream between one kernel and the next, which a kernel's own
duration leaves out: 2.4 us a launch here.

Both runs also differ from Step 1's run without a profiler: 24.82 against
20.62 us at 256 threads, 2,888 against 2,994 us at one. A run under a profiler
is a run of its own, so set `kernelTimeUs` against the kernel durations of the
same run.

## What Should Reproduce

| Reading                                    | On this rig                                                                                                      | Elsewhere                                                                  |
| ------------------------------------------ | ---------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| one thread vs 256 per block, per launch    | 145.2x; 144.9x to 145.4x over five runs, clocks locked; 141.4x to 145.2x over three, clocks left to the governor | one thread per block stays far slower; the size depends on the GPU         |
| `cuptiKernelLaunches`                      | 20 in both rows (`--cycles`, at most 1,000)                                                                      | the same wherever CUPTI collects                                           |
| `cuptiRegistersMedian` / compiled          | 16 / 10                                                                                                          | the compiled count depends on the compiler and architecture                |
| `occupancy`                                | 0.5 and 1.0                                                                                                      | depends on the SM's limits                                                 |
| NVML cells                                 | all six empty, `Not Supported`                                                                                   | filled where NVML answers; `powerDrawW` only for a window of 1.5 s or more |
| `kernelTimeUs` vs Nsight Systems, same run | 0.03 to 0.13% apart at one thread per block; 2.4 to 3.5 us a launch apart at 256 (three runs of each)            | close for long kernels; the gap between launches shows on short ones       |
| absolute times                             | 2,994.1 / 20.62 us                                                                                               | will differ                                                                |

The eight runs are Step 1's command: Step 1's own, the reference and three
more with the clocks locked, and three with the clocks left to the governor.
The non-timing cells were the same in all eight. The three runs of each shape
under Nsight Systems are Step 4's and two more of the same commands. The
ranges describe those runs; another run can land outside them. The 256-thread
kernel is the noisiest reading on the page: its within-run CV ran from 0.3% to
1.1% over the locked runs and from 2.1% to 3.2% with the clocks left to the
governor, against 0.0% for the one-thread kernel.

## If It Does Not Match

- **The `cupti*` cells are empty.** The common causes each say so. Inside an
  Nsight session (Step 4), or with `VERNIER_DISABLE_CUPTI=1`, the run prints a
  line saying so, once. Step 1's command with the override, writing a CSV of
  its own:

  ```bash
  VERNIER_DISABLE_CUPTI=1 taskset -c 13 ./build/bin/ptests/BenchDemo_Gpu_02_NsightProfiler --gtest_filter='NsightProfiler.Kernel*' --cycles 20 --repeats 10 --csv cupti_off.csv
  ```

  Its output, with the lines before the first test and after the second
  result cut:

  ```
  ...
  [ RUN      ] NsightProfiler.KernelOneThreadPerBlock
  [gpu] in-process CUPTI collection disabled for this run (external Nsight session or VERNIER_DISABLE_CUPTI); CUPTI CSV columns will be empty.
  [gpu] NVML reported no SM clock, maximum SM clock, power draw, power limit or GPU temperature (Not Supported): smClockMHz, throttling, powerDrawW, powerLimitW, temperatureC and temperatureDeltaC stay empty.
  [NsightProfiler.KernelOneThreadPerBlock]  2995.922 us/call  CV=0.0%  ~334 calls/s  (p10=2995.541 p90=2996.295 sd=0.340)
  [       OK ] NsightProfiler.KernelOneThreadPerBlock (805 ms)
  [ RUN      ] NsightProfiler.Kernel256ThreadsPerBlock
  [gpu] in-process CUPTI collection disabled for this run (external Nsight session or VERNIER_DISABLE_CUPTI); CUPTI CSV columns will be empty.
  [NsightProfiler.Kernel256ThreadsPerBlock]  20.580 us/call  CV=0.8%  ~48.6K calls/s  (p10=20.534 p90=20.942 sd=0.172)
  ...
  ```

  In its `cupti_off.csv` the five `cupti*` cells of both rows are empty. A
  build without CUPTI (`-DVERNIER_USE_CUPTI=OFF`, or a toolkit without the
  library) prints, once:

  ```
  [gpu] this build has no CUPTI: cuptiKernelLaunches, cuptiRegistersMedian, cuptiRegistersMax, cuptiStaticSmemBytes and cuptiDynamicSmemBytes stay empty.
  ```

  The timing cells are measured either way, since the events time the repeats
  whatever the collector does: the override run read 2,995.9 and 20.58 us.

- **`occupancy` is empty.** A kernel measured without `withLaunchConfig` has
  no launch shape to estimate from, and the run names it at each measurement.
  A test of the harness's own measures such a kernel, in a case whose suite
  name it numbers:

  ```bash
  ./build/bin/tests/TestBenchGpu --gtest_filter=PerfGpuHarnessTest.BandwidthCellOnlyWhenBytesMoved
  ```

  Its output, cut to the line its first measurement prints:

  ```
  ...
  [gpu] GpuBandwidth0.Kernel declares no launch configuration (.withLaunchConfig(grid, block)), so its occupancy stays empty.
  ...
  ```

- **No CSV was written.** A `--csv` the run cannot write stops it before any
  test runs, with exit status 2. Step 1's command with
  `--csv results/kernel_metrics.csv`, in a folder that has no `results/`,
  prints only:

  ```
  [csv] cannot write --csv 'results/kernel_metrics.csv': No such file or directory
  ```

  Create the directory, or give a path in an existing one.

- **`bench run --profile nsight` stops at once.** `nsys` keeps its files in
  `/tmp/nvidia`, and a run as root, as `--profile ncu` runs on this rig
  ([Nsight Compute](../../docs/rigs/RIG_THOR_AGX.md#2-one-time-setup)), can
  leave that folder root's. An ordinary user's `nsys` then cannot write there,
  and Step 4's command fails:

  ```
  Running: nsys profile -o bench-out/BenchDemo_Gpu_02_NsightProfiler.nsight/profile -t cuda,nvtx --force-overwrite true ./build/bin/ptests/BenchDemo_Gpu_02_NsightProfiler --profile nsight --gtest_filter=NsightProfiler.KernelOneThreadPerBlock --cycles 20 --repeats 3
  Failed to create directory "/tmp/nvidia/nsight_systems": Permission denied

  NOTE: If you are using a system that does not allow writing to "/tmp" or
  where the "/tmp" directory has limited storage you can use the TMPDIR environment
  variable to set a different location.
  Error: the benchmark exited with status 1
  ```

  Run with `TMPDIR` set to a folder of your own
  (`export TMPDIR=$(mktemp -d)`). Root's folder holds the working files of any
  Nsight tool running as root, so remove it (`sudo rm -rf -- /tmp/nvidia`) only
  when none is running.

## Check Against the Reference

```bash
bench compare src/bench/demo/reference/thor/19_cupti_kernel_metrics.csv kernel_metrics.csv
```

Captured output, with Step 1's `kernel_metrics.csv` as the candidate:

```
Test                                         Baseline     Candidate       Delta         %   Base CV   Cand CV        Result
---------------------------------------  ------------  ------------  ----------  --------  --------  --------  ------------
NsightProfiler.Kernel256ThreadsPerBlock      20.58400      20.62160    +0.03760     +0.2%      1.1%      0.7%  neutral
NsightProfiler.KernelOneThreadPerBlock     2992.71000    2994.11000    +1.40000     +0.0%      0.0%      0.0%  neutral

  2 neutral

  Labels compare the median change against the 5.0% threshold.
  They describe the difference between two runs, not a significance test;
  the CV of each run is its own spread, not the spread between the runs.
```

The reference CSV is a run of Step 1's command on this rig with the clocks
locked, one of the five What Should Reproduce counts. Its `gitHash` cells read
`unknown`: the harness records what `git describe` prints in the folder the
run starts in, and `unknown` where that fails, as it does outside a git
checkout. Its `hostname` cells hold the board's host name, `kalex`.

## What Keeps This Page True

- `KernelColumns.MatchTheirSources`, a test program of its own beside the demo
  ([`02_NsightProfiler_KernelColumns_uTest.cpp`](../gpu/utst/02_NsightProfiler_KernelColumns_uTest.cpp),
  built as `TestDemoKernelColumns`), runs demo 02's two kernel tests with
  `--csv` and holds each row to this page: `kernelTimeUs` equal to
  `wallMedian`; the copy columns 0; `occupancy` equal to the harness's estimate
  for the row's block; one CUPTI record per call of the batch, a median and a
  maximum register count equal to each other and to one of the two forms Step 3
  records, the compiled count or that count rounded up to a multiple of 8 (any
  other value fails, one between the two included), the kernel's static shared
  memory and no dynamic, or, in a build without CUPTI, the five cells stated
  empty; every cell the run states empty empty, every NVML cell it does not
  state a reading, and `speedupVsCpu`, `memBandwidthGBs` and the multi-GPU and
  unified-memory cells empty. It compares no timing. It skips only without a
  CUDA device or inside an Nsight session, saying which, and a failing run
  keeps its files and names the folder. The two register forms are what the
  check accepts, not what CUDA or CUPTI promise: a build that reads another
  form fails the check.
- Demo 02's two kernel tests fail if the occupancy estimate stops matching
  their shapes, and the SAXPY example's unit tests, in `TestDemoSaxpy`,
  hold its versions to the same answers.

An ordinary test run includes the check, and every test it runs should pass:

```bash
ctest --test-dir build -L demo
```

On this rig, run as an ordinary user, the label selects 177 tests. 170 pass,
`KernelColumns.MatchTheirSources` among them. Six skip, each saying why: the
two jemalloc checks (this rig's jemalloc is built without profiling), the
bpftrace check (the kernel has no `syscalls` tracepoints), the RAPL check
(RAPL reads Intel's energy registers), the NVTX check (`nsys` could not write
`/tmp/nvidia`, the state [If It Does Not Match](#if-it-does-not-match)
describes) and the bank-conflict check (Nsight Compute may not read the GPU's
counters as this user). One fails, walkthrough 16's
`OffCpu.CapturesTheLockWait`: of the coarse-lock case's 1,092 sleeping
switch-outs it finds none in the lock under `addUnderCoarseLock`. The one
stack it resolves is the main thread's wait in `std::thread::join`; the other
1,086 switch-outs' stacks are unresolved addresses.

The demo's timing tests are not registered: what they measure belongs to the
machine they run on.

## See Also

- [Demo 10: GPU Basic Workflow](10_GPU_BASIC_WORKFLOW.md) -- the GPU harness,
  its timing columns and the CPU baseline
- [Demo 11: Nsight Systems and Nsight Compute](11_NSIGHT_PROFILER.md) -- the
  same two shapes under both tools, and the occupancy Nsight Compute measures
- [GPU Guide: understanding occupancy](../../docs/GPU_GUIDE.md#understanding-occupancy)
- [Reference Rig: NVIDIA Jetson AGX Thor](../../docs/rigs/RIG_THOR_AGX.md)
