# Demo 11: Nsight Systems and Nsight Compute

**Reference rig:** [NVIDIA Jetson AGX Thor](../../docs/rigs/RIG_THOR_AGX.md)
**Build:** Release
**Example:** `saxpy` (see [Shared Examples](../README.md#shared-examples))
**Tools:** Nsight Systems 2025.3.2, Nsight Compute 2025.3.1

## Overview

Two NVIDIA tools, two questions. Nsight Systems records what happened and
when: every CUDA call, copy and kernel of a run. Nsight Compute takes one
kernel and measures what limits it. On the SAXPY example's two GPU versions,
Nsight Systems shows `G0` allocating and freeing its buffers on every call and
spending most of each call in its kernel; Nsight Compute shows why that kernel
is slow: it runs one thread per block, so 31 of the 32 lanes of every warp sit
idle and at most half of the warps an SM can hold are resident.

## What are Nsight Systems and Nsight Compute?

- **Nsight Systems (`nsys`)** starts the program, records its CUDA calls, the
  copies and kernels on the GPU, and NVTX ranges with their times, and writes a
  report (`.nsys-rep`) when the program exits. Reach for it first:
  it says where a run's time goes. It does not say why a kernel is slow.
- **Nsight Compute (`ncu`)** stops at each kernel launch and replays the
  kernel several times (ten passes per launch here) to read the GPU's
  performance counters: launch shape, occupancy, throughput, and rules that
  name what limits the kernel. The replays make a profiled launch take about a
  second on this rig, so give it a handful of launches, and take the timings
  from a run without it.

**In Vernier:** `--profile nsight` (or its alias `nsys`) and `--profile ncu`.
Neither tool can attach to a process that is already running, so the process
has to start under the tool. `bench run` does that:

- `bench run <binary> --profile nsight` runs the binary under
  `nsys profile -t cuda,nvtx` and writes
  `bench-out/<binary>.nsight/profile.nsys-rep`, the SQLite export next to it,
  and four summaries read from it (`cuda_gpu_kern_sum.txt`, `cuda_api_sum.txt`,
  `cuda_gpu_mem_time_sum.txt`, `cuda_gpu_mem_size_sum.txt`). Each measured test
  gets an NVTX range named after the test, opened when its measurement starts
  and closed when it ends.
- `bench run <binary> --profile ncu` runs it under
  `ncu --target-processes all` and writes
  `bench-out/<binary>.ncu/kernel_profile.ncu-rep`.

A binary started with `--profile nsight` but without a tool around it
captures nothing: its tests run, and the run fails (exit status 4 when they
pass), printing the command that would capture it (see
[If It Does Not Match](#if-it-does-not-match)). A wrap typed by hand, such as
`nsys profile ... <binary> --profile nsight`, works too, but writes only the
report: run `nsys stats` on it yourself.

The GPU harness also has its own CUPTI collector, which fills the CSV's
`cupti*` columns. The collector and an Nsight tool get in each other's way; the
harness's source ([`ProfilerEnv.hpp`](../../inc/ProfilerEnv.hpp)) gives the
reason: with the collector registered, an Nsight Systems 2025.3.2 report holds
no kernels, and under Nsight Compute 2025.3.1 the collector records nothing.
So the collector stands down when the process runs inside an Nsight session:
`bench run`'s wrap, which it recognizes by the variable `bench run` sets, or a
wrap typed by hand, which it recognizes by the `NSYS_PROFILING_SESSION_ID` or
`NV_NSIGHT_INJECTION_PORT_BASE` variable those versions put in the program's
environment. It says so on stderr once, and the `cupti*` cells of that run
are empty (the line as Step 4's run prints it):

```
[gpu] in-process CUPTI collection disabled for this run (external Nsight session or VERNIER_DISABLE_CUPTI); CUPTI CSV columns will be empty.
```

A tool version that does not set those variables is not recognized: set
`VERNIER_DISABLE_CUPTI=1` for that run. The variable takes 1, true, yes or on
to turn the collector off, and 0, false, no, off or an empty value to leave it
on, in any case; no value keeps it on inside a session, and any other value
stops the GPU tests with a configuration error that lists these. A `--profile`
value alone does not turn the collector off.

**Needs:** the CUDA toolkit on `PATH`, with `nsys` and `ncu`, and a GPU build:
see the rig's [setup](../../docs/rigs/RIG_THOR_AGX.md#2-one-time-setup) and
[build](../../docs/rigs/RIG_THOR_AGX.md#3-build). On this rig the GPU's
performance counters are for administrators only, so `ncu` runs under `sudo`.

## The Example

SAXPY, `y = a*x + y` over 1,048,576 floats, driven two ways
([`SaxpyGpu.cpp`](../examples/saxpy/src/SaxpyGpu.cpp)). `G0` does everything
on every call:

```cpp
void saxpyG0(float a, const std::vector<float>& x, std::vector<float>& y) {
  const std::size_t N = x.size();
  const std::size_t BYTES = N * sizeof(float);

  const DeviceBuffer D_X(BYTES, "cudaMalloc x"); // every call
  const DeviceBuffer D_Y(BYTES, "cudaMalloc y");
  // Pageable host memory: the copy cannot overlap anything and blocks here.
  check(cudaMemcpy(D_X.get(), x.data(), BYTES, cudaMemcpyHostToDevice), "HtoD x");
  check(cudaMemcpy(D_Y.get(), y.data(), BYTES, cudaMemcpyHostToDevice), "HtoD y");
  launchSaxpy(a, D_X.get(), D_Y.get(), N, /*threadsPerBlock=*/1, nullptr); // one thread per block
  check(cudaGetLastError(), "launch");
  check(cudaMemcpy(y.data(), D_Y.get(), BYTES, cudaMemcpyDeviceToHost), "DtoH y");
} // both buffers are freed here, every call, however the function leaves
```

`G1` (`SaxpyG1`) allocates two device buffers, two pinned host buffers and a
stream once, in its constructor; a call copies the vectors into the pinned
buffers, queues two copies, the launch at 256 threads per block and the copy
back, and waits once:

```cpp
void SaxpyG1::apply(float a, const std::vector<float>& x, std::vector<float>& y) {
  Impl& s = *impl_;
  const std::size_t BYTES = s.n * sizeof(float);
  std::memcpy(s.hX.get(), x.data(), BYTES);
  std::memcpy(s.hY.get(), y.data(), BYTES);
  check(cudaMemcpyAsync(s.dX.get(), s.hX.get(), BYTES, cudaMemcpyHostToDevice, s.stream.get()),
        "HtoD x");
  check(cudaMemcpyAsync(s.dY.get(), s.hY.get(), BYTES, cudaMemcpyHostToDevice, s.stream.get()),
        "HtoD y");
  launchSaxpy(a, s.dX.get(), s.dY.get(), s.n, /*threadsPerBlock=*/256, s.stream.get());
  check(cudaGetLastError(), "launch");
  check(cudaMemcpyAsync(s.hY.get(), s.dY.get(), BYTES, cudaMemcpyDeviceToHost, s.stream.get()),
        "DtoH y");
  check(cudaStreamSynchronize(s.stream.get()), "sync"); // one wait, at the end
  std::memcpy(y.data(), s.hY.get(), BYTES);
}
```

Both launch the same kernel, one element per thread
([`SaxpyKernel.cu`](../examples/saxpy/src/SaxpyKernel.cu)). The example's unit
tests hold both versions to the CPU loop's answers, and `TestDemoSaxpyDriving`
checks, without a GPU, the CUDA calls each version makes: two allocations and
two frees per `G0` call, five acquisitions once for `G1`, three copies per
call for both, and one thread per block against 256.

The demo ([`02_NsightProfiler_Demo.cu`](../gpu/02_NsightProfiler_Demo.cu)) has
five tests. `G0` and `G1` time one call of each version end to end.
`KernelOneThreadPerBlock` and `Kernel256ThreadsPerBlock` time the bare kernel
in `G0`'s and in `G1`'s launch shape with the GPU harness, and each fails when
the harness's occupancy estimate stops matching its shape: at most 0.5 for one
thread per block, at least 0.75 for 256. `LaunchShapeSpeedup` times both
shapes itself with CUDA events, writes no CSV row, and fails unless one thread
per block is more than 30 times slower. It compares timings, so it stays out of
a run under Nsight Compute. `G0` against `G1` end to end is not asserted: their
ratio depends on what the copies cost, which differs from one GPU to another.

## Step 1: Measure

Inside the rig document's
[measurement procedure](../../docs/rigs/RIG_THOR_AGX.md#4-running-a-measurement)
(clocks locked with `jetson_clocks` and restored afterwards, the host thread on
core 13), from the source tree, after the rig's build:

```bash
taskset -c 13 ./build/bin/ptests/BenchDemo_Gpu_02_NsightProfiler --cycles 20 --repeats 10 --csv nsight_profiler.csv
```

`G0` and the one-thread kernel take milliseconds per call, so give the run a
cycle count; the default of 10,000 cycles per repeat would keep each of them
busy for minutes. Captured output of the reference run, with GoogleTest's
tear-down lines cut and the summary table after them left out:

```
[==========] Running 5 tests from 1 test suite.
[----------] Global test environment set-up.
[----------] 5 tests from NsightProfiler
[ RUN      ] NsightProfiler.G0
[NsightProfiler.G0]  3431.682 us/call  CV=0.8%  ~291 calls/s  (p10=3411.068 p90=3469.468 sd=26.215)
[       OK ] NsightProfiler.G0 (844 ms)
[ RUN      ] NsightProfiler.G1
[NsightProfiler.G1]  629.688 us/call  CV=1.9%  ~1.6K calls/s  (p10=627.038 p90=642.581 sd=12.048)
[       OK ] NsightProfiler.G1 (135 ms)
[ RUN      ] NsightProfiler.KernelOneThreadPerBlock
[gpu] NVML reported no SM clock, maximum SM clock, power draw, power limit or GPU temperature (Not Supported): smClockMHz, throttling, powerDrawW, powerLimitW, temperatureC and temperatureDeltaC stay empty.
[NsightProfiler.KernelOneThreadPerBlock]  2992.498 us/call  CV=0.1%  ~334 calls/s  (p10=2992.327 p90=2994.319 sd=1.501)
[       OK ] NsightProfiler.KernelOneThreadPerBlock (718 ms)
[ RUN      ] NsightProfiler.Kernel256ThreadsPerBlock
[NsightProfiler.Kernel256ThreadsPerBlock]  20.580 us/call  CV=0.4%  ~48.6K calls/s  (p10=20.559 p90=20.665 sd=0.091)
[       OK ] NsightProfiler.Kernel256ThreadsPerBlock (25 ms)
[ RUN      ] NsightProfiler.LaunchShapeSpeedup
[NsightProfiler.LaunchShapeSpeedup]  1 thread/block 2993.779 us/launch  256 threads/block 21.088 us/launch  142.0x
[       OK ] NsightProfiler.LaunchShapeSpeedup (81 ms)
[----------] 5 tests from NsightProfiler (1805 ms total)
...
[  PASSED  ] 5 tests.
```

What to read: `G0` takes 3.43 ms a call and `G1` 0.63 ms, 5.4 times less. The
kernel alone takes 2,992 us in `G0`'s launch shape and 20.6 us in `G1`'s, and
`LaunchShapeSpeedup`, timing both shapes the same way, reads 142.0x. So most of
`G0`'s call is its kernel. The CSV has the harness's view of the two kernel
rows:

```bash
awk -F, 'NR == 1 { for (i = 1; i <= NF; i++) col[$i] = i; print "test wallMedian kernelTimeUs occupancy cuptiKernelLaunches"; next }
         { print $col["test"], $col["wallMedian"], $col["kernelTimeUs"], $col["occupancy"], $col["cuptiKernelLaunches"] }' \
  nsight_profiler.csv | column -t
```

```
test                                     wallMedian  kernelTimeUs  occupancy  cuptiKernelLaunches
NsightProfiler.G0                        3431.68
NsightProfiler.G1                        629.688
NsightProfiler.KernelOneThreadPerBlock   2992.5      2992.497635   0.500000   20
NsightProfiler.Kernel256ThreadsPerBlock  20.58       20.580000     1.000000   20
```

`occupancy` is the harness's estimate from the launch shape and the device's
limits: 0.5 for one thread per block, 1.0 for 256. `G0` and `G1` are timed as
plain calls, so their GPU cells are empty. The CUPTI collector counted the 20
launches of the untimed batch the harness runs after each kernel row's measured
repeats, one for each cycle.

## Step 2: What Happened, and When (Nsight Systems)

With the clocks still locked, run `G0` under Nsight Systems:

```bash
source build/.env
bench run ./build/bin/ptests/BenchDemo_Gpu_02_NsightProfiler --profile nsight -- \
  --gtest_filter=NsightProfiler.G0 --cycles 20 --repeats 3
```

Captured output, with GoogleTest's framing and `nsys`'s progress lines cut,
and the run's absolute folder written `...`:

```
Running: nsys profile -o bench-out/BenchDemo_Gpu_02_NsightProfiler.nsight/profile -t cuda,nvtx --force-overwrite true ./build/bin/ptests/BenchDemo_Gpu_02_NsightProfiler --profile nsight --gtest_filter=NsightProfiler.G0 --cycles 20 --repeats 3
...
[ RUN      ] NsightProfiler.G0

[WARN] Profiler 'nsight': unverified: nsys started this process and writes its report when the process exits; whether it captured the benchmark's GPU work is not checked from inside the process

[nsight] this process runs under nsys, which writes the report when the process exits.
[NsightProfiler.G0]  3354.710 us/call  CV=0.4%  ~298 calls/s  (p10=3347.659 p90=3374.846 sd=14.400)
[       OK ] NsightProfiler.G0 (356 ms)
...
Generated:
        .../bench-out/BenchDemo_Gpu_02_NsightProfiler.nsight/profile.nsys-rep
[bench] nsight wrote bench-out/BenchDemo_Gpu_02_NsightProfiler.nsight/profile.nsys-rep (133133 bytes)
[nsight] wrote the nsys stats summaries into bench-out/BenchDemo_Gpu_02_NsightProfiler.nsight
```

The `[WARN]` line is the harness's readiness report for the profiler request,
printed once per run. The harness knows that `nsys` started the process, from
the variable `bench run` sets for it, but cannot see from inside the process
whether `nsys` captured the GPU work, so it reports the request unverified;
the report is the evidence. After the process exits, `bench run` checks that
the report was written and names its size, then writes the four summaries
beside it, in `bench-out/BenchDemo_Gpu_02_NsightProfiler.nsight/`. Under
`nsys`, `G0` read 3,355 us a call, against 3,432 us in Step 1's run. The two
runs differ in more than the capture: Step 1's is pinned to core 13 and runs
all five tests with ten repeats, this one runs `G0` alone, unpinned, with
three, so the difference does not measure what the capture costs. The `nsys`
run made 61 calls, one warmup and 60 measured. Each summary opens with
`nsys`'s lines on the export it reads, which the tables below leave out.
`cuda_api_sum.txt`, the CUDA calls:

```
 Time (%)  Total Time (ns)  Num Calls   Avg (ns)    Med (ns)  Min (ns)   Max (ns)   StdDev (ns)           Name
 --------  ---------------  ---------  -----------  --------  --------  ----------  -----------  ----------------------
     63.7      184,862,290        183  1,010,176.4  57,769.0    40,481   3,298,047  1,358,301.1  cudaMemcpy
     32.4       94,096,110        122    771,279.6  79,351.5    64,278  84,975,554  7,686,506.8  cudaMalloc
      3.8       10,888,050        122     89,246.3  77,051.0    50,463     863,241     92,918.0  cudaFree
      0.1          379,952         61      6,228.7   4,963.0     4,445      71,898      8,592.4  cudaLaunchKernel
      0.0           33,240          1     33,240.0  33,240.0    33,240      33,240          0.0  cuLibraryLoadData
      0.0            8,598         61        141.0     120.0        74         454         57.0  cuKernelGetName
      0.0              454          1        454.0     454.0       454         454          0.0  cuModuleGetLoadingMode
      0.0              241          1        241.0     241.0       241         241          0.0  cuLibraryGetKernel
```

`cuda_gpu_kern_sum.txt`, the kernels as the GPU ran them:

```
 Time (%)  Total Time (ns)  Instances   Avg (ns)     Med (ns)    Min (ns)   Max (ns)   StdDev (ns)                                             Name
 --------  ---------------  ---------  -----------  -----------  ---------  ---------  -----------  ------------------------------------------------------------------------------------------
    100.0      176,359,328         61  2,891,136.5  2,886,400.0  2,846,048  3,234,176     45,724.1  vernier::bench::demo::<unnamed>::saxpyKernel(float, const float *, float *, unsigned long)
```

`cuda_gpu_mem_time_sum.txt`, the copies as the GPU ran them:

```
 Time (%)  Total Time (ns)  Count  Avg (ns)  Med (ns)  Min (ns)  Max (ns)  StdDev (ns)           Operation
 --------  ---------------  -----  --------  --------  --------  --------  -----------  ----------------------------
     74.4        2,427,104    122  19,894.3  19,552.0    19,040    41,376      2,679.5  [CUDA memcpy Host-to-Device]
     25.6          834,912     61  13,687.1  13,888.0    12,032    15,104        572.9  [CUDA memcpy Device-to-Host]
```

The test's NVTX range is in the report too. `nsys stats` reads any report;
give it `--force-export=true` for one that `bench run` has summarized (see
[If It Does Not Match](#if-it-does-not-match)):

```bash
nsys stats --force-export=true --report nvtx_sum bench-out/BenchDemo_Gpu_02_NsightProfiler.nsight/profile.nsys-rep
```

Its range table, after the same lines on the export:

```
 Time (%)  Total Time (ns)  Instances    Avg (ns)       Med (ns)      Min (ns)     Max (ns)    StdDev (ns)   Style         Range
 --------  ---------------  ---------  -------------  -------------  -----------  -----------  -----------  -------  ------------------
    100.0      201,748,601          1  201,748,601.0  201,748,601.0  201,748,601  201,748,601          0.0  PushPop  :NsightProfiler.G0
```

## Step 3: Read the Report

- **The calls per `G0` call.** 122 `cudaMalloc` and 122 `cudaFree` over 61
  calls: two allocations and two frees on every call, 79 us and 77 us each by
  their medians. The longest `cudaMalloc`, 85 ms, is the process's first CUDA
  runtime call, which pays for setting CUDA up; the medians are the per-call
  cost. 183 `cudaMemcpy`, three per call, each 4.19 MB
  (`cuda_gpu_mem_size_sum.txt`).
- **Where a call's time goes.** The kernel averages 2.89 ms on the GPU, 86% of
  the 3.35 ms call. The two allocations and two frees take about 0.31 ms by
  their medians. The copies take about 53 us on the GPU, but on the timeline
  the host spends about 56 us in each of the two copies to the device, by
  their median. The synchronous `cudaMemcpy` back to the host waits for the
  kernel: on the timeline it takes about 2.92 ms by its median, so read the
  kernel's time from the kernel summary, not from the call that waited for it.
  The `cudaMemcpy` row of `cuda_api_sum.txt` mixes these 61 long calls with the
  122 shorter copies to the device, which is why its average (1.01 ms) is far
  above its median (58 us).
- **The range.** The 201.75 ms range `NsightProfiler.G0` is the measured
  window: on the timeline it holds 60 of the 61 kernels, 120 `cudaMalloc` and
  120 `cudaFree`; the warmup call comes before it.

So `G0` spends its time in the kernel; the allocations and the host's part of
the copies to the device come next.
Nsight Systems does not say why the kernel takes 2.9 ms to add two vectors.
That is Nsight Compute's question.

## Step 4: What Limits the Kernel (Nsight Compute)

Profile the two kernel tests, which launch the bare kernel in each shape.
Nsight Compute replays every launch, so keep the launches few with
`--cycles 3 --repeats 1`, and filter to the two tests, which leaves
`LaunchShapeSpeedup` out. As root on this rig, with the clocks locked, then
give the output back to your user:

```bash
sudo env PATH="$PATH" bench run ./build/bin/ptests/BenchDemo_Gpu_02_NsightProfiler --profile ncu --cycles 3 --repeats 1 -- \
  --gtest_filter='NsightProfiler.Kernel*'
sudo chown -R "$(id -u):$(id -g)" bench-out
```

Captured output, cut to the first test's lines and the end of the run
(GoogleTest's framing, the profiling line of each launch after the first, the
NVML line and the second test's lines up to its result left out), with the
checkout's and the run's absolute folders written `...`:

```
Running: ncu -o bench-out/BenchDemo_Gpu_02_NsightProfiler.ncu/kernel_profile -f --target-processes all ./build/bin/ptests/BenchDemo_Gpu_02_NsightProfiler --cycles 3 --repeats 1 --profile ncu --gtest_filter=NsightProfiler.Kernel*
...
[ RUN      ] NsightProfiler.KernelOneThreadPerBlock
==PROF== Connected to process 634735 (.../build/bin/ptests/BenchDemo_Gpu_02_NsightProfiler)

[WARN] Profiler 'ncu': unverified: ncu started this process and writes its report when the process exits; whether it captured the benchmark's GPU work is not checked from inside the process

[nsight] this process runs under ncu, which writes the report when the process exits.
==WARNING== Unable to access the following 8 metrics: mcc__cycles_active.avg, mcc__cycles_active.max, mcc__cycles_active.min, mcc__cycles_active.sum, mcc__cycles_elapsed.avg, mcc__cycles_elapsed.max, mcc__cycles_elapsed.min, mcc__cycles_elapsed.sum.
...
==PROF== Profiling "saxpyKernel" - 0: 0%....50%....100% - 10 passes
...
[gpu] in-process CUPTI collection disabled for this run (external Nsight session or VERNIER_DISABLE_CUPTI); CUPTI CSV columns will be empty.
...
[bench] Nsight Compute (ncu) profiles this process, and its instrumentation adds to what host timers and CUDA events measure, so no measurement is timed: every row's wallMedian, wallP10, wallP90, wallP99, wallP999, wallMin, wallMax, wallMean, wallStddev, wallCV, callsPerSecond and stable cells stay empty, and so do a GPU row's kernelTimeUs, transferTimeUs, speedupVsCpu, memBandwidthGBs, multiGpuEfficiency and p2pBandwidthGBs. ncu's own measurements are in its report.
[NsightProfiler.KernelOneThreadPerBlock]  not timed: Nsight Compute (ncu) profiles this process
[       OK ] NsightProfiler.KernelOneThreadPerBlock (17726 ms)
...
[       OK ] NsightProfiler.Kernel256ThreadsPerBlock (12311 ms)
...
=========================================================================================
Test                                      Median (us)     CV%     Calls/s  Status
-----------------------------------------------------------------------------------------
NsightProfiler.KernelOneThreadPerBlock              -       -           -  NOT TIMED
NsightProfiler.Kernel256ThreadsPerBlock             -       -           -  NOT TIMED
-----------------------------------------------------------------------------------------
2 tests | 0 stable | 0 unstable | 2 not timed
==PROF== Disconnected from process 634735
==PROF== Report: .../bench-out/BenchDemo_Gpu_02_NsightProfiler.ncu/kernel_profile.ncu-rep
[bench] ncu wrote bench-out/BenchDemo_Gpu_02_NsightProfiler.ncu/kernel_profile.ncu-rep (1509353 bytes)
```

The `[WARN]` line is Step 2's readiness report, here for `ncu`, which started
this process; run as root, it reads the counters, and the line names no
restriction (see [If It Does Not Match](#if-it-does-not-match)). `bench run`
checks the report after the process exits and names its size. The run took
30 seconds for 28 profiled launches, 14 of each
shape (the harness's warmup launches and the three measured ones). It prints no time:
under `ncu` the harness times nothing, says why once (the `[bench]` line) and
prints `not timed` for each test and `NOT TIMED` in its table, since `ncu`'s
work adds to every measured call; the timings are Step 1's. The eight
`mcc__` metrics are not readable on this rig; the sections below do not use
them. Read the report with the same `ncu`:

```bash
ncu --import bench-out/BenchDemo_Gpu_02_NsightProfiler.ncu/kernel_profile.ncu-rep --print-summary per-kernel
```

The launch statistics and occupancy of each shape, minimum, maximum and
average over its 14 launches, with the other sections and rows cut:

```
  unnamed>::saxpyKernel(float, const float *, float *, unsigned long) (4096, 1, 1)x(256, 1, 1), Device 0, CC 11.0, Invocations 14
    ...
    Section: Launch Statistics
    -------------------------------- --------------- ------------ ------------ ------------
    Metric Name                          Metric Unit      Minimum      Maximum      Average
    -------------------------------- --------------- ------------ ------------ ------------
    Block Size                                             256.00       256.00       256.00
    Cluster Size                                             0.00         0.00         0.00
    Grid Size                                            4,096.00     4,096.00     4,096.00
    ...
    Waves Per SM                                            34.13        34.13        34.13
    -------------------------------- --------------- ------------ ------------ ------------

    Section: Occupancy
    ------------------------------- ----------- ------- ------- -------
    Metric Name                     Metric Unit Minimum Maximum Average
    ------------------------------- ----------- ------- ------- -------
    ...
    Block Limit Barriers                  block   24.00   24.00   24.00
    Block Limit SM                        block   24.00   24.00   24.00
    Block Limit Registers                 block   16.00   16.00   16.00
    Block Limit Shared Mem                block   16.00   16.00   16.00
    Block Limit Warps                     block    6.00    6.00    6.00
    Theoretical Active Warps per SM        warp   48.00   48.00   48.00
    Theoretical Occupancy                     %  100.00  100.00  100.00
    Achieved Occupancy                        %   76.53   78.56   77.16
    Achieved Active Warps Per SM           warp   36.74   37.71   37.04
    ------------------------------- ----------- ------- ------- -------

  unnamed>::saxpyKernel(float, const float *, float *, unsigned long) (1048576, 1, 1)x(1, 1, 1), Device 0, CC 11.0, Invocations 14
    ...
    Section: Launch Statistics
    -------------------------------- --------------- ------------ ------------ ------------
    Metric Name                          Metric Unit      Minimum      Maximum      Average
    -------------------------------- --------------- ------------ ------------ ------------
    Block Size                                               1.00         1.00         1.00
    Cluster Size                                             0.00         0.00         0.00
    Grid Size                                        1,048,576.00 1,048,576.00 1,048,576.00
    ...
    Waves Per SM                                         2,184.53     2,184.53     2,184.53
    -------------------------------- --------------- ------------ ------------ ------------

    Section: Occupancy
    ------------------------------- ----------- ------- ------- -------
    Metric Name                     Metric Unit Minimum Maximum Average
    ------------------------------- ----------- ------- ------- -------
    ...
    Block Limit Barriers                  block   24.00   24.00   24.00
    Block Limit SM                        block   24.00   24.00   24.00
    Block Limit Registers                 block  128.00  128.00  128.00
    Block Limit Shared Mem                block   32.00   32.00   32.00
    Block Limit Warps                     block   48.00   48.00   48.00
    Theoretical Active Warps per SM        warp   24.00   24.00   24.00
    Theoretical Occupancy                     %   50.00   50.00   50.00
    Achieved Occupancy                        %   28.54   29.93   29.16
    Achieved Active Warps Per SM           warp   13.70   14.37   14.00
    ------------------------------- ----------- ------- ------- -------
```

`--page details` prints every launch with the rules `ncu` applies to it. Each
launch's details open with `ncu`'s warning that it collected without fixing the
GPU's frequencies itself; the clock lock had fixed them, and the summary's SM
Frequency reads 1.38 to 1.39 GHz for every launch. For the first launch in
`G0`'s shape, its rules on the launch shape and on what limits occupancy, with
the Occupancy section and the rule between them cut:

```bash
ncu --import bench-out/BenchDemo_Gpu_02_NsightProfiler.ncu/kernel_profile.ncu-rep --page details
```

```
    OPT   Est. Speedup: 96.88%
          Threads are executed in groups of 32 threads called warps. This kernel launch is configured to execute 1
          threads per block. Consequently, some threads in a warp are masked off and those hardware resources are
          unused. Try changing the number of threads per block to be a multiple of 32 threads. Between 128 and 256
          threads per block is a good initial range for experimentation. Use smaller thread blocks rather than one
          large thread block per multiprocessor if latency affects performance.  This is particularly beneficial to
          kernels that frequently call __syncthreads(). See the Hardware Model
          (https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#metrics-hw-model) description for more
          details on launch configurations.
...
    OPT   Est. Local Speedup: 50%
          The 6.00 theoretical warps per scheduler this kernel can issue according to its occupancy are below the
          hardware maximum of 12. This kernel's theoretical occupancy (50.0%) is limited by the number of blocks that
          can fit on the SM.
```

What it says:

- **The launch shape.** `G0` launches 1,048,576 blocks of one thread,
  `(1048576, 1, 1)x(1, 1, 1)`; `G1` launches 4,096 blocks of 256,
  `(4096, 1, 1)x(256, 1, 1)`. The same million threads either way.
- **Idle lanes.** A warp is 32 threads and a block of one thread still takes
  one warp, so 31 of its 32 lanes do nothing. The first rule says so, and
  estimates what a multiple of 32 threads per block would save (96.88%, which
  is 31/32).
- **Occupancy.** An SM here holds at most 24 blocks (`Block Limit SM`) and 48
  warps. One-warp blocks fill 24 of the 48 warp slots: theoretical occupancy
  50%, and 28.54% to 29.93% achieved. Blocks of 256 threads are eight warps,
  six blocks fill all 48 slots: 100% theoretical, 76.53% to 78.56% achieved.
  The harness's `occupancy` column in Step 1 is the theoretical figure (0.5
  and 1.0); the achieved figure is `ncu`'s measurement.

The fix is `G1`'s launch shape: in Step 1 the same kernel took 20.6 us at 256
threads per block against 2,992 us at one.

## Step 5: Confirm the Fix (Nsight Systems on G1)

The same command as Step 2, on `G1`:

```bash
bench run ./build/bin/ptests/BenchDemo_Gpu_02_NsightProfiler --profile nsight -- \
  --gtest_filter=NsightProfiler.G1 --cycles 20 --repeats 3
```

Its console is Step 2's for `G1`, but for six lines at its start, in which
`bench run` removes Step 2's report, its export and its four summaries from the
folder before the run. Its result line:

```
[NsightProfiler.G1]  893.541 us/call  CV=0.3%  ~1.1K calls/s  (p10=893.269 p90=898.333 sd=2.907)
```

`cuda_api_sum.txt`:

```
 Time (%)  Total Time (ns)  Num Calls    Avg (ns)      Med (ns)    Min (ns)    Max (ns)   StdDev (ns)            Name
 --------  ---------------  ---------  ------------  ------------  ---------  ----------  ------------  ----------------------
     77.5       85,281,991          2  42,640,995.5  42,640,995.5     89,879  85,192,112  60,176,366.0  cudaMalloc
     15.4       16,914,373         61     277,284.8     279,342.0     97,408     311,861      24,080.6  cudaStreamSynchronize
      2.8        3,095,909          2   1,547,954.5   1,547,954.5  1,518,288   1,577,621      41,954.8  cudaHostAlloc
      2.0        2,215,019          2   1,107,509.5   1,107,509.5  1,032,528   1,182,491     106,039.9  cudaFreeHost
      1.3        1,400,200        183       7,651.4       4,259.0      3,592      31,074       5,087.3  cudaMemcpyAsync
      0.5          575,874         61       9,440.6       5,000.0      4,361     265,046      33,282.6  cudaLaunchKernel
      0.3          361,407          2     180,703.5     180,703.5    151,231     210,176      41,680.4  cudaFree
      0.1          107,167          1     107,167.0     107,167.0    107,167     107,167           0.0  cudaStreamCreate
      0.0           39,602          1      39,602.0      39,602.0     39,602      39,602           0.0  cuLibraryLoadData
      0.0           21,186          1      21,186.0      21,186.0     21,186      21,186           0.0  cudaStreamDestroy
      0.0           12,398         61         203.2         195.0        112         417          54.7  cuKernelGetName
      0.0              556          1         556.0         556.0        556         556           0.0  cuModuleGetLoadingMode
      0.0              463          1         463.0         463.0        463         463           0.0  cuLibraryGetKernel
```

`cuda_gpu_kern_sum.txt`:

```
 Time (%)  Total Time (ns)  Instances  Avg (ns)  Med (ns)  Min (ns)  Max (ns)  StdDev (ns)                                             Name
 --------  ---------------  ---------  --------  --------  --------  --------  -----------  ------------------------------------------------------------------------------------------
    100.0        1,398,336         61  22,923.5  22,560.0    22,496    41,024      2,368.2  vernier::bench::demo::<unnamed>::saxpyKernel(float, const float *, float *, unsigned long)
```

`cuda_gpu_mem_time_sum.txt`:

```
 Time (%)  Total Time (ns)  Count  Avg (ns)  Med (ns)  Min (ns)  Max (ns)  StdDev (ns)           Operation
 --------  ---------------  -----  --------  --------  --------  --------  -----------  ----------------------------
     67.9        1,986,016    122  16,278.8  15,520.0    15,232    24,384      1,632.9  [CUDA memcpy Host-to-Device]
     32.1          938,816     61  15,390.4  15,264.0    15,136    17,952        477.4  [CUDA memcpy Device-to-Host]
```

- **Allocations moved out of the call.** Two `cudaMalloc`, two
  `cudaHostAlloc` and one stream for the whole run, made by the constructor
  before the measurement; the range `NsightProfiler.G1` (53.89 ms) holds the
  60 measured calls and none of them. Per call: three `cudaMemcpyAsync`, one
  launch, one `cudaStreamSynchronize`.
- **The kernel.** 22.9 us on average, against 2.89 ms in `G0`.
- **What is left.** The GPU works about 71 us of each 894 us call: the kernel
  and three copies of about 16 us each. The CUDA calls add about 310 us on the
  host, most of it the wait, 277 us on average. The remaining time, about
  580 us, is outside any CUDA call: `G1`'s three `memcpy` into and out of its
  pinned buffers. `-t cuda,nvtx` does not trace those; on the timeline they
  are the gaps between one call's wait and the next call's first copy.

**One reading moves between runs on this rig.** In Step 5's run a `G1` call
waits 277 us in `cudaStreamSynchronize` on average, and on the timeline the
GPU starts each call's first copy about 216 us after the host queued it. In one
of the ten runs of Step 5's command that
[What Should Reproduce](#what-should-reproduce) counts, the wait was 68 us and
the GPU started the first copy about 15 us after the host queued it, while the
copies and the kernel took as long as in Step 5's run; `G1` then read 655 us a
call, against Step 5's 894 us. Step 1's `G1`, 630 us, is in that faster band.

## The Reports as CSV

`bench nsight-parse` turns these reports into one CSV. It exports an
Nsight Systems report once, into a private temporary folder it removes
afterwards, and reads the four summaries from that export with
`nsys stats --format csv`; it imports an Nsight Compute report with
`ncu --import ... --csv --print-summary per-kernel --print-units base`, in the
C numeric locale. It is part of the `bench` CLI, so the rig's build has it, and
it needs only `nsys` and `ncu`. Run after Step 5, it reads the reports of Steps
5 and 4, laid out as `bench run` leaves them: in its folders, with the
summaries and the SQLite export it writes beside the Nsight Systems report.
Step 5's run replaced Step 2's report in the Nsight Systems folder, so the rows
below are `G1`'s; to read Step 2's report, run the first command before Step 5.

```bash
bench nsight-parse bench-out/BenchDemo_Gpu_02_NsightProfiler.nsight/ --csv nsys_summaries.csv
```

```
[nsight-parse] wrote 18 rows to nsys_summaries.csv
```

`nsys_summaries.csv` has one row per row of the four summaries (per kernel
name, per CUDA call, per kind of copy), not one per launch; after its first
eight columns come the summaries' own. Its first rows:

```
source,report,file,kernel,instances,time_total_ns,time_avg_ns,time_pct,Avg (MB),Count,Max (MB),Max (ns),Med (MB),Med (ns),Min (MB),Min (ns),Operation,StdDev (MB),StdDev (ns),Total (MB)
nsys,cuda_gpu_kern_sum,bench-out/BenchDemo_Gpu_02_NsightProfiler.nsight/profile.nsys-rep,"vernier::bench::demo::<unnamed>::saxpyKernel(float, const float *, float *, unsigned long)",61,1398336,22923.5,100.0,,,,41024,,22560.0,,22496,,,2368.2,
nsys,cuda_api_sum,bench-out/BenchDemo_Gpu_02_NsightProfiler.nsight/profile.nsys-rep,cudaMalloc,2,85281991,42640995.5,77.5,,,,85192112,,42640995.5,,89879,,,60176366.0,
nsys,cuda_api_sum,bench-out/BenchDemo_Gpu_02_NsightProfiler.nsight/profile.nsys-rep,cudaStreamSynchronize,61,16914373,277284.8,15.4,,,,311861,,279342.0,,97408,,,24080.6,
...
```

```bash
bench nsight-parse bench-out/BenchDemo_Gpu_02_NsightProfiler.ncu/ --csv ncu_metrics.csv
```

```
[nsight-parse] wrote 88 rows to ncu_metrics.csv
```

`ncu_metrics.csv` has one row per launch shape, section and metric, 88 here;
the occupancy rows of the two shapes:

```
source,report,file,kernel,instances,time_total_ns,time_avg_ns,time_pct,average,block_size,cc,device,grid_size,host_name,invocations,maximum,metric_name,metric_unit,minimum,process_id,process_name,section_name
...
ncu,per_kernel,bench-out/BenchDemo_Gpu_02_NsightProfiler.ncu/kernel_profile.ncu-rep,"unnamed>::saxpyKernel(float, const float *, float *, unsigned long)",,,,,100.00,"(256, 1, 1)",11.0,0,"(4096, 1, 1)",127.0.0.1,14,100.00,Theoretical Occupancy,%,100.00,634735,BenchDemo_Gpu_02_NsightProfiler,Occupancy
ncu,per_kernel,bench-out/BenchDemo_Gpu_02_NsightProfiler.ncu/kernel_profile.ncu-rep,"unnamed>::saxpyKernel(float, const float *, float *, unsigned long)",,,,,77.16,"(256, 1, 1)",11.0,0,"(4096, 1, 1)",127.0.0.1,14,78.56,Achieved Occupancy,%,76.53,634735,BenchDemo_Gpu_02_NsightProfiler,Occupancy
...
ncu,per_kernel,bench-out/BenchDemo_Gpu_02_NsightProfiler.ncu/kernel_profile.ncu-rep,"unnamed>::saxpyKernel(float, const float *, float *, unsigned long)",,,,,50.00,"(1, 1, 1)",11.0,0,"(1048576, 1, 1)",127.0.0.1,14,50.00,Theoretical Occupancy,%,50.00,634735,BenchDemo_Gpu_02_NsightProfiler,Occupancy
ncu,per_kernel,bench-out/BenchDemo_Gpu_02_NsightProfiler.ncu/kernel_profile.ncu-rep,"unnamed>::saxpyKernel(float, const float *, float *, unsigned long)",,,,,29.16,"(1, 1, 1)",11.0,0,"(1048576, 1, 1)",127.0.0.1,14,29.93,Achieved Occupancy,%,28.54,634735,BenchDemo_Gpu_02_NsightProfiler,Occupancy
...
```

When a report cannot be read, `bench nsight-parse` names it on stderr,
still writes the rows it did read, and exits 1 (see the
[tools README](../../../../tools/README.md#nsight-parse---nsight-reports-as-csv)).
Its CSV is not a benchmark CSV: the benchmark tools need `test`, `wallMedian`,
`wallCV` and `callsPerSecond` columns. `bench summary` and `bench compare`
refuse it (`missing required column 'test'`), and `bench-plot` refuses it on
the same missing column.

## What Should Reproduce

| Reading                                       | On this rig                                                                                                    | Elsewhere                                                                                    |
| --------------------------------------------- | -------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| `G0`'s CUDA calls (Nsight Systems)            | two `cudaMalloc`, two `cudaFree`, three `cudaMemcpy` and one launch per call                                   | the same: they are the code's, and `TestDemoSaxpyDriving` checks them without a GPU          |
| `G1`'s CUDA calls                             | two `cudaMalloc`, two `cudaHostAlloc`, one stream once; three `cudaMemcpyAsync`, one launch, one wait a call   | the same                                                                                     |
| launch shapes (Nsight Compute)                | `(1048576, 1, 1)x(1, 1, 1)` and `(4096, 1, 1)x(256, 1, 1)`                                                     | the same                                                                                     |
| theoretical occupancy (ncu; the CSV's column) | 50% and 100% (0.5 and 1.0)                                                                                     | depends on the GPU's limits                                                                  |
| achieved occupancy (ncu)                      | 28.54% to 29.93% and 76.53% to 78.56% over 14 launches each                                                    | depends on the GPU                                                                           |
| kernel alone, one thread vs 256 per block     | 142.0x; 137.9x to 143.2x over six runs, clocks locked; 138.0x to 138.8x over four, clocks left to the governor | one thread per block stays far slower: the demo fails unless it is more than 30 times slower |
| `G0` vs `G1` end to end                       | 5.4x; 5.3x to 5.4x over six runs, clocks locked (below)                                                        | depends on what the copies cost there                                                        |
| absolute times                                | 3,432 / 630 / 2,992 / 20.6 us                                                                                  | will differ                                                                                  |

The demo fails if one thread per block stops being 30 times slower than 256,
or if the occupancy estimate stops being at most 0.5 for one thread per block
and at least 0.75 for 256.

**`G1`'s end-to-end time sits in two bands on this rig.** Over the six runs of
Step 1's command with the clocks locked, `G0` read 3,432 to 3,456 us and `G1`
630 to 654 us; the kernel rows did not move. Run on its own, `G1` landed in a
slower band more often than not. In 30 runs of Step 1's command for `G1` alone
(`--gtest_filter=NsightProfiler.G1`, without the CSV), 3 s apart, its median
was 875 to 885 us in 26 and 636 to 649 us in 4; in five of the 30 it changed
band part-way through, which shows as a CV above 10% and `[UNSTABLE]` on its
line. Under Nsight Systems, 9 of the 10 runs of Step 5's command read 886 to
900 us a call, with the late start Step 5 describes on their timelines, and one
read 655 us. Core 13's clock and the GPU's clocks read the same before every
one of the 36 runs of Step 1's command and of `G1` alone. The two bands are
this rig's; a discrete GPU was not checked for them.

## If It Does Not Match

- **The run was not captured, and it failed.** `--profile nsight` without
  `nsys` around the process captures nothing: the test still runs and passes,
  and the run then exits with status 4, after the request's line gives the
  command that would capture it. The binary run on its own with Step 2's
  arguments, with the test's lines cut:

  ```
  [FAIL] Profiler 'nsight': missing: nsight collects only when nsys starts the process, and nsys did not start this one
     Wrap it: nsys profile -o ./profile -t cuda,nvtx --force-overwrite true <this-binary> --profile nsight [...]; or run it with bench run --profile nsight, which wraps it and writes the summary reports.
     Nothing is collected for this request; the run will fail (exit status 4 if the tests pass).
  ...
  [profile] --profile nsight failed; the run exits with status 4:
  [profile]   nsight: missing: nsight collects only when nsys starts the process, and nsys did not start this one
  ```

  Start it under `bench run` as Steps 2 and 5 do, or under the printed
  command. `--profile ncu` without `ncu` fails the same way, naming `ncu`.

- **`nsys` cannot create its folder.** `nsys` keeps its working files under
  `/tmp/nvidia` (under `TMPDIR` when it is set). When root owns that folder, as
  it does when an Nsight tool run as root created it first (Step 4 runs `ncu`
  under `sudo`), `nsys` started by your user cannot write there, and
  `bench run --profile nsight` stops before the benchmark starts. A run of
  `bench run --profile nsight` on this demo's `KernelOneThreadPerBlock`, its
  `Running:` line cut:

  ```
  Failed to create directory "/tmp/nvidia/nsight_systems": Permission denied

  NOTE: If you are using a system that does not allow writing to "/tmp" or
  where the "/tmp" directory has limited storage you can use the TMPDIR environment
  variable to set a different location.
  Error: the benchmark exited with status 1
  ```

  Give `nsys` a folder of your own through `TMPDIR`, as its note says
  (`export TMPDIR=$(mktemp -d)`). Root's folder holds the working files of any
  Nsight tool running as root, so remove it (`sudo rm -rf -- /tmp/nvidia`) only
  when none is running.

- **`ncu` has no permission for the counters.** Run without `sudo`, the tests
  pass but no kernel is profiled, and `bench run` exits non-zero. The
  readiness line names the driver's setting (Step 4's `bench run` without
  `sudo env PATH="$PATH"`, with the tests' lines and the end-of-run table
  cut):

  ```
  [WARN] Profiler 'ncu': unverified: ncu started this process and writes its report when the process exits; whether it captured the benchmark's GPU work is not checked from inside the process; the driver gives GPU performance counters to root only (RmProfilingAdminOnly: 1 in /proc/driver/nvidia/params), and this process is not root

  [nsight] this process runs under ncu, which writes the report when the process exits.
  ==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0. For instructions on enabling permissions and to get more information see https://developer.nvidia.com/ERR_NVGPUCTRPERM
  ...
  [  PASSED  ] 2 tests.
  ...
  ==PROF== Disconnected from process 635330
  Error: the benchmark exited with status 1
  ```

  Run it as Step 4 does, with `sudo env PATH="$PATH"`.

- **`ncu` runs for hours.** It replays every launch: about a second each here.
  Without `--cycles 3 --repeats 1`, the kernel tests' 10,000 cycles per repeat
  would each take hours; keep the filter too, since `LaunchShapeSpeedup`
  compares timings that `ncu`'s replay distorts.

- **`nsys stats` refuses the report.** After `bench run` has summarized a
  report, `nsys stats` without `--force-export=true` can stop at the SQLite
  export left beside it, and exit 1. After ten runs of Step 5's command it
  stopped five times, although the export was written after the report each
  time (by about 0.4 s); the other five times it read the export, with a notice
  that it assumed the export came from that report. Step 2's range command
  without the flag, on Step 5's report:

  ```
  WARNING: Existing SQLite export found: bench-out/BenchDemo_Gpu_02_NsightProfiler.nsight/profile.sqlite
           File is older than input file: bench-out/BenchDemo_Gpu_02_NsightProfiler.nsight/profile.nsys-rep
           Use --force-export=true to update export file.

  usage: nsys stats [<args>] <input-file>
  Try 'nsys stats --help' for more information.
  ```

  Give it `--force-export=true`, as Step 2 does.

- **The report has no kernels.** A kernel test's report holds no kernels when
  the harness's CUPTI collector registered with CUPTI inside the capture (`G0`
  and `G1` do not use the collector), and `bench run` then warns for each
  summary that came back empty
  ([Troubleshooting](../../docs/TROUBLESHOOTING.md#nsight-not-generating-reports),
  step 4). The collector stands down inside `bench run`'s wrap, and inside a
  wrap typed by hand that the harness recognizes by the variables named in
  [What are Nsight Systems and Nsight Compute?](#what-are-nsight-systems-and-nsight-compute);
  with a tool version that sets neither, run again with
  `VERNIER_DISABLE_CUPTI=1`.

- **`G1` moved by 5% or more with the clocks locked.** `G1` sits in two bands
  on this rig (above), and a run in the other band from the reference's would
  be flagged: the reference's `G1`, 630 us, is in the faster band, and `G1`
  alone read 875 to 885 us, about 40% more, in 26 of 30 runs. The kernel rows
  hold still. The five other runs of Step 1's command stayed in the faster band
  and within the threshold (`G1` +0.6% to +3.9%, `G0` +0.0% to +0.7%); the
  [check](#check-against-the-reference) on the last of them:

  ```
  Test                                         Baseline     Candidate       Delta         %   Base CV   Cand CV        Result
  ---------------------------------------  ------------  ------------  ----------  --------  --------  --------  ------------
  NsightProfiler.G0                          3431.68000    3455.88000   +24.20000     +0.7%      0.8%      0.9%  neutral
  NsightProfiler.G1                           629.68800     654.18600   +24.49800     +3.9%      1.9%      1.0%  neutral
  NsightProfiler.Kernel256ThreadsPerBlock      20.58000      20.59920    +0.01920     +0.1%      0.4%      0.7%  neutral
  NsightProfiler.KernelOneThreadPerBlock     2992.50000    2991.76000    -0.74000     -0.0%      0.1%      0.0%  neutral

    4 neutral

    Labels compare the median change against the 5.0% threshold.
    They describe the difference between two runs, not a significance test;
    the CV of each run is its own spread, not the spread between the runs.
  ```

- **The clocks were not locked.** Over four runs of Step 1's command with the
  clocks left to the governor, `G1` read 777 to 930 us a call with a CV of 9.3%
  to 10.7%, `G0` 3,713 to 3,834 us, and the one-thread kernel 2,906 to
  2,923 us. Against the reference all four are flagged for `G0` and `G1`; the
  first of them:

  ```
  Test                                         Baseline     Candidate       Delta         %   Base CV   Cand CV        Result
  ---------------------------------------  ------------  ------------  ----------  --------  --------  --------  ------------
  NsightProfiler.G0                          3431.68000    3833.81000  +402.13000    +11.7%      0.8%      2.6%  REGRESSION
  NsightProfiler.G1                           629.68800     930.12500  +300.43700    +47.7%      1.9%     10.4%  REGRESSION
  NsightProfiler.Kernel256ThreadsPerBlock      20.58000      20.67680    +0.09680     +0.5%      0.4%      0.1%  neutral
  NsightProfiler.KernelOneThreadPerBlock     2992.50000    2906.40000   -86.10000     -2.9%      0.1%      0.0%  neutral

    2 regression(s)  2 neutral

    Labels compare the median change against the 5.0% threshold.
    They describe the difference between two runs, not a significance test;
    the CV of each run is its own spread, not the spread between the runs.
  ```

  Lock them as the rig document says and run again.

## Check Against the Reference

```bash
bench compare src/bench/demo/reference/thor/11_nsight_profiler.csv nsight_profiler.csv
```

`bench compare` labels a test `REGRESSION` when its median is more than the
threshold (5% unless `--threshold` says otherwise) above the reference's,
`IMPROVEMENT` when it is more than that below it, and `neutral` otherwise. The
labels describe the difference between two runs and are not a significance
test; the two CV columns are each run's own spread, not the spread between the
runs. On this rig the kernel rows are the ones to hold to the reference; `G1`
can land in the other band (above).

The reference CSV is Step 1's run, the first of the six runs of Step 1's
command with the clocks locked. Its `gitHash` column reads `unknown`, which the
harness records when `git describe` fails in the folder the run starts in, as
it does outside a git checkout; its `hostname` column holds `kalex`, this
board's host name.

## See Also

- [Demo 10: GPU Basic Workflow](10_GPU_BASIC_WORKFLOW.md) -- the GPU harness and the SAXPY example
- [GPU Guide](../../docs/GPU_GUIDE.md) -- the GPU harness in full
- [Reference Rig: NVIDIA Jetson AGX Thor](../../docs/rigs/RIG_THOR_AGX.md)
- [Shared Examples](../README.md#shared-examples) -- the SAXPY example and its tests
