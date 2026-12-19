# Demo 13: NVTX Annotation

**Reference rig:** [NVIDIA Jetson AGX Thor](../../docs/rigs/RIG_THOR_AGX.md)
**Build:** Release
**Example:** `saxpy` (see [Shared Examples](../README.md#shared-examples))
**Tools:** Nsight Systems 2025.3.2

## Overview

Nsight Systems records a run's CUDA calls, copies and kernels with their
times, but not which part of the program each belongs to, and of the host's
own work between them it keeps at most periodic CPU samples. An NVTX range is
a name the program puts around a stretch of its own code; Nsight Systems
records it with the work of the same moment. On the SAXPY example's `G1`, the
plain call's capture shows the GPU busy about 70 us of a call of about 660 us.
The same call in three named ranges, `copy_in`, `kernel` and `copy_out`, shows
where the rest goes: the host copying x and y into its pinned buffers, a wait
for the GPU to start the first copy, and the host copying y back out.

## What is NVTX?

- **NVTX** (the NVIDIA Tools Extension) is a C API that ships with the CUDA
  toolkit as headers (`nvtx3`). `nvtxRangePushA("name")` opens a range on the
  calling thread and `nvtxRangePop()` closes the innermost one, so ranges nest.
  NVTX records nothing itself: a tool that starts the program, such as `nsys`
  or `ncu`, receives the calls, and without one they do nothing.
- **A range belongs to the host thread.** It opens when the thread pushes and
  closes when it pops. A CUDA copy or kernel launch returns once it is queued,
  so a range around those calls alone is only sure to hold the queueing: the
  GPU may run some or all of the work while the range is open, but nothing
  makes the work finish before the range closes. To hold the work, the code
  waits for it before the range closes.
- **It labels; it does not measure.** Nsight Systems records the ranges and
  `nsys stats` reports them. The timings on this page still come from the
  benchmark.

**In Vernier:** `BENCH_NVTX_SCOPE("name")` ([`Nvtx.hpp`](../../inc/Nvtx.hpp))
opens a range and closes it when the enclosing scope ends; `BENCH_NVTX_MARK`
records an instant. Both compile to nothing in a build without the CUDA
toolkit's `nvtx3` headers (CMake's `CUDA::nvtx3`), so the same source builds
everywhere. With `--profile nsight` (or `--profile ncu`), the harness adds one
range per test, named after the test (`NvtxAnnotation.G1`): opened when the
measured calls start, after the warmup, and closed once the measurement is over.
Without that flag there is no range named after the test.
`bench run <binary> --profile nsight` starts the binary under
`nsys profile -t cuda,nvtx` and writes
`bench-out/<binary>.nsight/profile.nsys-rep`, the SQLite export next to it and
four summaries ([walkthrough 11](11_NSIGHT_PROFILER.md)); the ranges are read
from the report with `nsys stats`.

**Needs:** the CUDA toolkit on `PATH`, with `nsys`, and a GPU build: see the
rig's [setup](../../docs/rigs/RIG_THOR_AGX.md#2-one-time-setup) and
[build](../../docs/rigs/RIG_THOR_AGX.md#3-build).

## The Example

SAXPY, `y = a*x + y` over 1,048,576 floats
([`SaxpyGpu.cpp`](../examples/saxpy/src/SaxpyGpu.cpp)). `G1` (`SaxpyG1`)
allocates two device buffers, two pinned host buffers and a stream once, in
its constructor; a call copies x and y into the pinned buffers, queues the two
copies to the device, the launch at 256 threads per block and the copy back,
and waits once:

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

The demo ([`05_NvtxAnnotation_Demo.cu`](../gpu/05_NvtxAnnotation_Demo.cu))
times that call two ways, one test and one CSV row each:

- `NvtxAnnotation.G1` calls `SaxpyG1::apply` as it is, and opens no range of
  its own.
- `NvtxAnnotation.G1Phases` does the same work with buffers set up the same
  way, once, and the example's launch, one phase at a time, each in a named
  range (`SaxpyG1InPhases::apply`):

```cpp
void apply(float a, const std::vector<float>& x, std::vector<float>& y) {
  {
    BENCH_NVTX_SCOPE(phase::COPY_IN);
    std::memcpy(hX_, x.data(), BYTES);
    std::memcpy(hY_, y.data(), BYTES);
    check(cudaMemcpyAsync(dX_, hX_, BYTES, cudaMemcpyHostToDevice, stream_), "HtoD x");
    check(cudaMemcpyAsync(dY_, hY_, BYTES, cudaMemcpyHostToDevice, stream_), "HtoD y");
    check(cudaStreamSynchronize(stream_), "copy in");
  }
  {
    BENCH_NVTX_SCOPE(phase::KERNEL);
    ubd::launchSaxpy(a, dX_, dY_, N, THREADS_PER_BLOCK, stream_);
    check(cudaGetLastError(), "launch");
    check(cudaStreamSynchronize(stream_), "kernel");
  }
  {
    BENCH_NVTX_SCOPE(phase::COPY_OUT);
    check(cudaMemcpyAsync(hY_, dY_, BYTES, cudaMemcpyDeviceToHost, stream_), "DtoH y");
    check(cudaStreamSynchronize(stream_), "copy out");
    std::memcpy(y.data(), hY_, BYTES);
  }
}
```

Each phase waits for its stream before its range closes, so each range holds
its phase's GPU work: that is what lets the capture show the phases. It costs
`G1Phases` two more waits a call than `G1`, and its kernel is queued only after
the copies have finished, its copy back only after the kernel. The three names
(`copy_in`, `kernel`, `copy_out`) live in
[`05_NvtxAnnotation_Phases.hpp`](../gpu/05_NvtxAnnotation_Phases.hpp), which
the demo and its check both read. Both tests check `y` after all their calls,
and the example's unit tests hold `G1` to the CPU loop's answers.

## Step 1: Measure

Inside the rig document's
[measurement procedure](../../docs/rigs/RIG_THOR_AGX.md#4-running-a-measurement)
(clocks locked with `jetson_clocks` and restored afterwards, the host thread on
core 13), from the source tree, after the rig's build:

```bash
taskset -c 13 ./build/bin/ptests/BenchDemo_Gpu_05_NvtxAnnotation --cycles 20 --repeats 10 --csv nvtx_annotation.csv
```

A call takes under a millisecond, so give the run a cycle count; the default
of 10,000 cycles per repeat would keep each test busy for over a minute.
Captured output (the reference run), with GoogleTest's tear-down lines and the
summary table the harness prints at the end cut:

```
[==========] Running 2 tests from 1 test suite.
[----------] Global test environment set-up.
[----------] 2 tests from NvtxAnnotation
[ RUN      ] NvtxAnnotation.G1
[NvtxAnnotation.G1]  648.602 us/call  CV=2.7%  ~1.5K calls/s  (p10=644.099 p90=664.948 sd=17.937)
[       OK ] NvtxAnnotation.G1 (2219 ms)
[ RUN      ] NvtxAnnotation.G1Phases
[NvtxAnnotation.G1Phases]  672.303 us/call  CV=0.5%  ~1.5K calls/s  (p10=668.539 p90=677.079 sd=3.567)
[       OK ] NvtxAnnotation.G1Phases (142 ms)
[----------] 2 tests from NvtxAnnotation (2361 ms total)
...
[  PASSED  ] 2 tests.
...
```

What to read: `G1` takes 648.6 us a call and `G1Phases` 672.3 us, 23.7 us
more: what the phased call's two extra waits cost. Over fifteen runs of this
command the difference read 23.7 to 68.0 us; the two bands both tests move
between on this rig are in [What Should Reproduce](#what-should-reproduce).

## Step 2: The Call Without Ranges of Its Own

With the clocks still locked, run `G1` under Nsight Systems:

```bash
source build/.env
bench run ./build/bin/ptests/BenchDemo_Gpu_05_NvtxAnnotation --profile nsight -- \
  --gtest_filter=NvtxAnnotation.G1 --cycles 20 --repeats 3
```

Its output, with GoogleTest's opening and closing lines and the lines `nsys`
prints while it writes the report cut, and the run's absolute folder written
`...`:

```
Running: nsys profile -o bench-out/BenchDemo_Gpu_05_NvtxAnnotation.nsight/profile -t cuda,nvtx --force-overwrite true ./build/bin/ptests/BenchDemo_Gpu_05_NvtxAnnotation --profile nsight --gtest_filter=NvtxAnnotation.G1 --cycles 20 --repeats 3
...
[ RUN      ] NvtxAnnotation.G1

[WARN] Profiler 'nsight': unverified: nsys started this process and writes its report when the process exits; whether it captured the benchmark's GPU work is not checked from inside the process

[nsight] this process runs under nsys, which writes the report when the process exits.
[NvtxAnnotation.G1]  661.050 us/call  CV=1.0%  ~1.5K calls/s  (p10=659.289 p90=671.338 sd=6.642)
[       OK ] NvtxAnnotation.G1 (200 ms)
...
Generated:
        .../bench-out/BenchDemo_Gpu_05_NvtxAnnotation.nsight/profile.nsys-rep
[bench] nsight wrote bench-out/BenchDemo_Gpu_05_NvtxAnnotation.nsight/profile.nsys-rep (130532 bytes)
[nsight] wrote the nsys stats summaries into bench-out/BenchDemo_Gpu_05_NvtxAnnotation.nsight
```

The `[WARN]` line is the harness's readiness report for the profiler request,
as in walkthrough 11: under `bench run`'s wrap the capture belongs to `nsys`.
The run made 61 calls, one warmup and 60 measured. Read the report's ranges
before the next `bench run`, which writes the same file:

```bash
nsys stats --force-export=true --report nvtx_pushpop_sum bench-out/BenchDemo_Gpu_05_NvtxAnnotation.nsight/profile.nsys-rep
```

Its output, with the two lines `nsys` prints as it exports the report to SQLite
and reads the export cut:

```
...
 ** NVTX Push/Pop Range Summary (nvtx_pushpop_sum):

 Time (%)  Total Time (ns)  Instances    Avg (ns)      Med (ns)     Min (ns)    Max (ns)   StdDev (ns)        Range
 --------  ---------------  ---------  ------------  ------------  ----------  ----------  -----------  ------------------
    100.0       39,992,824          1  39,992,824.0  39,992,824.0  39,992,824  39,992,824          0.0  :NvtxAnnotation.G1
```

One range, the test's, 39.99 ms long (`nsys` writes each name as
`domain:name`, and the demo's ranges are in the default domain, which has no
name). It holds the 60 measured calls. The summaries `bench run` wrote beside
the report cover the whole process instead: all 61 calls, the warmup's
included, and the setup and teardown around them, such as the `cudaMalloc`
and `cudaFree` calls. By them a call makes three `cudaMemcpyAsync`, one launch
and one `cudaStreamSynchronize` (183, 61 and 61 in `cuda_api_sum.txt`), and
over the 61 calls the kernel took 22.5 us on the GPU by its median
(`cuda_gpu_kern_sum.txt`) and each 4.19 MB copy 15.5 to 15.9 us
(`cuda_gpu_mem_time_sum.txt`). What happened inside the range comes from the
report's traces: matched call by call, as in Step 4, the GPU's four operations
add up to about 70 us of each 661 us call. The CUDA trace shows where the rest
goes: each call's wait, `cudaStreamSynchronize`, lasted about 70 us by its
median; after it returned, about 550 us passed, with no CUDA call and nothing
on the GPU, before the next call queued its first copy, and the GPU started
that copy about 15 us after it was queued.

The CUDA trace does not say what the host does in those 550 us. Nsight Systems
also samples the CPU by default on this rig, and 30 of the 36 samples it took
of the test's thread inside the range landed in `__memcpy_sve`, the C
library's copy (36 of 38, 37 of 37, 33 of 37 and 34 of 37 in four more
captures of this step's command): the thread is copying, but a sample does not
say which copy, in which call, or for how long. A range does.

The range holds its calls and little more: 60 calls of about 661 us take
39.7 ms, and the range lasts 39.99 ms. It opens 0.59 ms before the first copy
runs on the GPU (the harness starting the measurement and the first call's
host copies, then the wait for the GPU to start the copy), and it closes
0.22 ms after the last copy back (the last call's wait returning and its copy
of y out; the harness closes the range as that call returns, before it
summarizes the repeats and prints the result line). With `--profile`, the
harness takes the run's metadata for the CSV, whose `gitHash` column comes
from `git describe` run as a subprocess, when the test's guard creates the
profiler, before the warmup, so none of it lands in the range.

## Step 3: The Same Call in Three Ranges

```bash
bench run ./build/bin/ptests/BenchDemo_Gpu_05_NvtxAnnotation --profile nsight -- \
  --gtest_filter=NvtxAnnotation.G1Phases --cycles 20 --repeats 3
```

Its output, with two stretches cut that Step 2's output shows: the lines
between `Running:` and the result line, and every line after the test's `OK`
line:

```
[bench] removed bench-out/BenchDemo_Gpu_05_NvtxAnnotation.nsight/profile.nsys-rep from a previous run
[bench] removed bench-out/BenchDemo_Gpu_05_NvtxAnnotation.nsight/profile.sqlite from a previous run
[bench] removed bench-out/BenchDemo_Gpu_05_NvtxAnnotation.nsight/cuda_gpu_kern_sum.txt from a previous run
[bench] removed bench-out/BenchDemo_Gpu_05_NvtxAnnotation.nsight/cuda_api_sum.txt from a previous run
[bench] removed bench-out/BenchDemo_Gpu_05_NvtxAnnotation.nsight/cuda_gpu_mem_size_sum.txt from a previous run
[bench] removed bench-out/BenchDemo_Gpu_05_NvtxAnnotation.nsight/cuda_gpu_mem_time_sum.txt from a previous run
Running: nsys profile -o bench-out/BenchDemo_Gpu_05_NvtxAnnotation.nsight/profile -t cuda,nvtx --force-overwrite true ./build/bin/ptests/BenchDemo_Gpu_05_NvtxAnnotation --profile nsight --gtest_filter=NvtxAnnotation.G1Phases --cycles 20 --repeats 3
...
[NvtxAnnotation.G1Phases]  966.540 us/call  CV=2.0%  ~1.0K calls/s  (p10=965.792 p90=998.581 sd=19.104)
[       OK ] NvtxAnnotation.G1Phases (219 ms)
...
```

`bench run` first removes what Step 2's run left in the folder: its report,
the SQLite export and the four summaries.

```bash
nsys stats --force-export=true --report nvtx_pushpop_sum bench-out/BenchDemo_Gpu_05_NvtxAnnotation.nsight/profile.nsys-rep
```

Its output, with the lines before the table cut:

```
...
 Time (%)  Total Time (ns)  Instances    Avg (ns)      Med (ns)     Min (ns)    Max (ns)   StdDev (ns)           Range
 --------  ---------------  ---------  ------------  ------------  ----------  ----------  -----------  ------------------------
     49.5       58,895,056          1  58,895,056.0  58,895,056.0  58,895,056  58,895,056          0.0  :NvtxAnnotation.G1Phases
     34.7       41,233,568         61     675,960.1     666,278.0     646,583     828,314     34,636.3  :copy_in
     13.1       15,579,791         61     255,406.4     250,565.0     224,195     331,982     19,171.5  :copy_out
      2.7        3,151,723         61      51,667.6      47,083.0      45,870     236,148     24,401.7  :kernel
```

The test's range, and 61 of each phase, one per call. Which phases are whose,
and how they nest, is in the trace:

```bash
nsys stats --force-export=true --report nvtx_pushpop_trace bench-out/BenchDemo_Gpu_05_NvtxAnnotation.nsight/profile.nsys-rep
```

Its first seven rows, with the lines before the table and the other 177 rows
cut:

```
...
 Start (ns)    End (ns)    Duration (ns)  DurChild (ns)  DurNonChild (ns)            Name              PID      TID    Lvl  NumChild  RangeId  ParentId  RangeStack          NameTree
 -----------  -----------  -------------  -------------  ----------------  ------------------------  -------  -------  ---  --------  -------  --------  ----------  ------------------------
 164,210,426  165,038,740        828,314              0           828,314  :copy_in                  112,721  112,721    0         0        1            :1          :copy_in
 165,040,111  165,276,259        236,148              0           236,148  :kernel                   112,721  112,721    0         0        2            :2          :kernel
 165,276,851  165,608,833        331,982              0           331,982  :copy_out                 112,721  112,721    0         0        3            :3          :copy_out
 165,632,703  224,527,759     58,895,056     58,568,638           326,418  :NvtxAnnotation.G1Phases  112,721  112,721    0       180        4            :4          :NvtxAnnotation.G1Phases
 165,742,824  166,493,861        751,037              0           751,037  :copy_in                  112,721  112,721    1         0        5         4  :4:5        --:copy_in
 166,495,314  166,549,546         54,232              0            54,232  :kernel                   112,721  112,721    1         0        6         4  :4:6        --:kernel
 166,549,777  166,871,305        321,528              0           321,528  :copy_out                 112,721  112,721    1         0        7         4  :4:7        --:copy_out
...
```

- **Level 0, before the test's range:** the warmup call's three phases. The
  warmup runs before the harness opens the test's range, so its phases have no
  parent. Its `kernel` range is the longest of the 61, 236.1 us: it holds the
  process's first launch, which loads the kernel's code (`cuLibraryLoadData`,
  40.3 us), and the kernel's first run (40.0 us).
- **The test's range** (`RangeId` 4) has 180 children, three for each of the 60
  measured calls. They take 58.57 ms of it (`DurChild`); the other 0.33 ms
  (`DurNonChild`) lie outside them: 110 us before the first call's `copy_in`,
  while the harness starts the measurement, 205 us in the gaps from one phase
  to the next, and 12 us after the last `copy_out`, while the harness ends the
  measurement.
- **Level 1, inside it:** each measured call's `copy_in`, `kernel` and
  `copy_out`, in that order, each closed before the next opens, with `ParentId`
  4 and a `--:` in `NameTree` for their depth.

`cuda_api_sum.txt`, which covers the whole process, counts the extra waits:
183 `cudaStreamSynchronize`, three for each of the 61 calls.

## Step 4: Read the Ranges

By the summary's medians, a `G1Phases` call is 666 us in `copy_in`, 47 us in
`kernel` and 251 us in `copy_out`: 964 us of the 967 us a call took under
`nsys`. The start and end of every range, CUDA call and GPU operation are in
the report's traces, which `nsys stats` writes as CSV files:

```bash
nsys stats --force-export=true --report nvtx_pushpop_trace --report cuda_api_trace \
  --report cuda_gpu_trace --format csv --output phases \
  bench-out/BenchDemo_Gpu_05_NvtxAnnotation.nsight/profile.nsys-rep
```

That writes `phases_nvtx_pushpop_trace.csv`, `phases_cuda_api_trace.csv` and
`phases_cuda_gpu_trace.csv` in the current directory. Matching each range with
the CUDA calls and GPU operations that start and end inside it splits every
phase in four (medians in microseconds over the 60 measured calls of Step 3's
capture; each column is a median of its own, so a row's parts need not add up
to its median):

| Range      | Median | Before its first CUDA call | From that call to the GPU's first operation | GPU operations | From the last one to the range's end |
| ---------- | ------ | -------------------------- | ------------------------------------------- | -------------- | ------------------------------------ |
| `copy_in`  | 665.9  | 387.6                      | 220.2                                       | 39.8           | 17.0                                 |
| `kernel`   | 47.1   | 2.0                        | 7.6                                         | 22.5           | 14.7                                 |
| `copy_out` | 250.3  | 0.3                        | 7.0                                         | 15.3           | 224.6                                |

What the ranges say about the call:

- **The GPU works about 78 us of it:** the two copies in (39.8 us from the
  first one's start to the second one's end), the kernel (22.5 us) and the copy
  back (15.3 us).
- **The host copies take most of it.** `copy_in` spends 388 us before its first
  CUDA call, which is the host copying x and y, 4.19 MB each, into the pinned
  buffers; `copy_out` spends 225 us after its copy, which is the wait returning
  and the host copying y back out. In Step 2's capture these copies were the
  time with no CUDA call between one call's wait and the next call's first copy;
  the ranges name them.
- **The first copy starts late.** From queueing the first copy to the GPU
  starting it, 220 us pass, against 15 us in Step 2's `G1`: Step 3's capture is
  in this rig's slow band and Step 2's in its fast band (see
  [What Should Reproduce](#what-should-reproduce)). In four more captures of
  Step 2's command the delay took 216 us in the three in the slow band and
  16 us in the one in the fast band. The ranges place the delay: it is the
  first copy's, which follows about 610 us in which the GPU had nothing to do.
  The kernel and the copy back, each queued right after a wait, start within
  8 us.
- **A range is not its work.** The `kernel` range, 47.1 us, holds the launch
  call, the kernel's 22.5 us and the wait returning; read a kernel's own time
  from the GPU's summary (`cuda_gpu_kern_sum.txt`), as walkthrough 11 does.

What not to conclude: that `G1` spends its time the same way to the
microsecond. The ranges describe `G1Phases`, which waits three times a call and
queues each phase only after the last one finished; it took 23.7 us a call more
than `G1` in Step 1, and under `nsys` 69.3 to 78.6 us more than `G1` in the
three pairs of captures in which both were in the slow band (in the other two
pairs, Step 2's and Step 3's captures among them, `G1` was in the fast band,
and the two differ by 305.5 and 291.5 us). The GPU's work and the host's
copies are the same in both calls; what the waits change is when each piece
starts.

## What Should Reproduce

| Reading                              | On this rig                                                                                                                 | Elsewhere                                                                                                                 |
| ------------------------------------ | --------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| Step 2's ranges                      | one, `NvtxAnnotation.G1`, with no range inside                                                                              | the same: they are the code's                                                                                             |
| Step 3's ranges                      | the test's, with 60 calls' `copy_in`, `kernel`, `copy_out` at level 1 inside it; the warmup's three at level 0 before it    | the same; the check below holds them                                                                                      |
| CUDA calls a call                    | `G1`: three copies, one launch, one wait; `G1Phases`: the same with three waits                                             | the same                                                                                                                  |
| phase medians (`nvtx_pushpop_sum`)   | `copy_in` 659.1 to 671.9 us, `kernel` 46.4 to 47.6 us, `copy_out` 247.3 to 253.8 us, over five captures of Step 3's command | the order and what each holds should match; their lengths depend on the host's copies, the GPU and how they are connected |
| the GPU's operations in a `G1` call  | 69.1 to 70.7 us, over five captures of Step 2's command                                                                     | depends on the GPU; on a discrete GPU the copies cross PCIe and take longer ([walkthrough 10](10_GPU_BASIC_WORKFLOW.md))  |
| the test's range after its last call | 0.22 ms (Step 2); 0.22 to 0.25 ms over the ten captures of Steps 2 and 3 (below)                                            | the last call's wait returning and its copy of y; their length depends on the host                                        |
| `G1Phases` minus `G1` (Step 1)       | 23.7 to 68.0 us over fifteen runs (below)                                                                                   | what a wait costs depends on the GPU and its driver                                                                       |
| absolute times                       | 648.6 / 672.3 us (the reference run)                                                                                        | will differ                                                                                                               |

The demo's two tests fail if their answer is wrong; the ranges are held by the
check described in [What Keeps This Page True](#what-keeps-this-page-true).

**The test's range closes with its last call.** In Step 2's capture it ended
0.22 ms after the last copy back, and over the ten captures of Steps 2 and 3,
0.22 to 0.25 ms after it: the last call's wait returning and its copy of y
out. The harness closes the range as that call returns, before it summarizes
the repeats and prints the result line.

**Both tests move between two bands on this rig.** All fifteen runs of Step
1's command, with the clocks locked, landed in the fast band: `G1` read 634.0
to 648.6 us and `G1Phases` 667.2 to 703.9 us, with CVs of 0.4% to 2.7%, and
`G1Phases` read 23.7 to 68.0 us more than `G1` in each. Under `nsys`, eight of
the ten captures were in the slow band, with the GPU starting a call's first
copy 216 to 220 us after the host queued it by their medians: `G1` read 893.9
to 895.3 us in three, and `G1Phases` 961.1 to 972.9 us in all five. Step 2's
capture of `G1` was in the fast band, 661.1 us, with the GPU starting a call's
first copy 15 us after the host queued it, and so was one more capture of
`G1`, 669.6 us, at 16 us. The rig document describes the bands
([rig-specific behavior](../../docs/rigs/RIG_THOR_AGX.md#5-rig-specific-behavior)).
Another run of unchanged code can land outside every range on this page.

## If It Does Not Match

- **No range named after the test.** It comes from `--profile nsight` (or
  `--profile ncu`). Started under `nsys` without that flag, the demo records
  only its own ranges: a capture of `G1Phases` typed by hand without it held 61
  of each phase and no `NvtxAnnotation.G1Phases`. `bench run --profile nsight`
  passes the flag to the binary, as its `Running:` line shows.
- **No ranges at all.** In a build without the CUDA toolkit's `nvtx3` headers,
  `BENCH_NVTX_SCOPE` and the test's range compile to nothing, and the demo still
  runs and passes. The check below skips in such a build and says why.
- **A range that holds none of its GPU work.** A range closes when the host
  pops it; without the wait at the end of a phase, nothing keeps it open until
  the GPU has run the phase's work, and it can close first. With the `kernel`
  phase's wait removed, the check reported all eight calls of one run, the
  first as:

  ```
  call 0, range kernel holds 0 kernel(s), 0 copy(ies) to the device, 0 copy(ies) back, 0 other
  ```

- **The run was not captured, and it failed.** `--profile nsight` without
  `nsys` around the process captures nothing: the test runs and passes, and
  the run exits with status 4, after its report names the command that would
  capture it; see [walkthrough 11](11_NSIGHT_PROFILER.md#if-it-does-not-match).
- **`nsys` stops before the benchmark starts.** `nsys` keeps its temporary
  files under `/tmp/nvidia`, and an Nsight tool run as root, such as `ncu` under
  `sudo` in walkthroughs 11 and 12, can leave that folder owned by root. An
  ordinary user's `nsys` then cannot create its own folder in it. On this rig,
  with root's `/tmp/nvidia` in place, a `bench run --profile nsight` of
  walkthrough 11's demo printed:

  ```
  Running: nsys profile -o bench-out/BenchDemo_Gpu_02_NsightProfiler.nsight/profile -t cuda,nvtx --force-overwrite true ./build/bin/ptests/BenchDemo_Gpu_02_NsightProfiler --profile nsight --gtest_filter=NsightProfiler.KernelOneThreadPerBlock --cycles 20 --repeats 3
  Failed to create directory "/tmp/nvidia/nsight_systems": Permission denied

  NOTE: If you are using a system that does not allow writing to "/tmp" or
  where the "/tmp" directory has limited storage you can use the TMPDIR environment
  variable to set a different location.
  Error: the benchmark exited with status 1
  ```

  Set `TMPDIR` to a folder of your own before `bench run`
  (`export TMPDIR=$(mktemp -d)`). Root's folder holds the working files of any
  Nsight tool running as root, so remove it (`sudo rm -rf -- /tmp/nvidia`) only
  when none is running. The check below skips in this case and quotes what
  `nsys` printed.

- **`nsys stats` refuses the report.** After `bench run` has summarized a
  report, `nsys stats` without `--force-export=true` can stop at the SQLite
  export left beside it; every read on this page passes the flag (walkthrough
  11 shows the message).
- **`G1` or `G1Phases` moved by a quarter or more.** They move between two
  bands on this rig (above): under `nsys`, `G1`'s three slow-band captures read
  34% to 35% more than its two fast-band ones. The reference run has both in
  the fast band, as every run of Step 1's command on this page does.

## Check Against the Reference

```bash
bench compare src/bench/demo/reference/thor/13_nvtx_annotation.csv nvtx_annotation.csv
```

```
Test                         Baseline     Candidate       Delta         %   Base CV   Cand CV        Result
-----------------------  ------------  ------------  ----------  --------  --------  --------  ------------
NvtxAnnotation.G1           648.60200     640.93600    -7.66600     -1.2%      2.7%      0.6%  neutral
NvtxAnnotation.G1Phases     672.30300     670.05400    -2.24900     -0.3%      0.5%      0.6%  neutral

  2 neutral

  Labels compare the median change against the 5.0% threshold.
  They describe the difference between two runs, not a significance test;
  the CV of each run is its own spread, not the spread between the runs.
```

The candidate is the last of Step 1's fifteen runs. It and the reference both
landed in the fast band, and both tests read `neutral`: `G1` 1.2% and
`G1Phases` 0.3% below the reference. `bench compare` labels a test `REGRESSION`
when its median is more than the threshold (5% unless `--threshold` says
otherwise) above the reference's, `IMPROVEMENT` when it is more than that below
it, and `neutral` otherwise. The labels describe the difference between two
runs and are not a significance test; the two CV columns are each run's own
spread, not the spread between the runs. Compare a run with the reference only
when both landed in the same band (above).

The reference CSV is the run Step 1 shows, the first of the fifteen. Its
medians are 648.6 and 672.3 us: `G1`'s is the highest of the fifteen runs'
634.0 to 648.6 us, and `G1Phases`'s near the middle of their 667.2 to
703.9 us. Its `gitHash` column reads `unknown`:
`git describe` found no git checkout in the folder the run started in. Its
`hostname` column holds the board's host name, `kalex`.

## What Keeps This Page True

- `NvtxRanges.RecordedByNsightSystems`, a test program of its own beside the
  demo
  ([`05_NvtxAnnotation_Ranges_uTest.cpp`](../gpu/utst/05_NvtxAnnotation_Ranges_uTest.cpp),
  built as `TestDemoNvtxRanges`), runs the demo's two tests under
  `nsys profile -t cuda,nvtx` with `--profile nsight`, eight measured calls and
  one warmup each, and reads the report's push/pop trace and GPU trace with
  `nsys stats`. It fails unless each test has one range of its own; `G1`'s
  holds no range and its eight kernels; `G1Phases`'s holds `copy_in`, `kernel`
  and `copy_out` for each call, in that order, directly inside it, each around
  its own copies or kernel; and the warmup's three phases lie outside both. It
  counts and orders; it compares no durations. It skips, saying why, where
  `nsys` is not on `PATH`, where there is no CUDA device and in a build without
  NVTX headers, all decided before anything runs, and where `nsys` stops before
  the demo's tests start because it cannot create its temporary files, quoting
  `nsys`. Otherwise it fails unless both tests pass under `nsys`, `nsys` exits
  0 and the report is written, and a failure says how the run ended and where
  its files are kept. Beside it, `NsysCsvTest`, `NsysReportTest` (two real
  reports of the demo, from Nsight Systems 2025.3.2 and 2026.3.1),
  `NvtxTraceTest` and `NsysCaptureTest` (stand-ins for `nsys` that exit early,
  are killed or stop on their temporary files) hold its reading and its
  judgement to their cases.
- `TestBenchNsightRange`
  ([`ProfilerNsightRange_uTest.cu`](../../utst/ProfilerNsightRange_uTest.cu))
  holds the range named after the test to its measurement without `nsys`: a
  small library stands in for the NVTX tool and records every push and pop,
  and the test fails unless the range opens after the warmup and closes before
  the measurement returns, for a kernel, a CPU baseline, a multi-GPU and a CPU
  measurement, and for two measurements in one test, and unless a measurement
  that fails, on the GPU or the CPU, closes its range before the error reaches
  the caller and leaves the next measurement a range of its own. Two more cases
  hold a profiler built directly: `endMeasure()` closes its range once, and
  for a request the run refuses it opens none.
- The example's unit tests hold `G1` to the CPU loop's answers.

All of them are registered with `ctest`, the range tests under the `nsight`
label (the check also under `demo`), so a GPU build's test run includes them:

```bash
ctest --test-dir build -L nsight
```

On this rig, with `TMPDIR` set to a folder of your own
(`TMPDIR=$(mktemp -d) ctest --test-dir build -L nsight`), it selects 34 tests,
and all 34 pass: the check, the nine cases of `TestBenchNsightRange`, and 24
entries for `NsysCsvTest`, `NsysReportTest`, `NvtxTraceTest` and
`NsysCaptureTest`. Without that `TMPDIR` the check passed too, on a board with
no `/tmp/nvidia` left from an earlier run; while `/tmp/nvidia` is root's, it
skips instead ([If It Does Not Match](#if-it-does-not-match)).

The demo's two timing tests are not registered: what they measure belongs to
the machine they run on.

## See Also

- [Demo 11: Nsight Systems and Nsight Compute](11_NSIGHT_PROFILER.md) -- the
  same example's CUDA calls and kernels, and `bench run --profile nsight`
- [Demo 10: GPU Basic Workflow](10_GPU_BASIC_WORKFLOW.md) -- the GPU harness and
  the SAXPY example
- [GPU Guide: NVTX annotation API](../../docs/GPU_GUIDE.md#nvtx-annotation-api)
- [Reference Rig: NVIDIA Jetson AGX Thor](../../docs/rigs/RIG_THOR_AGX.md)
- [Shared Examples](../README.md#shared-examples) -- the SAXPY example and its
  tests
