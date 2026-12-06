# Demo 12: Shared Memory Bank Conflicts

**Reference rig:** [NVIDIA Jetson AGX Thor](../../docs/rigs/RIG_THOR_AGX.md)
**Build:** Release
**Example:** a 1,024 x 1,024 matrix transpose private to this demo
([`03_SharedMemoryOpt_Transpose.cu`](../gpu/03_SharedMemoryOpt_Transpose.cu)):
no shared example has a bank conflict to show
**Tools:** Nsight Compute 2025.3.1

## Overview

A matrix transpose three ways: through global memory alone, through a tile
in shared memory, and through the same tile with each row padded by one
float. On this rig the tile takes the kernel from 102.56 to 75.95 us per
launch, and the padding takes it to 40.90 us: 2.5x end to end, 1.9x from one
float per row. The timer says the padding mattered; it cannot say why. Nsight
Compute can: the tiled kernel's reads of one tile column land in one
shared-memory bank and are served 32 times over, and the padded tile's land
in 32 banks and are served once. This page reads that from ncu's counters,
and a check under `ctest` holds the demo to it.

This is the last of the GPU walkthroughs. It assumes walkthrough
[10](10_GPU_BASIC_WORKFLOW.md) (the GPU harness and its CSV) and
[11](11_NSIGHT_PROFILER.md) (Nsight Compute, `bench run --profile ncu`, and
what a replay does to a kernel's time).

## What Is a Bank Conflict, and What Nsight Compute Counts

Shared memory is split into 32 banks, each four bytes wide, so consecutive
floats sit in consecutive banks and the pattern repeats every 32 floats. A
warp's load from shared memory is served in one pass, one _wavefront_, when
its 32 lanes touch 32 different banks (or the same word). Lanes that touch
different words in the same bank are served in turn, one wavefront each: a
warp whose 32 lanes all read one bank takes 32. Nothing in the source says
which happens; the addresses decide, and the counters show it.

Nsight Compute counts it, per launch:

- `smsp__inst_executed_op_shared_ld.sum`: the shared-memory load
  instructions the kernel executed, one per warp per load in the source
  (ncu's rules call each one a request).
- `smsp__sass_l1tex_data_pipe_lsu_wavefronts_mem_shared_op_ld.sum`: the
  wavefronts those instructions took, as the instruction stream sees them.
  One per instruction is the best case.
- `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum`: ncu's
  bank-conflict counter for shared loads, the figure its rule quotes. On this
  page's launches it reads as the wavefronts the L1TEX unit served beyond one
  per request (Step 4 shows the arithmetic).

The first two make the mechanism exact (32 against 1 per request, below); the
third is the headline. ncu's `MemoryWorkloadAnalysis_Tables` section turns
them into a sentence naming the conflict's degree.

**In Vernier:** `--profile ncu` selects the Nsight Compute backend, and
`bench run <binary> --profile ncu` starts the binary under
`ncu -o bench-out/<binary>.ncu/kernel_profile -f --target-processes all`. That
wrap collects ncu's default sections (on this rig throughput, workload
distribution, launch statistics and occupancy; walkthrough 11 reads the last
two) into `bench-out/<binary>.ncu/kernel_profile.ncu-rep`, and none of them
carries a bank-conflict figure. `bench run` passes ncu the set, sections and
metrics named with `--profile-args` (`--set`, `--section`, `--metrics`) and no
other option; this page types the ncu command itself, with the sections and
metrics it reads. The CSV's `occupancy` column is the harness's estimate from
the launch shape, the device's limits and the static shared memory the demo
hands `withLaunchConfig()`; its `cuptiStaticSmemBytes` column is CUPTI's reading
of the kernel's static shared memory.

**Needs:** the CUDA toolkit on `PATH` with `ncu`, and a GPU build: the rig's
[setup](../../docs/rigs/RIG_THOR_AGX.md#2-one-time-setup) and
[build](../../docs/rigs/RIG_THOR_AGX.md#3-build). On this rig the GPU's
performance counters are for administrators only, so `ncu` runs under `sudo`.

## The Example

Every kernel maps one thread to one element of a 1,024 x 1,024 matrix of
floats (4 MiB in, 4 MiB out), in blocks of 32 x 32 threads, and reads its
input along a row, so its reads are coalesced. They differ in how the
transposed element reaches the output. The naive kernel writes it straight to
its column:

```cpp
__global__ void transposeNaive(const float* input, float* output, int dim) {
  const int X = blockIdx.x * TILE_DIM + threadIdx.x;
  const int Y = blockIdx.y * TILE_DIM + threadIdx.y;
  if (X < dim && Y < dim) {
    // A warp reads 32 consecutive floats of one row and writes them dim
    // floats apart, down one column: one transaction in, 32 out.
    output[X * dim + Y] = input[Y * dim + X];
  }
}
```

The tiled kernel stages a 32 x 32 tile in shared memory, so both the global
reads and the global writes run along rows; the transpose happens in the
tile, where each warp reads one column:

```cpp
__global__ void transposeSharedConflict(const float* input, float* output, int dim) {
  __shared__ float tile[TILE_DIM][TILE_DIM];

  const int X = blockIdx.x * TILE_DIM + threadIdx.x;
  const int Y = blockIdx.y * TILE_DIM + threadIdx.y;
  if (X < dim && Y < dim) {
    // Each warp fills one row of the tile from one row of the input.
    tile[threadIdx.y][threadIdx.x] = input[Y * dim + X];
  }
  __syncthreads();

  const int OUT_X = blockIdx.y * TILE_DIM + threadIdx.x;
  const int OUT_Y = blockIdx.x * TILE_DIM + threadIdx.y;
  if (OUT_X < dim && OUT_Y < dim) {
    // Each warp reads one column of the tile and writes it as one row of
    // the output. The 32 elements of a column are TILE_DIM floats apart,
    // and TILE_DIM is a multiple of the bank count, so all 32 lanes read the
    // same bank: the read is served 32 times over.
    output[OUT_Y * dim + OUT_X] = tile[threadIdx.x][threadIdx.y];
  }
}
```

The padded kernel is the same code with the tile one float wider per row:

```cpp
__global__ void transposeSharedPadded(const float* input, float* output, int dim) {
  __shared__ float tile[TILE_DIM][TILE_DIM + 1]; // rows TILE_DIM + 1 floats apart

  const int X = blockIdx.x * TILE_DIM + threadIdx.x;
  const int Y = blockIdx.y * TILE_DIM + threadIdx.y;
  if (X < dim && Y < dim) {
    tile[threadIdx.y][threadIdx.x] = input[Y * dim + X];
  }
  __syncthreads();

  const int OUT_X = blockIdx.y * TILE_DIM + threadIdx.x;
  const int OUT_Y = blockIdx.x * TILE_DIM + threadIdx.y;
  if (OUT_X < dim && OUT_Y < dim) {
    // The same column read, but the elements are TILE_DIM + 1 floats apart:
    // each lands one bank further than the last, so the 32 lanes read 32
    // banks and the read is served once.
    output[OUT_Y * dim + OUT_X] = tile[threadIdx.x][threadIdx.y];
  }
}
```

The arithmetic of the column read: element `[k][c]` of a 32-wide tile sits
`k * 32 + c` floats from the tile's start, and `(k * 32 + c) mod 32` is `c`
whatever `k` is, so a warp reading column `c` reads 32 words of bank `c`: 32
wavefronts. In the 33-wide tile the same element sits `k * 33 + c` floats in,
and `(k * 33 + c) mod 32` is `(k + c) mod 32`: 32 different banks for the 32
rows, one wavefront. The pad costs 128 bytes per tile. It fixes this column
read of a row-major tile; it is not a general cure for strided access along a
row, and this page measures no other stride.

The demo ([`03_SharedMemoryOpt_Demo.cu`](../gpu/03_SharedMemoryOpt_Demo.cu))
measures each kernel in a test of its own, one CSV row each. The tiled one:

```cpp
/**
 * @test The transpose through a shared-memory tile. The global reads and
 *       writes are both coalesced; every warp's reads of one tile column
 *       land in one bank, so each is served 32 times over.
 */
PERF_GPU_TEST(SharedMemoryOpt, SharedWithBankConflicts) {
  PERF_GPU_GUARD(perf);

  DeviceMatrices device;
  ASSERT_TRUE(device.ok()) << "device allocation failed";
  const std::vector<float> INPUT = rampMatrix();
  ASSERT_TRUE(device.upload(INPUT)) << "device upload failed";

  const dim3 GRID = sm::transposeGrid(sm::MATRIX_DIM);
  const dim3 BLOCK = sm::transposeBlock();
  const auto LAUNCH = [&](cudaStream_t s) {
    sm::transposeSharedConflict<<<GRID, BLOCK, 0, s>>>(device.input(), device.output(),
                                                       sm::MATRIX_DIM);
  };
  perf.cudaWarmup(LAUNCH);
  // The tile is static shared memory, declared in the kernel; the harness is
  // told its size so its occupancy estimate can account for it.
  perf.cudaKernel(LAUNCH, "transpose_shared_conflict")
      .withLaunchConfig(GRID, BLOCK, sm::TILE_BYTES)
      .measure();

  std::vector<float> output(N);
  ASSERT_TRUE(device.download(output)) << "device download failed";
  EXPECT_EQ(transposeMismatches(INPUT, output, sm::MATRIX_DIM), 0U)
      << "the kernel did not transpose the input";
}
```

`withLaunchConfig()` is handed the tile's bytes (`TILE_BYTES`, 4,096; the
padded tile's `TILE_PADDED_BYTES`, 4,224), which the harness's occupancy
estimate accounts for. After the measurement the test reads the output back
and fails unless it is the transpose of the input, so a kernel that stops
transposing fails its own test. The three kernels are also held to a CPU
transpose, and their declared shared memory to those constants, by
`TestDemoTranspose` ([What Keeps This Page True](#what-keeps-this-page-true)).

## Step 1: Measure

Inside the rig document's
[measurement procedure](../../docs/rigs/RIG_THOR_AGX.md#4-running-a-measurement)
(clocks locked with `jetson_clocks` and restored afterwards, the host thread
on core 13), from the source tree, after the rig's build:

```bash
taskset -c 13 ./build/bin/ptests/BenchDemo_Gpu_03_SharedMemoryOpt --repeats 10 --csv shared_memory_opt.csv
```

The CSV lands in the working directory under the name given; the demo writes
nothing else. Captured output:

```
[==========] Running 3 tests from 1 test suite.
[----------] Global test environment set-up.
[----------] 3 tests from SharedMemoryOpt
[ RUN      ] SharedMemoryOpt.NaiveGlobalMemory
[gpu] NVML reported no SM clock, maximum SM clock, power draw, power limit or GPU temperature (Not Supported): smClockMHz, throttling, powerDrawW, powerLimitW, temperatureC and temperatureDeltaC stay empty.
[SharedMemoryOpt.NaiveGlobalMemory]  102.564 us/call  CV=0.0%  ~9.8K calls/s  (p10=102.562 p90=102.564 sd=0.002)
[       OK ] SharedMemoryOpt.NaiveGlobalMemory (10558 ms)
[ RUN      ] SharedMemoryOpt.SharedWithBankConflicts
[SharedMemoryOpt.SharedWithBankConflicts]  75.950 us/call  CV=0.0%  ~13.2K calls/s  (p10=75.946 p90=75.956 sd=0.004)
[       OK ] SharedMemoryOpt.SharedWithBankConflicts (7705 ms)
[ RUN      ] SharedMemoryOpt.SharedPadded
[SharedMemoryOpt.SharedPadded]  40.902 us/call  CV=0.0%  ~24.4K calls/s  (p10=40.886 p90=40.915 sd=0.012)
[       OK ] SharedMemoryOpt.SharedPadded (4162 ms)
[----------] 3 tests from SharedMemoryOpt (22426 ms total)

[----------] Global test environment tear-down
[==========] 3 tests from 1 test suite ran. (22426 ms total)
[  PASSED  ] 3 tests.

=========================================================================================
Test                                      Median (us)     CV%     Calls/s  Status
-----------------------------------------------------------------------------------------
SharedMemoryOpt.NaiveGlobalMemory             102.564    0.0%        9.8K  OK
SharedMemoryOpt.SharedWithBankConflicts        75.950    0.0%       13.2K  OK
SharedMemoryOpt.SharedPadded                   40.902    0.0%       24.4K  OK
-----------------------------------------------------------------------------------------
3 tests | 3 stable | 0 unstable
```

What to read: the three medians and their CVs. The naive transpose takes
102.56 us per launch, the tiled one 75.95 us and the padded one 40.90 us, each
steady within its run (CV 0.1% or less): the tile is worth 1.35x, the
padding another 1.86x, 2.51x in all.

## Step 2: Read the GPU Columns

```bash
source build/.env
bench summary shared_memory_opt.csv
```

```
Test                                      Median (us)       P10       P90        CV       Calls/sec  Stable
---------------------------------------  ------------  --------  --------  --------  --------------  ------
SharedMemoryOpt.NaiveGlobalMemory           102.56400  102.56200  102.56400      0.0%            9750  yes
SharedMemoryOpt.SharedPadded                 40.90160  40.88640  40.91480      0.0%           24449  yes
SharedMemoryOpt.SharedWithBankConflicts      75.94960  75.94600  75.95610      0.0%           13167  yes

  3 tests, sorted by name
```

The GPU columns are in the CSV, by name:

```bash
awk -F, 'NR == 1 { for (i = 1; i <= NF; i++) col[$i] = i; print "test kernelTimeUs occupancy cuptiStaticSmemBytes cuptiKernelLaunches"; next }
         { print $col["test"], $col["kernelTimeUs"], $col["occupancy"], $col["cuptiStaticSmemBytes"], $col["cuptiKernelLaunches"] }' \
  shared_memory_opt.csv | column -t
```

```
test                                     kernelTimeUs  occupancy  cuptiStaticSmemBytes  cuptiKernelLaunches
SharedMemoryOpt.NaiveGlobalMemory        102.563745    0.666667   0                     1000
SharedMemoryOpt.SharedWithBankConflicts  75.949634     0.666667   4096                  1000
SharedMemoryOpt.SharedPadded             40.901564     0.666667   4224                  1000
```

`kernelTimeUs` is the wall median: these tests declare no transfers, so a
call is one launch. `cuptiStaticSmemBytes` is what CUPTI read: no shared
memory in the naive kernel, one 32 x 32 tile of floats (4,096 bytes) in the
tiled one, 32 rows of 33 (4,224 bytes) in the padded one; the demo hands the
harness the same numbers. `cuptiKernelLaunches` counts the 1,000 launches of
the untimed batch the harness runs after the measured repeats, one per cycle
up to its limit of 1,000 (a repeat here is 10,000 cycles).

`occupancy` reads 0.667 for all three, and that is right. A block of 1,024
threads is 32 warps; an SM on this GPU holds 48 warps but only one such
block, so the estimate is 32 of 48 whatever the tile weighs. Telling the
harness the tile's bytes changes nothing here, because the block, not the
tile, is the limit. Step 3 shows ncu reaching the same figure the same way.

## Step 3: Count the Bank Conflicts

With the clocks still locked, profile the three kernels with the three
metrics and the sections this page reads. ncu replays every launch, so keep
the launches few (`--cycles 3 --repeats 1`: with the harness's warmup, 14
launches per kernel). As root on this rig, then give the report back to your
user:

```bash
sudo env PATH="$PATH" ncu --target-processes all \
  --section LaunchStats --section Occupancy --section MemoryWorkloadAnalysis_Tables \
  --metrics smsp__inst_executed_op_shared_ld.sum,smsp__sass_l1tex_data_pipe_lsu_wavefronts_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum \
  -o shared_memory_opt -f ./build/bin/ptests/BenchDemo_Gpu_03_SharedMemoryOpt --cycles 3 --repeats 1
sudo chown "$(id -u):$(id -g)" shared_memory_opt.ncu-rep
```

Captured output, with all but the first `==PROF== Profiling` line of each
kernel cut, and the absolute paths of the checkout and of the working
directory written `...`:

```
[==========] Running 3 tests from 1 test suite.
[----------] Global test environment set-up.
[----------] 3 tests from SharedMemoryOpt
[ RUN      ] SharedMemoryOpt.NaiveGlobalMemory
==PROF== Connected to process 622877 (.../build/bin/ptests/BenchDemo_Gpu_03_SharedMemoryOpt)
==PROF== Profiling "transposeNaive" - 0: 0%....50%....100% - 31 passes
...
[gpu] in-process CUPTI collection disabled for this run (external Nsight session or VERNIER_DISABLE_CUPTI); CUPTI CSV columns will be empty.
...
[gpu] NVML reported no SM clock, maximum SM clock, power draw, power limit or GPU temperature (Not Supported): smClockMHz, throttling, powerDrawW, powerLimitW, temperatureC and temperatureDeltaC stay empty.
[bench] Nsight Compute (ncu) profiles this process, and its instrumentation adds to what host timers and CUDA events measure, so no measurement is timed: every row's wallMedian, wallP10, wallP90, wallP99, wallP999, wallMin, wallMax, wallMean, wallStddev, wallCV, callsPerSecond and stable cells stay empty, and so do a GPU row's kernelTimeUs, transferTimeUs, speedupVsCpu, memBandwidthGBs, multiGpuEfficiency and p2pBandwidthGBs. ncu's own measurements are in its report.
[SharedMemoryOpt.NaiveGlobalMemory]  not timed: Nsight Compute (ncu) profiles this process
[       OK ] SharedMemoryOpt.NaiveGlobalMemory (20374 ms)
[ RUN      ] SharedMemoryOpt.SharedWithBankConflicts
==PROF== Profiling "transposeSharedConflict" - 14: 0%....50%....100% - 31 passes
...
[gpu] in-process CUPTI collection disabled for this run (external Nsight session or VERNIER_DISABLE_CUPTI); CUPTI CSV columns will be empty.
...
[SharedMemoryOpt.SharedWithBankConflicts]  not timed: Nsight Compute (ncu) profiles this process
[       OK ] SharedMemoryOpt.SharedWithBankConflicts (15470 ms)
[ RUN      ] SharedMemoryOpt.SharedPadded
==PROF== Profiling "transposeSharedPadded" - 28: 0%....50%....100% - 31 passes
...
[gpu] in-process CUPTI collection disabled for this run (external Nsight session or VERNIER_DISABLE_CUPTI); CUPTI CSV columns will be empty.
...
[SharedMemoryOpt.SharedPadded]  not timed: Nsight Compute (ncu) profiles this process
[       OK ] SharedMemoryOpt.SharedPadded (15316 ms)
[----------] 3 tests from SharedMemoryOpt (51161 ms total)

[----------] Global test environment tear-down
[==========] 3 tests from 1 test suite ran. (51161 ms total)
[  PASSED  ] 3 tests.

=========================================================================================
Test                                      Median (us)     CV%     Calls/s  Status
-----------------------------------------------------------------------------------------
SharedMemoryOpt.NaiveGlobalMemory                   -       -           -  NOT TIMED
SharedMemoryOpt.SharedWithBankConflicts             -       -           -  NOT TIMED
SharedMemoryOpt.SharedPadded                        -       -           -  NOT TIMED
-----------------------------------------------------------------------------------------
3 tests | 0 stable | 0 unstable | 3 not timed
==PROF== Disconnected from process 622877
==PROF== Report: .../shared_memory_opt.ncu-rep
```

The run took 51 seconds for 42 launches at 31 passes each. The harness prints
no time under ncu, whose work adds to every measured call: it says why once
(the `[bench]` line) and prints `not timed` for each test and `NOT TIMED` in
its table; the timings are Step 1's. The report is `shared_memory_opt.ncu-rep` in the
working directory. Read it with the same `ncu`:

```bash
ncu --import shared_memory_opt.ncu-rep --print-summary per-kernel
```

Per kernel, the minimum, maximum and average over its 14 launches of the
metrics, of the four shared-memory rows of the Launch Statistics section and
of the last six rows of the Occupancy section (the line naming the process,
the sections' other rows and ncu's closing note on averages are cut):

```
  transposeNaive(const float *, float *, int) (32, 32, 1)x(32, 32, 1), Device 0, CC 11.0, Invocations 14
    Section: Command line profiler metrics
    -------------------------------------------------------------- ----------- ------- ------- -------
    Metric Name                                                    Metric Unit Minimum Maximum Average
    -------------------------------------------------------------- ----------- ------- ------- -------
    l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum                      0.00    0.00    0.00
    smsp__inst_executed_op_shared_ld.sum                                  inst    0.00    0.00    0.00
    smsp__sass_l1tex_data_pipe_lsu_wavefronts_mem_shared_op_ld.sum                0.00    0.00    0.00
    -------------------------------------------------------------- ----------- ------- ------- -------

    Section: Launch Statistics
    ...
    Shared Memory Configuration Size           Kbyte         8.19         8.19         8.19
    Driver Shared Memory Per Block       Kbyte/block         1.02         1.02         1.02
    Dynamic Shared Memory Per Block       byte/block         0.00         0.00         0.00
    Static Shared Memory Per Block        byte/block         0.00         0.00         0.00
    ...
    Section: Occupancy
    ...
    Block Limit Shared Mem                block    8.00    8.00    8.00
    Block Limit Warps                     block    1.00    1.00    1.00
    Theoretical Active Warps per SM        warp   32.00   32.00   32.00
    Theoretical Occupancy                     %   66.67   66.67   66.67
    Achieved Occupancy                        %   34.72   42.01   35.96
    Achieved Active Warps Per SM           warp   16.66   20.16   17.26
    ------------------------------- ----------- ------- ------- -------

  transposeSharedConflict(const float *, float *, int) (32, 32, 1)x(32, 32, 1), Device 0, CC 11.0, Invocations 14
    Section: Command line profiler metrics
    -------------------------------------------------------------- ----------- ------------ ------------ ------------
    Metric Name                                                    Metric Unit      Minimum      Maximum      Average
    -------------------------------------------------------------- ----------- ------------ ------------ ------------
    l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum                   1,016,809.00 1,016,936.00 1,016,871.43
    smsp__inst_executed_op_shared_ld.sum                                  inst    32,768.00    32,768.00    32,768.00
    smsp__sass_l1tex_data_pipe_lsu_wavefronts_mem_shared_op_ld.sum             1,048,576.00 1,048,576.00 1,048,576.00
    -------------------------------------------------------------- ----------- ------------ ------------ ------------

    Section: Launch Statistics
    ...
    Shared Memory Configuration Size           Kbyte         8.19         8.19         8.19
    Driver Shared Memory Per Block       Kbyte/block         1.02         1.02         1.02
    Dynamic Shared Memory Per Block       byte/block         0.00         0.00         0.00
    Static Shared Memory Per Block       Kbyte/block         4.10         4.10         4.10
    ...
    Section: Occupancy
    ...
    Block Limit Shared Mem                block    1.00    1.00    1.00
    Block Limit Warps                     block    1.00    1.00    1.00
    Theoretical Active Warps per SM        warp   32.00   32.00   32.00
    Theoretical Occupancy                     %   66.67   66.67   66.67
    Achieved Occupancy                        %   65.02   65.35   65.16
    Achieved Active Warps Per SM           warp   31.21   31.37   31.28
    ------------------------------- ----------- ------- ------- -------

  transposeSharedPadded(const float *, float *, int) (32, 32, 1)x(32, 32, 1), Device 0, CC 11.0, Invocations 14
    Section: Command line profiler metrics
    -------------------------------------------------------------- ----------- --------- --------- ---------
    Metric Name                                                    Metric Unit   Minimum   Maximum   Average
    -------------------------------------------------------------- ----------- --------- --------- ---------
    l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum                      326.00    374.00    345.29
    smsp__inst_executed_op_shared_ld.sum                                  inst 32,768.00 32,768.00 32,768.00
    smsp__sass_l1tex_data_pipe_lsu_wavefronts_mem_shared_op_ld.sum             32,768.00 32,768.00 32,768.00
    -------------------------------------------------------------- ----------- --------- --------- ---------

    Section: Launch Statistics
    ...
    Shared Memory Configuration Size           Kbyte         8.19         8.19         8.19
    Driver Shared Memory Per Block       Kbyte/block         1.02         1.02         1.02
    Dynamic Shared Memory Per Block       byte/block         0.00         0.00         0.00
    Static Shared Memory Per Block       Kbyte/block         4.22         4.22         4.22
    ...
    Section: Occupancy
    ...
    Block Limit Shared Mem                block    1.00    1.00    1.00
    Block Limit Warps                     block    1.00    1.00    1.00
    Theoretical Active Warps per SM        warp   32.00   32.00   32.00
    Theoretical Occupancy                     %   66.67   66.67   66.67
    Achieved Occupancy                        %   63.71   63.80   63.77
    Achieved Active Warps Per SM           warp   30.58   30.62   30.61
    ------------------------------- ----------- ------- ------- -------
    ...
```

## Step 4: Read the Report

`--page details` prints every launch with the rules ncu applies to it:

```bash
ncu --import shared_memory_opt.ncu-rep --page details
```

For the first launch of the tiled kernel, the two rules under its Memory
Workload Analysis Tables section, the first for its shared loads and the
second for its shared stores:

```
    OPT   Est. Local Speedup: 96.88%
          The memory access pattern for shared loads might not be optimal and causes on average a 32.0 - way bank
          conflict across all 32768 shared load requests.This results in 1016846 bank conflicts,  which represent
          96.88% of the overall 1049614 wavefronts for shared loads. Check the Source Counters section for uncoalesced
          shared loads.
    ----- --------------------------------------------------------------------------------------------------------------
    OPT   Est. Local Speedup: 13.47%
          The memory access pattern for shared stores might not be optimal and causes on average a 1.2 - way bank
          conflict across all 32768 shared store requests.This results in 5100 bank conflicts,  which represent 13.47%
          of the overall 37868 wavefronts for shared stores. Check the Source Counters section for uncoalesced shared
          stores.
```

- **The tiled kernel's column reads conflict 32 ways.** 32,768 requests per
  launch: 1,024 blocks of 32 warps, each warp reading one column of its tile
  (`smsp__inst_executed_op_shared_ld.sum`). They took 1,048,576 wavefronts
  (`smsp__sass_l1tex_data_pipe_lsu_wavefronts_mem_shared_op_ld.sum`): 32
  per request, the same on all 14 launches. That is the "32.0 - way bank
  conflict" of the first rule: every lane of the warp reading the same bank,
  served one after another. ncu's counter reads 1,016,809 to 1,016,936 per
  launch, 31.03 per request: the wavefronts its L1TEX unit served beyond one
  per request (on this launch, 1,049,614 - 32,768 = 1,016,846, the rule's own
  figures), which is 96.88% of them, 31 of every 32.
- **The padded kernel's do not.** 32,768 requests, 32,768 wavefronts: one
  each, on every launch. The counter reads 326 to 374, one for every 88 to
  101 requests, and ncu prints no rule for its shared loads. The L1TEX unit's
  wavefront counts run a little above the instruction stream's (1,038 of
  1,049,614 on the tiled kernel's launch above, and those few hundred here),
  an extra the tile's access pattern does not predict and this page does not
  explain; the check bounds it at 2% of the tiled kernel's count.
- **The naive kernel loads nothing from shared memory.** 0 requests, 0
  wavefronts, 0 conflicts. Its rule is about the writes the tile was
  introduced to fix, under the same section of its first launch:

  ```
      OPT   Est. Speedup: 48.44%
            The memory access pattern for global stores to L2 might not be optimal. On average, only 4.0 of the 32 bytes
            transmitted per sector are utilized by each thread. This applies to the 96.8% of sectors missed in L1TEX.
            This could possibly be caused by a stride between threads. Check the Source Counters section for uncoalesced
            global stores.
  ```

  Each warp writes 32 floats a whole row apart, so every 32-byte sector it
  touches carries four useful bytes. That is what the tile fixed (1.35x in
  Step 1), and the padding then fixed the tile (1.86x).

- **Occupancy is the same for all three, and ncu says why.** Theoretical
  Occupancy 66.67%: `Block Limit Warps 1`, a 1,024-thread block being 32 of
  the SM's 48 warps and only one fitting; the tiled kernels' rule:

  ```
      OPT   Est. Local Speedup: 33.33%
            The 8.00 theoretical warps per scheduler this kernel can issue according to its occupancy are below the
            hardware maximum of 12. This kernel's theoretical occupancy (66.7%) is limited by the required amount of
            shared memory, and the number of warps within each block.
  ```

  `Block Limit Shared Mem` is 8 for the naive kernel and 1 for the tiled
  ones. All three run with an 8.19 KB shared-memory configuration, and a
  block takes the driver's 1.02 KB of it plus its own static shared memory
  (Step 3's Launch Statistics rows): none in the naive kernel, so eight
  blocks fit, and a 4.10 KB or 4.22 KB tile in the tiled ones, so one does.
  The limit that binds is still the warps. The harness's `occupancy` column
  in Step 2 is this theoretical figure; the achieved figures (35.96%, 65.16%
  and 63.77% on average) are ncu's measurement.

What not to conclude:

- **That the padded kernel is 32 times faster.** The rule's "Est. Local
  Speedup: 96.88%" is ncu's estimate for the shared loads alone; the kernel
  also reads and writes global memory, and the padding took 1.86x off its
  time, not 32x.
- **That "conflict free" is what the counter reads.** The padded kernel
  still counts a few hundred conflicts per launch, and the counter moves
  between launches of the same kernel, by up to 127 on the tiled kernel and
  48 on the padded one; the exact figures are the wavefronts per request, 32
  and 1.
- **That every rule is about the loads.** The tiled kernel's first launch,
  above, has a second rule, for its shared stores, and every launch of both
  tiled kernels has one; under the same section, the padded kernel's first
  launch has that rule alone:

  ```
      OPT   Est. Local Speedup: 10.53%
            The memory access pattern for shared stores might not be optimal and causes on average a 1.1 - way bank
            conflict across all 32768 shared store requests.This results in 3857 bank conflicts,  which represent 10.53%
            of the overall 36625 wavefronts for shared stores. Check the Source Counters section for uncoalesced shared
            stores.
  ```

  Each warp stores one row of the tile, 32 consecutive floats in 32 banks, so
  the tile's store pattern predicts no conflict. Yet ncu counts 5,034 to
  5,400 store conflicts on each launch of the tiled kernel and 3,788 to 6,031
  on each launch of the padded one, against 32,768 store requests: 12% to
  18% more wavefronts than requests. Like the loads' smaller extra, it is
  not in the access pattern, and this page does not explain it.

- **That a time under ncu means anything.** The harness takes none there
  (Step 3): ncu's replays add to every measured call.
  ncu also prints, on every launch of the details page, that "Data
  collection happened without fixed GPU frequencies": it did not fix the
  clocks itself. Step 3 runs with the clocks locked by `jetson_clocks` (the
  rig's measurement procedure), and the counts do not depend on them: run
  with the clocks left to the governor, Step 3's command counted the same
  requests and wavefronts, and a counter of 1,016,815 to 1,016,942 on the
  tiled kernel and 326 to 391 on the padded one.

## What Should Reproduce

| Reading                                            | On this rig                                                                                                                         | Elsewhere                                                                                                                |
| -------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| wavefronts per shared-load request, tiled / padded | 32 / 1, on every one of 14 launches each                                                                                            | should match on a GPU with 32 four-byte banks                                                                            |
| ncu's bank-conflict counter per launch             | 1,016,809 to 1,016,936 / 326 to 374 over 14 launches each; 1,016,815 to 1,016,942 / 326 to 391 with the clocks left to the governor | the shape the check holds: at least 30 per request on the tiled kernel, under 2% of the tiled kernel's on the padded one |
| padded against tiled, time                         | 1.86x (75.95 against 40.90 us); 1.85x to 1.86x over five locked runs                                                                | the padded kernel should be faster                                                                                       |
| tiled against naive                                | 1.35x; 1.35x in all five                                                                                                            | depends on the memory system                                                                                             |
| padded against naive                               | 2.51x; 2.50x to 2.51x                                                                                                               | depends on the memory system; the padded kernel should be the fastest                                                    |
| `occupancy` column                                 | 0.667 for all three                                                                                                                 | depends on the GPU's block and warp limits                                                                               |
| absolute times                                     | 102.56 / 75.95 / 40.90 us                                                                                                           | will differ                                                                                                              |

The wavefronts per request are the reading to carry elsewhere; they depend
on the code and on the bank width, not on the machine. The five locked runs
are five runs of Step 1's command with the clocks locked, the reference and
Step 1's run among them; a range describes those runs, not a bound, and
another run of the same command can land outside it. With the clocks locked
every CV over the five runs is under 0.1%, the padded kernel's the highest at
0.03%; with them left to the governor the naive kernel's rises to 0.9% to
1.0% over three runs while the other two stay under 0.1%, which makes it the
noisiest measurement on this page.

## If It Does Not Match

- **`ncu` has no permission for the counters.** Run Step 3's ncu command as
  your user, without `sudo env PATH="$PATH"`, and ncu refuses the counters at
  the first launch; the three tests pass untimed, and ncu writes no report
  and exits 1. Its output, with the lines before the first test, the CUPTI
  and NVML notices, the other two tests and the end-of-run table cut, and the
  checkout's absolute path written `...`:

  ```
  ...
  [ RUN      ] SharedMemoryOpt.NaiveGlobalMemory
  ==PROF== Connected to process 624284 (.../build/bin/ptests/BenchDemo_Gpu_03_SharedMemoryOpt)
  ==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0. For instructions on enabling permissions and to get more information see https://developer.nvidia.com/ERR_NVGPUCTRPERM
  ...
  [bench] Nsight Compute (ncu) profiles this process, and its instrumentation adds to what host timers and CUDA events measure, so no measurement is timed: every row's wallMedian, wallP10, wallP90, wallP99, wallP999, wallMin, wallMax, wallMean, wallStddev, wallCV, callsPerSecond and stable cells stay empty, and so do a GPU row's kernelTimeUs, transferTimeUs, speedupVsCpu, memBandwidthGBs, multiGpuEfficiency and p2pBandwidthGBs. ncu's own measurements are in its report.
  [SharedMemoryOpt.NaiveGlobalMemory]  not timed: Nsight Compute (ncu) profiles this process
  [       OK ] SharedMemoryOpt.NaiveGlobalMemory (412 ms)
  ...
  [  PASSED  ] 3 tests.
  ...
  ==PROF== Disconnected from process 624284
  ```

  Run it as Step 3 does, with `sudo env PATH="$PATH"`.

- **`bench run --profile ncu` shows no bank conflicts.** Its wrap collects
  ncu's default sections. Run on the padded kernel alone, as root:

  ```bash
  sudo env PATH="$PATH" bench run ./build/bin/ptests/BenchDemo_Gpu_03_SharedMemoryOpt --profile ncu --cycles 1 --repeats 1 -- --gpu-warmup 1 --gtest_filter=SharedMemoryOpt.SharedPadded
  ```

  Its output, with GoogleTest's framing, ncu's three `==PROF== Profiling`
  lines and the NVML notice cut, and the absolute paths of the checkout and
  of the working directory written `...`:

  ```
  Running: ncu -o bench-out/BenchDemo_Gpu_03_SharedMemoryOpt.ncu/kernel_profile -f --target-processes all ./build/bin/ptests/BenchDemo_Gpu_03_SharedMemoryOpt --cycles 1 --repeats 1 --profile ncu --gpu-warmup 1 --gtest_filter=SharedMemoryOpt.SharedPadded
  ...
  [ RUN      ] SharedMemoryOpt.SharedPadded
  ==PROF== Connected to process 624327 (.../build/bin/ptests/BenchDemo_Gpu_03_SharedMemoryOpt)

  [WARN] Profiler 'ncu': unverified: ncu started this process and writes its report when the process exits; whether it captured the benchmark's GPU work is not checked from inside the process

  [nsight] this process runs under ncu, which writes the report when the process exits.
  ==WARNING== Unable to access the following 8 metrics: mcc__cycles_active.avg, mcc__cycles_active.max, mcc__cycles_active.min, mcc__cycles_active.sum, mcc__cycles_elapsed.avg, mcc__cycles_elapsed.max, mcc__cycles_elapsed.min, mcc__cycles_elapsed.sum.
  ...
  [gpu] in-process CUPTI collection disabled for this run (external Nsight session or VERNIER_DISABLE_CUPTI); CUPTI CSV columns will be empty.
  ...
  [bench] Nsight Compute (ncu) profiles this process, and its instrumentation adds to what host timers and CUDA events measure, so no measurement is timed: every row's wallMedian, wallP10, wallP90, wallP99, wallP999, wallMin, wallMax, wallMean, wallStddev, wallCV, callsPerSecond and stable cells stay empty, and so do a GPU row's kernelTimeUs, transferTimeUs, speedupVsCpu, memBandwidthGBs, multiGpuEfficiency and p2pBandwidthGBs. ncu's own measurements are in its report.
  [SharedMemoryOpt.SharedPadded]  not timed: Nsight Compute (ncu) profiles this process
  [       OK ] SharedMemoryOpt.SharedPadded (7587 ms)
  ...
  [  PASSED  ] 1 test.
  ==PROF== Disconnected from process 624327
  ==PROF== Report: .../bench-out/BenchDemo_Gpu_03_SharedMemoryOpt.ncu/kernel_profile.ncu-rep
  [bench] ncu wrote bench-out/BenchDemo_Gpu_03_SharedMemoryOpt.ncu/kernel_profile.ncu-rep (206328 bytes)
  ```

  The `[WARN]` line is the harness's readiness report for the profiler
  request, printed once per run: `ncu` started the process and writes the
  report when it exits, which the harness cannot check from inside the
  process, so it reports the request unverified (walkthrough 11 explains it).
  `bench run` checks the report after the process exits and names its size.
  The eight `mcc__` metrics are not readable on this rig. The report holds
  four sections and no counter. Read as Step 3 reads its report:

  ```bash
  ncu --import bench-out/BenchDemo_Gpu_03_SharedMemoryOpt.ncu/kernel_profile.ncu-rep --print-summary per-kernel
  ```

  The padded kernel's three launches, with the line naming the process,
  every section's rows and ncu's closing note cut:

  ```
    transposeSharedPadded(const float *, float *, int) (32, 32, 1)x(32, 32, 1), Device 0, CC 11.0, Invocations 3
      Section: GPU Speed Of Light Throughput
      ...
      Section: GPU and Memory Workload Distribution
      ...
      Section: Launch Statistics
      ...
      Section: Occupancy
      ...
  ```

  Use Step 3's command for the counter.

- **`ncu` runs for minutes.** It replays every launch, 31 passes each with
  Step 3's sections and metrics, about 1.1 s per launch here (Step 3's tiled
  and padded tests, 14 launches each, took 15.5 and 15.3 s). Keep
  `--cycles 3 --repeats 1`; the default 10,000 cycles per repeat would take
  hours per kernel.

- **The clocks were not locked.** The launches read a few percent slower and
  the naive kernel's CV rises to about 1%; the ratios hold (1.89x, and 2.58x
  to 2.59x, over three runs with the clocks left to the governor). The third
  of them against the reference:

  ```
  Test                                         Baseline     Candidate       Delta         %   Base CV   Cand CV        Result
  ---------------------------------------  ------------  ------------  ----------  --------  --------  --------  ------------
  SharedMemoryOpt.NaiveGlobalMemory           102.56400     106.24300    +3.67900     +3.6%      0.0%      0.9%  neutral
  SharedMemoryOpt.SharedPadded                 40.92080      41.12510    +0.20430     +0.5%      0.0%      0.0%  neutral
  SharedMemoryOpt.SharedWithBankConflicts      75.95540      77.65890    +1.70350     +2.2%      0.0%      0.0%  neutral

    3 neutral

    Labels compare the median change against the 5.0% threshold.
    They describe the difference between two runs, not a significance test;
    the CV of each run is its own spread, not the spread between the runs.
  ```

- **The report names no kernel of the demo.** A `--gtest_filter` that
  matches none of the three tests profiles nothing; the kernels appear in
  the report as `transposeNaive`, `transposeSharedConflict` and
  `transposeSharedPadded`.

## Check Against the Reference

```bash
bench compare src/bench/demo/reference/thor/12_shared_memory_opt.csv shared_memory_opt.csv
```

Step 1's run against the reference, clocks locked:

```
Test                                         Baseline     Candidate       Delta         %   Base CV   Cand CV        Result
---------------------------------------  ------------  ------------  ----------  --------  --------  --------  ------------
SharedMemoryOpt.NaiveGlobalMemory           102.56400     102.56400    +0.00000     +0.0%      0.0%      0.0%  neutral
SharedMemoryOpt.SharedPadded                 40.92080      40.90160    -0.01920     -0.0%      0.0%      0.0%  neutral
SharedMemoryOpt.SharedWithBankConflicts      75.95540      75.94960    -0.00580     -0.0%      0.0%      0.0%  neutral

  3 neutral

  Labels compare the median change against the 5.0% threshold.
  They describe the difference between two runs, not a significance test;
  the CV of each run is its own spread, not the spread between the runs.
```

`bench compare` labels a test `REGRESSION` when its median is more than the
threshold (5% unless `--threshold` says otherwise) above the reference's,
`IMPROVEMENT` when it is more than that below it, and `neutral` otherwise. The
labels describe the difference between two runs and are not a significance
test; the two CV columns are each run's own spread, not the spread between
the runs. The kernel rows on this page hold still: the widest spread across
the five locked runs was the padded kernel's, 40.85 to 41.00 us.

The reference CSV is the first of the five locked runs of Step 1's command.
Its `gitHash` column reads `unknown`, which the harness records when
`git describe` fails in the folder the run starts in, as it does outside a
git checkout; its `hostname` column holds `kalex`, this board's host name.

## What Keeps This Page True

Three things check what this page shows, and all fail loudly:

- `BankConflicts.CountedByNsightCompute`, a test program of its own beside
  the demo
  ([`03_SharedMemoryOpt_BankConflicts_uTest.cpp`](../gpu/utst/03_SharedMemoryOpt_BankConflicts_uTest.cpp),
  built as `TestDemoBankConflicts`), runs the demo binary under `ncu` with
  Step 3's three metrics on three launches per kernel and reads ncu's CSV.
  It fails unless every launch reads what this page says: no shared load in
  the naive kernel; one request per warp in the tiled kernels; 32 wavefronts
  per request for the tiled kernel and its counter at least 30 per request;
  one wavefront per request for the padded kernel and its counter below 2%
  of the tiled kernel's. A kernel the report names no launch of fails it, and
  so does a padded launch whose counter the report leaves out or gives as
  other than a whole number. It skips where `ncu` is not on `PATH` or no CUDA
  device is present, and where ncu refuses the counters or has no value for a
  metric, quoting ncu's own line. It is registered with `ctest` under the
  `demo` and `ncu` labels, as a component test labelled `gpu` and `rig`:
  `ctest --test-dir build` runs it, and so do its `-L demo` and `-L ncu`
  selections, while a run of the unit class alone (`make test`) leaves it
  out. On this rig the counters are for administrators, so as your user the
  check skips: `ctest --test-dir build -L demo` lists it as skipped without
  saying why, and its output, which ctest keeps in
  `build/Testing/Temporary/LastTest.log`, quotes ncu's refusal. To run it:

  ```bash
  sudo env PATH="$PATH" ctest --test-dir build -L ncu
  sudo chown -R "$(id -u):$(id -g)" build
  ```

  Run so on this rig, ctest selects eleven tests, the check and the ten that
  hold its reading of ncu's CSV and its verdict to logs ncu printed, and all
  eleven pass; the check's line in `LastTest.log` gives each launch's loads,
  wavefronts and conflicts.

  A run that fails keeps the check's temporary directory,
  `vernier-demo-gpu03-` followed by six random characters, with ncu's CSV and
  the demo's output in it. The failure in `LastTest.log` names it:
  `its output is in ...` where the demo did not start under ncu or its tests
  did not all pass, `its log is .../metrics.csv` where ncu did not exit 0, and
  `ncu output kept in ...` otherwise. Run as root, the check leaves it under
  `/tmp`, owned by root, and the `chown` of `build` above does not reach it.
  Read it as root, then remove that directory alone, with your run's name in
  place of this example's:

  ```bash
  sudo rm -rf -- '/tmp/vernier-demo-gpu03-Ab12Cd'
  ```

- `TestDemoTranspose`
  ([`03_SharedMemoryOpt_uTest.cu`](../gpu/utst/03_SharedMemoryOpt_uTest.cu)),
  under the `demo` label, holds the three kernels to a CPU transpose at seven
  matrix sizes (1, 7, 31, 32, 33, 100 and 1,024) and each kernel's declared
  shared memory to the bytes the demo hands the harness.
- The demo's own tests fail unless the kernel they measured transposed the
  input.

The `demo` label runs the first two with every other demo check, and every
test it runs should pass, or skip saying why:

```bash
ctest --test-dir build -L demo
```

Run so on this rig as your user, with `TMPDIR` set to a folder of your own
(`TMPDIR=$(mktemp -d) ctest --test-dir build -L demo`), it selects 177 tests:
171 pass, 5 skip and 1 fails. The five skips are this page's check (ncu's
refusal, above); the two jemalloc checks, because the jemalloc this rig
preloads is built without profiling; the bpftrace write count, because this
rig's kernel has no `syscalls:sys_enter_write` tracepoint; and the RAPL energy
check, which reads Intel's energy registers. The failure is
`OffCpu.CapturesTheLockWait`, a bpftrace check that fails on this rig (see the
[rig page](../../docs/rigs/RIG_THOR_AGX.md)). Run without that `TMPDIR` while
`/tmp/nvidia` is root's, as a root `ncu` run such as the one above can leave
it, `NvtxRanges.RecordedByNsightSystems` skips as well, because `nsys` cannot
write there ([walkthrough 13](13_NVTX_ANNOTATION.md#if-it-does-not-match)):
170 pass, 6 skip and 1 fails.

The demo's timing tests are not registered: what they measure belongs to the
machine they run on.

## See Also

- [Demo 10: GPU Basic Workflow](10_GPU_BASIC_WORKFLOW.md) -- the GPU harness
  and its CSV columns
- [Demo 11: Nsight Systems and Nsight Compute](11_NSIGHT_PROFILER.md) -- `bench run --profile ncu`,
  what a replay does to a kernel's time, and the occupancy rows read in full
- [GPU Guide: understanding occupancy](../../docs/GPU_GUIDE.md#understanding-occupancy)
- [Reference Rig: NVIDIA Jetson AGX Thor](../../docs/rigs/RIG_THOR_AGX.md)
- [Demos README](../README.md) -- every demo, and the contract each
  walkthrough meets
