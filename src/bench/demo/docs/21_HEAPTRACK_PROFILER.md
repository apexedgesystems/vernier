# Demo 21: heaptrack for Allocation Profiling

**Reference rig:** [Raspberry Pi 4](../../docs/rigs/RIG_PI4.md)
**Build:** Release
**Example:** [`join`](../examples/join/inc/Join.hpp) (see [Shared Workloads](../README.md#5-shared-workloads))
**Tools:** heaptrack 1.5.0

## Overview

A timer says how long a function takes. heaptrack says where it asks the
allocator for memory, and how often. This walkthrough profiles the `join`
example from [Demo 01](01_BASIC_WORKFLOW.md): on this rig `joinV0` takes about
58 times as long as `joinV1`, and heaptrack shows how differently the two use
the allocator. `joinV0` calls it 1,995 times per call, `joinV1` once.

## What is heaptrack?

heaptrack is a heap profiler for Linux. It starts your program with a library
preloaded that intercepts the C allocation functions (`malloc`, `free`,
`realloc` and their relatives), records every call with the call stack that
made it, and writes the record to a file. `heaptrack_print`, or the graphical
`heaptrack_gui`, reads the file after the program exits and ranks the places
that allocate: by number of calls, by share of the peak, by temporary
allocations, and by leaks.

Its cost is paid per allocation, because each one is recorded with its call
stack. Code that seldom allocates runs close to full speed; code that
allocates constantly slows down in proportion. In the runs below, `joinV0`
took 4,057 us per call under heaptrack against 1,079 us without it, 3.8 times
as long, and `joinV1` 29.4 us against 18.6 us, 1.6 times. Time the code
without heaptrack, and use heaptrack to count.

It sees only what goes through the malloc family. Memory mapped directly with
`mmap` never reaches it, and neither do C++ allocations served by an allocator
that replaces `operator new` without calling `malloc`, as tcmalloc does: see
[If It Does Not Match](#if-it-does-not-match).

**In Vernier:** `bench run <binary> --profile heaptrack` starts the benchmark
under heaptrack for you, as `heaptrack -o <dir>/<binary>.heaptrack/run
<binary> ...`, where `<dir>` is `--profile-output-dir` (`bench-out` when you
give none). heaptrack writes one recording for the whole process when it
exits: `run.zst` when heaptrack was built with zstd support and the `zstd`
program is installed, as on this rig, and `run.gz` otherwise. Because the
recording covers the whole process, profile one test per run with
`--gtest_filter`.

**Needs:** the `heaptrack` package, which the rig document's
[one-time setup](../../docs/rigs/RIG_PI4.md#2-one-time-setup) installs; no
privileges, since heaptrack runs as your user; and a build without tcmalloc,
which is the default.

## The Example

`joinV0` is the version people write first:

```cpp
std::string joinV0(const std::vector<std::string>& parts, char sep) {
  std::string out;
  for (const std::string& part : parts) {
    // Two temporaries per part, and a copy of everything joined so far
    out = out + part + sep;
  }
  return out;
}
```

`joinV1` measures the answer first, allocates once, and appends in place:

```cpp
std::string joinV1(const std::vector<std::string>& parts, char sep) {
  std::size_t total = 0;
  for (const std::string& part : parts) {
    total += part.size() + 1;
  }

  std::string out;
  out.reserve(total); // One allocation, the final size
  for (const std::string& part : parts) {
    out += part;
    out += sep;
  }
  return out;
}
```

Both return the same string, and the example's unit tests
([`Join_uTest.cpp`](../examples/join/utst/Join_uTest.cpp)) hold them to that.
What differs is how often they ask for memory. `out + part` builds a new
string holding everything joined so far plus the part, and adding `sep` then
needs a bigger buffer again: two allocations for every part, apart from the
first few, whose joined text still fits inside the string object itself.
`joinV1` asks once, for the final size.

The demo, [`cpu/15_HeaptrackProfiler_Demo.cpp`](../cpu/15_HeaptrackProfiler_Demo.cpp),
measures each version in its own test, over the same 1,000 words as Demo 01:

```cpp
PERF_THROUGHPUT(Heaptrack, JoinV0) {
  PERF_GUARD(perf);

  const auto PARTS = demo::makeParts(PART_COUNT, PART_SEED);
  ASSERT_EQ(demo::joinV0(PARTS, SEPARATOR).size(), demo::joinedSize(PARTS));

  volatile std::size_t sink = 0;
  perf.warmup([&] { sink = demo::joinV0(PARTS, SEPARATOR).size(); });
  perf.throughputLoop([&] { sink = demo::joinV0(PARTS, SEPARATOR).size(); }, "join_v0");
}
```

Two things about this test matter under heaptrack. It calls only its own
version -- the example's `joinedSize` checks the answer without calling either
one, or allocating -- so a recording of `Heaptrack.JoinV0` holds none of
`joinV1`'s allocations, and the other way round. And it calls its version a
known number of times: once for the check, once to warm up, then `--cycles`
times per repeat. With `--cycles 100 --repeats 1` that is 102 calls, the number
the counts below divide by.

## Step 1: Measure

```bash
source build/.env     # puts the bench CLI on PATH
taskset -c 3 ./build/bin/ptests/BenchDemo_15_HeaptrackProfiler \
  --target-time 50ms --repeats 10 --csv run1.csv
```

Captured output:

```
[==========] Running 2 tests from 1 test suite.
[----------] Global test environment set-up.
[----------] 2 tests from Heaptrack
[ RUN      ] Heaptrack.JoinV0
[target-time] 50.000 ms -> cycles=46 (calibrated 1080.8150 us/call, batch of 2)
[Heaptrack.JoinV0]  1079.328 us/call  CV=0.5%  ~927 calls/s  (p10=1077.867 p90=1083.784 sd=4.866)
[       OK ] Heaptrack.JoinV0 (515 ms)
[ RUN      ] Heaptrack.JoinV1
[target-time] 50.000 ms -> cycles=2665 (calibrated 18.7560 us/call, batch of 64)
[Heaptrack.JoinV1]  18.649 us/call  CV=0.5%  ~53.6K calls/s  (p10=18.487 p90=18.753 sd=0.093)
[       OK ] Heaptrack.JoinV1 (499 ms)
[----------] 2 tests from Heaptrack (1015 ms total)

[----------] Global test environment tear-down
[==========] 2 tests from 1 test suite ran. (1015 ms total)
[  PASSED  ] 2 tests.

==================================================================
Test               Median (us)     CV%     Calls/s  Status
------------------------------------------------------------------
Heaptrack.JoinV0      1079.328    0.5%         927  OK
Heaptrack.JoinV1        18.649    0.5%       53.6K  OK
------------------------------------------------------------------
2 tests | 2 stable | 0 unstable
```

This is Demo 01's measurement under this demo's test names: `joinV0` takes
1,079.3 us per call and `joinV1` 18.6 us, 58 times less, with the spread inside
the run (`CV`) at 0.5% for each. Nothing in these lines says why. The next
step asks the allocator.

## Step 2: Profile

Record `joinV0` alone, with a fixed number of calls:

```bash
bench run ./build/bin/ptests/BenchDemo_15_HeaptrackProfiler --profile heaptrack \
  --cycles 100 --repeats 1 --profile-output-dir heaptrack-v0 \
  -- --gtest_filter='Heaptrack.JoinV0'
```

Captured output, with the working folder's absolute path written `...`:

```
Running: heaptrack -o heaptrack-v0/BenchDemo_15_HeaptrackProfiler.heaptrack/run ./build/bin/ptests/BenchDemo_15_HeaptrackProfiler --cycles 100 --repeats 1 --profile heaptrack --profile-output-dir heaptrack-v0 --gtest_filter=Heaptrack.JoinV0
heaptrack output will be written to ".../heaptrack-v0/BenchDemo_15_HeaptrackProfiler.heaptrack/run.zst"
starting application, this might take some time...
Note: Google Test filter = Heaptrack.JoinV0
[==========] Running 1 test from 1 test suite.
[----------] Global test environment set-up.
[----------] 1 test from Heaptrack
[ RUN      ] Heaptrack.JoinV0
[heaptrack] wrapping detected; heap profile will be written at process
[heaptrack] exit. Artifact directory: heaptrack-v0/BenchDemo_15_HeaptrackProfiler.heaptrack
[Heaptrack.JoinV0]  4057.212 us/call  CV=0.0%  ~246 calls/s  (p10=4057.212 p90=4057.212 sd=0.000)
[       OK ] Heaptrack.JoinV0 (638 ms)
[----------] 1 test from Heaptrack (640 ms total)

[----------] Global test environment tear-down
[==========] 1 test from 1 test suite ran. (644 ms total)
[  PASSED  ] 1 test.
heaptrack stats:
        allocations:            204091
        leaked allocations:     109
        temporary allocations:  34
Heaptrack finished! Now run the following to investigate the data:

  heaptrack --analyze ".../heaptrack-v0/BenchDemo_15_HeaptrackProfiler.heaptrack/run.zst"
[bench] heaptrack wrote heaptrack-v0/BenchDemo_15_HeaptrackProfiler.heaptrack/run.zst (59392 bytes)
```

The `Running:` line is the command `bench run` built. The benchmark's
heaptrack backend only reports where the recording goes; heaptrack itself
prints its totals as the process exits, and the last line is `bench run`'s:
after heaptrack exited, it checks that the recording was written and names
its size. The recording is the only file the run writes, and
`find heaptrack-v0 -type f` lists it:

```
heaptrack-v0/BenchDemo_15_HeaptrackProfiler.heaptrack/run.zst
```

`allocations: 204091` counts the whole process: the 102 calls of `joinV0`,
and whatever GoogleTest and the harness allocated around them. The time on
the result line is one repeat under heaptrack, the 3.8 times from above; it
is not a measurement of `joinV0`.

## Step 3: Read the Report

```bash
heaptrack_print --print-peaks 0 --print-temporary 0 --peak-limit 3 --sub-peak-limit 0 \
  heaptrack-v0/BenchDemo_15_HeaptrackProfiler.heaptrack/run.*
```

The options keep the report to one ranking: `--print-peaks 0` and
`--print-temporary 0` drop the rankings by peak memory and by temporary
allocations, `--peak-limit 3` keeps the top three places, and
`--sub-peak-limit 0` leaves out the call stacks that lead to each. The glob
matches the one recording in the folder: `run.zst` here, `run.gz` where
heaptrack writes that instead. Captured output, with the standard library's
frames between the allocation call and `joinV0`, and the source and library
lines under each frame, cut (`...`):

```
reading file "heaptrack-v0/BenchDemo_15_HeaptrackProfiler.heaptrack/run.zst" - please wait, this might take some time...
Debuggee command was: ./build/bin/ptests/BenchDemo_15_HeaptrackProfiler --cycles 100 --repeats 1 --profile heaptrack --profile-output-dir heaptrack-v0 --gtest_filter=Heaptrack.JoinV0
finished reading file, now analyzing data:

MOST CALLS TO ALLOCATION FUNCTIONS
203490 calls to allocation functions with 37.44K peak consumption from
std::__new_allocator<>::allocate(unsigned long, void const*)
  ...
vernier::bench::demo::joinV0(std::vector<> const&, char)
  ...
  and 203490 from 6 other places

148 calls to allocation functions with 0B peak consumption from
vernier::bench::ReadinessContext::capture()
  ...
  and 148 from 12 other places

55 calls to allocation functions with 0B peak consumption from
testing::Message::Message()
  ...
  and 55 from 54 other places


total runtime: 0.67s.
calls to allocation functions: 204091 (305525/s)
temporary memory allocations: 35 (52/s)
peak heap memory consumption: 161.81K
peak RSS (including heaptrack overhead): 6.72M
total memory leaked: 14.36K
suppressed leaks: 1.63K
```

Each entry is a place that calls an allocation function, with the number of
calls it made; its stack runs from the allocation call itself, through the
standard library's string code (cut here), to the code that asked. The first
leads to `joinV0`: 203,490 calls in 102 calls of `joinV0`, which is 1,995 per
call. The next two are three orders of magnitude down: the harness copying
its environment, which it does among other times to decide the
`--profile heaptrack` request and to record the run's git revision (148
calls), and GoogleTest's own bookkeeping (55); the process total at the
bottom, 204,091, is those three and the rest of the program together.

"From 6 other places" means heaptrack merged six call stacks into the entry.
They are the two allocations inside `joinV0` -- the temporary built for
`out + part` and the bigger buffer `+ sep` needs -- reached from the three
places the test calls it: the check, the warmup and the measured loop. With
this rig's compiler both allocation calls are made from `joinV0`'s own code,
so both stacks lead to it.

What to conclude: `joinV0` asks the allocator for memory about twice for
every part it appends, where `joinV1` asks once in all, and allocating less
often is the change that separates them. What not to conclude: that
allocation is all of `joinV0`'s time. Each new buffer is also filled by
copying everything joined so far, and heaptrack does not measure that
copying; a CPU profiler does.

## Step 4: Confirm the Fix

Record `joinV1` the same way:

```bash
bench run ./build/bin/ptests/BenchDemo_15_HeaptrackProfiler --profile heaptrack \
  --cycles 100 --repeats 1 --profile-output-dir heaptrack-v1 \
  -- --gtest_filter='Heaptrack.JoinV1'
heaptrack_print --print-peaks 0 --print-temporary 0 --peak-limit 3 --sub-peak-limit 0 \
  heaptrack-v1/BenchDemo_15_HeaptrackProfiler.heaptrack/run.*
```

Captured output of the run, trimmed to the command, the result, heaptrack's
totals and `bench run`'s last line:

```
Running: heaptrack -o heaptrack-v1/BenchDemo_15_HeaptrackProfiler.heaptrack/run ./build/bin/ptests/BenchDemo_15_HeaptrackProfiler --cycles 100 --repeats 1 --profile heaptrack --profile-output-dir heaptrack-v1 --gtest_filter=Heaptrack.JoinV1
...
[Heaptrack.JoinV1]  29.412 us/call  CV=0.0%  ~34.0K calls/s  (p10=29.412 p90=29.412 sd=0.000)
...
heaptrack stats:
        allocations:            701
        leaked allocations:     109
        temporary allocations:  136
...
[bench] heaptrack wrote heaptrack-v1/BenchDemo_15_HeaptrackProfiler.heaptrack/run.zst (17213 bytes)
```

and of the report, cut the same way:

```
reading file "heaptrack-v1/BenchDemo_15_HeaptrackProfiler.heaptrack/run.zst" - please wait, this might take some time...
Debuggee command was: ./build/bin/ptests/BenchDemo_15_HeaptrackProfiler --cycles 100 --repeats 1 --profile heaptrack --profile-output-dir heaptrack-v1 --gtest_filter=Heaptrack.JoinV1
finished reading file, now analyzing data:

MOST CALLS TO ALLOCATION FUNCTIONS
148 calls to allocation functions with 0B peak consumption from
vernier::bench::ReadinessContext::capture()
  ...
  and 148 from 12 other places

102 calls to allocation functions with 0B peak consumption from
std::__new_allocator<>::allocate(unsigned long, void const*)
  ...
vernier::bench::demo::joinV1(std::vector<> const&, char)
  ...
  and 102 from 3 other places

55 calls to allocation functions with 0B peak consumption from
testing::Message::Message()
  ...
  and 55 from 54 other places


total runtime: 0.07s.
calls to allocation functions: 701 (9736/s)
temporary memory allocations: 137 (1902/s)
peak heap memory consumption: 146.94K
peak RSS (including heaptrack overhead): 6.53M
total memory leaked: 14.36K
suppressed leaks: 1.63K
```

`joinV1` made 102 calls to allocation functions in 102 calls: one each, the
`reserve`. It no longer ranks first: the harness's 148 come before it and
GoogleTest's 55 after, and the whole process made 701 allocations against
`joinV0`'s 204,091. The reading changed the way the timing did, and for the
reason the report named.

Both recordings report 109 leaked allocations, 14.36K: memory still held when
heaptrack wrote its record at exit. None of it is `joinV0`'s or `joinV1`'s,
whose strings are freed on every call. The leak report
(`heaptrack_print --print-leaks 1`) names who holds it, ten places at most
unless `--peak-limit` allows more: the bench library's profiler registry,
with the backends it registers when it loads and the readiness decision for
this run's `--profile heaptrack` request, which the library keeps for the life
of the process; the watchdog the library arms around a profiled measurement,
whose state and thread it keeps until the process exits; objects the bench
library builds when it loads; and the C library's output buffers. Past those
ten come more of the bench library's, GoogleTest's own and gperftools'
profiler handler. The count is the program's, not the code's: it stays the
same from `joinV0` to `joinV1`.

## What Should Reproduce

| Reading                        | On this rig                                                            | Elsewhere                                                                                    |
| ------------------------------ | ---------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| allocations per call, `joinV0` | 1,995, in one entry whose stacks lead to `joinV0`                      | should match with the same standard library; the entries depend on what the compiler inlined |
| allocations per call, `joinV1` | 1                                                                      | should match                                                                                 |
| `joinV0` / `joinV1` time       | 58x here; 45x to 58x over seven runs                                   | tens of times in an optimized build                                                          |
| time under heaptrack           | `joinV0` 3.8x, `joinV1` 1.6x its time without heaptrack                | grows with the allocation rate; depends on the machine                                       |
| absolute times                 | 1079.3 and 18.6 us/call (943 to 1079 and 18.6 to 21.2 over seven runs) | will differ                                                                                  |

The ranges are seven runs of step 1's command, the run shown there among
them; they describe those runs and are not a bound a run has to meet. The
allocation counts are the readings to carry elsewhere: they depend on the
code and the standard library, not on the machine. The names the report files
them under depend on what the compiler inlined: with this rig's g++ 14.2, both
of `joinV0`'s allocations are filed under `joinV0` itself (step 3).

## If It Does Not Match

- **Both versions report a handful of allocations.** tcmalloc is loaded:
  its own `operator new` serves the C++ allocations without calling `malloc`,
  so heaptrack never sees them. A build configured with
  `-DVERNIER_LINK_TCMALLOC=ON` loads it, and the benchmark then prints a
  warning before it measures. The doctor names it.
  `bench doctor ./build/bin/ptests/BenchDemo_15_HeaptrackProfiler` prints
  `[OK]   heaptrack  heaptrack records /bin/true (probe: /usr/bin/heaptrack -o <private directory>/probe /bin/true, which wrote probe.zst)`
  for the default build, which does not link tcmalloc, and this row for a
  build configured with the option:

  ```
    [WARN] heaptrack  heaptrack records /bin/true, but libtcmalloc is loaded in this process: C++ allocations will be missing from its trace
               Use a build without tcmalloc (-DVERNIER_LINK_TCMALLOC=OFF, the default) and do not preload it.
  ```

  Reconfigure without the option, and do not preload tcmalloc.

- **`bench run` stops before the test starts:**

  ```
  Error: tool not found: 'heaptrack' is not on PATH; --profile heaptrack runs the benchmark under it. Install heaptrack, or run `bench doctor` to see which profilers this machine can use
  ```

  heaptrack is not installed, or not on `PATH`; the doctor reports
  `[FAIL] heaptrack  missing: heaptrack not found on PATH`. Install the package
  from the rig document's one-time setup.

- **`bench run` says heaptrack does not pass the benchmark's exit status
  through.** heaptrack 1.3's script, Ubuntu 22.04's, exits with its trace
  compressor's status, not the benchmark's, which `bench run` finds before
  each run. It then runs heaptrack's script under bash, whose trap takes the
  benchmark's status from the shell that waits on it, once three runs show
  the trap reports a failure, a success and a kill; the doctor's heaptrack
  row runs the same checks. The benchmark's status then decides the run as
  under heaptrack 1.5: a benchmark that fails, crashes or is killed, also
  after its tests passed, fails it with the status that shell saw, such as
  `the benchmark exited with status 134` for an abort, after a line of
  bash's own that names heaptrack's script and the command it started the
  benchmark with. Without bash, or where its report is not right,
  `bench run` refuses heaptrack before anything starts. heaptrack 1.5
  (Ubuntu 24.04's, and this rig's) passes the status through and runs as
  above.

- **The counts do not divide into a whole number per call.** The run made a
  different number of calls: one for the check, the warmup (one call by
  default), then `--cycles` times `--repeats`. `--target-time` chooses
  `--cycles` by timing the call, and under heaptrack that timing is
  heaptrack's; profile with a fixed `--cycles`.

## Check Against the Reference

A reference CSV from this rig ships with the demo:

```bash
bench compare src/bench/demo/reference/pi4/21_heaptrack_profiler.csv run1.csv
```

Captured output, for step 1's `run1.csv`:

```

Test                  Baseline     Candidate       Delta         %   Base CV   Cand CV        Result
----------------  ------------  ------------  ----------  --------  --------  --------  ------------
Heaptrack.JoinV0     970.81700    1079.33000  +108.51300    +11.2%      0.1%      0.5%  REGRESSION
Heaptrack.JoinV1      19.85060      18.64900    -1.20160     -6.1%      0.5%      0.5%  IMPROVEMENT

  1 regression(s)  1 improvement(s)  0 neutral

  Labels compare the median change against the 5.0% threshold.
  They describe the difference between two runs, not a significance test;
  the CV of each run is its own spread, not the spread between the runs.
```

The reference is a run of step 1's command by the same build on this board.
As the note under the table says, a label only compares the median change
with the threshold: `joinV0`'s median is 11.2% above the reference's and
`joinV1`'s 6.1% below, both past the 5% threshold, so the rows read
`REGRESSION` and `IMPROVEMENT`, although nothing changed between the two runs.
Against the reference, the seven runs of step 1's command put `joinV0` between
2.8% below and 11.2% above, `REGRESSION` in one of them, and `joinV1` between
6.2% below and 6.6% above, `IMPROVEMENT` in two and `REGRESSION` in two: read
the medians and the CV columns yourself. The reference holds times, not
allocation counts; the counts are checked by the example's unit tests, below.

## What Keeps This Page True

Two things check what this page shows, and both fail loudly:

- The example's unit tests count the allocations each version makes per call,
  by replacing `operator new` in their test binary with one that counts:
  `JoinAllocationSizesTest.V1AllocatesOnce` fails unless `joinV1` makes
  exactly one at 10, 100, 1,000 and 10,000 parts, and
  `JoinAllocationTest.V0AllocatesFarMoreOftenThanV1` fails unless `joinV0`, at
  1,000 parts, makes at least 500 times as many as `joinV1`. They are
  registered with `ctest`, so an ordinary test run includes them, with the
  other examples' tests under the same label:

  ```bash
  ctest --test-dir build -L demo
  ```

  On this rig the label selects 161 tests, and its summary line reads:

  ```
  100% tests passed, 0 tests failed out of 161
  ```

  Four of them skip, each saying why: the two jemalloc checks, because the
  jemalloc loaded is built without profiling; the RAPL check, which needs an
  Intel CPU; and the Compute Sanitizer helper's run under the tool, which is
  not on `PATH`. How many tests the label selects depends on the build: one
  with the GPU demos adds the GPU examples' tests.

  The check lives in the example's tests, not in the demo, because a counting
  `operator new` and heaptrack each disturb the other. The counter hands
  every C++ allocation to `malloc`, so in the demo heaptrack would see them
  even in a build with tcmalloc, and the demo would stop behaving like a
  program of your own; and under heaptrack, the counter also counts
  heaptrack's own bookkeeping. A build with the thread sanitizer
  (`-DSANITIZER=tsan`) has no counter: the sanitizer's runtime defines
  `operator new` itself, and clang's cannot link beside a replacement, so there
  these tests skip and say why.

- `bench doctor` reports heaptrack as a warning whenever tcmalloc is loaded
  into the benchmark, and `bench doctor --require heaptrack` then fails. The
  bench library's unit tests check that in a build configured with tcmalloc,
  and check that a default build reports heaptrack as ready.

Nothing runs the heaptrack steps automatically: run them on the rig with the
commands above.

## See Also

- [Demo 01: basic workflow](01_BASIC_WORKFLOW.md) -- the same example, timed
- [Demo 14: Massif](14_MASSIF_PROFILER.md) -- heap size over time, where
  heaptrack counts calls
- [Demo 22: jemalloc](22_JEMALLOC_PROFILER.md) -- sampled allocation profiling
- [Reference rigs](../../docs/rigs/README.md) -- what a rig is, and what
  reproduces on one
- [Demos README](../README.md) -- every demo, and the contract each
  walkthrough meets
