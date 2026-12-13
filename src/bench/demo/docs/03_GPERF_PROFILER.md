# Demo 03: gperftools CPU Profiler

**Reference rig:** [Raspberry Pi 4](../../docs/rigs/RIG_PI4.md)
**Build:** Release
**Example:** [`join`](../examples/join/inc/Join.hpp) (see [Shared Workloads](../README.md#5-shared-workloads))
**Tools:** gperftools 2.16 (its CPU profiler and `google-pprof`)

## Overview

A timing says how long a function takes, not where its time goes. This
walkthrough asks a sampling profiler, gperftools, where the time of the slow
`join` goes. The profile names `joinV0`, and then shows that almost none of the
time is in `joinV0`'s own code: it is in the copying and allocating that
`joinV0` asks the C library to do. After the fix, the profile moves the way
the timing does.

## What is gperftools?

gperftools' CPU profiler is a sampling profiler. A timer interrupts the program
100 times per second of CPU time (gperftools' default), and each interrupt
records where the program was: the instruction it was running and the chain of
calls that led there. Afterwards `google-pprof` counts the samples per
function. A function that holds 60% of the samples was running about 60% of the
time, give or take: with about two hundred samples a share is not exact, and
ten profiles of V1 on this rig put `joinV1`'s own share anywhere from
56.5% to 69.5%.

At that rate the profiler costs less than the spread between runs. Over five
alternating pairs of runs of each version on this rig, unprofiled and then
profiled, the profiled medians averaged 2.3% below the unprofiled ones for V0
and 0.4% above them for V1, while the unprofiled runs alone spread over 9.3%
(V0) and 7.5% (V1).

It is not the tool for exact counts of instructions or calls (Callgrind), for
hardware events such as cache misses (perf), or for counting allocations
(heaptrack). It says where the time was, to the function.

**In Vernier:** `--profile gperf` starts the profiler just before a test's
measured repeats and stops it after them, so warmup and the `--target-time`
calibration are not in the profile. The profile is written to
`<Suite.Case>.gperf/cpu.prof` under the working directory
(`--profile-output-dir DIR` moves the root), and
`google-pprof --text <binary> <profile>` reads it.

**Needs:** gperftools' development package when Vernier is built,
`google-pprof` to read the profile, and debug symbols matching the installed C
library (`libc6-dbg` on Debian), which give the library's internal functions
the names this page shows. The rig's
[one-time setup](../../docs/rigs/RIG_PI4.md#2-one-time-setup) installs all
three, and `bench doctor` lists the `gperf` backend as
`[OK]   gperf      gperftools profiles cpu (built: cpu); analyzer /usr/bin/google-pprof`
when it is compiled in and the reader is installed. Without the debug symbols, a
report names each of the library's internal functions after the nearest name
the library exports; [If It Does Not Match](#if-it-does-not-match) shows what
that looks like.

## The Example

The same two functions as [walkthrough 01](01_BASIC_WORKFLOW.md#the-example):

```cpp
std::string joinV0(const std::vector<std::string>& parts, char sep) {
  std::string out;
  for (const std::string& part : parts) {
    // Two temporaries per part, and a copy of everything joined so far
    out = out + part + sep;
  }
  return out;
}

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

Both are declared `[[gnu::noinline]]` in
[`Join.hpp`](../examples/join/inc/Join.hpp). A sample belongs to the function
whose instructions were running, and a function the optimizer had copied into
its caller would have no row of its own in the report.

The demo, [`cpu/03_GperfProfiler_Demo.cpp`](../cpu/03_GperfProfiler_Demo.cpp),
runs each version over the same 1,000 words in a test of its own,
`GperfProfiler.JoinV0` and `GperfProfiler.JoinV1`, one CSV row each; those are
the tests `--profile gperf` wraps below. That is the whole demo: it measures,
and the profiler reads it. The check that the profile keeps saying what this
page says is a performance test of its own beside the example; see
[What Keeps This Page True](#what-keeps-this-page-true).

## Step 1: Measure

```bash
source build/.env     # puts the bench CLI on PATH
taskset -c 3 ./build/bin/ptests/BenchDemo_03_GperfProfiler \
  --target-time 50ms --repeats 10 --csv run1.csv
```

Captured output:

```
[==========] Running 2 tests from 1 test suite.
[----------] Global test environment set-up.
[----------] 2 tests from GperfProfiler
[ RUN      ] GperfProfiler.JoinV0
[target-time] 50.000 ms -> cycles=50 (calibrated 981.9050 us/call, batch of 2)
[GperfProfiler.JoinV0]  994.447 us/call  CV=0.2%  ~1.0K calls/s  (p10=994.077 p90=997.232 sd=2.277)
[       OK ] GperfProfiler.JoinV0 (515 ms)
[ RUN      ] GperfProfiler.JoinV1
[target-time] 50.000 ms -> cycles=2473 (calibrated 20.2119 us/call, batch of 64)
[GperfProfiler.JoinV1]  20.642 us/call  CV=2.3%  ~48.4K calls/s  (p10=19.845 p90=20.923 sd=0.475)
[       OK ] GperfProfiler.JoinV1 (508 ms)
[----------] 2 tests from GperfProfiler (1024 ms total)

[----------] Global test environment tear-down
[==========] 2 tests from 1 test suite ran. (1024 ms total)
[  PASSED  ] 2 tests.

======================================================================
Test                   Median (us)     CV%     Calls/s  Status
----------------------------------------------------------------------
GperfProfiler.JoinV0       994.447    0.2%        1.0K  OK
GperfProfiler.JoinV1        20.642    2.3%       48.4K  OK
----------------------------------------------------------------------
2 tests | 2 stable | 0 unstable
```

`joinV0` takes 994.4 us per call and `joinV1` 20.6 us, 48 times less, and each
median is steady within its run (CV 0.2% and 2.3%). The next three steps take
one profile per version and read it.

## Step 2: Profile the Slow Version

```bash
bench run ./build/bin/ptests/BenchDemo_03_GperfProfiler --taskset 3 --profile gperf -- \
  --gtest_filter=GperfProfiler.JoinV0 --target-time 200ms --repeats 10
```

Captured output:

```
Running: taskset -c 3 ./build/bin/ptests/BenchDemo_03_GperfProfiler --profile gperf --gtest_filter=GperfProfiler.JoinV0 --target-time 200ms --repeats 10
Note: Google Test filter = GperfProfiler.JoinV0
[==========] Running 1 test from 1 test suite.
[----------] Global test environment set-up.
[----------] 1 test from GperfProfiler
[ RUN      ] GperfProfiler.JoinV0
[target-time] 200.000 ms -> cycles=204 (calibrated 975.7010 us/call, batch of 2)
PROFILE: interrupts/evictions/bytes = 198/33/12872
[GperfProfiler.JoinV0]  977.559 us/call  CV=0.0%  ~1.0K calls/s  (p10=977.331 p90=978.097 sd=0.338)
[       OK ] GperfProfiler.JoinV0 (2024 ms)
[----------] 1 test from GperfProfiler (2024 ms total)

[----------] Global test environment tear-down
[==========] 1 test from 1 test suite ran. (2024 ms total)
[  PASSED  ] 1 test.
```

`bench run` starts the binary with `--profile gperf`, as its `Running:` line
shows; gperftools runs inside the benchmark's own process, so nothing wraps it.
The `PROFILE:` line is gperftools reporting as it stops: 198 samples. The
profile is `GperfProfiler.JoinV0.gperf/cpu.prof`, under the directory
`bench run` ran from.

198 samples for 204 calls x 10 repeats x 977.559 us = 1.99 s of measured time
is 100 per second, and the profile says so itself: the fourth number in its
header is the sampling period, in microseconds.

```bash
od -A d -t d8 -N 40 GperfProfiler.JoinV0.gperf/cpu.prof
```

```
0000000                    0                    3
0000016                    0                10000
0000032                    0
0000040
```

## Step 3: Read the Report

```bash
google-pprof --text ./build/bin/ptests/BenchDemo_03_GperfProfiler GperfProfiler.JoinV0.gperf/cpu.prof
```

Captured output, cut after the last function with samples of its own. The
rows below that have none of their own, only samples in what they called:
`operator new` and `_int_free`, whose samples are in the allocator rows above,
the chain of callers out to `_start`, and more `(inline)` rows. Three of them
are kept:

```
Using local file ./build/bin/ptests/BenchDemo_03_GperfProfiler.
Using local file GperfProfiler.JoinV0.gperf/cpu.prof.
Total: 198 samples
     121  61.1%  61.1%      121  61.1% __memcpy_generic
      26  13.1%  74.2%       30  15.2% _int_malloc
       6   3.0%  77.3%        6   3.0% __GI___libc_free
       5   2.5%  79.8%        5   2.5% unlink_chunk
       3   1.5%  81.3%        4   2.0% _int_free_create_chunk
       3   1.5%  82.8%        3   1.5% checked_request2size
       3   1.5%  84.3%        3   1.5% operator delete@@CXXABI_1.3.9
       3   1.5%  85.9%        3   1.5% std::__cxx11::basic_string::_M_data (inline)
       3   1.5%  87.4%        3   1.5% std::__once_callable@@GLIBCXX_3.4.11
       3   1.5%  88.9%      124  62.6% std::char_traits::copy (inline)
       2   1.0%  89.9%        7   3.5% _int_free_merge_chunk
       2   1.0%  90.9%        4   2.0% std::__cxx11::basic_string::_M_is_local (inline)
       2   1.0%  91.9%        2   1.0% tcache_available
       1   0.5%  92.4%       33  16.7% __GI___libc_malloc
       1   0.5%  92.9%        1   0.5% _init
       1   0.5%  93.4%        1   0.5% _int_free_check
       1   0.5%  93.9%        1   0.5% _int_free_chunk
       1   0.5%  94.4%        1   0.5% _int_free_maybe_consolidate
       1   0.5%  94.9%        1   0.5% alloc_perturb
       1   0.5%  95.5%        1   0.5% free_perturb
       1   0.5%  96.0%        1   0.5% get_max_fast
       1   0.5%  96.5%       58  29.3% std::__cxx11::basic_string::_M_append (inline)
       1   0.5%  97.0%       22  11.1% std::__cxx11::basic_string::_M_destroy (inline)
       1   0.5%  97.5%      125  63.1% std::__cxx11::basic_string::_S_copy (inline)
       1   0.5%  98.0%        4   2.0% std::__cxx11::basic_string::operator= (inline)
       1   0.5%  98.5%        1   0.5% std::char_traits::assign (inline)
       1   0.5%  99.0%        1   0.5% tag_new_usable
       1   0.5%  99.5%        1   0.5% tcache_get_n
       1   0.5% 100.0%        1   0.5% tcache_try_malloc
...
       0   0.0% 100.0%       39  19.7% operator new@@GLIBCXX_3.4
...
       0   0.0% 100.0%      182  91.9% std::operator+ (inline)
...
       0   0.0% 100.0%      194  98.0% vernier::bench::demo::joinV0
```

Each row is one function. `flat` counts the samples taken while that
function's own instructions were running, and `flat%` is its share of the
total; `sum%` adds up `flat%` down the list; `cum` and `cum%` count the samples
taken while the function was running itself or anything it had called. The rows
are sorted by `flat`.

A row marked `(inline)` is code the compiler copied into the function that
calls it. The join example is compiled with line tables (`-g`), which
walkthroughs 07 and 14 need to name its source lines, and from them pprof tells
the copied code apart and gives it a row under the name it has in the source.
Its samples are still the calling function's machine code. So
`vernier::bench::demo::joinV0` has no samples in its own row, while the eight
`(inline)` rows with samples, the string code the compiler placed inside it
(`basic_string::_M_data`, `char_traits::copy` and the others), hold 13:
`joinV0`'s machine code holds 13 of the 198 samples, 6.6%.

Read it from the function you wrote:

- `vernier::bench::demo::joinV0` is on the stack of 194 samples (98.0%), and
  its machine code holds 13 (6.6%). Nearly all of V0's time is spent in
  calls that `joinV0` makes, not in its loop.
- The top row is the C library's `memcpy` (`__memcpy_generic` on this rig), at
  61.1%: copying. `out + part` copies everything joined so far, once per part.
- Most of the other rows are the allocator: `operator new` and the C library's
  `malloc` internals under it (`operator new`'s `cum` is 19.7%), and the free
  path (`operator delete`, `__GI___libc_free`, the `_int_free` rows,
  `unlink_chunk`). The allocator's rows hold 60 samples between them, 30.3%:
  two temporary strings are made and thrown away for every part.
- The `(inline)` rows without samples of their own say which part of the
  source led there: `std::operator+ (inline)` is on the stack of 91.9% of the
  samples, the `out + part + sep` of `joinV0`'s loop.

So the profile names the function to change, and says what its time goes on:
copying and allocating, about two to one.

Two rows are not functions. `_init` (0.5%) is the last name before the binary's
procedure linkage table, the stubs through which it calls into the C library,
and pprof gives a sample the nearest name below its address. The three samples
in `std::__once_callable`, a variable in the C++ library, are the same
stand-in for code there that has no name of its own.

## Step 4: Confirm the Fix

Profile `joinV1` the same way and read its report:

```bash
bench run ./build/bin/ptests/BenchDemo_03_GperfProfiler --taskset 3 --profile gperf -- \
  --gtest_filter=GperfProfiler.JoinV1 --target-time 200ms --repeats 10
google-pprof --text ./build/bin/ptests/BenchDemo_03_GperfProfiler GperfProfiler.JoinV1.gperf/cpu.prof
```

Captured output of the first command:

```
Running: taskset -c 3 ./build/bin/ptests/BenchDemo_03_GperfProfiler --profile gperf --gtest_filter=GperfProfiler.JoinV1 --target-time 200ms --repeats 10
...
[target-time] 200.000 ms -> cycles=10007 (calibrated 19.9851 us/call, batch of 64)
PROFILE: interrupts/evictions/bytes = 208/67/11912
[GperfProfiler.JoinV1]  20.952 us/call  CV=1.4%  ~47.7K calls/s  (p10=20.489 p90=21.071 sd=0.286)
...
```

And of the second, cut after the last function with samples of its own:

```
Using local file ./build/bin/ptests/BenchDemo_03_GperfProfiler.
Using local file GperfProfiler.JoinV1.gperf/cpu.prof.
Total: 208 samples
      71  34.1%  34.1%       71  34.1% __memcpy_generic
      30  14.4%  48.6%       30  14.4% std::__cxx11::basic_string::_M_data (inline)
      29  13.9%  62.5%       29  13.9% std::__cxx11::basic_string::size (inline)
      25  12.0%  74.5%       25  12.0% std::char_traits::assign (inline)
      13   6.2%  80.8%       34  16.3% std::__cxx11::basic_string::capacity (inline)
      12   5.8%  86.5%      195  93.8% vernier::bench::demo::joinV1
      10   4.8%  91.3%       10   4.8% _init
       7   3.4%  94.7%       78  37.5% std::char_traits::copy (inline)
       5   2.4%  97.1%        5   2.4% std::__cxx11::basic_string::_M_length (inline)
       3   1.4%  98.6%      122  58.7% std::__cxx11::basic_string::_M_append (inline)
       1   0.5%  99.0%      197  94.7% std::_Function_handler::_M_invoke
       1   0.5%  99.5%        1   0.5% std::__once_callable@@GLIBCXX_3.4.11
       1   0.5% 100.0%        1   0.5% systrim
...
```

The report moved the way the timing did. `joinV1`'s own row holds 12 samples,
5.8%, and the `(inline)` rows inside it hold 112 more (`basic_string::_M_data`,
`size`, `char_traits::assign`, `capacity` and the rest): its machine code holds
124 of the 208 samples, 59.6%, and it is on the stack of 93.8%. `memcpy` holds
34.1%, now copying each part once, into place, and the allocator is down to 1
sample, 0.5%, for one allocation and one free per call.

Which `(inline)` rows belong to which function, the stacks say. `--stacks`
lists every sampled call stack with its sample count, innermost frame first,
and names that frame after the function whose machine code the sample hit,
with the source line of the code inlined there:

```bash
google-pprof --text --stacks ./build/bin/ptests/BenchDemo_03_GperfProfiler GperfProfiler.JoinV1.gperf/cpu.prof
```

Captured output, cut to its first stack and to the first stack whose innermost
frame is `joinV1`, each cut to the frames in the benchmark, with the
checkout's absolute path written `...`:

```
Using local file ./build/bin/ptests/BenchDemo_03_GperfProfiler.
Using local file GperfProfiler.JoinV1.gperf/cpu.prof.
Total: 208 samples
Stacks:

12       (0000007fbac930d0) ./string/../sysdeps/aarch64/multiarch/../memcpy.S:104:__memcpy_generic
         (000000556e8c9bd3) .../src/bench/demo/examples/join/src/Join.cpp:39:vernier::bench::demo::joinV1
         (000000556e8b777f) 03_GperfProfiler_Demo.cpp:0:std::_Function_handler::_M_invoke
         (000000556e8b931b) ??:0:std::_Function_handler::_M_invoke
         (000000556e8bf3cb) ??:0:vernier::bench::PerfCase::measured
         (000000556e8b8b47) ??:0:GperfProfiler_JoinV1_Test::TestBody
         ...
10       (000000556e8c9bfc) .../src/bench/demo/examples/join/src/Join.cpp:40:vernier::bench::demo::joinV1
         (000000556e8b777f) 03_GperfProfiler_Demo.cpp:0:std::_Function_handler::_M_invoke
         (000000556e8b931b) ??:0:std::_Function_handler::_M_invoke
         (000000556e8bf3cb) ??:0:vernier::bench::PerfCase::measured
         (000000556e8b8b47) ??:0:GperfProfiler_JoinV1_Test::TestBody
         ...
```

The first stack's 12 samples were in `__memcpy_generic`, called from code
compiled from line 39 of `Join.cpp`, `out += part;`, inside `joinV1`; the other
stack's 10 caught code compiled from line 40, `out += sep;`, inside `joinV1`
itself. Counted this way, 124 of the 208 samples have `joinV1` as their
innermost frame: the 59.6% above.

The percentages are shares of each run's own time, so to compare two runs,
multiply by the time per call: V0 spent about 597 us of its 977.6 us per call
in `memcpy` (61.1%), V1 about 7.2 us of its 21.0 us (34.1%).

## Profiling Your Own Code

1. Give the function a test of its own, shaped like the demo's, so that
   `--gtest_filter` can select it alone.
2. Profile that test:

   ```bash
   bench run ./build/bin/ptests/<YourBenchmark> --profile gperf -- \
     --gtest_filter=<Suite.Case> --target-time 200ms --repeats 10
   ```

   Two seconds of measured calls is about 200 samples at the default rate.

3. Read it:

   ```bash
   google-pprof --text ./build/bin/ptests/<YourBenchmark> <Suite.Case>.gperf/cpu.prof
   ```

   Find your function's row: `cum` says how much of the time was spent in it
   or below it, `flat` how much in its own code. A large `cum` over a small
   `flat` means the time is in what it calls, and the rows above it say what.

4. A function the compiler inlined into its caller has no row; its samples
   count as the caller's. The example's two versions are declared
   `[[gnu::noinline]]` so that each keeps its row. And when your code carries
   line tables, code inlined into your function gets `(inline)` rows of its
   own: the function's machine code is its row plus those, and `--stacks`
   shows which rows are whose.

## What Should Reproduce

| Reading                  | On this rig                                                                              | Elsewhere                                                                             |
| ------------------------ | ---------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| V1 against V0            | 48x faster here; 46.1x to 50.8x over twelve runs                                         | tens of times faster in an optimized build                                            |
| `joinV0` in V0's profile | 6.6% own, 98.0% on the stack; 1.5% to 6.5% and 95.5% to 99.5% in the check's ten runs    | should match: a small own share, on the stack of nearly every sample                  |
| `joinV1` in V1's profile | 59.6% own, 93.8% on the stack; 56.5% to 69.5% and 96.0% to 98.0% in the check's ten runs | a large own share                                                                     |
| the rest of V0's samples | `memcpy` 61.1%, the allocator 30.3%                                                      | the same kinds of function; their names depend on the C library and its debug symbols |
| sampling rate            | 100 per second of CPU time                                                               | the same default                                                                      |
| absolute times           | V0 994.4 and V1 20.6 us/call; 959.8 to 1000.1 and 19.5 to 21.0 over twelve runs          | will differ                                                                           |

"Own" is the function's machine code, its row and the `(inline)` rows inside
it, counted from the stacks as step 4 does. The twelve runs are step 1's
command run twelve times on this rig, the reference and the page's run among
them; the check's ten runs are `GperfProfiler.ProfileAttribution` run ten
times on this rig. Those ranges describe those runs; they are
not a bound a run has to meet, and another run can land outside them, as
step 4's profile of V1 does on the stack.

## If It Does Not Match

- **Names like `__xpg_strerror_r` or `timer_settime` at the top of V0's
  report.** Without the C library's debug symbols, pprof knows only the names
  the library exports, and gives each sample the nearest one below its address.
  With `libc6-dbg`'s files out of sight, step 3's command on step 2's profile
  showed `__xpg_strerror_r@@GLIBC_2.17` at 61.1%, the row that is
  `__memcpy_generic` above, and the allocator as `__default_morecore`,
  `timer_settime`, `malloc` and `__libc_free`. The `joinV0` row and the
  `(inline)` rows did not change, because the benchmark's own names are in its
  binary. Install the C library's debug symbols (`libc6-dbg` on Debian) and read
  the same profile again.
- **No `(inline)` rows, and `joinV1`'s own row holds most of V1's samples.**
  The join example was built without its line tables, or stripped. The machine
  code is the same and so is the split between the functions; the report only
  folds the inlined code into its caller's row, so `joinV1`'s row holds what
  step 4 counts from the stacks.
- **`GperfProfiler.ProfileAttribution` is skipped.**
  `gperf backend unavailable: missing: gperftools headers were not present when libbench was built`
  means Vernier was built without gperftools; that build's doctor row reads
  `[FAIL] gperf      missing: gperftools headers were not present when libbench was built`.
  Install its development package, reconfigure and rebuild, and
  `bench doctor build/bin/ptests/BenchDemo_03_GperfProfiler` should list the
  row quoted in Needs. `google-pprof is not on PATH; it reads the profiles`
  means the reader is missing (`google-perftools` on Debian). The test also
  skips under `--profile` (`runs its own profiles; run it without --profile`),
  because it takes profiles of its own, and in a build without optimization:
  `built without optimization; the shares this checks are an optimized build's (run it from a Release build)`.
  In a Debug build on an x86-64 laptop, `joinV1`'s own code held 2.5% of V1's
  samples, against 59.0% in a Release build of the same source.
- **Too few samples.** The profiler's default is 100 samples per second of CPU
  time. Ask for more with `--profile-frequency`:
  `bench run ... --profile gperf --profile-frequency 1000 -- ...` starts the
  benchmark with `CPUPROFILE_FREQUENCY=1000`, and here recorded a
  1,000-microsecond period and took 514 samples in 2.1 s. Setting the variable
  yourself before the process starts works too:
  `CPUPROFILE_FREQUENCY=250 bench run ...` recorded a 4,000-microsecond period
  and took 506 samples in 2.0 s here. Or size the profiled run: the steps above
  use `--target-time 200ms --repeats 10` for about 200 samples. The rate asked
  for is not always the rate taken: this rig's kernel ticks 250 times a second
  (`CONFIG_HZ=250`), so asked for 1,000 samples a second, gperftools took about
  250 a second.
- **`joinV0 [clone .constprop.0]` instead of `joinV0`.** A build with
  link-time optimization lets GCC specialize the function for the one
  separator every caller passes. It is the same function under a longer name.

## Check Against the Reference

A reference CSV from this rig ships with the demo, so you can compare a run of
your own against it:

```bash
bench compare src/bench/demo/reference/pi4/03_gperf_profiler.csv run1.csv
```

Output for step 1's `run1.csv`:

```
Test                      Baseline     Candidate       Delta         %   Base CV   Cand CV        Result
--------------------  ------------  ------------  ----------  --------  --------  --------  ------------
GperfProfiler.JoinV0     992.93300     994.44700    +1.51400     +0.2%      0.1%      0.2%  neutral
GperfProfiler.JoinV1      19.61670      20.64230    +1.02560     +5.2%      1.4%      2.3%  REGRESSION

  1 regression(s)  1 neutral

  Labels compare the median change against the 5.0% threshold.
  They describe the difference between two runs, not a significance test;
  the CV of each run is its own spread, not the spread between the runs.
```

The reference is a run of step 1's command by the same binary on this rig,
and nothing changed between the two runs, yet V1's row is labelled
`REGRESSION`: its median came out 5.2% above the reference's, past the 5%
threshold the labels are drawn at, while V0's moved 0.2% and is `neutral`.
`Base CV` and `Cand CV` are each run's spread across its own repeats. Over the
twelve runs of step 1's command, V0's median ranged from 959.8 to 1000.1
us/call, 4.2%, and V1's from 19.5 to 21.0 us/call, 7.5%, with nothing changed,
which is more than either run's CV says. The CSVs' `hostname` column records
the host name the writing process saw: the board's, `raspberrypi`, in the
reference and in step 1's `run1.csv` alike. What should hold is the ratio
between the two rows, and the profile of each version.

## What Keeps This Page True

Two things run against this example, and both fail loudly:

- `GperfProfiler.ProfileAttribution` profiles each version for two seconds of
  CPU time through the same backend as `--profile gperf`, and reads the
  profiles with `google-pprof --text --stacks`, counting a sample as a
  function's own when its stack's innermost frame is that function, as step 4
  does. It fails if either function is on the stack of fewer than 80% of its
  version's samples (the profile no longer names it, which is what happens to
  a function the optimizer copies into its caller), if `joinV0`'s own code
  holds more than a quarter of V0's samples, or if `joinV1`'s own code holds
  less than a quarter of V1's. It is a performance test beside the join
  example,
  [`JoinProfileAttribution_pTest.cpp`](../examples/join/ptst/JoinProfileAttribution_pTest.cpp),
  built as `JoinProfileAttribution`; a profile's shares are samples, so it is
  not registered with `ctest`; run it on the rig:

  ```bash
  taskset -c 3 ./build/bin/ptests/JoinProfileAttribution
  ```

  Captured on this rig:

  ```
  [==========] Running 1 test from 1 test suite.
  [----------] Global test environment set-up.
  [----------] 1 test from GperfProfiler
  [ RUN      ] GperfProfiler.ProfileAttribution
  PROFILE: interrupts/evictions/bytes = 200/72/18120
  PROFILE: interrupts/evictions/bytes = 200/102/14608
  [GperfProfiler.ProfileAttribution]  V0: 200 samples, joinV0 5.5% self, 99.0% total
  [GperfProfiler.ProfileAttribution]  V1: 200 samples, joinV1 57.0% self, 97.0% total
  [       OK ] GperfProfiler.ProfileAttribution (5798 ms)
  [----------] 1 test from GperfProfiler (5798 ms total)

  [----------] Global test environment tear-down
  [==========] 1 test from 1 test suite ran. (5798 ms total)
  [  PASSED  ] 1 test.
  ```

  In ten runs on this rig it passed every time, with the shares in the
  table above. Its quarter sits far from both versions' own shares, so a
  `joinV0` that reserved like `joinV1`, or a `joinV1` that copied like `joinV0`,
  would cross it, and a version forced inline drops its name from the stacks.
  It reads the stacks because the flat column moves with the line tables: in
  step 4's report `joinV1`'s own row holds 5.8% of V1's samples, the rest of
  its code sitting in the `(inline)` rows.

- The example's unit tests hold both versions to the same answers and are
  registered with `ctest` under the `demo` label, beside the other shared
  examples' tests, so an ordinary test run includes them:

  ```bash
  ctest --test-dir build -L demo
  ```

  On this rig the label selects 161 tests: 157 pass and four skip, each saying
  why: the two jemalloc checks, because the jemalloc loaded is built without
  profiling; the RAPL check, which needs an Intel CPU; and the Compute
  Sanitizer helper's run under the tool, which is not on `PATH`. The ones that
  hold `joinV0` and `joinV1` to the same string are `JoinTest.KnownAnswer` and
  `*/JoinSizesTest.VersionsAgree/*`, one CTest entry that runs the comparison at
  every input size the example's tests use; both pass.

Nothing runs the demo or its check automatically: run them on the rig with the
commands above.

## See Also

- [Walkthrough 01: basic workflow](01_BASIC_WORKFLOW.md) -- the `join` example,
  measured and compared
- [Walkthrough 07: Callgrind](07_CALLGRIND_PROFILER.md) -- exact instruction
  counts instead of samples
- [Walkthrough 21: heaptrack](21_HEAPTRACK_PROFILER.md) -- counting the
  allocations this profile found
- [API reference: ProfilerGperf](../../docs/API_REFERENCE.md#profilergperf) --
  the backend's CPU and heap modes
- [Reference rigs](../../docs/rigs/README.md) -- what a rig is, and what
  reproduces on one
