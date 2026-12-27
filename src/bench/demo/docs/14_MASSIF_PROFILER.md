# Demo 14: Valgrind Massif Heap Profiler

**Reference rig:** [Raspberry Pi 4](../../docs/rigs/RIG_PI4.md)
**Build:** Release
**Example:** [`join`](../examples/join/inc/Join.hpp) at 20,000 words (see [Shared Workloads](../README.md#5-shared-workloads))
**Tools:** valgrind 3.24.0

## Overview

Code that builds a large result a piece at a time, a report, a CSV file, a
message assembled in a loop, can hold several times that result while it
works, and the most it holds at once decides whether it fits in memory.
Massif answers two questions about a program's heap: how much it held at its
worst moment, and which code was holding it. The example is the `join` from
[walkthrough 01](01_BASIC_WORKFLOW.md), at 20,000 words. Both versions return
the same 149,812-byte string. At its peak, V1's call holds that string and
nothing more; V0's holds five times as much, and massif's report names the
source line that holds it: the one line of `joinV0` that builds the string,
once for each of the two allocations it makes.

## What Is Massif?

Massif is one of Valgrind's tools. Valgrind runs the program on a synthetic CPU
and puts its own `malloc`, `operator new` and their relatives in place of the
program's, so massif sees every heap allocation and every free, with the call
stack that made it. It takes snapshots of the heap's size as those events
happen, keeps up to 100 of them, and records the largest: the peak. For the
peak, and for one snapshot in ten, it also keeps a tree of the call stacks
that hold the bytes. `ms_print` renders the file massif writes as a text graph
followed by those trees.

- **Best for:** the heap's high-water mark, what it is made of, and which
  allocation sites own it.
- **Overhead:** it depends on what the code does. On this rig the one measured
  call of V0 in step 2 took 0.87 s under massif, against 0.41 s for the same
  command run without valgrind, 2.1 times as long; step 4's call of V1 took
  3.0 ms against 0.48 ms, 6.2 times. Try one profiled call before sizing a run.
- **Not for:** time (perf, gperftools and callgrind, walkthroughs
  [02](02_PERF_PROFILER.md), [03](03_GPERF_PROFILER.md) and
  [07](07_CALLGRIND_PROFILER.md)), leaks and invalid accesses (memcheck,
  [walkthrough 15](15_MEMCHECK_PROFILER.md)), or memory the program maps itself
  with `mmap`, which massif leaves out unless you add `--pages-as-heap=yes`.

**In Vernier:** `--profile massif` selects the massif backend, which does not
start valgrind itself. Run the binary under `valgrind --tool=massif`, as the
steps below do, or let `bench run --profile massif` build that command
([below](#letting-bench-run-do-the-wrap)). Either way massif writes one file
for the whole process, where `--massif-out-file` says. Run by hand under
valgrind with `--profile massif`, the binary also creates a folder for each
test it runs in the working directory, `Massif.JoinV0.massif/` in step 2, which
massif writes into only if `--massif-out-file` points there; with the commands
on this page the folder stays empty. Run without valgrind, the binary measures
as usual but creates no folder, prints the command that runs it under massif
(`valgrind --tool=massif --fair-sched=try --massif-out-file=./massif.out <this-binary> --profile massif [...]`)
and exits with status 4 ([If It Does Not Match](#if-it-does-not-match) shows
such a run). `bench run` creates no per-test folder.

**Needs:** valgrind, from the rig document's
[package list](../../docs/rigs/RIG_PI4.md#2-one-time-setup);
[`bench doctor`](../../docs/rigs/RIG_PI4.md#6-verify-your-rig) checks for it.

## The Example

The two versions of `join`:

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

Both return the same string, and the example's unit tests
([`Join_uTest.cpp`](../examples/join/utst/Join_uTest.cpp)) hold them to that.
Walkthrough 01 measures what V0's copying costs in time; this page measures
what it costs in memory. V1 allocates once, the size of the result. V0, at the
last word, holds three buffers at once: the string built so far, which `out`
still holds; the temporary `out + part`, built at its exact size; and that
temporary moved into a buffer twice its size when `+ sep` appends the
separator, which is the buffer `out` takes next. The first and the last are
each about twice the joined string and the middle one about once, so V0's call
holds about five times what V1's does. That count is libstdc++'s, the GNU
standard library this rig builds with: it follows from how libstdc++ grows a
string, and a standard library that grows strings another way gives another
count.

The demo, [`cpu/11_MassifProfiler_Demo.cpp`](../cpu/11_MassifProfiler_Demo.cpp),
measures each version in a test of its own at 20,000 words, `Massif.JoinV0`
and `Massif.JoinV1`, one CSV row each, as walkthrough 01 does. V0's test:

```cpp
PERF_THROUGHPUT(Massif, JoinV0) {
  PERF_GUARD(perf);

  const auto PARTS = demo::makeParts(PART_COUNT, PART_SEED);
  ASSERT_EQ(demo::joinV0(PARTS, SEPARATOR).size(), demo::joinedSize(PARTS));

  volatile std::size_t sink = 0;
  perf.warmup([&] { sink = demo::joinV0(PARTS, SEPARATOR).size(); });
  perf.throughputLoop([&] { sink = demo::joinV0(PARTS, SEPARATOR).size(); }, "join_v0");
}
```

It builds the words, checks the answer's size against `joinedSize()`, which
computes it without allocating, and measures. That is the whole demo: it
measures, and massif reads its heap. The check that V0 holds more than three
times V1's heap is a test program of its own beside the join example, because
it counts through a replaced `operator new`, and the program massif profiles
should be the one you would write
([What Keeps This Page True](#what-keeps-this-page-true)).

## Step 1: Measure

```bash
source build/.env     # puts the bench CLI on PATH
taskset -c 3 ./build/bin/ptests/BenchDemo_11_MassifProfiler \
  --target-time 50ms --repeats 10 --csv run.csv
```

Captured output:

```
[==========] Running 2 tests from 1 test suite.
[----------] Global test environment set-up.
[----------] 2 tests from Massif
[ RUN      ] Massif.JoinV0
[target-time] 50.000 ms -> cycles=1 (calibrated 385465.7570 us/call, batch of 1)
[Massif.JoinV0]  385609.014 us/call  CV=0.7%  ~3 calls/s  (p10=382760.056 p90=389637.198 sd=2588.665)
[       OK ] Massif.JoinV0 (5289 ms)
[ RUN      ] Massif.JoinV1
[target-time] 50.000 ms -> cycles=110 (calibrated 450.4722 us/call, batch of 4)
[Massif.JoinV1]  460.971 us/call  CV=2.3%  ~2.2K calls/s  (p10=448.514 p90=473.244 sd=10.395)
[       OK ] Massif.JoinV1 (514 ms)
[----------] 2 tests from Massif (5804 ms total)

[----------] Global test environment tear-down
[==========] 2 tests from 1 test suite ran. (5805 ms total)
[  PASSED  ] 2 tests.

===============================================================
Test            Median (us)     CV%     Calls/s  Status
---------------------------------------------------------------
Massif.JoinV0    385609.014    0.7%           3  OK
Massif.JoinV1       460.971    2.3%        2.2K  OK
---------------------------------------------------------------
2 tests | 2 stable | 0 unstable
```

In this run, at 20,000 words, V0 took 385.6 ms per call and V1 0.46 ms, 837
times less, with CVs of 0.7% and 2.3%: walkthrough 01's copying, at twenty
times the words. `--target-time 50ms` ran V0 once per repeat, since one call
outlasts the target, and V1 110 times.

## Step 2: Profile V0

```bash
valgrind --tool=massif --fair-sched=try --time-unit=B --massif-out-file=massif.v0.out \
  ./build/bin/ptests/BenchDemo_11_MassifProfiler --profile massif \
  --cycles 1 --repeats 1 --gtest_filter=Massif.JoinV0
ms_print massif.v0.out
```

`--cycles 1 --repeats 1` keeps the run to three calls of `joinV0`: the test's
check of the result's size, the warmup call and the one measured call. The
first command printed:

```
==174893== Massif, a heap profiler
==174893== Copyright (C) 2003-2024, and GNU GPL'd, by Nicholas Nethercote et al.
==174893== Using Valgrind-3.24.0 and LibVEX; rerun with -h for copyright info
==174893== Command: ./build/bin/ptests/BenchDemo_11_MassifProfiler --profile massif --cycles 1 --repeats 1 --gtest_filter=Massif.JoinV0
==174893==
Note: Google Test filter = Massif.JoinV0
[==========] Running 1 test from 1 test suite.
[----------] Global test environment set-up.
[----------] 1 test from Massif
[ RUN      ] Massif.JoinV0
[Massif.JoinV0]  872818.768 us/call  CV=0.0%  ~1 calls/s  (p10=872818.768 p90=872818.768 sd=0.000)
[       OK ] Massif.JoinV0 (2928 ms)
[----------] 1 test from Massif (2943 ms total)

[----------] Global test environment tear-down
[==========] 1 test from 1 test suite ran. (2981 ms total)
[  PASSED  ] 1 test.
==174893==
```

Under massif the test took 2.9 s, and its one measured call 0.87 s.
`--time-unit=B` is explained [below](#why---time-unitb).

The profile is `massif.v0.out` in the working directory, the file
`--massif-out-file` names. The run also leaves the empty folder
`Massif.JoinV0.massif/` beside it (see **In Vernier** above). `ms_print`
printed the graph, a table of snapshots, and a tree for each detailed
snapshot. Captured output, cut to the graph and the peak. In the peak's tree,
the input's entry is cut between its first frame and the join example's, each
entry from the join example is cut below the test's own frame (GoogleTest's
frames and `main`), libstdc++'s entry is cut below its first caller, and the
checkout's absolute path is written `...`:

```
--------------------------------------------------------------------------------
Command:            ./build/bin/ptests/BenchDemo_11_MassifProfiler --profile massif --cycles 1 --repeats 1 --gtest_filter=Massif.JoinV0
Massif arguments:   --time-unit=B --massif-out-file=massif.v0.out
ms_print arguments: massif.v0.out
--------------------------------------------------------------------------------


    MB
1.406^                       #
     |                    :@@#                                             :
     |                    :@ #                :::                        : :
     |              @    ::@ #           :@@  ::    @             :@     : : :
     |         @    @    ::@ #          ::@   ::    @           :::@     : : :
     |      @  @    @    ::@ #          ::@   ::    @        @  :::@  :  : : :
     |   :  @  @    @:   ::@ #     :    ::@  :::    @        @  :::@ ::  : : :
     |   :  @  @    @::::::@ #     :    ::@ :::: :::@:   ::  @:::::@::::::@:::
     |  ::::@::@::::@:: :::@ #    @: :@:::@ :::: :::@: :@:  :@:::::@::::::@:::
     |  ::: @: @: : @:: :::@ #   :@:::@:::@ :::: :::@: :@: ::@:::::@::::::@:::
     | :::: @: @: : @:: :::@ #::::@:::@:::@ :::: :::@:::@: ::@:::::@::::::@:::
     | :::: @: @: : @:: :::@ #:: :@:::@:::@ :::: :::@:::@: ::@:::::@::::::@:::
     | :::: @: @: : @:: :::@ #:: :@:::@:::@ :::: :::@:::@: ::@:::::@::::::@:::
     | :::: @: @: : @:: :::@ #:: :@:::@:::@ :::: :::@:::@: ::@:::::@::::::@:::
     | :::: @: @: : @:: :::@ #:: :@:::@:::@ :::: :::@:::@: ::@:::::@::::::@:::
     | :::: @: @: : @:: :::@ #:: :@:::@:::@ :::: :::@:::@: ::@:::::@::::::@:::
     | :::: @: @: : @:: :::@ #:: :@:::@:::@ :::: :::@:::@: ::@:::::@::::::@:::
     | :::: @: @: : @:: :::@ #:: :@:::@:::@ :::: :::@:::@: ::@:::::@::::::@:::
     | :::: @: @: : @:: :::@ #:: :@:::@:::@ :::: :::@:::@: ::@:::::@::::::@:::
     | :::: @: @: : @:: :::@ #:: :@:::@:::@ :::: :::@:::@: ::@:::::@::::::@:::
   0 +----------------------------------------------------------------------->GB
     0                                                                   25.06

Number of snapshots: 71
 Detailed snapshots: [5, 7, 10, 16, 17 (peak), 21, 25, 29, 38, 43, 47, 55, 65]
...
--------------------------------------------------------------------------------
  n        time(B)         total(B)   useful-heap(B) extra-heap(B)    stacks(B)
--------------------------------------------------------------------------------
 17  8,793,317,464        1,474,792        1,472,771         2,021            0
99.86% (1,472,771B) (heap allocation functions) malloc/new/new[], --alloc-fns, etc.
->43.40% (640,000B) 0x1227F3: allocate (new_allocator.h:151)
  ...
|             ->43.40% (640,000B) 0x1227F3: vernier::bench::demo::makeParts[abi:cxx11](unsigned long, unsigned int) (Join.cpp:58)
|               ->43.40% (640,000B) 0x10FB7B: Massif_JoinV0_Test::TestBody() (in .../build/bin/ptests/BenchDemo_11_MassifProfiler)
                  ...
|
->40.19% (592,714B) 0x122257: allocate (new_allocator.h:151)
| ->40.19% (592,714B) 0x122257: allocate (allocator.h:196)
|   ->40.19% (592,714B) 0x122257: allocate (alloc_traits.h:515)
|     ->40.19% (592,714B) 0x122257: _S_allocate (basic_string.h:131)
|       ->40.19% (592,714B) 0x122257: _M_create (basic_string.tcc:159)
|         ->40.19% (592,714B) 0x122257: _M_mutate (basic_string.tcc:332)
|           ->40.19% (592,714B) 0x122257: _M_replace_aux (basic_string.tcc:468)
|             ->40.19% (592,714B) 0x122257: append (basic_string.h:1499)
|               ->40.19% (592,714B) 0x122257: operator+<char, std::char_traits<char>, std::allocator<char> > (basic_string.h:3742)
|                 ->40.19% (592,714B) 0x122257: vernier::bench::demo::joinV0(std::vector<std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> >, std::allocator<std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> > > > const&, char) (Join.cpp:25)
|                   ->40.19% (592,714B) 0x10FB8B: Massif_JoinV0_Test::TestBody() (in .../build/bin/ptests/BenchDemo_11_MassifProfiler)
                      ...
|
->10.05% (148,183B) 0x121EFB: allocate (new_allocator.h:151)
| ->10.05% (148,183B) 0x121EFB: allocate (allocator.h:196)
|   ->10.05% (148,183B) 0x121EFB: allocate (alloc_traits.h:515)
|     ->10.05% (148,183B) 0x121EFB: _S_allocate (basic_string.h:131)
|       ->10.05% (148,183B) 0x121EFB: _M_create (basic_string.tcc:159)
|         ->10.05% (148,183B) 0x121EFB: reserve (basic_string.tcc:315)
|           ->10.05% (148,183B) 0x121EFB: __str_concat<std::__cxx11::basic_string<char> > (basic_string.h:3582)
|             ->10.05% (148,183B) 0x121EFB: operator+<char, std::char_traits<char>, std::allocator<char> > (basic_string.h:3604)
|               ->10.05% (148,183B) 0x121EFB: vernier::bench::demo::joinV0(std::vector<std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> >, std::allocator<std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> > > > const&, char) (Join.cpp:25)
|                 ->10.05% (148,183B) 0x10FB8B: Massif_JoinV0_Test::TestBody() (in .../build/bin/ptests/BenchDemo_11_MassifProfiler)
                    ...
|
->05.00% (73,728B) 0x4B04F2B: ??? (in /usr/lib/aarch64-linux-gnu/libstdc++.so.6.0.33)
| ->05.00% (73,728B) 0x4004A6B: call_init (dl-init.c:74)
    ...
|
->01.23% (18,146B) in 132 places, all below massif's threshold (1.00%)
```

## Step 3: Read the Report

**The graph.** Up the side, the heap in MB; along the bottom, because of
`--time-unit=B`, the bytes allocated and freed so far. Each column is a
snapshot: `:` a normal one, `@` a detailed one, `#` the peak. The three teeth
are the three calls: each climbs as V0's string grows and drops back when the
call's result is destroyed. The `#` tops the first tooth, the test's check of
the result's size: no snapshot of the second and third calls rose above it, so
the peak also sets the top of `ms_print`'s scale.

**The peak.** Snapshot 17 held 1,474,792 bytes: 1,472,771 that the program
asked for (`useful-heap`) and 2,021 more that the allocator spent on its own
headers and rounding (`extra-heap`). The tree divides the useful heap by the
call stack that allocated it, largest first. Each entry is one stack, read
down from the allocation to its callers. The lines that share one address are
one call site: the compiler inlined the standard library's functions into the
function that calls them, and massif prints each inlined function as a frame
of its own, with the file and line the debug information gives it. The join
example is compiled with `-g` in every build type, so the frames in its code
carry a line of `Join.cpp`:

| Bytes   | Allocated at                                                  | What it is                                                                                           |
| ------- | ------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| 640,000 | `makeParts`, `Join.cpp:58`                                    | the input: 20,000 strings of 32 bytes each, every word short enough to live inside its string object |
| 592,714 | `joinV0`, `Join.cpp:25`, through `append`                     | the buffers `+ sep` moves the temporary into: two are live, the one `out` holds and the new one      |
| 148,183 | `joinV0`, `Join.cpp:25`, through `__str_concat` and `reserve` | the temporary `out + part`, at its exact size                                                        |
| 73,728  | libstdc++ (`???`), from `call_init`                           | allocated by the standard library while the program loads, before `main`                             |
| 18,146  | below 1%                                                      | everything else                                                                                      |

Both of `joinV0`'s entries name line 25, `out = out + part + sep;`: one line,
two allocations, told apart by the frames above it. The smaller comes from the
`operator+` that joins two strings: `out + part` reserves the exact size of the
two (`__str_concat`, `reserve`). The larger comes from the `operator+` that
adds a character: `+ sep` appends the separator to that temporary (`append`),
which is already full, so the string moves into a buffer twice its size. So at
its peak V0's own buffers are 740,897 bytes, 4.9 times the 149,813 bytes V1
allocates for the same result (the 149,812 characters and a terminating
null).

What not to conclude:

- **That the addresses or the header lines mean anything elsewhere.**
  `0x122257` and the rest belong to this build, and `basic_string.h:3742` to
  this rig's standard library headers. The names travel: `joinV0`, `append`,
  `__str_concat`, `Join.cpp:25`.
- **That massif's peak is exact.** It records a peak only when the heap passes
  the last recorded one by 1% (`--peak-inaccuracy`), so its peak snapshot can
  fall a little before the true one: here the temporary is 148,183 bytes,
  1,629 short of its size at the last word. `Massif.JoinPeakHeap`, the page's
  check, counts what `operator new` hands out in the sizes the allocator gives
  back, and read 749,048 bytes for one call of V0 on the same input.
- **That the total is the comparison.** V0's 1,474,792 bytes against V1's
  883,688 in step 4 is 1.67 times, because the 640,000-byte input and
  libstdc++'s 73,728 bytes are in both. The code's difference is in the join's
  own entries: 740,897 bytes against 149,813.

## Step 4: Confirm the Fix

```bash
valgrind --tool=massif --fair-sched=try --time-unit=B --massif-out-file=massif.v1.out \
  ./build/bin/ptests/BenchDemo_11_MassifProfiler --profile massif \
  --cycles 1 --repeats 1 --gtest_filter=Massif.JoinV1
ms_print massif.v1.out
```

Captured output, cut as in step 2, and the snapshot table's rows above the
peak's cut too:

```
--------------------------------------------------------------------------------
Command:            ./build/bin/ptests/BenchDemo_11_MassifProfiler --profile massif --cycles 1 --repeats 1 --gtest_filter=Massif.JoinV1
Massif arguments:   --time-unit=B --massif-out-file=massif.v1.out
ms_print arguments: massif.v1.out
--------------------------------------------------------------------------------


    KB
863.0^                                               ::::
     |                               ####    ::::    :
     |                               #       :       :
     |                               #       :       :
     |                           ::::#   :::::   :::::   ::::::::::::::::::
     |                           :   #   :   :   :   :   :
     |                           :   #   :   :   :   :   :
     |                           :   #   :   :   :   :   :
     |                           :   #   :   :   :   :   :
     |                           :   #   :   :   :   :   :
     |                           :   #   :   :   :   :   :
     |                           :   #   :   :   :   :   :
     |                           :   #   :   :   :   :   :
     |                           :   #   :   :   :   :   :
     |                           :   #   :   :   :   :   :
     |                           :   #   :   :   :   :   :
     |                           :   #   :   :   :   :   :
     |                           :   #   :   :   :   :   :
     |    @@:@::::::::::::::::::::   #   :   :   :   :   :                 :
     | :::@@:@:::                :   #   :   :   :   :   :                 @:
   0 +----------------------------------------------------------------------->MB
     0                                                                   2.553

Number of snapshots: 82
 Detailed snapshots: [15, 17, 23, 38 (peak), 57, 67, 77]
...
--------------------------------------------------------------------------------
  n        time(B)         total(B)   useful-heap(B) extra-heap(B)    stacks(B)
--------------------------------------------------------------------------------
...
 38      1,169,176          883,688          881,687         2,001            0
99.77% (881,687B) (heap allocation functions) malloc/new/new[], --alloc-fns, etc.
->72.42% (640,000B) 0x1227F3: allocate (new_allocator.h:151)
  ...
|             ->72.42% (640,000B) 0x1227F3: vernier::bench::demo::makeParts[abi:cxx11](unsigned long, unsigned int) (Join.cpp:58)
|               ->72.42% (640,000B) 0x1106B7: Massif_JoinV1_Test::TestBody() (in .../build/bin/ptests/BenchDemo_11_MassifProfiler)
                  ...
|
->16.95% (149,813B) 0x121B4B: allocate (new_allocator.h:151)
| ->16.95% (149,813B) 0x121B4B: allocate (allocator.h:196)
|   ->16.95% (149,813B) 0x121B4B: allocate (alloc_traits.h:515)
|     ->16.95% (149,813B) 0x121B4B: _S_allocate (basic_string.h:131)
|       ->16.95% (149,813B) 0x121B4B: _M_create (basic_string.tcc:159)
|         ->16.95% (149,813B) 0x121B4B: reserve (basic_string.tcc:315)
|           ->16.95% (149,813B) 0x121B4B: vernier::bench::demo::joinV1(std::vector<std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> >, std::allocator<std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> > > > const&, char) (Join.cpp:37)
|             ->16.95% (149,813B) 0x1106C7: Massif_JoinV1_Test::TestBody() (in .../build/bin/ptests/BenchDemo_11_MassifProfiler)
                ...
|
->08.34% (73,728B) 0x4B04F2B: ??? (in /usr/lib/aarch64-linux-gnu/libstdc++.so.6.0.33)
| ->08.34% (73,728B) 0x4004A6B: call_init (dl-init.c:74)
    ...
|
->02.05% (18,146B) in 132 places, all below massif's threshold (1.00%)
```

Along the bottom, the harness's own allocations before the test builds its
input rise and fall by about 50 KB. The first step up is the input; the three
teeth on top of it are the three calls, one buffer each. The `#` sits a row
below the tallest columns: those are the third call's, 883,712 bytes against
the recorded peak's 883,688, a rise too small for massif to record as a new
peak (it needs 1%) but enough to set the top of `ms_print`'s scale. At the
peak, `joinV1` holds 149,813 bytes from one call site, the `reserve` on line
37 that sizes the result before anything is appended, and the input is the
largest owner of the heap, 72% of it. The heap V1's call owns is a fifth of
V0's.

## Profiling Your Own Code

The same steps work on any function you can call from a test:

1. Give the code a test of its own, shaped like the demo's: build the input
   once, check the answer, then `PERF_GUARD`, `perf.warmup` and
   `perf.throughputLoop` around the call. One version per test lets
   `--gtest_filter` select one at a time.
2. Run that test under massif for one measured call, and print the file:

   ```bash
   valgrind --tool=massif --fair-sched=try --time-unit=B --massif-out-file=massif.out \
     ./build/bin/ptests/<YourBenchmark> --profile massif \
     --cycles 1 --repeats 1 --gtest_filter=<Suite.Case>
   ms_print massif.out
   ```

3. Find the peak in the `Detailed snapshots` line and read its tree: the
   largest entries first, each down to the first frame in your own code.
   Massif names that frame's file and line only where the code carries debug
   information. The join example is compiled with `-g` for that reason, in
   every build type; for its code `-g` changes no generated instruction
   ([walkthrough 07](07_CALLGRIND_PROFILER.md#what-is-callgrind) compared the
   object files). A Release build of your own target can do the same with
   `target_compile_options(<target> PRIVATE -g)`.
4. Change the code, profile again, and compare the entries your code owns,
   not the total: the input and the libraries' allocations are in both runs.

## Why --time-unit=B

Massif snapshots the heap when the program allocates or frees, and `ms_print`
places each snapshot at its time. By default that time is instructions
executed. Step 4 without `--time-unit=B`:

```bash
valgrind --tool=massif --fair-sched=try --massif-out-file=massif.v1.default.out \
  ./build/bin/ptests/BenchDemo_11_MassifProfiler --profile massif \
  --cycles 1 --repeats 1 --gtest_filter=Massif.JoinV1
ms_print massif.v1.default.out
```

Captured output, cut to the graph:

```
--------------------------------------------------------------------------------
Command:            ./build/bin/ptests/BenchDemo_11_MassifProfiler --profile massif --cycles 1 --repeats 1 --gtest_filter=Massif.JoinV1
Massif arguments:   --massif-out-file=massif.v1.default.out
ms_print arguments: massif.v1.default.out
--------------------------------------------------------------------------------


    KB
863.0^                                                                 :::::
     |                                                    ::::::#::::: :
     |                                                    :     #:     :
     |                                                    :     #:     :
     |                 ::::::::::::::::::::::::::::::::::::     #:    ::    :
     |                 :                                  :     #:    ::    :
     |                 :                                  :     #:    ::    :
     |                 :                                  :     #:    ::    :
     |                 :                                  :     #:    ::    :
     |                 :                                  :     #:    ::    :
     |                 :                                  :     #:    ::    :
     |                 :                                  :     #:    ::    :
     |                 :                                  :     #:    ::    :
     |                 :                                  :     #:    ::    :
     |                 :                                  :     #:    ::    :
     |                 :                                  :     #:    ::    :
     |                 :                                  :     #:    ::    :
     |                 :                                  :     #:    ::    :
     |             :@:@@                                  :     #:    ::    :@
     |           ::@@ @@                                  :     #:    ::    :@
   0 +----------------------------------------------------------------------->Mi
     0                                                                   14.36

Number of snapshots: 81
 Detailed snapshots: [17, 21, 26, 34, 37, 41, 56, 60 (peak), 70, 80]
```

Building the 20,000 words is the long flat stretch: the vector of words is
allocated first, and every word fits inside its string object, so the heap
stays level while they are made. V1's three calls come after it, at the right,
and they do not read as three. Massif keeps at most 100 snapshots and thins
them out as the run goes on: none of those it kept fell between the first two
calls, so those two draw as one block, and the third draws on its own after a
gap one column wide, a row higher because it reached 24 bytes more. On the
byte axis the clock moves only when memory is allocated or freed, and every
call allocates and frees the same 149,813 bytes, so each call and each gap
between calls get about the same width and the calls come out as three teeth.
V0's graph shows its three calls either way, because they are most of what the
program does, in bytes and in instructions alike.

## Letting bench run Do the Wrap

```bash
bench run ./build/bin/ptests/BenchDemo_11_MassifProfiler --profile massif \
  --cycles 1 --repeats 1 -- --gtest_filter=Massif.JoinV0
ms_print bench-out/BenchDemo_11_MassifProfiler.massif/massif.out
```

Captured output of the first command:

```
Running: valgrind --tool=massif --fair-sched=try --massif-out-file=bench-out/BenchDemo_11_MassifProfiler.massif/massif.out ./build/bin/ptests/BenchDemo_11_MassifProfiler --cycles 1 --repeats 1 --profile massif --gtest_filter=Massif.JoinV0
==174946== Massif, a heap profiler
==174946== Copyright (C) 2003-2024, and GNU GPL'd, by Nicholas Nethercote et al.
==174946== Using Valgrind-3.24.0 and LibVEX; rerun with -h for copyright info
==174946== Command: ./build/bin/ptests/BenchDemo_11_MassifProfiler --cycles 1 --repeats 1 --profile massif --gtest_filter=Massif.JoinV0
==174946==
Note: Google Test filter = Massif.JoinV0
[==========] Running 1 test from 1 test suite.
[----------] Global test environment set-up.
[----------] 1 test from Massif
[ RUN      ] Massif.JoinV0
[Massif.JoinV0]  1025403.096 us/call  CV=0.0%  ~1 calls/s  (p10=1025403.096 p90=1025403.096 sd=0.000)
[       OK ] Massif.JoinV0 (3384 ms)
[----------] 1 test from Massif (3400 ms total)

[----------] Global test environment tear-down
[==========] 1 test from 1 test suite ran. (3440 ms total)
[  PASSED  ] 1 test.
==174946==
[bench] massif wrote bench-out/BenchDemo_11_MassifProfiler.massif/massif.out (74971 bytes)
```

`bench run` builds the same wrap and prints it on its first line, without
`--time-unit=B`, which it has no option to pass: its graph's axis is
instructions. Its last line comes after valgrind exited: `bench run` checks
that the profile was written and names its size, and fails the run when it is
missing or empty. The peak's owners and lines are step 2's, with the same
640,000 bytes for the input and 73,728 for libstdc++; the total is 1,528 bytes
more, and the join's two entries 886 and 220 bytes more: this run took its peak
snapshot a little further into the call.
The profile goes to `bench-out/BenchDemo_11_MassifProfiler.massif/massif.out`,
one file for the binary, not one per test, and no per-test folder is created
([Troubleshooting](../../docs/TROUBLESHOOTING.md#profile-artifacts-land-in-cwd-move-immediately)
has the rule for every wrapped tool). A second `bench run` of the same binary
writes the same file, and says first that it removed the one the run before it
left: run V1 after V0 and only V1's profile is left. A different
`--profile-output-dir` gives a run a file of its own.

## What Should Reproduce

| Reading                                        | On this rig                                                                                                                                                | Elsewhere                                                                                             |
| ---------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| heap V0's call holds at its peak, against V1's | 5.0x (`Massif.JoinPeakHeap`); 740,897 against 149,813 bytes in massif's trees                                                                              | should match with libstdc++; another standard library can give another ratio                          |
| who holds V0's peak                            | the input 640,000 bytes; `joinV0` 592,714 through `append` and 148,183 through `reserve`; libstdc++ 73,728                                                 | the same owners and the same line of `Join.cpp`; the bytes depend on the standard library             |
| total heap at the peak                         | 1,474,792 against 883,688 bytes, 1.67x                                                                                                                     | depends on the size of `std::string` (32 bytes here) and on what else the process holds               |
| byte counts from run to run                    | step 2's command twice: the same peak to the byte; `bench run`'s profile: the same owners and lines, the bytes within massif's 1% peak inaccuracy (step 3) | the same owners and lines; the bytes within the same inaccuracy                                       |
| V0 and V1 per call                             | 385.6 ms and 0.46 ms in step 1's run (837x); the spread is below                                                                                           | will differ: V0's time grows with the square of the word count, and memory bandwidth decides the rest |

The byte counts are the reading this page checks. The check counts exactly,
and its counts repeat: five runs of it on this rig printed the same
`Massif.JoinPeakHeap` line. Massif's peak is approximate (step 3). Step 2's
command, run twice, recorded the same peak to the byte. The profile
`bench run` wrote names the same owners and lines and the same 640,000 bytes
for the input, with a total 1,528 bytes higher. That describes those three
runs, not a bound: a run can take its peak snapshot at a slightly different
moment of the call, and its entries then differ within massif's 1%, about
14,700 of V0's 1,474,792 bytes, with the same owners and lines.

The times vary more. Over twelve runs of step 1's command on this rig, with the
governor pinned, V0's median ranged from 384.1 to 416.5 ms and V1's from 461.0
to 505.5 us, and V0 was 760 to 881 times slower than V1. V0's medians fell in
two bands: six runs read 384.1 to 389.1 ms and six 399.6 to 416.5 ms. V1's
median is the noisiest reading here: one of the twelve runs read 505.5 us, 3.3%
above the next highest, with a CV of 0.4%, steady within itself and apart from
the others. That range describes those twelve runs. It is not a bound a run has
to meet, and another run of the same command can land outside it. The times
give the context; the byte counts are the check.

## If It Does Not Match

- **`[FAIL] Profiler 'massif': missing:`, and the run exits with status 4.**
  The binary ran with `--profile massif` but not under valgrind: it measured
  as usual, said how to wrap it, created no folder, and failed the run once
  its test had passed. Step 2's command without its `valgrind` part printed:

  ```
  Note: Google Test filter = Massif.JoinV0
  [==========] Running 1 test from 1 test suite.
  [----------] Global test environment set-up.
  [----------] 1 test from Massif
  [ RUN      ] Massif.JoinV0

  [FAIL] Profiler 'massif': missing: massif collects only when valgrind's massif runs the process, and valgrind does not run this one
     Wrap it: valgrind --tool=massif --fair-sched=try --massif-out-file=./massif.out <this-binary> --profile massif [...]; or run it with bench run --profile massif, which wraps it.
     Nothing is collected for this request; the run will fail (exit status 4 if the tests pass).

  [Massif.JoinV0]  407763.020 us/call  CV=0.0%  ~2 calls/s  (p10=407763.020 p90=407763.020 sd=0.000)
  [       OK ] Massif.JoinV0 (1597 ms)
  [----------] 1 test from Massif (1597 ms total)

  [----------] Global test environment tear-down
  [==========] 1 test from 1 test suite ran. (1597 ms total)
  [  PASSED  ] 1 test.

  [profile] --profile massif failed; the run exits with status 4:
  [profile]   massif: missing: massif collects only when valgrind's massif runs the process, and valgrind does not run this one
  ```

  Run it under valgrind as step 2 does, or let `bench run` wrap it
  ([Letting bench run Do the Wrap](#letting-bench-run-do-the-wrap)).

- **`Massif.JoinV0.massif/` is empty.** It is meant to be: the profile is the
  file `--massif-out-file` names (see **In Vernier**).
- **V1's three calls do not read as three.** The run left out
  `--time-unit=B`, or came from `bench run`, which does not pass it
  ([Why --time-unit=B](#why---time-unitb)).
- **V0 holds less than five times V1's heap.** The build uses another
  standard library, one that grows strings another way than libstdc++
  ([The Example](#the-example)). The check's floor is three.
- **Massif's byte counts differ a little from this page's.** Its peak
  snapshot is recorded only when the heap passes the last one recorded by 1%
  (step 3), so two runs of the same binary can take it at slightly different
  moments of the same call, as step 2's run and `bench run`'s did
  ([Letting bench run Do the Wrap](#letting-bench-run-do-the-wrap)). Which
  snapshots a profile keeps can differ where its peak does not: step 2's
  command, run twice, kept 71 and 54 snapshots and recorded the same peak to
  the byte. Compare the owners, the lines and the ratio of the join's entries
  to V1's; `Massif.JoinPeakHeap` counts exactly, and its line should not
  change on this rig.
- **A CV well above a few percent in step 1.** Over twelve runs of step 1's
  command, with the governor pinned, V0's CV ranged from 0.6% to 2.5% and V1's
  from 0.4% to 4.2%; V0 runs once per repeat, so each of its repeats is one
  call. Well above that, something else was running on the board, or had just
  finished. The rig document's measurement section has the governor and
  `taskset` recipe; `vcgencmd get_throttled` should read `0x0` before and
  after.

## Check Against the Reference

A capture from this rig is committed with the demo:

```bash
bench compare src/bench/demo/reference/pi4/14_massif_profiler.csv run.csv
```

Captured output, for the `run.csv` step 1 wrote:

```
Test               Baseline     Candidate       Delta         %   Base CV   Cand CV        Result
-------------  ------------  ------------  ----------  --------  --------  --------  ------------
Massif.JoinV0  409945.00000  385609.00000  -24336.00000     -5.9%      0.9%      0.7%  IMPROVEMENT
Massif.JoinV1     466.25200     460.97100    -5.28100     -1.1%      2.1%      2.3%  neutral

  1 improvement(s)  1 neutral

  Labels compare the median change against the 5.0% threshold.
  They describe the difference between two runs, not a significance test;
  the CV of each run is its own spread, not the spread between the runs.
```

The reference is a run of step 1's command by the same build on this board.
V0's median is 5.9% below the reference's, past the 5% threshold the labels
are drawn at, so its row reads `IMPROVEMENT` with nothing changed between the
two runs; V1's moved 1.1%, and its row is `neutral`. The reference's V0
median, 409.9 ms, falls in the upper of the two bands step 1's twelve runs
read ([What Should Reproduce](#what-should-reproduce)), and this run's,
385.6 ms, in the lower. As the note under the table says, a label describes
the difference between these two runs; it is not a significance test, and
`Base CV` and `Cand CV` are each run's own spread. Both CSVs hold the board's
host name, `raspberrypi`, in their `hostname` column, and `unknown` in
`gitHash`, which the harness records when `git describe` finds no git
checkout in the folder the run starts in. The CSV carries times, not heap
sizes: the heap is what `Massif.JoinPeakHeap` checks.

## What Keeps This Page True

- `Massif.JoinPeakHeap` fails unless V0's call holds more than three times
  the heap V1's call holds at its peak, and unless `joinedSize()` holds none.
  It is a test program of its own beside the join example,
  [`JoinPeakHeap_uTest.cpp`](../examples/join/utst/JoinPeakHeap_uTest.cpp),
  built as `TestDemoJoinPeakHeap`. To count, it replaces the global
  `operator new` and `operator delete` with versions that add up the bytes
  handed out and not yet taken back, and it records the most held at once
  while one call runs. The demo, which massif profiles, replaces neither. Nor
  does a build with the thread sanitizer (`-DSANITIZER=tsan`): its runtime
  defines `operator new` itself, and clang's cannot link beside a
  replacement, so there the check counts nothing and skips, saying why. The
  check counts bytes, not time, so a busy machine does not change its answer,
  and it is registered with `ctest` under the `demo` and `massif` labels.
  Run on its own:

  ```bash
  ./build/bin/tests/TestDemoJoinPeakHeap
  ```

  Captured on this rig, with the checkout's absolute path written `...`:

  ```
  Running main() from .../build/_deps/googletest-src/googletest/src/gtest_main.cc
  [==========] Running 1 test from 1 test suite.
  [----------] Global test environment set-up.
  [----------] 1 test from Massif
  [ RUN      ] Massif.JoinPeakHeap
  [Massif.JoinPeakHeap]  joined 149812 bytes  V0 holds 749048  V1 holds 149816  5.0x
  [       OK ] Massif.JoinPeakHeap (1051 ms)
  [----------] 1 test from Massif (1051 ms total)

  [----------] Global test environment tear-down
  [==========] 1 test from 1 test suite ran. (1051 ms total)
  [  PASSED  ] 1 test.
  ```

  If `joinV0` did what `joinV1` does, it would hold what V1 holds, and the
  check would fail.

- The example's unit tests hold every version to the same answers, under the
  `demo` label. An ordinary test run includes them and the check, and every
  test either label selects should pass, or skip saying why it cannot run
  where it is:

  ```bash
  ctest --test-dir build -L massif     # the check, with Vernier's own massif tests
  ctest --test-dir build -L demo       # with the example's tests and the other demos' checks
  ```

  On this rig `-L massif` selects four tests, the check and Vernier's own
  three `MassifWrapRun` tests, and all pass. `-L demo` selects 168 tests:
  164 pass and four skip. The two jemalloc checks skip
  because the jemalloc preloaded here is built without profiling
  (`<jemalloc>: Invalid conf pair: prof:true`), `Rapl.EnergyPerCall` because
  RAPL cannot measure here (it reads Intel's energy registers, and
  `/proc/cpuinfo` names no CPU vendor on this board), and
  `SkipUnlessUnderComputeSanitizerTest.ToolRunRunsTheProbe` because
  `compute-sanitizer` is not on `PATH`.

The demo's two timing tests are not registered: what they measure belongs to
the machine they run on.

## See Also

- [Demo 01: basic workflow](01_BASIC_WORKFLOW.md) -- the same example, measured
  for time
- [Demo 21: heaptrack](21_HEAPTRACK_PROFILER.md) -- which call sites allocate,
  and how often
- [Demo 15: memcheck](15_MEMCHECK_PROFILER.md) -- leaks and invalid accesses
- [Reference rigs](../../docs/rigs/README.md) -- what a rig is, and what
  reproduces on one
