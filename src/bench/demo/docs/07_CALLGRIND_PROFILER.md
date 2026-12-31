# Demo 07: Callgrind Profiler

**Reference rig:** [Raspberry Pi 4](../../docs/rigs/RIG_PI4.md)
**Build:** Release
**Example:** [`join`](../examples/join/inc/Join.hpp) (see [Shared Workloads](../README.md#5-shared-workloads))
**Tools:** valgrind 3.24.0

## Overview

Walkthrough 01 timed the two versions of `join` and found one of them tens of
times slower. A timing says how long something took; it does not say what the
slower version spends the time on, and it moves a little from one run to the
next. Callgrind counts the instructions a program executes, function by
function and source line by source line, and counts the same work the same way
on every run. This walkthrough counts both versions of `join`, reads where the
slow version's instructions go, and counts again to see the numbers repeat. It
also shows what callgrind gets wrong on this board, and how to read around it.

## What is Callgrind?

Callgrind is one of Valgrind's tools. It runs the program on a simulated CPU,
counts every instruction it executes, and charges each one to the function and
the source line it came from. It also reconstructs which function called which,
to add up what a call costs including everything it calls. The counts do not
depend on how busy the machine is or which core the program runs on. The price
is speed: on this rig the profiled calls ran about 50 and 94 times slower than
natively (step 2). And an instruction count is not a time: it says nothing about
waiting for memory, which a timing includes.

**In Vernier:** `bench run <binary> --profile callgrind` runs the benchmark
under `valgrind --tool=callgrind` and writes one profile of the whole run to
`bench-out/<binary>.callgrind/callgrind.out` (`--profile-output-dir` replaces
`bench-out`). The CSV's `profileDir` column names that folder, and
`callgrind_annotate` reads the file. Running the binary with
`--profile callgrind` without `bench run` collects nothing and fails the run
(exit status 4); see [If It Does Not Match](#if-it-does-not-match).

**Needs:** valgrind, from the rig document's
[package list](../../docs/rigs/RIG_PI4.md#2-one-time-setup). Counts by source
line need line tables, which a Release build leaves out, so the join example is
compiled with `-g` in every build type. `-g` adds debug information and changes
no generated code: compiled by this rig's g++ 14 with the build's own command
and with its `-g` removed, the example's object file disassembles identically,
and only the first has debug sections.

## The Example

The code is walkthrough 01's `join`, whose [example section](01_BASIC_WORKFLOW.md#the-example)
shows both versions in full. In one line each: `joinV0` builds the result with
`out = out + part + sep;`, which copies everything joined so far once per part,
and `joinV1` reserves the final size once and appends in place.

The demo binary has two tests, `CallgrindProfiler.JoinV0` and
`CallgrindProfiler.JoinV1`. Each measures one version over 1,000 words, as
demo 01 does, and writes one CSV row. Step 2 profiles both.

The count per call in step 4 comes from a separate program,
[`JoinInstructionCounts`](../examples/join/utst/JoinInstructionCounts.cpp), one
of the join example's tests. It runs itself under callgrind to count each
version's instructions, and fails unless V0 executes more than five times V1's
and a second run counts the same.

## Step 1: Measure

```bash
source build/.env     # puts the bench CLI on PATH
taskset -c 3 ./build/bin/ptests/BenchDemo_07_CallgrindProfiler \
  --target-time 50ms --repeats 10 --csv run1.csv
```

Captured output:

```
[==========] Running 2 tests from 1 test suite.
[----------] Global test environment set-up.
[----------] 2 tests from CallgrindProfiler
[ RUN      ] CallgrindProfiler.JoinV0
[target-time] 50.000 ms -> cycles=48 (calibrated 1021.8530 us/call, batch of 4)
[CallgrindProfiler.JoinV0]  1014.482 us/call  CV=0.1%  ~986 calls/s  (p10=1013.086 p90=1015.174 sd=0.826)
[       OK ] CallgrindProfiler.JoinV0 (509 ms)
[ RUN      ] CallgrindProfiler.JoinV1
[target-time] 50.000 ms -> cycles=2501 (calibrated 19.9908 us/call, batch of 64)
[CallgrindProfiler.JoinV1]  19.929 us/call  CV=2.2%  ~50.2K calls/s  (p10=19.906 p90=20.915 sd=0.439)
[       OK ] CallgrindProfiler.JoinV1 (509 ms)
[----------] 2 tests from CallgrindProfiler (1018 ms total)

[----------] Global test environment tear-down
[==========] 2 tests from 1 test suite ran. (1018 ms total)
[  PASSED  ] 2 tests.

==========================================================================
Test                       Median (us)     CV%     Calls/s  Status
--------------------------------------------------------------------------
CallgrindProfiler.JoinV0      1014.482    0.1%         986  OK
CallgrindProfiler.JoinV1        19.929    2.2%       50.2K  OK
--------------------------------------------------------------------------
2 tests | 2 stable | 0 unstable
```

V0 takes 1,014.5 us per call and V1 19.9 us, 51 times less, against
repeat-to-repeat spreads (`CV`) of 0.1% and 2.2%. Across seven runs of this
command on this rig, V0's median ranged from 954.6 to 1,048.2 us and V1's from
18.8 to 20.4 us, and the ratio from 47.8x to 55.6x. That range describes those
runs; it is not a bound a run has to meet, and another run can land outside it.

## Step 2: Count the Instructions

```bash
bench run ./build/bin/ptests/BenchDemo_07_CallgrindProfiler --profile callgrind \
  --cycles 10 --repeats 1
```

Captured output, trimmed where marked:

```
Running: valgrind --tool=callgrind --fair-sched=try --callgrind-out-file=bench-out/BenchDemo_07_CallgrindProfiler.callgrind/callgrind.out ./build/bin/ptests/BenchDemo_07_CallgrindProfiler --cycles 10 --repeats 1 --profile callgrind
...
[ RUN      ] CallgrindProfiler.JoinV0
[CallgrindProfiler.JoinV0]  51114.622 us/call  CV=0.0%  ~20 calls/s  (p10=51114.622 p90=51114.622 sd=0.000)

=== Callgrind Profile ===
Output: bench-out/BenchDemo_07_CallgrindProfiler.callgrind
   bench run checks the profile after valgrind has written it

[       OK ] CallgrindProfiler.JoinV0 (1058 ms)
[ RUN      ] CallgrindProfiler.JoinV1
[CallgrindProfiler.JoinV1]  1869.869 us/call  CV=0.0%  ~535 calls/s  (p10=1869.869 p90=1869.869 sd=0.000)
...
==189634== Events    : Ir
==189634== Collected : 31146602
==189634==
==189634== I   refs:      31,146,602
[bench] callgrind wrote bench-out/BenchDemo_07_CallgrindProfiler.callgrind/callgrind.out (498543 bytes)
```

`bench run` put `valgrind --tool=callgrind` in front of the binary and told the
benchmark where the profile goes, so the backend reports that folder after each
measured test: one file for the whole run, written when the process exits.
valgrind's own lines follow: this run executed 31,146,602 instructions. The
last line is `bench run`'s, after valgrind exited: it checks that the profile
was written and names its size, and fails the run when it was not.

`--cycles 10 --repeats 1` because a count needs no repeats to average: the same
work counts the same when you run it again (step 5). It also keeps the run
short. Under callgrind V0 took 51,114.6 us per call against 1,014.5 us natively,
50 times slower, and V1 94 times slower; at that speed the default of 10,000
calls per repeat would take almost nine minutes per repeat of V0. Each test
calls its version twelve times: once to check the answer, once to warm up
(`--warmup` defaults to 1) and the ten measured calls.

## Step 3: Read the Report

```bash
callgrind_annotate bench-out/BenchDemo_07_CallgrindProfiler.callgrind/callgrind.out
```

The report opens with the program's total and then lists functions by the
instructions each executed itself (its self count, callees excluded). Captured
output, from the program's total to the first lines of that list:

```
31,146,602 (100.0%)  PROGRAM TOTALS

--------------------------------------------------------------------------------
Ir                   file:function
--------------------------------------------------------------------------------
11,831,637 (37.99%)  ./string/../sysdeps/aarch64/multiarch/../memcpy.S:__GI_memcpy [/usr/lib/aarch64-linux-gnu/libc.so.6]
 2,793,182 ( 8.97%)  ./malloc/./malloc/malloc.c:_int_malloc'2 [/usr/lib/aarch64-linux-gnu/libc.so.6]
 2,331,729 ( 7.49%)  ./malloc/./malloc/malloc.c:_int_malloc [/usr/lib/aarch64-linux-gnu/libc.so.6]
 1,133,746 ( 3.64%)  ./malloc/./malloc/malloc.c:_int_free_merge_chunk [/usr/lib/aarch64-linux-gnu/libc.so.6]
 1,052,160 ( 3.38%)  ./malloc/./malloc/malloc.c:malloc [/usr/lib/aarch64-linux-gnu/libc.so.6]
   804,168 ( 2.58%)  ./malloc/./malloc/malloc.c:free'2 [/usr/lib/aarch64-linux-gnu/libc.so.6]
   787,712 ( 2.53%)  ???:unlink_chunk.isra.0 [/usr/lib/aarch64-linux-gnu/libc.so.6]
   785,074 ( 2.52%)  ./elf/./elf/dl-lookup.c:do_lookup_x'2 [/usr/lib/aarch64-linux-gnu/ld-linux-aarch64.so.1]
   771,664 ( 2.48%)  ???:free'2
   734,556 ( 2.36%)  ./malloc/./malloc/malloc.c:_int_free_create_chunk [/usr/lib/aarch64-linux-gnu/libc.so.6]
   695,758 ( 2.23%)  /usr/include/c++/14/bits/char_traits.h:vernier::bench::demo::joinV0(std::vector<std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> >, std::allocator<std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> > > > const&, char)'2 [.../build/bin/ptests/BenchDemo_07_CallgrindProfiler]
...
```

The run's instructions are copying and allocating: `memcpy` executed 37.99% of
them, and the functions of glibc's allocator together 37.0% (the list continues
past the lines shown). That is V0's work: its twelve calls, at step 4's count
per call, come to 82% of the run, and each one copies the string joined so far
once per part, allocating a new one each time. The column is `Ir`, instructions
executed; percentages are of the program total.

Further down, the same report annotates source files line by line. The join
example's section, trimmed to `joinV0`, with the checkout's absolute path
written `...`:

```
-- Auto-annotated source: .../src/bench/demo/examples/join/src/Join.cpp
--------------------------------------------------------------------------------
Ir

...
    96 ( 0.00%)  std::string joinV0(const std::vector<std::string>& parts, char sep) {
     .             std::string out;
48,084 ( 0.15%)    for (const std::string& part : parts) {
     .               // Two temporaries per part, and a copy of everything joined so far
     .               out = out + part + sep;
     .             }
     .             return out;
    72 ( 0.00%)  }
```

The line that does the work shows no instructions of its own. g++ inlined
`operator+`, and the copies and allocations it makes, into `joinV0`, and
callgrind charges each instruction to the source line the debug information
names for it: here, lines of the standard library headers. That is why the
function list shows `joinV0` under `char_traits.h`. The copy itself is on this
line of `char_traits.h`:

```
-- Auto-annotated source: /usr/include/c++/14/bits/char_traits.h
...
1,236,228 ( 3.97%)      return static_cast<char_type*>(__builtin_memcpy(__s1, __s2, __n));
  193,536 ( 0.62%)  => ./string/../sysdeps/aarch64/multiarch/../memcpy.S:__GI_memcpy (12,000x)
```

The first number is the line's own count. The line starting with `=>` is a call
made from that line, with what the call cost including everything it called,
and the number of calls: here `memcpy`, 12,000 times, once per part in each of
the twelve calls of `joinV0`. These lines come from callgrind's reconstruction
of calls and returns, and on this board that reconstruction is wrong for this
program elsewhere in the report. It has the last line of the string's
`_M_mutate` calling `joinV0` 11,952 times:

```
-- Auto-annotated source: /usr/include/c++/14/bits/basic_string.tcc
...
     .               _M_mutate(size_type __pos, size_type __len1, const _CharT* __s,
     .                        size_type __len2)
...
11,964 ( 0.04%)      }
14,939,803,240 (47966.1%)  => /usr/include/c++/14/bits/char_traits.h:vernier::bench::demo::joinV0(std::vector<std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> >, std::allocator<std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> > > > const&, char)'2 (11,952x)
25,537,088 (81.99%)  => /usr/include/c++/14/bits/char_traits.h:vernier::bench::demo::joinV0(std::vector<std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> >, std::allocator<std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> > > > const&, char) (12x)
```

A call cannot cost 47966.1% of the program it is part of, and the run called
`joinV0` twelve times; summed over the whole profile, `joinV0` is credited with
47,952 calls. The profile also shows functions as `free'2` and
`operator new'2` (`'2` is callgrind's mark for a function it believes is
running inside itself), and charges code from the string headers to `free'2`.
So on this rig read the self counts: the function list and the counts on
source lines. Leave the `=>` lines, the inclusive costs (`--inclusive=yes`) and
the call counts alone.

## Step 4: Confirm the Fix

The count per call comes from the join example's check, which `ctest` also runs
([What Keeps This Page True](#what-keeps-this-page-true)):

```bash
./build/bin/tests/JoinInstructionCounts --gtest_filter=JoinInstructionCounts.UnderCallgrind
```

Captured output, with the checkout's absolute path written `...`:

```
Running main() from .../build/_deps/googletest-src/googletest/src/gtest_main.cc
Note: Google Test filter = JoinInstructionCounts.UnderCallgrind
[==========] Running 1 test from 1 test suite.
[----------] Global test environment set-up.
[----------] 1 test from JoinInstructionCounts
[ RUN      ] JoinInstructionCounts.UnderCallgrind
[JoinInstructionCounts]  V0 2128633.0 instr/call  V1 63576.0 instr/call  33.5x  second run: identical
[       OK ] JoinInstructionCounts.UnderCallgrind (8325 ms)
[----------] 1 test from JoinInstructionCounts (8325 ms total)

[----------] Global test environment tear-down
[==========] 1 test from 1 test suite ran. (8325 ms total)
[  PASSED  ] 1 test.
```

V0 executes 2,128,633 instructions per call and V1 63,576: 33.5 times fewer for
the same string. The check does not use the call graph. It runs its own worker,
`JoinInstructionCounts.Worker`, under callgrind with 10 and with 20 calls of
each version and divides the difference between the two program totals by 10:
starting the program, making the input and everything else a run does are the
same in both, and cancel. It repeats the 10-call runs and requires the same
totals.

The fix removed 97% of the instructions and 98% of the time: step 1 measured
51 times less time for 33.5 times fewer instructions, so V0's instructions take
longer on average than V1's, 0.48 ns against 0.31 ns on this rig. The
instruction count says how much work the code does; the timing still has to say
what that work costs.

## Step 5: Count Again

Move the profile aside, repeat step 2's command exactly, and compare the two
function lists (`--auto=no` leaves out the source annotation):

```bash
mv bench-out first
bench run ./build/bin/ptests/BenchDemo_07_CallgrindProfiler --profile callgrind \
  --cycles 10 --repeats 1
diff <(callgrind_annotate --auto=no first/BenchDemo_07_CallgrindProfiler.callgrind/callgrind.out) \
  <(callgrind_annotate --auto=no bench-out/BenchDemo_07_CallgrindProfiler.callgrind/callgrind.out)
```

Captured output of the `diff`:

```
2c2
< Profile data file 'first/BenchDemo_07_CallgrindProfiler.callgrind/callgrind.out' (creator: callgrind-3.24.0)
---
> Profile data file 'bench-out/BenchDemo_07_CallgrindProfiler.callgrind/callgrind.out' (creator: callgrind-3.24.0)
7c7
< Timerange: Basic block 0 - 5942491
---
> Timerange: Basic block 0 - 5942433
9c9
< Profiled target:  ./build/bin/ptests/BenchDemo_07_CallgrindProfiler --cycles 10 --repeats 1 --profile callgrind (PID 189634, part 1)
---
> Profiled target:  ./build/bin/ptests/BenchDemo_07_CallgrindProfiler --cycles 10 --repeats 1 --profile callgrind (PID 189896, part 1)
21c21
< 31,146,602 (100.0%)  PROGRAM TOTALS
---
> 31,146,331 (100.0%)  PROGRAM TOTALS
30c30
<  1,052,160 ( 3.38%)  ./malloc/./malloc/malloc.c:malloc [/usr/lib/aarch64-linux-gnu/libc.so.6]
---
>  1,052,160 ( 3.38%)  ./malloc/./malloc/malloc.c:malloc
37c37
<    636,973 ( 2.05%)  ./malloc/./malloc/malloc.c:_int_free_chunk [/usr/lib/aarch64-linux-gnu/libc.so.6]
---
>    636,973 ( 2.05%)  ???:_int_free_chunk [/usr/lib/aarch64-linux-gnu/libc.so.6]
46c46
<    173,760 ( 0.56%)  ./malloc/./malloc/malloc.c:_int_free_maybe_consolidate.part.0 [/usr/lib/aarch64-linux-gnu/libc.so.6]
---
>    173,760 ( 0.56%)  ???:_int_free_maybe_consolidate.part.0 [/usr/lib/aarch64-linux-gnu/libc.so.6]
58c58
<    100,535 ( 0.32%)  ???:malloc
---
>    100,535 ( 0.32%)  ???:malloc [/usr/lib/aarch64-linux-gnu/libc.so.6]
77c77
<     35,459 ( 0.11%)  ./string/../sysdeps/aarch64/strrchr.S:rindex [/usr/lib/aarch64-linux-gnu/libc.so.6]
---
>     35,470 ( 0.11%)  ./string/../sysdeps/aarch64/strrchr.S:rindex [/usr/lib/aarch64-linux-gnu/libc.so.6]
90c90
<     21,428 ( 0.07%)  ./string/../sysdeps/aarch64/multiarch/../strlen.S:__GI_strlen [/usr/lib/aarch64-linux-gnu/libc.so.6]
---
>     21,432 ( 0.07%)  ./string/../sysdeps/aarch64/multiarch/../strlen.S:__GI_strlen [/usr/lib/aarch64-linux-gnu/libc.so.6]
141d140
<      6,372 ( 0.02%)  ./stdio-common/./stdio-common/printf_fp.c:__printf_fp_buffer_1.isra.0'2 [/usr/lib/aarch64-linux-gnu/libc.so.6]
142a142
>      6,308 ( 0.02%)  ./stdio-common/./stdio-common/printf_fp.c:__printf_fp_buffer_1.isra.0'2 [/usr/lib/aarch64-linux-gnu/libc.so.6]
174a175
>      3,850 ( 0.01%)  ./stdio-common/./stdio-common/printf_fp.c:hack_digit'2 [/usr/lib/aarch64-linux-gnu/libc.so.6]
177d177
<      3,792 ( 0.01%)  ./stdio-common/./stdio-common/printf_fp.c:hack_digit'2 [/usr/lib/aarch64-linux-gnu/libc.so.6]
```

Four functions in the two lists counted different numbers of instructions (the
lists stop at 99% of the total, the report's `Thresholds` line):
`__printf_fp_buffer_1` and `hack_digit`, glibc formatting a floating-point
number, `rindex`, by 11, and `strlen`, by 4. The harness prints the times it
measured, and different times take different arithmetic to print. Every other
line that differs counts the same in both runs, and names another source file
or library for it: two of the allocator's functions appear with `malloc.c` in
one run and `???` in the other, and of `malloc`'s two lines it is the other
that names the C library. Compared by function name over the whole of both
profiles, ten functions differ: four of glibc's number-formatting functions,
`rindex`, `strlen`, three atomic operations (`__aarch64_cas4_acq`,
`__aarch64_cas4_rel` and `__aarch64_cas8_acq`) and code at an address without
a name, 421 instructions of 31.1 million between them. `memcpy`, the allocator
and the join functions count the same.

That is why step 4's check counts a worker that measures and prints no time,
and why it can require identical totals. It also runs valgrind with
`--sim-hints=fallback-llsc`, valgrind's alternative handling of load- and
store-exclusive instruction pairs (MIPS and ARM64 only): on this board, three
identical counting runs of V0 gave totals up to 10 instructions apart without
that hint, and the same total three times with it.

## What Should Reproduce

| Reading                                   | On this rig                                                    | Elsewhere                                                                   |
| ----------------------------------------- | -------------------------------------------------------------- | --------------------------------------------------------------------------- |
| V0 / V1 instructions per call (step 4)    | 33.5x: 2,128,633 against 63,576                                | same direction; the ratio depends on the compiler, its options and the CPU  |
| the same count, run again                 | identical                                                      | identical for the same binary, machine, environment and working directory   |
| where V0's instructions go (step 3)       | `memcpy` 38%, glibc's allocator 37%                            | the same functions; the shares depend on the C library and CPU              |
| a profile run again (step 5)              | join functions and allocator: identical; setup and probes vary | the same                                                                    |
| V0 / V1 time (step 1)                     | 51x here; 47.8x to 55.6x over seven runs                       | tens of times in an optimized build                                         |
| slowdown under callgrind                  | 50x (V0) and 94x (V1)                                          | tens of times                                                               |
| call graph (`=>` lines, inclusive, calls) | wrong for this program                                         | check it against the calls the program makes before reading inclusive costs |

The counts are exact for this binary: a different compiler, C library or CPU
executes different instructions, so only the ratio and the functions it points
at carry over. The environment matters too: a profile taken with one more
environment variable changed the counts of 48 functions by 10,558 instructions,
among them `getenv`, the harness's snapshot of its environment
(`ReadinessContext::capture`), `memcpy` and twelve of the allocator's
functions, those twelve by 4,715 instructions; the join functions counted the
same. So does the working directory: profiles taken from directories 7 and 15
characters longer changed 19 and 22 functions, among them 7 and 9 of the
allocator's, by 246 and 559 instructions. Step 4 printed the same counts from
five directories of different lengths on this rig: it divides the difference
between two runs that share all of that. What else runs on the machine can
move the profile too: libbench's readiness probes scan the `/proc` entries of
the running processes (`readdir`, `open`, `read`, `sscanf` and the like), so
that work's counts follow the number of processes.

## If It Does Not Match

- **`[FAIL] Profiler 'callgrind': missing: callgrind collects only when
valgrind's callgrind runs the process, and valgrind does not run this one`,
  and the run exits with status 4.** The binary was run with
  `--profile callgrind` directly, and nothing counted it. Use step 2's
  `bench run`, or run the valgrind command that line prints:

  ```
     Wrap it: valgrind --tool=callgrind --fair-sched=try --instr-atstart=no --callgrind-out-file=./callgrind.out <this-binary> --profile callgrind [...]; or run it with bench run --profile callgrind, which wraps it.
  ```

  Under that command the benchmark switches counting on only around each
  measured window, so the profile holds the measured calls and the harness's
  work around them and not the rest of the process: for `JoinV0` alone
  (`--gtest_filter=CallgrindProfiler.JoinV0`), 21,348,746 instructions for its
  ten measured calls, and 10,671 fewer with `--profile-test-timeout 0`: the
  watchdog's arming falls inside the window, most of it the dynamic linker
  binding the functions it calls for the first time. In a library built without
  valgrind's client requests `callgrind_control` does the switching: the profile
  then holds the windows alone only with that command on `PATH`, valgrind's
  gdbserver on (no `--vgdb=no`) and `--instr-atstart=no`.

- **Functions named `???` and no source lines.** The binary has no line tables:
  it was stripped, or the example was built without its `-g`.
- **A line in step 3 reports more than 100%.** That is callgrind's call graph
  as it came out for this program on this rig; read self counts, as step 3
  explains.
- **The counts differ from this page.** Expected on another compiler, C library
  or CPU; only the ratio carries over. On this rig and build, a difference of a
  few hundred or a few thousand instructions in a program total comes from
  formatting measured times and from the probes' reading of `/proc` (step 5
  and [What Should Reproduce](#what-should-reproduce)).
- **valgrind stops with `Possibly corrupted debuginfo file`, or on an
  assertion in `m_debuginfo`.** valgrind cannot read the program's debug
  information, which depends on the versions of valgrind, the compiler and the
  linker. Step 4's check and the window tests skip in that case, quoting
  valgrind: on the reader giving up, and on that assertion only where it
  stopped valgrind before the program started, with nothing of the run printed
  before it, nothing after it, and valgrind killed by a signal; the same line
  anywhere else fails them.
- **Step 4's check skips in a sanitizer build.** A build configured with
  `-DSANITIZER=asan`, `tsan` or `ubsan` instruments the program, and the check
  would count the instrumentation too, so it skips and says what was seen when
  such a build was counted: with the address sanitizer the counting worker ran
  outside valgrind or valgrind could not read it; with the thread sanitizer two
  identical counting runs counted different totals; with the
  undefined-behaviour sanitizer V0 came to 4.9 times V1's instructions per
  call. Of the sanitizer builds, the window tests skip only the address
  sanitizer's.

## Check Against the Reference

A reference CSV from this rig ships with the demo:

```bash
bench compare src/bench/demo/reference/pi4/07_callgrind_profiler.csv run1.csv
```

Captured output, for step 1's `run1.csv`:

```

Test                          Baseline     Candidate       Delta         %   Base CV   Cand CV        Result
------------------------  ------------  ------------  ----------  --------  --------  --------  ------------
CallgrindProfiler.JoinV0     974.76900    1014.48000   +39.71100     +4.1%      0.1%      0.1%  neutral
CallgrindProfiler.JoinV1      20.40900      19.92870    -0.48030     -2.4%      2.0%      2.2%  neutral

  2 neutral

  Labels compare the median change against the 5.0% threshold.
  They describe the difference between two runs, not a significance test;
  the CV of each run is its own spread, not the spread between the runs.
```

The reference is a run of step 1's command by the same binary on this board,
and both CSVs' `hostname` column records the board's host name, `raspberrypi`.
The labels compare each median change with the 5% threshold: V0's median moved
by 4.1% in the slower direction and V1's by 2.4% in the faster one, both less
than that, so both rows are `neutral`. That is all the label says: the two runs
are the same binary on the same board. Both rows moved by more than their own
spread (the `Base CV` and `Cand CV` columns, 0.1% to 2.2%): a fresh process
measures a little differently, and over the seven runs V0's median moved by
9.8% and V1's by 8.3%, as walkthrough 01 shows at length for its own runs. A timing moves
between runs; step 4's instruction counts do not, and neither do step 5's for
the join functions and the allocator.

## What Keeps This Page True

- `JoinInstructionCounts.UnderCallgrind`, step 4's check, fails unless V0
  executes more than five times V1's instructions per call and a second
  counting run gives the same totals. It is registered with `ctest` as
  `CallgrindDemoInstructionCountsTest`, under the `callgrind` and `demo`
  labels, because an instruction count does not depend on what else the
  machine is doing. It runs valgrind, so it is a component test:
  `make test-component` checks it, in a Debug build. It skips where valgrind
  is not installed, where valgrind
  stops reading the program's debug information, and in a sanitizer build
  (see [If It Does Not Match](#if-it-does-not-match)), and fails, with the
  run's output, when a counting run does not reach its worker.
- The `callgrind` label also runs the tests that hold the callgrind backend to
  its hint: `CallgrindWindowHintTest`, run the way the hint says, and one test
  each with valgrind's gdbserver off, without `--instr-atstart=no` and with no
  `callgrind_control` on `PATH`. Where the library has valgrind's client
  requests, each profile holds the measured calls and none of the work before
  or after them. Where it has none, the gdbserver and `--instr-atstart=no` tests
  skip, and the other two go by `callgrind_control`: the same profile where the
  run finds it on `PATH`, and otherwise the whole process, which the run says.
  Three tests run a probe without the requests in every build and go by
  `callgrind_control` too; without `--instr-atstart=no` its profile also holds
  the work before the first measured call. In `CallgrindWindowRunnerTest`,
  wrapped the way `bench run` wraps a benchmark (the test sets up that wrap
  itself; it does not run the CLI), the profile holds the whole process; and in
  `CallgrindWindowAnalyzeTest`, under that wrap with `--profile-analyze`, the
  benchmark leaves the annotation to `bench run`.
  Where valgrind cannot read the probe or its symbols, and in an
  address-sanitizer build, they skip; `ctest -V` prints the reason, in
  valgrind's own words where it has them.

  ```bash
  ctest --test-dir build -L callgrind
  ```

  On this rig every test of the label passes. Some of them check the
  checks: some run copies of the probe and of step 4's check that abort at
  startup under valgrind, and pass only when the tests above report that abort
  as a failure; others run the window tests' driver against a stand-in valgrind,
  and pass only when the driver accepts a positive instruction total and fails
  a zero, a missing and a malformed one, and when it skips on valgrind's
  debug-information assertion only where valgrind stopped before the probe
  started.

- The example's unit tests hold both versions to the same answers;
  `ctest --test-dir build -L demo` runs them with
  `CallgrindDemoInstructionCountsTest`.

The timings of step 1 are not in `ctest`: run them on the rig with the commands
above.

## See Also

- [Walkthrough 01: basic workflow](01_BASIC_WORKFLOW.md) -- the same example,
  timed and compared
- [Reference rigs](../../docs/rigs/README.md) -- the board these numbers come
  from, and what reproduces elsewhere
- [Walkthrough 02: perf](02_PERF_PROFILER.md) and
  [walkthrough 03: gperftools](03_GPERF_PROFILER.md) -- hardware counters and
  sampling, the timing side of the same question
- [Demos README](../README.md) -- every demo, and the contract each walkthrough
  meets
