# Demo 02: Linux perf Hardware Counters

**Reference rig:** [Raspberry Pi 4](../../docs/rigs/RIG_PI4.md)
**Build:** Release
**Example:** [`join`](../examples/join/inc/Join.hpp) and [`filter`](../examples/filter/inc/Filter.hpp) (see [Shared Workloads](../README.md#5-shared-workloads))
**Tools:** perf 6.18.39

## Overview

A timing says how long a call takes. The processor's own counters say what
it did in that time: how many instructions it retired, how many cycles it
spent, how often it guessed a branch wrong, how often a load missed the
cache. This walkthrough reads those counters through `perf stat` for two
examples. The `join` from [walkthrough 01](01_BASIC_WORKFLOW.md) shows the
first kind of slowness, more work: the slow version retires about 33 times
the instructions of the fast one per call. A filter that copies the values
above a threshold shows the second kind, the same work done slowly: on
random input it retires the same instructions as on sorted input and takes
3.6 times the cycles, and the branch-misses column says why.

## What is perf?

perf is the Linux kernel's profiler. Its `perf stat` mode asks the
processor's performance monitoring unit to count events (cycles, instructions
retired, branches mispredicted, cache lines missed) while a program runs, and
prints the totals when it stops. Nothing is sampled: the processor keeps the
counts beside the program, so counting's overhead is generally low, though
not zero. What it cannot do is say where in the program the events happened;
that is `perf record`, below, and the sampling profiler of
[walkthrough 03](03_GPERF_PROFILER.md).

A count is the processor's own tally of an event, and what it tallies depends on
the processor and on scheduling. Which events exist, and what each one means,
differ between processors. This rig's Cortex-A72 has no event for perf's generic
`branches`, so that line reads `<not supported>` on every report below, and its
`cache-misses` reports the same count as its `L1-dcache-load-misses` (the run in
[Adding an Event](#adding-an-event) shows both), so it is the level-1 data
cache's misses here. On x86 processors `branches` counts, and `cache-misses` is
a different, far rarer event. And a processor has a fixed number of counters:
when more events are open than it has, perf takes turns among them and scales
each count up from the share of the time it was counted, printing that share at
the end of its line, and such a count is an estimate. None of the lines on this
rig carries a share. Read the events per machine, and compare counts between
runs on the same machine.

**In Vernier:** `--profile perf` starts `perf stat -e
cpu-cycles,instructions,branches,branch-misses,cache-misses -p <pid> --control
fifo:<dir>/ctl,<dir>/ack` on the benchmark's own process just before a test's
measured repeats and stops it after them, so warmup and the `--target-time`
calibration are not counted. The two fifos, in a private temporary folder, are
how the backend knows perf is counting: it writes `ping` into the first, perf
answers on the second once its counters are on, and only then do the measured
calls start; a perf that gives no answer within 5 s is stopped, and the run
fails. After the calls the backend stops perf and waits until perf has written
its report: the per-call timings cover the measured calls alone. A profiled
test still takes longer than its calls: perf's start and stop, and the
backend's check of perf, made once per run inside the first profiled test
(`perf --version`, then a 100 ms `perf stat` of the process). perf's report is
written to `<Suite.Case>.perf/stat.txt` under the working directory
(`--profile-output-dir DIR` moves the root), and that is the only file stat
mode leaves. The totals are for the whole measured window, so a per-call
figure is a total divided by the number of measured calls, `--cycles` times
`--repeats`; the steps below pass both explicitly so the division is in plain
sight. `--profile-args` changes what runs: text whose first word is `record`
runs `perf record` instead and writes `perf.data` (see
[Record Mode](#record-mode)), `mem` and `c2c` select `perf mem record` and
`perf c2c record`, and any other text is appended to the `perf stat` command
(see [Adding an Event](#adding-an-event)).

**Needs:** perf installed (`linux-perf` on Debian, in the rig's
[one-time setup](../../docs/rigs/RIG_PI4.md#2-one-time-setup)), and permission
to count. With `kernel.perf_event_paranoid` at 2, the kernel's default and this
rig's, a user may count the user-space events of its own processes, which is
what the backend asks for; every event then carries a `:u` suffix in the report.
At 3 or above the kernel refuses. The backend's check finds the refusal before
the measured phase: the test runs without perf, no `stat.txt` is written, and
the run fails ([If It Does Not Match](#if-it-does-not-match) shows it). No root
is needed on the rig.

## The Example

The same two functions as [walkthrough 01](01_BASIC_WORKFLOW.md#the-example):
`joinV0` builds the result with `out = out + part + sep`, two temporaries and
a copy of everything joined so far per part, and `joinV1` measures, reserves
once and appends in place. Both are declared `[[gnu::noinline]]` in
[`Join.hpp`](../examples/join/inc/Join.hpp).

The demo, [`cpu/02_PerfProfiler_Demo.cpp`](../cpu/02_PerfProfiler_Demo.cpp),
runs each version over the same 1,000 words in a test of its own,
`PerfProfiler.JoinV0` and `PerfProfiler.JoinV1`, one CSV row each; those are
the tests `--profile perf` wraps in steps 2 and 4. Three more tests measure
the filter of [the second example](#the-second-example-a-filter). That is the
whole demo: it measures, and perf reads the counters. The tests that check
the counters still say what this page says belong to the examples' own unit
tests: see [What Keeps This Page True](#what-keeps-this-page-true).

## Step 1: Measure

```bash
source build/.env     # puts the bench CLI on PATH
taskset -c 3 ./build/bin/ptests/BenchDemo_02_PerfProfiler \
  --target-time 50ms --repeats 10 --csv run1.csv
```

Captured output:

```
[==========] Running 5 tests from 1 test suite.
[----------] Global test environment set-up.
[----------] 5 tests from PerfProfiler
[ RUN      ] PerfProfiler.JoinV0
[target-time] 50.000 ms -> cycles=53 (calibrated 932.7340 us/call, batch of 4)
[PerfProfiler.JoinV0]  930.457 us/call  CV=0.1%  ~1.1K calls/s  (p10=929.030 p90=931.078 sd=0.782)
[       OK ] PerfProfiler.JoinV0 (514 ms)
[ RUN      ] PerfProfiler.JoinV1
[target-time] 50.000 ms -> cycles=2510 (calibrated 19.9173 us/call, batch of 64)
[PerfProfiler.JoinV1]  20.366 us/call  CV=2.0%  ~49.1K calls/s  (p10=20.150 p90=21.115 sd=0.419)
[       OK ] PerfProfiler.JoinV1 (520 ms)
[ RUN      ] PerfProfiler.FilterBranchyRandom
[target-time] 50.000 ms -> cycles=56 (calibrated 879.1610 us/call, batch of 4)
[PerfProfiler.FilterBranchyRandom]  882.037 us/call  CV=0.1%  ~1.1K calls/s  (p10=880.650 p90=882.877 sd=1.038)
[       OK ] PerfProfiler.FilterBranchyRandom (505 ms)
[ RUN      ] PerfProfiler.FilterBranchySorted
[target-time] 50.000 ms -> cycles=201 (calibrated 248.7480 us/call, batch of 8)
[PerfProfiler.FilterBranchySorted]  246.606 us/call  CV=0.3%  ~4.1K calls/s  (p10=246.131 p90=247.832 sd=0.764)
[       OK ] PerfProfiler.FilterBranchySorted (517 ms)
[ RUN      ] PerfProfiler.FilterBranchless
[target-time] 50.000 ms -> cycles=328 (calibrated 152.0214 us/call, batch of 8)
[PerfProfiler.FilterBranchless]  151.675 us/call  CV=0.8%  ~6.6K calls/s  (p10=150.149 p90=152.924 sd=1.156)
[       OK ] PerfProfiler.FilterBranchless (504 ms)
[----------] 5 tests from PerfProfiler (2563 ms total)

[----------] Global test environment tear-down
[==========] 5 tests from 1 test suite ran. (2563 ms total)
[  PASSED  ] 5 tests.

==================================================================================
Test                               Median (us)     CV%     Calls/s  Status
----------------------------------------------------------------------------------
PerfProfiler.JoinV0                    930.457    0.1%        1.1K  OK
PerfProfiler.JoinV1                     20.366    2.0%       49.1K  OK
PerfProfiler.FilterBranchyRandom       882.037    0.1%        1.1K  OK
PerfProfiler.FilterBranchySorted       246.606    0.3%        4.1K  OK
PerfProfiler.FilterBranchless          151.675    0.8%        6.6K  OK
----------------------------------------------------------------------------------
5 tests | 5 stable | 0 unstable
```

`joinV0` takes 930.5 us per call and `joinV1` 20.4 us, 46 times less. The
three filter rows are one function twice and its branchless twin once: 882.0 us
per call on values in random order, 246.6 us on the same values in ascending
order, 151.7 us with no branch on the data. Each median is steady within its
run (CV 0.1% to 2.0%). The next steps count what the processor did in each
test, one test at a time, through `perf stat`, and read the counts.

## Step 2: Profile the Slow Version

```bash
bench run ./build/bin/ptests/BenchDemo_02_PerfProfiler --taskset 3 --profile perf -- \
  --gtest_filter=PerfProfiler.JoinV0 --cycles 100 --repeats 10
```

Captured output:

```
Running: taskset -c 3 ./build/bin/ptests/BenchDemo_02_PerfProfiler --profile perf --gtest_filter=PerfProfiler.JoinV0 --cycles 100 --repeats 10
Note: Google Test filter = PerfProfiler.JoinV0
[==========] Running 1 test from 1 test suite.
[----------] Global test environment set-up.
[----------] 1 test from PerfProfiler
[ RUN      ] PerfProfiler.JoinV0

[WARN] Profiler 'perf': perf stat counts this process, but branches:u <not supported> here; those columns stay empty; kernel.perf_event_paranoid=2 limits this user to user-space events

[PerfProfiler.JoinV0]  934.983 us/call  CV=0.1%  ~1.1K calls/s  (p10=934.724 p90=936.372 sd=0.981)
[       OK ] PerfProfiler.JoinV0 (1197 ms)
[----------] 1 test from PerfProfiler (1197 ms total)

[----------] Global test environment tear-down
[==========] 1 test from 1 test suite ran. (1197 ms total)
[  PASSED  ] 1 test.
```

`bench run` starts the binary pinned to core 3 with `--profile perf`, as its
`Running:` line shows. Just before the measured repeats the backend starts
`perf stat` on the benchmark's own process, and just after them it stops it.
The `[WARN]` line is the perf backend's readiness report, printed once per
run: perf counts this process, but this processor has no `branches:u` event,
and `perf_event_paranoid` 2 keeps the counting to user space, which is all
this page needs. The timing covers the measured calls alone: 935.0 us per
call, within the twelve runs of step 1 (920.4 to 1,003.3). The test took
1,197 ms for about 935 ms of calls. The rest is the backend's check of perf,
which this test makes as the run's first profiled one; perf's start, on which
the backend waits until perf answers that it is counting; perf's stop, on
which it waits until perf has written its report; and the test's setup and
warmup.
`--cycles 100 --repeats 10` makes the measured window exactly 1,000 calls, the
number every count in the next step is divided by. perf's report is
`PerfProfiler.JoinV0.perf/stat.txt`, under the directory `bench run` ran from.

## Step 3: Read the Report

```bash
cat PerfProfiler.JoinV0.perf/stat.txt
```

Captured output:

```
 Performance counter stats for process id '175242':

     1,681,080,720      cpu-cycles:u
     2,114,883,758      instructions:u                   #    1.26  insn per cycle
   <not supported>      branches:u
         5,612,034      branch-misses:u
        17,462,681      cache-misses:u

       0.935779113 seconds time elapsed
```

Each line is one event: its total over the window, and perf's name for it
with `:u` for user space. Divided by the 1,000 calls:

- `cpu-cycles`: 1,681,080,720, so 1,681,081 cycles per call. At this rig's
  1.8 GHz that is 933.9 us, and the run measured 935.0 us per call: the
  counter and the clock agree, and the core ran at full speed for the whole
  window.
- `instructions`: 2,114,883,758, so 2,114,884 instructions per call, 1.26 of
  them retired per cycle (the `insn per cycle` figure perf adds). This is
  V0's problem in one number: joining 1,000 words takes two million
  instructions, because `out + part + sep` copies everything joined so far
  once per part and builds two temporary strings to do it.
- `branches`: `<not supported>`. This processor has no event perf can map
  that name to, so the column is empty here; it counts on an x86 processor.
- `branch-misses`: 5,612,034, so 5,612 per call: one mispredicted branch
  for every 377 instructions.
- `cache-misses`: 17,462,681, so 17,463 per call. On this rig the event
  reports the same count as `L1-dcache-load-misses` (see
  [Adding an Event](#adding-an-event)), so read it as the level-1 data
  cache's misses here: V0 streams its growing result through the cache once
  per part.

The `time elapsed` line is perf's own clock, 0.936 s: the 1,000 calls of about
0.935 ms each and little more, because the backend starts the calls once perf
answers that it is counting and stops perf as soon as they end. A perf that
cannot answer on its `--control` fifo would get a fixed 200 ms start instead,
and the backend's `[WARN]` line would say so.

## Step 4: Confirm the Fix

```bash
bench run ./build/bin/ptests/BenchDemo_02_PerfProfiler --taskset 3 --profile perf -- \
  --gtest_filter=PerfProfiler.JoinV1 --cycles 5000 --repeats 10
cat PerfProfiler.JoinV1.perf/stat.txt
```

Captured output of the second command:

```
 Performance counter stats for process id '175260':

     1,767,788,181      cpu-cycles:u
     3,179,565,738      instructions:u                   #    1.80  insn per cycle
   <not supported>      branches:u
        16,563,424      branch-misses:u
        13,110,815      cache-misses:u

       0.983796946 seconds time elapsed
```

This window is 50,000 calls (`--cycles 5000 --repeats 10`), so the per-call
figures are the totals divided by 50,000: 35,356 cycles (19.6 us at 1.8 GHz;
the run itself measured 19.8 us per call), 63,591 instructions, 331 branch
misses, 262 cache misses, and 1.80 instructions per cycle.

Per call, V1 retires 33.3 times fewer instructions than V0 (63,591 against
2,114,884) and spends 47.5 times fewer cycles (35,356 against 1,681,081). The
cycles ratio is the timing ratio, 47.3 from the two runs' 935.0 and 19.8 us;
the instructions ratio says what most of that time was: work, two million
instructions of copying and allocating that V1 does not ask for. The cache
misses fall further still, 67 times, because V1 writes each part once into a
buffer reserved at the final size instead of copying the result so far. V1
also gets more done per cycle, 1.80 against 1.26; that remaining gap is the
memory system's, not the instruction count's.

## The Second Example: a Filter

The join shows slowness that is more work. The filter shows slowness that is
the same work done slowly. The filter example copies the values above a
threshold into an output buffer, two ways, declared in
[`Filter.hpp`](../examples/filter/inc/Filter.hpp) and defined in
[`Filter.cpp`](../examples/filter/src/Filter.cpp):

```cpp
std::size_t filterBranchy(std::span<const double> values, double threshold, std::span<double> out) {
  std::size_t kept = 0;
  for (const double value : values) {
    if (value > threshold) {
      // A conditional store: the branch around it survives optimization
      out[kept++] = value;
    }
  }
  return kept;
}

std::size_t filterBranchless(std::span<const double> values, double threshold,
                             std::span<double> out) {
  std::size_t kept = 0;
  for (const double value : values) {
    out[kept] = value; // Always stored; a rejected value is overwritten by the next
    kept += static_cast<std::size_t>(value > threshold);
  }
  return kept;
}
```

Both leave the same values, in the same order, in `out`, and return the same
count; the example's unit tests hold them to that at every size, against the
standard library's `copy_if`. `filterBranchy` tests each value and stores it
only when it passes. On random input the test goes either way with even
odds, in an order no predictor can learn, so the processor guesses wrong
about half the time and throws away what it had started along the wrong
path. On the same values in ascending order the test is false for the first
half and true for the second, and the branch turns once per call.
`filterBranchless` stores every value, kept or not, over the last rejected
one, and advances the cursor by the test's result: there is nothing to
predict.

The store in `filterBranchy` is conditional on purpose. A compiler may not add
a store the source does not make, which leaves it fewer ways to remove the
branch than a conditional sum gives it: an optimizer can turn a conditional
sum into a conditional select, and then the two versions are the same machine
code and the three cases below time the same. In this rig's build, with GCC
14, `filterBranchy` kept its branch: steps 5 to 7 count its mispredictions. A
build that loses the branch fails the example's unit tests (see [What Keeps
This Page True](#what-keeps-this-page-true)). The demo measures the three
cases over the same 100,000 values in `PerfProfiler.FilterBranchyRandom`,
`PerfProfiler.FilterBranchySorted` and `PerfProfiler.FilterBranchless`, and
the next three steps count each one over 1,000 calls.

## Step 5: Count the Branchy Filter on Random Input

```bash
bench run ./build/bin/ptests/BenchDemo_02_PerfProfiler --taskset 3 --profile perf -- \
  --gtest_filter=PerfProfiler.FilterBranchyRandom --cycles 100 --repeats 10
cat PerfProfiler.FilterBranchyRandom.perf/stat.txt
```

Captured output of the second command:

```
 Performance counter stats for process id '175277':

     1,589,252,212      cpu-cycles:u
       750,367,687      instructions:u                   #    0.47  insn per cycle
   <not supported>      branches:u
        50,116,494      branch-misses:u
           645,614      cache-misses:u

       0.885530740 seconds time elapsed
```

Per call, over the 1,000 calls: 1,589,252 cycles (882.9 us at 1.8 GHz; the
run measured 884.8 us), 750,368 instructions, 50,116 branch misses, 646 cache
misses, and 0.47 instructions per cycle. Per value: 7.5 instructions, 15.9
cycles, and 0.50 mispredictions. The branch is guessed wrong for one value in
two, as a coin toss deserves, and the core retires less than half an
instruction per cycle while it recovers each time.

## Step 6: The Same Filter on Sorted Input

```bash
bench run ./build/bin/ptests/BenchDemo_02_PerfProfiler --taskset 3 --profile perf -- \
  --gtest_filter=PerfProfiler.FilterBranchySorted --cycles 100 --repeats 10
cat PerfProfiler.FilterBranchySorted.perf/stat.txt
```

Captured output of the second command:

```
 Performance counter stats for process id '175294':

       441,584,863      cpu-cycles:u
       750,366,988      instructions:u                   #    1.70  insn per cycle
   <not supported>      branches:u
             3,853      branch-misses:u
           627,742      cache-misses:u

       0.246555901 seconds time elapsed
```

The same code on the same values in a different order: 750,367 instructions
per call against 750,368, less than one apart, and 4 branch misses per call
in place of 50,116. The cycles fall from 1,589,252 to 441,585 per call, 3.60
times, and the instructions per cycle rise from 0.47 to 1.70. Nothing else
moved: 628 cache misses per call against 646. Divide the difference:
1,147,667 cycles per call over 50,113 fewer mispredictions is 22.9 cycles for
each one, the price of a wrong guess on this core, whose pipeline is flushed
and refilled from the right path. The whole gap between the two runs is in
the `branch-misses` line.

## Step 7: The Branchless Filter

```bash
bench run ./build/bin/ptests/BenchDemo_02_PerfProfiler --taskset 3 --profile perf -- \
  --gtest_filter=PerfProfiler.FilterBranchless --cycles 100 --repeats 10
cat PerfProfiler.FilterBranchless.perf/stat.txt
```

Captured output of the second command:

```
 Performance counter stats for process id '175311':

       284,122,060      cpu-cycles:u
       600,100,495      instructions:u                   #    2.11  insn per cycle
   <not supported>      branches:u
             2,782      branch-misses:u
           905,613      cache-misses:u

       0.159086729 seconds time elapsed
```

No branch on the data, and no order to care about: 3 branch misses per call
on the random input, no more than the sorted case's 4. It retires fewer
instructions too, 600,100 per call, 6.0 per value against 7.5, because the
loop has no test-and-jump and no separate path for a kept value, and it
retires more of them per cycle, 2.11, because nothing waits on a guess. The
result is 284,122 cycles per call (157.8 us at 1.8 GHz; the run measured
157.7 us): 5.6 times faster than the branchy filter on random input, and on
this rig 1.6 times faster than the branchy filter on sorted input as well.
Its cache misses are the highest of the three, 906 per call, because it
writes every value and so doubles the output traffic. That is the trade: an
unconditional store per value for no misprediction on the data. Which of the
sorted and the branchless cases is faster depends on the processor (see
[What Should Reproduce](#what-should-reproduce)).

## Record Mode

`perf stat` says how many; `perf record` says where. `--profile-args "record
-g"` makes the backend run `perf record -g` (sampling, with call stacks)
instead of `perf stat`, writing `perf.data` and perf's own messages,
`record.err.txt`, into the same folder; the guides' `--target-time 250ms`
sizes the run so that perf has time to attach and sample (see the
[CPU guide](../../docs/CPU_GUIDE.md#cpu-profiling-with-perf)). Capture:

```bash
bench run ./build/bin/ptests/BenchDemo_02_PerfProfiler --taskset 3 --profile perf \
  --profile-args "record -g" --target-time 250ms -- --gtest_filter=PerfProfiler.JoinV0
```

When the measured repeats end, the backend stops perf and waits, up to 5 s,
until perf has written `perf.data` before it reports the test; a perf that
has not finished by then fails the run. So the file is complete when
`bench run` returns, and perf's last line in `record.err.txt` says so:

```bash
grep "Captured and wrote" PerfProfiler.JoinV0.perf/record.err.txt
```

Run straight after `bench run` on this rig, it printed:

```
[ perf record: Captured and wrote 1.879 MB ./PerfProfiler.JoinV0.perf/perf.data (9992 samples) ]
```

With `--threads` added to the record flags, perf writes `perf.data` as a
directory instead: a header file, `data`, and a stream per CPU, `data.<n>`.
The backend checks it as it checks the file, and the commands below read it
the same way.

Then read the report:

```bash
perf report -i PerfProfiler.JoinV0.perf/perf.data --stdio --no-children
```

Captured output, cut to the first two functions, without the header lines
above them, and, within the first, to the two frames that matter; the rows
below them are the chain of callers out to `_start`:

```
    68.97%  BenchDemo_02_Pe  libc.so.6                  [.] __memcpy_generic
            |
            ---__memcpy_generic
               vernier::bench::demo::joinV0(std::vector<std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> >, std::allocator<std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> > > > const&, char)
               ...
    11.36%  BenchDemo_02_Pe  libc.so.6                  [.] _int_malloc
...
```

The report puts 69.0% of the samples in the C library's `memcpy` and 11.4%
in the allocator's `_int_malloc`, both under `joinV0`: the reading
[walkthrough 03](03_GPERF_PROFILER.md) gets from gperftools, from perf.

perf's line in `record.err.txt` is what says the file is complete; `perf report`
does not. `bench run` returns only once perf has written `perf.data`, so a
report read after it finds the whole file. Read from a second shell while a
second run of the same `bench run` command was still recording, `perf report`
printed these lines on stderr (the two header lines it wrote on stdout are cut):

```
WARNING: The PerfProfiler.JoinV0.perf/perf.data file's data size field is 0 which is unexpected.
Was the 'perf record' command properly terminated?
Error:
failed to process sample
...
```

and exited with status 0, so its own status does not tell you either.

## Adding an Event

`--profile-args` text whose first word is none of `record`, `mem` and `c2c`
keeps stat mode and is appended to the `perf stat` command, so `-e <event>`
adds an event to the five. The backend reads perf's report from its standard
error in the default layout, so an option that prints another layout or writes
the report elsewhere is refused before anything runs: `-x`, `-I`,
`--interval-count`, `--interval-clear`, `--per-thread`, `-j`, `--metric-only`,
`-A`, `--no-merge`, `--per-core`, `--per-socket`, `--per-die`, `--per-node`,
`--per-cache`, `--quiet`, `-r`, `-o`, `--append` and `--log-fd`. So is text
that would make perf do more than count the benchmark in the measured window:
a command (a word that is neither an option nor an option's value, or anything
after `--`), `--pre`, `--post`, `-p`, `-t`, `-a`, `-C`, `-G`,
`--for-each-cgroup`, `--iostat`, `--smi-cost`, `-S`, `--control`, `--timeout`
and `-D`; the `--no-` form of any option refused here (`--no-pid` leaves
perf counting the whole system); and an option perf stat has no letter or
whole name for, since perf takes a shortened name such as `--per-thr` for the
option it begins. The text that remains is given to one more short `perf stat`
of the checking process, so an event perf does not know fails `bench doctor` as
it would fail the run. `bench run` takes the value attached with `=`, as below,
or after a space:

```bash
bench run ./build/bin/ptests/BenchDemo_02_PerfProfiler --taskset 3 --profile perf \
  --profile-args="-e L1-dcache-load-misses" -- --gtest_filter=PerfProfiler.JoinV0 --cycles 100 --repeats 10
cat PerfProfiler.JoinV0.perf/stat.txt
```

Captured output of the second command:

```
 Performance counter stats for process id '175394':

     1,691,779,935      cpu-cycles:u
     2,113,854,050      instructions:u                   #    1.25  insn per cycle
   <not supported>      branches:u
         5,447,914      branch-misses:u
        18,299,324      cache-misses:u
        18,299,324      L1-dcache-load-misses:u

       0.941731396 seconds time elapsed
```

The sixth line counts the level-1 data cache's load misses, and on this rig it
equals `cache-misses` to the count, 18,299,324: that is what perf's generic
event is on this processor. `perf list` shows the events perf knows on a
machine. Run without `bench run`, the binary takes
`--profile-args "-e L1-dcache-load-misses"` with a space.

## What Should Reproduce

| Reading                                       | On this rig                                                                                                                                                               | Elsewhere                                                                  |
| --------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| V1 against V0                                 | 46x faster here; 44.1x to 49.3x over twelve runs                                                                                                                          | tens of times faster in an optimized build                                 |
| instructions per call, V0 against V1          | 33.3x in the reports (2,114,884 against 63,591); 33.0x in the join's unit test                                                                                            | tens of times                                                              |
| filter, random against sorted input           | 3.58x slower here; 3.57x to 3.67x over twelve runs; 3.60x in cycles                                                                                                       | slower on random input everywhere, by the core's own misprediction penalty |
| filter, random against branchless             | 5.8x slower here; 5.58x to 5.97x over twelve runs                                                                                                                         | slower everywhere                                                          |
| filter, sorted against branchless             | branchless 1.6x faster here; 1.55x to 1.65x over twelve runs                                                                                                              | either way, depending on the processor                                     |
| branch misses per value, random input         | 0.50                                                                                                                                                                      | about 0.5 on any processor: a coin toss cannot be predicted                |
| branch misses per call, sorted and branchless | 4 and 3 in the reports; 3 to 4 and 1 to 2 in the filter's unit tests over ten runs                                                                                        | a handful                                                                  |
| instructions, random against sorted input     | equal to within one per call                                                                                                                                              | equal: the same code runs                                                  |
| `branches`                                    | `<not supported>`                                                                                                                                                         | counts on x86 processors                                                   |
| `cache-misses`                                | the level-1 data cache's misses; per call of V0, 17,463 in step 3's report and 18,299 and 25,209 in two runs of [Adding an Event](#adding-an-event)'s command             | a different event elsewhere                                                |
| absolute times                                | V0 930.5 and V1 20.4 us per call, 920.4 to 1,003.3 and 20.2 to 21.3 over twelve runs; filter 882.0, 246.6 and 151.7 us, 881.4 to 886.3, 240.9 to 248.1 and 148.3 to 158.9 | will differ                                                                |

The twelve runs are runs of step 1's command on this rig, with the frequency
governor pinned as the rig page's measurement procedure pins it, the reference
and step 1's among them. They describe those runs, not a bound a run has to
meet: the noisiest readings, the branchless filter's median and both joins',
moved 5% to 9% across the twelve with nothing changed, more than any run's own
CV says, and another run can land outside them.

## If It Does Not Match

- **The run fails with `denied: perf stat cannot open the counters as this
user`.** With `kernel.perf_event_paranoid` at 3 or above (some
  distributions default to it, and a locked-down host can be at 4), perf
  refuses to count for a user that is not root. The perf backend checks
  before the measured phase, so the test runs without perf, no `stat.txt` is
  written, and the run exits with status 4 after a report of the request,
  here with `kernel.perf_event_paranoid` at 4, on an x86-64 laptop in the
  project's development container:

  ```
  [FAIL] Profiler 'perf': denied: perf stat cannot open the counters as this user: Access to performance monitoring and observability operations is limited.
  ...
  [profile] --profile perf failed; the run exits with status 4:
  ```

  `bench doctor ./build/bin/ptests/BenchDemo_02_PerfProfiler` reports the
  perf backend's view, and with `--profile perf` added it reports the request
  this page runs on a `Selected request` row as well. On this rig both rows
  read
  `[WARN] perf       perf stat counts this process, but branches:u <not supported> here; those columns stay empty; kernel.perf_event_paranoid=2 limits this user to user-space events`,
  a warning because this core has no `branches:u` event. The clause after it,
  that `perf_event_paranoid` at 2 keeps this user to user-space events, is a
  note that does not make the row a warning, and this page never needs
  kernel-side events. Lower the setting
  (`sudo sysctl -w kernel.perf_event_paranoid=2`), grant `CAP_PERFMON` to the
  binary, or run as root. The examples' counting tests skip with the same
  reason, and say so.

- **`<not supported>` on other lines.** A processor without the event, or a
  virtual machine without a performance monitoring unit. The count stays
  empty and the run is otherwise unaffected; `perf list` says which events
  exist there.
- **Two rows per event, `cpu_atom/...` reading `<not counted>`.** A hybrid
  x86 processor with two kinds of core: perf opens each event on both, and a
  test pinned to a performance core counts on `cpu_core` only. Read the
  `cpu_core` rows.
- **`perf report` says the data size field is 0.** perf record had not
  finished writing: the file was read during the run (see
  [Record Mode](#record-mode)).
- **Different per-call figures.** Check the call count: the totals cover
  `--cycles` times `--repeats` calls, and with `--target-time` the calibrated
  cycle count is the one the `[target-time]` line prints.

## Check Against the Reference

A reference CSV from this rig, a run of step 1's command, ships with the demo,
so you can compare a run of your own against it:

```bash
bench compare src/bench/demo/reference/pi4/02_perf_profiler.csv run1.csv
```

Captured output, for step 1's `run1.csv`:

```
Test                                  Baseline     Candidate       Delta         %   Base CV   Cand CV        Result
--------------------------------  ------------  ------------  ----------  --------  --------  --------  ------------
PerfProfiler.FilterBranchless        150.75900     151.67500    +0.91600     +0.6%      0.5%      0.8%  neutral
PerfProfiler.FilterBranchyRandom     881.35000     882.03700    +0.68700     +0.1%      0.1%      0.1%  neutral
PerfProfiler.FilterBranchySorted     243.15100     246.60600    +3.45500     +1.4%      0.3%      0.3%  neutral
PerfProfiler.JoinV0                  964.56300     930.45700   -34.10600     -3.5%      0.0%      0.1%  neutral
PerfProfiler.JoinV1                   20.61970      20.36600    -0.25370     -1.2%      2.2%      2.0%  neutral

  5 neutral

  Labels compare the median change against the 5.0% threshold.
  They describe the difference between two runs, not a significance test;
  the CV of each run is its own spread, not the spread between the runs.
```

The reference is one of the twelve runs of step 1's command, by the same
binary on this rig, and nothing changed between it and step 1's run: every
row reads `neutral`. V0's median moved most, 3.5% lower in step 1's run than in
the reference, inside the 5% threshold. `Base CV` and `Cand CV` are each run's
spread across its own repeats, 0.0% and 0.1% for V0, far less than the 3.5%
between the two runs. Against the reference, one of the other ten runs drew a
label: its branchless filter's median read 5.4% higher, and its row
`REGRESSION`, with nothing changed. Over the twelve runs of step 1's command,
V0's median ranged from 920.4 to 1,003.3 us per call and V1's from 20.2 to
21.3, 9% and 5%, with nothing changed, while the filter's random case moved
0.6%. What should hold on this rig is the relationships the steps
read: V0 retiring about 33 times V1's instructions per call; the branchy
filter retiring the same instructions on both inputs while mispredicting
about once every two values on random input and a handful of times per call
on sorted input; the branchless filter mispredicting as rarely as the sorted
case. The times and the cache-miss counts move from run to run. The CSVs'
`hostname` column holds `raspberrypi`, the board's host name as the runs
recorded it, and their `gitHash` column reads `unknown`, which the harness
records when `git describe` gives nothing in the folder a run starts in.

## What Keeps This Page True

The demo only measures. What this page reads from the counters is checked by
the examples' own unit tests, in the examples' test binaries, so that the demo
stays the program you would write; each of them fails loudly:

- `JoinInstructionTest.V0RetiresFarMoreThanV1` counts the instructions each
  join version retires per call over ten calls at the demo's 1,000 words,
  through the kernel's perf interface that `perf stat` reads, and fails
  unless V0 retires at least ten times V1's. On this rig it read 33.0 in
  each of ten runs, V0 2,100,708 and V1 63,606 instructions per call (its
  binary counts allocations with an `operator new` of its own, so its counts
  differ a little from the reports'). A `joinV1` given `joinV0`'s body fails
  it, and fails the join's allocation tests too.
- `FilterBranchTest.ConditionalStoreKeepsItsBranch` counts the branchy
  filter's mispredictions per call on random and on sorted input and fails
  unless the random input mispredicts at least a tenth of a branch per value
  and at least ten times as often as the sorted input: it is what keeps the
  conditional store from being simplified into a select. Over ten runs on
  this rig it read 50,013 to 50,207 against 3 to 4.
- `FilterBranchTest.BranchlessFormRemovesTheMisses` counts the branchy and
  the branchless filter on the same random input and fails unless the
  branchy one mispredicts at least ten times as often: 50,026 to 50,172
  against 1 to 2 over the same ten runs. A `filterBranchy` given
  `filterBranchless`'s body fails both filter tests, and a `filterBranchless`
  given a branch fails the second.
- The examples' other unit tests hold both filter versions to the same
  answers as the standard library's `copy_if` at every size.

All of them are registered with `ctest` under the `demo` label, beside the
join example's other tests, so an ordinary test run includes them:

```bash
ctest --test-dir build -L demo
```

On this rig every test of the label passes, or skips saying why. The counting
tests pass. These skip: the jemalloc tests, because
the system's jemalloc is built without profiling; RAPL's energy test, because
RAPL reads Intel's energy registers; and a test that runs a probe under
compute-sanitizer, which this rig does not have.

To run only the counting tests, pin them to one core, so that a hybrid
processor keeps them on the kind of core whose counter they read:

```bash
taskset -c 3 ./build/bin/tests/TestDemoJoin --gtest_filter='JoinInstructionTest.*'
taskset -c 3 ./build/bin/tests/TestDemoFilter --gtest_filter='FilterBranchTest.*'
```

Every test should pass. Where the counter cannot be opened (a container's
default seccomp profile, `perf_event_paranoid` above 2, a processor without
the event), or where it was not on the PMU for the calls it should have
counted (a hybrid processor counts an event on one kind of core only, so an
unpinned run that lands on the other kind reads nothing; a PMU with more
events open than counters takes turns), the counting tests skip and
say why, and CTest reports them as skipped, not passed. The join's test also
skips in a build without optimization, whose ratio is lower. Nothing else
makes them skip: a counter that ran and counted no mispredictions
on random input fails the two filter tests, as a lost branch should. Each
reading carries the share of the thread's time its counter was running, as
`perf stat` does, and a count taken part of the time is scaled and printed
with that share.

The demo's timing tests are not registered: what they measure belongs to the
machine they run on. Run the page's commands and the counting tests on the
rig; a machine that cannot count reports the counting tests skipped.

## See Also

- [Walkthrough 01: basic workflow](01_BASIC_WORKFLOW.md) -- the `join`
  example, measured and compared
- [Walkthrough 03: gperftools](03_GPERF_PROFILER.md) -- which function has
  the time, by sampling
- [Walkthrough 04: cache-friendly data layout](04_CACHE_FRIENDLY.md) -- the
  cache lines a loop fetches from two layouts, with an event added to the five
- [Walkthrough 07: Callgrind](07_CALLGRIND_PROFILER.md) -- exact instruction
  counts, line by line, without hardware counters
- [CPU guide: CPU profiling with perf](../../docs/CPU_GUIDE.md#cpu-profiling-with-perf)
  -- the backend's stat and record modes in the framework's own words
- [Reference rigs](../../docs/rigs/README.md) -- what a rig is, and what
  reproduces on one
