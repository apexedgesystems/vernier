# Demo 06: Thread Scaling and Lock Contention

**Reference rig:** [Raspberry Pi 4](../../docs/rigs/RIG_PI4.md)
**Build:** Release
**Example:** [`join`](../examples/join/inc/Join.hpp), called from several threads at once (see [Shared Workloads](../README.md#5-shared-workloads))

## Overview

A timing taken on one thread says what a call costs when nothing else is
making it. In a program with threads, the same call can cost more: other
threads make it at the same moment, and something they share makes them wait
for each other. `contentionRun()` measures a call while other threads make it
too. This walkthrough starts threads that each join the `join` example's 1,000
words and add the length to one total, first under one lock held for the whole
call, then with nothing shared while they run. On one thread the two cost the
same. On three threads, the version with the lock gets through calls no faster
than one thread does, and the version that shares nothing gets through them
2.8 times as fast as one thread.

## What contentionRun Measures

`perf.contentionRun(worker, label)` is the threaded counterpart of
`throughputLoop()`. For each repeat it starts `--threads` threads, holds them
at a start line until all of them are running, lets each one call `worker`
`--cycles` times, and joins them. It divides the repeat's wall time by every
call the threads made, `--threads` times `--cycles`, and summarizes the
repeats the way the other loops do: a median with its spread, and one CSV row
per test. So the number it prints is the wall time the group needed per call:

- one call's time, when the calls take turns;
- one call's time divided by the number of threads, when no thread waits for
  another.

Multiplied by the thread count, it is the repeat's duration amortized over one
worker's quota, the `--cycles` calls each thread makes. It is not how long a
call took for the thread that made it, and not how long a thread waited: the
harness times each repeat as a whole and nothing inside it. When the calls take
turns, the threads finish one after another, and the repeat lasts until the
last of them is done.

The repeat's clock starts before the threads are created and stops after they
are joined, so each repeat also pays for starting and joining them, and for the
start line itself: see [Which Cores](#which-cores).

**In Vernier:** `PERF_CONTENTION(Suite, Name)` declares the test (it is
GoogleTest's `TEST`, named for what it measures), and `PERF_GUARD(perf)` gives
it the harness. `--threads N` sets how many threads `contentionRun()` starts,
and its CSV row records that number in its `threads` column. Only
`contentionRun()` starts threads: a test in the same binary that measures with
`throughputLoop()` runs on the calling thread alone, and its row records one
thread, whatever `--threads` says. The worker makes one call: `contentionRun()`
supplies the loop, so a worker that loops `perf.cycles()` times itself makes
`--cycles` times too many calls.

**Needs:** a core for each thread and one more (see
[Which Cores](#which-cores)), and a machine held still: the
[rig document](../../docs/rigs/RIG_PI4.md)'s build and governor recipe,
sections 3 and 4. Nothing to install.

## The Example

Both versions join the same 1,000 words with `joinV1`, the reserving join of
[walkthrough 01](01_BASIC_WORKFLOW.md#the-example), and add the length to a
total. They differ in what the threads share while they do it.

The first holds one lock for the whole call:

```cpp
struct SharedTotal {
  std::mutex lock;
  std::size_t value = 0;
};

inline void addUnderCoarseLock(SharedTotal& total, const std::vector<std::string>& parts) {
  std::lock_guard<std::mutex> guard(total.lock);
  total.value += joinV1(parts, SEPARATOR).size();
}
```

The total needs a lock: it is one number that every thread adds to. But the
lock is held while `joinV1` runs, and the join needs none: it reads the words,
which no thread changes, and builds a string of its own. Only the add needs the
lock. While one thread joins, the others wait for it.

The second shares nothing while the threads run:

```cpp
inline std::atomic<std::size_t> finishedThreadsTotal{0};

struct ThreadTotal {
  std::size_t value = 0;

  ThreadTotal() = default;
  ThreadTotal(const ThreadTotal&) = delete;
  ThreadTotal& operator=(const ThreadTotal&) = delete;
  ~ThreadTotal() { finishedThreadsTotal += value; }
};

inline thread_local ThreadTotal threadTotal;

inline void addToThreadTotal(const std::vector<std::string>& parts) {
  threadTotal.value += joinV1(parts, SEPARATOR).size();
}
```

`thread_local` gives each thread its own `threadTotal`, which no other thread
reads or writes, so adding to it needs no lock. It is destroyed when its
thread ends, and the destructor adds it to `finishedThreadsTotal`, once per
thread. `contentionRun()` joins every thread it started before it returns, so
by then every thread's total is in. The threads still share the words they
read, and each call still allocates a string; what they do not share is a total
to write to while they work. A lock held only around the add would also let the
joins run at the same time, and leave one short shared write per call.

Both versions are in
[`06_ThreadScaling_Totals.hpp`](../cpu/06_ThreadScaling_Totals.hpp), which the
demo and its check share. The demo
([`06_ThreadScaling_Demo.cpp`](../cpu/06_ThreadScaling_Demo.cpp)) measures each
in a test of its own, one CSV row each:

```cpp
PERF_CONTENTION(ThreadScaling, CoarseLock) {
  PERF_GUARD(perf);

  const auto PARTS = demo::makeParts(PART_COUNT, PART_SEED);
  SharedTotal total;

  perf.warmup([&] { addUnderCoarseLock(total, PARTS); });
  perf.contentionRun([&] { addUnderCoarseLock(total, PARTS); }, "coarse_lock");
}
```

`ThreadScaling.NoSharing` is the same with `addToThreadTotal(PARTS)` and no
`SharedTotal`. The warm-up (`--warmup`, one call by default) runs on the
test's own thread before any thread starts, and is not timed.

## Step 1: One Thread

```bash
source build/.env     # puts the bench CLI on PATH
taskset -c 2,3 ./build/bin/ptests/BenchDemo_06_ThreadScaling --threads 1 --repeats 10 --csv one.csv
```

Captured output:

```
[==========] Running 2 tests from 1 test suite.
[----------] Global test environment set-up.
[----------] 2 tests from ThreadScaling
[ RUN      ] ThreadScaling.CoarseLock
[ThreadScaling.CoarseLock]  19.582 us/call  CV=2.2%  ~51.1K calls/s  (p10=18.856 p90=19.870 sd=0.431)
[       OK ] ThreadScaling.CoarseLock (1955 ms)
[ RUN      ] ThreadScaling.NoSharing
[ThreadScaling.NoSharing]  19.108 us/call  CV=2.6%  ~52.3K calls/s  (p10=18.645 p90=19.709 sd=0.496)
[       OK ] ThreadScaling.NoSharing (1917 ms)
[----------] 2 tests from ThreadScaling (3873 ms total)

[----------] Global test environment tear-down
[==========] 2 tests from 1 test suite ran. (3873 ms total)
[  PASSED  ] 2 tests.

==========================================================================
Test                       Median (us)     CV%     Calls/s  Status
--------------------------------------------------------------------------
ThreadScaling.CoarseLock        19.582    2.2%       51.1K  OK
ThreadScaling.NoSharing         19.108    2.6%       52.3K  OK
--------------------------------------------------------------------------
2 tests | 2 stable | 0 unstable
```

Both versions take the same time per call: 19.6 us with the lock and 19.1 us
without, a difference of 2.5%, about each run's own spread (CVs of 2.2% and
2.6%). With one thread nobody else wants the lock, and taking and releasing it
costs nothing the timer can see next to a join of 1,000 words. This is what one
call costs alone. Each test took about 1.9 seconds: ten repeats of 10,000 calls,
the default `--cycles`. Of the two cores `taskset -c 2,3` gives the test, one
is for the thread `contentionRun()` starts and one for the test's own thread;
[Which Cores](#which-cores) shows why the second matters.

## Step 2: Three Threads

```bash
taskset -c 0-3 ./build/bin/ptests/BenchDemo_06_ThreadScaling --threads 3 --repeats 10 --csv three.csv
```

Captured output. The harness prints a progress line about every two seconds
while a test measures, and erases it when the test ends; this is what the
terminal shows at the end:

```
[==========] Running 2 tests from 1 test suite.
[----------] Global test environment set-up.
[----------] 2 tests from ThreadScaling
[ RUN      ] ThreadScaling.CoarseLock
[ThreadScaling.CoarseLock]  20.654 us/call  CV=1.7%  ~48.4K calls/s  (p10=20.274 p90=20.995 sd=0.357)
[       OK ] ThreadScaling.CoarseLock (6215 ms)
[ RUN      ] ThreadScaling.NoSharing
[ThreadScaling.NoSharing]  6.728 us/call  CV=2.0%  ~148.6K calls/s  (p10=6.457 p90=6.845 sd=0.137)
[       OK ] ThreadScaling.NoSharing (2008 ms)
[----------] 2 tests from ThreadScaling (8223 ms total)

[----------] Global test environment tear-down
[==========] 2 tests from 1 test suite ran. (8224 ms total)
[  PASSED  ] 2 tests.

==========================================================================
Test                       Median (us)     CV%     Calls/s  Status
--------------------------------------------------------------------------
ThreadScaling.CoarseLock        20.654    1.7%       48.4K  OK
ThreadScaling.NoSharing          6.728    2.0%      148.6K  OK
--------------------------------------------------------------------------
2 tests | 2 stable | 0 unstable
```

With three threads, the version with the lock takes 20.7 us per call, 5% more
than step 1's 19.6: three threads got through calls no faster than one. Only
one of them can be joining at a time, so their calls take turns. Multiplied by
three, 62.0 us is the repeat's duration amortized over one thread's 10,000
calls; it is not how long any one of those calls took, which the harness does
not measure.

The version that shares nothing takes 6.7 us per call, 3.1 times less than the
lock's: the three threads joined at the same time. Multiplied by three,
20.2 us is its repeat amortized the same way: three threads making 10,000 calls
each took 6% longer to finish than one thread took for its 10,000 in step 1,
so together they got through calls a little less than three times as fast as
one.

The lock's test ran for 6.2 seconds and the other for 2.0: both made three
threads times 10,000 calls per repeat, one taking turns and the other not.

## Step 3: Read the Thread Count in the CSV

The two files hold the same test names; what tells their rows apart is how the
measurement was taken. Five of the columns:

```bash
cut -d, -f1,2,5,10,19 one.csv three.csv
```

```
test,cycles,threads,wallMedian,wallCV
ThreadScaling.CoarseLock,10000,1,19.5823,0.0221649
ThreadScaling.NoSharing,10000,1,19.1083,0.0258478
test,cycles,threads,wallMedian,wallCV
ThreadScaling.CoarseLock,10000,3,20.6537,0.0172846
ThreadScaling.NoSharing,10000,3,6.72764,0.0204278
```

Each row records the thread count its test ran with: `threads` is 1 in
`one.csv` and 3 in `three.csv`, for both tests. `cycles` is the calls each
thread made per repeat, not their total. `wallMedian` and `wallCV` are the
median and its spread as the console printed them, the CV as a fraction.

## Step 4: Compare the Two Runs

```bash
bench compare one.csv three.csv
```

Captured output; the CLI prints the header in bold and the labels in colour,
which is not reproduced here:

```

Test                          Baseline     Candidate       Delta         %   Base CV   Cand CV        Result
------------------------  ------------  ------------  ----------  --------  --------  --------  ------------
ThreadScaling.CoarseLock      19.58230      20.65370    +1.07140     +5.5%      2.2%      1.7%  REGRESSION
ThreadScaling.NoSharing       19.10830       6.72764   -12.38066    -64.8%      2.6%      2.0%  IMPROVEMENT

  1 regression(s)  1 improvement(s)  0 neutral

  Labels compare the median change against the 5.0% threshold.
  They describe the difference between two runs, not a significance test;
  the CV of each run is its own spread, not the spread between the runs.
```

`bench compare` puts rows with the same test name side by side and labels
each median change against the 5% threshold. It does not read `threads`: that
the two runs differ in their thread count, and in the cores they were given,
is something you know. Read that way, the labels say what three threads did to
each version: the lock's time per call went up 5.5%, past the threshold, and
its row reads `REGRESSION`; the other's fell 64.8%, and its row reads
`IMPROVEMENT`. The code is the same in both files.

## Which Cores

Step 1 gave its one thread two cores, and step 2 its three threads four: a
core for each thread, and one for the thread that runs the test.
`contentionRun()` holds its threads at a start line until the last one has
started. They wait there by spinning, and the thread that started them spins
too, until it sees the last one arrive and lets them go. A spinning thread
does not give up its core, so when there are more threads than cores, the one
still to arrive cannot run until the scheduler takes a core away from one that
is spinning; on this rig those waits lasted whole ticks of the scheduler's
clock, which ticks every 4 ms. Both commands below make one call per thread,
so a repeat is little more than that start:

```bash
taskset -c 0-3 ./build/bin/ptests/BenchDemo_06_ThreadScaling --threads 3 --cycles 1 --repeats 40
taskset -c 0-3 ./build/bin/ptests/BenchDemo_06_ThreadScaling --threads 4 --cycles 1 --repeats 40
```

Their result lines, with the other lines of each run cut (among them the
harness's variance hint before each result). The first command's:

```
...
[ThreadScaling.CoarseLock]  66.085 us/call  CV=26.6%  ~15.1K calls/s  (p10=64.688 p90=73.220 sd=18.781) [UNSTABLE]
...
[ThreadScaling.NoSharing]  52.381 us/call  CV=343.8%  ~19.1K calls/s  (p10=50.963 p90=56.285 sd=419.589) [UNSTABLE]
...
```

The second's:

```
...
[ThreadScaling.CoarseLock]  1999.587 us/call  CV=12.5%  ~500 calls/s  (p10=1996.921 p90=2002.584 sd=244.799) [UNSTABLE]
...
[ThreadScaling.NoSharing]  1980.349 us/call  CV=29.9%  ~505 calls/s  (p10=1009.552 p90=1998.221 sd=476.593) [UNSTABLE]
...
```

With three threads on the four cores, a repeat took 198 us with the lock and
157 us without at the median: the result lines' 66.1 and 52.4 us per call,
times three calls. With four threads on the same four cores, it took 8.0 and
7.9 ms at the median, 1999.6 and 1980.3 us per call times four: two ticks.
Some of the no-sharing test's repeats waited one tick instead: its `p10` is
4.0 ms. Repeats this short are uneven, and the harness marks all four results
`[UNSTABLE]`, for CVs of 12.5% to 343.8%; the largest belongs to three threads
with a core to spare, where a few repeats waited far longer than the median
(its `sd` is eight times its median). Here the unevenness is what is being
shown. One thread needs the spare core as well: the same one-call command with
`--threads 1` took 72 and 74 us per repeat on cores 2 and 3, and 8.0 ms on
core 3 alone.

The wait comes at the start of every repeat, so its weight depends on how long
the repeat is. Next to step 2's repeats, 620 ms with the lock and 202 ms
without, 8 ms is 1% and 4%.

## What Should Reproduce

| Reading                                                   | On this rig                                                              | Elsewhere                                                                                                                   |
| --------------------------------------------------------- | ------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------- |
| one thread: the lock's time per call over no sharing's    | 1.02x here; 0.99x to 1.03x over eleven runs: equal                       | equal                                                                                                                       |
| three threads, the lock: time per call                    | 20.6 to 21.8 us over twelve runs, against 18.7 to 19.7 us for one thread | no lower than one thread's                                                                                                  |
| three threads: the lock's time per call over no sharing's | 3.1x here; 3.04x to 3.20x over twelve runs                               | near the thread count, with a core for each thread and one more                                                             |
| a repeat of one call per thread                           | 198 and 157 us with a core to spare; 8.0 and 7.9 ms without              | without a spare core, a wait that depends on the kernel's scheduler; whole ticks are this Pi's observation, not a guarantee |
| absolute times                                            | 19.6 and 19.1 us per call in step 1, 20.7 and 6.7 us in step 2           | will differ                                                                                                                 |

The ranges cover eleven runs of step 1's command and twelve of step 2's on this
rig, the two commands alternating, with the reference and this page's steps 1
and 2 among them. They describe those runs; they are not a bound a run
has to meet, and another run of the same command can land outside them.

## If It Does Not Match

- **Every thread on one core.** Pinned to one core, three threads take turns
  whatever the code does:

  ```bash
  taskset -c 3 ./build/bin/ptests/BenchDemo_06_ThreadScaling --threads 3 --repeats 10
  ```

  ```
  [==========] Running 2 tests from 1 test suite.
  [----------] Global test environment set-up.
  [----------] 2 tests from ThreadScaling
  [ RUN      ] ThreadScaling.CoarseLock
  [ThreadScaling.CoarseLock]  20.248 us/call  CV=1.6%  ~49.4K calls/s  (p10=19.858 p90=20.527 sd=0.331)
  [       OK ] ThreadScaling.CoarseLock (6077 ms)
  [ RUN      ] ThreadScaling.NoSharing
  [ThreadScaling.NoSharing]  21.011 us/call  CV=2.2%  ~47.6K calls/s  (p10=20.486 p90=21.848 sd=0.458)
  [       OK ] ThreadScaling.NoSharing (6317 ms)
  [----------] 2 tests from ThreadScaling (12394 ms total)

  [----------] Global test environment tear-down
  [==========] 2 tests from 1 test suite ran. (12395 ms total)
  [  PASSED  ] 2 tests.

  ==========================================================================
  Test                       Median (us)     CV%     Calls/s  Status
  --------------------------------------------------------------------------
  ThreadScaling.CoarseLock        20.248    1.6%       49.4K  OK
  ThreadScaling.NoSharing         21.011    2.2%       47.6K  OK
  --------------------------------------------------------------------------
  2 tests | 2 stable | 0 unstable
  ```

  Both versions take a little more than one call's time per call, 20.2 and
  21.0 us against step 1's 19.6 and 19.1: the version that shares nothing gains
  nothing, because nothing runs at the same time. Give each thread a core, and
  the test's own thread one more.

- **One thread reads slower than in step 1.** The test's thread and the thread
  it started share a core. Step 1's command pinned to core 3 alone read 19.8 to
  21.5 us per call over five runs, 20.8 us on average; on cores 2 and 3 it read
  18.7 to 19.7 us over eleven runs, 19.1 us on average. The difference, 1.6 us
  per call, is more than the 8 ms wait at the start of each repeat
  ([Which Cores](#which-cores)), 0.8 us per call, accounts for. Use two cores,
  as step 1 does.
- **CV above a few percent.** The governor is not pinned to `performance`, the
  test is not pinned to its cores, or something else is running. The rig
  document's measurement section has the governor recipe, and
  `vcgencmd get_throttled` should read `0x0` before and after.
- **The time per call reads `--cycles` times too high.** The worker loops
  `perf.cycles()` times itself; `contentionRun()` already calls it that many
  times on each thread.

## Check Against the Reference

A reference CSV from this rig ships with the demo:

```bash
bench compare src/bench/demo/reference/pi4/06_thread_scaling.csv three.csv
```

Captured output, for step 2's `three.csv`:

```

Test                          Baseline     Candidate       Delta         %   Base CV   Cand CV        Result
------------------------  ------------  ------------  ----------  --------  --------  --------  ------------
ThreadScaling.CoarseLock      20.95460      20.65370    -0.30090     -1.4%      1.9%      1.7%  neutral
ThreadScaling.NoSharing        6.84180       6.72764    -0.11416     -1.7%      1.1%      2.0%  neutral

  2 neutral

  Labels compare the median change against the 5.0% threshold.
  They describe the difference between two runs, not a significance test;
  the CV of each run is its own spread, not the spread between the runs.
```

The reference is a run of step 2's command by the same binary on this board.
Nothing changed between the two runs, and both rows read `neutral`: the lock's
median moved 1.4% and the other's 1.7%, both downward. The CSVs' `hostname`
column records the host name the writing process saw: this reference and
`three.csv` both record the board's, `raspberrypi`. As the note under the table
says, a label compares two runs' medians; it is not a significance test, and
`Base CV` and `Cand CV` are each run's own spread, which says nothing about the
spread between runs. Over the twelve runs of step 2's command, the lock's
median ranged from 20.6 to 21.8 us, 6.0%, and the other version's from 6.52 to
6.86 us, 5.3%, with nothing changed: more than the 5% threshold, although the
other eleven runs each stayed within it of the reference, between 4.8% below
and 4.1% above. Read the medians and their ratio, not the label.

## What Keeps This Page True

- `ThreadScalingTotalsTest`, a test program of its own beside the demo
  ([`06_ThreadScaling_uTest.cpp`](../cpu/utst/06_ThreadScaling_uTest.cpp),
  built as `TestDemoThreadScaling`), runs each version through
  `contentionRun()` as the demo does, with four threads, 25 calls per thread
  and three repeats, and fails unless the total holds every call's joined
  length: the shared total, and the per-thread totals handed over by the time
  `contentionRun()` returns. Without the hand-over, or with one total for
  every thread instead of one each, it fails. It counts, so a busy machine
  does not change its answer, and it is registered with `ctest` under the
  `demo` label.
- The example's unit tests hold `joinV1` to `joinV0`'s answers and
  `joinedSize()` to both, under the same label.

An ordinary test run includes them:

```bash
ctest --test-dir build -L demo
```

On this rig the label selects 161 tests: 157 pass and four skip, each saying
why: the two jemalloc checks, because the jemalloc loaded is built without
profiling; the RAPL check, which needs an Intel CPU; and the Compute Sanitizer
helper's run under the tool, which is not on `PATH`. `ThreadScalingTotalsTest`
and the join example's tests pass.

The demo's two timing tests are not registered: what they measure belongs to
the machine they run on; run them on the rig with the page's commands.

## See Also

- [Walkthrough 01: basic workflow](01_BASIC_WORKFLOW.md) -- the same `join`,
  measured on one thread and compared
- [Walkthrough 16: off-CPU profiling](16_OFFCPU_PROFILER.md) -- where threads
  wait, when they wait
- [Walkthrough 20: Helgrind](20_HELGRIND_PROFILER.md) -- data races, the
  mistake that removing a lock without removing the sharing makes
- [Reference rigs](../../docs/rigs/README.md) -- what a rig is, and what
  reproduces on one
- [Demos README](../README.md) -- every demo, and the contract each
  walkthrough meets
