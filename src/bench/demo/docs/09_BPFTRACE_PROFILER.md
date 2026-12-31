# Demo 09: bpftrace

**Reference rig:** [Raspberry Pi 4](../../docs/rigs/RIG_PI4.md)
**Build:** Release
**Example:** the [`join`](../examples/join/inc/Join.hpp) example's words (see [Shared Workloads](../README.md#5-shared-workloads)), written out as lines and joined by threads, in a workload private to the demo
**Tools:** bpftrace 0.23.2

## Overview

A timer says how long a call takes. It does not say what the kernel did for
the call meanwhile: how many system calls it made and how long each took, or
how often one of its threads slept until another woke it. bpftrace answers
that kind of question with a short script of probes that run in the kernel.
This walkthrough runs two of the scripts Vernier ships against two pairs of
tests, then a script of your own. Writing the `join` example's 1,000 words as
lines, one `write()` per line, takes about 1,000 times as long per call on
this rig as writing them all with one `write()`, and `write_latency.bt` shows
why: 1,000 system calls per call against one, each as quick as the other.
Three threads that hold one lock for a whole join wake each other about five
times in every six calls, which `wakeup_latency.bt` records, and threads that
share nothing almost never do. A script of your own, a few lines long, then
tells the two write versions apart by the size of each write.

## What is bpftrace?

bpftrace is a tracing language for Linux. A script names probes, places in the
kernel or in a program where something happens, and gives each one an action:
a few statements that run every time the probe fires. This page uses the
kernel's tracepoints: `syscalls:sys_enter_write` fires when a thread enters
`write()` and `syscalls:sys_exit_write` when it returns, `sched:sched_waking`
when a thread asks for another to be woken, `sched:sched_switch` when a CPU
switches from one thread to another. The actions record into maps, such as a
count, a histogram, or a timestamp kept for a later probe to read, and
bpftrace prints the maps when it ends. It compiles the script into BPF
programs, which the kernel checks and attaches; the traced program is neither
changed nor restarted.

- **Best for:** what the kernel did for a program, and how long it took:
  system calls, wakeups, switches between threads, moves between CPUs.
- **Overhead:** paid per event, by the thread that fires the probe, and it
  depends on the script. On this rig a `write()` traced by
  `write_latency.bt` cost about 1.6 us more than an untraced one, and one
  traced by step 6's one-probe script about 0.3 us more
  ([Step 3](#step-3-read-the-report)); a probe that seldom fires costs
  nothing a timer can see.
- **Not for:** where a function spends its CPU time (perf, gperftools and
  callgrind, walkthroughs [02](02_PERF_PROFILER.md),
  [03](03_GPERF_PROFILER.md) and [07](07_CALLGRIND_PROFILER.md)), heap
  ([14](14_MASSIF_PROFILER.md), [21](21_HEAPTRACK_PROFILER.md)) or memory
  errors ([15](15_MEMCHECK_PROFILER.md)). Where threads block, with their
  stacks, is the off-CPU backend's ([16](16_OFFCPU_PROFILER.md)).

**In Vernier:** `--profile bpftrace` runs one bpftrace per selected script
around each test that has the profiler guard, `PERF_GUARD(perf)`, as all four
of this demo's tests do. `--bpf` selects the scripts, comma-separated;
without it, `write_latency` and `fsync_latency` run. For each script, the
backend writes a copy into the test's capture folder, `<Suite.Case>.bpf/`
under `--profile-output-dir` (under the working directory when that is not
given), with `{{PID}}` replaced by the benchmark's process id and a short
program appended, the capture window, and starts bpftrace on the copy. The
test's warm-up has run by then. The measured repeats start only once every
tracer has printed `bpftrace armed <pid> <tid>`, which shows that its probes
are attached and that it sees the benchmark's threads; after them, each
tracer prints `bpftrace disarmed <pid> <tid>`, is stopped with SIGINT, and
prints its maps. The capture folder holds three files per script, named after
the script's file: `<name>.tmp.bt`, the copy bpftrace ran; `<name>.out.text`,
what it printed; and `<name>.err.txt`, its errors. A clean capture prints
nothing on the console. A capture that is not prints a `[bpftrace]` line
saying why ([If It Does Not Match](#if-it-does-not-match)).
[BPF_SCRIPTS.md](../../docs/BPF_SCRIPTS.md) has the appended program, what its
two lines prove and what they do not, and the rules for names and paths.

**Needs:** bpftrace, which the rig document's
[one-time setup](../../docs/rigs/RIG_PI4.md#2-one-time-setup) installs, and
root: bpftrace refuses every other user. Run the benchmark as root, or set
`BENCH_SUDO=1`, and the backend runs bpftrace, and the `kill` that stops it,
through `sudo -n`; the test itself and its files stay yours. A sudoers grant
must then allow `bpftrace` with the run's script arguments and `kill` with
`-2`, `-15` and `-9`. This rig's user may run anything through `sudo -n`
(`(ALL) NOPASSWD: ALL`), so this page shows the opt-in working, not a grant
scoped to those two programs. The binary's `--profile-check` says whether a
request can run:

```bash
BENCH_SUDO=1 ./build/bin/ptests/BenchDemo_09_BpftraceProfiler --profile bpftrace --bpf write_latency --profile-check
```

Captured output, the row for this request; the check first reports the build
and every backend's default mode, cut here as `...`:

```
...
  Selected request: --profile bpftrace --bpf write_latency
  [OK]   bpftrace   write_latency: a probe copy with a 5 s self-exit stayed running for 1000 ms through sudo -n (BENCH_SUDO=1) and stopped on SIGINT through sudo -n kill (probe with /usr/bin/bpftrace); not checked: the grant for the run's own command (/usr/bin/bpftrace -q -B none <capture folder>/write_latency.tmp.bt), SIGTERM and SIGKILL through sudo, and the run's capture
...
```

The check ran a copy of the script through `sudo -n` until it had attached, a
second at least, and stopped it. Its copy lives in a temporary directory, so it could not try the run's own
command, which names the capture folder: with a grant scoped to fixed
arguments, the run's start shows whether the grant allows that command.

## The Example

The writes come first. Both versions write the same text to `/dev/null`: the
`join` example's 1,000 words (`makeParts(1000, 42)`, words of 3 to 10
letters), each followed by a newline, 7,490 bytes in all. One writes it the
way a logger that writes out every line as it comes does, one `write()` per
line:

```cpp
inline std::size_t writeEachLine(int fd, const std::vector<std::string>& lines) {
  std::size_t written = 0;
  for (const std::string& line : lines) {
    const ssize_t RESULT = ::write(fd, line.data(), line.size());
    written += RESULT > 0 ? static_cast<std::size_t>(RESULT) : 0;
  }
  return written;
}
```

The other writes the lines end to end, `joinV1(words, '\n')`, with one
`write()`:

```cpp
inline std::size_t writeBatched(int fd, const std::string& text) {
  const ssize_t RESULT = ::write(fd, text.data(), text.size());
  return RESULT > 0 ? static_cast<std::size_t>(RESULT) : 0;
}
```

They write the same bytes; they differ in how many system calls they make for
them, 1,000 against one.

The threads come second, in the shape [walkthrough 06](06_THREAD_SCALING.md)
times: each call joins the 1,000 words with `joinV1` and adds the length to a
total. `addUnderCoarseLock()` holds one mutex for the whole call, so the joins
take turns, and a thread that finds the mutex held sleeps until the thread
that holds it wakes it. `addToThreadTotal()` adds to a `thread_local` total
that its thread hands over once, when it ends, so the threads share nothing
while they run. Both are in
[`09_BpftraceProfiler_Workload.hpp`](../cpu/09_BpftraceProfiler_Workload.hpp),
with the two write versions.

The demo, [`09_BpftraceProfiler_Demo.cpp`](../cpu/09_BpftraceProfiler_Demo.cpp),
measures each version in a test of its own, one CSV row each:

```cpp
PERF_IO(BpftraceProfiler, WritePerLine) {
  PERF_GUARD(perf);

  const auto LINES = demoLines();
  const int FD = ::open("/dev/null", O_WRONLY | O_CLOEXEC);
  ASSERT_GE(FD, 0) << "cannot open /dev/null";

  perf.warmup([&] { writeEachLine(FD, LINES); });
  perf.throughputLoop([&] { writeEachLine(FD, LINES); }, "write_per_line");
  ::close(FD);
}
```

`demoLines()` is the 1,000 lines. `BpftraceProfiler.WriteBatched` is the same
with `textOf(demoLines())`, the lines end to end, and `writeBatched()`.
`BpftraceProfiler.CoarseLock` and `BpftraceProfiler.NoSharing` call their
version through `contentionRun()`, which starts `--threads` threads and has
each make `--cycles` calls per repeat; walkthrough 06 explains what its time
per call means. `PERF_IO` and `PERF_CONTENTION` are GoogleTest's `TEST`, named
for what the test measures. Nothing in the demo mentions bpftrace:
`--profile bpftrace` on the command line is all it takes.

## Step 1: Measure

```bash
source build/.env     # puts the bench CLI on PATH
taskset -c 3 ./build/bin/ptests/BenchDemo_09_BpftraceProfiler \
  --gtest_filter='BpftraceProfiler.Write*' --target-time 50ms --repeats 10 --csv writes.csv
```

Run it as the rig document's
[measurement section](../../docs/rigs/RIG_PI4.md#4-running-a-measurement)
says, governor and all. Captured output:

```
Note: Google Test filter = BpftraceProfiler.Write*
[==========] Running 2 tests from 1 test suite.
[----------] Global test environment set-up.
[----------] 2 tests from BpftraceProfiler
[ RUN      ] BpftraceProfiler.WritePerLine
[target-time] 50.000 ms -> cycles=92 (calibrated 539.7735 us/call, batch of 4)
[BpftraceProfiler.WritePerLine]  531.959 us/call  CV=0.6%  ~1.9K calls/s  (p10=531.307 p90=538.064 sd=3.258)
[       OK ] BpftraceProfiler.WritePerLine (508 ms)
[ RUN      ] BpftraceProfiler.WriteBatched
[target-time] 50.000 ms -> cycles=95030 (calibrated 0.5261 us/call, batch of 2048)
[BpftraceProfiler.WriteBatched]  0.538 us/call  CV=0.0%  ~1.9M calls/s  (p10=0.538 p90=0.538 sd=0.000)
[       OK ] BpftraceProfiler.WriteBatched (513 ms)
[----------] 2 tests from BpftraceProfiler (1022 ms total)

[----------] Global test environment tear-down
[==========] 2 tests from 1 test suite ran. (1022 ms total)
[  PASSED  ] 2 tests.

===============================================================================
Test                            Median (us)     CV%     Calls/s  Status
-------------------------------------------------------------------------------
BpftraceProfiler.WritePerLine       531.959    0.6%        1.9K  OK
BpftraceProfiler.WriteBatched         0.538    0.0%        1.9M  OK
-------------------------------------------------------------------------------
2 tests | 2 stable | 0 unstable
```

The per-line version took 532.0 us per call and the batched one 0.538 us: 989
times as long, for the same 7,490 bytes. One `write()` of the whole text costs
about what one `write()` of a line does: the cost is the system call, entering
the kernel and leaving it, not the bytes, which `/dev/null` takes without
copying. `--target-time 50ms` sized the repeats from a calibration, as the
`[target-time]` lines show: 92 calls per repeat of the per-line version and
95,030 of the batched one, with CVs of 0.6% and 0.0%.

Over twelve runs of this command, the per-line median ranged from 531.2 to
549.0 us, the batched one from 0.533 to 0.559 us, and their ratio from 981 to
1,014. Those ranges describe those runs; they are not a bound a run has to
meet, and another run can land outside them.

The threads need cores of their own: three threads, and one more for the
test's own thread ([walkthrough 06](06_THREAD_SCALING.md#which-cores) says
why):

```bash
taskset -c 0-3 ./build/bin/ptests/BenchDemo_09_BpftraceProfiler \
  --gtest_filter='BpftraceProfiler.CoarseLock:BpftraceProfiler.NoSharing' --threads 3 \
  --target-time 50ms --repeats 10 --csv threads.csv
```

Captured output:

```
Note: Google Test filter = BpftraceProfiler.CoarseLock:BpftraceProfiler.NoSharing
[==========] Running 2 tests from 1 test suite.
[----------] Global test environment set-up.
[----------] 2 tests from BpftraceProfiler
[ RUN      ] BpftraceProfiler.CoarseLock
[target-time] 50.000 ms -> cycles=1658 (calibrated 30.1459 us/call, batch of 64)
[BpftraceProfiler.CoarseLock]  20.242 us/call  CV=2.0%  ~49.4K calls/s  (p10=20.079 p90=20.571 sd=0.398)
[       OK ] BpftraceProfiler.CoarseLock (1028 ms)
[ RUN      ] BpftraceProfiler.NoSharing
[target-time] 50.000 ms -> cycles=2529 (calibrated 19.7667 us/call, batch of 64)
[BpftraceProfiler.NoSharing]  6.573 us/call  CV=2.3%  ~152.1K calls/s  (p10=6.470 p90=6.838 sd=0.154)
[       OK ] BpftraceProfiler.NoSharing (504 ms)
[----------] 2 tests from BpftraceProfiler (1533 ms total)

[----------] Global test environment tear-down
[==========] 2 tests from 1 test suite ran. (1533 ms total)
[  PASSED  ] 2 tests.

=============================================================================
Test                          Median (us)     CV%     Calls/s  Status
-----------------------------------------------------------------------------
BpftraceProfiler.CoarseLock        20.242    2.0%       49.4K  OK
BpftraceProfiler.NoSharing          6.573    2.3%      152.1K  OK
-----------------------------------------------------------------------------
2 tests | 2 stable | 0 unstable
```

On three threads, the version with the lock took 20.2 us per call and the one
that shares nothing 6.6 us: 3.1 times as long, and 2.89 to 3.15 times over
twelve runs of this command. Walkthrough 06 reads these numbers. Here they are
what step 5 traces: under the lock the threads take turns, and a thread that
finds the lock held sleeps until the holder wakes it.

## Step 2: Trace the Writes

```bash
BENCH_SUDO=1 bench run ./build/bin/ptests/BenchDemo_09_BpftraceProfiler --profile bpftrace \
  --profile-output-dir bpf-writes --taskset 3 --cycles 20 --repeats 2 \
  -- --bpf write_latency --gtest_filter=BpftraceProfiler.WritePerLine
```

`--cycles 20 --repeats 2` fixes the measured calls at 40, so the report can be
checked against them: 40 calls of 1,000 lines are 40,000 `write()` calls. It
also keeps the traced run short. Captured output:

```
Running: taskset -c 3 ./build/bin/ptests/BenchDemo_09_BpftraceProfiler --cycles 20 --repeats 2 --profile bpftrace --profile-output-dir bpf-writes --bpf write_latency --gtest_filter=BpftraceProfiler.WritePerLine
Note: Google Test filter = BpftraceProfiler.WritePerLine
[==========] Running 1 test from 1 test suite.
[----------] Global test environment set-up.
[----------] 1 test from BpftraceProfiler
[ RUN      ] BpftraceProfiler.WritePerLine
[BpftraceProfiler.WritePerLine]  2141.304 us/call  CV=0.1%  ~467 calls/s  (p10=2139.518 p90=2143.090 sd=2.233)
[       OK ] BpftraceProfiler.WritePerLine (2491 ms)
[----------] 1 test from BpftraceProfiler (2491 ms total)

[----------] Global test environment tear-down
[==========] 1 test from 1 test suite ran. (2491 ms total)
[  PASSED  ] 1 test.
```

`bench run` printed the command it ran: `--taskset 3` became `taskset -c 3` in
front, and its other options and those after `--` went to the binary. The test
passed, and the backend printed nothing else: the capture was clean. The
traced calls took 2,141.3 us each, against step 1's 532.0 us untraced; step 3
says what the difference is. The test's files are in a capture folder named
after it, under `bpf-writes/`:

```bash
ls bpf-writes/BpftraceProfiler.WritePerLine.bpf
```

```
write_latency.err.txt
write_latency.out.text
write_latency.tmp.bt
```

`write_latency.tmp.bt` is the copy bpftrace ran: the bundled script with the
process id in place of `{{PID}}`, then the capture window.

```bash
cat bpf-writes/BpftraceProfiler.WritePerLine.bpf/write_latency.tmp.bt
```

Captured output, with the script's opening comment cut to `...`:

```
...
tracepoint:syscalls:sys_enter_write /pid == 192861/ {
  @start[tid] = nsecs;
}

tracepoint:syscalls:sys_exit_write /@start[tid]/ {
  @write_latency_us = hist((nsecs - @start[tid]) / 1000);
  delete(@start[tid]);
}

tracepoint:sched:sched_process_exit /tid == 192861/ {
  exit();
}

// Added by Vernier: the capture window (BPF_SCRIPTS.md). The measured
// repeats run between its arm line and its stop line.
tracepoint:sched:sched_switch {
  if (pid == 192861 && (args->prev_state == 1 || args->prev_state == 2)) {
    if (tid == 192875 && comm == "vernier-arm") {
      if (@vernier_window == 0) {
        @vernier_window = 1;
        printf("bpftrace armed %d %d\n", pid, tid);
      }
    } else if (tid == 192861 && comm == "vernier-stop") {
      if (@vernier_window == 1) {
        @vernier_window = 2;
        printf("bpftrace disarmed %d %d\n", pid, tid);
        clear(@vernier_window);
      }
    }
  }
}
```

The first probe fires when a thread of process 192861 enters `write()` and
keeps the time under the thread's id, `tid`; the second fires when that thread
returns from it, adds the time the call took to a histogram of microseconds,
`@write_latency_us`, and drops the kept time. The third ends the trace if the
process's main thread exits first, whose thread id is the process id. The
window's program arms when thread 192875, which the backend started under the
name `vernier-arm`, goes to sleep, and closes when the main thread, which takes
the name `vernier-stop` after the measured repeats, does.

## Step 3: Read the Report

```bash
cat bpf-writes/BpftraceProfiler.WritePerLine.bpf/write_latency.out.text
```

```
bpftrace armed 192861 192875
bpftrace disarmed 192861 192861




@write_latency_us:
[0]                39970 |@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@|
[1]                   20 |                                                    |
[2, 4)                 1 |                                                    |
[4, 8)                 6 |                                                    |
[8, 16)                2 |                                                    |
[16, 32)               0 |                                                    |
[32, 64)               1 |                                                    |
```

The first two lines are the capture window's. `bpftrace armed 192861 192875`:
the tracer saw thread 192875 of process 192861, the one the backend started
to arm it, go to sleep, and the measured repeats started only then.
`bpftrace disarmed 192861 192861`: after them, it saw the thread that ran the
test, the main thread, whose id is the process's. Both name the threads the
copy binds, so this report is this run's. Then come a few empty lines of
bpftrace's own and the maps it printed when it stopped.

`@write_latency_us` counts each `write()` the process made while traced, in
buckets of microseconds: `[0]` for under one, `[1]` for one to two, `[2, 4)`
for two up to four, and so on, each bucket twice as wide as the one before.
The counts add up to 40,000: the 40 measured calls' 1,000 lines each, every
one of them traced, and no other `write()` in that time. 39,970 took under a
microsecond in the kernel, 20 one to two, and 10 from 2 to 64.

What not to conclude:

- **That tracing is free.** The traced calls took 2,141.3 us, against 532.0
  us untraced in step 1: about 1.6 us more per `write()`, the price of two
  probes, a map entry kept and deleted and a histogram update around each one.
  Time with the profiler off, as step 1 does, and use the trace to count and
  to see where the time goes.
- **That a `write()` takes under a microsecond in your program.** These write
  to `/dev/null`, which takes the bytes without copying them; a write to a
  file, a pipe or a terminal does work these do not.
- **That the count is always the measured calls' exactly.** The tracer counts
  every `write()` the process makes between its start and its stop. This run
  wrote its output to a file, where the harness's result line waits in a
  buffer until the test ends. Run in a terminal, the same command counts one
  more: the harness prints the result line before it stops the tracer. On
  this rig, the command run on a terminal counted 40,001.

## Step 4: Confirm the Fix

```bash
BENCH_SUDO=1 bench run ./build/bin/ptests/BenchDemo_09_BpftraceProfiler --profile bpftrace \
  --profile-output-dir bpf-writes --taskset 3 --cycles 20 --repeats 2 \
  -- --bpf write_latency --gtest_filter=BpftraceProfiler.WriteBatched
cat bpf-writes/BpftraceProfiler.WriteBatched.bpf/write_latency.out.text
```

Captured output of the run:

```
Running: taskset -c 3 ./build/bin/ptests/BenchDemo_09_BpftraceProfiler --cycles 20 --repeats 2 --profile bpftrace --profile-output-dir bpf-writes --bpf write_latency --gtest_filter=BpftraceProfiler.WriteBatched
Note: Google Test filter = BpftraceProfiler.WriteBatched
[==========] Running 1 test from 1 test suite.
[----------] Global test environment set-up.
[----------] 1 test from BpftraceProfiler
[ RUN      ] BpftraceProfiler.WriteBatched
[BpftraceProfiler.WriteBatched]  2.411 us/call  CV=15.2%  ~414.8K calls/s  (p10=2.118 p90=2.704 sd=0.366) [UNSTABLE]
[       OK ] BpftraceProfiler.WriteBatched (2472 ms)
[----------] 1 test from BpftraceProfiler (2472 ms total)

[----------] Global test environment tear-down
[==========] 1 test from 1 test suite ran. (2472 ms total)
[  PASSED  ] 1 test.
```

and of the report:

```
bpftrace armed 192902 192917
bpftrace disarmed 192902 192902




@write_latency_us:
[0]                   39 |@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@|
[1]                    0 |                                                    |
[2, 4)                 0 |                                                    |
[4, 8)                 1 |@                                                   |
```

The batched version made 40 `write()` calls in its 40 calls, one each, where
the per-line version made 40,000 for the same bytes. Each took about as long
in the kernel as a per-line write: 39 under a microsecond, one 4 to 8 us. That
is the whole of what step 1 measured: one version pays for 1,000 system calls
per call, the other for one. The traced time per call, 2.411 us, is marked
`[UNSTABLE]`: 20 calls of about 2 us make repeats of about 50 us, too short for
a steady median, and the per-call time of this version is step 1's to give.

## Step 5: Wakeups Under a Lock

```bash
BENCH_SUDO=1 bench run ./build/bin/ptests/BenchDemo_09_BpftraceProfiler --profile bpftrace \
  --profile-output-dir bpf-wakeups --taskset 0-3 --cycles 200 --repeats 3 \
  -- --bpf wakeup_latency --threads 3 \
  --gtest_filter='BpftraceProfiler.CoarseLock:BpftraceProfiler.NoSharing'
cat bpf-wakeups/BpftraceProfiler.CoarseLock.bpf/wakeup_latency.out.text
cat bpf-wakeups/BpftraceProfiler.NoSharing.bpf/wakeup_latency.out.text
```

Captured output of the run:

```
Running: taskset -c 0-3 ./build/bin/ptests/BenchDemo_09_BpftraceProfiler --cycles 200 --repeats 3 --profile bpftrace --profile-output-dir bpf-wakeups --bpf wakeup_latency --threads 3 --gtest_filter=BpftraceProfiler.CoarseLock:BpftraceProfiler.NoSharing
Note: Google Test filter = BpftraceProfiler.CoarseLock:BpftraceProfiler.NoSharing
[==========] Running 2 tests from 1 test suite.
[----------] Global test environment set-up.
[----------] 2 tests from BpftraceProfiler
[ RUN      ] BpftraceProfiler.CoarseLock
[BpftraceProfiler.CoarseLock]  22.108 us/call  CV=3.7%  ~45.2K calls/s  (p10=21.353 p90=22.955 sd=0.818)
[       OK ] BpftraceProfiler.CoarseLock (2465 ms)
[ RUN      ] BpftraceProfiler.NoSharing
[BpftraceProfiler.NoSharing]  6.902 us/call  CV=74.9%  ~144.9K calls/s  (p10=6.742 p90=25.185 sd=10.821) [UNSTABLE]
[       OK ] BpftraceProfiler.NoSharing (829 ms)
[----------] 2 tests from BpftraceProfiler (3295 ms total)

[----------] Global test environment tear-down
[==========] 2 tests from 1 test suite ran. (3295 ms total)
[  PASSED  ] 2 tests.

=============================================================================
Test                          Median (us)     CV%     Calls/s  Status
-----------------------------------------------------------------------------
BpftraceProfiler.CoarseLock        22.108    3.7%       45.2K  OK
BpftraceProfiler.NoSharing          6.902   74.9%      144.9K  UNSTABLE
-----------------------------------------------------------------------------
2 tests | 1 stable | 1 unstable
```

and of the two reports, the lock's first:

```
bpftrace armed 192937 192952
bpftrace disarmed 192937 192937



@wakeup_latency_us:
[2, 4)                 1 |                                                    |
[4, 8)              1501 |@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@|
[8, 16)               13 |                                                    |
[16, 32)               4 |                                                    |
[32, 64)               0 |                                                    |
[64, 128)              1 |                                                    |
[128, 256)             0 |                                                    |
[256, 512)             0 |                                                    |
[512, 1K)              0 |                                                    |
[1K, 2K)               0 |                                                    |
[2K, 4K)               3 |                                                    |
```

```
bpftrace armed 192937 192971
bpftrace disarmed 192937 192937



@wakeup_latency_us:
[4, 8)                10 |@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@|
[8, 16)                8 |@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@           |
[16, 32)               3 |@@@@@@@@@@@@@@@                                     |
[32, 64)               1 |@@@@@                                               |
```

`wakeup_latency.bt` records each wakeup a thread of the process asks for, and
each wakeup of its main thread, at the `sched:sched_waking` tracepoint, which
runs in the thread that asks, and times it until the woken thread starts to
run (`sched:sched_switch`). Each test made 1,800 calls: 3 threads, 200 calls
each, 3 repeats. Under the lock the capture holds 1,523 wakeups, about five for
every six calls: a thread that finds the lock held goes to sleep, and the
thread that holds it wakes it when it lets go. Sharing nothing, the capture of
the same 1,800 calls holds 22: the threads never wait for each other while
they run. These totals include Vernier's setup and shutdown wakeups; the small
count in the no-sharing capture is not evidence of lock contention. The two
tests ran on the same four cores, each under a tracer of its own running the
same script.

What the latency is: 1,501 of the 1,523 wakeups in the lock's capture took 4 to
8 us from the request to the woken thread running, and three took 2 to 4 ms.
That spans the wakeup's trip to the CPU the woken thread runs on and the switch
to it there. It is not how long the thread waited for the lock, which started
when the thread went to sleep, well before another thread asked for it to be
woken. The lock's calls took 22.1 us traced, against 20.2 untraced in step 1.
The two runs made different numbers of calls, 200 a thread in each of three
repeats here and 1,658 in each of ten in step 1, so the difference does not
measure what tracing costs. The no-sharing test's traced median, 6.9 us, came
with a CV of 74.9%: one of its three repeats ran several times slower (its
`p90` is 25.2 us), and the harness marks it `[UNSTABLE]`.

## Step 6: A Script of Your Own

The bundled scripts are examples; a script of your own runs the same way.
This one, `write_sizes.bt`, records something none of them does: a histogram
of the size each `write()` asks for, `args->count`, the system call's third
argument as the `sys_enter_write` tracepoint names it:

```
// Histogram of write() sizes (bytes) for a specific PID, which the backend
// puts in the filters below.
tracepoint:syscalls:sys_enter_write /pid == {{PID}}/ {
  @write_bytes = hist(args->count);
}

tracepoint:sched:sched_process_exit /tid == {{PID}}/ {
  exit();
}
```

`{{PID}}` is the backend's one convention: in its copy, it becomes the
benchmark's process id. bpftrace's `pid` is the process id of the thread a
probe fires in, so the first probe counts every thread of the benchmark. The
second ends the trace if the benchmark's main thread exits first, whose thread
id, `tid`, is the process id; the bundled scripts end the same way. The
backend stops the tracer with SIGINT before that, when the measured repeats
end.

Give `--bpf` the script's path, from the working directory, to run it on both
write tests:

```bash
BENCH_SUDO=1 bench run ./build/bin/ptests/BenchDemo_09_BpftraceProfiler --profile bpftrace \
  --profile-output-dir bpf-sizes --taskset 3 --cycles 20 --repeats 2 \
  -- --bpf ./write_sizes.bt --gtest_filter='BpftraceProfiler.Write*'
cat bpf-sizes/BpftraceProfiler.WritePerLine.bpf/write_sizes.out.text
cat bpf-sizes/BpftraceProfiler.WriteBatched.bpf/write_sizes.out.text
```

Captured output of the run, with GoogleTest's lines cut to `...`:

```
Running: taskset -c 3 ./build/bin/ptests/BenchDemo_09_BpftraceProfiler --cycles 20 --repeats 2 --profile bpftrace --profile-output-dir bpf-sizes --bpf ./write_sizes.bt '--gtest_filter=BpftraceProfiler.Write*'
...
[BpftraceProfiler.WritePerLine]  809.262 us/call  CV=0.3%  ~1.2K calls/s  (p10=807.053 p90=811.472 sd=2.762)
...
[BpftraceProfiler.WriteBatched]  1.041 us/call  CV=20.1%  ~960.8K calls/s  (p10=0.873 p90=1.208 sd=0.209) [UNSTABLE]
...
===============================================================================
Test                            Median (us)     CV%     Calls/s  Status
-------------------------------------------------------------------------------
BpftraceProfiler.WritePerLine       809.262    0.3%        1.2K  OK
BpftraceProfiler.WriteBatched         1.041   20.1%      960.8K  UNSTABLE
-------------------------------------------------------------------------------
2 tests | 1 stable | 1 unstable
```

and of the two reports:

```
bpftrace armed 193005 193019
bpftrace disarmed 193005 193005



@write_bytes:
[4, 8)             19680 |@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@  |
[8, 16)            20320 |@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@|
```

```
bpftrace armed 193005 193030
bpftrace disarmed 193005 193005



@write_bytes:
[4K, 8K)              40 |@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@|
```

The per-line version's 40 calls asked for 40,000 writes of 4 to 15 bytes:
19,680 of 4 to 7 and 20,320 of 8 to 15, one per word and its newline. The
batched version's 40 calls asked for 40 writes of 4K to 8K, each the
7,490-byte text. The sizes alone tell the two versions apart. One probe and a
histogram cost the per-line version about 0.3 us per `write()`: 809.3 us per
call, against 532.0 untraced, where step 2's script cost 1.6 us.

To keep your scripts in a directory of their own and name them as the bundled
ones are named, give `--bpf-scripts` the directory; `--bpf write_sizes` then
runs `myscripts/write_sizes.bt`:

```bash
BENCH_SUDO=1 bench run ./build/bin/ptests/BenchDemo_09_BpftraceProfiler --profile bpftrace \
  --profile-output-dir bpf-sizes-dir --taskset 3 --cycles 20 --repeats 2 \
  -- --bpf-scripts myscripts --bpf write_sizes --gtest_filter=BpftraceProfiler.WritePerLine
cat bpf-sizes-dir/BpftraceProfiler.WritePerLine.bpf/write_sizes.out.text
```

```
bpftrace armed 193054 193068
bpftrace disarmed 193054 193054



@write_bytes:
[4, 8)             19680 |@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@  |
[8, 16)            20320 |@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@|
```

The same writes. `PERF_BPF_SCRIPTS=myscripts` in the environment does what
`--bpf-scripts` does; the flag wins over the variable, and without either, a
name is looked up in the bundled directory.

The same script runs without Vernier's hooks too. Put bpftrace's own `cpid`,
the process id of the command it starts with `-c`, in place of `{{PID}}`, and
let bpftrace start the benchmark:

```bash
sed 's/{{PID}}/cpid/g' write_sizes.bt > write_sizes_cpid.bt
sudo bpftrace -q -c "./build/bin/ptests/BenchDemo_09_BpftraceProfiler --gtest_filter=BpftraceProfiler.WritePerLine --cycles 20 --repeats 2" \
  write_sizes_cpid.bt
```

Captured output:

```
Note: Google Test filter = BpftraceProfiler.WritePerLine
[==========] Running 1 test from 1 test suite.
[----------] Global test environment set-up.
[----------] 1 test from BpftraceProfiler
[ RUN      ] BpftraceProfiler.WritePerLine
[BpftraceProfiler.WritePerLine]  762.139 us/call  CV=0.6%  ~1.3K calls/s  (p10=758.545 p90=765.733 sd=4.493)
[       OK ] BpftraceProfiler.WritePerLine (44 ms)
[----------] 1 test from BpftraceProfiler (44 ms total)

[----------] Global test environment tear-down
[==========] 1 test from 1 test suite ran. (45 ms total)
[  PASSED  ] 1 test.


@write_bytes:
[4, 8)             20172 |@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@  |
[8, 16)            20828 |@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@|
[16, 32)               0 |                                                    |
[32, 64)               5 |                                                    |
[64, 128)              2 |                                                    |
[128, 256)             1 |                                                    |
```

bpftrace started the benchmark and traced it from its start to its exit, so
the histogram holds the warm-up call too, 41 calls of 1,000 lines, and 8
larger writes of 32 to 255 bytes, the test's own output, which GoogleTest and
the harness write a line or two at a time. Nothing marks the measured repeats
in such a trace, and the benchmark ran as root, as bpftrace does; it left
nothing root-owned behind, since it wrote no files. Vernier's hooks mark them:
the measured repeats run inside the interval the tracer acknowledges, between
its arm line and its stop line, while the script's own probes record from
their attach to the stop, the waits around the repeats and what the harness
does in them included
([the capture window](../../docs/BPF_SCRIPTS.md#the-capture-window)).
[BPF_SCRIPTS.md](../../docs/BPF_SCRIPTS.md#scripts) also shows how to attach
to a benchmark that is already running.

## What Should Reproduce

| Reading                                     | On this rig                                                                   | Elsewhere                                                                            |
| ------------------------------------------- | ----------------------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| per line over batched, time per call        | 989x here; 981x to 1,014x over twelve runs                                    | about 1,000x where a `write()` to `/dev/null` costs the same at any size             |
| `write()` calls traced in step 2's 40 calls | 40,000 per line, 40 batched                                                   | the same, wherever the `syscalls` tracepoints exist: they are the code's count       |
| `write()` latency                           | 39,970 of 40,000 under 1 us                                                   | depends on the kernel and the CPU                                                    |
| what `write_latency.bt` costs per `write()` | about 1.6 us                                                                  | depends on the machine                                                               |
| wakeups in 1,800 calls on three threads     | 1,523 under the lock, 22 sharing nothing                                      | many under the lock and few without; how many depends on the cores and the scheduler |
| wakeup latency under the lock               | 1,501 of 1,523 in 4 to 8 us                                                   | depends on the machine                                                               |
| write sizes                                 | per line 19,680 of 4 to 7 bytes and 20,320 of 8 to 15; batched 40 of 4K to 8K | should match: they are the example's                                                 |
| absolute times                              | 532.0 and 0.538 us per call; 20.2 and 6.6 us on three threads                 | will differ                                                                          |

The twelve runs are step 1's commands run twelve times each on this rig, with
the governor pinned, the reference's run and this page's among them. The
ranges describe those runs; they are not a bound a run
has to meet, and another run can land outside them.

## If It Does Not Match

Ask the binary first: `--profile-check` with the same request makes the
decision the run makes before its first test, and runs no test.

- **No privileges.** Without `BENCH_SUDO=1`, and not as root, bpftrace refuses
  to run, and the check says so:

  ```bash
  ./build/bin/ptests/BenchDemo_09_BpftraceProfiler --profile bpftrace --bpf write_latency --profile-check
  ```

  ```
  ...
    Selected request: --profile bpftrace --bpf write_latency
    [FAIL] bpftrace   denied: script 'write_latency' could not attach as the current user: ERROR: bpftrace currently only supports running as the root user.
               Set BENCH_SUDO=1 with a scoped sudoers grant for /usr/bin/bpftrace and /usr/bin/kill, or run as root.
  ...
  ```

  A run without the opt-in, here step 2's `bench run` into `bpf-no-opt-in`,
  prints the same reason once, when its first test asks for the profiler, then
  measures untraced, writes no capture folder and fails:

  ```
  Running: taskset -c 3 ./build/bin/ptests/BenchDemo_09_BpftraceProfiler --cycles 20 --repeats 2 --profile bpftrace --profile-output-dir bpf-no-opt-in --bpf write_latency --gtest_filter=BpftraceProfiler.WritePerLine
  Note: Google Test filter = BpftraceProfiler.WritePerLine
  [==========] Running 1 test from 1 test suite.
  [----------] Global test environment set-up.
  [----------] 1 test from BpftraceProfiler
  [ RUN      ] BpftraceProfiler.WritePerLine

  [FAIL] Profiler 'bpftrace': denied: script 'write_latency' could not attach as the current user: ERROR: bpftrace currently only supports running as the root user.
     Set BENCH_SUDO=1 with a scoped sudoers grant for /usr/bin/bpftrace and /usr/bin/kill, or run as root.
     Nothing is collected for this request; the run will fail (exit status 4 if the tests pass).

  [BpftraceProfiler.WritePerLine]  536.033 us/call  CV=0.0%  ~1.9K calls/s  (p10=535.979 p90=536.087 sd=0.068)
  [       OK ] BpftraceProfiler.WritePerLine (186 ms)
  [----------] 1 test from BpftraceProfiler (186 ms total)

  [----------] Global test environment tear-down
  [==========] 1 test from 1 test suite ran. (186 ms total)
  [  PASSED  ] 1 test.

  [profile] --profile bpftrace --bpf write_latency failed; the run exits with status 4:
  [profile]   bpftrace: denied: script 'write_latency' could not attach as the current user: ERROR: bpftrace currently only supports running as the root user.

  Error: the requested profile failed (the benchmark's report above says why); the benchmark exited with status 4
  ```

  bpftrace runs only as root, whatever the user's capabilities: set
  `BENCH_SUDO=1` with a sudoers grant for `bpftrace` and `kill`, or run the
  benchmark as root.

- **A script name it cannot find.** A name without a `/` is looked up in the
  scripts directory, and the check names the file it looked for, here for
  `--bpf write_latncy`, with the checkout's path cut to `...`:

  ```
    [FAIL] bpftrace   missing: bpftrace script 'write_latncy' not found at .../src/bench/bpf/write_latncy.bt
               --bpf takes a script name, looked up as <name>.bt in .../src/bench/bpf (set by --bpf-scripts DIR or PERF_BPF_SCRIPTS), or a path to a script file, with or without .bt.
  ```

  The directory is the source tree's `src/bench/bpf/`, wherever you run from;
  `--bpf-scripts DIR` or `PERF_BPF_SCRIPTS` points it elsewhere. A library
  installed after its source tree was removed has no bundled scripts to find:
  point `--bpf-scripts` at a copy.

- **The kernel lacks a probe the script uses.** Some vendor kernels leave out
  the `syscalls` tracepoints that `write_latency.bt` and `fsync_latency.bt`
  use. bpftrace refuses a script that names a tracepoint the kernel does not
  have, and the check quotes it; here for a script naming a system call that
  does not exist, `--bpf ./no_such_probe.bt`:

  ```
    [FAIL] bpftrace   unsupported: script './no_such_probe.bt': /tmp/vernier_probe_3aP3kf/probe0.bt:1:1-43: ERROR: tracepoint not found: syscalls:sys_enter_no_such_call
               The kernel lacks a probe the script uses (bpftrace's message names it), or tracefs is not mounted: mount -t tracefs tracefs /sys/kernel/tracing.
  ```

  `wakeup_latency.bt` and `cpu_migrations.bt` use only `sched` tracepoints.

- **A `[bpftrace]` line says the script ended by itself.** A script that runs
  `exit()` before the measured repeats end covers only part of them. Here one
  whose `interval:s:2` probe ends it two seconds after it starts, on a run
  long enough to outlast it (`--cycles 3000 --repeats 2`):

  ```
  Running: taskset -c 3 ./build/bin/ptests/BenchDemo_09_BpftraceProfiler --cycles 3000 --repeats 2 --profile bpftrace --profile-output-dir bpf-ends --bpf ./ends_itself.bt --gtest_filter=BpftraceProfiler.WritePerLine
  Note: Google Test filter = BpftraceProfiler.WritePerLine
  [==========] Running 1 test from 1 test suite.
  [----------] Global test environment set-up.
  [----------] 1 test from BpftraceProfiler
  [ RUN      ] BpftraceProfiler.WritePerLine
  [bpftrace] script './ends_itself.bt' ended by itself before the measured repeats finished; its output covers only the part before it ended

  [FAIL] Profiler 'bpftrace' (BpftraceProfiler.WritePerLine): unusable: script './ends_itself.bt' ended by itself before the measured repeats finished; its output covers only the part before it ended
     End the script only on the traced process's exit (sched_process_exit filtered on tid == {{PID}}); the backend stops it when the measured repeats finish.
     The run will fail (exit status 4 if the tests pass).

  [BpftraceProfiler.WritePerLine]  664.093 us/call  CV=10.7%  ~1.5K calls/s  (p10=607.117 p90=721.070 sd=71.220) [UNSTABLE]
  [       OK ] BpftraceProfiler.WritePerLine (5688 ms)
  [----------] 1 test from BpftraceProfiler (5688 ms total)

  [----------] Global test environment tear-down
  [==========] 1 test from 1 test suite ran. (5688 ms total)
  [  PASSED  ] 1 test.

  [profile] --profile bpftrace --bpf ./ends_itself.bt failed; the run exits with status 4:
  [profile]   bpftrace (BpftraceProfiler.WritePerLine): unusable: script './ends_itself.bt' ended by itself before the measured repeats finished; its output covers only the part before it ended

  Error: the requested profile failed (the benchmark's report above says why); the benchmark exited with status 4
  ```

  Its report holds the arm line and no stop line. End a script only on the
  benchmark's exit, as the bundled ones do; the backend stops it when the
  measured repeats end. A script that ends itself before the check stops its
  copy, once the copy has attached and a second after its start at the
  earliest, is refused before the run instead; here one whose `interval:ms:250`
  probe ends it a quarter of a second after it starts, `--bpf ./ends_soon.bt`:

  ```
    [FAIL] bpftrace   unusable: script './ends_soon.bt': the probe tracer ended by itself with status 0 after 884 ms, before the check stopped it: the check stops a probe once it has attached, 1000 ms after its start at the earliest, and a script that ends itself sooner cannot be checked
               Make the script run longer: end it only on the traced process's exit (sched_process_exit filtered on tid == {{PID}}), as the bundled scripts do; the backend stops it when the measured repeats end.
  ```

  The tracer took most of that time to start. One that starts more slowly can
  outlive the check's stop and read `[OK]`, and only the run can then show
  that it ends by itself.

- **A `[bpftrace]` line says the script printed no data of its own.** The run
  without `--bpf` traces with `write_latency` and `fsync_latency`, and the
  writes make no `fsync()`:

  ```
  [bpftrace] script 'fsync_latency' captured the measured repeats (its tracer acknowledged their start and their end for pid 193587 and flushed its output), but printed no data of its own: its output holds only the capture window's lines
  ```

  The capture is complete, both of the tracer's lines are in the report, and
  the report holds nothing else: no event reached the script's maps, which is
  not a measured zero. Check the script's filters, and that the test makes the
  calls the script traces.

- **The arm line never comes.** In a PID namespace of its own, such as a
  container started without `--pid=host`, bpftrace does not see the
  benchmark's threads under the ids the benchmark has there. Step 2's test,
  run as root inside a namespace of its own
  (`sudo unshare --pid --fork --mount-proc`), prints:

  ```
  Note: Google Test filter = BpftraceProfiler.WritePerLine
  [==========] Running 1 test from 1 test suite.
  [----------] Global test environment set-up.
  [----------] 1 test from BpftraceProfiler
  [ RUN      ] BpftraceProfiler.WritePerLine
  [bpftrace] unsupported: script 'write_latency' did not acknowledge its arm probe within 5000 ms: this process runs in PID namespace pid:[4026532587], not the host's, where bpftrace does not see its threads under the ids it knows
  [bpftrace] Run the benchmark on the host, or in a container started with --pid=host.

  [FAIL] Profiler 'bpftrace' (BpftraceProfiler.WritePerLine): unsupported: script 'write_latency' did not acknowledge its arm probe within 5000 ms: this process runs in PID namespace pid:[4026532587], not the host's, where bpftrace does not see its threads under the ids it knows
     Run the benchmark on the host, or in a container started with --pid=host.
     The run will fail (exit status 4 if the tests pass).

  [BpftraceProfiler.WritePerLine]  598.173 us/call  CV=0.0%  ~1.7K calls/s  (p10=597.972 p90=598.373 sd=0.251)
  [       OK ] BpftraceProfiler.WritePerLine (7064 ms)
  [----------] 1 test from BpftraceProfiler (7064 ms total)

  [----------] Global test environment tear-down
  [==========] 1 test from 1 test suite ran. (7064 ms total)
  [  PASSED  ] 1 test.

  [profile] --profile bpftrace --bpf write_latency failed; the run exits with status 4:
  [profile]   bpftrace (BpftraceProfiler.WritePerLine): unsupported: script 'write_latency' did not acknowledge its arm probe within 5000 ms: this process runs in PID namespace pid:[4026532587], not the host's, where bpftrace does not see its threads under the ids it knows

  ```

  Run the benchmark on the host, or in a container started with
  `--pid=host`; [BPF_SCRIPTS.md](../../docs/BPF_SCRIPTS.md#pid-namespaces) has
  what each bpftrace version sees there. Run as root like this, the benchmark
  leaves its capture folder, `BpftraceProfiler.WritePerLine.bpf/` in the
  working directory, owned by root.

- **The histogram counts more writes than the test made.** The tracer counts
  every `write()` the process makes between its start and its stop: the
  test's result line on a terminal (step 3), and the harness's progress line
  on a run whose measured repeats last more than two seconds. Keep traced runs
  short, as step 2's `--cycles` and `--repeats` do.

## Check Against the Reference

A reference CSV of step 1's write pair from this rig ships with the demo:

```bash
bench compare src/bench/demo/reference/pi4/09_bpftrace_profiler.csv writes.csv
```

Output for step 1's `writes.csv`; the CLI prints the header in bold and the
labels in colour, which is not reproduced here:

```

Test                               Baseline     Candidate       Delta         %   Base CV   Cand CV        Result
-----------------------------  ------------  ------------  ----------  --------  --------  --------  ------------
BpftraceProfiler.WriteBatched       0.53759       0.53798    +0.00039     +0.1%      0.1%      0.0%  neutral
BpftraceProfiler.WritePerLine     541.12900     531.95900    -9.17000     -1.7%      0.8%      0.6%  neutral

  2 neutral

  Labels compare the median change against the 5.0% threshold.
  They describe the difference between two runs, not a significance test;
  the CV of each run is its own spread, not the spread between the runs.
```

The reference is one of the twelve runs of step 1's command on this board, with
the same build and the same settings as this page's run, and both rows read
`neutral`: the per-line median came out 1.7% faster and the batched one 0.1%
slower. Against the reference, the other ten runs read within 4.1% of it on
both rows, all of them `neutral`. As the note under the table says, a label
compares two runs' medians; it is not a significance test, and `Base CV` and
`Cand CV` are each run's own spread, which says nothing about the spread
between runs. Over the twelve runs, the per-line median ranged from 531.2 to
549.0 us, 3.4%, with the same build and settings. Read the ratio between the
two tests, which held at 989x here and 981x to 1,014x over the twelve, not
the label. Both CSVs' `hostname` column records the board's host name,
`raspberrypi`. The CSV holds times only; what bpftrace counted is checked by
`Bpftrace.CountsEveryWrite`, below.

## What Keeps This Page True

- `TestDemoBpftrace`, a test program of its own beside the demo
  ([`09_BpftraceProfiler_uTest.cpp`](../cpu/utst/09_BpftraceProfiler_uTest.cpp)),
  holds the demo's versions to what this page says they do.
  `BpftraceWritesTest` reads the kernel's own count of the `write()` calls the
  calling thread has made (`syscw` in `/proc/thread-self/io`) around ten calls
  of each write version, and fails unless the per-line version made 10,000 and
  the batched one 10; it also writes each version into a pipe and fails unless
  both wrote the lines end to end, byte for byte. `BpftraceTotalsTest` runs
  each threaded version through `contentionRun()` with four threads, 25 calls
  each and three repeats, and fails unless the total holds every call's joined
  length. These count, so a busy machine cannot change their answers.
- `Bpftrace.CountsEveryWrite`, in the same program, runs the demo binary as
  step 2 does, under `--profile bpftrace --bpf write_latency` with
  `BENCH_SUDO=1`, on `WritePerLine`, 20 calls and 2 repeats, and reads what
  the run left. It fails unless the test passes and the backend prints no
  `[bpftrace]` line, the capture folder holds its three files, the report
  holds one arm line and one stop line, for the demo's process and the very
  threads its copy names, and the histogram counts at least the 40,000 writes
  the measured calls made and fewer than one more call's worth, at least 90%
  of them in the buckets under 8 us (a write to `/dev/null` costs well under
  one; a histogram in nanoseconds puts none there). The measured
  repeats start only once the tracer has armed, so a busy machine makes it
  wait longer, not fail. It skips, saying why, in a PID namespace other than
  the host's, without bpftrace, without root or sudo, and when the run says
  that bpftrace could not trace here, quoting sudo's or bpftrace's own line.
  `BpftraceReportTest` holds the report reading to reports taken from this rig
  and from an x86-64 laptop.
- Vernier's own tests hold the backend and the scripts: `BundledBpfScriptsTest`
  holds every bundled script's exit probe to the main thread
  (`tid == {{PID}}`) and `wakeup_latency.bt`'s recording probe to
  `sched_waking`, and `BpfCheckTest` and `BpfWindowTest` hold the lookup of
  names and paths, the files a run writes, the hints and the capture window to
  their rules, against a stand-in for bpftrace.

All of them are registered with `ctest`. The demo's check runs under the
`demo` label, and its traced test also under the `bpftrace` label, with the
off-CPU walkthrough's traced check:

```bash
ctest --test-dir build -L bpftrace
ctest --test-dir build -L demo
```

On this rig every test of the `bpftrace` label passes; the traced test counted
40,000 writes, the 40,000 its measured calls made. Every test of the `demo`
label passes, or skips saying why. These skip: the jemalloc
checks, because the jemalloc loaded is built without profiling; the RAPL
check, which needs an Intel CPU; and the Compute Sanitizer helper's run under
the tool, which is not on `PATH`. The demo's timing tests are not registered:
what they measure belongs to the machine they run on.

## See Also

- [BPF_SCRIPTS.md](../../docs/BPF_SCRIPTS.md) -- the bundled scripts, the
  capture window, script names and paths, running a script by hand
- [Walkthrough 06: thread scaling](06_THREAD_SCALING.md) -- the same threads
  and lock, timed
- [Walkthrough 16: off-CPU profiling](16_OFFCPU_PROFILER.md) -- where threads
  wait, with their stacks
- [Walkthrough 01: basic workflow](01_BASIC_WORKFLOW.md) -- the `join`
  example, measured and compared
- [Reference rigs](../../docs/rigs/README.md) -- what a rig is, and what
  reproduces on one
- [Demos README](../README.md) -- every demo, and the contract each
  walkthrough meets
