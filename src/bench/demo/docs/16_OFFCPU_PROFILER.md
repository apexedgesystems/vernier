# Demo 16: Off-CPU Profiling

**Reference rig:** [Raspberry Pi 4](../../docs/rigs/RIG_PI4.md)
**Build:** Release
**Example:** [`join`](../examples/join/inc/Join.hpp), called from several threads at once (see [Shared Workloads](../README.md#5-shared-workloads))
**Tools:** bpftrace 0.23.2, gperftools 2.16 (its CPU profiler and `google-pprof`)

## Overview

A timer says how long a group of threads needed per call. It does not say
which of them waited, where, or for how long, and neither does a CPU sampler,
which finds a thread only while it runs. This walkthrough starts three threads
that each join the `join` example's 1,000 words and add the length to one
total, first under one lock held for the whole call, then with nothing shared
while they run, and captures where the threads went to sleep and how long
each stayed off the CPU. With the lock, the capture holds 20,608 sleeps,
20,586 of them in the lock, under `addUnderCoarseLock`, and the workers that
slept were off the CPU for 10.5 to 36.6 ms each; with nothing shared, seven
workers slept once each, in the C library, and none under
`addUnderCoarseLock`. A CPU sampler's profile of the locked version shows the
join's work and nothing of the waiting.

## What is off-CPU profiling?

A thread is off the CPU whenever it is not running: asleep until a lock is
free, until another thread ends or until I/O completes, or ready to run and
waiting for a CPU. An off-CPU profiler records where threads go to sleep and
how long they stay away. Vernier's runs bpftrace on the kernel's
`sched_switch` tracepoint, which fires every time a CPU switches from one
thread to another and says which thread left, in what state, and which one
takes its place. Each time a thread of the benchmark leaves its CPU asleep,
in state S (interruptible: waiting for a lock, a `join` or a timer) or D
(uninterruptible, as in some I/O), the script counts the stack it was at; a
thread that leaves its CPU still able to run, because it was preempted, or
that exits, is not counted. The time recorded for the thread runs from that
switch to the next one that puts it back on a CPU: its sleep, and then its
wait for a CPU after it was woken. A thread still asleep when the capture
stops is counted, with no time.

- **Best for:** threads that wait: on a lock, on each other, on I/O, on a
  timer.
- **Overhead:** the script runs on every context switch of the machine and
  records a stack only for the benchmark's own sleeps, so it also runs while
  the timed repeats run. Over eleven runs of each capture command and twelve
  of step 1's, the timed medians under the capture overlapped those without
  it: 20.1 to 21.8 us per call with the lock under the capture, against 20.2
  to 22.0 us without, and 6.8 to 9.2 us against 6.6 to 7.7 us with nothing
  shared; that comparison does not quantify what tracing costs while the
  repeats run. Starting and stopping add time outside the timed repeats:
  before its first capture a run checks the request, as the doctor does
  (below), and each capture waits for bpftrace to start and arm, then to
  disarm and stop. Step 2's test took 4.3 s, against 0.7 s for the same test
  in step 1.
- **Not for:** where CPU time goes (gperftools, perf and callgrind,
  walkthroughs [03](03_GPERF_PROFILER.md), [02](02_PERF_PROFILER.md) and
  [07](07_CALLGRIND_PROFILER.md)), or data races (helgrind,
  [walkthrough 20](20_HELGRIND_PROFILER.md)).

**In Vernier:** `--profile offcpu` starts bpftrace with Vernier's off-CPU
script before a test's measured repeats and stops it after them. The script
records nothing until a thread that Vernier starts for the purpose, named
`vernier-arm`, goes to sleep; then it prints `offcpu armed <pid> <tid>`, the
benchmark's process id and that thread's id, and records every sleep of the
benchmark's other threads. When the repeats end, the thread that ran them
goes to sleep under the name `vernier-stop`, and the script prints
`offcpu disarmed <pid> <tid> <n>`, `n` the sleeps it recorded, and records
nothing more. Vernier waits for the first line before the repeats start and
for the second after they end, checks the ids in each against its own, stops
bpftrace, which then prints its maps, and checks that the dump is whole. The
capture lands in `<Suite.Case>.offcpu/` under the working directory
(`--profile-output-dir DIR` moves the root): `offcpu.txt` holds bpftrace's
output, the two lines and the maps, and `offcpu.err.txt` its messages. Each
capture ends with one line from the backend:
`[offcpu] stacks written to <path> (<n> sleeping switch-outs)`; or
`[offcpu] no thread of this process went to sleep while the capture was armed; ...`
for a capture checked from start to stop in which nothing slept; or a line
saying what failed, with the files kept, and the run then fails with status 4
once its tests pass. The thread names `vernier-arm`, `vernier-wait` (the
capture's own waits, which are not recorded) and `vernier-stop` are reserved: a
test's own thread given one of them disturbs the capture. Nor does the script
record the thread of the watchdog that a measured loop under `--profile`
starts, which runs under the name `vernier-watch`; a test's own thread given
that name is not recorded either.

**Needs:** bpftrace, from the rig document's
[package list](../../docs/rigs/RIG_PI4.md#2-one-time-setup), and tracefs,
which this rig's kernel mounts at `/sys/kernel/tracing`. bpftrace 0.23.2 runs
only as root: run the benchmark as root, or set `BENCH_SUDO=1` and let your
user run, through `sudo -n` and without a password, the two commands a
capture uses: `<bpftrace> -B none -e <the off-CPU script> <pid>`, and
`<kill> -2|-15|-9 <tracer>`, which stops it (SIGINT, then SIGTERM and SIGKILL
only if bpftrace has not stopped). Only bpftrace is elevated; the test and
its files stay yours. The rig document's
[one-time setup](../../docs/rigs/RIG_PI4.md#2-one-time-setup) grants its user
passwordless sudo for `bpftrace` and `kill`. The benchmark must run in the
host's PID namespace ([If It Does Not Match](#if-it-does-not-match)). The
doctor reports it as:

```bash
source build/.env     # puts the bench CLI on PATH
BENCH_SUDO=1 bench doctor ./build/bin/ptests/BenchDemo_13_OffCpuProfiler
```

Captured output, the offcpu row; the binary's readiness section and the other
backends' rows, before and after it, are cut as `...`:

```
  ...
  [OK]   offcpu     the off-CPU script, with a 5 s self-exit added, stayed running for the 1500 ms start grace through sudo -n (BENCH_SUDO=1) and stopped on SIGINT through sudo -n kill (probe with /usr/bin/bpftrace), and a copy with unbuffered output armed on this process's arm thread (pid 175999, thread 176145); not checked: the grant for the run's own command (/usr/bin/bpftrace -B none -e <the off-CPU script> <benchmark pid>), SIGTERM and SIGKILL through sudo, and the run's capture
  ...
```

The row says what the check did. It ran the off-CPU script twice through
`sudo -n`: once for its 1.5 s start grace, with a 5 s self-exit added, and
stopped it with SIGINT; then as a copy that must report a sleep of a thread
the check starts, under that thread's id and the benchmark's process id
(thread 176145 of process 175999 here): the check that a capture can see the
benchmark's threads. On this rig, with the governor pinned, the doctor took
9.7 to 9.8 s in each of five runs. Adding `--profile offcpu` to the
benchmark's own `--profile-check`, as `bench doctor` does with its own
`--profile offcpu`, checks offcpu once more, for the selected request, so the
script runs four times: the doctor then took 12.6 s in each of two runs,
2.8 s more, the time of one offcpu check. A run checks once, before its first
capture.

## The Example

Both versions join the same 1,000 words with `joinV1`, the reserving join of
[walkthrough 01](01_BASIC_WORKFLOW.md#the-example), and add the length to a
total. They differ in what the threads share while they do it, as the two
versions of [walkthrough 06](06_THREAD_SCALING.md#the-example) do. The first
holds one lock for the whole call:

```cpp
struct SharedTotal {
  std::mutex lock;
  std::size_t value = 0;
};

[[gnu::noinline]] inline void addUnderCoarseLock(SharedTotal& total,
                                                 const std::vector<std::string>& parts) {
  std::lock_guard<std::mutex> guard(total.lock);
  total.value += joinV1(parts, SEPARATOR).size();
}
```

The join runs under the lock, so only one thread can be joining at a time,
and a thread that finds the lock taken goes to sleep in it until the lock is
free. `[[gnu::noinline]]` keeps the function a call of its own, so that a
thread asleep in the lock has `addUnderCoarseLock` in its stack between the
lock and the caller: a function the compiler folded into its caller would not
appear there.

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

Each thread adds to its own `threadTotal`, which no other thread touches, and
hands it over to `finishedThreadsTotal` once, when the thread ends.

Both are in [`13_OffCpuProfiler_Totals.hpp`](../cpu/13_OffCpuProfiler_Totals.hpp),
this demo's own copy of walkthrough 06's versions under the same names. The
demo, [`13_OffCpuProfiler_Demo.cpp`](../cpu/13_OffCpuProfiler_Demo.cpp),
measures each in a test of its own, one CSV row each:

```cpp
PERF_CONTENTION(OffCpu, CoarseLock) {
  PERF_GUARD(perf);

  const auto PARTS = demo::makeParts(PART_COUNT, PART_SEED);
  SharedTotal total;

  perf.warmup([&] { addUnderCoarseLock(total, PARTS); });
  perf.contentionRun([&] { addUnderCoarseLock(total, PARTS); }, "coarse_lock");
}
```

`OffCpu.NoSharing` is the same with `addToThreadTotal(PARTS)` and no
`SharedTotal`. `contentionRun()` starts `--threads` threads for each repeat,
holds them at a start line until all of them are running, lets each make the
call `--cycles` times, and joins them;
[walkthrough 06](06_THREAD_SCALING.md#what-contentionrun-measures) says what
it measures. Under `--profile offcpu` the capture is armed before the first
repeat and disarmed after the last, so it sees every repeat's threads, and
the test's own thread waiting for them to end.

## Step 1: Measure

```bash
taskset -c 0-3 ./build/bin/ptests/BenchDemo_13_OffCpuProfiler --threads 3 \
  --cycles 1000 --repeats 10 --csv run.csv
```

Run it as the rig document's
[measurement section](../../docs/rigs/RIG_PI4.md#4-running-a-measurement)
says, governor and all, but on the board's four cores instead of one: a core
for each of the three threads and one for the test's own thread, as
[walkthrough 06](06_THREAD_SCALING.md#which-cores) explains. Captured output,
as a file receives it: there the no-sharing case's `[WARN]` hint, which goes
to stderr, comes before its result line, which stdout holds until
GoogleTest's next line; a terminal shows the result line first:

```
[==========] Running 2 tests from 1 test suite.
[----------] Global test environment set-up.
[----------] 2 tests from OffCpu
[ RUN      ] OffCpu.CoarseLock
[OffCpu.CoarseLock]  21.659 us/call  CV=5.2%  ~46.2K calls/s  (p10=21.345 p90=23.929 sd=1.158)
[       OK ] OffCpu.CoarseLock (684 ms)
[ RUN      ] OffCpu.NoSharing
  [WARN] Moderate variance (CV=18.7%). Try --repeats 20 or --profile
[OffCpu.NoSharing]  7.039 us/call  CV=18.7%  ~142.1K calls/s  (p10=6.793 p90=9.614 sd=1.470) [UNSTABLE]
[       OK ] OffCpu.NoSharing (236 ms)
[----------] 2 tests from OffCpu (921 ms total)

[----------] Global test environment tear-down
[==========] 2 tests from 1 test suite ran. (921 ms total)
[  PASSED  ] 2 tests.

===================================================================
Test                Median (us)     CV%     Calls/s  Status
-------------------------------------------------------------------
OffCpu.CoarseLock        21.659    5.2%       46.2K  OK
OffCpu.NoSharing          7.039   18.7%      142.1K  UNSTABLE
-------------------------------------------------------------------
2 tests | 1 stable | 1 unstable
```

`contentionRun()` times each repeat as a whole and divides it by every call
the threads made, so each result is the wall time the group needed per call:
not how long one call took, and not how long a thread waited
([walkthrough 06](06_THREAD_SCALING.md#what-contentionrun-measures)). With
the lock, the three threads got through a call every 21.7 us; with nothing
shared, every 7.0 us, 3.1 times as often. Each test made 30,000 calls: ten
repeats of three threads with 1,000 calls each. The lock covers the whole
join, so with it only one thread can be joining at any moment; without it,
all three join at once. That is what the timing says the lock costs. It does
not say where the threads spent the difference, or which of them did: the
capture does.

The no-sharing repeats spread to a CV of 18.7%, above the 10% the harness
takes as stable here, so it marks that result `[UNSTABLE]`, counts it in the
summary's `1 unstable` and prints a hint. Of the medians on this page, the
no-sharing one moves the most from run to run
([Check Against the Reference](#check-against-the-reference)).

## Step 2: Capture

```bash
BENCH_SUDO=1 bench run ./build/bin/ptests/BenchDemo_13_OffCpuProfiler --taskset 0-3 --profile offcpu -- \
  --gtest_filter='OffCpu.CoarseLock' --threads 3 --cycles 1000 --repeats 10
```

Captured output, as a file receives it: there the `[offcpu]` line, which goes
to stderr, comes before the result line, which stdout holds until
GoogleTest's next line; a terminal shows the result line first:

```
Running: taskset -c 0-3 ./build/bin/ptests/BenchDemo_13_OffCpuProfiler --profile offcpu --gtest_filter=OffCpu.CoarseLock --threads 3 --cycles 1000 --repeats 10
Note: Google Test filter = OffCpu.CoarseLock
[==========] Running 1 test from 1 test suite.
[----------] Global test environment set-up.
[----------] 1 test from OffCpu
[ RUN      ] OffCpu.CoarseLock
[offcpu] stacks written to ./OffCpu.CoarseLock.offcpu/offcpu.txt (20608 sleeping switch-outs)
[OffCpu.CoarseLock]  21.465 us/call  CV=5.8%  ~46.6K calls/s  (p10=20.736 p90=24.016 sd=1.277)
[       OK ] OffCpu.CoarseLock (4313 ms)
[----------] 1 test from OffCpu (4313 ms total)

[----------] Global test environment tear-down
[==========] 1 test from 1 test suite ran. (4313 ms total)
[  PASSED  ] 1 test.
```

`bench run` starts the binary pinned to cores 0 to 3 with `--profile offcpu`,
as its `Running:` line shows; the backend runs inside the benchmark and
starts bpftrace through `sudo -n`, which `BENCH_SUDO=1` asks for. The
`[offcpu]` line is the capture's outcome: checked from its arm to its stop,
its dump whole, 20,608 sleeping switch-outs, written to
`./OffCpu.CoarseLock.offcpu/offcpu.txt` under the directory `bench run` ran
from. The result line is step 1's measurement taken again under the capture:
21.5 us per call, against 21.7 us there. The test took 4.3 s against step 1's
0.7 s, for the check and the capture's start and stop
([What is off-CPU profiling?](#what-is-off-cpu-profiling)).

```bash
ls OffCpu.CoarseLock.offcpu
```

```
offcpu.err.txt
offcpu.txt
```

## Step 3: Read the Capture

```bash
cat OffCpu.CoarseLock.offcpu/offcpu.txt
```

Captured output, with the six GoogleTest frames between the test body and
`main` cut and marked `...`:

```
Attaching 2 probes...
offcpu armed 176235 176269
offcpu disarmed 176235 176235 20598


@armed: 2
@offcpu_blocks[
        0x7f8588ef6c
        __GI___futex_abstimed_wait_cancelable64+72
        __pthread_clockjoin_ex+420
        std::thread::join()+36
        vernier::bench::PerfCase::contendOnce(std::function<void ()> const&, int)+200
        vernier::bench::PerfCase::contentionRun(std::function<void ()> const&, std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> >)+580
        OffCpu_CoarseLock_Test::TestBody()+1236
        ...
        main+128
        __libc_start_call_main+124
        __libc_start_main@GLIBC_2.17+156
        _start+48
, BenchDemo_13_Of]: 22
@offcpu_blocks[
        __lll_lock_wait+80
        __pthread_mutex_lock+264
        vernier::bench::demo::offcpu_demo::addUnderCoarseLock(vernier::bench::demo::offcpu_demo::SharedTotal&, std::vector<std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> >, std::allocator<std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> > > > const&)+24
        std::thread::_State_impl<std::thread::_Invoker<std::tuple<vernier::bench::PerfCase::contendOnce(std::function<void ()> const&, int)::{lambda()#1}> > >::_M_run()+100
        0x7f85b8b4e0
        start_thread+920
        thread_start+12
, BenchDemo_13_Of]: 20586
@offcpu_ns[176301]: 10535150
@offcpu_ns[176291]: 17670061
@offcpu_ns[176300]: 18304429
@offcpu_ns[176281]: 18424470
@offcpu_ns[176279]: 18952121
@offcpu_ns[176285]: 19061613
@offcpu_ns[176275]: 19383722
@offcpu_ns[176288]: 19425468
@offcpu_ns[176302]: 19457481
@offcpu_ns[176294]: 19504426
@offcpu_ns[176296]: 20004290
@offcpu_ns[176286]: 33104537
@offcpu_ns[176303]: 34286649
@offcpu_ns[176280]: 34910349
@offcpu_ns[176292]: 35274279
@offcpu_ns[176295]: 35283260
@offcpu_ns[176289]: 35461654
@offcpu_ns[176299]: 35501904
@offcpu_ns[176283]: 35700521
@offcpu_ns[176284]: 35821550
@offcpu_ns[176298]: 36541127
@offcpu_ns[176276]: 36630313
@offcpu_ns[176235]: 634311796
@recorded: 20598
```

| Line                                            | What it says                                                                                                                                                                                      |
| ----------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Attaching 2 probes...`                         | bpftrace attaching the script's two probes: the one on the switch, and one that ends the script if the benchmark exits first                                                                      |
| `offcpu armed 176235 176269`                    | the script saw thread 176269 of process 176235, the thread Vernier started to arm it, go to sleep, and records from here                                                                          |
| `offcpu disarmed 176235 176235 20598`           | after the last repeat, thread 176235, the test's own (a process's first thread has the process's id), went to sleep as `vernier-stop`; the script had recorded 20,598 sleeps, and records no more |
| `@armed: 2`                                     | the window is closed; bpftrace printed its maps when Vernier stopped it, in the order of their names                                                                                              |
| `@offcpu_blocks[<stack>, BenchDemo_13_Of]: <n>` | how many sleeps were taken at that stack, innermost frame first, by threads named `BenchDemo_13_Of`, the program's name cut to 15 characters, which its threads inherit                           |
| `@offcpu_ns[<thread>]: <nanoseconds>`           | per thread, the time off the CPU after its counted sleeps                                                                                                                                         |
| `@recorded: 20598`                              | the script's own count of the sleeps, the number in the `disarmed` line                                                                                                                           |

The two stacks hold every sleep. Read them from the bottom of the dump up:

- **20,586 sleeps in the lock.** `__lll_lock_wait` in `__pthread_mutex_lock`,
  called from `addUnderCoarseLock`, called from the thread function
  `contentionRun()` gives each worker: the workers, asleep in the mutex the
  coarse lock takes. This stack is the finding: it names the function that
  takes the lock, and the count says how often a worker found it taken.
- **22 sleeps in `std::thread::join`**, under `contendOnce()`, which runs one
  repeat of `contentionRun()`, and the test's body: the test's own thread,
  waiting for each repeat's workers to end.

The second is the test's own, not the code under test: the waits in `join`
come from `contentionRun()` itself, which waits for its workers. The run's
metadata, the working directory's `git describe` among it, is taken before
the first profiler starts, so the dump holds only the sleeps of the measured
repeats. Two frames are addresses: bpftrace found no name for them.

Twenty-three threads have a time in `@offcpu_ns`. Thread 176235, the test's
own, was off the CPU for 634.3 ms, about the whole measured time (ten repeats
of 3,000 calls at the median 21.465 us is 644.0 ms): it waited in `join`
while the workers ran. Twenty-two of the thirty workers have a row: one with
10.5 ms, ten with 17.7 to 20.0 ms and eleven with 33.1 to 36.6 ms. The other
eight have no row: they took no sleeping switch-out while the capture was
armed.

`@recorded` is 20,598, ten below the stacks' sum of 20,608: the script counts
with an increment that two CPUs can make at the same moment, which can only
make the count come out lower. The `[offcpu]` line reports the stacks' sum.

## Step 4: Confirm the Fix

```bash
BENCH_SUDO=1 bench run ./build/bin/ptests/BenchDemo_13_OffCpuProfiler --taskset 0-3 --profile offcpu -- \
  --gtest_filter='OffCpu.NoSharing' --threads 3 --cycles 1000 --repeats 10
cat OffCpu.NoSharing.offcpu/offcpu.txt
```

Captured output of the run, its `[offcpu]` and result lines in the order a
file receives them, as in step 2:

```
Running: taskset -c 0-3 ./build/bin/ptests/BenchDemo_13_OffCpuProfiler --profile offcpu --gtest_filter=OffCpu.NoSharing --threads 3 --cycles 1000 --repeats 10
Note: Google Test filter = OffCpu.NoSharing
[==========] Running 1 test from 1 test suite.
[----------] Global test environment set-up.
[----------] 1 test from OffCpu
[ RUN      ] OffCpu.NoSharing
[offcpu] stacks written to ./OffCpu.NoSharing.offcpu/offcpu.txt (27 sleeping switch-outs)
[OffCpu.NoSharing]  9.240 us/call  CV=25.6%  ~108.2K calls/s  (p10=6.981 p90=12.504 sd=2.441) [UNSTABLE]
[       OK ] OffCpu.NoSharing (4037 ms)
[----------] 1 test from OffCpu (4037 ms total)

[----------] Global test environment tear-down
[==========] 1 test from 1 test suite ran. (4037 ms total)
[  PASSED  ] 1 test.
```

and of the capture, cut as in step 3:

```
Attaching 2 probes...
offcpu armed 176325 176350
offcpu disarmed 176325 176325 27


@armed: 2
@offcpu_blocks[
        __GI___mmap64+32
        arena_get2+872
        tcache_init.part.0+152
        malloc+268
        operator new(unsigned long)+32
        vernier::bench::demo::joinV1(std::vector<std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> >, std::allocator<std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> > > > const&, char)+128
        std::_Function_handler<void (), OffCpu_NoSharing_Test::TestBody()::{lambda()#2}>::_M_invoke(std::_Any_data const&)+32
        std::thread::_State_impl<std::thread::_Invoker<std::tuple<vernier::bench::PerfCase::contendOnce(std::function<void ()> const&, int)::{lambda()#1}> > >::_M_run()+100
        0x7f8926b4e0
        start_thread+920
        thread_start+12
, BenchDemo_13_Of]: 1
@offcpu_blocks[
        __lll_lock_wait+80
        __pthread_mutex_lock+368
        __cxa_thread_atexit_impl+124
        __cxa_thread_atexit+16
        std::_Function_handler<void (), OffCpu_NoSharing_Test::TestBody()::{lambda()#2}>::_M_invoke(std::_Any_data const&)+40
        std::thread::_State_impl<std::thread::_Invoker<std::tuple<vernier::bench::PerfCase::contendOnce(std::function<void ()> const&, int)::{lambda()#1}> > >::_M_run()+100
        0x7f8926b4e0
        start_thread+920
        thread_start+12
, BenchDemo_13_Of]: 6
@offcpu_blocks[
        0x7f88f6ef6c
        __GI___futex_abstimed_wait_cancelable64+72
        __pthread_clockjoin_ex+420
        std::thread::join()+36
        vernier::bench::PerfCase::contendOnce(std::function<void ()> const&, int)+200
        vernier::bench::PerfCase::contentionRun(std::function<void ()> const&, std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> >)+580
        OffCpu_NoSharing_Test::TestBody()+1228
        ...
        main+128
        __libc_start_call_main+124
        __libc_start_main@GLIBC_2.17+156
        _start+48
, BenchDemo_13_Of]: 20
@offcpu_ns[176380]: 14444
@offcpu_ns[176384]: 17203
@offcpu_ns[176369]: 19462
@offcpu_ns[176374]: 19907
@offcpu_ns[176364]: 31055
@offcpu_ns[176363]: 43684
@offcpu_ns[176358]: 3817937
@offcpu_ns[176325]: 242891688
@recorded: 27
```

Twenty-seven sleeps, none under `addUnderCoarseLock`. Twenty are the test's
own thread's, in `join`. Seven are workers', one each, in the C library: six
in a lock of the library's, as a thread first registered the destructor of
its `thread_local` total (`__cxa_thread_atexit_impl`), and one in `mmap`, as a
thread's first allocation set up its memory allocator (`malloc`,
`tcache_init`, `arena_get2`). The test's thread was off the CPU for 242.9 ms,
most of the measured time (ten repeats of 3,000 calls at the median 9.240 us
is 277.2 ms), and the seven workers for 0.014 to 3.8 ms. The lock's 20,586
sleeps went with the lock, and with them two thirds of step 1's time per
call. The run's result is marked `[UNSTABLE]`, its CV 25.6%; under
`--profile` the harness prints no hint.

Over eleven captures of this command, this one among them, 0 to 7 workers had
a row, one sleep each, of 0.014 to 3.8 ms, all in the C library: under
`__cxa_thread_atexit_impl`'s lock in 8 of the 11 captures, and setting up a
thread's allocator on its first allocation (`malloc`) in 3. None was under
`addUnderCoarseLock`.

## Step 5: What a Sampler Sees

```bash
bench run ./build/bin/ptests/BenchDemo_13_OffCpuProfiler --taskset 0-3 --profile gperf -- \
  --gtest_filter='OffCpu.CoarseLock' --threads 3 --cycles 1000 --repeats 10
google-pprof --text ./build/bin/ptests/BenchDemo_13_OffCpuProfiler OffCpu.CoarseLock.gperf/cpu.prof
```

Captured output of the run:

```
Running: taskset -c 0-3 ./build/bin/ptests/BenchDemo_13_OffCpuProfiler --profile gperf --gtest_filter=OffCpu.CoarseLock --threads 3 --cycles 1000 --repeats 10
Note: Google Test filter = OffCpu.CoarseLock
[==========] Running 1 test from 1 test suite.
[----------] Global test environment set-up.
[----------] 1 test from OffCpu
[ RUN      ] OffCpu.CoarseLock
PROFILE: interrupts/evictions/bytes = 85/29/2968
[OffCpu.CoarseLock]  23.772 us/call  CV=6.2%  ~42.1K calls/s  (p10=22.139 p90=26.326 sd=1.497)
[       OK ] OffCpu.CoarseLock (745 ms)
[----------] 1 test from OffCpu (745 ms total)

[----------] Global test environment tear-down
[==========] 1 test from 1 test suite ran. (745 ms total)
[  PASSED  ] 1 test.
```

and of the report, cut after the last function with samples of its own:

```
Using local file ./build/bin/ptests/BenchDemo_13_OffCpuProfiler.
Using local file OffCpu.CoarseLock.gperf/cpu.prof.
Total: 85 samples
      17  20.0%  20.0%       17  20.0% __memcpy_generic
      13  15.3%  35.3%       13  15.3% std::__cxx11::basic_string::_M_data (inline)
      13  15.3%  50.6%       83  97.6% std::thread::_State_impl::_M_run
       8   9.4%  60.0%        8   9.4% std::__cxx11::basic_string::size (inline)
       8   9.4%  69.4%       63  74.1% vernier::bench::demo::joinV1
       7   8.2%  77.6%        7   8.2% std::char_traits::assign (inline)
       3   3.5%  81.2%        3   3.5% __GI___lll_lock_wake
       3   3.5%  84.7%       11  12.9% std::__cxx11::basic_string::capacity (inline)
       2   2.4%  87.1%        2   2.4% futex_wait
       2   2.4%  89.4%       36  42.4% std::__cxx11::basic_string::_M_append (inline)
       2   2.4%  91.8%        2   2.4% std::__cxx11::basic_string::_M_length (inline)
       2   2.4%  94.1%       19  22.4% std::char_traits::copy (inline)
       2   2.4%  96.5%        2   2.4% vernier::bench::PerfCase::contendOnce
       1   1.2%  97.6%        1   1.2% __GI___pthread_mutex_unlock_usercnt
       1   1.2%  98.8%        1   1.2% __gnu_cxx::__normal_iterator::__normal_iterator (inline)
       1   1.2% 100.0%        1   1.2% heap_trim
       ...
```

gperftools' profiler, which [walkthrough 03](03_GPERF_PROFILER.md) reads in
full, samples where the program is 100 times per second of CPU time. It took
85 samples, 0.85 s of CPU time, while the repeats lasted about 0.71 s (ten
repeats of 3,000 calls at 23.772 us): a little more than one thread on a CPU
at a time. The profile is the join's: `joinV1` is on the stack of 63 samples,
74.1%, copying (`__memcpy_generic`) and appending, and below the cut
`addUnderCoarseLock` is on the stack of 66. Thirteen samples fell in the
workers' thread function itself (`std::thread::_State_impl::_M_run`), outside
the join: it holds `contentionRun()`'s start line, where a worker spins on its
CPU until every worker of its repeat is running; five more runs of this
command put 0 to 2 samples there. The lock's own code took a few: waking a
waiting thread (`__GI___lll_lock_wake`, 3), in `futex_wait` (2) and unlocking
(`__GI___pthread_mutex_unlock_usercnt`, 1). Nothing in the profile shows the
workers' sleeps in the lock: 20,586 in step 3's capture, up to 36.6 ms per
worker. A sleeping thread is not on a CPU, and a CPU sampler takes no sample
of it.

The same command with `--gtest_filter='OffCpu.NoSharing'`, run twice, took 57
and 56 samples, 0.57 and 0.56 s of CPU time against the lock's 0.85 s, while
its repeats lasted about 0.22 s: the three threads were on CPUs at once. Both
versions' profiles have the join's functions on top; their time per call
differs about threefold, and the difference is time the threads spent off the
CPU, which only the off-CPU capture shows.

## What Should Reproduce

| Reading                                            | On this rig                                                                                                                | Elsewhere                                                                                                                                     |
| -------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| the lock's sleeps                                  | `__lll_lock_wait` in `__pthread_mutex_lock` under `addUnderCoarseLock`: 19,270 to 21,008 sleeps in each of eleven captures | should match wherever bpftrace's stacks reach the program; without frame pointers they do not ([If It Does Not Match](#if-it-does-not-match)) |
| the coarse lock's other sleeps                     | 16 to 23: the test's own thread in `join`                                                                                  | the same row; how many `join` sleeps varies                                                                                                   |
| no sharing                                         | 17 to 27 sleeps, none under `addUnderCoarseLock`; 0 to 7 of them a worker's, in the C library                              | none under `addUnderCoarseLock` should match; the C library's own waits depend on the library                                                 |
| which workers sleep, and for how long              | with the lock, 20 to 25 of the 30 workers had a row, the others none; a worker that slept, 0.42 to 42.3 ms                 | varies with scheduling                                                                                                                        |
| the test's own thread                              | 605.9 to 651.7 ms with the lock, 202.1 to 242.9 ms with nothing shared: about the measured time                            | follows the measured time                                                                                                                     |
| the sampler                                        | 69 to 85 samples on the coarse lock over six runs, 57 and 56 with nothing shared; the join's functions on top              | the same shape where gperftools samples every thread; the counts depend on the machine                                                        |
| step 1: the lock's time per call over no sharing's | 3.1x here; 2.86x to 3.08x over twelve runs                                                                                 | the same direction wherever each thread has a core; how far depends on the machine                                                            |
| the doctor                                         | 9.7 to 9.8 s; 2.8 s more with `--profile offcpu`                                                                           | depends on how quickly bpftrace starts                                                                                                        |
| absolute times                                     | 21.7 and 7.0 us per call in step 1; 20.2 to 22.0 and 6.6 to 7.7 us over twelve runs                                        | will differ                                                                                                                                   |

The ranges describe one set of runs on this rig, with the governor pinned:
twelve runs of step 1's command, step 1's own and the reference among them;
eleven of each capture command, steps 2 and 4 among them, ten of them in
rounds after a run of step 1's command; six of step 5's sampler command and
two of its no-sharing form; and five runs of the doctor, and two with
`--profile offcpu`. They describe those runs; they are not a bound a run has
to meet, and another run of the same command can land outside them.

## If It Does Not Match

- **The doctor and the run say bpftrace supports only the root user.**
  Without `BENCH_SUDO=1`, the doctor's offcpu row reads, the rest of its
  output cut as `...`,

  ```
    ...
    [FAIL] offcpu     denied: the off-CPU script could not attach as the current user: ERROR: bpftrace currently only supports running as the root user.
               Set BENCH_SUDO=1 with a scoped sudoers grant for /usr/bin/bpftrace and /usr/bin/kill, or run as root.
    ...
  ```

  and step 2's command prints, when the test starts (the lines before and
  after cut as `...`),

  ```
  ...
  [FAIL] Profiler 'offcpu': denied: the off-CPU script could not attach as the current user: ERROR: bpftrace currently only supports running as the root user.
     Set BENCH_SUDO=1 with a scoped sudoers grant for /usr/bin/bpftrace and /usr/bin/kill, or run as root.
     Nothing is collected for this request; the run will fail (exit status 4 if the tests pass).
  ...
  ```

  then measures as usual, writes no capture and ends with the request's
  failure, in its last lines:

  ```
  ...
  [profile] --profile offcpu failed; the run exits with status 4:
  [profile]   offcpu: denied: the off-CPU script could not attach as the current user: ERROR: bpftrace currently only supports running as the root user.

  Error: the requested profile failed (the benchmark's report above says why); the benchmark exited with status 4
  ```

  The benchmark exits with status 4, and `bench run` with status 1. bpftrace
  0.23.2 checks for the root user itself. The hint's first way, `BENCH_SUDO=1`
  with a grant, is the one this page runs ([Needs](#what-is-off-cpu-profiling));
  as root, the backend runs bpftrace directly, without sudo.

- **In this project's dev container, the tracepoint is not found.** The dev
  container (`docker compose run dev`: Ubuntu 24.04, bpftrace 0.20.2) mounts
  no tracefs. There the doctor's row reads

  ```
    [FAIL] offcpu     unsupported: the off-CPU script: stdin:1-2: ERROR: tracepoint not found: sched:sched_switch
               The kernel lacks a probe the script uses (bpftrace's message names it), or tracefs is not mounted: mount -t tracefs tracefs /sys/kernel/tracing.
  ```

  and step 2's command without `--taskset`, on the container's own build,
  prints

  ```
  [FAIL] Profiler 'offcpu': unsupported: the off-CPU script: stdin:1-2: ERROR: tracepoint not found: sched:sched_switch
     The kernel lacks a probe the script uses (bpftrace's message names it), or tracefs is not mounted: mount -t tracefs tracefs /sys/kernel/tracing.
     Nothing is collected for this request; the run will fail (exit status 4 if the tests pass).
  ```

  measures as usual, writes no capture folder and fails the same way, with
  status 4. The dev container is privileged, and
  `sudo mount -t tracefs tracefs /sys/kernel/tracing` inside it mounts tracefs;
  the doctor then names the next obstacle, the container's own PID namespace.

- **The script never acknowledges its arm probe, and the line names a PID
  namespace.** In a PID namespace of its own, as in a container started
  without `--pid=host`, bpftrace does not number the benchmark's threads as
  the benchmark does, so the script never sees the arm thread it waits for,
  and the check refuses the request. On this rig, with the benchmark run as
  the user in a PID namespace made with
  `sudo unshare --pid --fork --mount-proc`, the doctor's offcpu row reads,
  the rest of its output cut as `...`,

  ```
    ...
    [FAIL] offcpu     unsupported: the off-CPU script ran through sudo -n (BENCH_SUDO=1) but did not acknowledge its arm probe within 4000 ms; this process runs in PID namespace pid:[4026532587], not the host's, and offcpu traces only from the host's PID view
               Run the benchmark on the host, or in a container started with --pid=host.
    ...
  ```

  and step 2's command prints the same reason as
  `[FAIL] Profiler 'offcpu': unsupported: ...`, followed by
  `Run the benchmark on the host, or in a container started with --pid=host.`
  and the line that the run will fail, writes no capture and fails with status
  4; the dev container with tracefs mounted gives the same lines with its own
  namespace. Run the benchmark on the host, or start the container with
  `--pid=host`.

- **`no thread of this process went to sleep while the capture was armed`
  instead of `stacks written`.** That is a capture checked from its arm to
  its stop in which no thread of the benchmark slept, not a failure. On this
  rig, demo 01's single-threaded `BasicWorkflow.JoinV1`, measured after
  `BasicWorkflow.JoinV0` in one run under `--profile offcpu`, printed

  ```
  [offcpu] no thread of this process went to sleep while the capture was armed; the tracer's output is in ./BasicWorkflow.JoinV1.offcpu/offcpu.txt
  ```

  and its `offcpu.txt` held the two lines and `@armed: 2`, no stack: the
  join never sleeps. `JoinV0`, the first case of that run, printed the same
  line.

- **`completion: unusable: the tracer's output ... is incomplete` instead of
  `stacks written`.** On this rig, with bpftrace 0.23.2, a capture can come
  back incomplete when the tracer shuts down and turns its stacks into names:
  its dump ends before the `@recorded` line, or a stack entry prints without
  frames and the tracer's error file names a stack it could not look up. The
  cause is not established beyond an intermittent problem in the tracer while
  it symbolizes the stacks at its exit. The backend reports such a capture as
  unusable even if the tracer exited 0, prints no `stacks written` line, and
  keeps the capture folder, its dump and its error file as the tracer left
  them. Once its tests pass, the benchmark ends with status 4 (a failing
  test's status comes first) and `bench run` with status 1. Keep that folder
  and run the command again with `--profile-output-dir` naming a new
  directory, so that the new capture cannot replace the failed one. If
  captures keep failing, keep the runs' output, their capture folders and the
  versions of bpftrace, the kernel and Vernier for diagnosis.

- **The stacks stop after a frame or two and name nothing of the demo.**
  bpftrace's user stacks follow frame pointers, and a function built without
  them breaks the walk. Where the C library sets up no frame pointer in its
  lock and futex waits, as Ubuntu 22.04's does on x86-64, and the demo's
  build sets up none either, the stacks hold a frame or two, often addresses
  bpftrace cannot name, and none reaches `addUnderCoarseLock` or the test.
  Where bpftrace printed every frame of a stack as an address, the backend
  names those frames in `offcpu.txt` from the objects the benchmark has
  loaded, where one holds them; that does not make the stack any longer.
  The capture itself is whole, and the run prints `stacks written`: only the
  stacks are short. On this rig they run from the C library to `_start` and
  `thread_start` (step 3).

## Check Against the Reference

A capture from this rig is committed with the demo:

```bash
bench compare src/bench/demo/reference/pi4/16_offcpu_profiler.csv run.csv
```

Output for step 1's `run.csv`; the CLI prints the header in bold and the
labels in colour, which is not reproduced here:

```

Test                   Baseline     Candidate       Delta         %   Base CV   Cand CV        Result
-----------------  ------------  ------------  ----------  --------  --------  --------  ------------
OffCpu.CoarseLock      22.03210      21.65880    -0.37330     -1.7%      7.5%      5.2%  neutral
OffCpu.NoSharing        7.67909       7.03864    -0.64045     -8.3%     17.9%     18.7%  IMPROVEMENT

  1 improvement(s)  1 neutral

  Labels compare the median change against the 5.0% threshold.
  They describe the difference between two runs, not a significance test;
  the CV of each run is its own spread, not the spread between the runs.
```

The reference is step 1's command run by the same binary on this board under
the same settings. Nothing changed between the two runs, yet the version that
shares nothing came out 8.3% faster, past the 5% threshold, so its row reads
`IMPROVEMENT`; the lock's moved -1.7% and reads `neutral`. That is this pair
of runs, not a property of the code. Both CSVs' `hostname` cells hold the
board's host name, `raspberrypi`. As the note under the table says, a label
compares two runs' medians; it is not a significance test, and `Base CV` and
`Cand CV` are each run's own spread, which says nothing about the spread
between runs: the reference's 17.9% for no sharing is the spread of that
run's ten repeats, above the 10% threshold, so the reference's no-sharing row
is marked unstable (`stable` is 0), as step 1's is. Over twelve runs of
step 1's command, the reference and step 1's run among them, the no-sharing
median ranged from 6.62 to 7.68 us, 16.0%, and the lock's from 20.19 to
22.03 us, 9.1%, with nothing changed: the no-sharing median is the noisiest
measurement on this page, and a run of unchanged code can land on either side
of the threshold. Read the medians and their ratio, not the label. The CSV
holds times only; what the capture found is checked by
`OffCpu.CapturesTheLockWait`, below.

## What Keeps This Page True

Three things check what this page shows, and all fail loudly:

- `OffCpu.CapturesTheLockWait`, in a test program of its own beside the demo
  ([`13_OffCpuProfiler_uTest.cpp`](../cpu/utst/13_OffCpuProfiler_uTest.cpp),
  built as `TestDemoOffCpu`), runs the demo binary under `--profile offcpu`
  with `BENCH_SUDO=1`, as steps 2 and 4 do, on each case with
  `--threads 3 --cycles 200 --repeats 3`, and reads the two captures. It
  fails unless each case runs to its end with one `[offcpu]` line,
  `stacks written` (or, for no sharing, the line for a capture in which
  nothing slept); unless the two acknowledgements name the demo's process,
  the arm a thread other than its first and the stop its first thread, the
  arm first; unless the dump holds `@armed: 2` and no `@start` line, with
  `@recorded` equal to the stop's count and no more than the stacks' sum, and
  no stack in the backend's own code, whose waits run under the reserved
  names; and unless the coarse lock's capture holds sleeps in the lock under
  `addUnderCoarseLock` and the no-sharing capture none. How long anything
  slept, how often and which workers slept are scheduling and are not
  checked. Were `addUnderCoarseLock` left for the compiler to inline, no
  stack would name the function, and the check would fail. It skips before
  anything runs in a PID namespace other than the host's (this project's
  container has one), where bpftrace is not installed, and without root or
  sudo; where the run says offcpu could not trace, quoting the run's line,
  which ends with sudo's or bpftrace's own words, once the run has failed with
  status 4, as a request that cannot collect does; and, once both captures
  have passed their checks, where no stack reaches the demo's test body,
  quoting the stacks, as where frame pointers are missing (above). Beside it,
  `OffCpuCaptureReadingTest` holds that reading to two captures and three
  notices from this rig, and `OffCpuTotalsTest` runs each version through
  `contentionRun()` with four threads, 25 calls per thread and three
  repeats, and fails unless the total holds every call's joined length.
- The backend's own tests drive it with a stand-in for bpftrace, in
  `TestBenchComponent` (`BpfCheckTest.OffCpu*`, `OffCpuCaptureTest.*`) and through
  the CLI (`ReadinessCli.Offcpu*`): a capture whose tracer never
  acknowledges, acknowledges for another process or thread, ends before the
  stop, cannot be stopped or leaves its dump cut short is reported as
  failed, never as `stacks written`.
- The example's unit tests hold `joinV0` and `joinV1` to the same answers,
  under the `demo` label.

The demo's check runs under the `demo` label, the traced check also under
`bpftrace`, which runs it and demo 09's traced check:

```bash
ctest --test-dir build -L demo
ctest --test-dir build -L bpftrace
```

On this rig the `demo` label selects 161 tests, and none fails: four skip,
each saying why: the two jemalloc checks, because the jemalloc loaded is built
without profiling; the RAPL check, which needs an Intel CPU; and the Compute
Sanitizer helper's run under the tool, which is not on `PATH`. The `bpftrace`
label selects the two traced checks, and both pass. The demo's two timing
tests are not registered: what they measure belongs to the machine they run
on.

## See Also

- [Demo 9 (bpftrace)](09_BPFTRACE_PROFILER.md) -- the same tracer, on
  other kernel events
- [Demo 6 (Thread Scaling)](06_THREAD_SCALING.md) -- what a call
  costs while other threads make it, under one lock held for the whole
  call and with nothing shared, measured with `contentionRun()`
- [Demo 20 (Helgrind)](20_HELGRIND_PROFILER.md) -- data races between
  threads that share a total
- [Demo 3 (gperftools)](03_GPERF_PROFILER.md) -- the CPU sampler of step 5,
  on one thread
- [CPU guide: off-CPU profiling](../../docs/CPU_GUIDE.md#off-cpu-profiling-where-threads-sleep)
- [Reference rigs](../../docs/rigs/README.md) -- what a rig is, and what
  reproduces on one
- [Demos README](../README.md) -- every demo, and the contract each
  walkthrough meets
