# Demo 08: Intel RAPL -- the Energy a Call Costs

**Reference rig:** none. RAPL needs an Intel CPU, and neither reference rig
has one ([Reference Rigs](../../docs/rigs/README.md)).
**Machine:** an x86-64 laptop with an Intel Core Ultra 7 165H, Ubuntu
22.04.5, Linux 6.8.0, `intel_pstate` with governor `powersave`, energy
preference `performance` and power profile `performance`, on AC power;
timing pinned to CPU 10, one of its performance cores. It is a laptop shared
with other work, not a reference: steps 1 to 4 ran one after another with no
build or test running, at a one-minute load average of 8.90 before them and
5.49 after ([Validate the Energy Steps](#validate-the-energy-steps)).
**Build:** Release, on the laptop itself ([Prerequisites](#prerequisites)).
**Example:** [`join`](../examples/join/inc/Join.hpp) (see [Shared Workloads](../README.md#5-shared-workloads))

**The energy steps run as root on this laptop's Intel Core Ultra 7 165H,
which is not a reference rig.** Over five runs of step 3's command, JoinV0's
estimated energy per call was 33.4 to 36.1 times JoinV1's, 36.1 times in the
run step 3 shows. JoinV1 does less work
([The Example](#the-example)), so its calls are shorter, and the ratio of the
estimates is the two versions' time ratio multiplied by the ratio of the
power the package drew over their windows. Five runs on one laptop show those
ratios, not what another machine gives: measure both versions' time per
call and power on yours. The joules and watts belong to this package, its
settings and the other work running on it. Steps 1 and 2 are captured as an
ordinary user: the time per call, and what a run without access does.
[Validate the Energy Steps](#validate-the-energy-steps) gives the measurements
that check steps 3 and 4. The page meets the walkthrough contract in
[the demo README](../README.md#7-reference-rigs-and-the-demo-contract) only
in part, and says so where it applies.

## Overview

A timer says how long a call takes. RAPL says how much energy the processor
package used while the calls ran, and from that and the median time per call
Vernier estimates the energy a call costs. This walkthrough measures the two
versions of the `join` example, which build the same string 30 times apart in
time on this laptop, under Vernier's `rapl` backend. Step 1 measures them;
step 2 shows what an ordinary user gets: a run that refuses, says why, and
fails; steps 3 and 4 measure the energy with access, and read the report.

## What is RAPL?

RAPL (Running Average Power Limit) is a set of model-specific registers on
Intel CPUs. One of them, `MSR_PKG_ENERGY_STATUS` (0x611), counts the energy
package 0 has used, in units that another register, `MSR_RAPL_POWER_UNIT`
(0x606), gives, and the backend decodes. On this laptop the kernel's powercap
interface, which any user can read, puts the counter's range at 262,143,328,850
uJ over 2^32 counts: 61.035 uJ a count, 2^-14 J. Linux reads model-specific
registers through the `msr` driver's device, `/dev/cpu/0/msr` for CPU 0,
which is in package 0.

- **Scope:** the whole package, every core, cache and the integrated graphics,
  whatever runs on them, not the test's thread alone; nothing outside the
  package (no DRAM counter is read, and no other device). A quiet machine
  makes the reading cleaner. It does not make a package counter an
  attribution to one process.
- **Resolution:** the counter is 32 bits wide; at this laptop's unit it wraps
  after 262,144 J, which takes more than half an hour even at the package's
  short-term limit (115 W here). A window's delta is its energy only when the
  window uses less than those 262,144 J (2^32 counts).
- **Overhead:** two register reads per measured window, before the first
  repeat and after the last, outside the timed calls.
- **Not for:** where the energy goes inside a function (use a profiler for
  time: [02](02_PERF_PROFILER.md), [03](03_GPERF_PROFILER.md)), CPUs that
  are not Intel's (ARM boards, AMD), or the whole machine's power.

**In Vernier:** `--profile rapl` reads the package counter before and after
each measured window and writes `<Test>.rapl/energy.txt` under the output
root (`--profile-output-dir`, or the working directory), one numbered section
per window, then prints a summary that names the file. The CSV gets no
energy columns: a row's `profileDir` names its case's folder. Before the first
case, the backend opens the device and reads both registers; if it cannot, the
run says why (`denied`, `missing`, `unsupported`), creates no folder, and
fails with exit status 4 once its tests pass.

**Needs:** an Intel CPU, the `msr` driver loaded (`sudo modprobe msr`), and a
process that may read `/dev/cpu/0/msr`: root, or a process with
CAP_SYS_RAWIO, which the driver checks, that also has read permission on the
device, which the capability does not grant (the device is
`crw------- root root` by default). Vernier does not raise its privileges for
RAPL. In a container the device must be passed in and the process inside must
meet the same two requirements
([Docker setup](../../docs/DOCKER_SETUP.md#rapl-energy-profiling)).

## Prerequisites

Build Release on the machine that will measure, with its own toolchain (the
build used here, run in the repository's top folder):

```bash
cmake --preset native-linux-release -B build -DVERNIER_BUILD_GPU=OFF
cmake --build build
source build/.env     # puts the bench CLI on PATH
```

## The Example

The two versions of the shared [`join`](../examples/join/inc/Join.hpp)
example, which [walkthrough 01](01_BASIC_WORKFLOW.md#the-example) explains:
`joinV0` rebuilds the string through temporaries for every part, `joinV1`
measures the answer, reserves once and appends in place. Both return the same
string; the example's unit tests hold them to that.

The demo, [`cpu/08_RaplProfiler_Demo.cpp`](../cpu/08_RaplProfiler_Demo.cpp),
measures each in its own test over 1,000 words, the profiler guard creating
the profiler `--profile rapl` asks for:

```cpp
PERF_THROUGHPUT(RaplProfiler, JoinV0) {
  PERF_GUARD(perf);

  const auto PARTS = demo::makeParts(PART_COUNT, PART_SEED);
  ASSERT_EQ(demo::joinV0(PARTS, SEPARATOR).size(), demo::joinedSize(PARTS));

  volatile std::size_t sink = 0;
  perf.warmup([&] { sink = demo::joinV0(PARTS, SEPARATOR).size(); });
  perf.throughputLoop([&] { sink = demo::joinV0(PARTS, SEPARATOR).size(); }, "join_v0");
}
```

`RaplProfiler.JoinV1` is the same with `joinV1`. A window of about two
seconds a case (`--target-time 100ms --repeats 20`) holds some 1,700 of the
counter's updates: on this laptop the counter changed 429 times in
half a second, four times that in two seconds, a median 1.131 ms apart, close
to the once a millisecond Intel documents
([Validate the Energy Steps](#validate-the-energy-steps)).

## Step 1: Measure

```bash
taskset -c 10 ./build/bin/ptests/BenchDemo_08_RaplProfiler \
  --target-time 100ms --repeats 20 --csv rapl_timing.csv
```

Captured output (the harness's progress line, which it overwrites, left out):

```
[==========] Running 2 tests from 1 test suite.
[----------] Global test environment set-up.
[----------] 2 tests from RaplProfiler
[ RUN      ] RaplProfiler.JoinV0
[target-time] 100.000 ms -> cycles=894 (calibrated 111.7923 us/call, batch of 16)
[RaplProfiler.JoinV0]  114.921 us/call  CV=1.0%  ~8.7K calls/s  (p10=114.293 p90=116.385 sd=1.094)
[       OK ] RaplProfiler.JoinV0 (2080 ms)
[ RUN      ] RaplProfiler.JoinV1
[target-time] 100.000 ms -> cycles=26285 (calibrated 3.8044 us/call, batch of 512)
[RaplProfiler.JoinV1]  3.840 us/call  CV=0.7%  ~260.4K calls/s  (p10=3.825 p90=3.886 sd=0.027)
[       OK ] RaplProfiler.JoinV1 (2026 ms)
[----------] 2 tests from RaplProfiler (4107 ms total)

[----------] Global test environment tear-down
[==========] 2 tests from 1 test suite ran. (4107 ms total)
[  PASSED  ] 2 tests.

=====================================================================
Test                  Median (us)     CV%     Calls/s  Status
---------------------------------------------------------------------
RaplProfiler.JoinV0       114.921    1.0%        8.7K  OK
RaplProfiler.JoinV1         3.840    0.7%      260.4K  OK
---------------------------------------------------------------------
2 tests | 2 stable | 0 unstable
```

JoinV0 takes 114.9 us a call and JoinV1 3.8 us, 30 times less
(114.921 / 3.840), each with a spread of about one percent (CV 1.0% and
0.7%). Each window is about two seconds (894 and 26,285 calls a repeat, 20
repeats). That ratio is what the estimates of energy per call in step 3
should follow, unless the package draws very different power for the two.

## Step 2: Check Access

As the same ordinary user, ask the doctor about the request:

```bash
bench doctor ./build/bin/ptests/BenchDemo_08_RaplProfiler --profile rapl
```

The `rapl` row, and the row for the selected request, captured (the other
backends' rows left out):

```
  [FAIL] rapl       denied: cannot open /dev/cpu/0/msr: Permission denied
             RAPL needs access set up beforehand, and Vernier does not raise its privileges: run as root, or give the process CAP_SYS_RAWIO (the msr driver checks it) and read access to /dev/cpu/0/msr (the capability does not grant it).
...
  Selected request: --profile rapl
  [FAIL] rapl       denied: cannot open /dev/cpu/0/msr: Permission denied
             RAPL needs access set up beforehand, and Vernier does not raise its privileges: run as root, or give the process CAP_SYS_RAWIO (the msr driver checks it) and read access to /dev/cpu/0/msr (the capability does not grant it).
```

Then run it anyway:

```bash
bench run ./build/bin/ptests/BenchDemo_08_RaplProfiler --taskset 10 \
  --profile rapl --target-time 100ms --repeats 20
```

Captured output:

```
Running: taskset -c 10 ./build/bin/ptests/BenchDemo_08_RaplProfiler --target-time 100ms --repeats 20 --profile rapl
[==========] Running 2 tests from 1 test suite.
[----------] Global test environment set-up.
[----------] 2 tests from RaplProfiler
[ RUN      ] RaplProfiler.JoinV0

[FAIL] Profiler 'rapl': denied: cannot open /dev/cpu/0/msr: Permission denied
   RAPL needs access set up beforehand, and Vernier does not raise its privileges: run as root, or give the process CAP_SYS_RAWIO (the msr driver checks it) and read access to /dev/cpu/0/msr (the capability does not grant it).
   Nothing is collected for this request; the run will fail (exit status 4 if the tests pass).

[target-time] 100.000 ms -> cycles=900 (calibrated 111.1069 us/call, batch of 16)
[RaplProfiler.JoinV0]  113.452 us/call  CV=0.9%  ~8.8K calls/s  (p10=112.814 p90=115.124 sd=1.051)
[       OK ] RaplProfiler.JoinV0 (2068 ms)
[ RUN      ] RaplProfiler.JoinV1
[target-time] 100.000 ms -> cycles=32019 (calibrated 3.1231 us/call, batch of 256)
[RaplProfiler.JoinV1]  3.656 us/call  CV=9.9%  ~273.5K calls/s  (p10=3.545 p90=3.874 sd=0.373)
[       OK ] RaplProfiler.JoinV1 (2416 ms)
[----------] 2 tests from RaplProfiler (4484 ms total)

[----------] Global test environment tear-down
[==========] 2 tests from 1 test suite ran. (4484 ms total)
[  PASSED  ] 2 tests.

[profile] --profile rapl failed; the run exits with status 4:
[profile]   rapl: denied: cannot open /dev/cpu/0/msr: Permission denied
...
Error: the requested profile failed (the benchmark's report above says why); the benchmark exited with status 4
```

The doctor and the run give the same answer, because they make the same
decision: the backend opened `/dev/cpu/0/msr` and the device's mode refused
this user. The tests still ran and passed, timed as in step 1, but nothing
was collected: the run wrote no `RaplProfiler.*.rapl` folder, and the
benchmark exited with status 4 (`bench run` itself exits 1, reporting it). A
run that measures without energy is not reported as one that measured it.

## Step 3: Measure the Energy

With access, as root here:

```bash
sudo "$(command -v bench)" run ./build/bin/ptests/BenchDemo_08_RaplProfiler \
  --taskset 10 --profile rapl --target-time 100ms --repeats 20 --csv rapl.csv
```

Captured output, one of five runs of this command, listed first under
[Validate the Energy Steps](#validate-the-energy-steps):

```
Running: taskset -c 10 ./build/bin/ptests/BenchDemo_08_RaplProfiler --csv rapl.csv --target-time 100ms --repeats 20 --profile rapl
[==========] Running 2 tests from 1 test suite.
[----------] Global test environment set-up.
[----------] 2 tests from RaplProfiler
[ RUN      ] RaplProfiler.JoinV0
[target-time] 100.000 ms -> cycles=902 (calibrated 110.8381 us/call, batch of 16)
[RaplProfiler.JoinV0]  114.019 us/call  CV=1.7%  ~8.8K calls/s  (p10=113.182 p90=116.609 sd=1.912)

=== Energy Measurement (RAPL, package 0) ===
Window:              1
Energy consumed:     72.579 Joules
Average power:       35.11 Watts
Energy per op:       4.004 mJ/call (average power x median call time)
Duration:            2.067 seconds
Scope:               package 0, every core included; nothing outside it
Report:              ./RaplProfiler.JoinV0.rapl/energy.txt

[       OK ] RaplProfiler.JoinV0 (2080 ms)
[ RUN      ] RaplProfiler.JoinV1
[target-time] 100.000 ms -> cycles=28290 (calibrated 3.5348 us/call, batch of 512)
[RaplProfiler.JoinV1]  3.555 us/call  CV=1.2%  ~281.3K calls/s  (p10=3.519 p90=3.630 sd=0.041)

=== Energy Measurement (RAPL, package 0) ===
Window:              1
Energy consumed:     62.894 Joules
Average power:       31.19 Watts
Energy per op:       0.111 mJ/call (average power x median call time)
Duration:            2.017 seconds
Scope:               package 0, every core included; nothing outside it
Report:              ./RaplProfiler.JoinV1.rapl/energy.txt

[       OK ] RaplProfiler.JoinV1 (2020 ms)
[----------] 2 tests from RaplProfiler (4101 ms total)

[----------] Global test environment tear-down
[==========] 2 tests from 1 test suite ran. (4101 ms total)
[  PASSED  ] 2 tests.

=====================================================================
Test                  Median (us)     CV%     Calls/s  Status
---------------------------------------------------------------------
RaplProfiler.JoinV0       114.019    1.7%        8.8K  OK
RaplProfiler.JoinV1         3.555    1.2%      281.3K  OK
---------------------------------------------------------------------
2 tests | 2 stable | 0 unstable
```

For each case the backend read the counter before the first repeat and after
the last, printed its summary, and wrote `RaplProfiler.JoinV0.rapl/energy.txt`
and `RaplProfiler.JoinV1.rapl/energy.txt` in the working directory. Run with
`sudo`, the folders and the CSV belong to root. The window spans the measured
repeats and the harness's summary and row for the case, which end before the
second reading: JoinV0's window is 2.067 seconds of the test's 2080 ms.

The report's energy per call is an estimate for a call of median duration at
the window's average package power: that power times the median time per
call. JoinV0's is 4.004 mJ and JoinV1's 0.111 mJ, 36.1 times less
(4.004 / 0.111). The median time per call fell 32.1 times
(114.019 / 3.555); the rest is the package's power, 35.11 W over JoinV0's
window against 31.19 W over JoinV1's, 1.126 times as much
(32.1 x 1.126 = 36.1). With no test running, the package drew 28.655 W
before the five runs and 33.495 W after them
([Validate the Energy Steps](#validate-the-energy-steps)): JoinV0's window
drew more than both, JoinV1's more than the first and less than the second.
The estimates include whatever else the package drew, which is not constant,
and neither is what the calls alone added. Nor is an estimate an equal share
of the window's energy: the calls' mean time can differ from their median,
and the window also holds work that is not a measured call. In this run the
two nearly agree: JoinV0's 72.579 J over its 18,040 calls (902 a repeat, 20
repeats) is 4.023 mJ a call, 0.5% more than its estimate.

## Step 4: Read the Report

JoinV0's report from that run, `RaplProfiler.JoinV0.rapl/energy.txt`:

```
=== RAPL Energy Measurement ===
Test: RaplProfiler.JoinV0
CPU: Intel(R) Core(TM) Ultra 7 165H
Family: 6, Model: 170
Scope: package 0, read through /dev/cpu/0/msr (MSR 0x611): every core, cache and the integrated graphics of the package, whatever runs on them; nothing outside the package
Counter: 32 bits, wrapping after 262144.000 J at this unit; a window's delta is its energy only when the window uses less than that
Energy per operation: the window's average package power x its median time per call

--- Window 1 ---
Energy consumed: 72.578735 J
Duration: 2.066943 s
Average power: 35.114048 W
Energy per operation: 4.003659 mJ/call
Median time per call: 114.019 us
Energy unit: 61.0352 uJ
Start counter: 4170440369
End counter: 4171629499
Delta counter: 1189130
```

It holds a header, then one numbered section per measured window, in the
order of the case's CSV rows:

| Field                                           | What it is                                                               |
| ----------------------------------------------- | ------------------------------------------------------------------------ |
| `Scope`                                         | package 0, read through `/dev/cpu/0/msr` (MSR 0x611); nothing off it     |
| `Counter`                                       | 32 bits, the energy at which it wraps at this unit                       |
| `Energy per operation`                          | (in the header) its definition: average package power x median call time |
| `Energy consumed`                               | the window's counter delta in units, in joules                           |
| `Duration`                                      | the window's wall-clock duration, in seconds                             |
| `Average power`                                 | energy over duration, in watts                                           |
| `Energy per operation`                          | average power x `Median time per call`, in millijoules a call            |
| `Energy unit`                                   | one count, in microjoules (from MSR 0x606)                               |
| `Start counter`, `End counter`, `Delta counter` | the counter's low 32 bits at each end, and their difference              |

The section's numbers follow from one another: 1,189,130 counts of
61.0352 uJ are 72.579 J; over 2.066943 s that is 35.114 W; and 35.114048 W
for a median call of 114.019 us is 4.0037 mJ, the report's 4.003659 rounded.
A window over which the counter did not advance says so in its section. Read
the estimated energy per call against time per call: JoinV1's is a fraction
of JoinV0's, by about the time ratio unless the package's power differs much
between the two, and each version's average power says whether it does, as
step 3 shows.

## What Should Reproduce

| Reading                                   | On this laptop                                                                                                                      | Elsewhere                                                                                                              |
| ----------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| JoinV0 / JoinV1 time per call             | 30x (114.9 / 3.8 us), step 1                                                                                                        | same direction; size depends on CPU and allocator                                                                      |
| the refusal without access                | `denied`, exit status 4, no folder (step 2)                                                                                         | the cause of that machine: denied, missing, unsupported                                                                |
| JoinV0 / JoinV1 estimated energy per call | 36.1x (4.004 / 0.111 mJ), step 3; 33.4x to 36.1x over five runs                                                                     | measure both versions' time and power there: the estimates' ratio is their time ratio times their windows' power ratio |
| joules and watts                          | JoinV0's estimate 3.893 to 4.004 mJ a call, JoinV1's 0.111 to 0.117, at 31.19 to 35.25 W; with no test running, 28.655 and 33.495 W | depend on the machine, its state and other load on the package                                                         |

The ranges are five runs of step 3's command, one after
another ([Validate the Energy Steps](#validate-the-energy-steps)). They
describe those runs, not a bound another run has to meet.

## If It Does Not Match

- **`denied`**, as in step 2: the process may not read the device. Run as
  root, or give it CAP_SYS_RAWIO and read permission on the device; see
  [troubleshooting](../../docs/TROUBLESHOOTING.md#rapl-energy-measurement-fails).
- **`missing`**: the `msr` driver is not loaded (`sudo modprobe msr`), or a
  container was started without the device (`--device /dev/cpu/0/msr`). The
  notice reads
  `missing: cannot open /dev/cpu/0/msr: No such file or directory; the msr driver provides it`.
- **`unsupported`**: an ARM board, such as the reference rigs, where the
  backend prints
  `unsupported: rapl reads Intel's RAPL energy registers, and /proc/cpuinfo names no CPU vendor here`
  (the line its unit test holds for an ARM CPU); an AMD CPU names its
  vendor instead. A CPU that does not implement the register is
  `unsupported` too, naming the read that failed.
- **A counter that did not advance** over a window: the report says so;
  that window measured no energy.
- **Numbers far from another run's:** other work on the package is in the
  reading. Measure on a quiet machine, and compare runs taken back to back
  with the same settings.

## Validate the Energy Steps

Steps 1 to 4 ran one after another on this laptop with no build or test
running, steps 3 and 4 with access, as root; the one-minute load average read
8.90 before them and 5.49 after:

```
load average: 8.90 9.20 7.96 7/3217 3333265
...
load average: 5.49 8.18 7.68 3/3190 3340256
```

Read outside Vernier, over ten seconds with no test running, before and after
the runs: the energy register and the kernel's powercap counter side by side;
then the register's unit, and the times between the counter's updates:

```
window: 10.010 s
register 0x611: 4159217942 -> 4163917483: 4699541 counts, 286.837219 J, 28.655 W
powercap package-0 energy_uj: 253857867089 -> 254144703574: 286.836485 J, 28.655 W
register / powercap: 1.000003
...
register 0x606: energy-status unit 14
energy unit from the register: 61.035156250 uJ
powercap max_energy_range_uj: 262143328850
powercap range / 2^32: 61.034999986 uJ
register unit / powercap unit: 1.000002560
...
reads: 233993 in 0.500 s; the counter changed 429 times
ms between changes: min 0.931, median 1.131, max 1.953
...
window: 10.010 s
register 0x611: 4184564449 -> 4190057530: 5493081 counts, 335.271057 J, 33.495 W
powercap package-0 energy_uj: 255404891144 -> 255740161343: 335.270199 J, 33.495 W
register / powercap: 1.000003
```

The register and powercap agree on the energy and on the unit to within 3
parts in a million (1.000003 and 1.000002560). With no test running, the
package drew 28.655 W before the runs and 33.495 W after them: what it draws
besides a test is in every window below, and it is not constant.

Step 3's command ran five times in a row. Each run's two cases, in order (the
first run is step 3's; the harness's progress line, which it overwrites, left
out):

```
[RaplProfiler.JoinV0]  114.019 us/call  CV=1.7%  ~8.8K calls/s  (p10=113.182 p90=116.609 sd=1.912)
Average power:       35.11 Watts
Energy per op:       4.004 mJ/call (average power x median call time)
[RaplProfiler.JoinV1]  3.555 us/call  CV=1.2%  ~281.3K calls/s  (p10=3.519 p90=3.630 sd=0.041)
Average power:       31.19 Watts
Energy per op:       0.111 mJ/call (average power x median call time)

[RaplProfiler.JoinV0]  112.533 us/call  CV=1.3%  ~8.9K calls/s  (p10=111.340 p90=115.208 sd=1.471)
Average power:       34.59 Watts
Energy per op:       3.893 mJ/call (average power x median call time)
[RaplProfiler.JoinV1]  3.583 us/call  CV=2.1%  ~279.1K calls/s  (p10=3.520 p90=3.665 sd=0.076)
Average power:       31.54 Watts
Energy per op:       0.113 mJ/call (average power x median call time)

[RaplProfiler.JoinV0]  112.775 us/call  CV=1.3%  ~8.9K calls/s  (p10=111.926 p90=114.540 sd=1.471)
Average power:       35.25 Watts
Energy per op:       3.975 mJ/call (average power x median call time)
[RaplProfiler.JoinV1]  3.608 us/call  CV=4.0%  ~277.2K calls/s  (p10=3.534 p90=3.943 sd=0.147)
Average power:       31.48 Watts
Energy per op:       0.114 mJ/call (average power x median call time)

[RaplProfiler.JoinV0]  113.109 us/call  CV=0.9%  ~8.8K calls/s  (p10=112.262 p90=114.692 sd=1.026)
Average power:       34.70 Watts
Energy per op:       3.925 mJ/call (average power x median call time)
[RaplProfiler.JoinV1]  3.583 us/call  CV=3.8%  ~279.1K calls/s  (p10=3.526 p90=3.876 sd=0.138)
Average power:       31.91 Watts
Energy per op:       0.114 mJ/call (average power x median call time)

[RaplProfiler.JoinV0]  112.323 us/call  CV=1.3%  ~8.9K calls/s  (p10=110.867 p90=114.430 sd=1.414)
Average power:       34.79 Watts
Energy per op:       3.908 mJ/call (average power x median call time)
[RaplProfiler.JoinV1]  3.570 us/call  CV=2.1%  ~280.1K calls/s  (p10=3.517 p90=3.668 sd=0.074)
Average power:       32.77 Watts
Energy per op:       0.117 mJ/call (average power x median call time)
```

The time per call moved little: 112.323 to 114.019 us for JoinV0, 3.555 to
3.608 us for JoinV1. The package's power moved more over JoinV1's windows,
31.19 to 32.77 W, than over JoinV0's, 34.59 to 35.25 W, and the estimates of
energy per call, each the power times the median, moved with both: 3.893 to
4.004 mJ for JoinV0, 0.111 to 0.117 mJ for JoinV1. JoinV0's estimate over
JoinV1's, run by run, is 36.1, 34.5, 34.9, 34.4 and 33.4 times
(4.004 / 0.111, 3.893 / 0.113, 3.975 / 0.114, 3.925 / 0.114 and
3.908 / 0.117). Where the ratio fell furthest, in the fifth run, JoinV1's
window drew 32.77 W, the most of its five: against step 3's run, the time
ratio fell from 32.1 to 31.5 (112.323 / 3.570) and the power ratio from 1.126
to 1.062 (34.79 / 32.77). The package's power moved the ratio more than the
versions' times did.

The same case over two window lengths, JoinV0 alone with 50 ms and 200 ms a
repeat (the progress line left out):

```
[target-time] 50.000 ms -> cycles=453 (calibrated 110.3094 us/call, batch of 16)
[RaplProfiler.JoinV0]  111.662 us/call  CV=0.9%  ~9.0K calls/s  (p10=110.949 p90=113.003 sd=1.062)
Energy consumed:     17.833 Joules
Average power:       35.17 Watts
Energy per op:       3.927 mJ/call (average power x median call time)
Duration:            0.507 seconds
...
[target-time] 200.000 ms -> cycles=1808 (calibrated 110.5805 us/call, batch of 16)
[RaplProfiler.JoinV0]  115.055 us/call  CV=1.0%  ~8.7K calls/s  (p10=113.343 p90=116.182 sd=1.111)
Energy consumed:     89.969 Joules
Average power:       43.32 Watts
Energy per op:       4.984 mJ/call (average power x median call time)
Duration:            2.077 seconds
```

The energy follows the window: 89.969 J against 17.833 J is 5.05 times as
much, for 2.077 s against 0.507 s, 4.10 times as long, the rest the power
(43.32 W against 35.17 W, 1.232 times as much). The estimated energy per
call, 4.984 mJ against 3.927 mJ, is 1.269 times as much: the power's 1.232
times the median's 1.030 (115.055 / 111.662).

`TestDemoRapl`, run as root, passed its eight tests; its effect test put
JoinV0's estimate at 31.9 times JoinV1's:

```
[Rapl.EnergyPerCall]  JoinV0 4.971785 mJ/call, JoinV1 0.155980 mJ/call (31.9x)
...
[  PASSED  ] 8 tests.
```

With the demo's JoinV1 calling `joinV0`, the effect test fails its assertion
that JoinV1's estimate is at most a third of JoinV0's; with the demo as
shipped, it passes:

```
[Rapl.EnergyPerCall]  JoinV0 5.181690 mJ/call, JoinV1 5.552855 mJ/call (0.9x)
...
Expected: (3.0 * V1) <= (V0), actual: 16.658564999999999 vs 5.18169
JoinV1's energy per call is not at most a third of JoinV0's
...
[  FAILED  ] 1 test, listed below:
...
[Rapl.EnergyPerCall]  JoinV0 5.154655 mJ/call, JoinV1 0.173698 mJ/call (29.7x)
...
[  PASSED  ] 1 test.
```

The performance sample `Profilers.RAPLIntegration` measured with access:

```
[Profilers.RAPLIntegration]  0.451 us/call  CV=5.6%  ~2.2M calls/s  (p10=0.444 p90=0.466 sd=0.026)
...
Energy consumed:     1.894 Joules
Average power:       41.27 Watts
Energy per op:       0.019 mJ/call (average power x median call time)
...
[  PASSED  ] 1 test.
```

Run as the ordinary user, its request was refused: the sample skipped,
quoting the refusal, and the run exited with status 4:

```
[FAIL] Profiler 'rapl': denied: cannot open /dev/cpu/0/msr: Permission denied
...
RAPL cannot measure here: denied: cannot open /dev/cpu/0/msr: Permission denied
...
[  PASSED  ] 0 tests.
[  SKIPPED ] 1 test, listed below:
[  SKIPPED ] Profilers.RAPLIntegration

[profile] --profile rapl failed; the run exits with status 4:
```

A copy of the demo binary with the file capability `cap_sys_rawio=ep`, run as
the ordinary user with the device at its default mode, loads its libraries and
lists its tests, and its read of the counter is refused:

```
./build/bin/ptests/BenchDemo_08_RaplProfiler.setcap-check cap_sys_rawio=ep
...
RaplProfiler.
  JoinV0
  JoinV1
...
[FAIL] Profiler 'rapl': denied: cannot open /dev/cpu/0/msr: Permission denied
```

So a file capability alone does not let the user open the device, whose
mode still refuses it, as the access requirement in
[What is RAPL?](#what-is-rapl) says. The other half, that the driver checks
the capability, rests on the driver's code: no run here gives an ordinary
user read permission without the capability.

## What Keeps This Page True

- `TestDemoRapl`, a test program beside the demo
  ([`08_RaplProfiler_uTest.cpp`](../cpu/utst/08_RaplProfiler_uTest.cpp)):
  `RaplDemoTest.MeasuresBothVersions` runs the demo with no profiler and
  fails unless its two tests are the run's only ones, pass, and publish a row
  each. `Rapl.EnergyPerCall` runs it as step 3 does, with windows of a third
  of a second: where RAPL cannot measure it fails unless the run refuses as
  step 2 shows (exit status 4, the notice once, no folder), then skips
  quoting the notice; where RAPL can, it fails unless each case's report
  holds one window over which the counter advanced, its numbers agree with
  one another, and JoinV1's estimated energy per call is at most a third of
  JoinV0's. `RaplReportTest` holds its reading of notices and reports to text
  from real runs and from the backend.
- Vernier's own tests hold the backend: `RaplCheckTest` and
  `RaplAccessRefusalTest` its decision, cause by cause, on files that stand
  in for `/proc/cpuinfo` and the device; `RaplRunTest` the refusal through
  the registry, the constructor and the factory; `RaplCaptureTest` the
  report, against a device file rewritten between the readings.

All of them are registered with `ctest`, the demo's check under the `demo`
label and its profiled test also under `rapl`, alone:

```bash
ctest --test-dir build -L demo
ctest --test-dir build -L rapl
```

On this laptop, as its ordinary user, `Rapl.EnergyPerCall` skips on the
`denied` refusal: the effect is checked only where the energy counter can be
read: as root, or with the access [What is RAPL?](#what-is-rapl) describes.

## See Also

- [CPU guide: energy measurement with RAPL](../../docs/CPU_GUIDE.md#energy-measurement-with-rapl)
- [Advanced guide: using RAPL](../../docs/ADVANCED_GUIDE.md#using-rapl)
- [Troubleshooting: RAPL energy measurement fails](../../docs/TROUBLESHOOTING.md#rapl-energy-measurement-fails)
- [Walkthrough 01](01_BASIC_WORKFLOW.md): the `join` example and how to read the timing
