# Demo 04: Cache-Friendly Data Layout

**Reference rig:** [Raspberry Pi 4](../../docs/rigs/RIG_PI4.md)
**Build:** Release
**Example:** particles private to this demo
([`04_CacheFriendly_Particles.hpp`](../cpu/04_CacheFriendly_Particles.hpp)):
no shared example holds the same data in two layouts
**Tools:** perf 6.18.39

## Overview

[Walkthrough 02](02_PERF_PROFILER.md) reads two kinds of slowness from the
processor's counters: more work, and wrong guesses. This page looks at a third,
more data to fetch. A sum over the positions of 400,000 particles takes 2.5
times as long when each particle's fields lie side by side as when each
coordinate has an array of its own. Both loops add the same numbers. They differ
in how many cache lines those numbers lie in: the layout gives an estimate
before anything runs, and one more event in `perf stat` counts the lines read
into the last cache.

**Needs:** perf and permission to count, as in
[walkthrough 02](02_PERF_PROFILER.md#what-is-perf), and the
[rig document](../../docs/rigs/RIG_PI4.md)'s build and governor recipe,
sections 3 and 4.

## The Example

A particle has a position and 13 more values, 128 bytes in all, and the loop
needs the position only. The same particles are held in two layouts:

```cpp
/// Array of structs: one particle's fields side by side, 128 bytes each.
struct ParticleAoS {
  double x, y, z;
  ParticleState state;
};

/// Struct of arrays: each coordinate in an array of its own.
struct ParticleSoA {
  std::vector<double> x, y, z;
  std::vector<ParticleState> state;
};
```

The sum over each reads the same three values per particle:

```cpp
for (const ParticleAoS& particle : particles) {
  sum += particle.x + particle.y + particle.z;
}

for (std::size_t i = 0; i < particles.x.size(); ++i) {
  sum += particles.x[i] + particles.y[i] + particles.z[i];
}
```

This rig moves memory in cache lines of 64 bytes, eight doubles, so the lines
each sum needs can be estimated from the layout:

- **From the structs,** one line per particle, since the next position is 128
  bytes further on: 400,000 lines. This assumes that a position, 24 bytes, lies
  inside one line. Nothing in the code aligns the structs to lines: had the first
  started 48 bytes into one, every position would lie across two, and the
  estimate would double.
- **From the arrays,** three lines, one per coordinate, for every eight
  particles: 150,000 lines, and one more for each array that starts and ends
  inside a line.

The structs take 51.2 MB and the three coordinate arrays 9.6 MB, and this rig's
last cache holds 1 MiB, so a call finds little of what the last one read still
there.

The demo ([`04_CacheFriendly_Demo.cpp`](../cpu/04_CacheFriendly_Demo.cpp)) times
each sum in a test of its own, `CacheFriendly.ArrayOfStructs` and
`CacheFriendly.StructOfArrays`, one CSV row each. Each test checks its sum
against the known answer, the same for both.

## Step 1: Measure

```bash
source build/.env     # puts the bench CLI on PATH
taskset -c 3 ./build/bin/ptests/BenchDemo_04_CacheFriendly \
  --target-time 50ms --repeats 10 --csv run1.csv
```

Captured output, its closing table:

```
...
==============================================================================
Test                           Median (us)     CV%     Calls/s  Status
------------------------------------------------------------------------------
CacheFriendly.ArrayOfStructs      6104.265    0.3%         164  OK
CacheFriendly.StructOfArrays      2449.150    0.6%         408  OK
------------------------------------------------------------------------------
2 tests | 2 stable | 0 unstable
```

The sum takes 6,104 us per call over the structs and 2,449 us over the arrays,
2.5 times less, each steady within its run (CV 0.3% and 0.6%). Step 2 looks for
the reason.

## Step 2: Count the Lines

`--profile perf` counts five events, and none of them is the lines that came
from memory: `cache-misses` is the level-1 data cache's misses on this rig
([walkthrough 02](02_PERF_PROFILER.md#what-is-perf)). This processor counts the
lines that reads bring into its level-2 cache, the last one it has, as
`l2d_cache_refill_rd`: its level-2 read refills. `--profile-args` adds that event
to the five:

```bash
bench run ./build/bin/ptests/BenchDemo_04_CacheFriendly --taskset 3 --profile perf \
  --profile-args="-e l2d_cache_refill_rd" -- --cycles 10 --repeats 10
cat CacheFriendly.*.perf/stat.txt
```

Captured output of the second command, one report per test, the structs' first:

```

 Performance counter stats for process id '29633':

     1,096,544,285      cpu-cycles:u
       320,070,450      instructions:u                   #    0.29  insn per cycle
   <not supported>      branches:u
             1,905      branch-misses:u
        23,301,058      cache-misses:u
        40,085,967      l2d_cache_refill_rd:u

       0.612097068 seconds time elapsed


 Performance counter stats for process id '29633':

       452,214,140      cpu-cycles:u
       220,054,125      instructions:u                   #    0.49  insn per cycle
   <not supported>      branches:u
             1,590      branch-misses:u
         1,375,289      cache-misses:u
        15,037,540      l2d_cache_refill_rd:u

       0.253022366 seconds time elapsed
```

Each window is 100 calls, `--cycles` times `--repeats`, so a figure per call is
a total divided by 100:

| Per call               | Structs    | Arrays    | Structs over arrays |
| ---------------------- | ---------- | --------- | ------------------- |
| cycles                 | 10,965,443 | 4,522,141 | 2.42                |
| instructions           | 3,200,705  | 2,200,541 | 1.45                |
| level-2 read refills   | 400,860    | 150,375   | 2.67                |
| cycles per instruction | 3.43       | 2.06      | 1.67                |
| cycles per refill      | 27.4       | 30.1      | 0.91                |

What to read:

- **Most cycles finish nothing.** perf's `insn per cycle` is 0.29 and 0.49, so in
  more than half of its cycles each loop retired no instruction.
- **The refills are the lines estimated,** to within 0.3%, and the cycles go with
  them: there are 27 and 30 cycles to a refill, about the same in both loops, but
  3.4 and 2.1 to an instruction.
- **What that supports.** On this Pi the faster layout had fewer level-2 read
  refills, consistent with less memory traffic. No event here counts the cycles a
  loop spent waiting, and the loop over the structs also ran 1.45 times the
  instructions.
- **`cache-misses` is another count.** At 233,011 and 13,753 a call, the level-1
  misses are neither the refills nor their ratio.

The ratio belongs to this loop, this size and this rig's memory. It is not what
arrays gain in general.

## When It Helps

Work out the lines a loop needs before changing a layout. This page measures the
first case only; the others follow from where each layout puts the data:

- **A few fields of many elements, in order, and more data than the caches
  hold:** the arrays need fewer lines, as here.
- **Every field of every element:** both layouts hold the same bytes, so a loop
  that reads them all needs the same lines from either.
- **One element at a time, in no order:** a position is in one line of the
  structs, or two where it crosses a boundary, and in three of the arrays.
- **Data that fits in the caches:** its lines are there already, and there is
  little left to fetch.

## What Should Reproduce

| Reading                      | On this rig                                                                     | Elsewhere                                                                                                   |
| ---------------------------- | ------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| structs over arrays, time    | 2.5x here; 2.44x to 2.53x over twelve runs                                      | will differ: it depends on the memory and on what the processor fetches ahead                               |
| level-2 read refills, a call | 400,860 and 150,375; within 0.3% of the estimate in six runs                    | the estimate takes 64-byte lines and a position inside one; the event, and what else it counts, will differ |
| cycles per refill            | 27 and 30                                                                       | will differ                                                                                                 |
| absolute times               | 6,104 and 2,449 us per call; 6,099 to 6,205 and 2,414 to 2,533 over twelve runs | will differ                                                                                                 |

The twelve runs are the reference, step 1's and ten more of its command; the six
are step 2's and five more. In one of the twelve the arrays' row had a CV of 11%
and read `UNSTABLE`, its median inside the range.

## If It Does Not Match

- **`perf stat refused --profile-args '-e l2d_cache_refill_rd'`, and the run
  exits with status 4.** Event names belong to a processor, and this one is the
  Cortex-A72's. `perf list` shows what yours has; look for the lines its last
  cache fetches for reads.
- **No counts at all.** `kernel.perf_event_paranoid` above 2, or no counters in
  a virtual machine: see
  [walkthrough 02](02_PERF_PROFILER.md#if-it-does-not-match).
- **A CV above a few percent.** The governor is not pinned to `performance`, the
  test is not pinned to its core, or something else is running: the cores share
  the level-2 cache and the memory. The rig document's section 4 has the recipe.

## Check Against the Reference

A reference CSV from this rig, a run of step 1's command, ships with the demo:

```bash
bench compare src/bench/demo/reference/pi4/04_cache_friendly.csv run1.csv
```

Captured output, for step 1's `run1.csv`; the CLI prints the header in bold,
which is not reproduced here:

```

Test                              Baseline     Candidate       Delta         %   Base CV   Cand CV        Result
----------------------------  ------------  ------------  ----------  --------  --------  --------  ------------
CacheFriendly.ArrayOfStructs    6102.51000    6104.26000    +1.75000     +0.0%      0.1%      0.3%  neutral
CacheFriendly.StructOfArrays    2414.21000    2449.15000   +34.94000     +1.4%      0.1%      0.6%  neutral

  2 neutral

  Labels compare the median change against the 5.0% threshold.
  They describe the difference between two runs, not a significance test;
  the CV of each run is its own spread, not the spread between the runs.
```

The two runs are of one binary, and both rows read `neutral`. Over the twelve
runs the arrays' median moved by 4.9% with nothing changed, close to the 5%
threshold the labels use: read the medians and their ratio, not the label.

## What Keeps This Page True

Two tests beside the demo
([`04_CacheFriendly_uTest.cpp`](../cpu/utst/04_CacheFriendly_uTest.cpp)), which
CTest runs under the `demo` label:

- `CacheFriendlySumTest.LayoutsAgree` fails unless both layouts give the same,
  known sum.
- `CacheFriendlyMissTest.ArraysMissLess` counts the level-1 data cache's misses
  of each sum at the demo's size and fails unless the structs have more than
  twice the arrays'. On this rig it read 229,917 to 231,964 a call against 9,482
  to 12,586 over six runs. These are not step 2's refills, which go by a name of
  this processor's own. Where the counter cannot count, it skips and says why.

```bash
taskset -c 3 ./build/bin/tests/TestDemoCacheFriendly
```

The demo's two timing tests are not registered: what they measure belongs to
the machine they run on.

## See Also

- [Walkthrough 02: perf](02_PERF_PROFILER.md) -- the five events, record mode,
  and the other two kinds of slowness
- [CPU guide](../../docs/CPU_GUIDE.md) -- what else to try when a loop waits for
  memory
- [Demos README](../README.md) -- every demo, and the contract each walkthrough
  meets
