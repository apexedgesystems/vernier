# CPU Benchmarking Guide

**Namespace:** `vernier::bench`
**Platform:** Linux-only
**C++ Standard:** C++20 (C++23 used when available)

Complete guide to CPU performance benchmarking with the framework. This guide covers everything from basic measurements to advanced profiling techniques.

---

## Table of Contents

- [Quick Start](#quick-start)
- [Understanding the Basics](#understanding-the-basics)
- [Writing Benchmarks](#writing-benchmarks)
- [Profiling and Analysis](#profiling-and-analysis)
- [Advanced Techniques](#advanced-techniques)
- [Best Practices](#best-practices)
- [Troubleshooting](#troubleshooting)

---

## Quick Start

### Your First Benchmark

```cpp
#include <gtest/gtest.h>
#include <vector>
#include <algorithm>
#include <numeric>

#include "Perf.hpp"

namespace ub = vernier::bench;

PERF_TEST(MyComponent, BasicThroughput) {
  // Create benchmark harness (auto-reads command-line flags)
  PERF_GUARD(perf);

  // Setup (not measured)
  std::vector<int> data(1000);
  std::iota(data.begin(), data.end(), 0);

  // Warmup: Prime caches and JIT compilers
  perf.warmup([&] {
    for (int i = 0; i < perf.cycles(); ++i) {
      std::sort(data.begin(), data.end());
    }
  });

  // Measure: Run many times and collect statistics
  auto result = perf.throughputLoop([&] {
    std::sort(data.begin(), data.end());
  }, "sort");

  // Validate: Check performance meets expectations
  EXPECT_GT(result.callsPerSecond, 10000)
      << "Sort throughput below threshold";

  // Check stability (low jitter)
  EXPECT_STABLE_CV_CPU(result, perf.config());
}

// One-line main() with CSV export
PERF_MAIN()
```

### Build and Run

The commands assume your project's top-level `CMakeLists.txt` builds this file
as `MyComponent_PTEST` and links `vernier::bench` (see the README's Install as
Library), so the executable lands in `build/`:

```bash
# Build (Release: optimization is part of what you measure)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build

# Run all tests
./build/MyComponent_PTEST --csv results.csv

# Quick mode for fast iteration
./build/MyComponent_PTEST --quick

# Run specific test
./build/MyComponent_PTEST --gtest_filter="*BasicThroughput"

# With profiling
./build/MyComponent_PTEST --profile perf --gtest_filter="*BasicThroughput"
```

### The Examples in This Guide

[Your First Benchmark](#your-first-benchmark) and
[A Slow Call in the Repeat Averages](#a-slow-call-in-the-repeat-averages) are
whole files. The other C++ blocks are fragments. A test goes in a file laid
out like those two: `#include "Perf.hpp"` and the standard headers for the
names it uses, `namespace ub = vernier::bench;`, and `PERF_MAIN()` at the end.
A block of statements goes in a test's body, after `PERF_GUARD(perf);`. A
name a block uses without defining it, such as `MyComponent`, `processData()`
or `doWork()`, stands for your own code.

---

## Understanding the Basics

### What Gets Measured?

The framework measures **wall-clock time**: it times each repeat with
`std::chrono::steady_clock`, at the clock's own resolution, and divides by
the calls the repeat made:

```cpp
auto result = perf.throughputLoop([&] {
  doWork();  // This code is timed
}, "work");
```

Each repeat gives one sample: its wall time divided by its calls, the average
time per call over that repeat. The statistics are of those samples, ten by
default (`--repeats`), not of single calls:

- **Median** (us per call) - the middle repeat average, robust to an outlying
  repeat
- **p10/p90 percentiles** - interpolated between the repeat averages; with ten
  repeats, p90 lies between the two slowest repeats' averages
- **Standard deviation** - the spread of the repeat averages
- **Coefficient of variation (CV%)** - that spread over their mean
  (stddev/mean)
- **Throughput** - calls per second (1e6 / median_us)

### Why These Metrics Matter

**Median vs Mean:**

- **Median** is better for performance work - not skewed by an outlying
  repeat
- A slow repeat does not inflate the typical reading
- More stable across repeated test runs

**Percentiles (p10, p90):**

- **p10** and **p90** describe how the repeat averages spread: the fastest and
  slowest repeats, interpolated
- They are not the percentiles of single calls. A call that is rare and slow
  moves the average of the repeat it falls in by its share of that repeat's
  calls, so the repeat percentiles stay near the median; a tail of single
  calls needs each call timed
  ([A Slow Call in the Repeat Averages](#a-slow-call-in-the-repeat-averages))

**Coefficient of Variation (CV%):**

- **CV% = stddev / mean** - normalized measure of jitter
- Low CV% (<5%): Very stable, repeatable results
- High CV% (>10%): Investigate - may indicate:
  - Background interference
  - Cache/TLB effects
  - Branch misprediction
  - Thermal throttling
  - Measurement overhead dominating

### Throughput vs Latency Modes

**throughputLoop - Per-operation measurement:**

```cpp
auto result = perf.throughputLoop([&] {
  doOneOperation();  // Framework calls this cycles() times
}, "per-op");
```

Use when:

- Measuring cost of a single operation
- Operation is very fast (<1us)
- Want the average time per call

**measured - Batch measurement:**

```cpp
auto result = perf.measured([&] {
  for (int i = 0; i < perf.cycles(); ++i) {
    doOneOperation();  // You do the loop
  }
}, "batch");
```

Use when:

- Custom loop logic needed
- Amortizing measurement overhead
- Batch processing pattern

---

## Writing Benchmarks

### Basic Throughput Test

Measure how many operations per second your code can perform:

```cpp
PERF_TEST(MyComponent, Throughput) {
  PERF_GUARD(perf);

  // Setup: Prepare test data
  const int N = 10000;
  std::vector<int> data(N);
  std::iota(data.begin(), data.end(), 1);

  MyComponent component;

  // Warmup: Prime caches
  perf.warmup([&] {
    for (int i = 0; i < perf.cycles(); ++i) {
      volatile int result = component.processData(data);
      (void)result;
    }
  });

  // Measure: Framework times each call
  volatile int sink = 0;
  auto result = perf.throughputLoop([&] {
    sink = component.processData(data);
  }, "throughput");

  // Results printed automatically, but available:
  std::printf("Median: %.3f us/call\n", result.stats.median);
  std::printf("Throughput: %.0f calls/sec\n", result.callsPerSecond);

  // Validate performance
  EXPECT_GT(result.callsPerSecond, 10000) << "Throughput too low";
  EXPECT_STABLE_CV_CPU(result, perf.config());
}
```

### The Spread of Repeat Averages

`stats.p10`, `stats.median` and `stats.p90` are statistics of the repeat
averages ([What Gets Measured](#what-gets-measured)): they show how steady the
time per call is from one repeat to the next, not the latency of single
requests.

```cpp
PERF_LATENCY(Network, RequestLatency) {
  PERF_GUARD(perf);

  NetworkClient client;

  perf.warmup([&] {
    for (int i = 0; i < perf.cycles(); ++i) {
      volatile auto response = client.sendRequest();
      (void)response;
    }
  });

  auto result = perf.throughputLoop([&] {
    volatile auto response = client.sendRequest();
    (void)response;
  }, "request");

  // The spread of the repeat averages
  std::printf("\nRepeat averages, us per call:\n");
  std::printf("  p10: %.3f (fastest repeats)\n", result.stats.p10);
  std::printf("  p50: %.3f (median)\n", result.stats.median);
  std::printf("  p90: %.3f (slowest repeats)\n", result.stats.p90);
  std::printf("  p90/p50 ratio: %.2f\n", result.stats.p90 / result.stats.median);

  // Hold the per-call time and its steadiness from repeat to repeat
  EXPECT_LT(result.stats.median, 100.0) << "Median repeat average > 100us a call";
  EXPECT_LT(result.stats.p90, 200.0) << "Slowest repeats average > 200us a call";
  EXPECT_LT(result.stats.cv, 0.15) << "Repeat averages vary";
}
```

A rare slow request barely moves these numbers: it raises the average of the
one repeat it falls in by its share of that repeat's calls. To see a tail of
single requests, time each request yourself, a `std::chrono::steady_clock`
pair around the call, and take the percentiles of those times.

### A Slow Call in the Repeat Averages

The program below makes one set of calls and summarizes it two ways: as the
harness does, one sample per repeat, and by timing each call. `call()` stands
in for the code under test: it spins on the clock for 10 us, and on every 500th
call for 200 us.

```cpp
#include <gtest/gtest.h>

#include <chrono>
#include <cstdio>
#include <vector>

#include "Perf.hpp"

namespace ub = vernier::bench;
using Clock = std::chrono::steady_clock;

// Stands in for the code under test: spins on the clock for 10 us, and on
// every 500th call for 200 us.
static void call(long n) {
  const auto END = Clock::now() + std::chrono::microseconds(n % 500 == 0 ? 200 : 10);
  while (Clock::now() < END) {
  }
}

static double usSince(Clock::time_point t0) {
  return std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
}

PERF_TEST(SlowCall, RepeatsAndCalls) {
  PERF_GUARD(perf);

  // The same calls, summarized two ways: by the harness, one sample per
  // repeat, and here, one time per call.
  std::vector<double> callUs;
  callUs.reserve(static_cast<std::size_t>(perf.cycles()) * perf.repeats());
  long n = 0;
  auto result = perf.throughputLoop([&] {
    const auto T0 = Clock::now();
    call(++n);
    callUs.push_back(usSince(T0));
  }, "calls");

  // The timer alone: what it measures around no call at all.
  std::vector<double> timerUs(callUs.size());
  for (double& us : timerUs) {
    us = usSince(Clock::now());
  }

  const ub::Stats CALLS = ub::summarize(callUs);
  const ub::Stats TIMER = ub::summarize(timerUs);
  std::printf("repeat averages: p10=%.3f median=%.3f p90=%.3f max=%.3f us\n",
              result.stats.p10, result.stats.median, result.stats.p90, result.stats.max);
  std::printf("single calls:    median=%.3f p99=%.3f p99.9=%.3f max=%.3f us\n",
              CALLS.median, CALLS.p99, CALLS.p999, CALLS.max);
  std::printf("timer alone:     median=%.3f us\n", TIMER.median);
}

PERF_MAIN()
```

Built as `SlowCall_PTEST`, the way [Build and Run](#build-and-run) builds
`MyComponent_PTEST`, and run with the default ten repeats of 10,000 calls:

```
$ ./build/SlowCall_PTEST
[==========] Running 1 test from 1 test suite.
[----------] Global test environment set-up.
[----------] 1 test from SlowCall
[ RUN      ] SlowCall.RepeatsAndCalls
[SlowCall.RepeatsAndCalls]  10.447 us/call  CV=0.5%  ~95.7K calls/s  (p10=10.444 p90=10.498 sd=0.053)
repeat averages: p10=10.444 median=10.447 p90=10.498 max=10.627 us
single calls:    median=10.039 p99=10.076 p99.9=200.041 max=382.160 us
timer alone:     median=0.012 us
[       OK ] SlowCall.RepeatsAndCalls (1069 ms)
[----------] 1 test from SlowCall (1069 ms total)

[----------] Global test environment tear-down
[==========] 1 test from 1 test suite ran. (1069 ms total)
[  PASSED  ] 1 test.
```

Each slow call adds 190 us to its repeat, 0.019 us to that repeat's average
over 10,000 calls, and every repeat holds twenty of them: every repeat average
carries the same 0.38 us, on top of the 10 us call and the timing around it.
p10, the median and p90 of the repeats lie within 0.1 us of one another, and
none of the repeat figures comes near 200 us. Timed one by one, the calls show
the slow ones: their median and p99 are the 10 us call, their p99.9 the 200 us
one.

Each single time includes the timer's own cost. Around no call at all, the
timer measures under 0.1 us in this run, under 1% of the 10 us call. A call
not much longer than that is better measured as a repeat average: the harness
reads the clock twice per repeat, not twice per call.

### Preventing Compiler Optimizations

**Problem:** Compilers eliminate "dead" code that doesn't affect program output.

**Solution:** Use the `volatile` keyword to force computation:

```cpp
// BAD: Compiler might optimize away the entire loop
int sum = 0;
for (int i = 0; i < N; ++i) {
  sum += data[i];
}
// sum is never used - compiler may remove the loop entirely!

// GOOD: Use volatile to prevent optimization
int sum = 0;
for (int i = 0; i < N; ++i) {
  sum += data[i];
}
volatile int result = sum;  // Tells compiler: "sum must be computed"
(void)result;  // Suppresses unused variable warning

// ALSO GOOD: Store each call's result in a volatile sink. The store stays
// observable; the compiler may still fold or reuse the computation
volatile int sink = 0;
auto result = perf.throughputLoop([&] {
  sink = computeValue();
}, "compute");
```

**Pattern for all benchmarks:**

```cpp
// Pattern 1: Single result
{
  int result = expensiveComputation();
  volatile int _sink = result;
  (void)_sink;
}

// Pattern 2: In a throughput loop, store each call's result in a volatile
// sink. The store stays observable; the compiler may still fold or reuse
// the computation
{
  volatile int sink = 0;
  auto result = perf.throughputLoop([&] {
    sink = computeValue();
  }, "compute");
}

// Pattern 3: Object result
{
  std::string result = processData();
  volatile auto _sink = result;
  (void)_sink;
}
```

**Why volatile works:**

- Portable across all compilers
- Simple and clear intent
- No function call overhead
- Works with any type

### Multi-Threaded Testing

Measure contention and scalability with multiple threads. Each repeat is timed
from before the threads are created to after they are joined, so the per-call
value also carries creating, starting and joining them, spread over threads x
cycles calls: enough cycles per repeat keep that share small, as
[walkthrough 06](../demo/docs/06_THREAD_SCALING.md#what-contentionrun-measures)
shows.

```cpp
PERF_CONTENTION(SharedCounter, Increment) {
  PERF_GUARD(perf);

  std::atomic<std::int64_t> counter{0};

  // Warmup (single-threaded, untimed)
  perf.warmup([&] {
    for (int i = 0; i < perf.cycles(); ++i) {
      counter.fetch_add(1, std::memory_order_relaxed);
    }
  });
  const std::int64_t AFTER_WARMUP = counter.load();

  // One operation per call: contentionRun() calls the worker --cycles times
  // on each of --threads threads, every repeat
  auto result = perf.contentionRun([&] {
    counter.fetch_add(1, std::memory_order_relaxed);
  }, "contention");

  std::printf("\nScalability Results:\n");
  std::printf("  Threads: %d\n", perf.threads());
  std::printf("  Total throughput: %.0f ops/sec\n", result.callsPerSecond);
  std::printf("  Per-thread throughput: %.0f ops/sec\n",
              result.callsPerSecond / perf.threads());

  // Every thread made --cycles calls in every repeat (with a fixed --cycles:
  // under --target-time the calibration also calls the worker, on this thread)
  EXPECT_EQ(counter.load() - AFTER_WARMUP,
            static_cast<std::int64_t>(perf.cycles()) * perf.threads() * perf.repeats());
}
```

**Run with different thread counts:**

```bash
./MyComponent_PTEST --threads 1 --csv t1.csv
./MyComponent_PTEST --threads 2 --csv t2.csv
./MyComponent_PTEST --threads 4 --csv t4.csv
./MyComponent_PTEST --threads 8 --csv t8.csv

# Analyze scaling
bench compare t1.csv t8.csv
```

The comparison labels each test by the change in its median between the two
thread counts, so a large `IMPROVEMENT` here is the scaling you were looking
for rather than anything to fix.

### Memory Bandwidth Analysis

Understand if your code is CPU-bound or memory-bound:

```cpp
PERF_TEST(Memory, StreamingCopy) {
  PERF_GUARD(perf);

  const size_t SIZE = 1024 * 1024;  // 1 MB
  std::vector<uint8_t> src(SIZE);
  std::vector<uint8_t> dst(SIZE);

  // Initialize source data
  std::iota(src.begin(), src.end(), 0);

  perf.warmup([&] {
    for (int i = 0; i < perf.cycles(); ++i) {
      std::memcpy(dst.data(), src.data(), SIZE);
    }
  });

  // Specify memory profile for bandwidth analysis
  // Note: Specify per-operation bytes (framework calls op cycles() times)
  ub::MemoryProfile memProfile{
    .bytesRead = SIZE,      // Each call reads 1MB
    .bytesWritten = SIZE,   // Each call writes 1MB
    .bytesAllocated = 0     // No heap allocations
  };

  auto result = perf.throughputLoop([&] {
    std::memcpy(dst.data(), src.data(), SIZE);
  }, "memcpy", memProfile);

  // Framework automatically prints:
  // - Memory bandwidth (MB/s)
  // - Bandwidth utilization percentage
  // - CPU-bound vs memory-bound analysis
}
```

**Output example:**

```
Memory bandwidth: 9403.3 MB/s (1.0 MB read, 1.0 MB written per call)
Estimated efficiency: 78.4% of theoretical peak (~12000 MB/s)
Hint: High bandwidth utilization -> Memory-bound (consider memory layout)
```

A run under Nsight Compute is not timed, and prints none of these lines.

**Interpretation:**

- **Efficiency < 10%:** CPU-bound - optimize algorithms
- **Efficiency 10-50%:** Mixed - both matter
- **Efficiency > 50%:** Memory-bound - optimize data layout

**What to optimize when memory-bound:**

- Reduce memory footprint (cache blocking)
- Improve spatial locality (array-of-structs vs struct-of-arrays)
- Use SIMD for parallel loads/stores
- Prefetch data before use

### Comparing Implementations (A/B Testing)

Compare baseline vs optimized versions:

```cpp
PERF_TEST(Algorithm, CompareVersions) {
  PERF_GUARD(perf);

  std::vector<int> data(10000);
  std::iota(data.begin(), data.end(), 1);

  std::printf("\n=== Algorithm Comparison ===\n");

  // Test baseline implementation
  perf.warmup([&] {
    for (int i = 0; i < perf.cycles(); ++i) {
      volatile int result = algorithmV1(data);
      (void)result;
    }
  });

  volatile int sink = 0;
  auto baseline = perf.throughputLoop([&] {
    sink = algorithmV1(data);
  }, "v1-baseline");

  std::printf("\nBaseline (v1):\n");
  std::printf("  Latency: %.3f us\n", baseline.stats.median);
  std::printf("  Throughput: %.0f ops/sec\n", baseline.callsPerSecond);

  // Test optimized implementation
  perf.warmup([&] {
    for (int i = 0; i < perf.cycles(); ++i) {
      volatile int result = algorithmV2(data);
      (void)result;
    }
  });

  auto optimized = perf.throughputLoop([&] {
    sink = algorithmV2(data);
  }, "v2-optimized");

  std::printf("\nOptimized (v2):\n");
  std::printf("  Latency: %.3f us\n", optimized.stats.median);
  std::printf("  Throughput: %.0f ops/sec\n", optimized.callsPerSecond);

  // Calculate improvement
  double speedup = baseline.stats.median / optimized.stats.median;
  double improvement = ((baseline.stats.median - optimized.stats.median)
                        / baseline.stats.median) * 100.0;

  std::printf("\nImprovement:\n");
  std::printf("  Speedup: %.2fx faster\n", speedup);
  std::printf("  Latency reduction: %.1f%%\n", improvement);

  // Validate
  EXPECT_LT(optimized.stats.median, baseline.stats.median)
      << "Optimized version should be faster";

  EXPECT_GT(speedup, 1.1)
      << "Optimization should be at least 10% faster";

  (void)sink;
}
```

### Payload Scaling Tests

Understand how performance scales with input size:

```cpp
PERF_TEST(Algorithm, PayloadScaling) {
  PERF_GUARD(perf);

  struct TestCase {
    std::string name;
    size_t size;
  };

  std::vector<TestCase> testCases = {
    {"8B",    8},
    {"64B",   64},
    {"256B",  256},
    {"1KB",   1024},
    {"4KB",   4096},
    {"16KB",  16384},
    {"64KB",  65536}
  };

  std::printf("\n%-8s %-12s %-15s %-15s\n",
              "Size", "Latency(us)", "Throughput", "Bandwidth");
  std::printf("%s\n", std::string(50, '-').c_str());

  for (const auto& test : testCases) {
    std::vector<uint8_t> data(test.size);

    perf.warmup([&] {
      for (int i = 0; i < perf.cycles(); ++i) {
        volatile auto result = processData(data.data(), data.size());
        (void)result;
      }
    });

    ub::MemoryProfile memProfile{
      .bytesRead = test.size,
      .bytesWritten = 0,
      .bytesAllocated = 0
    };

    volatile uint64_t sink = 0;
    auto result = perf.throughputLoop([&] {
      sink += processData(data.data(), data.size());
    }, test.name, memProfile);

    double bandwidthMBs = memProfile.bandwidthMBs(result.stats.median);

    std::printf("%-8s %-12.3f %-15.0f %-15.1f MB/s\n",
                test.name.c_str(),
                result.stats.median,
                result.callsPerSecond,
                bandwidthMBs);
  }

  // Look for scaling patterns:
  // - Linear: Good algorithmic scaling
  // - Sub-linear: Cache effects or bandwidth limits
  // - Super-linear: May indicate measurement issues
}
```

---

## Profiling and Analysis

`--profile <name>` profiles the cases that create a profiler: `PERF_GUARD`,
`makePerfCaseWithProfiler()` and `attachProfilerHooks()` create one (see the
[advanced guide](ADVANCED_GUIDE.md#attachprofilerhooks-function)), and a bare
`PerfCase` gets none. The request is checked when a case creates its
profiler. One that cannot run here fails the run: the tests still run and
report, a `[FAIL] Profiler '<name>'` line gives the remedy, and the run ends
with a report of the failure and exit status 4 when the tests passed. The
tools that record a whole process (valgrind's, heaptrack) fail this way when
the process was not started under them, and the line gives the command that
starts it. `bench doctor <binary>` reports the same verdicts before a run.

### CPU Profiling with perf

Find hotspots and optimization opportunities:

```bash
# Count hardware events over the measured phase (perf stat, the default)
./MyComponent_PTEST --profile perf --gtest_filter="*Throughput"
# Writes: MyComponent.Throughput.perf/stat.txt

# Sample call stacks instead (perf record), for a report or a flamegraph
./MyComponent_PTEST --profile perf --profile-args "record -g" --target-time 250ms \
    --gtest_filter="*Throughput"
# Writes: MyComponent.Throughput.perf/perf.data

# View report
perf report -i MyComponent.Throughput.perf/perf.data

# Annotate source
perf annotate -i MyComponent.Throughput.perf/perf.data

# Export for analysis
perf script -i MyComponent.Throughput.perf/perf.data > profile.txt
```

`stat.txt` holds perf's totals for cpu-cycles, instructions, branches,
branch-misses and cache-misses. `perf.data` is written only when the first
word of `--profile-args` is `record`; the text after it goes to
`perf record` (`-g` samples call stacks). The backend starts perf just before
the measured phase, which begins once perf answers that its counters are on (a
`ping` on perf's `--control` fifo, waited for up to 5 s), so the phase is
profiled from its first iteration. A measured phase of a few milliseconds still
holds few samples; `--target-time 250ms` sizes the cycles so that each of the
ten default repeats runs for roughly that long. A data file that holds no
sample at all does not fail the run: a `[perf] caveat:` line on stderr names
it.

**Common patterns to look for:**

- Hot loops consuming >50% of CPU time
- Unexpected function calls in tight loops
- Cache misses (L1, L2, L3)
- Branch mispredictions

### Heap Profiling with gperftools

Identify memory allocation bottlenecks. Heap mode (`heap`, or `both`) needs a
build configured with `-DVERNIER_LINK_TCMALLOC=ON`: tcmalloc replaces the
process's allocator, so it is opt-in, and without it a heap request is refused.
CPU mode needs nothing extra.

```bash
# CPU profiling (default) -> MyComponent.Throughput.gperf/cpu.prof
./MyComponent_PTEST --profile gperf --gtest_filter="*Throughput"

# Heap profiling -> MyComponent.Throughput.gperf/heap.<N>.heap
# (a -DVERNIER_LINK_TCMALLOC=ON build)
./MyComponent_PTEST --profile gperf --profile-args heap

# Both CPU and heap
./MyComponent_PTEST --profile gperf --profile-args both

# Analyze CPU profile
google-pprof --text ./MyComponent_PTEST MyComponent.Throughput.gperf/cpu.prof
google-pprof --pdf ./MyComponent_PTEST MyComponent.Throughput.gperf/cpu.prof > profile.pdf

# Analyze heap profile
google-pprof --text ./MyComponent_PTEST MyComponent.Throughput.gperf/heap.0001.heap
```

### Kernel Tracing of the Benchmark with bpftrace

Trace the system calls and kernel events of the benchmark's own process: the
bundled scripts filter on its PID, which the backend fills in.

```bash
# bpftrace runs only as root: run the benchmark as root, or set BENCH_SUDO=1
# with a sudoers grant for bpftrace and kill, which runs only the tracer as root
# --bpf takes a script name resolved under --bpf-scripts (default bpf dir)
BENCH_SUDO=1 ./MyComponent_PTEST --profile bpftrace \
  --bpf fsync_latency \
  --gtest_filter="*IO"

# Custom bpftrace script (absolute path also accepted by --bpf)
BENCH_SUDO=1 ./MyComponent_PTEST --profile bpftrace \
  --bpf /path/to/custom_trace.bt
```

**The bundled `fsync_latency.bt`** (`src/bench/bpf/`, its comments left out):

```bpftrace
tracepoint:syscalls:sys_enter_fsync /pid == {{PID}}/ {
  @start[tid] = nsecs;
}

tracepoint:syscalls:sys_exit_fsync /@start[tid]/ {
  @fsync_latency_us = hist((nsecs - @start[tid]) / 1000);
  delete(@start[tid]);
}

tracepoint:sched:sched_process_exit /tid == {{PID}}/ {
  exit();
}
```

The backend puts the benchmark's PID where the script says `{{PID}}`, so only
its calls are traced, and the last probe ends the trace when its main thread
exits. The syscalls tracepoint family requires CONFIG_FTRACE_SYSCALLS; some
vendor kernels (NVIDIA L4T among them) compile it out along with kprobes. The
shipped sched-family samples (`wakeup_latency`, `cpu_migrations`) run on every
kernel.

### Heap Profilers (Massif, Heaptrack, jemalloc prof)

Three heap profilers ship with the harness, and none costs less for every
program: massif runs every instruction under valgrind, so its cost follows the
instructions, while heaptrack's grows with the allocation rate. Massif and
heaptrack record a process only when they start it:
`bench run <binary> --profile massif` (or `heaptrack`) starts the binary under
the tool, or start it yourself as below. A run started without the tool fails
with exit status 4 and prints that command. jemalloc samples allocations
inside the allocator, so it needs a jemalloc built with profiling, preloaded:
`bench run <binary> --profile jemalloc` preloads it with the options below and
checks the dump it writes when the process exits, and a run without it fails
with exit status 4 and prints the command. The
[jemalloc walkthrough](../demo/docs/22_JEMALLOC_PROFILER.md) shows a run.

```bash
# Full timeline, time counted in bytes allocated and freed; the join
# example's two versions took 2.1 and 6.2 times as long (walkthrough 14, Pi 4).
# --fair-sched=try, as bench run passes it, lets a benchmark's threads take
# turns under valgrind
valgrind --tool=massif --fair-sched=try --time-unit=B --massif-out-file=run.massif \
    ./MyComponent_PTEST --profile massif --cycles 1
ms_print run.massif | head -40

# Allocation sites; the same two versions took 4.2 and 1.5 times as long
# (walkthrough 21's steps, Pi 4). heaptrack writes run.heaptrack.zst or .gz
heaptrack -o run.heaptrack ./MyComponent_PTEST --profile heaptrack
heaptrack_print run.heaptrack.* | head -40

# Sampled allocations, inside the allocator: a jemalloc built with profiling
# (configure --enable-prof), its folder first on LD_LIBRARY_PATH unless it is
# the system's
LD_PRELOAD=libjemalloc.so.2 \
MALLOC_CONF=prof:true,prof_final:true,prof_accum:true,prof_prefix:./jeprof \
    ./MyComponent_PTEST --profile jemalloc
jeprof --text --alloc_space ./MyComponent_PTEST jeprof.*.f.heap | head -20
```

### Memory Correctness with Memcheck

Run alongside benchmarks after an optimization pass to catch leaks / UAF /
uninit reads introduced by the change.

```bash
valgrind --tool=memcheck --fair-sched=try --leak-check=full --error-exitcode=1 \
    --log-file=run.memcheck \
    ./MyComponent_PTEST --profile memcheck --cycles 1
grep "ERROR SUMMARY" run.memcheck
```

Every run ends with the `ERROR SUMMARY` line, which counts the errors and,
with `--leak-check=full`, the leaks; a run that freed every block prints no
`LEAK SUMMARY` at all ([walkthrough 15](../demo/docs/15_MEMCHECK_PROFILER.md)).
Where gperftools' profiler library loads libunwind (an x86-64 build, for one),
memcheck also reports one error from that library's start-up probe, before
`main`, so `--error-exitcode=1` fails a clean run; walkthrough 15 gives the
suppression that removes it.

### Thread-Safety with Helgrind / DRD

Detect data races and lock-order violations in multi-threaded code. Run after
a concurrency change or when a contention test shows non-deterministic results.
`--profile helgrind` uses valgrind's helgrind tool; pass `--profile-args drd` to
switch to DRD, which reports the same race classes with a smaller memory
footprint. Run one test with a single cycle: helgrind's slowdown is large,
hundreds of times in [walkthrough 20](../demo/docs/20_HELGRIND_PROFILER.md)
with valgrind's fair scheduler, which `bench run` asks for, and thousands of
times without it, from 89.4 to 383.4 ms a call over eight runs.

```bash
valgrind --tool=helgrind --fair-sched=try --log-file=run.helgrind \
    ./MyComponent_PTEST --profile helgrind --cycles 1
grep -E "data race|lock order" run.helgrind

# DRD variant (lighter on memory):
valgrind --tool=drd --fair-sched=try --log-file=run.drd \
    ./MyComponent_PTEST --profile helgrind --profile-args drd --cycles 1
```

### Off-CPU Profiling (where threads sleep)

All the on-CPU profilers above show where threads burn cycles. `--profile
offcpu` shows where they _stop_ burning cycles -- sleep, mutex wait, I/O
wait. It runs bpftrace on the scheduler's tracepoints, which needs tracefs
and root: run the benchmark as root, or set `BENCH_SUDO=1` with a sudoers
grant for bpftrace and kill.

```bash
BENCH_SUDO=1 ./MyComponent_PTEST --profile offcpu \
    --gtest_filter="*Concurrency"
cat MyComponent.Concurrency.offcpu/offcpu.txt
```

### Energy Measurement with RAPL

Measure the energy a test's calls cost (Intel CPUs):

```bash
# Needs read access to /dev/cpu/0/msr: root, or CAP_SYS_RAWIO together with
# read permission on the device (the capability alone does not give it)
sudo ./MyComponent_PTEST --profile rapl

# Each case's report is <Test>.rapl/energy.txt, one numbered section per
# measured window: Energy consumed (J), Duration (s), Average power (W),
# Energy per operation (mJ/call), and the counters
```

The counter is package 0's: every core of the package counts, not the
test's thread alone. Energy per operation is the window's average package
power times its median time per call. The CSV gets no energy columns; with
`--csv`, a row's `profileDir` names its case's folder. A run that cannot read
the counter fails with exit status 4 and says why (`denied`, `missing`,
`unsupported`); `bench doctor <binary> --profile rapl` shows the same row.
[Walkthrough 08](../demo/docs/08_RAPL_PROFILER.md) runs it on the join example.

---

## Advanced Techniques

### Cache Hierarchy Analysis

Test performance at different cache levels:

```cpp
PERF_TEST(Cache, HierarchyTraversal) {
  PERF_GUARD(perf);

  struct CacheTest {
    const char* name;
    size_t size;
    const char* cacheLevel;
  };

  std::vector<CacheTest> tests = {
    {"4KB",    4*1024,       "L1 (32KB)"},
    {"16KB",   16*1024,      "L1 (32KB)"},
    {"64KB",   64*1024,      "L2 (256KB)"},
    {"256KB",  256*1024,     "L2 (256KB)"},
    {"1MB",    1024*1024,    "L3 (8MB)"},
    {"16MB",   16*1024*1024, "RAM"}
  };

  std::printf("\n%-8s %-12s %-15s %-20s\n",
              "Size", "Cache", "Latency(us)", "Bandwidth(MB/s)");
  std::printf("%s\n", std::string(60, '-').c_str());

  for (const auto& test : tests) {
    std::vector<uint8_t> data(test.size);

    perf.warmup([&] {
      for (int i = 0; i < perf.cycles(); ++i) {
        volatile uint8_t sum = 0;
        for (size_t j = 0; j < data.size(); j += 64) {  // 64B stride
          sum += data[j];
        }
        (void)sum;
      }
    });

    ub::MemoryProfile memProfile{
      .bytesRead = test.size,
      .bytesWritten = 0,
      .bytesAllocated = 0
    };

    volatile uint8_t sink = 0;
    auto result = perf.throughputLoop([&] {
      uint8_t sum = 0;
      for (size_t j = 0; j < data.size(); j += 64) {
        sum += data[j];
      }
      sink = sum;
    }, test.name, memProfile);

    double bw = memProfile.bandwidthMBs(result.stats.median);

    std::printf("%-8s %-12s %-15.3f %-20.1f\n",
                test.name, test.cacheLevel,
                result.stats.median, bw);
  }

  // Expected pattern:
  // - L1: ~300-400 GB/s bandwidth, <1ns latency
  // - L2: ~100-200 GB/s bandwidth, ~3ns latency
  // - L3: ~50-100 GB/s bandwidth, ~10-15ns latency
  // - RAM: ~10-30 GB/s bandwidth, ~50-100ns latency
}
```

### Branch Prediction Analysis

Test branch predictor effectiveness:

```cpp
PERF_TEST(BranchPrediction, PredictableVsRandom) {
  PERF_GUARD(perf);

  const int N = 10000;
  std::vector<int> sortedData(N);
  std::vector<int> randomData(N);

  std::iota(sortedData.begin(), sortedData.end(), 0);
  std::iota(randomData.begin(), randomData.end(), 0);
  std::shuffle(randomData.begin(), randomData.end(),
               std::mt19937{std::random_device{}()});

  // Test 1: Predictable branches
  perf.warmup([&] {
    for (int i = 0; i < perf.cycles(); ++i) {
      volatile int sum = 0;
      for (int val : sortedData) {
        if (val < N/2) {  // Predictable: first half always true
          sum += val;
        }
      }
      (void)sum;
    }
  });

  volatile int sink = 0;
  auto predictable = perf.throughputLoop([&] {
    volatile int sum = 0;
    for (int val : sortedData) {
      if (val < N/2) {
        sum += val;
      }
    }
    sink = sum;
  }, "predictable");

  // Test 2: Random branches
  perf.warmup([&] {
    for (int i = 0; i < perf.cycles(); ++i) {
      volatile int sum = 0;
      for (int val : randomData) {
        if (val < N/2) {  // Unpredictable: 50/50 random
          sum += val;
        }
      }
      (void)sum;
    }
  });

  auto random = perf.throughputLoop([&] {
    volatile int sum = 0;
    for (int val : randomData) {
      if (val < N/2) {
        sum += val;
      }
    }
    sink = sum;
  }, "random");

  double penalty = (random.stats.median / predictable.stats.median - 1.0) * 100;

  std::printf("\nBranch Prediction Impact:\n");
  std::printf("  Predictable: %.3f us\n", predictable.stats.median);
  std::printf("  Random: %.3f us\n", random.stats.median);
  std::printf("  Misprediction penalty: %.1f%%\n", penalty);

  EXPECT_GT(penalty, 10.0) << "Expected misprediction penalty";

  (void)sink;
}
```

The sums are `volatile` so that the branch stays a branch: the compiler may
not make a volatile add unconditional. With a plain `int`, an optimized build
can replace the branch with a select or a vector compare, and then the two
orders take about the same time, which says nothing about the branch
predictor.

### Allocation Overhead Testing

Measure cost of dynamic memory allocation:

```cpp
PERF_TEST(Allocation, Overhead) {
  PERF_GUARD(perf);

  struct AllocationTest {
    const char* name;
    size_t size;
  };

  std::vector<AllocationTest> tests = {
    {"16B",   16},
    {"64B",   64},
    {"256B",  256},
    {"1KB",   1024},
    {"4KB",   4096},
    {"1MB",   1024*1024}
  };

  std::printf("\n%-8s %-15s %-15s\n",
              "Size", "Alloc+Free(us)", "Cost(ns)");
  std::printf("%s\n", std::string(40, '-').c_str());

  for (const auto& test : tests) {
    perf.warmup([&] {
      for (int i = 0; i < perf.cycles(); ++i) {
        void* ptr = std::malloc(test.size);
        std::free(ptr);
      }
    });

    volatile void* sink = nullptr;
    auto result = perf.throughputLoop([&] {
      void* ptr = std::malloc(test.size);
      sink = ptr;
      std::free(ptr);
    }, test.name);

    double costNs = result.stats.median * 1000.0;  // us to ns

    std::printf("%-8s %-15.3f %-15.0f\n",
                test.name,
                result.stats.median,
                costNs);

    (void)sink;
  }

  // Typical costs:
  // - Small allocations (<256B): 50-100ns via tcmalloc/jemalloc
  // - Large allocations (>1MB): 1-10us (syscalls involved)
}
```

---

## Best Practices

### 1. Always Use Warmup

**Why:** First few runs are slower due to:

- Cold CPU caches
- Cold TLB
- Branch predictor training
- JIT compilation (if applicable)

```cpp
// GOOD: Warmup before measurement
perf.warmup([&] {
  for (int i = 0; i < perf.cycles(); ++i) {
    doWork();
  }
});

auto result = perf.throughputLoop([&] { doWork(); }, "work");
```

**Auto-scaling warmup:**

- Set `--warmup 0` to let framework decide
- Small workloads (<1000 cycles): 5 warmup iterations
- Medium workloads (<10000 cycles): 3 warmup iterations
- Large workloads (>=10000 cycles): 1 warmup iteration

### 2. Use Volatile to Prevent Optimization

**Always prevent dead code elimination:**

```cpp
// BAD: Compiler may optimize away
int result = compute();

// GOOD: Force computation
int result = compute();
volatile int _sink = result;
(void)_sink;

// BEST: In the benchmark loop, store each call's result in a volatile sink.
// The store stays observable; the compiler may still fold or reuse the
// computation, so check for your build that the work runs each call
volatile int sink = 0;
auto result = perf.throughputLoop([&] {
  sink = compute();
}, "compute");
```

### 3. Check CV% for Stability

**Low CV% means reliable results:**

```cpp
auto result = perf.throughputLoop([&] { work(); }, "test");

// Automatic validation with adaptive thresholds
EXPECT_STABLE_CV_CPU(result, perf.config());

// Or manual check
EXPECT_LT(result.stats.cv, 0.10) << "High jitter detected";
```

**If CV% is high (>10%):**

- Use `taskset` to pin to specific cores
- Close background applications
- Increase warmup iterations
- Increase sample count (--repeats 30)
- Check for thermal throttling

### 4. Use Quick Mode During Development

**Fast iteration for development:**

```bash
# Quick mode: Fewer cycles and repeats
./MyComponent_PTEST --quick --gtest_filter="*MyTest"

# Equivalent to (unless you override explicitly):
./MyComponent_PTEST --cycles 5000 --repeats 5 --warmup 2
```

**Production mode for CI:**

```bash
# More samples for stable results
./MyComponent_PTEST --cycles 100000 --repeats 30 --csv ci_results.csv
```

### 5. Compare Against Baseline

**Track performance over time:**

```bash
# Capture baseline
git checkout main
./MyComponent_PTEST --csv baseline.csv

# Test optimization
git checkout feature/optimization
./MyComponent_PTEST --csv optimized.csv

# Compare
bench compare baseline.csv optimized.csv
```

`bench compare` labels each test by how far its median moved, against a
threshold of 5% unless `--threshold` says otherwise, and lists the tests only
one of the two runs reported. The labels describe the difference between
these two runs rather than establishing that the code got slower, so confirm
a small change on a noisy test (a high CV in either run) by measuring again.

### 6. Use Profilers to Find Hotspots

**Don't guess - measure:**

```bash
# Find hotspots (perf record writes the samples to perf.data)
./MyComponent_PTEST --profile perf --profile-args "record -g" --target-time 250ms \
    --gtest_filter="*Slow"

# Analyze
perf report -i MyComponent.Slow.perf/perf.data

# Focus optimization on top functions only
```

### 7. Test Multiple Payload Sizes

**Performance characteristics change with scale:**

```cpp
// Test scaling behavior
for (size_t size : {64, 256, 1024, 4096, 16384}) {
  auto result = testWithPayload(size);
  // Look for inflection points (cache boundaries)
}
```

### 8. Document Your Assumptions

**Make requirements explicit:**

```cpp
PERF_TEST(MyComponent, Throughput) {
  // ...

  // Document requirements clearly
  EXPECT_GT(result.callsPerSecond, 10000)
      << "Requirement: Must handle 10k ops/sec minimum";

  EXPECT_LT(result.stats.p90, 100.0)
      << "Requirement: the slowest repeats average under 100us a call";
}
```

---

## Troubleshooting

### High CV% (Unstable Results)

**Symptoms:**

- CV% > 10%
- Large difference between min and max
- Results vary between runs

**Causes and solutions:**

1. **CPU frequency scaling:**

   ```bash
   # Disable CPU frequency scaling
   sudo cpupower frequency-set --governor performance
   ```

2. **Background processes:**

   ```bash
   # Pin to specific cores (avoid core 0 which handles interrupts)
   taskset -c 2-9 ./MyComponent_PTEST --csv results.csv
   ```

3. **Thermal throttling:**

   ```bash
   # Monitor CPU temperature
   watch -n 1 sensors
   ```

   Let the machine cool between runs: `--warmup N` adds no pause, it runs a
   test's warmup body N times before measuring.

4. **Too few samples:**

   ```bash
   # Increase repeats for statistical confidence
   ./MyComponent_PTEST --repeats 30
   ```

5. **Workload too small:**
   - Measurement overhead dominates
   - Use more cycles or batch operations

### Suspiciously Fast Results

**If results are too good to be true, they probably are:**

1. **Compiler optimized away the work:**

   ```cpp
   // Add volatile to force computation
   volatile int sink = 0;
   auto result = perf.throughputLoop([&] {
     sink = compute();
   }, "compute");
   ```

2. **Workload is cached:**

   ```cpp
   // Ensure data is large enough to evict caches
   std::vector<uint8_t> data(10 * 1024 * 1024);  // 10MB > L3
   ```

3. **Empty loop:**

   ```cpp
   // Verify your lambda is non-empty
   auto result = perf.throughputLoop([&] {
     // Make sure there's actual work here!
   }, "oops");
   ```

### Build Errors

**Missing headers:**

```cpp
#include "Perf.hpp"  // Correct path
```

**Linker errors:**

```cmake
# Ensure CMakeLists.txt links benchmarking library
target_link_libraries(MyComponent_PTEST
  PRIVATE
    bench
    GTest::gtest
)
```

### Runtime Errors

**Segmentation fault:**

- Check array bounds in benchmark code
- Verify pointers are valid
- Use AddressSanitizer: `cmake -DCMAKE_CXX_FLAGS="-fsanitize=address"`

**CSV not created:**

```bash
# Ensure path is writable
./MyComponent_PTEST --csv /path/to/results.csv

# Check file was created
ls -la results.csv
```

**Profiler not starting:**

```bash
# perf: above 2, perf_event_paranoid refuses a user's counters
sudo sysctl -w kernel.perf_event_paranoid=2

# RAPL needs read access to /dev/cpu/0/msr; the doctor names what is missing
bench doctor ./MyComponent_PTEST --profile rapl
```

---

## See Also

- **[API Reference](API_REFERENCE.md)** - Complete API documentation
- **[GPU Guide](GPU_GUIDE.md)** - GPU benchmarking guide
- **[Demos](../demo/docs/)** - Interactive CPU demos (01-09) with step-by-step walkthroughs
- **CLI Tools:** `tools/README.md` - CLI tools reference
- **[CI/CD Integration](CI_CD_INTEGRATION.md)** - Automated regression detection
- **[Troubleshooting](TROUBLESHOOTING.md)** - Common issues and solutions
- **[Main README](../../../README.md)** - Framework overview
