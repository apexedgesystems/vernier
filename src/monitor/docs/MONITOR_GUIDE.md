# vernier::monitor -- Runtime Performance Monitor

**Namespace:** `vernier::monitor`
**Platform:** Linux-only
**C++ Standard:** C++20 (C++23 used when available)

Lightweight, lock-free instrumentation library for measuring runtime
behavior of long-running applications. Complements the `vernier::bench`
harness, which targets controlled benchmark loops; `vernier::monitor`
targets observability in real runs you can't repeat.

## At a glance

| Capability          | API                                                        |
| ------------------- | ---------------------------------------------------------- |
| Scoped timer        | `VERNIER_MONITOR_SCOPE(monitor, "name", tag)`              |
| Point-in-time gauge | `VERNIER_MONITOR_GAUGE(monitor, "name", tag, value)`       |
| Counter increment   | `VERNIER_MONITOR_INCREMENT(monitor, "name", tag[, delta])` |
| Threshold alert     | `monitor.setThreshold("name", tag.id, thresholdUs)`        |
| End-of-run summary  | `monitor.stop()` (also auto-called by the destructor)      |
| Disable             | `cfg.enabled = false`, `VERNIER_MONITOR=0`, `setEnabled()` |

Recording a sample takes no lock and no allocation: the scope guard reads
a steady clock on entry and exit and copies the scope name into a
fixed-size record, and the record is published into one slot of a bounded
MPMC ring buffer. A dedicated I/O thread drains that queue into the
configured sinks and into the in-memory summary. Disabling stops a sample
at the enabled check inside the recording call -- the queue is still
allocated at construction, the scope guard still reads the clock and
copies the name, and the arguments you pass to the macros are still
evaluated -- so "disabled" means "records nothing", not "costs nothing".
A scope's record also reads the threshold table that `start()` published,
through one acquire load, so that a producer recording while `start()`
publishes a table reads it whole. On x86-64 that load is an ordinary `mov`.
On Arm cores it is a load-acquire instruction (`ldar`): on a Jetson AGX
Thor, in a loop that did nothing but record scopes, it made each record
10.3 to 13.0 ns slower with one threshold set and 18.9 to 29.4 ns slower
with eight, 12.6 to 26.2% of a record, over six separate measurements of
nine rounds each. Those are what that loop showed on that board; cache,
memory, scheduling and the work around a record can change them in an
application. This guide quotes no other per-sample time,
and the repository's tests measure none.

The C++ blocks below are fragments of a program that links
`vernier::monitor`: statements of a function, after the includes and the
monitor that [Construction](#construction) shows.
[`MonitorEnvVarExample.cpp`](../examples/MonitorEnvVarExample.cpp) is a whole
program.

## Lifecycle

The documented sequence is: configure, set thresholds, `start()`,
instrument, let the producers finish, `stop()`.

```cpp
vernier::monitor::Monitor monitor(cfg);
monitor.setThreshold("decode", decoder.id, 5000);  // before start()
monitor.start();                                   // sinks + I/O thread
// ... instrumented work on any number of threads ...
monitor.stop();                                    // drains, then reports
```

| Call                              | What it does                                                                                                                                |
| --------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| Construction                      | Allocates the queue. No thread, no sink, no output file.                                                                                    |
| `start()`                         | Freezes the thresholds, opens the configured sinks, starts the I/O thread. Idempotent.                                                      |
| `start()` while disabled          | Nothing: no thread, no sink, no output file, no summary at `stop()`, and `isRunning()` stays false.                                         |
| `setEnabled(true)` then `start()` | Starts a monitor that was disabled at its first `start()`.                                                                                  |
| `setEnabled(false)` while running | Later recording calls return at the enabled check. It is a switch, not a barrier: samples already queued are kept and reported.             |
| `stop()`                          | Writes every sample queued before it to the sinks and the summary, joins the I/O thread, then reports. Idempotent; the destructor calls it. |

`stop()` prints the summary table to stderr only when the console sink is
configured. Output selection does not affect measurement: with
`SINK_NONE`, or with the console sink off, samples are still collected
and `monitor.summary()` still carries the whole table.

## Construction

```cpp
#include "src/monitor/inc/Monitor.hpp"
#include "src/monitor/inc/MonitorConfig.hpp"

vernier::monitor::MonitorConfig cfg;
cfg.queueCapacity = 8192;
cfg.sinks         = vernier::monitor::SINK_CONSOLE | vernier::monitor::SINK_FILE;
cfg.filePath      = "/tmp/run.vmon";
cfg.consoleLevel  = vernier::monitor::AlertLevel::WARNING;

vernier::monitor::Monitor monitor(cfg);
const vernier::monitor::MonitorTag decoder{"decoder", 1};
```

## Configuration from the environment

`configFromEnv()` builds the same `MonitorConfig` from environment
variables, so one instrumented binary covers several deployments without
a rebuild:

```cpp
auto cfg = vernier::monitor::configFromEnv();
vernier::monitor::Monitor monitor(cfg);
```

The defaults are the struct's own: enabled, console sink at `INFO`, no
file, 4096-slot queue. Set the variables to change them.

| Var                                  | Effect                                                |
| ------------------------------------ | ----------------------------------------------------- |
| `VERNIER_MONITOR=0`                  | a false value disables; unset leaves it enabled       |
| `VERNIER_MONITOR_DISABLE=1`          | disable, whatever `VERNIER_MONITOR` says              |
| `VERNIER_MONITOR_FILE=/tmp/run.vmon` | add the file sink with this path                      |
| `VERNIER_MONITOR_CONSOLE=WARNING`    | console minimum level; `off` removes the console sink |
| `VERNIER_MONITOR_QUEUE=8192`         | capacity, rounded up to a power of two; at most 2^20  |

`VERNIER_MONITOR` and `VERNIER_MONITOR_DISABLE` treat `0`, `false`, `off`,
`no` and an empty value as false and any other value as true. The
comparison is exact, so `FALSE` and `Off` count as true.

Same code, different deployments:

```bash
# Default: per-sample lines and the summary table on stderr
./my_app

# Silent run: no console output, no summary, samples collected in memory
VERNIER_MONITOR_CONSOLE=off ./my_app

# Investigation: breaches and the summary on the console, all in the file
VERNIER_MONITOR_FILE=/tmp/issue.vmon \
VERNIER_MONITOR_CONSOLE=WARNING \
./my_app

# Records nothing at all
VERNIER_MONITOR_DISABLE=1 ./my_app
```

## Instrumentation patterns

### Scoped timer (RAII)

```cpp
void processFrame() {
  VERNIER_MONITOR_SCOPE(monitor, "process_frame", decoder);
  // ... work ...
}  // duration recorded on scope exit
```

### Multi-phase scope

```cpp
void processFrame() {
  {
    VERNIER_MONITOR_SCOPE(monitor, "decode", decoder);
    decodeStream();
  }
  {
    VERNIER_MONITOR_SCOPE(monitor, "render", decoder);
    renderFrame();
  }
}
```

### Counters and gauges

```cpp
// Monotonic counter (e.g. frames produced)
VERNIER_MONITOR_INCREMENT(monitor, "frames", decoder);

// Counter with custom delta
VERNIER_MONITOR_INCREMENT(monitor, "bytes_written", io, n);

// Point-in-time gauge (e.g. current queue depth)
VERNIER_MONITOR_GAUGE(monitor, "queue_depth", decoder, queue.size());
```

### Threshold alerts

```cpp
// Warn (and flag in summary) if "decode" ever exceeds 5 ms.
// setThreshold takes the numeric tag id, not the full MonitorTag.
monitor.setThreshold("decode", decoder.id, 5000);  // before start()
```

`start()` freezes the thresholds into the table the recording path reads,
so a threshold set afterwards applies only to a later `start()`. A scope is
known by the first 31 characters of its name, as a sample keeps it: a longer
name finds its threshold, and a threshold set for a name alike in those 31
characters replaces the one set before, as one set again for the same name
does.

When a scope exceeds its threshold, the sample is flagged as
`THRESHOLD_BREACH`, and the console sink writes a line for it at once,
whatever its level, so an operator can react in real time; the file sink
records it too. A sink at `WARNING` writes breaches and nothing else, and so
does one at `CRITICAL`.

## Output

The end-of-run summary table groups samples by tag, scope and kind, so a
counter (`(c)`) or gauge (`(g)`) sharing a scope's name has a row of its own.
The shipped example,
[`MonitorEnvVarExample.cpp`](../examples/MonitorEnvVarExample.cpp),
run with breaches and the summary on the console:

```bash
VERNIER_MONITOR_CONSOLE=WARNING ./build/native-linux-release/bin/examples/MonitorEnvVarExample
```

```
vernier::monitor summary
Tag                  Scope                       Calls     Median        P99        Max Breaches
-------------------- ------------------------ -------- ---------- ---------- ---------- --------
decoder/1            decode                         50    0.857 ms    0.863 ms    0.863 ms        0
decoder/1            frames (c)                     50          -          -         50        -
decoder/1            render                         50    0.457 ms    0.462 ms    0.462 ms        0
io/2                 queue_depth (g)                50      7.000     15.000     15.000        -

Total samples: 200 | Dropped: 0 | Wall time: 0.1 s
```

A scope's row gives the median, the 99th percentile and the largest of its
durations, in milliseconds, and how many breached its threshold. A counter's
row, marked `(c)`, gives the number of increments in `Calls` and their sum in
`Max`. A gauge's row, marked `(g)`, gives the median, 99th percentile and
largest of its readings, in the gauge's own unit. A scope whose own name ends
in a space and `(c)`, `(g)` or `(s)` has a space and `(s)` after it, in the
table and in its `summary().entries()` key, so it is never taken for another
row. In both, a tag's name is written with a backslash as `\\` and a colon
after a colon as `\:`, so a tag holding `::` is never taken for another tag.

Each row keeps its first 4096 values exactly. Past them it keeps a histogram
of 64 buckets per power of two instead, so its memory stops growing with the
run. Its P99, and its median when the count is odd, are then within 1/128 of
the exact values. When the count is even the median is the mean of the two
middle values, each within 1/128 of its own: so within 1/128 of the exact
median when the two do not lie either side of zero, and when they do, only
within 1/256 of their two magnitudes added (2049 readings each of -1 and
1.0078125 give 0, where the exact median is 1/256). A subnormal value, below
about 2.2e-308, can be off by twice as much. The row's `Calls`, a counter's
sum, `Max` and `Breaches` stay exact.

`stop()` writes it to stderr when the console sink is configured, after
the queue has been drained: `Total samples` counts every sample the
monitor accepted, `Dropped` counts what the ring buffer had no room for,
and the `Calls` column adds up to the difference. When the console sink
is off, the same table is still available through `monitor.summary()`.

The file sink appends one tab-separated line per sample, with no header: the
steady-clock timestamp in nanoseconds, the kind (`SCOPE`, `COUNTER` or
`GAUGE`), the tag as `name/id`, the scope name, the duration in nanoseconds
(0 for counters and gauges), and the value: a counter's delta, a gauge's
reading, and 0 for a scope. A scope that took longer than its threshold has
the threshold in microseconds as its value and a seventh field,
`THRESHOLD_BREACH`. The file is not a benchmark CSV, so `bench summary`,
`bench compare` and `bench-plot` do not read it; awk and pandas do:

```bash
# Calls, mean and longest duration of each timed scope
awk -F'\t' '$2 == "SCOPE" { k = $3 " " $4; n[k]++; s[k] += $5; if ($5 > m[k]) m[k] = $5 }
  END { for (k in n) printf "%-22s %6d calls  mean %.3f ms  max %.3f ms\n",
                            k, n[k], s[k] / n[k] / 1e6, m[k] / 1e6 }' /tmp/run.vmon
```

```python
import pandas as pd

cols = ["timestamp_ns", "kind", "tag", "scope", "duration_ns", "value", "flag"]
df = pd.read_csv("/tmp/run.vmon", sep="\t", header=None, names=cols)
scopes = df[df.kind == "SCOPE"]
print(scopes.groupby(["tag", "scope"]).duration_ns.describe(percentiles=[0.5, 0.99]))
```

A file it cannot open or write, and a file sink with an empty path, are
reported on stderr; the program goes on. A write failure is reported once,
then at `stop()` with an upper bound on what is missing: the records given
after the last write it confirmed and before the failure. The C library may
have written some of those before the write failed, so up to that many are
missing from the file, not necessarily all of them.

## When to reach for monitor vs. bench

- **vernier::bench** -- you control the iteration count; you want a
  statistical distribution of N repeats. Best for A/B comparisons and
  CI regression gates.
- **vernier::monitor** -- you can't replay; you want to know what
  actually happened in this one run. Best for production deployments
  and intermittent issues.

The two compose: a `bench` test can install a monitor to record its
internal phases for the end-of-run summary.

## See also

- [`src/monitor/examples/`](../examples/) -- end-to-end usage examples
- [`src/bench/docs/CPU_GUIDE.md`](../../bench/docs/CPU_GUIDE.md) -- the
  controlled-benchmark counterpart
