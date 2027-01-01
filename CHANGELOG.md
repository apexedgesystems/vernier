# Changelog

All notable changes to this project will be documented in this file.
Format based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

---

## v1.0.4 - Unreleased

### Changed

- **Breaking:** `CUDA_KEEP_INTERMEDIATES` is off by default. To keep nvcc's
  intermediate files, a folder per target and without ccache or sccache for
  CUDA, configure with `-DCUDA_KEEP_INTERMEDIATES=ON`; a launcher that may run
  such a cache through another command than `env` stays as given, with a
  warning.
  ([#84](https://github.com/apexedgesystems/vernier/pull/84),
  [#88](https://github.com/apexedgesystems/vernier/pull/88))
- **Breaking:** `perf_watchdog::handler(int)` is gone, because the watchdog no
  longer uses the application's alarm. Leave a case's timeout to
  `--profile-test-timeout`, or to `arm()` and `disarm()`; where you install a
  SIGALRM handler, supply your own function, which can read the case from
  `perf_watchdog::armed()`.
  ([#77](https://github.com/apexedgesystems/vernier/pull/77),
  [#88](https://github.com/apexedgesystems/vernier/pull/88))
- **Breaking:** `bench gpu-monitor` records `null` for a reading nvidia-smi
  cannot give, which `diff` shows as `unreadable` where it compares that
  reading. Read a device's fields, `index` and `name` apart, as a value or
  `null` in the JSON and as an `Option` in the Rust crate's `DeviceState`;
  earlier snapshots still load.
  ([#85](https://github.com/apexedgesystems/vernier/pull/85))
- **Breaking:** `BENCH_ABI_VERSION` is 11. Rebuild benchmarks against these
  headers, and a GPU benchmark together with its `libbench_cuda`.
  ([#82](https://github.com/apexedgesystems/vernier/pull/82),
  [#88](https://github.com/apexedgesystems/vernier/pull/88))
- **Breaking:** `--profile bpftrace` refuses a nonempty `PERF_BPF_OUT`, and
  takes `PERF_BPF_FMT` only as `text` or `json`, in any case, or empty for
  `text`. Pass `--profile-output-dir <dir>` instead of `PERF_BPF_OUT`, and set
  `PERF_BPF_FMT` to one of those or unset it.
  ([#82](https://github.com/apexedgesystems/vernier/pull/82))
- **Breaking:** `--profile offcpu` and `--profile bpftrace` refuse
  `--profile-args`, which neither reads. Drop it; bpftrace's scripts are
  chosen with `--bpf`.
  ([#82](https://github.com/apexedgesystems/vernier/pull/82))
- **Breaking:** `--profile perf` refuses the `perf stat` options whose report
  it does not read, stat text that does more than count the benchmark, and
  stat text `perf stat` itself rejects. Drop that text, and write long
  options by their whole names.
  ([#82](https://github.com/apexedgesystems/vernier/pull/82))
- **Breaking:** `--profile gperf --profile-analyze` with a heap capture alone
  fails its analysis stage. Drop `--profile-analyze` for a heap capture, or
  ask for `--profile-args both`.
  ([#82](https://github.com/apexedgesystems/vernier/pull/82))
- **Breaking:** `bench summary` shows `-`, and `bench summary --json` writes
  `null`, for an optional column a CSV row leaves empty or out. Read
  `wall_p10`, `wall_p90`, `stable`, `cycles` and `repeats` in the JSON as a
  value or `null`. ([#81](https://github.com/apexedgesystems/vernier/pull/81))
- **Breaking:** The monitor's summary table and `MonitorSummary::entries()`
  keep a counter, a gauge and a scope of one name in rows of their own. Code
  that reads a counter's or a gauge's row by key ends the key with a space and
  `(c)` or `(g)`; a scope whose name ends in one of those, or in a space and
  `(s)`, has a space and `(s)` after it, and a tag's backslash is written `\\`
  and a colon after a colon `\:`.
  ([#81](https://github.com/apexedgesystems/vernier/pull/81))
- **Breaking:** `MonitorFileSink` starts its file afresh at each `start()` of
  a monitor, so the file holds one run's records. Give each run its own path
  (`VERNIER_MONITOR_FILE` or `filePath`) to keep earlier runs' records.
  ([#81](https://github.com/apexedgesystems/vernier/pull/81))
- **Breaking:** The monitor summary's `ScopeStats` keeps a row's values exactly
  up to 4096 (`values`) and as a histogram past them (`buckets`), so the row's
  memory stops growing. Past 4096 values `values` is empty, and `p99()` and
  `median()` are within 1/128 of the exact values of normal size, but a median
  whose two middle values lie either side of zero only within 1/256 of their
  magnitudes added. Keep samples of your own for exact percentiles past 4096
  values, fill a `ScopeStats` through `record()` or by field name, and rebuild
  all code that shares the type.
  ([#81](https://github.com/apexedgesystems/vernier/pull/81),
  [#88](https://github.com/apexedgesystems/vernier/pull/88))
- `BenchDemo_04_CacheFriendly` sums 400,000 particles instead of 50,000 and
  prints no bandwidth estimate. Re-record a baseline that holds its rows.
  ([#88](https://github.com/apexedgesystems/vernier/pull/88))
- `throughputLoop()` prints a call's bytes read and written in bytes where they
  are under a megabyte, and says that its efficiency and hint are a heuristic
  against a fixed 12,000 MB/s.
  ([#88](https://github.com/apexedgesystems/vernier/pull/88))
- `make format` and `make format-check` run over the files git tracks. For files
  not added to git, name their folder: `make format PC_SCOPE=<folder>`.
  ([#84](https://github.com/apexedgesystems/vernier/pull/84),
  [#88](https://github.com/apexedgesystems/vernier/pull/88))
- `make format-check` also reads the workflows, the compose files and
  `CMakePresets.json`, and fails on a dependency tag that can move, such as
  `v1` or `1.x`. ([#84](https://github.com/apexedgesystems/vernier/pull/84))
- `make debug`, and every other preset build, sets `VERNIER_BUILD_GPU=ON` and
  `ENABLE_COVERAGE=OFF`, whatever its folder was last configured with. To build
  without the GPU, pass `CMAKE_EXTRA_ARGS="-DVERNIER_BUILD_GPU=OFF"` each time.
  ([#84](https://github.com/apexedgesystems/vernier/pull/84))
- `BenchmarkCPU_PTEST`'s read and payload rows give the bytes a call reads as
  `msgBytes`, so those of 1 KiB and more are `stable` under a CV of 3% instead
  of 10%. `CacheSweep.LoadCostRisesWithEachLevel` is in place of
  `CacheHierarchy.*`, and the `BranchPrediction.*` cases are gone: re-record a
  baseline that holds a removed row.
  ([#84](https://github.com/apexedgesystems/vernier/pull/84),
  [#88](https://github.com/apexedgesystems/vernier/pull/88))
- The Rust tools build no CUDA bindings where `nvcc` is on PATH, and their
  `cuda` feature selects nothing.
  ([#85](https://github.com/apexedgesystems/vernier/pull/85))
- `make format-check` fails on a Make-file line over 100 columns and on the
  common forms of an inline program.
  ([#80](https://github.com/apexedgesystems/vernier/pull/80))
- **Component tests run nightly on main** -- a Nightly workflow runs the checks
  `mk/checks.mk` registers, `make test-component` among them, on a schedule
  and on demand.
  ([#76](https://github.com/apexedgesystems/vernier/pull/76))
- **`make test` and `make testp` run the unit tests, and
  `make test-component` the component tests** -- pull-request CI and
  `make verify` run the unit tests; `make test-rig` runs the tests that need a
  rig.
  ([#76](https://github.com/apexedgesystems/vernier/pull/76))
- **`make test` and `make testp` fail when they select no test, and end by
  listing their slowest tests** -- a mistyped label or a tree without tests
  no longer passes as an empty run; the listing is information only.
  ([#76](https://github.com/apexedgesystems/vernier/pull/76))
- **Demo 08 compares the shared join implementations on Intel RAPL** -- its
  test names are now JoinV0/JoinV1, so earlier demo CSVs do not match them.
  ([#67](https://github.com/apexedgesystems/vernier/pull/67))
- **Demo 09 traces writes and lock hand-offs on the shared join example** --
  its [walkthrough](src/bench/demo/docs/09_BPFTRACE_PROFILER.md) is rewritten
  from a run on the documented Raspberry Pi 4 rig.
  **Action needed:** its test names change, so demo 09 CSVs from before this
  release do not join with newer ones, and `manySmallWrites()` and
  `singleBatchedWrite()` leave `helpers/DemoWorkloads.hpp`.
- **Demo 04 measures the shared SAXPY kernel and carries a copy without its
  bounds guard for Compute Sanitizer to find** -- the copy runs only under
  the tool, and a check registered with `ctest` under the `compute-sanitizer`
  label fails if the tool stops reporting its out-of-bounds read. Its
  walkthrough and reference CSV are captured on the Jetson AGX Thor rig. The
  demo's test names change, so CSVs captured from it before this release do
  not join with newer ones.
- **Demo 07 counts the instructions of the shared join example** --
  `BenchDemo_07_CallgrindProfiler` timed a linear against a binary search, and
  its walkthrough quoted instruction counts that workload cannot produce. It
  measures `joinV0` and `joinV1` from `src/bench/demo/examples/join`, one test
  and one CSV row each, and a test run by `ctest` holds V0 to several times
  V1's instructions per call. Its walkthrough,
  `src/bench/demo/docs/07_CALLGRIND_PROFILER.md`, is rewritten from a Release
  run on the documented Raspberry Pi 4 rig, whose timing CSV is committed at
  `src/bench/demo/reference/pi4/07_callgrind_profiler.csv`. Demo 07's test
  names change, so CSVs captured from it before this release do not join with
  newer ones, and `linearSearch` and `binarySearch` leave
  `helpers/DemoWorkloads.hpp`.
- **Demo 01 measures a shared example** -- `BenchDemo_01_BasicWorkflow`
  measures the two versions of the shared `join` example
  (`src/bench/demo/examples/`), one test each. Demo 01's tests are renamed
  (`SimpleThroughput`, `AccumulateVsManualLoop` and `QuickModeIteration`
  become `JoinV0` and `JoinV1`), so its CSVs from earlier releases do not join
  with newer ones.
- **Demo 02 (Nsight) measures the shared SAXPY example** --
  `BenchDemo_Gpu_02_NsightProfiler` times the example's `G0` and `G1` versions
  and the kernel in each version's launch shape, and its walkthrough,
  `src/bench/demo/docs/11_NSIGHT_PROFILER.md`, is rewritten from runs on the
  documented Jetson AGX Thor rig, with the reference CSV at
  `src/bench/demo/reference/thor/11_nsight_profiler.csv`. The tests are renamed
  (`NsightProfiler.G0`, `G1`, `KernelOneThreadPerBlock`,
  `Kernel256ThreadsPerBlock`, `LaunchShapeSpeedup`), so capture a new baseline:
  demo 02 CSVs from earlier releases do not join with newer ones.
- **Demo 13 (NVTX) is a GPU demo on the shared SAXPY example** --
  `BenchDemo_Gpu_05_NvtxAnnotation` times the example's `G1` as it is and in
  three named NVTX ranges, with a check registered with `ctest` under the
  `demo` and `nsight` labels, and its walkthrough and reference CSV are
  captured on the documented Jetson AGX Thor rig. It replaces
  `BenchDemo_10_NvtxAnnotation` and its test `Nvtx.PhasedWorkload`, so CSVs
  captured from that demo before this release do not join with newer ones.
- **The GPU harness's CUPTI collector stands down only inside an Nsight session
  or on request** -- it stands down when nsys or ncu started the process
  (`bench run --profile nsight|ncu`, or a wrap typed by hand, recognised from
  `NSYS_PROFILING_SESSION_ID` or `NV_NSIGHT_INJECTION_PORT_BASE`) or when
  `VERNIER_DISABLE_CUPTI` is true, and a `--profile` value alone no longer turns
  it off. `VERNIER_DISABLE_CUPTI` reads `1`, `true`, `yes` or `on` as true and
  `0`, `false`, `no`, `off` or an empty value as false, in any letter case, and
  false does not override a session; any other value is a configuration error
  (building a GPU case or a `CuptiCollector` throws `std::invalid_argument`).
  With an Nsight version that does not export those session variables, set
  `VERNIER_DISABLE_CUPTI=1` when wrapping.
  ([#48](https://github.com/apexedgesystems/vernier/pull/48),
  [#79](https://github.com/apexedgesystems/vernier/pull/79))
- **Demo 03 profiles the shared join example** --
  `BenchDemo_03_GperfProfiler` measures the two `join` versions, one test
  each, instead of a bubble sort a Release build inlined out of every profile.
  Demo 03's tests are renamed (`BubbleSortHotspot` and `StdSortOptimized`
  become `JoinV0` and `JoinV1`), so its CSVs from earlier releases do not join
  with newer ones, and `bubbleSort` and `fastSort` leave
  `helpers/DemoWorkloads.hpp`.
- **Demo 11 measures the join example's peak heap** --
  `BenchDemo_11_MassifProfiler` measures the two `join` versions at 20,000
  words, one test each, instead of allocating an 8 MB buffer per call.
  Demo 11's tests are renamed (`SmallChurn` and `PooledReuse` become `JoinV0`
  and `JoinV1`), so its CSVs from earlier releases do not join with newer ones.
- **Demo 15 (heaptrack) measures the shared `join` example** --
  `BenchDemo_15_HeaptrackProfiler` measured a vector filled by `push_back`
  without `reserve` against a reserved vector cleared and reused. It measures
  `joinV0` and `joinV1` instead, one version per test (`Heaptrack.JoinV0`,
  `Heaptrack.JoinV1`), and each test calls only its own version, so a heaptrack
  trace of one test holds none of the other version's allocations. The
  example's unit tests count the calls to `operator new` each version makes and
  fail unless `joinV1` makes one per call at every size tested and `joinV0`, at
  1,000 parts, makes at least 500 times as many; it makes about two per part.
  Its walkthrough, `src/bench/demo/docs/21_HEAPTRACK_PROFILER.md`, is rewritten
  from a Release run on the documented Raspberry Pi 4 rig: it records each
  version through `bench run --profile heaptrack`, reads the report with
  `heaptrack_print` (1,995 allocations per call against 1), names the recording
  with a glob because heaptrack writes `run.zst` or `run.gz` depending on the
  installation, and shows what a build with tcmalloc does to the counts. That
  run's CSV is committed at
  `src/bench/demo/reference/pi4/21_heaptrack_profiler.csv`. The demos README's
  contract lets a walkthrough's check live in the unit tests of the example it
  measures when a check inside the demo would change what the demo shows, as
  here: a counting `operator new` in the demo would let heaptrack see its C++
  allocations even with tcmalloc loaded. The demo's test names change, so CSVs
  captured from it before this release do not join with newer ones.
- **Demo 16 and walkthrough 22 show allocation attribution with the shared
  join example** -- including profiling-enabled jemalloc setup on the
  Raspberry Pi 4. Cases are now `Jemalloc.JoinV0` and `Jemalloc.JoinV1`;
  recapture older CSV references to compare the renamed cases.
  ([#69](https://github.com/apexedgesystems/vernier/pull/69))
- **Demo 02 (perf) reworked around the shared `join` and `filter` examples** --
  `BenchDemo_02_PerfProfiler` measures the shared `join` example and a new
  `filter` example, with a Raspberry Pi walkthrough
  (`src/bench/demo/docs/02_PERF_PROFILER.md`) and a reference capture
  (`src/bench/demo/reference/pi4/02_perf_profiler.csv`). Demo 05 is folded
  into demo 02 as the filter example, and its standalone executable,
  `BenchDemo_05_BranchOptimization`, is removed. Demo 02's cases are renamed,
  so its CSVs need fresh baselines, and demo 05's CSVs have no successor.
- **Demo 12 (memcheck) measures the shared `join` example and carries a bug
  for memcheck to find** -- `BenchDemo_12_MemcheckProfiler` measures `joinV0`
  and `joinV1`, one version per test, instead of a workload written for the
  demo, and a third case calls a deliberately wrong join that writes one byte
  past its buffer. That case runs only under valgrind and skips itself
  anywhere else; a check registered with `ctest` under the `memcheck` label
  fails if memcheck stops reporting the write. Its walkthrough,
  `src/bench/demo/docs/15_MEMCHECK_PROFILER.md`, is rewritten from a Release
  run on the documented Raspberry Pi 4 rig, replacing a leak size no run
  produced; that run's CSV is committed at
  `src/bench/demo/reference/pi4/15_memcheck_profiler.csv`. The demo's test
  names change, so CSVs captured from it before this release do not join with
  newer ones.
- **Demo 06 measures threads sharing the join example** --
  `ThreadScaling.CoarseLock` and `ThreadScaling.NoSharing` time the shared
  `join` example called from several threads, under one lock and with a total
  per thread, and demo 06's walkthrough is rewritten for them. They replace
  `MutexContention`, `AtomicLockFree` and `SingleThreadBaseline`, so older
  demo 06 CSVs do not join with newer ones, and `incrementMutex` and
  `incrementAtomic` are removed from `helpers/DemoWorkloads.hpp`.
- **Demo 14 (helgrind) shows a data race beside its locked fix** -- helgrind
  names the line where threads add the shared `join` example's result to one
  total without a lock and reports nothing for the version that takes a mutex,
  which walkthrough 20 measures: holding the lock across the join, four
  threads are no faster than one. The demo's test names change, so CSVs
  captured from it before this release do not join with newer ones.
- **Demo 03 (GPU shared memory) reports its tiles to the harness and checks
  its answers** -- each of its tests checks the transpose it measured, and a
  check registered with `ctest` under the `demo` and `ncu` labels counts its
  bank conflicts with Nsight Compute. Walkthrough 12 is rewritten from a Release
  run on the documented Jetson AGX Thor rig, whose CSV is committed as its
  reference. The test `SharedMemoryOpt.SharedConflictFree` is renamed
  `SharedMemoryOpt.SharedPadded`, so that row of CSVs captured before this
  release does not join with newer ones.
- Demo 13 compares coarse locking with per-thread totals using the shared join
  example, with a Pi walkthrough. Re-record earlier demo 13 CSVs after the
  test-name change. ([#60](https://github.com/apexedgesystems/vernier/pull/60))
- **`vernier::monitor`: a disabled monitor produces nothing, and the summary
  follows the console sink** -- `start()` on a monitor whose configuration has
  `enabled = false` (or that `VERNIER_MONITOR_DISABLE=1` disabled) returns
  without creating the I/O thread, without opening the output file at
  `filePath` and without arming a summary: `isRunning()` reports false, no empty
  file appears next to the run and `stop()` prints no empty summary table.
  Activate such a monitor with `setEnabled(true)` followed by `start()`. `stop()` prints the
  summary table to stderr only when the console sink is configured, so
  `VERNIER_MONITOR_CONSOLE=off` and a file-only or `SINK_NONE` configuration are
  silent. Measurement is unaffected by that choice: `SINK_NONE` still collects
  in memory and `summary()` still carries the full table, and samples recorded
  before `setEnabled(false)` are kept and reported at `stop()`. A script that
  parsed the summary off stderr from a file-only run needs the console sink
  enabled; one that tested for the created file as a sign that a disabled run
  had started needs another signal.
- **The monitor guide, headers and example describe the shipped behaviour** --
  `MONITOR_GUIDE.md` gains a lifecycle section (configure, set thresholds,
  `start()`, instrument, let the producers finish, `stop()`) and states what a
  disabled monitor and a console-off monitor do. Three claims are gone, because
  the repository does not support them: a "zero-overhead disable" row (a
  disabled monitor still reads the clock, copies the scope name and evaluates
  the arguments you pass the macros), a per-sample cost of "~100-200ns" (no
  measurement backs a figure), and "stays silent until the operator sets the
  env var" (the default configuration is enabled with the console sink, and
  `VERNIER_MONITOR_CONSOLE=off` or `VERNIER_MONITOR_DISABLE=1` is what makes a
  run quiet). `MonitorEnvVarExample` shows the same four environments and the
  explicit `stop()`.
- **tcmalloc is opt-in (`VERNIER_LINK_TCMALLOC`, default `OFF`)** -- `libbench`
  and every `vernier_add_ptest` target link `libtcmalloc` only when configured
  with `-DVERNIER_LINK_TCMALLOC=ON`, instead of whenever the gperftools dev
  package happens to be installed at configure time. tcmalloc replaces `malloc`
  and `operator new` for the whole process, so an implicit link made the same
  source measure a different allocator from one machine to the next, and preload
  heap profilers (heaptrack), which interpose the malloc family only, recorded
  almost none of a C++ benchmark's allocations. gperftools CPU profiling
  (`--profile gperf`) is unaffected.
  **Action needed for gperftools heap profiling:** configure with
  `-DVERNIER_LINK_TCMALLOC=ON`. Without it, `--profile gperf --profile-args heap`
  (or `both`) runs unprofiled, says why and fails the run (exit status 4 if the
  tests pass). With it, the heaptrack backend warns that C++ allocations will be
  missing from its trace. Allocation-heavy timings captured on a machine that
  had the dev package installed are not comparable across this change.
- **One rule for profile artifact folders: a folder is named after what its
  data covers** -- per-test data goes to `<root>/<Suite.Case>.<tool>/`,
  per-process data (a tool that `bench run` wraps around the whole binary) to
  `<root>/<binary>.<tool>/`. What changes for a user:
  - Under `bench run --profile callgrind|massif|memcheck|helgrind|heaptrack|
compute-sanitizer|nsight|ncu|jemalloc` the benchmark no longer creates an
    empty `<Suite.Case>.<tool>/` folder per test next to the real output in
    `bench-out/<binary>.<tool>/`, and the CSV `profileDir` column names that
    real folder instead of the empty one. Running the binary under the tool by
    hand is unchanged: the per-test folder is created and the printed hint
    points at it.
  - A parameterized or typed test (GoogleTest puts `/` in its name) gets one
    flat folder in which `/` is written as `+2F` and `+` as `+2B`
    (`Sizes+2FCopy.Run+2F3.gperf/`), not a folder nested inside directories
    named after fragments of the test name (`Sizes/Copy.Run/3.gperf/`). The
    folder name decodes back to exactly one test name, so two tests whose
    names differ only in `/` versus another character (`A_B/C.Run/0`,
    `A/B_C.Run/0`) keep separate folders. Names without `/` or `+` are
    unchanged. `+` was chosen because the folder is passed on to tools that
    give other characters a meaning of their own in output paths (valgrind
    and nsys expand `%`, jemalloc's `MALLOC_CONF` ends an option at `,`), and
    it needs no quoting in a shell. Scripts that read the nested path need the
    flat one.
  - `--profile ncu` names its per-test folder `<Suite.Case>.ncu/` (it was
    `.nsight`), matching `bench-out/<binary>.ncu/`. `--profile nsight` keeps
    `.nsight` in every mode.
  - The rocprof and compute-sanitizer hints print their folder with a leading
    `./`, as the other backends do; the folder is the same.
    Default roots are unchanged: the working directory for in-process backends,
    `bench-out/` for wrapped ones.
- **Unknown long options produce a warning** -- a test binary given a `--option`
  that neither vernier nor GoogleTest recognizes prints one stderr line naming
  it (`[WARN] unknown option '--target-tmie': ...`); the argument is still
  passed through and the run continues with exit status unaffected. A mistyped
  flag, or a binary built before a flag existed, otherwise ran on defaults
  without saying so. `--gtest_*`, `--help` and the GPU harness options
  (`--gpu-warmup`, `--gpu-device`, `--gpu-memory`, `--min-speedup`,
  `--capture-um`) are exempt. Consumers that pass their own long options
  through `PERF_MAIN` will see one line per option.
- **`bench compare` labels a test by the change in its reported median** --
  a test is labelled `REGRESSION` when the candidate's median is more than
  `--threshold` percent above the baseline's, `IMPROVEMENT` when it is more
  than `--threshold` percent below it, and `neutral` otherwise, including at
  exactly the threshold. Exactly means in the decimals the CSVs report: a
  candidate median of 1.05 against a baseline of 1 is 5% and stays neutral
  at `--threshold 5`, although binary floating point computes the change as
  5.000000000000004%. The comparison reads two summary CSVs, which carry
  no observations, so it runs no test for statistical significance: the
  p-value the table and the Markdown table printed is gone, the
  `p_value` field of the JSON output is `null`, and the label no longer
  depends on it. A median 20% above its baseline whose reported outer
  quantiles happened not to move was labelled `neutral` with `p 0.9941` and
  passed `--fail-on-regression`; it is now a regression and fails that gate.
  The table and the Markdown table carry each run's CV in place of the
  p-value, as context for how spread out that run was; neither CV measures
  the spread between the two runs. Noise-aware comparison from real
  observations is future work, not part of this release.
  **Action needed:** a consumer that reads the `--json` output takes the
  results from the `results` array of the JSON document, which also carries
  `threshold_pct`, `baseline_only` and `candidate_only`; the document was a
  bare array of results. A gate that was passing because a p-value suppressed
  its labels will start failing on the changes it was always meant to catch.
- **A profiler request that fails fails the run** -- an unknown profiler, a
  request its tool cannot collect (which creates no folder), a requested
  analysis that fails (which keeps the capture) and a bpftrace or offcpu
  capture that does not complete are reported, and the run exits with status
  4 if its tests passed, also for a profiler built by its backend's own
  constructor or factory
  ([troubleshooting](src/bench/docs/TROUBLESHOOTING.md#--profile--failed-and-exit-status-4)).
  **Action needed:** a CI job that passed without its requested profile now
  fails; a benchmark with its own `main()` returns
  `vernier::bench::ProfilerRegistry::finishRun()` as the
  [advanced guide](src/bench/docs/ADVANCED_GUIDE.md#perf_main-macro) shows; a
  script that matched `bench run`'s `parse error` matches
  `the benchmark exited with status`.
- **`--profile-check` also checks one selected request** -- given
  `--profile <name>` and that request's options, it adds a `Selected request`
  row with the report a run of the request prints, `--profile-check-json` adds
  `backendScope` and, with a request, `selected` while keeping every existing
  key, and both check flags work in any position. A script that matched the
  old text header needs the new one,
  `=== Profiler Backend Doctor (default mode of each backend) ===`, and a
  backend registered without a check reports `unverified` instead of OK.
  ([#82](https://github.com/apexedgesystems/vernier/pull/82))
- **bpftrace and offcpu run as the current user unless `BENCH_SUDO=1`** --
  **Action needed:** a setup that relied on bpftrace's implicit `sudo -n` sets
  `BENCH_SUDO=1` (or `true`, `yes`, `on`). `PERF_BPF_SUDO` remains through
  1.0.4 as a deprecated alias for the `bpftrace` backend only and warns;
  `BENCH_SUDO` wins when both are set, and an invalid `BENCH_SUDO`, or an
  invalid alias on its own, is a configuration error that launches nothing.
  See the [BPF scripts guide](src/bench/docs/BPF_SCRIPTS.md#requirements) for
  the privileges and the sudoers grant.
- **perf's doctor row and run follow real counter access** -- the check counts
  the benchmark process briefly with `perf stat` as the current user instead
  of reading `kernel.perf_event_paranoid`, and a perf that is denied or does
  not run is an error and is never launched; vernier does not elevate perf.
  `record`, `mem` and `c2c` are checked only for that counting access and
  reported `unverified`.
  ([#82](https://github.com/apexedgesystems/vernier/pull/82))
- **gperf checks the requested mode and runs the analyzer it finds** -- a mode
  word other than `cpu`, `heap` and `both`, a mode the build lacks and a
  capture that cannot first remove the previous run's profile, that
  gperftools does not start or that writes no profile fail the run, and
  `--profile-analyze` runs the first of `google-pprof` and `pprof` on `PATH`,
  whose absence or failure fails the run and keeps the capture.
  **Action needed:** give gperf's `--profile-args` its modes alone, and unset
  `CPUPROFILE` and `HEAPPROFILE`.
  ([#82](https://github.com/apexedgesystems/vernier/pull/82))
- **jemalloc profiling now checks allocator support and validates the
  benchmark's own exit heap dump** -- metadata helpers run without the
  profiler environment. Use a jemalloc built with profiling; `jeprof` is
  needed only to read dumps.
  ([#69](https://github.com/apexedgesystems/vernier/pull/69))
- **GPU cells a run cannot measure are empty, and the run says why** -- the GPU
  harness fills the `cupti*` cells only from complete CUPTI records, the NVML
  cells only from readings NVML reported, `occupancy` (an estimate from the
  launch shape, not a measured occupancy) only for a declared launch
  configuration and `memBandwidthGBs` only for declared transfers, and names on
  stderr what is missing. `smClockMHz`, `throttling`, `occupancy` and
  `memBandwidthGBs`, which read 0 when nothing was measured, are now empty, so
  a consumer parsing them as numbers must accept an empty cell;
  `CuptiCollector` gains `unavailableReason()` and `windowProblem()`.
- **Walkthrough 19 reads the GPU columns of a kernel test's row** --
  `src/bench/demo/docs/19_CUPTI_KERNEL_METRICS.md` is rewritten from runs of
  demo 02's two kernel tests on the documented Jetson AGX Thor rig: what each
  GPU column holds and where it comes from, with the reference CSV at
  `src/bench/demo/reference/thor/19_cupti_kernel_metrics.csv`.
- **`bench nsight-parse` replaces the Python `nsight-parse`** -- it reads
  Nsight Compute reports with `ncu --import` and Nsight Systems reports through
  a private export of each into the same CSV of its own (a `file` column after
  `report`, and ncu's values as plain numbers in base units), which
  `bench summary`, `bench compare` and `bench-plot` do not accept, and exits 1,
  naming the input, when a requested input could not be read, still writing the
  rows it did read (a summary with no data is a warning; `--timeout` bounds each
  tool command). Scripts put `bench` in front and drop the word `parse`; one
  that reads the CSV by column position or scales ncu's values needs updating,
  and one that relied on exit 0 after a failed read now sees 1.
  ([#61](https://github.com/apexedgesystems/vernier/pull/61),
  [#79](https://github.com/apexedgesystems/vernier/pull/79))
- `make cuda-check` builds every CUDA target and runs the GPU unit tests that
  need no device, and `make verify` runs it beside every other pull-request
  lane, the AddressSanitizer selection included.
  ([#74](https://github.com/apexedgesystems/vernier/pull/74))
- The heap-profiling and AddressSanitizer lanes run their unit cases on every
  pull request and their component cases nightly, as
  `make test-heap-component` and `make asan-component`.
  ([#74](https://github.com/apexedgesystems/vernier/pull/74))
- The nightly workflow also runs `make tsan` and `make ubsan`, so a data race
  or undefined behaviour in a unit test's path fails a run on main.
  ([#74](https://github.com/apexedgesystems/vernier/pull/74))
- `make lint-rust` runs clippy over the Rust tools, every warning an error;
  the Rust CI job and `make verify` run it after the Rust tests.
  ([#74](https://github.com/apexedgesystems/vernier/pull/74))

### Fixed

- **Breaking:** `bench gpu-env` exits 1 where a check fails, and
  `bench gpu-topo` where it finds no GPU. Have a script that runs either on
  such a host accept that status; the report is still printed.
  ([#85](https://github.com/apexedgesystems/vernier/pull/85))
- **Breaking:** `bench run` reads a `--csv` given after `--` as its own:
  `--analyze` summarises that file, and two different paths are refused. Give
  the path once. ([#85](https://github.com/apexedgesystems/vernier/pull/85))
- **Breaking:** The benchmark's numeric flags exit 2 on a value that is not a
  number in their range, naming the flag and the value, and `bench run` and
  `bench profile-all` refuse such a value before anything starts. Pass each
  flag a value in its range; `--cycles 0` and `--gpu-warmup 0`, which ran
  as 1, are refused.
  ([#81](https://github.com/apexedgesystems/vernier/pull/81))
- The Rust crate's `stats::mann_whitney_u` takes only equal observations as tied
  and gives a p-value of 1 where U is within 0.5 of its mean, as for two equal
  samples. With both samples nonempty, a value that is not finite gives NaN; an
  empty sample still gives 1.
  ([#88](https://github.com/apexedgesystems/vernier/pull/88))
- The replay metric list (`ReplayMetrics`, `--profile-args replay`) asks ncu for
  `smsp__thread_inst_executed_per_inst_executed.pct`,
  `smsp__inst_executed_pipe_alu.avg.pct_of_peak_sustained_elapsed` and
  `smsp__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed` in place of
  `smsp__average_warps_issue_stalled_per_issue_active.pct`,
  `smsp__inst_executed_pipe_alu_pred_on.avg.pct_of_peak_sustained_elapsed` and
  `smsp__inst_executed_pipe_fma_type_fp32.avg.pct_of_peak_sustained_elapsed`,
  which ncu leaves out of its report without an error. Use the new names in a
  metric list of your own.
  ([#73](https://github.com/apexedgesystems/vernier/pull/73),
  [#88](https://github.com/apexedgesystems/vernier/pull/88))
- `ScopeStats::minVal` is the least value of a monitor row whose values are all
  above 1e18, instead of 1e18. For a row of NaN alone it and `maxVal` are NaN,
  instead of 1e18 and 0.
  ([#77](https://github.com/apexedgesystems/vernier/pull/77),
  [#88](https://github.com/apexedgesystems/vernier/pull/88))
- The `iwyu-local` pre-commit hook names, through clang-tidy, the includes each
  C++ source of `src/` in the selected compile database lacks or does not use.
  It fails without that tool or such a source; the database is the debug
  tree's, or that of `BUILD_DIR`. It runs only on request:
  `pre-commit run iwyu-local --hook-stage manual --all-files`.
  ([#88](https://github.com/apexedgesystems/vernier/pull/88))
- `make static` and `make compose-static` analyze each C and C++ source they
  build with Clang's scan-build, in `build/static`, and fail on a finding or
  when scan-build is not installed.
  ([#88](https://github.com/apexedgesystems/vernier/pull/88))
- `make clean-upx`, which `make clean` runs, fails and names a compressed copy
  it cannot remove. ([#88](https://github.com/apexedgesystems/vernier/pull/88))
- `make coverage` writes one report on the host C++ code of its test programs
  and their libraries, test sources aside, from its own run alone, whatever
  `GTEST_FILTER` is set to, and fails when a test fails. Read it in the build
  folder's `coverage/`, not in a folder per library below that; after a failed
  test, `make -i coverage` still writes it.
  ([#84](https://github.com/apexedgesystems/vernier/pull/84))
- `FetchContent` of vernier leaves the fetching project's libraries, compiler
  launchers and `docs` target alone. A project whose own libraries were shared
  only through vernier sets `BUILD_SHARED_LIBS=ON` itself.
  ([#84](https://github.com/apexedgesystems/vernier/pull/84))
- `find_package(vernier)` of a package built with the CUDA toolkit takes NVML
  from the consumer's toolkit instead of a path of the build machine, and does
  not need its `CUDA::nvtx3` target, which CMake defines from 3.25. Without a
  toolkit it stops and asks for `CUDAToolkit_ROOT`; use a package built without
  CUDA there. ([#84](https://github.com/apexedgesystems/vernier/pull/84))
- `make docker-lint` and `make docker-validate` fail on a hadolint error.
  ([#84](https://github.com/apexedgesystems/vernier/pull/84))
- `bench init` writes a `.bench.yaml` whose commented `gtest_filter` example
  names cases `BenchmarkCPU_PTEST` has.
  ([#84](https://github.com/apexedgesystems/vernier/pull/84))
- `bench run` names the profile that a wrapped tool wrote when the benchmark
  under it fails. ([#85](https://github.com/apexedgesystems/vernier/pull/85))
- `bench run`'s `Running:` line quotes every word a shell would change or drop.
  ([#85](https://github.com/apexedgesystems/vernier/pull/85))
- On Linux the process that `bench run` or `bench profile-all` started is sent
  SIGTERM when a signal ends them. A benchmark that ignores or blocks it, has
  file capabilities or runs under heaptrack, nsys, ncu or compute-sanitizer may
  run on. ([#85](https://github.com/apexedgesystems/vernier/pull/85))
- `bench`'s text reports hold colour codes on a terminal only, none where
  `NO_COLOR` is set, and keep their exit status when their reader closes the
  pipe. Set `CLICOLOR_FORCE=1` to keep the codes in a pipe.
  ([#85](https://github.com/apexedgesystems/vernier/pull/85))
- `bench summary`, `bench compare`, `bench gpu-monitor` and `bench init` name
  the file they cannot read or write, and `bench gpu-monitor snapshot` names
  nvidia-smi and gives its message where that fails.
  ([#85](https://github.com/apexedgesystems/vernier/pull/85))
- `bench gpu-monitor` records the power limit in force, reads the throttle
  reasons of older drivers too, and in `diff` takes a change of the GPU-idle or
  display-clock bit alone as none.
  ([#85](https://github.com/apexedgesystems/vernier/pull/85))
- `bench gpu-env` warns of an nsys or ncu that is on PATH and does not run,
  reports NVLink only where it joins two of the GPUs, and makes no claim about
  peer access or nsys traces, which it does not try.
  ([#85](https://github.com/apexedgesystems/vernier/pull/85))
- `bench gpu-topo` shows each GPU's NUMA node, CPU affinity and peer links as
  sysfs and `nvidia-smi topo -m` give them, and recommends the CPU affinity for
  a GPU on no NUMA node (`recommended_cpu_source` in `--json` says which it
  took). ([#85](https://github.com/apexedgesystems/vernier/pull/85))
- `bench-plot dashboard` without plotly writes its report into a folder beside
  the page, named after it (`dashboard/` for `dashboard.html`), and with plotly
  titles only the panels it draws. Have a script that reads the report's files
  take them from that folder.
  ([#85](https://github.com/apexedgesystems/vernier/pull/85))
- `bench-plot`'s latency plot draws each test's box from `wallP10` to
  `wallP90` and its whiskers to `wallMin` and `wallMax`, so a far maximum
  shows. ([#85](https://github.com/apexedgesystems/vernier/pull/85))
- `MultiGpuMetrics::p2pEnabled` is true only when, after `withP2PAccess()`, a
  pair of the measured devices has peer access, and the console's
  `P2P enabled:` line then reads `yes`, otherwise `no`.
  ([#79](https://github.com/apexedgesystems/vernier/pull/79))
- `PowerThermalProfile::avgPowerDrawW()` and `temperatureDeltaC()` return 0
  when NVML did not report one of their two readings.
  ([#79](https://github.com/apexedgesystems/vernier/pull/79))
- `cudaKernelMultiGpu()` throws `std::invalid_argument` for a device count
  outside 1 to the number of devices the process sees, and a multi-GPU
  measurement fails when one of its devices cannot be made current, or the
  caller's device cannot be made current again.
  ([#79](https://github.com/apexedgesystems/vernier/pull/79))
- GPU rows name the device they measured: a single-device row's `deviceId`
  holds its device, and a multi-GPU row's `gpuModel` and `computeCapability`
  are its first device's, whose time it reports, with `deviceId` empty
  instead of -1. ([#79](https://github.com/apexedgesystems/vernier/pull/79))
- `withLaunchConfig()` with a dimension of 0, or a block of more threads than an
  `int` holds, leaves the `occupancy` cell empty and names the shape on stderr,
  instead of giving a figure or ending the benchmark.
  ([#79](https://github.com/apexedgesystems/vernier/pull/79))
- The `occupancy` cell no longer overstates occupancy for block sizes that are
  not a multiple of 32 or for launches that dynamic shared memory limits;
  `OccupancyMetrics::limitingFactor` names the bound that sets that estimate,
  never `Registers`, and `OccupancyMetrics::gridSize` holds at most `INT_MAX`
  blocks instead of a wrapped count.
  ([#79](https://github.com/apexedgesystems/vernier/pull/79))
- `--profile offcpu` names the frames of threads that exited before the stop
  where bpftrace printed them as addresses.
  ([#82](https://github.com/apexedgesystems/vernier/pull/82))
- `--profile perf` takes its mode from the whole first word of
  `--profile-args` and gives perf the text after `mem` or `c2c`, as it gives
  the text after `record`.
  ([#82](https://github.com/apexedgesystems/vernier/pull/82))
- `--profile gperf` prints no DWARF v5 warning, and its `--profile-analyze`
  view lists the measured code instead of the harness's frames.
  ([#82](https://github.com/apexedgesystems/vernier/pull/82))
- `--profile heaptrack` no longer takes a benchmark whose path holds
  `libheaptrack_` for one running under heaptrack.
  ([#82](https://github.com/apexedgesystems/vernier/pull/82))
- A CPU row's `warmup` cell in the CSV counts the `warmup()` calls made for
  that row, 0 when none ran.
  ([#81](https://github.com/apexedgesystems/vernier/pull/81))
- `PerfCase` throws `std::invalid_argument`, naming the case, for fewer than
  one repeat before a measurement calls anything, and for fewer than one cycle
  once the cycles are set, after a `--target-time` calibration where there is
  one, before the timed repeats.
  ([#81](https://github.com/apexedgesystems/vernier/pull/81))
- `bench summary`, `bench compare` and `bench-plot` exit 1 on a CSV whose
  header names a column twice, naming the column and the file.
  ([#81](https://github.com/apexedgesystems/vernier/pull/81))
- The `--csv` warning for a path outside a container's workspace mount judges
  the path where it resolves, relative paths and `..` included.
  ([#81](https://github.com/apexedgesystems/vernier/pull/81))
- A `--csv` file keeps its header and every completed test's rows whole when
  a run ends early, from the watchdog's timeout, Ctrl-C, a kill or a crash.
  ([#81](https://github.com/apexedgesystems/vernier/pull/81))
- A benchmark's high-variance hint offers `--profile nsight` to GPU tests
  only. ([#81](https://github.com/apexedgesystems/vernier/pull/81))
- `Monitor::setThreshold()` takes effect for a scope name of 32 characters or
  more. ([#81](https://github.com/apexedgesystems/vernier/pull/81))
- `VERNIER_MONITOR_QUEUE` above 1048576 cells is clamped to 1048576, with one
  line on stderr, instead of asking for an allocation that can end the
  process. ([#81](https://github.com/apexedgesystems/vernier/pull/81))
- `make artifacts` removes its temporary container after a failed copy.
  ([#80](https://github.com/apexedgesystems/vernier/pull/80))
- **The CSV schema is described once, with the columns the file has** -- in
  the API reference, in the writer's order with `wallP99` and `wallP999`, the
  row names and when a cell is empty.
  ([#72](https://github.com/apexedgesystems/vernier/pull/72))
- **The profile-settings, registration and environment headers describe
  what the code does** -- the backend list, `--profile-args` as each backend
  reads it, the registration macros and the doctor's rows.
  ([#72](https://github.com/apexedgesystems/vernier/pull/72))
- **The contention examples pass `contentionRun()` one operation per call**,
  as its header comment states: the harness calls it `--cycles` times on each
  thread. ([#72](https://github.com/apexedgesystems/vernier/pull/72))
- **The walkthroughs show what their commands print** -- each output block
  of the walkthroughs and the rig pages is one run of the command above it on
  the page's rig, and the text follows those runs, with no dates of its
  making.
  ([#72](https://github.com/apexedgesystems/vernier/pull/72))
- **`--min-speedup` is documented as stored and compared by nothing**, and
  the monitor guide shows the summary table the monitor prints.
  ([#72](https://github.com/apexedgesystems/vernier/pull/72))
- **RAPL checks register access and reports failed captures, retaining energy
  in per-case reports** -- its performance sample attaches the profiler.
  **Action needed:** drop RAPL mode words, which rapl refuses, and
  `--profile-analyze`, which it reports as unsupported: the energy report is
  its result. ([#67](https://github.com/apexedgesystems/vernier/pull/67))
- **`bench run` runs the tool and mode a request names** -- `--profile nsys`
  is wrapped as `nsight` is, and a wrapped profile's `--profile-args` mode
  reaches its tool, also from a request given after `--`; a word the profile
  does not take, or a request field given twice with different values, is
  refused before anything starts. **Action needed:** correct or drop a
  `--profile-args` value that `bench run` used to ignore; the
  [tools README](tools/README.md#run---execute-benchmark-binary) lists the
  modes.
- **A wrapped profile fails without its tool, and the doctor runs the tool**
  -- a benchmark run with `--profile` callgrind, massif, memcheck, helgrind,
  heaptrack, rocprof, nsight, ncu or compute-sanitizer outside that tool
  fails with status 4 and prints the command that collects it; the doctor
  calls the valgrind tools and heaptrack ready only when they run here, and
  nsight, ncu, compute-sanitizer and rocprof at best `unverified`, which
  `--require` does not accept. **Action needed:** run these profiles through
  `bench run --profile <tool>` or the printed command
  ([troubleshooting](src/bench/docs/TROUBLESHOOTING.md#a-profile-that-runs-under-its-tool-fails-without-it)).
- **`--profile perf` measures between perf's start and its report** -- perf
  profiles the measured phase from its first iteration when it can confirm
  that it is counting
  ([API reference](src/bench/docs/API_REFERENCE.md#profilerperf)), and a perf
  that ends early, does not finish its report or leaves no usable counts or
  profile fails the run with status 4
  ([troubleshooting](src/bench/docs/TROUBLESHOOTING.md#perf-not-working)).
- **`--profile callgrind --profile-analyze` annotates the finished profile**
  -- `bench run` runs `callgrind_annotate` after valgrind exits, on the
  profile it wrote, and a missing or failing annotator fails the run.
  **Action needed:** under a `valgrind --tool=callgrind` wrap typed by hand,
  drop `--profile-analyze`, which fails such a run, and run
  `callgrind_annotate` on the profile after the process exits.
- **`--profile-frequency` sets gperf's sampling rate** -- Gperf CPU sampling
  requests now take effect and each completed profile's period is verified.
  Use rates from 1 to 4000 Hz; `PerfConfig::profileFrequency` now defaults to
  0 (no explicit request), and direct runs must set `CPUPROFILE_FREQUENCY`
  before startup
  ([API reference](src/bench/docs/API_REFERENCE.md#profilergperf)).
  ([#68](https://github.com/apexedgesystems/vernier/pull/68))
- **`bench validate` reports facts, and a binary's own rows when given
  one** -- it lists each profiling tool's path and version instead of judging
  readiness from a tool's presence, or, given a binary, that binary's
  default-mode doctor rows, and exits 0 whatever the rows say: 1 only when
  the binary is missing, does not start or prints no doctor document.
  **Action needed:** gate a lane on
  `bench doctor <binary> --require <backends>`
  ([tools README](tools/README.md#validate---profiling-tools-on-this-host)).
- **A bare binary name is the working directory's, and a program needs its
  execute bit** -- `bench doctor`, `bench validate`, `bench run` and
  `bench profile-all` start a binary named without a directory that is a file
  in the working directory as `./<name>`, the file the doctor checks, not as
  a program of that name on PATH, and a PATH lookup skips a file without an
  execute bit. **Action needed:** give the full path of a program on PATH
  whose name is also a file in the working directory.
- **`bench doctor` checks the request a lane runs** -- given `--profile`,
  `--profile-args`, `--profile-analyze` or a request after `--`, it checks
  that request as `bench run` would make it, and `--require` judges the
  requested backend by the binary's row for that backend and mode instead of
  its default mode. **Action needed:** rebuild a binary built before this
  release, or drop `--profile`, to meet such a requirement
  ([tools README](tools/README.md#doctor---backend-environment-check)).
- **`bench doctor --json --require` prints one JSON document** -- with
  `--json` the `[require]` verdict goes to stderr, so stdout holds the
  binary's document alone, and a document that does not parse is an error.
  **Action needed:** read the `[require]` lines from stderr when `--json` is
  given.
- `bench gpu-lock lock -- <command>` resets the clocks when the command ends,
  also after SIGINT, SIGTERM or SIGHUP, fails the run when the reset does not
  happen, and exits with the command's own status (128 + N when signal N ends
  it, 125 for its own failures); every `bench` command keeps its documented
  status when it cannot write to stderr. **Action needed:** a script that
  tested for 1 now sees the command's own status.
  ([#73](https://github.com/apexedgesystems/vernier/pull/73))
- `bench run` and `bench profile-all` apply `.bench.yaml`: its `gtest_filter`,
  its binary roots in the order listed, and a relative `profile_output_dir`
  read from the file's folder, with `--quick` taking precedence over its
  sizes; `bench run` also applies its `target_time`. A file they cannot read
  or use stops them before anything starts, naming the file and the line of
  each problem. **Action needed:** fix what `bench config-validate` reports;
  the file's `gtest_filter` takes precedence over `GTEST_FILTER`, so remove it
  to filter through the environment.
  ([#73](https://github.com/apexedgesystems/vernier/pull/73),
  [#81](https://github.com/apexedgesystems/vernier/pull/81),
  [#85](https://github.com/apexedgesystems/vernier/pull/85))
- `bench run --profile ncu` passes Nsight Compute the set, sections and
  metrics asked for; a replay asks for its metric list, and the run names each
  asked metric its report does not hold. A run under ncu publishes no timing:
  `bench summary`, `bench compare` and `bench doctor` say so, and `--analyze`
  is refused under ncu. **Action needed:** measure performance in a run
  without ncu, and rebuild benchmarks against these headers.
  ([#73](https://github.com/apexedgesystems/vernier/pull/73),
  [#82](https://github.com/apexedgesystems/vernier/pull/82))
- The CSV tools keep test names as written: `bench summary` and
  `bench compare` name the line a refused row starts on, as an editor counts
  lines, and print a name of any length, `bench compare --markdown` keeps each
  name in its cell, and `bench-plot` reads, plots and writes back names and
  copied text unchanged. `bench-plot` stops with one line naming the file and
  the reason on input it cannot use, leaves out and names rows without
  plottable timing, and without plotly `bench-plot scaling` writes a PNG.
  ([#73](https://github.com/apexedgesystems/vernier/pull/73))
- **`--profile-test-timeout 0` turns the watchdog off** -- under `--profile`,
  an omitted value is 300 s, `0` is off, and a value that is not a whole
  number of seconds stops the run before any test with exit status 2, where
  `0`, a negative value and a non-number all meant 300 s
  ([troubleshooting](src/bench/docs/TROUBLESHOOTING.md#test-hangs--never-completes)).
  **Action needed:** a benchmark that sets
  `PerfConfig::profileTestTimeoutSecs = 0` to mean the default leaves the
  field alone (it defaults to -1, not given) or sets 300.
- **A measured callback that throws leaves no watchdog or capture behind** --
  under `--profile`, the watchdog is turned off and the case's gperf capture
  stopped without analysis as soon as the callback throws, so neither can end
  or block a later test of the process or the same case measuring again; the
  case publishes no row, and the exception reaches the caller unchanged.
- **A probe whose exit status is discarded proves nothing** -- in a benchmark
  that ignores SIGCHLD or sets `SA_NOCLDWAIT`, the system discards the exit
  status of each program a readiness check runs, and the check took it for an
  exit with status 0, however the program ended; such a check now fails,
  saying why, and a stop signal sent through `sudo -n kill` is recorded as not
  known while the stop still waits for the tracer. A process such a program
  leaves behind in its group still ends with the check. **Action needed:** leave
  SIGCHLD at its default action, without `SA_NOCLDWAIT`, and wait only for the
  benchmark's own children while it is profiled.
- **An in-process profile of the first case leaves out the run's metadata**
  -- with `--profile`, the run's metadata is taken when the first profiler is
  created, so its `git describe` no longer runs while the first case's perf,
  gperf or other in-process profiler records; a tool that runs the whole
  process, as a `bench run` wrap does, still covers it.
- **An output folder holding `%` reaches the wrapping tool as written** --
  valgrind, nsys, ncu and compute-sanitizer write into the folder as named,
  `%` included, and a heaptrack folder holding `%h` or `%p`, which heaptrack
  expands, is refused before anything starts. **Action needed:** give
  heaptrack an output folder without `%h` or `%p`.
- **`bench run --profile compute-sanitizer` fails when the tool reports
  errors** -- a run whose report counts errors (racecheck's errors, not its
  warnings) fails, naming the report, where the tool's default exit status 0
  passed it. **Action needed:** a job that passed with sanitizer findings now
  fails; a wrap typed by hand passes `--error-exitcode`, as `bench run` does.
- **`bench profile-all` fails when a profiler fails** -- it exited 0
  whatever happened; it still runs every profiler, then prints one line per
  run and exits 1 when any failed. **Action needed:** name with `--profilers`
  only the profilers that work on the machine (the default is gperf, perf and
  callgrind).
- **A `BENCH_SUDO=1` tracer is the process its stop signals** -- the stop of
  a bpftrace or off-CPU tracer started through sudo signals the tracer,
  however the host's sudo runs it.
- **A wrapped `bench run` checks this run's output after exit** -- a wrap
  folder that cannot be created stops the run before anything starts, and the
  run fails when the wrap wrote no output or an empty one, or when an
  `nsys stats` summary fails or hangs (the report is kept); it warns when nsys
  skips a summary. **Action needed:**
  a rerun into the same `--profile-output-dir` first removes that wrap's files
  from the previous run in `<binary>.<tool>/` (for example `callgrind.out` or
  `run.zst`); copy them first to keep them
  ([tools README](tools/README.md#run---execute-benchmark-binary)).
  ([#63](https://github.com/apexedgesystems/vernier/pull/63),
  [#79](https://github.com/apexedgesystems/vernier/pull/79))
- **`contentionRun`'s start gate stays out of helgrind's reports** -- the
  gate that releases a contention test's threads together spins on two atomic
  flags, which helgrind reported as data races whenever it checked a contention
  test. libbench asks helgrind to leave them unchecked, so a race-free test
  reports nothing; a libbench built with `NVALGRIND` still reports them.
- **bpftrace waits for its tracers to attach and traces threaded tests to their
  end** -- a run waits before its measured repeats, the doctor before it passes
  a script, and `wakeup_latency.bt` counts wakeups completed on another CPU.
  **Action needed:** a custom script that uses `@vernier_` maps or prints the
  `bpftrace armed` and `bpftrace disarmed` lines each report holds is refused,
  one with an `iter:` probe runs only by hand, and the thread that runs the
  measured repeats must not be named `vernier-stop` (see
  [the capture window](src/bench/docs/BPF_SCRIPTS.md#the-capture-window));
  `wakeup_latency.bt` histograms do not compare with earlier ones, and copies of
  the bundled scripts should filter `sched_process_exit` on `tid == {{PID}}`.
- **bpftrace finds its scripts from any directory and reads `PERF_BPF` as a
  boolean** -- `--bpf-scripts DIR` selects another directory, `--bpf` takes a
  path with or without `.bt` (see
  [selecting scripts](src/bench/docs/BPF_SCRIPTS.md#selecting-scripts)), a run's
  files land in its capture folder, and `yes` and `on` turn `PERF_BPF` on.
  **Action needed:** a `--bpf` name containing `/` is a path from the working
  directory, an installed library whose source tree is gone needs
  [`--bpf-scripts`](src/bench/docs/BPF_SCRIPTS.md#scripts), and an invalid
  `PERF_BPF` value is a configuration error, not off.
- **bpftrace and offcpu trust only a tracer seen to exit cleanly** -- a capture
  is complete only when its tracer is seen to exit with status 0 after the stop;
  otherwise the run says how the tracer ended or why that could not be observed,
  quoting its error, a bpftrace capture fails with its files kept, and offcpu
  does not claim its stacks. Their tracers and probes stop on SIGINT when the
  benchmark runs in the background too, the doctor warns where exit statuses are
  discarded, and their hints offer only what works: root for access, directly or
  through `BENCH_SUDO=1` and a scoped sudoers grant (see
  [requirements](src/bench/docs/BPF_SCRIPTS.md#requirements)).
  **Action needed:** while either runs, leave SIGCHLD at its default action,
  without `SA_NOCLDWAIT`, and wait only for the benchmark's own children.
  ([#82](https://github.com/apexedgesystems/vernier/pull/82))
- **`--profile compute-sanitizer` tells the tool apart from the binary's
  name, and its printed wrap command keeps its log** -- the backend decides
  it is running under the tool from what the tool exports to the process and
  maps into it, not from a name in a path; the commands it prints run the
  tool `--profile-args` asks for, memcheck by default, and the by-hand one
  names its log with each `%` doubled for the tool and quoted for the shell.
- **The callgrind backend's wrap hint records the measured window** -- the
  `valgrind --tool=callgrind --instr-atstart=no ...` command that
  `--profile callgrind` prints outside valgrind recorded nothing
  (`Collected : 0`). The backend now switches instrumentation on for each
  measured window and off after it, in a container too, so the profile holds
  the measured window and none of the test's work around it.
  `bench run --profile callgrind` still records the whole process. A libbench
  built with `NVALGRIND` switches it with `callgrind_control`; without that on
  PATH, its hint leaves out `--instr-atstart=no` and says the profile covers
  the whole process.
- **`vernier::monitor` keeps the samples that are still queued at `stop()`** --
  the drain thread's loop condition popped a sample once the running flag had
  cleared and then dropped it: the body popped again and processed only what it
  found. A run whose producer queued work right before `stop()` lost one sample
  per run, counted in `Total samples` but missing from the summary table and
  from the file sink, with the drop counter at 0. The drain loop reads the flag
  once per round and pops in one place, so a stop with a full queue reports the
  same counts as a stop with an idle one. Measurements taken with an earlier
  release are short by up to one sample per run, in the last scope, counter or
  gauge recorded.
- **`CMAKE_CUDA_ARCHITECTURES` is honored** -- the root `CMakeLists.txt` assigned
  its own `CUDA_ARCHS` option (default `89`) over the standard variable, so
  `-DCMAKE_CUDA_ARCHITECTURES=...`, a preset, a parent project's setting or the
  `CUDAARCHS` environment variable were all discarded without a message, and
  the GPU code was built for architecture 89 and JIT-compiled by the driver on
  any other GPU. The standard variable (then `CUDAARCHS`) decides; `CUDA_ARCHS`
  remains as a shorthand; `89` applies only when none is given; the configure
  output states the value and where it came from
  (`[cuda] architectures: 110 (from CMAKE_CUDA_ARCHITECTURES)`). Giving both
  with different values stops configuration with a message naming both.
  **Action needed for existing GPU build directories:** a directory configured
  by an earlier release caches both variables (the compiler's default and
  `89`), which reads as a conflict. Reconfigure it once with
  `-UCMAKE_CUDA_ARCHITECTURES` (add `-UCUDA_ARCHS` if you never set it), or
  start from an empty build directory.
- **`bench run` names a missing wrapper program** -- `bench run --profile
callgrind` on a machine without valgrind failed with
  `I/O error: No such file or directory`, naming neither the file nor the
  cause, and left an empty `bench-out/<binary>.callgrind/` directory behind.
  The CLI resolves the programs it launches a run through before creating or
  starting anything: the wrapper of a wrap-externally profile (`valgrind` for
  callgrind, massif, memcheck and helgrind; `heaptrack`; `compute-sanitizer`;
  `nsys` for nsight; `ncu`) and `taskset` for `--taskset`. A missing one
  fails with `tool not found: 'valgrind' is not on PATH; --profile callgrind
runs the benchmark under it. ...` and a non-zero exit, and points at
  `bench doctor`. `bench profile-all` reports the same line for that profiler
  and continues with the next.
- **`bench doctor` warns when heaptrack cannot see C++ allocations** -- in a
  process with tcmalloc loaded (a build configured with
  `-DVERNIER_LINK_TCMALLOC=ON`, or tcmalloc preloaded), tcmalloc's own
  `operator new` serves every C++ allocation without calling the `malloc`
  family heaptrack records, so a heaptrack trace of that process holds almost
  none of them. `bench doctor <binary>`, which checks the benchmark's own
  process, reported heaptrack `[OK]` there, and `bench doctor --require
heaptrack` passed. It reports
  `[WARN] heaptrack  heaptrack records /bin/true, but libtcmalloc is loaded in this process: C++ allocations will be missing from its trace`,
  followed by the build option that removes tcmalloc, and `--require heaptrack`
  fails, as it does for any warning. The default build does not link tcmalloc
  and reports `[OK]` as before. The command a benchmark prints when
  `--profile heaptrack` runs outside heaptrack names its output `./run`, which
  heaptrack writes as `run.zst` when it was built with zstd support and the
  `zstd` program is installed, and as `run.gz` otherwise. The
  backend's header says heaptrack's cost grows with the allocation rate, where
  it gave a flat 1.5x; walkthrough 21 shows it measured.
  ([#82](https://github.com/apexedgesystems/vernier/pull/82))
- **The Python tools wheel follows its inputs** -- the rule that builds the
  wheel declared no dependencies, so in an existing build directory the wheel
  and the `lib/python` tree it installs kept what the first build produced:
  editing a tool module, its metadata or its lock file changed neither until
  the build directory was deleted. The rule tracks the packaged modules,
  `pyproject.toml`, `poetry.lock`, the README the package embeds in its
  metadata (`tools/README.md`) and the commands it runs to build and install
  the wheel, and runs once per change to them, including a module added or
  removed; a build or a re-configure that changes none of them does nothing.
  The rule also owns its wheel directory: it clears it before each build and
  installs the wheel it just produced, so a wheel from an earlier version
  cannot be installed beside the new one or make the install fail on a
  version conflict, and it drops this package's other metadata from the
  installed tree, so `importlib.metadata` reports the version the tree
  declares. Clean build directories, which is what CI and the release
  builders use, are unaffected.
- **CSV rows keep the case's own config columns** -- the CSV listener overwrote
  `cycles`, `repeats`, `threads`, `msgBytes`, `console`, `nonBlocking` and
  `minLevel` in every row with the process-wide flags. A `--target-time` run
  reported the default `cycles=10000` whatever count calibration chose, a case
  that pinned its own thread count reported the global `--threads`, and GPU
  rows lost the `threads=1` their harness sets. Rows are written as the case
  recorded them; rows of cases that override nothing are unchanged. CSVs
  captured with `--target-time` before this fix carry a wrong `cycles` column.
- **`--target-time` calibrates from a timed batch of calls** -- calibration timed
  a single call on a microsecond clock, so a sub-microsecond operation read as
  0 or 1 us: a 40 ms target became 40,000,000 cycles (seconds per repeat) or
  40,000 cycles (about a millisecond per repeat). The harness times a batch,
  doubling it until the sample spans about 1 ms, and divides; a 115 ns
  operation under `--target-time 40ms --repeats 10` runs in 0.4 s instead of
  46 s. The `[target-time]` stderr line reports four decimals and the batch
  size. Calibration stays outside the timed window.
- **`--target-time` floor is one cycle** -- the calibrated cycle count was
  clamped to at least 10, so a target shorter than the operation stretched each
  repeat to ten calls (a 60 ms target on a 200 ms call ran 2 s per repeat). The
  floor is 1: a call that already outlasts the target runs once per repeat.
- **Sample allocation benchmarks measure the allocation** -- in optimized builds
  the compiler removed the buffer from `AllocationOverhead.AllocateEachCall` and
  `SemanticMacros.AllocationPattern` (`BenchmarkCPU_PTEST`), which reported about
  0.001 us/call, faster than `ReuseBuffer`, and failed their CV check
  intermittently. The allocation is kept; in the reference optimized build they
  report tens of nanoseconds per call, slower than reuse.
- **A failing test fails `make test`, `make testp` and `make verify`** -- the
  test recipes pipe ctest through `tee` to write `ctest.log`, and the recipe
  shell had no `pipefail`, so the target's status was `tee`'s: a run printing
  `99% tests passed, 1 tests failed` exited 0, and the CI C++ job, which runs
  `make testp`, could not go red. Recipes run under bash with
  `-o pipefail -e`; a failing lane fails the target, and
  the parallel lane prints the failing test's output (`--output-on-failure`)
  like the serial lanes. `ctest.log` is still written, and
  `make test-py` fails when pytest collects no test.
  `make docker-disk-usage` succeeds when no vernier image exists.
  ([#82](https://github.com/apexedgesystems/vernier/pull/82))
- **`make verify` leaves a host-built `tools/py/.venv` in place** -- its C++
  and Python lanes mount the checkout into images whose Poetry adopted an
  existing in-project environment, found its interpreter missing (a host
  Python the images do not have) and deleted and recreated it with the
  image's Python, which the host cannot run. The C++ lane reaches Poetry
  through the debug build of the Python tools, which `make testp` also runs
  through its `debug` prerequisite. Both lanes' container commands, and the
  matching CI steps, now run with `POETRY_VIRTUALENVS_IN_PROJECT=false`, so
  the containers keep their own environments. `make test-py` on the host is
  unchanged.
- **`make format` and `make format-check` skip a Python virtual environment
  anywhere in the tree** -- the lane's file search and pre-commit's exclude
  list skipped a `.venv` only at the top of the checkout. A host build whose
  Poetry keeps environments in the project (`virtualenvs.in-project`) creates
  `tools/py/.venv`, and the lane then ran its hooks on that environment:
  `make format-check` and `make verify` failed until the directory was
  deleted, and black and isort rewrote the environment's Python files in
  place while reporting "Passed" (pre-commit detects changes through git,
  which ignores the environment). A `.venv` is now skipped at any depth.
- **A release cannot publish with an asset missing** -- the v1.0.3 release
  carries six assets and no Python wheel: the wheel was built under the Python
  tools' own version, the upload list named it by the project version, and an
  unmatched upload pattern is not an error by default. The published set is
  one list, `tools/build/sh/release-assets.txt`. After the artifact build, in
  tag and rehearsal (`workflow_dispatch`) runs alike, the release workflow
  resolves it for the version
  (`tools/build/sh/check-release-assets.sh resolve`) into a step output that
  is both the publish step's `files` input and the input of
  `check-release-assets.sh verify`, which names every path that is missing,
  empty or not a regular file and fails the job before the publish step. The
  publish step also sets `fail_on_unmatched_files`.
- **The tools report the project version** -- `tools/rust/Cargo.toml` and
  `tools/py/pyproject.toml` carried 1.0.2 while the project was 1.0.3, so
  `bench --version` printed `bench 1.0.2` from a 1.0.3 tree and the wheel was
  named `vernier_py_tools-1.0.2-py3-none-any.whl`. Both carry the version in
  `CMakeLists.txt`.
- **When the dev image needs a rebuild for `perf` is written down** -- the dev
  images carry `perf` for the kernel of the host that built them. After a host
  kernel update, or in an image pulled from the registry, `perf` prints
  `perf not found for kernel <release>` and `--profile perf` cannot run.
  `docker/base.Dockerfile` states the trigger next to the host-matched install
  step: run `make docker-dev` (or `make docker-dev-cuda`) on the host that runs
  the container; the changed `HOST_KERNEL` build argument rebuilds that layer.
- **The bench libraries are `libbench.so.2` and `libbench_cuda.so.2`** --
  `PerfConfig` grew from 232 to 240 bytes since 1.0.3 and `Stats` from 64 to 80,
  which also grew every GPU result that embeds `Stats`, while the exported
  functions that take and return them kept their names. Under the previous
  SONAME (`libbench.so.1`) a benchmark built against 1.0.3 loaded these
  libraries and entered those functions with the smaller objects; the start-up
  check below cannot help there, because a benchmark compiled before it never
  calls it. Both bench libraries now carry SONAME `.so.2`, so that pairing ends
  at `libbench.so.1: cannot open shared object file` before any vernier code
  runs. `libmonitor` moves to `.so.2` for its own reason (below).
  **Action needed:** rebuild benchmarks that link `vernier::bench` or
  `vernier::bench_cuda` against these headers. There is no `.so.1` link to the
  new libraries: an installed 1.0.3 keeps its own `libbench.so.1` and its
  `libbench.so.1.0.3` file, which these libraries (installed as
  `libbench.so.2.<minor>.<patch>`) do not overwrite, so both can serve their own
  consumers from one directory. The number lives in `src/bench/CMakeLists.txt`
  as `BENCH_ABI_SOVERSION` and covers both libraries; `README.md` records the
  policy.
- `libmonitor` is `libmonitor.so.2`: its file sink's layout changed.
  **Action needed:** rebuild programs that link `vernier::monitor` against
  these headers. ([#77](https://github.com/apexedgesystems/vernier/pull/77))
- **A benchmark and a bench library from different builds stop with a message**
  -- `libbench` and `libbench_cuda` read `PerfConfig`, `Stats` and
  `PerfGpuConfig` objects laid out by header code compiled into the benchmark,
  so the two sides share a layout under one SONAME. A library from another build
  of the same ABI (an installed package next to newer headers, a stale copy
  found first on the library path) read the wrong bytes and the run died inside
  a profiler constructor with `basic_string::_M_construct null not valid`. `PERF_MAIN`, `PERF_GPU_MAIN`,
  the GPU guard and `Profiler::make` (so a benchmark with its own `main()` is
  covered on first use) report what the benchmark was compiled with, and the
  library compares it with its own build. On a mismatch the run prints one line
  and exits with status 3, before any profiler is constructed:
  `[bench] ABI mismatch: this benchmark and the libbench it loaded were built
from different vernier headers (sizeof(PerfConfig): benchmark 232, library
240). Rebuild the benchmark against this libbench, or load the libbench that
matches the benchmark's headers. Exiting.` The ABI version and the size of
  each of the three structs must be equal on both sides; a larger struct in the
  benchmark is refused like a smaller one, because the libraries copy these
  objects into storage of their own size. Members are still only appended
  (`targetTimeUs` is the last member of `PerfConfig`, and every member 1.0.3
  has sits at its 1.0.3 offset), and every layout change, a change to
  `Profiler`'s virtual functions included, raises `BENCH_ABI_VERSION`; a unit
  test pins the member count, order, types and offsets of the current version.
  A member added into existing padding without a version change is caught by
  that test, not at run time. `BENCH_ABI_VERSION` and the SONAME number are
  separate: the SONAME decides which file the loader picks and also has to move
  when an exported signature changes, while `BENCH_ABI_VERSION` is compared
  inside the process and catches a layout change that leaves both the struct
  sizes and the file name alone.
- **`Perf.hpp` compiles without warnings for consumers** -- the profile
  watchdog's signal handler discarded the result of five `write(2)` calls, so an
  optimized consumer build with `-Wall` (where the C library marks `write`
  `warn_unused_result`) reported five `-Wunused-result` warnings from
  `PerfHarness.hpp`, under both GCC and Clang, and failed outright under
  `-Werror`. The handler writes through a helper that resumes after a short
  write or `EINTR`; it remains async-signal-safe and its message is unchanged.
- **Installed headers compile for `find_package(vernier)` consumers** -- the
  install copied each library's headers flat into `<includedir>/`, while the
  headers include one another as `src/bench/inc/...` and `src/monitor/inc/...`,
  so an installed consumer's `#include "Perf.hpp"` stopped at
  `'src/bench/inc/PerfConfig.hpp' file not found`, and the source-qualified
  `#include "src/bench/inc/Perf.hpp"` found nothing. With a
  `CMAKE_INSTALL_INCLUDEDIR` other than `include`, the exported targets also
  named `<prefix>/include`, and configuring a consumer failed with
  `Imported target "vernier::bench" includes non-existent path`. Headers are
  installed once, at their source paths under
  `<includedir>/vernier/src/<module>/inc/`, and every exported target (bench,
  bench_cuda, monitor) adds that `vernier/` directory and its module's
  directory to the include path, so both include forms work with no include
  directory of the consumer's own, also with a relative
  `CMAKE_INSTALL_INCLUDEDIR` other than `include` and from a prefix moved after
  installation. `vernier::bench` also carries GoogleTest's headers and library
  (the `GTest::gtest` that the package's `find_dependency(GTest)` provides):
  `Perf.hpp` includes `gtest/gtest.h` and `PERF_MAIN()` runs GoogleTest, yet a
  consumer that linked only `vernier::bench` got neither and stopped at
  `'gtest/gtest.h' file not found`. A benchmark links `vernier::bench` alone; an
  explicit `GTest::gtest` link still works. The GoogleTest that
  `find_package(vernier)` finds must define `GTest::gtest` (CMake 3.20 or
  newer does through FindGTest, GoogleTest's own package configuration does
  too); one that does not stops `find_package(vernier)` with a message naming
  `GTest::gtest`, for every consumer. Library names and SONAMEs are unchanged.
  **For packagers:** the headers' installed location changes from
  `<includedir>/` to `<includedir>/vernier/src/<module>/inc/`; consumers that
  use the exported targets need no change.
- **Every CSV row has its file's columns** -- a row was written with the column
  groups its own values happened to fill, while the header states the groups
  once for the whole file, so rows of a GPU binary did not line up with it. A
  GPU run with `--csv` and `--profile` wrote a 57-column header and 55-value
  GPU rows, putting every value after `cvThreshold` (`gpuModel`,
  `kernelTimeUs`, the CUPTI and multi-GPU columns) under the wrong name; a CPU
  baseline case in the same binary wrote 26 values against the same header,
  with or without a profiler. A CPU-only file had the same gap wherever a row
  carried no profiler metadata: 26 values under the 28-column header a
  `--profile` run writes. Rows carry the header's groups, with an empty cell
  where a row has no value, so a row is as wide as the header and each value
  stands under its own column name. CSV files captured before this fix from a
  GPU binary, or from any run whose rows differ in what they carry, cannot be
  read by column position; reread them by counting from the left edge, or
  capture them again.
- **A GPU test's wall time is one round trip** -- the per-call wall time of a
  `PERF_GPU_TEST` was the round trip divided by the cycle count a second time,
  after the kernel leg had already been divided by it, so every wall column
  (`wallMedian` and its percentiles), the console `us/call` line, `calls/s` and
  the speedup were wrong by a factor of `--cycles`: a 21 us round trip printed
  as 0.005 us/call at the default 10,000 cycles. One round trip is the
  host-to-device leg, one kernel launch and the device-to-host leg, and that is
  what the wall columns now report. Kernel and transfer columns are unchanged.
  GPU CSVs captured before this fix are comparable among themselves only at
  equal `--cycles`; multiply their wall columns by the `cycles` column to
  recover the real time.
- **A GPU test with no transfers records no transfer time** -- the harness
  timed a host-to-device and a device-to-host leg every repeat even when the
  test declared neither, so a kernel-only `PERF_GPU_TEST` reported a couple of
  microseconds of `transferTimeUs` (2.18 us per repeat on the reference board)
  against `h2dBytes` and `d2hBytes` of zero, and that phantom time entered the
  wall columns. An empty leg is not timed: `transferTimeUs` is 0 and the wall
  time of a kernel-only test is its kernel time. Tests that do declare
  transfers are timed as before; the per-launch kernel time is unchanged
  (median 4.57 us before, 4.39 us after, across six alternating runs).
- **A CPU baseline reaches the GPU tests of its suite** -- `speedupVsCpu` was
  measured against a baseline kept on the `PerfGpuCase` object, and GoogleTest
  builds one object per test case, so the usual layout (a `CpuBaseline` case
  next to the GPU cases of the same suite) left every GPU case without a
  baseline and `speedupVsCpu` was 0 in the CSV and on the console. The rule: a
  GPU test is compared against the baseline its own test measured, and a test
  that measured none is compared against its suite's baseline only while
  exactly one test of that suite has recorded one; once a second test of the
  suite records a baseline there is no single answer, so GPU tests without
  their own baseline report no speedup (an empty `speedupVsCpu` cell) and the
  suite is named once on stderr, pointing at `cpuBaseline()` in the GPU test as
  the fix. Two suites in one binary never share a baseline. The multi-GPU path
  follows the same rule, so `totalSpeedupVsCpu` and `multiGpuEfficiency` report
  measured numbers where a shared baseline applies.
- **A GPU row carries the stability verdict the console printed** -- GPU rows
  were assembled field by field and never set `stable` or `cvThreshold`, so
  every GPU row in a CSV read `stable=1` and `cvThreshold=0.05` whatever the
  run did: a summary called a test stable while its own console line said
  `[UNSTABLE]`, and the threshold shown was not the one the verdict used. GPU
  rows are built by the same row builder the CPU path uses, so the two columns
  hold the adaptive threshold for the case's payload size and the verdict
  measured against it. The config and metadata columns of a GPU row are
  unchanged.
- **The GPU basic-workflow demo measures a shared example and asserts what it
  teaches** -- `BenchDemo_Gpu_01_GpuBasicWorkflow` carried its own vector-add
  kernel and checked `callsPerSecond > 10`, which no plausible result can fail,
  so the demo could not notice when the numbers behind its walkthrough stopped
  being true. It measures the shared SAXPY example
  (`src/bench/demo/examples/saxpy`, whose unit tests hold the CPU loop and both
  GPU versions to the same answers) and each test asserts the effect it
  demonstrates: the baseline that its loop computed `a*x + y`, the transferring
  test that the copies cost several times the kernel, the kernel-only test that
  no transfer time is recorded and that the kernel beats the CPU loop by a
  stated margin. The binary's hand-written `main()` is `PERF_GPU_MAIN()`, so
  the `--gpu-*` flags reach the harness and the CSV carries the GPU columns
  whatever the tests are named. A run filtered to one GPU test skips the
  speedup comparison, which needs the baseline test of the same suite. Its
  walkthrough (`10_GPU_BASIC_WORKFLOW.md`) is captured on the Jetson AGX Thor
  reference rig, with the clock procedure stated beside every speedup, and
  `src/bench/demo/reference/thor/10_gpu_basic_workflow.csv` is the reference
  run for `bench compare`.
- **An unknown GPU speedup is an empty cell** -- with no baseline to compare
  against, the `speedupVsCpu` column held `0.000000`, which reads as a
  measured slowdown of infinity. The cell is empty instead, as the other GPU
  columns are when they have no value.
- **`--profile nsight` and `--profile ncu` no longer try to attach** -- nsys
  and ncu capture only a process they start, so the backend starts no tool.
  Start the benchmark under `bench run --profile nsight|ncu`, which also writes
  nsys's summary reports, or under the command a run without a session prints
  when it fails. ([#48](https://github.com/apexedgesystems/vernier/pull/48),
  [#63](https://github.com/apexedgesystems/vernier/pull/63),
  [#79](https://github.com/apexedgesystems/vernier/pull/79))
- **A GPU test's profiler window closes when its measurement ends** -- every
  `PerfGpuCase` measurement, `cpuBaseline()` included, runs the profiler's
  before and after hooks around that measurement alone, so a test's NVTX range
  no longer runs into the next test and GPU rows name the profiler and its
  folder. The hooks run when a measurement starts and ends, not when a kernel
  builder is created; the timed window is unchanged.
- **`bench compare` fails instead of certifying a comparison it cannot make**
  -- two runs with no test name in common printed `No common tests to
compare.` and exited 0, so a CI job that compared the wrong pair of files,
  or a suite whose tests had all been renamed, passed its regression gate
  without comparing anything. Such a comparison exits 1, with or without
  `--fail-on-regression`, and names the tests each side ran alone. The same
  holds for input a comparison cannot be built from: a `--threshold` that is
  not a finite percentage of zero or more, a test name a CSV reports twice
  (whose rows silently overwrote each other), a `wallMedian` or `wallCV` that
  is missing from its row, empty, not a number (the loader read all three as 0) or not finite, a `wallMedian` of zero or less (a relative change against
  a zero baseline was reported as a neutral `+0.0%`), a negative `wallCV`,
  and a candidate median so many times its baseline that the percentage
  change overflows (it printed as `+inf%` in the table and `null` in the
  JSON output). Each exits 1 naming the file or run, the test, the column
  and the value, and prints no comparison for a reader or a gate to mistake
  for a pass. Only those two columns are read this strictly: CSVs from earlier
  releases, and GPU CSVs whose CPU rows stop before the GPU columns, compare
  as before.
- **A comparison reports the tests only one of the two runs ran** -- tests
  present in just one CSV were dropped from the table, the Markdown table and
  the JSON output without a word, so a suite that lost a test still showed
  every remaining test as fine. Both lists are printed under the table and
  carried in the JSON document. Under `--fail-on-regression` a baseline test
  the candidate does not run fails the gate, because nothing measured it; a
  candidate-only test is reported as new and does not fail on its own. A
  renamed test is both: one missing test and one new one, and the gate fails
  until the baseline is updated on purpose.
- **`bench summary` refuses a measurement it cannot show** -- the summary
  read its CSV with defaults: a `wallMedian`, `wallCV` or `callsPerSecond`
  that was missing, empty or not a number printed as 0, and a `nan` or `inf`
  printed as `NaN` or `inf` in the table and `null` in the JSON, all with
  exit 0, so a damaged capture read as zero time, zero variation or zero
  throughput. Those three columns must hold a finite number in every row, and
  the other columns the summary shows (`wallP10`, `wallP90`, `stable`,
  `cvThreshold`, `cycles`, `repeats`) a finite number of their kind wherever
  a row gives one. A column that a layout or a row leaves out, or an empty
  field in one of those six, still shows its default, and zeros are values.
  Anything else exits 1 with nothing printed, naming the file, line, test,
  column and value, as text and as JSON. `bench run --analyze` applies the
  same rule to the summary it prints after a run: it exits 1 without the
  summary, and the run's own output, printed before the check, is unaffected.
- **A row without a test name is refused** -- a row whose `test` field was
  empty or only whitespace loaded as a test with that name, so two CSVs with
  one such row each compared them as the same test and passed
  `--fail-on-regression`, and `bench summary` listed an unnamed row. `bench
summary`, `bench compare` and `bench run --analyze` now exit 1 on such a
  row, naming the file and line. A name is otherwise kept exactly as
  written: spaces around it, or a difference in case, make it a different
  test.
- **The Jetson AGX Thor rig procedure leaves the board as it found it** --
  `RIG_THOR_AGX.md`'s measurement script restores GPU persistence mode to its
  state before the run (`jetson_clocks` turns it on and its `--restore` leaves
  it on), attempts each restoration even when another fails, reports every
  failure and keeps the saved clock state, and exits with the measurement's own
  status when that failed, otherwise nonzero if a restoration did. The rig
  document also describes the board's two bands of end-to-end GPU time and why
  its build makes no Python tools.
- **A GPU build without CUPTI compiles** -- with `-DVERNIER_USE_CUPTI=OFF` (a
  new option, on by default) or a CUDA toolkit without CUPTI, the GPU harness's
  CUPTI collector builds as a no-op and the `cupti*` CSV cells stay empty. The
  collector keys on what the build linked, not on whether `cupti.h` exists, so
  a toolkit that has the header without the library builds too.
- **A GPU build without NVML runs** -- a build that did not find NVML compiled
  the harness's NVML calls without linking NVML, so every GPU test died at its
  first case on an undefined `nvmlInit_v2`. The calls are compiled only when
  NVML was found, and `-DVERNIER_USE_NVML=OFF` (a new option, on by default)
  builds without it.
- **NVML readings come from the GPU the test runs on** -- the GPU harness looked
  up its NVML device by the CUDA device ordinal, which names another GPU where
  NVML numbers the devices differently or `CUDA_VISIBLE_DEVICES` reorders or
  hides them; it looks the device up by the CUDA device's UUID.
- GPU benchmarks given `--capture-um` fill the `um*` CSV cells from CUPTI's
  unified-memory counters on GPUs whose CUPTI records them, and fail with
  status 4 where it cannot, such as on the Jetson AGX Thor. Discard `um*`
  values in earlier CSVs.
  ([#66](https://github.com/apexedgesystems/vernier/pull/66))
- Demonstrate `--gpu-memory` in `GpuMemoryStrategies.SelectedStrategy` and
  reject invalid values with status 2.
  ([#66](https://github.com/apexedgesystems/vernier/pull/66))
- **A `--csv` the run cannot write stops it** -- a perf binary given a `--csv`
  path it could not open (in a missing directory, a directory, an empty path)
  wrote no rows, said nothing and exited 0. It exits 2 before any test runs,
  with `[csv] cannot write --csv '<path>': <reason>` on stderr, so a script
  that relied on exit 0 from such a run sees 2.
- **A thread-sanitizer build links with clang** -- the test programs that
  count allocations replace `operator new` and `operator delete`, which
  clang's thread-sanitizer runtime also defines, so a `-DSANITIZER=tsan` build
  failed to link them. In such a build they replace neither, and their
  counting tests skip, saying why.
- **The memcheck and helgrind walkthroughs' checks skip only where valgrind
  could not check the demo** -- where an assertion in valgrind 3.18.1's ELF
  debug-information reader stops it before the demo binary starts (GCC 11.4
  Debug builds linked by mold), `Memcheck.FindsTheOffByOne`,
  `Helgrind.FindsTheRace` and `Helgrind.LockedTotalReportsNothing` skip and
  quote valgrind's line instead of failing. The memcheck check checks the
  write's frame for its function and the block's allocation frame for its
  function and line, each on its own, and where valgrind cannot read the demo
  binary's symbols only a frame left unnamed in that binary goes unchecked, so
  a wrong frame beside an unnamed one fails instead of skipping.
- **Walkthrough 07's callgrind checks skip on valgrind's reader assertion only
  before the program started** -- `JoinInstructionCounts.UnderCallgrind`, the
  callgrind window tests and their two startup-fault controls skipped on any
  assertion of valgrind's debug-information reader, wherever valgrind printed
  it. They skip on it only where it stopped valgrind before the program
  started, read as the memcheck and helgrind checks read it, and fail
  otherwise.
- **A single-thread measurement's row records one thread** -- a `measured()` or
  `throughputLoop()` row, a GPU case's CPU baseline included, records 1 in
  `threads` whatever `--threads` says, while a `contentionRun()` row keeps the
  number of workers it started.
- CSV text containing commas, quotes or line breaks stays in its own column.
  ([#77](https://github.com/apexedgesystems/vernier/pull/77))
- **Each completed measurement is its own CSV row** -- a test that measured
  more than once wrote only its last measurement; now every completed
  measurement writes its own row, a case measured more than once in a test
  names its rows `<case>/<label>` (with `#n` after an empty or repeated label),
  and a test that measures once keeps its name. **Migration:** re-record a
  baseline taken from a test that measured more than once, since
  `bench compare --fail-on-regression` reports its single old row missing, and
  rebuild benchmarks against these headers.
  ([#58](https://github.com/apexedgesystems/vernier/pull/58),
  [#82](https://github.com/apexedgesystems/vernier/pull/82))
- **The end-of-run table counts rows and tests apart** -- when a test published
  more than one row the footer reads like
  `17 rows from 8 tests | 15 stable | 2 unstable`, the stable and unstable
  counts being rows; when every test published one row it is unchanged.
- **The dev images keep their baked Rust crates** -- the base and CUDA dev
  images set `CARGO_CACHE_AUTO_CLEAN_FREQUENCY=never`, so an online cargo
  build or test in an image older than three months keeps the baked crates
  that a later offline build or test in the same container needs.
- Off-CPU profiling counts sleeping-thread waits through the full test and
  reports incomplete captures as failures. Old capture totals are not
  comparable; see the
  [capture requirements](src/bench/demo/docs/16_OFFCPU_PROFILER.md#what-is-off-cpu-profiling)
  for setup details. ([#60](https://github.com/apexedgesystems/vernier/pull/60))
- GPU measurements honor `withDeviceId()` and close CUPTI windows on failure.
  ([#65](https://github.com/apexedgesystems/vernier/pull/65))
- Correct performance-sample results, worker normalization and profiler use;
  GPU ratios have no required speedup. Re-record baselines containing renamed
  or retired GPU samples; case names are in
  [#65](https://github.com/apexedgesystems/vernier/pull/65).
- Improve `--target-time` calibration when brief scheduling interruptions
  stretch a sample.
  ([#65](https://github.com/apexedgesystems/vernier/pull/65),
  [#81](https://github.com/apexedgesystems/vernier/pull/81))
- Correct GPU peer-copy timing and cleanup; leave unmeasured bandwidth empty.
  ([#71](https://github.com/apexedgesystems/vernier/pull/71))
- CUPTI recording preserves concurrent GPU kernel execution.
  ([#75](https://github.com/apexedgesystems/vernier/pull/75))
- GPU timings no longer carry CUPTI's record keeping: the `cupti*` cells come
  from an untimed batch after the timed repeats, and `cuptiKernelLaunches`
  counts its launches.
  ([#75](https://github.com/apexedgesystems/vernier/pull/75),
  [#79](https://github.com/apexedgesystems/vernier/pull/79))
- GPU measurements leave incomplete or stale CUPTI results empty and report why.
  ([#75](https://github.com/apexedgesystems/vernier/pull/75))
- Refused CUDA launches fail GPU measurements and warmup; worker errors reach
  the caller. ([#75](https://github.com/apexedgesystems/vernier/pull/75))
- A gperf or Nsight profiler attached to a GPU case ends its capture or NVTX
  range when the measurement fails, so the next measurement starts its own.
  ([#75](https://github.com/apexedgesystems/vernier/pull/75))
- GPU timing includes legacy-default-stream work under both priority settings.
  ([#75](https://github.com/apexedgesystems/vernier/pull/75))
- `multiGpuEfficiency` stays empty: the harness measures no scaling efficiency.
  ([#75](https://github.com/apexedgesystems/vernier/pull/75))
- A multi-GPU row's `speedupVsCpu` is the CPU baseline over its own
  `wallMedian`, not a sum over its devices.
  ([#75](https://github.com/apexedgesystems/vernier/pull/75))
- `powerDrawW` is NVML's power reading at the end of a measured window of at
  least 1.5 s; a shorter window leaves it empty and the run says why.
  ([#75](https://github.com/apexedgesystems/vernier/pull/75))
- `bench run --profile compute-sanitizer` identifies truncated racecheck reports
  as incomplete. ([#75](https://github.com/apexedgesystems/vernier/pull/75))
- Time each measured repeat at the clock's own resolution, so a call shorter
  than a microsecond no longer records 0 us/call and a false `[UNSTABLE]`.
  ([#77](https://github.com/apexedgesystems/vernier/pull/77))
- Recording while a monitor starts or restarts no longer races on its
  threshold table or reads one that `start()` freed. Each record reads the
  table through one acquire load: an ordinary load on x86-64; on a Jetson AGX
  Thor's Arm cores a loop that only records measured 10.3 to 29.4 ns more a
  record ([monitor guide](src/monitor/docs/MONITOR_GUIDE.md#at-a-glance)).
  ([#77](https://github.com/apexedgesystems/vernier/pull/77))
- A monitor gauge whose readings are all negative reports its real maximum in
  the summary instead of 0.
  ([#77](https://github.com/apexedgesystems/vernier/pull/77))
- A benchmark's own `alarm()` and SIGALRM handler, and gperftools sampling
  under `CPUPROFILE_REALTIME`, keep working under `--profile`. The profile
  watchdog uses a timer when eligible and a parked thread otherwise. Valgrind
  wraps request fair scheduling where supported; see
  [troubleshooting](src/bench/docs/TROUBLESHOOTING.md#test-hangs--never-completes)
  for the signal, fallback and timing limits.
  ([#77](https://github.com/apexedgesystems/vernier/pull/77),
  [#82](https://github.com/apexedgesystems/vernier/pull/82))
- A callgrind wrap started by hand records only the measured windows, with or
  without `--instr-atstart=no` or valgrind's gdbserver, also with a libbench
  built where valgrind is not installed, as the release packages are.
  ([#77](https://github.com/apexedgesystems/vernier/pull/77))
- A measured window that throws ends the bpftrace, off-CPU, perf and callgrind
  collections at once instead of leaving them running, and publishes nothing:
  perf sets its output aside as `stat.aborted.txt` or `<name>.aborted.data`.
  ([#77](https://github.com/apexedgesystems/vernier/pull/77))
- A perf record, mem or c2c capture that holds no sample says so on stderr,
  with how to get samples, instead of passing as a profile.
  ([#77](https://github.com/apexedgesystems/vernier/pull/77))
- `--profile-args "record --threads ..."` no longer fails a capture perf wrote:
  the directory perf writes in that mode is checked, caveated and set aside as
  `perf.data` is. ([#77](https://github.com/apexedgesystems/vernier/pull/77))
- `bench flamegraph` reads the directory `perf record --threads` writes, as
  input or baseline. ([#77](https://github.com/apexedgesystems/vernier/pull/77))
- A `contentionRun()` worker that throws, or a worker thread that cannot
  start, ends the run through the profiler's abort hook with the exception at
  the caller, instead of ending the process or leaving the profiler running.
  ([#77](https://github.com/apexedgesystems/vernier/pull/77))
- A monitor file sink that cannot write, and a file sink with an empty path,
  say so on stderr; a failed write also gives the most records that can be
  missing. ([#77](https://github.com/apexedgesystems/vernier/pull/77))
- A benchmark compiled without gperftools' headers lays out `GperfProfiler` as
  libbench does. **Action needed:** rebuild benchmarks against these headers.
  ([#77](https://github.com/apexedgesystems/vernier/pull/77),
  [#82](https://github.com/apexedgesystems/vernier/pull/82))
- Under heaptrack 1.3, `bench run --profile heaptrack` fails a run whose
  benchmark failed or crashed, with the benchmark's exit status, instead of
  reporting the run as a capture.
  ([#77](https://github.com/apexedgesystems/vernier/pull/77))
- `make asan`, `make tsan` and `make ubsan` run named CPU-only checks in
  their own build trees, fail on any sanitizer report, and leave the debug
  build's configuration as it was.
  ([#74](https://github.com/apexedgesystems/vernier/pull/74))
- A CUDA configure linked against NVML's driver stub reports the stub instead
  of "NVML found".
  ([#74](https://github.com/apexedgesystems/vernier/pull/74))

## v1.0.3 - 2026-06-28

### Changed

- **Tiered base image** -- `docker/base.Dockerfile` is now two stages:
  `build-base` (lean compile/link/test tier) and `dev-base` (build-base plus
  scanners, formatters, profilers, and docs). `vernier.base` builds the dev-base
  target, so every existing dev shell is unaffected.
- **Hermetic dependency baking** -- the build image pre-fetches the rust tools'
  cargo crates, the FetchContent sources (googletest), and the python tools'
  wheels at their pinned versions, so a release build resolves no external
  registry (crates.io, PyPI, GitHub) at build time. A registry outage, throttle,
  or yank can no longer fail a build; clean builds reuse the caches instead of
  re-fetching. The offline switches are unset in dev-base so interactive dev
  still resolves online.
- **Rust tools build** -- `tools/CMakeLists.txt` no longer overrides
  `CARGO_HOME` to a per-build directory; it inherits the shared registry cache
  (enabling cache reuse and offline builds) and the compiled artifacts still
  isolate to a per-build target directory.
- **Lean release builders** -- every release builder (cpu, cuda, jetson, rpi,
  riscv64) now derives from a build tier (the platform leaf built on build-base)
  instead of the full dev shell, and every build tier carries the offline
  switches for the baked caches. The cpu and cuda tiers drop the dev-only
  scanners, profilers, and formatters outright; the cross tiers (jetson, rpi,
  riscv64) still receive dev tooling through the toolchain overlay (the
  toolchain images build on the dev tier) -- slimming those is a follow-up. The
  platform leaf Dockerfiles are parameterized (a BASE / OVERLAY arg) to produce
  both the dev shell and the build variant from one definition.
- **CI image graph** -- `docker-images.yml` builds and publishes the build tiers
  alongside the dev images, and rebuilds the base image when
  `tools/rust/Cargo.lock`, `tools/py/poetry.lock`, or `ExternalDependencies.cmake`
  change so the baked caches never go stale. The release workflow pulls the build
  tiers to reuse their layers.
- **Resilient image downloads** -- the image's external fetches (the LLVM apt
  key, CMake, UPX, hadolint, shfmt) retry with backoff on connection and HTTP
  5xx/429 errors, so a transient registry blip no longer fails an image rebuild.
- **Registry layer cache for CI image builds** -- CI builds go through a cache
  overlay (`docker-compose.ci-cache.yml`): pushed images embed inline layer
  cache and rebuilds pull unchanged layers from the registry, so an image-input
  change rebuilds only the layers it invalidated instead of the whole image on
  a fresh runner. Toolchain images are now pushed so cross-image and release
  rebuilds cache too.
- **Scoped CI gate** -- a detect job classifies the diff: tool-only changes skip
  the C++ build, the image rebuild runs only when an image input changed (jobs
  otherwise run on the pulled registry images -- previously every PR rebuilt the
  dev image from scratch), and an image-graph check builds the platform leaves
  when they or a gate image change (previously a broken cuda/cross leaf merged
  green). The rust/python tests run on the lean build tier -- the tier the
  release builds with -- and `make test-rust` reuses the shared cargo cache
  instead of re-downloading crates into a per-build throwaway.
- **Release rehearsal mode** -- `release.yml` accepts `workflow_dispatch`: the
  identical artifact build (version from `CMakeLists.txt`, no tag required)
  with only the publish step skipped, so the release pipeline is provable
  before a version tag is cut.

### Added

- **docker/scripts/bake-external-deps.sh** -- clones the FetchContent
  dependencies at their pinned tags into the image for offline configure.
- **build-base + build.\* compose services** -- the lean build/test tier and the
  per-platform lean builder tiers.
- **Dependency-pin guard** -- `scripts/check-pinned-deps.sh` (run as a pre-commit
  hook) fails if any FetchContent `GIT_TAG` is not an immutable ref (a version
  tag or a full commit SHA). A moving ref would let a dependency drift without
  `ExternalDependencies.cmake` changing, silently bypassing the image's
  auto-rebuild and leaving the baked source stale.

## v1.0.2 - 2026-06-04

### Added

- **Self-registering profiler backends** -- profiler dispatch refactored
  from a hardcoded if-chain to a registry. New backends slot in via a
  single `VERNIER_REGISTER_PROFILER_BACKEND` line at file scope.
- **Eight new profiler backends** (registry now lists 14):
  - `massif` -- valgrind heap profiler (full timeline, ~20x)
  - `memcheck` -- valgrind memory error / leak detector
  - `helgrind` -- valgrind thread-error detector: data races, lock
    order, pthread misuse (`--profile-args drd` selects DRD). CPU analog of
    compute-sanitizer's racecheck
  - `offcpu` -- bpftrace finish_task_switch (where threads sleep)
  - `heaptrack` -- low-overhead heap profiler (~1.5x)
  - `jemalloc` -- jemalloc prof sampling (~5-10%, LD_PRELOAD)
  - `compute-sanitizer` -- NVIDIA GPU memcheck (race / sync / init)
  - `rocprof` -- AMD ROCm GPU profiler
  - `perf` `mem`/`c2c` -- memory + cache-line-contention submodes
- **CUPTI in-process kernel metrics** -- per-launch register count, static /
  dynamic shared memory, kernel name surface in the GPU CSV section without
  spawning `ncu` as an external process.
- **NVTX annotation API** (`BENCH_NVTX_SCOPE` / `BENCH_NVTX_MARK`) +
  auto-injection by `NsightProfiler` so nsys timelines label by test name
  for free.
- **GPU power + thermal CSV columns** -- `powerDrawW`, `powerLimitW`,
  `temperatureC`, `temperatureDeltaC` populated from NVML on every GPU
  benchmark.
- **Backend environment doctor** -- `--profile-check` now also iterates
  every registered backend and reports `[OK] / [WARN] / [FAIL]` with the
  exact remediation hint (e.g. `sudo sysctl -w kernel.perf_event_paranoid=1`).
- **Per-test watchdog under --profile** -- SIGALRM-based timeout (300s
  default, override with `--profile-test-timeout`) aborts hung tests with
  a diagnostic naming the test and the profile tool.
- **Auto-extract nsys stats** -- after `--profile nsight`, the backend
  drops `cuda_gpu_kern_sum.txt`, `cuda_api_sum.txt`,
  `cuda_gpu_mem_size_sum.txt`, `cuda_gpu_mem_time_sum.txt` next to the
  `.nsys-rep` so the user can grep without a separate CLI round-trip.
- **Docker-aware attach for callgrind + nsight** -- detects PID namespaces
  and prints the precise wrap-externally invocation instead of failing
  silently.
- **New Rust CLI subcommands**:
  - `bench doctor` -- runs `--profile-check` against a binary
  - `bench profile-all` -- iterate every profiler with one invocation
  - `bench profile-summarize` -- tabulate artifacts by tool
  - `bench gpu-topo` -- GPU/CPU NUMA affinity recommendations
  - `bench init` -- scaffold a `.bench.yaml`
  - `bench config-validate` -- sanity-check a `.bench.yaml`
- **Project-level `.bench.yaml`** -- defaults for cycles, repeats,
  profile_output_dir, gtest_filter, bin_roots, bin_subdirs. Read by
  `bench run` and `bench profile-all` when CLI flags omit values;
  unknown keys preserved as extras so projects can layer custom fields.
- **`nsight-parse` Python tool** -- consolidates `.nsys-rep` + `.ncu-rep`
  reports into a tidy CSV the rest of the toolchain can consume.
- **Monitor integration polish** -- `VERNIER_MONITOR_GAUGE` and
  `VERNIER_MONITOR_INCREMENT` macros to match the existing
  `VERNIER_MONITOR_SCOPE`; `configFromEnv()` reads `VERNIER_MONITOR`,
  `VERNIER_MONITOR_FILE`, `VERNIER_MONITOR_CONSOLE`,
  `VERNIER_MONITOR_DISABLE`, `VERNIER_MONITOR_QUEUE` so the same binary
  stays silent in production and emits a full report once an operator
  sets the env var. New `MONITOR_GUIDE.md` plus an end-to-end example
  binary.
- **`UB_PERF_GPU_GUARD` auto-attaches** profiler hooks the same way the
  CPU `UB_PERF_GUARD` does; GPU tests no longer need a manual
  `attachGpuProfilerHooks` call.
- **`--profile-output-dir <path>`** (alias for `--artifact-root`) routes
  every backend's artifacts to a user-chosen root.
- **`--profile-check` filter validation** -- if `--gtest_filter` matched
  zero tests under `--profile`, emit a loud warning naming the profiler
  and pointing at `--gtest_list_tests`.
- **Container-aware `--csv` warning** -- writing the CSV outside the
  workspace mount inside a container now warns at flag-parse time.
- **Seven new CPU demo binaries** with Slow/Fast story arcs:
  `BenchDemo_10_NvtxAnnotation`, `_11_MassifProfiler`,
  `_12_MemcheckProfiler`, `_13_OffCpuProfiler`, `_14_HelgrindProfiler`,
  `_15_HeaptrackProfiler`, `_16_JemallocProfiler`. One new GPU demo:
  `BenchDemo_Gpu_04_ComputeSanitizerProfiler`.
- **Ten new walkthrough docs** (13-22): NVTX, Massif, Memcheck, Off-CPU,
  Compute Sanitizer, rocprof, CUPTI, Helgrind, Heaptrack, jemalloc.
- **TROUBLESHOOTING.md extensions** -- drain-loop / blocking-recv hang
  patterns, the `timeout`+env-var trap, container CSV / artifact path
  routing.
- **`vernier_nvtx_enable()` CMake helper** -- mirrors
  `vernier_nvml_enable()` / `vernier_cupti_enable()`. Propagates the
  CUDA `nvtx3` interface target to a consumer so `Nvtx.hpp`'s
  `BENCH_NVTX_*` macros emit real ranges when the toolkit is present
  and compile to no-ops otherwise.
- **`bench run --profile <X>` auto-wraps wrap-externally backends.**
  When `<X>` is `callgrind`, `massif`, `memcheck`, `helgrind`,
  `heaptrack`, or `compute-sanitizer`, `bench run` invokes the correct wrap command
  (`valgrind --tool=...`, `heaptrack -o ...`, etc.) instead of just
  running the binary directly and leaving the user to copy the
  printed instruction. Artifacts land in
  `<--profile-output-dir>/<binary-stem>.<tool>/`. In-process
  backends (perf, gperf, rapl, bpftrace, offcpu) are unchanged.

### Changed

- **Build `.env` paths are absolute.** `tools/CMakeLists.txt` now
  embeds `${CMAKE_BINARY_DIR}` directly in the generated `.env` file
  instead of writing `$PWD`-relative entries. `. build/<preset>/.env`
  works from anywhere -- the previous "cd into the build dir first"
  step is no longer required. Generation moved to a `configure_file`
  template (`tools/env-helper.sh.in`).

- **Profiler dispatch refactored** to the registry; no behavior change for
  the six pre-existing backends.
- **`VERNIER_BENCH_BIN_ROOTS` / `VERNIER_BENCH_BIN_SUBDIRS`** env-var
  overrides let `bench run <short-name>` work for projects whose build
  layout isn't CMake's default (`build/*/bin/{ptests,tests,examples}`).
- **gtest dependency contained** to `PERF_MAIN` macro expansion -- library
  TUs no longer pull `<gtest/gtest.h>` transitively, which avoids
  collisions when vernier is FetchContent'd alongside a parent project's
  own gtest setup.

### Fixed

- **`HOST_UID` / `HOST_GID` rename end-to-end** -- builder Dockerfiles
  already used these args but compose / base / mk passed bare `UID` /
  `GID` which silently failed in interactive shells (UID is a bash
  readonly builtin). All Dockerfiles, compose, the makefile, and CI
  now use `HOST_UID` / `HOST_GID` uniformly.
- **CSV listener GPU-mode detection** -- previously scanned test names
  for "Gpu" / "CUDA" substrings, which missed `PERF_GPU_BANDWIDTH(Foo,
Bar)`-style tests. Now reads an explicit flag set by `PERF_GPU_MAIN`.
- **Valgrind under-detection** -- massif / memcheck reported "not running
  under valgrind" (and printed the manual-wrap hint) even when the auto-wrap
  had the binary under valgrind, because they checked `getenv(
"RUNNING_ON_VALGRIND")` -- a valgrind _client request_, never an env var.
  They now scan `/proc/self/maps` for the `vgpreload` library. compute-sanitizer
  detection gained the same `/proc/self/maps` fallback (its injection env var
  drifted across CUDA releases).
- **perf doctor false `[OK]`** -- `bench doctor` reported perf ready off the
  `command -v perf` + `perf_event_paranoid` checks alone, even when the perf
  wrapper had no kernel-matched build. It now also verifies `perf --version`
  succeeds and warns with the `linux-tools-$(uname -r)` remediation otherwise.
- **`.env` not `set -u`-safe** -- the generated tools `.env` expanded
  `$PYTHONPATH` unguarded, so `set -u` scripts aborted on `source`. Now uses
  `${PYTHONPATH:-}`.
- **`VERNIER_DISABLE_CUPTI` honored in-process** -- now also skips in-process
  CUPTI callback registration in the collector constructor, so an external
  Nsight (nsys / ncu) session can claim the single CUPTI client slot.

### Changed (cont.)

- **`bench profile-all`** accepts `--profile-output-dir` as a visible alias for
  `--out`, matching `bench run`'s flag name.
- **`bench validate`** reports host readiness for every backend (the valgrind
  tools, heaptrack, jemalloc, rapl, compute-sanitizer, rocprof), not just
  perf / gperftools / nsight / bpftrace.
- **`bench gpu-env`** compares the CUDA toolkit against the driver's CUDA and
  warns when the toolkit is ahead -- the common, otherwise-silent cause of an
  empty nsys trace (ncu and in-process CUPTI are unaffected).
- **Build floor is C++20** (Clang 12+ / GCC 10+); C++23 is selected
  automatically when the toolchain supports it.

---

## v1.0.1

### Added

- **GPU CLI tools** -- Three new `bench` subcommands for GPU benchmarking:
  - `bench gpu-env` -- GPU environment validation (driver, toolkit, clocks,
    thermals, profiler availability, P2P topology)
  - `bench gpu-lock` -- Clock management with RAII drop guard for reproducible
    benchmarks (lock, reset, and command-wrapper modes)
  - `bench gpu-monitor` -- Structured GPU state snapshots with field-level diff
    and configurable severity thresholds
- **Runtime performance monitor** (`vernier::monitor`) -- Lightweight
  instrumentation library for real application runs:
  - Lock-free MPMC queue (Vyukov algorithm) for sub-microsecond enqueue
  - Async I/O drain thread with batched writes
  - RAII scope instrumentation (`VERNIER_MONITOR_SCOPE` macro)
  - Counter, gauge, and threshold alerting primitives
  - Console and file sinks with end-of-run summary reporting
- **CMake-driven tool builds** -- Rust, Python, C++, and shell tools now build
  via CMake custom targets with `VERNIER_BUILD_TOOLS` option

### Fixed

- FetchContent compatibility for downstream consumers (use
  `CMAKE_CURRENT_SOURCE_DIR` instead of `CMAKE_SOURCE_DIR` for module path)
- `.env` variable escaping in tools environment helper
- Tool build stamp files moved out of output directories to prevent false
  rebuild triggers
- `cpp_tools` aggregate target scoped with `PROJECT_NAME` to avoid collisions
  in multi-project builds

### Infrastructure

- Build infrastructure hardened from cross-project findings (ccache detection,
  linker selection, split DWARF, warning flags)

---

## v1.0.0

Initial release. CPU and GPU benchmarking framework with profiler integrations
(perf, gperftools, callgrind, bpftrace, Nsight), statistical analysis, CSV
export, regression detection, and CLI tools for visualization and comparison.
