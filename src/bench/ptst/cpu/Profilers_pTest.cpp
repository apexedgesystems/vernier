/**
 * @file Profilers_pTest.cpp
 * @brief Profiler integration samples: a backend attached by the profiler guard
 *
 * PerfIntegration, GperfIntegration, BpftraceIntegration, RAPLIntegration and
 * CallgrindIntegration run only under their own --profile and build their
 * case with UB_PERF_GUARD, which attaches that backend to the measurement.
 * When the backend's readiness check refuses the request, the guard attaches a
 * no-op instead: the registry decides once per run, prints why and records it
 * (ProfilerRegistry::failures()), these cases skip with that reason, and the
 * run exits with status 4 when its tests pass.
 *
 * The CSV row of a profiled case names the backend and its capture folder
 * (profileTool, profileDir); a case measured under a refused request's no-op
 * names neither. There perf writes stat.txt, gperftools cpu.prof, bpftrace a
 * report per script and RAPL energy.txt, and valgrind writes callgrind's
 * profile when the process exits. PerfIntegration and RAPLIntegration check
 * their capture once the measured repeats are over: the registry records no
 * failure for the case, and the capture's file is in its folder.
 *
 * Usage:
 *   @code{.sh}
 *   # Without --profile every case skips
 *   ./build/native-linux-release/bin/ptests/BenchmarkCPU_PTEST \
 *       --gtest_filter="Profilers.*"
 *
 *   # One backend, its capture folders under ./profiles
 *   ./build/native-linux-release/bin/ptests/BenchmarkCPU_PTEST \
 *       --gtest_filter="Profilers.GperfIntegration" --profile gperf --artifact-root profiles
 *
 *   # callgrind records a process only when valgrind runs it
 *   valgrind --tool=callgrind --fair-sched=try --instr-atstart=no \
 *       --callgrind-out-file=profiles/Profilers.CallgrindIntegration.callgrind/callgrind.out \
 *       ./build/native-linux-release/bin/ptests/BenchmarkCPU_PTEST \
 *       --gtest_filter="Profilers.CallgrindIntegration" --profile callgrind \
 *       --artifact-root profiles
 *   @endcode
 *
 * perf needs access to this process's counters, bpftrace root or BENCH_SUDO,
 * and RAPL the msr device; `--profile-check --profile <name>` says what this
 * machine allows.
 *
 * @see makePerfCaseWithProfiler
 * @see attachProfilerHooks
 */

#include <gtest/gtest.h>
#include <cstdint>
#include <filesystem>
#include <string>
#include <system_error>

#include "src/bench/inc/Perf.hpp"
#include "src/bench/inc/ProfilerEnv.hpp"
#include "src/bench/inc/ProfilerPerf.hpp"
#include "src/bench/inc/ProfilerRegistry.hpp"
#include "helpers/TestHelpers.hpp"

namespace ub = vernier::bench;
namespace test = vernier::bench::test;
namespace fs = std::filesystem;

namespace {

/** @brief Get current configuration */
inline const ub::PerfConfig& config() { return ub::detail::getPerfConfig(); }

/**
 * @brief Why the run's request for @p tool cannot collect, or "" when it can.
 *
 * The guard's profiler comes from the registry's one decision for the request;
 * a refusal is recorded for the whole request (no case named) and the guard
 * attaches a no-op. Reading the record asks nothing again.
 */
std::string refusal(const std::string& tool) {
  for (const ub::ProfileFailure& failure : ub::ProfilerRegistry::instance().failures()) {
    if (failure.backend == tool && failure.test.empty() && !failure.result.collectionReady()) {
      return failure.result.report.message;
    }
  }
  return "";
}

/**
 * @brief What is wrong with the capture of @p tool for the case @p testName
 * once its measured repeats are over: each failure the registry recorded for
 * that case, and the capture's file @p file missing or empty in the case's
 * folder (under --artifact-root, or the working directory). Empty when the
 * capture holds.
 */
std::string captureProblems(const std::string& tool, const std::string& testName,
                            const std::string& file) {
  std::string problems;
  for (const ub::ProfileFailure& failure : ub::ProfilerRegistry::instance().failures()) {
    if (failure.backend == tool && failure.test == testName) {
      problems += "\n  the registry recorded: " + failure.result.report.message;
    }
  }
  const std::string ROOT = config().artifactRoot.empty() ? "." : config().artifactRoot;
  const fs::path PATH = fs::path(ROOT) / ub::profiler_env::artifactDirName(testName, tool) / file;
  std::error_code ec;
  if (fs::file_size(PATH, ec) == 0 || ec) {
    problems += "\n  " + PATH.string() + " is missing or empty";
  }
  return problems;
}

/// The report perf writes in the case's folder in the mode --profile-args selects.
std::string perfReport() {
  switch (ub::parsePerfMode(config().profileArgs)) {
  case ub::PerfMode::RECORD:
    return "perf.data";
  case ub::PerfMode::MEM:
    return "perf.mem.data";
  case ub::PerfMode::C2C:
    return "perf.c2c.data";
  case ub::PerfMode::STAT:
    break;
  }
  return "stat.txt";
}

} // anonymous namespace

/**
 * @brief perf attached by the guard
 *
 * Under --profile perf, perf stat counts this process during the measured
 * repeats and writes its report, stat.txt, into the case's capture folder
 * (perf record, perf mem and perf c2c write perf.data, perf.mem.data and
 * perf.c2c.data). The case fails when the registry recorded a failure of
 * that capture or the report is missing.
 *
 * @test PerfIntegration
 */
PERF_TEST(Profilers, PerfIntegration) {
  if (config().profileTool != "perf") {
    GTEST_SKIP() << "Test requires --profile perf";
  }

  UB_PERF_GUARD(perf);
  if (const std::string WHY = refusal("perf"); !WHY.empty()) {
    GTEST_SKIP() << "perf cannot collect here: " << WHY;
  }

  const std::size_t DATA_SIZE = 4096;
  auto data = test::makeTestData(DATA_SIZE);

  perf.warmup([&] {
    volatile auto result = test::sumBytes(data.data(), data.size());
    (void)result;
  });

  volatile std::uint64_t sink = 0;
  auto result = perf.throughputLoop([&] { sink = sink + test::sumBytes(data.data(), data.size()); },
                                    "perf_test");

  EXPECT_GT(result.callsPerSecond, 100.0) << "Test should complete with perf profiling";

  EXPECT_LT(result.stats.cv, 0.35)
      << "Profiling should not excessively impact measurement stability";

  EXPECT_EQ(captureProblems("perf", perf.testName(), perfReport()), "")
      << "perf's capture of this case failed";

  (void)sink;
}

/**
 * @brief gperftools attached by the guard
 *
 * Under --profile gperf, ProfilerStart() before the measured repeats and
 * ProfilerStop() after them write cpu.prof into the case's capture folder.
 *
 * @test GperfIntegration
 */
PERF_TEST(Profilers, GperfIntegration) {
  if (config().profileTool != "gperf") {
    GTEST_SKIP() << "Test requires --profile gperf";
  }

  UB_PERF_GUARD(perf);
  if (const std::string WHY = refusal("gperf"); !WHY.empty()) {
    GTEST_SKIP() << "gperf cannot collect here: " << WHY;
  }

  const std::size_t DATA_SIZE = 4096;
  auto data = test::makeTestData(DATA_SIZE);

  perf.warmup([&] {
    volatile auto result = test::sumBytes(data.data(), data.size());
    (void)result;
  });

  volatile std::uint64_t sink = 0;
  auto result = perf.throughputLoop([&] { sink = sink + test::sumBytes(data.data(), data.size()); },
                                    "gperf_test");

  EXPECT_GT(result.callsPerSecond, 100.0) << "Test should complete with gperf profiling";

  EXPECT_LT(result.stats.cv, 0.35)
      << "Profiling should not excessively impact measurement stability";

  (void)sink;
}

/**
 * @brief bpftrace attached by the guard
 *
 * Under --profile bpftrace, one tracer per selected script traces this
 * process during the measured repeats and writes its report into the case's
 * capture folder.
 *
 * @test BpftraceIntegration
 */
PERF_TEST(Profilers, BpftraceIntegration) {
  if (config().profileTool != "bpftrace") {
    GTEST_SKIP() << "Test requires --profile bpftrace";
  }

  UB_PERF_GUARD(perf);
  if (const std::string WHY = refusal("bpftrace"); !WHY.empty()) {
    GTEST_SKIP() << "bpftrace cannot collect here: " << WHY;
  }

  const std::size_t DATA_SIZE = 4096;
  auto data = test::makeTestData(DATA_SIZE);

  perf.warmup([&] {
    volatile auto result = test::sumBytes(data.data(), data.size());
    (void)result;
  });

  volatile std::uint64_t sink = 0;
  auto result = perf.throughputLoop([&] { sink = sink + test::sumBytes(data.data(), data.size()); },
                                    "bpftrace_test");

  EXPECT_GT(result.callsPerSecond, 100.0) << "Test should complete with bpftrace profiling";

  EXPECT_LT(result.stats.cv, 0.35)
      << "Profiling should not excessively impact measurement stability";

  (void)sink;
}

/**
 * @brief RAPL attached by the guard
 *
 * Under --profile rapl, the RAPL profiler reads package 0's energy counter
 * around the measured repeats and writes energy.txt into the case's capture
 * folder. The case fails when the registry recorded a failure of that capture
 * or the report is missing.
 *
 * @test RAPLIntegration
 */
PERF_TEST(Profilers, RAPLIntegration) {
  if (config().profileTool != "rapl") {
    GTEST_SKIP() << "Test requires --profile rapl";
  }

  UB_PERF_GUARD(perf);
  if (const std::string WHY = refusal("rapl"); !WHY.empty()) {
    GTEST_SKIP() << "RAPL cannot measure here: " << WHY;
  }

  const std::size_t DATA_SIZE = 4096;
  auto data = test::makeTestData(DATA_SIZE);

  perf.warmup([&] {
    volatile auto result = test::sumBytes(data.data(), data.size());
    (void)result;
  });

  volatile std::uint64_t sink = 0;
  auto result = perf.throughputLoop([&] { sink = sink + test::sumBytes(data.data(), data.size()); },
                                    "rapl_test");

  EXPECT_GT(result.callsPerSecond, 100.0) << "Test should complete with RAPL profiling";

  EXPECT_LT(result.stats.cv, 0.35) << "Power measurement should not excessively impact stability";

  EXPECT_EQ(captureProblems("rapl", perf.testName(), "energy.txt"), "")
      << "RAPL's capture of this case failed";

  (void)sink;
}

/**
 * @brief callgrind attached by the guard
 *
 * Under --profile callgrind, in a process valgrind's callgrind runs from a wrap
 * started with --instr-atstart=no, the backend switches instrumentation on
 * for the measured repeats and off after them; valgrind writes the profile
 * when the process exits. Execution is 20-50x slower under valgrind; the
 * thresholds below are relaxed accordingly.
 *
 * @test CallgrindIntegration
 */
PERF_TEST(Profilers, CallgrindIntegration) {
  if (config().profileTool != "callgrind") {
    GTEST_SKIP() << "Test requires --profile callgrind";
  }

  UB_PERF_GUARD(perf);
  if (const std::string WHY = refusal("callgrind"); !WHY.empty()) {
    GTEST_SKIP() << "callgrind cannot collect here: " << WHY;
  }

  const std::size_t DATA_SIZE = 4096;
  auto data = test::makeTestData(DATA_SIZE);

  perf.warmup([&] {
    volatile auto result = test::sumBytes(data.data(), data.size());
    (void)result;
  });

  volatile std::uint64_t sink = 0;
  auto result = perf.throughputLoop([&] { sink = sink + test::sumBytes(data.data(), data.size()); },
                                    "callgrind_test");

  // Callgrind runs under valgrind which adds 20-50x overhead; use relaxed threshold
  EXPECT_GT(result.callsPerSecond, 10.0) << "Test should complete with callgrind profiling";

  EXPECT_LT(result.stats.cv, 0.50)
      << "Valgrind simulation should produce reasonably stable measurements";

  (void)sink;
}