/**
 * @file PerfListener_uTest.cpp
 * @brief Unit tests for the CSV listener's row handoff, and for the summary
 *        listener's table and the limits it states as a run's tests start.
 *
 * Notes:
 *  - A row describes what its case ran. The cases here deliberately run
 *    with a config that differs from the process-wide one.
 *  - Columns are located by header name, so column order is free to change.
 *  - A test that measures more than once checks each row against the result
 *    of its own measurement, formatted the way the writer formats it.
 */

#include "src/bench/inc/PerfListener.hpp"

#include "src/bench/inc/PerfConfig.hpp"
#include "src/bench/inc/PerfCsv.hpp"
#include "src/bench/inc/PerfGpuConfig.hpp"
#include "src/bench/inc/PerfHarness.hpp"
#include "src/bench/inc/PerfRegistry.hpp"
#include "src/bench/inc/PerfStats.hpp"
#include "src/bench/inc/Profiler.hpp"
#include "src/bench/inc/ProfilerReadiness.hpp"
#include "src/bench/inc/ProfilerRegistry.hpp"
#include "src/bench/utst/ScopedEnv.hpp"
#include "src/bench/utst/StderrCapture.hpp"

#include <gtest/gtest.h>

#include <unistd.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include <array>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using vernier::bench::buildPerfRow;
using vernier::bench::installPerfEventListener;
using vernier::bench::makePerfCaseWithProfiler;
using vernier::bench::MemoryProfile;
using vernier::bench::PerfCase;
using vernier::bench::PerfConfig;
using vernier::bench::PerfGpuConfig;
using vernier::bench::PerfRegistry;
using vernier::bench::PerfResult;
using vernier::bench::PerfRow;
using vernier::bench::PerfSummaryEntry;
using vernier::bench::printSummaryTable;
using vernier::bench::Profiler;
using vernier::bench::ProfilerRegistry;
using vernier::bench::ReadinessCause;
using vernier::bench::ReadinessContext;
using vernier::bench::ReadinessRequest;
using vernier::bench::ReadinessResult;
using vernier::bench::readinessResult;
using vernier::bench::ReadinessStage;
using vernier::bench::setGlobalPerfConfig;
using vernier::bench::Stats;
using vernier::bench::writeCsvHeader;
using vernier::bench::writeCsvRow;
using vernier::bench::detail::CsvListener;
using vernier::bench::detail::gpuConfigSingleton;
using vernier::bench::detail::SummaryListener;
using vernier::bench::test::ScopedEnv;
using vernier::bench::test::StderrCapture;

namespace {

/** @brief A number as the CSV writer formats it (the stream's default format). */
std::string csvNumber(double value) {
  std::ostringstream out;
  out << value;
  return out.str();
}

/**
 * @brief Work in proportion to @p n, kept from the optimizer by a volatile
 *        sink. Each thread has its own sink, so callers on several threads
 *        at once (contentionRun's workers) write nothing they share.
 */
void spin(int n) {
  thread_local volatile std::uint64_t sink = 0;
  for (int i = 0; i < n; ++i) {
    sink = sink + static_cast<std::uint64_t>(i);
  }
}

/** @brief Split a CSV line, keeping empty cells including a trailing one. */
std::vector<std::string> splitCsvLine(const std::string& line) {
  std::vector<std::string> out;
  std::string cell;
  for (const char C : line) {
    if (C == ',') {
      out.push_back(cell);
      cell.clear();
    } else {
      cell += C;
    }
  }
  out.push_back(cell);
  return out;
}

} // namespace

/**
 * @brief Drives a CsvListener the way GoogleTest does and reads back the row.
 *
 * The process-wide config is installed for the life of each test and
 * cleared afterwards so other suites see the default (none).
 */
class CsvListenerTest : public ::testing::Test {
protected:
  PerfConfig global_{};
  std::string path_;

  void SetUp() override {
    global_.cycles = 10000;
    global_.repeats = 10;
    global_.threads = 4;
    global_.msgBytes = 64;
    global_.console = false;
    global_.nonBlocking = false;
    global_.minLevel = "INFO";
    setGlobalPerfConfig(&global_);

    path_ = "/tmp/vernier_listener_" + std::to_string(::getpid()) + "_" +
            ::testing::UnitTest::GetInstance()->current_test_info()->name() + ".csv";
    (void)PerfRegistry::instance().take();
  }

  void TearDown() override {
    setGlobalPerfConfig(nullptr);
    (void)PerfRegistry::instance().take();
    std::remove(path_.c_str());
  }

  /** @brief Emit the pending registry row through a listener; return column -> cell. */
  std::map<std::string, std::string> emitAndRead() {
    {
      CsvListener listener(path_, /*includeProfile=*/false, /*includeGpu=*/false);
      listener.OnTestEnd(*::testing::UnitTest::GetInstance()->current_test_info());
    }
    std::ifstream in(path_);
    std::string header;
    std::string row;
    std::getline(in, header);
    if (!std::getline(in, row) || row.empty()) {
      return {};
    }
    const std::vector<std::string> names = splitCsvLine(header);
    const std::vector<std::string> cells = splitCsvLine(row);
    std::map<std::string, std::string> out;
    for (std::size_t i = 0; i < names.size() && i < cells.size(); ++i) {
      out[names[i]] = cells[i];
    }
    return out;
  }

  /** @brief Emit every pending registry row through one listener; read every row back. */
  std::vector<std::map<std::string, std::string>> emitAndReadAll(bool includeProfile = false) {
    {
      CsvListener listener(path_, includeProfile, /*includeGpu=*/false);
      listener.OnTestEnd(*::testing::UnitTest::GetInstance()->current_test_info());
    }
    return readRows();
  }

  /** @brief Every data row of the file, column -> cell, in file order. */
  std::vector<std::map<std::string, std::string>> readRows() const {
    std::ifstream in(path_);
    std::string header;
    std::getline(in, header);
    const std::vector<std::string> names = splitCsvLine(header);
    std::vector<std::map<std::string, std::string>> rows;
    std::string line;
    while (std::getline(in, line)) {
      if (line.empty()) {
        continue;
      }
      const std::vector<std::string> cells = splitCsvLine(line);
      std::map<std::string, std::string> row;
      for (std::size_t i = 0; i < names.size() && i < cells.size(); ++i) {
        row[names[i]] = cells[i];
      }
      rows.push_back(std::move(row));
    }
    return rows;
  }
};

/* ----------------------------- API Tests ----------------------------- */

/** @test Writes the case's own config columns when they differ from the process-wide config */
TEST_F(CsvListenerTest, RowKeepsCaseConfig) {
  PerfConfig caseCfg = global_;
  caseCfg.cycles = 666;
  caseCfg.repeats = 7;
  caseCfg.threads = 1;
  caseCfg.msgBytes = 256;
  caseCfg.console = true;
  caseCfg.nonBlocking = true;
  caseCfg.minLevel = "DEBUG";

  Stats stats{};
  stats.median = 1.5;
  PerfRegistry::instance().set(buildPerfRow("Listener.CaseConfig", caseCfg, /*actualWarmup=*/1,
                                            caseCfg.threads, stats, 1e6));

  const std::map<std::string, std::string> cols = emitAndRead();

  ASSERT_EQ(cols.count("test"), 1u);
  EXPECT_EQ(cols.at("test"), "Listener.CaseConfig");
  EXPECT_EQ(cols.at("cycles"), "666");
  EXPECT_EQ(cols.at("repeats"), "7");
  EXPECT_EQ(cols.at("threads"), "1");
  EXPECT_EQ(cols.at("msgBytes"), "256");
  EXPECT_EQ(cols.at("console"), "1");
  EXPECT_EQ(cols.at("nonBlocking"), "1");
  EXPECT_EQ(cols.at("minLevel"), "DEBUG");
}

/** @test Writes the cycle count a target-time case calibrated, not the process-wide cycles */
TEST_F(CsvListenerTest, RowKeepsCalibratedCycles) {
  PerfConfig caseCfg = global_;
  caseCfg.targetTimeUs = 2000;
  caseCfg.repeats = 2;
  caseCfg.threads = 1;

  volatile std::uint64_t sink = 0;
  PerfCase perf{"Listener.Calibrated", caseCfg};
  (void)perf.throughputLoop([&] { sink = sink + 1; });

  // Precondition: calibration moved the case away from the process-wide value.
  ASSERT_NE(perf.cycles(), global_.cycles);

  const std::map<std::string, std::string> cols = emitAndRead();

  ASSERT_EQ(cols.count("cycles"), 1u);
  EXPECT_EQ(cols.at("cycles"), std::to_string(perf.cycles()));
  EXPECT_EQ(cols.at("repeats"), "2");
  EXPECT_EQ(cols.at("threads"), "1");
}

/** @test Writes nothing beyond the header when no case left a row */
TEST_F(CsvListenerTest, NoRowWithoutResult) {
  const std::map<std::string, std::string> cols = emitAndRead();
  EXPECT_TRUE(cols.empty());
}

/* ----------------------------- Thread Count Tests ----------------------------- */

/**
 * @test Writes one thread for throughputLoop() and measured(), whose calls run
 *       on the calling thread, however many threads the case is configured for
 */
TEST_F(CsvListenerTest, SingleThreadRowRecordsOneThread) {
  PerfConfig caseCfg = global_;
  caseCfg.cycles = 10;
  caseCfg.repeats = 2;
  ASSERT_EQ(caseCfg.threads, 4);

  int calls = 0;
  PerfCase loop{"Listener.SingleThreadLoop", caseCfg};
  (void)loop.throughputLoop([&] { ++calls; });
  EXPECT_EQ(calls, caseCfg.cycles * caseCfg.repeats);
  std::map<std::string, std::string> cols = emitAndRead();
  ASSERT_EQ(cols.count("threads"), 1u);
  EXPECT_EQ(cols.at("threads"), "1") << "throughputLoop() row";

  calls = 0;
  PerfCase body{"Listener.SingleThreadMeasured", caseCfg};
  (void)body.measured([&] { ++calls; });
  EXPECT_EQ(calls, caseCfg.repeats);
  cols = emitAndRead();
  ASSERT_EQ(cols.count("threads"), 1u);
  EXPECT_EQ(cols.at("threads"), "1") << "measured() row";
}

/** @test Writes the number of workers contentionRun() started, each making every call */
TEST_F(CsvListenerTest, ContentionRowRecordsItsWorkers) {
  PerfConfig caseCfg = global_;
  caseCfg.cycles = 10;
  caseCfg.repeats = 2;
  ASSERT_EQ(caseCfg.threads, 4);

  std::atomic<int> calls{0};
  PerfCase perf{"Listener.Contention", caseCfg};
  (void)perf.contentionRun([&] { calls.fetch_add(1, std::memory_order_relaxed); });
  EXPECT_EQ(calls.load(), caseCfg.threads * caseCfg.cycles * caseCfg.repeats);

  const std::map<std::string, std::string> cols = emitAndRead();
  ASSERT_EQ(cols.count("threads"), 1u);
  EXPECT_EQ(cols.at("threads"), "4");
}

/* ----------------------------- Measurement Row Tests ----------------------------- */

namespace {

/**
 * @brief A profiler whose folder is its case's and, like a backend that keeps
 *        one capture per measurement, a new one for every measurement.
 */
class RowFixtureProfiler final : public Profiler {
public:
  explicit RowFixtureProfiler(std::string testName) : testName_(std::move(testName)) {}
  std::string toolName() const noexcept override { return "rows-fixture"; }
  std::string artifactDir() const noexcept override {
    return testName_ + ".capture" + std::to_string(measurements_);
  }
  void afterMeasure(const Stats& /*s*/) override { ++measurements_; }

private:
  std::string testName_;
  int measurements_{0};
};

/** @brief Registers, for one test, a backend whose request always runs. */
class RowFixtureBackend {
public:
  static constexpr const char* NAME = "rows-fixture";
  RowFixtureBackend() {
    ProfilerRegistry::instance().registerReadinessBackend(
        NAME,
        [](const ReadinessRequest&, const ReadinessContext&) {
          return readinessResult(ReadinessCause::READY, "always ready", "");
        },
        [](const PerfConfig&, const std::string& testName, const ReadinessResult&) {
          return std::unique_ptr<Profiler>(std::make_unique<RowFixtureProfiler>(testName));
        },
        "");
  }
  ~RowFixtureBackend() { ProfilerRegistry::instance().unregisterBackend(NAME); }
  RowFixtureBackend(const RowFixtureBackend&) = delete;
  RowFixtureBackend& operator=(const RowFixtureBackend&) = delete;
};

} // namespace

/** @test Writes one row per measurement of a case measured three times, each with its median */
TEST_F(CsvListenerTest, ThreeMeasurementsOfOneCaseWriteThreeRows) {
  PerfConfig caseCfg = global_;
  caseCfg.cycles = 20;
  caseCfg.repeats = 3;
  PerfCase perf{"Listener.Sweep", caseCfg};
  std::vector<std::string> medians;
  for (const int size : {64, 256, 1024}) {
    medians.push_back(
        csvNumber(perf.throughputLoop([size] { spin(size); }, std::to_string(size)).stats.median));
  }

  const std::vector<std::map<std::string, std::string>> rows = emitAndReadAll();

  const std::array<const char*, 3> names = {"Listener.Sweep/64", "Listener.Sweep/256",
                                            "Listener.Sweep/1024"};
  ASSERT_EQ(rows.size(), names.size());
  for (std::size_t i = 0; i < rows.size(); ++i) {
    EXPECT_EQ(rows[i].at("test"), names[i]);
    EXPECT_EQ(rows[i].at("wallMedian"), medians[i]) << names[i];
    EXPECT_EQ(rows[i].at("cycles"), "20") << names[i];
  }
}

/** @test Writes separately named cases of one test under their own names and config */
TEST_F(CsvListenerTest, SeparateCasesWriteTheirOwnConfig) {
  constexpr std::array<int, 3> SIZES = {64, 256, 1024};
  for (const int size : SIZES) {
    PerfConfig caseCfg = global_;
    caseCfg.msgBytes = size;
    caseCfg.cycles = size / 8;
    caseCfg.repeats = 2;
    PerfCase perf{"Listener.Size/" + std::to_string(size), caseCfg};
    (void)perf.throughputLoop([size] { spin(size); });
  }

  const std::vector<std::map<std::string, std::string>> rows = emitAndReadAll();

  ASSERT_EQ(rows.size(), SIZES.size());
  for (std::size_t i = 0; i < rows.size(); ++i) {
    EXPECT_EQ(rows[i].at("test"), "Listener.Size/" + std::to_string(SIZES[i]));
    EXPECT_EQ(rows[i].at("msgBytes"), std::to_string(SIZES[i]));
    EXPECT_EQ(rows[i].at("cycles"), std::to_string(SIZES[i] / 8));
  }
}

/** @test A second drain at the same test's end writes nothing more and leaves nothing waiting */
TEST_F(CsvListenerTest, SecondDrainWritesNothing) {
  PerfConfig caseCfg = global_;
  caseCfg.cycles = 10;
  caseCfg.repeats = 2;
  PerfCase perf{"Listener.Drained", caseCfg};
  (void)perf.throughputLoop([] { spin(8); }, "a");
  (void)perf.throughputLoop([] { spin(8); }, "b");
  {
    CsvListener listener(path_, /*includeProfile=*/false, /*includeGpu=*/false);
    listener.OnTestEnd(*::testing::UnitTest::GetInstance()->current_test_info());
    listener.OnTestEnd(*::testing::UnitTest::GetInstance()->current_test_info());
  }

  const std::vector<std::map<std::string, std::string>> rows = readRows();

  ASSERT_EQ(rows.size(), 2U);
  EXPECT_EQ(rows[0].at("test"), "Listener.Drained/a");
  EXPECT_EQ(rows[1].at("test"), "Listener.Drained/b");
  EXPECT_FALSE(PerfRegistry::instance().take().has_value());
}

/** @test A measurement whose body throws publishes no row; the completed one is written alone */
TEST_F(CsvListenerTest, MeasurementThatThrowsPublishesNothing) {
  PerfConfig caseCfg = global_;
  caseCfg.cycles = 10;
  caseCfg.repeats = 2;
  PerfCase perf{"Listener.Throws", caseCfg};
  const std::string completed =
      csvNumber(perf.throughputLoop([] { spin(8); }, "completed").stats.median);
  EXPECT_THROW(
      (void)perf.throughputLoop([] { throw std::runtime_error("measured body failed"); }, "failed"),
      std::runtime_error);

  const std::vector<std::map<std::string, std::string>> rows = emitAndReadAll();

  ASSERT_EQ(rows.size(), 1U);
  EXPECT_EQ(rows[0].at("test"), "Listener.Throws");
  EXPECT_EQ(rows[0].at("wallMedian"), completed);
}

/** @test Each row carries the profiler folder of its own case and its own measurement */
TEST_F(CsvListenerTest, ProfilerIdentityStaysWithItsMeasurement) {
  const RowFixtureBackend backend;
  PerfConfig caseCfg = global_;
  caseCfg.cycles = 10;
  caseCfg.repeats = 2;
  caseCfg.profileTool = RowFixtureBackend::NAME;
  PerfCase first = makePerfCaseWithProfiler("Listener.ProfiledA", caseCfg);
  PerfCase second = makePerfCaseWithProfiler("Listener.ProfiledB", caseCfg);

  (void)first.throughputLoop([] { spin(8); }, "one");
  (void)second.throughputLoop([] { spin(8); }, "only");
  (void)first.throughputLoop([] { spin(8); }, "two");

  const std::vector<std::map<std::string, std::string>> rows =
      emitAndReadAll(/*includeProfile=*/true);

  ASSERT_EQ(rows.size(), 3U);
  EXPECT_EQ(rows[0].at("test"), "Listener.ProfiledA/one");
  EXPECT_EQ(rows[0].at("profileDir"), "Listener.ProfiledA.capture1");
  EXPECT_EQ(rows[1].at("test"), "Listener.ProfiledB");
  EXPECT_EQ(rows[1].at("profileDir"), "Listener.ProfiledB.capture1");
  EXPECT_EQ(rows[2].at("test"), "Listener.ProfiledA/two");
  EXPECT_EQ(rows[2].at("profileDir"), "Listener.ProfiledA.capture2");
  for (const auto& row : rows) {
    EXPECT_EQ(row.at("profileTool"), "rows-fixture") << row.at("test");
  }
}

/* ----------------------------- Summary Table Tests ----------------------------- */

namespace {

/** @brief The table printSummaryTable() prints for @p entries and @p tests. */
std::string summaryTable(const std::vector<PerfSummaryEntry>& entries, std::size_t tests) {
  ::testing::internal::CaptureStdout();
  printSummaryTable(entries, tests);
  std::fflush(stdout);
  return ::testing::internal::GetCapturedStdout();
}

/** @brief The last line of @p text, without its line break. */
std::string lastLine(const std::string& text) {
  const std::string body = text.substr(0, text.find_last_not_of('\n') + 1);
  return body.substr(body.find_last_of('\n') + 1);
}

PerfSummaryEntry summaryEntry(const std::string& name, bool stable) {
  return PerfSummaryEntry{name, 1.5, stable ? 0.01 : 0.4, 1e6, stable, 0.05};
}

} // namespace

/** @test Keeps the footer of one row per test byte for byte */
TEST(PrintSummaryTableTest, FooterIsUnchangedWhenEachTestPublishedOneRow) {
  const std::vector<PerfSummaryEntry> entries = {summaryEntry("Suite.First", true),
                                                 summaryEntry("Suite.Second", false)};

  const std::string table = summaryTable(entries, 2);

  EXPECT_EQ(lastLine(table), "2 tests | 1 stable | 1 unstable");
  EXPECT_EQ(table, summaryTable(entries, 0)) << "a caller that passes no test count";
}

/** @test Names rows and tests when a test published more than one row */
TEST(PrintSummaryTableTest, FooterNamesRowsAndTestsWhenATestPublishedSeveral) {
  const std::vector<PerfSummaryEntry> entries = {
      summaryEntry("Suite.Sweep/64", true), summaryEntry("Suite.Sweep/256", true),
      summaryEntry("Suite.Sweep/1024", false), summaryEntry("Suite.Other", true),
      summaryEntry("Suite.Last", true)};

  EXPECT_EQ(lastLine(summaryTable(entries, 3)), "5 rows from 3 tests | 4 stable | 1 unstable");
  EXPECT_EQ(lastLine(summaryTable(entries, 1)), "5 rows from 1 test | 4 stable | 1 unstable");
}

/** @test A row the harness did not time shows no numbers, and the footer counts it */
TEST(PrintSummaryTableTest, UntimedRowShowsNoNumbersAndIsCounted) {
  PerfSummaryEntry untimed = summaryEntry("Saxpy.G1", true);
  untimed.timed = false;
  const std::vector<PerfSummaryEntry> entries = {summaryEntry("Saxpy.CpuBaseline", true), untimed};

  const std::string TABLE = summaryTable(entries, 2);

  EXPECT_NE(TABLE.find("\nSaxpy.G1                      -       -           -  NOT TIMED\n"),
            std::string::npos)
      << TABLE;
  EXPECT_EQ(lastLine(TABLE), "2 tests | 1 stable | 0 unstable | 1 not timed");
}

/* ----------------------------- Limits a Run Asks For ----------------------------- */

/**
 * @test As the tests start, the summary listener states each limit the GPU
 *       settings ask for, and no other: a run whose tests passed ends with
 *       status 4 and names each one no measurement settled, whatever the
 *       settings are by then
 */
TEST(SummaryListenerTest, StatesTheLimitsTheSettingsAskFor) {
  ProfilerRegistry& run = ProfilerRegistry::instance();
  PerfGpuConfig& settings = gpuConfigSingleton();
  const PerfGpuConfig SAVED = settings;
  const auto ENDED_ASKING = [&](bool speedup, bool overhead) {
    run.resetFailures();
    settings.checkSpeedup = speedup;
    settings.checkTransferOverhead = overhead;
    SummaryListener(/*takeRows=*/false).OnTestProgramStart(*::testing::UnitTest::GetInstance());
    settings = SAVED;
    StderrCapture capture;
    const int STATUS = run.finishRun(PerfConfig{}, /*testStatus=*/0, /*testsRun=*/1);
    for (const auto& failure : run.failures()) {
      EXPECT_EQ(failure.result.stage, ReadinessStage::LIMIT) << failure.backend;
    }
    run.resetFailures();
    return std::to_string(STATUS) + capture.text();
  };
  const std::string FAILED = "4\n[profile] a profile failed or a limit was not checked; the run "
                             "exits with status 4:\n";
  const std::string SPEEDUP =
      "[profile]   min-speedup: missing: a GPU measurement, so no speedup was checked\n";
  const std::string OVERHEAD = "[profile]   max-transfer-overhead: missing: a GPU measurement, so "
                               "no transfer overhead was checked\n";
  EXPECT_EQ(ENDED_ASKING(false, false), "0");
  EXPECT_EQ(ENDED_ASKING(true, false), FAILED + SPEEDUP + "\n");
  EXPECT_EQ(ENDED_ASKING(false, true), FAILED + OVERHEAD + "\n");
  EXPECT_EQ(ENDED_ASKING(true, true), FAILED + SPEEDUP + OVERHEAD + "\n");
}

/* ----------------------------- Under Nsight Compute ----------------------------- */

namespace {

/** @brief Clears the variables that name an Nsight session, for a scope. */
struct NoNsightSession {
  ScopedEnv wrap{"VERNIER_EXTERNAL_WRAP", nullptr};
  ScopedEnv nsysSession{"NSYS_PROFILING_SESSION_ID", nullptr};
  ScopedEnv ncuSession{"NV_NSIGHT_INJECTION_PORT_BASE", nullptr};
};

/** @brief The timing cells a run under Nsight Compute leaves empty in every row. */
constexpr std::array<const char*, 12> TIMING_COLUMNS = {
    "wallMedian", "wallP10",  "wallP90",    "wallP99", "wallP999",       "wallMin",
    "wallMax",    "wallMean", "wallStddev", "wallCV",  "callsPerSecond", "stable"};

/** @brief Why a run under Nsight Compute times nothing, as it says once on stderr. */
constexpr const char* NOT_TIMED_STATEMENT =
    "[bench] Nsight Compute (ncu) profiles this process, and its instrumentation adds to what "
    "host timers and CUDA events measure, so no measurement is timed: every row's wallMedian, "
    "wallP10, wallP90, wallP99, wallP999, wallMin, wallMax, wallMean, wallStddev, wallCV, "
    "callsPerSecond and stable cells stay empty, and so do a GPU row's kernelTimeUs, "
    "transferTimeUs, speedupVsCpu, memBandwidthGBs, multiGpuEfficiency and p2pBandwidthGBs. "
    "ncu's own measurements are in its report.\n";

} // namespace

/**
 * @test Under Nsight Compute, bench run's ncu route or an ncu wrap typed by
 *       hand, a case's rows leave their timing cells empty, whichever way it
 *       measures, its console lines say it is not timed and the end-of-run
 *       table shows NOT TIMED; under Nsight Systems the rows are timed. A CPU
 *       case may launch GPU work, which ncu slows as it slows a GPU case.
 */
TEST_F(CsvListenerTest, NsightComputeLeavesACasesTimingCellsEmpty) {
  PerfConfig caseCfg = global_;
  caseCfg.cycles = 10;
  caseCfg.repeats = 2;
  const struct {
    const char* name;
    const char* value;
    bool timed;
  } SESSIONS[] = {{"VERNIER_EXTERNAL_WRAP", "ncu", false},
                  {"NV_NSIGHT_INJECTION_PORT_BASE", "49152", false},
                  {"NSYS_PROFILING_SESSION_ID", "1017521", true}};
  const std::array<std::string, 3> TESTS = {"Listener.SessionLoop", "Listener.SessionMeasured",
                                            "Listener.SessionContention"};
  for (const auto& session : SESSIONS) {
    const NoNsightSession CLEARED;
    const ScopedEnv SET(session.name, session.value);
    const std::string WHAT = std::string(session.name) + "=" + session.value;
    const std::size_t PUBLISHED = PerfRegistry::instance().summary().size();

    ::testing::internal::CaptureStdout();
    PerfCase loop{TESTS[0], caseCfg};
    (void)loop.throughputLoop([] { spin(10); });
    PerfCase body{TESTS[1], caseCfg};
    (void)body.measured([&] { spin(10 * caseCfg.cycles); });
    PerfCase workers{TESTS[2], caseCfg};
    (void)workers.contentionRun([] { spin(10); });
    const std::string PRINTED = ::testing::internal::GetCapturedStdout();

    const std::vector<std::map<std::string, std::string>> ROWS = emitAndReadAll();
    ASSERT_EQ(ROWS.size(), 3U) << WHAT;
    for (const auto& row : ROWS) {
      for (const char* COLUMN : TIMING_COLUMNS) {
        EXPECT_EQ(row.at(COLUMN).empty(), !session.timed)
            << WHAT << ": " << row.at("test") << " " << COLUMN;
      }
      EXPECT_EQ(row.at("cycles"), "10") << WHAT << ": " << row.at("test");
      EXPECT_FALSE(row.at("cvThreshold").empty()) << WHAT << ": " << row.at("test");
    }
    for (const std::string& TEST : TESTS) {
      const std::string NOT_TIMED =
          "[" + TEST + "]  not timed: Nsight Compute (ncu) profiles this process\n";
      EXPECT_EQ(PRINTED.find(NOT_TIMED) == std::string::npos, session.timed)
          << WHAT << ", stdout said:\n"
          << PRINTED;
    }
    EXPECT_EQ(PRINTED.find(" us/call ") != std::string::npos, session.timed) << WHAT;

    const std::vector<PerfSummaryEntry>& SUMMARY = PerfRegistry::instance().summary();
    ASSERT_EQ(SUMMARY.size(), PUBLISHED + 3) << WHAT;
    const std::string TABLE =
        summaryTable(std::vector<PerfSummaryEntry>(SUMMARY.begin() + PUBLISHED, SUMMARY.end()), 3);
    EXPECT_EQ(TABLE.find("NOT TIMED") == std::string::npos, session.timed) << WHAT << "\n" << TABLE;
    if (!session.timed) {
      EXPECT_EQ(lastLine(TABLE), "3 tests | 0 stable | 0 unstable | 3 not timed") << TABLE;
    }
  }
}

/**
 * @test The memory-profile throughput loop, through each public overload,
 *       prints its bandwidth, efficiency and hint from the timing only where
 *       the run is timed: under Nsight Compute none of them, the result it
 *       returns holding its numbers; without a session and under Nsight
 *       Systems all of them.
 */
TEST_F(CsvListenerTest, NsightComputeLeavesTheMemoryBandwidthUnprinted) {
  PerfConfig caseCfg = global_;
  caseCfg.cycles = 10;
  caseCfg.repeats = 2;
  const struct {
    const char* name;
    const char* value;
    bool timed;
  } SESSIONS[] = {{nullptr, nullptr, true},
                  {"NSYS_PROFILING_SESSION_ID", "1017521", true},
                  {"VERNIER_EXTERNAL_WRAP", "ncu", false},
                  {"NV_NSIGHT_INJECTION_PORT_BASE", "49152", false}};
  // Few bytes against microseconds a call: the bandwidth is far below the
  // estimated peak, so the timed run always prints the low-utilization hint.
  const std::function<PerfResult(PerfCase&)> OVERLOADS[] = {
      [](PerfCase& perf) {
        return perf.throughputLoop([] { spin(2000); }, "profile", MemoryProfile{32, 16, 0});
      },
      [](PerfCase& perf) {
        return perf.throughputLoop([] { spin(2000); }, "read", std::size_t{32});
      },
      [](PerfCase& perf) {
        return perf.throughputLoop([] { spin(2000); }, "read_write", std::size_t{32},
                                   std::size_t{16});
      }};
  for (const auto& session : SESSIONS) {
    const NoNsightSession CLEARED;
    std::optional<ScopedEnv> set;
    if (session.name != nullptr) {
      set.emplace(session.name, session.value);
    }
    const std::string WHAT = session.name != nullptr
                                 ? std::string(session.name) + "=" + session.value
                                 : std::string("no session");
    for (const auto& run : OVERLOADS) {
      PerfCase perf{"Listener.MemoryProfile", caseCfg};
      ::testing::internal::CaptureStdout();
      const PerfResult RESULT = run(perf);
      const std::string PRINTED = ::testing::internal::GetCapturedStdout();
      (void)PerfRegistry::instance().take();
      for (const char* FIGURE : {"  Memory bandwidth: ", "  Estimated efficiency: ", "  Hint: "}) {
        EXPECT_EQ(PRINTED.find(FIGURE) != std::string::npos, session.timed)
            << WHAT << ": " << FIGURE << " in:\n"
            << PRINTED;
      }
      ASSERT_TRUE(RESULT.memoryProfile.has_value()) << WHAT;
      EXPECT_EQ(RESULT.memoryProfile->bytesRead, 32U) << WHAT;
      EXPECT_GT(RESULT.stats.median, 0.0) << WHAT;
    }
  }
}

namespace {

/**
 * @brief In a process of its own: three case rows under Nsight Compute, and
 *        how often the run said why their cells stay empty; exits 0.
 */
[[noreturn]] void reportNotTimedStatements(const PerfConfig& cfg) {
  std::string captured;
  {
    vernier::bench::test::StderrCapture capture;
    for (int i = 0; i < 3; ++i) {
      PerfCase perf{"Listener.NotTimedStatement" + std::to_string(i), cfg};
      ::testing::internal::CaptureStdout();
      (void)perf.throughputLoop([] { spin(10); });
      (void)::testing::internal::GetCapturedStdout();
      (void)PerfRegistry::instance().take();
    }
    captured = capture.text();
  }
  std::size_t statements = 0;
  const std::string STATEMENT = NOT_TIMED_STATEMENT;
  for (std::size_t at = captured.find(STATEMENT); at != std::string::npos;
       at = captured.find(STATEMENT, at + 1)) {
    ++statements;
  }
  std::fprintf(stderr, "not-timed statements=%zu\n", statements);
  std::exit(0);
}

} // namespace

/** @test Why the cells stay empty under Nsight Compute is said once per process */
TEST(NsightComputeDeathTest, ACaseStatesWhyItIsNotTimedOncePerProcess) {
  const NoNsightSession CLEARED;
  const ScopedEnv NCU("VERNIER_EXTERNAL_WRAP", "ncu");
  PerfConfig cfg{};
  cfg.cycles = 10;
  cfg.repeats = 2;
  const std::string SAVED_STYLE = GTEST_FLAG_GET(death_test_style);
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(reportNotTimedStatements(cfg), ::testing::ExitedWithCode(0),
              "not-timed statements=1");
  GTEST_FLAG_SET(death_test_style, SAVED_STYLE);
}

/* ----------------------------- Row Width Tests ----------------------------- */

/**
 * @brief Writes several rows of different kinds into one GPU CSV and reads
 *        every cell back by header name.
 *
 * A GPU binary's file holds both kinds of row: the GPU harness's own rows and
 * the plain CPU rows of a baseline case in the same binary. Whether a row
 * carries profile metadata is decided per row, while the header is written
 * once for the whole file.
 */
class GpuCsvListenerTest : public ::testing::Test {
protected:
  std::string path_;

  void SetUp() override {
    path_ = "/tmp/vernier_gpu_listener_" + std::to_string(::getpid()) + "_" +
            ::testing::UnitTest::GetInstance()->current_test_info()->name() + ".csv";
    (void)PerfRegistry::instance().take();
  }

  void TearDown() override {
    (void)PerfRegistry::instance().take();
    std::remove(path_.c_str());
  }

  /** @brief A row as the CPU harness leaves it: no GPU cells, no profile metadata. */
  static PerfRow cpuRow() {
    PerfRow row;
    row.testName = "GpuSuite.CpuBaseline";
    row.cycles = 1000;
    row.repeats = 10;
    row.warmup = 1;
    row.threads = 1;
    row.msgBytes = 64;
    row.minLevel = "INFO";
    row.stats.median = 166.0;
    row.stats.cv = 0.02;
    row.callsPerSecond = 6024.0;
    row.timestamp = "2026-09-20T12:00:00Z";
    row.gitHash = "0123abc";
    row.hostname = "rig-host";
    row.platform = "aarch64";
    row.stable = true;
    row.cvThreshold = 0.10;
    return row;
  }

  /** @brief A row as the GPU harness leaves it: GPU cells, no profile metadata. */
  static PerfRow gpuRow() {
    PerfRow row = cpuRow();
    row.testName = "GpuSuite.GpuKernelOnly";
    row.stats.median = 21.18;
    row.callsPerSecond = 47214.0;
    row.gpuModel = "Test Device";
    row.computeCapability = "11.0";
    row.kernelTimeUs = 21.18;
    row.transferTimeUs = 0.0;
    row.h2dBytes = 0U;
    row.d2hBytes = 0U;
    row.memBandwidthGBs = 0.0;
    row.occupancy = 0.667;
    row.smClockMHz = 1400;
    row.throttling = false;
    row.deviceId = 0;
    row.deviceCount = 1;
    return row;
  }

  struct Csv {
    std::vector<std::string> names;
    std::vector<std::vector<std::string>> rows;

    /** @brief Cell of row @p r under column @p name; "<no such column>" if absent. */
    [[nodiscard]] std::string at(std::size_t r, const std::string& name) const {
      for (std::size_t i = 0; i < names.size(); ++i) {
        if (names[i] == name) {
          return (i < rows[r].size()) ? rows[r][i] : std::string("<short row>");
        }
      }
      return "<no such column>";
    }
  };

  /** @brief Emit @p rows through one listener and read the file back. */
  Csv emit(bool includeProfile, const std::vector<PerfRow>& rows, bool includeGpu = true) {
    {
      CsvListener listener(path_, includeProfile, includeGpu);
      for (const auto& row : rows) {
        PerfRegistry::instance().set(row);
        listener.OnTestEnd(*::testing::UnitTest::GetInstance()->current_test_info());
      }
    }

    Csv out;
    std::ifstream in(path_);
    std::string line;
    if (std::getline(in, line)) {
      out.names = splitCsvLine(line);
    }
    while (std::getline(in, line)) {
      out.rows.push_back(splitCsvLine(line));
    }
    return out;
  }
};

/** @test Under a profile, a GPU row and a CPU row both fill the header's columns */
TEST_F(GpuCsvListenerTest, ProfiledFileRowsMatchHeaderColumns) {
  const Csv CSV = emit(/*includeProfile=*/true, {gpuRow(), cpuRow()});

  ASSERT_EQ(CSV.rows.size(), 2U);
  EXPECT_EQ(CSV.rows[0].size(), CSV.names.size());
  EXPECT_EQ(CSV.rows[1].size(), CSV.names.size());

  // The GPU row carries no profile metadata of its own: those two cells are
  // empty, and every later value still stands under its own header.
  EXPECT_EQ(CSV.at(0, "test"), "GpuSuite.GpuKernelOnly");
  EXPECT_EQ(CSV.at(0, "profileTool"), "");
  EXPECT_EQ(CSV.at(0, "profileDir"), "");
  EXPECT_EQ(CSV.at(0, "timestamp"), "2026-09-20T12:00:00Z");
  EXPECT_EQ(CSV.at(0, "hostname"), "rig-host");
  EXPECT_EQ(CSV.at(0, "gpuModel"), "Test Device");
  EXPECT_EQ(CSV.at(0, "computeCapability"), "11.0");
  EXPECT_EQ(CSV.at(0, "deviceId"), "0");
  EXPECT_EQ(CSV.at(0, "deviceCount"), "1");
  EXPECT_EQ(CSV.at(0, "umThrashing"), "");

  // The CPU row has no GPU values: its metadata still sits under the metadata
  // headers, and the GPU cells are empty rather than absent.
  EXPECT_EQ(CSV.at(1, "test"), "GpuSuite.CpuBaseline");
  EXPECT_EQ(CSV.at(1, "timestamp"), "2026-09-20T12:00:00Z");
  EXPECT_EQ(CSV.at(1, "gitHash"), "0123abc");
  EXPECT_EQ(CSV.at(1, "platform"), "aarch64");
  EXPECT_EQ(CSV.at(1, "gpuModel"), "");
  EXPECT_EQ(CSV.at(1, "kernelTimeUs"), "");
  EXPECT_EQ(CSV.at(1, "deviceCount"), "");
}

/**
 * @test A GPU row the harness did not time (under Nsight Compute) leaves its
 * wall*, callsPerSecond and stable cells empty and keeps every other cell
 * under its own header; a timed row beside it keeps its timing
 */
TEST_F(GpuCsvListenerTest, UntimedRowLeavesItsTimingCellsEmpty) {
  PerfRow untimed = gpuRow();
  untimed.timed = false;
  untimed.kernelTimeUs.reset();
  untimed.transferTimeUs.reset();
  untimed.memBandwidthGBs.reset();
  const Csv CSV = emit(/*includeProfile=*/true, {untimed, cpuRow()});

  ASSERT_EQ(CSV.rows.size(), 2U);
  EXPECT_EQ(CSV.rows[0].size(), CSV.names.size());
  for (const char* COLUMN : {"wallMedian", "wallP10", "wallP90", "wallP99", "wallP999", "wallMin",
                             "wallMax", "wallMean", "wallStddev", "wallCV", "callsPerSecond",
                             "stable", "kernelTimeUs", "transferTimeUs", "memBandwidthGBs"}) {
    EXPECT_EQ(CSV.at(0, COLUMN), "") << COLUMN;
  }
  EXPECT_EQ(CSV.at(0, "test"), "GpuSuite.GpuKernelOnly");
  EXPECT_EQ(CSV.at(0, "cycles"), "1000");
  EXPECT_EQ(CSV.at(0, "cvThreshold"), "0.1");
  EXPECT_EQ(CSV.at(0, "gpuModel"), "Test Device");
  EXPECT_EQ(CSV.at(0, "occupancy"), "0.667000");
  EXPECT_EQ(CSV.at(0, "smClockMHz"), "1400");
  EXPECT_EQ(CSV.at(0, "deviceCount"), "1");
  EXPECT_EQ(CSV.at(1, "wallMedian"), "166");
  EXPECT_EQ(CSV.at(1, "callsPerSecond"), "6024");
  EXPECT_EQ(CSV.at(1, "stable"), "1");
  // The end-of-run table's entries, published with the rows, say the same.
  const std::vector<PerfSummaryEntry>& SUMMARY = PerfRegistry::instance().summary();
  ASSERT_GE(SUMMARY.size(), 2U);
  EXPECT_FALSE(SUMMARY[SUMMARY.size() - 2].timed);
  EXPECT_TRUE(SUMMARY.back().timed);
}

/** @test Without a profile, a GPU row and a CPU row both fill the header's columns */
TEST_F(GpuCsvListenerTest, UnprofiledFileRowsMatchHeaderColumns) {
  const Csv CSV = emit(/*includeProfile=*/false, {gpuRow(), cpuRow()});

  ASSERT_EQ(CSV.rows.size(), 2U);
  EXPECT_EQ(CSV.rows[0].size(), CSV.names.size());
  EXPECT_EQ(CSV.rows[1].size(), CSV.names.size());

  // No profile columns exist at all in this file.
  EXPECT_EQ(CSV.at(0, "profileTool"), "<no such column>");

  EXPECT_EQ(CSV.at(0, "timestamp"), "2026-09-20T12:00:00Z");
  EXPECT_EQ(CSV.at(0, "gpuModel"), "Test Device");
  EXPECT_EQ(CSV.at(0, "occupancy"), "0.667000");
  EXPECT_EQ(CSV.at(1, "hostname"), "rig-host");
  EXPECT_EQ(CSV.at(1, "gpuModel"), "");
  EXPECT_EQ(CSV.at(1, "umThrashing"), "");
}

/** @test In a CPU file with profile columns, a row without profile metadata fills them too */
TEST_F(GpuCsvListenerTest, CpuFileRowWithoutProfileMetadataKeepsItsWidth) {
  PerfRow profiled = cpuRow();
  profiled.testName = "CpuSuite.Profiled";
  profiled.profileTool = "callgrind";
  profiled.profileDir = "./CpuSuite.Profiled.callgrind";

  const Csv CSV = emit(/*includeProfile=*/true, {cpuRow(), profiled}, /*includeGpu=*/false);

  // 22 result columns + 2 profile + 4 metadata.
  ASSERT_EQ(CSV.rows.size(), 2U);
  EXPECT_EQ(CSV.names.size(), 28U);
  EXPECT_EQ(CSV.rows[0].size(), CSV.names.size());
  EXPECT_EQ(CSV.rows[1].size(), CSV.names.size());

  EXPECT_EQ(CSV.at(0, "test"), "GpuSuite.CpuBaseline");
  EXPECT_EQ(CSV.at(0, "profileTool"), "");
  EXPECT_EQ(CSV.at(0, "profileDir"), "");
  EXPECT_EQ(CSV.at(0, "timestamp"), "2026-09-20T12:00:00Z");
  EXPECT_EQ(CSV.at(0, "platform"), "aarch64");

  EXPECT_EQ(CSV.at(1, "profileTool"), "callgrind");
  EXPECT_EQ(CSV.at(1, "profileDir"), "./CpuSuite.Profiled.callgrind");
  EXPECT_EQ(CSV.at(1, "hostname"), "rig-host");
}

/** @test A row that does carry profile metadata keeps it under its own headers */
TEST_F(GpuCsvListenerTest, ProfileMetadataStaysUnderItsHeaders) {
  PerfRow row = gpuRow();
  row.profileTool = "nsight";
  row.profileDir = "/tmp/bench-out/GpuSuite.GpuKernelOnly.nsight";

  const Csv CSV = emit(/*includeProfile=*/true, {row});

  ASSERT_EQ(CSV.rows.size(), 1U);
  EXPECT_EQ(CSV.rows[0].size(), CSV.names.size());
  EXPECT_EQ(CSV.at(0, "profileTool"), "nsight");
  EXPECT_EQ(CSV.at(0, "profileDir"), "/tmp/bench-out/GpuSuite.GpuKernelOnly.nsight");
  EXPECT_EQ(CSV.at(0, "gpuModel"), "Test Device");
}

/* ----------------------------- Unwritable --csv ----------------------------- */

/** @test Opens a writable path, with no error, and writes the header there */
TEST_F(CsvListenerTest, OpensAWritablePathWithItsHeader) {
  {
    const CsvListener LISTENER(path_, /*includeProfile=*/false, /*includeGpu=*/false);
    EXPECT_TRUE(LISTENER.isOpen());
    EXPECT_EQ(LISTENER.openError(), 0);
  }
  std::ifstream in(path_);
  std::string header;
  ASSERT_TRUE(std::getline(in, header));
  EXPECT_EQ(header.rfind("test,", 0), 0U) << header;
}

namespace {

namespace fs = std::filesystem;

/// A directory under the temp directory that no test creates.
const char* const MISSING_DIR = "vernier_listener_csv_no_such_dir";

/**
 * @brief Installs the listeners for --csv @p path as PERF_MAIN does, then
 *        writes "installed" to stderr, removes what the install created and
 *        exits 0: the outcome of a run that goes on to its tests.
 */
[[noreturn]] void installThenExit(const std::string& path) {
  PerfConfig cfg{};
  cfg.csv = path;
  installPerfEventListener(cfg);
  std::fprintf(stderr, "installed\n");
  std::remove(path.c_str());
  std::exit(0);
}

} // namespace

/**
 * @brief Each test installs the listeners in a fresh process ("threadsafe"
 *        re-executes the test binary), so this process keeps its own.
 */
class CsvOpenFailureDeathTest : public ::testing::Test {
protected:
  std::string savedStyle_;

  void SetUp() override {
    savedStyle_ = GTEST_FLAG_GET(death_test_style);
    GTEST_FLAG_SET(death_test_style, "threadsafe");
  }

  void TearDown() override { GTEST_FLAG_SET(death_test_style, savedStyle_); }
};

/** @test A --csv into a missing directory stops the run with status 2, naming the path and why */
TEST_F(CsvOpenFailureDeathTest, AMissingDirectoryStopsTheRun) {
  const fs::path DIR = fs::temp_directory_path() / MISSING_DIR;
  ASSERT_FALSE(fs::exists(DIR)) << DIR;
  EXPECT_EXIT(installThenExit((DIR / "rows.csv").string()), ::testing::ExitedWithCode(2),
              "\\[csv\\] cannot write --csv '.*/vernier_listener_csv_no_such_dir/rows\\.csv': "
              "No such file or directory");
}

/** @test A --csv naming a directory stops the run with status 2 */
TEST_F(CsvOpenFailureDeathTest, ADirectoryAsThePathStopsTheRun) {
  EXPECT_EXIT(installThenExit(fs::temp_directory_path().string()), ::testing::ExitedWithCode(2),
              "\\[csv\\] cannot write --csv '.*': Is a directory");
}

/** @test An empty --csv path stops the run with status 2 */
TEST_F(CsvOpenFailureDeathTest, AnEmptyPathStopsTheRun) {
  EXPECT_EXIT(installThenExit(""), ::testing::ExitedWithCode(2),
              "\\[csv\\] cannot write --csv '': No such file or directory");
}

/** @test A writable --csv path installs the listener and the run goes on */
TEST_F(CsvOpenFailureDeathTest, AWritablePathGoesOn) {
  const std::string PATH =
      (fs::temp_directory_path() / ("vernier_listener_csv_" + std::to_string(::getpid()) + ".csv"))
          .string();
  EXPECT_EXIT(installThenExit(PATH), ::testing::ExitedWithCode(0), "installed");
}

/**
 * @test A listener whose file did not open keeps the open's error, which the
 *       run names before it stops (AMissingDirectoryStopsTheRun, the same
 *       directory), and still takes its test's rows: the next test's file
 *       holds that test's row once and none of them
 */
TEST_F(CsvListenerTest, AFailedOpenStillTakesItsTestsRows) {
  const fs::path DIR = fs::temp_directory_path() / MISSING_DIR;
  ASSERT_FALSE(fs::exists(DIR)) << DIR;
  PerfConfig caseCfg = global_;
  caseCfg.cycles = 10;
  caseCfg.repeats = 2;
  PerfCase unwritten{"Listener.Unwritten", caseCfg};
  (void)unwritten.throughputLoop([] { spin(8); }, "a");
  (void)unwritten.throughputLoop([] { spin(8); }, "b");
  {
    CsvListener listener((DIR / "rows.csv").string(), /*includeProfile=*/false,
                         /*includeGpu=*/false);
    EXPECT_FALSE(listener.isOpen());
    EXPECT_EQ(listener.openError(), ENOENT);
    listener.OnTestEnd(*::testing::UnitTest::GetInstance()->current_test_info());
  }

  PerfCase next{"Listener.Next", caseCfg};
  (void)next.throughputLoop([] { spin(8); });
  const std::vector<std::map<std::string, std::string>> rows = emitAndReadAll();

  ASSERT_EQ(rows.size(), 1U) << "a row of the test whose file did not open reached the next test";
  EXPECT_EQ(rows[0].at("test"), "Listener.Next");
}

/* ----------------------------- A run that ends early ----------------------------- */

namespace {

/**
 * @brief The file a death test's child writes: named by the test and by @p pid,
 *        the parent's process id, which the child reads as getppid() and the
 *        parent as getpid().
 */
std::string rowsPathOf(::pid_t pid) {
  return (fs::temp_directory_path() /
          ("vernier_listener_early_end_" + std::to_string(pid) + "_" +
           ::testing::UnitTest::GetInstance()->current_test_info()->name() + ".csv"))
      .string();
}

/// Every byte of the file at @p path; empty when it is empty or missing.
std::string fileBytes(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  std::ostringstream out;
  out << in.rdbuf();
  return out.str();
}

/** @brief The row the test that a run ends after publishes. */
PerfRow earlyEndRow() {
  PerfRow row;
  row.testName = "Listener.EndsEarly";
  row.cycles = 7;
  row.repeats = 3;
  return row;
}

/**
 * @brief Opens a listener on @p path; when @p endATest, publishes
 *        earlyEndRow() and ends the test as GoogleTest does; then ends the
 *        process with _exit(2), as the watchdog's timeout does: no destructor
 *        and no stream flush runs, as under a kill or a crash.
 */
[[noreturn]] void listenThenExit(const std::string& path, bool endATest) {
  CsvListener listener(path, /*includeProfile=*/false, /*includeGpu=*/false);
  if (endATest) {
    PerfRegistry::instance().set(earlyEndRow());
    listener.OnTestEnd(*::testing::UnitTest::GetInstance()->current_test_info());
  }
  ::_exit(2);
}

/**
 * @brief What listenThenExit()'s listener writes, header and row whole: its
 *        header, then, when @p endATest, earlyEndRow()'s row.
 */
std::string listenedBytes(bool endATest) {
  std::ostringstream out;
  writeCsvHeader(out, /*includeProfile=*/false, /*includeMetadata=*/true, /*includeGpu=*/false);
  if (endATest) {
    writeCsvRow(out, earlyEndRow(), /*includeProfile=*/false, /*includeMetadata=*/true,
                /*includeGpu=*/false);
  }
  return out.str();
}

} // namespace

/**
 * @brief Each test's child ("threadsafe" re-executes the test binary) writes
 *        through a listener and ends with _exit(2); the parent reads what
 *        reached the file.
 */
class CsvListenerDeathTest : public ::testing::Test {
protected:
  std::string savedStyle_;
  std::string path_;

  void SetUp() override {
    savedStyle_ = GTEST_FLAG_GET(death_test_style);
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    path_ = rowsPathOf(::getpid());
  }

  void TearDown() override {
    GTEST_FLAG_SET(death_test_style, savedStyle_);
    std::remove(path_.c_str());
  }
};

/**
 * @test The header reaches the file when the listener opens it: a run that
 *       ends in its first test leaves it whole
 */
TEST_F(CsvListenerDeathTest, HeaderSurvivesExit) {
  EXPECT_EXIT(listenThenExit(rowsPathOf(::getppid()), /*endATest=*/false),
              ::testing::ExitedWithCode(2), "");

  EXPECT_EQ(fileBytes(path_), listenedBytes(/*endATest=*/false))
      << path_ << ": the header stayed in the stream's buffer, or is not whole";
}

/**
 * @test A test's rows reach the file at the test's end: a run that ends
 *       after it keeps them whole
 */
TEST_F(CsvListenerDeathTest, CompletedRowsSurviveExit) {
  EXPECT_EXIT(listenThenExit(rowsPathOf(::getppid()), /*endATest=*/true),
              ::testing::ExitedWithCode(2), "");

  EXPECT_EQ(fileBytes(path_), listenedBytes(/*endATest=*/true))
      << path_ << ": the rows stayed in the stream's buffer, or are not whole";
}
