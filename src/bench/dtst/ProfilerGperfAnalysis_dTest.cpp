/**
 * @file ProfilerGperfAnalysis_dTest.cpp
 * @brief Component test for gperf's --profile-analyze report through the
 * real google-pprof: a case measured through the benchmark's own harness, its
 * capture symbolized twice.
 *
 * Skips where gperftools' CPU profiling is not compiled in or google-pprof is
 * not on PATH.
 */

#include "src/bench/inc/PerfConfig.hpp"
#include "src/bench/inc/PerfHarness.hpp"
#include "src/bench/inc/Profiler.hpp"
#include "src/bench/inc/ProfilerGperf.hpp"
#include "src/bench/inc/ProfilerReadiness.hpp"
#include "src/bench/inc/ProfilerRegistry.hpp"
#include "src/bench/utst/ReadinessFixtures.hpp"
#include "src/bench/utst/StderrCapture.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <sstream>
#include <string>
#include <vector>

using vernier::bench::PerfCase;
using vernier::bench::PerfConfig;
using vernier::bench::ProfilerRegistry;
using vernier::bench::ReadinessContext;
using vernier::bench::resolveExecutable;
using vernier::bench::test::FakeToolDir;
using vernier::bench::test::StderrCapture;

namespace {

/** @brief Half of @p i, out of line, so the measured code has a frame below it. */
[[gnu::noinline]] double halfOf(int i) { return i * 0.5; }

/**
 * @brief The measured code, in two loops of equal work, the first through
 * halfOf(), so each loop's lines hold part of the samples and none holds
 * them all.
 */
[[gnu::noinline]] double measuredByTheAnalysis(int calls) {
  volatile double sink = 0;
  for (int i = 0; i < calls; ++i) {
    sink = sink + halfOf(i);
  }
  for (int i = 0; i < calls; ++i) {
    sink = sink * 0.5 + i;
  }
  return sink;
}

} // namespace

/**
 * @test With the real google-pprof, the report's cumulative view prints no
 * row at the profile's total, none of the frames every sample holds (the
 * test runner's and the harness's), and names the measured code
 */
TEST(GperfAnalysisReport, RowsBelowTheTotalNameTheMeasuredCode) {
  if (UB_HAS_GPERF_CPU == 0) {
    GTEST_SKIP() << "gperftools CPU profiling is not compiled in";
  }
  const auto PPROF = resolveExecutable("google-pprof", ReadinessContext::capture());
  if (!PPROF || !PPROF->executable) {
    GTEST_SKIP() << "google-pprof is not on PATH";
  }
  FakeToolDir dir;
  ASSERT_TRUE(dir.ok());
  PerfConfig cfg;
  cfg.profileTool = "gperf";
  cfg.profileAnalyze = true;
  cfg.artifactRoot = dir.path();
  cfg.cycles = 1;
  cfg.repeats = 1;
  cfg.profileTestTimeoutSecs = 0;
  ProfilerRegistry::instance().resetFailures();
  ProfilerRegistry::instance().resetReadiness();
  std::string out;
  {
    StderrCapture quiet;
    PerfCase pc{"Gperf.Analyzed", cfg};
    vernier::bench::attachProfilerHooks(pc, cfg);
    testing::internal::CaptureStdout();
    pc.measured([] { (void)measuredByTheAnalysis(30000000); });
    out = testing::internal::GetCapturedStdout();
  }
  EXPECT_TRUE(ProfilerRegistry::instance().failures().empty()) << out;
  ProfilerRegistry::instance().resetFailures();
  ProfilerRegistry::instance().resetReadiness();

  const std::size_t CUMULATIVE = out.find("=== gperftools Auto-Analysis (top ");
  const std::size_t SELF = out.find("--- Self time");
  ASSERT_NE(CUMULATIVE, std::string::npos) << out;
  ASSERT_NE(SELF, std::string::npos) << out;
  std::istringstream view(out.substr(CUMULATIVE, SELF - CUMULATIVE));
  std::string total;
  std::size_t rows = 0;
  for (std::string line; std::getline(view, line);) {
    std::istringstream words(line);
    std::vector<std::string> columns;
    for (std::string word; words >> word;) {
      columns.push_back(word);
    }
    if (columns.size() > 1 && columns[0] == "Total:") {
      total = columns[1];
    } else if (columns.size() > 4 && columns[1].back() == '%') {
      ++rows;
      EXPECT_NE(columns[3], total) << "a row at the profile's total: " << line;
    }
  }
  EXPECT_FALSE(total.empty()) << out;
  EXPECT_GT(rows, 0U) << out;
  EXPECT_LT(out.find("measuredByTheAnalysis", CUMULATIVE), SELF)
      << "the cumulative view does not name the measured code:\n"
      << out;
}
