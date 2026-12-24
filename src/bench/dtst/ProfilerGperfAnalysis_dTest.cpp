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
 * halfOf(), so its samples fall in two functions and, where the build has
 * line information, on several lines.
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

/** @brief One of a view's rows: its self and cumulative counts and its name. */
struct Row {
  std::string self;
  std::string cumulative;
  std::string name;
};

/** @brief A view of the analysis: the profile's total and the rows shown. */
struct View {
  std::string total;
  std::vector<Row> rows;
};

/** @brief The view the analysis printed in @p text. */
View viewOf(const std::string& text) {
  View view;
  std::istringstream in(text);
  for (std::string line; std::getline(in, line);) {
    std::istringstream words(line);
    std::vector<std::string> columns;
    for (std::string word; words >> word;) {
      columns.push_back(word);
    }
    if (columns.size() > 1 && columns[0] == "Total:") {
      view.total = columns[1];
    } else if (columns.size() > 5 && columns[1].back() == '%') {
      Row row{columns[0], columns[3], columns[5]};
      for (std::size_t i = 6; i < columns.size(); ++i) {
        row.name += " " + columns[i];
      }
      view.rows.push_back(row);
    }
  }
  return view;
}

} // namespace

/**
 * @test With the real google-pprof, each of the report's views names the
 * measured code (measuredByTheAnalysis() or the halfOf() it calls) and prints
 * no row every sample holds without self samples of its own, the frames of
 * the test runner and the harness; a row the self view shows at the total is
 * in the cumulative view too. Where the samples fall does not matter: split
 * across the measured function's lines and halfOf(), or every sample in the
 * measured function's one row where the build has no line information
 */
TEST(GperfAnalysisReport, BothViewsNameTheMeasuredCode) {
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
  const View BY_CUMULATIVE = viewOf(out.substr(CUMULATIVE, SELF - CUMULATIVE));
  const View BY_SELF = viewOf(out.substr(SELF));
  for (const View* view : {&BY_CUMULATIVE, &BY_SELF}) {
    const char* const NAME = view == &BY_SELF ? "self" : "cumulative";
    EXPECT_FALSE(view->total.empty()) << out;
    EXPECT_FALSE(view->rows.empty()) << "the " << NAME << " view has no row:\n" << out;
    bool measured = false;
    for (const Row& row : view->rows) {
      EXPECT_FALSE(row.cumulative == view->total && row.self == "0")
          << "the " << NAME
          << " view prints a row every sample holds without self samples: " << row.name;
      measured = measured || row.name.find("measuredByTheAnalysis") != std::string::npos ||
                 row.name.find("halfOf") != std::string::npos;
    }
    EXPECT_TRUE(measured) << "the " << NAME << " view does not name the measured code:\n" << out;
  }
  // A row the self view shows at the total has self samples, and the
  // cumulative view, which lists the rows at the total first, keeps it.
  for (const Row& row : BY_SELF.rows) {
    if (row.cumulative == BY_SELF.total) {
      bool shown = false;
      for (const Row& other : BY_CUMULATIVE.rows) {
        shown = shown || other.name == row.name;
      }
      EXPECT_TRUE(shown) << "the cumulative view leaves out " << row.name << ":\n" << out;
    }
  }
}
