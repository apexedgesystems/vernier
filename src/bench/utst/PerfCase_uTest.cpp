/**
 * @file PerfCase_uTest.cpp
 * @brief Unit tests for PerfCase's phases: setup() and teardown() run their
 * functions, warmup() runs its function as often as the configuration or the
 * auto-scaling says, repeats() is the configured count that measured() runs,
 * and each measurement's result carries its label.
 */

#include "src/bench/inc/PerfConfig.hpp"
#include "src/bench/inc/PerfHarness.hpp"
#include "src/bench/inc/PerfRegistry.hpp"

#include <gtest/gtest.h>

#include <string>

using vernier::bench::PerfCase;
using vernier::bench::PerfConfig;
using vernier::bench::PerfRegistry;

namespace {

/// Few cycles and repeats: each measurement takes microseconds.
PerfConfig smallConfig() {
  PerfConfig cfg;
  cfg.cycles = 4;
  cfg.repeats = 3;
  return cfg;
}

/// Rows the cases publish leave the registry, so none waits into another test.
class PerfCaseTest : public ::testing::Test {
protected:
  void SetUp() override { (void)PerfRegistry::instance().takeAll(); }
  void TearDown() override { (void)PerfRegistry::instance().takeAll(); }
};

} // namespace

/* ----------------------------- API Tests ----------------------------- */

/** @test setup() and teardown() each call their function once; an empty one is skipped */
TEST_F(PerfCaseTest, SetupAndTeardownRunTheirFunctions) {
  PerfCase perf{"PerfCase.Phases", smallConfig()};
  int setups = 0;
  int teardowns = 0;

  perf.setup([&] { ++setups; });
  EXPECT_EQ(setups, 1);
  EXPECT_EQ(teardowns, 0);

  perf.teardown([&] { ++teardowns; });
  EXPECT_EQ(setups, 1);
  EXPECT_EQ(teardowns, 1);

  EXPECT_NO_THROW(perf.setup(nullptr));
  EXPECT_NO_THROW(perf.teardown(nullptr));
}

/**
 * @test warmup() calls its function the configured number of times, or with a
 * warmup of 0 the auto-scaled number for the case's cycles (5 below 1000
 * cycles, 3 below 10000, otherwise 1), and warmup() reports that count
 */
TEST_F(PerfCaseTest, WarmupRunsItsFunction) {
  struct Row {
    int warmup;
    int cycles;
    int calls;
  };
  for (const Row R : {Row{3, 10, 3}, Row{1, 10, 1}, Row{0, 999, 5}, Row{0, 1000, 3},
                      Row{0, 9999, 3}, Row{0, 10000, 1}}) {
    SCOPED_TRACE("warmup " + std::to_string(R.warmup) + ", cycles " + std::to_string(R.cycles));
    PerfConfig cfg = smallConfig();
    cfg.warmup = R.warmup;
    cfg.cycles = R.cycles;
    PerfCase perf{"PerfCase.Warmup", cfg};
    int calls = 0;
    perf.warmup([&] { ++calls; });
    EXPECT_EQ(calls, R.calls);
    EXPECT_EQ(perf.warmup(), R.calls);
  }

  PerfCase perf{"PerfCase.WarmupWithoutAFunction", smallConfig()};
  EXPECT_NO_THROW(perf.warmup(nullptr));
}

/** @test repeats() is the configured count, and measured() calls its function that many times */
TEST_F(PerfCaseTest, RepeatsIsTheConfiguredCount) {
  PerfConfig cfg = smallConfig();
  cfg.repeats = 7;
  PerfCase perf{"PerfCase.Repeats", cfg};
  EXPECT_EQ(perf.repeats(), 7);

  int calls = 0;
  (void)perf.measured([&] { ++calls; });
  EXPECT_EQ(calls, 7);
}

/** @test Each measurement's result carries the label given, or its construct's default */
TEST_F(PerfCaseTest, ResultCarriesItsLabel) {
  PerfCase perf{"PerfCase.Labels", smallConfig()};
  EXPECT_EQ(perf.measured([] {}, "fast").label, "fast");
  EXPECT_EQ(perf.measured([] {}).label, "measured");
  EXPECT_EQ(perf.throughputLoop([] {}, "loop").label, "loop");
  EXPECT_EQ(perf.throughputLoop([] {}).label, "throughput");
  EXPECT_EQ(perf.contentionRun([] {}, "shared").label, "shared");
  EXPECT_EQ(perf.contentionRun([] {}).label, "contention");
}
