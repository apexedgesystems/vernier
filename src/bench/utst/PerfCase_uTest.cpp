/**
 * @file PerfCase_uTest.cpp
 * @brief Unit tests for PerfCase's phases: setup() and teardown() run their
 * functions, warmup() runs its function as often as the configuration or the
 * auto-scaling says, repeats() is the configured count that measured() runs,
 * each measurement's result carries its label, and each row's warmup cell is
 * the warmup calls made for it.
 */

#include "src/bench/inc/PerfConfig.hpp"
#include "src/bench/inc/PerfHarness.hpp"
#include "src/bench/inc/PerfRegistry.hpp"

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <vector>

using vernier::bench::PerfCase;
using vernier::bench::PerfConfig;
using vernier::bench::PerfRegistry;
using vernier::bench::PerfRow;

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

namespace {

/** @brief The warmup cells of the rows waiting in the registry, oldest first. */
std::vector<int> warmupCells() {
  std::vector<int> cells;
  for (const PerfRow& row : PerfRegistry::instance().takeAll()) {
    cells.push_back(row.warmup);
  }
  return cells;
}

} // namespace

/**
 * @test Each row's warmup cell is the warmup calls made since the case's last
 * row: 0 with none, the configured or auto-scaled count, the calls of two
 * warmup() calls together, a count of its own for each measurement of a case,
 * and only the calls that completed when the warmup function throws
 */
TEST_F(PerfCaseTest, RowRecordsWarmupThatRan) {
  {
    PerfCase perf{"PerfCase.NoWarmup", smallConfig()};
    EXPECT_EQ(perf.warmup(), 0);
    (void)perf.throughputLoop([] {});
    EXPECT_EQ(warmupCells(), std::vector<int>{0});
  }
  {
    PerfConfig cfg = smallConfig();
    cfg.warmup = 3;
    PerfCase perf{"PerfCase.ThreeWarmups", cfg};
    perf.warmup([] {});
    (void)perf.throughputLoop([] {});
    EXPECT_EQ(warmupCells(), std::vector<int>{3});
  }
  {
    PerfConfig cfg = smallConfig();
    cfg.warmup = 0; // auto: below 1000 cycles, 5
    cfg.cycles = 500;
    PerfCase perf{"PerfCase.AutoWarmup", cfg};
    perf.warmup([] {});
    (void)perf.throughputLoop([] {});
    EXPECT_EQ(warmupCells(), std::vector<int>{5});
  }
  {
    PerfConfig cfg = smallConfig();
    cfg.warmup = 2;
    PerfCase perf{"PerfCase.TwoWarmupCalls", cfg};
    perf.warmup([] {});
    perf.warmup([] {});
    EXPECT_EQ(perf.warmup(), 4);
    (void)perf.measured([] {});
    EXPECT_EQ(warmupCells(), std::vector<int>{4});
  }
  {
    // A warmup before the first and the third measurement; each row counts
    // its own, and warmup() is 0 again once a row is published.
    PerfConfig cfg = smallConfig();
    cfg.warmup = 1;
    PerfCase perf{"PerfCase.EachMeasurement", cfg};
    perf.warmup([] {});
    (void)perf.measured([] {}, "first");
    EXPECT_EQ(perf.warmup(), 0);
    (void)perf.contentionRun([] {}, "second");
    perf.warmup([] {});
    (void)perf.contentionRun([] {}, "third");
    EXPECT_EQ(perf.warmup(), 0);
    (void)perf.throughputLoop([] {}, "fourth");
    EXPECT_EQ(warmupCells(), (std::vector<int>{1, 0, 1, 0}));
  }
  {
    PerfConfig cfg = smallConfig();
    cfg.warmup = 3;
    PerfCase perf{"PerfCase.WarmupThatThrows", cfg};
    int calls = 0;
    EXPECT_THROW(perf.warmup([&] {
      if (++calls == 2) {
        throw std::runtime_error("the second warmup call fails");
      }
    }),
                 std::runtime_error);
    EXPECT_EQ(perf.warmup(), 1);
  }
}
