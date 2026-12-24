/**
 * @file MeasuredAPI_pTest.cpp
 * @brief PerfCase::measured() against throughputLoop()
 *
 * This test suite measures one workload twice, once with measured() driving
 * the loop and once with throughputLoop(), and compares the per-call medians.
 *
 * Features tested:
 *  - Consistency of measured() with throughputLoop()
 *
 * Expected behavior:
 *  - The two medians agree within the stated tolerance
 *
 * Usage:
 *   @code{.sh}
 *   # Run all measured API tests
 *   ./build/native-linux-release/bin/ptests/BenchmarkCPU_PTEST \
 *       --gtest_filter="MeasuredAPI.*"
 *
 *   # With CSV output
 *   ./build/native-linux-release/bin/ptests/BenchmarkCPU_PTEST \
 *       --gtest_filter="MeasuredAPI.*" --csv measured.csv
 *   @endcode
 *
 * Performance expectations:
 *  - Runtime: ~1 second total
 *  - Pass rate: 100% on stable hardware
 *  - CV: <30% for typical workloads
 *
 * @see PerfCase::measured
 * @see PerfCase::throughputLoop
 */

#include <gtest/gtest.h>
#include <cstdint>

#include "src/bench/inc/Perf.hpp"
#include "helpers/TestHelpers.hpp"

namespace ub = vernier::bench;
namespace test = vernier::bench::test;

namespace {

/** @brief Get current configuration */
inline const ub::PerfConfig& config() { return ub::detail::getPerfConfig(); }

} // anonymous namespace

/**
 * @brief Consistency between measured() and throughputLoop()
 *
 * Validates that measured() and throughputLoop() produce consistent results
 * for the same workload. They should have similar median latency.
 *
 * @test ConsistencyWithThroughputLoop
 *
 * Validates:
 *  - Both APIs measure same workload consistently
 *  - Median latency within 50% of each other
 *  - Both produce stable measurements
 *
 * Expected performance:
 *  - Results from both APIs should be similar
 */
PERF_TEST(MeasuredAPI, ConsistencyWithThroughputLoop) {
  ub::PerfCase perf{"MeasuredAPI.ConsistencyWithThroughputLoop", config()};

  const std::size_t DATA_SIZE = 4096;
  auto data = test::makeTestData(DATA_SIZE);

  perf.warmup([&] {
    for (int i = 0; i < perf.cycles(); ++i) {
      volatile auto result = test::sumBytes(data.data(), data.size());
      (void)result;
    }
  });

  // Measure with measured() API
  volatile std::uint64_t sink1 = 0;
  auto resultMeasured = perf.measured(
      [&] {
        for (int i = 0; i < perf.cycles(); ++i) {
          sink1 = sink1 + test::sumBytes(data.data(), data.size());
        }
      },
      "measured");

  // Measure with throughputLoop() API
  volatile std::uint64_t sink2 = 0;
  auto resultThroughput = perf.throughputLoop(
      [&] { sink2 = sink2 + test::sumBytes(data.data(), data.size()); }, "throughput");

  // Results should be within 50% of each other (loose tolerance for variance)
  const double ratio = resultMeasured.stats.median / resultThroughput.stats.median;
  EXPECT_GT(ratio, 0.5) << "measured() median much lower than throughputLoop()";
  EXPECT_LT(ratio, 2.0) << "measured() median much higher than throughputLoop()";

  // Both should produce stable measurements
  EXPECT_LT(resultMeasured.stats.cv, 0.35) << "High variance in measured()";
  EXPECT_LT(resultThroughput.stats.cv, 0.35) << "High variance in throughputLoop()";

  (void)sink1;
  (void)sink2;
}
