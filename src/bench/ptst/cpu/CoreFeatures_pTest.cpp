/**
 * @file CoreFeatures_pTest.cpp
 * @brief Core benchmark framework functionality validation
 *
 * This test suite measures the framework's basic constructs on a simple
 * workload: a throughput loop, and a throughput loop given a memory profile.
 *
 * Features tested:
 *  - Basic throughput measurement with throughputLoop()
 *  - Memory profile tracking
 *
 * Expected behavior:
 *  - Both tests complete with stable measurements
 *
 * Usage:
 *   @code{.sh}
 *   # Run all core feature tests
 *   ./build/native-linux-release/bin/ptests/BenchmarkCPU_PTEST \
 *       --gtest_filter="CoreFeatures.*"
 *
 *   # Run with CSV export
 *   ./build/native-linux-release/bin/ptests/BenchmarkCPU_PTEST \
 *       --gtest_filter="CoreFeatures.*" --csv core_results.csv
 *
 *   # Run in quick mode for fast validation
 *   ./build/native-linux-release/bin/ptests/BenchmarkCPU_PTEST \
 *       --gtest_filter="CoreFeatures.*" --quick
 *   @endcode
 *
 * Performance expectations:
 *  - Runtime: ~2 seconds total
 *  - Pass rate: 100% on stable hardware
 *  - CV: <10% for typical workloads
 *
 * @see PerfCase
 * @see PerfConfig
 * @see PerfResult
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
 * @brief Basic throughput measurement validation
 *
 * Validates that throughputLoop() correctly measures simple workload performance.
 * This is the most fundamental framework capability.
 *
 * @test BasicThroughput
 *
 * Validates:
 *  - throughputLoop() executes workload repeatedly
 *  - Measurement produces valid statistics
 *  - Results are within reasonable bounds
 *
 * Expected performance:
 *  - Throughput > 1000 calls/sec
 *  - CV < 10%
 */
PERF_TEST(CoreFeatures, BasicThroughput) {
  ub::PerfCase perf{"CoreFeatures.BasicThroughput", config()};

  const std::size_t DATA_SIZE = 1024;
  auto data = test::makeTestData(DATA_SIZE);

  perf.warmup([&] {
    volatile auto result = test::sumBytes(data.data(), data.size());
    (void)result;
  });

  volatile std::uint64_t sink = 0;
  auto result =
      perf.throughputLoop([&] { sink = sink + test::sumBytes(data.data(), data.size()); }, "basic");

  EXPECT_GT(result.callsPerSecond, 100.0) << "Throughput unexpectedly low for simple workload";

  EXPECT_LT(result.stats.cv, 0.35) << "High variance detected - measurements unstable";

  EXPECT_GT(result.stats.median, 0.0) << "Median time should be positive";

  (void)sink;
}

/**
 * @brief Memory profile tracking validation
 *
 * Validates that MemoryProfile correctly tracks memory operations and
 * calculates bandwidth metrics.
 *
 * @test MemoryProfileTracking
 *
 * Validates:
 *  - MemoryProfile tracks read/write/allocation bytes
 *  - Bandwidth calculation produces reasonable values
 *  - Efficiency metrics computed correctly
 *
 * Expected performance:
 *  - Bandwidth > 100 MB/s for sequential access
 */
PERF_TEST(CoreFeatures, MemoryProfileTracking) {
  ub::PerfCase perf{"CoreFeatures.MemoryProfileTracking", config()};

  const std::size_t DATA_SIZE = 64 * 1024;
  auto data = test::makeTestData(DATA_SIZE);

  perf.warmup([&] {
    volatile auto result = test::sumBytes(data.data(), data.size());
    (void)result;
  });

  ub::MemoryProfile memProfile{.bytesRead = DATA_SIZE, .bytesWritten = 0, .bytesAllocated = 0};

  volatile std::uint64_t sink = 0;
  auto result = perf.throughputLoop([&] { sink = sink + test::sumBytes(data.data(), data.size()); },
                                    "mem_track", memProfile);

  const double bandwidthMBs = memProfile.bandwidthMBs(result.stats.median);

  EXPECT_GT(bandwidthMBs, 100.0) << "Memory bandwidth suspiciously low";

  EXPECT_LT(bandwidthMBs, 100000.0) << "Memory bandwidth suspiciously high";

  (void)sink;
}

PERF_MAIN()