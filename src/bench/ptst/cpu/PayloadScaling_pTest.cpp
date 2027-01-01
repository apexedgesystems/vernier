/**
 * @file PayloadScaling_pTest.cpp
 * @brief One byte sum at four payload sizes
 *
 * This test suite measures a sum of every byte of a payload of 64 bytes, 1 KiB,
 * 256 KiB and 1 MiB, a row each. What is timed is that loop, its loads and its
 * additions, so a row's time grows with its bytes; what a load costs at each
 * cache level is CacheSweep's (CacheSweep_pTest.cpp).
 *
 * Features tested:
 *  - Parameterized test execution with GoogleTest
 *  - msgBytes configuration per parameter
 *  - Bandwidth across payload sizes
 *
 * Usage:
 *   @code{.sh}
 *   # Run all payload scaling tests
 *   ./build/native-linux-release/bin/ptests/BenchmarkCPU_PTEST \
 *       --gtest_filter="Sizes/PayloadScaling.*"
 *
 *   # Run one size (index 0 is the 64-byte payload)
 *   ./build/native-linux-release/bin/ptests/BenchmarkCPU_PTEST \
 *       --gtest_filter="Sizes/PayloadScaling.MeasureScaling/0"
 *
 *   # With CSV output
 *   ./build/native-linux-release/bin/ptests/BenchmarkCPU_PTEST \
 *       --gtest_filter="Sizes/PayloadScaling.*" --csv scaling.csv
 *   @endcode
 *
 * Performance expectations:
 *  - Runtime: ~20 seconds total, most of them for the 1 MiB payload
 *  - CV: under 30% at every size: a loose bound on the variability, which does
 *    not make a row `stable`. That takes a CV under its `cvThreshold`, which
 *    follows `msgBytes`: by default 10% for 64 bytes and 3% for the others,
 *    under `--quick` 15% and 4.5%.
 *
 * @see PerfCase
 * @see MemoryProfile
 */

#include <gtest/gtest.h>
#include <cstdint>
#include <numeric>
#include <string>

#include "src/bench/inc/Perf.hpp"
#include "helpers/TestHelpers.hpp"

namespace ub = vernier::bench;
namespace test = vernier::bench::test;

/** @brief The payload's size in bytes, which names the row. */
class PayloadScaling : public ::testing::TestWithParam<int> {};

/**
 * @brief Parameterized payload scaling test
 *
 * @test MeasureScaling
 *
 * Validates:
 *  - Every call adds up its whole payload
 *  - The row and the result carry the payload's size, and the rate is in MB/s
 *  - The CV is under a loose 30%
 */
TEST_P(PayloadScaling, MeasureScaling) {
  const int PAYLOAD = GetParam();
  const auto DATA = test::makeTestData(PAYLOAD);
  const auto SUM = std::accumulate(DATA.begin(), DATA.end(), std::uint64_t{0});

  ub::PerfConfig cfg = ub::detail::getPerfConfig();
  cfg.msgBytes = PAYLOAD;
  ub::PerfCase perf{"PayloadScaling.MeasureScaling/" + std::to_string(PAYLOAD), cfg};
  EXPECT_EQ(perf.config().msgBytes, PAYLOAD) << "The row does not say the bytes a call reads";

  perf.warmup([&] {
    volatile auto result = test::sumBytes(DATA.data(), DATA.size());
    (void)result;
  });

  volatile std::uint64_t sink = 0;
  auto result = perf.throughputLoop([&] { sink = sink + test::sumBytes(DATA.data(), DATA.size()); },
                                    "payload_" + std::to_string(PAYLOAD), DATA.size());

  EXPECT_EQ(sink % SUM, 0u) << "A call did not add up the whole payload";
  EXPECT_GE(sink / SUM, std::uint64_t{1} * perf.cycles() * perf.repeats());
  // A byte per microsecond is one MB/s
  EXPECT_DOUBLE_EQ(result.memoryProfile.value().bandwidthMBs(1.0), PAYLOAD);

  EXPECT_LT(result.stats.cv, 0.30) << "High variance for payload size " << PAYLOAD;
}

INSTANTIATE_TEST_SUITE_P(Sizes, PayloadScaling, ::testing::Values(64, 1024, 262144, 1048576));
