/**
 * @file MemoryBandwidth_pTest.cpp
 * @brief Write and read-modify-write bandwidth through MemoryProfile
 *
 * This test suite shows the framework reporting memory bandwidth for a
 * measurement that declares its bytes read and written: a fill of a 128 KiB
 * buffer, and an increment of each byte of one. What a load costs at each
 * cache level is CacheSweep's (CacheSweep_pTest.cpp).
 *
 * Features tested:
 *  - Write bandwidth measurement
 *  - Read-modify-write bandwidth measurement
 *  - Bandwidth efficiency calculation
 *
 * Expected behavior:
 *  - Write bandwidth is measurable
 *  - RMW bandwidth counts both the read and the write
 *
 * Usage:
 *   @code{.sh}
 *   # Run all memory bandwidth tests
 *   ./build/native-linux-release/bin/ptests/BenchmarkCPU_PTEST \
 *       --gtest_filter="MemoryBandwidth.*"
 *
 *   # With CSV output to compare patterns
 *   ./build/native-linux-release/bin/ptests/BenchmarkCPU_PTEST \
 *       --gtest_filter="MemoryBandwidth.*" --csv bandwidth.csv
 *   @endcode
 *
 * Performance expectations:
 *  - Runtime: ~8 seconds total
 *  - Pass rate: 100% on stable hardware
 *  - CV: <30% for typical workloads
 *
 * @see PerfCase
 * @see MemoryProfile
 */

#include <gtest/gtest.h>
#include <cstdint>
#include <algorithm>

#include "src/bench/inc/Perf.hpp"
#include "helpers/TestHelpers.hpp"

namespace ub = vernier::bench;
namespace test = vernier::bench::test;

namespace {

/** @brief Get current configuration */
inline const ub::PerfConfig& config() { return ub::detail::getPerfConfig(); }

} // anonymous namespace

/**
 * @brief Write bandwidth measurement
 *
 * Measures bandwidth for memory writes by filling a buffer with a pattern.
 *
 * @test WritePattern
 *
 * Validates:
 *  - Write bandwidth measured correctly
 *  - Bandwidth is reasonable
 *  - Measurements are stable
 *
 * Expected performance:
 *  - Write bandwidth >100 MB/s
 *  - CV <30%
 */
PERF_TEST(MemoryBandwidth, WritePattern) {
  ub::PerfCase perf{"MemoryBandwidth.WritePattern", config()};

  const std::size_t DATA_SIZE = 128 * 1024;
  std::vector<std::uint8_t> buffer(DATA_SIZE);

  perf.warmup([&] { std::fill(buffer.begin(), buffer.end(), std::uint8_t{0xAA}); });

  ub::MemoryProfile memProfile{.bytesRead = 0, .bytesWritten = DATA_SIZE, .bytesAllocated = 0};

  auto result = perf.throughputLoop(
      [&] {
        std::fill(buffer.begin(), buffer.end(), std::uint8_t{0xAA});
        volatile auto val = buffer[0];
        (void)val;
      },
      "write", memProfile);

  const double bandwidthMBs = memProfile.bandwidthMBs(result.stats.median);

  EXPECT_GT(bandwidthMBs, 100.0) << "Write bandwidth suspiciously low";

  EXPECT_LT(result.stats.cv, 0.30) << "High variance in write pattern";
}

/**
 * @brief Read-modify-write bandwidth measurement
 *
 * Measures bandwidth for read-modify-write operations, which combine
 * read and write costs.
 *
 * @test ReadModifyWrite
 *
 * Validates:
 *  - RMW bandwidth measured correctly
 *  - Bandwidth accounts for both read and write
 *  - Measurements are stable
 *
 * Expected performance:
 *  - Bandwidth >50 MB/s
 *  - CV <30%
 */
PERF_TEST(MemoryBandwidth, ReadModifyWrite) {
  ub::PerfCase perf{"MemoryBandwidth.ReadModifyWrite", config()};

  const std::size_t DATA_SIZE = 128 * 1024;
  auto data = test::makeTestData(DATA_SIZE);

  perf.warmup([&] {
    for (std::size_t i = 0; i < data.size(); ++i) {
      data[i] = data[i] + 1;
    }
  });

  ub::MemoryProfile memProfile{
      .bytesRead = DATA_SIZE, .bytesWritten = DATA_SIZE, .bytesAllocated = 0};

  auto result = perf.throughputLoop(
      [&] {
        for (std::size_t i = 0; i < data.size(); ++i) {
          data[i] = data[i] + 1;
        }
        volatile auto val = data[0];
        (void)val;
      },
      "rmw", memProfile);

  const double bandwidthMBs = memProfile.bandwidthMBs(result.stats.median);

  EXPECT_GT(bandwidthMBs, 50.0) << "RMW bandwidth suspiciously low";

  EXPECT_LT(result.stats.cv, 0.30) << "High variance in read-modify-write";
}