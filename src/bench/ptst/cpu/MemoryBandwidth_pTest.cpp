/**
 * @file MemoryBandwidth_pTest.cpp
 * @brief Read, write and read-modify-write bandwidth through MemoryProfile
 *
 * This test suite shows the framework reporting memory bandwidth for a
 * measurement that declares its bytes read and written: sums of every byte and
 * of one byte in 64 of a 128 KiB buffer, a fill of one, and an increment of
 * each byte of one. What a load costs at each cache level is CacheSweep's
 * (CacheSweep_pTest.cpp).
 *
 * Features tested:
 *  - Sequential and strided read bandwidth measurement
 *  - Write bandwidth measurement
 *  - Read-modify-write bandwidth measurement
 *  - Bandwidth efficiency calculation
 *
 * Expected behavior:
 *  - A read counts the bytes its loop loads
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
 *  - Runtime: ~10 seconds total
 *  - Pass rate: 100% on stable hardware
 *  - CV: <30% for typical workloads
 *
 * @see PerfCase
 * @see MemoryProfile
 */

#include <gtest/gtest.h>
#include <cstdint>
#include <algorithm>
#include <numeric>

#include "src/bench/inc/Perf.hpp"
#include "helpers/TestHelpers.hpp"

namespace ub = vernier::bench;
namespace test = vernier::bench::test;

namespace {

/** @brief Get current configuration */
inline const ub::PerfConfig& config() { return ub::detail::getPerfConfig(); }

} // anonymous namespace

/**
 * @brief Sequential read bandwidth measurement
 *
 * Adds up every byte of a buffer, byte by byte. The loop, not the memory, sets
 * the rate: adding a line's bytes takes longer than a cache takes to deliver
 * the line.
 *
 * @test SequentialRead
 *
 * Validates:
 *  - Every call adds up the whole buffer
 *  - The result counts the buffer's bytes as read, in MB/s
 *  - Measurements are stable
 *
 * Expected performance:
 *  - CV <30%
 */
PERF_TEST(MemoryBandwidth, SequentialRead) {
  const std::size_t DATA_SIZE = 128 * 1024;
  const auto DATA = test::makeTestData(DATA_SIZE);
  const auto SUM = std::accumulate(DATA.begin(), DATA.end(), std::uint64_t{0});

  ub::PerfConfig cfg = config();
  cfg.msgBytes = static_cast<int>(DATA_SIZE);
  ub::PerfCase perf{"MemoryBandwidth.SequentialRead", cfg};

  perf.warmup([&] {
    volatile auto result = test::sumBytes(DATA.data(), DATA.size());
    (void)result;
  });

  ub::MemoryProfile memProfile{.bytesRead = DATA.size(), .bytesWritten = 0, .bytesAllocated = 0};

  volatile std::uint64_t sink = 0;
  auto result = perf.throughputLoop([&] { sink = sink + test::sumBytes(DATA.data(), DATA.size()); },
                                    "seq_read", memProfile);

  EXPECT_EQ(sink % SUM, 0u) << "A call did not add up the whole buffer";
  EXPECT_GE(sink / SUM, std::uint64_t{1} * perf.cycles() * perf.repeats());
  EXPECT_EQ(result.memoryProfile.value().bytesRead, DATA_SIZE);
  // A byte per microsecond is one MB/s
  EXPECT_DOUBLE_EQ(result.memoryProfile.value().bandwidthMBs(1.0), DATA_SIZE);

  EXPECT_LT(result.stats.cv, 0.30) << "High variance in sequential read";
}

/**
 * @brief Strided read bandwidth measurement
 *
 * Adds up one byte of each 64-byte line of a buffer. The bytes read are those
 * the loop loads, one a line, not the lines the memory moves for them.
 *
 * @test StridedRead
 *
 * Validates:
 *  - Every call adds up one byte of every line
 *  - The result counts those bytes as read, in MB/s
 *  - Measurements are stable
 *
 * Expected performance:
 *  - CV <50%
 */
PERF_TEST(MemoryBandwidth, StridedRead) {
  const std::size_t DATA_SIZE = 128 * 1024;
  const std::size_t STRIDE = 64;
  const std::size_t BYTES_READ = DATA_SIZE / STRIDE;
  const auto DATA = test::makeTestData(DATA_SIZE);
  std::uint64_t sum = 0;
  for (std::size_t line = 0; line < BYTES_READ; ++line) {
    sum += DATA[line * STRIDE];
  }

  ub::PerfConfig cfg = config();
  cfg.msgBytes = static_cast<int>(BYTES_READ);
  ub::PerfCase perf{"MemoryBandwidth.StridedRead", cfg};

  perf.warmup([&] {
    volatile auto result = test::sumBytesStrided(DATA.data(), DATA.size(), STRIDE);
    (void)result;
  });

  ub::MemoryProfile memProfile{.bytesRead = BYTES_READ, .bytesWritten = 0, .bytesAllocated = 0};

  volatile std::uint64_t sink = 0;
  auto result = perf.throughputLoop(
      [&] { sink = sink + test::sumBytesStrided(DATA.data(), DATA.size(), STRIDE); },
      "strided_read", memProfile);

  EXPECT_EQ(sink % sum, 0u) << "A call did not add up one byte of every line";
  EXPECT_GE(sink / sum, std::uint64_t{1} * perf.cycles() * perf.repeats());
  // A byte per microsecond is one MB/s
  EXPECT_DOUBLE_EQ(result.memoryProfile.value().bandwidthMBs(1.0), 2048.0);

  EXPECT_LT(result.stats.cv, 0.50) << "High variance in strided read";
}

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