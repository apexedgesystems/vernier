/**
 * @file MemoryBandwidth_pTest.cpp
 * @brief Read, write and read-modify-write bandwidth through MemoryProfile
 *
 * This test suite shows the framework reporting memory bandwidth for a
 * measurement that declares its bytes read and written: sums of every byte and
 * of one byte in 64 of a 128 KiB buffer, a fill of one, and an increment of
 * each byte of one. CacheEffects compares the two sums at 256 KiB. What a load
 * costs at each cache level is CacheSweep's (CacheSweep_pTest.cpp).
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
 *
 *   # Compare the sequential and the strided sum at 256 KiB
 *   ./build/native-linux-release/bin/ptests/BenchmarkCPU_PTEST \
 *       --gtest_filter="CacheEffects.*" --csv cache_compare.csv
 *   @endcode
 *
 * Performance expectations:
 *  - Runtime: ~10 seconds total for each filter
 *  - Pass rate: 100% on stable hardware
 *  - CV: under 30%, for a strided read 50%: loose bounds on the variability,
 *    which do not make a row `stable`. That takes a CV under its
 *    `cvThreshold`, which follows `msgBytes`: by default 3% for the reads and
 *    10% for the others, under `--quick` 4.5% and 15%.
 *
 * @see PerfCase
 * @see MemoryProfile
 */

#include <gtest/gtest.h>
#include <cstdint>
#include <algorithm>
#include <numeric>
#include <string>

#include "src/bench/inc/Perf.hpp"
#include "helpers/TestHelpers.hpp"

namespace ub = vernier::bench;
namespace test = vernier::bench::test;

namespace {

/** @brief Get current configuration */
inline const ub::PerfConfig& config() { return ub::detail::getPerfConfig(); }

/**
 * @brief Times a sum of every byte of a buffer of @p size bytes
 *
 * Adds them up byte by byte. What is timed is that loop, its loads and its
 * additions, so the rate is the sum's: the memory may deliver more.
 *
 * Validates:
 *  - Every call adds up the whole buffer
 *  - The row and the result count the buffer's bytes as read, in MB/s
 *  - The CV is under a loose 30%
 */
void sequentialRead(const std::string& name, const std::string& label, int size) {
  const auto DATA = test::makeTestData(size);
  const auto SUM = std::accumulate(DATA.begin(), DATA.end(), std::uint64_t{0});

  ub::PerfConfig cfg = config();
  cfg.msgBytes = size;
  ub::PerfCase perf{name, cfg};
  EXPECT_EQ(perf.config().msgBytes, size) << "The row does not say the bytes a call reads";

  perf.warmup([&] {
    volatile auto result = test::sumBytes(DATA.data(), DATA.size());
    (void)result;
  });

  volatile std::uint64_t sink = 0;
  auto result = perf.throughputLoop([&] { sink = sink + test::sumBytes(DATA.data(), DATA.size()); },
                                    label, DATA.size());

  EXPECT_EQ(sink % SUM, 0u) << "A call did not add up the whole buffer";
  EXPECT_GE(sink / SUM, std::uint64_t{1} * perf.cycles() * perf.repeats());
  EXPECT_EQ(result.memoryProfile.value().bytesRead, DATA.size());
  // A byte per microsecond is one MB/s
  EXPECT_DOUBLE_EQ(result.memoryProfile.value().bandwidthMBs(1.0), size);

  EXPECT_LT(result.stats.cv, 0.30) << "High variance in sequential read";
}

/**
 * @brief Times a sum of one byte of each 64-byte line of a buffer of @p size bytes
 *
 * The bytes read are those the loop loads, one a line, not the lines the memory
 * moves for them: @p bytesRead of them.
 *
 * Validates:
 *  - Every call adds up one byte of every line
 *  - The row and the result count those bytes as read, in MB/s
 *  - The CV is under a loose 50%
 */
void stridedRead(const std::string& name, const std::string& label, int size, int bytesRead) {
  const std::size_t STRIDE = 64;
  const auto DATA = test::makeTestData(size);
  std::uint64_t sum = 0;
  for (int line = 0; line < bytesRead; ++line) {
    sum += DATA[line * STRIDE];
  }

  ub::PerfConfig cfg = config();
  cfg.msgBytes = bytesRead;
  ub::PerfCase perf{name, cfg};
  EXPECT_EQ(perf.config().msgBytes, bytesRead) << "The row does not say the bytes a call reads";

  perf.warmup([&] {
    volatile auto result = test::sumBytesStrided(DATA.data(), DATA.size(), STRIDE);
    (void)result;
  });

  volatile std::uint64_t sink = 0;
  auto result = perf.throughputLoop(
      [&] { sink = sink + test::sumBytesStrided(DATA.data(), DATA.size(), STRIDE); }, label,
      static_cast<std::size_t>(bytesRead));

  EXPECT_EQ(sink % sum, 0u) << "A call did not add up one byte of every line";
  EXPECT_GE(sink / sum, std::uint64_t{1} * perf.cycles() * perf.repeats());
  // A byte per microsecond is one MB/s
  EXPECT_DOUBLE_EQ(result.memoryProfile.value().bandwidthMBs(1.0), bytesRead);

  EXPECT_LT(result.stats.cv, 0.50) << "High variance in strided read";
}

} // anonymous namespace

/** @test Every byte of 128 KiB. */
PERF_TEST(MemoryBandwidth, SequentialRead) {
  sequentialRead("MemoryBandwidth.SequentialRead", "seq_read", 128 * 1024);
}

/** @test One byte of each line of 128 KiB. */
PERF_TEST(MemoryBandwidth, StridedRead) {
  stridedRead("MemoryBandwidth.StridedRead", "strided_read", 128 * 1024, 2048);
}

/** @test Every byte of 256 KiB. */
PERF_TEST(CacheEffects, SequentialAccess) {
  sequentialRead("CacheEffects.SequentialAccess", "sequential", 256 * 1024);
}

/** @test One byte of each line of 256 KiB. */
PERF_TEST(CacheEffects, StridedAccess) {
  stridedRead("CacheEffects.StridedAccess", "strided", 256 * 1024, 4096);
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
 *  - The CV is under a loose 30%
 *
 * Expected performance:
 *  - Write bandwidth >100 MB/s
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
 *  - The CV is under a loose 30%
 *
 * Expected performance:
 *  - Bandwidth >50 MB/s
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
