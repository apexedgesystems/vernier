/**
 * @file SemanticMacros_pTest.cpp
 * @brief Expansions of the semantic test macros
 *
 * Each case is the one use of its macro in the tree: it shows that the macro
 * expands to a test that builds and measures. The cases check nothing else.
 *
 * Features tested:
 *  - PERF_TAIL macro: tail-latency measurement pattern
 *  - PERF_ALLOC macro: allocation measurement pattern
 *  - PERF_RAMP macro: thread-ramp sweep pattern
 *
 * Usage:
 *   @code{.sh}
 *   # Run all semantic macro tests
 *   ./build/native-linux-release/bin/ptests/BenchmarkCPU_PTEST \
 *       --gtest_filter="SemanticMacros.*"
 *
 *   # Export results
 *   ./build/native-linux-release/bin/ptests/BenchmarkCPU_PTEST \
 *       --gtest_filter="SemanticMacros.*" --csv semantic.csv
 *   @endcode
 *
 * Performance expectations:
 *  - Runtime: ~3 seconds total
 *
 * @see PerfTestMacros.hpp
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
 * @brief PERF_TAIL expands to a test that measures
 *
 * @test TailLatency
 */
PERF_TAIL(SemanticMacros, TailLatency) {
  ub::PerfCase perf{"SemanticMacros.TailLatency", config()};

  const std::size_t DATA_SIZE = 4096;
  auto data = test::makeTestData(DATA_SIZE);

  perf.warmup([&] {
    volatile auto result = test::sumBytes(data.data(), data.size());
    (void)result;
  });

  volatile std::uint64_t sink = 0;
  (void)perf.throughputLoop([&] { sink = sink + test::sumBytes(data.data(), data.size()); },
                            "tail_latency");

  (void)sink;
}

/**
 * @brief PERF_ALLOC expands to a test that measures
 *
 * @test AllocationPattern
 */
PERF_ALLOC(SemanticMacros, AllocationPattern) {
  ub::PerfCase perf{"SemanticMacros.AllocationPattern", config()};

  const std::size_t BUFFER_SIZE = 2048;

  perf.warmup([&] { test::allocateAndFill(BUFFER_SIZE); });

  ub::MemoryProfile memProfile{
      .bytesRead = 0, .bytesWritten = BUFFER_SIZE, .bytesAllocated = BUFFER_SIZE};

  (void)perf.throughputLoop([&] { test::allocateAndFill(BUFFER_SIZE); }, "alloc_pattern",
                            memProfile);
}

/**
 * @brief PERF_RAMP expands to a test that measures
 *
 * @test ThreadRampSweep
 */
PERF_RAMP(SemanticMacros, ThreadRampSweep) {
  ub::PerfCase perf{"SemanticMacros.ThreadRampSweep", config()};

  const std::size_t DATA_SIZE = 4096;
  auto data = test::makeTestData(DATA_SIZE);

  perf.warmup([&] {
    volatile auto result = test::sumBytes(data.data(), data.size());
    (void)result;
  });

  volatile std::uint64_t sink = 0;
  (void)perf.throughputLoop([&] { sink = sink + test::sumBytes(data.data(), data.size()); },
                            "ramp_sweep");

  (void)sink;
}
