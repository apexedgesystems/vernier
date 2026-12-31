/**
 * @file 04_CacheFriendly_Demo.cpp
 * @brief Demo 04: one sum over the same data in two layouts
 *
 * Adds up the positions of 400,000 particles held two ways
 * (04_CacheFriendly_Particles.hpp), one CSV row each:
 *  1. ArrayOfStructs: a particle's fields side by side, so no cache line holds
 *     more than one position
 *  2. StructOfArrays: each coordinate in an array of its own, so a line holds
 *     eight values the sum reads
 *
 * Usage:
 *   @code{.sh}
 *   # Measure
 *   ./BenchDemo_04_CacheFriendly --target-time 50ms --repeats 10 --csv run.csv
 *
 *   # Count what one layout's calls cost: writes
 *   # CacheFriendly.ArrayOfStructs.perf/stat.txt
 *   bench run ./BenchDemo_04_CacheFriendly --profile perf -- \
 *     --gtest_filter=CacheFriendly.ArrayOfStructs --cycles 10 --repeats 10
 *   @endcode
 *
 * That the arrays miss the level-1 data cache less is checked apart from the
 * demo, by utst/04_CacheFriendly_uTest.cpp.
 *
 * @see docs/04_CACHE_FRIENDLY.md for the step-by-step walkthrough
 */

#include <gtest/gtest.h>

#include "src/bench/inc/Perf.hpp"
#include "src/bench/demo/cpu/04_CacheFriendly_Particles.hpp"

namespace demo = vernier::bench::demo::cache_friendly_demo;

/* ----------------------------- Tests ----------------------------- */

/** @test Throughput of the sum over an array of structs: each position 128 bytes from the next. */
PERF_THROUGHPUT(CacheFriendly, ArrayOfStructs) {
  PERF_GUARD(perf);

  const auto PARTICLES = demo::makeParticlesAoS(demo::PARTICLE_COUNT);

  double sum = 0.0;
  perf.warmup([&] { sum = demo::sumPositionsAoS(PARTICLES); });
  perf.throughputLoop([&] { sum = demo::sumPositionsAoS(PARTICLES); }, "aos_sum_positions");
  EXPECT_EQ(sum, demo::positionSum(demo::PARTICLE_COUNT));
}

/** @test Throughput of the same sum over a struct of arrays: each coordinate beside the next. */
PERF_THROUGHPUT(CacheFriendly, StructOfArrays) {
  PERF_GUARD(perf);

  const auto PARTICLES = demo::makeParticlesSoA(demo::PARTICLE_COUNT);

  double sum = 0.0;
  perf.warmup([&] { sum = demo::sumPositionsSoA(PARTICLES); });
  perf.throughputLoop([&] { sum = demo::sumPositionsSoA(PARTICLES); }, "soa_sum_positions");
  EXPECT_EQ(sum, demo::positionSum(demo::PARTICLE_COUNT));
}

PERF_MAIN()
