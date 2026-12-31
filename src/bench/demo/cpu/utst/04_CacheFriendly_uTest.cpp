/**
 * @file 04_CacheFriendly_uTest.cpp
 * @brief The checks behind walkthrough 04: both of demo 04's layouts give the
 *        same sum, and the arrays miss the level-1 data cache less.
 *
 * Not part of demo 04, whose source shows only what it teaches. What each
 * layout costs is a timing, and the walkthrough counts the reference rig's
 * level-2 read refills beside it; both are measured on the rig. The test here
 * counts level-1 load misses, an event perf has a common name for, with a
 * hardware counter (examples/utst/HardwareCounter.hpp). Neither count says how
 * long the sum waited. Where the counter cannot count, that test skips and says
 * why. ctest runs both under the demo label.
 *
 * Usage:
 *   @code{.sh}
 *   ctest --test-dir build -L demo
 *   taskset -c 3 ./build/bin/tests/TestDemoCacheFriendly      # the same, by hand
 *   @endcode
 */

#include "src/bench/demo/cpu/04_CacheFriendly_Particles.hpp"

#include "src/bench/demo/examples/utst/HardwareCounter.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdio>

#include <string>

namespace demo = vernier::bench::demo::cache_friendly_demo;

using vernier::bench::demo::test::HardwareCounter;
using vernier::bench::demo::test::HardwareEvent;
using vernier::bench::demo::test::joinReasons;
using vernier::bench::demo::test::Reading;
using vernier::bench::demo::test::scalingNote;

/* ----------------------------- API Tests ----------------------------- */

/** @test Both layouts give the same sum, and it is the particles' positions added up */
TEST(CacheFriendlySumTest, LayoutsAgree) {
  for (const std::size_t COUNT : {0, 1, 1000}) {
    const double STRUCTS = demo::sumPositionsAoS(demo::makeParticlesAoS(COUNT));
    const double ARRAYS = demo::sumPositionsSoA(demo::makeParticlesSoA(COUNT));
    EXPECT_EQ(STRUCTS, ARRAYS) << COUNT << " particles";
    EXPECT_EQ(ARRAYS, demo::positionSum(COUNT)) << COUNT << " particles";
  }
}

/* ----------------------------- Cache Miss Tests ----------------------------- */

/// Calls counted per layout.
constexpr int CALLS = 10;

/// The structs must miss at least this many times as often as the arrays. With
/// lines of 64 bytes the sum reads about one per particle from the structs, two
/// where a position crosses a boundary, and three for eight particles from the
/// arrays, 2.7 times fewer; a processor that fetches the arrays' lines ahead of
/// the loop counts fewer misses still.
constexpr double MIN_MISS_RATIO = 2.0;

/** @test The sum over the structs misses the first-level cache more than the one over the arrays */
TEST(CacheFriendlyMissTest, ArraysMissLess) {
  HardwareCounter misses(HardwareEvent::L1D_LOAD_MISSES);
  if (!misses.isOpen()) {
    GTEST_SKIP() << "cannot count L1-dcache-load-misses here: " << misses.failure();
  }

  const auto STRUCTS = demo::makeParticlesAoS(demo::PARTICLE_COUNT);
  const auto ARRAYS = demo::makeParticlesSoA(demo::PARTICLE_COUNT);
  volatile double sink = 0.0;

  const Reading STRUCT_MISSES =
      misses.perCall(CALLS, [&] { sink = demo::sumPositionsAoS(STRUCTS); });
  const Reading ARRAY_MISSES = misses.perCall(CALLS, [&] { sink = demo::sumPositionsSoA(ARRAYS); });
  const std::string NOT_COUNTED =
      joinReasons({STRUCT_MISSES.whyNotCounted(false), ARRAY_MISSES.whyNotCounted(false)});
  if (!NOT_COUNTED.empty()) {
    GTEST_SKIP() << "could not count L1-dcache-load-misses here: " << NOT_COUNTED;
  }

  std::printf("[CacheFriendlyMissTest.ArraysMissLess]  structs %.0f%s  arrays %.0f%s  "
              "L1-dcache-load-misses/call\n",
              STRUCT_MISSES.value, scalingNote(STRUCT_MISSES).c_str(), ARRAY_MISSES.value,
              scalingNote(ARRAY_MISSES).c_str());
  EXPECT_GT(STRUCT_MISSES.value, MIN_MISS_RATIO * ARRAY_MISSES.value)
      << "the layout no longer decides how often the sum misses the cache";
}
