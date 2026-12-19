/**
 * @file PerfGpuResultLayout_uTest.cpp
 * @brief Unit tests for the layout of the results libbench_cuda hands back:
 * PerfGpuResult and MultiGpuResult.
 *
 * Notes:
 *  - Declared beside the CUDA runtime's types (PerfGpuHarness.hpp), so they
 *    are described here, in the GPU build, and not with the other shared
 *    structs in PerfAbi_uTest.cpp; GpuStats, which both embed, is described
 *    there.
 *  - The description belongs to one BENCH_ABI_VERSION: each type's member
 *    count, and each member's type and place directly after the one before it
 *    (AbiLayout.hpp). A failure or compile error here means the layout
 *    changed: raise BENCH_ABI_VERSION in PerfAbi.hpp, then describe the new
 *    layout here and in PerfAbi_uTest.cpp.
 */

#include "src/bench/inc/PerfAbi.hpp"
#include "src/bench/inc/PerfGpuHarness.hpp"
#include "src/bench/inc/PerfGpuStats.hpp"

#include "src/bench/utst/AbiLayout.hpp"

#include <gtest/gtest.h>

#include <cstddef>

#include <string>
#include <vector>

using vernier::bench::BENCH_ABI_VERSION;
using vernier::bench::GpuStats;
using vernier::bench::MultiGpuResult;
using vernier::bench::PerfGpuResult;

using vernier::bench::test::expectContiguousFrom;
using vernier::bench::test::Member;

static_assert(BENCH_ABI_VERSION == 9,
              "BENCH_ABI_VERSION changed: update the member bindings, tables and sizes in this "
              "file to the layout of the new version, then update this assertion");

/** @test PerfGpuResult has exactly the members of this ABI version, in this order */
TEST(PerfGpuResultLayoutTest, HasExactlyTheMembersOfThisAbiVersion) {
  VERNIER_MEMBER_COUNT(PerfGpuResult, stats, kernelTimeUs, transferTimeUs, totalTimeUs,
                       callsPerSecond, speedupVsCpu, label, deviceId);
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(PerfGpuResult, stats, GpuStats),
      VERNIER_PINNED_MEMBER(PerfGpuResult, kernelTimeUs, double),
      VERNIER_PINNED_MEMBER(PerfGpuResult, transferTimeUs, double),
      VERNIER_PINNED_MEMBER(PerfGpuResult, totalTimeUs, double),
      VERNIER_PINNED_MEMBER(PerfGpuResult, callsPerSecond, double),
      VERNIER_PINNED_MEMBER(PerfGpuResult, speedupVsCpu, double),
      VERNIER_PINNED_MEMBER(PerfGpuResult, label, std::string),
      VERNIER_PINNED_MEMBER(PerfGpuResult, deviceId, int),
  };
  expectContiguousFrom(0, PINNED);
}

/** @test MultiGpuResult has exactly the members of this ABI version, in this order */
TEST(PerfGpuResultLayoutTest, MultiGpuResultHasExactlyTheMembersOfThisAbiVersion) {
  VERNIER_MEMBER_COUNT(MultiGpuResult, perDevice, aggregatedStats, totalSpeedupVsCpu, label);
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(MultiGpuResult, perDevice, std::vector<PerfGpuResult>),
      VERNIER_PINNED_MEMBER(MultiGpuResult, aggregatedStats, GpuStats),
      VERNIER_PINNED_MEMBER(MultiGpuResult, totalSpeedupVsCpu, double),
      VERNIER_PINNED_MEMBER(MultiGpuResult, label, std::string),
  };
  expectContiguousFrom(0, PINNED);
}

#if defined(__GLIBCXX__) && defined(__LP64__)
/** @test On 64-bit libstdc++ both results have this version's sizes */
TEST(PerfGpuResultLayoutTest, SizesOfThisAbiVersion) {
  EXPECT_EQ(sizeof(PerfGpuResult), 584U);
  EXPECT_EQ(sizeof(MultiGpuResult), 568U);
}
#endif
