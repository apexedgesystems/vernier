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
 *  - The description belongs to one BENCH_ABI_VERSION: the member count, in
 *    a structured binding that does not compile when it changes, and each
 *    member's type and place directly after the one before it. A failure or
 *    compile error here means the layout changed: raise BENCH_ABI_VERSION in
 *    PerfAbi.hpp, then describe the new layout here and in PerfAbi_uTest.cpp.
 */

#include "src/bench/inc/PerfAbi.hpp"
#include "src/bench/inc/PerfGpuHarness.hpp"
#include "src/bench/inc/PerfGpuStats.hpp"

#include <gtest/gtest.h>

#include <cstddef>

#include <string>
#include <type_traits>
#include <vector>

using vernier::bench::BENCH_ABI_VERSION;
using vernier::bench::GpuStats;
using vernier::bench::MultiGpuResult;
using vernier::bench::PerfGpuResult;

// offsetof on a struct with std::string members is conditionally supported;
// every toolchain this project builds with supports it.
#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Winvalid-offsetof"
#endif

namespace {

/// One pinned member: its name, where it is, how big it is, how it aligns.
struct Member {
  const char* name;
  std::size_t offset;
  std::size_t size;
  std::size_t align;
};

// Records a member and refuses to compile if its type changed.
#define VERNIER_PINNED_MEMBER(Struct, member, Type)                                                \
  (static_cast<void>(sizeof(char[std::is_same_v<decltype(Struct::member), Type> ? 1 : -1])),       \
   Member{#member, offsetof(Struct, member), sizeof(Type), alignof(Type)})

/// Expects @p members to be packed back to back from offset 0, in this order.
template <std::size_t N> void expectContiguousFromZero(const Member (&members)[N]) {
  std::size_t prevEnd = 0;
  const char* prevName = "(start of struct)";
  for (const Member& m : members) {
    EXPECT_EQ(m.offset, (prevEnd + m.align - 1) / m.align * m.align)
        << "'" << m.name << "' does not directly follow '" << prevName
        << "': a member was inserted, removed or reordered before it";
    prevEnd = m.offset + m.size;
    prevName = m.name;
  }
}

} // namespace

static_assert(BENCH_ABI_VERSION == 9,
              "BENCH_ABI_VERSION changed: update the member bindings, tables and sizes in this "
              "file to the layout of the new version, then update this assertion");

/** @test PerfGpuResult has exactly the members of this ABI version, in this order */
TEST(PerfGpuResultLayoutTest, HasExactlyTheMembersOfThisAbiVersion) {
  [[maybe_unused]] const auto MEMBERS = [](PerfGpuResult& o) {
    [[maybe_unused]] auto& [stats, kernelTimeUs, transferTimeUs, totalTimeUs, callsPerSecond,
                            speedupVsCpu, label, deviceId] = o;
  };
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
  expectContiguousFromZero(PINNED);
}

/** @test MultiGpuResult has exactly the members of this ABI version, in this order */
TEST(PerfGpuResultLayoutTest, MultiGpuResultHasExactlyTheMembersOfThisAbiVersion) {
  [[maybe_unused]] const auto MEMBERS = [](MultiGpuResult& o) {
    [[maybe_unused]] auto& [perDevice, aggregatedStats, totalSpeedupVsCpu, label] = o;
  };
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(MultiGpuResult, perDevice, std::vector<PerfGpuResult>),
      VERNIER_PINNED_MEMBER(MultiGpuResult, aggregatedStats, GpuStats),
      VERNIER_PINNED_MEMBER(MultiGpuResult, totalSpeedupVsCpu, double),
      VERNIER_PINNED_MEMBER(MultiGpuResult, label, std::string),
  };
  expectContiguousFromZero(PINNED);
}

#if defined(__GLIBCXX__) && defined(__LP64__)
/** @test On 64-bit libstdc++ both results have this version's sizes */
TEST(PerfGpuResultLayoutTest, SizesOfThisAbiVersion) {
  EXPECT_EQ(sizeof(PerfGpuResult), 584U);
  EXPECT_EQ(sizeof(MultiGpuResult), 568U);
}
#endif
