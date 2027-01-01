/**
 * @file PerfAbi_uTest.cpp
 * @brief Unit tests for the layout libbench shares with its consumers, and
 * for the start-up check that compares both sides of it.
 *
 * Notes:
 *  - libbench and libbench_cuda read, copy and hand back PerfConfig, Stats and
 *    PerfGpuConfig objects laid out by header-inline code compiled into the
 *    consumer, so the layout is part of the shared libraries' ABI even though
 *    no symbol names it.
 *  - The layout described here belongs to one BENCH_ABI_VERSION. The member
 *    count is fixed at compile time (a structured binding names every member),
 *    each binding must be the expected member, and each member must start
 *    exactly where the previous one ends (rounded up to its alignment) and keep
 *    its type. Together that fails for a member added anywhere, including
 *    into padding where sizeof cannot show it, removed, reordered or retyped.
 *  - A failure or compile error here means the layout changed: put a new
 *    member at the end of its struct, raise BENCH_ABI_VERSION in PerfAbi.hpp,
 *    then describe the new layout here.
 */

#include "src/bench/inc/PerfAbi.hpp"

#include "src/bench/inc/PerfConfig.hpp"
#include "src/bench/inc/PerfGpuConfig.hpp"
#include "src/bench/inc/PerfGpuStats.hpp"
#include "src/bench/inc/PerfHarness.hpp"
#include "src/bench/inc/PerfStats.hpp"
#include "src/bench/inc/PerfRegistry.hpp"
#include "src/bench/inc/ProfilerBpftrace.hpp"
#include "src/bench/inc/ProfilerGperf.hpp"
#include "src/bench/inc/ProfilerJemalloc.hpp"
#include "src/bench/inc/ProfilerNsight.hpp"
#include "src/bench/inc/ProfilerOffCpu.hpp"
#include "src/bench/inc/ProfilerRAPL.hpp"
#include "src/bench/src/PerfGpuAbi.cu" // libbench_cuda's side of the check; it makes no CUDA call

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>

#include <mutex>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

using vernier::bench::BENCH_ABI_MISMATCH_EXIT_CODE;
using vernier::bench::BENCH_ABI_VERSION;
using vernier::bench::BpftracePlan;
using vernier::bench::checkBenchAbi;
using vernier::bench::checkBenchGpuAbi;
using vernier::bench::GperfProfiler;
using vernier::bench::JemallocProfiler;
using vernier::bench::NsightProfiler;
using vernier::bench::OffCpuPlan;
using vernier::bench::PerfConfig;
using vernier::bench::PerfGpuConfig;
using vernier::bench::PerfRow;
using vernier::bench::PerfSummaryEntry;
using vernier::bench::RAPLProfiler;
using vernier::bench::Stats;
using vernier::bench::UnifiedMemoryProfile;
using vernier::bench::detail::AbiField;
using vernier::bench::detail::abiMismatchMessage;
using vernier::bench::detail::gperfProfilerSize;

// offsetof on a struct with std::string members is conditionally supported;
// every toolchain this project builds with supports it, and the alternative
// (member-pointer arithmetic on a live object) says the same thing less clearly.
#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Winvalid-offsetof"
#endif

namespace {

/// Where a member of alignment @p align starts when it directly follows a
/// member that ends at @p prevEnd.
constexpr std::size_t startAfter(std::size_t prevEnd, std::size_t align) {
  return (prevEnd + align - 1) / align * align;
}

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
    EXPECT_EQ(m.offset, startAfter(prevEnd, m.align))
        << "'" << m.name << "' does not directly follow '" << prevName
        << "': a member was inserted, removed or reordered ahead of the append-only tail";
    prevEnd = m.offset + m.size;
    prevName = m.name;
  }
}

} // namespace

// The tables and bindings below describe this version and no other. Version 3
// changed Profiler's virtual functions (AbiProfilerInterface.cmake holds that
// change) and version 4 the members of JemallocProfiler and OffCpuProfiler,
// none a member of these structs, whose layout is version 2's.
// JemallocProfiler's size is pinned with theirs.
// Version 5 appended two members to UnifiedMemoryProfile, which GpuStats
// carries in the results libbench_cuda hands back (pinned below); PerfConfig,
// Stats and PerfGpuConfig keep version 2's layout.
// Version 6 changed RAPLProfiler's members. No table here describes those
// profilers' members; RAPLProfiler's size is pinned with the structs' sizes.
// Version 7 appended PerfRow::timed and PerfSummaryEntry::timed, the rows the
// libraries publish through PerfRegistry, and dropped NsightProfiler's replay
// toggles; their sizes are pinned with the others.
// Version 8 made GperfProfiler's members the same whatever headers a
// benchmark is compiled with; its size is pinned with the others.
// Version 9 dropped BpftracePlan::outputDir and gave OffCpuPlan a reader of
// the PID namespace; both plans' sizes are pinned with the others.
// Version 11 has the watchdog record each arming in variables the program and
// libbench_cuda share; the sizes of the watchdog's state are pinned with the
// others.
static_assert(BENCH_ABI_VERSION == 11,
              "BENCH_ABI_VERSION changed: update the member bindings, tables and sizes in this "
              "file to the layout of the new version, then update this assertion");

/* ----------------------------- PerfConfig Layout Tests ----------------------------- */

/** @test PerfConfig has exactly the members of this ABI version, in this order */
TEST(PerfConfigLayoutTest, HasExactlyTheMembersOfThisAbiVersion) {
  const PerfConfig CFG;
  // Does not compile when the number of members changes, wherever the new
  // member sits. See the file comment for what to do then.
  const auto& [cycles, repeats, warmup, threads, msgBytes, console, nonBlocking, minLevel, csv,
               profileTool, profileArgs, bpfScripts, artifactRoot, profileFrequency, profileAnalyze,
               profileTestTimeoutSecs, quickMode, targetTimeUs] = CFG;
  EXPECT_EQ(static_cast<const void*>(&cycles), &CFG.cycles);
  EXPECT_EQ(static_cast<const void*>(&repeats), &CFG.repeats);
  EXPECT_EQ(static_cast<const void*>(&warmup), &CFG.warmup);
  EXPECT_EQ(static_cast<const void*>(&threads), &CFG.threads);
  EXPECT_EQ(static_cast<const void*>(&msgBytes), &CFG.msgBytes);
  EXPECT_EQ(static_cast<const void*>(&console), &CFG.console);
  EXPECT_EQ(static_cast<const void*>(&nonBlocking), &CFG.nonBlocking);
  EXPECT_EQ(static_cast<const void*>(&minLevel), &CFG.minLevel);
  EXPECT_EQ(static_cast<const void*>(&csv), &CFG.csv);
  EXPECT_EQ(static_cast<const void*>(&profileTool), &CFG.profileTool);
  EXPECT_EQ(static_cast<const void*>(&profileArgs), &CFG.profileArgs);
  EXPECT_EQ(static_cast<const void*>(&bpfScripts), &CFG.bpfScripts);
  EXPECT_EQ(static_cast<const void*>(&artifactRoot), &CFG.artifactRoot);
  EXPECT_EQ(static_cast<const void*>(&profileFrequency), &CFG.profileFrequency);
  EXPECT_EQ(static_cast<const void*>(&profileAnalyze), &CFG.profileAnalyze);
  EXPECT_EQ(static_cast<const void*>(&profileTestTimeoutSecs), &CFG.profileTestTimeoutSecs);
  EXPECT_EQ(static_cast<const void*>(&quickMode), &CFG.quickMode);
  EXPECT_EQ(static_cast<const void*>(&targetTimeUs), &CFG.targetTimeUs);
}

/** @test Members the 1.0.3 library knows keep their order, types and offsets */
TEST(PerfConfigLayoutTest, ReleasedMembersStayWhereTheLibraryReadsThem) {
  const Member RELEASED[] = {
      VERNIER_PINNED_MEMBER(PerfConfig, cycles, int),
      VERNIER_PINNED_MEMBER(PerfConfig, repeats, int),
      VERNIER_PINNED_MEMBER(PerfConfig, warmup, int),
      VERNIER_PINNED_MEMBER(PerfConfig, threads, int),
      VERNIER_PINNED_MEMBER(PerfConfig, msgBytes, int),
      VERNIER_PINNED_MEMBER(PerfConfig, console, bool),
      VERNIER_PINNED_MEMBER(PerfConfig, nonBlocking, bool),
      VERNIER_PINNED_MEMBER(PerfConfig, minLevel, std::string),
      VERNIER_PINNED_MEMBER(PerfConfig, csv, std::optional<std::string>),
      VERNIER_PINNED_MEMBER(PerfConfig, profileTool, std::string),
      VERNIER_PINNED_MEMBER(PerfConfig, profileArgs, std::string),
      VERNIER_PINNED_MEMBER(PerfConfig, bpfScripts, std::vector<std::string>),
      VERNIER_PINNED_MEMBER(PerfConfig, artifactRoot, std::string),
      VERNIER_PINNED_MEMBER(PerfConfig, profileFrequency, int),
      VERNIER_PINNED_MEMBER(PerfConfig, profileAnalyze, bool),
      VERNIER_PINNED_MEMBER(PerfConfig, profileTestTimeoutSecs, int),
      VERNIER_PINNED_MEMBER(PerfConfig, quickMode, bool),
  };
  expectContiguousFromZero(RELEASED);
}

/** @test Members added since 1.0.3 follow the released ones, in the order they were added */
TEST(PerfConfigLayoutTest, NewMembersAreAppended) {
  const Member TAIL[] = {
      VERNIER_PINNED_MEMBER(PerfConfig, quickMode, bool),
      VERNIER_PINNED_MEMBER(PerfConfig, targetTimeUs, int),
  };
  EXPECT_EQ(TAIL[1].offset, startAfter(TAIL[0].offset + TAIL[0].size, TAIL[1].align))
      << "'targetTimeUs' must directly follow 'quickMode', the last 1.0.3 member";
}

#if defined(__GLIBCXX__) && defined(__LP64__)
/** @test On 64-bit libstdc++ the shared structs, JemallocProfiler, RAPLProfiler,
 * GperfProfiler, the bpftrace and offcpu plans and the watchdog's state have
 * this version's sizes */
TEST(PerfConfigLayoutTest, SizesOfThisAbiVersion) {
  EXPECT_EQ(sizeof(PerfConfig), 240U);
  EXPECT_EQ(sizeof(Stats), 80U);
  EXPECT_EQ(sizeof(PerfGpuConfig), 40U);
  EXPECT_EQ(sizeof(UnifiedMemoryProfile), 56U);
  // A benchmark can construct a JemallocProfiler itself: it sizes the object
  // from its own header and libbench's constructor builds it there, so its
  // members are part of this version's layout. A change that moves the size
  // fails here: raise BENCH_ABI_VERSION, then pin the new size.
  EXPECT_EQ(sizeof(JemallocProfiler), 56U);
  // A benchmark can construct a RAPLProfiler itself: it sizes the object from
  // its own header, the library's constructor builds it there, and the
  // header's inline destructor takes it apart, so its members belong to this
  // version's layout although no compared size shows them. A change that
  // moves its size fails here: raise BENCH_ABI_VERSION, then pin the new
  // size. A member that fits into padding leaves the size alone; only the
  // version shows that.
  EXPECT_EQ(sizeof(RAPLProfiler), 120U);
  // A benchmark can construct a GperfProfiler itself, as it can the two
  // above. Its members are the same whatever headers the benchmark is
  // compiled with (AbiGperfLayoutTest compiles one without gperftools'). A
  // change that moves its size fails here: raise BENCH_ABI_VERSION, then pin
  // the new size.
  EXPECT_EQ(sizeof(GperfProfiler), 400U);
  EXPECT_EQ(gperfProfilerSize(), sizeof(GperfProfiler));
  // The rows libbench and libbench_cuda publish through PerfRegistry, which
  // header code builds and reads, and the Nsight backend, which a benchmark
  // can construct as it can a RAPLProfiler. Version 7 appended `timed` to both
  // rows and dropped the backend's replay toggles.
  EXPECT_EQ(sizeof(PerfRow), 856U);
  EXPECT_EQ(sizeof(PerfSummaryEntry), 80U);
  EXPECT_EQ(sizeof(NsightProfiler), 320U);
  // The plans BpftraceProfiler and OffCpuProfiler take: a benchmark can build
  // one and hand it to the profiler's constructor, which reads its members.
  // Version 9 dropped BpftracePlan::outputDir and gave OffCpuPlan its
  // namespace reader.
  EXPECT_EQ(sizeof(BpftracePlan), 384U);
  EXPECT_EQ(sizeof(OffCpuPlan), 296U);
  // The watchdog's state, one of each in the process: the program arms it
  // from the header, and so does libbench_cuda around a CPU baseline. A change
  // that moves a size fails here: raise BENCH_ABI_VERSION, then pin the new
  // one. The mutex's own size differs between machines.
  namespace perf_watchdog = vernier::bench::perf_watchdog;
  EXPECT_EQ(sizeof(perf_watchdog::State), sizeof(std::mutex) + 272U);
  EXPECT_EQ(sizeof(perf_watchdog::Armed), 196U);
#if VERNIER_WATCHDOG_TIMER
  EXPECT_EQ(sizeof(perf_watchdog::TimerState), 224U);
#endif
}

/** @test The rows end with `timed`, version 7's member, true unless set otherwise */
TEST(PerfRowLayoutTest, TimedIsTheLastMemberAndDefaultsToTrue) {
  EXPECT_EQ(offsetof(PerfRow, timed), offsetof(PerfRow, label) + sizeof(std::string));
  EXPECT_EQ(offsetof(PerfSummaryEntry, timed),
            offsetof(PerfSummaryEntry, cvThreshold) + sizeof(double));
  EXPECT_TRUE(PerfRow{}.timed);
  EXPECT_TRUE(PerfSummaryEntry{}.timed);
}

/** @test On 64-bit libstdc++ the library-read members sit at the offsets measured in 1.0.3 */
TEST(PerfConfigLayoutTest, MatchesOffsetsMeasuredInReleasedLibrary) {
  EXPECT_EQ(offsetof(PerfConfig, minLevel), 24U);
  EXPECT_EQ(offsetof(PerfConfig, csv), 56U);
  EXPECT_EQ(offsetof(PerfConfig, profileTool), 96U);
  EXPECT_EQ(offsetof(PerfConfig, profileArgs), 128U);
  EXPECT_EQ(offsetof(PerfConfig, bpfScripts), 160U);
  EXPECT_EQ(offsetof(PerfConfig, artifactRoot), 184U);
  EXPECT_EQ(offsetof(PerfConfig, profileFrequency), 216U);
  EXPECT_EQ(offsetof(PerfConfig, profileAnalyze), 220U);
}
#endif

/* ----------------------------- Stats Layout Tests ----------------------------- */

/** @test Stats has exactly the members of this ABI version, in this order */
TEST(StatsLayoutTest, HasExactlyTheMembersOfThisAbiVersion) {
  const Stats STATS;
  const auto& [median, p10, p90, p99, p999, min, max, mean, stddev, cv] = STATS;
  EXPECT_EQ(&median, &STATS.median);
  EXPECT_EQ(&p10, &STATS.p10);
  EXPECT_EQ(&p90, &STATS.p90);
  EXPECT_EQ(&p99, &STATS.p99);
  EXPECT_EQ(&p999, &STATS.p999);
  EXPECT_EQ(&min, &STATS.min);
  EXPECT_EQ(&max, &STATS.max);
  EXPECT_EQ(&mean, &STATS.mean);
  EXPECT_EQ(&stddev, &STATS.stddev);
  EXPECT_EQ(&cv, &STATS.cv);
  EXPECT_EQ(sizeof(Stats), 10 * sizeof(double)) << "no room for a member the binding cannot see";
}

/** @test Stats members keep their order and types */
TEST(StatsLayoutTest, MembersStayInOrder) {
  // libbench reads only `median`; libbench_cuda embeds the whole struct in the
  // results it hands back, so every member's place matters there.
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(Stats, median, double), VERNIER_PINNED_MEMBER(Stats, p10, double),
      VERNIER_PINNED_MEMBER(Stats, p90, double),    VERNIER_PINNED_MEMBER(Stats, p99, double),
      VERNIER_PINNED_MEMBER(Stats, p999, double),   VERNIER_PINNED_MEMBER(Stats, min, double),
      VERNIER_PINNED_MEMBER(Stats, max, double),    VERNIER_PINNED_MEMBER(Stats, mean, double),
      VERNIER_PINNED_MEMBER(Stats, stddev, double), VERNIER_PINNED_MEMBER(Stats, cv, double),
  };
  expectContiguousFromZero(PINNED);
}

/* ----------------------------- PerfGpuConfig Layout Tests ----------------------------- */

/** @test PerfGpuConfig has exactly the members of this ABI version, in this order */
TEST(PerfGpuConfigLayoutTest, HasExactlyTheMembersOfThisAbiVersion) {
  const PerfGpuConfig GPU;
  const auto& [gpuWarmup, memStrategy, captureOccupancy, captureClockSpeeds, captureMemoryBandwidth,
               captureUnifiedMemory, deviceId, useHighPriorityStream, minSpeedupVsCpu,
               maxTransferOverhead] = GPU;
  EXPECT_EQ(static_cast<const void*>(&gpuWarmup), &GPU.gpuWarmup);
  EXPECT_EQ(static_cast<const void*>(&memStrategy), &GPU.memStrategy);
  EXPECT_EQ(static_cast<const void*>(&captureOccupancy), &GPU.captureOccupancy);
  EXPECT_EQ(static_cast<const void*>(&captureClockSpeeds), &GPU.captureClockSpeeds);
  EXPECT_EQ(static_cast<const void*>(&captureMemoryBandwidth), &GPU.captureMemoryBandwidth);
  EXPECT_EQ(static_cast<const void*>(&captureUnifiedMemory), &GPU.captureUnifiedMemory);
  EXPECT_EQ(static_cast<const void*>(&deviceId), &GPU.deviceId);
  EXPECT_EQ(static_cast<const void*>(&useHighPriorityStream), &GPU.useHighPriorityStream);
  EXPECT_EQ(static_cast<const void*>(&minSpeedupVsCpu), &GPU.minSpeedupVsCpu);
  EXPECT_EQ(static_cast<const void*>(&maxTransferOverhead), &GPU.maxTransferOverhead);
}

/** @test PerfGpuConfig members keep their order and types */
TEST(PerfGpuConfigLayoutTest, MembersStayInOrder) {
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(PerfGpuConfig, gpuWarmup, int),
      VERNIER_PINNED_MEMBER(PerfGpuConfig, memStrategy, PerfGpuConfig::MemoryStrategy),
      VERNIER_PINNED_MEMBER(PerfGpuConfig, captureOccupancy, bool),
      VERNIER_PINNED_MEMBER(PerfGpuConfig, captureClockSpeeds, bool),
      VERNIER_PINNED_MEMBER(PerfGpuConfig, captureMemoryBandwidth, bool),
      VERNIER_PINNED_MEMBER(PerfGpuConfig, captureUnifiedMemory, bool),
      VERNIER_PINNED_MEMBER(PerfGpuConfig, deviceId, int),
      VERNIER_PINNED_MEMBER(PerfGpuConfig, useHighPriorityStream, bool),
      VERNIER_PINNED_MEMBER(PerfGpuConfig, minSpeedupVsCpu, double),
      VERNIER_PINNED_MEMBER(PerfGpuConfig, maxTransferOverhead, double),
  };
  expectContiguousFromZero(PINNED);
}

/* ----------------------------- UnifiedMemoryProfile Layout Tests ----------------------------- */

/** @test UnifiedMemoryProfile has exactly the members of this ABI version, in this order */
TEST(UnifiedMemoryProfileLayoutTest, HasExactlyTheMembersOfThisAbiVersion) {
  const UnifiedMemoryProfile UM;
  const auto& [pageFaults, h2dMigrations, d2hMigrations, migrationTimeUs, thrashingEvents, h2dBytes,
               d2hBytes] = UM;
  EXPECT_EQ(static_cast<const void*>(&pageFaults), &UM.pageFaults);
  EXPECT_EQ(static_cast<const void*>(&h2dMigrations), &UM.h2dMigrations);
  EXPECT_EQ(static_cast<const void*>(&d2hMigrations), &UM.d2hMigrations);
  EXPECT_EQ(static_cast<const void*>(&migrationTimeUs), &UM.migrationTimeUs);
  EXPECT_EQ(static_cast<const void*>(&thrashingEvents), &UM.thrashingEvents);
  EXPECT_EQ(static_cast<const void*>(&h2dBytes), &UM.h2dBytes);
  EXPECT_EQ(static_cast<const void*>(&d2hBytes), &UM.d2hBytes);
}

/** @test UnifiedMemoryProfile members keep their order and types; version 5's byte counts are
 * appended */
TEST(UnifiedMemoryProfileLayoutTest, MembersStayInOrder) {
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(UnifiedMemoryProfile, pageFaults, size_t),
      VERNIER_PINNED_MEMBER(UnifiedMemoryProfile, h2dMigrations, size_t),
      VERNIER_PINNED_MEMBER(UnifiedMemoryProfile, d2hMigrations, size_t),
      VERNIER_PINNED_MEMBER(UnifiedMemoryProfile, migrationTimeUs, double),
      VERNIER_PINNED_MEMBER(UnifiedMemoryProfile, thrashingEvents, size_t),
      VERNIER_PINNED_MEMBER(UnifiedMemoryProfile, h2dBytes, size_t),
      VERNIER_PINNED_MEMBER(UnifiedMemoryProfile, d2hBytes, size_t),
  };
  expectContiguousFromZero(PINNED);
}

/* ----------------------------- API Tests ----------------------------- */

class BenchAbiCheckTest : public ::testing::Test {
protected:
  std::string savedStyle_;

  // The failing path ends the process; the child re-executes the binary so
  // threads left behind by other tests in this process cannot leak into it.
  void SetUp() override {
    savedStyle_ = GTEST_FLAG_GET(death_test_style);
    GTEST_FLAG_SET(death_test_style, "threadsafe");
  }

  void TearDown() override { GTEST_FLAG_SET(death_test_style, savedStyle_); }
};

/** @test Returns for the values this test binary and libbench were both built with */
TEST_F(BenchAbiCheckTest, MatchingBuildPasses) {
  checkBenchAbi(BENCH_ABI_VERSION, sizeof(PerfConfig), sizeof(Stats));
  vernier::bench::ensureBenchAbi();
  vernier::bench::ensureBenchAbi();
  SUCCEED() << "both calls returned";
}

/** @test A benchmark whose PerfConfig is larger than the library's is refused, naming both sizes */
TEST_F(BenchAbiCheckTest, LargerPerfConfigIsRefused) {
  const std::string EXPECTED = "sizeof\\(PerfConfig\\): benchmark " +
                               std::to_string(sizeof(PerfConfig) + sizeof(std::string)) +
                               ", library " + std::to_string(sizeof(PerfConfig)) + "\\)";
  EXPECT_EXIT(
      checkBenchAbi(BENCH_ABI_VERSION, sizeof(PerfConfig) + sizeof(std::string), sizeof(Stats)),
      ::testing::ExitedWithCode(BENCH_ABI_MISMATCH_EXIT_CODE), EXPECTED);
}

/** @test A benchmark whose Stats is larger than the library's is refused, naming both sizes */
TEST_F(BenchAbiCheckTest, LargerStatsIsRefused) {
  const std::string EXPECTED = "sizeof\\(Stats\\): benchmark " +
                               std::to_string(sizeof(Stats) + sizeof(double)) + ", library " +
                               std::to_string(sizeof(Stats)) + "\\)";
  EXPECT_EXIT(checkBenchAbi(BENCH_ABI_VERSION, sizeof(PerfConfig), sizeof(Stats) + sizeof(double)),
              ::testing::ExitedWithCode(BENCH_ABI_MISMATCH_EXIT_CODE), EXPECTED);
}

/** @test A different ABI version prints both values and exits with the mismatch status */
TEST_F(BenchAbiCheckTest, VersionMismatchReportsBothSidesAndExits) {
  const std::string EXPECTED = "^\\[bench\\] ABI mismatch: this benchmark and the libbench it "
                               "loaded were built from different vernier headers \\(ABI version: "
                               "benchmark " +
                               std::to_string(BENCH_ABI_VERSION + 1) + ", library " +
                               std::to_string(BENCH_ABI_VERSION) +
                               "\\)\\. Rebuild the benchmark against this libbench, or load the "
                               "libbench that matches the benchmark's headers\\. Exiting\\.\n$";
  EXPECT_EXIT(checkBenchAbi(BENCH_ABI_VERSION + 1, sizeof(PerfConfig), sizeof(Stats)),
              ::testing::ExitedWithCode(BENCH_ABI_MISMATCH_EXIT_CODE), EXPECTED);
}

/**
 * @test The GPU guard's check, libbench's side and then libbench_cuda's: a pair
 * built from these headers passes; a benchmark of an earlier version, and a
 * libbench_cuda of one, end the process with the mismatch status, all sizes
 * being equal.
 */
TEST_F(BenchAbiCheckTest, GpuGuardPassesItsOwnVersionAlone) {
  vernier::bench::ensureBenchGpuAbi();
  const auto MESSAGE = [](std::uint32_t benchmark) {
    return "the libbench_cuda it loaded were built from different vernier headers "
           "\\(ABI version: benchmark " +
           std::to_string(benchmark) + ", library " + std::to_string(BENCH_ABI_VERSION) + "\\)";
  };
  for (const std::uint32_t BENCHMARK : {BENCH_ABI_VERSION - 1, BENCH_ABI_VERSION + 1}) {
    EXPECT_EXIT(
        checkBenchGpuAbi(BENCHMARK, sizeof(PerfConfig), sizeof(PerfGpuConfig), sizeof(Stats)),
        ::testing::ExitedWithCode(BENCH_ABI_MISMATCH_EXIT_CODE), MESSAGE(BENCHMARK));
  }
}

/** @test A benchmark built with a smaller PerfConfig than the library reads is refused */
TEST_F(BenchAbiCheckTest, SmallerPerfConfigIsRefused) {
  const std::string EXPECTED = "sizeof\\(PerfConfig\\): benchmark " +
                               std::to_string(sizeof(PerfConfig) - sizeof(int)) + ", library " +
                               std::to_string(sizeof(PerfConfig)) + "\\)";
  EXPECT_EXIT(checkBenchAbi(BENCH_ABI_VERSION, sizeof(PerfConfig) - sizeof(int), sizeof(Stats)),
              ::testing::ExitedWithCode(BENCH_ABI_MISMATCH_EXIT_CODE), EXPECTED);
}

/** @test Every differing field appears in the one message, in order; equal fields do not */
TEST(AbiMismatchMessageTest, ListsEachDifferingFieldOnce) {
  const AbiField FIELDS[] = {
      {"ABI version", 2, 1},
      {"sizeof(A)", 40, 40},
      {"sizeof(B)", 32, 40},
      {"sizeof(C)", 88, 80},
  };
  const std::string MESSAGE = abiMismatchMessage("libbench_cuda", FIELDS, 4);
  EXPECT_NE(MESSAGE.find("(ABI version: benchmark 2, library 1; sizeof(B): benchmark 32, "
                         "library 40; sizeof(C): benchmark 88, library 80)"),
            std::string::npos)
      << MESSAGE;
  EXPECT_EQ(MESSAGE.find("sizeof(A)"), std::string::npos) << MESSAGE;
  EXPECT_NE(MESSAGE.find("the libbench_cuda it loaded"), std::string::npos) << MESSAGE;
  EXPECT_EQ(MESSAGE.back(), '\n');
  EXPECT_EQ(MESSAGE.find('\n'), MESSAGE.size() - 1) << "one line: " << MESSAGE;
}

/** @test Equal fields yield no message */
TEST(AbiMismatchMessageTest, EmptyWhenEveryFieldIsEqual) {
  const AbiField FIELDS[] = {
      {"ABI version", 1, 1},
      {"sizeof(A)", 40, 40},
  };
  EXPECT_TRUE(abiMismatchMessage("libbench", FIELDS, 2).empty());
  EXPECT_TRUE(abiMismatchMessage("libbench", nullptr, 0).empty());
}
