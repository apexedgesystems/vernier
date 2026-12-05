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
 *  - Every struct and profiler class whose layout PerfAbi.hpp governs is
 *    described here: the structs the libraries take in and hand back, the
 *    registry the rows go through, the RAPL plan and sources a benchmark builds
 *    and passes in, the readiness decision and every backend's plan a
 *    benchmark can build and pass to a planned constructor or factory, with
 *    the structs they hold, and every profiler class a benchmark can construct
 *    itself.
 *    PerfGpuResult and MultiGpuResult, declared with the CUDA runtime's types,
 *    are described in PerfGpuResultLayout_uTest.cpp, in the GPU build.
 *  - The profiler classes and the registry keep their members private. This
 *    source alone is compiled without access checking (-fno-access-control)
 *    so the descriptions can name them. Clang then decomposes them in a
 *    structured binding too; GCC decomposes only accessible members whatever
 *    the flag, so a GCC build checks those classes' member tables and sizes
 *    and leaves their member count to the clang builds.
 *  - A failure or compile error here means the layout changed: put a new
 *    member at the end of its struct, raise BENCH_ABI_VERSION in PerfAbi.hpp,
 *    then describe the new layout here.
 */

#include "src/bench/inc/PerfAbi.hpp"

#include "src/bench/inc/PerfConfig.hpp"
#include "src/bench/inc/PerfGpuConfig.hpp"
#include "src/bench/inc/PerfGpuStats.hpp"
#include "src/bench/inc/PerfStats.hpp"
#include "src/bench/inc/PerfRegistry.hpp"
#include "src/bench/inc/ProfilerBpftrace.hpp"
#include "src/bench/inc/ProfilerCallgrind.hpp"
#include "src/bench/inc/ProfilerComputeSanitizer.hpp"
#include "src/bench/inc/ProfilerGperf.hpp"
#include "src/bench/inc/ProfilerHeaptrack.hpp"
#include "src/bench/inc/ProfilerHelgrind.hpp"
#include "src/bench/inc/ProfilerJemalloc.hpp"
#include "src/bench/inc/ProfilerMassif.hpp"
#include "src/bench/inc/ProfilerMemcheck.hpp"
#include "src/bench/inc/ProfilerNsight.hpp"
#include "src/bench/inc/ProfilerOffCpu.hpp"
#include "src/bench/inc/ProfilerPerf.hpp"
#include "src/bench/inc/ProfilerRAPL.hpp"
#include "src/bench/inc/ProfilerReadiness.hpp"
#include "src/bench/inc/ProfilerRocprof.hpp"
#include "src/bench/inc/ValgrindTool.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>

#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

using vernier::bench::BENCH_ABI_MISMATCH_EXIT_CODE;
using vernier::bench::BENCH_ABI_VERSION;
using vernier::bench::BpftracePlan;
using vernier::bench::BpftraceProfiler;
using vernier::bench::BpftraceRoute;
using vernier::bench::CallgrindProfiler;
using vernier::bench::checkBenchAbi;
using vernier::bench::ClockSpeedProfile;
using vernier::bench::ComputeSanitizerProfiler;
using vernier::bench::CuptiKernelStats;
using vernier::bench::EnvReport;
using vernier::bench::GperfModes;
using vernier::bench::GperfPlan;
using vernier::bench::GperfProfiler;
using vernier::bench::GperfRateSource;
using vernier::bench::GpuDeviceInfo;
using vernier::bench::GpuStats;
using vernier::bench::HeaptrackPlan;
using vernier::bench::HeaptrackProfiler;
using vernier::bench::HelgrindProfiler;
using vernier::bench::HelperStopResult;
using vernier::bench::JemallocPlan;
using vernier::bench::JemallocProfiler;
using vernier::bench::LaunchContext;
using vernier::bench::MassifProfiler;
using vernier::bench::MemcheckProfiler;
using vernier::bench::MemoryTransferProfile;
using vernier::bench::MultiGpuMetrics;
using vernier::bench::NsightMode;
using vernier::bench::NsightProfiler;
using vernier::bench::OccupancyMetrics;
using vernier::bench::OffCpuPlan;
using vernier::bench::OffCpuProfiler;
using vernier::bench::OwnedHelper;
using vernier::bench::P2PTransferProfile;
using vernier::bench::PerfConfig;
using vernier::bench::PerfGpuConfig;
using vernier::bench::PerfMode;
using vernier::bench::PerfPlan;
using vernier::bench::PerfRegistry;
using vernier::bench::PerfRow;
using vernier::bench::PerfStatProfiler;
using vernier::bench::PerfSummaryEntry;
using vernier::bench::PowerThermalProfile;
using vernier::bench::PrivilegeDecision;
using vernier::bench::PrivilegeRoute;
using vernier::bench::RaplPlan;
using vernier::bench::RAPLProfiler;
using vernier::bench::RaplSources;
using vernier::bench::ReadinessCause;
using vernier::bench::ReadinessContext;
using vernier::bench::ReadinessPlan;
using vernier::bench::ReadinessResult;
using vernier::bench::ReadinessStage;
using vernier::bench::RocprofPlan;
using vernier::bench::RocprofProfiler;
using vernier::bench::Stats;
using vernier::bench::UnifiedMemoryProfile;
using vernier::bench::bpftrace_tool::PidNamespaceId;
using vernier::bench::detail::AbiField;
using vernier::bench::detail::abiMismatchMessage;
using vernier::bench::detail::gperfProfilerSize;
using vernier::bench::valgrind_tool::ValgrindPlan;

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

/// Where the first member of a class with virtual functions starts, after
/// its pointer to the virtual table: a profiler class's or a plan's, whose
/// base classes have no members.
constexpr std::size_t AFTER_VPTR = sizeof(void*);

/// Expects @p members to be packed back to back from offset @p first, in this
/// order.
template <std::size_t N> void expectContiguousFrom(std::size_t first, const Member (&members)[N]) {
  std::size_t prevEnd = first;
  const char* prevName = "(start of struct)";
  for (const Member& m : members) {
    EXPECT_EQ(m.offset, startAfter(prevEnd, m.align))
        << "'" << m.name << "' does not directly follow '" << prevName
        << "': a member was inserted, removed or reordered before it";
    prevEnd = m.offset + m.size;
    prevName = m.name;
  }
}

/// Expects @p members to be packed back to back from offset 0, in this order.
template <std::size_t N> void expectContiguousFromZero(const Member (&members)[N]) {
  expectContiguousFrom(0, members);
}

// Clang decomposes the private members of a class in a structured binding
// when this source is compiled without access checking; GCC does not.
#if defined(__clang__)
#define VERNIER_COUNTS_PRIVATE_MEMBERS 1
#endif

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
// Version 9 added Profiler's endMeasure() slot (AbiProfilerInterface.cmake
// holds that change) and members to PerfStatProfiler, GperfProfiler,
// RAPLProfiler and OffCpuProfiler, and dropped the unread members of seven
// other profiler classes and of BpftracePlan; the pinned sizes are this
// version's.
static_assert(BENCH_ABI_VERSION == 9,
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
/** @test On 64-bit libstdc++ every struct and class this file describes has this version's size */
TEST(PerfConfigLayoutTest, SizesOfThisAbiVersion) {
  // What the libraries take in and hand back, and the registry the rows go
  // through. A member that fits into padding leaves a size alone; the member
  // descriptions show it.
  EXPECT_EQ(sizeof(PerfConfig), 240U);
  EXPECT_EQ(sizeof(Stats), 80U);
  EXPECT_EQ(sizeof(PerfGpuConfig), 40U);
  EXPECT_EQ(sizeof(UnifiedMemoryProfile), 56U);
  EXPECT_EQ(sizeof(PerfRow), 856U);
  EXPECT_EQ(sizeof(PerfSummaryEntry), 80U);
  EXPECT_EQ(sizeof(PerfRegistry), 88U);
  EXPECT_EQ(sizeof(GpuStats), 504U);
  EXPECT_EQ(sizeof(GpuDeviceInfo), 72U);
  EXPECT_EQ(sizeof(MemoryTransferProfile), 32U);
  EXPECT_EQ(sizeof(OccupancyMetrics), 32U);
  EXPECT_EQ(sizeof(ClockSpeedProfile), 20U);
  EXPECT_EQ(sizeof(PowerThermalProfile), 32U);
  EXPECT_EQ(sizeof(CuptiKernelStats), 56U);
  EXPECT_EQ(sizeof(MultiGpuMetrics), 40U);
  EXPECT_EQ(sizeof(P2PTransferProfile), 32U);
  EXPECT_EQ(sizeof(RaplPlan), 88U);
  EXPECT_EQ(sizeof(RaplSources), 64U);
  // The decision and each backend's plan a benchmark can pass in to build a
  // profiler, and the structs they hold.
  EXPECT_EQ(sizeof(ReadinessResult), 112U);
  EXPECT_EQ(sizeof(EnvReport), 72U);
  EXPECT_EQ(sizeof(PerfPlan), 48U);
  EXPECT_EQ(sizeof(GperfPlan), 104U);
  EXPECT_EQ(sizeof(GperfModes), 2U);
  EXPECT_EQ(sizeof(BpftracePlan), 408U);
  EXPECT_EQ(sizeof(BpftraceRoute), 232U);
  EXPECT_EQ(sizeof(PrivilegeDecision), 136U);
  EXPECT_EQ(sizeof(OffCpuPlan), 264U);
  EXPECT_EQ(sizeof(HeaptrackPlan), 16U);
  EXPECT_EQ(sizeof(ValgrindPlan), 16U);
  EXPECT_EQ(sizeof(RocprofPlan), 32U);
  EXPECT_EQ(sizeof(JemallocPlan), 80U);
  // A benchmark can construct each profiler class itself: it sizes the object
  // from its own header, a constructor of the library builds it there, and
  // the header's inline destructor takes it apart, so its members belong to
  // this version's layout although no compared size shows them.
  // GperfProfiler's members are the same whatever headers the benchmark is
  // compiled with (AbiGperfLayoutTest compiles one without gperftools').
#ifdef __linux__
  EXPECT_EQ(sizeof(PerfStatProfiler), 624U);
#endif
  EXPECT_EQ(sizeof(GperfProfiler), 408U);
  EXPECT_EQ(gperfProfilerSize(), sizeof(GperfProfiler));
  EXPECT_EQ(sizeof(BpftraceProfiler), 48U);
  EXPECT_EQ(sizeof(OffCpuProfiler), 528U);
  EXPECT_EQ(sizeof(CallgrindProfiler), 336U);
  EXPECT_EQ(sizeof(MassifProfiler), 40U);
  EXPECT_EQ(sizeof(MemcheckProfiler), 40U);
  EXPECT_EQ(sizeof(HelgrindProfiler), 40U);
  EXPECT_EQ(sizeof(HeaptrackProfiler), 56U);
  EXPECT_EQ(sizeof(JemallocProfiler), 56U);
  EXPECT_EQ(sizeof(RocprofProfiler), 40U);
  EXPECT_EQ(sizeof(RAPLProfiler), 144U);
  EXPECT_EQ(sizeof(NsightProfiler), 320U);
  EXPECT_EQ(sizeof(ComputeSanitizerProfiler), 80U);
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

/* ----------------------------- Row and Registry Layout Tests ----------------------------- */

// Each description from here on holds its type's member count, in a
// structured binding that does not compile when a member is added or removed
// (one in the tail padding included), and each member's type and place
// directly after the one before it; the sizes are pinned with the others
// above. A binding of private members compiles under clang only (see the
// file comment): elsewhere the member table and the size still hold.

/** @test PerfRow has exactly the members of this ABI version, in this order */
TEST(PerfRowLayoutTest, HasExactlyTheMembersOfThisAbiVersion) {
  [[maybe_unused]] const auto MEMBERS = [](PerfRow& o) {
    [[maybe_unused]] auto& [testName, cycles, repeats, warmup, threads, msgBytes, console,
                            nonBlocking, minLevel, stats, callsPerSecond, profileTool, profileDir,
                            timestamp, gitHash, hostname, platform, gpuModel, computeCapability,
                            kernelTimeUs, transferTimeUs, h2dBytes, d2hBytes, speedupVsCpu,
                            memBandwidthGBs, occupancy, smClockMHz, throttling, powerDrawW,
                            powerLimitW, temperatureC, temperatureDeltaC, cuptiKernelLaunches,
                            cuptiRegistersMedian, cuptiRegistersMax, cuptiStaticSmemBytes,
                            cuptiDynamicSmemBytes, deviceId, deviceCount, multiGpuEfficiency,
                            p2pBandwidthGBs, umPageFaults, umH2DMigrations, umD2HMigrations,
                            umMigrationTimeUs, umThrashing, stable, cvThreshold, label, timed] = o;
  };
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(PerfRow, testName, std::string),
      VERNIER_PINNED_MEMBER(PerfRow, cycles, int),
      VERNIER_PINNED_MEMBER(PerfRow, repeats, int),
      VERNIER_PINNED_MEMBER(PerfRow, warmup, int),
      VERNIER_PINNED_MEMBER(PerfRow, threads, int),
      VERNIER_PINNED_MEMBER(PerfRow, msgBytes, int),
      VERNIER_PINNED_MEMBER(PerfRow, console, bool),
      VERNIER_PINNED_MEMBER(PerfRow, nonBlocking, bool),
      VERNIER_PINNED_MEMBER(PerfRow, minLevel, std::string),
      VERNIER_PINNED_MEMBER(PerfRow, stats, Stats),
      VERNIER_PINNED_MEMBER(PerfRow, callsPerSecond, double),
      VERNIER_PINNED_MEMBER(PerfRow, profileTool, std::optional<std::string>),
      VERNIER_PINNED_MEMBER(PerfRow, profileDir, std::optional<std::string>),
      VERNIER_PINNED_MEMBER(PerfRow, timestamp, std::string),
      VERNIER_PINNED_MEMBER(PerfRow, gitHash, std::string),
      VERNIER_PINNED_MEMBER(PerfRow, hostname, std::string),
      VERNIER_PINNED_MEMBER(PerfRow, platform, std::string),
      VERNIER_PINNED_MEMBER(PerfRow, gpuModel, std::optional<std::string>),
      VERNIER_PINNED_MEMBER(PerfRow, computeCapability, std::optional<std::string>),
      VERNIER_PINNED_MEMBER(PerfRow, kernelTimeUs, std::optional<double>),
      VERNIER_PINNED_MEMBER(PerfRow, transferTimeUs, std::optional<double>),
      VERNIER_PINNED_MEMBER(PerfRow, h2dBytes, std::optional<std::size_t>),
      VERNIER_PINNED_MEMBER(PerfRow, d2hBytes, std::optional<std::size_t>),
      VERNIER_PINNED_MEMBER(PerfRow, speedupVsCpu, std::optional<double>),
      VERNIER_PINNED_MEMBER(PerfRow, memBandwidthGBs, std::optional<double>),
      VERNIER_PINNED_MEMBER(PerfRow, occupancy, std::optional<double>),
      VERNIER_PINNED_MEMBER(PerfRow, smClockMHz, std::optional<int>),
      VERNIER_PINNED_MEMBER(PerfRow, throttling, std::optional<bool>),
      VERNIER_PINNED_MEMBER(PerfRow, powerDrawW, std::optional<double>),
      VERNIER_PINNED_MEMBER(PerfRow, powerLimitW, std::optional<double>),
      VERNIER_PINNED_MEMBER(PerfRow, temperatureC, std::optional<int>),
      VERNIER_PINNED_MEMBER(PerfRow, temperatureDeltaC, std::optional<int>),
      VERNIER_PINNED_MEMBER(PerfRow, cuptiKernelLaunches, std::optional<std::size_t>),
      VERNIER_PINNED_MEMBER(PerfRow, cuptiRegistersMedian, std::optional<int>),
      VERNIER_PINNED_MEMBER(PerfRow, cuptiRegistersMax, std::optional<int>),
      VERNIER_PINNED_MEMBER(PerfRow, cuptiStaticSmemBytes, std::optional<std::uint32_t>),
      VERNIER_PINNED_MEMBER(PerfRow, cuptiDynamicSmemBytes, std::optional<std::uint32_t>),
      VERNIER_PINNED_MEMBER(PerfRow, deviceId, std::optional<int>),
      VERNIER_PINNED_MEMBER(PerfRow, deviceCount, std::optional<int>),
      VERNIER_PINNED_MEMBER(PerfRow, multiGpuEfficiency, std::optional<double>),
      VERNIER_PINNED_MEMBER(PerfRow, p2pBandwidthGBs, std::optional<double>),
      VERNIER_PINNED_MEMBER(PerfRow, umPageFaults, std::optional<std::size_t>),
      VERNIER_PINNED_MEMBER(PerfRow, umH2DMigrations, std::optional<std::size_t>),
      VERNIER_PINNED_MEMBER(PerfRow, umD2HMigrations, std::optional<std::size_t>),
      VERNIER_PINNED_MEMBER(PerfRow, umMigrationTimeUs, std::optional<double>),
      VERNIER_PINNED_MEMBER(PerfRow, umThrashing, std::optional<bool>),
      VERNIER_PINNED_MEMBER(PerfRow, stable, bool),
      VERNIER_PINNED_MEMBER(PerfRow, cvThreshold, double),
      VERNIER_PINNED_MEMBER(PerfRow, label, std::string),
      VERNIER_PINNED_MEMBER(PerfRow, timed, bool),
  };
  expectContiguousFrom(0, PINNED);
}

/** @test PerfSummaryEntry has exactly the members of this ABI version, in this order */
TEST(PerfSummaryEntryLayoutTest, HasExactlyTheMembersOfThisAbiVersion) {
  [[maybe_unused]] const auto MEMBERS = [](PerfSummaryEntry& o) {
    [[maybe_unused]] auto& [testName, medianUs, cv, callsPerSecond, stable, cvThreshold, timed] = o;
  };
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(PerfSummaryEntry, testName, std::string),
      VERNIER_PINNED_MEMBER(PerfSummaryEntry, medianUs, double),
      VERNIER_PINNED_MEMBER(PerfSummaryEntry, cv, double),
      VERNIER_PINNED_MEMBER(PerfSummaryEntry, callsPerSecond, double),
      VERNIER_PINNED_MEMBER(PerfSummaryEntry, stable, bool),
      VERNIER_PINNED_MEMBER(PerfSummaryEntry, cvThreshold, double),
      VERNIER_PINNED_MEMBER(PerfSummaryEntry, timed, bool),
  };
  expectContiguousFrom(0, PINNED);
}

/** @test PerfRegistry has exactly the members of this ABI version, in this order */
TEST(PerfRegistryLayoutTest, HasExactlyTheMembersOfThisAbiVersion) {
#if defined(VERNIER_COUNTS_PRIVATE_MEMBERS)
  [[maybe_unused]] const auto MEMBERS = [](PerfRegistry& o) {
    [[maybe_unused]] auto& [mu, waiting, summary] = o;
  };
#endif
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(PerfRegistry, mu_, std::mutex),
      VERNIER_PINNED_MEMBER(PerfRegistry, waiting_, std::vector<PerfRegistry::WaitingRow>),
      VERNIER_PINNED_MEMBER(PerfRegistry, summary_, std::vector<PerfSummaryEntry>),
  };
  expectContiguousFrom(0, PINNED);
}

/* ----------------------------- GpuStats Layout Tests ----------------------------- */

/** @test GpuStats has exactly the members of this ABI version, in this order */
TEST(GpuStatsLayoutTest, HasExactlyTheMembersOfThisAbiVersion) {
  [[maybe_unused]] const auto MEMBERS = [](GpuStats& o) {
    [[maybe_unused]] auto& [cpuStats, deviceInfo, transfers, occupancy, clocks, powerThermal, cupti,
                            kernelTimeMedianUs, transferTimeMedianUs, totalTimeMedianUs, multiGpu,
                            p2pProfile, unifiedMemory] = o;
  };
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(GpuStats, cpuStats, Stats),
      VERNIER_PINNED_MEMBER(GpuStats, deviceInfo, GpuDeviceInfo),
      VERNIER_PINNED_MEMBER(GpuStats, transfers, MemoryTransferProfile),
      VERNIER_PINNED_MEMBER(GpuStats, occupancy, OccupancyMetrics),
      VERNIER_PINNED_MEMBER(GpuStats, clocks, ClockSpeedProfile),
      VERNIER_PINNED_MEMBER(GpuStats, powerThermal, PowerThermalProfile),
      VERNIER_PINNED_MEMBER(GpuStats, cupti, CuptiKernelStats),
      VERNIER_PINNED_MEMBER(GpuStats, kernelTimeMedianUs, double),
      VERNIER_PINNED_MEMBER(GpuStats, transferTimeMedianUs, double),
      VERNIER_PINNED_MEMBER(GpuStats, totalTimeMedianUs, double),
      VERNIER_PINNED_MEMBER(GpuStats, multiGpu, std::optional<MultiGpuMetrics>),
      VERNIER_PINNED_MEMBER(GpuStats, p2pProfile, std::optional<P2PTransferProfile>),
      VERNIER_PINNED_MEMBER(GpuStats, unifiedMemory, std::optional<UnifiedMemoryProfile>),
  };
  expectContiguousFrom(0, PINNED);
}

/** @test GpuDeviceInfo, a part of GpuStats, has exactly the members of this ABI version, in this
 * order */
TEST(GpuStatsLayoutTest, GpuDeviceInfoHasExactlyTheMembersOfThisAbiVersion) {
  [[maybe_unused]] const auto MEMBERS = [](GpuDeviceInfo& o) {
    [[maybe_unused]] auto& [name, computeCapability, totalMemoryMB, smCount, maxThreadsPerSM,
                            clockRateMHz, memoryClockRateMHz, memoryBusWidthBits] = o;
  };
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(GpuDeviceInfo, name, std::string),
      VERNIER_PINNED_MEMBER(GpuDeviceInfo, computeCapability, int[2]),
      VERNIER_PINNED_MEMBER(GpuDeviceInfo, totalMemoryMB, std::size_t),
      VERNIER_PINNED_MEMBER(GpuDeviceInfo, smCount, int),
      VERNIER_PINNED_MEMBER(GpuDeviceInfo, maxThreadsPerSM, int),
      VERNIER_PINNED_MEMBER(GpuDeviceInfo, clockRateMHz, int),
      VERNIER_PINNED_MEMBER(GpuDeviceInfo, memoryClockRateMHz, int),
      VERNIER_PINNED_MEMBER(GpuDeviceInfo, memoryBusWidthBits, int),
  };
  expectContiguousFrom(0, PINNED);
}

/** @test MemoryTransferProfile, a part of GpuStats, has exactly the members of this ABI version, in
 * this order */
TEST(GpuStatsLayoutTest, MemoryTransferProfileHasExactlyTheMembersOfThisAbiVersion) {
  [[maybe_unused]] const auto MEMBERS = [](MemoryTransferProfile& o) {
    [[maybe_unused]] auto& [h2dBytes, d2hBytes, h2dTimeUs, d2hTimeUs] = o;
  };
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(MemoryTransferProfile, h2dBytes, std::size_t),
      VERNIER_PINNED_MEMBER(MemoryTransferProfile, d2hBytes, std::size_t),
      VERNIER_PINNED_MEMBER(MemoryTransferProfile, h2dTimeUs, double),
      VERNIER_PINNED_MEMBER(MemoryTransferProfile, d2hTimeUs, double),
  };
  expectContiguousFrom(0, PINNED);
}

/** @test OccupancyMetrics, a part of GpuStats, has exactly the members of this ABI version, in this
 * order */
TEST(GpuStatsLayoutTest, OccupancyMetricsHasExactlyTheMembersOfThisAbiVersion) {
  [[maybe_unused]] const auto MEMBERS = [](OccupancyMetrics& o) {
    [[maybe_unused]] auto& [blockSize, gridSize, activeWarpsPerSM, maxWarpsPerSM, achievedOccupancy,
                            limitingFactor] = o;
  };
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(OccupancyMetrics, blockSize, int),
      VERNIER_PINNED_MEMBER(OccupancyMetrics, gridSize, int),
      VERNIER_PINNED_MEMBER(OccupancyMetrics, activeWarpsPerSM, int),
      VERNIER_PINNED_MEMBER(OccupancyMetrics, maxWarpsPerSM, int),
      VERNIER_PINNED_MEMBER(OccupancyMetrics, achievedOccupancy, double),
      VERNIER_PINNED_MEMBER(OccupancyMetrics, limitingFactor, OccupancyMetrics::LimitingFactor),
  };
  expectContiguousFrom(0, PINNED);
}

/** @test ClockSpeedProfile, a part of GpuStats, has exactly the members of this ABI version, in
 * this order */
TEST(GpuStatsLayoutTest, ClockSpeedProfileHasExactlyTheMembersOfThisAbiVersion) {
  [[maybe_unused]] const auto MEMBERS = [](ClockSpeedProfile& o) {
    [[maybe_unused]] auto& [smClockMHzStart, smClockMHzEnd, memClockMHzStart, memClockMHzEnd,
                            boostClockMHz] = o;
  };
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(ClockSpeedProfile, smClockMHzStart, int),
      VERNIER_PINNED_MEMBER(ClockSpeedProfile, smClockMHzEnd, int),
      VERNIER_PINNED_MEMBER(ClockSpeedProfile, memClockMHzStart, int),
      VERNIER_PINNED_MEMBER(ClockSpeedProfile, memClockMHzEnd, int),
      VERNIER_PINNED_MEMBER(ClockSpeedProfile, boostClockMHz, int),
  };
  expectContiguousFrom(0, PINNED);
}

/** @test PowerThermalProfile, a part of GpuStats, has exactly the members of this ABI version, in
 * this order */
TEST(GpuStatsLayoutTest, PowerThermalProfileHasExactlyTheMembersOfThisAbiVersion) {
  [[maybe_unused]] const auto MEMBERS = [](PowerThermalProfile& o) {
    [[maybe_unused]] auto& [powerDrawWStart, powerDrawWEnd, powerLimitW, temperatureCStart,
                            temperatureCEnd] = o;
  };
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(PowerThermalProfile, powerDrawWStart, double),
      VERNIER_PINNED_MEMBER(PowerThermalProfile, powerDrawWEnd, double),
      VERNIER_PINNED_MEMBER(PowerThermalProfile, powerLimitW, double),
      VERNIER_PINNED_MEMBER(PowerThermalProfile, temperatureCStart, int),
      VERNIER_PINNED_MEMBER(PowerThermalProfile, temperatureCEnd, int),
  };
  expectContiguousFrom(0, PINNED);
}

/** @test CuptiKernelStats, a part of GpuStats, has exactly the members of this ABI version, in this
 * order */
TEST(GpuStatsLayoutTest, CuptiKernelStatsHasExactlyTheMembersOfThisAbiVersion) {
  [[maybe_unused]] const auto MEMBERS = [](CuptiKernelStats& o) {
    [[maybe_unused]] auto& [kernelLaunches, registersMedian, registersMax, staticSmemBytes,
                            dynamicSmemBytes, firstKernelName] = o;
  };
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(CuptiKernelStats, kernelLaunches, std::size_t),
      VERNIER_PINNED_MEMBER(CuptiKernelStats, registersMedian, std::uint16_t),
      VERNIER_PINNED_MEMBER(CuptiKernelStats, registersMax, std::uint16_t),
      VERNIER_PINNED_MEMBER(CuptiKernelStats, staticSmemBytes, std::uint32_t),
      VERNIER_PINNED_MEMBER(CuptiKernelStats, dynamicSmemBytes, std::uint32_t),
      VERNIER_PINNED_MEMBER(CuptiKernelStats, firstKernelName, std::string),
  };
  expectContiguousFrom(0, PINNED);
}

/** @test MultiGpuMetrics, a part of GpuStats, has exactly the members of this ABI version, in this
 * order */
TEST(GpuStatsLayoutTest, MultiGpuMetricsHasExactlyTheMembersOfThisAbiVersion) {
  [[maybe_unused]] const auto MEMBERS = [](MultiGpuMetrics& o) {
    [[maybe_unused]] auto& [deviceCount, scalingEfficiency, loadImbalance, p2pEnabled,
                            p2pBandwidthGBs] = o;
  };
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(MultiGpuMetrics, deviceCount, int),
      VERNIER_PINNED_MEMBER(MultiGpuMetrics, scalingEfficiency, double),
      VERNIER_PINNED_MEMBER(MultiGpuMetrics, loadImbalance, double),
      VERNIER_PINNED_MEMBER(MultiGpuMetrics, p2pEnabled, bool),
      VERNIER_PINNED_MEMBER(MultiGpuMetrics, p2pBandwidthGBs, double),
  };
  expectContiguousFrom(0, PINNED);
}

/** @test P2PTransferProfile, a part of GpuStats, has exactly the members of this ABI version, in
 * this order */
TEST(GpuStatsLayoutTest, P2PTransferProfileHasExactlyTheMembersOfThisAbiVersion) {
  [[maybe_unused]] const auto MEMBERS = [](P2PTransferProfile& o) {
    [[maybe_unused]] auto& [srcDevice, dstDevice, bytes, timeUs, accessEnabled] = o;
  };
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(P2PTransferProfile, srcDevice, int),
      VERNIER_PINNED_MEMBER(P2PTransferProfile, dstDevice, int),
      VERNIER_PINNED_MEMBER(P2PTransferProfile, bytes, std::size_t),
      VERNIER_PINNED_MEMBER(P2PTransferProfile, timeUs, double),
      VERNIER_PINNED_MEMBER(P2PTransferProfile, accessEnabled, bool),
  };
  expectContiguousFrom(0, PINNED);
}

/* ----------------------------- RAPL Input Layout Tests ----------------------------- */

// A benchmark builds a RaplPlan or RaplSources and passes it into libbench
// (the planned RAPLProfiler constructor, checkRaplRequestFrom()).

/** @test RaplPlan has exactly the members of this ABI version, in this order */
TEST(RaplInputLayoutTest, PlanHasExactlyTheMembersOfThisAbiVersion) {
  [[maybe_unused]] const auto MEMBERS = [](RaplPlan& o) {
    [[maybe_unused]] auto& [device, energyUnitJoules, cpuModel, cpuFamily, cpuModelNumber] = o;
  };
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(RaplPlan, device, std::string),
      VERNIER_PINNED_MEMBER(RaplPlan, energyUnitJoules, double),
      VERNIER_PINNED_MEMBER(RaplPlan, cpuModel, std::string),
      VERNIER_PINNED_MEMBER(RaplPlan, cpuFamily, int),
      VERNIER_PINNED_MEMBER(RaplPlan, cpuModelNumber, int),
  };
  expectContiguousFrom(AFTER_VPTR, PINNED);
}

/** @test RaplSources has exactly the members of this ABI version, in this order */
TEST(RaplInputLayoutTest, SourcesHaveExactlyTheMembersOfThisAbiVersion) {
  [[maybe_unused]] const auto MEMBERS = [](RaplSources& o) {
    [[maybe_unused]] auto& [cpuinfo, device] = o;
  };
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(RaplSources, cpuinfo, std::string),
      VERNIER_PINNED_MEMBER(RaplSources, device, std::string),
  };
  expectContiguousFrom(0, PINNED);
}

/* ----------------------------- Readiness Input Layout Tests ----------------------------- */

// A benchmark builds a backend's plan and passes it into libbench through the
// planned constructor of that backend's profiler class, or a whole decision
// through a planned factory (detail::plannedProfiler()); the plans and the
// decision hold the structs below them. Each plan's members follow its
// pointer to the virtual table (ReadinessPlan has no members).

/** @test ReadinessResult has exactly the members of this ABI version, in this order */
TEST(ReadinessInputLayoutTest, ResultHasExactlyTheMembersOfThisAbiVersion) {
  [[maybe_unused]] const auto MEMBERS = [](ReadinessResult& o) {
    [[maybe_unused]] auto& [report, stage, cause, context, plan] = o;
  };
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(ReadinessResult, report, EnvReport),
      VERNIER_PINNED_MEMBER(ReadinessResult, stage, ReadinessStage),
      VERNIER_PINNED_MEMBER(ReadinessResult, cause, ReadinessCause),
      VERNIER_PINNED_MEMBER(ReadinessResult, context, std::shared_ptr<const ReadinessContext>),
      VERNIER_PINNED_MEMBER(ReadinessResult, plan, std::shared_ptr<const ReadinessPlan>),
  };
  expectContiguousFrom(0, PINNED);
}

/** @test EnvReport has exactly the members of this ABI version, in this order */
TEST(ReadinessInputLayoutTest, ReportHasExactlyTheMembersOfThisAbiVersion) {
  [[maybe_unused]] const auto MEMBERS = [](EnvReport& o) {
    [[maybe_unused]] auto& [status, message, hint] = o;
  };
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(EnvReport, status, EnvReport::Status),
      VERNIER_PINNED_MEMBER(EnvReport, message, std::string),
      VERNIER_PINNED_MEMBER(EnvReport, hint, std::string),
  };
  expectContiguousFrom(0, PINNED);
}

/** @test PerfPlan has exactly the members of this ABI version, in this order */
TEST(ReadinessInputLayoutTest, PerfPlanHasExactlyTheMembersOfThisAbiVersion) {
  [[maybe_unused]] const auto MEMBERS = [](PerfPlan& o) {
    [[maybe_unused]] auto& [perf, mode, answersPing] = o;
  };
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(PerfPlan, perf, std::string),
      VERNIER_PINNED_MEMBER(PerfPlan, mode, PerfMode),
      VERNIER_PINNED_MEMBER(PerfPlan, answersPing, bool),
  };
  expectContiguousFrom(AFTER_VPTR, PINNED);
}

/** @test GperfPlan has exactly the members of this ABI version, in this order */
TEST(ReadinessInputLayoutTest, GperfPlanHasExactlyTheMembersOfThisAbiVersion) {
  [[maybe_unused]] const auto MEMBERS = [](GperfPlan& o) {
    [[maybe_unused]] auto& [modes, analyze, analyzer, analysisReady, analysisSkipped,
                            expectedPeriodUs, samplingHz, samplingSource] = o;
  };
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(GperfPlan, modes, GperfModes),
      VERNIER_PINNED_MEMBER(GperfPlan, analyze, bool),
      VERNIER_PINNED_MEMBER(GperfPlan, analyzer, std::string),
      VERNIER_PINNED_MEMBER(GperfPlan, analysisReady, bool),
      VERNIER_PINNED_MEMBER(GperfPlan, analysisSkipped, std::string),
      VERNIER_PINNED_MEMBER(GperfPlan, expectedPeriodUs, std::optional<int>),
      VERNIER_PINNED_MEMBER(GperfPlan, samplingHz, int),
      VERNIER_PINNED_MEMBER(GperfPlan, samplingSource, GperfRateSource),
  };
  expectContiguousFrom(AFTER_VPTR, PINNED);
}

/** @test GperfModes has exactly the members of this ABI version, in this order */
TEST(ReadinessInputLayoutTest, GperfModesHaveExactlyTheMembersOfThisAbiVersion) {
  [[maybe_unused]] const auto MEMBERS = [](GperfModes& o) {
    [[maybe_unused]] auto& [cpu, heap] = o;
  };
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(GperfModes, cpu, bool),
      VERNIER_PINNED_MEMBER(GperfModes, heap, bool),
  };
  expectContiguousFrom(0, PINNED);
}

/** @test BpftracePlan has exactly the members of this ABI version, in this order */
TEST(ReadinessInputLayoutTest, BpftracePlanHasExactlyTheMembersOfThisAbiVersion) {
  [[maybe_unused]] const auto MEMBERS = [](BpftracePlan& o) {
    [[maybe_unused]] auto& [route, scripts, scriptPaths, format, outputDir, context, armWaitMs,
                            disarmWaitMs, pidNamespace] = o;
  };
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(BpftracePlan, route, BpftraceRoute),
      VERNIER_PINNED_MEMBER(BpftracePlan, scripts, std::vector<std::string>),
      VERNIER_PINNED_MEMBER(BpftracePlan, scriptPaths, std::vector<std::string>),
      VERNIER_PINNED_MEMBER(BpftracePlan, format, std::string),
      VERNIER_PINNED_MEMBER(BpftracePlan, outputDir, std::string),
      VERNIER_PINNED_MEMBER(BpftracePlan, context, std::shared_ptr<const ReadinessContext>),
      VERNIER_PINNED_MEMBER(BpftracePlan, armWaitMs, int),
      VERNIER_PINNED_MEMBER(BpftracePlan, disarmWaitMs, int),
      VERNIER_PINNED_MEMBER(BpftracePlan, pidNamespace, std::function<PidNamespaceId()>),
  };
  expectContiguousFrom(AFTER_VPTR, PINNED);
}

/** @test BpftraceRoute has exactly the members of this ABI version, in this order */
TEST(ReadinessInputLayoutTest, BpftraceRouteHasExactlyTheMembersOfThisAbiVersion) {
  [[maybe_unused]] const auto MEMBERS = [](BpftraceRoute& o) {
    [[maybe_unused]] auto& [privilege, bpftrace, sudo, killTool] = o;
  };
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(BpftraceRoute, privilege, PrivilegeDecision),
      VERNIER_PINNED_MEMBER(BpftraceRoute, bpftrace, std::string),
      VERNIER_PINNED_MEMBER(BpftraceRoute, sudo, std::string),
      VERNIER_PINNED_MEMBER(BpftraceRoute, kill, std::string),
  };
  expectContiguousFrom(0, PINNED);
}

/** @test PrivilegeDecision has exactly the members of this ABI version, in this order */
TEST(ReadinessInputLayoutTest, PrivilegeDecisionHasExactlyTheMembersOfThisAbiVersion) {
  [[maybe_unused]] const auto MEMBERS = [](PrivilegeDecision& o) {
    [[maybe_unused]] auto& [route, optIn, source, warning, error, remedy] = o;
  };
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(PrivilegeDecision, route, PrivilegeRoute),
      VERNIER_PINNED_MEMBER(PrivilegeDecision, optIn, bool),
      VERNIER_PINNED_MEMBER(PrivilegeDecision, source, std::string),
      VERNIER_PINNED_MEMBER(PrivilegeDecision, warning, std::string),
      VERNIER_PINNED_MEMBER(PrivilegeDecision, error, std::string),
      VERNIER_PINNED_MEMBER(PrivilegeDecision, remedy, std::string),
  };
  expectContiguousFrom(0, PINNED);
}

/** @test OffCpuPlan has exactly the members of this ABI version, in this order */
TEST(ReadinessInputLayoutTest, OffCpuPlanHasExactlyTheMembersOfThisAbiVersion) {
  [[maybe_unused]] const auto MEMBERS = [](OffCpuPlan& o) {
    [[maybe_unused]] auto& [route, context, armWaitMs, disarmWaitMs] = o;
  };
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(OffCpuPlan, route, BpftraceRoute),
      VERNIER_PINNED_MEMBER(OffCpuPlan, context, std::shared_ptr<const ReadinessContext>),
      VERNIER_PINNED_MEMBER(OffCpuPlan, armWaitMs, int),
      VERNIER_PINNED_MEMBER(OffCpuPlan, disarmWaitMs, int),
  };
  expectContiguousFrom(AFTER_VPTR, PINNED);
}

/** @test HeaptrackPlan has exactly the members of this ABI version, in this order */
TEST(ReadinessInputLayoutTest, HeaptrackPlanHasExactlyTheMembersOfThisAbiVersion) {
  [[maybe_unused]] const auto MEMBERS = [](HeaptrackPlan& o) {
    [[maybe_unused]] auto& [launch] = o;
  };
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(HeaptrackPlan, launch, LaunchContext),
  };
  expectContiguousFrom(AFTER_VPTR, PINNED);
}

/** @test ValgrindPlan has exactly the members of this ABI version, in this order */
TEST(ReadinessInputLayoutTest, ValgrindPlanHasExactlyTheMembersOfThisAbiVersion) {
  [[maybe_unused]] const auto MEMBERS = [](ValgrindPlan& o) {
    [[maybe_unused]] auto& [launch, canToggle] = o;
  };
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(ValgrindPlan, launch, LaunchContext),
      VERNIER_PINNED_MEMBER(ValgrindPlan, canToggle, bool),
  };
  expectContiguousFrom(AFTER_VPTR, PINNED);
}

/** @test RocprofPlan has exactly the members of this ABI version, in this order */
TEST(ReadinessInputLayoutTest, RocprofPlanHasExactlyTheMembersOfThisAbiVersion) {
  [[maybe_unused]] const auto MEMBERS = [](RocprofPlan& o) { [[maybe_unused]] auto& [flags] = o; };
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(RocprofPlan, flags, std::vector<std::string>),
  };
  expectContiguousFrom(AFTER_VPTR, PINNED);
}

/** @test JemallocPlan has exactly the members of this ABI version, in this order */
TEST(ReadinessInputLayoutTest, JemallocPlanHasExactlyTheMembersOfThisAbiVersion) {
  [[maybe_unused]] const auto MEMBERS = [](JemallocPlan& o) {
    [[maybe_unused]] auto& [library, prefix, finalDump, launch] = o;
  };
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(JemallocPlan, library, std::string),
      VERNIER_PINNED_MEMBER(JemallocPlan, prefix, std::string),
      VERNIER_PINNED_MEMBER(JemallocPlan, finalDump, bool),
      VERNIER_PINNED_MEMBER(JemallocPlan, launch, LaunchContext),
  };
  expectContiguousFrom(AFTER_VPTR, PINNED);
}

/* ----------------------------- Profiler Class Layout Tests ----------------------------- */

// Every profiler class the installed headers declare: a benchmark can
// construct one itself, in storage its own header sizes, through a
// constructor of the library, and destroy it through the header's inline
// destructor. Each class's members follow its pointer to the virtual table.

#ifdef __linux__
/** @test PerfStatProfiler has exactly the members of this ABI version, in this order */
TEST(ProfilerClassLayoutTest, PerfStatProfilerHasExactlyTheMembersOfThisAbiVersion) {
#if defined(VERNIER_COUNTS_PRIVATE_MEMBERS)
  [[maybe_unused]] const auto MEMBERS = [](PerfStatProfiler& o) {
    [[maybe_unused]] auto& [cfg, testName, artifactDir, plan, helper, started, statPath, dataPath,
                            errPath, stopped, windows] = o;
  };
#endif
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(PerfStatProfiler, cfg_, PerfConfig),
      VERNIER_PINNED_MEMBER(PerfStatProfiler, testName_, std::string),
      VERNIER_PINNED_MEMBER(PerfStatProfiler, artifactDir_, std::string),
      VERNIER_PINNED_MEMBER(PerfStatProfiler, plan_, std::shared_ptr<const PerfPlan>),
      VERNIER_PINNED_MEMBER(PerfStatProfiler, helper_, OwnedHelper),
      VERNIER_PINNED_MEMBER(PerfStatProfiler, started_, bool),
      VERNIER_PINNED_MEMBER(PerfStatProfiler, statPath_, std::string),
      VERNIER_PINNED_MEMBER(PerfStatProfiler, dataPath_, std::string),
      VERNIER_PINNED_MEMBER(PerfStatProfiler, errPath_, std::string),
      VERNIER_PINNED_MEMBER(PerfStatProfiler, stopped_, std::optional<HelperStopResult>),
      VERNIER_PINNED_MEMBER(PerfStatProfiler, windows_, unsigned),
  };
  expectContiguousFrom(AFTER_VPTR, PINNED);
}
#endif

/** @test GperfProfiler has exactly the members of this ABI version, in this order */
TEST(ProfilerClassLayoutTest, GperfProfilerHasExactlyTheMembersOfThisAbiVersion) {
#if defined(VERNIER_COUNTS_PRIVATE_MEMBERS)
  [[maybe_unused]] const auto MEMBERS = [](GperfProfiler& o) {
    [[maybe_unused]] auto& [cfg, testName, artifactDir, plan, wantCpu, wantHeap, cpuActive,
                            heapActive, cpuEnded, heapEnded, windows, cpuPath, heapPrefix] = o;
  };
#endif
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(GperfProfiler, cfg_, PerfConfig),
      VERNIER_PINNED_MEMBER(GperfProfiler, testName_, std::string),
      VERNIER_PINNED_MEMBER(GperfProfiler, artifactDir_, std::string),
      VERNIER_PINNED_MEMBER(GperfProfiler, plan_, std::shared_ptr<const GperfPlan>),
      VERNIER_PINNED_MEMBER(GperfProfiler, wantCpu_, bool),
      VERNIER_PINNED_MEMBER(GperfProfiler, wantHeap_, bool),
      VERNIER_PINNED_MEMBER(GperfProfiler, cpuActive_, bool),
      VERNIER_PINNED_MEMBER(GperfProfiler, heapActive_, bool),
      VERNIER_PINNED_MEMBER(GperfProfiler, cpuEnded_, bool),
      VERNIER_PINNED_MEMBER(GperfProfiler, heapEnded_, bool),
      VERNIER_PINNED_MEMBER(GperfProfiler, windows_, unsigned),
      VERNIER_PINNED_MEMBER(GperfProfiler, cpuPath_, std::string),
      VERNIER_PINNED_MEMBER(GperfProfiler, heapPrefix_, std::string),
  };
  expectContiguousFrom(AFTER_VPTR, PINNED);
}

/** @test BpftraceProfiler has exactly the members of this ABI version, in this order */
TEST(ProfilerClassLayoutTest, BpftraceProfilerHasExactlyTheMembersOfThisAbiVersion) {
#if defined(VERNIER_COUNTS_PRIVATE_MEMBERS)
  [[maybe_unused]] const auto MEMBERS = [](BpftraceProfiler& o) {
    [[maybe_unused]] auto& [artifactDir, impl] = o;
  };
#endif
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(BpftraceProfiler, artifactDir_, std::string),
      VERNIER_PINNED_MEMBER(BpftraceProfiler, impl_, std::unique_ptr<BpftraceProfiler::Impl>),
  };
  expectContiguousFrom(AFTER_VPTR, PINNED);
}

/** @test OffCpuProfiler has exactly the members of this ABI version, in this order */
TEST(ProfilerClassLayoutTest, OffCpuProfilerHasExactlyTheMembersOfThisAbiVersion) {
#if defined(VERNIER_COUNTS_PRIVATE_MEMBERS)
  [[maybe_unused]] const auto MEMBERS = [](OffCpuProfiler& o) {
    [[maybe_unused]] auto& [cfg, testName, artifactDir, outputPath, errorPath, plan, capture,
                            outcome, windows] = o;
  };
#endif
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(OffCpuProfiler, cfg_, PerfConfig),
      VERNIER_PINNED_MEMBER(OffCpuProfiler, testName_, std::string),
      VERNIER_PINNED_MEMBER(OffCpuProfiler, artifactDir_, std::string),
      VERNIER_PINNED_MEMBER(OffCpuProfiler, outputPath_, std::string),
      VERNIER_PINNED_MEMBER(OffCpuProfiler, errorPath_, std::string),
      VERNIER_PINNED_MEMBER(OffCpuProfiler, plan_, std::shared_ptr<const OffCpuPlan>),
      VERNIER_PINNED_MEMBER(OffCpuProfiler, capture_, std::unique_ptr<OffCpuProfiler::Capture>),
      VERNIER_PINNED_MEMBER(OffCpuProfiler, outcome_, std::optional<ReadinessResult>),
      VERNIER_PINNED_MEMBER(OffCpuProfiler, windows_, unsigned),
  };
  expectContiguousFrom(AFTER_VPTR, PINNED);
}

/** @test CallgrindProfiler has exactly the members of this ABI version, in this order */
TEST(ProfilerClassLayoutTest, CallgrindProfilerHasExactlyTheMembersOfThisAbiVersion) {
#if defined(VERNIER_COUNTS_PRIVATE_MEMBERS)
  [[maybe_unused]] const auto MEMBERS = [](CallgrindProfiler& o) {
    [[maybe_unused]] auto& [cfg, testName, artifactDir, plan, runningUnderValgrind, wrappedByRunner,
                            canToggle] = o;
  };
#endif
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(CallgrindProfiler, cfg_, PerfConfig),
      VERNIER_PINNED_MEMBER(CallgrindProfiler, testName_, std::string),
      VERNIER_PINNED_MEMBER(CallgrindProfiler, artifactDir_, std::string),
      VERNIER_PINNED_MEMBER(CallgrindProfiler, plan_, std::shared_ptr<const ValgrindPlan>),
      VERNIER_PINNED_MEMBER(CallgrindProfiler, runningUnderValgrind_, bool),
      VERNIER_PINNED_MEMBER(CallgrindProfiler, wrappedByRunner_, bool),
      VERNIER_PINNED_MEMBER(CallgrindProfiler, canToggle_, bool),
  };
  expectContiguousFrom(AFTER_VPTR, PINNED);
}

/** @test MassifProfiler has exactly the members of this ABI version, in this order */
TEST(ProfilerClassLayoutTest, MassifProfilerHasExactlyTheMembersOfThisAbiVersion) {
#if defined(VERNIER_COUNTS_PRIVATE_MEMBERS)
  [[maybe_unused]] const auto MEMBERS = [](MassifProfiler& o) {
    [[maybe_unused]] auto& [artifactDir] = o;
  };
#endif
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(MassifProfiler, artifactDir_, std::string),
  };
  expectContiguousFrom(AFTER_VPTR, PINNED);
}

/** @test MemcheckProfiler has exactly the members of this ABI version, in this order */
TEST(ProfilerClassLayoutTest, MemcheckProfilerHasExactlyTheMembersOfThisAbiVersion) {
#if defined(VERNIER_COUNTS_PRIVATE_MEMBERS)
  [[maybe_unused]] const auto MEMBERS = [](MemcheckProfiler& o) {
    [[maybe_unused]] auto& [artifactDir] = o;
  };
#endif
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(MemcheckProfiler, artifactDir_, std::string),
  };
  expectContiguousFrom(AFTER_VPTR, PINNED);
}

/** @test HelgrindProfiler has exactly the members of this ABI version, in this order */
TEST(ProfilerClassLayoutTest, HelgrindProfilerHasExactlyTheMembersOfThisAbiVersion) {
#if defined(VERNIER_COUNTS_PRIVATE_MEMBERS)
  [[maybe_unused]] const auto MEMBERS = [](HelgrindProfiler& o) {
    [[maybe_unused]] auto& [artifactDir] = o;
  };
#endif
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(HelgrindProfiler, artifactDir_, std::string),
  };
  expectContiguousFrom(AFTER_VPTR, PINNED);
}

/** @test HeaptrackProfiler has exactly the members of this ABI version, in this order */
TEST(ProfilerClassLayoutTest, HeaptrackProfilerHasExactlyTheMembersOfThisAbiVersion) {
#if defined(VERNIER_COUNTS_PRIVATE_MEMBERS)
  [[maybe_unused]] const auto MEMBERS = [](HeaptrackProfiler& o) {
    [[maybe_unused]] auto& [artifactDir, plan] = o;
  };
#endif
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(HeaptrackProfiler, artifactDir_, std::string),
      VERNIER_PINNED_MEMBER(HeaptrackProfiler, plan_, std::shared_ptr<const HeaptrackPlan>),
  };
  expectContiguousFrom(AFTER_VPTR, PINNED);
}

/** @test JemallocProfiler has exactly the members of this ABI version, in this order */
TEST(ProfilerClassLayoutTest, JemallocProfilerHasExactlyTheMembersOfThisAbiVersion) {
#if defined(VERNIER_COUNTS_PRIVATE_MEMBERS)
  [[maybe_unused]] const auto MEMBERS = [](JemallocProfiler& o) {
    [[maybe_unused]] auto& [artifactDir, plan] = o;
  };
#endif
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(JemallocProfiler, artifactDir_, std::string),
      VERNIER_PINNED_MEMBER(JemallocProfiler, plan_, std::shared_ptr<const JemallocPlan>),
  };
  expectContiguousFrom(AFTER_VPTR, PINNED);
}

/** @test RocprofProfiler has exactly the members of this ABI version, in this order */
TEST(ProfilerClassLayoutTest, RocprofProfilerHasExactlyTheMembersOfThisAbiVersion) {
#if defined(VERNIER_COUNTS_PRIVATE_MEMBERS)
  [[maybe_unused]] const auto MEMBERS = [](RocprofProfiler& o) {
    [[maybe_unused]] auto& [artifactDir] = o;
  };
#endif
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(RocprofProfiler, artifactDir_, std::string),
  };
  expectContiguousFrom(AFTER_VPTR, PINNED);
}

/** @test RAPLProfiler has exactly the members of this ABI version, in this order */
TEST(ProfilerClassLayoutTest, RAPLProfilerHasExactlyTheMembersOfThisAbiVersion) {
#if defined(VERNIER_COUNTS_PRIVATE_MEMBERS)
  [[maybe_unused]] const auto MEMBERS = [](RAPLProfiler& o) {
    [[maybe_unused]] auto& [testName, artifactDir, plan, start, windows, reportStarted, end] = o;
  };
#endif
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(RAPLProfiler, testName_, std::string),
      VERNIER_PINNED_MEMBER(RAPLProfiler, artifactDir_, std::string),
      VERNIER_PINNED_MEMBER(RAPLProfiler, plan_, std::shared_ptr<const RaplPlan>),
      VERNIER_PINNED_MEMBER(RAPLProfiler, start_, std::optional<RAPLProfiler::Reading>),
      VERNIER_PINNED_MEMBER(RAPLProfiler, windows_, int),
      VERNIER_PINNED_MEMBER(RAPLProfiler, reportStarted_, bool),
      VERNIER_PINNED_MEMBER(RAPLProfiler, end_, std::optional<RAPLProfiler::Reading>),
  };
  expectContiguousFrom(AFTER_VPTR, PINNED);
}

/** @test NsightProfiler has exactly the members of this ABI version, in this order */
TEST(ProfilerClassLayoutTest, NsightProfilerHasExactlyTheMembersOfThisAbiVersion) {
#if defined(VERNIER_COUNTS_PRIVATE_MEMBERS)
  [[maybe_unused]] const auto MEMBERS = [](NsightProfiler& o) {
    [[maybe_unused]] auto& [cfg, testName, artifactDir, mode, nvtxRangePush] = o;
  };
#endif
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(NsightProfiler, cfg_, PerfConfig),
      VERNIER_PINNED_MEMBER(NsightProfiler, testName_, std::string),
      VERNIER_PINNED_MEMBER(NsightProfiler, artifactDir_, std::string),
      VERNIER_PINNED_MEMBER(NsightProfiler, mode_, NsightMode),
      VERNIER_PINNED_MEMBER(NsightProfiler, nvtxRangePush_, bool),
  };
  expectContiguousFrom(AFTER_VPTR, PINNED);
}

/** @test ComputeSanitizerProfiler has exactly the members of this ABI version, in this order */
TEST(ProfilerClassLayoutTest, ComputeSanitizerProfilerHasExactlyTheMembersOfThisAbiVersion) {
#if defined(VERNIER_COUNTS_PRIVATE_MEMBERS)
  [[maybe_unused]] const auto MEMBERS = [](ComputeSanitizerProfiler& o) {
    [[maybe_unused]] auto& [artifactDir, sanitizerTool, runningUnderSanitizer] = o;
  };
#endif
  const Member PINNED[] = {
      VERNIER_PINNED_MEMBER(ComputeSanitizerProfiler, artifactDir_, std::string),
      VERNIER_PINNED_MEMBER(ComputeSanitizerProfiler, sanitizerTool_, std::string),
      VERNIER_PINNED_MEMBER(ComputeSanitizerProfiler, runningUnderSanitizer_, bool),
  };
  expectContiguousFrom(AFTER_VPTR, PINNED);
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
