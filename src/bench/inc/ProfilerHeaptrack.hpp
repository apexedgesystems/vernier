#ifndef VERNIER_PROFILERHEAPTRACK_HPP
#define VERNIER_PROFILERHEAPTRACK_HPP
/**
 * @file ProfilerHeaptrack.hpp
 * @brief Heaptrack heap profiler backend (allocation sites, recorded natively).
 *
 * Heaptrack uses LD_PRELOAD to intercept malloc / free at runtime and records
 * every call with its call stack. The program otherwise runs natively and
 * pays per allocation, so the slowdown grows with the allocation rate: on a
 * Raspberry Pi 4 the join example's faster version, about 50,000 allocations
 * a second, took 1.5 times as long, and its slower one, about 2 million, 4.2
 * times. Massif runs every instruction under valgrind, so its cost follows
 * the instructions instead: 6.2 and 2.1 times for the same two versions
 * (walkthrough 14). Neither is cheaper for every program. The trade-off is
 * that heaptrack captures less detail per allocation than massif's full
 * timeline, but it produces the same kind of "where is allocation pressure
 * coming from" picture via heaptrack_print / heaptrack_gui.
 *
 * Heaptrack records only when it runs the whole process; a request run
 * without it fails (exit status 4) and prints the wrap command:
 *
 *   bench run ./MyTest --profile heaptrack --cycles 1000 -- --gtest_filter='Foo.Bar'
 *
 *   # or by hand:
 *   heaptrack -o run.heaptrack \
 *       ./MyTest --profile heaptrack --cycles 1000 --gtest_filter='Foo.Bar'
 *
 *   heaptrack_print run.heaptrack.* | head -40   # .gz or .zst, whichever was written
 *   heaptrack_gui   run.heaptrack.*             # interactive flamegraph
 *
 * When to reach for which:
 *   - massif       full timeline; every instruction runs under valgrind
 *   - heaptrack    allocation-site rank; cost grows with the allocation rate
 *   - jemalloc     sampling-based; requires libjemalloc available at
 *                  LD_PRELOAD time (see ProfilerJemalloc.hpp)
 */

#include <memory>
#include <string>
#include <vector>

#include "src/bench/inc/PerfConfig.hpp"
#include "src/bench/inc/PerfStats.hpp"
#include "src/bench/inc/Profiler.hpp"
#include "src/bench/inc/ProfilerReadiness.hpp"

namespace vernier {
namespace bench {

/* ----------------------------- HeaptrackPlan ----------------------------- */

/** @brief What the heaptrack check verified, for the launch to use. */
struct HeaptrackPlan final : ReadinessPlan {
  LaunchContext launch = LaunchContext::IN_PROCESS; ///< At the runtime scope: how the wrap began.
};

/* ----------------------------- HeaptrackProfiler ----------------------------- */

class HeaptrackProfiler final : public Profiler {
public:
  /**
   * @brief Decide the request now and report it as the registry does: one
   * that cannot record fails the run and creates nothing.
   */
  HeaptrackProfiler(const PerfConfig& cfg, std::string testName);

  /** @brief Build from a decision that lets the request run. */
  HeaptrackProfiler(const PerfConfig& cfg, std::string testName,
                    std::shared_ptr<const HeaptrackPlan> plan);

  ~HeaptrackProfiler() override = default;

  std::string toolName() const noexcept override { return "heaptrack"; }
  std::string artifactDir() const noexcept override { return artifactDir_; }

  void beforeMeasure() override;
  void afterMeasure(const Stats& s) override;

private:
  PerfConfig cfg_;
  std::string testName_;
  std::string artifactDir_;
  std::shared_ptr<const HeaptrackPlan> plan_;
};

/* --------------------------------- API --------------------------------- */

/** @brief How long the doctor's heaptrack probe may run. */
inline constexpr int HEAPTRACK_PROBE_TIMEOUT_MS = 30000;

/**
 * @brief heaptrack's arguments writing its trace into @p dir, before the
 * benchmark, as `bench run` gives them.
 */
std::vector<std::string> heaptrackWrapArguments(const std::string& dir);

/**
 * @brief True when @p mapsText (a /proc/<pid>/maps) shows heaptrack's
 * library mapped: its preload, in a program heaptrack started, or its
 * injection, in one it attached to.
 */
bool heaptrackMapped(const std::string& mapsText);

/**
 * @brief The heaptrack backend's readiness decision for @p request in @p ctx.
 *
 * The doctor's scopes run `heaptrack -o <private directory>/probe /bin/true`,
 * which must exit 0 and write a trace, then the same on /bin/false: the row
 * of a heaptrack that exits 0 for it, as heaptrack 1.3 does, says that its
 * exit status does not tell whether a benchmark passed. Where heaptrack_gui is
 * installed beside heaptrack, both take the option that keeps heaptrack from
 * opening it on their traces (--record-only, or --raw). With libtcmalloc
 * loaded in the process it is a caveat (C++ allocations do not reach
 * heaptrack). A run reads its own memory map for heaptrack's library and
 * fails without it, printing the wrap command. heaptrack takes no mode.
 * --profile-analyze is an analysis-stage error: heaptrack has no automatic
 * analysis (heaptrack_print reads the trace). On success the result's plan is
 * a HeaptrackPlan.
 */
ReadinessResult checkHeaptrackRequest(const ReadinessRequest& request, const ReadinessContext& ctx);

/**
 * @brief checkHeaptrackRequest() for a process whose memory map is
 * @p mapsText (the two-argument form reads the map of @p ctx's process).
 */
ReadinessResult checkHeaptrackRequestWithMaps(const ReadinessRequest& request,
                                              const ReadinessContext& ctx,
                                              const std::string& mapsText);

std::unique_ptr<Profiler> makeHeaptrackProfiler(const PerfConfig& cfg, const std::string& testName);

} // namespace bench
} // namespace vernier

#endif // VERNIER_PROFILERHEAPTRACK_HPP
