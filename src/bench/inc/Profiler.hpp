#ifndef VERNIER_PROFILER_HPP
#define VERNIER_PROFILER_HPP
/**
 * @file Profiler.hpp
 * @brief Lightweight facade for optional profilers (perf, gperftools, bpftrace, RAPL, callgrind).
 *
 * A profiler exists only for cases that create one: the profiler guard
 * (UB_PERF_GUARD / PERF_GUARD), makePerfCaseWithProfiler() and
 * attachProfilerHooks() call Profiler::make(), where the --profile request is
 * checked and its report printed. A bare PerfCase never calls it, so
 * --profile does nothing for such a case.
 */

#include <cstdio>
#include <memory>
#include <string>
#include <utility>

#include "src/bench/inc/PerfAbi.hpp"
#include "src/bench/inc/PerfConfig.hpp"
#include "src/bench/inc/PerfStats.hpp"
#include "src/bench/inc/PerfHarness.hpp"
#include "src/bench/inc/PerfRegistry.hpp"     // stamp profile metadata
#include "src/bench/inc/ProfilerRegistry.hpp" // backend self-registration

namespace vernier {
namespace bench {

/* ------------------------------- Profiler ------------------------------- */

/**
 * @note NOT RT-safe (virtual dispatch, heap allocation, may spawn subprocesses).
 */
class Profiler {
public:
  virtual ~Profiler() = default;

  /** @return stable tool name ("perf", "gperf", "bpftrace", "rapl", "callgrind") or empty. */
  virtual std::string toolName() const noexcept = 0;

  /**
   * @return directory path where artifacts are written: empty for a no-op, and
   * under a wrap started by hand for a backend whose tool writes where the
   * wrap's own options say, which the process cannot see.
   */
  virtual std::string artifactDir() const noexcept = 0;

  /** Called immediately before the measured window begins. */
  virtual void beforeMeasure() {}

  /**
   * Called once the window's published row is in the registry, with the
   * window's statistics: judge what endMeasure() collected and report it. A
   * backend that overrides endMeasure() ends the window here first when
   * endMeasure() has not, so a profiler driven by hand with beforeMeasure()
   * and afterMeasure() alone collects as it did.
   */
  virtual void afterMeasure(const Stats& /*s*/) {}

  /**
   * Called in place of afterMeasure() when the measurement ends by an
   * exception, before endMeasure() or after it (a GPU measurement whose work
   * after its timed launches fails): end what beforeMeasure() started where
   * endMeasure() has not, with no analysis and nothing published or recorded,
   * so the collection does not run on past the window and the case can
   * measure again and another case can collect. gperf, perf, bpftrace,
   * offcpu, callgrind under a wrap started by hand, and nsight override it;
   * the default does nothing.
   */
  virtual void abortMeasure() noexcept {}

  /**
   * Called when the window's last measured call has returned, before the
   * harness summarizes the window, prints its line and publishes its row: end
   * what beforeMeasure() started, so that the collection holds the measured
   * calls and none of that work. afterMeasure() follows with the verdict, or
   * abortMeasure() when the measurement still ends by an exception. perf
   * stops, gperf stops its captures, bpftrace and offcpu stop their tracers,
   * callgrind under a wrap started by hand switches its recording off, rapl
   * reads the window's end and Nsight pops its range; a backend that collects
   * for the whole process has nothing to end, and the default does nothing.
   * A second call does nothing.
   */
  virtual void endMeasure() noexcept {}

  /**
   * @brief Factory: returns a concrete profiler or a no-op based on cfg.
   * No-Op if cfg.profileTool is empty, or if the registry's readiness decision
   * for the request says collection cannot run: the report is printed once,
   * and the run then fails (exit status 4 if its tests pass).
   * With a request, the run's metadata is taken first (captureMetadata()), so
   * its `git describe` never runs while a profiler this process starts
   * records; a tool that runs the whole process still covers it.
   */
  static std::unique_ptr<Profiler> make(const PerfConfig& cfg, const std::string& testName);
};

/* -------------------------- Detail Implementation -------------------------- */

namespace detail {

class NoOpProfiler final : public Profiler {
public:
  explicit NoOpProfiler(std::string tool = {}, std::string dir = {})
      : tool_(std::move(tool)), dir_(std::move(dir)) {}
  std::string toolName() const noexcept override { return tool_; }
  std::string artifactDir() const noexcept override { return dir_; }

private:
  std::string tool_;
  std::string dir_;
};

/**
 * @brief A planned factory's profiler: a @p Backend built from the plan of
 * @p result, the registry's decision for its request.
 *
 * The registry calls a planned factory only with a decision that lets
 * collection run. One whose plan is not a @p Plan is an error of the
 * backend's own check: it is recorded as the run's INTERNAL failure of
 * @p backend, and a no-op that names no tool is returned in its place.
 */
template <typename Backend, typename Plan>
std::unique_ptr<Profiler> plannedProfiler(const std::string& backend, const PerfConfig& cfg,
                                          const std::string& testName,
                                          const ReadinessResult& result) {
  std::shared_ptr<const Plan> plan = std::dynamic_pointer_cast<const Plan>(result.plan);
  if (!plan) {
    ProfilerRegistry::instance().reportFailure(
        backend, "",
        readinessResult(ReadinessCause::INTERNAL,
                        "the " + backend + " check's decision holds no plan its profiler runs",
                        ""));
    return std::make_unique<NoOpProfiler>();
  }
  return std::make_unique<Backend>(cfg, testName, std::move(plan));
}

} // namespace detail

/* --------------------------------- API --------------------------------- */

inline std::unique_ptr<Profiler> Profiler::make(const PerfConfig& cfg,
                                                const std::string& testName) {
  // First contact with libbench for a benchmark that brings its own main().
  ensureBenchAbi();

  // Default: no profiling requested.
  if (cfg.profileTool.empty()) {
    return std::make_unique<detail::NoOpProfiler>();
  }
  // The run's metadata is cached on first use, and that first use runs
  // `git describe` as a child process. Left to the first row, it would run
  // after the first measured loop, while that case's profiler still records;
  // taken here, it runs before this process starts any profiler. So is the
  // process's answer to whether Nsight Compute profiles it, which every row
  // reads, and which its first use takes from a snapshot of the environment.
  (void)captureMetadata(/*cacheMetadata=*/true);
  (void)profiledByNcu();
  // Dispatch via registry. Backends self-register at static init via
  // VERNIER_REGISTER_PROFILER_BACKEND, VERNIER_REGISTER_READINESS_BACKEND or
  // VERNIER_REGISTER_READINESS_FALLBACK in their translation units.
  return ProfilerRegistry::instance().make(cfg.profileTool, cfg, testName);
}

/**
 * @brief Helper to attach profiler hooks to a PerfCase.
 * Creates a profiler instance that lives through the before, end, after and
 * abort hooks.
 * @note NOT RT-safe (heap allocation via shared_ptr).
 */
inline void attachProfilerHooks(PerfCase& pc, const PerfConfig& cfg) {
  // Keep the profiler alive across the lambdas via shared_ptr.
  auto prof = std::shared_ptr<Profiler>(Profiler::make(cfg, pc.testName()).release());

  pc.setBeforeMeasureHook([prof](const PerfCase&) { prof->beforeMeasure(); });
  pc.setEndMeasureHook([prof](const PerfCase&) { prof->endMeasure(); });
  pc.setAfterMeasureHook([prof](const PerfCase&, const Stats& s) {
    prof->afterMeasure(s);
    // Stamp the row this measurement just published from this thread
    PerfRegistry::instance().updateProfileMeta(prof->toolName(), prof->artifactDir());
  });
  pc.setAbortMeasureHook([prof](const PerfCase&) { prof->abortMeasure(); });
}

/**
 * @brief Factory to create a PerfCase with profiler hooks auto-attached.
 *
 * This is the preferred way to create a PerfCase when profiling may be used.
 * Eliminates the need for manual `attachProfilerHooks()` calls.
 *
 * @param testName Full test name (Suite.Case format)
 * @param cfg Configuration with profiler settings
 * @return PerfCase with hooks attached (no-op if no profiler configured)
 * @note NOT RT-safe (heap allocation, may spawn subprocesses).
 */
inline PerfCase makePerfCaseWithProfiler(std::string testName, const PerfConfig& cfg) {
  PerfCase pc{std::move(testName), cfg};
  attachProfilerHooks(pc, cfg);
  return pc;
}

} // namespace bench
} // namespace vernier

#endif // VERNIER_PROFILER_HPP