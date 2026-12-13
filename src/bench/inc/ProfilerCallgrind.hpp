#ifndef VERNIER_PROFILERCALLGRIND_HPP
#define VERNIER_PROFILERCALLGRIND_HPP
/**
 * @file ProfilerCallgrind.hpp
 * @brief Valgrind Callgrind backend for the benchmarking profiler facade.
 *
 * Behavior:
 *  - Wraps the benchmark binary execution under `valgrind --tool=callgrind`
 *  - Deterministic instruction counting (no sampling noise, no frequency tuning)
 *  - Suited to A/B comparisons: the code under test counts the same run after
 *    run with the same binary, machine, environment and working directory;
 *    the whole process's total also holds work that varies between runs,
 *    such as formatting the times it prints (walkthrough 07)
 *  - Outputs a callgrind.out file (callgrind.out.<pid> when valgrind dumps at
 *    exit) for analysis with callgrind_annotate or KCachegrind
 *
 * Modes:
 *  - Default: instruction counts only (cache / branch simulation off, faster)
 *  - Cache or branch simulation: add valgrind's --cache-sim=yes /
 *    --branch-sim=yes to the wrap command
 *
 * Requirements:
 *  - valgrind installed (apt install valgrind), and valgrind running the
 *    process: a request run without it fails (exit status 4) and prints the
 *    wrap command
 *  - Linux only
 *  - No special permissions needed (runs as normal user)
 *
 * Trade-offs vs sampling profilers:
 *  - Pro: Deterministic, no sampling noise, 1 repeat is sufficient
 *  - Con: much slower execution (instruction-level simulation), by a factor
 *    that depends on the code: 54 and 90 times for the join example's two
 *    versions on a Raspberry Pi 4 (walkthrough 07)
 *  - Best for: A/B optimization comparison, finding exact instruction hotspots
 *  - Not for: Real-time profiling, measuring wall-clock time
 *
 * Usage:
 *   bench run ./MyTest --profile callgrind                    # Whole-process counts
 *   bench run ./MyTest --profile callgrind --profile-analyze  # Then callgrind_annotate
 *   # Cache simulation: wrap with valgrind directly:
 *   #   valgrind --tool=callgrind --fair-sched=try --instr-atstart=no --cache-sim=yes \
 *   #     ./MyTest --profile callgrind
 *
 * The profile is complete when valgrind exits: bench run checks it and runs
 * callgrind_annotate after that exit; under a manual wrap, read it then.
 */

#include <memory>
#include <optional>
#include <string>

#include "src/bench/inc/PerfConfig.hpp"
#include "src/bench/inc/PerfStats.hpp"
#include "src/bench/inc/Profiler.hpp"
#include "src/bench/inc/ProfilerReadiness.hpp"
#include "src/bench/inc/ValgrindTool.hpp"

namespace vernier {
namespace bench {

/* ----------------------------- CallgrindProfiler ----------------------------- */

/**
 * @brief Valgrind Callgrind profiler implementation.
 *
 * Under a wrap started by hand, switches instrumentation on before each
 * measured window and off as its last measured call returns (endMeasure()),
 * also when the window ends by an exception (abortMeasure()), so the profile
 * valgrind writes at exit holds the measured calls, not the harness's summary
 * and row after them, and not the rest of the process. It switches it from inside the process with
 * callgrind's client requests, dropping what was counted before the first
 * window, so the profile is the windows with or without --instr-atstart=no and
 * with valgrind's gdbserver off; a libbench built with NVALGRIND, which has no
 * requests, switches it with callgrind_control, which needs the gdbserver and
 * the wrap's --instr-atstart=no. Under the wrap `bench run
 * --profile callgrind` uses, the recording covers the whole process and is
 * left alone. Not under valgrind, nothing is switched and measurement proceeds
 * normally.
 *
 * Recommended invocation:
 *   valgrind --tool=callgrind --fair-sched=try --instr-atstart=no ./MyTest --profile callgrind
 */
class CallgrindProfiler final : public Profiler {
public:
  /**
   * @brief Decide the request now and report it as the registry does: one
   * that cannot record fails the run and creates nothing.
   */
  CallgrindProfiler(const PerfConfig& cfg, std::string testName);

  /** @brief Build from a decision that lets the request run. */
  CallgrindProfiler(const PerfConfig& cfg, std::string testName,
                    std::shared_ptr<const valgrind_tool::ValgrindPlan> plan);

  ~CallgrindProfiler() override = default;

  std::string toolName() const noexcept override { return "callgrind"; }
  std::string artifactDir() const noexcept override { return artifactDir_; }

  void beforeMeasure() override;

  /** @brief The last measured call returned: switch the recording off. */
  void endMeasure() noexcept override;

  /** @brief Say where the profile goes; switches the recording off first if endMeasure() did not.
   */
  void afterMeasure(const Stats& s) override;

  /**
   * @brief The measurement ended by an exception: switch the recording off,
   * as endMeasure() does, so the caller's code after it is not counted.
   */
  void abortMeasure() noexcept override;

private:
  void applyPlan();

  PerfConfig cfg_;
  std::string testName_;
  std::string artifactDir_;
  std::shared_ptr<const valgrind_tool::ValgrindPlan> plan_;
  bool runningUnderValgrind_{false};
  bool wrappedByRunner_{false};
  // True when this backend switches instrumentation around the measured
  // window: under a wrap started by hand, with callgrind's client requests
  // (every build but one with NVALGRIND) or callgrind_control on PATH; bench
  // run's wrap records the whole process.
  bool canToggle_{false};
};

/* --------------------------------- API --------------------------------- */

/**
 * @brief Read callgrind's mode from @p profileArgs into @p mode.
 * @return The error that refuses any word (callgrind takes none); nullopt
 *         when the mode was read.
 */
std::optional<ReadinessResult> parseCallgrindMode(const std::string& profileArgs,
                                                  valgrind_tool::ValgrindMode& mode);

/**
 * @brief The callgrind backend's readiness decision for @p request in @p ctx.
 *
 * The doctor's scopes probe the tool's start; a run reads its own memory map
 * for valgrind's callgrind (its executable: callgrind maps no preload of its
 * own). In a libbench built with NVALGRIND, which has no callgrind client
 * requests, a wrap started by hand is a caveat: with callgrind_control on
 * PATH, the window is switched through valgrind's gdbserver, and without it,
 * it cannot be switched.
 * --profile-analyze is bench run's, after the process exits: ready under its
 * wrap, an analysis-stage error under a wrap started by hand, and in the
 * doctor's scopes an analysis-stage error when callgrind_annotate is missing.
 * On success the result's plan is a ValgrindPlan.
 */
ReadinessResult checkCallgrindRequest(const ReadinessRequest& request, const ReadinessContext& ctx);

/**
 * @brief checkCallgrindRequest() for a process whose memory map shows
 * @p identity at the runtime scope (the two-argument form reads the map of
 * @p ctx's process).
 * @deprecated Use checkCallgrindRequest(), which reads this process's map.
 */
[[deprecated("use checkCallgrindRequest(), which reads this process's memory map")]] ReadinessResult
checkCallgrindRequestWithIdentity(const ReadinessRequest& request, const ReadinessContext& ctx,
                                  const valgrind_tool::ValgrindIdentity& identity);

namespace detail {

/**
 * @brief checkCallgrindRequest() for a process whose memory map shows
 * @p identity at the runtime scope, where its tests decide one.
 */
ReadinessResult checkCallgrindRequestWithIdentity(const ReadinessRequest& request,
                                                  const ReadinessContext& ctx,
                                                  const valgrind_tool::ValgrindIdentity& identity);

} // namespace detail

/**
 * @brief Factory function for callgrind profiler: the profiler takes the
 * run's decision for the request when it is constructed
 * (ProfilerRegistry::decideFor()).
 */
std::unique_ptr<Profiler> makeCallgrindProfiler(const PerfConfig& cfg, const std::string& testName);

} // namespace bench
} // namespace vernier

#endif // VERNIER_PROFILERCALLGRIND_HPP
