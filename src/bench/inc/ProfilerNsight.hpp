#ifndef VERNIER_PROFILERNSIGHT_HPP
#define VERNIER_PROFILERNSIGHT_HPP
/**
 * @file ProfilerNsight.hpp
 * @brief NVIDIA Nsight profiler backend for GPU benchmarking.
 *
 * Behavior:
 *  - Nsight Systems (nsys) and Nsight Compute (ncu) record a process only when
 *    they start it: neither can attach to one that is already running. This
 *    backend never starts either tool.
 *  - Under an nsys or ncu session (`bench run --profile nsight|ncu`, or a
 *    wrap typed by hand) the backend stays passive and says which tool owns
 *    the capture.
 *  - Without a session the request fails at its readiness check
 *    (ProfilerNsightChecks.hpp), which prints the command that captures the
 *    run, and no backend is built. Built directly, by its constructor or
 *    makeNsightProfiler(), the backend takes the run's decision for the
 *    request (ProfilerRegistry::decideFor()): a request the run refuses fails
 *    as a run's does, with the same report, and nothing is marked.
 *  - Each measured window is marked with an NVTX range named after the test.
 *    A window that ends by an exception pops its range at once
 *    (abortMeasure()), so what runs after the failure is outside it and the
 *    next window pushes a range of its own.
 *  - Artifact folder: the runner's folder under `bench run`; none under a
 *    wrap typed by hand, whose report goes where its -o says.
 *
 * Usage:
 *  @code{.cpp}
 *  PERF_GPU_TEST(MyKernel, Benchmark) {
 *    PERF_GPU_GUARD(perf); // attaches the profiler hooks
 *    // ... test code ...
 *  }
 *  @endcode
 *
 *  Then run with:
 *    bench run <binary> --profile nsight       # Nsight Systems (timeline)
 *    bench run <binary> --profile ncu          # Nsight Compute (kernel analysis)
 *    --profile nsight --profile-args compute   # Compute mode via the nsight name
 *    --profile ncu --profile-args replay       # Compute with the replay metric list
 *    --profile ncu --profile-args '--set full' # a section set, sections, metrics
 *                                              # (parseNsightRequest())
 *
 * Notes:
 *  - Both names dispatch to this backend; "ncu" forces Compute mode.
 *  - Nsight Compute replays every kernel launch several times: keep the
 *    launch count small (--cycles 3 --repeats 1).
 *  - Requires NVIDIA Nsight tools to be installed.
 */

#include <array>
#include <memory>
#include <string>

#include "src/bench/inc/PerfConfig.hpp"
#include "src/bench/inc/PerfStats.hpp"
#include "src/bench/inc/Profiler.hpp"
#include "src/bench/inc/ProfilerReadiness.hpp"

namespace vernier {
namespace bench {

/* ----------------------------- Enums ----------------------------- */

/**
 * @brief Nsight profiler mode selection.
 */
enum class NsightMode {
  Systems,      ///< Nsight Systems (nsys) - timeline profiling (default)
  Compute,      ///< Nsight Compute (ncu) - kernel analysis
  ComputeReplay ///< Nsight Compute with the REPLAY_METRICS list
};

/* ----------------------------- Replay Metrics ----------------------------- */

/**
 * @brief The metrics the replay mode's ncu command asks for: the
 * throughputs, achieved occupancy, warp execution and branch efficiency,
 * registers per thread and the instruction mix (the ALU, FMA and load/store
 * pipes). Not every name is one `ncu --query-metrics` lists:
 * launch__registers_per_thread is a launch attribute, which the query lists
 * on neither the RTX 5000 Ada nor the Jetson AGX Thor and ncu collects all
 * the same; and a GPU without a metric gets nothing for it, without a word
 * from ncu, as the Jetson AGX Thor, which has no dram__ metric, gets no DRAM
 * throughput. bench run names such a metric after the run. The shared route
 * table's replay rows pin the list, which bench run's route gives too.
 */
inline constexpr std::array<const char*, 11> REPLAY_METRICS = {
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "l1tex__throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    "smsp__thread_inst_executed_per_inst_executed.pct",
    "smsp__sass_average_branch_targets_threads_uniform.pct",
    "launch__registers_per_thread",
    "smsp__inst_executed_pipe_alu.avg.pct_of_peak_sustained_elapsed",
    "smsp__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed",
    "smsp__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed",
};

/** @brief REPLAY_METRICS as ncu's --metrics takes them: joined with ','. */
[[nodiscard]] inline std::string replayMetricList() {
  std::string out;
  for (const char* METRIC : REPLAY_METRICS) {
    if (!out.empty()) {
      out += ',';
    }
    out += METRIC;
  }
  return out;
}

/* ----------------------------- NsightProfiler ----------------------------- */

class NsightProfiler final : public Profiler {
public:
  /**
   * @brief Build from the run's decision for the request, which the registry
   * makes and reports (ProfilerRegistry::decideFor()): one that cannot
   * collect fails the run, names no folder and leaves the hooks with nothing
   * to do.
   */
  NsightProfiler(const PerfConfig& cfg, std::string testName);

  /** @brief Build from a decision already made (the registry's path). */
  NsightProfiler(const PerfConfig& cfg, std::string testName, const ReadinessResult& decision);
  ~NsightProfiler() override;

  std::string toolName() const noexcept override { return "nsight"; }
  std::string artifactDir() const noexcept override { return artifactDir_; }

  void beforeMeasure() override;
  /** @brief The last measured call returned: pop the window's range. */
  void endMeasure() noexcept override;
  void afterMeasure(const Stats& s) override;
  void abortMeasure() noexcept override;

private:
  void popRange() noexcept;

  std::string testName_;
  std::string artifactDir_;

  // True while the NVTX range pushed by beforeMeasure() is open, so it is
  // popped exactly once: by endMeasure() or afterMeasure(), by abortMeasure()
  // when the measurement ends by an exception, or by the destructor.
  bool nvtxRangePush_ = false;
  bool ready_ = false; ///< The decision lets collection run: a session records the process.
};

/* --------------------------------- API --------------------------------- */

/**
 * @brief Factory: the backend for the run's decision for the request
 * (ProfilerRegistry::decideFor()) when the decision lets collection run,
 * which it does only under an nsys or ncu session; nullptr otherwise, once
 * the decision has been reported and the run failed.
 */
std::unique_ptr<Profiler> makeNsightProfiler(const PerfConfig& cfg, const std::string& testName);

} // namespace bench
} // namespace vernier

#endif // VERNIER_PROFILERNSIGHT_HPP