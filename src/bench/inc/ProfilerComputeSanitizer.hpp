#ifndef VERNIER_PROFILERCOMPUTESANITIZER_HPP
#define VERNIER_PROFILERCOMPUTESANITIZER_HPP
/**
 * @file ProfilerComputeSanitizer.hpp
 * @brief NVIDIA Compute Sanitizer backend -- GPU memory + concurrency checker.
 *
 * Compute Sanitizer (formerly cuda-memcheck) is the GPU analog of
 * valgrind's memcheck. It catches errors that crash kernels intermittently
 * or silently corrupt results:
 *  - Out-of-bounds device memory access
 *  - Misaligned loads / stores
 *  - Shared-memory races (--tool=racecheck)
 *  - Missed __syncthreads barriers (--tool=synccheck)
 *  - Uninitialized device memory reads (--tool=initcheck)
 *
 * Ships with the CUDA toolkit; no special permissions required. The cost
 * depends on the tool and the kernel: under memcheck a kernel that takes about
 * 20 us took about 56 times as long on a Jetson AGX Thor (walkthrough 17), so
 * use a low --cycles.
 *
 * Tools (selectable via --profile-args):
 *   memcheck   (default)  -- device access errors, leaks
 *   racecheck             -- shared-memory data races
 *   synccheck             -- __syncthreads correctness
 *   initcheck             -- reads from uninitialized device memory
 *
 * Invocation (compute-sanitizer wraps the binary externally; same pattern
 * as valgrind/callgrind):
 *
 *   compute-sanitizer --tool=memcheck \
 *       ./MyTest --profile compute-sanitizer --cycles 5 --gtest_filter='Gpu.Kernel'
 *
 * Whether compute-sanitizer started the process is the readiness check's
 * decision (ProfilerComputeSanitizerChecks.hpp): a run it did not start fails
 * with the wrap command, and no backend is built. The backend stamps the
 * chosen tool into the CSV profile metadata, with the runner's folder under
 * `bench run`'s wrap and none under a wrap started by hand, whose --log-file
 * says where the report goes. Built directly, by its constructor or
 * makeComputeSanitizerProfiler(), it takes the run's decision for the request
 * (ProfilerRegistry::decideFor()): outside the tool that request fails as a
 * run's does, with the same report, and nothing is checked.
 */

#include <memory>
#include <string>

#include "src/bench/inc/PerfConfig.hpp"
#include "src/bench/inc/PerfStats.hpp"
#include "src/bench/inc/Profiler.hpp"
#include "src/bench/inc/ProfilerReadiness.hpp"

namespace vernier {
namespace bench {

/* ----------------------- ComputeSanitizerProfiler ----------------------- */

class ComputeSanitizerProfiler final : public Profiler {
public:
  /**
   * @brief Build from the run's decision for the request, which the registry
   * makes and reports (ProfilerRegistry::decideFor()): one that cannot run
   * fails the run, names no folder and leaves the hooks with nothing to do.
   */
  ComputeSanitizerProfiler(const PerfConfig& cfg, std::string testName);

  /** @brief Build from a decision already made (the registry's path). */
  ComputeSanitizerProfiler(const PerfConfig& cfg, std::string testName,
                           const ReadinessResult& decision);
  ~ComputeSanitizerProfiler() override = default;

  std::string toolName() const noexcept override { return "compute-sanitizer"; }
  std::string artifactDir() const noexcept override { return artifactDir_; }

  /** @brief Under the tool, say so: it reports when the process exits. */
  void beforeMeasure() override;

private:
  std::string artifactDir_;
  std::string sanitizerTool_;         // memcheck | racecheck | synccheck | initcheck
  bool runningUnderSanitizer_{false}; ///< The decision lets the tool's check run.
};

/* --------------------------------- API --------------------------------- */

/**
 * @brief Factory: the backend for the run's decision for the request
 * (ProfilerRegistry::decideFor()) when the decision lets the tool's check run,
 * which it does only when compute-sanitizer started this process; nullptr
 * otherwise, once the decision has been reported and the run failed.
 */
std::unique_ptr<Profiler> makeComputeSanitizerProfiler(const PerfConfig& cfg,
                                                       const std::string& testName);

} // namespace bench
} // namespace vernier

#endif // VERNIER_PROFILERCOMPUTESANITIZER_HPP
