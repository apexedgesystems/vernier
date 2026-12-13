/**
 * @file ProfilerNsight.cu
 * @brief NVIDIA Nsight profiler integration for GPU benchmarks.
 *
 * nsys and ncu record a process only when they start it; neither can attach
 * to one that is already running. The backend therefore never launches either
 * tool: under a session it marks each measured window with an NVTX range and
 * stays passive; a request no session records is refused, with the command
 * that captures the run, as the registry refuses it.
 */

#include "src/bench/inc/ProfilerNsight.hpp"

#include <cstdio>
#include <memory>
#include <string>
#include <utility>

#include "src/bench/inc/Nvtx.hpp"
#include "src/bench/inc/ProfilerEnv.hpp"
#include "src/bench/inc/ProfilerNsightChecks.hpp"
#include "src/bench/inc/ProfilerReadiness.hpp"
#include "src/bench/inc/ProfilerRegistry.hpp"

namespace vernier {
namespace bench {

namespace {

/** @brief The backend a request names: `ncu` for --profile ncu, `nsight` for any other. */
const char* backendOf(const PerfConfig& cfg) { return cfg.profileTool == "ncu" ? "ncu" : "nsight"; }

/** @brief The Nsight backend for a request the readiness check let collect. */
std::unique_ptr<Profiler> makePlannedNsightProfiler(const PerfConfig& cfg,
                                                    const std::string& testName,
                                                    const ReadinessResult& result) {
  return std::make_unique<NsightProfiler>(cfg, testName, result);
}

} // namespace

NsightProfiler::NsightProfiler(const PerfConfig& cfg, std::string testName)
    : NsightProfiler(cfg, std::move(testName),
                     ProfilerRegistry::instance().decideFor(backendOf(cfg), cfg)) {}

NsightProfiler::NsightProfiler(const PerfConfig& cfg, std::string testName,
                               const ReadinessResult& decision)
    : testName_(std::move(testName)), ready_(decision.collectionReady()) {
  // A decision that lets collection run is one for a process an nsys or ncu
  // session records: its report covers the whole process, in the runner's
  // folder under bench run's wrap and where its -o says under a wrap typed by
  // hand. Any other decision has been reported, with the command that
  // captures the run, and failed the run: no range is pushed and no folder is
  // named. The folder carries the name of the tool that was asked for: `.ncu`
  // for --profile ncu, `.nsight` for --profile nsight in any of its modes.
  if (!ready_) {
    return;
  }
  artifactDir_ = profiler_env::wholeProcessArtifactDir(backendOf(cfg));
  std::fprintf(stderr,
               "[nsight] this process runs under %s, which writes the report when the "
               "process exits.\n",
               profiler_env::nsightSessionTool().c_str());
}

NsightProfiler::~NsightProfiler() { popRange(); }

void NsightProfiler::beforeMeasure() {
  // Name the measured window after the test: a labeled range in the nsys
  // timeline, and a range ncu's --nvtx filters can select. Popped in
  // endMeasure() as the last measured call returns (by afterMeasure() when
  // endMeasure() did not), or in abortMeasure() when the measurement ends by
  // an exception; never pushed twice. A refused request marks nothing.
#if VERNIER_NVTX_USABLE
  if (ready_ && !nvtxRangePush_) {
    ::nvtxRangePushA(testName_.c_str());
    nvtxRangePush_ = true;
  }
#endif
}

void NsightProfiler::endMeasure() noexcept { popRange(); }

void NsightProfiler::afterMeasure(const Stats& /*s*/) { popRange(); }

// The window ended by an exception: its range closes now rather than when the
// case goes away, so recovery work and a second case are not attributed to
// the failed window, and the next window pushes a range of its own.
void NsightProfiler::abortMeasure() noexcept { popRange(); }

void NsightProfiler::popRange() noexcept {
#if VERNIER_NVTX_USABLE
  if (nvtxRangePush_) {
    ::nvtxRangePop();
    nvtxRangePush_ = false;
  }
#endif
}

std::unique_ptr<Profiler> makeNsightProfiler(const PerfConfig& cfg, const std::string& testName) {
  const ReadinessResult DECISION = ProfilerRegistry::instance().decideFor(backendOf(cfg), cfg);
  if (!DECISION.collectionReady()) {
    return nullptr;
  }
  return std::make_unique<NsightProfiler>(cfg, testName, DECISION);
}

} // namespace bench
} // namespace vernier

// The checks are libbench's (ProfilerNsightChecks.cpp), which registers them
// with a passive profiler; these registrations replace that one with the
// Nsight backend in every build that has it.
VERNIER_REGISTER_READINESS_BACKEND("nsight", ::vernier::bench::checkNsightRequest,
                                   ::vernier::bench::makePlannedNsightProfiler,
                                   "Install NVIDIA Nsight Systems (nsys) or Nsight Compute "
                                   "(ncu), the tool the mode needs.",
                                   "NSYS_PROFILING_SESSION_ID", "NV_NSIGHT_INJECTION_PORT_BASE")

// Nsight Compute as its own first-class name: the same backend, whose mode
// the tool name selects. Kernel replay's metrics need many launches, so it
// stays a pass of its own (--profile-args replay).
VERNIER_REGISTER_READINESS_BACKEND("ncu", ::vernier::bench::checkNsightRequest,
                                   ::vernier::bench::makePlannedNsightProfiler,
                                   "Install NVIDIA Nsight Compute (ncu).",
                                   "NSYS_PROFILING_SESSION_ID", "NV_NSIGHT_INJECTION_PORT_BASE")
