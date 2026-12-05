/**
 * @file ProfilerComputeSanitizer.cu
 * @brief NVIDIA Compute Sanitizer backend implementation.
 */

#include "src/bench/inc/ProfilerComputeSanitizer.hpp"

#include <cstdio>
#include <memory>
#include <string>
#include <utility>

#include "src/bench/inc/ProfilerComputeSanitizerChecks.hpp"
#include "src/bench/inc/ProfilerRegistry.hpp"

namespace vernier {
namespace bench {

/* ----------------------- Notice ----------------------- */

namespace {

// What the backend prints when the process is under the tool, which reports
// at process exit into its --log-file, or on its stdout without one: with the
// runner's folder under bench run's wrap; a wrap started by hand names none.
std::string wrappedNotice(const std::string& tool, const std::string& artifactDir) {
  return "[compute-sanitizer] tool=" + tool +
         " -- wrapping detected; compute-sanitizer reports at process exit, in its --log-file "
         "or on its stdout." +
         (artifactDir.empty() ? std::string() : " Artifact directory: " + artifactDir) + "\n";
}

} // namespace

/* ----------------------- ComputeSanitizerProfiler ----------------------- */

ComputeSanitizerProfiler::ComputeSanitizerProfiler(const PerfConfig& cfg, std::string testName)
    : ComputeSanitizerProfiler(cfg, std::move(testName),
                               ProfilerRegistry::instance().decideFor("compute-sanitizer", cfg)) {}

ComputeSanitizerProfiler::ComputeSanitizerProfiler(const PerfConfig& cfg, std::string testName,
                                                   const ReadinessResult& decision)
    : cfg_(cfg), testName_(std::move(testName)) {
  // The tool, by the readiness check's own parser. The registry refuses a
  // request holding a word the parser does not take before it decides; the
  // tool named decides (memcheck when none is).
  (void)parseSanitizerTool(cfg_.profileArgs, sanitizerTool_);

  // A decision that lets the check run is one for a process the tool
  // started: its report covers the whole process, in the runner's folder
  // under bench run's wrap and where its --log-file says under a wrap started
  // by hand. Any other decision has been reported, with the command that
  // wraps the binary, and failed the run: nothing is checked, and no folder
  // is named.
  runningUnderSanitizer_ = decision.collectionReady();
  if (runningUnderSanitizer_) {
    artifactDir_ = profiler_env::wholeProcessArtifactDir("compute-sanitizer");
  }
}

void ComputeSanitizerProfiler::beforeMeasure() {
  if (runningUnderSanitizer_) {
    std::fputs(wrappedNotice(sanitizerTool_, artifactDir_).c_str(), stderr);
  }
}

/* --------------------------------- API --------------------------------- */

std::unique_ptr<Profiler> makeComputeSanitizerProfiler(const PerfConfig& cfg,
                                                       const std::string& testName) {
  const ReadinessResult DECISION = ProfilerRegistry::instance().decideFor("compute-sanitizer", cfg);
  if (!DECISION.collectionReady()) {
    return nullptr;
  }
  return std::make_unique<ComputeSanitizerProfiler>(cfg, testName, DECISION);
}

namespace {

/** @brief The backend for a request the readiness check let collect. */
std::unique_ptr<Profiler> makePlannedComputeSanitizerProfiler(const PerfConfig& cfg,
                                                              const std::string& testName,
                                                              const ReadinessResult& result) {
  // The registry builds it only for a decision that lets collection run.
  return std::make_unique<ComputeSanitizerProfiler>(cfg, testName, result);
}

} // namespace

} // namespace bench
} // namespace vernier

// The check is libbench's (ProfilerComputeSanitizerChecks.cpp), which
// registers it with a passive profiler; this registration replaces that one
// with the backend in every build that has it.
VERNIER_REGISTER_READINESS_BACKEND("compute-sanitizer",
                                   ::vernier::bench::checkComputeSanitizerRequest,
                                   ::vernier::bench::makePlannedComputeSanitizerProfiler,
                                   "Install the CUDA toolkit; compute-sanitizer ships with it.",
                                   "NV_SANITIZER_INJECTION_PORT_BASE", "CUDA_INJECTION64_PATH")
