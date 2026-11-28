/**
 * @file ProfilerMemcheck.cpp
 * @brief Valgrind Memcheck implementation.
 *
 * Memcheck checks the whole process when valgrind runs it; the backend only
 * reports where the artifacts belong. Whether valgrind's memcheck runs the
 * process is the readiness check's decision.
 */

#include "src/bench/inc/ProfilerMemcheck.hpp"

#include <string>
#include <utility>
#include <vector>

#include "src/bench/inc/ProfilerEnv.hpp"
#include "src/bench/inc/ProfilerRegistry.hpp"

namespace vernier {
namespace bench {

/* ----------------------------- Mode and Check ----------------------------- */

std::optional<ReadinessResult> parseMemcheckMode(const std::string& profileArgs,
                                                 valgrind_tool::ValgrindMode& mode) {
  mode = valgrind_tool::ValgrindMode{};
  mode.tool = "memcheck";
  // The full leak check is the default; errors are the log's, not the status's.
  mode.options = {"--leak-check=full", "--error-exitcode=0"};
  bool trackOrigins = false;
  for (const std::string& WORD : valgrind_tool::modeWords(profileArgs)) {
    if (WORD == "track-origins") {
      trackOrigins = true;
    } else if (WORD != "leak-full") {
      return valgrind_tool::refusedWord("memcheck", WORD, {"leak-full", "track-origins"});
    }
  }
  if (trackOrigins) {
    mode.options.push_back("--track-origins=yes");
    mode.unseen.push_back("--track-origins=yes");
  }
  return std::nullopt;
}

ReadinessResult checkMemcheckRequest(const ReadinessRequest& request, const ReadinessContext& ctx) {
  valgrind_tool::ValgrindMode mode;
  if (auto refused = parseMemcheckMode(request.profileArgs, mode)) {
    return *refused;
  }
  ReadinessResult result = valgrind_tool::decideCollection(
      "memcheck", mode, request, ctx,
      valgrind_tool::wrapRemedy("memcheck", mode, request.profileArgs));
  if (!request.analyze) {
    return result;
  }
  return valgrind_tool::withAnalysis(
      std::move(result),
      readinessResult(ReadinessCause::UNSUPPORTED,
                      "--profile-analyze: memcheck has no automatic analysis; its log is the "
                      "report, and the check still runs",
                      "Read memcheck's log after the process exits, and drop --profile-analyze.",
                      ReadinessStage::ANALYSIS));
}

/* ----------------------------- MemcheckProfiler ----------------------------- */

MemcheckProfiler::MemcheckProfiler(const PerfConfig& cfg, std::string testName)
    : cfg_(cfg), testName_(std::move(testName)) {
  // Decided as the registry decides the request, once for the run; a request
  // that cannot collect creates nothing.
  const ReadinessResult DECISION = ProfilerRegistry::instance().decideFor("memcheck", cfg_);
  if (DECISION.collectionReady()) {
    plan_ = valgrind_tool::readyPlan(DECISION);
    // A folder that cannot be created is the case's failure, reported once;
    // the data is where the wrap writes it.
    artifactDir_ =
        profiler_env::caseArtifactDir("memcheck", cfg_.artifactRoot, testName_, "memcheck")
            .value_or("");
  }
}

MemcheckProfiler::MemcheckProfiler(const PerfConfig& cfg, std::string testName,
                                   std::shared_ptr<const valgrind_tool::ValgrindPlan> plan)
    : cfg_(cfg), testName_(std::move(testName)), plan_(std::move(plan)) {
  artifactDir_ = profiler_env::caseArtifactDir("memcheck", cfg_.artifactRoot, testName_, "memcheck")
                     .value_or("");
}

void MemcheckProfiler::beforeMeasure() {
  // Memcheck runs continuously; nothing to toggle. Logs at process exit.
}

void MemcheckProfiler::afterMeasure(const Stats& /*s*/) {
  // Memcheck writes its log at process exit when running under valgrind.
}

/* --------------------------------- API --------------------------------- */

std::unique_ptr<Profiler> makeMemcheckProfiler(const PerfConfig& cfg, const std::string& testName) {
  return std::make_unique<MemcheckProfiler>(cfg, testName);
}

namespace {

std::unique_ptr<Profiler> makePlannedMemcheckProfiler(const PerfConfig& cfg,
                                                      const std::string& testName,
                                                      const ReadinessResult& result) {
  return detail::plannedProfiler<MemcheckProfiler, valgrind_tool::ValgrindPlan>("memcheck", cfg,
                                                                                testName, result);
}

} // namespace

} // namespace bench
} // namespace vernier

VERNIER_REGISTER_READINESS_BACKEND("memcheck", ::vernier::bench::checkMemcheckRequest,
                                   ::vernier::bench::makePlannedMemcheckProfiler,
                                   "apt install valgrind (memcheck is its default tool).")
