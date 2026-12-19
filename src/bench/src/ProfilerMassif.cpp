/**
 * @file ProfilerMassif.cpp
 * @brief Valgrind Massif heap profiler implementation.
 *
 * Massif records the whole process when valgrind runs it; the backend only
 * reports where the artifacts belong. Whether valgrind's massif runs the
 * process is the readiness check's decision.
 */

#include "src/bench/inc/ProfilerMassif.hpp"

#include <string>
#include <utility>
#include <vector>

#include "src/bench/inc/ProfilerEnv.hpp"
#include "src/bench/inc/ProfilerRegistry.hpp"

namespace vernier {
namespace bench {

/* ----------------------------- Mode and Check ----------------------------- */

std::optional<ReadinessResult> parseMassifMode(const std::string& profileArgs,
                                               valgrind_tool::ValgrindMode& mode) {
  mode = valgrind_tool::ValgrindMode{};
  mode.tool = "massif";
  bool pages = false;
  bool stacks = false;
  for (const std::string& WORD : valgrind_tool::modeWords(profileArgs)) {
    if (WORD == "pages") {
      pages = true;
    } else if (WORD == "stacks") {
      stacks = true;
    } else {
      return valgrind_tool::refusedWord("massif", WORD, {"pages", "stacks"});
    }
  }
  if (pages && stacks) {
    return readinessResult(ReadinessCause::CONFIGURATION,
                           "valgrind's massif cannot combine pages (--pages-as-heap=yes) with "
                           "stacks (--stacks=yes); choose one",
                           "Use --profile-args pages or --profile-args stacks.");
  }
  if (pages) {
    mode.options.push_back("--pages-as-heap=yes");
  }
  if (stacks) {
    mode.options.push_back("--stacks=yes");
  }
  mode.unseen = mode.options;
  return std::nullopt;
}

ReadinessResult checkMassifRequest(const ReadinessRequest& request, const ReadinessContext& ctx) {
  valgrind_tool::ValgrindMode mode;
  if (auto refused = parseMassifMode(request.profileArgs, mode)) {
    return *refused;
  }
  ReadinessResult result = valgrind_tool::decideCollection(
      "massif", mode, request, ctx, valgrind_tool::wrapRemedy("massif", mode, request.profileArgs));
  if (!request.analyze) {
    return result;
  }
  return valgrind_tool::withAnalysis(
      std::move(result),
      readinessResult(ReadinessCause::UNSUPPORTED,
                      "--profile-analyze: massif has no automatic analysis; the capture still "
                      "runs and its profile is kept",
                      "Read the profile with ms_print after the process exits, and drop "
                      "--profile-analyze.",
                      ReadinessStage::ANALYSIS));
}

/* ----------------------------- MassifProfiler ----------------------------- */

MassifProfiler::MassifProfiler(const PerfConfig& cfg, std::string /*testName*/) {
  // Decided as the registry decides the request, once for the run; a request
  // that cannot collect creates nothing.
  if (ProfilerRegistry::instance().decideFor("massif", cfg).collectionReady()) {
    // The data is where the wrap writes it: no folder is created.
    artifactDir_ = profiler_env::wholeProcessArtifactDir("massif");
  }
}

MassifProfiler::MassifProfiler(const PerfConfig& /*cfg*/, std::string /*testName*/,
                               std::shared_ptr<const valgrind_tool::ValgrindPlan> /*plan*/)
    : artifactDir_(profiler_env::wholeProcessArtifactDir("massif")) {}

/* --------------------------------- API --------------------------------- */

std::unique_ptr<Profiler> makeMassifProfiler(const PerfConfig& cfg, const std::string& testName) {
  return std::make_unique<MassifProfiler>(cfg, testName);
}

namespace {

std::unique_ptr<Profiler> makePlannedMassifProfiler(const PerfConfig& cfg,
                                                    const std::string& testName,
                                                    const ReadinessResult& result) {
  return detail::plannedProfiler<MassifProfiler, valgrind_tool::ValgrindPlan>("massif", cfg,
                                                                              testName, result);
}

} // namespace

} // namespace bench
} // namespace vernier

VERNIER_REGISTER_READINESS_BACKEND("massif", ::vernier::bench::checkMassifRequest,
                                   ::vernier::bench::makePlannedMassifProfiler,
                                   "apt install valgrind (massif ships with it).")
