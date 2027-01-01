/**
 * @file ProfilerHeaptrack.cpp
 * @brief Heaptrack heap-profiler backend implementation.
 *
 * heaptrack records the whole process when it runs it; the backend only
 * reports where the artifacts belong and warns when an allocator hides C++
 * allocations from it. Whether heaptrack runs the process is the readiness
 * check's decision, read from the process's memory map.
 */

#include "src/bench/inc/ProfilerHeaptrack.hpp"

#include <unistd.h>

#include <cstdio>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "src/bench/inc/ProfilerEnv.hpp"
#include "src/bench/inc/ProfilerRegistry.hpp"
#include "src/bench/inc/ValgrindTool.hpp"
#include "src/bench/src/ProcMaps.hpp"

namespace vernier {
namespace bench {

namespace {

/// heaptrack's preload interposes the malloc family only. An allocator that
/// exports its own operator new (tcmalloc does) serves C++ allocations
/// without ever calling malloc, so they never reach the trace.
bool operatorNewReplaced(const std::string& mapsText) {
  return !proc_maps::firstFileNamed(mapsText, "libtcmalloc").empty();
}

ReadinessResult heaptrackMissing() {
  return readinessResult(ReadinessCause::MISSING, "heaptrack not found on PATH",
                         "apt install heaptrack (and optionally heaptrack-gui).");
}

/**
 * @brief The option that keeps heaptrack's viewer closed under a probe of @p tool: heaptrack 1.3
 * and later, once they have recorded, run the heaptrack_gui beside their script and wait for it.
 * --record-only where `heaptrack --help` names it (1.5), else --raw (1.3, 1.4); none where there
 * is no viewer, or for a heaptrack that names neither, which opens none.
 */
std::string noViewerOption(const std::string& tool, const ReadinessContext& ctx) {
  std::error_code ec;
  const std::filesystem::path SCRIPT = std::filesystem::canonical(tool, ec);
  const auto VIEWER = resolveExecutable((SCRIPT.parent_path() / "heaptrack_gui").string(), ctx);
  if (!VIEWER || !VIEWER->executable) {
    return "";
  }
  const std::string HELP = runBoundedProbe({tool, "--help"}, 5000, ctx).output;
  for (const char* OPTION : {"--record-only", "--raw"}) {
    if (HELP.find(OPTION) != std::string::npos) {
      return OPTION;
    }
  }
  return "";
}

/// One probe: its command, as the row names it, and how it ended.
struct HeaptrackProbe {
  std::string command;
  ProbeResult result;
};

/// @p tool records @p program into @p dir, with @p option (noViewerOption()).
HeaptrackProbe runProbe(const std::string& tool, const std::string& option,
                        const std::string& program, const std::string& dir,
                        const ReadinessContext& ctx) {
  std::vector<std::string> argv{tool, "-o", dir + "/probe", program};
  if (!option.empty()) {
    argv.insert(argv.begin() + 1, option);
  }
  return {tool + (option.empty() ? "" : " " + option) + " -o <private directory>/probe " + program,
          runBoundedProbe(argv, HEAPTRACK_PROBE_TIMEOUT_MS, ctx)};
}

/// Whether the interpreter of a trace is there: @p printed, what heaptrack --raw printed, names it
/// between the two pipes of the command that reads the trace.
bool interpreterThere(const std::string& printed, const ReadinessContext& ctx) {
  const std::string PIPE = " | ";
  const std::size_t FROM = printed.find(PIPE);
  const std::size_t TO = printed.rfind(PIPE);
  return FROM != TO &&
         resolveExecutable(printed.substr(FROM + PIPE.size(), TO - FROM - PIPE.size()), ctx);
}

/// What the doctor's status probe found.
struct StatusProbe {
  /// Set when the probe could not tell: the row's result.
  std::optional<ReadinessResult> failure;
  /// heaptrack exited 0 for a program that fails.
  bool dropsStatus = false;
  /// The probe's command, as the row names it.
  std::string command;
};

/**
 * @brief The doctor's status probe: @p tool, the heaptrack the first probe
 * ran, runs /bin/false into a private directory, with @p option as there. A
 * heaptrack that exits 0 for it drops the status of the program it runs
 * (heaptrack 1.3's script ends with its trace compressor's status; 1.5 passes
 * the program's through); one whose end cannot be read is UNUSABLE.
 */
StatusProbe probeStatus(const std::string& tool, const std::string& option,
                        const ReadinessContext& ctx) {
  StatusProbe status;
  const auto FALSE_PROGRAM = resolveExecutable("/bin/false", ctx);
  if (!FALSE_PROGRAM || !FALSE_PROGRAM->executable) {
    status.failure =
        readinessResult(ReadinessCause::MISSING_HELPER,
                        "/bin/false, the program heaptrack's status probe runs, is missing",
                        "Restore /bin/false (coreutils).");
    return status;
  }
  const ProbeScratch SCRATCH(ctx);
  if (!SCRATCH.ok()) {
    status.failure =
        readinessResult(ReadinessCause::INTERNAL,
                        "no private directory could be created for heaptrack's status probe",
                        "Check that TMPDIR (or /tmp) is writable.");
    return status;
  }
  const auto [COMMAND, PROBE] = runProbe(tool, option, FALSE_PROGRAM->path, SCRATCH.path(), ctx);
  status.command = COMMAND;
  if (auto unseen = unobservedProbe("heaptrack's status probe, " + status.command, PROBE)) {
    status.failure = std::move(unseen);
    return status;
  }
  if (PROBE.succeeded()) {
    status.dropsStatus = true;
    return status;
  }
  if (!PROBE.started || PROBE.timedOut) {
    status.failure =
        readinessResult(ReadinessCause::UNUSABLE,
                        "heaptrack's status probe did not run to its end: " + status.command +
                            ": " + PROBE.describe(),
                        "Run heaptrack /bin/false by hand to see why.");
  }
  return status;
}

/**
 * @brief The doctor's probes: heaptrack records /bin/true into a private
 * directory, then runs /bin/false (probeStatus()). A heaptrack that records is
 * READY. The row of one that drops the status of the program it runs says so:
 * such a heaptrack's exit status does not tell a benchmark that failed from
 * one that passed.
 */
ReadinessResult probeHeaptrack(const ReadinessContext& ctx) {
  const auto TOOL = resolveExecutable("heaptrack", ctx);
  if (!TOOL) {
    return heaptrackMissing();
  }
  if (!TOOL->executable) {
    return readinessResult(ReadinessCause::UNUSABLE, TOOL->path + " is not an executable file",
                           "Reinstall heaptrack, or fix PATH so it finds a working heaptrack.");
  }
  const auto TRUE_PROGRAM = resolveExecutable("/bin/true", ctx);
  if (!TRUE_PROGRAM || !TRUE_PROGRAM->executable) {
    return readinessResult(ReadinessCause::MISSING_HELPER,
                           "/bin/true, the program heaptrack's probe records, is missing",
                           "Restore /bin/true (coreutils).");
  }
  const ProbeScratch SCRATCH(ctx);
  if (!SCRATCH.ok()) {
    return readinessResult(ReadinessCause::INTERNAL,
                           "no private directory could be created for heaptrack's probe",
                           "Check that TMPDIR (or /tmp) is writable.");
  }
  const std::string OPTION = noViewerOption(TOOL->path, ctx);
  HeaptrackProbe probe = runProbe(TOOL->path, OPTION, TRUE_PROGRAM->path, SCRATCH.path(), ctx);
  if (OPTION == "--raw" && probe.result.succeeded() &&
      !interpreterThere(probe.result.output, ctx)) {
    // --raw skips heaptrack's own look for its interpreter; without the option heaptrack names
    // the one it lacks and stops before it opens its viewer.
    probe = runProbe(TOOL->path, "", TRUE_PROGRAM->path, SCRATCH.path(), ctx);
  }
  const auto& [COMMAND, PROBE] = probe;
  if (auto unseen = unobservedProbe("heaptrack's probe, " + COMMAND, PROBE)) {
    return *unseen;
  }
  if (!PROBE.succeeded()) {
    const std::string TAIL = outputTail(PROBE.output);
    return readinessResult(ReadinessCause::UNUSABLE,
                           "heaptrack does not record /bin/true: " + COMMAND + ": " +
                               PROBE.describe() + (TAIL.empty() ? std::string{} : ": " + TAIL),
                           "Run heaptrack /bin/true by hand to see why; reinstall heaptrack if its "
                           "libraries are missing.");
  }
  // heaptrack appends the suffix of the compression it was built with, after .raw with --raw.
  for (const char* SUFFIX : {".zst", ".gz", ".raw.zst", ".raw.gz"}) {
    std::error_code ec;
    if (std::filesystem::file_size(SCRATCH.path() + "/probe" + SUFFIX, ec) > 0 && !ec) {
      const StatusProbe STATUS = probeStatus(TOOL->path, OPTION, ctx);
      if (STATUS.failure) {
        return *STATUS.failure;
      }
      std::string message =
          "heaptrack records /bin/true (probe: " + COMMAND + ", which wrote probe" + SUFFIX + ")";
      if (STATUS.dropsStatus) {
        message += "; it exits 0 for a program that fails (probe: " + STATUS.command +
                   "), so its exit status does not say whether a benchmark run under it passed; "
                   "the benchmark's own output does";
      }
      return readinessResult(ReadinessCause::READY, message, "");
    }
  }
  return readinessResult(ReadinessCause::UNUSABLE,
                         "heaptrack exited 0 but wrote no trace: " + COMMAND,
                         "Run heaptrack /bin/true by hand to see why.");
}

ReadinessResult decideHeaptrack(const ReadinessRequest& request, const ReadinessContext& ctx,
                                const std::string* mapsText) {
  for (const std::string& WORD : valgrind_tool::modeWords(request.profileArgs)) {
    return valgrind_tool::refusedWord("heaptrack", WORD, {});
  }
  const std::string MAPS = mapsText != nullptr ? *mapsText : proc_maps::mapsOf(ctx.self());
  auto plan = std::make_shared<HeaptrackPlan>();
  ReadinessResult result;
  if (request.scope == ReadinessScope::RUNTIME) {
    if (!heaptrackMapped(MAPS)) {
      plan->launch = LaunchContext::NOT_WRAPPED;
      if (!resolveExecutable("heaptrack", ctx)) {
        result = heaptrackMissing();
      } else {
        // bench run's wrap (heaptrackWrapArguments()), its trace in the working directory.
        std::string wrap = "heaptrack";
        for (const std::string& ARG : heaptrackWrapArguments(".")) {
          wrap += " " + ARG;
        }
        result = readinessResult(
            ReadinessCause::MISSING,
            "heaptrack collects only when heaptrack runs the process, and heaptrack does not run "
            "this one",
            "Wrap it: " + wrap +
                " <this-binary> --profile heaptrack [...]; or run it with bench run --profile "
                "heaptrack, which wraps it.");
      }
    } else {
      const bool BY_RUNNER = request.launch == LaunchContext::RUNNER_WRAPPED;
      plan->launch = BY_RUNNER ? LaunchContext::RUNNER_WRAPPED : LaunchContext::MANUALLY_WRAPPED;
      result = readinessResult(ReadinessCause::READY,
                               BY_RUNNER ? "heaptrack runs this process, under bench run's wrap"
                                         : "heaptrack runs this process, under a wrap started by "
                                           "hand",
                               "");
    }
  } else {
    result = probeHeaptrack(ctx);
    // The doctor runs inside the benchmark binary (--profile-check), so its
    // map is the map of the process heaptrack would record.
    if (result.report.status == EnvReport::Status::Ok && operatorNewReplaced(MAPS)) {
      result = readinessResult(
          ReadinessCause::CAVEAT,
          "heaptrack records /bin/true, but libtcmalloc is loaded in this process: C++ "
          "allocations will be missing from its trace",
          "Use a build without tcmalloc (-DVERNIER_LINK_TCMALLOC=OFF, the default) and do not "
          "preload it.");
    }
  }
  result.plan = std::move(plan);
  if (!request.analyze) {
    return result;
  }
  return valgrind_tool::withAnalysis(
      std::move(result),
      readinessResult(ReadinessCause::UNSUPPORTED,
                      "--profile-analyze: heaptrack has no automatic analysis; the capture still "
                      "runs and its trace is kept",
                      "Read the trace with heaptrack_print (or heaptrack_gui) after the process "
                      "exits, and drop --profile-analyze.",
                      ReadinessStage::ANALYSIS));
}

std::shared_ptr<const HeaptrackPlan> readyPlan(const ReadinessResult& result) {
  if (!result.collectionReady()) {
    return nullptr;
  }
  return std::dynamic_pointer_cast<const HeaptrackPlan>(result.plan);
}

ReadinessResult decideNow(const PerfConfig& cfg) {
  const ReadinessContext CTX = ReadinessContext::capture();
  ReadinessRequest request = readinessRequestFor(cfg, ReadinessScope::RUNTIME, CTX);
  request.backend = "heaptrack";
  return checkHeaptrackRequest(request, CTX);
}

} // namespace

/* ----------------------------- Check ----------------------------- */

std::vector<std::string> heaptrackWrapArguments(const std::string& dir) {
  return {"-o", dir + "/run"};
}

bool heaptrackMapped(const std::string& mapsText) {
  // libheaptrack_preload.so in a program heaptrack started (1.3 to 1.5 map it
  // whether or not they export LD_PRELOAD to it), libheaptrack_inject.so in
  // one it attached to.
  return !proc_maps::firstFileNamed(mapsText, "libheaptrack_preload.so").empty() ||
         !proc_maps::firstFileNamed(mapsText, "libheaptrack_inject.so").empty();
}

ReadinessResult checkHeaptrackRequest(const ReadinessRequest& request,
                                      const ReadinessContext& ctx) {
  return decideHeaptrack(request, ctx, nullptr);
}

ReadinessResult checkHeaptrackRequestWithMaps(const ReadinessRequest& request,
                                              const ReadinessContext& ctx,
                                              const std::string& mapsText) {
  return decideHeaptrack(request, ctx, &mapsText);
}

/* ----------------------------- HeaptrackProfiler ----------------------------- */

HeaptrackProfiler::HeaptrackProfiler(const PerfConfig& cfg, std::string testName)
    : cfg_(cfg), testName_(std::move(testName)) {
  // Decided first and reported as the registry reports its own decisions; a
  // request that cannot collect creates nothing.
  const ReadinessResult DECISION = decideNow(cfg_);
  if (ProfilerRegistry::instance().reportDecision("heaptrack", DECISION)) {
    plan_ = readyPlan(DECISION);
    artifactDir_ = profiler_env::resolveArtifactDir(cfg_.profileTool, cfg_.artifactRoot, testName_,
                                                    "heaptrack");
  }
}

HeaptrackProfiler::HeaptrackProfiler(const PerfConfig& cfg, std::string testName,
                                     std::shared_ptr<const HeaptrackPlan> plan)
    : cfg_(cfg), testName_(std::move(testName)), plan_(std::move(plan)) {
  artifactDir_ =
      profiler_env::resolveArtifactDir(cfg_.profileTool, cfg_.artifactRoot, testName_, "heaptrack");
}

void HeaptrackProfiler::beforeMeasure() {
  if (operatorNewReplaced(proc_maps::mapsOf(::getpid()))) {
    std::fprintf(
        stderr,
        "\n[heaptrack] WARNING: libtcmalloc is loaded and replaces operator new.\n"
        "[heaptrack] heaptrack hooks the malloc family only, so C++ allocations will\n"
        "[heaptrack] be MISSING from the trace. Use a build without tcmalloc\n"
        "[heaptrack] (-DVERNIER_LINK_TCMALLOC=OFF, the default) and do not preload it.\n\n");
  }
  if (plan_ && plan_->launch == LaunchContext::RUNNER_WRAPPED) {
    std::fprintf(stderr,
                 "[heaptrack] wrapping detected; heap profile will be written at process\n"
                 "[heaptrack] exit. Artifact directory: %s\n",
                 artifactDir_.c_str());
  } else if (plan_) {
    std::fprintf(stderr, "[heaptrack] wrapping detected; heaptrack writes its trace at process\n"
                         "[heaptrack] exit, where its -o option points.\n");
  }
}

void HeaptrackProfiler::afterMeasure(const Stats& /*s*/) {
  // heaptrack writes its trace at process exit; nothing to do per-measure.
}

/* --------------------------------- API --------------------------------- */

std::unique_ptr<Profiler> makeHeaptrackProfiler(const PerfConfig& cfg,
                                                const std::string& testName) {
  return std::make_unique<HeaptrackProfiler>(cfg, testName);
}

namespace {

std::unique_ptr<Profiler> makePlannedHeaptrackProfiler(const PerfConfig& cfg,
                                                       const std::string& testName,
                                                       const ReadinessResult& result) {
  auto plan = readyPlan(result);
  if (!plan) {
    return nullptr;
  }
  return std::make_unique<HeaptrackProfiler>(cfg, testName, std::move(plan));
}

} // namespace

} // namespace bench
} // namespace vernier

VERNIER_REGISTER_READINESS_BACKEND("heaptrack", ::vernier::bench::checkHeaptrackRequest,
                                   ::vernier::bench::makePlannedHeaptrackProfiler,
                                   "apt install heaptrack (low-overhead heap profiler).",
                                   ::vernier::bench::ScopeReading::RUNTIME_ONLY)
