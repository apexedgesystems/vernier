/**
 * @file ProfilerGpuRegistration_uTest.cpp
 * @brief The Nsight and Compute Sanitizer names in a binary that links the
 * CUDA library: its registrations replace libbench's passive defaults, so a
 * request the readiness check lets collect builds the real backend.
 *
 * Built only where libbench_cuda is; it makes no CUDA call and needs no
 * device. A registration case runs under the runner's wrap of its tool, which
 * the snapshot and this process's environment both state; the folder cases
 * clear every session variable and set the session each row needs.
 */

#include "src/bench/inc/PerfConfig.hpp"
#include "src/bench/inc/PerfStats.hpp"
#include "src/bench/inc/ProfilerComputeSanitizer.hpp"
#include "src/bench/inc/ProfilerNsight.hpp"
#include "src/bench/inc/ProfilerRegistry.hpp"
#include "src/bench/utst/ScopedEnv.hpp"
#include "src/bench/utst/StderrCapture.hpp"

#include <gtest/gtest.h>

#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

using vernier::bench::ComputeSanitizerProfiler;
using vernier::bench::NsightProfiler;
using vernier::bench::PerfConfig;
using vernier::bench::Profiler;
using vernier::bench::ProfilerRegistry;
using vernier::bench::ReadinessContext;
using vernier::bench::test::ScopedEnv;
using vernier::bench::test::ScopedEnvCleared;
using vernier::bench::test::StderrCapture;

namespace {

/** @brief The profiler the registry builds for @p name under the runner's wrap of it. */
std::unique_ptr<Profiler> madeUnderItsWrap(const std::string& name) {
  ScopedEnv wrap("VERNIER_EXTERNAL_WRAP", name);
  ScopedEnv wrapDir("VERNIER_EXTERNAL_WRAP_DIR", "bench-out/registration." + name);
  PerfConfig cfg;
  cfg.profileTool = name;
  StderrCapture quiet;
  return ProfilerRegistry::instance().make(
      name, cfg, "Gpu.Registration",
      ReadinessContext(::geteuid(), ::getpid(),
                       std::map<std::string, std::string>{{"VERNIER_EXTERNAL_WRAP", name}}));
}

} // namespace

/** @test nsight and ncu build the Nsight backend, and compute-sanitizer its own. */
TEST(GpuRegistrationWithCuda, TheCudaBackendsReplaceTheDefaults) {
  for (const char* NAME : {"nsight", "ncu"}) {
    const auto PROFILER = madeUnderItsWrap(NAME);
    EXPECT_NE(dynamic_cast<NsightProfiler*>(PROFILER.get()), nullptr) << NAME;
  }
  const auto SANITIZER = madeUnderItsWrap("compute-sanitizer");
  EXPECT_NE(dynamic_cast<ComputeSanitizerProfiler*>(SANITIZER.get()), nullptr);
  ProfilerRegistry::instance().resetFailures();
}

/**
 * @test The Nsight backend, built for a case whose artifact folder cannot be
 * created (the root a regular file), reports it once as the case's failure,
 * names no folder, and prints no command that would write into it. Compute
 * Sanitizer takes no folder outside its tool, whose run it refuses first.
 */
TEST(GpuRegistrationWithCuda, AFolderThatCannotBeCreatedIsTheCasesFailure) {
  const ScopedEnvCleared NO_SESSION{"VERNIER_EXTERNAL_WRAP",
                                    "VERNIER_EXTERNAL_WRAP_DIR",
                                    "NSYS_PROFILING_SESSION_ID",
                                    "NV_NSIGHT_INJECTION_PORT_BASE",
                                    "NV_SANITIZER_INJECTION_PORT_BASE",
                                    "CUDA_INJECTION64_PATH"};
  const std::filesystem::path FILE_ROOT =
      std::filesystem::temp_directory_path() / ("vernier_gpu_folder_" + std::to_string(::getpid()));
  {
    std::ofstream file(FILE_ROOT);
    file << "a regular file\n";
  }
  struct Backend {
    std::string tool;
    std::string command; ///< What its printed command starts with.
  };
  ProfilerRegistry& registry = ProfilerRegistry::instance();
  for (const Backend& BACKEND : {Backend{"nsight", "nsys profile"}, Backend{"ncu", "ncu -o"}}) {
    registry.resetFailures();
    PerfConfig cfg;
    cfg.profileTool = BACKEND.tool;
    cfg.artifactRoot = FILE_ROOT.string();
    StderrCapture err;
    NsightProfiler profiler(cfg, "Gpu.Folder");
    profiler.beforeMeasure();
    profiler.endMeasure();
    profiler.afterMeasure(vernier::bench::Stats{});
    const std::string TEXT = err.text();
    EXPECT_EQ(profiler.artifactDir(), "") << BACKEND.tool;
    const auto FAILURES = registry.failures();
    ASSERT_EQ(FAILURES.size(), 1U) << BACKEND.tool << "\n" << TEXT;
    EXPECT_EQ(FAILURES[0].backend, BACKEND.tool);
    EXPECT_EQ(FAILURES[0].test, "Gpu.Folder");
    EXPECT_EQ(FAILURES[0].result.report.message,
              "unusable: cannot create the artifact folder " +
                  (FILE_ROOT / ("Gpu.Folder." + BACKEND.tool)).string() + ": Not a directory");
    EXPECT_EQ(TEXT.find(BACKEND.command), std::string::npos) << BACKEND.tool << "\n" << TEXT;
  }
  registry.resetFailures();
  std::filesystem::remove(FILE_ROOT);
}

namespace {

/** @brief The names in @p dir. */
std::vector<std::string> entriesOf(const std::filesystem::path& dir) {
  std::vector<std::string> names;
  for (const auto& entry : std::filesystem::directory_iterator(dir)) {
    names.push_back(entry.path().filename().string());
  }
  return names;
}

/** @brief One window of @p profiler: its hooks run, what they printed into @p text. */
std::string window(Profiler& profiler, std::string& text) {
  StderrCapture err;
  profiler.beforeMeasure();
  profiler.endMeasure();
  profiler.afterMeasure(vernier::bench::Stats{});
  text = err.text();
  return profiler.artifactDir();
}

} // namespace

/**
 * @test The Nsight backend names the folder of what records the process:
 * under the runner's wrap of its tool its folder; in a session typed by hand
 * none, since the tool writes where its own options say; outside any session
 * the case's own, which the printed command writes into. Only that one is
 * created, and nothing fails.
 */
TEST(GpuRegistrationWithCuda, OnlyACaseOutsideASessionHasAFolderOfItsOwn) {
  const ScopedEnvCleared NO_SESSION{"VERNIER_EXTERNAL_WRAP",
                                    "VERNIER_EXTERNAL_WRAP_DIR",
                                    "NSYS_PROFILING_SESSION_ID",
                                    "NV_NSIGHT_INJECTION_PORT_BASE",
                                    "NV_SANITIZER_INJECTION_PORT_BASE",
                                    "CUDA_INJECTION64_PATH"};
  const std::filesystem::path ROOT = std::filesystem::temp_directory_path() /
                                     ("vernier_gpu_session_" + std::to_string(::getpid()));
  std::filesystem::remove_all(ROOT);
  std::filesystem::create_directories(ROOT);
  struct Backend {
    std::string tool;
    const char* session; ///< The variable its tool exports to a process it starts.
  };
  ProfilerRegistry& registry = ProfilerRegistry::instance();
  registry.resetFailures();
  for (const Backend& BACKEND : {Backend{"nsight", "NSYS_PROFILING_SESSION_ID"},
                                 Backend{"ncu", "NV_NSIGHT_INJECTION_PORT_BASE"}}) {
    PerfConfig cfg;
    cfg.profileTool = BACKEND.tool;
    cfg.artifactRoot = ROOT.string();
    std::string text;
    {
      const ScopedEnv SESSION(BACKEND.session, "49152");
      NsightProfiler profiler(cfg, "Gpu.Session");
      EXPECT_EQ(window(profiler, text), "") << BACKEND.tool << ", typed by hand";
    }
    {
      const std::string WRAP_DIR = "bench-out/registration." + BACKEND.tool;
      const ScopedEnv WRAP("VERNIER_EXTERNAL_WRAP", BACKEND.tool);
      const ScopedEnv DIR("VERNIER_EXTERNAL_WRAP_DIR", WRAP_DIR);
      NsightProfiler profiler(cfg, "Gpu.Session");
      EXPECT_EQ(window(profiler, text), WRAP_DIR) << BACKEND.tool << ", the runner's";
    }
    EXPECT_TRUE(entriesOf(ROOT).empty()) << BACKEND.tool << " made " << entriesOf(ROOT).front();
    const std::string OWN = "Gpu.Session." + BACKEND.tool;
    {
      StderrCapture quiet;
      NsightProfiler profiler(cfg, "Gpu.Session");
      EXPECT_EQ(window(profiler, text), (ROOT / OWN).string()) << BACKEND.tool;
    }
    EXPECT_EQ(entriesOf(ROOT), std::vector<std::string>{OWN}) << BACKEND.tool;
    std::filesystem::remove_all(ROOT / OWN);
  }
  EXPECT_TRUE(registry.failures().empty());
  registry.resetFailures();
  std::filesystem::remove_all(ROOT);
}

/**
 * @test Compute Sanitizer built directly, by its constructor and its factory,
 * takes the run's decision, made once for both. Outside the tool the request
 * fails as a run's does, its one report naming the command that wraps the
 * binary (the log named whole, --error-exitcode 5): the constructor's
 * profiler names no folder and prints nothing in its hooks, the factory
 * returns nullptr, and the run ends with status 4. Under the tool by hand
 * both build the backend, which names no folder and notices the wrap; under
 * the runner's wrap the factory's names the runner's folder; the registry's
 * planned factory builds from the registry's decision. A request the run
 * refuses (a rate) is refused under the tool too. Nothing is created in the
 * artifact root.
 */
TEST(GpuRegistrationWithCuda, ComputeSanitizerBuiltDirectlyChecksOnlyUnderTheTool) {
  const ScopedEnvCleared NO_SESSION{"VERNIER_EXTERNAL_WRAP",
                                    "VERNIER_EXTERNAL_WRAP_DIR",
                                    "NSYS_PROFILING_SESSION_ID",
                                    "NV_NSIGHT_INJECTION_PORT_BASE",
                                    "NV_SANITIZER_INJECTION_PORT_BASE",
                                    "CUDA_INJECTION64_PATH"};
  const std::filesystem::path DIR = std::filesystem::temp_directory_path() /
                                    ("vernier_gpu_sanitizer_" + std::to_string(::getpid()));
  std::filesystem::remove_all(DIR);
  std::filesystem::create_directories(DIR / "bin");
  std::filesystem::create_directories(DIR / "root");
  const std::filesystem::path TOOL = DIR / "bin" / "compute-sanitizer";
  std::ofstream(TOOL) << "#!/bin/sh\nexit 0\n";
  std::filesystem::permissions(TOOL, std::filesystem::perms::owner_all);
  const ScopedEnv PATH("PATH", (DIR / "bin").string());
  ProfilerRegistry& registry = ProfilerRegistry::instance();
  registry.resetFailures();
  registry.resetReadiness();
  PerfConfig cfg;
  cfg.profileTool = "compute-sanitizer";
  cfg.artifactRoot = (DIR / "root").string();

  std::string text;
  std::unique_ptr<Profiler> factory;
  std::string hooks;
  {
    StderrCapture err;
    ComputeSanitizerProfiler direct(cfg, "Gpu.Direct");
    factory = vernier::bench::makeComputeSanitizerProfiler(cfg, "Gpu.Factory");
    text = err.text();
    EXPECT_EQ(window(direct, hooks), "");
  }
  EXPECT_EQ(factory, nullptr) << "a profiler outside the tool";
  EXPECT_EQ(hooks, "") << "the hooks printed for a request that cannot run";
  const std::string NOTICE =
      "[FAIL] Profiler 'compute-sanitizer': missing: compute-sanitizer "
      "checks a process only when it starts it, and it did not start this "
      "one\n   Wrap it: compute-sanitizer --tool=memcheck --error-exitcode 5 "
      "--log-file=";
  const std::size_t AT = text.find(NOTICE);
  EXPECT_NE(AT, std::string::npos) << text;
  EXPECT_EQ(text.find(NOTICE, AT + NOTICE.size()), std::string::npos) << "decided twice:\n" << text;
  EXPECT_EQ(text.find("[compute-sanitizer]"), std::string::npos) << text;
  const auto FAILURES = registry.failures();
  ASSERT_EQ(FAILURES.size(), 1U) << text;
  EXPECT_EQ(FAILURES[0].backend, "compute-sanitizer");
  EXPECT_EQ(FAILURES[0].result.report.hint.rfind(
                "Wrap it: compute-sanitizer --tool=memcheck --error-exitcode 5 --log-file=/", 0),
            0U)
      << FAILURES[0].result.report.hint;
  EXPECT_EQ(registry.finishRun(cfg, 0, 1), 4);
  registry.resetFailures();

  {
    const ScopedEnv SESSION("NV_SANITIZER_INJECTION_PORT_BASE", "49152");
    StderrCapture quiet;
    ComputeSanitizerProfiler direct(cfg, "Gpu.ByHand");
    EXPECT_EQ(window(direct, hooks), "");
    EXPECT_NE(hooks.find("[compute-sanitizer] tool=memcheck -- wrapping detected"),
              std::string::npos)
        << hooks;
    EXPECT_EQ(hooks.find("Artifact directory"), std::string::npos) << hooks;
    const std::unique_ptr<Profiler> BUILT =
        vernier::bench::makeComputeSanitizerProfiler(cfg, "Gpu.ByHandFactory");
    ASSERT_NE(dynamic_cast<const ComputeSanitizerProfiler*>(BUILT.get()), nullptr);
    EXPECT_EQ(BUILT->artifactDir(), "");
  }
  {
    const std::string WRAP_DIR = "bench-out/registration.compute-sanitizer";
    const ScopedEnv WRAP("VERNIER_EXTERNAL_WRAP", "compute-sanitizer");
    const ScopedEnv WRAP_FOLDER("VERNIER_EXTERNAL_WRAP_DIR", WRAP_DIR);
    StderrCapture quiet;
    const std::unique_ptr<Profiler> BUILT =
        vernier::bench::makeComputeSanitizerProfiler(cfg, "Gpu.Runner");
    ASSERT_NE(BUILT, nullptr);
    EXPECT_EQ(window(*BUILT, hooks), WRAP_DIR);
    EXPECT_NE(hooks.find("or on its stdout. Artifact directory: " + WRAP_DIR + "\n"),
              std::string::npos)
        << hooks;
  }
  {
    // The registry's own decision, for a context the tool started, builds the
    // backend, whatever this process's environment shows.
    StderrCapture quiet;
    const std::unique_ptr<Profiler> BUILT =
        registry.make("compute-sanitizer", cfg, "Gpu.Planned",
                      ReadinessContext(::geteuid(), ::getpid(),
                                       std::map<std::string, std::string>{
                                           {"PATH", (DIR / "bin").string()},
                                           {"NV_SANITIZER_INJECTION_PORT_BASE", "49152"}}));
    ASSERT_NE(dynamic_cast<ComputeSanitizerProfiler*>(BUILT.get()), nullptr);
    EXPECT_EQ(window(*BUILT, hooks), "");
    EXPECT_NE(hooks.find("wrapping detected"), std::string::npos) << hooks;
  }
  EXPECT_TRUE(registry.failures().empty());
  {
    // Under the tool, a request the run refuses (a rate, which only gperf
    // takes) is refused for both: the decision decides, not the tool's
    // presence.
    const ScopedEnv SESSION("NV_SANITIZER_INJECTION_PORT_BASE", "49152");
    PerfConfig rated = cfg;
    rated.profileFrequency = 250;
    StderrCapture quiet;
    ComputeSanitizerProfiler direct(rated, "Gpu.Rated");
    EXPECT_EQ(window(direct, hooks), "");
    EXPECT_EQ(hooks, "") << "the hooks of a refused request printed";
    EXPECT_EQ(vernier::bench::makeComputeSanitizerProfiler(rated, "Gpu.RatedFactory"), nullptr);
    const auto REFUSED = registry.failures();
    ASSERT_EQ(REFUSED.size(), 1U);
    EXPECT_EQ(REFUSED[0].backend, "compute-sanitizer");
    registry.resetFailures();
  }
  EXPECT_TRUE(entriesOf(DIR / "root").empty()) << entriesOf(DIR / "root").front();
  registry.resetFailures();
  registry.resetReadiness();
  std::filesystem::remove_all(DIR);
}
