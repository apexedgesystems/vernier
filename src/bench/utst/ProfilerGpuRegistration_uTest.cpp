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
 * @test The CUDA backends, built for a case whose artifact folder cannot be
 * created (the root a regular file), report it once as the case's failure,
 * name no folder, and print no command that would write into it.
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
    std::string suffix;
    std::string command; ///< What its printed command starts with.
    std::function<std::unique_ptr<Profiler>(const PerfConfig&)> make;
  };
  const std::vector<Backend> BACKENDS{
      {"nsight", "nsight", "nsys profile",
       [](const PerfConfig& c) { return std::make_unique<NsightProfiler>(c, "Gpu.Folder"); }},
      {"ncu", "ncu", "ncu -o",
       [](const PerfConfig& c) { return std::make_unique<NsightProfiler>(c, "Gpu.Folder"); }},
      {"compute-sanitizer", "compute-sanitizer", "compute-sanitizer --tool",
       [](const PerfConfig& c) {
         return std::make_unique<ComputeSanitizerProfiler>(c, "Gpu.Folder");
       }}};
  ProfilerRegistry& registry = ProfilerRegistry::instance();
  for (const Backend& BACKEND : BACKENDS) {
    registry.resetFailures();
    PerfConfig cfg;
    cfg.profileTool = BACKEND.tool;
    cfg.artifactRoot = FILE_ROOT.string();
    StderrCapture err;
    const auto PROFILER = BACKEND.make(cfg);
    PROFILER->beforeMeasure();
    PROFILER->endMeasure();
    PROFILER->afterMeasure(vernier::bench::Stats{});
    const std::string TEXT = err.text();
    EXPECT_EQ(PROFILER->artifactDir(), "") << BACKEND.tool;
    const auto FAILURES = registry.failures();
    ASSERT_EQ(FAILURES.size(), 1U) << BACKEND.tool << "\n" << TEXT;
    EXPECT_EQ(FAILURES[0].backend, BACKEND.tool);
    EXPECT_EQ(FAILURES[0].test, "Gpu.Folder");
    EXPECT_EQ(FAILURES[0].result.report.message,
              "unusable: cannot create the artifact folder " +
                  (FILE_ROOT / ("Gpu.Folder." + BACKEND.suffix)).string() + ": Not a directory");
    EXPECT_EQ(TEXT.find(BACKEND.command), std::string::npos) << BACKEND.tool << "\n" << TEXT;
  }
  registry.resetFailures();
  std::filesystem::remove(FILE_ROOT);
}

/**
 * @test The CUDA backends name the folder of what records the process: under
 * the runner's wrap of their tool its folder; in a session typed by hand
 * none, since the tool writes where its own options say; outside any session
 * the case's own, which the printed command writes into. Only that one is
 * created, and nothing fails. Compute Sanitizer's notice of the wrap names
 * the runner's folder, and no folder for a wrap typed by hand.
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
  const auto ENTRIES = [&] {
    std::vector<std::string> names;
    for (const auto& entry : std::filesystem::directory_iterator(ROOT)) {
      names.push_back(entry.path().filename().string());
    }
    return names;
  };
  struct Backend {
    std::string tool;
    const char* session; ///< The variable its tool exports to a process it starts.
    std::function<std::unique_ptr<Profiler>(const PerfConfig&)> make;
  };
  const std::vector<Backend> BACKENDS{
      {"nsight", "NSYS_PROFILING_SESSION_ID",
       [](const PerfConfig& c) { return std::make_unique<NsightProfiler>(c, "Gpu.Session"); }},
      {"ncu", "NV_NSIGHT_INJECTION_PORT_BASE",
       [](const PerfConfig& c) { return std::make_unique<NsightProfiler>(c, "Gpu.Session"); }},
      {"compute-sanitizer", "NV_SANITIZER_INJECTION_PORT_BASE", [](const PerfConfig& c) {
         return std::make_unique<ComputeSanitizerProfiler>(c, "Gpu.Session");
       }}};
  ProfilerRegistry& registry = ProfilerRegistry::instance();
  registry.resetFailures();
  // One window of the profiler: its folder, and what it printed.
  const auto WINDOW = [](const Backend& backend, const PerfConfig& cfg, std::string& text) {
    StderrCapture err;
    const auto PROFILER = backend.make(cfg);
    PROFILER->beforeMeasure();
    PROFILER->endMeasure();
    PROFILER->afterMeasure(vernier::bench::Stats{});
    text = err.text();
    return PROFILER->artifactDir();
  };
  for (const Backend& BACKEND : BACKENDS) {
    PerfConfig cfg;
    cfg.profileTool = BACKEND.tool;
    cfg.artifactRoot = ROOT.string();
    const bool SANITIZER = BACKEND.tool == "compute-sanitizer";
    std::string text;
    {
      const ScopedEnv SESSION(BACKEND.session, "49152");
      EXPECT_EQ(WINDOW(BACKEND, cfg, text), "") << BACKEND.tool << ", typed by hand";
      if (SANITIZER) {
        EXPECT_NE(text.find("wrapping detected"), std::string::npos) << text;
        EXPECT_EQ(text.find("Artifact directory"), std::string::npos) << text;
      }
    }
    {
      const std::string WRAP_DIR = "bench-out/registration." + BACKEND.tool;
      const ScopedEnv WRAP("VERNIER_EXTERNAL_WRAP", BACKEND.tool);
      const ScopedEnv DIR("VERNIER_EXTERNAL_WRAP_DIR", WRAP_DIR);
      EXPECT_EQ(WINDOW(BACKEND, cfg, text), WRAP_DIR) << BACKEND.tool << ", the runner's";
      if (SANITIZER) {
        EXPECT_NE(text.find("or on its stdout. Artifact directory: " + WRAP_DIR + "\n"),
                  std::string::npos)
            << text;
      }
    }
    EXPECT_TRUE(ENTRIES().empty()) << BACKEND.tool << " made " << ENTRIES().front();
    const std::string OWN = "Gpu.Session." + BACKEND.tool;
    EXPECT_EQ(WINDOW(BACKEND, cfg, text), (ROOT / OWN).string()) << BACKEND.tool;
    EXPECT_EQ(ENTRIES(), std::vector<std::string>{OWN}) << BACKEND.tool;
    std::filesystem::remove_all(ROOT / OWN);
  }
  EXPECT_TRUE(registry.failures().empty());
  registry.resetFailures();
  std::filesystem::remove_all(ROOT);
}
