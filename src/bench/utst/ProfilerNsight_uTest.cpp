/**
 * @file ProfilerNsight_uTest.cpp
 * @brief Unit tests for the Nsight backend: it never starts nsys or ncu, stays
 *        passive under a session, and, built directly, takes the run's
 *        decision for its request as the registry does.
 *
 * Notes:
 *  - Fake nsys and ncu executables, first on PATH, record every invocation;
 *    the backend must never run them. The real tools are not needed.
 *  - Each test sets or clears the variables it depends on and restores them,
 *    and clears the registry's decisions and failures before and after.
 *  - The backend makes no CUDA call, so no device is needed; it lives in the
 *    CUDA library, so the test exists only where that library is built.
 */

#include "src/bench/inc/ProfilerNsight.hpp"
#include "src/bench/inc/ProfilerRegistry.hpp"

#include "src/bench/utst/ScopedEnv.hpp"
#include "src/bench/utst/StderrCapture.hpp"

#include <gtest/gtest.h>

#include <sys/stat.h>
#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <vector>

using vernier::bench::NsightProfiler;
using vernier::bench::PerfConfig;
using vernier::bench::ProfileFailure;
using vernier::bench::Profiler;
using vernier::bench::ProfilerRegistry;
using vernier::bench::Stats;
using vernier::bench::test::ScopedEnv;
using vernier::bench::test::StderrCapture;

namespace {

/* ----------------------------- Helpers ----------------------------- */

/** @brief A private directory with fake nsys and ncu that log every invocation, one per line. */
class FakeNsightTools {
public:
  /** @param name Makes the directory this test's own: one per test name and process. */
  explicit FakeNsightTools(const std::string& name)
      : dir_((std::filesystem::temp_directory_path() /
              ("vernier_nsight_" + name + "_" + std::to_string(::getpid())))
                 .string()),
        log_(dir_ + "/invocations.log") {
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
    if (!std::filesystem::create_directories(dir_, ec)) {
      dir_.clear();
      return;
    }
    for (const char* tool : {"nsys", "ncu"}) {
      const std::string TOOL_PATH = dir_ + "/" + tool;
      std::ofstream(TOOL_PATH) << "#!/bin/sh\necho \"" << tool << " $*\" >> '" << log_ << "'\n";
      ::chmod(TOOL_PATH.c_str(), 0755);
    }
  }
  ~FakeNsightTools() {
    std::error_code ec;
    if (!dir_.empty()) {
      std::filesystem::remove_all(dir_, ec);
    }
  }
  FakeNsightTools(const FakeNsightTools&) = delete;
  FakeNsightTools& operator=(const FakeNsightTools&) = delete;

  [[nodiscard]] bool ok() const { return !dir_.empty(); }
  [[nodiscard]] const std::string& dir() const { return dir_; }

  /** @brief Every invocation of a fake so far, one per line; empty when none. */
  [[nodiscard]] std::string invocations() const {
    std::ifstream in(log_);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  }

private:
  std::string dir_;
  std::string log_;
};

/** @brief Clears the run's decisions, the notices printed for them and its failures. */
void clearRegistry() {
  ProfilerRegistry& registry = ProfilerRegistry::instance();
  registry.resetFailures();
  registry.resetReadiness();
}

/// What one way of building a profiler for a request led to.
struct Built {
  std::vector<std::string> failures; ///< "<backend>|<test>|<cause>|<message>|<hint>" each.
  std::string dir;                   ///< The profiler's artifactDir(); "" for none.
  std::string text;                  ///< What building it, one window and the run's end printed.
  int status = -1;                   ///< finishRun()'s status, one test run and passed.
};

/**
 * @brief Build a profiler for @p cfg through @p make in a run with nothing
 * decided yet, run one window's hooks, and end the run.
 */
Built build(const PerfConfig& cfg, const std::function<std::unique_ptr<Profiler>()>& make) {
  clearRegistry();
  ProfilerRegistry& registry = ProfilerRegistry::instance();
  Built out;
  {
    StderrCapture capture;
    const std::unique_ptr<Profiler> PROFILER = make();
    if (PROFILER) {
      out.dir = PROFILER->artifactDir();
      PROFILER->beforeMeasure();
      PROFILER->endMeasure();
      PROFILER->afterMeasure(Stats{});
    }
    out.status = registry.finishRun(cfg, 0, 1);
    out.text = capture.text();
  }
  for (const ProfileFailure& FAILURE : registry.failures()) {
    out.failures.push_back(FAILURE.backend + "|" + FAILURE.test + "|" +
                           std::to_string(static_cast<int>(FAILURE.result.cause)) + "|" +
                           FAILURE.result.report.message + "|" + FAILURE.result.report.hint);
  }
  clearRegistry();
  return out;
}

} // namespace

/* ----------------------------- Fixture ----------------------------- */

/** @brief Fakes first on PATH, no session variables, artifacts in a private root. */
class NsightProfilerTest : public ::testing::Test {
protected:
  static constexpr const char* TEST_NAME = "NsightSuite.Case";

  void SetUp() override {
    tools_.emplace(::testing::UnitTest::GetInstance()->current_test_info()->name());
    ASSERT_TRUE(tools_->ok()) << "could not create the fake tool directory";
    const char* oldPath = std::getenv("PATH");
    const std::string SEARCH_PATH = tools_->dir() + ":" + (oldPath != nullptr ? oldPath : "");
    path_.emplace("PATH", SEARCH_PATH.c_str());
    wrap_.emplace("VERNIER_EXTERNAL_WRAP", nullptr);
    wrapDir_.emplace("VERNIER_EXTERNAL_WRAP_DIR", nullptr);
    nsysSession_.emplace("NSYS_PROFILING_SESSION_ID", nullptr);
    ncuSession_.emplace("NV_NSIGHT_INJECTION_PORT_BASE", nullptr);
    cfg_.artifactRoot = tools_->dir() + "/artifacts";
    clearRegistry();
  }

  void TearDown() override {
    clearRegistry();
    ncuSession_.reset();
    nsysSession_.reset();
    wrapDir_.reset();
    wrap_.reset();
    path_.reset();
    tools_.reset();
  }

  /** @brief One test's life of the backend: create it, bracket one window, destroy it. */
  std::string runBackend(const std::string& tool, const std::string& args) {
    cfg_.profileTool = tool;
    cfg_.profileArgs = args;
    StderrCapture capture;
    {
      NsightProfiler prof(cfg_, TEST_NAME);
      prof.beforeMeasure();
      prof.afterMeasure(Stats{});
    }
    return capture.text();
  }

  std::optional<FakeNsightTools> tools_;
  PerfConfig cfg_{};
  std::optional<ScopedEnv> path_;
  std::optional<ScopedEnv> wrap_;
  std::optional<ScopedEnv> wrapDir_;
  std::optional<ScopedEnv> nsysSession_;
  std::optional<ScopedEnv> ncuSession_;
};

/* ----------------------------- API Tests ----------------------------- */

/** @test Under the runner's nsys wrap the backend starts nothing and prints no wrap */
TEST_F(NsightProfilerTest, RunnersWrapKeepsItPassive) {
  const ScopedEnv WRAP("VERNIER_EXTERNAL_WRAP", "nsight");
  const ScopedEnv DIR("VERNIER_EXTERNAL_WRAP_DIR", (tools_->dir() + "/bin.nsight").c_str());
  const std::string ERR = runBackend("nsight", "");

  EXPECT_EQ(tools_->invocations(), "") << "the backend started a tool";
  EXPECT_NE(ERR.find("this process runs under nsys"), std::string::npos) << ERR;
  EXPECT_EQ(ERR.find("nsys profile"), std::string::npos) << ERR;
}

/**
 * @test Built directly, by its constructor or makeNsightProfiler(), the
 * backend takes the run's decision for its request as the registry does, for
 * --profile nsight and --profile ncu alike. A request the run refuses (a
 * sampling rate, a mode word neither takes, a run no session records) is
 * reported once, with the registry's report and remedy, names no folder,
 * prints nothing more and fails the run with status 4; the factory returns
 * nullptr. In a session the backend is built passive, and the run counts as
 * profiled: it does not end saying that nothing was. No tool is started and
 * no folder is created.
 */
TEST_F(NsightProfilerTest, BuiltDirectlyDecidesAsTheRegistryDoes) {
  struct Row {
    const char* what;
    const char* tool;    ///< --profile.
    const char* args;    ///< --profile-args.
    int rate;            ///< --profile-frequency.
    const char* session; ///< The variable the tool exports to a process it starts; none if null.
  };
  const Row ROWS[] = {
      {"a rate", "nsight", "", 250, "NSYS_PROFILING_SESSION_ID"},
      {"a rate", "ncu", "", 250, "NV_NSIGHT_INJECTION_PORT_BASE"},
      {"a mode word", "nsight", "not-a-mode", 0, "NSYS_PROFILING_SESSION_ID"},
      {"a mode word", "ncu", "not-a-mode", 0, "NV_NSIGHT_INJECTION_PORT_BASE"},
      {"no session", "nsight", "", 0, nullptr},
      {"no session", "ncu", "", 0, nullptr},
      {"a session", "nsight", "", 0, "NSYS_PROFILING_SESSION_ID"},
      {"a session", "ncu", "", 0, "NV_NSIGHT_INJECTION_PORT_BASE"},
  };
  for (const Row& ROW : ROWS) {
    const std::string LABEL = std::string{ROW.tool} + ", " + ROW.what;
    const bool REFUSED = ROW.rate != 0 || *ROW.args != '\0' || ROW.session == nullptr;
    std::optional<ScopedEnv> session;
    if (ROW.session != nullptr) {
      session.emplace(ROW.session, "49152");
    }
    cfg_.profileTool = ROW.tool;
    cfg_.profileArgs = ROW.args;
    cfg_.profileFrequency = ROW.rate;
    const Built REGISTRY =
        build(cfg_, [&] { return ProfilerRegistry::instance().make(ROW.tool, cfg_, TEST_NAME); });
    const Built CONSTRUCTED =
        build(cfg_, [&] { return std::make_unique<NsightProfiler>(cfg_, TEST_NAME); });
    bool factoryBuilt = false;
    const Built FACTORY = build(cfg_, [&] {
      std::unique_ptr<Profiler> profiler = vernier::bench::makeNsightProfiler(cfg_, TEST_NAME);
      factoryBuilt = dynamic_cast<const NsightProfiler*>(profiler.get()) != nullptr;
      return profiler;
    });
    for (const Built* DIRECT : {&CONSTRUCTED, &FACTORY}) {
      EXPECT_EQ(DIRECT->failures, REGISTRY.failures) << LABEL;
      EXPECT_EQ(DIRECT->dir, REGISTRY.dir) << LABEL;
      EXPECT_EQ(DIRECT->text, REGISTRY.text) << LABEL;
      EXPECT_EQ(DIRECT->status, REGISTRY.status) << LABEL;
    }
    EXPECT_EQ(REGISTRY.failures.size(), REFUSED ? 1U : 0U) << LABEL << "\n" << REGISTRY.text;
    EXPECT_EQ(REGISTRY.status, REFUSED ? 4 : 0) << LABEL;
    EXPECT_EQ(REGISTRY.dir, "") << LABEL;
    EXPECT_EQ(factoryBuilt, !REFUSED) << LABEL;
    EXPECT_EQ(REGISTRY.text.find("this process runs under") != std::string::npos, !REFUSED)
        << LABEL << "\n"
        << REGISTRY.text;
    EXPECT_EQ(REGISTRY.text.find("nothing was profiled"), std::string::npos) << LABEL;
  }
  EXPECT_EQ(tools_->invocations(), "") << "the backend started a tool";
  EXPECT_FALSE(std::filesystem::exists(cfg_.artifactRoot)) << "a folder was created";
}

/** @test A wrap typed by hand is recognised: nothing started, no wrap printed */
TEST_F(NsightProfilerTest, HandTypedNsysWrapKeepsItPassive) {
  const ScopedEnv SESSION("NSYS_PROFILING_SESSION_ID", "1017521");
  const std::string ERR = runBackend("nsight", "");

  EXPECT_EQ(tools_->invocations(), "") << "the backend started a tool";
  EXPECT_NE(ERR.find("this process runs under nsys"), std::string::npos) << ERR;
  EXPECT_EQ(ERR.find("nsys profile"), std::string::npos) << ERR;
}

/** @test An ncu wrap typed by hand is recognised: nothing started, no wrap printed */
TEST_F(NsightProfilerTest, HandTypedNcuWrapKeepsItPassive) {
  const ScopedEnv SESSION("NV_NSIGHT_INJECTION_PORT_BASE", "49152");
  const std::string ERR = runBackend("ncu", "");

  EXPECT_EQ(tools_->invocations(), "") << "the backend started a tool";
  EXPECT_NE(ERR.find("this process runs under ncu"), std::string::npos) << ERR;
  EXPECT_EQ(ERR.find("ncu -o"), std::string::npos) << ERR;
}
