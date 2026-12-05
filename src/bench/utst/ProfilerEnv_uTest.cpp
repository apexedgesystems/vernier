/**
 * @file ProfilerEnv_uTest.cpp
 * @brief Unit tests for profiler_env helpers: externalWrapTool(),
 *        nsightSessionTool(), cuptiDecision(), cuptiMustYield(),
 *        isRunningUnderValgrind() and the privilege helpers kept for
 *        compatibility.
 *
 * The helpers read process environment variables, so each test clears or
 * sets the variables it touches through ScopedEnvCleared or ScopedEnv
 * (ScopedEnv.hpp), which restore each one's previous state, to stay
 * order-independent. The forms that take a ReadinessContext are given a
 * snapshot built in the test instead. The privilege helpers run fake tools
 * (ReadinessFixtures.hpp) found through an overridden PATH.
 */

#include "src/bench/inc/ProfilerEnv.hpp"
#include "src/bench/inc/ValgrindTool.hpp"

#include "src/bench/utst/ReadinessFixtures.hpp"

#include <gtest/gtest.h>

#include <sys/wait.h>

#include <chrono>
#include <csignal>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using vernier::bench::EnvReport;
using vernier::bench::ReadinessCause;
using vernier::bench::ReadinessContext;
using vernier::bench::ReadinessResult;
using vernier::bench::readinessResult;
using vernier::bench::profiler_env::CuptiDecision;
using vernier::bench::profiler_env::cuptiDecision;
using vernier::bench::profiler_env::cuptiMustYield;
using vernier::bench::profiler_env::externalWrapTool;
using vernier::bench::profiler_env::nsightSessionTool;
using vernier::bench::test::ScopedEnv;
using vernier::bench::test::ScopedEnvCleared;

namespace {

/** @brief A snapshot of this process whose environment is exactly @p env. */
ReadinessContext snapshot(std::map<std::string, std::string> env) {
  return ReadinessContext(::geteuid(), ::getpid(), std::move(env));
}

/** @test Without the env var, externalWrapTool() is empty. */
TEST(ProfilerEnv, ExternalWrapToolDefaultsEmpty) {
  ScopedEnvCleared scrub{"VERNIER_EXTERNAL_WRAP"};
  EXPECT_TRUE(externalWrapTool().empty());
}

/** @test externalWrapTool() returns the env var verbatim. */
TEST(ProfilerEnv, ExternalWrapToolReadsEnv) {
  ScopedEnvCleared scrub{"VERNIER_EXTERNAL_WRAP"};
  ::setenv("VERNIER_EXTERNAL_WRAP", "nsight", 1);
  EXPECT_EQ(externalWrapTool(), "nsight");
}

/** @test Without a wrap or a session variable, no Nsight tool runs this process. */
TEST(ProfilerEnv, NsightSessionToolEmptyWithoutASession) {
  ScopedEnvCleared scrub{"VERNIER_EXTERNAL_WRAP", "NSYS_PROFILING_SESSION_ID",
                         "NV_NSIGHT_INJECTION_PORT_BASE"};
  EXPECT_EQ(nsightSessionTool(), "");
}

/** @test The runner's nsys or ncu wrap names the tool; any other wrap names none. */
TEST(ProfilerEnv, NsightSessionToolReadsTheRunnersWrap) {
  ScopedEnvCleared scrub{"VERNIER_EXTERNAL_WRAP", "NSYS_PROFILING_SESSION_ID",
                         "NV_NSIGHT_INJECTION_PORT_BASE"};
  ::setenv("VERNIER_EXTERNAL_WRAP", "nsight", 1);
  EXPECT_EQ(nsightSessionTool(), "nsys");
  ::setenv("VERNIER_EXTERNAL_WRAP", "nsys", 1);
  EXPECT_EQ(nsightSessionTool(), "nsys");
  ::setenv("VERNIER_EXTERNAL_WRAP", "ncu", 1);
  EXPECT_EQ(nsightSessionTool(), "ncu");
  ::setenv("VERNIER_EXTERNAL_WRAP", "massif", 1);
  EXPECT_EQ(nsightSessionTool(), "");
}

/** @test A wrap typed by hand is recognised from the variable each tool exports. */
TEST(ProfilerEnv, NsightSessionToolRecognisesAHandTypedWrap) {
  ScopedEnvCleared scrub{"VERNIER_EXTERNAL_WRAP", "NSYS_PROFILING_SESSION_ID",
                         "NV_NSIGHT_INJECTION_PORT_BASE"};
  ::setenv("NSYS_PROFILING_SESSION_ID", "1017521", 1);
  EXPECT_EQ(nsightSessionTool(), "nsys");
  ::unsetenv("NSYS_PROFILING_SESSION_ID");
  ::setenv("NV_NSIGHT_INJECTION_PORT_BASE", "49152", 1);
  EXPECT_EQ(nsightSessionTool(), "ncu");
}

/** @test Without a session or the override, CUPTI stays on. */
TEST(ProfilerEnv, CuptiOnByDefault) {
  ScopedEnvCleared scrub{"VERNIER_EXTERNAL_WRAP", "VERNIER_DISABLE_CUPTI",
                         "NSYS_PROFILING_SESSION_ID", "NV_NSIGHT_INJECTION_PORT_BASE",
                         "CUDA_INJECTION64_PATH"};
  EXPECT_FALSE(cuptiMustYield());
}

/** @test A CUDA injection library alone is not an Nsight session. */
TEST(ProfilerEnv, CuptiIgnoresAGenericInjection) {
  ScopedEnvCleared scrub{"VERNIER_EXTERNAL_WRAP", "VERNIER_DISABLE_CUPTI",
                         "NSYS_PROFILING_SESSION_ID", "NV_NSIGHT_INJECTION_PORT_BASE",
                         "CUDA_INJECTION64_PATH"};
  ::setenv("CUDA_INJECTION64_PATH", "/opt/tool/libToolsInjection64.so", 1);
  EXPECT_FALSE(cuptiMustYield());
}

/** @test The runner's nsys or ncu wrap forces the yield, under each spelling. */
TEST(ProfilerEnv, CuptiYieldsToExternalWrap) {
  ScopedEnvCleared scrub{"VERNIER_EXTERNAL_WRAP", "VERNIER_DISABLE_CUPTI",
                         "NSYS_PROFILING_SESSION_ID", "NV_NSIGHT_INJECTION_PORT_BASE",
                         "CUDA_INJECTION64_PATH"};
  for (const char* tool : {"nsight", "nsys", "ncu"}) {
    ::setenv("VERNIER_EXTERNAL_WRAP", tool, 1);
    EXPECT_TRUE(cuptiMustYield()) << "VERNIER_EXTERNAL_WRAP=" << tool;
  }
  // A non-Nsight wrap (e.g. massif) does not disturb CUPTI.
  ::setenv("VERNIER_EXTERNAL_WRAP", "massif", 1);
  EXPECT_FALSE(cuptiMustYield());
}

/** @test A session typed by hand forces the yield: nsys's and ncu's variables. */
TEST(ProfilerEnv, CuptiYieldsToAHandTypedSession) {
  ScopedEnvCleared scrub{"VERNIER_EXTERNAL_WRAP", "VERNIER_DISABLE_CUPTI",
                         "NSYS_PROFILING_SESSION_ID", "NV_NSIGHT_INJECTION_PORT_BASE",
                         "CUDA_INJECTION64_PATH"};
  ::setenv("NSYS_PROFILING_SESSION_ID", "1017521", 1);
  EXPECT_TRUE(cuptiMustYield());
  ::unsetenv("NSYS_PROFILING_SESSION_ID");
  ::setenv("NV_NSIGHT_INJECTION_PORT_BASE", "49152", 1);
  EXPECT_TRUE(cuptiMustYield());
}

/** @test No false spelling keeps CUPTI on inside a session, hand-typed or the runner's. */
TEST(ProfilerEnv, CuptiDisableFalseDoesNotOverrideASession) {
  ScopedEnvCleared scrub{"VERNIER_EXTERNAL_WRAP", "VERNIER_DISABLE_CUPTI",
                         "NSYS_PROFILING_SESSION_ID", "NV_NSIGHT_INJECTION_PORT_BASE",
                         "CUDA_INJECTION64_PATH"};
  for (const char* value : {"0", "false", "FALSE", "no", "No", "off", "OFF", ""}) {
    ::setenv("VERNIER_DISABLE_CUPTI", value, 1);
    ::setenv("NSYS_PROFILING_SESSION_ID", "1017521", 1);
    EXPECT_TRUE(cuptiMustYield()) << "nsys session, VERNIER_DISABLE_CUPTI='" << value << "'";
    ::unsetenv("NSYS_PROFILING_SESSION_ID");
    ::setenv("VERNIER_EXTERNAL_WRAP", "ncu", 1);
    EXPECT_TRUE(cuptiMustYield()) << "runner's ncu wrap, VERNIER_DISABLE_CUPTI='" << value << "'";
    ::unsetenv("VERNIER_EXTERNAL_WRAP");
  }
}

// The deprecated privilege helpers still ship: the cases from here to the
// matching pop check them.
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

/** @test BENCH_SUDO truthy parsing (only meaningful for non-root runs). */
TEST(ProfilerEnv, BenchSudoActiveParsesEnv) {
  if (::geteuid() == 0) {
    GTEST_SKIP() << "benchSudoActive is defined false for root";
  }
  ScopedEnvCleared scrub{"BENCH_SUDO"};
  EXPECT_FALSE(vernier::bench::profiler_env::benchSudoActive());
  ::setenv("BENCH_SUDO", "1", 1);
  EXPECT_TRUE(vernier::bench::profiler_env::benchSudoActive());
  ::setenv("BENCH_SUDO", "true", 1);
  EXPECT_TRUE(vernier::bench::profiler_env::benchSudoActive());
  ::setenv("BENCH_SUDO", "0", 1);
  EXPECT_FALSE(vernier::bench::profiler_env::benchSudoActive());
  ::setenv("BENCH_SUDO", "false", 1);
  EXPECT_FALSE(vernier::bench::profiler_env::benchSudoActive());
  // One parser for every boolean setting: words in any case.
  ::setenv("BENCH_SUDO", "Yes", 1);
  EXPECT_TRUE(vernier::bench::profiler_env::benchSudoActive());
  ::setenv("BENCH_SUDO", "on", 1);
  EXPECT_TRUE(vernier::bench::profiler_env::benchSudoActive());
  ::setenv("BENCH_SUDO", "no", 1);
  EXPECT_FALSE(vernier::bench::profiler_env::benchSudoActive());
  ::setenv("BENCH_SUDO", "off", 1);
  EXPECT_FALSE(vernier::bench::profiler_env::benchSudoActive());
  // An invalid value is a configuration error, never an opt-in.
  ::setenv("BENCH_SUDO", "2", 1);
  EXPECT_FALSE(vernier::bench::profiler_env::benchSudoActive());
}

/**
 * @test sudoKill() delivers through `sudo -n -- <kill>` found on PATH.
 *
 * The child must end on the SIGTERM delivered to it whatever this process
 * inherited: an ignored signal stays ignored across fork, and a test program
 * whose parent ignores SIGTERM (a background job of a script, say) would
 * leave the child ignoring it. So the child restores SIGTERM's default action
 * and unblocks it before it pauses, and SIGTERM is blocked across the fork,
 * so one delivered before the child has done so waits instead of being lost.
 * The wait for the child is bounded, as the helpers' waits are: a child the
 * signal did not end fails the test instead of hanging it.
 */
TEST(ProfilerEnv, SudoKillDeliversThroughResolvedTools) {
  if (::geteuid() == 0) {
    GTEST_SKIP() << "sudoKill signals directly as root";
  }
  vernier::bench::test::FakeToolDir dir;
  ASSERT_TRUE(dir.ok());
  const std::string KILL = dir.install("fake_kill.sh", "kill");
  dir.install("fake_sudo.sh", "sudo");
  sigset_t term;
  sigemptyset(&term);
  sigaddset(&term, SIGTERM);
  sigset_t saved;
  ASSERT_EQ(::pthread_sigmask(SIG_BLOCK, &term, &saved), 0);
  const pid_t CHILD = ::fork();
  if (CHILD == 0) {
    struct sigaction byDefault{};
    byDefault.sa_handler = SIG_DFL;
    (void)::sigaction(SIGTERM, &byDefault, nullptr);
    (void)::sigprocmask(SIG_UNBLOCK, &term, nullptr);
    ::pause();
    ::_exit(0);
  }
  (void)::pthread_sigmask(SIG_SETMASK, &saved, nullptr);
  ASSERT_GE(CHILD, 0);
  {
    ScopedEnv path("PATH", dir.path());
    ScopedEnv log("FAKE_LOG", dir.logPath());
    EXPECT_TRUE(vernier::bench::profiler_env::sudoKill(CHILD, SIGTERM));
  }
  int status = 0;
  pid_t reaped = 0;
  const auto UNTIL = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while ((reaped = ::waitpid(CHILD, &status, WNOHANG)) == 0 &&
         std::chrono::steady_clock::now() < UNTIL) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  if (reaped == 0) {
    (void)::kill(CHILD, SIGKILL);
    (void)::waitpid(CHILD, &status, 0);
    FAIL() << "the child still ran 10 s after sudoKill() delivered SIGTERM to it";
  }
  EXPECT_EQ(reaped, CHILD);
  EXPECT_TRUE(WIFSIGNALED(status) && WTERMSIG(status) == SIGTERM);
  EXPECT_EQ(dir.logLines("sudo"),
            (std::vector<std::string>{"sudo -n -- " + KILL + " -15 " + std::to_string(CHILD)}));
}

/** @test The attach probe is bounded without timeout(1), directly and through sudo. */
TEST(ProfilerEnv, BpftraceAttachViableNeedsNoTimeout) {
  vernier::bench::test::FakeToolDir dir;
  ASSERT_TRUE(dir.ok());
  const std::string BPFTRACE = dir.install("fake_bpftrace.sh", "bpftrace");
  dir.install("fake_sudo.sh", "sudo");
  ScopedEnv path("PATH", dir.path()); // holds no timeout(1)
  ScopedEnv log("FAKE_LOG", dir.logPath());
  EXPECT_TRUE(vernier::bench::profiler_env::bpftraceAttachViable(false)) << dir.log();
  EXPECT_TRUE(vernier::bench::profiler_env::bpftraceAttachViable(true)) << dir.log();
  EXPECT_EQ(dir.logLines("sudo -n -- " + BPFTRACE + " -e ").size(), 1U) << dir.log();
  {
    ScopedEnv failing("FAKE_BPFTRACE_MODE", "eperm");
    EXPECT_FALSE(vernier::bench::profiler_env::bpftraceAttachViable(false));
  }
}

/** @test sudoBpftraceUsable() runs exactly `sudo -n -- <bpftrace> --version`. */
TEST(ProfilerEnv, SudoBpftraceUsableRunsTheVersion) {
  vernier::bench::test::FakeToolDir dir;
  ASSERT_TRUE(dir.ok());
  const std::string BPFTRACE = dir.install("fake_bpftrace.sh", "bpftrace");
  dir.install("fake_sudo.sh", "sudo");
  ScopedEnv path("PATH", dir.path());
  ScopedEnv log("FAKE_LOG", dir.logPath());
  EXPECT_TRUE(vernier::bench::profiler_env::sudoBpftraceUsable());
  EXPECT_EQ(dir.logLines("sudo"),
            (std::vector<std::string>{"sudo -n -- " + BPFTRACE + " --version"}));
  ScopedEnv refused("FAKE_SUDO_DENY", "--version");
  EXPECT_FALSE(vernier::bench::profiler_env::sudoBpftraceUsable());
}

#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

/**
 * @test Only valgrind's preload in this process's memory map says valgrind
 *       runs it: a RUNNING_ON_VALGRIND variable, which valgrind never sets,
 *       says nothing.
 */
TEST(ProfilerEnv, RunningOnValgrindVariableIsNotValgrind) {
  std::ifstream maps("/proc/self/maps");
  std::ostringstream text;
  text << maps.rdbuf();
  const bool UNDER_VALGRIND =
      vernier::bench::valgrind_tool::identityFromMaps(text.str()).underValgrind;
  ScopedEnv variable("RUNNING_ON_VALGRIND", "1");
  EXPECT_EQ(vernier::bench::profiler_env::isRunningUnderValgrind(), UNDER_VALGRIND);
}

// processAlive() is deprecated and still ships: this case checks it.
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

/**
 * @test processAlive: our own pid is alive; a child that has ended reads alive
 *       until it is reaped, and not once it is.
 */
TEST(ProfilerEnv, ProcessAliveBasics) {
  EXPECT_TRUE(vernier::bench::profiler_env::processAlive(::getpid()));
  const pid_t CHILD = ::fork();
  ASSERT_GE(CHILD, 0);
  if (CHILD == 0) {
    ::_exit(0);
  }
  siginfo_t ended{};
  ASSERT_EQ(::waitid(P_PID, static_cast<id_t>(CHILD), &ended, WEXITED | WNOWAIT), 0);
  EXPECT_TRUE(vernier::bench::profiler_env::processAlive(CHILD)) << "ended, not yet reaped";
  int status = 0;
  ASSERT_EQ(::waitpid(CHILD, &status, 0), CHILD);
  EXPECT_FALSE(vernier::bench::profiler_env::processAlive(CHILD)) << "reaped";
}

#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

/**
 * @test Each spelling of VERNIER_DISABLE_CUPTI is decided as its row says: a true
 *       spelling, in any case, turns CUPTI off; a false spelling or the empty value
 *       leaves it on; any other value is a configuration error naming the value and
 *       the accepted ones; unset is no override
 */
TEST(ProfilerEnv, CuptiDisableDecidesEachSpellingAsListed) {
  enum class Want { OFF, ON, INVALID };
  const struct {
    const char* value;
    Want want;
  } ROWS[] = {
      {"1", Want::OFF},           {"true", Want::OFF},       {"TRUE", Want::OFF},
      {"True", Want::OFF},        {"yes", Want::OFF},        {"YES", Want::OFF},
      {"Yes", Want::OFF},         {"on", Want::OFF},         {"ON", Want::OFF},
      {"On", Want::OFF},          {"0", Want::ON},           {"false", Want::ON},
      {"FALSE", Want::ON},        {"False", Want::ON},       {"no", Want::ON},
      {"NO", Want::ON},           {"No", Want::ON},          {"off", Want::ON},
      {"OFF", Want::ON},          {"Off", Want::ON},         {"", Want::ON},
      {"2", Want::INVALID},       {"-1", Want::INVALID},     {"maybe", Want::INVALID},
      {"disable", Want::INVALID}, {"enable", Want::INVALID}, {"truee", Want::INVALID},
      {"y", Want::INVALID},       {"n", Want::INVALID},      {" 1", Want::INVALID},
      {"1 ", Want::INVALID},      {"\toff", Want::INVALID},
  };
  for (const auto& row : ROWS) {
    const std::string VALUE = row.value;
    const CuptiDecision DECISION = cuptiDecision(snapshot({{"VERNIER_DISABLE_CUPTI", VALUE}}));
    if (row.want == Want::INVALID) {
      EXPECT_EQ(DECISION.error, "VERNIER_DISABLE_CUPTI='" + VALUE + "' is not a boolean");
      EXPECT_NE(DECISION.remedy.find("1, true, yes or on"), std::string::npos) << DECISION.remedy;
      EXPECT_NE(DECISION.remedy.find("0, false, no, off or an empty value"), std::string::npos)
          << DECISION.remedy;
    } else {
      EXPECT_EQ(DECISION.error, "") << "'" << VALUE << "'";
      EXPECT_EQ(DECISION.yields, row.want == Want::OFF) << "'" << VALUE << "'";
    }
  }
  const CuptiDecision UNSET = cuptiDecision(snapshot({}));
  EXPECT_FALSE(UNSET.yields) << "unset is no override";
  EXPECT_EQ(UNSET.error, "");
}

/** @test An invalid value is an error inside a session too: never a silent yield. */
TEST(ProfilerEnv, CuptiDisableInvalidInsideASessionIsStillAnError) {
  ScopedEnvCleared scrub{"VERNIER_EXTERNAL_WRAP", "VERNIER_DISABLE_CUPTI",
                         "NSYS_PROFILING_SESSION_ID", "NV_NSIGHT_INJECTION_PORT_BASE",
                         "CUDA_INJECTION64_PATH"};
  ::setenv("NSYS_PROFILING_SESSION_ID", "1017521", 1);
  ::setenv("VERNIER_DISABLE_CUPTI", "maybe", 1);
  EXPECT_FALSE(cuptiDecision().error.empty());
  EXPECT_THROW((void)cuptiMustYield(), std::invalid_argument);
}

/** @test The decision reads the snapshot it is given, not the live environment */
TEST(ProfilerEnv, CuptiDecisionReadsTheSnapshotItIsGiven) {
  ScopedEnvCleared scrub{"VERNIER_EXTERNAL_WRAP", "VERNIER_DISABLE_CUPTI",
                         "NSYS_PROFILING_SESSION_ID", "NV_NSIGHT_INJECTION_PORT_BASE",
                         "CUDA_INJECTION64_PATH"};
  ::setenv("VERNIER_DISABLE_CUPTI", "maybe", 1);
  const CuptiDecision CLEAN = cuptiDecision(snapshot({}));
  EXPECT_EQ(CLEAN.error, "") << "the live value was read";
  EXPECT_FALSE(CLEAN.yields);
  ::setenv("VERNIER_DISABLE_CUPTI", "1", 1);
  EXPECT_FALSE(cuptiDecision(snapshot({})).yields) << "the live override was read";
  ::unsetenv("VERNIER_DISABLE_CUPTI");
  EXPECT_TRUE(cuptiDecision(snapshot({{"VERNIER_DISABLE_CUPTI", "on"}})).yields);
  EXPECT_EQ(cuptiDecision(snapshot({{"VERNIER_DISABLE_CUPTI", "maybe"}})).error,
            "VERNIER_DISABLE_CUPTI='maybe' is not a boolean");
}

/** @test The session comes from the snapshot, for the tool's name and for the decision */
TEST(ProfilerEnv, CuptiDecisionTakesTheSessionFromTheSnapshot) {
  ScopedEnvCleared scrub{"VERNIER_EXTERNAL_WRAP", "VERNIER_DISABLE_CUPTI",
                         "NSYS_PROFILING_SESSION_ID", "NV_NSIGHT_INJECTION_PORT_BASE",
                         "CUDA_INJECTION64_PATH"};
  ::setenv("VERNIER_EXTERNAL_WRAP", "ncu", 1);
  ::setenv("NSYS_PROFILING_SESSION_ID", "1017521", 1);
  EXPECT_EQ(nsightSessionTool(snapshot({})), "") << "the live session was read";
  EXPECT_FALSE(cuptiDecision(snapshot({})).yields) << "the live session was read";
  ::unsetenv("VERNIER_EXTERNAL_WRAP");
  ::unsetenv("NSYS_PROFILING_SESSION_ID");
  const struct {
    const char* name;
    const char* value;
    const char* tool;
  } SESSIONS[] = {{"VERNIER_EXTERNAL_WRAP", "nsight", "nsys"},
                  {"VERNIER_EXTERNAL_WRAP", "nsys", "nsys"},
                  {"VERNIER_EXTERNAL_WRAP", "ncu", "ncu"},
                  {"NSYS_PROFILING_SESSION_ID", "1017521", "nsys"},
                  {"NV_NSIGHT_INJECTION_PORT_BASE", "49152", "ncu"}};
  for (const auto& session : SESSIONS) {
    EXPECT_EQ(nsightSessionTool(snapshot({{session.name, session.value}})), session.tool)
        << session.name << "=" << session.value;
    EXPECT_TRUE(
        cuptiDecision(snapshot({{session.name, session.value}, {"VERNIER_DISABLE_CUPTI", "off"}}))
            .yields)
        << session.name << "=" << session.value << " with VERNIER_DISABLE_CUPTI=off";
  }
  EXPECT_EQ(nsightSessionTool(snapshot({{"VERNIER_EXTERNAL_WRAP", "massif"}})), "");
}

/**
 * @test The runtime error is the text of the CONFIGURATION report readinessResult()
 *       builds from the same decision: a readiness row and the run say the same words
 */
TEST(ProfilerEnv, CuptiRuntimeErrorIsTheConfigurationReport) {
  ScopedEnvCleared scrub{"VERNIER_EXTERNAL_WRAP", "VERNIER_DISABLE_CUPTI",
                         "NSYS_PROFILING_SESSION_ID", "NV_NSIGHT_INJECTION_PORT_BASE",
                         "CUDA_INJECTION64_PATH"};
  ::setenv("VERNIER_DISABLE_CUPTI", "maybe", 1);
  const CuptiDecision DECISION = cuptiDecision();
  ASSERT_NE(DECISION.error, "");
  const ReadinessResult REPORT =
      readinessResult(ReadinessCause::CONFIGURATION, DECISION.error, DECISION.remedy);
  EXPECT_EQ(REPORT.report.status, EnvReport::Status::Error);
  try {
    (void)cuptiMustYield();
    ADD_FAILURE() << "VERNIER_DISABLE_CUPTI='maybe' was accepted";
  } catch (const std::invalid_argument& e) {
    EXPECT_EQ(std::string(e.what()), REPORT.report.message + ". " + REPORT.report.hint);
  }
}

} // namespace
