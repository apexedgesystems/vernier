/**
 * @file ProfilerBpfLifecycle_dTest.cpp
 * @brief Component tests for the bpftrace and offcpu backends: their checks,
 * runs and captures against a stand-in for bpftrace.
 *
 * Each check is the registry's decision about one request in an explicit
 * context whose PATH holds only fake tools (ReadinessFixtures.hpp), read back
 * from the fakes' log. A run then starts the tracer from the decision's plan,
 * waits for its arm, stops it and reads what it left, through the backend's
 * own protocol and its real bounds, with what the launch inherits set in the
 * live environment. Nothing here needs privileges or the real bpftrace.
 */

#include "src/bench/inc/PerfRegistry.hpp"
#include "src/bench/inc/Profiler.hpp"
#include "src/bench/inc/ProfilerBpftrace.hpp"
#include "src/bench/inc/ProfilerOffCpu.hpp"
#include "src/bench/inc/ProfilerReadiness.hpp"
#include "src/bench/inc/ProfilerRegistry.hpp"
#include "src/bench/utst/ReadinessFixtures.hpp"
#include "src/bench/utst/StderrCapture.hpp"

#include <gtest/gtest.h>

#include <dlfcn.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <optional>
#include <regex>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

using vernier::bench::BpftracePlan;
using vernier::bench::BpftraceProfiler;
using vernier::bench::EnvReport;
using vernier::bench::OffCpuPlan;
using vernier::bench::OffCpuProfiler;
using vernier::bench::PrivilegeRoute;
using vernier::bench::ProfileFailure;
using vernier::bench::ProfilerRegistry;
using vernier::bench::ReadinessCause;
using vernier::bench::ReadinessContext;
using vernier::bench::ReadinessRequest;
using vernier::bench::ReadinessResult;
using vernier::bench::ReadinessScope;
using vernier::bench::ReadinessStage;
using vernier::bench::test::ChildReaping;
using vernier::bench::test::FakeToolDir;
using vernier::bench::test::ScopedEnv;
using vernier::bench::test::StderrCapture;

namespace {

/**
 * @brief The hint for a probe bpftrace could not find. The bpftrace and
 *        offcpu backends share it, so it holds for both: offcpu runs one
 *        embedded script, with no other to select.
 */
const std::string UNSUPPORTED_PROBE_HINT =
    "The kernel lacks a probe the script uses (bpftrace's message names it), or tracefs is not "
    "mounted: mount -t tracefs tracefs /sys/kernel/tracing.";

/** @brief The program every probe carries so that the check sees it attach. */
const std::string ATTACH_LINE_PROGRAM =
    R"BT(interval:ms:100 { printf("vernier probe attached\n"); })BT";

/** @brief A request for @p backend with @p scripts, as the doctor's selected row asks it. */
ReadinessRequest requestFor(const std::string& backend, std::vector<std::string> scripts = {}) {
  ReadinessRequest request;
  request.backend = backend;
  request.bpfScripts = std::move(scripts);
  request.scope = ReadinessScope::PREFLIGHT;
  return request;
}

/** @brief Pids of the fake bpftrace processes the log recorded. */
std::vector<pid_t> tracerPids(const FakeToolDir& dir) {
  std::vector<pid_t> pids;
  for (const std::string& line : dir.logLines("bpftrace ")) {
    const auto AT = line.rfind(" pid=");
    if (AT != std::string::npos && line.find("--version") == std::string::npos) {
      pids.push_back(static_cast<pid_t>(std::stol(line.substr(AT + 5))));
    }
  }
  return pids;
}

/** @brief True when no process @p pid exists any more. */
bool gone(pid_t pid) {
  errno = 0;
  return ::kill(pid, 0) != 0 && errno == ESRCH;
}

/** @brief One logged `[<options>] -e <program> <target>` invocation. */
struct InlineCall {
  std::string options; ///< What comes before -e ("-B none "), if anything.
  std::string program;
  pid_t target = -1;
  pid_t pid = -1; ///< The fake's pid, where the log line records it.
};

/**
 * @brief The `<prefix> [<options>] -e <program> <target>[ pid=<n>]`
 * invocations the log holds, in order. The program spans lines; the line that
 * closes the entry holds only the target and the pid.
 */
std::vector<InlineCall> inlineCalls(const FakeToolDir& dir, const std::string& prefix) {
  std::vector<InlineCall> calls;
  std::istringstream in(dir.log());
  const std::string START = prefix + " ";
  std::string line;
  bool open = false;
  InlineCall call;
  while (std::getline(in, line)) {
    if (!open) {
      const std::size_t E =
          line.rfind(START, 0) == 0 ? line.find("-e ", START.size()) : std::string::npos;
      if (E != std::string::npos) {
        open = true;
        call = InlineCall{};
        call.options = line.substr(START.size(), E - START.size());
        call.program = line.substr(E + 3);
      }
      continue;
    }
    if (line.size() > 1 && line[0] == ' ' && std::isdigit(static_cast<unsigned char>(line[1]))) {
      call.target = static_cast<pid_t>(std::stol(line.substr(1)));
      const auto AT = line.find(" pid=");
      call.pid = AT == std::string::npos ? -1 : static_cast<pid_t>(std::stol(line.substr(AT + 5)));
      calls.push_back(call);
      open = false;
    } else {
      call.program += "\n" + line;
    }
  }
  return calls;
}

/** @brief The calls among @p calls whose program @p keep accepts, in order. */
std::vector<InlineCall> callsWhere(const std::vector<InlineCall>& calls,
                                   bool (*keep)(const std::string& program)) {
  std::vector<InlineCall> kept;
  for (const InlineCall& CALL : calls) {
    if (keep(CALL.program)) {
      kept.push_back(CALL);
    }
  }
  return kept;
}

/** @brief The readiness probes among @p calls: their program carries the attach line. */
std::vector<InlineCall> probeCalls(const std::vector<InlineCall>& calls) {
  return callsWhere(calls, [](const std::string& program) {
    return program.find(ATTACH_LINE_PROGRAM) != std::string::npos;
  });
}

/**
 * @brief The offcpu check's copies among @p calls: the launch's script with
 * the self-exit and without the attach line, which the check's probe carries.
 */
std::vector<InlineCall> checkCopies(const std::vector<InlineCall>& calls) {
  return callsWhere(calls, [](const std::string& program) {
    return program.find("interval:s:") != std::string::npos &&
           program.find(ATTACH_LINE_PROGRAM) == std::string::npos;
  });
}

/** @brief The run launches among @p calls: their program has no interval probe. */
std::vector<InlineCall> runLaunches(const std::vector<InlineCall>& calls) {
  return callsWhere(calls, [](const std::string& program) {
    return program.find("interval:") == std::string::npos;
  });
}

/** @brief True when process @p pid has exited: a zombie not yet reaped, or gone. */
bool exited(pid_t pid) {
  std::ifstream stat("/proc/" + std::to_string(pid) + "/stat");
  std::string text;
  if (!std::getline(stat, text)) {
    return true;
  }
  const std::size_t COMM_END = text.rfind(')');
  return COMM_END != std::string::npos && COMM_END + 2 < text.size() && text[COMM_END + 2] == 'Z';
}

/** @brief Wait until process @p pid has exited, 5 s at most. */
void awaitExit(pid_t pid) {
  ASSERT_GT(pid, 0);
  EXPECT_TRUE(vernier::bench::bpftrace_tool::waitUntil([pid] { return exited(pid); }, 5000));
}

/** @brief What a measured window throws in the abort tests, with a mark to recognise it by. */
struct WindowFailed {
  int mark = 0;
};

/** @brief True when process @p pid is a child of this process (so this test may signal it). */
bool childOfThisProcess(pid_t pid) {
  std::ifstream stat("/proc/" + std::to_string(pid) + "/stat");
  std::string text;
  if (!std::getline(stat, text)) {
    return false;
  }
  const std::size_t COMM_END = text.rfind(')');
  if (COMM_END == std::string::npos) {
    return false;
  }
  std::istringstream fields(text.substr(COMM_END + 1));
  char state = 0;
  long parent = 0;
  fields >> state >> parent;
  return parent == static_cast<long>(::getpid());
}

/**
 * @brief Kill a fake tracer that failed a test by outliving its check, when
 * it is this process's child, so a failing run leaves nothing behind.
 */
void endIfLeft(pid_t pid) {
  if (!gone(pid) && childOfThisProcess(pid)) {
    (void)::kill(pid, SIGKILL);
  }
}

/** @brief The last word of the first log line starting with @p prefix ("" if none). */
std::string lastWordOf(const FakeToolDir& dir, const std::string& prefix) {
  const std::vector<std::string> LINES = dir.logLines(prefix);
  if (LINES.empty()) {
    return {};
  }
  return LINES.front().substr(LINES.front().rfind(' ') + 1);
}

/** @brief Fake tools and a scripts directory holding one sched-tracepoint script. */
class BpfCheckTest : public ::testing::Test {
protected:
  void SetUp() override {
    ASSERT_TRUE(dir_.ok());
    bpftrace_ = dir_.install("fake_bpftrace.sh", "bpftrace");
    dir_.makeDirectory("scripts");
    script_ = dir_.writeFile("scripts/probe_script.bt",
                             "tracepoint:sched:sched_switch /pid == {{PID}}/ { @c = count(); }\n");
  }

  void installSudoAndKill() {
    sudo_ = dir_.install("fake_sudo.sh", "sudo");
    kill_ = dir_.install("fake_kill.sh", "kill");
  }

  /** @brief The context: fakes on PATH, the scripts directory, and @p extra. */
  ReadinessContext ctx(std::map<std::string, std::string> extra = {},
                       uid_t euid = ::geteuid()) const {
    extra["PERF_BPF_SCRIPTS"] = dir_.path() + "/scripts";
    return dir_.context(std::move(extra), euid);
  }

  ReadinessResult check(const std::string& backend, const ReadinessContext& context) const {
    return ProfilerRegistry::instance().checkRequest(
        requestFor(backend, backend == "bpftrace" ? std::vector<std::string>{"probe_script"}
                                                  : std::vector<std::string>{}),
        context);
  }

  /** @brief A decision made under a watchdog, observed as it returned. */
  struct Watched {
    bool returned = false;
    ReadinessResult result;
    std::chrono::milliseconds elapsed{0};
  };

  /**
   * @brief check() on another thread, bounded by @p limit. A check that does
   * not return in time is reported, and the fake tracers it started (this
   * process's children, logged with their pid) are killed so that it can.
   */
  Watched checkWatched(const std::string& backend, const ReadinessContext& context,
                       std::chrono::seconds limit) const {
    auto future = std::async(std::launch::async, [&] {
      Watched out;
      const auto START = std::chrono::steady_clock::now();
      out.result = check(backend, context);
      out.elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::now() - START);
      return out;
    });
    const bool RETURNED = future.wait_for(limit) == std::future_status::ready;
    if (!RETURNED) {
      const std::string LOG = dir_.log();
      const std::regex PID(" pid=([0-9]+)");
      for (std::sregex_iterator it(LOG.begin(), LOG.end(), PID), end; it != end; ++it) {
        const pid_t TRACER = static_cast<pid_t>(std::stol((*it)[1]));
        if (childOfThisProcess(TRACER)) {
          (void)::kill(TRACER, SIGKILL);
        }
      }
    }
    Watched out = future.get();
    out.returned = RETURNED;
    return out;
  }

  /** @brief Where planned runs write their capture folders. */
  std::string captures() const { return dir_.path() + "/captures"; }

  /**
   * @brief The live environment the registry's decision reads for a case run
   * through the harness, as a benchmark runs one: the fakes first on PATH
   * (git, for the run's metadata, still behind them), the scripts directory,
   * and the fakes' log, until it goes out of scope.
   */
  class HarnessEnvironment {
  public:
    explicit HarnessEnvironment(const BpfCheckTest& test)
        : path_("PATH", test.dir_.path() + ":" + inheritedPath()),
          scripts_("PERF_BPF_SCRIPTS", test.dir_.path() + "/scripts"),
          log_("FAKE_LOG", test.dir_.logPath()) {}

  private:
    static std::string inheritedPath() {
      const char* path = std::getenv("PATH");
      return path != nullptr ? path : "/usr/bin:/bin";
    }

    ScopedEnv path_;
    ScopedEnv scripts_;
    ScopedEnv log_;
  };

  /** @brief A bpftrace request for the probe script, written under captures(). */
  vernier::bench::PerfConfig harnessConfig(const std::string& backend) const {
    vernier::bench::PerfConfig cfg;
    cfg.profileTool = backend;
    if (backend == "bpftrace") {
      cfg.bpfScripts = {"probe_script"};
    }
    cfg.artifactRoot = captures();
    return cfg;
  }

  /** @brief The pids of the tracers the bpftrace windows of case @p testName launched, in order. */
  std::vector<pid_t> launchedFor(const std::string& testName) const {
    std::vector<pid_t> pids;
    for (const std::string& line :
         dir_.logLines("bpftrace -q -B none " + captures() + "/" + testName + ".bpf/")) {
      const auto AT = line.rfind(" pid=");
      if (AT != std::string::npos) {
        pids.push_back(static_cast<pid_t>(std::stol(line.substr(AT + 5))));
      }
    }
    return pids;
  }

  /**
   * @brief Run one case of @p backend from @p decision's plan, with @p env set
   * in the live environment the launch inherits; returns what it printed.
   */
  std::string runPlanned(const std::string& backend, const ReadinessResult& decision,
                         const std::string& testName,
                         const std::map<std::string, std::string>& env = {}) const {
    vernier::bench::PerfConfig cfg;
    cfg.profileTool = backend;
    cfg.artifactRoot = captures();
    if (backend == "bpftrace") {
      cfg.bpfScripts = {"probe_script"};
    }
    std::vector<std::unique_ptr<ScopedEnv>> scoped;
    scoped.push_back(std::make_unique<ScopedEnv>("FAKE_LOG", dir_.logPath()));
    for (const auto& [KEY, VALUE] : env) {
      scoped.push_back(std::make_unique<ScopedEnv>(KEY.c_str(), VALUE));
    }
    StderrCapture err;
    if (backend == "bpftrace") {
      BpftraceProfiler profiler(cfg, testName,
                                std::dynamic_pointer_cast<const BpftracePlan>(decision.plan));
      profiler.beforeMeasure();
      profiler.afterMeasure(vernier::bench::Stats{});
    } else {
      OffCpuProfiler profiler(cfg, testName,
                              std::dynamic_pointer_cast<const OffCpuPlan>(decision.plan));
      profiler.beforeMeasure();
      profiler.afterMeasure(vernier::bench::Stats{});
    }
    return err.text();
  }

  /** @brief What a planned bpftrace run printed, and the capture outcome it recorded. */
  struct BpftraceRun {
    std::string err;
    std::optional<ReadinessResult> outcome;
  };

  /**
   * @brief runPlanned() for bpftrace, keeping the capture outcome. With
   * @p untilTracersExit the measured window lasts until every tracer the run
   * started has exited by itself (at most 30 s), and only then stops them.
   */
  BpftraceRun runPlannedBpftrace(const ReadinessResult& decision, const std::string& testName,
                                 const std::map<std::string, std::string>& env = {},
                                 bool untilTracersExit = false) const {
    vernier::bench::PerfConfig cfg;
    cfg.profileTool = "bpftrace";
    cfg.artifactRoot = captures();
    std::vector<std::unique_ptr<ScopedEnv>> scoped;
    scoped.push_back(std::make_unique<ScopedEnv>("FAKE_LOG", dir_.logPath()));
    for (const auto& [KEY, VALUE] : env) {
      scoped.push_back(std::make_unique<ScopedEnv>(KEY.c_str(), VALUE));
    }
    StderrCapture err;
    BpftraceProfiler profiler(cfg, testName,
                              std::dynamic_pointer_cast<const BpftracePlan>(decision.plan));
    profiler.beforeMeasure();
    if (untilTracersExit) {
      const std::string FOLDER = captures() + "/" + testName + ".bpf/";
      const auto UNTIL = std::chrono::steady_clock::now() + std::chrono::seconds(30);
      bool allExited = false;
      while (!allExited && std::chrono::steady_clock::now() < UNTIL) {
        allExited = true;
        for (const std::string& line : dir_.logLines("bpftrace -q -B none " + FOLDER)) {
          const auto AT = line.rfind(" pid=");
          allExited = allExited && AT != std::string::npos &&
                      exited(static_cast<pid_t>(std::stol(line.substr(AT + 5))));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
      }
    }
    profiler.afterMeasure(vernier::bench::Stats{});
    return {err.text(), profiler.captureOutcome()};
  }

  /** @brief A planned bpftrace run seen at both ends of its capture window. */
  struct WindowRun {
    std::string err;
    std::optional<ReadinessResult> outcome;
    std::string outputAtStart;           ///< The report when beforeMeasure() returned.
    std::chrono::milliseconds startWait; ///< How long beforeMeasure() took.
  };

  /**
   * @brief runPlannedBpftrace() on @p decision's plan with its two waits
   * bounded by @p armWaitMs and @p disarmWaitMs, keeping what the report held
   * when the measured repeats would have started; @p repeats runs for them.
   */
  WindowRun runWindowed(
      const ReadinessResult& decision, const std::string& testName,
      const std::map<std::string, std::string>& env,
      int armWaitMs = vernier::bench::bpftrace_tool::ARM_WAIT_MS,
      int disarmWaitMs = vernier::bench::bpftrace_tool::DISARM_WAIT_MS,
      std::optional<vernier::bench::bpftrace_tool::PidNamespaceId> pidNamespace = {},
      const std::function<void()>& repeats = [] {}) const {
    auto plan = std::make_shared<BpftracePlan>(
        *std::dynamic_pointer_cast<const BpftracePlan>(decision.plan));
    plan->armWaitMs = armWaitMs;
    plan->disarmWaitMs = disarmWaitMs;
    if (pidNamespace) {
      plan->pidNamespace = [NS = *pidNamespace] { return NS; };
    }
    vernier::bench::PerfConfig cfg;
    cfg.profileTool = "bpftrace";
    cfg.artifactRoot = captures();
    std::vector<std::unique_ptr<ScopedEnv>> scoped;
    scoped.push_back(std::make_unique<ScopedEnv>("FAKE_LOG", dir_.logPath()));
    for (const auto& [KEY, VALUE] : env) {
      scoped.push_back(std::make_unique<ScopedEnv>(KEY.c_str(), VALUE));
    }
    StderrCapture err;
    BpftraceProfiler profiler(cfg, testName, plan);
    const auto STARTED = std::chrono::steady_clock::now();
    profiler.beforeMeasure();
    WindowRun run{};
    run.startWait = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - STARTED);
    std::ifstream report(reportPath(testName));
    std::stringstream text;
    text << report.rdbuf();
    run.outputAtStart = text.str();
    repeats();
    profiler.afterMeasure(vernier::bench::Stats{});
    run.err = err.text();
    run.outcome = profiler.captureOutcome();
    return run;
  }

  /** @brief The report a planned run of the script with @p stem writes for @p testName. */
  std::string reportPath(const std::string& testName,
                         const std::string& stem = "probe_script") const {
    return captures() + "/" + testName + ".bpf/" + stem + ".out.text";
  }

  /** @brief The error output a planned run of the script with @p stem keeps for @p testName. */
  std::string errorPath(const std::string& testName,
                        const std::string& stem = "probe_script") const {
    return captures() + "/" + testName + ".bpf/" + stem + ".err.txt";
  }

  /** @brief The run's copy of the script with @p stem for @p testName, as written. */
  std::string runCopy(const std::string& testName, const std::string& stem = "probe_script") const {
    std::ifstream in(captures() + "/" + testName + ".bpf/" + stem + ".tmp.bt");
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
  }

  /** @brief The thread a run copy's capture window binds to the thread name @p name; -1 if none. */
  static long boundThread(const std::string& copy, const std::string& name) {
    const std::regex BOUND("tid == ([0-9]+) && comm == \"" + name + "\"");
    std::smatch match;
    return std::regex_search(copy, match, BOUND) ? std::stol(match[1]) : -1;
  }

  /** @brief What a file holds. */
  static std::string fileText(const std::string& path) {
    std::ifstream in(path);
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
  }

  FakeToolDir dir_;
  std::string bpftrace_;
  std::string script_;
  std::string sudo_;
  std::string kill_;
};

} // namespace

/* ----------------------------- bpftrace ----------------------------- */

/** @test Without an opt-in the attach runs as the current user and sudo is never called. */
TEST_F(BpfCheckTest, BpftraceCurrentUserAttaches) {
  installSudoAndKill(); // present, and still unused
  const ReadinessResult R = check("bpftrace", ctx());
  EXPECT_EQ(R.report.status, EnvReport::Status::Ok) << R.report.message;
  EXPECT_EQ(R.report.message, "probe_script: a probe copy with a 5 s self-exit stayed running for "
                              "1000 ms as the current user and stopped on SIGINT (probe with " +
                                  bpftrace_ + "); not checked: the run's capture");
  EXPECT_TRUE(dir_.logLines("sudo").empty()) << dir_.log();
  EXPECT_TRUE(dir_.logLines("kill").empty()) << dir_.log();
  EXPECT_EQ(dir_.logLines("bpftrace --version").size(), 1U) << dir_.log();
  EXPECT_EQ(dir_.logLines("bpftrace -q ").size(), 1U) << dir_.log();
}

/**
 * @test A current user bpftrace refuses is denied, with the ways to get access
 * that work: root, directly or through a scoped grant. bpftrace refuses every
 * effective user but root whatever its capabilities, so no capability is
 * offered.
 */
TEST_F(BpfCheckTest, BpftraceCurrentUserDenied) {
  installSudoAndKill();
  const ReadinessResult R = check("bpftrace", ctx({{"FAKE_BPFTRACE_MODE", "eperm"}}));
  EXPECT_EQ(R.report.status, EnvReport::Status::Error);
  EXPECT_EQ(R.cause, ReadinessCause::DENIED);
  EXPECT_EQ(R.report.message,
            "denied: script 'probe_script' could not attach as the current user: ERROR: bpftrace "
            "currently only supports running as the root user.");
  EXPECT_EQ(R.report.hint, "Set BENCH_SUDO=1 with a scoped sudoers grant for " + bpftrace_ +
                               " and " + kill_ + ", or run as root.");
  EXPECT_TRUE(dir_.logLines("sudo").empty()) << "no opt-in, no sudo\n" << dir_.log();
}

/** @test The sudo route runs the resolved tools, and the plan carries them. */
TEST_F(BpfCheckTest, BpftraceSudoRouteUsesResolvedTools) {
  installSudoAndKill();
  const ReadinessResult R = check("bpftrace", ctx({{"BENCH_SUDO", "1"}}));
  ASSERT_EQ(R.report.status, EnvReport::Status::Ok) << R.report.message;
  EXPECT_EQ(R.report.message,
            "probe_script: a probe copy with a 5 s self-exit stayed running for 1000 ms "
            "through sudo -n (BENCH_SUDO=1) and stopped on SIGINT through sudo -n kill (probe "
            "with " +
                bpftrace_ + "); not checked: the grant for the run's own command (" + bpftrace_ +
                " -q -B none <capture folder>/probe_script.tmp.bt), SIGTERM and SIGKILL through "
                "sudo, and the run's capture");
  const auto PLAN = std::dynamic_pointer_cast<const BpftracePlan>(R.plan);
  ASSERT_NE(PLAN, nullptr);
  EXPECT_EQ(PLAN->route.privilege.route, PrivilegeRoute::SCOPED_SUDO);
  EXPECT_EQ(PLAN->route.bpftrace, bpftrace_);
  EXPECT_EQ(PLAN->route.sudo, sudo_);
  EXPECT_EQ(PLAN->route.kill, kill_);
  ASSERT_EQ(PLAN->scriptPaths.size(), 1U);
  EXPECT_EQ(PLAN->scriptPaths.front(), script_);
  // The attach and the stop go through sudo; the version check never does.
  const std::vector<std::string> SUDO = dir_.logLines("sudo ");
  ASSERT_EQ(SUDO.size(), 2U) << dir_.log();
  EXPECT_EQ(SUDO[0].rfind("sudo -n -- " + bpftrace_ + " -q ", 0), 0U) << SUDO[0];
  EXPECT_EQ(SUDO[1].rfind("sudo -n -- " + kill_ + " -2 ", 0), 0U) << SUDO[1];
  EXPECT_EQ(dir_.log().find("sudo -n -- " + bpftrace_ + " --version"), std::string::npos);
}

/**
 * @test A grant that refuses the probe copy leaves the run's own command
 * unverified, not denied: the report names the command sudo refused, as
 * attempted, and the run's command, which only the run can try.
 */
TEST_F(BpfCheckTest, BpftraceGrantRefusalOfTheProbeCopyIsUnverified) {
  installSudoAndKill();
  const ReadinessResult R = check("bpftrace", ctx({{"BENCH_SUDO", "1"}, {"FAKE_SUDO_DENY", "-q"}}));
  EXPECT_EQ(R.report.status, EnvReport::Status::Warning);
  EXPECT_EQ(R.cause, ReadinessCause::UNVERIFIED);
  EXPECT_TRUE(R.collectionReady());
  const std::string COPY = lastWordOf(dir_, "sudo -n -- " + bpftrace_ + " -q ");
  ASSERT_NE(COPY.find("/vernier_probe_"), std::string::npos) << dir_.log();
  EXPECT_EQ(R.report.message, "unverified: sudo -n refused the probe command " + bpftrace_ +
                                  " -q -B none " + COPY +
                                  ": sudo: a password is required; the run "
                                  "executes " +
                                  bpftrace_ +
                                  " -q -B none <capture folder>/probe_script.tmp.bt instead, "
                                  "which only the run can try");
  EXPECT_EQ(R.report.message.find(script_), std::string::npos)
      << "the script's own path is not the command sudo refused";
  EXPECT_EQ(R.report.hint.rfind("The grant must allow " + bpftrace_ +
                                    " with the run's script arguments and " + kill_ +
                                    " with -2, -15 and -9",
                                0),
            0U)
      << R.report.hint;
}

/** @test The unverified row is runnable, so it keeps the settings notice an Error row drops. */
TEST_F(BpfCheckTest, BpftraceUnverifiedRowKeepsTheNotice) {
  installSudoAndKill();
  const ReadinessResult R =
      check("bpftrace", ctx({{"PERF_BPF_SUDO", "1"}, {"FAKE_SUDO_DENY", "-q"}}));
  EXPECT_EQ(R.cause, ReadinessCause::UNVERIFIED);
  EXPECT_TRUE(R.report.message.ends_with(
      "only the run can try; PERF_BPF_SUDO is deprecated; set BENCH_SUDO instead. "
      "PERF_BPF_SUDO=1 selects: the probe tool runs with sudo -n."))
      << R.report.message;
}

/**
 * @test A grant for the run's command that refuses the probe copy (the
 * reviewer's inverse grant): the request stays runnable and the run starts
 * and stops its tracer through sudo.
 */
TEST_F(BpfCheckTest, BpftraceRunAllowedProbeRefused) {
  installSudoAndKill();
  const std::map<std::string, std::string> POLICY{{"BENCH_SUDO", "1"},
                                                  {"FAKE_SUDO_DENY", "/probe0.bt"}};
  const ReadinessResult R = check("bpftrace", ctx(POLICY));
  ASSERT_EQ(R.cause, ReadinessCause::UNVERIFIED) << R.report.message;
  ASSERT_TRUE(R.collectionReady());
  const std::string ERR = runPlanned("bpftrace", R, "Bpf.Allowed", POLICY);
  EXPECT_EQ(ERR.find("[bpftrace]"), std::string::npos) << ERR;
  const std::string RUN_COPY = captures() + "/Bpf.Allowed.bpf/probe_script.tmp.bt";
  EXPECT_EQ(dir_.logLines("sudo -n -- " + bpftrace_ + " -q -B none " + RUN_COPY).size(), 1U)
      << dir_.log();
  const std::vector<std::string> RUN = dir_.logLines("bpftrace -q -B none " + RUN_COPY + " pid=");
  ASSERT_EQ(RUN.size(), 1U) << dir_.log();
  const std::string TRACER = RUN.front().substr(RUN.front().rfind('=') + 1);
  EXPECT_EQ(dir_.logLines("sudo -n -- " + kill_ + " -2 " + TRACER).size(), 1U) << dir_.log();
  EXPECT_TRUE(gone(static_cast<pid_t>(std::stol(TRACER))));
}

/**
 * @test A grant that allows the probe copy but refuses the run's command:
 * the check does not claim the run's grant, and the run reports the refusal
 * of the command it attempted.
 */
TEST_F(BpfCheckTest, BpftraceProbeAllowedRunRefused) {
  installSudoAndKill();
  const std::map<std::string, std::string> POLICY{{"BENCH_SUDO", "1"},
                                                  {"FAKE_SUDO_DENY", ".tmp.bt"}};
  const ReadinessResult R = check("bpftrace", ctx(POLICY));
  ASSERT_EQ(R.report.status, EnvReport::Status::Ok) << R.report.message;
  EXPECT_NE(R.report.message.find("not checked: the grant for the run's own command"),
            std::string::npos)
      << R.report.message;
  const std::string ERR = runPlanned("bpftrace", R, "Bpf.Refused", POLICY);
  const std::string RUN_COPY = captures() + "/Bpf.Refused.bpf/probe_script.tmp.bt";
  EXPECT_NE(ERR.find("[bpftrace] the tracer exited before it acknowledged its arm probe: "
                     "denied: sudo -n refused " +
                     bpftrace_ + " -q -B none " + RUN_COPY + ": sudo: a password is required"),
            std::string::npos)
      << ERR;
  EXPECT_NE(ERR.find("[bpftrace] The grant must allow " + bpftrace_), std::string::npos) << ERR;
  EXPECT_TRUE(dir_.logLines("bpftrace -q -B none " + RUN_COPY).empty())
      << "the run's tracer never ran";
}

/** @test sudo failing whatever the arguments is denied, with a remedy other than a grant. */
TEST_F(BpfCheckTest, BpftraceSudoItselfFailingIsDenied) {
  installSudoAndKill();
  const std::string NNP = "sudo: The \"no new privileges\" flag is set, which prevents sudo from "
                          "running as root.";
  const ReadinessResult R = check("bpftrace", ctx({{"BENCH_SUDO", "1"}, {"FAKE_SUDO_FAIL", NNP}}));
  EXPECT_EQ(R.cause, ReadinessCause::DENIED);
  const std::string COPY = lastWordOf(dir_, "sudo -n -- " + bpftrace_ + " -q ");
  EXPECT_EQ(R.report.message,
            "denied: sudo -n failed for " + bpftrace_ + " -q -B none " + COPY + ": " + NNP);
  EXPECT_EQ(R.report.hint, "sudo cannot run commands as root here, whatever the grant; unset "
                           "BENCH_SUDO and run as root.");
}

/** @test bpftrace refused although sudo ran it as root is denied, with the root remedy. */
TEST_F(BpfCheckTest, BpftraceRefusedAsRootIsDenied) {
  installSudoAndKill();
  const ReadinessResult R =
      check("bpftrace", ctx({{"BENCH_SUDO", "1"}, {"FAKE_BPFTRACE_MODE", "eperm"}}));
  EXPECT_EQ(R.cause, ReadinessCause::DENIED);
  EXPECT_EQ(R.report.message,
            "denied: script 'probe_script' could not attach through sudo -n (BENCH_SUDO=1): "
            "ERROR: bpftrace currently only supports running as the root user.");
  EXPECT_EQ(R.report.hint.rfind("bpftrace was refused although it ran as root", 0), 0U)
      << R.report.hint;
}

/** @test A refused SIGINT is a denied cleanup, and the probe tracer does not survive. */
TEST_F(BpfCheckTest, BpftraceStopSignalRefused) {
  installSudoAndKill();
  const ReadinessResult R =
      check("bpftrace", ctx({{"BENCH_SUDO", "1"}, {"FAKE_SUDO_DENY", "kill -2"}}));
  EXPECT_EQ(R.cause, ReadinessCause::DENIED);
  EXPECT_EQ(R.report.message.rfind("denied: cleanup: sudo -n refused " + kill_ + " -2 ", 0), 0U)
      << R.report.message;
  EXPECT_NE(R.report.hint.find("-2, -15 and -9"), std::string::npos);
  const std::vector<pid_t> TRACERS = tracerPids(dir_);
  ASSERT_EQ(TRACERS.size(), 1U) << dir_.log();
  EXPECT_TRUE(gone(TRACERS.front())) << "the probe tracer outlived the check";
}

/**
 * @test Every stop signal refused: denied (the run's stop would be refused
 * alike), and the copy's self-exit ends the probe within its bound; the
 * check returns only after that, with no tracer alive.
 */
TEST_F(BpfCheckTest, BpftraceRefusedStopEndsBySelfExit) {
  installSudoAndKill();
  const Watched W =
      checkWatched("bpftrace", ctx({{"BENCH_SUDO", "1"}, {"FAKE_SUDO_DENY", "kill -"}}),
                   std::chrono::seconds(30));
  ASSERT_TRUE(W.returned) << "the check did not return within 30 s";
  EXPECT_EQ(W.result.cause, ReadinessCause::DENIED);
  EXPECT_EQ(W.result.report.message.rfind("denied: cleanup: sudo -n refused " + kill_ + " -2 ", 0),
            0U)
      << W.result.report.message;
  EXPECT_EQ(W.result.report.message.find("still runs"), std::string::npos)
      << W.result.report.message;
  const std::vector<pid_t> TRACERS = tracerPids(dir_);
  ASSERT_EQ(TRACERS.size(), 1U) << dir_.log();
  EXPECT_TRUE(gone(TRACERS.front())) << "the probe tracer outlived the check";
  EXPECT_LT(W.elapsed, std::chrono::milliseconds(1000 + 5000 + 10000));
  endIfLeft(TRACERS.front());
}

/**
 * @test A tracer that neither stops (every signal refused) nor honours its own
 * self-exit: the check still returns at its bound, 1 s grace + 5 s self-exit
 * + 10 s after the start, and says the tracer still runs.
 */
TEST_F(BpfCheckTest, BpftraceTracerIgnoringItsSelfExitIsBounded) {
  installSudoAndKill();
  const Watched W = checkWatched("bpftrace",
                                 ctx({{"BENCH_SUDO", "1"},
                                      {"FAKE_SUDO_DENY", "kill -"},
                                      {"FAKE_BPFTRACE_MODE", "ignore-exit"}}),
                                 std::chrono::seconds(30));
  ASSERT_TRUE(W.returned) << "the check did not return within 30 s";
  const std::vector<pid_t> TRACERS = tracerPids(dir_);
  ASSERT_EQ(TRACERS.size(), 1U) << dir_.log();
  EXPECT_EQ(W.result.cause, ReadinessCause::DENIED);
  EXPECT_TRUE(W.result.report.message.ends_with("; the probe tracer " +
                                                std::to_string(TRACERS.front()) +
                                                " still runs past its 5 s self-exit"))
      << W.result.report.message;
  EXPECT_GE(W.elapsed, std::chrono::milliseconds(1000 + 5000 + 10000 - 500));
  EXPECT_LT(W.elapsed, std::chrono::milliseconds(1000 + 5000 + 10000 + 3000));
  endIfLeft(TRACERS.front());
}

/** @test Grants for signals the stop never needed are not demanded. */
TEST_F(BpfCheckTest, BpftraceUnusedSignalGrantsNotNeeded) {
  installSudoAndKill();
  const ReadinessResult R =
      check("bpftrace", ctx({{"BENCH_SUDO", "1"}, {"FAKE_SUDO_DENY", "kill -15|kill -9"}}));
  EXPECT_EQ(R.report.status, EnvReport::Status::Ok) << R.report.message;
}

/** @test Refusing invocations the check never makes does not reject the selected operation. */
TEST_F(BpfCheckTest, BpftraceUnrelatedInvocationsRefused) {
  installSudoAndKill();
  const ReadinessResult R = check(
      "bpftrace", ctx({{"BENCH_SUDO", "1"}, {"FAKE_SUDO_DENY", "--version|kill -0|sudo -l|-l "}}));
  EXPECT_EQ(R.report.status, EnvReport::Status::Ok) << R.report.message;
  for (const std::string& line : dir_.logLines("sudo ")) {
    EXPECT_EQ(line.find("--version"), std::string::npos) << line;
    EXPECT_EQ(line.find("kill -0"), std::string::npos) << line;
  }
}

/**
 * @test A probe tracer that has not ended after SIGINT, and ends after
 * SIGTERM, is a caveat said as seen: the run's output may be incomplete.
 */
TEST_F(BpfCheckTest, BpftraceIgnoredInterruptIsCaveat) {
  installSudoAndKill();
  const ReadinessResult R =
      check("bpftrace", ctx({{"BENCH_SUDO", "1"}, {"FAKE_BPFTRACE_MODE", "ignore-int"}}));
  EXPECT_EQ(R.report.status, EnvReport::Status::Warning);
  EXPECT_EQ(R.cause, ReadinessCause::CAVEAT);
  EXPECT_EQ(R.report.message, "the probe tracer had not ended after SIGINT, then ended on signal "
                              "15 after SIGTERM; the run's output may be incomplete");
  EXPECT_EQ(R.report.hint,
            "bpftrace prints its maps on SIGINT, then exits with status 0; check that this build "
            "does.");
  EXPECT_TRUE(R.collectionReady());
}

/** @test The sudo route needs sudo and kill on PATH; without them, root is the other way. */
TEST_F(BpfCheckTest, BpftraceSudoRouteNeedsItsHelpers) {
  const ReadinessResult NO_SUDO = check("bpftrace", ctx({{"BENCH_SUDO", "1"}}));
  EXPECT_EQ(NO_SUDO.cause, ReadinessCause::MISSING_HELPER);
  EXPECT_EQ(NO_SUDO.report.message.rfind("missing helper: sudo is not on PATH; BENCH_SUDO=1 runs "
                                         "bpftrace through sudo -n",
                                         0),
            0U)
      << NO_SUDO.report.message;
  EXPECT_EQ(NO_SUDO.report.hint, "Install sudo, or unset BENCH_SUDO and run as root.");
  dir_.install("fake_sudo.sh", "sudo");
  const ReadinessResult NO_KILL = check("bpftrace", ctx({{"BENCH_SUDO", "1"}}));
  EXPECT_EQ(NO_KILL.cause, ReadinessCause::MISSING_HELPER);
  EXPECT_EQ(NO_KILL.report.message.rfind("missing helper: kill is not on PATH", 0), 0U)
      << NO_KILL.report.message;
  EXPECT_EQ(NO_KILL.report.hint, "Install kill, or unset BENCH_SUDO and run as root.");
  EXPECT_TRUE(dir_.logLines("bpftrace").empty()) << "nothing runs before the route is complete";
}

/**
 * @test PERF_BPF is read with the grammar of every boolean setting: yes or On
 * turn tracing on without --profile bpftrace, off leaves it off, and any other
 * value is a configuration error that launches nothing.
 */
TEST_F(BpfCheckTest, BpftracePerfBpfIsABooleanSetting) {
  for (const auto& [VALUE, ON] :
       std::map<std::string, bool>{{"yes", true}, {"On", true}, {"off", false}}) {
    const ReadinessResult R = check("bpftrace", ctx({{"PERF_BPF", VALUE}}));
    ASSERT_TRUE(R.collectionReady()) << "PERF_BPF='" << VALUE << "': " << R.report.message;
    const auto PLAN = std::dynamic_pointer_cast<const BpftracePlan>(R.plan);
    ASSERT_NE(PLAN, nullptr);
    EXPECT_EQ(PLAN->envEnabled, ON) << "PERF_BPF='" << VALUE << "'";
  }
  const std::string LOG = dir_.log();
  const ReadinessResult INVALID = check("bpftrace", ctx({{"PERF_BPF", "maybe"}}));
  EXPECT_EQ(INVALID.cause, ReadinessCause::CONFIGURATION);
  EXPECT_EQ(INVALID.report.message, "configuration: PERF_BPF='maybe' is not a boolean");
  EXPECT_EQ(INVALID.report.hint,
            "Use 1, true, yes or on to trace with bpftrace without --profile bpftrace; 0, false, "
            "no, off or an empty value to trace only with it.");
  EXPECT_EQ(dir_.log(), LOG) << "a configuration error must launch nothing";
}

/** @test An invalid setting is a configuration error and launches nothing. */
TEST_F(BpfCheckTest, BpftraceInvalidSettingLaunchesNothing) {
  installSudoAndKill();
  for (const auto& [KEY, VALUE] : std::map<std::string, std::string>{
           {"BENCH_SUDO", "maybe"}, {"PERF_BPF_SUDO", "sometimes"}}) {
    const ReadinessResult R = check("bpftrace", ctx({{KEY, VALUE}}));
    EXPECT_EQ(R.cause, ReadinessCause::CONFIGURATION);
    EXPECT_EQ(R.report.message, "configuration: " + KEY + "='" + VALUE + "' is not a boolean");
    EXPECT_EQ(R.report.hint, "Use 1, true, yes or on to run the probe tool with sudo -n; 0, false, "
                             "no, off or an empty value to run it as the current user.");
  }
  EXPECT_EQ(dir_.log(), "") << "a configuration error must launch nothing";
}

/** @test The deprecated alias still selects the route, with a warning saying so. */
TEST_F(BpfCheckTest, BpftraceLegacyAliasWarns) {
  installSudoAndKill();
  const ReadinessResult ON = check("bpftrace", ctx({{"PERF_BPF_SUDO", "1"}}));
  EXPECT_EQ(ON.report.status, EnvReport::Status::Warning);
  EXPECT_NE(ON.report.message.find("through sudo -n (PERF_BPF_SUDO=1 (deprecated alias))"),
            std::string::npos)
      << ON.report.message;
  EXPECT_NE(ON.report.message.find("PERF_BPF_SUDO is deprecated; set BENCH_SUDO instead. "
                                   "PERF_BPF_SUDO=1 selects: the probe tool runs with sudo -n."),
            std::string::npos)
      << ON.report.message;
  EXPECT_FALSE(dir_.logLines("sudo ").empty());
}

/** @test Conflicting settings name the winner; equal ones are silent. */
TEST_F(BpfCheckTest, BpftraceConflictNamesWinner) {
  installSudoAndKill();
  const ReadinessResult CONFLICT =
      check("bpftrace", ctx({{"BENCH_SUDO", "1"}, {"PERF_BPF_SUDO", "0"}}));
  EXPECT_EQ(CONFLICT.report.status, EnvReport::Status::Warning);
  EXPECT_NE(CONFLICT.report.message.find(
                "BENCH_SUDO=1 and PERF_BPF_SUDO=0 disagree; BENCH_SUDO wins (the probe tool runs "
                "with sudo -n). PERF_BPF_SUDO is deprecated: remove it."),
            std::string::npos)
      << CONFLICT.report.message;
  const ReadinessResult EQUAL =
      check("bpftrace", ctx({{"BENCH_SUDO", "1"}, {"PERF_BPF_SUDO", "yes"}}));
  EXPECT_EQ(EQUAL.report.status, EnvReport::Status::Ok) << EQUAL.report.message;
}

/** @test Root never calls sudo, and an opt-in is noted as unneeded. */
TEST_F(BpfCheckTest, BpftraceRootNeverCallsSudo) {
  installSudoAndKill();
  const ReadinessResult R = check("bpftrace", ctx({{"BENCH_SUDO", "1"}}, 0));
  EXPECT_EQ(R.report.status, EnvReport::Status::Ok) << R.report.message;
  EXPECT_NE(R.report.message.find(" as root and stopped on SIGINT (probe with " + bpftrace_ +
                                  "); running as root; BENCH_SUDO not needed; not checked: the "
                                  "run's capture"),
            std::string::npos)
      << R.report.message;
  EXPECT_TRUE(dir_.logLines("sudo").empty()) << dir_.log();
}

/** @test bpftrace's own attach errors keep their cause. */
TEST_F(BpfCheckTest, BpftraceAttachErrorsKeepTheirCause) {
  const ReadinessResult UNSUPPORTED =
      check("bpftrace", ctx({{"FAKE_BPFTRACE_MODE", "unsupported"}}));
  EXPECT_EQ(UNSUPPORTED.cause, ReadinessCause::UNSUPPORTED);
  EXPECT_EQ(UNSUPPORTED.report.message, "unsupported: script 'probe_script': stdin:1:1-36: ERROR: "
                                        "tracepoint not found: syscalls:sys_enter_write");
  EXPECT_EQ(UNSUPPORTED.report.hint, UNSUPPORTED_PROBE_HINT);
  const ReadinessResult BROKEN = check("bpftrace", ctx({{"FAKE_BPFTRACE_MODE", "broken"}}));
  EXPECT_EQ(BROKEN.cause, ReadinessCause::UNUSABLE);
  EXPECT_EQ(BROKEN.report.message, "unusable: script 'probe_script' did not stay attached: fake "
                                   "bpftrace: the program could not be loaded");
}

/**
 * @test A probe still compiling when the grace ends (a busy machine) is not
 * stopped before it has attached or ended: one that then fails with
 * bpftrace's error reads as the same failure at its start, whether SIGINT
 * would have ended it (bpftrace sets its handler only once it has compiled)
 * or it takes no SIGINT (ignored by its parent, as in a background job).
 */
TEST_F(BpfCheckTest, BpftraceFailureWhileStartingReadsAsAtTheStart) {
  const ReadinessResult AT_START = check("bpftrace", ctx({{"FAKE_BPFTRACE_MODE", "unsupported"}}));
  ASSERT_EQ(AT_START.cause, ReadinessCause::UNSUPPORTED) << AT_START.report.message;
  for (const char* INT : {"", "ignore"}) {
    const ReadinessResult LATE =
        check("bpftrace", ctx({{"FAKE_BPFTRACE_MODE", "late-unsupported"}, {"FAKE_INT", INT}}));
    EXPECT_EQ(LATE.report.status, EnvReport::Status::Error)
        << "FAKE_INT=" << INT << ": " << LATE.report.message;
    EXPECT_EQ(LATE.cause, AT_START.cause) << "FAKE_INT=" << INT;
    EXPECT_EQ(LATE.report.message, AT_START.report.message) << "FAKE_INT=" << INT;
    EXPECT_EQ(LATE.report.hint, AT_START.report.hint) << "FAKE_INT=" << INT;
  }
}

/**
 * @test A probe that attached, then fails with bpftrace's error when stopped,
 * reads as that failure at its start: its exit status and stderr decide, not
 * the signal it ended after.
 */
TEST_F(BpfCheckTest, BpftraceErrorAfterTheStopReadsAsAtTheStart) {
  const ReadinessResult AT_START = check("bpftrace", ctx({{"FAKE_BPFTRACE_MODE", "unsupported"}}));
  const ReadinessResult AFTER_STOP = check("bpftrace", ctx({{"FAKE_BPFTRACE_MODE", "int-error"}}));
  EXPECT_EQ(AFTER_STOP.report.status, EnvReport::Status::Error) << AFTER_STOP.report.message;
  EXPECT_EQ(AFTER_STOP.cause, AT_START.cause);
  EXPECT_EQ(AFTER_STOP.report.message, AT_START.report.message);
  EXPECT_EQ(AFTER_STOP.report.hint, AT_START.report.hint);
}

/** @test A probe that ends after SIGINT with another status and nothing on stderr is not ready */
TEST_F(BpfCheckTest, BpftraceSilentFailureAfterTheStopIsNotReady) {
  const ReadinessResult R = check("bpftrace", ctx({{"FAKE_BPFTRACE_MODE", "silent-status"}}));
  EXPECT_EQ(R.report.status, EnvReport::Status::Error) << R.report.message;
  EXPECT_EQ(R.cause, ReadinessCause::UNUSABLE);
  EXPECT_EQ(R.report.message,
            "unusable: script 'probe_script': the probe tracer exited with status 3 after SIGINT, "
            "with nothing on its stderr; a tracer stopped by SIGINT exits with status 0");
  EXPECT_EQ(R.report.hint, "Run the script by hand with " + bpftrace_ + " to see why.");
}

/** @test A probe that ends on SIGINT as bpftrace does, status 0 and nothing on stderr, is ready */
TEST_F(BpfCheckTest, BpftraceCleanStopIsReady) {
  const ReadinessResult R = check("bpftrace", ctx());
  EXPECT_EQ(R.report.status, EnvReport::Status::Ok) << R.report.message;
  EXPECT_EQ(R.cause, ReadinessCause::READY);
}

/**
 * @test A probe whose exit status this process could not read shows nothing
 * of how it ended. With SIGCHLD ignored, or with SA_NOCLDWAIT, the system
 * discards the probe tracer's status: a probe that stops cleanly and one that
 * fails at the stop with bpftrace's error alike leave the check unverified,
 * saying why the tracer's end could not be observed, quoting the error output
 * it has, and warning that a run's captures will not count as complete
 * either. With SIGCHLD at its default action the two are ready and refused
 * (BpftraceCleanStopIsReady, BpftraceErrorAfterTheStopReadsAsAtTheStart).
 */
TEST_F(BpfCheckTest, BpftraceProbeWithoutItsStatusIsUnverified) {
  using Policy = ChildReaping::Policy;
  const std::vector<std::pair<Policy, std::string>> POLICIES{
      {Policy::IGNORED,
       "this process ignores SIGCHLD, so the system discards its children's exit statuses"},
      {Policy::NO_CHILD_WAIT, "this process sets SA_NOCLDWAIT for SIGCHLD, so the system "
                              "discards its children's exit statuses"}};
  for (const auto& [POLICY, WHY] : POLICIES) {
    for (const std::string MODE : {"ok", "int-error"}) {
      ReadinessResult r;
      {
        const ChildReaping REAPING(POLICY);
        ASSERT_TRUE(REAPING.ok());
        r = check("bpftrace", ctx({{"FAKE_BPFTRACE_MODE", MODE}}));
      }
      const std::string SAYS = MODE == "ok" ? ""
                                            : "; its error output says: stdin:1:1-36: ERROR: "
                                              "tracepoint not found: syscalls:sys_enter_write";
      EXPECT_EQ(r.cause, ReadinessCause::UNVERIFIED) << MODE << ": " << r.report.message;
      EXPECT_TRUE(r.collectionReady()) << MODE;
      EXPECT_EQ(r.report.message,
                "unverified: script 'probe_script': the probe tracer's end could not be "
                "observed: " +
                    WHY + SAYS +
                    "; a run here cannot observe its tracer's end either, so its captures will "
                    "not count as complete")
          << MODE;
      EXPECT_EQ(r.report.hint,
                "Leave SIGCHLD at its default action, without SA_NOCLDWAIT, and wait only for "
                "this program's own children while the profiler runs, so the tracer's end can "
                "be read.")
          << MODE;
    }
  }
  for (const pid_t PID : tracerPids(dir_)) {
    EXPECT_TRUE(exited(PID)) << "tracer " << PID << " outlived the check";
    endIfLeft(PID);
  }
}

/**
 * @test A good probe that takes past the grace to attach (a busy machine) is
 * stopped only once it prints its attach line, and is ready.
 */
TEST_F(BpfCheckTest, BpftraceSlowAttachIsStoppedOnceAttached) {
  const Watched W =
      checkWatched("bpftrace", ctx({{"FAKE_BPFTRACE_MODE", "slow-attach"}, {"FAKE_ATTACH_S", "2"}}),
                   std::chrono::seconds(30));
  ASSERT_TRUE(W.returned) << "the check did not return within 30 s";
  EXPECT_EQ(W.result.report.status, EnvReport::Status::Ok) << W.result.report.message;
  EXPECT_EQ(W.result.cause, ReadinessCause::READY);
  EXPECT_GE(W.elapsed, std::chrono::milliseconds(2000)) << "stopped before its attach line";
  for (const pid_t PID : tracerPids(dir_)) {
    EXPECT_TRUE(exited(PID)) << "tracer " << PID << " outlived the check";
    endIfLeft(PID);
  }
}

/**
 * @test A script that ends itself, status 0, before the check stops its copy
 * is refused, and the row says what happened: how soon the tracer ended, that
 * the check had not stopped it yet, and how to make the script run long
 * enough. It reads so whether the end comes within the grace or while the
 * check waits for the attach.
 */
TEST_F(BpfCheckTest, BpftraceScriptEndingItselfSoonIsRefused) {
  const std::regex MESSAGE(
      "unusable: script 'probe_script': the probe tracer ended by itself with status 0 after "
      "([0-9]+) ms, before the check stopped it: the check stops a probe once it has attached, "
      "1000 ms after its start at the earliest, and a script that ends itself sooner cannot be "
      "checked");
  // The stand-in ends 0.05 s after its start (within the grace, however busy
  // the machine), or 1.6 s after it (while the check waits for the attach).
  // The time named is when the check saw the end: not before it, and not
  // past the attach bound, after which the check would have stopped it.
  struct Case {
    const char* afterS;
    long long fromMs;
  };
  for (const Case& c : {Case{"0.05", 50}, Case{"1.6", 1600}}) {
    const ReadinessResult R = check(
        "bpftrace", ctx({{"FAKE_BPFTRACE_MODE", "end-early"}, {"FAKE_END_AFTER_S", c.afterS}}));
    EXPECT_EQ(R.cause, ReadinessCause::UNUSABLE) << c.afterS << " s: " << R.report.message;
    std::smatch match;
    ASSERT_TRUE(std::regex_match(R.report.message, match, MESSAGE))
        << c.afterS << " s: " << R.report.message;
    const long long MS = std::stoll(match[1].str());
    EXPECT_GE(MS, c.fromMs) << c.afterS << " s";
    EXPECT_LE(MS, 5100) << c.afterS << " s";
    EXPECT_EQ(R.report.hint,
              "Make the script run longer: end it only on the traced process's exit "
              "(sched_process_exit filtered on tid == {{PID}}), as the bundled scripts do; the "
              "backend stops it when the measured repeats end.")
        << c.afterS << " s";
  }
}

/**
 * @test A probe that has not attached by the bound is stopped and reported
 * unverified: not ready, since the check did not see it attach, and not
 * refused, since only the run can show whether it does.
 */
TEST_F(BpfCheckTest, BpftraceProbeStillStartingIsUnverified) {
  const Watched W = checkWatched(
      "bpftrace", ctx({{"FAKE_BPFTRACE_MODE", "slow-attach"}, {"FAKE_ATTACH_S", "30"}}),
      std::chrono::seconds(30));
  ASSERT_TRUE(W.returned) << "the check did not return within 30 s";
  EXPECT_EQ(W.result.cause, ReadinessCause::UNVERIFIED) << W.result.report.message;
  EXPECT_TRUE(W.result.collectionReady());
  EXPECT_EQ(W.result.report.message,
            "unverified: script 'probe_script': the probe tracer had not attached 5000 ms after "
            "its start, and the check stopped it; only the run can show whether it attaches");
  EXPECT_EQ(W.result.report.hint,
            "bpftrace starts slowly on a busy machine: check again when it is idle.");
  EXPECT_GE(W.elapsed, std::chrono::milliseconds(5000));
  EXPECT_LT(W.elapsed, std::chrono::milliseconds(5000 + 4000));
  for (const pid_t PID : tracerPids(dir_)) {
    EXPECT_TRUE(exited(PID)) << "tracer " << PID << " outlived the check";
    endIfLeft(PID);
  }
}

/** @test A missing, non-executable or broken bpftrace, or a missing script, is an error. */
TEST_F(BpfCheckTest, BpftraceToolAndScriptProblems) {
  const ReadinessResult BROKEN = check("bpftrace", ctx({{"FAKE_BPFTRACE_MODE", "version-fails"}}));
  EXPECT_EQ(BROKEN.cause, ReadinessCause::UNUSABLE);
  EXPECT_EQ(
      BROKEN.report.message.rfind("unusable: " + bpftrace_ + " --version: exit status 127: ", 0),
      0U)
      << BROKEN.report.message;

  const ReadinessResult NO_SCRIPT =
      ProfilerRegistry::instance().checkRequest(requestFor("bpftrace", {"absent_script"}), ctx());
  EXPECT_EQ(NO_SCRIPT.cause, ReadinessCause::MISSING);
  EXPECT_EQ(NO_SCRIPT.report.message, "missing: bpftrace script 'absent_script' not found at " +
                                          dir_.path() + "/scripts/absent_script.bt");

  dir_.install("fake_bpftrace.sh", "bpftrace", 0644);
  const ReadinessResult PLAIN = check("bpftrace", ctx());
  EXPECT_EQ(PLAIN.cause, ReadinessCause::UNUSABLE);
  EXPECT_EQ(PLAIN.report.message, "unusable: " + bpftrace_ + " is not an executable file");

  FakeToolDir empty;
  const ReadinessResult MISSING = ProfilerRegistry::instance().checkRequest(
      requestFor("bpftrace", {"probe_script"}), empty.context());
  EXPECT_EQ(MISSING.cause, ReadinessCause::MISSING);
  EXPECT_EQ(MISSING.report.message, "missing: bpftrace not found on PATH");
}

/**
 * @test Without PERF_BPF_SCRIPTS, or with it empty, a bundled script name
 * resolves in the source tree's bpf directory by absolute path, and a
 * request without --bpf selects write_latency and fsync_latency there, in
 * that order.
 */
TEST_F(BpfCheckTest, BpftraceBundledScriptsFromAnyDirectory) {
  const std::string BUNDLED_DIR = VERNIER_BUNDLED_BPF_DIR;
  const std::string BUNDLED = BUNDLED_DIR + "/write_latency.bt";
  for (const std::map<std::string, std::string>& extra :
       {std::map<std::string, std::string>{},
        std::map<std::string, std::string>{{"PERF_BPF_SCRIPTS", ""}}}) {
    const ReadinessResult R = ProfilerRegistry::instance().checkRequest(
        requestFor("bpftrace", {"write_latency"}), dir_.context(extra));
    ASSERT_EQ(R.cause, ReadinessCause::READY) << R.report.message;
    const auto PLAN = std::dynamic_pointer_cast<const BpftracePlan>(R.plan);
    ASSERT_NE(PLAN, nullptr);
    ASSERT_EQ(PLAN->scriptPaths.size(), 1U);
    EXPECT_TRUE(std::filesystem::path(PLAN->scriptPaths[0]).is_absolute()) << PLAN->scriptPaths[0];
    EXPECT_EQ(PLAN->scriptPaths[0], BUNDLED);

    const ReadinessResult DEFAULT =
        ProfilerRegistry::instance().checkRequest(requestFor("bpftrace"), dir_.context(extra));
    ASSERT_EQ(DEFAULT.cause, ReadinessCause::READY) << DEFAULT.report.message;
    const auto DEFAULT_PLAN = std::dynamic_pointer_cast<const BpftracePlan>(DEFAULT.plan);
    ASSERT_NE(DEFAULT_PLAN, nullptr);
    EXPECT_EQ(DEFAULT_PLAN->scripts, (std::vector<std::string>{"write_latency", "fsync_latency"}));
    EXPECT_EQ(DEFAULT_PLAN->scriptPaths,
              (std::vector<std::string>{BUNDLED_DIR + "/write_latency.bt",
                                        BUNDLED_DIR + "/fsync_latency.bt"}));
  }
}

/**
 * @test PERF_BPF_FMT=JSON is json, as is any case of it: the plan carries
 * json, the run's tracer gets -f json, and the report is <name>.out.json
 */
TEST_F(BpfCheckTest, BpftraceJsonFormatInAnyCase) {
  const ReadinessResult R = check("bpftrace", ctx({{"PERF_BPF_FMT", "JSON"}}));
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  const auto PLAN = std::dynamic_pointer_cast<const BpftracePlan>(R.plan);
  ASSERT_NE(PLAN, nullptr);
  EXPECT_EQ(PLAN->format, "json");
  const BpftraceRun RUN = runPlannedBpftrace(R, "Bpf.Json");
  ASSERT_TRUE(RUN.outcome.has_value()) << RUN.err;
  EXPECT_EQ(RUN.outcome->cause, ReadinessCause::READY) << RUN.outcome->report.message;
  const std::string FOLDER = captures() + "/Bpf.Json.bpf/";
  EXPECT_EQ(
      dir_.logLines("bpftrace -q -B none -f json " + FOLDER + "probe_script.tmp.bt pid=").size(),
      1U)
      << dir_.log();
  EXPECT_TRUE(std::filesystem::is_regular_file(FOLDER + "probe_script.out.json"));
  EXPECT_FALSE(std::filesystem::exists(FOLDER + "probe_script.out.JSON"));
}

/**
 * @test A real report is the script's own data. bpftrace 0.14.0's report of
 * demo 09's traced check on a laptop (its maps, after the capture window's
 * two lines), whose histogram's name ends with a space, is what the fake
 * prints at the stop: the capture is ready, and its output holds the report
 * as printed.
 */
TEST_F(BpfCheckTest, BpftraceRealReportIsItsData) {
  const std::string REPORT =
      "\n\n\n\n"
      "@write_latency_us: \n"
      "[0]                39988 |@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@|\n"
      "[1]                    1 |                                                    |\n"
      "[2, 4)                 1 |                                                    |\n"
      "[4, 8)                 6 |                                                    |\n"
      "[8, 16)                4 |                                                    |\n"
      "\n";
  const std::string MAPS = dir_.writeFile("laptop_report.txt", REPORT);
  const ReadinessResult R = check("bpftrace", ctx());
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  const BpftraceRun RUN = runPlannedBpftrace(R, "Bpf.RealReport", {{"FAKE_BPFTRACE_OUTPUT", MAPS}});
  ASSERT_TRUE(RUN.outcome.has_value()) << RUN.err;
  EXPECT_EQ(RUN.outcome->cause, ReadinessCause::READY) << RUN.outcome->report.message;
  EXPECT_EQ(RUN.outcome->report.message.rfind("script 'probe_script' captured "
                                              "the measured repeats: ",
                                              0),
            0U)
      << RUN.outcome->report.message;
  const std::string OUTPUT = fileText(captures() + "/Bpf.RealReport.bpf/probe_script.out.text");
  EXPECT_NE(OUTPUT.find("disarmed " + std::to_string(::getpid()) + " "), std::string::npos)
      << OUTPUT;
  EXPECT_NE(OUTPUT.find(REPORT), std::string::npos) << OUTPUT;
}

/**
 * @test A script named by path keeps its .bt suffix, a bare name may carry
 * one, and a name without one gets it, in either form.
 */
TEST_F(BpfCheckTest, BpftraceScriptWithOrWithoutSuffix) {
  const std::string WITHOUT_SUFFIX = dir_.path() + "/scripts/probe_script";
  for (const std::string& name :
       {script_, WITHOUT_SUFFIX, std::string{"probe_script.bt"}, std::string{"probe_script"}}) {
    const ReadinessResult R =
        ProfilerRegistry::instance().checkRequest(requestFor("bpftrace", {name}), ctx());
    ASSERT_EQ(R.cause, ReadinessCause::READY) << name << ": " << R.report.message;
    const auto PLAN = std::dynamic_pointer_cast<const BpftracePlan>(R.plan);
    ASSERT_NE(PLAN, nullptr);
    EXPECT_EQ(PLAN->scriptPaths.at(0), script_) << name;
  }
}

/** @test A relative name with a '/' is a path from the working directory, not the scripts one */
TEST_F(BpfCheckTest, BpftraceRelativeScriptPathFromWorkingDirectory) {
  const std::string RELATIVE = std::filesystem::relative(script_).string();
  ASSERT_NE(RELATIVE.find('/'), std::string::npos) << RELATIVE;
  const ReadinessResult R =
      ProfilerRegistry::instance().checkRequest(requestFor("bpftrace", {RELATIVE}), ctx());
  ASSERT_EQ(R.cause, ReadinessCause::READY) << R.report.message;
  const auto PLAN = std::dynamic_pointer_cast<const BpftracePlan>(R.plan);
  ASSERT_NE(PLAN, nullptr);
  EXPECT_EQ(PLAN->scriptPaths.at(0), RELATIVE);
  EXPECT_TRUE(std::filesystem::equivalent(PLAN->scriptPaths.at(0), script_));
}

/** @test A missing script's hint states the lookup rule with the directory in effect */
TEST_F(BpfCheckTest, BpftraceMissingScriptHintNamesTheRule) {
  const ReadinessResult R =
      ProfilerRegistry::instance().checkRequest(requestFor("bpftrace", {"absent_script"}), ctx());
  EXPECT_EQ(R.cause, ReadinessCause::MISSING);
  EXPECT_EQ(R.report.hint, "--bpf takes a script name, looked up as <name>.bt in " + dir_.path() +
                               "/scripts (set by --bpf-scripts DIR or PERF_BPF_SCRIPTS), or a "
                               "path to a script file, with or without .bt.");
}

/** @test A script gone by the time the run starts is reported without advice on its suffix */
TEST_F(BpfCheckTest, BpftraceVanishedScriptReportedPlainly) {
  const ReadinessResult R = check("bpftrace", ctx());
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  ASSERT_TRUE(std::filesystem::remove(script_));
  const std::string ERR = runPlanned("bpftrace", R, "Bpf.Vanished");
  EXPECT_NE(ERR.find("[bpftrace] cannot read script 'probe_script' at " + script_ +
                     ": No such file or directory"),
            std::string::npos)
      << ERR;
  EXPECT_EQ(ERR.find("--bpf-scripts <dir>"), std::string::npos) << ERR;
  EXPECT_EQ(ERR.find("script.bt>"), std::string::npos) << ERR;
  EXPECT_TRUE(dir_.logLines("bpftrace -q ").size() <= 1U) << "only the check's probe ran:\n"
                                                          << dir_.log();
}

/**
 * @test A script given by path, with or without .bt, writes its copy and
 * output into the capture folder under its file's stem, and nothing beside it.
 */
TEST_F(BpfCheckTest, BpftraceRunFilesLandInTheCaptureFolder) {
  const std::string WITHOUT_SUFFIX = dir_.path() + "/scripts/probe_script";
  int run = 0;
  for (const std::string& name : {WITHOUT_SUFFIX, script_}) {
    const ReadinessResult R =
        ProfilerRegistry::instance().checkRequest(requestFor("bpftrace", {name}), ctx());
    ASSERT_TRUE(R.collectionReady()) << name << ": " << R.report.message;
    const std::string TEST_NAME = "Bpf.ByPath" + std::to_string(run++);
    (void)runPlanned("bpftrace", R, TEST_NAME);
    const std::string FOLDER = captures() + "/" + TEST_NAME + ".bpf";
    for (const char* file :
         {"probe_script.tmp.bt", "probe_script.out.text", "probe_script.err.txt"}) {
      EXPECT_TRUE(std::filesystem::is_regular_file(FOLDER + "/" + file))
          << name << ": no " << FOLDER << "/" << file;
    }
    std::vector<std::string> beside;
    for (const auto& entry : std::filesystem::directory_iterator(dir_.path() + "/scripts")) {
      beside.push_back(entry.path().filename().string());
    }
    EXPECT_EQ(beside, std::vector<std::string>{"probe_script.bt"}) << name;
  }
}

/** @test Two selected scripts with one file stem are refused before anything launches */
TEST_F(BpfCheckTest, BpftraceScriptsSharingAStemRefused) {
  dir_.makeDirectory("other");
  const std::string OTHER =
      dir_.writeFile("other/probe_script.bt",
                     "tracepoint:sched:sched_switch /pid == {{PID}}/ { @d = count(); }\n");
  for (const std::vector<std::string>& scripts :
       {std::vector<std::string>{"probe_script", "probe_script"},
        std::vector<std::string>{"probe_script", OTHER}}) {
    const ReadinessResult R =
        ProfilerRegistry::instance().checkRequest(requestFor("bpftrace", scripts), ctx());
    EXPECT_EQ(R.cause, ReadinessCause::CONFIGURATION) << R.report.message;
    EXPECT_FALSE(R.collectionReady());
    EXPECT_EQ(R.report.message, "configuration: bpftrace scripts 'probe_script' and '" +
                                    scripts[1] +
                                    "' would both write the capture folder's probe_script.tmp.bt, "
                                    "probe_script.out.text and probe_script.err.txt");
    EXPECT_EQ(R.report.hint, "Select each script once, and give scripts from different "
                             "directories different file names.");
  }
  EXPECT_TRUE(tracerPids(dir_).empty()) << "no tracer may start:\n" << dir_.log();
}

/**
 * @test A capture whose tracer acknowledged the arm and the stop with this
 * process's ids, stopped on SIGINT and left its output is READY
 */
TEST_F(BpfCheckTest, BpftraceCaptureOutcomeReadyAfterAFlushedStop) {
  const ReadinessResult R = check("bpftrace", ctx());
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  const BpftraceRun RUN = runPlannedBpftrace(R, "Bpf.Flushed");
  ASSERT_TRUE(RUN.outcome.has_value()) << RUN.err;
  EXPECT_EQ(RUN.outcome->cause, ReadinessCause::READY) << RUN.outcome->report.message;
  EXPECT_EQ(RUN.outcome->report.message,
            "script 'probe_script' captured the measured repeats: its tracer acknowledged their "
            "start and their end for pid " +
                std::to_string(::getpid()) + " and flushed its output");
  EXPECT_EQ(RUN.err.find("[bpftrace]"), std::string::npos) << RUN.err;
}

/**
 * @test A tracer that ends by itself while the measured repeats go on is
 * reported, and its capture is incomplete.
 */
TEST_F(BpfCheckTest, BpftraceTracerEndingItselfIsReported) {
  dir_.writeFile("scripts/self_exit.bt", "tracepoint:sched:sched_switch /pid == {{PID}}/ "
                                         "{ @c = count(); }\ninterval:s:3 { exit(); }\n");
  const ReadinessResult R =
      ProfilerRegistry::instance().checkRequest(requestFor("bpftrace", {"self_exit"}), ctx());
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  const BpftraceRun RUN = runPlannedBpftrace(R, "Bpf.SelfExit", {}, true);
  const std::string LINE = "script 'self_exit' ended by itself before the measured repeats "
                           "finished; its output covers only the part before it ended";
  EXPECT_NE(RUN.err.find("[bpftrace] " + LINE), std::string::npos) << RUN.err;
  ASSERT_TRUE(RUN.outcome.has_value()) << RUN.err;
  EXPECT_EQ(RUN.outcome->cause, ReadinessCause::UNUSABLE);
  EXPECT_EQ(RUN.outcome->report.message, "unusable: " + LINE);
  EXPECT_EQ(RUN.outcome->report.hint.rfind("End the script only on the traced process's exit", 0),
            0U)
      << RUN.outcome->report.hint;
}

/** @test A tracer the route refuses at the run's start is an incomplete capture, with the reason */
TEST_F(BpfCheckTest, BpftraceTracerRefusedAtStartIsAFailedCapture) {
  installSudoAndKill();
  const std::map<std::string, std::string> POLICY{{"BENCH_SUDO", "1"},
                                                  {"FAKE_SUDO_DENY", ".tmp.bt"}};
  const ReadinessResult R = check("bpftrace", ctx(POLICY));
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  const BpftraceRun RUN = runPlannedBpftrace(R, "Bpf.RefusedRun", POLICY);
  ASSERT_TRUE(RUN.outcome.has_value()) << RUN.err;
  EXPECT_EQ(RUN.outcome->cause, ReadinessCause::DENIED);
  const std::string RUN_COPY = captures() + "/Bpf.RefusedRun.bpf/probe_script.tmp.bt";
  EXPECT_EQ(RUN.outcome->report.message, "denied: sudo -n refused " + bpftrace_ + " -q -B none " +
                                             RUN_COPY + ": sudo: a password is required");
}

/**
 * @test A tracer killed at the stop fails its capture, said as
 * the stop saw it: it had not ended after SIGINT (the SIGTERM sudo refused
 * is not among the signals it outlived), and its output did not grow. So
 * does one that prints its maps and exits with status 0 while sudo refuses
 * it SIGKILL, the refusal printed.
 */
TEST_F(BpfCheckTest, BpftraceKilledTracerIsAFailedCapture) {
  installSudoAndKill();
  const std::map<std::string, std::string> POLICY{{"BENCH_SUDO", "1"},
                                                  {"FAKE_BPFTRACE_MODE", "ignore-int-run"},
                                                  {"FAKE_SUDO_DENY", "kill -15"}};
  const ReadinessResult R = check("bpftrace", ctx(POLICY));
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  const BpftraceRun RUN = runPlannedBpftrace(R, "Bpf.Killed", POLICY);
  ASSERT_TRUE(RUN.outcome.has_value()) << RUN.err;
  EXPECT_EQ(RUN.outcome->cause, ReadinessCause::UNUSABLE);
  EXPECT_EQ(RUN.outcome->report.message,
            "unusable: script 'probe_script': the tracer had not ended after SIGINT and was "
            "killed; its output may be incomplete, and did not grow during the stop");

  ReadinessResult refused = check("bpftrace", ctx({{"BENCH_SUDO", "1"}}));
  ASSERT_TRUE(refused.collectionReady()) << refused.report.message;
  auto plan =
      std::make_shared<BpftracePlan>(*std::dynamic_pointer_cast<const BpftracePlan>(refused.plan));
  plan->context = std::make_shared<const ReadinessContext>(
      ctx({{"BENCH_SUDO", "1"}, {"FAKE_SUDO_DENY", "kill -"}, {"FAKE_SUDO_DENY_LATE", "1"}}));
  refused.plan = plan;
  const BpftraceRun ENDED =
      runPlannedBpftrace(refused, "Bpf.EndedMeanwhile", {{"BENCH_SUDO", "1"}});
  ASSERT_TRUE(ENDED.outcome.has_value()) << ENDED.err;
  EXPECT_EQ(ENDED.outcome->report.message,
            "unusable: script 'probe_script': the tracer exited with status 0 after SIGKILL was "
            "tried; its output may be incomplete, and grew during the stop");
  EXPECT_NE(
      ENDED.err.find("[bpftrace] script 'probe_script': could not deliver SIGKILL to tracer "),
      std::string::npos)
      << ENDED.err;
  for (const pid_t PID : tracerPids(dir_)) {
    EXPECT_TRUE(exited(PID)) << "tracer " << PID << " outlived the run";
    endIfLeft(PID);
  }
}

/**
 * @test A capture is complete only when its tracer ends the stop as bpftrace
 * does once it has printed its maps, with status 0, whatever it acknowledged
 * and printed before: a tracer that acknowledges both ends and prints its
 * data, then exits 42 with an error at the stop; one that exits 3 at the stop
 * and says nothing; and one that has not ended after SIGINT and dies of the
 * SIGTERM that follows each fail the capture, which names how the tracer
 * ended, as the stop saw it, and keeps
 * its files. Beside them a clean stop is READY, one that prints a warning on
 * stderr and still exits 0 too, and a report of only the window's lines is
 * the caveat it was.
 */
TEST_F(BpfCheckTest, BpftraceCaptureIsCompleteOnlyWhenItsTracerExitsCleanly) {
  const ReadinessResult R = check("bpftrace", ctx());
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  const std::string PID = std::to_string(::getpid());
  const std::string CAPTURED = "its tracer acknowledged their start and their end for pid " + PID +
                               " and flushed its output";
  struct Case {
    std::string test;
    std::map<std::string, std::string> env;
    ReadinessCause cause;
    std::string message;
  };
  const std::vector<Case> CASES{
      {"Bpf.FlushError",
       {{"FAKE_WINDOW", "flush-error"}},
       ReadinessCause::UNUSABLE,
       "unusable: script 'probe_script': the tracer exited with status 42 after SIGINT: ERROR: "
       "failed to flush report; its output may be incomplete"},
      {"Bpf.SilentStatus",
       {{"FAKE_BPFTRACE_MODE", "silent-status"}},
       ReadinessCause::UNUSABLE,
       "unusable: script 'probe_script': the tracer exited with status 3 after SIGINT, with "
       "nothing on its stderr; its output may be incomplete"},
      {"Bpf.TermNotHandled",
       {{"FAKE_BPFTRACE_MODE", "ignore-int-run"}},
       ReadinessCause::UNUSABLE,
       "unusable: script 'probe_script': the tracer had not ended after SIGINT, then ended on "
       "signal " +
           std::to_string(SIGTERM) +
           " after SIGTERM, with nothing on its stderr; its output may be incomplete"},
      {"Bpf.CleanStop",
       {},
       ReadinessCause::READY,
       "script 'probe_script' captured the measured repeats: " + CAPTURED},
      {"Bpf.WarningAtTheStop",
       {{"FAKE_WINDOW", "stop-warning"}},
       ReadinessCause::READY,
       "script 'probe_script' captured the measured repeats: " + CAPTURED},
      {"Bpf.WindowLinesOnly",
       {{"FAKE_WINDOW", "marker-only"}},
       ReadinessCause::CAVEAT,
       "script 'probe_script' captured the measured repeats (" + CAPTURED +
           "), but printed no data of its own: its output holds only the capture window's lines"},
  };
  for (const Case& C : CASES) {
    const WindowRun RUN = runWindowed(R, C.test, C.env);
    ASSERT_TRUE(RUN.outcome.has_value()) << C.test << ": " << RUN.err;
    EXPECT_EQ(RUN.outcome->cause, C.cause) << C.test << ": " << RUN.outcome->report.message;
    EXPECT_EQ(RUN.outcome->report.message, C.message) << C.test;
    if (C.cause == ReadinessCause::UNUSABLE) {
      // An Error at the collection stage, as every failed capture is.
      EXPECT_EQ(RUN.outcome->report.status, EnvReport::Status::Error) << C.test;
      EXPECT_FALSE(RUN.outcome->collectionReady()) << C.test;
      EXPECT_EQ(RUN.outcome->report.hint,
                "bpftrace exits with status 0 once it has printed its maps; its error output is "
                "in " +
                    errorPath(C.test) + ".")
          << C.test;
      const std::string LINE = "[bpftrace] " + C.message.substr(std::string("unusable: ").size());
      EXPECT_NE(RUN.err.find(LINE + "\n"), std::string::npos) << C.test << ":\n" << RUN.err;
    } else if (C.cause == ReadinessCause::READY) {
      EXPECT_EQ(RUN.err.find("[bpftrace]"), std::string::npos) << C.test << ":\n" << RUN.err;
    }
    // The capture's files stay whatever its outcome: the copy, the report
    // with the window's two lines, the error output.
    EXPECT_FALSE(runCopy(C.test).empty()) << C.test;
    const std::string REPORT = fileText(reportPath(C.test));
    EXPECT_NE(REPORT.find("bpftrace armed " + PID + " "), std::string::npos) << C.test << ":\n"
                                                                             << REPORT;
    EXPECT_NE(REPORT.find("bpftrace disarmed " + PID + " "), std::string::npos) << C.test << ":\n"
                                                                                << REPORT;
    EXPECT_TRUE(std::filesystem::is_regular_file(errorPath(C.test))) << C.test;
  }
  // The failed flush kept the data it printed and its error; the warning
  // stays in the error output of the capture it did not fail.
  EXPECT_NE(fileText(reportPath("Bpf.FlushError")).find("@c: 1"), std::string::npos);
  EXPECT_NE(fileText(errorPath("Bpf.FlushError")).find("ERROR: failed to flush report"),
            std::string::npos);
  EXPECT_NE(fileText(errorPath("Bpf.WarningAtTheStop"))
                .find("WARNING: a warning at the stop, which still ends with status 0"),
            std::string::npos);
  for (const pid_t TRACER : tracerPids(dir_)) {
    EXPECT_TRUE(exited(TRACER)) << "tracer " << TRACER << " outlived the run";
    endIfLeft(TRACER);
  }
}

/**
 * @test A capture whose tracer's exit status this process could not read is
 * not complete. With SIGCHLD ignored, or with SA_NOCLDWAIT, as an application
 * may set them, the system discards the tracer's status: a tracer that
 * acknowledges both ends, prints its data, then exits 42 with an error at the
 * stop, and one that stops cleanly alike, fail the capture, which says the
 * tracer's end could not be observed and why, quotes its error output and
 * names the files kept. Beside them, with SIGCHLD at its default action, the
 * failing tracer is rejected and the clean one is READY, as before.
 */
TEST_F(BpfCheckTest, BpftraceCaptureWithoutItsTracersStatusIsNotComplete) {
  using Policy = ChildReaping::Policy;
  const ReadinessResult R = check("bpftrace", ctx());
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  const std::string PID = std::to_string(::getpid());
  const std::string FLUSH_ERROR =
      "unusable: script 'probe_script': the tracer exited with status 42 after SIGINT: ERROR: "
      "failed to flush report; its output may be incomplete";
  const std::string COMPLETE = "script 'probe_script' captured the measured repeats: its tracer "
                               "acknowledged their start and their end for pid " +
                               PID + " and flushed its output";
  const std::string IGNORED =
      "this process ignores SIGCHLD, so the system discards its children's exit statuses";
  const std::string NO_WAIT = "this process sets SA_NOCLDWAIT for SIGCHLD, so the system "
                              "discards its children's exit statuses";
  const auto UNOBSERVED = [](const std::string& why, bool error) {
    return "unusable: script 'probe_script': the tracer's end could not be observed: " + why +
           "; its output may be incomplete" +
           (error ? "; its error output says: ERROR: failed to flush report" : "");
  };
  struct Case {
    std::string test;
    Policy policy;
    std::string window;
    std::string message;
  };
  const std::vector<Case> CASES{
      {"Bpf.Reaped.FlushError", Policy::DEFAULT, "flush-error", FLUSH_ERROR},
      {"Bpf.Reaped.CleanStop", Policy::DEFAULT, "", COMPLETE},
      {"Bpf.Ignored.FlushError", Policy::IGNORED, "flush-error", UNOBSERVED(IGNORED, true)},
      {"Bpf.Ignored.CleanStop", Policy::IGNORED, "", UNOBSERVED(IGNORED, false)},
      {"Bpf.NoWait.FlushError", Policy::NO_CHILD_WAIT, "flush-error", UNOBSERVED(NO_WAIT, true)},
      {"Bpf.NoWait.CleanStop", Policy::NO_CHILD_WAIT, "", UNOBSERVED(NO_WAIT, false)},
  };
  for (const Case& C : CASES) {
    std::map<std::string, std::string> env;
    if (!C.window.empty()) {
      env["FAKE_WINDOW"] = C.window;
    }
    WindowRun run{};
    {
      const ChildReaping REAPING(C.policy);
      ASSERT_TRUE(REAPING.ok());
      run = runWindowed(R, C.test, env);
    }
    ASSERT_TRUE(run.outcome.has_value()) << C.test << ": " << run.err;
    EXPECT_EQ(run.outcome->report.message, C.message) << C.test;
    EXPECT_EQ(run.outcome->cause,
              C.message == COMPLETE ? ReadinessCause::READY : ReadinessCause::UNUSABLE)
        << C.test;
    if (C.policy != Policy::DEFAULT) {
      EXPECT_EQ(run.outcome->report.hint,
                "Leave SIGCHLD at its default action, without SA_NOCLDWAIT, and wait only for "
                "this program's own children while the profiler runs, so the tracer's end can "
                "be read; its output and error output are kept in " +
                    reportPath(C.test) + " and " + errorPath(C.test) + ".")
          << C.test;
      const std::string LINE = "[bpftrace] " + C.message.substr(std::string("unusable: ").size());
      EXPECT_NE(run.err.find(LINE + "\n"), std::string::npos) << C.test << ":\n" << run.err;
    }
    // The capture's files stay whatever its outcome.
    const std::string REPORT = fileText(reportPath(C.test));
    EXPECT_NE(REPORT.find("bpftrace armed " + PID + " "), std::string::npos) << C.test << ":\n"
                                                                             << REPORT;
    EXPECT_NE(REPORT.find("bpftrace disarmed " + PID + " "), std::string::npos) << C.test << ":\n"
                                                                                << REPORT;
    EXPECT_NE(REPORT.find("@c: 1"), std::string::npos) << C.test << ":\n" << REPORT;
  }
  for (const char* TEST : {"Bpf.Ignored.FlushError", "Bpf.NoWait.FlushError"}) {
    EXPECT_NE(fileText(errorPath(TEST)).find("ERROR: failed to flush report"), std::string::npos)
        << TEST;
  }
  for (const pid_t TRACER : tracerPids(dir_)) {
    EXPECT_TRUE(exited(TRACER)) << "tracer " << TRACER << " outlived the run";
    endIfLeft(TRACER);
  }
}

/**
 * @test A capture that is not complete fails the run with its cause: each of
 * its failures is recorded once, for its case, with the capture's own message
 * and remedy, and the run then ends with status 4 once its tests pass. Here a
 * tracer whose end this process could not observe (SIGCHLD ignored, or
 * SA_NOCLDWAIT), one that exits 42 with an error at the stop, and one that
 * never acknowledges its arm. A complete capture, and one that is complete
 * but printed no data of its own (a caveat), record nothing, and the run ends
 * with status 0.
 */
TEST_F(BpfCheckTest, IncompleteCaptureFailsTheRun) {
  using Policy = ChildReaping::Policy;
  const ReadinessResult R = check("bpftrace", ctx());
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  struct Case {
    std::string test;
    Policy policy;
    std::string window;
    bool fails;
  };
  const std::vector<Case> CASES{
      {"Bpf.Outcome.Complete", Policy::DEFAULT, "", false},
      {"Bpf.Outcome.NoData", Policy::DEFAULT, "marker-only", false},
      {"Bpf.Outcome.FlushError", Policy::DEFAULT, "flush-error", true},
      {"Bpf.Outcome.NoArm", Policy::DEFAULT, "no-arm", true},
      {"Bpf.Outcome.Ignored", Policy::IGNORED, "", true},
      {"Bpf.Outcome.NoWait", Policy::NO_CHILD_WAIT, "", true},
  };
  ProfilerRegistry& registry = ProfilerRegistry::instance();
  vernier::bench::PerfConfig cfg;
  cfg.profileTool = "bpftrace";
  for (const Case& C : CASES) {
    std::map<std::string, std::string> env;
    if (!C.window.empty()) {
      env["FAKE_WINDOW"] = C.window;
    }
    registry.resetFailures();
    WindowRun run{};
    {
      const ChildReaping REAPING(C.policy);
      ASSERT_TRUE(REAPING.ok());
      run = runWindowed(R, C.test, env, C.window == "no-arm" ? 500 : 5000);
    }
    std::vector<ProfileFailure> failed;
    int status = -1;
    {
      const StderrCapture QUIET;
      failed = registry.failures();
      status = registry.finishRun(cfg, 0, 1);
    }
    registry.resetFailures();
    ASSERT_TRUE(run.outcome.has_value()) << C.test << ": " << run.err;
    if (!C.fails) {
      EXPECT_NE(run.outcome->report.status, EnvReport::Status::Error) << C.test;
      EXPECT_TRUE(failed.empty()) << C.test << ": " << failed.front().result.report.message;
      EXPECT_EQ(status, 0) << C.test;
      EXPECT_EQ(run.err.find("[FAIL] Profiler 'bpftrace'"), std::string::npos) << C.test << ":\n"
                                                                               << run.err;
      continue;
    }
    EXPECT_EQ(run.outcome->report.status, EnvReport::Status::Error) << C.test;
    ASSERT_EQ(failed.size(), 1U) << C.test << ":\n" << run.err;
    EXPECT_EQ(failed[0].backend, "bpftrace") << C.test;
    EXPECT_EQ(failed[0].test, C.test);
    EXPECT_EQ(failed[0].result.report.message, run.outcome->report.message) << C.test;
    EXPECT_EQ(failed[0].result.report.hint, run.outcome->report.hint) << C.test;
    EXPECT_EQ(status, 4) << C.test;
    EXPECT_NE(run.err.find("[FAIL] Profiler 'bpftrace' (" + C.test +
                           "): " + run.outcome->report.message + "\n"),
              std::string::npos)
        << C.test << ":\n"
        << run.err;
  }
  for (const pid_t TRACER : tracerPids(dir_)) {
    EXPECT_TRUE(exited(TRACER)) << "tracer " << TRACER << " outlived the run";
    endIfLeft(TRACER);
  }
}

/* ----------------------------- bpftrace: a window that throws ----------------------------- */

/**
 * @test A measured window that ends by an exception, run through the harness
 * as a benchmark runs it: the exception reaches the caller as it was thrown,
 * nothing is published, and by then the tracer the window started has ended,
 * judged by no one: no failure is recorded, and the case says its output is
 * no capture.
 */
TEST_F(BpfCheckTest, BpftraceAbortEndsItsTracers) {
  const HarnessEnvironment ENV(*this);
  ProfilerRegistry& registry = ProfilerRegistry::instance();
  registry.resetFailures();
  (void)vernier::bench::PerfRegistry::instance().takeAll();
  StderrCapture err;
  {
    vernier::bench::PerfCase pc =
        vernier::bench::makePerfCaseWithProfiler("Bpf.Aborted", harnessConfig("bpftrace"));
    try {
      pc.measured([] { throw WindowFailed{7}; });
      ADD_FAILURE() << "the window's exception did not reach the caller";
    } catch (const WindowFailed& failed) {
      EXPECT_EQ(failed.mark, 7) << "another exception reached the caller";
    }
    // While the case lives, as a benchmark that caught the exception keeps it.
    const std::vector<pid_t> LAUNCHED = launchedFor("Bpf.Aborted");
    ASSERT_EQ(LAUNCHED.size(), 1U) << dir_.log();
    EXPECT_TRUE(gone(LAUNCHED[0]))
        << "the window's tracer " << LAUNCHED[0] << " still runs after the window ended";
    endIfLeft(LAUNCHED[0]);
  }
  EXPECT_FALSE(vernier::bench::PerfRegistry::instance().take().has_value())
      << "the aborted window published a row";
  const std::vector<ProfileFailure> FAILED = registry.failures();
  EXPECT_TRUE(FAILED.empty()) << FAILED.front().result.report.message;
  registry.resetFailures();
  EXPECT_NE(err.text().find("[bpftrace] the measured window ended by an exception: what its "
                            "tracers wrote in " +
                            captures() + "/Bpf.Aborted.bpf is no capture\n"),
            std::string::npos)
      << err.text();
}

/**
 * @test The case measures again after a window that ended by an exception:
 * while the new window measures, its own tracer is the case's only one
 * running, and its capture, its report holding the window's two
 * acknowledgements and the maps once each, is judged by itself: no failure,
 * and the row published.
 */
TEST_F(BpfCheckTest, BpftraceMeasureAfterAnAbortIsItsOwnCapture) {
  const HarnessEnvironment ENV(*this);
  ProfilerRegistry& registry = ProfilerRegistry::instance();
  registry.resetFailures();
  (void)vernier::bench::PerfRegistry::instance().takeAll();
  StderrCapture err;
  std::vector<pid_t> running; // The case's tracers alive while the second window measured.
  {
    vernier::bench::PerfCase pc =
        vernier::bench::makePerfCaseWithProfiler("Bpf.Again", harnessConfig("bpftrace"));
    try {
      pc.measured([] { throw WindowFailed{1}; });
    } catch (const WindowFailed&) {
    }
    bool looked = false;
    pc.measured([&] {
      if (!looked) {
        looked = true;
        for (const pid_t TRACER : launchedFor("Bpf.Again")) {
          if (!gone(TRACER)) {
            running.push_back(TRACER);
          }
        }
      }
    });
  }
  const std::vector<pid_t> LAUNCHED = launchedFor("Bpf.Again");
  ASSERT_EQ(LAUNCHED.size(), 2U) << dir_.log();
  EXPECT_EQ(running, std::vector<pid_t>{LAUNCHED[1]})
      << "the first window's tracer " << LAUNCHED[0] << " was still running in the second";
  EXPECT_TRUE(vernier::bench::PerfRegistry::instance().take().has_value())
      << "the second window published no row";
  const std::vector<ProfileFailure> FAILED = registry.failures();
  EXPECT_TRUE(FAILED.empty()) << FAILED.front().result.report.message << "\n" << err.text();
  registry.resetFailures();
  const std::string REPORT = fileText(reportPath("Bpf.Again"));
  const auto COUNT = [&REPORT](const std::string& part) {
    std::size_t n = 0;
    for (std::size_t at = REPORT.find(part); at != std::string::npos;
         at = REPORT.find(part, at + part.size())) {
      ++n;
    }
    return n;
  };
  EXPECT_EQ(COUNT("bpftrace armed "), 1U) << REPORT;
  EXPECT_EQ(COUNT("bpftrace disarmed "), 1U) << REPORT;
  EXPECT_EQ(COUNT("@c: 1"), 1U) << REPORT;
  EXPECT_EQ(REPORT.find('\0'), std::string::npos) << "the report holds another writer's gap";
  EXPECT_EQ(err.text().find("the previous measured window did not end"), std::string::npos)
      << "the second window found the aborted one's tracers still held:\n"
      << err.text();
  for (const pid_t TRACER : LAUNCHED) {
    EXPECT_TRUE(gone(TRACER)) << "tracer " << TRACER << " outlived its case";
    endIfLeft(TRACER);
  }
}

/**
 * @test A start over a window that ended through neither afterMeasure() nor
 * abortMeasure(), as hooks attached without the abort hook leave one, first
 * stops that window's tracer and says so: the new capture is its own
 * tracer's alone, and READY.
 */
TEST_F(BpfCheckTest, BpftraceStartOverStopsTheLeftTracerFirst) {
  const ReadinessResult R = check("bpftrace", ctx());
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  ProfilerRegistry& registry = ProfilerRegistry::instance();
  registry.resetFailures();
  const ScopedEnv LOG("FAKE_LOG", dir_.logPath());
  StderrCapture err;
  std::optional<ReadinessResult> outcome;
  std::vector<pid_t> runningInTheSecond;
  {
    BpftraceProfiler profiler(harnessConfig("bpftrace"), "Bpf.Left",
                              std::dynamic_pointer_cast<const BpftracePlan>(R.plan));
    profiler.beforeMeasure();
    profiler.beforeMeasure();
    for (const pid_t TRACER : launchedFor("Bpf.Left")) {
      if (!gone(TRACER)) {
        runningInTheSecond.push_back(TRACER);
      }
    }
    profiler.afterMeasure(vernier::bench::Stats{});
    outcome = profiler.captureOutcome();
  }
  const std::vector<pid_t> LAUNCHED = launchedFor("Bpf.Left");
  ASSERT_EQ(LAUNCHED.size(), 2U) << dir_.log();
  EXPECT_EQ(runningInTheSecond, std::vector<pid_t>{LAUNCHED[1]})
      << "the first window's tracer " << LAUNCHED[0] << " was still running in the second";
  ASSERT_TRUE(outcome.has_value()) << err.text();
  EXPECT_EQ(outcome->cause, ReadinessCause::READY) << outcome->report.message;
  const std::vector<ProfileFailure> FAILED = registry.failures();
  EXPECT_TRUE(FAILED.empty()) << FAILED.front().result.report.message;
  registry.resetFailures();
  EXPECT_NE(err.text().find("[bpftrace] the previous measured window did not end through the "
                            "profiler's hooks: what its tracers wrote in " +
                            captures() + "/Bpf.Left.bpf is no capture\n"),
            std::string::npos)
      << err.text();
  for (const pid_t TRACER : LAUNCHED) {
    endIfLeft(TRACER);
  }
}

/* ----------------------------- bpftrace: the capture window ----------------------------- */

/**
 * @test The measured repeats start only once the tracer has acknowledged its
 * arm probe with this process's pid and the arm thread's id, however long its
 * attach takes: here past the old one-second start grace.
 */
TEST_F(BpfCheckTest, BpftraceCaptureStartsAtTheArmAcknowledgement) {
  const ReadinessResult R = check("bpftrace", ctx());
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  const WindowRun RUN = runWindowed(
      R, "Bpf.Window", {{"FAKE_BPFTRACE_MODE", "slow-attach"}, {"FAKE_ATTACH_S", "1.5"}});
  const std::optional<vernier::bench::bpftrace_tool::WindowAck> ARMED =
      vernier::bench::bpftrace_tool::parseArmAck(RUN.outputAtStart, "bpftrace");
  ASSERT_TRUE(ARMED.has_value()) << "no acknowledgement when the measured repeats started ("
                                 << RUN.startWait.count() << " ms):\n"
                                 << RUN.outputAtStart << RUN.err;
  EXPECT_EQ(ARMED->pid, static_cast<long>(::getpid()));
  const long ARM_THREAD = boundThread(runCopy("Bpf.Window"), "vernier-arm");
  EXPECT_EQ(ARMED->tid, ARM_THREAD) << "the arm came from another thread than the one bound";
  EXPECT_NE(ARM_THREAD, static_cast<long>(::getpid())) << "the arm was bound to the main thread";
  EXPECT_GE(RUN.startWait.count(), 1400) << "beforeMeasure() did not wait for the attach";
  ASSERT_TRUE(RUN.outcome.has_value()) << RUN.err;
  EXPECT_EQ(RUN.outcome->cause, ReadinessCause::READY) << RUN.outcome->report.message;
}

/**
 * @test The run's copy is the script, its pid filled in, then the capture
 * window bound to this process, the arm thread and the calling thread; the
 * script itself is left as it was; -B none
 */
TEST_F(BpfCheckTest, BpftraceRunCopyEndsWithTheCaptureWindow) {
  const std::string ORIGINAL = fileText(script_);
  const ReadinessResult R = check("bpftrace", ctx());
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  const BpftraceRun RUN = runPlannedBpftrace(R, "Bpf.Copy");
  ASSERT_TRUE(RUN.outcome.has_value()) << RUN.err;
  const std::string PID = std::to_string(::getpid());
  const std::string COPY = runCopy("Bpf.Copy");
  const long ARM_THREAD = boundThread(COPY, "vernier-arm");
  ASSERT_GT(ARM_THREAD, 0) << COPY;
  EXPECT_NE(ARM_THREAD, static_cast<long>(::getpid()));
  EXPECT_EQ(COPY, "tracepoint:sched:sched_switch /pid == " + PID + "/ { @c = count(); }\n\n" +
                      vernier::bench::bpftrace_tool::captureWindowProgram(
                          "bpftrace", static_cast<long>(::getpid()), ARM_THREAD,
                          vernier::bench::bpftrace_tool::currentThreadId()));
  EXPECT_EQ(fileText(script_), ORIGINAL) << "the run changed the script it copied";
  const std::string COPY_PATH = captures() + "/Bpf.Copy.bpf/probe_script.tmp.bt";
  EXPECT_EQ(dir_.logLines("bpftrace -q -B none " + COPY_PATH + " pid=").size(), 1U) << dir_.log();
}

/**
 * @test A run copy of each bundled script reads right: its filters hold this
 * process's pid, and its comments, which name no placeholder, are the
 * script's own, word for word, so none reads as a pid "replaced" before the
 * run.
 */
TEST_F(BpfCheckTest, BundledScriptRunCopiesKeepTheirComments) {
  const std::vector<std::string> NAMES{"cpu_migrations", "fsync_latency", "wakeup_latency",
                                       "write_latency"};
  const std::string BUNDLED = VERNIER_BUNDLED_BPF_DIR;
  const ReadinessResult R = ProfilerRegistry::instance().checkRequest(
      requestFor("bpftrace", NAMES), dir_.context({{"PERF_BPF_SCRIPTS", BUNDLED}}));
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  const BpftraceRun RUN = runPlannedBpftrace(R, "Bpf.Bundled");
  ASSERT_TRUE(RUN.outcome.has_value()) << RUN.err;
  const std::string PID = std::to_string(::getpid());
  const auto COMMENTS = [](const std::string& text) {
    std::vector<std::string> lines;
    std::istringstream in(text);
    for (std::string line; std::getline(in, line);) {
      if (line.rfind("//", 0) == 0) {
        lines.push_back(line);
      }
    }
    return lines;
  };
  for (const std::string& NAME : NAMES) {
    const std::string COPY = runCopy("Bpf.Bundled", NAME);
    ASSERT_FALSE(COPY.empty()) << NAME << ": no run copy";
    const std::vector<std::string> OWN = COMMENTS(fileText(BUNDLED + "/" + NAME + ".bt"));
    std::vector<std::string> copied = COMMENTS(COPY);
    ASSERT_GE(copied.size(), OWN.size()) << NAME;
    copied.resize(OWN.size()); // the capture window's own comment follows the script's
    EXPECT_EQ(copied, OWN) << NAME;
    EXPECT_EQ(COPY.find("{{PID}}"), std::string::npos) << NAME;
    EXPECT_NE(COPY.find("== " + PID + "/"), std::string::npos) << NAME;
  }
}

/**
 * @test A capture whose report holds only the capture window's lines is
 * complete, and says it holds no data of the script's own: a caveat, printed,
 * not READY and not a zero
 */
TEST_F(BpfCheckTest, BpftraceReportOfOnlyTheWindowsLinesIsNoData) {
  const ReadinessResult R = check("bpftrace", ctx());
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  const WindowRun RUN = runWindowed(R, "Bpf.MarkersOnly", {{"FAKE_WINDOW", "marker-only"}});
  ASSERT_TRUE(RUN.outcome.has_value()) << RUN.err;
  EXPECT_EQ(RUN.outcome->cause, ReadinessCause::CAVEAT) << RUN.outcome->report.message;
  const std::string MESSAGE =
      "script 'probe_script' captured the measured repeats (its tracer acknowledged their start "
      "and their end for pid " +
      std::to_string(::getpid()) +
      " and flushed its output), but printed no data of its own: its output holds only the "
      "capture window's lines";
  EXPECT_EQ(RUN.outcome->report.message, MESSAGE);
  EXPECT_NE(RUN.err.find("[bpftrace] " + MESSAGE), std::string::npos) << RUN.err;
  const std::string REPORT = fileText(reportPath("Bpf.MarkersOnly"));
  EXPECT_NE(REPORT.find("bpftrace armed "), std::string::npos) << REPORT;
  EXPECT_NE(REPORT.find("bpftrace disarmed "), std::string::npos) << REPORT;
}

/** @test A zero the script prints itself is data: a complete capture of a zero is READY */
TEST_F(BpfCheckTest, BpftraceZeroThatTheScriptPrintsIsData) {
  const ReadinessResult R = check("bpftrace", ctx());
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  const WindowRun RUN = runWindowed(R, "Bpf.Zero", {{"FAKE_BPFTRACE_EXIT", "@c: 0"}});
  ASSERT_TRUE(RUN.outcome.has_value()) << RUN.err;
  EXPECT_EQ(RUN.outcome->cause, ReadinessCause::READY) << RUN.outcome->report.message;
  EXPECT_NE(fileText(reportPath("Bpf.Zero")).find("@c: 0"), std::string::npos);
  EXPECT_EQ(RUN.err.find("[bpftrace]"), std::string::npos) << RUN.err;
}

/**
 * @test A tracer that never acknowledges its arm is no capture: an Error when
 * the wait ends. In the host's PID namespace it says that nothing shows the
 * tracer sees this process; in another (here this process's namespace read as
 * one, so both branches run on any machine) it names that namespace and says
 * where to run instead.
 */
TEST_F(BpfCheckTest, BpftraceTracerThatNeverArmsIsNoCapture) {
  using vernier::bench::bpftrace_tool::PidNamespaceId;
  const ReadinessResult R = check("bpftrace", ctx());
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  const std::string DETAIL =
      "script 'probe_script' did not acknowledge its arm probe within 300 ms";

  const WindowRun HOST = runWindowed(R, "Bpf.NoArmHost", {{"FAKE_WINDOW", "no-arm"}}, 300,
                                     vernier::bench::bpftrace_tool::DISARM_WAIT_MS,
                                     PidNamespaceId{true, 0xEFFFFFFCUL, "pid:[4026531836]"});
  ASSERT_TRUE(HOST.outcome.has_value()) << HOST.err;
  EXPECT_EQ(HOST.outcome->cause, ReadinessCause::UNUSABLE);
  EXPECT_EQ(HOST.outcome->report.message,
            "unusable: " + DETAIL + ", so nothing shows that it sees this process");
  EXPECT_NE(HOST.err.find("[bpftrace] " + HOST.outcome->report.message), std::string::npos)
      << HOST.err;

  const WindowRun FOREIGN = runWindowed(R, "Bpf.NoArmForeign", {{"FAKE_WINDOW", "no-arm"}}, 300,
                                        vernier::bench::bpftrace_tool::DISARM_WAIT_MS,
                                        PidNamespaceId{true, 4026532999UL, "pid:[4026532999]"});
  ASSERT_TRUE(FOREIGN.outcome.has_value()) << FOREIGN.err;
  EXPECT_EQ(FOREIGN.outcome->cause, ReadinessCause::UNSUPPORTED);
  EXPECT_EQ(FOREIGN.outcome->report.message,
            "unsupported: " + DETAIL +
                ": this process runs in PID namespace pid:[4026532999], not the host's, where "
                "bpftrace does not see its threads under the ids it knows");
  EXPECT_EQ(FOREIGN.outcome->report.hint,
            "Run the benchmark on the host, or in a container started with --pid=host.");
  EXPECT_NE(FOREIGN.err.find("[bpftrace] " + FOREIGN.outcome->report.message), std::string::npos)
      << FOREIGN.err;

  for (const pid_t PID : tracerPids(dir_)) {
    EXPECT_TRUE(exited(PID)) << "tracer " << PID << " outlived the failed capture";
    endIfLeft(PID);
  }
}

/** @test An arm acknowledged for another thread is the wrong target */
TEST_F(BpfCheckTest, BpftraceArmAcknowledgedForAnotherThreadIsTheWrongTarget) {
  const ReadinessResult R = check("bpftrace", ctx());
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  const WindowRun RUN = runWindowed(R, "Bpf.WrongArm", {{"FAKE_WINDOW", "wrong-arm"}});
  ASSERT_TRUE(RUN.outcome.has_value()) << RUN.err;
  EXPECT_EQ(RUN.outcome->cause, ReadinessCause::UNUSABLE);
  const std::string PID = std::to_string(::getpid());
  EXPECT_EQ(RUN.outcome->report.message.rfind("unusable: script 'probe_script' acknowledged its "
                                              "arm probe for pid " +
                                                  PID + " thread " + PID +
                                                  ", not for this process, pid " + PID +
                                                  ", and the arm thread, ",
                                              0),
            0U)
      << RUN.outcome->report.message;
}

/** @test A stop acknowledged for another thread is the wrong target */
TEST_F(BpfCheckTest, BpftraceStopAcknowledgedForAnotherThreadIsTheWrongTarget) {
  const ReadinessResult R = check("bpftrace", ctx());
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  const WindowRun RUN = runWindowed(R, "Bpf.WrongStop", {{"FAKE_WINDOW", "wrong-disarm"}});
  ASSERT_TRUE(RUN.outcome.has_value()) << RUN.err;
  EXPECT_EQ(RUN.outcome->cause, ReadinessCause::UNUSABLE);
  const std::string SELF = std::to_string(vernier::bench::bpftrace_tool::currentThreadId());
  const std::string PID = std::to_string(::getpid());
  EXPECT_EQ(RUN.outcome->report.message,
            "unusable: script 'probe_script' acknowledged its stop for pid " + PID + " thread " +
                std::to_string(vernier::bench::bpftrace_tool::currentThreadId() + 1) +
                ", not for this process, pid " + PID + ", and the stopping thread, " + SELF);
}

/** @test A stop acknowledged for another process, by the right thread id, is the wrong target */
TEST_F(BpfCheckTest, BpftraceStopAcknowledgedForAnotherProcessIsTheWrongTarget) {
  const ReadinessResult R = check("bpftrace", ctx());
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  const WindowRun RUN = runWindowed(R, "Bpf.WrongStopPid", {{"FAKE_WINDOW", "wrong-disarm-pid"}});
  ASSERT_TRUE(RUN.outcome.has_value()) << RUN.err;
  EXPECT_EQ(RUN.outcome->cause, ReadinessCause::UNUSABLE);
  const long PID = static_cast<long>(::getpid());
  const std::string SELF = std::to_string(vernier::bench::bpftrace_tool::currentThreadId());
  EXPECT_EQ(RUN.outcome->report.message,
            "unusable: script 'probe_script' acknowledged its stop for pid " +
                std::to_string(PID + 1) + " thread " + SELF + ", not for this process, pid " +
                std::to_string(PID) + ", and the stopping thread, " + SELF);
}

/** @test A tracer that ends by itself before it acknowledges its arm is a failed start */
TEST_F(BpfCheckTest, BpftraceTracerEndingBeforeItsArmIsAFailedStart) {
  const ReadinessResult R = check("bpftrace", ctx());
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  const WindowRun RUN = runWindowed(R, "Bpf.EndBeforeArm", {{"FAKE_WINDOW", "end-before-arm"}});
  ASSERT_TRUE(RUN.outcome.has_value()) << RUN.err;
  EXPECT_EQ(RUN.outcome->cause, ReadinessCause::UNUSABLE);
  EXPECT_EQ(RUN.outcome->report.message,
            "unusable: script 'probe_script' ended by itself before it acknowledged its arm "
            "probe");
  EXPECT_NE(RUN.err.find("[bpftrace] the tracer exited before it acknowledged its arm probe: "
                         "unusable: script 'probe_script' ended by itself"),
            std::string::npos)
      << RUN.err;
  EXPECT_LT(RUN.startWait.count(), 4000) << "the ended tracer was waited for to the bound";

  const WindowRun BROKEN = runWindowed(R, "Bpf.BrokenStart", {{"FAKE_BPFTRACE_MODE", "broken"}});
  ASSERT_TRUE(BROKEN.outcome.has_value()) << BROKEN.err;
  EXPECT_EQ(BROKEN.outcome->report.message,
            "unusable: script 'probe_script' did not stay attached: fake bpftrace: the program "
            "could not be loaded");
}

/**
 * @test A tracer that ends before it acknowledges its arm, its status
 * discarded (SIGCHLD ignored, or SA_NOCLDWAIT), is a failed start that says
 * its end could not be observed, not one that ended by itself; one that says
 * why on its stderr is read by what it says, as with its status.
 */
TEST_F(BpfCheckTest, BpftraceTracerEndingUnobservedBeforeItsArmIsAFailedStart) {
  using Policy = ChildReaping::Policy;
  const ReadinessResult R = check("bpftrace", ctx());
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  const std::vector<std::tuple<Policy, std::string, std::string>> POLICIES{
      {Policy::IGNORED, "Bpf.Ignored",
       "this process ignores SIGCHLD, so the system discards its children's exit statuses"},
      {Policy::NO_CHILD_WAIT, "Bpf.NoWait",
       "this process sets SA_NOCLDWAIT for SIGCHLD, so the system discards its children's exit "
       "statuses"}};
  for (const auto& [POLICY, PREFIX, WHY] : POLICIES) {
    const std::string ENDED = PREFIX + ".EndBeforeArm";
    const std::string BROKE = PREFIX + ".BrokenStart";
    WindowRun run{};
    WindowRun broken{};
    {
      const ChildReaping REAPING(POLICY);
      ASSERT_TRUE(REAPING.ok());
      run = runWindowed(R, ENDED, {{"FAKE_WINDOW", "end-before-arm"}});
      broken = runWindowed(R, BROKE, {{"FAKE_BPFTRACE_MODE", "broken"}});
    }
    ASSERT_TRUE(run.outcome.has_value()) << ENDED << ": " << run.err;
    EXPECT_EQ(run.outcome->cause, ReadinessCause::UNUSABLE) << ENDED;
    EXPECT_EQ(run.outcome->report.message,
              "unusable: script 'probe_script' ended before it acknowledged its arm probe, and "
              "its end could not be observed: " +
                  WHY)
        << ENDED;
    EXPECT_EQ(run.outcome->report.hint,
              "Leave SIGCHLD at its default action, without SA_NOCLDWAIT, and wait only for "
              "this program's own children while the profiler runs, so the tracer's end can "
              "be read; its error output is kept in " +
                  errorPath(ENDED) + ".")
        << ENDED;
    EXPECT_NE(run.err.find("[bpftrace] the tracer exited before it acknowledged its arm probe: "
                           "unusable: script 'probe_script' ended before it acknowledged its arm "
                           "probe, and its end could not be observed"),
              std::string::npos)
        << ENDED << ":\n"
        << run.err;
    ASSERT_TRUE(broken.outcome.has_value()) << BROKE << ": " << broken.err;
    EXPECT_EQ(broken.outcome->report.message,
              "unusable: script 'probe_script' did not stay attached: fake bpftrace: the program "
              "could not be loaded")
        << BROKE;
  }
  for (const pid_t TRACER : tracerPids(dir_)) {
    EXPECT_TRUE(exited(TRACER)) << "tracer " << TRACER << " outlived the run";
    endIfLeft(TRACER);
  }
}

/**
 * @test A tracer that ends after its arm, during the measured repeats or at
 * their end, without acknowledging the stop leaves an incomplete capture; one
 * that prints its maps and ends by itself once it has acknowledged the stop
 * leaves a complete one, and nothing is said of it.
 */
TEST_F(BpfCheckTest, BpftraceTracerEndingBeforeTheStopIsIncomplete) {
  const ReadinessResult R = check("bpftrace", ctx());
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  const WindowRun RUN = runWindowed(R, "Bpf.EndAfterArm", {{"FAKE_WINDOW", "end-after-arm"}},
                                    vernier::bench::bpftrace_tool::ARM_WAIT_MS,
                                    vernier::bench::bpftrace_tool::DISARM_WAIT_MS, {},
                                    [&] { awaitExit(tracerPids(dir_).back()); });
  ASSERT_TRUE(RUN.outcome.has_value()) << RUN.err;
  EXPECT_EQ(RUN.outcome->cause, ReadinessCause::UNUSABLE);
  EXPECT_EQ(RUN.outcome->report.message,
            "unusable: script 'probe_script' ended by itself before the measured repeats "
            "finished; its output covers only the part before it ended");
  const WindowRun AT = runWindowed(R, "Bpf.EndAtStop", {{"FAKE_WINDOW", "end-at-stop"}});
  ASSERT_TRUE(AT.outcome.has_value()) << AT.err;
  EXPECT_EQ(AT.outcome->cause, ReadinessCause::UNUSABLE);
  EXPECT_EQ(AT.outcome->report.message,
            "unusable: script 'probe_script' ended by itself before it acknowledged the stop, so "
            "nothing shows that its output covers the measured repeats to their end");
  const WindowRun AFTER = runWindowed(R, "Bpf.EndAfterStop", {{"FAKE_WINDOW", "end-after-disarm"}});
  ASSERT_TRUE(AFTER.outcome.has_value()) << AFTER.err;
  EXPECT_EQ(AFTER.outcome->cause, ReadinessCause::READY) << AFTER.outcome->report.message;
  EXPECT_EQ(AFTER.err.find("[bpftrace]"), std::string::npos) << AFTER.err;
}

/** @test A stop the tracer never acknowledges leaves a capture whose validity is not shown */
TEST_F(BpfCheckTest, BpftraceUnacknowledgedStopCannotBeVerified) {
  const ReadinessResult R = check("bpftrace", ctx());
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  const WindowRun RUN = runWindowed(R, "Bpf.NoStop", {{"FAKE_WINDOW", "no-disarm"}},
                                    vernier::bench::bpftrace_tool::ARM_WAIT_MS, 300);
  ASSERT_TRUE(RUN.outcome.has_value()) << RUN.err;
  EXPECT_EQ(RUN.outcome->cause, ReadinessCause::UNUSABLE);
  EXPECT_EQ(RUN.outcome->report.message,
            "unusable: script 'probe_script' did not acknowledge the stop within 300 ms, so the "
            "capture's validity could not be established");
  for (const pid_t PID : tracerPids(dir_)) {
    EXPECT_TRUE(exited(PID)) << "tracer " << PID << " outlived the failed capture";
    endIfLeft(PID);
  }
}

/** @test A capture whose output is gone after the stop is a failed capture */
TEST_F(BpfCheckTest, BpftraceMissingOutputIsAFailedCapture) {
  const ReadinessResult R = check("bpftrace", ctx());
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  const WindowRun RUN = runWindowed(R, "Bpf.Gone", {{"FAKE_WINDOW", "remove-output"}});
  ASSERT_TRUE(RUN.outcome.has_value()) << RUN.err;
  EXPECT_EQ(RUN.outcome->cause, ReadinessCause::UNUSABLE);
  EXPECT_EQ(RUN.outcome->report.message, "unusable: the output of script 'probe_script' cannot "
                                         "be read at " +
                                             reportPath("Bpf.Gone") +
                                             ": No such file or directory");
}

/** @test A capture whose output is empty after a flushed stop is a failed capture */
TEST_F(BpfCheckTest, BpftraceEmptyOutputAfterAFlushedStopIsAFailedCapture) {
  const ReadinessResult R = check("bpftrace", ctx());
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  const WindowRun RUN = runWindowed(R, "Bpf.Empty", {{"FAKE_WINDOW", "empty-output"}});
  ASSERT_TRUE(RUN.outcome.has_value()) << RUN.err;
  EXPECT_EQ(RUN.outcome->cause, ReadinessCause::UNUSABLE);
  EXPECT_EQ(RUN.outcome->report.message, "unusable: script 'probe_script' stopped, but its "
                                         "output at " +
                                             reportPath("Bpf.Empty") + " is empty");
}

/** @test An output without the acknowledgements after the stop is not the capture's */
TEST_F(BpfCheckTest, BpftraceOutputWithoutTheAcknowledgementsIsNotTheCapture) {
  const ReadinessResult R = check("bpftrace", ctx());
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  const WindowRun RUN = runWindowed(R, "Bpf.Replaced", {{"FAKE_WINDOW", "replace-output"}});
  ASSERT_TRUE(RUN.outcome.has_value()) << RUN.err;
  EXPECT_EQ(RUN.outcome->cause, ReadinessCause::UNUSABLE);
  EXPECT_EQ(RUN.outcome->report.message,
            "unusable: script 'probe_script' stopped, but its output at " +
                reportPath("Bpf.Replaced") +
                " lacks the capture window's two lines, so it is not the output that "
                "acknowledged them");
}

/** @test An arm acknowledged for another process is the wrong target */
TEST_F(BpfCheckTest, BpftraceArmAcknowledgedForAnotherProcessIsTheWrongTarget) {
  const ReadinessResult R = check("bpftrace", ctx());
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  const WindowRun RUN = runWindowed(R, "Bpf.WrongPid", {{"FAKE_WINDOW", "wrong-pid"}});
  ASSERT_TRUE(RUN.outcome.has_value()) << RUN.err;
  EXPECT_EQ(RUN.outcome->cause, ReadinessCause::UNUSABLE);
  const long PID = static_cast<long>(::getpid());
  const std::string ARM_THREAD =
      std::to_string(boundThread(runCopy("Bpf.WrongPid"), "vernier-arm"));
  EXPECT_EQ(RUN.outcome->report.message,
            "unusable: script 'probe_script' acknowledged its arm probe for pid " +
                std::to_string(PID + 1) + " thread " + ARM_THREAD + ", not for this process, pid " +
                std::to_string(PID) + ", and the arm thread, " + ARM_THREAD);
}

/** @test A stop line ahead of the arm line is out of order: no capture, and no wait to the bound */
TEST_F(BpfCheckTest, BpftraceStopLineBeforeTheArmIsOutOfOrder) {
  const ReadinessResult R = check("bpftrace", ctx());
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  const WindowRun RUN = runWindowed(R, "Bpf.StopFirst", {{"FAKE_WINDOW", "disarm-first"}});
  ASSERT_TRUE(RUN.outcome.has_value()) << RUN.err;
  EXPECT_EQ(RUN.outcome->cause, ReadinessCause::UNUSABLE);
  EXPECT_EQ(RUN.outcome->report.message,
            "unusable: script 'probe_script' acknowledged a stop before its arm, for pid " +
                std::to_string(::getpid()) + " thread " +
                std::to_string(vernier::bench::bpftrace_tool::currentThreadId()) +
                ", so its capture window did not cover the measured repeats");
  EXPECT_LT(RUN.startWait.count(), 4000) << "the out-of-order tracer was waited for to the bound";
}

/**
 * @test A stop line that is in the report before the stop is asked for came
 * too early, even with the right ids: the window did not cover the measured
 * repeats
 */
TEST_F(BpfCheckTest, BpftraceStopLineDuringTheMeasuredRepeatsIsOutOfOrder) {
  const ReadinessResult R = check("bpftrace", ctx());
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  const WindowRun RUN = runWindowed(R, "Bpf.EarlyStop", {{"FAKE_WINDOW", "early-disarm"}});
  ASSERT_TRUE(RUN.outcome.has_value()) << RUN.err;
  EXPECT_EQ(RUN.outcome->cause, ReadinessCause::UNUSABLE);
  EXPECT_EQ(RUN.outcome->report.message,
            "unusable: script 'probe_script' acknowledged a stop before the measured repeats "
            "finished, for pid " +
                std::to_string(::getpid()) + " thread " +
                std::to_string(vernier::bench::bpftrace_tool::currentThreadId()) +
                ", so its capture window did not cover the measured repeats");
  for (const pid_t PID : tracerPids(dir_)) {
    EXPECT_TRUE(exited(PID)) << "tracer " << PID << " outlived the failed capture";
    endIfLeft(PID);
  }
}

/** @test A report an earlier run left is not read: each launch starts its output afresh */
TEST_F(BpfCheckTest, BpftraceStaleReportIsNotRead) {
  const ReadinessResult R = check("bpftrace", ctx());
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  std::filesystem::create_directories(captures() + "/Bpf.Stale.bpf");
  const std::string PID = std::to_string(::getpid());
  const std::string STALE = "bpftrace disarmed " + PID + " " +
                            std::to_string(vernier::bench::bpftrace_tool::currentThreadId()) +
                            "\nbpftrace armed " + PID + " 1\n";
  {
    std::ofstream out(reportPath("Bpf.Stale"));
    out << STALE;
  }
  const WindowRun RUN = runWindowed(R, "Bpf.Stale", {{"FAKE_WINDOW", "no-arm"}}, 300);
  ASSERT_TRUE(RUN.outcome.has_value()) << RUN.err;
  EXPECT_NE(RUN.outcome->report.message.find(
                "script 'probe_script' did not acknowledge its arm probe within 300 ms"),
            std::string::npos)
      << RUN.outcome->report.message;
  EXPECT_EQ(fileText(reportPath("Bpf.Stale")).find("bpftrace "), std::string::npos)
      << "the stale lines outlived the launch";
}

/**
 * @test Each selected script's tracer acknowledges for itself: when one never
 * arms its capture fails, whatever the other did, and when both do each report
 * holds its own two lines
 */
TEST_F(BpfCheckTest, BpftraceEachScriptNeedsItsOwnAcknowledgement) {
  dir_.writeFile("scripts/second.bt",
                 "tracepoint:sched:sched_switch /pid == {{PID}}/ { @s = count(); }\n");
  const ReadinessResult R = ProfilerRegistry::instance().checkRequest(
      requestFor("bpftrace", {"probe_script", "second"}), ctx());
  ASSERT_TRUE(R.collectionReady()) << R.report.message;

  const WindowRun BOTH = runWindowed(R, "Bpf.Both", {});
  ASSERT_TRUE(BOTH.outcome.has_value()) << BOTH.err;
  EXPECT_EQ(BOTH.outcome->cause, ReadinessCause::READY) << BOTH.outcome->report.message;
  for (const char* STEM : {"probe_script", "second"}) {
    const std::string REPORT = fileText(reportPath("Bpf.Both", STEM));
    EXPECT_NE(REPORT.find("bpftrace armed "), std::string::npos) << STEM << ":\n" << REPORT;
    EXPECT_NE(REPORT.find("bpftrace disarmed "), std::string::npos) << STEM << ":\n" << REPORT;
  }

  // The first script's tracer must arm within this window and the second's
  // never does, so the window lasts its whole bound: it ends only once every
  // tracer has armed, failed or ended. It takes the bound of this file's other
  // windows in which a tracer arms (ARM_WAIT_MS), not the 300 ms of those in
  // which none does, where the bound only sets how soon that is reported: a
  // tracer starting on a busy host can take longer than 300 ms to arm.
  const WindowRun ONE = runWindowed(
      R, "Bpf.OneArms", {{"FAKE_WINDOW", "no-arm"}, {"FAKE_WINDOW_FOR", "second.tmp.bt"}});
  ASSERT_TRUE(ONE.outcome.has_value()) << ONE.err;
  EXPECT_EQ(ONE.outcome->report.status, EnvReport::Status::Error) << ONE.outcome->report.message;
  EXPECT_NE(
      ONE.outcome->report.message.find("script 'second' did not acknowledge its arm probe within"),
      std::string::npos)
      << ONE.outcome->report.message;
  const std::string FIRST = fileText(reportPath("Bpf.OneArms"));
  EXPECT_NE(FIRST.find("bpftrace disarmed "), std::string::npos) << FIRST;
  EXPECT_NE(FIRST.find("@c: 1"), std::string::npos) << FIRST;
  EXPECT_EQ(fileText(reportPath("Bpf.OneArms", "second")).find("bpftrace armed "),
            std::string::npos);

  // A capture is as good as its worst tracer's: one that printed nothing of
  // its own makes the whole a caveat, whichever tracer finished first.
  const WindowRun NO_DATA = runWindowed(
      R, "Bpf.OneEmpty", {{"FAKE_WINDOW", "marker-only"}, {"FAKE_WINDOW_FOR", "second.tmp.bt"}});
  ASSERT_TRUE(NO_DATA.outcome.has_value()) << NO_DATA.err;
  EXPECT_EQ(NO_DATA.outcome->cause, ReadinessCause::CAVEAT) << NO_DATA.outcome->report.message;
  EXPECT_EQ(NO_DATA.outcome->report.message.rfind("script 'second' captured", 0), 0U)
      << NO_DATA.outcome->report.message;
  for (const pid_t PID : tracerPids(dir_)) {
    EXPECT_TRUE(exited(PID)) << "tracer " << PID << " outlived the run";
    endIfLeft(PID);
  }
}

/**
 * @test A tracer that takes a while to print its maps at the stop is waited
 * for: one printing for 5.5 s, past the 4 s the stop gives SIGINT and half
 * way through the 2 s it then gives SIGTERM, which bpftrace answers as
 * SIGINT, completes its capture. Waits out the stop's real bounds.
 */
TEST_F(BpfCheckTest, BpftraceSlowDrainIsWaitedFor) {
  const ReadinessResult R = check("bpftrace", ctx());
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  const WindowRun RUN = runWindowed(R, "Bpf.SlowDrain",
                                    {{"FAKE_WINDOW", "slow-drain"},
                                     {"FAKE_DRAIN_S", "5.5"},
                                     {"FAKE_TERM", "maps"},
                                     {"FAKE_BPFTRACE_EXIT", "@c: 5"}});
  ASSERT_TRUE(RUN.outcome.has_value()) << RUN.err;
  EXPECT_EQ(RUN.outcome->cause, ReadinessCause::READY) << RUN.outcome->report.message;
  const std::string REPORT = fileText(reportPath("Bpf.SlowDrain"));
  EXPECT_NE(REPORT.find("@drain: 1"), std::string::npos) << REPORT;
  EXPECT_NE(REPORT.find("@c: 5"), std::string::npos) << REPORT;
}

/**
 * @test A tracer that takes SIGINT and prints a first line of its maps, then
 * stalls past the stop's bounds, is killed, and the capture fails saying
 * that its output grew during the stop, with map printing offered as a
 * possible cause: what it printed is kept. Waits out the stop's real bounds.
 */
TEST_F(BpfCheckTest, BpftraceKilledWhileItsOutputGrewSaysSo) {
  const ReadinessResult R = check("bpftrace", ctx());
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  const WindowRun RUN =
      runWindowed(R, "Bpf.LongDrain",
                  {{"FAKE_WINDOW", "slow-drain"}, {"FAKE_DRAIN_S", "8"}, {"FAKE_TERM", "maps"}});
  ASSERT_TRUE(RUN.outcome.has_value()) << RUN.err;
  EXPECT_EQ(RUN.outcome->cause, ReadinessCause::UNUSABLE);
  EXPECT_EQ(RUN.outcome->report.message,
            "unusable: script 'probe_script': the tracer had not ended after SIGINT and SIGTERM "
            "and was killed; its output may be incomplete, and grew during the stop");
  EXPECT_EQ(RUN.outcome->report.hint,
            "Output that grows during the stop may be bpftrace printing its maps, which it does "
            "on SIGINT; the stop gives it at most 6 s, SIGTERM included: keep the script's maps "
            "smaller, or clear() in its END block the ones it need not print.");
  EXPECT_NE(fileText(reportPath("Bpf.LongDrain")).find("@drain: 1"), std::string::npos);
  for (const pid_t PID : tracerPids(dir_)) {
    EXPECT_TRUE(exited(PID)) << "tracer " << PID << " outlived the run";
    endIfLeft(PID);
  }
}

/**
 * @test A tracer that takes SIGINT and holds its output past the stop's
 * bounds, as one that buffers it, is killed, and the capture fails saying
 * that its output did not grow during the stop, not that it ignored the
 * signals. Waits out the stop's real bounds.
 */
TEST_F(BpfCheckTest, BpftraceKilledWhileItsOutputHeldStillSaysSo) {
  const ReadinessResult R = check("bpftrace", ctx());
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  const WindowRun RUN =
      runWindowed(R, "Bpf.HeldDrain",
                  {{"FAKE_WINDOW", "held-drain"}, {"FAKE_DRAIN_S", "8"}, {"FAKE_TERM", "maps"}});
  ASSERT_TRUE(RUN.outcome.has_value()) << RUN.err;
  EXPECT_EQ(RUN.outcome->cause, ReadinessCause::UNUSABLE);
  EXPECT_EQ(RUN.outcome->report.message,
            "unusable: script 'probe_script': the tracer had not ended after SIGINT and SIGTERM "
            "and was killed; its output may be incomplete, and did not grow during the stop");
  EXPECT_EQ(RUN.outcome->report.hint,
            "bpftrace prints its maps on SIGINT, then exits with status 0; check that this build "
            "does.");
  for (const pid_t PID : tracerPids(dir_)) {
    EXPECT_TRUE(exited(PID)) << "tracer " << PID << " outlived the run";
    endIfLeft(PID);
  }
}

/**
 * @test A tracer that takes SIGINT, removes its output and stalls past the
 * stop's bounds is killed, and the capture fails saying that whether its
 * output grew during the stop is not known: the size after the stop cannot
 * be read. Waits out the stop's real bounds.
 */
TEST_F(BpfCheckTest, BpftraceKilledWithItsOutputUnreadableSaysSo) {
  const ReadinessResult R = check("bpftrace", ctx());
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  const WindowRun RUN =
      runWindowed(R, "Bpf.GoneDrain",
                  {{"FAKE_WINDOW", "gone-drain"}, {"FAKE_DRAIN_S", "8"}, {"FAKE_TERM", "maps"}});
  ASSERT_TRUE(RUN.outcome.has_value()) << RUN.err;
  EXPECT_EQ(RUN.outcome->cause, ReadinessCause::UNUSABLE);
  EXPECT_EQ(RUN.outcome->report.message,
            "unusable: script 'probe_script': the tracer had not ended after SIGINT and SIGTERM "
            "and was killed; its output may be incomplete, and whether it grew during the stop is "
            "not known");
  EXPECT_EQ(RUN.outcome->report.hint,
            "bpftrace prints its maps on SIGINT, then exits with status 0; check that this build "
            "does.");
  for (const pid_t PID : tracerPids(dir_)) {
    EXPECT_TRUE(exited(PID)) << "tracer " << PID << " outlived the run";
    endIfLeft(PID);
  }
}

/** @test A script of the user's own, given by path, is captured as a bundled one, and left as it
 * was */
TEST_F(BpfCheckTest, BpftraceCustomScriptByPathIsCaptured) {
  dir_.makeDirectory("mine");
  const std::string CUSTOM =
      dir_.writeFile("mine/sizes.bt", "// write() sizes\ntracepoint:syscalls:sys_enter_write "
                                      "/pid == {{PID}}/ { @bytes = hist(args->count); }\n");
  const std::string ORIGINAL = fileText(CUSTOM);
  const ReadinessResult R =
      ProfilerRegistry::instance().checkRequest(requestFor("bpftrace", {CUSTOM}), ctx());
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  const WindowRun RUN = runWindowed(
      R, "Bpf.Custom", {{"FAKE_BPFTRACE_EXIT", "@bytes:\n[4, 8)             1000 |@@@@@@@@|"}});
  ASSERT_TRUE(RUN.outcome.has_value()) << RUN.err;
  EXPECT_EQ(RUN.outcome->cause, ReadinessCause::READY) << RUN.outcome->report.message;
  const std::string REPORT = fileText(reportPath("Bpf.Custom", "sizes"));
  EXPECT_NE(REPORT.find("bpftrace armed "), std::string::npos) << REPORT;
  EXPECT_NE(REPORT.find("@bytes:"), std::string::npos) << REPORT;
  EXPECT_EQ(fileText(CUSTOM), ORIGINAL) << "the run changed the script it copied";
  std::string filledIn = ORIGINAL;
  filledIn.replace(filledIn.find("{{PID}}"), 7, std::to_string(::getpid()));
  EXPECT_EQ(runCopy("Bpf.Custom", "sizes").rfind(filledIn + "\n", 0), 0U)
      << "the run's copy does not start with the script";
}

/**
 * @test A kernel whose bpftrace refuses the sched_switch tracepoint the window
 * needs is named as the window's dependency when the script does not use it
 */
TEST_F(BpfCheckTest, BpftraceWindowsOwnTracepointRefusedIsNamed) {
  dir_.writeFile("scripts/writes.bt",
                 "tracepoint:syscalls:sys_enter_write /pid == {{PID}}/ { @w = count(); }\n");
  const ReadinessResult R = ProfilerRegistry::instance().checkRequest(
      requestFor("bpftrace", {"writes"}), ctx({{"FAKE_BPFTRACE_MODE", "no-sched-switch"}}));
  EXPECT_EQ(R.cause, ReadinessCause::UNSUPPORTED) << R.report.message;
  EXPECT_EQ(R.report.message,
            "unsupported: script 'writes': stdin:5:1-30: ERROR: tracepoint not found: "
            "sched:sched_switch; the capture window the run appends to every script needs "
            "tracepoint:sched:sched_switch, which bpftrace refused here");
  const ReadinessResult OWN = check("bpftrace", ctx({{"FAKE_BPFTRACE_MODE", "no-sched-switch"}}));
  EXPECT_EQ(OWN.report.message.find("capture window"), std::string::npos)
      << "a script that uses sched_switch itself is refused for its own probe: "
      << OWN.report.message;
}

/**
 * @test A script that uses a name the capture window reserves is refused
 * before anything runs; the same names in comments, and other names, are not
 * uses
 */
TEST_F(BpfCheckTest, BpftraceScriptUsingAReservedNameIsRefused) {
  struct Case {
    const char* name;
    const char* text;
    const char* uses;
  };
  for (const Case& c :
       {Case{"window_map", "tracepoint:sched:sched_switch { @vernier_window = 1; }\n",
             "the map @vernier_window"},
        Case{"prefix_map", "tracepoint:sched:sched_switch { @vernier_mine[tid] = count(); }\n",
             "the map @vernier_mine"},
        Case{"arm_text",
             "tracepoint:sched:sched_switch { printf(\"bpftrace armed %d %d\\n\", pid, tid); }\n",
             "the text 'bpftrace armed'"},
        Case{"stop_text", "tracepoint:sched:sched_switch { printf(\"bpftrace disarmed\\n\"); }\n",
             "the text 'bpftrace disarmed'"}}) {
    const std::string PATH = dir_.writeFile(std::string("scripts/") + c.name + ".bt", c.text);
    const ReadinessResult R =
        ProfilerRegistry::instance().checkRequest(requestFor("bpftrace", {c.name}), ctx());
    EXPECT_EQ(R.cause, ReadinessCause::CONFIGURATION) << c.name << ": " << R.report.message;
    EXPECT_EQ(R.report.message, std::string("configuration: bpftrace script '") + c.name + "' at " +
                                    PATH + " uses " + c.uses +
                                    ", which the capture window the run appends reserves");
  }
  EXPECT_TRUE(tracerPids(dir_).empty()) << "no tracer may start:\n" << dir_.log();

  dir_.writeFile("scripts/mentions.bt",
                 "// @vernier_window and \"bpftrace armed\" in a comment\n/* @vernier_x */\n"
                 "tracepoint:sched:sched_switch /pid == {{PID}}/ { @vernier = count(); "
                 "printf(\"armed\\n\"); }\n");
  const ReadinessResult MENTIONS =
      ProfilerRegistry::instance().checkRequest(requestFor("bpftrace", {"mentions"}), ctx());
  EXPECT_TRUE(MENTIONS.collectionReady()) << MENTIONS.report.message;
}

/** @test A script with an iterator probe is unsupported, before anything runs */
TEST_F(BpfCheckTest, BpftraceIteratorScriptIsUnsupported) {
  for (const auto& [NAME, TEXT, PROBE] :
       {std::tuple<std::string, std::string, std::string>{
            "iter_task", "iter:task { printf(\"%s\\n\", ctx->task->comm); }\n", "iter:task"},
        std::tuple<std::string, std::string, std::string>{
            "it_alias", "BEGIN { }\nit:task_file /ctx->task != 0/ { @n = count(); }\n",
            "it:task_file"}}) {
    const std::string PATH = dir_.writeFile("scripts/" + NAME + ".bt", TEXT);
    const ReadinessResult R =
        ProfilerRegistry::instance().checkRequest(requestFor("bpftrace", {NAME}), ctx());
    EXPECT_EQ(R.cause, ReadinessCause::UNSUPPORTED) << NAME << ": " << R.report.message;
    EXPECT_EQ(R.report.message, "unsupported: bpftrace script '" + NAME + "' at " + PATH +
                                    " has an iterator probe (" + PROBE +
                                    "), which bpftrace runs only as a script's single probe, so "
                                    "the run cannot append the capture window that times its "
                                    "capture");
  }
  EXPECT_TRUE(tracerPids(dir_).empty()) << "no tracer may start:\n" << dir_.log();

  dir_.writeFile("scripts/iter_mentioned.bt",
                 "// iter:task would run alone\ntracepoint:sched:sched_switch /pid == {{PID}}/ "
                 "{ printf(\"iter:task\\n\"); }\n");
  const ReadinessResult MENTIONED =
      ProfilerRegistry::instance().checkRequest(requestFor("bpftrace", {"iter_mentioned"}), ctx());
  EXPECT_TRUE(MENTIONED.collectionReady()) << MENTIONED.report.message;
}

/**
 * @test Measured repeats that end on another thread than the one they started
 * on cannot close the window, whose stop is bound to that thread: a failed
 * capture, and no tracer left
 */
TEST_F(BpfCheckTest, BpftraceCaptureEndingOnAnotherThreadFails) {
  const ReadinessResult R = check("bpftrace", ctx());
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  auto plan =
      std::make_shared<BpftracePlan>(*std::dynamic_pointer_cast<const BpftracePlan>(R.plan));
  plan->disarmWaitMs = 300;
  vernier::bench::PerfConfig cfg;
  cfg.profileTool = "bpftrace";
  cfg.artifactRoot = captures();
  const ScopedEnv LOG("FAKE_LOG", dir_.logPath());
  StderrCapture err;
  BpftraceProfiler profiler(cfg, "Bpf.OtherThread", plan);
  profiler.beforeMeasure();
  long other = -1;
  std::thread([&] {
    other = vernier::bench::bpftrace_tool::currentThreadId();
    profiler.afterMeasure(vernier::bench::Stats{});
  }).join();
  ASSERT_TRUE(profiler.captureOutcome().has_value()) << err.text();
  EXPECT_EQ(profiler.captureOutcome()->report.message,
            "unusable: script 'probe_script': the measured repeats ended on thread " +
                std::to_string(other) + ", not on thread " +
                std::to_string(vernier::bench::bpftrace_tool::currentThreadId()) +
                ", where they started and which the capture window's stop names, so the stop "
                "cannot be acknowledged");
  for (const pid_t PID : tracerPids(dir_)) {
    EXPECT_TRUE(exited(PID)) << "tracer " << PID << " outlived the failed capture";
    endIfLeft(PID);
  }
}

/**
 * @test A thread of the benchmark that takes the stop's name during the
 * measured repeats does not close the window: the stop is bound to the thread
 * that runs them
 */
TEST_F(BpfCheckTest, BpftraceBenchmarkThreadWithTheStopsNameIsNotTheStop) {
  const ReadinessResult R = check("bpftrace", ctx());
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  vernier::bench::PerfConfig cfg;
  cfg.profileTool = "bpftrace";
  cfg.artifactRoot = captures();
  const ScopedEnv LOG("FAKE_LOG", dir_.logPath());
  StderrCapture err;
  BpftraceProfiler profiler(cfg, "Bpf.NameTaken",
                            std::dynamic_pointer_cast<const BpftracePlan>(R.plan));
  profiler.beforeMeasure();
  std::thread([] {
    const vernier::bench::bpftrace_tool::ThreadNameScope NAMED(
        vernier::bench::bpftrace_tool::STOP_THREAD);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
  }).join();
  profiler.afterMeasure(vernier::bench::Stats{});
  ASSERT_TRUE(profiler.captureOutcome().has_value()) << err.text();
  EXPECT_EQ(profiler.captureOutcome()->cause, ReadinessCause::READY)
      << profiler.captureOutcome()->report.message;
}

/**
 * @test The thread that waits for the window gets its own name back, and the
 * arm thread is gone, whether the capture succeeds or fails
 */
TEST_F(BpfCheckTest, BpftraceWaitsGiveTheThreadItsNameBack) {
  const auto NAME = [] {
    std::ifstream comm("/proc/thread-self/comm");
    std::string name;
    std::getline(comm, name);
    return name;
  };
  // A joined thread leaves /proc/self/task a moment after pthread_join()
  // returns (the kernel wakes the joiner before it releases the task), so the
  // count is read until it is zero, for at most two seconds.
  const auto ARM_THREADS = [] {
    const auto COUNT = [] {
      int named = 0;
      for (const auto& task : std::filesystem::directory_iterator("/proc/self/task")) {
        std::ifstream comm(task.path() / "comm");
        std::string name;
        std::getline(comm, name);
        named += name == "vernier-arm" ? 1 : 0;
      }
      return named;
    };
    const auto UNTIL = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    int named = COUNT();
    while (named > 0 && std::chrono::steady_clock::now() < UNTIL) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      named = COUNT();
    }
    return named;
  };
  const std::string BEFORE = NAME();
  const ReadinessResult R = check("bpftrace", ctx());
  ASSERT_TRUE(R.collectionReady()) << R.report.message;
  int i = 0;
  for (const char* MODE : {"", "no-arm", "no-disarm", "early-disarm", "end-before-arm"}) {
    const WindowRun RUN =
        runWindowed(R, "Bpf.Name" + std::to_string(i++), {{"FAKE_WINDOW", MODE}}, 300, 300);
    ASSERT_TRUE(RUN.outcome.has_value()) << MODE << ": " << RUN.err;
    EXPECT_EQ(NAME(), BEFORE) << "after a capture in mode '" << MODE << "'";
    EXPECT_EQ(ARM_THREADS(), 0) << "an arm thread outlived a capture in mode '" << MODE << "'";
  }
}

/** @test An unreadable selected script is rejected before anything runs, and a run leaves no
 * folder. */
TEST_F(BpfCheckTest, BpftraceUnreadableScriptLaunchesNothing) {
  installSudoAndKill();
  ASSERT_EQ(::chmod(script_.c_str(), 0), 0);
  const struct Restore {
    std::string path;
    ~Restore() { (void)::chmod(path.c_str(), 0644); }
  } RESTORE{script_};
  if (::access(script_.c_str(), R_OK) == 0) {
    GTEST_SKIP() << "this user can read a file with mode 000 (root)";
  }
  for (const std::map<std::string, std::string>& extra :
       {std::map<std::string, std::string>{},
        std::map<std::string, std::string>{{"BENCH_SUDO", "1"}}}) {
    const ReadinessResult R = check("bpftrace", ctx(extra));
    EXPECT_EQ(R.cause, ReadinessCause::UNUSABLE);
    EXPECT_FALSE(R.collectionReady());
    EXPECT_EQ(R.report.message, "unusable: bpftrace script 'probe_script' at " + script_ +
                                    " cannot be read: Permission denied");
    EXPECT_EQ(R.report.hint, "Give this user read access to " + script_ +
                                 ", or select a script it can read with --bpf.");
  }
  // A run of the same request: a no-op profiler, no capture folder, and not
  // one bpftrace (or sudo) invocation, not even --version.
  vernier::bench::PerfConfig cfg;
  cfg.profileTool = "bpftrace";
  cfg.bpfScripts = {"probe_script"};
  cfg.artifactRoot = dir_.path() + "/captures";
  {
    StderrCapture quiet;
    auto profiler = ProfilerRegistry::instance().make("bpftrace", cfg, "Bpf.Unreadable", ctx());
    ASSERT_NE(profiler, nullptr);
    EXPECT_EQ(profiler->artifactDir(), "");
    profiler->beforeMeasure();
    profiler->afterMeasure(vernier::bench::Stats{});
    EXPECT_NE(quiet.text().find("cannot be read: Permission denied"), std::string::npos);
  }
  EXPECT_FALSE(std::filesystem::exists(cfg.artifactRoot)) << "a rejected request left a folder";
  EXPECT_TRUE(dir_.logLines("bpftrace").empty()) << dir_.log();
  EXPECT_TRUE(dir_.logLines("sudo").empty()) << dir_.log();
}

/** @test A probe copy that cannot be written is reported as the probe copy, not as the script. */
TEST_F(BpfCheckTest, BpftraceProbeCopyUnwritable) {
  const std::string ABSENT = dir_.path() + "/absent";
  const ReadinessResult R = check("bpftrace", ctx({{"TMPDIR", ABSENT}}));
  EXPECT_EQ(R.cause, ReadinessCause::UNUSABLE);
  EXPECT_EQ(R.report.message, "unusable: cannot write the probe copy of script 'probe_script' in "
                              "a new directory under " +
                                  ABSENT);
  EXPECT_EQ(R.report.hint, "Point TMPDIR at a writable directory, or make /tmp writable.");
  EXPECT_TRUE(tracerPids(dir_).empty()) << "no tracer may start:\n" << dir_.log();
}

/* ----------------------------- offcpu ----------------------------- */

namespace {

/** @brief A file of the readiness fixtures: the dumps are real bpftrace output from the rig. */
std::string offCpuFixture(const std::string& name) {
  return std::string{VERNIER_READINESS_FIXTURE_DIR} + "/" + name;
}

/** @brief @p text as a regular expression that matches it literally. */
std::string literal(const std::string& text) {
  static const std::regex SPECIAL(R"([.^$|()\[\]{}*+?\\])");
  return std::regex_replace(text, SPECIAL, R"(\$&)");
}

/** @brief What the check says of its arm witness, the arm thread's id left open. */
std::string witnessed() {
  return literal(", and a copy with unbuffered output armed on this process's arm thread (pid " +
                 std::to_string(::getpid()) + ", thread ") +
         "[0-9]+\\)";
}

} // namespace

/**
 * @test offcpu runs as the current user by default: the launch's script with
 * a self-exit added, on this process; no tracer outlives the check.
 */
TEST_F(BpfCheckTest, OffCpuCurrentUserAttaches) {
  installSudoAndKill();
  const ReadinessResult R = check("offcpu", ctx({{"PERF_BPF_SUDO", "1"}}));
  EXPECT_EQ(R.report.status, EnvReport::Status::Ok) << R.report.message;
  EXPECT_TRUE(std::regex_match(
      R.report.message,
      std::regex(literal("the off-CPU script, with a 5 s self-exit added, stayed running for the "
                         "1500 ms start grace as the current user and stopped on SIGINT (probe "
                         "with " +
                         bpftrace_ + ")") +
                 witnessed() + literal("; not checked: the run's capture"))))
      << R.report.message;
  EXPECT_TRUE(dir_.logLines("sudo").empty()) << "PERF_BPF_SUDO does not apply to offcpu";
  const std::vector<InlineCall> CALLS = inlineCalls(dir_, "bpftrace");
  ASSERT_EQ(CALLS.size(), 2U) << "the probe and the check's copy\n" << dir_.log();
  const std::vector<InlineCall> PROBES = probeCalls(CALLS);
  ASSERT_EQ(PROBES.size(), 1U) << dir_.log();
  EXPECT_EQ(PROBES.front().options, "-B none ");
  EXPECT_NE(PROBES.front().program.find("\n" + ATTACH_LINE_PROGRAM + "\ninterval:s:5 { exit(); }"),
            std::string::npos)
      << PROBES.front().program;
  EXPECT_EQ(PROBES.front().target, ::getpid());
  EXPECT_TRUE(gone(PROBES.front().pid)) << "the probe tracer outlived the check";
  const std::vector<InlineCall> WITNESS = checkCopies(CALLS);
  ASSERT_EQ(WITNESS.size(), 1U) << dir_.log();
  EXPECT_EQ(WITNESS.front().options, "-B none ");
  EXPECT_NE(WITNESS.front().program.find("\ninterval:s:5 { exit(); }"), std::string::npos)
      << WITNESS.front().program;
  EXPECT_EQ(WITNESS.front().target, ::getpid());
  EXPECT_TRUE(gone(WITNESS.front().pid)) << "the check's copy outlived the check";
  const auto PLAN = std::dynamic_pointer_cast<const OffCpuPlan>(R.plan);
  ASSERT_NE(PLAN, nullptr);
  EXPECT_EQ(PLAN->route.bpftrace, bpftrace_);
}

/**
 * @test offcpu with BENCH_SUDO goes through sudo. sudo refusing the probe, a
 * command the run never runs, is unverified and names both commands; the
 * request stays runnable, and the check does not try its second copy, which
 * the grant would refuse alike.
 */
TEST_F(BpfCheckTest, OffCpuSudoRoute) {
  installSudoAndKill();
  const ReadinessResult OK = check("offcpu", ctx({{"BENCH_SUDO", "yes"}}));
  EXPECT_EQ(OK.report.status, EnvReport::Status::Ok) << OK.report.message;
  EXPECT_TRUE(std::regex_match(
      OK.report.message,
      std::regex(literal("the off-CPU script, with a 5 s self-exit added, stayed running for the "
                         "1500 ms start grace through sudo -n (BENCH_SUDO=yes) and stopped on "
                         "SIGINT through sudo -n kill (probe with " +
                         bpftrace_ + ")") +
                 witnessed() +
                 literal("; not checked: the grant for the run's own command (" + bpftrace_ +
                         " -B none -e <the off-CPU script> <benchmark pid>), SIGTERM and SIGKILL "
                         "through sudo, and the run's capture"))))
      << OK.report.message;
  EXPECT_EQ(probeCalls(inlineCalls(dir_, "sudo -n -- " + bpftrace_)).size(), 1U) << dir_.log();
  const ReadinessResult REFUSED =
      check("offcpu", ctx({{"BENCH_SUDO", "yes"}, {"FAKE_SUDO_DENY", "-e"}}));
  EXPECT_EQ(REFUSED.cause, ReadinessCause::UNVERIFIED);
  EXPECT_TRUE(REFUSED.collectionReady());
  EXPECT_EQ(REFUSED.report.message,
            "unverified: sudo -n refused the probe command " + bpftrace_ +
                " -B none -e <the off-CPU script with an attach line and a 5 s self-exit> " +
                std::to_string(::getpid()) + ": sudo: a password is required; the run executes " +
                bpftrace_ +
                " -B none -e <the off-CPU script> <benchmark pid> instead, which only the run can "
                "try");
  EXPECT_EQ(checkCopies(inlineCalls(dir_, "sudo -n -- " + bpftrace_)).size(), 1U)
      << "the check's copy runs for the first check only, not after the grant refused the "
         "probe\n"
      << dir_.log();
}

/**
 * @test The off-CPU script shares bpftrace's attach hints, and they hold for
 * it: a missing probe names no script to select (offcpu runs one embedded
 * script), and a current user bpftrace refuses is offered root, directly or
 * through a scoped grant, not a capability bpftrace refuses as well.
 */
TEST_F(BpfCheckTest, OffCpuAttachFailureHintsHoldForIt) {
  installSudoAndKill();
  const ReadinessResult UNSUPPORTED = check("offcpu", ctx({{"FAKE_BPFTRACE_MODE", "unsupported"}}));
  EXPECT_EQ(UNSUPPORTED.cause, ReadinessCause::UNSUPPORTED);
  EXPECT_EQ(UNSUPPORTED.report.message, "unsupported: the off-CPU script: stdin:1:1-36: ERROR: "
                                        "tracepoint not found: syscalls:sys_enter_write");
  EXPECT_EQ(UNSUPPORTED.report.hint, UNSUPPORTED_PROBE_HINT);
  const ReadinessResult DENIED = check("offcpu", ctx({{"FAKE_BPFTRACE_MODE", "eperm"}}));
  EXPECT_EQ(DENIED.cause, ReadinessCause::DENIED);
  EXPECT_EQ(DENIED.report.hint, "Set BENCH_SUDO=1 with a scoped sudoers grant for " + bpftrace_ +
                                    " and " + kill_ + ", or run as root.");
}

/**
 * @test The off-CPU check shares the probe: a tracer still compiling when its
 * longer grace ends, which then fails with bpftrace's error, reads as the same
 * failure at its start, whether SIGINT would have ended it or it takes none.
 */
TEST_F(BpfCheckTest, OffCpuFailureWhileStartingReadsAsAtTheStart) {
  const ReadinessResult AT_START = check("offcpu", ctx({{"FAKE_BPFTRACE_MODE", "unsupported"}}));
  ASSERT_EQ(AT_START.cause, ReadinessCause::UNSUPPORTED) << AT_START.report.message;
  for (const char* INT : {"", "ignore"}) {
    const ReadinessResult LATE = check("offcpu", ctx({{"FAKE_BPFTRACE_MODE", "late-unsupported"},
                                                      {"FAKE_FAIL_AFTER_S", "2"},
                                                      {"FAKE_INT", INT}}));
    EXPECT_EQ(LATE.report.status, EnvReport::Status::Error)
        << "FAKE_INT=" << INT << ": " << LATE.report.message;
    EXPECT_EQ(LATE.cause, AT_START.cause) << "FAKE_INT=" << INT;
    EXPECT_EQ(LATE.report.message, AT_START.report.message) << "FAKE_INT=" << INT;
    EXPECT_EQ(LATE.report.hint, AT_START.report.hint) << "FAKE_INT=" << INT;
  }
}

/**
 * @test The off-CPU probe ending itself before its stop is refused the same
 * way; its script is the backend's own, so the hint is to run it by hand.
 */
TEST_F(BpfCheckTest, OffCpuProbeEndingItselfSoonIsRefused) {
  const ReadinessResult R =
      check("offcpu", ctx({{"FAKE_BPFTRACE_MODE", "end-early"}, {"FAKE_END_AFTER_S", "0.05"}}));
  EXPECT_EQ(R.cause, ReadinessCause::UNUSABLE) << R.report.message;
  std::smatch match;
  ASSERT_TRUE(std::regex_match(
      R.report.message, match,
      std::regex("unusable: the off-CPU script: the probe tracer ended by itself with status 0 "
                 "after ([0-9]+) ms, before the check stopped it: the check stops a probe "
                 "once it has attached, 1500 ms after its start at the earliest, and a "
                 "script that ends itself sooner cannot be checked")))
      << R.report.message;
  EXPECT_GE(std::stoll(match[1].str()), 50);
  EXPECT_LE(std::stoll(match[1].str()), 5100);
  EXPECT_EQ(R.report.hint, "Run the script by hand with " + bpftrace_ + " to see why it ends.");
}

/**
 * @test Without a temporary directory for the probe's output the check cannot
 * see the probe attach: it starts no tracer and reports the request
 * unverified, still runnable.
 */
TEST_F(BpfCheckTest, OffCpuWithoutATemporaryDirectoryIsUnverified) {
  const std::string ABSENT = dir_.path() + "/absent";
  const ReadinessResult R = check("offcpu", ctx({{"TMPDIR", ABSENT}}));
  EXPECT_EQ(R.cause, ReadinessCause::UNVERIFIED) << R.report.message;
  EXPECT_TRUE(R.collectionReady());
  EXPECT_EQ(R.report.message,
            "unverified: the off-CPU script: the check has no temporary directory for the probe "
            "tracer's output, so it cannot see the tracer attach; only the run can show whether "
            "it attaches");
  EXPECT_EQ(R.report.hint, "Point TMPDIR at a writable directory, or make /tmp writable.");
  EXPECT_TRUE(tracerPids(dir_).empty()) << "no tracer may start:\n" << dir_.log();
}

/**
 * @test The off-CPU probe, too, is stopped only once it prints its attach
 * line: a good one that takes past the grace to attach is ready.
 */
TEST_F(BpfCheckTest, OffCpuSlowAttachIsStoppedOnceAttached) {
  const Watched W =
      checkWatched("offcpu", ctx({{"FAKE_BPFTRACE_MODE", "slow-attach"}, {"FAKE_ATTACH_S", "2.5"}}),
                   std::chrono::seconds(30));
  ASSERT_TRUE(W.returned) << "the check did not return within 30 s";
  EXPECT_EQ(W.result.report.status, EnvReport::Status::Ok) << W.result.report.message;
  EXPECT_GE(W.elapsed, std::chrono::milliseconds(2500)) << "stopped before its attach line";
  const std::vector<InlineCall> CALLS = probeCalls(inlineCalls(dir_, "bpftrace"));
  ASSERT_EQ(CALLS.size(), 1U) << dir_.log();
  EXPECT_TRUE(gone(CALLS.front().pid) || exited(CALLS.front().pid))
      << "the probe tracer outlived the check";
  endIfLeft(CALLS.front().pid);
}

/**
 * @test The probe is the launch's own script, bound to no thread, with the
 * attach line and the self-exit appended; the check's copy is that script
 * bound to its own arm thread, with the self-exit; the run's binds its arm
 * thread and the thread that runs it, and has no interval. All three run
 * through the same route, on the same process, with unbuffered output.
 */
TEST_F(BpfCheckTest, OffCpuProbeIsTheRunsScriptWithASelfExit) {
  installSudoAndKill();
  const std::map<std::string, std::string> POLICY{{"BENCH_SUDO", "1"}};
  const ReadinessResult R = check("offcpu", ctx(POLICY));
  ASSERT_EQ(R.report.status, EnvReport::Status::Ok) << R.report.message;
  std::map<std::string, std::string> run = POLICY;
  run["FAKE_BPFTRACE_OUTPUT"] = offCpuFixture("offcpu_dump.txt");
  const std::string ERR = runPlanned("offcpu", R, "OffCpu.Same", run);
  EXPECT_NE(ERR.find("[offcpu] stacks written to " + captures() + "/OffCpu.Same.offcpu/offcpu.txt"),
            std::string::npos)
      << ERR;
  const std::vector<InlineCall> CALLS = inlineCalls(dir_, "sudo -n -- " + bpftrace_);
  ASSERT_EQ(CALLS.size(), 3U) << "the probe, the check's copy and the run\n" << dir_.log();
  const InlineCall& PROBE = CALLS[0];
  const InlineCall& WITNESS = CALLS[1];
  const InlineCall& RUN = CALLS[2];
  // One script, bound to other threads: what differs once the ids are set
  // aside is the additions.
  const auto UNBOUND = [](const std::string& program) {
    const std::string ARM = std::regex_replace(
        program, std::regex("tid == [0-9]+ && comm == \"vernier-arm\""), "<arm>");
    return std::regex_replace(ARM, std::regex("tid == [0-9]+ && comm == \"vernier-stop\""),
                              "<stop>");
  };
  EXPECT_EQ(UNBOUND(PROBE.program),
            UNBOUND(RUN.program) + "\n" + ATTACH_LINE_PROGRAM + "\ninterval:s:5 { exit(); }");
  EXPECT_EQ(UNBOUND(WITNESS.program), UNBOUND(RUN.program) + "\ninterval:s:5 { exit(); }");
  EXPECT_EQ(RUN.program.find("interval"), std::string::npos) << RUN.program;
  EXPECT_EQ(boundThread(PROBE.program, "vernier-arm"), 0) << PROBE.program;
  EXPECT_EQ(boundThread(PROBE.program, "vernier-stop"), 0) << PROBE.program;
  EXPECT_GT(boundThread(WITNESS.program, "vernier-arm"), 0) << WITNESS.program;
  EXPECT_EQ(boundThread(WITNESS.program, "vernier-stop"), 0) << WITNESS.program;
  EXPECT_GT(boundThread(RUN.program, "vernier-arm"), 0) << RUN.program;
  EXPECT_NE(boundThread(RUN.program, "vernier-arm"), ::getpid()) << RUN.program;
  EXPECT_EQ(boundThread(RUN.program, "vernier-stop"),
            vernier::bench::bpftrace_tool::currentThreadId())
      << RUN.program;
  for (const InlineCall* CALL : {&PROBE, &WITNESS, &RUN}) {
    EXPECT_EQ(CALL->options, "-B none ");
    EXPECT_EQ(CALL->target, ::getpid());
  }
}

/**
 * @test The reviewer's inverse grant: a policy refusing any program that
 * carries a self-exit (the probe) and allowing the run's command. The request
 * stays runnable (unverified), and the run starts, stops and captures.
 */
TEST_F(BpfCheckTest, OffCpuRunAllowedProbeRefused) {
  installSudoAndKill();
  const std::map<std::string, std::string> POLICY{{"BENCH_SUDO", "1"},
                                                  {"FAKE_SUDO_DENY", "interval:"}};
  const ReadinessResult R = check("offcpu", ctx(POLICY));
  ASSERT_EQ(R.cause, ReadinessCause::UNVERIFIED) << R.report.message;
  ASSERT_TRUE(R.collectionReady());
  std::map<std::string, std::string> run = POLICY;
  run["FAKE_BPFTRACE_OUTPUT"] = offCpuFixture("offcpu_dump.txt");
  const std::string ERR = runPlanned("offcpu", R, "OffCpu.Allowed", run);
  EXPECT_NE(ERR.find("[offcpu] stacks written to "), std::string::npos) << ERR;
  EXPECT_EQ(ERR.find("could not"), std::string::npos) << ERR;
}

/**
 * @test A grant that allows the probe but refuses the run's command: the
 * check is ready, says the run's grant was not checked, and the run reports
 * the refusal of the command it attempted and writes no stacks.
 */
TEST_F(BpfCheckTest, OffCpuProbeAllowedRunRefused) {
  installSudoAndKill();
  const std::string SELF = std::to_string(::getpid());
  // The run's script ends "exit();\n}\n" before its pid; the probe's ends with
  // its interval, so only the run's command ends like this.
  const std::map<std::string, std::string> POLICY{{"BENCH_SUDO", "1"},
                                                  {"FAKE_SUDO_DENY", "exit();\n}\n " + SELF + "$"}};
  const ReadinessResult R = check("offcpu", ctx(POLICY));
  ASSERT_EQ(R.report.status, EnvReport::Status::Ok) << R.report.message;
  EXPECT_NE(R.report.message.find("not checked: the grant for the run's own command"),
            std::string::npos)
      << R.report.message;
  const std::string ERR = runPlanned("offcpu", R, "OffCpu.Refused", POLICY);
  EXPECT_NE(ERR.find("[offcpu] the tracer ended before it armed the capture: denied: sudo -n "
                     "refused " +
                     bpftrace_ + " -B none -e <the off-CPU script> " + SELF +
                     ": sudo: a password is required"),
            std::string::npos)
      << ERR;
  EXPECT_EQ(ERR.find("stacks written"), std::string::npos) << ERR;
}

/**
 * @test offcpu judges its tracer's stop by the same rule as bpftrace: stacks
 * are written only when the tracer exits with status 0. One that exits 42
 * with an error at the stop, or ignores SIGINT and dies of the SIGTERM that
 * follows, is reported with how it ended, and no stacks are claimed.
 */
TEST_F(BpfCheckTest, OffCpuStacksWrittenOnlyWhenTheTracerExitsCleanly) {
  const ReadinessResult R = check("offcpu", ctx());
  ASSERT_EQ(R.report.status, EnvReport::Status::Ok) << R.report.message;
  const std::string FLUSH_ERROR =
      runPlanned("offcpu", R, "OffCpu.FlushError", {{"FAKE_WINDOW", "flush-error"}});
  EXPECT_NE(FLUSH_ERROR.find("[offcpu] the off-CPU script: the tracer exited with status 42 after "
                             "SIGINT: ERROR: failed to flush report; its output may be "
                             "incomplete\n"),
            std::string::npos)
      << FLUSH_ERROR;
  EXPECT_EQ(FLUSH_ERROR.find("stacks written"), std::string::npos) << FLUSH_ERROR;
  const std::string NOT_HANDLED =
      runPlanned("offcpu", R, "OffCpu.TermNotHandled", {{"FAKE_BPFTRACE_MODE", "ignore-int-run"}});
  EXPECT_NE(NOT_HANDLED.find("[offcpu] the off-CPU script: the tracer had not ended after "
                             "SIGINT, then ended on signal " +
                             std::to_string(SIGTERM) +
                             " after SIGTERM, with nothing on its stderr; its output may be "
                             "incomplete\n"),
            std::string::npos)
      << NOT_HANDLED;
  EXPECT_EQ(NOT_HANDLED.find("stacks written"), std::string::npos) << NOT_HANDLED;
  const std::string CLEAN =
      runPlanned("offcpu", R, "OffCpu.CleanStop",
                 {{"FAKE_BPFTRACE_OUTPUT", offCpuFixture("offcpu_dump.txt")}});
  EXPECT_NE(CLEAN.find("[offcpu] stacks written to " + captures() +
                       "/OffCpu.CleanStop.offcpu/offcpu.txt (27 sleeping switch-outs)\n"),
            std::string::npos)
      << CLEAN;
  EXPECT_EQ(CLEAN.find("the tracer"), std::string::npos) << CLEAN;
  for (const InlineCall& CALL : inlineCalls(dir_, "bpftrace")) {
    EXPECT_TRUE(exited(CALL.pid)) << "tracer " << CALL.pid << " outlived the run";
    endIfLeft(CALL.pid);
  }
}

/**
 * @test offcpu claims its stacks only after a clean exit it observed: with
 * SIGCHLD ignored, or with SA_NOCLDWAIT, its tracer's status is discarded, and
 * a clean stop is reported as one whose end could not be observed, with no
 * stacks claimed, while its check, whose probe tracer's end it cannot observe
 * either, warns; with SIGCHLD at its default action the same stop claims
 * them.
 */
TEST_F(BpfCheckTest, OffCpuStacksClaimedOnlyOnAnObservedCleanExit) {
  using Policy = ChildReaping::Policy;
  const ReadinessResult R = check("offcpu", ctx());
  ASSERT_EQ(R.report.status, EnvReport::Status::Ok) << R.report.message;
  const std::vector<std::pair<Policy, std::string>> POLICIES{
      {Policy::IGNORED,
       "this process ignores SIGCHLD, so the system discards its children's exit statuses"},
      {Policy::NO_CHILD_WAIT, "this process sets SA_NOCLDWAIT for SIGCHLD, so the system "
                              "discards its children's exit statuses"}};
  int run = 0;
  for (const auto& [POLICY, WHY] : POLICIES) {
    std::string err;
    ReadinessResult checked;
    {
      const ChildReaping REAPING(POLICY);
      ASSERT_TRUE(REAPING.ok());
      checked = check("offcpu", ctx());
      err = runPlanned("offcpu", R, "OffCpu.Unobserved" + std::to_string(run++));
    }
    EXPECT_EQ(checked.cause, ReadinessCause::UNVERIFIED) << checked.report.message;
    EXPECT_EQ(
        checked.report.message,
        "unverified: the off-CPU script: the probe tracer's end could not be observed: " + WHY +
            "; a run here cannot observe its tracer's end either, so its captures will not "
            "count as complete");
    EXPECT_EQ(checked.report.hint,
              "Leave SIGCHLD at its default action, without SA_NOCLDWAIT, and wait only for this "
              "program's own children while the profiler runs, so the tracer's end can be read.");
    EXPECT_NE(err.find("[offcpu] the off-CPU script: the tracer's end could not be observed: " +
                       WHY + "; its output may be incomplete\n"),
              std::string::npos)
        << err;
    EXPECT_EQ(err.find("stacks written"), std::string::npos) << err;
  }
  const std::string READ = runPlanned("offcpu", R, "OffCpu.Observed",
                                      {{"FAKE_BPFTRACE_OUTPUT", offCpuFixture("offcpu_dump.txt")}});
  EXPECT_NE(READ.find("[offcpu] stacks written to "), std::string::npos) << READ;
  for (const InlineCall& CALL : inlineCalls(dir_, "bpftrace")) {
    EXPECT_TRUE(exited(CALL.pid)) << "tracer " << CALL.pid << " outlived the run";
    endIfLeft(CALL.pid);
  }
}

/**
 * @test An off-CPU capture that claims no stacks fails the run with its cause:
 * a tracer whose end this process could not observe (SIGCHLD ignored, or
 * SA_NOCLDWAIT) and one that exits at its start are each recorded once, for
 * their case, with what the backend printed, and the run then ends with
 * status 4 once its tests pass. The control, a tracer seen to end its stop
 * with status 0, writes its stacks, records nothing, and the run ends with
 * status 0.
 */
TEST_F(BpfCheckTest, OffCpuCaptureWithoutStacksFailsTheRun) {
  using Policy = ChildReaping::Policy;
  const ReadinessResult R = check("offcpu", ctx());
  ASSERT_EQ(R.report.status, EnvReport::Status::Ok) << R.report.message;
  const std::string IGNORED =
      "this process ignores SIGCHLD, so the system discards its children's exit statuses";
  const std::string NO_WAIT = "this process sets SA_NOCLDWAIT for SIGCHLD, so the system "
                              "discards its children's exit statuses";
  const auto UNOBSERVED = [](const std::string& why) {
    return "completion: unusable: the off-CPU script: the tracer's end could not be observed: " +
           why + "; its output may be incomplete";
  };
  struct Case {
    std::string test;
    Policy policy;
    std::string mode;
    std::string message; ///< The recorded failure's message; empty for none.
  };
  const std::vector<Case> CASES{
      {"OffCpu.Outcome.Clean", Policy::DEFAULT, "", ""},
      {"OffCpu.Outcome.Ignored", Policy::IGNORED, "", UNOBSERVED(IGNORED)},
      {"OffCpu.Outcome.NoWait", Policy::NO_CHILD_WAIT, "", UNOBSERVED(NO_WAIT)},
      {"OffCpu.Outcome.Refused", Policy::DEFAULT, "eperm",
       "denied: the off-CPU script could not attach as the current user: ERROR: bpftrace "
       "currently only supports running as the root user."},
  };
  ProfilerRegistry& registry = ProfilerRegistry::instance();
  vernier::bench::PerfConfig cfg;
  cfg.profileTool = "offcpu";
  for (const Case& C : CASES) {
    std::map<std::string, std::string> env{
        {"FAKE_BPFTRACE_OUTPUT", offCpuFixture("offcpu_dump.txt")}};
    if (!C.mode.empty()) {
      env["FAKE_BPFTRACE_MODE"] = C.mode;
    }
    registry.resetFailures();
    std::string err;
    {
      const ChildReaping REAPING(C.policy);
      ASSERT_TRUE(REAPING.ok());
      err = runPlanned("offcpu", R, C.test, env);
    }
    std::vector<ProfileFailure> failed;
    int status = -1;
    {
      const StderrCapture QUIET;
      failed = registry.failures();
      status = registry.finishRun(cfg, 0, 1);
    }
    registry.resetFailures();
    if (C.message.empty()) {
      EXPECT_TRUE(failed.empty()) << C.test << ": " << failed.front().result.report.message;
      EXPECT_EQ(status, 0) << C.test;
      EXPECT_NE(err.find("[offcpu] stacks written to "), std::string::npos) << C.test << ":\n"
                                                                            << err;
      continue;
    }
    ASSERT_EQ(failed.size(), 1U) << C.test << ":\n" << err;
    EXPECT_EQ(failed[0].backend, "offcpu") << C.test;
    EXPECT_EQ(failed[0].test, C.test);
    EXPECT_EQ(failed[0].result.report.message, C.message) << C.test;
    EXPECT_EQ(status, 4) << C.test;
    EXPECT_EQ(err.find("stacks written"), std::string::npos) << C.test << ":\n" << err;
    EXPECT_NE(err.find("[FAIL] Profiler 'offcpu' (" + C.test + "): " + C.message + "\n"),
              std::string::npos)
        << C.test << ":\n"
        << err;
  }
  for (const InlineCall& CALL : inlineCalls(dir_, "bpftrace")) {
    EXPECT_TRUE(exited(CALL.pid)) << "tracer " << CALL.pid << " outlived the run";
    endIfLeft(CALL.pid);
  }
}

/**
 * @test Every stop signal refused: denied (the run's stop would be refused
 * alike), and the self-exit ends the probe within its bound; the check
 * returns only after that, with no tracer alive.
 */
TEST_F(BpfCheckTest, OffCpuRefusedStopEndsBySelfExit) {
  installSudoAndKill();
  const Watched W = checkWatched("offcpu", ctx({{"BENCH_SUDO", "1"}, {"FAKE_SUDO_DENY", "kill -"}}),
                                 std::chrono::seconds(30));
  ASSERT_TRUE(W.returned) << "the check did not return within 30 s";
  EXPECT_EQ(W.result.cause, ReadinessCause::DENIED);
  EXPECT_EQ(W.result.report.message.rfind("denied: cleanup: sudo -n refused " + kill_ + " -2 ", 0),
            0U)
      << W.result.report.message;
  EXPECT_EQ(W.result.report.message.find("still runs"), std::string::npos)
      << W.result.report.message;
  const std::vector<InlineCall> CALLS = inlineCalls(dir_, "bpftrace");
  ASSERT_EQ(CALLS.size(), 1U) << dir_.log();
  EXPECT_TRUE(gone(CALLS.front().pid)) << "the probe tracer outlived the check";
  EXPECT_LT(W.elapsed, std::chrono::milliseconds(1500 + 5000 + 10000));
  endIfLeft(CALLS.front().pid);
}

/**
 * @test The reviewer's case: the target's exit is never seen (as across a pid
 * namespace) and every stop signal is refused. The self-exit does not depend
 * on the target, so the probe still ends within its bound and the check
 * returns with no tracer alive.
 */
TEST_F(BpfCheckTest, OffCpuUnseenTargetExitStillEnds) {
  installSudoAndKill();
  const Watched W = checkWatched("offcpu",
                                 ctx({{"BENCH_SUDO", "1"},
                                      {"FAKE_SUDO_DENY", "kill -"},
                                      {"FAKE_BPFTRACE_MODE", "ignore-target"}}),
                                 std::chrono::seconds(30));
  ASSERT_TRUE(W.returned) << "the check did not return within 30 s";
  EXPECT_EQ(W.result.cause, ReadinessCause::DENIED);
  EXPECT_EQ(W.result.report.message.find("still runs"), std::string::npos)
      << W.result.report.message;
  const std::vector<InlineCall> CALLS = inlineCalls(dir_, "bpftrace");
  ASSERT_EQ(CALLS.size(), 1U) << dir_.log();
  EXPECT_TRUE(gone(CALLS.front().pid)) << "the probe tracer outlived the check";
  EXPECT_LT(W.elapsed, std::chrono::milliseconds(1500 + 5000 + 10000));
  endIfLeft(CALLS.front().pid);
}

/**
 * @test Slow attachment and refused stops: the self-exit counts from the
 * attach, 3 s after the start here, and the check still waits it out.
 */
TEST_F(BpfCheckTest, OffCpuSlowAttachWithRefusedStopEnds) {
  installSudoAndKill();
  const Watched W = checkWatched("offcpu",
                                 ctx({{"BENCH_SUDO", "1"},
                                      {"FAKE_SUDO_DENY", "kill -"},
                                      {"FAKE_BPFTRACE_MODE", "slow-attach"},
                                      {"FAKE_ATTACH_S", "3"}}),
                                 std::chrono::seconds(30));
  ASSERT_TRUE(W.returned) << "the check did not return within 30 s";
  EXPECT_EQ(W.result.cause, ReadinessCause::DENIED);
  EXPECT_EQ(W.result.report.message.find("still runs"), std::string::npos)
      << W.result.report.message;
  const std::vector<InlineCall> CALLS = inlineCalls(dir_, "bpftrace");
  ASSERT_EQ(CALLS.size(), 1U) << dir_.log();
  EXPECT_TRUE(gone(CALLS.front().pid)) << "the probe tracer outlived the check";
  EXPECT_GE(W.elapsed, std::chrono::milliseconds(3000 + 5000 - 500))
      << "ended before its self-exit";
  EXPECT_LT(W.elapsed, std::chrono::milliseconds(1500 + 5000 + 10000));
  endIfLeft(CALLS.front().pid);
}

/** @test sudo failing whatever the arguments is denied for offcpu too. */
TEST_F(BpfCheckTest, OffCpuSudoItselfFailingIsDenied) {
  installSudoAndKill();
  const std::string NNP = "sudo: The \"no new privileges\" flag is set, which prevents sudo from "
                          "running as root.";
  const ReadinessResult R = check("offcpu", ctx({{"BENCH_SUDO", "1"}, {"FAKE_SUDO_FAIL", NNP}}));
  EXPECT_EQ(R.cause, ReadinessCause::DENIED);
  EXPECT_EQ(R.report.message,
            "denied: sudo -n failed for " + bpftrace_ +
                " -B none -e <the off-CPU script with an attach line and a 5 s self-exit> " +
                std::to_string(::getpid()) + ": " + NNP);
}

/** @test offcpu denied as the current user says how to get access. */
TEST_F(BpfCheckTest, OffCpuCurrentUserDenied) {
  installSudoAndKill();
  const ReadinessResult R = check("offcpu", ctx({{"FAKE_BPFTRACE_MODE", "eperm"}}));
  EXPECT_EQ(R.cause, ReadinessCause::DENIED);
  EXPECT_EQ(R.report.message.rfind("denied: the off-CPU script could not attach as the current "
                                   "user: ERROR:",
                                   0),
            0U)
      << R.report.message;
  EXPECT_EQ(R.report.hint.rfind("Set BENCH_SUDO=1 with a scoped sudoers grant", 0), 0U);
}

/**
 * @test The run's exit probe matches only the thread whose id is the
 * benchmark's pid, its main thread: sched_process_exit fires for every
 * exiting thread, so a worker's exit must not end the trace. The fake
 * cannot evaluate a predicate; this reads the program the run launched.
 */
TEST_F(BpfCheckTest, OffCpuExitProbeMatchesTheMainThreadOnly) {
  const ReadinessResult R = check("offcpu", ctx());
  ASSERT_EQ(R.report.status, EnvReport::Status::Ok) << R.report.message;
  (void)runPlanned("offcpu", R, "OffCpu.ExitProbe");
  const std::vector<InlineCall> CALLS = runLaunches(inlineCalls(dir_, "bpftrace"));
  ASSERT_EQ(CALLS.size(), 1U) << "the run\n" << dir_.log();
  const InlineCall& RUN = CALLS.back();
  EXPECT_EQ(RUN.target, ::getpid());
  const std::regex EXIT_PROBE("tracepoint:sched:sched_process_exit /([^/]*)/");
  std::vector<std::string> predicates;
  for (std::sregex_iterator it(RUN.program.begin(), RUN.program.end(), EXIT_PROBE), end; it != end;
       ++it) {
    predicates.push_back((*it)[1].str());
  }
  ASSERT_EQ(predicates.size(), 1U) << RUN.program;
  EXPECT_EQ(predicates.front(), "tid == $1") << RUN.program;
}

/**
 * @test The switch-out probe counts a thread only when it goes to sleep,
 * prev_state 1 (S) or 2 (D): a task preempted in user space reports 0, one
 * preempted in the kernel 256 and an exiting one 16, and none of them waits
 * for anything. The fake cannot evaluate a predicate; this reads the program
 * the run launched, whose only test of the state must be that one.
 */
TEST_F(BpfCheckTest, OffCpuCountsSleepingSwitchOutsOnly) {
  const ReadinessResult R = check("offcpu", ctx());
  ASSERT_EQ(R.report.status, EnvReport::Status::Ok) << R.report.message;
  (void)runPlanned("offcpu", R, "OffCpu.SleepsOnly");
  const std::vector<InlineCall> CALLS = runLaunches(inlineCalls(dir_, "bpftrace"));
  ASSERT_EQ(CALLS.size(), 1U) << "the run\n" << dir_.log();
  const std::string& PROGRAM = CALLS.back().program;
  std::size_t uses = 0;
  for (std::size_t at = PROGRAM.find("prev_state"); at != std::string::npos;
       at = PROGRAM.find("prev_state", at + 1)) {
    ++uses;
  }
  EXPECT_EQ(uses, 2U) << PROGRAM;
  EXPECT_NE(PROGRAM.find("(args->prev_state == 1 || args->prev_state == 2)"), std::string::npos)
      << PROGRAM;
}

namespace {

/** @brief The calling thread's id, from /proc/thread-self ("<pid>/task/<tid>"). */
long ownThreadId() {
  const std::string LINK = std::filesystem::read_symlink("/proc/thread-self").string();
  return std::stol(LINK.substr(LINK.rfind('/') + 1));
}

/** @brief True in the host's PID namespace, as the shared capture window reads it. */
bool hostPidNamespace() { return vernier::bench::bpftrace_tool::foreignPidNamespace().empty(); }

/** @brief The sentence offcpu adds to a report in the PID namespace @p link names. */
std::string foreignNamespaceSentence(const std::string& link) {
  return "this process runs in PID namespace " + link +
         ", not the host's, and offcpu traces only from the host's PID view";
}

/** @brief The remedy offcpu gives in a PID namespace other than the host's. */
const char* const NAMESPACE_REMEDY =
    "Run the benchmark on the host, or in a container started with --pid=host.";

/**
 * @brief A reading of this process's PID namespace a case runs under: the
 * plan's own reader, or a namespace substituted for it.
 */
struct NamespaceReading {
  const char* name; ///< For the trace and the capture's test name.
  std::optional<vernier::bench::bpftrace_tool::PidNamespaceId> ns; ///< Empty: the plan's own.
};

/** @brief The host's PID namespace, whose inode the kernel fixes at 0xEFFFFFFC. */
const NamespaceReading HOST_READING{
    "Host", vernier::bench::bpftrace_tool::PidNamespaceId{true, 0xEFFFFFFCUL, "pid:[4026531836]"}};

/** @brief A PID namespace other than the host's, as a container's process reads it. */
const NamespaceReading CONTAINER_READING{"Container", vernier::bench::bpftrace_tool::PidNamespaceId{
                                                          true, 4026532284UL, "pid:[4026532284]"}};

/** @brief The plan's own reading of this process's namespace, then the two substituted. */
const std::vector<NamespaceReading> NAMESPACE_READINGS{
    {"Read", std::nullopt}, HOST_READING, CONTAINER_READING};

/** @brief True when @p reading is the host's PID namespace. */
bool hostReading(const NamespaceReading& reading) {
  return reading.ns ? vernier::bench::bpftrace_tool::foreignPidNamespace(*reading.ns).empty()
                    : hostPidNamespace();
}

/** @brief What @p reading links to when it is not the host's namespace. */
std::string readingLink(const NamespaceReading& reading) {
  return reading.ns ? vernier::bench::bpftrace_tool::foreignPidNamespace(*reading.ns)
                    : vernier::bench::bpftrace_tool::foreignPidNamespace();
}

/** @brief One acknowledgement line's numbers, or an empty vector when @p output has none. */
std::vector<long> ackNumbers(const std::string& output, const std::string& prefix) {
  std::istringstream lines(output);
  std::string line;
  while (std::getline(lines, line)) {
    if (line.rfind(prefix, 0) == 0) {
      std::istringstream fields(line.substr(prefix.size()));
      std::vector<long> numbers;
      long n = 0;
      while (fields >> n) {
        numbers.push_back(n);
      }
      return numbers;
    }
  }
  return {};
}

/**
 * @brief Captures through the armed window: one capture at a time, with its
 * report, its outcome and the output it left, from a ready decision whose
 * waits a test may shorten.
 */
class OffCpuCaptureTest : public BpfCheckTest {
protected:
  struct Captured {
    std::string err;
    std::optional<ReadinessResult> outcome;
    std::string dir;
    std::string outputPath;
    std::string output;
    std::chrono::milliseconds startTook{0}; ///< How long beforeMeasure() took.
    std::chrono::milliseconds stopTook{0};  ///< How long afterMeasure() took.
  };

  /** @brief A ready decision in this fixture's context, with @p policy added. */
  ReadinessResult decided(const std::map<std::string, std::string>& policy = {}) {
    const ReadinessResult R = check("offcpu", ctx(policy));
    EXPECT_TRUE(R.collectionReady()) << R.report.message;
    return R;
  }

  /**
   * @brief @p decision with a plan that waits @p armMs to arm and @p disarmMs
   * to disarm; a decision without a plan as it is, so that its capture starts
   * nothing and the test's own checks fail.
   */
  static ReadinessResult withWaits(const ReadinessResult& decision, int armMs, int disarmMs) {
    const auto DECIDED = std::dynamic_pointer_cast<const OffCpuPlan>(decision.plan);
    if (!DECIDED) {
      return decision;
    }
    auto plan = std::make_shared<OffCpuPlan>(*DECIDED);
    plan->armWaitMs = armMs;
    plan->disarmWaitMs = disarmMs;
    ReadinessResult changed = decision;
    changed.plan = plan;
    return changed;
  }

  /**
   * @brief @p decision with a plan that reads @p reading's PID namespace; a
   * decision without a plan, or the plan's own reading, as it is.
   */
  static ReadinessResult withReading(const ReadinessResult& decision,
                                     const NamespaceReading& reading) {
    const auto DECIDED = std::dynamic_pointer_cast<const OffCpuPlan>(decision.plan);
    if (!DECIDED || !reading.ns) {
      return decision;
    }
    auto plan = std::make_shared<OffCpuPlan>(*DECIDED);
    plan->pidNamespace = [NS = *reading.ns] { return NS; };
    ReadinessResult changed = decision;
    changed.plan = plan;
    return changed;
  }

  /**
   * @brief The branch @p reading takes in @p outcome, a capture's that no
   * tracer armed for: in the host's PID namespace unusable, its message
   * ending with @p tail and its remedy @p hostRemedy; in another
   * unsupported, the sentence naming the namespace after @p tail, and the
   * namespace's remedy.
   */
  static void expectNamespaceBranch(const ReadinessResult& outcome, const NamespaceReading& reading,
                                    const std::string& tail, const std::string& hostRemedy) {
    const bool HOST = hostReading(reading);
    EXPECT_EQ(outcome.cause, HOST ? ReadinessCause::UNUSABLE : ReadinessCause::UNSUPPORTED);
    EXPECT_TRUE(outcome.report.message.ends_with(
        HOST ? tail : tail + "; " + foreignNamespaceSentence(readingLink(reading))))
        << outcome.report.message;
    EXPECT_EQ(outcome.report.hint, HOST ? hostRemedy : std::string{NAMESPACE_REMEDY});
  }

  /**
   * @brief @p decision with a plan whose stops run in @p context (a sudo
   * policy of their own); a decision without a plan as it is.
   */
  static ReadinessResult withStopContext(const ReadinessResult& decision,
                                         const ReadinessContext& context) {
    const auto DECIDED = std::dynamic_pointer_cast<const OffCpuPlan>(decision.plan);
    if (!DECIDED) {
      return decision;
    }
    auto plan = std::make_shared<OffCpuPlan>(*DECIDED);
    plan->context = std::make_shared<const ReadinessContext>(context);
    ReadinessResult changed = decision;
    changed.plan = plan;
    return changed;
  }

  /**
   * @brief One capture of @p testName from @p decision's plan, with @p env
   * in the environment the tracer inherits; @p beforeStop runs once the
   * capture has started, @p afterStop once it has stopped, before the
   * profiler is destroyed.
   */
  Captured capture(
      const ReadinessResult& decision, const std::string& testName,
      const std::map<std::string, std::string>& env = {},
      const std::function<void()>& beforeStop = [] {},
      const std::function<void()>& afterStop = [] {}) const {
    vernier::bench::PerfConfig cfg;
    cfg.profileTool = "offcpu";
    cfg.artifactRoot = captures();
    std::vector<std::unique_ptr<ScopedEnv>> scoped;
    scoped.push_back(std::make_unique<ScopedEnv>("FAKE_LOG", dir_.logPath()));
    for (const auto& [KEY, VALUE] : env) {
      scoped.push_back(std::make_unique<ScopedEnv>(KEY.c_str(), VALUE));
    }
    Captured out;
    out.dir = captures() + "/" + testName + ".offcpu";
    out.outputPath = out.dir + "/offcpu.txt";
    StderrCapture err;
    {
      OffCpuProfiler profiler(cfg, testName,
                              std::dynamic_pointer_cast<const OffCpuPlan>(decision.plan));
      const auto STARTED = std::chrono::steady_clock::now();
      profiler.beforeMeasure();
      const auto MEASURED = std::chrono::steady_clock::now();
      beforeStop();
      const auto STOPPING = std::chrono::steady_clock::now();
      profiler.afterMeasure(vernier::bench::Stats{});
      out.startTook = std::chrono::duration_cast<std::chrono::milliseconds>(MEASURED - STARTED);
      out.stopTook = std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::now() - STOPPING);
      afterStop();
      out.outcome = profiler.captureOutcome();
    }
    out.err = err.text();
    out.output = fileText(out.outputPath);
    return out;
  }

  /** @brief The pid of the last tracer a run launched, from the fake's log (-1 if none). */
  pid_t lastRunTracer() const {
    const std::vector<InlineCall> RUNS = runLaunches(inlineCalls(dir_, "bpftrace"));
    return RUNS.empty() ? -1 : RUNS.back().pid;
  }
};

} // namespace

/**
 * @test Every way a capture fails is the run's failure, recorded once for its
 * case: at the collection stage while nothing is captured (the tracer is
 * refused or ends before its arm, never arms, arms for other ids, or prints a
 * stop line first), at the completion stage once it armed (a stop line before
 * the stop, none, or one for other ids; one without its count; an end before
 * the stop, or one not seen to be status 0; an output gone or a dump cut
 * short), whose message then starts "completion: ". finishRun() ends a run
 * whose tests passed with status 4 after each; a capture with sleeps, or with
 * none, records nothing and ends it with status 0.
 */
TEST_F(OffCpuCaptureTest, EveryFailureFailsTheRunAtItsStage) {
  struct Case {
    std::string test;
    std::map<std::string, std::string> env;
    std::optional<ReadinessStage> stage; ///< The failure's stage; none for a capture.
    int armMs = 5000;
    int disarmMs = 3000;
    ChildReaping::Policy reaping = ChildReaping::Policy::DEFAULT;
  };
  const std::string DUMP = offCpuFixture("offcpu_dump.txt");
  const auto WITH = [&DUMP](std::map<std::string, std::string> env) {
    env.emplace("FAKE_BPFTRACE_OUTPUT", DUMP);
    return env;
  };
  const ReadinessStage COLLECTED = ReadinessStage::COLLECTION;
  const ReadinessStage COMPLETED = ReadinessStage::COMPLETION;
  const std::vector<Case> CASES{
      {"OffCpu.Fails.Written", WITH({}), std::nullopt},
      {"OffCpu.Fails.Zero",
       {{"FAKE_BPFTRACE_OUTPUT", offCpuFixture("offcpu_dump_zero.txt")}},
       std::nullopt},
      {"OffCpu.Fails.Refused", WITH({{"FAKE_BPFTRACE_MODE", "eperm"}}), COLLECTED},
      {"OffCpu.Fails.EndBeforeArm", WITH({{"FAKE_WINDOW", "end-before-arm"}}), COLLECTED},
      {"OffCpu.Fails.NoArm", WITH({{"FAKE_WINDOW", "no-arm"}}), COLLECTED, 300},
      {"OffCpu.Fails.WrongArm", WITH({{"FAKE_WINDOW", "wrong-arm"}}), COLLECTED},
      {"OffCpu.Fails.WrongPid", WITH({{"FAKE_WINDOW", "wrong-pid"}}), COLLECTED},
      {"OffCpu.Fails.StopFirst", WITH({{"FAKE_WINDOW", "disarm-first-only"}}), COLLECTED},
      {"OffCpu.Fails.EarlyStop", WITH({{"FAKE_WINDOW", "early-disarm"}}), COMPLETED},
      {"OffCpu.Fails.NoStop", WITH({{"FAKE_WINDOW", "no-disarm"}}), COMPLETED, 5000, 300},
      {"OffCpu.Fails.WrongStop", WITH({{"FAKE_WINDOW", "wrong-disarm"}}), COMPLETED},
      {"OffCpu.Fails.NoCount", WITH({{"FAKE_OFFCPU_RECORDED", "none"}}), COMPLETED},
      {"OffCpu.Fails.EndBeforeStop", WITH({{"FAKE_WINDOW", "end-after-arm"}}), COMPLETED},
      {"OffCpu.Fails.Died", WITH({{"FAKE_WINDOW", "die-after-arm"}}), COMPLETED},
      {"OffCpu.Fails.Unobserved", WITH({}), COMPLETED, 5000, 3000, ChildReaping::Policy::IGNORED},
      {"OffCpu.Fails.Gone", WITH({{"FAKE_WINDOW", "remove-output"}}), COMPLETED},
      {"OffCpu.Fails.Cut",
       {{"FAKE_BPFTRACE_OUTPUT", offCpuFixture("offcpu_dump_cut.txt")},
        {"FAKE_OFFCPU_RECORDED", "27"}},
       COMPLETED},
  };
  ProfilerRegistry& registry = ProfilerRegistry::instance();
  vernier::bench::PerfConfig cfg;
  cfg.profileTool = "offcpu";
  const ReadinessResult DECIDED = decided();
  for (const Case& C : CASES) {
    SCOPED_TRACE(C.test);
    registry.resetFailures();
    Captured captured;
    {
      const ChildReaping REAPING(C.reaping);
      ASSERT_TRUE(REAPING.ok());
      captured = capture(withWaits(DECIDED, C.armMs, C.disarmMs), C.test, C.env);
    }
    std::vector<ProfileFailure> failed;
    int status = -1;
    {
      const StderrCapture QUIET;
      failed = registry.failures();
      status = registry.finishRun(cfg, 0, 1);
    }
    registry.resetFailures();
    ASSERT_TRUE(captured.outcome.has_value()) << captured.err;
    if (!C.stage) {
      EXPECT_EQ(captured.outcome->report.status, EnvReport::Status::Ok) << captured.err;
      EXPECT_TRUE(failed.empty()) << failed.front().result.report.message;
      EXPECT_EQ(status, 0);
      continue;
    }
    EXPECT_EQ(captured.outcome->report.status, EnvReport::Status::Error) << captured.err;
    ASSERT_EQ(failed.size(), 1U) << captured.err;
    EXPECT_EQ(failed[0].backend, "offcpu");
    EXPECT_EQ(failed[0].test, C.test);
    EXPECT_EQ(failed[0].result.stage, *C.stage) << failed[0].result.report.message;
    EXPECT_EQ(failed[0].result.report.message, captured.outcome->report.message);
    EXPECT_EQ(failed[0].result.report.message.rfind("completion: ", 0) == 0,
              *C.stage == ReadinessStage::COMPLETION)
        << failed[0].result.report.message;
    EXPECT_EQ(status, 4);
    EXPECT_EQ(captured.err.find("stacks written"), std::string::npos) << captured.err;
  }
}

/**
 * @test A capture the tracer armed and disarmed for this process, whose dump
 * holds its switch-outs, is written: the acknowledgements carry this
 * process's pid, the arm thread's id (not the main thread's) and the
 * stopping thread's id with the tracer's count. The dump is real bpftrace
 * 0.23.2 output from the rig.
 */
TEST_F(OffCpuCaptureTest, WithSleepsIsWritten) {
  const Captured C = capture(decided(), "OffCpu.Sleeps",
                             {{"FAKE_BPFTRACE_OUTPUT", offCpuFixture("offcpu_dump.txt")}});
  ASSERT_TRUE(C.outcome.has_value()) << C.err;
  EXPECT_EQ(C.outcome->report.status, EnvReport::Status::Ok) << C.err;
  EXPECT_EQ(C.outcome->cause, ReadinessCause::READY);
  EXPECT_EQ(C.outcome->report.message,
            "stacks written to " + C.outputPath + " (27 sleeping switch-outs)");
  EXPECT_NE(C.err.find("[offcpu] stacks written to " + C.outputPath + " (27 sleeping switch-outs)"),
            std::string::npos)
      << C.err;
  const std::vector<long> ARMED = ackNumbers(C.output, "offcpu armed ");
  ASSERT_EQ(ARMED.size(), 2U) << C.output;
  EXPECT_EQ(ARMED[0], ::getpid());
  EXPECT_NE(ARMED[1], ::getpid()) << "the arm thread is not the main thread";
  const std::vector<long> DISARMED = ackNumbers(C.output, "offcpu disarmed ");
  ASSERT_EQ(DISARMED.size(), 3U) << C.output;
  EXPECT_EQ(DISARMED[0], ::getpid());
  EXPECT_EQ(DISARMED[1], ownThreadId()) << "the thread that stops the capture disarms it";
  EXPECT_EQ(DISARMED[2], 27);
  EXPECT_TRUE(gone(lastRunTracer())) << "the tracer outlived its capture";
}

/**
 * @test A measured window that ends by an exception, run through the harness
 * as a benchmark runs it: the exception reaches the caller as it was thrown,
 * nothing is published, and by then the window's tracer has ended; its
 * capture is neither read nor published, then or when the case ends ("stacks
 * written" never printed), no failure is recorded, and one line says so.
 */
TEST_F(OffCpuCaptureTest, AbortEndsTheCaptureUnpublished) {
  const HarnessEnvironment ENV(*this);
  const ScopedEnv DUMP("FAKE_BPFTRACE_OUTPUT", offCpuFixture("offcpu_dump.txt"));
  ProfilerRegistry& registry = ProfilerRegistry::instance();
  registry.resetFailures();
  (void)vernier::bench::PerfRegistry::instance().takeAll();
  StderrCapture err;
  pid_t tracer = -1;
  {
    vernier::bench::PerfCase pc =
        vernier::bench::makePerfCaseWithProfiler("OffCpu.Aborted", harnessConfig("offcpu"));
    try {
      pc.measured([] { throw WindowFailed{8}; });
      ADD_FAILURE() << "the window's exception did not reach the caller";
    } catch (const WindowFailed& failed) {
      EXPECT_EQ(failed.mark, 8) << "another exception reached the caller";
    }
    // While the case lives, as a benchmark that caught the exception keeps it.
    tracer = lastRunTracer();
    ASSERT_NE(tracer, -1) << dir_.log();
    EXPECT_TRUE(gone(tracer)) << "the window's tracer " << tracer
                              << " still runs after the window ended";
  }
  endIfLeft(tracer);
  EXPECT_FALSE(vernier::bench::PerfRegistry::instance().take().has_value())
      << "the aborted window published a row";
  const std::vector<ProfileFailure> FAILED = registry.failures();
  EXPECT_TRUE(FAILED.empty()) << FAILED.front().result.report.message;
  registry.resetFailures();
  const std::string TEXT = err.text();
  EXPECT_EQ(TEXT.find("stacks written"), std::string::npos) << TEXT;
  EXPECT_NE(TEXT.find("[offcpu] the measured window ended by an exception: what its tracer "
                      "wrote in " +
                      captures() + "/OffCpu.Aborted.offcpu is not published\n"),
            std::string::npos)
      << TEXT;
}

/**
 * @test A capture the tracer armed and disarmed in which no thread slept is
 * a verified zero: its own line, never "stacks written", and Ok. The dump
 * is the rig's for such a window.
 */
TEST_F(OffCpuCaptureTest, WithNoSleepIsAVerifiedZero) {
  const Captured C = capture(decided(), "OffCpu.Zero",
                             {{"FAKE_BPFTRACE_OUTPUT", offCpuFixture("offcpu_dump_zero.txt")}});
  ASSERT_TRUE(C.outcome.has_value()) << C.err;
  EXPECT_EQ(C.outcome->report.status, EnvReport::Status::Ok) << C.err;
  EXPECT_EQ(C.outcome->report.message,
            "no thread of this process went to sleep while the capture was armed; the tracer's "
            "output is in " +
                C.outputPath);
  EXPECT_EQ(C.err.find("stacks written"), std::string::npos) << C.err;
  const std::vector<long> DISARMED = ackNumbers(C.output, "offcpu disarmed ");
  ASSERT_FALSE(DISARMED.empty()) << C.output;
  EXPECT_EQ(DISARMED.back(), 0) << C.output;
}

/**
 * @test A dump cut inside an @offcpu_blocks entry is incomplete, the output
 * kept: the rig's dump cut short, the tracer having counted its 27.
 */
TEST_F(OffCpuCaptureTest, DumpCutShortIsIncomplete) {
  const Captured C = capture(decided(), "OffCpu.Cut",
                             {{"FAKE_BPFTRACE_OUTPUT", offCpuFixture("offcpu_dump_cut.txt")},
                              {"FAKE_OFFCPU_RECORDED", "27"}});
  ASSERT_TRUE(C.outcome.has_value()) << C.err;
  EXPECT_EQ(C.outcome->report.status, EnvReport::Status::Error);
  EXPECT_EQ(C.outcome->cause, ReadinessCause::UNUSABLE);
  EXPECT_EQ(C.outcome->report.message, "completion: unusable: the tracer's output " + C.outputPath +
                                           " is incomplete: an @offcpu_blocks entry of its dump "
                                           "is cut short");
  EXPECT_EQ(C.err.find("stacks written"), std::string::npos) << C.err;
  EXPECT_FALSE(C.output.empty()) << "the output is kept";
}

/**
 * @test A dump that ends before the @recorded line of a tracer that counted
 * switch-outs is incomplete; so is one with that line and no entry.
 */
TEST_F(OffCpuCaptureTest, DumpWithoutWhatTheTracerRecordedIsIncomplete) {
  const Captured ENDLESS = capture(decided(), "OffCpu.Endless",
                                   {{"FAKE_BPFTRACE_OUTPUT", offCpuFixture("offcpu_dump_zero.txt")},
                                    {"FAKE_OFFCPU_RECORDED", "5"}});
  ASSERT_TRUE(ENDLESS.outcome.has_value()) << ENDLESS.err;
  EXPECT_EQ(ENDLESS.outcome->report.message,
            "completion: unusable: the tracer's output " + ENDLESS.outputPath +
                " is incomplete: the tracer recorded 5 sleeping switch-outs, and its dump ends "
                "before the @recorded line that counts them");
  const std::string EMPTY =
      dir_.writeFile("dump_without_entries.txt", "\n\n@armed: 2\n@recorded: 5\n\n");
  const Captured NONE = capture(decided(), "OffCpu.None",
                                {{"FAKE_BPFTRACE_OUTPUT", EMPTY}, {"FAKE_OFFCPU_RECORDED", "5"}});
  ASSERT_TRUE(NONE.outcome.has_value()) << NONE.err;
  EXPECT_EQ(NONE.outcome->report.message,
            "completion: unusable: the tracer's output " + NONE.outputPath +
                " is incomplete: the tracer recorded 5 sleeping switch-outs, and its dump holds "
                "no @offcpu_blocks entry");
  EXPECT_EQ(ENDLESS.err.find("no thread of this process"), std::string::npos) << ENDLESS.err;
  EXPECT_EQ(NONE.err.find("no thread of this process"), std::string::npos) << NONE.err;
}

/** @test An output that cannot be read after the stop is reported with the path and the error. */
TEST_F(OffCpuCaptureTest, UnreadableOutputIsInvalid) {
  const Captured C = capture(decided(), "OffCpu.Gone",
                             {{"FAKE_BPFTRACE_OUTPUT", offCpuFixture("offcpu_dump.txt")},
                              {"FAKE_WINDOW", "remove-output"}});
  ASSERT_TRUE(C.outcome.has_value()) << C.err;
  EXPECT_EQ(C.outcome->report.status, EnvReport::Status::Error);
  EXPECT_EQ(C.outcome->report.message, "completion: unusable: the tracer's output " + C.outputPath +
                                           " could not be read: No such file or directory");
  EXPECT_EQ(C.err.find("stacks written"), std::string::npos) << C.err;
}

/**
 * @test A tracer that ends by itself after it armed, before the stop (a trace
 * that ended at a worker's exit), misses the end of the measured region; one
 * that ends at the stop without acknowledging it shows nothing of that end.
 */
TEST_F(OffCpuCaptureTest, TracerEndingBeforeTheStopIsIncomplete) {
  const Captured C = capture(decided(), "OffCpu.Early",
                             {{"FAKE_BPFTRACE_OUTPUT", offCpuFixture("offcpu_dump.txt")},
                              {"FAKE_WINDOW", "end-after-arm"}},
                             [&] { awaitExit(lastRunTracer()); });
  ASSERT_TRUE(C.outcome.has_value()) << C.err;
  EXPECT_EQ(C.outcome->report.status, EnvReport::Status::Error);
  EXPECT_EQ(C.outcome->cause, ReadinessCause::UNUSABLE);
  EXPECT_EQ(C.outcome->report.message, "completion: unusable: the tracer ended by itself before "
                                       "the stop (exit status 0); it misses the "
                                       "end of the measured region; the capture in " +
                                           C.dir + " is incomplete");
  EXPECT_EQ(C.err.find("stacks written"), std::string::npos) << C.err;
  EXPECT_NE(C.output.find("offcpu armed "), std::string::npos) << "the output is kept";
  const Captured AT = capture(
      decided(), "OffCpu.AtStop",
      {{"FAKE_BPFTRACE_OUTPUT", offCpuFixture("offcpu_dump.txt")}, {"FAKE_WINDOW", "end-at-stop"}});
  ASSERT_TRUE(AT.outcome.has_value()) << AT.err;
  EXPECT_EQ(AT.outcome->cause, ReadinessCause::UNUSABLE);
  EXPECT_EQ(AT.outcome->report.message,
            "completion: unusable: the tracer ended by itself before the stop (exit status 0); it "
            "had not acknowledged the stop, so nothing shows that it covers the end of the "
            "measured region; the capture in " +
                AT.dir + " is incomplete");
  EXPECT_EQ(AT.err.find("stacks written"), std::string::npos) << AT.err;
}

/**
 * @test A tracer that does not exit 0 once stopped (bpftrace exits 0 after it
 * printed its maps) leaves the capture incomplete, whatever its output holds:
 * the shared judgment of a tracer's end says how it ended, once, and its
 * verdict is the capture's.
 */
TEST_F(OffCpuCaptureTest, TracerEndingBadlyOnTheStopIsIncomplete) {
  const Captured C = capture(decided(), "OffCpu.Bad",
                             {{"FAKE_BPFTRACE_OUTPUT", offCpuFixture("offcpu_dump.txt")},
                              {"FAKE_BPFTRACE_MODE", "silent-status"}});
  ASSERT_TRUE(C.outcome.has_value()) << C.err;
  EXPECT_EQ(C.outcome->report.status, EnvReport::Status::Error);
  const std::string ENDED = "the off-CPU script: the tracer exited with status 3 after SIGINT, "
                            "with nothing on its stderr; its output may be incomplete";
  EXPECT_EQ(C.outcome->report.message, "completion: unusable: " + ENDED);
  EXPECT_EQ(C.outcome->report.hint,
            "bpftrace exits with status 0 once it has printed its maps; its error output is in " +
                C.dir + "/offcpu.err.txt.");
  EXPECT_NE(C.err.find("[offcpu] " + ENDED + "\n"), std::string::npos) << C.err;
  EXPECT_EQ(C.err.find("[offcpu] unusable"), std::string::npos)
      << "the failure is printed once, by the shared judgment\n"
      << C.err;
  EXPECT_EQ(C.err.find("stacks written"), std::string::npos) << C.err;
  EXPECT_NE(C.output.find("offcpu disarmed "), std::string::npos) << "the output is kept";
}

/**
 * @test A tracer that ends before it arms is an attach failure, classified
 * from its messages as the check classifies them: here a missing tracepoint.
 */
TEST_F(OffCpuCaptureTest, TracerEndingBeforeTheArmIsAnAttachFailure) {
  const Captured C = capture(decided(), "OffCpu.NoAttach", {{"FAKE_BPFTRACE_MODE", "unsupported"}});
  ASSERT_TRUE(C.outcome.has_value()) << C.err;
  EXPECT_EQ(C.outcome->cause, ReadinessCause::UNSUPPORTED);
  EXPECT_EQ(C.outcome->report.message,
            "unsupported: the off-CPU script: stdin:1:1-36: ERROR: tracepoint not found: "
            "syscalls:sys_enter_write");
  EXPECT_NE(C.err.find("[offcpu] the tracer ended before it armed the capture: unsupported: "),
            std::string::npos)
      << C.err;
}

/**
 * @test An arm acknowledged for another thread (the main thread instead of
 * the arm thread) is no capture: the tracer does not see this process's
 * threads as the process does. In the host's PID namespace the report says
 * so with its remedy; in another it names that namespace. The case runs
 * with the namespace the plan reads here, then with each substituted.
 */
TEST_F(OffCpuCaptureTest, ArmAckForAnotherThreadIsTheWrongTarget) {
  const ReadinessResult DECIDED = decided();
  for (const NamespaceReading& READING : NAMESPACE_READINGS) {
    SCOPED_TRACE(READING.name);
    const Captured C = capture(
        withReading(DECIDED, READING), std::string{"OffCpu.Wrong"} + READING.name,
        {{"FAKE_WINDOW", "wrong-arm"}, {"FAKE_BPFTRACE_OUTPUT", offCpuFixture("offcpu_dump.txt")}});
    ASSERT_TRUE(C.outcome.has_value()) << C.err;
    EXPECT_EQ(C.outcome->report.status, EnvReport::Status::Error);
    const std::string PID = std::to_string(::getpid());
    EXPECT_NE(C.outcome->report.message.find("no capture: the tracer armed for pid " + PID +
                                             " thread " + PID +
                                             ", not for this process's arm "
                                             "thread (pid " +
                                             PID + " thread "),
              std::string::npos)
        << C.outcome->report.message;
    expectNamespaceBranch(*C.outcome, READING, "); its output is in " + C.dir,
                          "bpftrace numbers this process's threads differently from the process "
                          "itself; offcpu traces only from the host's PID view.");
    EXPECT_EQ(C.err.find("stacks written"), std::string::npos) << C.err;
    EXPECT_TRUE(gone(lastRunTracer())) << "the unarmed tracer was not stopped";
  }
}

/**
 * @test A tracer that never acknowledges its arm is no capture, reported
 * after the plan's wait, and stopped: in the host's PID namespace as
 * unusable, with the way to see why; in another the report says so and
 * names it. The case runs with the namespace the plan reads here, then with
 * each substituted.
 */
TEST_F(OffCpuCaptureTest, TracerThatNeverArmsIsNoCapture) {
  const ReadinessResult DECIDED = withWaits(decided(), 300, 3000);
  for (const NamespaceReading& READING : NAMESPACE_READINGS) {
    SCOPED_TRACE(READING.name);
    const Captured C =
        capture(withReading(DECIDED, READING), std::string{"OffCpu.Unarmed"} + READING.name,
                {{"FAKE_WINDOW", "no-arm"}});
    ASSERT_TRUE(C.outcome.has_value()) << C.err;
    EXPECT_EQ(C.outcome->report.status, EnvReport::Status::Error);
    const std::string DETAIL =
        "no capture: the tracer did not acknowledge its arm probe within 300 ms; its output is "
        "in " +
        C.dir;
    if (hostReading(READING)) {
      EXPECT_EQ(C.outcome->cause, ReadinessCause::UNUSABLE);
      EXPECT_EQ(C.outcome->report.message, "unusable: " + DETAIL);
      EXPECT_EQ(C.outcome->report.hint,
                "bpftrace ran but did not see this process's arm thread go to sleep; see "
                "offcpu.err.txt there, and run --profile-check --profile offcpu.");
    } else {
      EXPECT_EQ(C.outcome->cause, ReadinessCause::UNSUPPORTED);
      EXPECT_EQ(C.outcome->report.message,
                "unsupported: " + DETAIL + "; " + foreignNamespaceSentence(readingLink(READING)));
      EXPECT_EQ(C.outcome->report.hint, NAMESPACE_REMEDY);
    }
    EXPECT_TRUE(gone(lastRunTracer())) << "the unarmed tracer was not stopped";
  }
}

/**
 * @test A stop the tracer does not acknowledge, in time or among the lines
 * it prints at the stop, leaves the capture's validity unestablished: an
 * Error, never "stacks written", the output kept.
 */
TEST_F(OffCpuCaptureTest, UnacknowledgedStopCannotBeVerified) {
  const Captured C = capture(
      withWaits(decided(), 5000, 300), "OffCpu.Undisarmed",
      {{"FAKE_WINDOW", "no-disarm"}, {"FAKE_BPFTRACE_OUTPUT", offCpuFixture("offcpu_dump.txt")}});
  ASSERT_TRUE(C.outcome.has_value()) << C.err;
  EXPECT_EQ(C.outcome->report.status, EnvReport::Status::Error);
  EXPECT_EQ(C.outcome->cause, ReadinessCause::UNUSABLE);
  EXPECT_EQ(C.outcome->report.message,
            "completion: unusable: capture validity could not be established: the tracer did not "
            "acknowledge "
            "the stop within 300 ms, nor in the lines it printed at the stop; its output is in " +
                C.dir);
  EXPECT_EQ(C.err.find("stacks written"), std::string::npos) << C.err;
  EXPECT_FALSE(C.output.empty()) << "the output is kept";
}

/**
 * @test A tracer that attaches late, here 2 s after its launch, later than
 * the 1.5 s start grace the check probes with, is waited for: the start
 * returns only once the tracer armed, so the measured region starts inside
 * the window, and the capture is written.
 */
TEST_F(OffCpuCaptureTest, DelayedAttachIsWaitedFor) {
  const Captured C = capture(decided(), "OffCpu.Late",
                             {{"FAKE_BPFTRACE_MODE", "slow-attach"},
                              {"FAKE_ATTACH_S", "2"},
                              {"FAKE_BPFTRACE_OUTPUT", offCpuFixture("offcpu_dump.txt")}});
  ASSERT_TRUE(C.outcome.has_value()) << C.err;
  EXPECT_EQ(C.outcome->cause, ReadinessCause::READY) << C.err;
  EXPECT_EQ(C.outcome->report.message,
            "stacks written to " + C.outputPath + " (27 sleeping switch-outs)");
  EXPECT_GE(C.startTook, std::chrono::milliseconds(2000))
      << "the start returned before the tracer armed";
  const std::vector<long> ARMED = ackNumbers(C.output, "offcpu armed ");
  ASSERT_FALSE(ARMED.empty()) << C.output;
  EXPECT_EQ(ARMED.front(), ::getpid()) << C.output;
}

/**
 * @test The count a capture reports is the sum of its dump's stack entries,
 * not the count the tracer's stop line carries: count() loses an increment
 * when two CPUs create one entry at once, which leaves the entries short of
 * @recorded. The dump is offcpu_dump.txt with its last entry's count
 * lowered from 10 to 8, 25 in all under "@recorded: 27", and the stop line
 * counts 27.
 */
TEST_F(OffCpuCaptureTest, ReportedCountIsTheStacksSum) {
  std::string dump = fileText(offCpuFixture("offcpu_dump.txt"));
  const std::string LAST_ENTRY_END = ", proto2]: 10\n@offcpu_ns[";
  const std::size_t AT = dump.find(LAST_ENTRY_END);
  ASSERT_NE(AT, std::string::npos) << "the fixture's last entry does not count 10";
  dump.replace(AT, LAST_ENTRY_END.size(), ", proto2]: 8\n@offcpu_ns[");
  ASSERT_NE(dump.find("\n@recorded: 27\n"), std::string::npos) << dump;
  const std::string SHORT = dir_.writeFile("offcpu_dump_short.txt", dump);
  const Captured C = capture(decided(), "OffCpu.Short",
                             {{"FAKE_BPFTRACE_OUTPUT", SHORT}, {"FAKE_OFFCPU_RECORDED", "27"}});
  ASSERT_TRUE(C.outcome.has_value()) << C.err;
  EXPECT_EQ(C.outcome->cause, ReadinessCause::READY) << C.err;
  EXPECT_EQ(C.outcome->report.message,
            "stacks written to " + C.outputPath + " (25 sleeping switch-outs)");
  const std::vector<long> STOP = ackNumbers(C.output, "offcpu disarmed ");
  ASSERT_EQ(STOP.size(), 3U) << C.output;
  EXPECT_EQ(STOP[2], 27) << "the stop line carries the fake's count";
}

namespace offcpu_stand_in {

/** @brief Writes the address it returns to, a point inside its caller, to @p at. */
[[gnu::noinline]] void returnAddressInto(std::uintptr_t& at) {
  at = reinterpret_cast<std::uintptr_t>(__builtin_return_address(0));
  asm volatile("" ::: "memory");
}

/** @brief A function a thread runs and leaves: @p at receives a point inside it. */
[[gnu::noinline]] void leftByItsThread(std::uintptr_t& at) {
  returnAddressInto(at);
  asm volatile("" ::: "memory");
}

} // namespace offcpu_stand_in

namespace {

/** @brief @p address as bpftrace prints a frame it found no name for. */
std::string printedAddress(std::uintptr_t address) {
  std::ostringstream text;
  text << "0x" << std::hex << address;
  return text.str();
}

/** @brief The frames of each @offcpu_blocks entry of @p output, their indentation dropped. */
std::vector<std::vector<std::string>> blockFrames(const std::string& output) {
  std::vector<std::vector<std::string>> entries;
  bool inEntry = false;
  std::istringstream lines(output);
  std::string line;
  while (std::getline(lines, line)) {
    if (line == "@offcpu_blocks[") {
      entries.emplace_back();
      inEntry = true;
    } else if (inEntry && line.rfind(", ", 0) == 0) {
      inEntry = false;
    } else if (inEntry) {
      entries.back().push_back(line.substr(line.find_first_not_of(' ')));
    }
  }
  return entries;
}

/**
 * @brief The stand-in dump for a thread that has exited by the stop, as
 * bpftrace 0.20.2 prints its stack, every frame an address and indented by
 * four: a point in the C library's pthread_mutex_lock, one in a function of
 * this test the thread ran, and one on the heap; then an entry of the main
 * thread's, one frame of which bpftrace named. @p frames receives the three
 * addresses, in that order.
 */
std::string exitedThreadDump(std::vector<std::uintptr_t>& frames, const void* heap) {
  std::uintptr_t inFunction = 0;
  std::thread(offcpu_stand_in::leftByItsThread, std::ref(inFunction)).join();
  void* const LOCK = ::dlsym(RTLD_DEFAULT, "pthread_mutex_lock");
  frames = {LOCK == nullptr ? 0 : reinterpret_cast<std::uintptr_t>(LOCK) + 8, inFunction,
            reinterpret_cast<std::uintptr_t>(heap)};
  return "\n\n@armed: 2\n@offcpu_blocks[\n    " + printedAddress(frames[0]) + "\n    " +
         printedAddress(frames[1]) + "\n    " + printedAddress(frames[2]) +
         "\n, worker]: 3\n@offcpu_blocks[\n    " + printedAddress(frames[1]) +
         "\n    std::thread::join()+36\n, main]: 2\n@offcpu_ns[1]: 5\n@recorded: 5\n";
}

/**
 * @brief The names in @p path's folder that are its own name and more after
 * a dot ("offcpu.txt.*"), sorted: what stands beside the file.
 */
std::vector<std::string> namesBeside(const std::string& path) {
  const std::filesystem::path PATH(path);
  const std::string PREFIX = PATH.filename().string() + ".";
  std::vector<std::string> names;
  for (const auto& entry : std::filesystem::directory_iterator(PATH.parent_path())) {
    const std::string NAME = entry.path().filename().string();
    if (NAME.rfind(PREFIX, 0) == 0) {
      names.push_back(NAME);
    }
  }
  std::sort(names.begin(), names.end());
  return names;
}

} // namespace

/**
 * @test The stack of a thread that has exited by the stop, as bpftrace 0.20.2
 * prints it: every frame an address, since that bpftrace names a user stack
 * only while the thread that recorded it exists. The capture names each frame that an
 * object of this process holds, "<symbol>+<offset>" as bpftrace names one,
 * from the objects' symbols, and keeps an address no object holds as it was
 * printed; an entry in which bpftrace named a frame is left as printed, and
 * so is every other line. The thread ran a function of this test, then
 * exited; the C library's pthread_mutex_lock is the other frame named.
 */
TEST_F(OffCpuCaptureTest, StackOfAnExitedThreadIsNamed) {
  const auto HEAP = std::make_unique<char[]>(64);
  std::vector<std::uintptr_t> frames;
  const std::string DUMP = exitedThreadDump(frames, HEAP.get());
  ASSERT_NE(frames[0], 0U) << "dlsym found no pthread_mutex_lock: " << ::dlerror();
  const auto FUNCTION = reinterpret_cast<std::uintptr_t>(&offcpu_stand_in::leftByItsThread);
  ASSERT_GT(frames[1], FUNCTION);
  const Captured C =
      capture(decided(), "OffCpu.ExitedThread",
              {{"FAKE_BPFTRACE_OUTPUT", dir_.writeFile("offcpu_dump_exited.txt", DUMP)}});
  ASSERT_TRUE(C.outcome.has_value()) << C.err;
  EXPECT_EQ(C.outcome->cause, ReadinessCause::READY) << C.err;
  EXPECT_EQ(C.outcome->report.message,
            "stacks written to " + C.outputPath + " (5 sleeping switch-outs)");
  const std::vector<std::vector<std::string>> ENTRIES = blockFrames(C.output);
  ASSERT_EQ(ENTRIES.size(), 2U) << C.output;
  ASSERT_EQ(ENTRIES[0].size(), 3U) << C.output;
  EXPECT_NE(ENTRIES[0][0].find("pthread_mutex_lock"), std::string::npos) << C.output;
  EXPECT_TRUE(ENTRIES[0][0].ends_with("+8")) << C.output;
  EXPECT_EQ(ENTRIES[0][1].rfind("offcpu_stand_in::leftByItsThread(", 0), 0U) << C.output;
  EXPECT_TRUE(ENTRIES[0][1].ends_with(")+" + std::to_string(frames[1] - FUNCTION))) << C.output;
  EXPECT_EQ(ENTRIES[0][2], printedAddress(frames[2])) << "an address no object holds stays";
  EXPECT_EQ(ENTRIES[1],
            (std::vector<std::string>{printedAddress(frames[1]), "std::thread::join()+36"}))
      << "an entry with a frame bpftrace named stays as printed";
  const std::size_t MAPS = C.output.find("\n\n@armed: 2\n");
  ASSERT_NE(MAPS, std::string::npos) << C.output;
  EXPECT_NE(C.output.find("\n    " + ENTRIES[0][0] + "\n    " + ENTRIES[0][1] + "\n    " +
                          ENTRIES[0][2] + "\n, worker]: 3\n"),
            std::string::npos)
      << "the frames keep their indentation:\n"
      << C.output;
  EXPECT_TRUE(C.output.ends_with("\n, main]: 2\n@offcpu_ns[1]: 5\n@recorded: 5\n")) << C.output;
  EXPECT_EQ(namesBeside(C.outputPath), std::vector<std::string>{}) << "the named copy is renamed";
}

/**
 * @test The named dump is written through a new file of its own beside the
 * tracer's output, never through one already there: a file, or an empty
 * folder, at offcpu.txt.named is left as it was, the stacks are named with
 * the permissions the tracer's output had, and nothing else stays beside it.
 */
TEST_F(OffCpuCaptureTest, NamedDumpLeavesWhatStandsBesideIt) {
  const auto HEAP = std::make_unique<char[]>(64);
  std::vector<std::uintptr_t> frames;
  const std::string DUMP = exitedThreadDump(frames, HEAP.get());
  const std::string INPUT = dir_.writeFile("offcpu_dump_exited.txt", DUMP);
  for (const bool FOLDER : {false, true}) {
    const std::string TEST = FOLDER ? "OffCpu.FolderBeside" : "OffCpu.FileBeside";
    const std::string OTHER = captures() + "/" + TEST + ".offcpu/offcpu.txt.named";
    std::filesystem::perms tracers{};
    const Captured C = capture(decided(), TEST, {{"FAKE_BPFTRACE_OUTPUT", INPUT}}, [&] {
      tracers =
          std::filesystem::status(captures() + "/" + TEST + ".offcpu/offcpu.txt").permissions();
      if (FOLDER) {
        ASSERT_TRUE(std::filesystem::create_directory(OTHER)) << OTHER;
      } else {
        std::ofstream(OTHER) << "another file\n";
      }
    });
    ASSERT_TRUE(C.outcome.has_value()) << C.err;
    EXPECT_EQ(C.outcome->report.message,
              "stacks written to " + C.outputPath + " (5 sleeping switch-outs)")
        << TEST;
    EXPECT_NE(C.output.find("pthread_mutex_lock"), std::string::npos)
        << TEST << ": the stacks are named:\n"
        << C.output;
    EXPECT_EQ(std::filesystem::status(C.outputPath).permissions(), tracers)
        << TEST << ": the tracer's output had " << static_cast<unsigned>(tracers);
    if (FOLDER) {
      EXPECT_TRUE(std::filesystem::is_directory(OTHER)) << "the folder beside the output";
    } else {
      EXPECT_EQ(fileText(OTHER), "another file\n") << "the file beside the output";
    }
    EXPECT_EQ(namesBeside(C.outputPath), std::vector<std::string>{"offcpu.txt.named"}) << TEST;
  }
}

/**
 * @test A capture whose folder refuses the named dump keeps the tracer's own
 * output and says so in its outcome, which stays ready: the stacks are
 * there, as addresses. The folder is made read-only between the start and
 * the stop; root writes anyway, so the case skips as root.
 */
TEST_F(OffCpuCaptureTest, NamedStacksThatCannotBeWrittenLeaveTheTracersOutput) {
  if (::geteuid() == 0) {
    GTEST_SKIP() << "root writes into a read-only folder";
  }
  const auto HEAP = std::make_unique<char[]>(64);
  std::vector<std::uintptr_t> frames;
  const std::string DUMP = exitedThreadDump(frames, HEAP.get());
  const std::string FOLDER = captures() + "/OffCpu.Unwritable.offcpu";
  const Captured C = capture(
      decided(), "OffCpu.Unwritable",
      {{"FAKE_BPFTRACE_OUTPUT", dir_.writeFile("offcpu_dump_exited.txt", DUMP)}},
      [&] { ASSERT_EQ(::chmod(FOLDER.c_str(), 0555), 0) << FOLDER; },
      [&] { ::chmod(FOLDER.c_str(), 0755); });
  ASSERT_TRUE(C.outcome.has_value()) << C.err;
  EXPECT_EQ(C.outcome->cause, ReadinessCause::READY) << C.err;
  EXPECT_EQ(C.outcome->report.message, "stacks written to " + C.outputPath +
                                           " (5 sleeping switch-outs); the frames it "
                                           "holds as addresses alone could not be named there: " +
                                           std::generic_category().message(EACCES));
  EXPECT_TRUE(C.output.ends_with(DUMP)) << "the tracer's output, as it wrote it:\n" << C.output;
  EXPECT_EQ(namesBeside(C.outputPath), std::vector<std::string>{});
}

/**
 * @test A dump with nothing to name is not written again: in a folder that
 * refuses writes, its capture is ready with no clause. Its one stack has a
 * frame bpftrace named. The folder is made read-only between the start and
 * the stop; root writes anyway, so the case skips as root.
 */
TEST_F(OffCpuCaptureTest, DumpWithNothingToNameIsLeftAlone) {
  if (::geteuid() == 0) {
    GTEST_SKIP() << "root writes into a read-only folder";
  }
  const std::string DUMP = "\n\n@armed: 2\n@offcpu_blocks[\n    0x10\n    start_thread+920\n"
                           ", worker]: 2\n@offcpu_ns[1]: 5\n@recorded: 2\n";
  const std::string FOLDER = captures() + "/OffCpu.NothingToName.offcpu";
  const Captured C = capture(
      decided(), "OffCpu.NothingToName",
      {{"FAKE_BPFTRACE_OUTPUT", dir_.writeFile("offcpu_dump_named.txt", DUMP)}},
      [&] { ASSERT_EQ(::chmod(FOLDER.c_str(), 0555), 0) << FOLDER; },
      [&] { ::chmod(FOLDER.c_str(), 0755); });
  ASSERT_TRUE(C.outcome.has_value()) << C.err;
  EXPECT_EQ(C.outcome->cause, ReadinessCause::READY) << C.err;
  EXPECT_EQ(C.outcome->report.message,
            "stacks written to " + C.outputPath + " (2 sleeping switch-outs)");
  EXPECT_TRUE(C.output.ends_with(DUMP));
}

/**
 * @test A named dump whose writing fails part way leaves no copy behind: the
 * tracer's output stays as it wrote it, and the outcome names the error. The
 * benchmark's file size limit is lowered between the start and the stop, its
 * SIGXFSZ ignored, so the write fails with EFBIG once the copy exists; the
 * tracer, started before, keeps its own limit.
 */
TEST_F(OffCpuCaptureTest, NamedDumpCutShortLeavesNoCopy) {
  const auto HEAP = std::make_unique<char[]>(64);
  std::vector<std::uintptr_t> frames;
  const std::string DUMP = exitedThreadDump(frames, HEAP.get());
  struct rlimit saved{};
  ASSERT_EQ(::getrlimit(RLIMIT_FSIZE, &saved), 0);
  void (*disposition)(int) = SIG_DFL;
  const Captured C = capture(
      decided(), "OffCpu.CutShort",
      {{"FAKE_BPFTRACE_OUTPUT", dir_.writeFile("offcpu_dump_exited.txt", DUMP)}},
      [&] {
        struct rlimit lowered = saved;
        lowered.rlim_cur = 16;
        disposition = std::signal(SIGXFSZ, SIG_IGN);
        ASSERT_EQ(::setrlimit(RLIMIT_FSIZE, &lowered), 0);
      },
      [&] {
        ::setrlimit(RLIMIT_FSIZE, &saved);
        std::signal(SIGXFSZ, disposition);
      });
  ASSERT_TRUE(C.outcome.has_value());
  EXPECT_EQ(C.outcome->cause, ReadinessCause::READY);
  EXPECT_EQ(C.outcome->report.message, "stacks written to " + C.outputPath +
                                           " (5 sleeping switch-outs); the frames it "
                                           "holds as addresses alone could not be named there: " +
                                           std::generic_category().message(EFBIG));
  EXPECT_TRUE(C.output.ends_with(DUMP));
  EXPECT_EQ(namesBeside(C.outputPath), std::vector<std::string>{}) << "the copy is removed";
}

/**
 * @test An arm acknowledged for the arm thread's id under another pid is no
 * capture: the thread id alone does not identify this process. In the
 * host's PID namespace the report says so with its remedy; in another it
 * names that namespace. The case runs with the namespace the plan reads
 * here, then with each substituted.
 */
TEST_F(OffCpuCaptureTest, ArmAckForAnotherProcessIsTheWrongTarget) {
  const ReadinessResult DECIDED = decided();
  for (const NamespaceReading& READING : NAMESPACE_READINGS) {
    SCOPED_TRACE(READING.name);
    const Captured C = capture(
        withReading(DECIDED, READING), std::string{"OffCpu.Foreign"} + READING.name,
        {{"FAKE_WINDOW", "wrong-pid"}, {"FAKE_BPFTRACE_OUTPUT", offCpuFixture("offcpu_dump.txt")}});
    ASSERT_TRUE(C.outcome.has_value()) << C.err;
    EXPECT_EQ(C.outcome->report.status, EnvReport::Status::Error);
    std::smatch ids;
    ASSERT_TRUE(std::regex_search(
        C.outcome->report.message, ids,
        std::regex("no capture: the tracer armed for pid " + std::to_string(::getpid() + 1) +
                   " thread ([0-9]+), not for this process's arm thread \\(pid " +
                   std::to_string(::getpid()) + " thread ([0-9]+)\\)")))
        << C.outcome->report.message;
    EXPECT_EQ(ids[1].str(), ids[2].str()) << "the acknowledged thread is the arm thread";
    expectNamespaceBranch(*C.outcome, READING, "); its output is in " + C.dir,
                          "bpftrace numbers this process's threads differently from the process "
                          "itself; offcpu traces only from the host's PID view.");
    EXPECT_EQ(C.err.find("stacks written"), std::string::npos) << C.err;
    EXPECT_TRUE(gone(lastRunTracer())) << "the unarmed tracer was not stopped";
  }
}

/**
 * @test A stop acknowledged for another thread of this process, here the arm
 * thread, leaves the capture's validity unestablished, the output kept.
 */
TEST_F(OffCpuCaptureTest, DisarmAckForAnotherThreadCannotBeVerified) {
  const Captured C = capture(decided(), "OffCpu.OtherStop",
                             {{"FAKE_WINDOW", "wrong-disarm"},
                              {"FAKE_BPFTRACE_OUTPUT", offCpuFixture("offcpu_dump.txt")}});
  ASSERT_TRUE(C.outcome.has_value()) << C.err;
  const std::vector<long> ARMED = ackNumbers(C.output, "offcpu armed ");
  ASSERT_EQ(ARMED.size(), 2U) << C.output;
  const std::string PID = std::to_string(::getpid());
  EXPECT_EQ(C.outcome->report.status, EnvReport::Status::Error);
  EXPECT_EQ(C.outcome->report.message, "completion: unusable: capture validity could not be "
                                       "established: the tracer acknowledged the "
                                       "stop for pid " +
                                           PID + " thread " + std::to_string(ownThreadId() + 1) +
                                           ", not for this process's stopping thread (pid " + PID +
                                           " thread " + std::to_string(ownThreadId()) +
                                           "); its output is in " + C.dir);
  EXPECT_EQ(C.err.find("stacks written"), std::string::npos) << C.err;
}

/** @test A stop acknowledged for the stopping thread's id under another pid cannot count. */
TEST_F(OffCpuCaptureTest, DisarmAckForAnotherProcessCannotBeVerified) {
  const Captured C = capture(decided(), "OffCpu.ForeignStop",
                             {{"FAKE_WINDOW", "wrong-disarm-pid"},
                              {"FAKE_BPFTRACE_OUTPUT", offCpuFixture("offcpu_dump.txt")}});
  ASSERT_TRUE(C.outcome.has_value()) << C.err;
  const std::string SELF = std::to_string(ownThreadId());
  EXPECT_EQ(C.outcome->report.status, EnvReport::Status::Error);
  EXPECT_EQ(C.outcome->report.message, "completion: unusable: capture validity could not be "
                                       "established: the tracer acknowledged the "
                                       "stop for pid " +
                                           std::to_string(::getpid() + 1) + " thread " + SELF +
                                           ", not for this process's stopping thread (pid " +
                                           std::to_string(::getpid()) + " thread " + SELF +
                                           "); its output is in " + C.dir);
  EXPECT_EQ(C.err.find("stacks written"), std::string::npos) << C.err;
}

/**
 * @test A stop line ahead of the arm line, even one naming this process and
 * the stopping thread, is out of order: no capture, and no wait to the arm's
 * bound.
 */
TEST_F(OffCpuCaptureTest, DisarmLineBeforeTheArmIsOutOfOrder) {
  const Captured C = capture(decided(), "OffCpu.EarlyStop",
                             {{"FAKE_WINDOW", "disarm-first-only"},
                              {"FAKE_BPFTRACE_OUTPUT", offCpuFixture("offcpu_dump.txt")}});
  ASSERT_TRUE(C.outcome.has_value()) << C.err;
  const std::string PID = std::to_string(::getpid());
  const std::string SELF = std::to_string(ownThreadId());
  const std::size_t EARLY = C.output.find("offcpu disarmed " + PID + " " + SELF + " ");
  ASSERT_NE(EARLY, std::string::npos) << C.output;
  EXPECT_LT(EARLY, C.output.find("offcpu armed ")) << C.output;
  EXPECT_EQ(C.outcome->cause, ReadinessCause::UNUSABLE);
  EXPECT_EQ(C.outcome->report.message,
            "unusable: no capture: the tracer acknowledged a stop before its arm, for pid " + PID +
                " thread " + SELF + "; its output is in " + C.dir);
  EXPECT_LT(C.startTook.count(), 4000) << "the out-of-order tracer was waited for to the bound";
  EXPECT_EQ(C.err.find("stacks written"), std::string::npos) << C.err;
  EXPECT_TRUE(gone(lastRunTracer())) << "the tracer outlived the failed capture";
}

/**
 * @test A stop line already in the output when the stop is asked for came
 * too early, even with the right ids: the window did not cover the measured
 * repeats. The capture fails without waiting for another line, and the
 * tracer is stopped.
 */
TEST_F(OffCpuCaptureTest, StopLineDuringTheMeasuredRepeatsIsOutOfOrder) {
  const Captured C = capture(decided(), "OffCpu.StopTooEarly",
                             {{"FAKE_WINDOW", "early-disarm"},
                              {"FAKE_BPFTRACE_OUTPUT", offCpuFixture("offcpu_dump.txt")}});
  ASSERT_TRUE(C.outcome.has_value()) << C.err;
  EXPECT_EQ(C.outcome->cause, ReadinessCause::UNUSABLE);
  EXPECT_EQ(C.outcome->report.message, "completion: unusable: capture validity could not be "
                                       "established: the tracer acknowledged a stop "
                                       "before the measured repeats finished, for pid " +
                                           std::to_string(::getpid()) + " thread " +
                                           std::to_string(ownThreadId()) + "; its output is in " +
                                           C.dir);
  EXPECT_EQ(C.outcome->report.hint, "The thread that runs the measured repeats may carry the name "
                                    "vernier-stop, which the capture reserves; give it another.");
  EXPECT_LT(C.stopTook.count(), 3000) << "the stop waited for a line it already had";
  EXPECT_EQ(C.err.find("stacks written"), std::string::npos) << C.err;
  EXPECT_TRUE(gone(lastRunTracer())) << "the tracer outlived the failed capture";
}

/**
 * @test Measured repeats that end on another thread than the one they started
 * on cannot close the window, whose stop is bound to that thread: a failed
 * capture, and no tracer left.
 */
TEST_F(OffCpuCaptureTest, CaptureEndingOnAnotherThreadFails) {
  const ReadinessResult R = decided();
  vernier::bench::PerfConfig cfg;
  cfg.profileTool = "offcpu";
  cfg.artifactRoot = captures();
  const ScopedEnv LOG("FAKE_LOG", dir_.logPath());
  StderrCapture err;
  OffCpuProfiler profiler(cfg, "OffCpu.OtherThread",
                          std::dynamic_pointer_cast<const OffCpuPlan>(R.plan));
  profiler.beforeMeasure();
  long other = -1;
  std::thread([&] {
    other = ownThreadId();
    profiler.afterMeasure(vernier::bench::Stats{});
  }).join();
  ASSERT_TRUE(profiler.captureOutcome().has_value()) << err.text();
  EXPECT_EQ(profiler.captureOutcome()->cause, ReadinessCause::UNUSABLE);
  EXPECT_EQ(profiler.captureOutcome()->report.message,
            "completion: unusable: capture validity could not be established: the measured repeats "
            "ended on "
            "thread " +
                std::to_string(other) + ", not on thread " + std::to_string(ownThreadId()) +
                ", where they started and which the script's stop names; its output is in " +
                captures() + "/OffCpu.OtherThread.offcpu");
  EXPECT_TRUE(gone(lastRunTracer())) << "the tracer outlived the failed capture";
}

/**
 * @test A thread of the benchmark that carries the arm's name while the
 * capture starts does not arm it: the script binds the arm to the thread the
 * capture started, whose id the arm line names.
 */
TEST_F(OffCpuCaptureTest, BenchmarkThreadWithTheArmsNameIsNotTheArm) {
  const ReadinessResult R = decided();
  vernier::bench::PerfConfig cfg;
  cfg.profileTool = "offcpu";
  cfg.artifactRoot = captures();
  const ScopedEnv LOG("FAKE_LOG", dir_.logPath());
  const ScopedEnv OUTPUT("FAKE_BPFTRACE_OUTPUT", offCpuFixture("offcpu_dump.txt"));
  StderrCapture err;
  std::promise<long> named;
  std::promise<void> release;
  std::thread holder([&named, done = release.get_future()] {
    const vernier::bench::bpftrace_tool::ThreadNameScope NAMED(
        vernier::bench::bpftrace_tool::ARM_THREAD);
    named.set_value(vernier::bench::bpftrace_tool::currentThreadId());
    done.wait();
  });
  const long HOLDER = named.get_future().get();
  std::optional<ReadinessResult> outcome;
  {
    OffCpuProfiler profiler(cfg, "OffCpu.ArmNameTaken",
                            std::dynamic_pointer_cast<const OffCpuPlan>(R.plan));
    profiler.beforeMeasure();
    release.set_value();
    holder.join();
    profiler.afterMeasure(vernier::bench::Stats{});
    outcome = profiler.captureOutcome();
  }
  const std::string OUTPUT_TEXT = fileText(captures() + "/OffCpu.ArmNameTaken.offcpu/offcpu.txt");
  ASSERT_TRUE(outcome.has_value()) << err.text();
  EXPECT_EQ(outcome->cause, ReadinessCause::READY) << outcome->report.message;
  const std::vector<long> ARMED = ackNumbers(OUTPUT_TEXT, "offcpu armed ");
  ASSERT_EQ(ARMED.size(), 2U) << OUTPUT_TEXT;
  EXPECT_NE(ARMED[1], HOLDER) << "the benchmark's thread with the arm's name armed the capture";
}

/**
 * @test A thread of the benchmark that takes the stop's name during the
 * measured repeats does not close the window: the stop is bound to the thread
 * that runs them.
 */
TEST_F(OffCpuCaptureTest, BenchmarkThreadWithTheStopsNameIsNotTheStop) {
  const ReadinessResult R = decided();
  vernier::bench::PerfConfig cfg;
  cfg.profileTool = "offcpu";
  cfg.artifactRoot = captures();
  const ScopedEnv LOG("FAKE_LOG", dir_.logPath());
  const ScopedEnv OUTPUT("FAKE_BPFTRACE_OUTPUT", offCpuFixture("offcpu_dump.txt"));
  StderrCapture err;
  OffCpuProfiler profiler(cfg, "OffCpu.StopNameTaken",
                          std::dynamic_pointer_cast<const OffCpuPlan>(R.plan));
  profiler.beforeMeasure();
  std::thread([] {
    const vernier::bench::bpftrace_tool::ThreadNameScope NAMED(
        vernier::bench::bpftrace_tool::STOP_THREAD);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
  }).join();
  profiler.afterMeasure(vernier::bench::Stats{});
  ASSERT_TRUE(profiler.captureOutcome().has_value()) << err.text();
  EXPECT_EQ(profiler.captureOutcome()->cause, ReadinessCause::READY)
      << profiler.captureOutcome()->report.message;
}

/**
 * @test A stop whose end this process could not observe (it ignores
 * SIGCHLD) is no clean end, whatever the tracer printed: the shared judgment
 * of a tracer's end says why it could not be observed, once, its verdict is
 * the capture's, and no stacks are claimed.
 */
TEST_F(OffCpuCaptureTest, StopWhoseEndCouldNotBeObservedIsIncomplete) {
  Captured C;
  {
    const ChildReaping REAPING(ChildReaping::Policy::IGNORED);
    ASSERT_TRUE(REAPING.ok());
    C = capture(decided(), "OffCpu.Unobserved",
                {{"FAKE_BPFTRACE_OUTPUT", offCpuFixture("offcpu_dump.txt")}});
  }
  ASSERT_TRUE(C.outcome.has_value()) << C.err;
  const std::string ENDED =
      "the off-CPU script: the tracer's end could not be observed: this process ignores SIGCHLD, "
      "so the system discards its children's exit statuses; its output may be incomplete";
  EXPECT_EQ(C.outcome->cause, ReadinessCause::UNUSABLE);
  EXPECT_EQ(C.outcome->report.message, "completion: unusable: " + ENDED);
  EXPECT_EQ(C.outcome->report.hint,
            "Leave SIGCHLD at its default action, without SA_NOCLDWAIT, and wait only for this "
            "program's own children while the profiler runs, so the tracer's end can be read; its "
            "output and error output are kept in " +
                C.outputPath + " and " + C.dir + "/offcpu.err.txt.");
  EXPECT_NE(C.err.find("[offcpu] " + ENDED + "\n"), std::string::npos) << C.err;
  EXPECT_EQ(C.err.find("stacks written"), std::string::npos) << C.err;
  EXPECT_NE(C.output.find("offcpu disarmed "), std::string::npos) << "the output is kept";
}

/**
 * @test A tracer that ends before it arms and says nothing on its stderr is a
 * failed start that names how it ended: its exit status where this process
 * reads it, and why that could not be observed where the system discards it.
 */
TEST_F(OffCpuCaptureTest, TracerEndingUnobservedBeforeItsArmIsAFailedStart) {
  using Policy = ChildReaping::Policy;
  const std::vector<std::pair<Policy, std::string>> CASES{
      {Policy::DEFAULT, "it ended with exit status 0 and printed nothing on stderr"},
      {Policy::IGNORED, "its end could not be observed (this process ignores SIGCHLD, so the "
                        "system discards its children's exit statuses), and it printed nothing "
                        "on stderr"},
      {Policy::NO_CHILD_WAIT, "its end could not be observed (this process sets SA_NOCLDWAIT for "
                              "SIGCHLD, so the system discards its children's exit statuses), "
                              "and it printed nothing on stderr"}};
  int run = 0;
  for (const auto& [POLICY, ENDED] : CASES) {
    Captured C;
    {
      const ChildReaping REAPING(POLICY);
      ASSERT_TRUE(REAPING.ok());
      C = capture(decided(), "OffCpu.GoneBeforeArm" + std::to_string(run++),
                  {{"FAKE_WINDOW", "end-before-arm"}});
    }
    ASSERT_TRUE(C.outcome.has_value()) << C.err;
    const std::string FAILURE = "unusable: the off-CPU script did not stay attached: " + ENDED;
    EXPECT_EQ(C.outcome->cause, ReadinessCause::UNUSABLE) << C.outcome->report.message;
    EXPECT_EQ(C.outcome->report.message, FAILURE);
    EXPECT_NE(
        C.err.find("[offcpu] the tracer ended before it armed the capture: " + FAILURE + "\n"),
        std::string::npos)
        << C.err;
  }
}

/**
 * @test A stop line without the script's count of the switch-outs it
 * recorded is not the script's acknowledgement: the capture's validity
 * cannot be established, and no stacks are claimed.
 */
TEST_F(OffCpuCaptureTest, StopLineWithoutItsCountCannotBeVerified) {
  const Captured C = capture(decided(), "OffCpu.NoCount",
                             {{"FAKE_OFFCPU_RECORDED", "none"},
                              {"FAKE_BPFTRACE_OUTPUT", offCpuFixture("offcpu_dump.txt")}});
  ASSERT_TRUE(C.outcome.has_value()) << C.err;
  const std::string PID = std::to_string(::getpid());
  EXPECT_NE(C.output.find("offcpu disarmed " + PID + " " + std::to_string(ownThreadId()) + " none"),
            std::string::npos)
      << C.output;
  EXPECT_EQ(C.outcome->cause, ReadinessCause::UNUSABLE);
  EXPECT_EQ(C.outcome->report.message,
            "completion: unusable: capture validity could not be established: the tracer's stop "
            "line carries "
            "no count of the switch-outs it recorded; its output is in " +
                C.dir);
  EXPECT_EQ(C.err.find("stacks written"), std::string::npos) << C.err;
}

/**
 * @test Each capture reads only its own output: acknowledgements and a dump
 * left in the file by an earlier run are gone, and the capture is judged by
 * its own.
 */
TEST_F(OffCpuCaptureTest, AnEarlierOutputIsNotRead) {
  const std::string PID = std::to_string(::getpid());
  dir_.makeDirectory("captures/OffCpu.Stale.offcpu");
  (void)dir_.writeFile("captures/OffCpu.Stale.offcpu/offcpu.txt",
                       "Attaching 2 probes...\noffcpu armed " + PID + " 1\noffcpu disarmed " + PID +
                           " " + std::to_string(ownThreadId()) +
                           " 99\n\n\n@armed: 2\n@recorded: 99\n");
  const Captured C = capture(decided(), "OffCpu.Stale",
                             {{"FAKE_BPFTRACE_OUTPUT", offCpuFixture("offcpu_dump.txt")}});
  ASSERT_TRUE(C.outcome.has_value()) << C.err;
  EXPECT_EQ(C.outcome->report.message,
            "stacks written to " + C.outputPath + " (27 sleeping switch-outs)");
  EXPECT_EQ(C.output.find("offcpu armed " + PID + " 1\n"), std::string::npos) << C.output;
  EXPECT_EQ(C.output.find(" 99\n"), std::string::npos) << C.output;
}

/**
 * @test An output with the tracer's acknowledgements and no map dump is
 * incomplete, even with a count of 0: the markers alone are neither data nor
 * a verified zero.
 */
TEST_F(OffCpuCaptureTest, MarkerOnlyOutputIsIncomplete) {
  const std::string NO_MAPS = dir_.writeFile("no_maps.txt", "");
  const Captured C = capture(decided(), "OffCpu.Markers", {{"FAKE_BPFTRACE_OUTPUT", NO_MAPS}});
  ASSERT_TRUE(C.outcome.has_value()) << C.err;
  const std::vector<long> DISARMED = ackNumbers(C.output, "offcpu disarmed ");
  ASSERT_FALSE(DISARMED.empty()) << C.output;
  EXPECT_EQ(DISARMED.back(), 0) << C.output;
  EXPECT_EQ(C.outcome->report.status, EnvReport::Status::Error);
  EXPECT_EQ(C.outcome->report.message,
            "completion: unusable: the tracer's output " + C.outputPath +
                " is incomplete: it holds no map dump (no @armed: 2 line after the "
                "acknowledgements)");
  EXPECT_EQ(C.err.find("no thread of this process"), std::string::npos) << C.err;
  EXPECT_EQ(C.err.find("stacks written"), std::string::npos) << C.err;
}

/**
 * @test A stop acknowledgement that arrives only among the lines the tracer
 * prints at the stop, before its maps, completes the capture: bpftrace
 * prints the lines it still had queued before its maps. The wait for it
 * ended first, so the stop took at least its bound.
 */
TEST_F(OffCpuCaptureTest, DisarmPrintedAtTheStopCompletesTheCapture) {
  const Captured C = capture(
      decided(), "OffCpu.Drained",
      {{"FAKE_WINDOW", "late-disarm"}, {"FAKE_BPFTRACE_OUTPUT", offCpuFixture("offcpu_dump.txt")}});
  ASSERT_TRUE(C.outcome.has_value()) << C.err;
  EXPECT_EQ(C.outcome->cause, ReadinessCause::READY) << C.err;
  EXPECT_EQ(C.outcome->report.message,
            "stacks written to " + C.outputPath + " (27 sleeping switch-outs)");
  EXPECT_GE(C.stopTook, std::chrono::milliseconds(3000)) << "the stop's wait saw the line";
  const std::size_t DISARM = C.output.find("offcpu disarmed ");
  ASSERT_NE(DISARM, std::string::npos) << C.output;
  EXPECT_LT(DISARM, C.output.find("@armed: 2")) << C.output;
  const std::vector<long> DISARMED = ackNumbers(C.output, "offcpu disarmed ");
  ASSERT_EQ(DISARMED.size(), 3U) << C.output;
  EXPECT_EQ(DISARMED[0], ::getpid());
  EXPECT_EQ(DISARMED[1], ownThreadId());
}

/**
 * @test A tracer killed after it armed, before the stop, is a failed
 * capture: the shared judgment says how it ended, and the output it left is
 * kept.
 */
TEST_F(OffCpuCaptureTest, TracerKilledBeforeTheStopIsIncomplete) {
  const Captured C = capture(decided(), "OffCpu.Died",
                             {{"FAKE_WINDOW", "die-after-arm"},
                              {"FAKE_BPFTRACE_OUTPUT", offCpuFixture("offcpu_dump.txt")}});
  ASSERT_TRUE(C.outcome.has_value()) << C.err;
  EXPECT_EQ(C.outcome->report.status, EnvReport::Status::Error);
  EXPECT_EQ(C.outcome->report.message, "completion: unusable: the off-CPU script: the tracer ended "
                                       "on signal 9 before the stop, with "
                                       "nothing on its stderr; its output may be incomplete");
  EXPECT_EQ(C.err.find("stacks written"), std::string::npos) << C.err;
  EXPECT_NE(C.output.find("offcpu armed "), std::string::npos) << "the output is kept";
}

/**
 * @test Stops that fail are recorded, never "stacks written": a tracer that
 * ignored SIGINT and was killed after sudo refused SIGTERM, whose output did
 * not grow meanwhile, one that every stop signal failed to reach, which
 * is still running, and one that printed a whole dump and exited with status 0
 * while sudo refused it SIGKILL. Each names the refusal, and how the stop saw
 * the tracer.
 */
TEST_F(OffCpuCaptureTest, StopFailuresAreRecorded) {
  installSudoAndKill();
  const std::map<std::string, std::string> KILLED{{"BENCH_SUDO", "1"},
                                                  {"FAKE_SUDO_DENY", "kill -15"},
                                                  {"FAKE_BPFTRACE_MODE", "ignore-int-run"}};
  const Captured K = capture(decided(KILLED), "OffCpu.Killed", KILLED);
  ASSERT_TRUE(K.outcome.has_value()) << K.err;
  EXPECT_EQ(K.outcome->cause, ReadinessCause::DENIED);
  const pid_t KILLED_TRACER = lastRunTracer();
  EXPECT_EQ(K.outcome->report.message,
            "completion: denied: the tracer had not ended after SIGINT and was killed; its output "
            "may be incomplete, and did not grow during the stop; " +
                sudo_ + " -n -- " + kill_ + " -15 " + std::to_string(KILLED_TRACER) +
                " failed: sudo: a password is required; the capture is kept in " + K.dir);
  EXPECT_EQ(K.outcome->report.hint.rfind("The grant must allow " + bpftrace_, 0), 0U)
      << K.outcome->report.hint;
  EXPECT_EQ(K.err.find("stacks written"), std::string::npos) << K.err;
  EXPECT_NE(K.output.find("offcpu disarmed "), std::string::npos) << "the output is kept";

  const ReadinessResult READY = decided({{"BENCH_SUDO", "1"}});
  const Captured S =
      capture(withStopContext(READY, ctx({{"BENCH_SUDO", "1"}, {"FAKE_SUDO_DENY", "kill -"}})),
              "OffCpu.Stuck", {{"BENCH_SUDO", "1"}});
  const pid_t STUCK = lastRunTracer();
  ASSERT_TRUE(S.outcome.has_value()) << S.err;
  EXPECT_EQ(S.outcome->cause, ReadinessCause::DENIED);
  EXPECT_EQ(S.outcome->report.message.rfind(
                "completion: denied: the tracer could not be stopped and still runs; its output "
                "may be incomplete; " +
                    sudo_ + " -n -- " + kill_ + " -2 " + std::to_string(STUCK) + " failed: ",
                0),
            0U)
      << S.outcome->report.message;
  EXPECT_EQ(S.err.find("stacks written"), std::string::npos) << S.err;
  EXPECT_NE(S.output.find("offcpu disarmed "), std::string::npos) << "the output is kept";
  endIfLeft(STUCK);

  const Captured E = capture(
      withStopContext(
          READY,
          ctx({{"BENCH_SUDO", "1"}, {"FAKE_SUDO_DENY", "kill -"}, {"FAKE_SUDO_DENY_LATE", "1"}})),
      "OffCpu.EndedMeanwhile",
      {{"BENCH_SUDO", "1"}, {"FAKE_BPFTRACE_OUTPUT", offCpuFixture("offcpu_dump.txt")}});
  const pid_t ENDED = lastRunTracer();
  ASSERT_TRUE(E.outcome.has_value()) << E.err;
  EXPECT_EQ(E.outcome->cause, ReadinessCause::DENIED);
  EXPECT_EQ(E.outcome->report.message,
            "completion: denied: the tracer exited with status 0 after SIGKILL was tried; its "
            "output may be incomplete, and grew during the stop; " +
                sudo_ + " -n -- " + kill_ + " -2 " + std::to_string(ENDED) +
                " failed: sudo: a password is required; the capture is kept in " + E.dir);
  EXPECT_EQ(E.outcome->report.hint.rfind("The grant must allow " + bpftrace_, 0), 0U)
      << E.outcome->report.hint;
  EXPECT_EQ(E.err.find("stacks written"), std::string::npos) << E.err;
  endIfLeft(ENDED);
}

/**
 * @test A tracer that printed its maps on SIGINT and did not end, killed
 * after sudo refused SIGTERM, is not said to have printed none: the refusal's
 * failure says that its output grew during the stop, and the output holds the
 * maps. The backend says this only of a tracer it started and stopped, so one
 * runs here, for the time the stop gives SIGINT.
 */
TEST_F(OffCpuCaptureTest, RefusedStopOfATracerThatPrintedItsMapsSaysItsOutputGrew) {
  installSudoAndKill();
  std::map<std::string, std::string> env{{"BENCH_SUDO", "1"}, {"FAKE_SUDO_DENY", "kill -15"}};
  const ReadinessResult READY = decided(env);
  env.insert({{"FAKE_WINDOW", "maps-then-stall"}, {"FAKE_DRAIN_S", "8"}});
  const Captured C = capture(READY, "OffCpu.PrintedThenStalled", env);
  const std::size_t STOP_LINE = C.output.find("offcpu disarmed ");
  ASSERT_NE(STOP_LINE, std::string::npos) << C.output;
  EXPECT_NE(C.output.find("@armed: 2", STOP_LINE), std::string::npos) << C.output;
  ASSERT_TRUE(C.outcome.has_value()) << C.err;
  EXPECT_EQ(C.outcome->cause, ReadinessCause::DENIED);
  const pid_t TRACER = lastRunTracer();
  EXPECT_EQ(C.outcome->report.message,
            "completion: denied: the tracer had not ended after SIGINT and was killed; its output "
            "may be incomplete, and grew during the stop; " +
                sudo_ + " -n -- " + kill_ + " -15 " + std::to_string(TRACER) +
                " failed: sudo: a password is required; the capture is kept in " + C.dir);
  EXPECT_EQ(C.outcome->report.hint.rfind("The grant must allow " + bpftrace_, 0), 0U)
      << C.outcome->report.hint;
  EXPECT_EQ(C.err.find("stacks written"), std::string::npos) << C.err;
  EXPECT_TRUE(exited(TRACER)) << "tracer " << TRACER << " outlived the run";
  endIfLeft(TRACER);
}

/**
 * @test A stop signal whose outcome this process could not observe (it
 * ignores SIGCHLD, so the status of each sudo kill is discarded) is not one
 * sudo refused: a tracer that ends only after SIGKILL fails the capture by
 * what the stop saw, and the failure names no refusal. The tracer's own
 * status is discarded alike, so it is gone, not killed. A tracer runs here,
 * for the same reason, through the stop's real bounds.
 */
TEST_F(OffCpuCaptureTest, StopSignalsNotObservedAreNoRefusal) {
  installSudoAndKill();
  const ReadinessResult READY = decided({{"BENCH_SUDO", "1"}});
  // SIGCHLD is ignored from the stop on: the tracer's shell starts as always.
  std::optional<ChildReaping> reaping;
  const Captured C = capture(
      READY, "OffCpu.StopNotObserved",
      {{"BENCH_SUDO", "1"}, {"FAKE_BPFTRACE_MODE", "ignore-int-run"}, {"FAKE_TERM", "ignore"}},
      [&reaping] { reaping.emplace(ChildReaping::Policy::IGNORED); },
      [&reaping] { reaping.reset(); });
  ASSERT_TRUE(C.outcome.has_value()) << C.err;
  EXPECT_NE(C.err.find("[offcpu] the off-CPU script: whether SIGINT reached tracer " +
                       std::to_string(lastRunTracer()) + " is not known: " + sudo_ + " -n -- "),
            std::string::npos)
      << C.err;
  EXPECT_EQ(C.outcome->cause, ReadinessCause::UNUSABLE);
  EXPECT_EQ(C.outcome->report.message,
            "completion: unusable: the tracer had not ended after SIGINT and SIGTERM and was "
            "gone after SIGKILL was tried, its end not observed: this process ignores SIGCHLD, so "
            "the system discards its children's exit statuses; its output may be incomplete, and "
            "did not grow during the stop; the capture is kept in " +
                C.dir);
  EXPECT_EQ(C.outcome->report.hint,
            "bpftrace prints its maps on SIGINT, then exits with status 0; check that this build "
            "does.");
  EXPECT_NE(C.output.find("offcpu disarmed "), std::string::npos) << "the output is kept";
  endIfLeft(lastRunTracer());
}

/**
 * @test A tracer that ignores SIGINT and ends on SIGTERM, printing its maps
 * and exiting 0 as bpftrace 0.23.2 does, is judged by its dump; the stop's
 * line says what happened.
 */
TEST_F(OffCpuCaptureTest, TracerStoppedOnSigtermIsJudgedByItsDump) {
  const Captured C = capture(decided(), "OffCpu.Term",
                             {{"FAKE_BPFTRACE_MODE", "ignore-int-run"},
                              {"FAKE_TERM", "maps"},
                              {"FAKE_BPFTRACE_OUTPUT", offCpuFixture("offcpu_dump.txt")}});
  ASSERT_TRUE(C.outcome.has_value()) << C.err;
  EXPECT_EQ(C.outcome->report.status, EnvReport::Status::Ok) << C.err;
  EXPECT_NE(C.err.find("[offcpu] the off-CPU script: the tracer had not ended after SIGINT, "
                       "then exited with status 0 after SIGTERM\n"),
            std::string::npos)
      << C.err;
  EXPECT_NE(C.err.find("[offcpu] stacks written to "), std::string::npos) << C.err;
}

/**
 * @test A tracer that takes SIGINT and prints a first line, then stalls
 * past the stop's bounds (8 s, past the 4 s the stop gives SIGINT and the
 * 2 s it then gives SIGTERM), is killed, and the capture fails saying that
 * its output grew during the stop, with the printing of the stacks offered
 * as a possible cause: what it printed is kept. Waits out the stop's real
 * bounds.
 */
TEST_F(OffCpuCaptureTest, TracerKilledWhileItsOutputGrewSaysSo) {
  const Captured C = capture(decided(), "OffCpu.LongDrain",
                             {{"FAKE_WINDOW", "slow-drain"},
                              {"FAKE_DRAIN_S", "8"},
                              {"FAKE_TERM", "maps"},
                              {"FAKE_BPFTRACE_OUTPUT", offCpuFixture("offcpu_dump.txt")}});
  ASSERT_TRUE(C.outcome.has_value()) << C.err;
  EXPECT_EQ(C.outcome->cause, ReadinessCause::UNUSABLE);
  const std::string KILLED = "the tracer had not ended after SIGINT and SIGTERM and was killed; "
                             "its output may be incomplete, and grew during the stop";
  EXPECT_EQ(C.outcome->report.message,
            "completion: unusable: " + KILLED + "; the capture is kept in " + C.dir);
  EXPECT_EQ(C.outcome->report.hint,
            "Output that grows during the stop may be bpftrace printing the off-CPU stacks, which "
            "it does on SIGINT; the stop gives it at most 6 s, SIGTERM included: a capture with "
            "fewer distinct sleeping stacks prints in less time.");
  EXPECT_NE(C.err.find("[offcpu] the off-CPU script: " + KILLED + "\n"), std::string::npos)
      << C.err;
  EXPECT_EQ(C.err.find("stacks written"), std::string::npos) << C.err;
  EXPECT_NE(C.output.find("@drain: 1"), std::string::npos) << "what it printed is kept";
  for (const pid_t PID : tracerPids(dir_)) {
    EXPECT_TRUE(exited(PID)) << "tracer " << PID << " outlived the run";
    endIfLeft(PID);
  }
}

/**
 * @test A tracer whose output does not grow once the stop began (one that
 * ignores SIGINT and SIGTERM) is killed, and the capture fails saying just
 * that: it had not ended after either signal, and its output did not grow.
 * Waits out the stop's real bounds.
 */
TEST_F(OffCpuCaptureTest, TracerKilledWhileItsOutputHeldStillSaysSo) {
  const Captured C = capture(decided(), "OffCpu.Ignores",
                             {{"FAKE_BPFTRACE_MODE", "ignore-int-run"},
                              {"FAKE_TERM", "ignore"},
                              {"FAKE_BPFTRACE_OUTPUT", offCpuFixture("offcpu_dump.txt")}});
  ASSERT_TRUE(C.outcome.has_value()) << C.err;
  EXPECT_EQ(C.outcome->cause, ReadinessCause::UNUSABLE);
  const std::string KILLED = "the tracer had not ended after SIGINT and SIGTERM and was killed; "
                             "its output may be incomplete, and did not grow during the stop";
  EXPECT_EQ(C.outcome->report.message,
            "completion: unusable: " + KILLED + "; the capture is kept in " + C.dir);
  EXPECT_EQ(C.outcome->report.hint,
            "bpftrace prints its maps on SIGINT, then exits with status 0; check that this build "
            "does.");
  EXPECT_NE(C.err.find("[offcpu] the off-CPU script: " + KILLED + "\n"), std::string::npos)
      << C.err;
  EXPECT_NE(C.output.find("offcpu disarmed "), std::string::npos) << "the output is kept";
  for (const pid_t PID : tracerPids(dir_)) {
    EXPECT_TRUE(exited(PID)) << "tracer " << PID << " outlived the run";
    endIfLeft(PID);
  }
}

/**
 * @test A tracer that takes SIGINT, removes its output and stalls past the
 * stop's bounds is killed, and the capture fails saying that whether its
 * output grew during the stop is not known. Waits out the stop's real
 * bounds.
 */
TEST_F(OffCpuCaptureTest, TracerKilledWithItsOutputUnreadableSaysSo) {
  const Captured C = capture(decided(), "OffCpu.GoneDrain",
                             {{"FAKE_WINDOW", "gone-drain"},
                              {"FAKE_DRAIN_S", "8"},
                              {"FAKE_TERM", "maps"},
                              {"FAKE_BPFTRACE_OUTPUT", offCpuFixture("offcpu_dump.txt")}});
  ASSERT_TRUE(C.outcome.has_value()) << C.err;
  EXPECT_EQ(C.outcome->cause, ReadinessCause::UNUSABLE);
  const std::string KILLED = "the tracer had not ended after SIGINT and SIGTERM and was killed; "
                             "its output may be incomplete, and whether it grew during the stop "
                             "is not known";
  EXPECT_EQ(C.outcome->report.message,
            "completion: unusable: " + KILLED + "; the capture is kept in " + C.dir);
  EXPECT_EQ(C.outcome->report.hint,
            "bpftrace prints its maps on SIGINT, then exits with status 0; check that this build "
            "does.");
  EXPECT_NE(C.err.find("[offcpu] the off-CPU script: " + KILLED + "\n"), std::string::npos)
      << C.err;
  for (const pid_t PID : tracerPids(dir_)) {
    EXPECT_TRUE(exited(PID)) << "tracer " << PID << " outlived the run";
    endIfLeft(PID);
  }
}

/**
 * @test The capture gives the thread that starts and stops it its own name
 * back: the tracer sees it as vernier-wait and vernier-stop only while the
 * capture waits.
 */
TEST_F(OffCpuCaptureTest, CallingThreadKeepsItsName) {
  {
    std::ofstream name("/proc/thread-self/comm");
    name << "offcpu-caller";
  }
  ASSERT_EQ(fileText("/proc/thread-self/comm"), "offcpu-caller\n");
  (void)capture(decided(), "OffCpu.Name");
  EXPECT_EQ(fileText("/proc/thread-self/comm"), "offcpu-caller\n");
  EXPECT_NE(dir_.log().find("bpftrace -B none -e "), std::string::npos) << dir_.log();
}

/**
 * @test The script arms only on a sleeping switch-out of this process by the
 * arm thread the capture started, by its id and name, disarms on one by the
 * thread that started the capture, by its id under the name vernier-stop,
 * forgetting every start, records only while armed and no thread carrying
 * one of the three reserved names or the watchdog's, vernier-watch, and
 * prints both lines with the ids. The fake cannot evaluate a predicate; this
 * reads the program the run launched.
 */
TEST_F(OffCpuCaptureTest, ArmsOnAWorkerThreadAndDisarmsAtTheStop) {
  const Captured C = capture(decided(), "OffCpu.Script");
  const std::vector<InlineCall> RUNS = runLaunches(inlineCalls(dir_, "bpftrace"));
  ASSERT_EQ(RUNS.size(), 1U) << "the run\n" << dir_.log();
  const std::string& P = RUNS.back().program;
  const auto AT = [&P](const std::string& text) { return P.find(text); };
  const std::vector<long> ARMED = ackNumbers(C.output, "offcpu armed ");
  ASSERT_EQ(ARMED.size(), 2U) << C.output;
  EXPECT_NE(ARMED[1], ::getpid()) << "the arm thread is not the main thread";
  ASSERT_NE(AT("if (pid == $1 && (args->prev_state == 1 || args->prev_state == 2)) {"),
            std::string::npos)
      << P;
  EXPECT_NE(AT("if (tid == " + std::to_string(ARMED[1]) +
               " && comm == \"vernier-arm\") {\n      if (@armed == 0) {\n        @armed = "
               "1;\n        printf(\"offcpu armed %d %d\\n\", pid, tid);"),
            std::string::npos)
      << P;
  EXPECT_NE(AT("} else if (tid == " + std::to_string(ownThreadId()) +
               " && comm == \"vernier-stop\") {\n      if (@armed == 1) {\n        @armed = "
               "2;\n        clear(@start);\n        printf(\"offcpu disarmed %d %d %d\\n\", "
               "pid, tid, @recorded);"),
            std::string::npos)
      << P;
  EXPECT_NE(AT("} else if (@armed == 1 && comm != \"vernier-arm\" && comm != \"vernier-wait\" "
               "&&\n               comm != \"vernier-stop\" && comm != \"vernier-watch\") {\n"
               "      @start[args->prev_pid] = nsecs;\n      @offcpu_blocks[ustack, comm] = "
               "count();\n      @recorded++;"),
            std::string::npos)
      << P;
  EXPECT_NE(AT("if (@armed == 1 && @start[args->next_pid]) {\n    @offcpu_ns[args->next_pid] = "
               "sum(nsecs - @start[args->next_pid]);\n    delete(@start[args->next_pid]);"),
            std::string::npos)
      << P;
  std::size_t starts = 0;
  for (std::size_t at = P.find("@start"); at != std::string::npos; at = P.find("@start", at + 1)) {
    ++starts;
  }
  EXPECT_EQ(starts, 5U) << "no start is read or written outside the armed window\n" << P;
}

/**
 * @test The check sees this process through the script itself: a copy with
 * unbuffered output arms on a thread of this process, not its main thread,
 * and the ready message gives both ids; the copy does not outlive the check.
 */
TEST_F(OffCpuCaptureTest, CheckSeesThisProcessThroughTheArmProbe) {
  const ReadinessResult R = check("offcpu", ctx());
  ASSERT_EQ(R.report.status, EnvReport::Status::Ok) << R.report.message;
  std::smatch ids;
  ASSERT_TRUE(std::regex_search(R.report.message, ids,
                                std::regex("armed on this process's arm thread \\(pid ([0-9]+), "
                                           "thread ([0-9]+)\\)")))
      << R.report.message;
  EXPECT_EQ(std::stol(ids[1].str()), ::getpid());
  EXPECT_NE(std::stol(ids[2].str()), ::getpid()) << "the arm thread is not the main thread";
  const std::vector<InlineCall> WITNESS = checkCopies(inlineCalls(dir_, "bpftrace"));
  ASSERT_EQ(WITNESS.size(), 1U) << dir_.log();
  EXPECT_NE(WITNESS.front().program.find("printf(\"offcpu armed %d %d\\n\", pid, tid);"),
            std::string::npos)
      << WITNESS.front().program;
  EXPECT_TRUE(gone(WITNESS.front().pid)) << "the check's copy outlived the check";
}

/**
 * @test Without the arm acknowledgement the check refuses the request,
 * whatever the attach probe showed: in the host's PID namespace as
 * unusable, with the way to see why; in another naming the namespace. The
 * check runs under each namespace substituted (the registry's check, which
 * reads this process's, is CheckAckForAnotherThreadIsRefused's). The fake's
 * copy ignores its own self-exit, so the check's bound, and not the fake's
 * clock, ends the wait.
 */
TEST_F(OffCpuCaptureTest, CheckWithoutAnArmAckIsRefused) {
  const std::string DETAIL = "the off-CPU script ran as the current user but did not acknowledge "
                             "its arm probe within 4000 ms";
  for (const NamespaceReading& READING : {HOST_READING, CONTAINER_READING}) {
    SCOPED_TRACE(READING.name);
    const std::size_t BEFORE = checkCopies(inlineCalls(dir_, "bpftrace")).size();
    const ReadinessResult R = vernier::bench::checkOffCpuRequestWithPidNamespace(
        requestFor("offcpu"),
        ctx({{"FAKE_WINDOW", "no-arm"}, {"FAKE_BPFTRACE_MODE", "ignore-exit"}}),
        [NS = *READING.ns] { return NS; });
    EXPECT_EQ(R.report.status, EnvReport::Status::Error);
    EXPECT_FALSE(R.collectionReady());
    if (hostReading(READING)) {
      EXPECT_EQ(R.cause, ReadinessCause::UNUSABLE);
      EXPECT_EQ(R.report.message, "unusable: " + DETAIL);
      EXPECT_EQ(R.report.hint,
                "bpftrace did not see this process's arm thread go to sleep; run the "
                "off-CPU script by hand with " +
                    bpftrace_ + " to see why.");
    } else {
      EXPECT_EQ(R.cause, ReadinessCause::UNSUPPORTED);
      EXPECT_EQ(R.report.message,
                "unsupported: " + DETAIL + "; " + foreignNamespaceSentence(readingLink(READING)));
      EXPECT_EQ(R.report.hint, NAMESPACE_REMEDY);
    }
    const std::vector<InlineCall> WITNESS = checkCopies(inlineCalls(dir_, "bpftrace"));
    ASSERT_EQ(WITNESS.size(), BEFORE + 1) << dir_.log();
    EXPECT_TRUE(gone(WITNESS.back().pid)) << "the check's copy outlived the check";
  }
}

/**
 * @test An arm acknowledged for another thread refuses the request too,
 * naming both: unusable in the host's PID namespace, with its remedy, and
 * unsupported in another, naming it. The registry's check reads this
 * process's namespace; the backend's check then runs under each
 * substituted.
 */
TEST_F(OffCpuCaptureTest, CheckAckForAnotherThreadIsRefused) {
  for (const NamespaceReading& READING : NAMESPACE_READINGS) {
    SCOPED_TRACE(READING.name);
    const ReadinessContext CONTEXT = ctx({{"FAKE_WINDOW", "wrong-arm"}});
    const ReadinessResult R =
        READING.ns ? vernier::bench::checkOffCpuRequestWithPidNamespace(
                         requestFor("offcpu"), CONTEXT, [NS = *READING.ns] { return NS; })
                   : check("offcpu", CONTEXT);
    EXPECT_EQ(R.report.status, EnvReport::Status::Error);
    EXPECT_FALSE(R.collectionReady());
    const std::string PID = std::to_string(::getpid());
    EXPECT_NE(R.report.message.find("the off-CPU script armed for pid " + PID + " thread " + PID +
                                    ", not for this process's arm thread (pid " + PID + " thread "),
              std::string::npos)
        << R.report.message;
    expectNamespaceBranch(R, READING, ")",
                          "bpftrace numbers this process's threads differently from the process "
                          "itself; offcpu traces only from the host's PID view.");
  }
}

/**
 * @test An arm acknowledged for the arm thread's id under another pid is
 * refused as well: the thread id alone does not identify this process.
 */
TEST_F(OffCpuCaptureTest, CheckAckForAnotherProcessIsRefused) {
  const ReadinessResult R = check("offcpu", ctx({{"FAKE_WINDOW", "wrong-pid"}}));
  EXPECT_EQ(R.report.status, EnvReport::Status::Error);
  EXPECT_FALSE(R.collectionReady());
  std::smatch ids;
  ASSERT_TRUE(std::regex_search(
      R.report.message, ids,
      std::regex("the off-CPU script armed for pid " + std::to_string(::getpid() + 1) +
                 " thread ([0-9]+), not for this process's arm thread \\(pid " +
                 std::to_string(::getpid()) + " thread ([0-9]+)\\)")))
      << R.report.message;
  EXPECT_EQ(ids[1].str(), ids[2].str()) << "the acknowledged thread is the arm thread";
}

/**
 * @test A grant that allows the probe's command but refuses the copy's (the
 * pattern matches only the copy, whose self-exit follows the script's last
 * probe) leaves the request unverified, as a refusal of the probe does,
 * naming the refused command: the run's own command decides.
 */
TEST_F(OffCpuCaptureTest, CheckCopyRefusedByTheGrantIsUnverified) {
  installSudoAndKill();
  const ReadinessResult R =
      check("offcpu", ctx({{"BENCH_SUDO", "1"}, {"FAKE_SUDO_DENY", "exit();\n}\ninterval:s:5"}}));
  EXPECT_EQ(R.cause, ReadinessCause::UNVERIFIED) << R.report.message;
  EXPECT_TRUE(R.collectionReady());
  EXPECT_EQ(R.report.message,
            "unverified: sudo -n refused the probe command " + bpftrace_ +
                " -B none -e <the off-CPU script with a 5 s self-exit> " +
                std::to_string(::getpid()) + ": sudo: a password is required; the run executes " +
                bpftrace_ +
                " -B none -e <the off-CPU script> <benchmark pid> instead, which only the run can "
                "try");
  const std::vector<InlineCall> THROUGH_SUDO = inlineCalls(dir_, "sudo -n -- " + bpftrace_);
  EXPECT_EQ(probeCalls(THROUGH_SUDO).size(), 1U) << dir_.log();
  EXPECT_EQ(checkCopies(THROUGH_SUDO).size(), 1U) << dir_.log();
  EXPECT_TRUE(checkCopies(inlineCalls(dir_, "bpftrace")).empty()) << "sudo ran the refused copy";
}
