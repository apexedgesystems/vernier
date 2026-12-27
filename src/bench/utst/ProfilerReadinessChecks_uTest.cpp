/**
 * @file ProfilerReadinessChecks_uTest.cpp
 * @brief Unit tests for the backends' own readiness checks.
 *
 * The perf and gperf checks, each the registry's decision about one request
 * in an explicit context whose PATH holds only fake tools
 * (ReadinessFixtures.hpp), read back from the fakes' log, with the launches
 * built from their plans; and the pieces of the capture window that the
 * bpftrace and offcpu backends share. Nothing here needs privileges.
 */

#include "src/bench/inc/ProfilerBpftrace.hpp"
#include "src/bench/inc/ProfilerGperf.hpp"
#include "src/bench/inc/ProfilerPerf.hpp"
#include "src/bench/inc/ProfilerReadiness.hpp"
#include "src/bench/inc/ProfilerRegistry.hpp"
#include "src/bench/utst/ReadinessFixtures.hpp"
#include "src/bench/utst/StderrCapture.hpp"

#include <gtest/gtest.h>

#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <csignal>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

using vernier::bench::CHILD_STATUS_REMEDY;
using vernier::bench::decideGperfAnalysis;
using vernier::bench::describeStatusLoss;
using vernier::bench::EnvReport;
using vernier::bench::GperfAnalysis;
using vernier::bench::GperfModes;
using vernier::bench::GperfPlan;
using vernier::bench::parseGperfModes;
using vernier::bench::parsePerfMode;
using vernier::bench::PerfMode;
using vernier::bench::PerfPlan;
using vernier::bench::ProfilerRegistry;
using vernier::bench::ReadinessCause;
using vernier::bench::ReadinessContext;
using vernier::bench::ReadinessRequest;
using vernier::bench::ReadinessResult;
using vernier::bench::ReadinessScope;
using vernier::bench::StatusLoss;
using vernier::bench::test::ChildReaping;
using vernier::bench::test::FakeToolDir;
using vernier::bench::test::ScopedEnv;
using vernier::bench::test::StderrCapture;

/* ----------------------------- bpftrace ----------------------------- */

/**
 * @test The capture window's program is bound to the process, the arm thread
 * and the stopping thread, disarms once, and counts nothing
 */
TEST(BpfWindowTest, ProgramIsBoundToTheProcessAndItsTwoThreads) {
  const std::string PROGRAM =
      vernier::bench::bpftrace_tool::captureWindowProgram("offcpu", 42, 43, 44);
  for (const char* PART : {"tracepoint:sched:sched_switch {",
                           "if (pid == 42 && (args->prev_state == 1 || args->prev_state == 2)) {",
                           "if (tid == 43 && comm == \"vernier-arm\") {",
                           "if (@vernier_window == 0) {\n        @vernier_window = 1;\n"
                           "        printf(\"offcpu armed %d %d\\n\", pid, tid);",
                           "} else if (tid == 44 && comm == \"vernier-stop\") {",
                           "if (@vernier_window == 1) {\n        @vernier_window = 2;\n"
                           "        printf(\"offcpu disarmed %d %d\\n\", pid, tid);\n"
                           "        clear(@vernier_window);"}) {
    EXPECT_NE(PROGRAM.find(PART), std::string::npos) << PART << "\n" << PROGRAM;
  }
  for (const char* ABSENT : {"@vernier_recorded", "vernier-wait", "tid != ", "++"}) {
    EXPECT_EQ(PROGRAM.find(ABSENT), std::string::npos) << ABSENT << "\n" << PROGRAM;
  }
}

/** @test Acknowledgements are read from text and JSON lines, and nothing else is one */
TEST(BpfWindowTest, AcknowledgementsReadFromTextAndJson) {
  namespace tool = vernier::bench::bpftrace_tool;
  const auto ARMED = tool::parseArmAck("bpftrace armed 12 34", "bpftrace");
  ASSERT_TRUE(ARMED.has_value());
  EXPECT_EQ(ARMED->pid, 12);
  EXPECT_EQ(ARMED->tid, 34);
  const auto JSON =
      tool::parseArmAck(R"({"type": "printf", "data": "bpftrace armed 12 34\n"})", "bpftrace");
  ASSERT_TRUE(JSON.has_value());
  EXPECT_EQ(JSON->tid, 34);
  const auto DISARMED = tool::parseDisarmAck("bpftrace disarmed 12 12", "bpftrace");
  ASSERT_TRUE(DISARMED.has_value());
  EXPECT_EQ(DISARMED->tid, 12);
  const auto COUNTED = tool::parseDisarmAck("offcpu disarmed 12 13 5", "offcpu");
  ASSERT_TRUE(COUNTED.has_value()) << "what follows the ids is a backend's own";
  EXPECT_EQ(COUNTED->tid, 13);
  EXPECT_FALSE(tool::parseArmAck("offcpu armed 12 34", "bpftrace").has_value());
  EXPECT_FALSE(tool::parseArmAck("xbpftrace armed 12 34", "bpftrace").has_value());
  EXPECT_FALSE(tool::parseArmAck("bpftrace armed 12", "bpftrace").has_value());
  EXPECT_FALSE(tool::parseArmAck("bpftrace armed a 34", "bpftrace").has_value());
  EXPECT_FALSE(tool::parseArmAck("bpftrace disarmed 12 34", "bpftrace").has_value());
  EXPECT_FALSE(tool::parseDisarmAck("bpftrace armed 12 34", "bpftrace").has_value());
  EXPECT_FALSE(tool::parseDisarmAck("bpftrace disarmed 12", "bpftrace").has_value());
  EXPECT_FALSE(tool::parseArmAck("bpftrace armed 1234567890123456789 1", "bpftrace").has_value())
      << "more digits than an id holds";
}

/** @test The watch reads a line once it is complete, keeps the order, and says when the file is
 * gone */
TEST(BpfWindowTest, WatchReadsLinesAsTheyComplete) {
  FakeToolDir dir;
  ASSERT_TRUE(dir.ok());
  const std::string PATH = dir.writeFile("out.text", "\nbpftrace armed 7 ");
  vernier::bench::bpftrace_tool::WindowWatch watch(PATH, "bpftrace");
  EXPECT_EQ(watch.poll(), 0);
  EXPECT_FALSE(watch.armed().has_value()) << "a line not yet complete";
  {
    std::ofstream more(PATH, std::ios::app);
    more << "8\nbpftrace disarmed 7 7\n";
  }
  EXPECT_EQ(watch.poll(), 0);
  ASSERT_TRUE(watch.armed().has_value());
  EXPECT_EQ(watch.armed()->tid, 8);
  ASSERT_TRUE(watch.disarmed().has_value());
  EXPECT_EQ(watch.disarmed()->tid, 7);
  EXPECT_FALSE(watch.disarmedBeforeArmed());
  std::filesystem::remove(PATH);
  EXPECT_EQ(watch.poll(), ENOENT);

  const std::string REVERSED =
      dir.writeFile("reversed.text", "bpftrace disarmed 7 7\nbpftrace armed 7 8\n");
  vernier::bench::bpftrace_tool::WindowWatch backwards(REVERSED, "bpftrace");
  EXPECT_EQ(backwards.poll(), 0);
  EXPECT_TRUE(backwards.armed().has_value());
  EXPECT_TRUE(backwards.disarmedBeforeArmed()) << "a stop line ahead of the arm line";
}

/** @test The window's own lines: its acknowledgements and its maps; everything else is the script's
 */
TEST(BpfWindowTest, WindowLinesAreTheAcknowledgementsAndTheReservedMaps) {
  namespace tool = vernier::bench::bpftrace_tool;
  for (const char* LINE : {"bpftrace armed 1 2", "bpftrace disarmed 1 1", "@vernier_window: 2",
                           R"({"type": "printf", "data": "bpftrace armed 1 2\n"})",
                           R"({"type": "map", "data": {"@vernier_window": 2}})"}) {
    EXPECT_TRUE(tool::isWindowLine(LINE, "bpftrace")) << LINE;
  }
  for (const char* LINE : {"@c: 1", "@c: 0", "[0]   12 |@@@@|", "offcpu armed 1 2", "",
                           R"({"type": "printf", "data": "hello\n"})", "@vernier: 3"}) {
    EXPECT_FALSE(tool::isWindowLine(LINE, "bpftrace")) << LINE;
  }
}

/** @test The reserved names are read from a script's code and strings, not from its comments */
TEST(BpfWindowTest, ReservedNamesAreReadFromCodeNotComments) {
  namespace tool = vernier::bench::bpftrace_tool;
  EXPECT_EQ(tool::reservedNameIn("k:f { @vernier_window = 1; }", "bpftrace"),
            "the map @vernier_window");
  EXPECT_EQ(tool::reservedNameIn("k:f { @vernier_2[tid] = 1; }", "bpftrace"), "the map @vernier_2");
  EXPECT_EQ(tool::reservedNameIn("k:f { printf(\"x bpftrace armed %d\\n\", 1); }", "bpftrace"),
            "the text 'bpftrace armed'");
  EXPECT_EQ(tool::reservedNameIn("k:f { printf(\"bpftrace disarmed\"); }", "bpftrace"),
            "the text 'bpftrace disarmed'");
  EXPECT_EQ(tool::reservedNameIn("k:f { printf(\"offcpu armed\"); }", "offcpu"),
            "the text 'offcpu armed'");
  EXPECT_EQ(tool::reservedNameIn("// @vernier_window\n/* \"bpftrace armed\" */\n"
                                 "k:f { @vernier = 1; printf(\"armed \\\"q\\\"\"); }",
                                 "bpftrace"),
            "");
  EXPECT_EQ(tool::reservedNameIn("k:f { printf(\"@vernier_window\"); }", "bpftrace"), "")
      << "a string naming a map is not the map";
}

/** @test Iterator probes are found by their name or alias where probes are declared */
TEST(BpfWindowTest, IteratorProbesAreFound) {
  namespace tool = vernier::bench::bpftrace_tool;
  EXPECT_EQ(tool::iteratorProbeIn("iter:task { }"), "iter:task");
  EXPECT_EQ(tool::iteratorProbeIn("BEGIN { }\n\nit:task_file /ctx->task/ { }"), "it:task_file");
  EXPECT_EQ(tool::iteratorProbeIn("iter:task_vma,iter:task { }"), "iter:task_vma");
  EXPECT_EQ(tool::iteratorProbeIn("tracepoint:sched:sched_switch { $it = 1; }"), "");
  EXPECT_EQ(tool::iteratorProbeIn("// iter:task\nk:f { printf(\"iter:task\"); }"), "");
  EXPECT_EQ(tool::iteratorProbeIn("kprobe:iter_next { }"), "") << "a function named iter_...";
}

/** @test The waits' names: a thread named for a scope gets its name back after it */
TEST(BpfWindowTest, ThreadNameScopeRestoresTheName) {
  namespace tool = vernier::bench::bpftrace_tool;
  const auto NAME = [] {
    std::ifstream comm("/proc/thread-self/comm");
    std::string name;
    std::getline(comm, name);
    return name;
  };
  const std::string BEFORE = NAME();
  {
    const tool::ThreadNameScope SCOPE(tool::WAIT_THREAD);
    EXPECT_EQ(NAME(), "vernier-wait");
  }
  EXPECT_EQ(NAME(), BEFORE);
}

/** @test The arm thread names itself before its constructor returns, and is not the main thread */
TEST(BpfWindowTest, ArmThreadNamesItself) {
  const vernier::bench::bpftrace_tool::ArmThread ARM;
  ASSERT_GT(ARM.tid(), 0);
  EXPECT_NE(ARM.tid(), static_cast<long>(::getpid()));
  std::ifstream comm("/proc/self/task/" + std::to_string(ARM.tid()) + "/comm");
  std::string name;
  std::getline(comm, name);
  EXPECT_EQ(name, "vernier-arm");
}

/**
 * @test Only the host's PID namespace, the kernel's first (inode 0xEFFFFFFC),
 * is not foreign: any other is named by its link, or by its inode when the
 * link was not read; one that could not be read at all is not called foreign.
 */
TEST(BpfWindowTest, ForeignPidNamespaceOnlyOutsideTheHosts) {
  using vernier::bench::bpftrace_tool::foreignPidNamespace;
  using vernier::bench::bpftrace_tool::PidNamespaceId;
  EXPECT_EQ(foreignPidNamespace(PidNamespaceId{true, 0xEFFFFFFCUL, "pid:[4026531836]"}), "");
  EXPECT_EQ(foreignPidNamespace(PidNamespaceId{true, 4026532284UL, "pid:[4026532284]"}),
            "pid:[4026532284]");
  EXPECT_EQ(foreignPidNamespace(PidNamespaceId{true, 4026532284UL, ""}), "pid:[4026532284]");
  EXPECT_EQ(foreignPidNamespace(PidNamespaceId{false, 0, ""}), "");
}

/** @test This process's PID namespace is read from /proc/self/ns/pid: its inode and its link */
TEST(BpfWindowTest, PidNamespaceIsReadFromProc) {
  struct stat info{};
  ASSERT_EQ(::stat("/proc/self/ns/pid", &info), 0);
  char link[64] = {};
  ASSERT_GT(::readlink("/proc/self/ns/pid", link, sizeof(link) - 1), 0);
  const vernier::bench::bpftrace_tool::PidNamespaceId NS =
      vernier::bench::bpftrace_tool::readPidNamespace();
  EXPECT_TRUE(NS.read);
  EXPECT_EQ(NS.inode, static_cast<unsigned long>(info.st_ino));
  EXPECT_EQ(NS.link, std::string(link));
}

namespace {

/** @brief What a stop saw of one signal it sent through sudo. */
enum class Sent : std::uint8_t { DELIVERED, REFUSED, NOT_OBSERVED };

/** @brief Where a stop saw the end: in the wait after its last signal, at a look in no wait. */
enum class Seen : std::uint8_t { IN_THE_LAST_WAIT, AT_A_LOOK, BEFORE_THE_STOP, NEVER };

/**
 * @brief A stop that tried @p signals, whose tracer was @p seen to end with
 * @p waitStatus (HELPER_STATUS_UNAVAILABLE: a status not read).
 */
vernier::bench::HelperStopResult stoppedAfter(const std::vector<std::pair<int, Sent>>& signals,
                                              int waitStatus, Seen seen = Seen::IN_THE_LAST_WAIT) {
  vernier::bench::HelperStopResult stop;
  stop.wasRunning = seen != Seen::BEFORE_THE_STOP;
  for (const auto& [SIGNAL, SENT] : signals) {
    vernier::bench::StopDelivery delivery;
    delivery.signal = SIGNAL;
    delivery.target = 4242;
    delivery.delivered = SENT == Sent::DELIVERED;
    delivery.statusObtained = SENT != Sent::NOT_OBSERVED;
    delivery.command = "sudo -n -- kill -" + std::to_string(SIGNAL) + " 4242";
    delivery.detail = SENT == Sent::REFUSED ? "sudo: a password is required" : "";
    stop.deliveries.push_back(delivery);
    stop.stoppedBy = seen == Seen::IN_THE_LAST_WAIT ? SIGNAL : 0;
  }
  stop.stillAlive = seen == Seen::NEVER;
  stop.reaped = !stop.stillAlive;
  stop.waitStatus = waitStatus;
  stop.statusObtained = waitStatus != vernier::bench::HELPER_STATUS_UNAVAILABLE;
  return stop;
}

} // namespace

/**
 * @test A tracer the stop killed is reported by what the stop saw: the
 * signals it had not ended after (one sudo refused is not among them), that
 * its output may be incomplete, and whether that output grew during the stop,
 * did not, or cannot be told (no size from when the stop began, or none
 * after it). Printing its maps is offered as a possible cause of the growth,
 * not as the fact.
 */
TEST(BpfStopTest, KilledTracerIsReportedByWhatTheStopSaw) {
  using vernier::bench::BpftraceRoute;
  using vernier::bench::bpftrace_tool::reportStop;
  FakeToolDir dir;
  ASSERT_TRUE(dir.ok());
  const std::string OUTPUT = dir.writeFile("probe.txt", "armed\n@c: 1\n");
  const std::string GONE = dir.path() + "/gone.txt";
  const std::string KILLED = "the tracer had not ended after SIGINT and SIGTERM and was killed; "
                             "its output may be incomplete, and ";
  const std::string MAPS = "Output that grows during the stop may be bpftrace printing its maps, "
                           "which it does on SIGINT; the stop gives it at most 6 s, SIGTERM "
                           "included: keep the script's maps smaller, or clear() in its END block "
                           "the ones it need not print.";
  const std::string CHECK = "bpftrace prints its maps on SIGINT, then exits with status 0; check "
                            "that this build does.";
  struct Case {
    std::string output;
    std::optional<std::uintmax_t> sizeAtStop;
    std::string detail;
    std::string hint;
  };
  const std::vector<Case> CASES = {
      {OUTPUT, 6, KILLED + "grew during the stop", MAPS},
      {OUTPUT, 12, KILLED + "did not grow during the stop", CHECK},
      {OUTPUT, std::nullopt, KILLED + "whether it grew during the stop is not known", CHECK},
      {GONE, 12, KILLED + "whether it grew during the stop is not known", CHECK},
      {"", 12, KILLED + "whether it grew during the stop is not known", CHECK},
  };
  const auto STOP = stoppedAfter(
      {{SIGINT, Sent::DELIVERED}, {SIGTERM, Sent::DELIVERED}, {SIGKILL, Sent::DELIVERED}}, SIGKILL);
  for (const Case& c : CASES) {
    StderrCapture err;
    const auto R =
        reportStop("bpftrace", "probe", STOP, BpftraceRoute{}, "", c.output, c.sizeAtStop);
    const std::string PRINTED = err.text();
    ASSERT_TRUE(R.has_value()) << c.detail;
    EXPECT_EQ(R->cause, ReadinessCause::UNUSABLE) << c.detail;
    EXPECT_EQ(R->report.message, "unusable: probe: " + c.detail);
    EXPECT_EQ(R->report.hint, c.hint) << c.detail;
    EXPECT_EQ(PRINTED, "[bpftrace] probe: " + c.detail + "\n");
  }

  // A SIGTERM sudo refused gave the tracer no time: it is reported apart,
  // and the tracer had not ended after SIGINT alone.
  StderrCapture err;
  const auto R = reportStop(
      "bpftrace", "probe",
      stoppedAfter(
          {{SIGINT, Sent::DELIVERED}, {SIGTERM, Sent::REFUSED}, {SIGKILL, Sent::DELIVERED}},
          SIGKILL),
      BpftraceRoute{}, "", OUTPUT, 12);
  const std::string PRINTED = err.text();
  ASSERT_TRUE(R.has_value());
  EXPECT_EQ(R->report.message, "unusable: probe: the tracer had not ended after SIGINT and was "
                               "killed; its output may be incomplete, and did not grow during the "
                               "stop");
  EXPECT_EQ(PRINTED, "[bpftrace] probe: could not deliver SIGTERM to tracer 4242: sudo -n -- kill "
                     "-15 4242: sudo: a password is required\n[bpftrace] probe: the tracer had not "
                     "ended after SIGINT and was killed; its output may be incomplete, and did not "
                     "grow during the stop\n");
}

/**
 * @test Each reader of a stop claims only what the stop saw, for every result
 * it can return: a row is where the end was seen and the signals tried by
 * then, and each is read with every wait status. Once SIGKILL was tried,
 * refused or not, a bpftrace or offcpu capture fails whatever the status, and
 * the tracer was killed only where that says so; before it a clean end counts
 * wherever it was seen. A tracer had not ended after a signal it was given
 * time for, not after one sudo refused, which is named; an end seen in no
 * signal's wait came during the stop. Of one still running nothing is said of
 * its output's growth, here seen. The attach probe and perf are stopped by the
 * same helper and hold to the same, perf's 5 s after SIGINT included.
 */
TEST(BpfStopTest, SignalNotGivenAndEndNotReadAreNotClaimed) {
  using vernier::bench::BpftraceRoute;
  using vernier::bench::HELPER_STATUS_UNAVAILABLE;
  using vernier::bench::perfStopProblem;
  using vernier::bench::bpftrace_tool::AttachProbe;
  using vernier::bench::bpftrace_tool::judgeProbeStop;
  using vernier::bench::bpftrace_tool::reportStop;
  FakeToolDir dir;
  ASSERT_TRUE(dir.ok());
  const std::string OUTPUT = dir.writeFile("probe.txt", "armed\n@c: 1\n");
  const std::string SILENT = dir.writeFile("probe.err.txt", "");
  const ReadinessContext CTX = dir.context();
  AttachProbe probe;
  probe.what = "probe";

  constexpr Sent D = Sent::DELIVERED;
  constexpr Sent R = Sent::REFUSED;
  constexpr Sent N = Sent::NOT_OBSERVED;
  const std::string INT = "had not ended after SIGINT";
  const std::string BOTH = "had not ended after SIGINT and SIGTERM";
  const std::string AT_THE_STOP = " during the stop";
  const std::string KILL_TRIED = " after SIGKILL was tried";
  struct Shape {
    std::vector<std::pair<int, Sent>> tried;
    Seen seen;
    std::string late; ///< The signals it is said to have outlived.
    std::string when; ///< When it is said to have ended.
  };
  const std::vector<Shape> SHAPES = {
      {{}, Seen::BEFORE_THE_STOP, "", " before the stop"},
      {{}, Seen::AT_A_LOOK, "", AT_THE_STOP},
      {{{SIGINT, D}}, Seen::IN_THE_LAST_WAIT, "", " after SIGINT"},
      {{{SIGINT, N}}, Seen::IN_THE_LAST_WAIT, "", " after SIGINT"},
      {{{SIGINT, D}}, Seen::AT_A_LOOK, INT, AT_THE_STOP},
      {{{SIGINT, R}}, Seen::AT_A_LOOK, "", AT_THE_STOP},
      {{{SIGINT, D}, {SIGTERM, N}}, Seen::IN_THE_LAST_WAIT, INT, " after SIGTERM"},
      {{{SIGINT, R}, {SIGTERM, D}}, Seen::IN_THE_LAST_WAIT, "", " after SIGTERM"},
      {{{SIGINT, N}, {SIGTERM, D}}, Seen::AT_A_LOOK, BOTH, AT_THE_STOP},
      {{{SIGINT, D}, {SIGTERM, R}}, Seen::AT_A_LOOK, INT, AT_THE_STOP},
      {{{SIGINT, R}, {SIGTERM, D}}, Seen::AT_A_LOOK, "had not ended after SIGTERM", AT_THE_STOP},
      {{{SIGINT, R}, {SIGTERM, R}}, Seen::AT_A_LOOK, "", AT_THE_STOP},
      {{{SIGINT, D}, {SIGTERM, D}, {SIGKILL, D}}, Seen::IN_THE_LAST_WAIT, BOTH, KILL_TRIED},
      {{{SIGINT, N}, {SIGTERM, N}, {SIGKILL, N}}, Seen::IN_THE_LAST_WAIT, BOTH, KILL_TRIED},
      {{{SIGINT, R}, {SIGTERM, R}, {SIGKILL, D}}, Seen::IN_THE_LAST_WAIT, "", KILL_TRIED},
      {{{SIGINT, D}, {SIGTERM, D}, {SIGKILL, R}}, Seen::AT_A_LOOK, BOTH, KILL_TRIED},
      {{{SIGINT, R}, {SIGTERM, R}, {SIGKILL, R}}, Seen::AT_A_LOOK, "", KILL_TRIED},
      {{{SIGINT, D}, {SIGTERM, D}, {SIGKILL, D}}, Seen::AT_A_LOOK, BOTH, KILL_TRIED},
      {{{SIGINT, D}, {SIGTERM, D}, {SIGKILL, D}}, Seen::NEVER, INT, ""},
      {{{SIGINT, R}, {SIGTERM, R}, {SIGKILL, R}}, Seen::NEVER, "", ""},
  };
  struct End {
    int waitStatus;
    std::string tracer; ///< How the tracers' reports say it, and one whose stop tried SIGKILL.
    std::string killed;
    std::string perf;
  };
  const std::vector<End> ENDS = {
      {0, "exited with status 0", "exited with status 0" + KILL_TRIED, "exit status 0"},
      {3 << 8, "exited with status 3", "exited with status 3" + KILL_TRIED, "exit status 3"},
      {SIGTERM, "ended on signal 15", "ended on signal 15" + KILL_TRIED, "signal 15"},
      {SIGKILL, "ended on signal 9", "was killed", "signal 9"},
      {HELPER_STATUS_UNAVAILABLE, "",
       "was gone" + KILL_TRIED + ", its end not observed: its exit status was not read",
       "an end this process could not observe: its exit status was not read"},
  };
  for (const Shape& shape : SHAPES) {
    const bool RUNS = shape.seen == Seen::NEVER;
    const bool KILL = shape.tried.size() == 3;
    std::string refusal;               // The first signal sudo refused.
    std::vector<std::string> unproven; // What is said of each signal not seen to be delivered.
    for (const auto& [SIGNAL, SENT] : shape.tried) {
      const std::string NAME = SIGNAL == SIGINT    ? "SIGINT"
                               : SIGNAL == SIGTERM ? "SIGTERM"
                                                   : "SIGKILL";
      const std::string COMMAND = "sudo -n -- kill -" + std::to_string(SIGNAL) + " 4242";
      if (SENT == N) {
        unproven.push_back("whether " + NAME + " reached tracer 4242 is not known: " + COMMAND +
                           ": ");
      } else if (SENT == R) {
        unproven.push_back("could not deliver " + NAME + " to tracer 4242: " + COMMAND +
                           ": sudo: a password is required");
        if (refusal.empty()) {
          refusal = COMMAND + " failed: sudo: a password is required";
        }
      }
    }
    for (const End& end : ENDS) {
      const bool READ = end.waitStatus != HELPER_STATUS_UNAVAILABLE;
      if (RUNS && READ) {
        continue; // One still running has no status.
      }
      const auto STOP = stoppedAfter(shape.tried, end.waitStatus, shape.seen);
      SCOPED_TRACE(std::to_string(shape.tried.size()) + " signals tried, seen" +
                   (RUNS ? " never" : shape.when) +
                   (shape.seen == Seen::AT_A_LOOK ? " at a look: " : ": ") + end.perf +
                   (refusal.empty() ? "" : "; " + refusal));
      const std::string THEN = shape.late.empty() ? "" : shape.late + ", then ";
      EXPECT_EQ(STOP.killTried(), KILL);

      // The tracers' captures: empty when the stop leaves them to their output.
      std::string says = "the tracer " + THEN + end.tracer + shape.when;
      bool fails = true;
      if (RUNS) {
        says = "the tracer is still running and its output may be incomplete; stop it with: kill "
               "-9 <pid>";
      } else if (KILL) {
        says = "the tracer " + (shape.late.empty() ? "" : shape.late + " and ") + end.killed +
               "; its output may be incomplete, and grew during the stop";
      } else if (!READ) {
        says = "the tracer's end could not be observed: its exit status was not read; its output "
               "may be incomplete";
      } else if (end.waitStatus != 0) {
        says += "; its output may be incomplete";
      } else {
        fails = false;
      }
      for (const std::string TAG : {"bpftrace", "offcpu"}) {
        StderrCapture err;
        const auto REPORT = reportStop(TAG.c_str(), "probe", STOP, BpftraceRoute{}, "", OUTPUT, 6);
        const std::string PRINTED = err.text();
        EXPECT_EQ(REPORT ? REPORT->report.message : "complete",
                  fails ? "unusable: probe: " + says : "complete");
        std::string lines;
        for (const std::string& LINE : unproven) {
          lines += "[" + TAG + "] probe: " + LINE + "\n";
        }
        if (fails || shape.when == " after SIGTERM") {
          lines += "[" + TAG + "] probe: " + says + "\n";
        }
        EXPECT_EQ(PRINTED, lines);
      }

      // perf, whose output counts after an end SIGINT brings.
      const std::string ENDED = "ended (" + end.perf + ")";
      const std::string REFUSED = refusal.empty() ? "" : "; " + refusal;
      std::string perf = "perf " + ENDED + ", so its output may be incomplete" + REFUSED;
      if (RUNS) {
        perf = "perf still runs after the stop, so its output is not final" + REFUSED;
      } else if (shape.when == " before the stop") {
        perf = "perf " + ENDED +
               " during the measured phase, so its output covers part of it at most: its words";
      } else if (shape.tried.empty()) {
        perf = "perf " + ENDED +
               " before the stop sent it a signal, so its output may be "
               "incomplete";
      } else if (shape.when == " after SIGINT") {
        perf = end.waitStatus == 0 ? ""
               : READ              ? "perf " + ENDED +
                            " after SIGINT, not as a perf that has written its report ends (by "
                            "SIGINT, or exit status 130 or 0), so its output does not count: its "
                            "words"
                      : "perf " + ENDED +
                            " after SIGINT, so nothing shows that it wrote its report, and its "
                            "output does not count: its words";
      } else if (shape.late.find("SIGINT") != std::string::npos) {
        perf = "perf had not ended 5 s after SIGINT, and then " + ENDED +
               ", so its output may be incomplete" + REFUSED;
      }
      EXPECT_EQ(perfStopProblem(STOP, "its words"), perf);

      // The attach probe, which had attached and printed nothing on its stderr.
      const auto PROBED = judgeProbeStop(BpftraceRoute{}, probe, CTX, STOP, SILENT, true, 900,
                                         RUNS ? "; it still runs" : "");
      std::string probed = "the probe tracer " + THEN + end.tracer + shape.when +
                           "; the run's output may be incomplete";
      if (!refusal.empty()) {
        probed = "denied: cleanup: " + refusal + (RUNS ? "; it still runs" : "");
      } else if (RUNS) {
        probed = "unusable: the probe tracer had not ended after SIGINT, SIGTERM and SIGKILL; it "
                 "still runs";
      } else if (!READ) {
        probed = "unverified: probe: the probe tracer's end could not be observed: its exit "
                 "status was not read; a run here cannot observe its tracer's end either, so its "
                 "captures will not count as complete";
      } else if (shape.tried.empty()) {
        probed = end.waitStatus == 0
                     ? "unusable: probe: the probe tracer ended by itself with status 0 after 900 "
                       "ms, before the check stopped it"
                     : "unusable: probe did not stay attached: no message";
      } else if (shape.when == " after SIGINT") {
        probed = end.waitStatus == 0 ? "ready"
                                     : "unusable: probe: the probe tracer " + end.tracer +
                                           " after SIGINT, with nothing on its stderr; a tracer "
                                           "stopped by SIGINT exits with status 0";
      }
      EXPECT_EQ(PROBED ? PROBED->report.message.substr(0, probed.size()) : "ready", probed);
    }
  }

  // Where the error output was read and is blank, the report says so.
  StderrCapture err;
  const auto REPORT =
      reportStop("bpftrace", "probe", stoppedAfter({{SIGINT, R}, {SIGTERM, D}}, 3 << 8),
                 BpftraceRoute{}, SILENT, OUTPUT, 6);
  (void)err.text();
  ASSERT_TRUE(REPORT.has_value());
  EXPECT_EQ(REPORT->report.message, "unusable: probe: the tracer exited with status 3 after "
                                    "SIGTERM, with nothing on its stderr; its output may be "
                                    "incomplete");
  // A probe that outlived its stop is to be stopped by hand only if it still runs.
  const auto OUTLIVED = stoppedAfter({{SIGINT, D}, {SIGTERM, D}, {SIGKILL, D}},
                                     HELPER_STATUS_UNAVAILABLE, Seen::NEVER);
  for (const std::string LINGERS : {"", "; it still runs"}) {
    const auto PROBED =
        judgeProbeStop(BpftraceRoute{}, probe, CTX, OUTLIVED, SILENT, true, 900, LINGERS);
    ASSERT_TRUE(PROBED.has_value());
    EXPECT_EQ(PROBED->report.hint, LINGERS.empty()
                                       ? "Check the bpftrace build."
                                       : "Stop it by hand, then check the bpftrace build.");
  }
}

/* ----------------------------- perf ----------------------------- */

namespace {

/** @brief A fake perf on PATH, asked about one request. */
class PerfCheckTest : public ::testing::Test {
protected:
  void SetUp() override {
    ASSERT_TRUE(dir_.ok());
    perf_ = dir_.install("fake_perf.sh", "perf");
  }

  ReadinessResult check(std::map<std::string, std::string> env, const std::string& args = "",
                        uid_t euid = 0) const {
    ReadinessRequest request;
    request.backend = "perf";
    request.profileArgs = args;
    request.scope = ReadinessScope::PREFLIGHT;
    return ProfilerRegistry::instance().checkRequest(request, dir_.context(std::move(env), euid));
  }

  FakeToolDir dir_;
  std::string perf_;
};

} // namespace

/** @test One parser decides the mode for the check and the launch. */
TEST(PerfModeTest, ParsesTheSelectedMode) {
  EXPECT_EQ(parsePerfMode(""), PerfMode::STAT);
  EXPECT_EQ(parsePerfMode("-a --per-thread"), PerfMode::STAT);
  EXPECT_EQ(parsePerfMode("record -g"), PerfMode::RECORD);
  EXPECT_EQ(parsePerfMode("  record"), PerfMode::RECORD);
  EXPECT_EQ(parsePerfMode("mem"), PerfMode::MEM);
  EXPECT_EQ(parsePerfMode("c2c"), PerfMode::C2C);
  EXPECT_EQ(parsePerfMode("\trecord\t-g"), PerfMode::RECORD);
  EXPECT_EQ(parsePerfMode(" mem --ldlat 30"), PerfMode::MEM);
  EXPECT_EQ(parsePerfMode("\tc2c -e ldlat-loads"), PerfMode::C2C);
  // The mode is a whole word: a longer word is stat's text.
  EXPECT_EQ(parsePerfMode("recordx -g"), PerfMode::STAT);
  EXPECT_EQ(parsePerfMode("memory"), PerfMode::STAT);
  EXPECT_EQ(parsePerfMode("c2cx"), PerfMode::STAT);
  EXPECT_EQ(parsePerfMode("-e record"), PerfMode::STAT);
  EXPECT_EQ(parsePerfMode(" \t "), PerfMode::STAT);
}

/** @test Counting access is probed with the resolved perf, which the plan keeps. */
TEST_F(PerfCheckTest, CountsWithTheResolvedTool) {
  const ReadinessResult R = check({});
  EXPECT_EQ(R.report.status, EnvReport::Status::Ok) << R.report.message;
  EXPECT_EQ(R.report.message, "perf stat counted cpu-cycles,instructions,branches,branch-misses,"
                              "cache-misses on this process (probe with " +
                                  perf_ + ")");
  const auto PLAN = std::dynamic_pointer_cast<const PerfPlan>(R.plan);
  ASSERT_NE(PLAN, nullptr);
  EXPECT_EQ(PLAN->perf, perf_);
  EXPECT_EQ(PLAN->mode, PerfMode::STAT);
  EXPECT_EQ(dir_.logLines("perf " + perf_ +
                          " stat -x, -e cpu-cycles,instructions,branches,"
                          "branch-misses,cache-misses -p " +
                          std::to_string(::getpid()) + " --timeout 100")
                .size(),
            1U)
      << dir_.log();
  EXPECT_EQ(dir_.logLines("perf " + perf_ + " stat").size(), 1U)
      << "without --profile-args no other perf stat runs:\n"
      << dir_.log();
}

/**
 * @test A perf whose --version fails is unusable, quoting the line in which
 * Ubuntu's launcher names the kernel it has no perf for, and is never asked to
 * count
 */
TEST_F(PerfCheckTest, BrokenPerfIsNeverRun) {
  const ReadinessResult R = check({{"FAKE_PERF_MODE", "broken"}});
  EXPECT_EQ(R.cause, ReadinessCause::UNUSABLE);
  EXPECT_EQ(R.report.message, "unusable: " + perf_ +
                                  " --version: exit status 2: WARNING: perf not found for kernel "
                                  "6.8.0-138")
      << "the launcher's line that names the kernel, not its package advice";
  EXPECT_NE(R.report.hint.find("linux-tools-$(uname -r)"), std::string::npos);
  EXPECT_TRUE(dir_.logLines("perf " + perf_ + " stat").empty()) << dir_.log();
}

/** @test A --version that fails without naming a kernel is quoted by its last three lines */
TEST_F(PerfCheckTest, OtherVersionFailureQuotesItsLastLines) {
  const ReadinessResult R = check({{"FAKE_PERF_MODE", "version-fails"}});
  EXPECT_EQ(R.cause, ReadinessCause::UNUSABLE);
  EXPECT_EQ(R.report.message, "unusable: " + perf_ +
                                  " --version: exit status 1: first reason | second reason | "
                                  "third reason");
}

/**
 * @test A perf whose --version ends by a signal (here SIGUSR1, which leaves no
 * core dump) is unusable, with the signal named, and is never asked to count:
 * a probe a signal ends is no success.
 */
TEST_F(PerfCheckTest, SignalledVersionProbeIsUnusable) {
  const ReadinessResult R = check({{"FAKE_PERF_MODE", "signalled"}});
  EXPECT_EQ(R.cause, ReadinessCause::UNUSABLE) << R.report.message;
  EXPECT_EQ(R.report.message.rfind(
                "unusable: " + perf_ + " --version: ended by signal " + std::to_string(SIGUSR1), 0),
            0U)
      << R.report.message;
  EXPECT_TRUE(dir_.logLines("perf " + perf_ + " stat").empty()) << dir_.log();
}

/**
 * @test A probe whose exit status this process could not read proves
 * nothing: in a process that ignores SIGCHLD or sets SA_NOCLDWAIT, perf's
 * --version shows neither a perf that runs nor one that fails, so the check
 * is not ready, says why and how to let the status through, and never asks
 * that perf to count, whatever its --version did.
 */
TEST_F(PerfCheckTest, ProbeWithoutItsStatusProvesNothing) {
  using Policy = ChildReaping::Policy;
  for (const Policy POLICY : {Policy::IGNORED, Policy::NO_CHILD_WAIT}) {
    const StatusLoss LOSS =
        POLICY == Policy::IGNORED ? StatusLoss::SIGCHLD_IGNORED : StatusLoss::NO_CHILD_WAIT;
    for (const std::string MODE : {"ok", "broken"}) {
      ReadinessResult r;
      {
        const ChildReaping REAPING(POLICY);
        ASSERT_TRUE(REAPING.ok());
        r = check({{"FAKE_PERF_MODE", MODE}});
      }
      EXPECT_EQ(r.cause, ReadinessCause::UNUSABLE) << MODE << ": " << r.report.message;
      EXPECT_EQ(r.report.message.rfind("unusable: " + perf_ +
                                           " --version: ended without an exit status this "
                                           "process could read: " +
                                           describeStatusLoss(LOSS),
                                       0),
                0U)
          << r.report.message;
      EXPECT_EQ(r.report.hint, CHILD_STATUS_REMEDY);
      EXPECT_TRUE(dir_.logLines("perf " + perf_ + " stat").empty()) << dir_.log();
    }
  }
}

/** @test Refused counter access is denied, with the remedies and no elevation. */
TEST_F(PerfCheckTest, DeniedAccessNamesTheRemedy) {
  const ReadinessResult R = check({{"FAKE_PERF_MODE", "denied"}}, "", 1000);
  EXPECT_EQ(R.cause, ReadinessCause::DENIED);
  EXPECT_EQ(R.report.message, "denied: perf stat cannot open the counters as this user: Access to "
                              "performance monitoring and observability operations is limited.");
  EXPECT_EQ(R.report.hint, "Grant CAP_PERFMON to the benchmark, lower kernel.perf_event_paranoid "
                           "(sudo sysctl -w kernel.perf_event_paranoid=2), or run as root; vernier "
                           "does not elevate perf.");
}

/**
 * @test perf's own words when the kernel refuses the counters are quoted: perf
 * 6.8.12 names the event it could not enable, not the paranoid setting
 */
TEST_F(PerfCheckTest, KernelRefusalQuotesPerf) {
  const ReadinessResult R = check({{"FAKE_PERF_MODE", "refused"}}, "", 1000);
  EXPECT_EQ(R.cause, ReadinessCause::DENIED);
  EXPECT_EQ(R.report.message, "denied: perf stat cannot open the counters as this user: Error: | "
                              "No permission to enable cpu-cycles event.");
}

/** @test An event the PMU lacks is a caveat, not a failure. */
TEST_F(PerfCheckTest, UnsupportedEventIsCaveat) {
  const ReadinessResult R = check({{"FAKE_PERF_MODE", "unsupported"}});
  EXPECT_EQ(R.cause, ReadinessCause::CAVEAT);
  EXPECT_EQ(R.report.message, "perf stat counts this process, but cache-misses <not supported> "
                              "here; those columns stay empty");
}

/** @test Modes beyond stat get the access probe and stay unverified past it. */
TEST_F(PerfCheckTest, OtherModesUnverifiedBeyondAccess) {
  const ReadinessResult RECORD = check({}, "record -g");
  EXPECT_EQ(RECORD.report.status, EnvReport::Status::Warning);
  EXPECT_EQ(RECORD.report.message,
            "unverified: perf stat counts this process; perf record itself is not probed before "
            "the run");
  const auto PLAN = std::dynamic_pointer_cast<const PerfPlan>(RECORD.plan);
  ASSERT_NE(PLAN, nullptr);
  EXPECT_EQ(PLAN->mode, PerfMode::RECORD);
  EXPECT_EQ(dir_.logLines("perf " + perf_ + " stat").size(), 1U)
      << "record's text is not given to perf stat:\n"
      << dir_.log();
  const ReadinessResult DENIED = check({{"FAKE_PERF_MODE", "denied"}}, "c2c", 1000);
  EXPECT_EQ(DENIED.cause, ReadinessCause::DENIED) << "known unavailability is not unverified";
}

/** @test A missing or non-executable perf is an error. */
TEST_F(PerfCheckTest, MissingOrNotExecutable) {
  dir_.install("fake_perf.sh", "perf", 0644);
  const ReadinessResult PLAIN = check({});
  EXPECT_EQ(PLAIN.report.message, "unusable: " + perf_ + " is not an executable file");
  FakeToolDir empty;
  ReadinessRequest request;
  request.backend = "perf";
  const ReadinessResult MISSING =
      ProfilerRegistry::instance().checkRequest(request, empty.context());
  EXPECT_EQ(MISSING.report.message, "missing: perf not found on PATH");
}

/** @test The launch runs the perf the plan names, not whatever PATH finds then. */
TEST_F(PerfCheckTest, LaunchRunsThePlannedPath) {
  FakeToolDir other; // the live PATH: no perf at all
  ASSERT_TRUE(other.ok());
  auto plan = std::make_shared<PerfPlan>();
  plan->perf = perf_;
  vernier::bench::PerfConfig cfg;
  cfg.profileTool = "perf";
  cfg.artifactRoot = other.path();
  {
    ScopedEnv path("PATH", other.path());
    ScopedEnv log("FAKE_LOG", dir_.logPath());
    vernier::bench::PerfStatProfiler profiler(cfg, "Perf.Launch", plan);
    profiler.beforeMeasure();
    profiler.afterMeasure(vernier::bench::Stats{});
  }
  EXPECT_EQ(dir_.logLines("perf " + perf_ +
                          " stat -e cpu-cycles,instructions,branches,"
                          "branch-misses,cache-misses -p " +
                          std::to_string(::getpid()))
                .size(),
            1U)
      << dir_.log();
}

/**
 * @test A perf and an artifact root whose paths hold shell punctuation run as
 * checked: the launch executes the checked perf and writes where it says.
 */
TEST_F(PerfCheckTest, LaunchKeepsPunctuationInPaths) {
  const std::string BIN_NAME = "tool's bin $HOME \"q\" `true`";
  const std::string BIN = dir_.makeDirectory(BIN_NAME);
  const std::string PERF = dir_.install("fake_perf.sh", BIN_NAME + "/perf");
  ReadinessRequest request;
  request.backend = "perf";
  request.scope = ReadinessScope::PREFLIGHT;
  const ReadinessResult R = ProfilerRegistry::instance().checkRequest(
      request, ReadinessContext(0, ::getpid(), {{"PATH", BIN}, {"FAKE_LOG", dir_.logPath()}}));
  ASSERT_EQ(R.report.status, EnvReport::Status::Ok) << R.report.message;
  const auto CHECKED = std::dynamic_pointer_cast<const PerfPlan>(R.plan);
  ASSERT_NE(CHECKED, nullptr);
  ASSERT_EQ(CHECKED->perf, PERF);

  const std::string ROOT = dir_.makeDirectory("art's $PWD \"x\" `id`");
  const std::string PID = std::to_string(::getpid());
  for (const std::string& args : {std::string{}, std::string{"record -g"}}) {
    auto plan = std::make_shared<PerfPlan>(*CHECKED);
    plan->mode = parsePerfMode(args);
    vernier::bench::PerfConfig cfg;
    cfg.profileTool = "perf";
    cfg.profileArgs = args;
    cfg.artifactRoot = ROOT;
    ScopedEnv log("FAKE_LOG", dir_.logPath());
    StderrCapture err;
    vernier::bench::PerfStatProfiler profiler(cfg, args.empty() ? "Perf.Stat" : "Perf.Record",
                                              plan);
    profiler.beforeMeasure();
    profiler.afterMeasure(vernier::bench::Stats{});
    const std::string TEXT = err.text();
    EXPECT_EQ(TEXT.find("Syntax error"), std::string::npos) << TEXT;
    EXPECT_EQ(TEXT.find("not found"), std::string::npos) << TEXT;
  }
  // The checked perf answers on --control, so each launch ends with its fifos.
  EXPECT_EQ(dir_.logLines("perf " + PERF +
                          " stat -e cpu-cycles,instructions,branches,branch-misses,cache-misses "
                          "-p " +
                          PID + " --control fifo:")
                .size(),
            1U)
      << dir_.log();
  EXPECT_EQ(dir_.logLines("perf " + PERF + " record -g -p " + PID + " -o " + ROOT +
                          "/Perf.Record.perf/perf.data --control fifo:")
                .size(),
            1U)
      << dir_.log();
  EXPECT_TRUE(std::filesystem::exists(ROOT + "/Perf.Stat.perf/stat.txt"))
      << "the stat redirect did not reach the artifact folder";
  EXPECT_TRUE(std::filesystem::exists(ROOT + "/Perf.Record.perf/record.err.txt"));
}

/**
 * @test The text after record, mem or c2c reaches perf whole, whatever blanks
 * come before the mode word and between it and the rest; text that names no
 * mode is stat's, appended to its command whole
 */
TEST_F(PerfCheckTest, LaunchKeepsTheTextAfterTheModeWord) {
  ReadinessRequest request;
  request.backend = "perf";
  request.scope = ReadinessScope::PREFLIGHT;
  const ReadinessResult R = ProfilerRegistry::instance().checkRequest(
      request, dir_.context({{"FAKE_LOG", dir_.logPath()}}));
  ASSERT_EQ(R.report.status, EnvReport::Status::Ok) << R.report.message;
  const auto CHECKED = std::dynamic_pointer_cast<const PerfPlan>(R.plan);
  ASSERT_NE(CHECKED, nullptr);
  const std::string ROOT = dir_.makeDirectory("art");
  const std::string PID = std::to_string(::getpid());
  const std::string STAT =
      "stat -e cpu-cycles,instructions,branches,branch-misses,cache-misses -p ";
  // Each case: the text, its mode, and perf's words up to the pid and after it
  // (a record case's own data file follows). The fake logs the words one space
  // apart, as the shell split them.
  struct Case {
    std::string args;
    PerfMode mode;
    std::string before;
    std::string after;
  };
  const std::vector<Case> CASES = {
      {"  record -g", PerfMode::RECORD, "record -g -p ", " -o "},
      {"\trecord -g", PerfMode::RECORD, "record -g -p ", " -o "},
      {"record\t-g", PerfMode::RECORD, "record -g -p ", " -o "},
      {" record", PerfMode::RECORD, "record -p ", " -o "},
      {"record  -g  --call-graph dwarf", PerfMode::RECORD, "record -g --call-graph dwarf -p ",
       " -o "},
      {"-e L1-dcache-load-misses", PerfMode::STAT, STAT, " -e L1-dcache-load-misses "},
      {"recordx -g", PerfMode::STAT, STAT, " recordx -g "},
      {"mem --ldlat 30", PerfMode::MEM, "mem record --ldlat 30 -p ", " -o "},
      {" c2c -e ldlat-loads", PerfMode::C2C, "c2c record -e ldlat-loads -p ", " -o "},
  };
  for (std::size_t i = 0; i < CASES.size(); ++i) {
    const Case& C = CASES[i];
    auto plan = std::make_shared<PerfPlan>(*CHECKED);
    plan->mode = parsePerfMode(C.args);
    ASSERT_EQ(plan->mode, C.mode) << C.args;
    vernier::bench::PerfConfig cfg;
    cfg.profileTool = "perf";
    cfg.profileArgs = C.args;
    cfg.artifactRoot = ROOT;
    const std::string NAME = "Perf.Words" + std::to_string(i);
    ScopedEnv log("FAKE_LOG", dir_.logPath());
    {
      vernier::bench::PerfStatProfiler profiler(cfg, NAME, plan);
      profiler.beforeMeasure();
      profiler.afterMeasure(vernier::bench::Stats{});
    }
    const std::map<PerfMode, std::string> DATA_FILE = {{PerfMode::RECORD, "perf.data"},
                                                       {PerfMode::MEM, "perf.mem.data"},
                                                       {PerfMode::C2C, "perf.c2c.data"}};
    const std::string DATA =
        C.mode == PerfMode::STAT ? "" : ROOT + "/" + NAME + ".perf/" + DATA_FILE.at(C.mode);
    EXPECT_EQ(dir_.logLines("perf " + perf_ + " " + C.before + PID + C.after + DATA).size(), 1U)
        << "--profile-args '" << C.args << "':\n"
        << dir_.log();
  }
}

/**
 * @test Each perf stat option whose report the backend cannot read, in each
 * spelling perf takes, is refused as configuration before perf is run; the
 * option is named as perf's manual names it
 */
TEST_F(PerfCheckTest, StatLayoutOptionsAreRefused) {
  const std::string LAYOUT = " in --profile-args makes perf stat print its report in a layout "
                             "the backend does not read";
  const std::string ELSEWHERE = " in --profile-args makes perf stat write its report where the "
                                "backend does not read it";
  const std::vector<std::pair<std::string, std::string>> CASES = {
      {"-x,", "-x" + LAYOUT},
      {"-x ;", "-x" + LAYOUT},
      {"--field-separator=,", "--field-separator" + LAYOUT},
      {"-I 100", "-I" + LAYOUT},
      {"-I100", "-I" + LAYOUT},
      {"--interval-print=100", "--interval-print" + LAYOUT},
      {"--interval-count 3", "--interval-count" + LAYOUT},
      {"--interval-clear", "--interval-clear" + LAYOUT},
      {"--per-thread", "--per-thread" + LAYOUT},
      {"-j", "-j" + LAYOUT},
      {"--json-output", "--json-output" + LAYOUT},
      {"--metric-only", "--metric-only" + LAYOUT},
      {"-A", "-A" + LAYOUT},
      {"--no-aggr", "--no-aggr" + LAYOUT},
      {"--no-merge", "--no-merge" + LAYOUT},
      {"--per-core", "--per-core" + LAYOUT},
      {"--per-socket", "--per-socket" + LAYOUT},
      {"--per-die", "--per-die" + LAYOUT},
      {"--per-node", "--per-node" + LAYOUT},
      {"--per-cache=L2", "--per-cache" + LAYOUT},
      {"--quiet", "--quiet" + LAYOUT},
      // perf repeats its count after the window has ended, and reports
      // every event of the repeats as not counted.
      {"-r 2", "-r" + LAYOUT},
      {"--repeat=3", "--repeat" + LAYOUT},
      {"-o counts.txt", "-o" + ELSEWHERE},
      {"-ocounts.txt", "-o" + ELSEWHERE},
      {"--output=counts.txt", "--output" + ELSEWHERE},
      {"--append", "--append" + ELSEWHERE},
      {"--log-fd 3", "--log-fd" + ELSEWHERE},
      // Grouped letters, a value attached or in the next word, and a value
      // given with '=' that leaves the next word an option.
      {"-Bj", "-j" + LAYOUT},
      {"-ecycles -x,", "-x" + LAYOUT},
      {"-e cycles --per-thread", "--per-thread" + LAYOUT},
      {"--event=cycles --quiet", "--quiet" + LAYOUT},
  };
  for (const auto& [ARGS, MESSAGE] : CASES) {
    const ReadinessResult R = check({{"FAKE_LOG", dir_.logPath()}}, ARGS);
    EXPECT_EQ(R.cause, ReadinessCause::CONFIGURATION) << ARGS << ": " << R.report.message;
    EXPECT_EQ(R.report.message, "configuration: " + MESSAGE) << ARGS;
    const std::string OPTION = MESSAGE.substr(0, MESSAGE.find(' '));
    EXPECT_EQ(R.report.hint, "Drop " + OPTION +
                                 ": the backend reads perf stat's default report from its "
                                 "standard error; run perf stat by hand for another layout or "
                                 "destination.")
        << ARGS;
  }
  EXPECT_EQ(dir_.log(), "") << "perf ran for a refused request";
}

/**
 * @test Text that would make perf stat do more than count the benchmark's
 * process in the measured window is refused before perf runs: a command,
 * another target, the whole system, its own timing; so is an option perf
 * stat has no letter or whole name for, a shortened long name among them,
 * which perf takes for the option it begins. Each is named as written, a
 * command's word in quotes, with the remedy for its kind
 */
TEST_F(PerfCheckTest, StatTextBeyondCountingIsRefused) {
  const std::string COMMAND = " in --profile-args makes perf stat run a command";
  const std::string TARGET = " in --profile-args sets what perf stat counts, which the backend "
                             "sets to the benchmark's process";
  const std::string SYSTEM = " in --profile-args makes perf stat measure or change the whole "
                             "system";
  const std::string WINDOW = " in --profile-args sets when perf stat counts, which the backend "
                             "sets to the measured window";
  const std::string NEGATION = " in --profile-args undoes an option the backend refuses or sets "
                               "itself";
  const std::string UNKNOWN = " in --profile-args is not a perf stat option the backend knows";
  const auto COUNT_ONLY = [](const std::string& name) {
    return "Drop " + name +
           ": the backend has perf stat count the benchmark's process and do nothing else; run "
           "perf stat by hand for more.";
  };
  const auto TIMED = [](const std::string& name) {
    return "Drop " + name +
           ": the backend starts and stops perf stat's count with the measured "
           "window.";
  };
  const std::string SPELL = "Write perf stat's options as perf stat -h lists them, a long one by "
                            "its whole name: perf stat takes a shortened name for the option it "
                            "begins.";
  struct Case {
    std::string args;
    std::string name;
    std::string message;
    std::string hint;
  };
  const std::vector<Case> CASES = {
      // A word that is neither an option nor an option's value is the
      // command perf runs, as is everything after "--".
      {"touch made-by-perf", "'touch'", COMMAND, COUNT_ONLY("'touch'")},
      {"-e cycles touch made-by-perf", "'touch'", COMMAND, COUNT_ONLY("'touch'")},
      {"-B ajax", "'ajax'", COMMAND, COUNT_ONLY("'ajax'")},
      {"-", "'-'", COMMAND, COUNT_ONLY("'-'")},
      {"-- touch made-by-perf", "--", COMMAND, COUNT_ONLY("--")},
      {"-- -x,", "--", COMMAND, COUNT_ONLY("--")},
      {"--no-event cycles", "'cycles'", COMMAND, COUNT_ONLY("'cycles'")},
      {"--pre=true", "--pre", COMMAND, COUNT_ONLY("--pre")},
      {"--post true", "--post", COMMAND, COUNT_ONLY("--post")},
      {"-p 1", "-p", TARGET, COUNT_ONLY("-p")},
      {"--pid=1", "--pid", TARGET, COUNT_ONLY("--pid")},
      {"-t 1", "-t", TARGET, COUNT_ONLY("-t")},
      {"--tid 1", "--tid", TARGET, COUNT_ONLY("--tid")},
      {"-a", "-a", TARGET, COUNT_ONLY("-a")},
      {"--all-cpus", "--all-cpus", TARGET, COUNT_ONLY("--all-cpus")},
      {"-Ba", "-a", TARGET, COUNT_ONLY("-a")},
      {"-C 0", "-C", TARGET, COUNT_ONLY("-C")},
      {"--cpu=0", "--cpu", TARGET, COUNT_ONLY("--cpu")},
      {"-G user.slice", "-G", TARGET, COUNT_ONLY("-G")},
      {"--cgroup user.slice", "--cgroup", TARGET, COUNT_ONLY("--cgroup")},
      {"--for-each-cgroup user.slice", "--for-each-cgroup", TARGET,
       COUNT_ONLY("--for-each-cgroup")},
      {"--iostat", "--iostat", SYSTEM, COUNT_ONLY("--iostat")},
      {"--iostat=default", "--iostat", SYSTEM, COUNT_ONLY("--iostat")},
      {"--smi-cost", "--smi-cost", SYSTEM, COUNT_ONLY("--smi-cost")},
      {"-S", "-S", SYSTEM, COUNT_ONLY("-S")},
      {"--sync", "--sync", SYSTEM, COUNT_ONLY("--sync")},
      {"--control fd:0", "--control", WINDOW, TIMED("--control")},
      {"--control=fifo:ctl,ack", "--control", WINDOW, TIMED("--control")},
      {"--timeout 3000", "--timeout", WINDOW, TIMED("--timeout")},
      {"--timeout=10", "--timeout", WINDOW, TIMED("--timeout")},
      // A delay moves the start of the count; one of -1 starts perf with
      // every counter off, which the backend never turns on.
      {"-D 10", "-D", WINDOW, TIMED("-D")},
      {"-D -1", "-D", WINDOW, TIMED("-D")},
      {"-D-1", "-D", WINDOW, TIMED("-D")},
      {"-BD-1", "-D", WINDOW, TIMED("-D")},
      {"-BD -1", "-D", WINDOW, TIMED("-D")},
      {"--delay=-1", "--delay", WINDOW, TIMED("--delay")},
      {"--delay -1", "--delay", WINDOW, TIMED("--delay")},
      // Undone, the pid leaves perf counting the whole system, and the count
      // of repeats leaves it repeating without end.
      {"--no-pid", "--no-pid", NEGATION, COUNT_ONLY("--no-pid")},
      {"--no-repeat", "--no-repeat", NEGATION, COUNT_ONLY("--no-repeat")},
      {"--no-pre", "--no-pre", NEGATION, COUNT_ONLY("--no-pre")},
      {"--no-sync", "--no-sync", NEGATION, COUNT_ONLY("--no-sync")},
      {"--no-delay", "--no-delay", NEGATION, COUNT_ONLY("--no-delay")},
      {"--aggr", "--aggr", NEGATION, COUNT_ONLY("--aggr")},
      {"--del=-1", "--del", UNKNOWN, SPELL},
      {"--pos=touch", "--pos", UNKNOWN, SPELL},
      {"--per-thr", "--per-thr", UNKNOWN, SPELL},
      {"--metric-o", "--metric-o", UNKNOWN, SPELL},
      {"--sy", "--sy", UNKNOWN, SPELL},
      {"--no-such-option", "--no-such-option", UNKNOWN, SPELL},
      {"-z", "-z", UNKNOWN, SPELL},
      {"-Bz", "-z", UNKNOWN, SPELL},
  };
  for (const Case& C : CASES) {
    const ReadinessResult R = check({}, C.args);
    EXPECT_EQ(R.cause, ReadinessCause::CONFIGURATION) << C.args << ": " << R.report.message;
    EXPECT_EQ(R.report.message, "configuration: " + C.name + C.message) << C.args;
    EXPECT_EQ(R.report.hint, C.hint) << C.args;
  }
  EXPECT_EQ(dir_.log(), "") << "perf ran for a refused request";
}

/**
 * @test Options whose report the backend reads are not refused: an added
 * event, big numbers, user-space counting, detailed counts; a word that is
 * an option's value, attached or the next word, is not read as an option or
 * a command; the negation of an option the check takes is taken, and takes
 * no value; record's own options are record's
 */
TEST_F(PerfCheckTest, StatOptionsTheBackendReadsAreNotRefused) {
  for (const std::string ARGS : {"-e L1-dcache-load-misses", "-B", "--all-user", "-d", "-vv",
                                 "-e --per-thread", "--event --quiet", "-einstructions",
                                 "--td-level 1", "--no-big-num -B", "--inherit", "record -j any"}) {
    const ReadinessResult R = check({}, ARGS);
    EXPECT_NE(R.cause, ReadinessCause::CONFIGURATION) << ARGS << ": " << R.report.message;
  }
}

/**
 * @test stat's text, once cleared, is given to one more bounded perf stat on
 * this process as the run gives it to perf: its words after the pid, in the
 * run's layout, as argv through no shell. Text perf refuses there is
 * configuration, quoting perf's first line; the probe follows the access
 * probe, whose answer a denied perf keeps
 */
TEST_F(PerfCheckTest, StatTextIsProbedAsTheRunGivesIt) {
  const std::string PROBE = "perf " + perf_ +
                            " stat -e cpu-cycles,instructions,branches,branch-misses,cache-misses "
                            "-p " +
                            std::to_string(::getpid()) + " --timeout 100 ";
  const ReadinessResult REFUSED = check({}, "-e  no-such-event");
  EXPECT_EQ(REFUSED.cause, ReadinessCause::CONFIGURATION) << REFUSED.report.message;
  EXPECT_EQ(REFUSED.report.message,
            "configuration: perf stat refused --profile-args '-e no-such-event' (exit status "
            "129): event syntax error: 'no-such-event'");
  EXPECT_EQ(REFUSED.report.hint, "Correct or drop --profile-args: the run appends it to perf stat "
                                 "-e cpu-cycles,instructions,branches,branch-misses,cache-misses "
                                 "-p <the benchmark's pid>.");
  EXPECT_EQ(dir_.logLines(PROBE + "-e no-such-event pid=").size(), 1U) << dir_.log();

  // perf's first line, without the spaces perf starts it with.
  const ReadinessResult UNAVAILABLE = check({}, "--no-event");
  EXPECT_EQ(UNAVAILABLE.report.message,
            "configuration: perf stat refused --profile-args '--no-event' (exit status 129): "
            "Error: option `no-event' isn't available");

  // -B is refused beside the access probe's -x, and taken in the run's layout.
  const ReadinessResult TAKEN = check({}, "-B");
  EXPECT_EQ(TAKEN.cause, ReadinessCause::READY) << TAKEN.report.message;
  EXPECT_EQ(dir_.logLines(PROBE + "-B pid=").size(), 1U) << dir_.log();

  // The words reach perf as they are: a shell would take the quotes away.
  const ReadinessResult QUOTED = check({}, "-e '$HOME'");
  EXPECT_EQ(QUOTED.cause, ReadinessCause::READY) << QUOTED.report.message;
  EXPECT_EQ(dir_.logLines(PROBE + "-e '$HOME' pid=").size(), 1U) << dir_.log();

  const ReadinessResult DENIED =
      check({{"FAKE_PERF_MODE", "denied"}}, "-e L1-dcache-load-misses", 1000);
  EXPECT_EQ(DENIED.cause, ReadinessCause::DENIED) << DENIED.report.message;
}

/* ----------------------------- bpftrace and off-CPU ----------------------------- */

/**
 * @test bpftrace and offcpu take no mode: a word in --profile-args is refused
 * as configuration, with the tracer on PATH, before any probe of it runs
 */
TEST(TracerModeWordTest, BpftraceAndOffCpuRefuseAModeWord) {
  for (const std::string BACKEND : {"offcpu", "bpftrace"}) {
    FakeToolDir dir;
    ASSERT_TRUE(dir.ok());
    dir.install("fake_bpftrace.sh", "bpftrace");
    ReadinessRequest request;
    request.backend = BACKEND;
    request.profileArgs = "stacks";
    request.scope = ReadinessScope::PREFLIGHT;
    const ReadinessResult R = ProfilerRegistry::instance().checkRequest(
        request, dir.context({{"FAKE_LOG", dir.logPath()}}));
    EXPECT_EQ(R.cause, ReadinessCause::CONFIGURATION) << BACKEND << ": " << R.report.message;
    EXPECT_EQ(R.report.message,
              "configuration: 'stacks' is not a mode of " + BACKEND + ", which takes none");
    EXPECT_EQ(R.report.hint, "Drop --profile-args: " + BACKEND + " takes no mode.");
    EXPECT_EQ(dir.log(), "") << BACKEND << ": the tracer was started";
  }
}

/**
 * @test PERF_BPF_FMT is text or json in any case, and an empty value is text:
 * any other value is refused as configuration, naming it, with bpftrace on
 * PATH and before anything runs; the values taken go on to look for
 * bpftrace (here not on PATH)
 */
TEST(BpftraceSettingsTest, FormatIsTextOrJson) {
  ReadinessRequest request;
  request.backend = "bpftrace";
  request.scope = ReadinessScope::PREFLIGHT;
  FakeToolDir dir;
  ASSERT_TRUE(dir.ok());
  dir.install("fake_bpftrace.sh", "bpftrace");
  for (const std::string VALUE : {"yaml", "YAML", "jsonl", " json", "text "}) {
    const ReadinessResult R = ProfilerRegistry::instance().checkRequest(
        request, dir.context({{"FAKE_LOG", dir.logPath()}, {"PERF_BPF_FMT", VALUE}}));
    EXPECT_EQ(R.cause, ReadinessCause::CONFIGURATION) << VALUE << ": " << R.report.message;
    EXPECT_EQ(R.report.message,
              "configuration: PERF_BPF_FMT='" + VALUE + "' is not an output format");
    EXPECT_EQ(R.report.hint,
              "Set PERF_BPF_FMT to text or json, in any case, or leave it unset or empty for "
              "text.");
  }
  EXPECT_EQ(dir.log(), "") << "the tracer was started";
  FakeToolDir withoutBpftrace;
  ASSERT_TRUE(withoutBpftrace.ok());
  for (const std::string VALUE : {"", "text", "TEXT", "json", "Json", "JSON"}) {
    const ReadinessResult R = ProfilerRegistry::instance().checkRequest(
        request, withoutBpftrace.context({{"PERF_BPF_FMT", VALUE}}));
    EXPECT_EQ(R.cause, ReadinessCause::MISSING) << "'" << VALUE << "': " << R.report.message;
  }
}

/**
 * @test A PERF_BPF_OUT that is set and not empty is refused as configuration,
 * naming --profile-output-dir, with bpftrace on PATH and before anything
 * runs, whatever PERF_BPF says; an empty one goes on (here to look for
 * bpftrace, not on PATH)
 */
TEST(BpftraceSettingsTest, OutputFolderVariableIsRefused) {
  ReadinessRequest request;
  request.backend = "bpftrace";
  request.scope = ReadinessScope::PREFLIGHT;
  FakeToolDir dir;
  ASSERT_TRUE(dir.ok());
  dir.install("fake_bpftrace.sh", "bpftrace");
  for (const std::map<std::string, std::string>& settings :
       {std::map<std::string, std::string>{{"PERF_BPF_OUT", "/tmp/bpf-out"}},
        std::map<std::string, std::string>{{"PERF_BPF_OUT", "/tmp/bpf-out"}, {"PERF_BPF", "1"}},
        std::map<std::string, std::string>{{"PERF_BPF_OUT", "out"}, {"PERF_BPF", "0"}}}) {
    std::map<std::string, std::string> extra = settings;
    extra["FAKE_LOG"] = dir.logPath();
    const ReadinessResult R =
        ProfilerRegistry::instance().checkRequest(request, dir.context(extra));
    const std::string VALUE = settings.at("PERF_BPF_OUT");
    EXPECT_EQ(R.cause, ReadinessCause::CONFIGURATION) << VALUE << ": " << R.report.message;
    EXPECT_EQ(R.report.message, "configuration: PERF_BPF_OUT='" + VALUE +
                                    "' would put every case's capture in one folder, each case "
                                    "overwriting the last's files");
    EXPECT_EQ(R.report.hint, "Unset PERF_BPF_OUT, and pass --profile-output-dir <dir> to put each "
                             "case's capture folder, <Suite.Case>.bpf, under <dir>.");
  }
  EXPECT_EQ(dir.log(), "") << "the tracer was started";
  FakeToolDir withoutBpftrace;
  ASSERT_TRUE(withoutBpftrace.ok());
  const ReadinessResult EMPTY = ProfilerRegistry::instance().checkRequest(
      request, withoutBpftrace.context({{"PERF_BPF_OUT", ""}}));
  EXPECT_EQ(EMPTY.cause, ReadinessCause::MISSING) << EMPTY.report.message;
}

/* ----------------------------- gperf ----------------------------- */

namespace {

/** @brief Analyzer fakes on PATH, asked about one gperf request. */
class GperfCheckTest : public ::testing::Test {
protected:
  void SetUp() override {
    ASSERT_TRUE(dir_.ok());
    if (UB_HAS_GPERF_CPU == 0) {
      GTEST_SKIP() << "gperftools CPU profiling is not compiled in";
    }
  }

  /** @brief What the row says the build supports. */
  static std::string built() {
    return UB_HAS_GPERF_HEAP != 0 ? " (built: cpu, heap)" : " (built: cpu)";
  }

  ReadinessResult check(bool analyze, const std::string& args = "",
                        std::map<std::string, std::string> extra = {}) const {
    ReadinessRequest request;
    request.backend = "gperf";
    request.profileArgs = args;
    request.analyze = analyze;
    request.scope = ReadinessScope::PREFLIGHT;
    return ProfilerRegistry::instance().checkRequest(request, dir_.context(std::move(extra)));
  }

  FakeToolDir dir_;
};

} // namespace

/**
 * @test A start-up profile variable naming a file refuses the requests of its
 * kind only, an empty one refuses nothing, and each value is decided on its own
 */
TEST_F(GperfCheckTest, StartupProfileVariableIsRefused) {
  ReadinessRequest request;
  request.backend = "gperf";
  request.scope = ReadinessScope::PREFLIGHT;
  ProfilerRegistry& registry = ProfilerRegistry::instance();
  const std::string FILE = dir_.path() + "/whole.prof";
  const ReadinessResult CPU = registry.checkRequest(request, dir_.context({{"CPUPROFILE", FILE}}));
  EXPECT_EQ(CPU.cause, ReadinessCause::CONFIGURATION);
  EXPECT_EQ(CPU.report.message, "configuration: CPUPROFILE is set in the environment: gperftools "
                                "then profiles the whole process from its start, and no case's own "
                                "CPU profile can start beside that one");
  EXPECT_EQ(CPU.report.hint, "Unset CPUPROFILE: --profile gperf profiles each case on its own.");
  EXPECT_EQ(registry.checkRequest(request, dir_.context({{"CPUPROFILE", ""}})).cause,
            ReadinessCause::READY)
      << "an empty CPUPROFILE starts no profile";
  EXPECT_EQ(registry.checkRequest(request, dir_.context()).cause, ReadinessCause::READY);
  EXPECT_EQ(registry.checkRequest(request, dir_.context({{"HEAPPROFILE", FILE}})).cause,
            ReadinessCause::READY)
      << "HEAPPROFILE starts a heap profile, which a CPU request does not take";
  request.profileArgs = "heap";
  const ReadinessResult HEAP =
      registry.checkRequest(request, dir_.context({{"HEAPPROFILE", FILE}}));
  if (UB_HAS_GPERF_HEAP != 0) {
    EXPECT_EQ(HEAP.cause, ReadinessCause::CONFIGURATION);
    EXPECT_EQ(HEAP.report.message, "configuration: HEAPPROFILE is set in the environment: "
                                   "gperftools then profiles the whole process from its start, and "
                                   "no case's own heap profile can start beside that one");
    EXPECT_EQ(registry.checkRequest(request, dir_.context({{"CPUPROFILE", FILE}})).cause,
              ReadinessCause::READY)
        << "CPUPROFILE starts a CPU profile, which a heap request does not take";
  } else {
    EXPECT_EQ(HEAP.cause, ReadinessCause::UNSUPPORTED) << "heap profiling is not built here";
  }
}

/**
 * @test A run decides again when a start-up profile variable changes: the
 * registry keeps one decision per request and context, and both variables are
 * the decision's inputs
 */
TEST_F(GperfCheckTest, StartupProfileVariableChangeIsANewDecision) {
  ProfilerRegistry& registry = ProfilerRegistry::instance();
  vernier::bench::PerfConfig cfg;
  cfg.profileTool = "gperf";
  cfg.artifactRoot = dir_.path();
  const StderrCapture QUIET;
  for (const auto& [VARIABLE, ARGS] :
       {std::pair{"CPUPROFILE", ""}, std::pair{"HEAPPROFILE", "heap"}}) {
    if (std::string{ARGS} == "heap" && UB_HAS_GPERF_HEAP == 0) {
      continue; // a heap request is unsupported in this build, whatever is set
    }
    cfg.profileArgs = ARGS;
    EXPECT_EQ(
        registry
            .make("gperf", cfg, "Gperf.Decided", dir_.context({{VARIABLE, dir_.path() + "/whole"}}))
            ->artifactDir(),
        "")
        << VARIABLE << " set: the request is refused";
    EXPECT_NE(registry.make("gperf", cfg, "Gperf.Decided", dir_.context())->artifactDir(), "")
        << VARIABLE << " unset: the request is decided again";
  }
  registry.resetReadiness();
}

namespace {

/** @brief The modes @p args selects; fails the test when it is refused. */
GperfModes gperfModes(const std::string& args) {
  GperfModes modes;
  const auto REFUSED = parseGperfModes(args, modes);
  EXPECT_FALSE(REFUSED.has_value()) << "'" << args << "': " << REFUSED->report.message;
  return modes;
}

} // namespace

/** @test Each word, and each combination of them, selects its modes; none selects cpu. */
TEST(GperfModeTest, ParsesTheSelectedModes) {
  for (const auto& [ARGS, CPU, HEAP] : std::vector<std::tuple<std::string, bool, bool>>{
           {"", true, false},
           {"  ", true, false},
           {"cpu", true, false},
           {"heap", false, true},
           {"both", true, true},
           {"cpu,heap", true, true},
           {"heap cpu", true, true},
           {"heap,heap", false, true},
           {"both, cpu", true, true},
       }) {
    const GperfModes MODES = gperfModes(ARGS);
    EXPECT_EQ(MODES.cpu, CPU) << "'" << ARGS << "'";
    EXPECT_EQ(MODES.heap, HEAP) << "'" << ARGS << "'";
  }
}

/**
 * @test A word that is not a mode is refused whole, with the configuration
 * error every backend gives such a word, and selects nothing; a mode's name
 * inside another word is not that mode.
 */
TEST(GperfModeTest, RefusesAWordThatIsNotAMode) {
  for (const auto& [ARGS, WORD] : std::vector<std::pair<std::string, std::string>>{
           {"nonsense", "nonsense"},
           {"cpuheap", "cpuheap"},
           {"xcpu", "xcpu"},
           {"heap-ish", "heap-ish"},
           {"CPU", "CPU"},
           {"cpu,nonsense", "nonsense"},
           {"both;", "both;"},
       }) {
    GperfModes modes;
    modes.cpu = modes.heap = true;
    const auto REFUSED = parseGperfModes(ARGS, modes);
    ASSERT_TRUE(REFUSED.has_value()) << "'" << ARGS << "' was accepted";
    EXPECT_EQ(REFUSED->report.status, EnvReport::Status::Error);
    EXPECT_EQ(REFUSED->cause, ReadinessCause::CONFIGURATION);
    EXPECT_FALSE(REFUSED->collectionReady());
    EXPECT_EQ(REFUSED->report.message,
              "configuration: '" + WORD +
                  "' is not a mode of gperf; its modes are cpu, heap, both");
    EXPECT_EQ(REFUSED->report.hint, "Use one of cpu, heap, both in --profile-args, or drop it.");
    EXPECT_FALSE(modes.cpu || modes.heap) << "'" << ARGS << "' left a mode selected";
  }
}

/**
 * @test The check refuses such a word first, in every build (with gperftools
 * or without), so a run creates nothing for it and fails, as the doctor says.
 */
TEST(GperfModeTest, CheckRefusesAWordBeforeAnythingElse) {
  FakeToolDir dir;
  ReadinessRequest request;
  request.backend = "gperf";
  request.profileArgs = "nonsense";
  request.scope = ReadinessScope::RUNTIME;
  const ReadinessResult R = ProfilerRegistry::instance().checkRequest(request, dir.context());
  EXPECT_EQ(R.report.status, EnvReport::Status::Error);
  EXPECT_EQ(R.cause, ReadinessCause::CONFIGURATION);
  EXPECT_FALSE(R.collectionReady());
  EXPECT_EQ(R.report.message,
            "configuration: 'nonsense' is not a mode of gperf; its modes are cpu, heap, both");
  EXPECT_EQ(R.plan, nullptr) << "a refused request carries no plan to build a profiler from";
}

/** @test Without --profile-analyze a missing analyzer is only information. */
TEST_F(GperfCheckTest, AnalysisOffNeedsNoAnalyzer) {
  const ReadinessResult R = check(false);
  EXPECT_EQ(R.report.status, EnvReport::Status::Ok) << R.report.message;
  EXPECT_EQ(R.report.message, "gperftools profiles cpu" + built() +
                                  "; no analyzer on PATH (only --profile-analyze needs one)");
}

/**
 * @test Through the registry, the plan carries the analysis decision: the
 * analyzer, whether the analysis runs and, when a promised one cannot, why it
 * is skipped. Its analysis-stage Error is the request's result and the
 * capture still runs; without the promise the request is ready
 */
TEST_F(GperfCheckTest, PlanCarriesTheAnalysisDecision) {
  const auto PLAN_OF = [](const ReadinessResult& r) {
    return std::dynamic_pointer_cast<const GperfPlan>(r.plan);
  };
  const ReadinessResult NONE = check(true);
  EXPECT_EQ(NONE.report.status, EnvReport::Status::Error);
  EXPECT_EQ(NONE.stage, vernier::bench::ReadinessStage::ANALYSIS);
  EXPECT_EQ(NONE.cause, ReadinessCause::MISSING);
  EXPECT_TRUE(NONE.collectionReady()) << "the capture still runs";
  ASSERT_NE(PLAN_OF(NONE), nullptr);
  EXPECT_EQ(PLAN_OF(NONE)->analyzer, "");
  EXPECT_FALSE(PLAN_OF(NONE)->analysisReady);
  EXPECT_EQ(PLAN_OF(NONE)->analysisSkipped, "no google-pprof or pprof on PATH");

  const std::string GOOGLE = dir_.install("fake_pprof.sh", "google-pprof");
  const ReadinessResult READY = check(true);
  EXPECT_EQ(READY.report.status, EnvReport::Status::Ok) << READY.report.message;
  EXPECT_EQ(READY.report.message,
            "gperftools profiles cpu" + built() + "; --profile-analyze runs " + GOOGLE);
  ASSERT_NE(PLAN_OF(READY), nullptr);
  EXPECT_EQ(PLAN_OF(READY)->analyzer, GOOGLE);
  EXPECT_TRUE(PLAN_OF(READY)->analysisReady);
  EXPECT_EQ(PLAN_OF(READY)->analysisSkipped, "");

  const ReadinessResult BROKEN = check(true, "", {{"FAKE_PPROF_MODE", "fail"}});
  EXPECT_EQ(BROKEN.report.status, EnvReport::Status::Error);
  EXPECT_EQ(BROKEN.stage, vernier::bench::ReadinessStage::ANALYSIS);
  EXPECT_EQ(BROKEN.cause, ReadinessCause::UNUSABLE);
  EXPECT_TRUE(BROKEN.collectionReady()) << "the capture still runs";
  ASSERT_NE(PLAN_OF(BROKEN), nullptr);
  EXPECT_EQ(PLAN_OF(BROKEN)->analyzer, GOOGLE);
  EXPECT_FALSE(PLAN_OF(BROKEN)->analysisReady);
  EXPECT_EQ(PLAN_OF(BROKEN)->analysisSkipped, GOOGLE + " does not run");
  const ReadinessResult OFF = check(false, "", {{"FAKE_PPROF_MODE", "fail"}});
  EXPECT_EQ(OFF.report.status, EnvReport::Status::Ok) << OFF.report.message;
}

/** @test A heap request without heap support is a collection error naming the option. */
TEST_F(GperfCheckTest, HeapWithoutSupportIsCollectionError) {
  if (UB_HAS_GPERF_HEAP != 0) {
    GTEST_SKIP() << "heap profiling is compiled in";
  }
  for (const char* ARGS : {"heap", "both"}) {
    const ReadinessResult R = check(false, ARGS);
    EXPECT_EQ(R.report.status, EnvReport::Status::Error) << ARGS;
    EXPECT_FALSE(R.collectionReady()) << ARGS;
    EXPECT_EQ(R.report.message.rfind("unsupported: heap profiling is not compiled in", 0), 0U);
    EXPECT_NE(R.report.hint.find("-DVERNIER_LINK_TCMALLOC=ON"), std::string::npos);
  }
}

/** @test A failing analyzer is reported with its status, and cpu.prof is kept. */
TEST_F(GperfCheckTest, FailingAnalyzerKeepsTheRawProfile) {
  const std::string PPROF = dir_.install("fake_pprof.sh", "pprof");
  auto plan = std::make_shared<GperfPlan>();
  plan->modes.cpu = true;
  plan->analyze = true;
  plan->analyzer = PPROF;
  plan->analysisReady = true; // its --help worked; reading this profile fails
  vernier::bench::PerfConfig cfg;
  cfg.profileTool = "gperf";
  cfg.profileAnalyze = true;
  cfg.artifactRoot = dir_.path();
  std::string err;
  ProfilerRegistry::instance().resetFailures();
  {
    ScopedEnv mode("FAKE_PPROF_MODE", "fail-on-profile");
    ScopedEnv log("FAKE_LOG", dir_.logPath());
    vernier::bench::GperfProfiler profiler(cfg, "Gperf.Fails", plan);
    vernier::bench::test::StderrCapture capture;
    profiler.beforeMeasure();
    volatile double sink = 0;
    for (int i = 0; i < 2000000; ++i) {
      sink = sink + i * 0.5;
    }
    profiler.afterMeasure(vernier::bench::Stats{});
    err = capture.text();
  }
  const std::string CPU_PROF = dir_.path() + "/Gperf.Fails.gperf/cpu.prof";
  EXPECT_NE(err.find("[FAIL] Profiler 'gperf' (Gperf.Fails): analysis: unusable: " + PPROF +
                     " failed on the profile: exit status 1: fake pprof: cannot read profile; "
                     "raw profile kept at " +
                     CPU_PROF + "\n   Run it by hand to see why: " + PPROF +
                     " --text --cum --lines "),
            std::string::npos)
      << err;
  const std::vector<vernier::bench::ProfileFailure> FAILED =
      ProfilerRegistry::instance().failures();
  ProfilerRegistry::instance().resetFailures();
  ASSERT_EQ(FAILED.size(), 1U) << "the failed analysis is the run's failure";
  EXPECT_EQ(FAILED[0].backend, "gperf");
  EXPECT_EQ(FAILED[0].test, "Gperf.Fails");
  EXPECT_EQ(FAILED[0].result.stage, vernier::bench::ReadinessStage::ANALYSIS);
  std::error_code ec;
  EXPECT_TRUE(std::filesystem::exists(CPU_PROF, ec)) << "the raw capture is never removed";
  EXPECT_EQ(dir_.logLines("pprof " + PPROF + " --text --cum --lines ").size(), 1U) << dir_.log();
  EXPECT_TRUE(dir_.logLines("pprof " + PPROF + " --text --lines ").empty())
      << "the second view is skipped after a failure";
}

/** @test An analyzer that prints no report is said to, instead of leaving empty headers. */
TEST_F(GperfCheckTest, EmptyReportIsSaidSo) {
  const std::string PPROF = dir_.install("fake_pprof.sh", "pprof");
  auto plan = std::make_shared<GperfPlan>();
  plan->modes.cpu = true;
  plan->analyze = true;
  plan->analyzer = PPROF;
  plan->analysisReady = true;
  vernier::bench::PerfConfig cfg;
  cfg.profileTool = "gperf";
  cfg.profileAnalyze = true;
  cfg.artifactRoot = dir_.path();
  ScopedEnv mode("FAKE_PPROF_MODE", "empty");
  vernier::bench::GperfProfiler profiler(cfg, "Gperf.Empty", plan);
  profiler.beforeMeasure();
  testing::internal::CaptureStdout();
  profiler.afterMeasure(vernier::bench::Stats{});
  const std::string OUT = testing::internal::GetCapturedStdout();
  EXPECT_NE(OUT.find("(the analyzer printed no report; a very short run may hold no samples)"),
            std::string::npos)
      << OUT;
}

/* ----------------------------- gperf analysis (every build) ----------------------------- */

namespace {

const GperfModes CPU{true, false};

/** @brief The analysis decision in @p dir's context with @p extra settings. */
GperfAnalysis analysisIn(const FakeToolDir& dir, bool analyze,
                         std::map<std::string, std::string> extra = {}) {
  return decideGperfAnalysis(CPU, analyze, dir.context(std::move(extra)));
}

} // namespace

/**
 * @test A promised analysis without an analyzer is an analysis-stage Error; without the promise
 * the same environment is fine
 *
 * Needs no gperftools, so the rule is pinned on every build, not only where
 * the gperf backend can run.
 */
TEST(GperfAnalysisTest, PromisedAnalysisWithoutAnalyzerIsAnalysisError) {
  FakeToolDir dir;
  ASSERT_TRUE(dir.ok());
  const GperfAnalysis ON = analysisIn(dir, true);
  ASSERT_TRUE(ON.error.has_value()) << "a promised analysis with no analyzer must not be ready";
  EXPECT_EQ(ON.error->report.status, EnvReport::Status::Error);
  EXPECT_EQ(ON.error->stage, vernier::bench::ReadinessStage::ANALYSIS);
  EXPECT_EQ(ON.error->cause, ReadinessCause::MISSING);
  EXPECT_TRUE(ON.error->collectionReady()) << "the capture still runs";
  EXPECT_EQ(ON.error->report.message,
            "analysis: missing: --profile-analyze needs google-pprof or pprof, and neither is on "
            "PATH; the cpu capture still runs and cpu.prof is kept");
  EXPECT_EQ(ON.error->report.hint, "Install an analyzer (google-pprof from gperftools, or Go's "
                                   "pprof), or drop --profile-analyze.");
  EXPECT_TRUE(ON.analyzer.empty());

  const GperfAnalysis OFF = analysisIn(dir, false);
  EXPECT_FALSE(OFF.error.has_value()) << "without the promise a missing analyzer is only noted";
}

/** @test An analyzer that does not run makes a promised analysis an Error; it is not run otherwise.
 */
TEST(GperfAnalysisTest, BrokenAnalyzerIsAnalysisError) {
  FakeToolDir dir;
  ASSERT_TRUE(dir.ok());
  const std::string PPROF = dir.install("fake_pprof.sh", "pprof");
  const GperfAnalysis ON = analysisIn(dir, true, {{"FAKE_PPROF_MODE", "fail"}});
  ASSERT_TRUE(ON.error.has_value()) << "a broken analyzer must not be ready";
  EXPECT_EQ(ON.error->report.status, EnvReport::Status::Error);
  EXPECT_EQ(ON.error->stage, vernier::bench::ReadinessStage::ANALYSIS);
  EXPECT_EQ(ON.error->cause, ReadinessCause::UNUSABLE);
  EXPECT_TRUE(ON.error->collectionReady());
  EXPECT_EQ(ON.error->report.message,
            "analysis: unusable: --profile-analyze would run " + PPROF +
                ", which does not run: --help exit status 1: fake pprof: cannot read profile; the "
                "cpu capture still runs and cpu.prof is kept");
  EXPECT_EQ(ON.analyzer, PPROF);

  const std::size_t RUNS = dir.logLines("pprof ").size();
  const GperfAnalysis OFF = analysisIn(dir, false, {{"FAKE_PPROF_MODE", "fail"}});
  EXPECT_FALSE(OFF.error.has_value());
  EXPECT_EQ(OFF.analyzer, PPROF) << "the analyzer is still named";
  EXPECT_EQ(dir.logLines("pprof ").size(), RUNS) << "without the promise it is not run";
}

/**
 * @test An analyzer whose --help exit status this process could not read is
 * not known to run: a promised analysis is an analysis-stage Error that says
 * why, and the capture still runs.
 */
TEST(GperfAnalysisTest, AnalyzerWithoutItsStatusIsNotKnownToRun) {
  FakeToolDir dir;
  ASSERT_TRUE(dir.ok());
  const std::string PPROF = dir.install("fake_pprof.sh", "pprof");
  GperfAnalysis on;
  {
    const ChildReaping REAPING(ChildReaping::Policy::IGNORED);
    ASSERT_TRUE(REAPING.ok());
    on = analysisIn(dir, true);
  }
  ASSERT_TRUE(on.error.has_value()) << "an analyzer not seen to run must not be ready";
  EXPECT_EQ(on.error->stage, vernier::bench::ReadinessStage::ANALYSIS);
  EXPECT_EQ(on.error->cause, ReadinessCause::UNUSABLE);
  EXPECT_TRUE(on.error->collectionReady()) << "the capture still runs";
  EXPECT_EQ(on.error->report.message,
            "analysis: unusable: --profile-analyze would run " + PPROF +
                ", whose --help ended without an exit status this process could read: " +
                describeStatusLoss(StatusLoss::SIGCHLD_IGNORED) +
                "; the cpu capture still runs and cpu.prof is kept");
  EXPECT_EQ(on.error->report.hint, CHILD_STATUS_REMEDY);
}

/** @test Either spelling is found, google-pprof first, and only the selected one is probed. */
TEST(GperfAnalysisTest, EitherSpellingOnlyTheSelectedRuns) {
  FakeToolDir dir;
  ASSERT_TRUE(dir.ok());
  const std::string PPROF = dir.install("fake_pprof.sh", "pprof");
  const GperfAnalysis ONLY_PPROF = analysisIn(dir, true);
  EXPECT_FALSE(ONLY_PPROF.error.has_value());
  EXPECT_EQ(ONLY_PPROF.analyzer, PPROF);
  EXPECT_EQ(dir.logLines("pprof " + PPROF + " --help").size(), 1U) << dir.log();

  const std::string GOOGLE = dir.install("fake_pprof.sh", "google-pprof");
  const GperfAnalysis BOTH = analysisIn(dir, true);
  EXPECT_FALSE(BOTH.error.has_value());
  EXPECT_EQ(BOTH.analyzer, GOOGLE);
  EXPECT_EQ(dir.logLines("pprof " + GOOGLE + " --help").size(), 1U) << dir.log();
  EXPECT_EQ(dir.logLines("pprof " + PPROF + " --help").size(), 1U) << "pprof was probed again";
}

/**
 * @test A promised analysis of a heap capture alone, which the analysis cannot
 * read, is an analysis-stage Error naming the command that reads the dumps by
 * hand, with the analyzer found or google-pprof when none is; nothing is run
 * for it, the capture still runs, and without the promise there is no Error
 */
TEST(GperfAnalysisTest, HeapOnlyAnalysisFailsItsStage) {
  FakeToolDir dir;
  ASSERT_TRUE(dir.ok());
  const GperfModes HEAP{false, true};
  const std::string MESSAGE = "analysis: unsupported: --profile-analyze reads a CPU profile, and "
                              "this request captures the heap only; the heap capture still runs "
                              "and its dumps are kept";
  const auto HINT = [](const std::string& analyzer) {
    return "Read the dumps by hand: " + analyzer +
           " --text <this program> <Case>.gperf/heap.NNNN.heap; or ask for --profile-args both, "
           "or drop --profile-analyze.";
  };
  const GperfAnalysis NONE = decideGperfAnalysis(HEAP, true, dir.context());
  ASSERT_TRUE(NONE.error.has_value()) << "a heap capture's promised analysis must not be ready";
  EXPECT_EQ(NONE.error->stage, vernier::bench::ReadinessStage::ANALYSIS);
  EXPECT_EQ(NONE.error->cause, ReadinessCause::UNSUPPORTED);
  EXPECT_TRUE(NONE.error->collectionReady()) << "the capture still runs";
  EXPECT_EQ(NONE.error->report.message, MESSAGE);
  EXPECT_EQ(NONE.error->report.hint, HINT("google-pprof"));

  const std::string PPROF = dir.install("fake_pprof.sh", "pprof");
  const GperfAnalysis FOUND = decideGperfAnalysis(HEAP, true, dir.context());
  ASSERT_TRUE(FOUND.error.has_value());
  EXPECT_EQ(FOUND.error->report.message, MESSAGE);
  EXPECT_EQ(FOUND.error->report.hint, HINT(PPROF));
  EXPECT_TRUE(dir.logLines("pprof ").empty()) << "the analyzer was run for a heap capture";

  EXPECT_FALSE(decideGperfAnalysis(HEAP, false, dir.context()).error.has_value());
}
