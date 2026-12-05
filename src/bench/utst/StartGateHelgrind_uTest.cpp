/**
 * @file StartGateHelgrind_uTest.cpp
 * @brief contentionRun's start gate under helgrind: the gate's own flags are
 *        not reported, and a race between the workers still is.
 *
 * Notes:
 *  - StartGate spins on two atomic flags, which helgrind cannot see as
 *    synchronisation; the gate asks libbench to mark them unchecked while it
 *    exists (PerfUtils.hpp, HelgrindRequests.cpp). The tests run this
 *    binary under helgrind as a child, on two probe cases that start four
 *    threads through contentionRun: workers that add to a counter under a
 *    mutex, and workers that add to it without one. The racy probe is in
 *    StartGateHelgrind_Probe.cpp, compiled in and not registered with CTest,
 *    since outside valgrind it only skips.
 *  - The helgrind runs skip in a build configured with the address or the
 *    thread sanitizer, where valgrind is not installed, and where valgrind
 *    stopped before the probe ran, quoting valgrind: its debug-information
 *    reader gave up, or an assertion in that reader stopped it before the
 *    program started, each read as every valgrind check reads it
 *    (ValgrindReaderAssertion.hpp); the locked run also skips where libbench
 *    says it does not mark the gate (built with NVALGRIND), which only such a
 *    build may say. Any other way of not reaching a probe fails, with what the
 *    run printed.
 *  - Tests are independent of execution order.
 */

#include "src/bench/inc/PerfUtils.hpp"

#include "src/bench/inc/HelgrindRequests.hpp"
#include "src/bench/inc/PerfConfig.hpp"
#include "src/bench/inc/PerfHarness.hpp"
#include "src/bench/inc/ProfilerEnv.hpp"
#include "src/bench/utst/StartGateProbe.hpp"
#include "src/bench/utst/ValgrindReaderAssertion.hpp"

#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include <array>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <sstream>
#include <string>
#include <system_error>

#include <gtest/gtest.h>

using vernier::bench::PerfCase;
using vernier::bench::profiler_env::isOnPath;
using vernier::bench::test::LOCKED_PROBE;
using vernier::bench::test::PROBE_CYCLES;
using vernier::bench::test::PROBE_THREADS;
using vernier::bench::test::probeConfig;
using vernier::bench::test::RACY_PROBE;

/* ----------------------------- Constants ----------------------------- */

namespace {

/// What valgrind exits with when helgrind reported an error: not 1, which is
/// also what a failed test exits with.
constexpr int HELGRIND_ERROR_EXIT = 99;

/// The sanitizer this build is configured with (-DSANITIZER), when it is one
/// valgrind cannot run: the address or the thread sanitizer.
#ifdef START_GATE_SANITIZER
constexpr const char* SANITIZER = START_GATE_SANITIZER;
#else
constexpr const char* SANITIZER = "";
#endif

} // namespace

/* ----------------------------- Probe ----------------------------- */

/** @test The locked probe: workers add under a mutex, and every call is counted */
TEST(StartGateProbe, LockedWorkers) {
  PerfCase perf{LOCKED_PROBE, probeConfig()};
  std::mutex counterMutex;
  std::uint64_t counter = 0;

  perf.contentionRun(
      [&] {
        std::lock_guard<std::mutex> lock(counterMutex);
        ++counter;
      },
      "locked");

  EXPECT_EQ(counter, static_cast<std::uint64_t>(PROBE_THREADS * PROBE_CYCLES));
}

/* ----------------------------- Child Runs ----------------------------- */

namespace {

/// What a helgrind run of one probe left.
struct HelgrindRun {
  int status = -1;    ///< valgrind's exit status; -1 when it was killed or not run
  int signal = 0;     ///< The signal that killed valgrind; 0 when it exited or was not run
  std::string output; ///< What the run wrote to stdout and stderr
  std::string log;    ///< helgrind's log, the file --log-file names
};

/// @p text as one single-quoted shell word, whatever characters it holds.
std::string shellQuoted(const std::string& text) {
  std::string quoted = "'";
  for (const char C : text) {
    quoted += (C == '\'') ? std::string("'\\''") : std::string(1, C);
  }
  return quoted + "'";
}

/// valgrind expands '%' in output file names; "%%" is a literal one.
std::string escapePercent(const std::string& path) {
  std::string out;
  for (const char C : path) {
    out += C;
    if (C == '%') {
      out += '%';
    }
  }
  return out;
}

/// Path of this binary, which the helgrind runs execute.
std::string selfPath() {
  std::array<char, 4096> buf{};
  const ssize_t LEN = ::readlink("/proc/self/exe", buf.data(), buf.size() - 1);
  return LEN > 0 ? std::string(buf.data(), static_cast<std::size_t>(LEN)) : std::string{};
}

/// A whole file as text; empty when it cannot be read.
std::string readText(const std::string& file) {
  std::ifstream in(file);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

/// A temporary directory that is removed with everything in it.
class ScratchDir {
public:
  ScratchDir() {
    std::error_code ec;
    const std::filesystem::path TMP = std::filesystem::temp_directory_path(ec);
    if (ec) {
      return;
    }
    std::string pattern = (TMP / "vernier-start-gate-XXXXXX").string();
    if (::mkdtemp(pattern.data()) != nullptr) {
      path_ = pattern;
    }
  }
  ~ScratchDir() {
    std::error_code ec;
    if (!path_.empty()) {
      std::filesystem::remove_all(path_, ec);
    }
  }
  ScratchDir(const ScratchDir&) = delete;
  ScratchDir& operator=(const ScratchDir&) = delete;

  /** @return The directory's path; empty if it could not be created. */
  const std::string& path() const noexcept { return path_; }

private:
  std::string path_;
};

/// Runs this binary's probe @p probe under helgrind, with an exit code for
/// errors, the log in @p dir/helgrind.log and the run's output in
/// @p dir/program.txt. The shell execs valgrind once it has redirected the
/// output, so how valgrind ended, a signal included, is the run's status.
HelgrindRun runUnderHelgrind(const std::string& probe, const std::string& dir) {
  const std::string LOG = dir + "/helgrind.log";
  const std::string OUTPUT = dir + "/program.txt";
  const std::string COMMAND =
      "exec valgrind --tool=helgrind --error-exitcode=" + std::to_string(HELGRIND_ERROR_EXIT) +
      " " + shellQuoted("--log-file=" + escapePercent(LOG)) + " " + shellQuoted(selfPath()) +
      " --gtest_filter=" + probe + " --gtest_print_time=0 > " + shellQuoted(OUTPUT) + " 2>&1";
  HelgrindRun run;
  const int RAW = std::system(COMMAND.c_str());
  if (RAW != -1 && WIFEXITED(RAW)) {
    run.status = WEXITSTATUS(RAW);
  } else if (RAW != -1 && WIFSIGNALED(RAW)) {
    run.signal = WTERMSIG(RAW);
  }
  run.output = readText(OUTPUT);
  run.log = readText(LOG);
  return run;
}

/// Why helgrind cannot run this binary here, decided before anything runs:
/// a sanitizer build, or no valgrind. Empty when it can.
std::string reasonHelgrindCannotRun() {
  if (SANITIZER[0] != '\0') {
    return std::string("this binary is built with the ") +
           (std::string(SANITIZER) == "asan" ? "address" : "thread") +
           " sanitizer (SANITIZER=" + SANITIZER +
           "), which valgrind cannot run as an ordinary program";
  }
  if (!isOnPath("valgrind")) {
    return "valgrind is not installed; this test runs a probe under helgrind";
  }
  return "";
}

/// True when GoogleTest reported the test @p name as passed, and the run
/// passed exactly that one test.
bool probePassed(const std::string& output, const std::string& name) {
  return output.find("[       OK ] " + name + "\n") != std::string::npos &&
         output.find("[  PASSED  ] 1 test.") != std::string::npos;
}

/// valgrind's own words when it stopped before a run's probe started: the two
/// lines its debug-information reader prints when it gives up, or the line of
/// an assertion in that reader, taken only with the evidence that the program
/// never ran (ValgrindReaderAssertion.hpp). Empty for any other outcome, so a
/// skip rests on valgrind's text.
std::string valgrindStoppedFirst(const HelgrindRun& run) {
  const std::string GAVE_UP = vernier::bench::test::debugInfoGiveUp(run.log + run.output);
  if (!GAVE_UP.empty()) {
    return GAVE_UP;
  }
  return vernier::bench::test::readerAssertionBeforeStart(run.signal != 0, run.output, run.log);
}

/// The totals of helgrind's ERROR SUMMARY line, or -1 each when the log has
/// none.
struct ErrorSummary {
  long errors = -1;
  long contexts = -1;
};

ErrorSummary errorSummary(const std::string& log) {
  ErrorSummary summary;
  constexpr const char* MARKER = "ERROR SUMMARY: ";
  const std::size_t AT = log.rfind(MARKER);
  if (AT != std::string::npos) {
    long errors = 0;
    long contexts = 0;
    if (std::sscanf(log.c_str() + AT, "ERROR SUMMARY: %ld errors from %ld contexts", &errors,
                    &contexts) == 2) {
      summary.errors = errors;
      summary.contexts = contexts;
    }
  }
  return summary;
}

/**
 * @brief True when helgrind reported the racy probe's race: a race on a read
 * or a write of the counter's eight bytes whose report places it at the
 * counter, on thread #1's stack, where the probe's test body holds it, or in
 * addUnlocked(), which adds to it. A report runs from its "Possible data race"
 * line to helgrind's next separator line. A race of that size anywhere else
 * (a coverage counter, in a segment of a mapped file, where valgrind names no
 * frame) is not the probe's.
 */
bool reportsWorkerRace(const std::string& log) {
  const std::string SIZE = " of size " + std::to_string(sizeof(std::uint64_t)) + " at ";
  std::istringstream in(log);
  std::string line;
  bool inRace = false;
  while (std::getline(in, line)) {
    if (line.find("Possible data race during ") != std::string::npos) {
      inRace = line.find("during read" + SIZE) != std::string::npos ||
               line.find("during write" + SIZE) != std::string::npos;
    } else if (line.find("------------") != std::string::npos) {
      inRace = false;
    } else if (inRace && (line.find("is on thread #1's stack") != std::string::npos ||
                          line.find("addUnlocked") != std::string::npos)) {
      return true;
    }
  }
  return false;
}

} // namespace

/* ----------------------------- API Tests ----------------------------- */

/**
 * @test libbench marks the gate in every build, from the helgrind.h it
 * carries, whatever its build machine has installed: only NVALGRIND, the way
 * to compile the requests out, leaves it unmarked
 */
TEST(StartGateHelgrindTest, MarkedUnlessBuiltWithNvalgrind) {
#if defined(NVALGRIND)
  EXPECT_FALSE(vernier::bench::helgrind::requestsBuiltIn());
#else
  EXPECT_TRUE(vernier::bench::helgrind::requestsBuiltIn());
#endif
}

namespace {

/// One helgrind error report as helgrind prints it in its log: @p heading,
/// then @p lines, then helgrind's separator.
std::string reportOf(const std::string& heading, const std::string& lines) {
  return "==7== " + heading + "\n" + lines + "==7== \n" +
         "==7== ----------------------------------------------------------------\n" + "==7== \n";
}

/// The first frame of both accesses of the racy probe's race, as helgrind
/// 3.22 named it for a clang 21 Debug build.
constexpr const char* IN_ADD_UNLOCKED =
    "at 0x13C513: (anonymous namespace)::addUnlocked(unsigned long&) "
    "(src/bench/utst/StartGateHelgrind_Probe.cpp:23)";

/// A frame valgrind could not name, in this program.
constexpr const char* UNNAMED = "at 0x10D2A8: ??? (in /b/bin/tests/TestStartGateHelgrind)";

/**
 * @brief A race report shaped as helgrind 3.22 prints the racy probe's: a
 * write of @p size bytes by thread #3 against an earlier write by thread #2,
 * both with no lock held and first frame @p frame, and what helgrind says of
 * the address, @p address (no line when empty). helgrind's next line, the
 * frame that holds the address, is left out.
 */
std::string raceReport(const std::string& size, const std::string& frame,
                       const std::string& address) {
  return reportOf(
      "Possible data race during write of size " + size + " at 0x1FFEFFF7B8 by thread #3",
      "==7== Locks held: none\n"
      "==7==    " +
          frame +
          "\n"
          "==7== \n"
          "==7== This conflicts with a previous write of size " +
          size +
          " by thread #2\n"
          "==7== Locks held: none\n"
          "==7==    " +
          frame + "\n" +
          (address.empty() ? std::string{} : "==7==  Address 0x1ffefff7b8 " + address + "\n"));
}

/// What helgrind says of the counter's address: the probe's test body holds it.
constexpr const char* ON_THE_STACK = "is on thread #1's stack";

/// What helgrind says of a coverage counter's address.
constexpr const char* IN_A_SEGMENT =
    "is in a rw- mapped file /b/bin/tests/TestStartGateHelgrind segment";

/// Another kind of error after a race, whose own address is on thread #1's stack.
const std::string UNLOCKED_ON_THE_STACK = reportOf(
    "Thread #1 unlocked a not-locked lock at 0x1FFEFFF7C0",
    "==7==    at 0x4854D2E: ??? (in /usr/libexec/valgrind/vgpreload_helgrind-amd64-linux.so)\n"
    "==7==  Address 0x1ffefff7c0 is on thread #1's stack\n");

} // namespace

/**
 * @test The racy probe's race is a race on the counter's eight bytes placed
 * on thread #1's stack, or in addUnlocked(): neither a race of another size,
 * nor a coverage counter's race of the same size with no frame named, nor
 * another error's address on the stack after such a race passes for it
 */
TEST(StartGateHelgrindTest, WorkerRaceIsTheCountersOrInItsAdd) {
  EXPECT_TRUE(reportsWorkerRace(raceReport("8", IN_ADD_UNLOCKED, ON_THE_STACK)));
  EXPECT_TRUE(reportsWorkerRace(raceReport("8", UNNAMED, ON_THE_STACK)))
      << "no frame named, on the stack";
  EXPECT_TRUE(reportsWorkerRace(raceReport("8", IN_ADD_UNLOCKED, "")))
      << "in addUnlocked(), the address not described";

  const std::string COUNTER = raceReport("8", UNNAMED, IN_A_SEGMENT);
  EXPECT_FALSE(reportsWorkerRace(COUNTER)) << "a coverage counter's race";
  EXPECT_FALSE(reportsWorkerRace(raceReport("4", IN_ADD_UNLOCKED, ON_THE_STACK)))
      << "a race of four bytes";
  EXPECT_FALSE(reportsWorkerRace(COUNTER + UNLOCKED_ON_THE_STACK))
      << "another error's address after a counter's race";
  EXPECT_TRUE(reportsWorkerRace(COUNTER + raceReport("8", IN_ADD_UNLOCKED, ON_THE_STACK)))
      << "the probe's race after a counter's";
}

namespace {

/// The assertion valgrind 3.18.1 fails in its ELF debug-information reader.
const std::string READER_ASSERTION = std::string(vernier::bench::test::READER_ASSERTION_PREFIX) +
                                     "2478" + vernier::bench::test::READER_ASSERTION_SUFFIX;

/// valgrind's log of a run that assertion stopped before the probe started:
/// valgrind's opening lines, then the assertion's line.
const std::string STOPPED_LOG = "==7== Helgrind, a thread error detector\n"
                                "==7== Parent PID: 6\n"
                                "==7== \n"
                                "\n" +
                                READER_ASSERTION + "\n";

} // namespace

/**
 * @test A run skips only where valgrind stopped before its probe started: on
 * its reader's give-up, or on its reader's assertion with valgrind killed by a
 * signal and nothing written; that line with valgrind exiting, after the
 * program wrote, or another of valgrind's assertions is not a skip
 */
TEST(StartGateHelgrindTest, SkipsOnlyWhereValgrindStoppedBeforeTheProbe) {
  HelgrindRun killed;
  killed.signal = SIGSEGV;
  killed.log = STOPPED_LOG;
  EXPECT_EQ(valgrindStoppedFirst(killed), READER_ASSERTION);

  HelgrindRun exited = killed;
  exited.signal = 0;
  exited.status = 1;
  EXPECT_EQ(valgrindStoppedFirst(exited), "") << "valgrind exited";
  HelgrindRun wrote = killed;
  wrote.output = "Running main() from gmock_main.cc\n";
  EXPECT_EQ(valgrindStoppedFirst(wrote), "") << "the program wrote";
  HelgrindRun other = killed;
  other.log = "==7== Parent PID: 6\n==7== \n\nvalgrind: m_debuginfo/debuginfo.c:1234 "
              "(vgModuleLocal_load_one): Assertion 'di->have_dinfo' failed.\n";
  EXPECT_EQ(valgrindStoppedFirst(other), "") << "another assertion";

  HelgrindRun gaveUp;
  gaveUp.status = 1;
  gaveUp.log = "==7== Valgrind: debuginfo reader: Possibly corrupted debuginfo file.\n"
               "==7== Valgrind: I can't recover.  Giving up.  Sorry.\n";
  EXPECT_EQ(valgrindStoppedFirst(gaveUp),
            "==7== Valgrind: debuginfo reader: Possibly corrupted debuginfo file.\n"
            "==7== Valgrind: I can't recover.  Giving up.  Sorry.");
}

/**
 * @test The run of a valgrind killed by a signal before the probe started
 * keeps that signal, and skips quoting the assertion: a stand-in valgrind,
 * first on PATH, writes the stopped log into the file --log-file names and
 * kills itself (SIGKILL, which leaves no core), as valgrind 3.18.1 was killed
 * before the program started
 */
TEST(StartGateHelgrindTest, ValgrindKilledBeforeTheProbeIsTheRunsSkip) {
  const ScratchDir SCRATCH;
  ASSERT_FALSE(SCRATCH.path().empty()) << "could not create a scratch directory";
  const std::string STOPPED = SCRATCH.path() + "/stopped.log";
  const std::string FAKE = SCRATCH.path() + "/valgrind";
  std::ofstream(STOPPED) << STOPPED_LOG;
  std::ofstream(FAKE) << "#!/bin/sh\n"
                         "for arg in \"$@\"; do\n"
                         "  case \"$arg\" in --log-file=*) cp "
                      << shellQuoted(STOPPED)
                      << " \"${arg#--log-file=}\" ;; esac\n"
                         "done\n"
                         "kill -KILL $$\n";
  ASSERT_EQ(::chmod(FAKE.c_str(), 0755), 0);
  const char* const PATH = std::getenv("PATH");
  const std::string SAVED = PATH != nullptr ? PATH : "";
  ::setenv("PATH", (SCRATCH.path() + ":" + SAVED).c_str(), 1);
  const HelgrindRun RUN = runUnderHelgrind(RACY_PROBE, SCRATCH.path());
  ::setenv("PATH", SAVED.c_str(), 1);

  EXPECT_EQ(RUN.signal, SIGKILL);
  EXPECT_EQ(RUN.status, -1);
  EXPECT_EQ(RUN.output, "");
  EXPECT_EQ(valgrindStoppedFirst(RUN), READER_ASSERTION) << RUN.log;
}

/** @test Under helgrind the locked probe reports no error: the gate's flags are not reported */
TEST(StartGateHelgrindTest, GateReportsNothing) {
  const std::string CANNOT_RUN = reasonHelgrindCannotRun();
  if (!CANNOT_RUN.empty()) {
    GTEST_SKIP() << CANNOT_RUN;
  }
  // Whether the gate marks its flags is libbench's build-time choice, so ask it
  if (!vernier::bench::helgrind::requestsBuiltIn()) {
    GTEST_SKIP() << "this libbench was built with NVALGRIND, so StartGate does not mark its "
                    "flags for helgrind";
  }
  const ScratchDir SCRATCH;
  ASSERT_FALSE(SCRATCH.path().empty()) << "could not create a scratch directory";

  const HelgrindRun RUN = runUnderHelgrind(LOCKED_PROBE, SCRATCH.path());
  if (RUN.output.find("[==========]") == std::string::npos) {
    const std::string STOPPED = valgrindStoppedFirst(RUN);
    if (!STOPPED.empty()) {
      GTEST_SKIP() << "valgrind stopped reading this binary's debug information before the "
                      "program ran. It printed:\n"
                   << STOPPED;
    }
    FAIL() << "the locked probe did not start under helgrind (exit status " << RUN.status
           << ", signal " << RUN.signal << "). The run printed:\n"
           << RUN.log << RUN.output;
  }

  const ErrorSummary SUMMARY = errorSummary(RUN.log);
  std::printf("[StartGateHelgrindTest.GateReportsNothing]  %ld errors from %ld contexts\n",
              SUMMARY.errors, SUMMARY.contexts);
  EXPECT_TRUE(probePassed(RUN.output, LOCKED_PROBE)) << RUN.output;
  EXPECT_EQ(SUMMARY.errors, 0) << "helgrind reported errors for workers that add under a "
                                  "mutex:\n"
                               << RUN.log;
  EXPECT_EQ(SUMMARY.contexts, 0);
  EXPECT_EQ(RUN.status, 0) << "valgrind exited with " << RUN.status << " for a run without errors";
}

/** @test Under helgrind the racy probe's race is reported: the gate hides nothing but its flags */
TEST(StartGateHelgrindTest, WorkerRaceIsStillReported) {
  const std::string CANNOT_RUN = reasonHelgrindCannotRun();
  if (!CANNOT_RUN.empty()) {
    GTEST_SKIP() << CANNOT_RUN;
  }
  const ScratchDir SCRATCH;
  ASSERT_FALSE(SCRATCH.path().empty()) << "could not create a scratch directory";

  const HelgrindRun RUN = runUnderHelgrind(RACY_PROBE, SCRATCH.path());
  if (RUN.output.find("[==========]") == std::string::npos) {
    const std::string STOPPED = valgrindStoppedFirst(RUN);
    if (!STOPPED.empty()) {
      GTEST_SKIP() << "valgrind stopped reading this binary's debug information before the "
                      "program ran. It printed:\n"
                   << STOPPED;
    }
    FAIL() << "the racy probe did not start under helgrind (exit status " << RUN.status
           << ", signal " << RUN.signal << "). The run printed:\n"
           << RUN.log << RUN.output;
  }

  const ErrorSummary SUMMARY = errorSummary(RUN.log);
  std::printf("[StartGateHelgrindTest.WorkerRaceIsStillReported]  %ld errors from %ld contexts\n",
              SUMMARY.errors, SUMMARY.contexts);
  EXPECT_TRUE(probePassed(RUN.output, RACY_PROBE)) << RUN.output;
  EXPECT_TRUE(reportsWorkerRace(RUN.log))
      << "helgrind reported no race on the workers' eight-byte counter, on thread #1's stack or "
         "in addUnlocked():\n"
      << RUN.log;
  EXPECT_EQ(RUN.status, HELGRIND_ERROR_EXIT)
      << "valgrind exited with " << RUN.status << ", not the --error-exitcode "
      << HELGRIND_ERROR_EXIT << " it was given for a run with errors";
}
