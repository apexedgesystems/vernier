/**
 * @file 14_HelgrindProfiler_uTest.cpp
 * @brief The check behind walkthrough 20: helgrind names demo 14's racy
 *        line, and reports nothing for the locked version.
 *
 * Not part of demo 14, whose source shows only what it teaches. This program
 * runs the demo binary (BenchDemo_14_HelgrindProfiler, whose path the build
 * passes in, with the racy source's) under helgrind as a child and reads the
 * report each run left; 14_HelgrindProfiler_Check.hpp holds the runs and the
 * report reading. ctest runs it under the demo and helgrind labels.
 *
 * Usage:
 *   @code{.sh}
 *   ctest --test-dir build -L helgrind
 *   ./build/bin/tests/TestDemoHelgrind      # the same, by hand
 *   @endcode
 */

#include "src/bench/demo/cpu/utst/14_HelgrindProfiler_Check.hpp"

#include "src/bench/demo/helpers/SkipUnlessUnderValgrind.hpp"
#include "src/bench/inc/HelgrindRequests.hpp"
#include "src/bench/inc/ProfilerEnv.hpp"

#include <csignal>
#include <cstddef>
#include <cstdio>
#include <cstdlib>

#include <filesystem>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace demo = vernier::bench::demo;
namespace check = vernier::bench::demo::helgrind_check;
namespace vg = vernier::bench::demo::memcheck_check;
namespace fs = std::filesystem;

/* ----------------------------- Constants ----------------------------- */

namespace {

/// The demo binary the checks run, and the racy source; the build passes
/// both paths.
constexpr const char* DEMO_BINARY = VERNIER_DEMO_14_BINARY;
constexpr const char* RACY_SOURCE = VERNIER_DEMO_14_RACY_SOURCE;

/// The demo's case that races, and the one the checks run as the control.
constexpr const char* RACY_CASE = "Helgrind.RacyTotal";
constexpr const char* LOCKED_CASE = "Helgrind.LockedTotal";

/// The racy statement, as the racy source has it: the report must name its
/// line. Found in the source, so an edit that moves it moves the expectation.
constexpr const char* RACY_STATEMENT = "total += joinV1(parts, sep).size();";

/// The function that holds it, and its file's name as a report prints it.
constexpr const char* RACY_FUNCTION = "helgrind_demo::addJoinedLength";
constexpr const char* RACY_FILE = "14_HelgrindProfiler_Racy.cpp";

/// What valgrind exits with when helgrind reported an error: not 1, which is
/// also what a failed test exits with.
constexpr int HELGRIND_ERROR_EXIT = 99;

/// The demo binary's canonical path, or an empty string when it is missing.
std::string demoPath() {
  std::error_code ec;
  const fs::path PATH = fs::canonical(DEMO_BINARY, ec);
  return ec ? std::string() : PATH.string();
}

/// A new temporary directory for one check's runs; empty when it cannot be
/// made.
fs::path scratchDir() {
  std::string dirTemplate = (fs::temp_directory_path() / "vernier-demo14-XXXXXX").string();
  return ::mkdtemp(dirTemplate.data()) != nullptr ? fs::path(dirTemplate) : fs::path();
}

} // namespace

/* ----------------------------- Tests ----------------------------- */

/**
 * @test helgrind reports RacyTotal's race, at the racy line, with no lock
 *       held.
 *
 * Runs the demo binary under helgrind as `bench run --profile helgrind` wraps
 * it, plus valgrind's error list and an exit code for errors. RacyTotal must
 * run to its end and pass (its answer is right: valgrind runs one thread at a
 * time), helgrind must report at least one race, and every race it reports
 * must be a read or a write of the total's size, with no lock held, in the
 * racy function at the racy statement's line, against an earlier access with
 * no lock held at the same line; valgrind must exit with the error status it
 * was given.
 *
 * Skipped in a build with the address or the thread sanitizer (which
 * valgrind cannot check), without valgrind, where valgrind gives up reading
 * the demo binary's debug information before the program runs, where an
 * assertion in valgrind's ELF debug-information reader stops it before the
 * program starts (valgrind 3.18.1 on a GCC 11.4 Debug build that mold
 * linked), and where valgrind cannot read the demo binary's symbols: valgrind
 * says so for that binary, and a frame of the report, in the binary, is
 * unnamed. Each frame is read on its own: only an unnamed frame goes
 * unchecked, a readable wrong frame or one elsewhere fails, a race with an
 * unnamed frame must be on thread #1's stack, where the total is, and the
 * skip comes last, once everything else has passed. The last three skips
 * quote valgrind's lines.
 */
TEST(Helgrind, FindsTheRace) {
  if constexpr (demo::BUILT_WITH_ASAN_OR_TSAN) {
    GTEST_SKIP() << demo::SANITIZER_UNDER_VALGRIND_REASON;
  }
  if (!vernier::bench::profiler_env::isOnPath("valgrind")) {
    GTEST_SKIP() << "valgrind is not installed; this test runs the racy case under helgrind";
  }
  const std::string DEMO = demoPath();
  ASSERT_FALSE(DEMO.empty()) << "the demo binary is missing: " << DEMO_BINARY;
  const std::size_t RACY_LINE = check::lineOf(vg::readText(RACY_SOURCE), RACY_STATEMENT);
  ASSERT_NE(RACY_LINE, 0u) << "the racy source does not hold \"" << RACY_STATEMENT
                           << "\" on exactly one line: " << RACY_SOURCE;
  const std::string RACY_LOCATION = std::string(RACY_FILE) + ":" + std::to_string(RACY_LINE);
  const fs::path DIR = scratchDir();
  ASSERT_FALSE(DIR.empty()) << "cannot create a temporary directory";

  const check::HelgrindRun RUN =
      check::runUnderHelgrind(DEMO, RACY_CASE, {}, DIR, HELGRIND_ERROR_EXIT);
  if (!vg::testsStarted(RUN.output)) {
    const std::string GAVE_UP = vg::debugInfoGiveUp(RUN.log + RUN.output);
    const std::string ASSERTED = vg::readerAssertionBeforeStart(RUN.end, RUN.output, RUN.log);
    std::error_code ec;
    fs::remove_all(DIR, ec);
    if (!GAVE_UP.empty()) {
      GTEST_SKIP() << "valgrind gave up reading the demo binary's debug information before the "
                      "program ran. It printed:\n"
                   << GAVE_UP;
    }
    if (!ASSERTED.empty()) {
      GTEST_SKIP() << "valgrind stopped before the demo binary started: an assertion failed in "
                      "its debug-information reader and valgrind "
                   << vg::describe(RUN.end) << ", so helgrind checked nothing. It printed:\n"
                   << ASSERTED;
    }
    FAIL() << "RacyTotal did not start under helgrind: valgrind " << vg::describe(RUN.end)
           << ". The run printed:\n"
           << vg::lastLines(RUN.log + RUN.output, 40);
  }
  ASSERT_TRUE(vg::testPassed(RUN.output, RACY_CASE) && vg::oneTestPassed(RUN.output))
      << "RacyTotal did not run to its end under helgrind (its output is in " << DIR << "):\n"
      << vg::lastLines(RUN.output);

  const vg::ErrorSummary SUMMARY = vg::errorSummary(RUN.log);
  const std::vector<check::RaceReport> RACES = check::raceReports(RUN.log);
  std::printf("[Helgrind.FindsTheRace]  RacyTotal: %ld errors from %ld contexts; %zu race reports "
              "read, looking for %s\n",
              SUMMARY.errors, SUMMARY.contexts, RACES.size(), RACY_LOCATION.c_str());
  ASSERT_FALSE(RACES.empty()) << "helgrind reported no race for RacyTotal: the racy addition has "
                                 "stopped racing (log "
                              << DIR / "helgrind.log" << ")";

  // Each access's frame is read on its own. One that valgrind left unnamed in
  // the demo binary, where its log says it could not read that binary's
  // symbols, is not looked for, the race's address must then be the total's,
  // and the test skips at its end on valgrind's lines; any other frame must
  // name the racy statement (check::raceProblems()).
  const std::string SYMBOLS_UNREADABLE = vg::symbolsUnreadable(RUN.log, DEMO);
  bool namesUnreadable = false;
  for (const check::RaceReport& report : RACES) {
    const check::RaceFrames FRAMES = check::readRaceFrames(report, RACY_FUNCTION, RACY_LOCATION,
                                                           DEMO, !SYMBOLS_UNREADABLE.empty());
    for (const std::string& PROBLEM :
         check::raceProblems(report, FRAMES, static_cast<long>(sizeof(std::size_t)), RACY_FUNCTION,
                             RACY_LOCATION)) {
      ADD_FAILURE() << PROBLEM;
    }
    namesUnreadable = namesUnreadable || FRAMES.race == check::FrameReading::UNNAMED_IN_BINARY ||
                      FRAMES.earlier == check::FrameReading::UNNAMED_IN_BINARY;
  }
  EXPECT_TRUE(vg::exitedWith(RUN.end, HELGRIND_ERROR_EXIT))
      << "valgrind " << vg::describe(RUN.end) << ", not the --error-exitcode "
      << HELGRIND_ERROR_EXIT << " it was given for a run with errors";

  if (HasFailure()) {
    std::printf("helgrind output kept in %s\n", DIR.c_str());
    return;
  }
  std::error_code ec;
  fs::remove_all(DIR, ec);
  if (namesUnreadable) {
    GTEST_SKIP() << "helgrind reported the race as expected, but valgrind could not read the demo "
                    "binary's symbols, so the report's frames in it name no function or line: "
                 << RACY_LOCATION << " was checked only in the frames it named. It printed:\n"
                 << SYMBOLS_UNREADABLE;
  }
}

/**
 * @test helgrind reports nothing for LockedTotal on four threads.
 *
 * Runs the locked case under helgrind as FindsTheRace runs the racy one, on
 * four threads, two calls each, one repeat: it must run to its end, and
 * helgrind must count no error, contentionRun's start gate included; valgrind
 * must exit 0. Skipped where FindsTheRace skips before running anything, on
 * valgrind's give-up lines or its reader's assertion before the program
 * started, and where libbench says it does not mark the gate for helgrind.
 */
TEST(Helgrind, LockedTotalReportsNothing) {
  if constexpr (demo::BUILT_WITH_ASAN_OR_TSAN) {
    GTEST_SKIP() << demo::SANITIZER_UNDER_VALGRIND_REASON;
  }
  if (!vernier::bench::profiler_env::isOnPath("valgrind")) {
    GTEST_SKIP() << "valgrind is not installed; this test runs the locked case under helgrind";
  }
  // Whether contentionRun's start gate is marked is libbench's build-time
  // choice; without the marking the gate is reported, and the locked control
  // has nothing to show
  if (!vernier::bench::helgrind::requestsBuiltIn()) {
    GTEST_SKIP() << "this libbench was built with NVALGRIND, so contentionRun's start gate is "
                    "not marked for helgrind and is reported";
  }
  const std::string DEMO = demoPath();
  ASSERT_FALSE(DEMO.empty()) << "the demo binary is missing: " << DEMO_BINARY;
  const fs::path DIR = scratchDir();
  ASSERT_FALSE(DIR.empty()) << "cannot create a temporary directory";

  const check::HelgrindRun RUN = check::runUnderHelgrind(
      DEMO, LOCKED_CASE, {"--threads", "4", "--cycles", "2", "--repeats", "1"}, DIR,
      HELGRIND_ERROR_EXIT);
  if (!vg::testsStarted(RUN.output)) {
    const std::string GAVE_UP = vg::debugInfoGiveUp(RUN.log + RUN.output);
    const std::string ASSERTED = vg::readerAssertionBeforeStart(RUN.end, RUN.output, RUN.log);
    std::error_code ec;
    fs::remove_all(DIR, ec);
    if (!GAVE_UP.empty()) {
      GTEST_SKIP() << "valgrind gave up reading the demo binary's debug information before the "
                      "program ran. It printed:\n"
                   << GAVE_UP;
    }
    if (!ASSERTED.empty()) {
      GTEST_SKIP() << "valgrind stopped before the demo binary started: an assertion failed in "
                      "its debug-information reader and valgrind "
                   << vg::describe(RUN.end) << ", so helgrind checked nothing. It printed:\n"
                   << ASSERTED;
    }
    FAIL() << "LockedTotal did not start under helgrind: valgrind " << vg::describe(RUN.end)
           << ". The run printed:\n"
           << vg::lastLines(RUN.log + RUN.output, 40);
  }
  const vg::ErrorSummary SUMMARY = vg::errorSummary(RUN.log);
  std::printf("[Helgrind.LockedTotalReportsNothing]  LockedTotal: %ld errors from %ld contexts\n",
              SUMMARY.errors, SUMMARY.contexts);
  EXPECT_TRUE(vg::testPassed(RUN.output, LOCKED_CASE) && vg::oneTestPassed(RUN.output))
      << "LockedTotal did not run to its end under helgrind:\n"
      << vg::lastLines(RUN.output);
  EXPECT_EQ(SUMMARY.errors, 0) << "helgrind reported errors for LockedTotal (log "
                               << DIR / "helgrind.log" << ")";
  EXPECT_EQ(SUMMARY.contexts, 0);
  EXPECT_TRUE(vg::exitedWith(RUN.end, 0))
      << "valgrind " << vg::describe(RUN.end) << " for a run without errors";

  if (HasFailure()) {
    std::printf("helgrind output kept in %s\n", DIR.c_str());
    return;
  }
  std::error_code ec;
  fs::remove_all(DIR, ec);
}

/** @test Run without valgrind, RacyTotal reports SKIPPED, says how to run it, and does not run */
TEST(Helgrind, RacyTotalSkipsOutsideValgrind) {
  const std::string DEMO = demoPath();
  ASSERT_FALSE(DEMO.empty()) << "the demo binary is missing: " << DEMO_BINARY;
  const fs::path DIR = scratchDir();
  ASSERT_FALSE(DIR.empty()) << "cannot create a temporary directory";

  const vg::ChildExit END =
      vg::runLogged({DEMO, std::string("--gtest_filter=") + RACY_CASE, "--gtest_print_time=0"},
                    DIR / "plain.txt");
  const std::string OUTPUT = vg::readText(DIR / "plain.txt");
  std::error_code ec;
  fs::remove_all(DIR, ec);

  EXPECT_TRUE(vg::exitedWith(END, 0)) << vg::describe(END) << "\n" << OUTPUT;
  EXPECT_NE(OUTPUT.find(std::string("[  SKIPPED ] ") + RACY_CASE), std::string::npos) << OUTPUT;
  EXPECT_FALSE(vg::testPassed(OUTPUT, RACY_CASE)) << OUTPUT;
  EXPECT_NE(OUTPUT.find("valgrind --tool=helgrind"), std::string::npos) << OUTPUT;
  EXPECT_NE(OUTPUT.find("bench run --profile helgrind"), std::string::npos) << OUTPUT;
}

/* ----------------------------- Report Reading Tests ----------------------------- */

// What decides FindsTheRace's pass, its failures and its skip, on report text
// taken from a real run (the laptop's valgrind 3.18.1), the function's
// argument list shortened. The mixed-frame cases pair frames of real reports
// that no one run printed together: each frame is judged on its own.

namespace {

/// The demo binary as the report reading tests name it.
constexpr const char* TEST_BINARY = "/b/bin/ptests/BenchDemo_14_HelgrindProfiler";

/// What helgrind 3.22 said of the address of a coverage counter's race in a
/// clang 21 program built with coverage counters, that program's path given as
/// these tests name the demo binary.
constexpr const char* COUNTER_ADDRESS =
    "is in a rw- mapped file /b/bin/ptests/BenchDemo_14_HelgrindProfiler segment";

/// One race report whose racing access is at @p raceFrame and whose earlier
/// access is at @p earlierFrame, its address described as @p address; an empty
/// frame or address leaves that line out, as a report that shows none would.
std::string twoFrameSnippet(const std::string& raceFrame, const std::string& earlierFrame,
                            const std::string& address = "is on thread #1's stack") {
  std::string text = "==7== Possible data race during read of size 8 at 0x1FFEFFEE08 by thread #3\n"
                     "==7== Locks held: none\n";
  if (!raceFrame.empty()) {
    text += "==7==    " + raceFrame + "\n";
  }
  text += "==7==    by 0x4D0AA82: start_thread (pthread_create.c:442)\n"
          "==7== \n"
          "==7== This conflicts with a previous write of size 8 by thread #2\n"
          "==7== Locks held: none\n";
  if (!earlierFrame.empty()) {
    text += "==7==    " + earlierFrame + "\n";
  }
  if (!address.empty()) {
    text += "==7==  Address 0x1ffeffee08 " + address + "\n";
  }
  text += "==7== \n"
          "==7== ----------------------------------------------------------------\n";
  return text;
}

/// A frame in the demo binary that valgrind could not name.
std::string unnamedInBinary() { return std::string("at 0x1223D0: ??? (in ") + TEST_BINARY + ")"; }

/// The readable frames that are not the racy statement, and the unnamed one
/// in another object, and no frame at all: none may be excused.
std::vector<std::string> framesElsewhere() {
  return {
      "at 0x1223D0: vernier::bench::demo::helgrind_demo::addWrongTotal(unsigned long&, "
      "std::vector<...> const&, char) (14_HelgrindProfiler_Racy.cpp:21)",
      "at 0x1223D0: vernier::bench::demo::helgrind_demo::addJoinedLength(unsigned long&, "
      "std::vector<...> const&, char) (14_HelgrindProfiler_Racy.cpp:19)",
      "at 0x4A1D252: ??? (in /usr/lib/libstdc++.so.6)",
      "",
  };
}

/// The frames of the one report in @p log, read as FindsTheRace reads them.
check::RaceFrames framesOf(const std::string& log, bool symbolsUnreadable) {
  const std::vector<check::RaceReport> REPORTS = check::raceReports(log);
  EXPECT_EQ(REPORTS.size(), 1u) << log;
  return REPORTS.empty() ? check::RaceFrames{}
                         : check::readRaceFrames(REPORTS[0], "helgrind_demo::addJoinedLength",
                                                 "14_HelgrindProfiler_Racy.cpp:21", TEST_BINARY,
                                                 symbolsUnreadable);
}

/// One race report with its conflicting access, as helgrind prints it, with
/// @p frame as the frame of both accesses and @p locks as the racing access's
/// locks.
std::string raceSnippet(const std::string& frame, const std::string& locks) {
  return "==7== Possible data race during read of size 8 at 0x1FFEFFEE08 by thread #3\n"
         "==7== Locks held: " +
         locks +
         "\n"
         "==7==    " +
         frame +
         "\n"
         "==7==    by 0x4D0AA82: start_thread (pthread_create.c:442)\n"
         "==7== \n"
         "==7== This conflicts with a previous write of size 8 by thread #2\n"
         "==7== Locks held: none\n"
         "==7==    " +
         frame +
         "\n"
         "==7==  Address 0x1ffeffee08 is on thread #1's stack\n"
         "==7== \n"
         "==7== ----------------------------------------------------------------\n";
}

/// The racy function's frame at @p line, as helgrind named it.
std::string racyFrame(int line) {
  return "at 0x1223D0: vernier::bench::demo::helgrind_demo::addJoinedLength(unsigned long&, "
         "std::vector<...> const&, char) (14_HelgrindProfiler_Racy.cpp:" +
         std::to_string(line) + ")";
}

} // namespace

/** @test A report is read into the access that raced and the one it conflicts with */
TEST(HelgrindReportTest, RaceReportReadsBothAccesses) {
  const std::vector<check::RaceReport> REPORTS =
      check::raceReports(raceSnippet(racyFrame(21), "none"));

  ASSERT_EQ(REPORTS.size(), 1u);
  EXPECT_EQ(REPORTS[0].race.kind, "read");
  EXPECT_EQ(REPORTS[0].race.size, 8);
  EXPECT_EQ(REPORTS[0].race.locksHeld, "none");
  EXPECT_EQ(REPORTS[0].race.frame, racyFrame(21));
  EXPECT_EQ(REPORTS[0].conflict.kind, "write");
  EXPECT_EQ(REPORTS[0].conflict.size, 8);
  EXPECT_EQ(REPORTS[0].conflict.locksHeld, "none");
  EXPECT_EQ(REPORTS[0].conflict.frame, racyFrame(21));
}

/** @test A held lock is read as helgrind printed it, not as none */
TEST(HelgrindReportTest, LocksHeldAreReadAsPrinted) {
  const std::vector<check::RaceReport> REPORTS =
      check::raceReports(raceSnippet(racyFrame(21), "1, at address 0x1FFEFFEE10"));

  ASSERT_EQ(REPORTS.size(), 1u);
  EXPECT_EQ(REPORTS[0].race.locksHeld, "1, at address 0x1FFEFFEE10");
}

/** @test A frame at another line, or in another function, is not the racy line */
TEST(HelgrindReportTest, FrameAtNeedsTheFunctionAndTheLine) {
  EXPECT_TRUE(check::frameAt(racyFrame(21), RACY_FUNCTION, "14_HelgrindProfiler_Racy.cpp:21"));
  EXPECT_FALSE(check::frameAt(racyFrame(20), RACY_FUNCTION, "14_HelgrindProfiler_Racy.cpp:21"));
  EXPECT_FALSE(check::frameAt(racyFrame(21), RACY_FUNCTION, "14_HelgrindProfiler_Racy.cpp:2"));
  EXPECT_FALSE(
      check::frameAt(racyFrame(21), "helgrind_demo::addTotal", "14_HelgrindProfiler_Racy.cpp:21"));
}

/** @test A directory before the file is the same place; a longer file name is not */
TEST(HelgrindReportTest, FrameAtAcceptsTheFilesDirectory) {
  // As valgrind 3.22 printed it for a clang 21 Debug build
  const std::string WITH_DIRECTORY =
      "at 0x145699: vernier::bench::demo::helgrind_demo::addJoinedLength(unsigned long&, "
      "std::vector<...> const&, char) (src/bench/demo/cpu/14_HelgrindProfiler_Racy.cpp:21)";
  const std::string OTHER_FILE =
      "at 0x145699: vernier::bench::demo::helgrind_demo::addJoinedLength(unsigned long&, "
      "std::vector<...> const&, char) (src/bench/demo/cpu/x14_HelgrindProfiler_Racy.cpp:21)";

  EXPECT_TRUE(check::frameAt(WITH_DIRECTORY, RACY_FUNCTION, "14_HelgrindProfiler_Racy.cpp:21"));
  EXPECT_FALSE(check::frameAt(WITH_DIRECTORY, RACY_FUNCTION, "14_HelgrindProfiler_Racy.cpp:1"));
  EXPECT_FALSE(check::frameAt(OTHER_FILE, RACY_FUNCTION, "14_HelgrindProfiler_Racy.cpp:21"));
}

/** @test An unnamed frame in the binary is unnamed there, not in a library */
TEST(HelgrindReportTest, FrameUnnamedOnlyInTheBinary) {
  const std::string BINARY = "/b/bin/ptests/BenchDemo_14_HelgrindProfiler";

  EXPECT_TRUE(check::frameUnnamedIn("at 0x1223D0: ??? (in " + BINARY + ")", BINARY));
  EXPECT_FALSE(check::frameUnnamedIn("at 0x4A1D252: ??? (in /usr/lib/libstdc++.so.6)", BINARY));
  EXPECT_FALSE(check::frameUnnamedIn(racyFrame(21), BINARY));
}

/** @test A log without a race report reads as none */
TEST(HelgrindReportTest, NoRaceReadsAsNone) {
  EXPECT_TRUE(check::raceReports("==7== ERROR SUMMARY: 0 errors from 0 contexts (suppressed: 30 "
                                 "from 7)\n")
                  .empty());
}

/** @test The racy statement's line is found once, or not at all */
TEST(HelgrindReportTest, LineOfFindsTheStatementOnce) {
  EXPECT_EQ(check::lineOf("a\n  total += x;\nb\n", "total += x;"), 2u);
  EXPECT_EQ(check::lineOf("total += x;\ntotal += x;\n", "total += x;"), 0u);
  EXPECT_EQ(check::lineOf("a\nb\n", "total += x;"), 0u);
}

/** @test Frames at the racy statement read so, whether or not valgrind read the symbols */
TEST(HelgrindReportTest, NamedFramesReadAtTheStatement) {
  for (const bool symbolsUnreadable : {false, true}) {
    const check::RaceFrames FRAMES =
        framesOf(twoFrameSnippet(racyFrame(21), racyFrame(21)), symbolsUnreadable);
    EXPECT_EQ(FRAMES.race, check::FrameReading::AT_STATEMENT);
    EXPECT_EQ(FRAMES.earlier, check::FrameReading::AT_STATEMENT);
  }
}

/** @test Unnamed frames in the binary are excused only on valgrind's word about its symbols */
TEST(HelgrindReportTest, UnnamedFramesAreExcusedOnlyOnValgrindsWord) {
  const std::string BOTH_UNNAMED = twoFrameSnippet(unnamedInBinary(), unnamedInBinary());

  const check::RaceFrames SAID = framesOf(BOTH_UNNAMED, true);
  EXPECT_EQ(SAID.race, check::FrameReading::UNNAMED_IN_BINARY);
  EXPECT_EQ(SAID.earlier, check::FrameReading::UNNAMED_IN_BINARY);

  const check::RaceFrames NOT_SAID = framesOf(BOTH_UNNAMED, false);
  EXPECT_EQ(NOT_SAID.race, check::FrameReading::WRONG);
  EXPECT_EQ(NOT_SAID.earlier, check::FrameReading::WRONG);
}

/** @test An unnamed racing frame leaves a wrong, foreign or missing earlier frame wrong */
TEST(HelgrindReportTest, UnnamedRaceDoesNotExcuseTheEarlierAccess) {
  for (const std::string& earlier : framesElsewhere()) {
    const check::RaceFrames FRAMES = framesOf(twoFrameSnippet(unnamedInBinary(), earlier), true);
    EXPECT_EQ(FRAMES.race, check::FrameReading::UNNAMED_IN_BINARY) << earlier;
    EXPECT_EQ(FRAMES.earlier, check::FrameReading::WRONG) << "earlier access: " << earlier;
  }
}

/** @test An unnamed earlier frame leaves a wrong, foreign or missing racing frame wrong */
TEST(HelgrindReportTest, UnnamedEarlierAccessDoesNotExcuseTheRace) {
  for (const std::string& race : framesElsewhere()) {
    const check::RaceFrames FRAMES = framesOf(twoFrameSnippet(race, unnamedInBinary()), true);
    EXPECT_EQ(FRAMES.race, check::FrameReading::WRONG) << "racing access: " << race;
    EXPECT_EQ(FRAMES.earlier, check::FrameReading::UNNAMED_IN_BINARY) << race;
  }
}

namespace {

/// What FindsTheRace finds wrong with the one report in @p log, its frames
/// read as FindsTheRace reads them.
std::vector<std::string> problemsOf(const std::string& log, bool symbolsUnreadable) {
  const std::vector<check::RaceReport> REPORTS = check::raceReports(log);
  EXPECT_EQ(REPORTS.size(), 1u) << log;
  return REPORTS.empty() ? std::vector<std::string>{"no report"}
                         : check::raceProblems(REPORTS[0], framesOf(log, symbolsUnreadable), 8,
                                               "helgrind_demo::addJoinedLength",
                                               "14_HelgrindProfiler_Racy.cpp:21");
}

} // namespace

/** @test What helgrind says of the address is read after the address */
TEST(HelgrindReportTest, AddressIsRead) {
  const std::vector<check::RaceReport> ON_STACK =
      check::raceReports(twoFrameSnippet(racyFrame(21), racyFrame(21)));
  const std::vector<check::RaceReport> COUNTER =
      check::raceReports(twoFrameSnippet(racyFrame(21), racyFrame(21), COUNTER_ADDRESS));
  const std::vector<check::RaceReport> NONE =
      check::raceReports(twoFrameSnippet(racyFrame(21), racyFrame(21), ""));

  ASSERT_EQ(ON_STACK.size(), 1u);
  EXPECT_EQ(ON_STACK[0].address, "is on thread #1's stack");
  ASSERT_EQ(COUNTER.size(), 1u);
  EXPECT_EQ(COUNTER[0].address, COUNTER_ADDRESS);
  ASSERT_EQ(NONE.size(), 1u);
  EXPECT_EQ(NONE[0].address, "");
}

/** @test The total's race at the racy statement has nothing wrong, wherever its address is */
TEST(HelgrindReportTest, RaceAtTheStatementPasses) {
  for (const char* address : {"is on thread #1's stack", COUNTER_ADDRESS, ""}) {
    EXPECT_EQ(problemsOf(twoFrameSnippet(racyFrame(21), racyFrame(21), address), false),
              std::vector<std::string>{})
        << address;
  }
}

/**
 * @test A race with a frame unnamed in the binary passes only on thread #1's
 * stack: a coverage counter's race, or one whose address is not described,
 * has the same size and holds no lock, and is not the total's
 */
TEST(HelgrindReportTest, UnnamedRaceMustBeOnTheMainThreadsStack) {
  const std::vector<std::pair<std::string, std::string>> UNNAMED = {
      {unnamedInBinary(), unnamedInBinary()},
      {unnamedInBinary(), racyFrame(21)},
      {racyFrame(21), unnamedInBinary()}};
  for (const auto& [race, earlier] : UNNAMED) {
    EXPECT_EQ(problemsOf(twoFrameSnippet(race, earlier), true), std::vector<std::string>{})
        << race << " | " << earlier;
    for (const char* address : {COUNTER_ADDRESS, ""}) {
      const std::vector<std::string> PROBLEMS =
          problemsOf(twoFrameSnippet(race, earlier, address), true);
      ASSERT_EQ(PROBLEMS.size(), 1u) << race << " | " << earlier << " | " << address;
      EXPECT_NE(PROBLEMS[0].find("a frame of the race is unnamed, and the address is not the "
                                 "total's, on thread #1's stack (helgrind: \"" +
                                 std::string{address} + "\")"),
                std::string::npos)
          << PROBLEMS[0];
    }
  }
}

/**
 * @test Every other way a report can fail to be the total's race is a problem
 * of its own; no earlier access shown is two, as it has no frame either
 */
TEST(HelgrindReportTest, EachOtherMismatchIsAProblem) {
  const std::string AT = racyFrame(21);
  const std::string RACE_LINE = "during read of size 8";
  const auto ONE = [&](const std::string& log, const std::string& words) {
    const std::vector<std::string> PROBLEMS = problemsOf(log, false);
    ASSERT_EQ(PROBLEMS.size(), 1u) << log;
    EXPECT_NE(PROBLEMS[0].find(words), std::string::npos) << PROBLEMS[0];
  };
  std::string log = twoFrameSnippet(AT, AT);
  ONE(log.replace(log.find(RACE_LINE), RACE_LINE.size(), "during free of size 8"),
      "neither a read nor a write");
  log = twoFrameSnippet(AT, AT);
  ONE(log.replace(log.find(RACE_LINE), RACE_LINE.size(), "during read of size 4"),
      "a race on something other than the total");
  log = twoFrameSnippet(AT, AT);
  ONE(log.replace(log.find("Locks held: none"), 16, "Locks held: 1, at address 0x1FFEFFEE10"),
      "a lock held by the racing access");
  log = twoFrameSnippet(AT, AT);
  ONE(log.replace(log.rfind("Locks held: none"), 16, "Locks held: 1, at address 0x1FFEFFEE10"),
      "a lock held by the earlier access");
  log = twoFrameSnippet(AT, AT);
  const std::size_t CONFLICT = log.find("==7== This conflicts");
  const std::vector<std::string> NO_EARLIER =
      problemsOf(log.erase(CONFLICT, log.find("==7==  Address") - CONFLICT), false);
  ASSERT_EQ(NO_EARLIER.size(), 2u) << log;
  EXPECT_NE(NO_EARLIER[0].find("no earlier access is shown"), std::string::npos) << NO_EARLIER[0];
  EXPECT_NE(NO_EARLIER[1].find("the earlier access is not at"), std::string::npos) << NO_EARLIER[1];
  ONE(twoFrameSnippet(racyFrame(20), AT), "the race is not reported at");
  ONE(twoFrameSnippet(AT, racyFrame(20)), "the earlier access is not at");
}

/* ----------------------------- Start-Up Log Tests ----------------------------- */

// What decides the two checks' skip where valgrind stopped before the demo
// binary started, on the logs valgrind 3.18.1 left for each check's run of a
// GCC 11.4 Debug build linked by mold (the program wrote nothing, valgrind was
// killed by SIGSEGV), with a short binary path and process id. The race
// report before the line in the second half of each test is shaped as
// helgrind prints one; no run printed it there.

namespace {

/// valgrind's log of a run of the demo binary with @p arguments that its
/// reader's assertion stopped, with @p beforeTheLine between valgrind's
/// opening lines and the assertion's line: nothing, as the log was left, or
/// something of the run.
std::string stoppedLogBefore(const std::string& arguments, const std::string& beforeTheLine) {
  return "==7== Helgrind, a thread error detector\n"
         "==7== Copyright (C) 2007-2017, and GNU GPL'd, by OpenWorks LLP et al.\n"
         "==7== Using Valgrind-3.18.1 and LibVEX; rerun with -h for copyright info\n"
         "==7== Command: /b/bin/ptests/BenchDemo_14_HelgrindProfiler " +
         arguments +
         "\n"
         "==7== Parent PID: 6\n"
         "==7== \n" +
         beforeTheLine +
         "\n"
         "valgrind: m_debuginfo/readelf.c:2478 (vgModuleLocal_read_elf_debug_info): Assertion "
         "'di->bss_svma + di->bss_size == svma' failed.\n";
}

/// The line itself, as the skip quotes it.
constexpr const char* READER_ASSERTION =
    "valgrind: m_debuginfo/readelf.c:2478 (vgModuleLocal_read_elf_debug_info): Assertion "
    "'di->bss_svma + di->bss_size == svma' failed.";

/// A race report's opening, as helgrind prints one once the program has run.
constexpr const char* RACE_REPORTED =
    "==7== Possible data race during read of size 8 at 0x1FFEFFEE08 by thread #3\n"
    "==7== Locks held: none\n"
    "==7== \n";

/// How those runs ended: valgrind killed by SIGSEGV.
constexpr vg::ChildExit KILLED_BY_SIGSEGV{vg::ChildExit::How::Signaled, SIGSEGV};

} // namespace

/** @test FindsTheRace's run, stopped by valgrind's reader before it started, is that skip */
TEST(HelgrindLogTest, RacyRunStoppedBeforeItStarted) {
  const std::string ARGUMENTS = "--gtest_filter=Helgrind.RacyTotal --gtest_print_time=0";

  EXPECT_EQ(vg::readerAssertionBeforeStart(KILLED_BY_SIGSEGV, "", stoppedLogBefore(ARGUMENTS, "")),
            READER_ASSERTION);
  EXPECT_TRUE(vg::readerAssertionBeforeStart(KILLED_BY_SIGSEGV, "",
                                             stoppedLogBefore(ARGUMENTS, RACE_REPORTED))
                  .empty());
}

/** @test LockedTotalReportsNothing's run, stopped by valgrind's reader before it started, is that
 * skip */
TEST(HelgrindLogTest, LockedRunStoppedBeforeItStarted) {
  const std::string ARGUMENTS = "--gtest_filter=Helgrind.LockedTotal --gtest_print_time=0 "
                                "--threads 4 --cycles 2 --repeats 1";

  EXPECT_EQ(vg::readerAssertionBeforeStart(KILLED_BY_SIGSEGV, "", stoppedLogBefore(ARGUMENTS, "")),
            READER_ASSERTION);
  EXPECT_TRUE(vg::readerAssertionBeforeStart(KILLED_BY_SIGSEGV, "",
                                             stoppedLogBefore(ARGUMENTS, RACE_REPORTED))
                  .empty());
}
