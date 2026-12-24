#ifndef VERNIER_DEMO_14_HELGRIND_CHECK_HPP
#define VERNIER_DEMO_14_HELGRIND_CHECK_HPP
/**
 * @file 14_HelgrindProfiler_Check.hpp
 * @brief The helgrind runs and report reading of demo 14's check
 *
 * Helgrind's checks run the demo binary under helgrind as a child and read
 * the report each run left: every race helgrind reported, with the access
 * that raced, the locks it held and where it was, and the earlier access it
 * conflicts with. Starting the child, reading its files and GoogleTest's
 * lines, valgrind's own give-up and no-symbols lines, the error summary and
 * reading a frame against the statement it must name are walkthrough 15's
 * check support (12_MemcheckProfiler_Check.hpp), used as it is;
 * 14_HelgrindProfiler_uTest.cpp keeps what the checks assert and when they
 * skip.
 *
 * Test support for 14_HelgrindProfiler_uTest.cpp; not part of the demo.
 */

#include "src/bench/demo/cpu/utst/12_MemcheckProfiler_Check.hpp"

#include <cstddef>
#include <cstdio>

#include <filesystem>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

namespace vernier {
namespace bench {
namespace demo {
namespace helgrind_check {

namespace fs = std::filesystem;
namespace vg = vernier::bench::demo::memcheck_check;

// A frame is read by walkthrough 15's check support, so both checks judge
// their frames by one rule; these are its names here.
using vg::frameAt;
using vg::FrameReading;
using vg::frameUnnamedIn;
using vg::lineOf;
using vg::operator<<;
using vg::readFrame;
using vg::toString;
using vg::trimmedStart;

/* ----------------------------- Helgrind Runs ----------------------------- */

/// What a run under helgrind left.
struct HelgrindRun {
  vg::ChildExit end;  ///< How valgrind ended
  std::string output; ///< What the program wrote to stdout and stderr
  std::string log;    ///< helgrind's log, the file --log-file names
};

/**
 * @brief Run @p demo under helgrind on the test @p testFilter selects, the
 *        way `bench run --profile helgrind` wraps it (the log in a file),
 *        plus valgrind's error list and an exit code for errors.
 * @param extraArgs      More arguments for the program, after the filter.
 * @param dir            Where the run's files go: program.txt and helgrind.log.
 * @param errorExitCode  What valgrind exits with when helgrind reported an
 *                       error.
 */
inline HelgrindRun runUnderHelgrind(const std::string& demo, const std::string& testFilter,
                                    const std::vector<std::string>& extraArgs, const fs::path& dir,
                                    int errorExitCode) {
  std::error_code ec;
  fs::create_directories(dir, ec);
  const fs::path LOG = dir / "helgrind.log";
  const fs::path OUTPUT = dir / "program.txt";
  std::vector<std::string> args = {"valgrind",
                                   "--tool=helgrind",
                                   "--show-error-list=yes",
                                   "--error-exitcode=" + std::to_string(errorExitCode),
                                   "--log-file=" + vg::escapePercent(LOG.string()),
                                   demo,
                                   "--gtest_filter=" + testFilter,
                                   "--gtest_print_time=0"};
  args.insert(args.end(), extraArgs.begin(), extraArgs.end());

  HelgrindRun run;
  run.end = vg::runLogged(args, OUTPUT);
  run.output = vg::readText(OUTPUT);
  run.log = vg::readText(LOG);
  return run;
}

/* ----------------------------- Reading helgrind's Report ----------------------------- */

/// One access in a race report: the one that raced, or the earlier one it
/// conflicts with.
struct RaceAccess {
  std::string kind;      ///< "read" or "write"
  long size = -1;        ///< Bytes accessed
  std::string locksHeld; ///< What follows "Locks held: ", as helgrind printed it
  std::string frame;     ///< Its stack's first frame, "at 0x...: <function> (<where>)"
};

/// One race helgrind reported: "Possible data race during <kind> of size
/// <n> at <address> by thread #<t>", the access it conflicts with when
/// helgrind showed one, and what helgrind said of the address.
struct RaceReport {
  RaceAccess race;
  RaceAccess conflict; ///< Empty kind when the report shows no earlier access
  std::string address; ///< After "Address 0x<hex> ", e.g. "is on thread #1's stack"; empty
                       ///< when the report says nothing of it
};

/// Reads "<kind> of size <n>" from @p text, which starts with the kind.
inline void readKindAndSize(const std::string& text, RaceAccess& access) {
  char kind[16] = {};
  long size = -1;
  if (std::sscanf(text.c_str(), "%15s of size %ld", kind, &size) == 2) {
    access.kind = kind;
    access.size = size;
  }
}

/// Every race report in @p log, in the order helgrind printed them. The
/// error list at the end of a log with --show-error-list=yes repeats each
/// context once, so a report can be read twice.
inline std::vector<RaceReport> raceReports(const std::string& log) {
  constexpr const char* RACE = "Possible data race during ";
  constexpr const char* CONFLICT = "This conflicts with a previous ";
  constexpr const char* LOCKS = "Locks held: ";
  constexpr const char* ADDRESS = "Address 0x";
  std::vector<RaceReport> reports;
  RaceAccess* current = nullptr;
  std::istringstream in(log);
  std::string line;
  while (std::getline(in, line)) {
    const std::string TEXT = trimmedStart(vg::payload(line));
    if (TEXT.rfind(RACE, 0) == 0) {
      reports.emplace_back();
      current = &reports.back().race;
      readKindAndSize(TEXT.substr(std::string(RACE).size()), *current);
    } else if (TEXT.rfind(CONFLICT, 0) == 0 && !reports.empty()) {
      current = &reports.back().conflict;
      readKindAndSize(TEXT.substr(std::string(CONFLICT).size()), *current);
    } else if (current == nullptr) {
      continue;
    } else if (TEXT.rfind(LOCKS, 0) == 0) {
      current->locksHeld = TEXT.substr(std::string(LOCKS).size());
    } else if (TEXT.rfind(ADDRESS, 0) == 0) {
      const std::size_t AFTER = TEXT.find(' ', std::string(ADDRESS).size());
      reports.back().address = AFTER == std::string::npos ? "" : TEXT.substr(AFTER + 1);
    } else if (TEXT.rfind("at 0x", 0) == 0 && current->frame.empty()) {
      current->frame = TEXT;
    } else if (TEXT.rfind("----", 0) == 0 || TEXT.rfind("ERROR SUMMARY", 0) == 0) {
      current = nullptr;
    }
  }
  return reports;
}

/// The readings of one race report's two frames.
struct RaceFrames {
  FrameReading race = FrameReading::WRONG;    ///< The access that raced
  FrameReading earlier = FrameReading::WRONG; ///< The earlier access it conflicts with
};

/// Reads both frames of @p report, each on its own: the excuse one frame has
/// never covers the other.
inline RaceFrames readRaceFrames(const RaceReport& report, const std::string& function,
                                 const std::string& location, const std::string& binary,
                                 bool symbolsUnreadable) {
  RaceFrames frames;
  frames.race = readFrame(report.race.frame, function, location, binary, symbolsUnreadable);
  frames.earlier = readFrame(report.conflict.frame, function, location, binary, symbolsUnreadable);
  return frames;
}

/// What helgrind says of an address on the main thread's stack, where the
/// racy case's total, a local of its test body, lives.
inline constexpr const char* ON_THE_MAIN_THREADS_STACK = "is on thread #1's stack";

/**
 * @brief What is wrong with @p report as the race on the racy case's total,
 *        its frames read as @p frames: one line each; none when it is that
 *        race.
 *
 * The racing access is a read or a write of @p size bytes, the earlier access
 * is shown, neither holds a lock, and each frame is at the racy statement
 * (@p location in @p function), or unnamed in the binary where valgrind said
 * it could not read its symbols. Where a frame is unnamed, the address must be
 * on thread #1's stack, where the total lives: such a frame does not say what
 * raced, and a race on anything else of the same size with no lock held (a
 * coverage counter, in a segment of a mapped file) would pass the rest.
 */
inline std::vector<std::string> raceProblems(const RaceReport& report, const RaceFrames& frames,
                                             long size, const std::string& function,
                                             const std::string& location) {
  const std::string SHOWN =
      report.race.kind + " of size " + std::to_string(report.race.size) + ", " + report.race.frame;
  std::vector<std::string> problems;
  if (report.race.kind != "read" && report.race.kind != "write") {
    problems.push_back("neither a read nor a write: " + SHOWN);
  }
  if (report.race.size != size) {
    problems.push_back("a race on something other than the total: " + SHOWN);
  }
  if (report.race.locksHeld != "none") {
    problems.push_back("a lock held by the racing access (" + report.race.locksHeld +
                       "): " + SHOWN);
  }
  if (report.conflict.kind.empty()) {
    problems.push_back("no earlier access is shown for " + SHOWN);
  } else if (report.conflict.locksHeld != "none") {
    problems.push_back("a lock held by the earlier access (" + report.conflict.locksHeld +
                       "): " + SHOWN);
  }
  if (frames.race == FrameReading::WRONG) {
    problems.push_back("the race is not reported at " + location + " in " + function + ": " +
                       SHOWN);
  }
  if (frames.earlier == FrameReading::WRONG) {
    problems.push_back("the earlier access is not at " + location + ": " + report.conflict.frame);
  }
  const bool UNNAMED = frames.race == FrameReading::UNNAMED_IN_BINARY ||
                       frames.earlier == FrameReading::UNNAMED_IN_BINARY;
  if (UNNAMED && report.address != ON_THE_MAIN_THREADS_STACK) {
    problems.push_back("a frame of the race is unnamed, and the address is not the total's, on "
                       "thread #1's stack (helgrind: \"" +
                       report.address + "\"): " + SHOWN);
  }
  return problems;
}

} // namespace helgrind_check
} // namespace demo
} // namespace bench
} // namespace vernier

#endif // VERNIER_DEMO_14_HELGRIND_CHECK_HPP
