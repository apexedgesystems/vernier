/**
 * @file ValgrindWindowWraps_uTest.cpp
 * @brief The window probe under a real valgrind: massif's wrap collects, a
 * callgrind request under massif fails naming both tools, and each backend's
 * own factory builds a profiler that reports bench run's folder.
 *
 * Each test runs CallgrindWindowProbe (CallgrindWindowProbe.cpp, whose path
 * the build passes in) under valgrind as a child, the way a user's wrap or
 * bench run's starts it, in a directory of its own, with valgrind's log in a
 * file of its own, and reads the run's exit status, its output, its CSV and
 * the profile valgrind wrote. They skip in a build with the address or the
 * thread sanitizer, which valgrind cannot run, without valgrind, and where
 * valgrind stopped before the probe started, quoting valgrind. Every run's
 * command, exit status and output are printed, so a failure shows them.
 */

#include "src/bench/inc/ProfilerEnv.hpp"
#include "src/bench/inc/ProfilerReadiness.hpp"
#include "src/bench/utst/ValgrindReaderAssertion.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <sys/wait.h>
#include <unistd.h>

#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <string>
#include <system_error>
#include <vector>

#ifndef VERNIER_CALLGRIND_WINDOW_PROBE
#error "VERNIER_CALLGRIND_WINDOW_PROBE must name the CallgrindWindowProbe binary"
#endif
#ifndef VALGRIND_WRAP_SANITIZER
#error "VALGRIND_WRAP_SANITIZER must name the build's sanitizer, or be empty"
#endif

using ::testing::HasSubstr;
using ::testing::Not;
using vernier::bench::detail::shellQuote;

namespace {

/// The probe the tests run under valgrind.
constexpr const char* PROBE = VERNIER_CALLGRIND_WINDOW_PROBE;

/// The build's sanitizer (asan, tsan, ubsan), or empty.
constexpr const char* SANITIZER = VALGRIND_WRAP_SANITIZER;

/// The probe's guarded case, measured once.
const std::vector<std::string> PHASES = {
    "--gtest_filter=CallgrindWindow.Phases", "--cycles", "2", "--repeats", "1", "--warmup", "0"};

/// How one run under valgrind ended, and what it left.
struct WrapRun {
  int status = -1;       ///< valgrind's exit status; -1 when it did not exit
  bool signaled = false; ///< valgrind was killed by a signal
  std::string output;    ///< What the probe wrote to stdout and stderr
  std::string log;       ///< valgrind's log, the file --log-file names
};

/// A whole file as text; empty when it cannot be read.
std::string readText(const std::filesystem::path& path) {
  std::ifstream in(path);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

/// A temporary directory, removed with what it holds.
class ScratchDir {
public:
  ScratchDir() {
    std::error_code ec;
    std::string pattern =
        (std::filesystem::temp_directory_path(ec) / "vernier-valgrind-wraps-XXXXXX").string();
    if (!ec && ::mkdtemp(pattern.data()) != nullptr) {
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

  /// The directory; empty when it could not be created.
  [[nodiscard]] const std::string& path() const noexcept { return path_; }

private:
  std::string path_;
};

/// Why valgrind cannot run the probe here, decided before anything runs;
/// empty when it can.
std::string cannotRun() {
  const std::string BUILT = SANITIZER;
  if (BUILT == "asan" || BUILT == "tsan") {
    return "the probe is built with the " + std::string{BUILT == "asan" ? "address" : "thread"} +
           " sanitizer (SANITIZER=" + BUILT + "), which valgrind cannot run";
  }
  if (!vernier::bench::profiler_env::isOnPath("valgrind")) {
    return "valgrind is not installed; these tests run the window probe under it";
  }
  return "";
}

/**
 * @brief Run valgrind with @p valgrindArgs, its log in @p dir/valgrind.log,
 * on the probe with @p probeArgs, in @p dir, with bench run's wrap variables
 * removed and @p env added, and print what it did.
 */
WrapRun runUnderValgrind(const std::string& dir, const std::vector<std::string>& valgrindArgs,
                         const std::vector<std::string>& probeArgs,
                         const std::vector<std::string>& env = {}) {
  const std::string OUTPUT = dir + "/run.txt";
  const std::string LOG = dir + "/valgrind.log";
  std::string command =
      "cd " + shellQuote(dir) +
      " && exec /usr/bin/env -u VERNIER_EXTERNAL_WRAP -u VERNIER_EXTERNAL_WRAP_DIR";
  for (const std::string& SETTING : env) {
    command += " " + shellQuote(SETTING);
  }
  command += " valgrind";
  for (const std::string& ARG : valgrindArgs) {
    command += " " + shellQuote(ARG);
  }
  command += " " + shellQuote("--log-file=" + LOG) + " " + shellQuote(PROBE);
  for (const std::string& ARG : probeArgs) {
    command += " " + shellQuote(ARG);
  }
  command += " >" + shellQuote(OUTPUT) + " 2>&1";
  const int RAW = std::system(command.c_str());

  WrapRun run;
  std::string ended = "could not be run";
  if (RAW != -1 && WIFEXITED(RAW)) {
    run.status = WEXITSTATUS(RAW);
    ended = "exit status " + std::to_string(run.status);
  } else if (RAW != -1 && WIFSIGNALED(RAW)) {
    run.signaled = true;
    ended = "killed by signal " + std::to_string(WTERMSIG(RAW));
  }
  run.output = readText(OUTPUT);
  run.log = readText(LOG);
  std::cout << command << "\n"
            << ended << "\n--- output\n"
            << run.output << "\n--- valgrind's log\n"
            << run.log << std::endl;
  return run;
}

/**
 * @brief Why the probe did not run under valgrind, when valgrind's own text
 * says it stopped first: its debug-information reader gave up, or an
 * assertion in it failed before the probe started. Empty otherwise, and
 * whenever the probe's tests started.
 */
std::string valgrindStoppedFirst(const WrapRun& run) {
  if (run.output.find("[==========]") != std::string::npos) {
    return "";
  }
  const std::string GAVE_UP = vernier::bench::test::debugInfoGiveUp(run.log + run.output);
  if (!GAVE_UP.empty()) {
    return "valgrind gave up reading the probe's debug information before it ran. It printed:\n" +
           GAVE_UP;
  }
  const std::string ASSERTED =
      vernier::bench::test::readerAssertionBeforeStart(run.signaled, run.output, run.log);
  return ASSERTED.empty() ? ""
                          : "valgrind stopped before the probe started: an assertion failed in "
                            "its debug-information reader. It printed:\n" +
                                ASSERTED;
}

/**
 * @brief Each data row of the CSV at @p path, a map from the header's column
 * names to the row's cells (split at every comma); none when it is missing.
 */
std::vector<std::map<std::string, std::string>> csvRows(const std::string& path) {
  const auto SPLIT = [](const std::string& line) {
    std::vector<std::string> cells;
    std::size_t start = 0;
    for (std::size_t comma = line.find(','); comma != std::string::npos;
         comma = line.find(',', start)) {
      cells.push_back(line.substr(start, comma - start));
      start = comma + 1;
    }
    cells.push_back(line.substr(start));
    return cells;
  };
  std::vector<std::map<std::string, std::string>> rows;
  std::ifstream in(path);
  std::string line;
  if (!std::getline(in, line)) {
    return rows;
  }
  const std::vector<std::string> COLUMNS = SPLIT(line);
  while (std::getline(in, line)) {
    if (line.empty()) {
      continue;
    }
    const std::vector<std::string> CELLS = SPLIT(line);
    std::map<std::string, std::string> row;
    for (std::size_t i = 0; i < COLUMNS.size() && i < CELLS.size(); ++i) {
      row[COLUMNS[i]] = CELLS[i];
    }
    rows.push_back(std::move(row));
  }
  return rows;
}

/// massif's wrap as the backend's remedy prints it, its profile in @p dir.
std::vector<std::string> massifWrap(const std::string& dir) {
  return {"--tool=massif", "--fair-sched=try", "--massif-out-file=" + dir + "/massif.out"};
}

} // namespace

/* ----------------------------- massif ----------------------------- */

/**
 * @test The probe's guarded case under massif's wrap, as the backend's remedy
 * prints it, with --profile massif: the run exits 0 with no failure report,
 * its CSV row names massif, and the profile massif wrote at the process's
 * exit is a whole one, with its peak's heap tree.
 */
TEST(MassifWrapRun, WrapByHandCollects) {
  if (const std::string WHY = cannotRun(); !WHY.empty()) {
    GTEST_SKIP() << WHY;
  }
  const ScratchDir DIR;
  ASSERT_FALSE(DIR.path().empty()) << "no temporary directory";
  std::vector<std::string> args = PHASES;
  args.insert(args.end(), {"--profile", "massif", "--csv", DIR.path() + "/run.csv"});
  const WrapRun RUN = runUnderValgrind(DIR.path(), massifWrap(DIR.path()), args);
  if (const std::string WHY = valgrindStoppedFirst(RUN); !WHY.empty()) {
    GTEST_SKIP() << WHY;
  }
  EXPECT_EQ(RUN.status, 0) << "valgrind's exit status";
  EXPECT_THAT(RUN.output, Not(HasSubstr("[profile]"))) << "a failure report or notice";
  const auto ROWS = csvRows(DIR.path() + "/run.csv");
  EXPECT_EQ(ROWS.size(), 2U) << "CSV rows: one per window of the case that ends";
  for (const auto& row : ROWS) {
    EXPECT_EQ(row.at("test").rfind("CallgrindWindow.Phases", 0), 0U) << row.at("test");
    EXPECT_EQ(row.at("profileTool"), "massif") << "profileTool of " << row.at("test");
  }
  const std::string PROFILE = readText(DIR.path() + "/massif.out");
  EXPECT_EQ(PROFILE.rfind("desc:", 0), 0U) << "massif.out is not a massif profile:\n" << PROFILE;
  EXPECT_THAT(PROFILE, HasSubstr("heap_tree=peak")) << "massif.out holds no peak";
}

/**
 * @test The same wrap with --profile callgrind: the request is refused as
 * unsupported, naming both tools, and the run exits 4.
 */
TEST(MassifWrapRun, CallgrindRequestUnderMassifFails) {
  if (const std::string WHY = cannotRun(); !WHY.empty()) {
    GTEST_SKIP() << WHY;
  }
  const ScratchDir DIR;
  ASSERT_FALSE(DIR.path().empty()) << "no temporary directory";
  std::vector<std::string> args = PHASES;
  args.insert(args.end(), {"--profile", "callgrind"});
  const WrapRun RUN = runUnderValgrind(DIR.path(), massifWrap(DIR.path()), args);
  if (const std::string WHY = valgrindStoppedFirst(RUN); !WHY.empty()) {
    GTEST_SKIP() << WHY;
  }
  EXPECT_EQ(RUN.status, 4) << "valgrind's exit status (the probe's)";
  EXPECT_THAT(RUN.output, HasSubstr("[FAIL] Profiler 'callgrind': unsupported: --profile "
                                    "callgrind needs valgrind's callgrind, and this process runs "
                                    "under valgrind's massif"))
      << "the refusal";
}

/* ----------------------------- The Backends' Own Factories ----------------------------- */

/**
 * @test Under bench run's wrap of each tool, with its variables naming the
 * tool and the wrap's folder, the profiler the backend's own factory builds
 * (makeMassifProfiler, makeCallgrindProfiler) is that tool's and reports the
 * wrap's folder.
 */
TEST(MassifWrapRun, FactoryBuiltProfilersReportTheWrapsFolder) {
  if (const std::string WHY = cannotRun(); !WHY.empty()) {
    GTEST_SKIP() << WHY;
  }
  for (const char* TOOL : {"massif", "callgrind"}) {
    const ScratchDir DIR;
    ASSERT_FALSE(DIR.path().empty()) << "no temporary directory";
    // bench run makes the wrap's folder before it starts valgrind.
    const std::string WRAP_DIR = DIR.path() + "/bench-out";
    std::error_code ec;
    ASSERT_TRUE(std::filesystem::create_directories(WRAP_DIR, ec)) << WRAP_DIR;
    const std::string OUT_FILE =
        std::string{"--"} + TOOL + "-out-file=" + WRAP_DIR + "/" + TOOL + ".out";
    const WrapRun RUN = runUnderValgrind(
        DIR.path(), {std::string{"--tool="} + TOOL, "--fair-sched=try", OUT_FILE},
        {"--gtest_filter=CallgrindWindow.DirectProfiler", "--profile", TOOL},
        {std::string{"VERNIER_EXTERNAL_WRAP="} + TOOL, "VERNIER_EXTERNAL_WRAP_DIR=" + WRAP_DIR});
    if (const std::string WHY = valgrindStoppedFirst(RUN); !WHY.empty()) {
      GTEST_SKIP() << TOOL << ": " << WHY;
    }
    EXPECT_EQ(RUN.status, 0) << TOOL << ": valgrind's exit status";
    EXPECT_THAT(RUN.output, HasSubstr(std::string{"direct profiler: "} + TOOL + ", folder '" +
                                      WRAP_DIR + "'\n"))
        << TOOL << ": the factory's profiler";
  }
}
