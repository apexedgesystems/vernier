#ifndef VERNIER_DEMO_12_MEMCHECK_CHECK_HPP
#define VERNIER_DEMO_12_MEMCHECK_CHECK_HPP
/**
 * @file 12_MemcheckProfiler_Check.hpp
 * @brief The process plumbing and log reading of demo 12's memcheck check
 *
 * Memcheck.FindsTheOffByOne runs the demo binary under memcheck as a child and
 * reads what each run left: how valgrind ended, what the program printed (did
 * its test start and pass, or did valgrind give up before it ran) and
 * memcheck's log: whether valgrind could read the binary's symbols, the error
 * summary and, from the error list valgrind prints with --show-error-list=yes,
 * each reported error with its count, its address and its stacks, and what
 * each frame the check requires says: at the statement it must name, at
 * another line of the function where any of its lines will do, unnamed in a
 * binary valgrind could not read the symbols of, or wrong. These are the
 * helpers it does that with; demo 14's helgrind check reads its frames with
 * the same ones. Whether an assertion of valgrind's reader stopped it before
 * the program started, whether its reader gave up before it ran, and
 * valgrind's line helpers, are the shared test helper's
 * (src/bench/utst/ValgrindReaderAssertion.hpp).
 * 12_MemcheckProfiler_uTest.cpp keeps what the check asserts and when it
 * skips.
 *
 * Test support for 12_MemcheckProfiler_uTest.cpp; not part of the demo.
 */

#include "src/bench/utst/ValgrindReaderAssertion.hpp"

#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <ostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

extern char** environ;

namespace vernier {
namespace bench {
namespace demo {
namespace memcheck_check {

namespace fs = std::filesystem;

// valgrind's text is read by the shared test helper (ValgrindReaderAssertion.hpp),
// so every check reads its lines, its reader's assertion and its reader's
// give-up by one rule; these are its names here.
using vernier::bench::test::debugInfoGiveUp;
using vernier::bench::test::endsWith;
using vernier::bench::test::payload;

/* ----------------------------- Child Runs ----------------------------- */

/// How a child process ended.
struct ChildExit {
  enum class How { NotStarted, Exited, Signaled, TimedOut, NotWaited };
  How how = How::NotStarted;
  /// The exit status, the signal number, the error that kept it from being
  /// run or waited for, or the deadline it was killed at, in milliseconds.
  int code = 0;
};

/// How long runLogged() gives a child by default before it kills it: far
/// longer than a run of any of its callers takes, so only a child that hangs
/// meets it, and shorter than the CTest bound of the checks that run valgrind.
inline constexpr std::chrono::milliseconds CHILD_DEADLINE{std::chrono::seconds{120}};

/// How often runLogged() looks whether its child has ended.
inline constexpr std::chrono::milliseconds CHILD_POLL{10};

/// What a run under memcheck left.
struct MemcheckRun {
  ChildExit end;      ///< How valgrind ended
  std::string output; ///< What the program wrote to stdout and stderr
  std::string log;    ///< memcheck's log, the file --log-file names
};

/// Runs @p args with this process's environment, and with stdout and stderr
/// in @p outputFile. Returns how the program ended; one still running at
/// @p deadline is killed with SIGKILL and reaped, and reads TimedOut.
inline ChildExit runLogged(const std::vector<std::string>& args, const fs::path& outputFile,
                           std::chrono::milliseconds deadline = CHILD_DEADLINE) {
  std::vector<char*> argv;
  for (const std::string& arg : args) {
    argv.push_back(const_cast<char*>(arg.c_str()));
  }
  argv.push_back(nullptr);

  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_init(&actions);
  posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, outputFile.c_str(),
                                   O_WRONLY | O_CREAT | O_TRUNC, 0644);
  posix_spawn_file_actions_adddup2(&actions, STDOUT_FILENO, STDERR_FILENO);

  pid_t pid = 0;
  const int SPAWNED = posix_spawnp(&pid, argv[0], &actions, nullptr, argv.data(), environ);
  posix_spawn_file_actions_destroy(&actions);
  if (SPAWNED != 0) {
    return {ChildExit::How::NotStarted, SPAWNED};
  }
  const auto GIVE_UP = std::chrono::steady_clock::now() + deadline;
  int status = 0;
  for (;;) {
    const pid_t WAITED = ::waitpid(pid, &status, WNOHANG);
    if (WAITED == pid) {
      break;
    }
    if (WAITED == -1 && errno != EINTR) {
      return {ChildExit::How::NotWaited, errno};
    }
    if (std::chrono::steady_clock::now() >= GIVE_UP) {
      ::kill(pid, SIGKILL);
      while (::waitpid(pid, &status, 0) == -1 && errno == EINTR) {
      }
      return {ChildExit::How::TimedOut, static_cast<int>(deadline.count())};
    }
    std::this_thread::sleep_for(CHILD_POLL);
  }
  if (WIFSIGNALED(status)) {
    return {ChildExit::How::Signaled, WTERMSIG(status)};
  }
  return {ChildExit::How::Exited, WEXITSTATUS(status)};
}

/// True when the child ran and exited with status @p code.
inline bool exitedWith(const ChildExit& end, int code) {
  return end.how == ChildExit::How::Exited && end.code == code;
}

/// How the child ended, in words, for a failure message.
inline std::string describe(const ChildExit& end) {
  switch (end.how) {
  case ChildExit::How::NotStarted:
    return std::string("could not be run: ") + std::strerror(end.code);
  case ChildExit::How::NotWaited:
    return std::string("could not be waited for: ") + std::strerror(end.code);
  case ChildExit::How::TimedOut:
    return "was still running after " +
           (end.code % 1000 == 0 ? std::to_string(end.code / 1000) + " s"
                                 : std::to_string(end.code) + " ms") +
           " and was killed";
  case ChildExit::How::Signaled:
    return "was killed by signal " + std::to_string(end.code) + " (" + ::strsignal(end.code) + ")";
  case ChildExit::How::Exited:
    break;
  }
  return "exited with status " + std::to_string(end.code);
}

/// A whole file as text; empty when it cannot be read.
inline std::string readText(const fs::path& file) {
  std::ifstream in(file);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

/// The last @p count lines of a text, for a failure message.
inline std::string lastLines(const std::string& text, std::size_t count = 12) {
  std::vector<std::string> lines;
  std::istringstream in(text);
  std::string line;
  while (std::getline(in, line)) {
    lines.push_back(line);
  }
  std::string out;
  for (std::size_t i = lines.size() > count ? lines.size() - count : 0; i < lines.size(); ++i) {
    out += lines[i] + "\n";
  }
  return out;
}

/// valgrind expands '%' in output file names; "%%" is a literal one.
inline std::string escapePercent(const std::string& path) {
  std::string out;
  for (const char CH : path) {
    out += CH;
    if (CH == '%') {
      out += '%';
    }
  }
  return out;
}

/// One report that is not the program's, suppressed in the check's runs.
/// gperftools' profiler library, where it is linked into the benchmark, probes
/// memory at start-up through libunwind, which writes the probed bytes to a
/// pipe to see whether they can be read; when those bytes are uninitialised
/// memcheck reports the write's argument, before main runs. Whether it does
/// depends on what the stack holds, so the report comes and goes between
/// runs. Seen on x86-64 with libunwind 1.6; the bytes are never used.
inline constexpr const char* START_UP_PROBE_SUPPRESSION = "{\n"
                                                          "   gperftools start-up memory probe\n"
                                                          "   Memcheck:Param\n"
                                                          "   write(buf)\n"
                                                          "   ...\n"
                                                          "   obj:*libunwind*\n"
                                                          "}\n";

/// Writes START_UP_PROBE_SUPPRESSION into @p dir and returns the file's path.
inline fs::path writeSuppressions(const fs::path& dir) {
  const fs::path FILE = dir / "start_up_probe.supp";
  std::ofstream out(FILE);
  out << START_UP_PROBE_SUPPRESSION;
  return FILE;
}

/**
 * @brief Run @p self under memcheck on the tests @p testFilter selects, the
 *        way `bench run --profile memcheck` wraps it (leak check on, an exit
 *        code for errors, the log in a file), plus valgrind's error list and
 *        the start-up probe suppression.
 * @param extraArgs  More arguments for the program, after the filter.
 * @param dir        Where the run's files go: program.txt, memcheck.log and
 *                   the suppression file.
 * @param errorExitCode  What valgrind exits with when it reported an error.
 */
inline MemcheckRun runUnderMemcheck(const std::string& self, const std::string& testFilter,
                                    const std::vector<std::string>& extraArgs, const fs::path& dir,
                                    int errorExitCode) {
  std::error_code ec;
  fs::create_directories(dir, ec);
  const fs::path LOG = dir / "memcheck.log";
  const fs::path OUTPUT = dir / "program.txt";
  std::vector<std::string> args = {"valgrind",
                                   "--tool=memcheck",
                                   "--leak-check=full",
                                   "--show-error-list=yes",
                                   "--error-exitcode=" + std::to_string(errorExitCode),
                                   "--log-file=" + escapePercent(LOG.string()),
                                   "--suppressions=" + writeSuppressions(dir).string(),
                                   self,
                                   "--gtest_filter=" + testFilter,
                                   "--gtest_print_time=0"};
  args.insert(args.end(), extraArgs.begin(), extraArgs.end());

  MemcheckRun run;
  run.end = runLogged(args, OUTPUT);
  run.output = readText(OUTPUT);
  run.log = readText(LOG);
  return run;
}

/* ----------------------------- Reading a Run ----------------------------- */

/// True when GoogleTest printed its opening banner: the program under valgrind
/// reached its tests.
inline bool testsStarted(const std::string& output) {
  return output.find("[==========]") != std::string::npos;
}

/// True when the run's one selected test passed.
inline bool oneTestPassed(const std::string& output) {
  return output.find("[  PASSED  ] 1 test.") != std::string::npos;
}

/// True when GoogleTest reported the test @p name as passed ("[       OK ] "
/// and the name, then the end of the line or its time): the run selected
/// that test, and it ran to its end.
inline bool testPassed(const std::string& output, const std::string& name) {
  const std::string LINE = "[       OK ] " + name;
  for (std::size_t at = output.find(LINE); at != std::string::npos;
       at = output.find(LINE, at + 1)) {
    const std::size_t END = at + LINE.size();
    if (END == output.size() || output[END] == '\n' || output[END] == ' ') {
      return true;
    }
  }
  return false;
}

/// The shared reader (ValgrindReaderAssertion.hpp) on a run of this check,
/// whose log is a file of its own: valgrind's line when an assertion in its ELF
/// debug-information reader stopped it before the program started, as it
/// printed it; empty for any other outcome.
inline std::string readerAssertionBeforeStart(const ChildExit& end, const std::string& output,
                                              const std::string& log) {
  return vernier::bench::test::readerAssertionBeforeStart(end.how == ChildExit::How::Signaled,
                                                          output, log);
}

/// valgrind's own lines, as its log has them, when it could not read
/// @p binary's symbols: "When reading debug info from <binary>:" and, on the
/// next line, the reason, "Can't make sense of <section> section mapping",
/// with the warning line valgrind prints above them. valgrind 3.18.1 printed
/// them before the program ran for a GCC 11.4 build linked by mold 1.0.3, and
/// then named no function of that binary in its report. Empty for any other
/// outcome, and for the same lines about another file. A skip quotes these
/// lines, so what it rests on is valgrind's text, not the check's.
inline std::string symbolsUnreadable(const std::string& log, const std::string& binary) {
  std::vector<std::string> lines;
  std::istringstream in(log);
  std::string line;
  while (std::getline(in, line)) {
    lines.push_back(line);
  }
  const std::string FILE_LINE = "When reading debug info from " + binary + ":";
  for (std::size_t i = 0; i + 1 < lines.size(); ++i) {
    const std::string& REASON = lines[i + 1];
    if (!endsWith(lines[i], FILE_LINE) ||
        REASON.find("Can't make sense of ") == std::string::npos ||
        !endsWith(REASON, " section mapping")) {
      continue;
    }
    const bool WARNED =
        i > 0 &&
        lines[i - 1].find("WARNING: Serious error when reading debug info") != std::string::npos;
    return (WARNED ? lines[i - 1] + "\n" : std::string()) + lines[i] + "\n" + REASON;
  }
  return "";
}

/* ----------------------------- Reading memcheck's Log ----------------------------- */

/// The totals of memcheck's ERROR SUMMARY line, or -1 each when the log has
/// none.
struct ErrorSummary {
  long errors = -1;
  long contexts = -1;
};

/// One entry of the error list memcheck prints with --show-error-list=yes:
/// "N errors in context i of M:", the error's kind on the next line, then its
/// address and stacks.
struct ReportedError {
  long count = 0;   ///< How many times this error occurred
  std::string kind; ///< Its first line, for instance "Invalid write of size 1"
  std::string text; ///< The whole entry, without valgrind's "==pid==" prefix
};

/// The log's ERROR SUMMARY totals (the last such line, which valgrind prints
/// again after the error list).
inline ErrorSummary errorSummary(const std::string& log) {
  ErrorSummary summary;
  std::istringstream in(log);
  std::string line;
  while (std::getline(in, line)) {
    long errors = 0;
    long contexts = 0;
    if (std::sscanf(payload(line).c_str(), "ERROR SUMMARY: %ld errors from %ld contexts", &errors,
                    &contexts) == 2) {
      summary.errors = errors;
      summary.contexts = contexts;
    }
  }
  return summary;
}

/// Every entry of the error list, in the order valgrind printed them.
inline std::vector<ReportedError> errorList(const std::string& log) {
  std::vector<ReportedError> errors;
  std::istringstream in(log);
  std::string line;
  bool inEntry = false;
  while (std::getline(in, line)) {
    const std::string TEXT = payload(line);
    long count = 0;
    long index = 0;
    long total = 0;
    if (std::sscanf(TEXT.c_str(), "%ld errors in context %ld of %ld:", &count, &index, &total) ==
        3) {
      errors.push_back({count, "", ""});
      inEntry = true;
      continue;
    }
    if (!inEntry) {
      continue;
    }
    if (TEXT.empty()) {
      inEntry = false;
      continue;
    }
    if (errors.back().kind.empty()) {
      errors.back().kind = TEXT;
    }
    errors.back().text += TEXT + "\n";
  }
  return errors;
}

/// Every entry whose kind is @p kind. One error can be filed under several
/// entries: memcheck tells contexts apart by their stacks, and a compiler that
/// unrolls a loop of calls gives each call its own call site.
inline std::vector<const ReportedError*> errorsOfKind(const std::vector<ReportedError>& errors,
                                                      const std::string& kind) {
  std::vector<const ReportedError*> found;
  for (const ReportedError& error : errors) {
    if (error.kind == kind) {
      found.push_back(&error);
    }
  }
  return found;
}

/// The counts of @p entries added up: how often the error occurred in all.
inline long occurrences(const std::vector<const ReportedError*>& entries) {
  long total = 0;
  for (const ReportedError* entry : entries) {
    total += entry->count;
  }
  return total;
}

/// A number valgrind printed with thousands separators, read from @p text at
/// the position after @p marker; -1 when the marker is absent.
inline long numberAfter(const std::string& text, const std::string& marker) {
  const std::size_t AT = text.find(marker);
  if (AT == std::string::npos) {
    return -1;
  }
  long value = 0;
  bool any = false;
  for (std::size_t i = AT + marker.size(); i < text.size(); ++i) {
    const char CH = text[i];
    if (CH >= '0' && CH <= '9') {
      value = value * 10 + (CH - '0');
      any = true;
    } else if (CH != ',') {
      break;
    }
  }
  return any ? value : -1;
}

/// How far past the end of a heap block the error's address is, from
/// "Address 0x... is N bytes after a block of size M alloc'd"; -1 when the
/// entry describes no such address.
inline long bytesAfterBlock(const ReportedError& error) { return numberAfter(error.text, " is "); }

/// The size of the heap block the error's address is described against; -1
/// when the entry describes no block.
inline long blockSize(const ReportedError& error) {
  return numberAfter(error.text, "bytes after a block of size ");
}

/* ----------------------------- Reading a Frame ----------------------------- */

/// @p text with the spaces at its start removed.
inline std::string trimmedStart(const std::string& text) {
  const std::size_t FROM = text.find_first_not_of(' ');
  return FROM == std::string::npos ? "" : text.substr(FROM);
}

/// True when @p frame is in a function whose name contains @p function, at
/// @p location ("<file>:<line>"): "at 0x...: ...function... (location)". The
/// file may carry the directory its debug information records, as clang's
/// does ("(src/.../<file>:<line>)"); another file or line is not accepted.
inline bool frameAt(const std::string& frame, const std::string& function,
                    const std::string& location) {
  const std::size_t NAME_AT = frame.find(": ");
  const std::size_t WHERE_AT = frame.rfind(" (");
  if (NAME_AT == std::string::npos || WHERE_AT == std::string::npos || WHERE_AT < NAME_AT ||
      frame.back() != ')') {
    return false;
  }
  const std::string NAME = frame.substr(NAME_AT + 2, WHERE_AT - NAME_AT - 2);
  const std::string WHERE = frame.substr(WHERE_AT + 2, frame.size() - WHERE_AT - 3);
  const std::string IN_DIRECTORY = "/" + location;
  const bool AT_LOCATION =
      WHERE == location ||
      (WHERE.size() > IN_DIRECTORY.size() &&
       WHERE.compare(WHERE.size() - IN_DIRECTORY.size(), IN_DIRECTORY.size(), IN_DIRECTORY) == 0);
  return NAME.find(function) != std::string::npos && AT_LOCATION;
}

/// True when @p frame is in @p binary and unnamed, as valgrind prints a frame
/// of a file whose symbols it could not read ("at 0x...: ??? (in <binary>)").
inline bool frameUnnamedIn(const std::string& frame, const std::string& binary) {
  return frame.find(": ??? (in " + binary + ")") != std::string::npos;
}

/// What one access's frame says about where the access was made.
enum class FrameReading : std::uint8_t {
  AT_STATEMENT,      ///< In the function looked for, at the file and line looked for
  IN_FUNCTION,       ///< In the function looked for and its file, at another of its lines; read
                     ///< only where any of its lines will do (readFrameInFunction)
  UNNAMED_IN_BINARY, ///< Unnamed, in a binary valgrind said it could not read symbols of
  WRONG              ///< Another function, file, line or object, or no frame at all
};

/// Short name of @p reading, for test output.
inline const char* toString(FrameReading reading) noexcept {
  switch (reading) {
  case FrameReading::AT_STATEMENT:
    return "at the statement";
  case FrameReading::IN_FUNCTION:
    return "in the function, at another of its lines";
  case FrameReading::UNNAMED_IN_BINARY:
    return "unnamed in the binary";
  case FrameReading::WRONG:
    return "wrong";
  }
  return "?";
}

/// Lets GoogleTest print a FrameReading by name.
inline std::ostream& operator<<(std::ostream& out, FrameReading reading) {
  return out << toString(reading);
}

/**
 * @brief Reads @p frame against the function and location looked for.
 *
 * A frame valgrind could not name is excused only when it is in @p binary and
 * valgrind said it could not read that binary's symbols (@p symbolsUnreadable);
 * any other frame that does not name the statement is wrong.
 */
inline FrameReading readFrame(const std::string& frame, const std::string& function,
                              const std::string& location, const std::string& binary,
                              bool symbolsUnreadable) {
  if (frameAt(frame, function, location)) {
    return FrameReading::AT_STATEMENT;
  }
  if (symbolsUnreadable && frameUnnamedIn(frame, binary)) {
    return FrameReading::UNNAMED_IN_BINARY;
  }
  return FrameReading::WRONG;
}

/// The 1-based number of the line of @p source that contains @p statement;
/// 0 when no line or more than one line does.
inline std::size_t lineOf(const std::string& source, const std::string& statement) {
  std::istringstream in(source);
  std::string line;
  std::size_t number = 0;
  std::size_t found = 0;
  std::size_t matches = 0;
  while (std::getline(in, line)) {
    ++number;
    if (line.find(statement) != std::string::npos) {
      found = number;
      ++matches;
    }
  }
  return matches == 1 ? found : 0;
}

/// The lines of a function in its source, its first and its last; both 0 when
/// the function was not found.
struct LineRange {
  std::size_t first = 0;
  std::size_t last = 0;
};

/// The lines of the function whose definition opens on the one line of
/// @p source that contains @p opening ("std::string joinOffByOne("): from that
/// line to its closing brace, the first line after it that starts with '}', as
/// clang-format lays out a function defined in a namespace. Both 0 when no line
/// or more than one line contains @p opening, or no line closes it.
inline LineRange functionLines(const std::string& source, const std::string& opening) {
  const std::size_t FIRST = lineOf(source, opening);
  if (FIRST == 0) {
    return {};
  }
  std::istringstream in(source);
  std::string line;
  std::size_t number = 0;
  while (std::getline(in, line)) {
    ++number;
    if (number > FIRST && line.rfind('}', 0) == 0) {
      return {FIRST, number};
    }
  }
  return {};
}

/// True when @p frame is in a function whose name contains @p function, in
/// @p file at one of @p lines, each location read as frameAt reads it.
inline bool frameWithin(const std::string& frame, const std::string& function,
                        const std::string& file, LineRange lines) {
  for (std::size_t line = lines.first; line != 0 && line <= lines.last; ++line) {
    if (frameAt(frame, function, file + ":" + std::to_string(line))) {
      return true;
    }
  }
  return false;
}

/**
 * @brief Reads @p frame against @p function wherever in its @p lines: at
 *        @p statement of @p file, or at another of the function's lines.
 *
 * As readFrame reads it at the statement; a frame valgrind named in the
 * function and its file at another of @p lines reads IN_FUNCTION. Any other
 * frame is wrong, a frame unnamed in @p binary excepted as readFrame excepts it.
 */
inline FrameReading readFrameInFunction(const std::string& frame, const std::string& function,
                                        const std::string& file, std::size_t statement,
                                        LineRange lines, const std::string& binary,
                                        bool symbolsUnreadable) {
  const FrameReading AT_LINE =
      readFrame(frame, function, file + ":" + std::to_string(statement), binary, symbolsUnreadable);
  if (AT_LINE != FrameReading::WRONG) {
    return AT_LINE;
  }
  return frameWithin(frame, function, file, lines) ? FrameReading::IN_FUNCTION
                                                   : FrameReading::WRONG;
}

/* ----------------------------- Reading a Write's Frames ----------------------------- */

/// The frames valgrind printed for the access itself, without their indent:
/// the first frame of the error's own stack, the line after its kind ("at
/// 0x...: <function> (<where>)"), then each frame below it at the same
/// address. Where the compiler inlined code at the instruction, valgrind
/// prints one frame for each function it was inlined from, the innermost
/// first and the function that holds the instruction last, all at the
/// instruction's address; a frame at another address is a caller's. Empty when
/// the line after the kind is not a frame.
inline std::vector<std::string> accessFrames(const ReportedError& error) {
  std::vector<std::string> frames;
  std::istringstream in(error.text);
  std::string line;
  if (!std::getline(in, line) || !std::getline(in, line)) {
    return frames;
  }
  const std::string FIRST = trimmedStart(line);
  const std::size_t ADDRESS_END = FIRST.find(": ");
  if (FIRST.rfind("at 0x", 0) != 0 || ADDRESS_END == std::string::npos) {
    return frames;
  }
  frames.push_back(FIRST);
  // "at 0x12741A: ..." is followed by "by 0x12741A: ..." for each function the
  // instruction's code was inlined into
  const std::string SAME_ADDRESS = "by " + FIRST.substr(3, ADDRESS_END - 3) + ": ";
  while (std::getline(in, line) && trimmedStart(line).rfind(SAME_ADDRESS, 0) == 0) {
    frames.push_back(trimmedStart(line));
  }
  return frames;
}

/// The frame below valgrind's allocator in the stack of the block the error's
/// address is described against ("Address 0x... alloc'd"): the program's call
/// that allocated it, the stack's second frame, without its indent. Empty when
/// the entry describes no such block or its stack has no second frame.
inline std::string allocationFrame(const ReportedError& error) {
  std::istringstream in(error.text);
  std::string line;
  bool inStack = false;
  int frames = 0;
  while (std::getline(in, line)) {
    const std::string TEXT = trimmedStart(line);
    if (!inStack) {
      inStack = TEXT.rfind("Address 0x", 0) == 0 && endsWith(TEXT, " alloc'd");
      continue;
    }
    if (TEXT.rfind("at 0x", 0) != 0 && TEXT.rfind("by 0x", 0) != 0) {
      return "";
    }
    if (++frames == 2) {
      return TEXT;
    }
  }
  return "";
}

/// The readings of the two frames a write's report must name.
struct WriteFrames {
  FrameReading write = FrameReading::WRONG;      ///< The access's frame in the function
  FrameReading allocation = FrameReading::WRONG; ///< The call that allocated the block
};

/**
 * @brief Reads a write's frame and its block's allocation frame, both in
 *        @p function in @p file, each on its own: the excuse one frame has
 *        never covers the other.
 *
 * The write is looked for at any of the function's @p lines, at @p writeLine
 * or elsewhere (IN_FUNCTION), in the first of the access's frames that names
 * it there (accessFrames): the frames of code inlined at the instruction come
 * first. Any line, because the address valgrind gives a write can be the
 * instruction before the store: in clang 21's Release build valgrind 3.22
 * followed the loop's exit jump into the store and reported the jump, the
 * loop's comparison inlined at line 27, while the compiler credits the store
 * to line 32. The allocation is looked for at @p allocationLine alone: its
 * frame is a return address, the call's, which valgrind takes as it is.
 */
inline WriteFrames readWriteFrames(const ReportedError& error, const std::string& function,
                                   const std::string& file, LineRange lines, std::size_t writeLine,
                                   std::size_t allocationLine, const std::string& binary,
                                   bool symbolsUnreadable) {
  WriteFrames frames;
  for (const std::string& frame : accessFrames(error)) {
    frames.write =
        readFrameInFunction(frame, function, file, writeLine, lines, binary, symbolsUnreadable);
    if (frames.write != FrameReading::WRONG) {
      break;
    }
  }
  frames.allocation =
      readFrame(allocationFrame(error), function, file + ":" + std::to_string(allocationLine),
                binary, symbolsUnreadable);
  return frames;
}

} // namespace memcheck_check
} // namespace demo
} // namespace bench
} // namespace vernier

#endif // VERNIER_DEMO_12_MEMCHECK_CHECK_HPP
