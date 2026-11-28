/**
 * @file ProfilerPerf.cpp
 * @brief Implementation of Linux perf profiler backend.
 */

#include "src/bench/inc/ProfilerPerf.hpp"

#include "src/bench/inc/ProfilerRegistry.hpp"
#include "src/bench/src/PerfStatReport.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifdef __linux__
#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <fcntl.h>
#include <filesystem>
#include <functional>
#include <istream>
#include <optional>
#include <poll.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace vernier {
namespace bench {

/* ----------------------------- Readiness ----------------------------- */

namespace {

const char* modeName(PerfMode mode) {
  switch (mode) {
  case PerfMode::RECORD:
    return "record";
  case PerfMode::MEM:
    return "mem";
  case PerfMode::C2C:
    return "c2c";
  case PerfMode::STAT:
    break;
  }
  return "stat";
}

/// --profile-args as perf reads it: the mode its first word names, and the
/// text perf is given after the mode's own words.
struct PerfWords {
  PerfMode mode = PerfMode::STAT;
  std::string rest; ///< stat: the whole text; record, mem, c2c: the text after the mode word.
};

/**
 * @brief The mode @p profileArgs names and the text that follows it. The first
 * word, after any spaces and tabs, ends at the next blank or at the end: a
 * mode's name (modeName()) selects that mode and leaves the text after it; any
 * other text, a longer word such as "recordx" included, is stat's whole.
 */
PerfWords readPerfWords(const std::string& profileArgs) {
  const std::size_t FROM = profileArgs.find_first_not_of(" \t");
  if (FROM == std::string::npos) {
    return {};
  }
  // At the end of the text TO is npos, and substr() takes the rest.
  const std::size_t TO = profileArgs.find_first_of(" \t", FROM);
  const std::string WORD = profileArgs.substr(FROM, TO - FROM);
  for (const PerfMode MODE : {PerfMode::RECORD, PerfMode::MEM, PerfMode::C2C}) {
    if (WORD == modeName(MODE)) {
      return {MODE, TO == std::string::npos ? std::string{} : profileArgs.substr(TO)};
    }
  }
  return {PerfMode::STAT, profileArgs};
}

/// Why the check refuses a word of perf stat's text.
enum class StatRefusal : std::uint8_t {
  LAYOUT,    ///< perf prints the report in a layout the reader does not read.
  ELSEWHERE, ///< perf writes the report where the backend does not read it.
  COMMAND,   ///< perf runs a command.
  TARGET,    ///< It sets what perf counts, which the backend sets to the benchmark's process.
  SYSTEM,    ///< perf measures or changes the whole system.
  WINDOW,    ///< It sets when perf counts, which the backend sets to the measured window.
  NEGATION,  ///< It undoes an option the backend refuses or sets itself ("--no-pid").
  UNKNOWN,   ///< perf stat has no option of that letter, or of that whole long name.
};

/// A perf stat option, as perf 6.8's `perf stat -h` names it.
struct StatOption {
  char shortName;                     ///< Its letter, or 0.
  const char* longName;               ///< Its long name, without the dashes.
  bool takesValue;                    ///< Its value is required (as the next word, or attached).
  std::optional<StatRefusal> refused; ///< Why --profile-args may not give it, or none.
};

/// Every option perf 6.8's `perf stat -h` lists. No long name here is
/// another's "no-" form.
constexpr std::array<StatOption, 56> STAT_OPTIONS = {{
    {'x', "field-separator", true, StatRefusal::LAYOUT},
    {'I', "interval-print", true, StatRefusal::LAYOUT},
    {0, "interval-count", true, StatRefusal::LAYOUT},
    {0, "interval-clear", false, StatRefusal::LAYOUT},
    {0, "per-thread", false, StatRefusal::LAYOUT},
    {'j', "json-output", false, StatRefusal::LAYOUT},
    {0, "metric-only", false, StatRefusal::LAYOUT},
    {'A', "no-aggr", false, StatRefusal::LAYOUT},
    {0, "no-merge", false, StatRefusal::LAYOUT},
    {0, "per-core", false, StatRefusal::LAYOUT},
    {0, "per-socket", false, StatRefusal::LAYOUT},
    {0, "per-die", false, StatRefusal::LAYOUT},
    {0, "per-node", false, StatRefusal::LAYOUT},
    {0, "per-cache", false, StatRefusal::LAYOUT},
    {0, "quiet", false, StatRefusal::LAYOUT},
    {'r', "repeat", true, StatRefusal::LAYOUT},
    {'o', "output", true, StatRefusal::ELSEWHERE},
    {0, "append", false, StatRefusal::ELSEWHERE},
    {0, "log-fd", true, StatRefusal::ELSEWHERE},
    {0, "pre", true, StatRefusal::COMMAND},
    {0, "post", true, StatRefusal::COMMAND},
    {'p', "pid", true, StatRefusal::TARGET},
    {'t', "tid", true, StatRefusal::TARGET},
    {'a', "all-cpus", false, StatRefusal::TARGET},
    {'C', "cpu", true, StatRefusal::TARGET},
    {'G', "cgroup", true, StatRefusal::TARGET},
    {0, "for-each-cgroup", true, StatRefusal::TARGET},
    {0, "iostat", false, StatRefusal::SYSTEM},
    {0, "smi-cost", false, StatRefusal::SYSTEM},
    {'S', "sync", false, StatRefusal::SYSTEM},
    {0, "control", true, StatRefusal::WINDOW},
    {0, "timeout", true, StatRefusal::WINDOW},
    {'B', "big-num", false, std::nullopt},
    {'D', "delay", true, std::nullopt},
    {'d', "detailed", false, std::nullopt},
    {'e', "event", true, std::nullopt},
    {'i', "no-inherit", false, std::nullopt},
    {'M', "metrics", true, std::nullopt},
    {'n', "null", false, std::nullopt},
    {'T', "transaction", false, std::nullopt},
    {'v', "verbose", false, std::nullopt},
    {0, "all-kernel", false, std::nullopt},
    {0, "all-user", false, std::nullopt},
    {0, "cputype", true, std::nullopt},
    {0, "filter", true, std::nullopt},
    {0, "hybrid-merge", false, std::nullopt},
    {0, "metric-no-group", false, std::nullopt},
    {0, "metric-no-merge", false, std::nullopt},
    {0, "metric-no-threshold", false, std::nullopt},
    {0, "no-csv-summary", false, std::nullopt},
    {0, "percore-show-thread", false, std::nullopt},
    {0, "scale", false, std::nullopt},
    {0, "summary", false, std::nullopt},
    {0, "table", false, std::nullopt},
    {0, "td-level", true, std::nullopt},
    {0, "topdown", false, std::nullopt},
}};

/// The option of the letter @p letter, or nullptr.
const StatOption* statOptionLettered(char letter) {
  for (const StatOption& OPTION : STAT_OPTIONS) {
    if (OPTION.shortName == letter) {
      return &OPTION;
    }
  }
  return nullptr;
}

/// The option a long word names, and whether the word is its negation.
struct LongName {
  const StatOption* option = nullptr; ///< nullptr when the word names no option by a whole name.
  bool negated = false;               ///< "--no-name", or "--name" for an option named "no-name".
};

/// The option the name of a long word ("--name" or "--name=value", the name
/// without the dashes and the value) names: an option's whole long name, or
/// its negation.
LongName longOptionNamed(std::string_view name) {
  for (const StatOption& OPTION : STAT_OPTIONS) {
    const std::string_view LONG = OPTION.longName;
    if (name == LONG) {
      return {&OPTION, false};
    }
    if ((name.starts_with("no-") && name.substr(3) == LONG) ||
        (LONG.starts_with("no-") && name == LONG.substr(3))) {
      return {&OPTION, true};
    }
  }
  return {};
}

/// stat's text in words, split at blanks as the check reads it.
std::vector<std::string> statWords(const std::string& text) {
  std::istringstream in(text);
  std::vector<std::string> words;
  for (std::string word; in >> word;) {
    words.push_back(word);
  }
  return words;
}

/**
 * @brief The first of stat's words the check refuses, named as written ("-x",
 * "--output", a command's word in quotes), and why; nullopt when it refuses
 * none. The words are read as perf reads its own: a word that is neither an
 * option nor an option's value starts the command perf runs, as does "--"; a
 * word "--name" or "--name=value" is a long option, which the check knows
 * only by its whole name or as its negation ("--no-name", which takes no
 * value and is refused with the option it undoes), since perf takes a
 * shortened name for the option it begins; a word "-abc" is a group of
 * letters, each an option, the rest of the word after one that takes a value
 * being that value; an option that takes a value and has none attached takes
 * the next word.
 */
std::optional<std::pair<std::string, StatRefusal>>
refusedStatOption(const std::vector<std::string>& words) {
  for (std::size_t i = 0; i < words.size(); ++i) {
    const std::string& WORD = words[i];
    if (WORD == "--") {
      return std::pair{WORD, StatRefusal::COMMAND};
    }
    if (WORD.size() < 2 || WORD[0] != '-') {
      return std::pair{"'" + WORD + "'", StatRefusal::COMMAND};
    }
    if (WORD.rfind("--", 0) == 0) {
      const std::size_t EQUALS = WORD.find('=');
      const std::string NAME =
          WORD.substr(2, EQUALS == std::string::npos ? std::string::npos : EQUALS - 2);
      const LongName NAMED = longOptionNamed(NAME);
      if (NAMED.option == nullptr) {
        return std::pair{"--" + NAME, StatRefusal::UNKNOWN};
      }
      if (NAMED.negated && NAMED.option->refused) {
        return std::pair{"--" + NAME, StatRefusal::NEGATION};
      }
      if (NAMED.negated) {
        continue;
      }
      if (NAMED.option->refused) {
        return std::pair{"--" + NAME, *NAMED.option->refused};
      }
      if (NAMED.option->takesValue && EQUALS == std::string::npos) {
        ++i;
      }
      continue;
    }
    for (std::size_t at = 1; at < WORD.size(); ++at) {
      const StatOption* OPTION = statOptionLettered(WORD[at]);
      if (OPTION == nullptr) {
        return std::pair{std::string{'-', WORD[at]}, StatRefusal::UNKNOWN};
      }
      if (OPTION->refused) {
        return std::pair{std::string{'-', WORD[at]}, *OPTION->refused};
      }
      if (OPTION->takesValue) {
        i += at + 1 == WORD.size() ? 1 : 0;
        break;
      }
    }
  }
  return std::nullopt;
}

/** @brief The check's answer to a word refusedStatOption() refuses, as it names it. */
ReadinessResult refusedStatText(const std::string& name, StatRefusal why) {
  const std::string COUNT_ONLY =
      "Drop " + name +
      ": the backend has perf stat count the benchmark's process and do nothing else; run perf "
      "stat by hand for more.";
  const std::string REPORT = "Drop " + name +
                             ": the backend reads perf stat's default report from its standard "
                             "error; run perf stat by hand for another layout or destination.";
  std::string does;
  std::string hint;
  switch (why) {
  case StatRefusal::LAYOUT:
    does = "makes perf stat print its report in a layout the backend does not read";
    hint = REPORT;
    break;
  case StatRefusal::ELSEWHERE:
    does = "makes perf stat write its report where the backend does not read it";
    hint = REPORT;
    break;
  case StatRefusal::COMMAND:
    does = "makes perf stat run a command";
    hint = COUNT_ONLY;
    break;
  case StatRefusal::TARGET:
    does = "sets what perf stat counts, which the backend sets to the benchmark's process";
    hint = COUNT_ONLY;
    break;
  case StatRefusal::SYSTEM:
    does = "makes perf stat measure or change the whole system";
    hint = COUNT_ONLY;
    break;
  case StatRefusal::WINDOW:
    does = "sets when perf stat counts, which the backend sets to the measured window";
    hint = "Drop " + name +
           ": the backend starts and stops perf stat's count with the measured "
           "window.";
    break;
  case StatRefusal::NEGATION:
    does = "undoes an option the backend refuses or sets itself";
    hint = COUNT_ONLY;
    break;
  case StatRefusal::UNKNOWN:
    does = "is not a perf stat option the backend knows";
    hint = "Write perf stat's options as perf stat -h lists them, a long one by its whole name: "
           "perf stat takes a shortened name for the option it begins.";
    break;
  }
  return readinessResult(ReadinessCause::CONFIGURATION, name + " in --profile-args " + does, hint);
}

bool containsAny(const std::string& text, std::initializer_list<const char*> needles) {
  for (const char* needle : needles) {
    if (text.find(needle) != std::string::npos) {
      return true;
    }
  }
  return false;
}

/** @brief The first line of @p text containing @p needle, else its last @p lines lines. */
std::string lineWith(const std::string& text, const char* needle, std::size_t lines = 2) {
  std::istringstream in(text);
  std::string line;
  while (std::getline(in, line)) {
    if (line.find(needle) != std::string::npos) {
      return outputTail(line, 1);
    }
  }
  return outputTail(text, lines);
}

/** @brief Events `perf stat -x,` marked `<not supported>`, comma-separated. */
std::string unsupportedEvents(const std::string& csv) {
  std::istringstream in(csv);
  std::string line;
  std::string events;
  while (std::getline(in, line)) {
    if (line.rfind("<not supported>", 0) != 0) {
      continue;
    }
    // <value>,<unit>,<event>,...
    const std::size_t FIRST = line.find(',');
    const std::size_t SECOND = FIRST == std::string::npos ? FIRST : line.find(',', FIRST + 1);
    if (SECOND == std::string::npos) {
      continue;
    }
    const std::size_t THIRD = line.find(',', SECOND + 1);
    events += (events.empty() ? "" : ", ") + line.substr(SECOND + 1, THIRD - SECOND - 1);
  }
  return events;
}

#ifdef __linux__
/** @brief True when this process holds CAP_PERFMON or CAP_SYS_ADMIN. */
bool hasCounterCapability() {
  std::ifstream status("/proc/self/status");
  std::string line;
  while (std::getline(status, line)) {
    if (line.rfind("CapEff:", 0) == 0) {
      const std::uint64_t CAPS = std::strtoull(line.c_str() + 7, nullptr, 16);
      constexpr std::uint64_t SYS_ADMIN = 1ULL << 21;
      constexpr std::uint64_t PERFMON = 1ULL << 38;
      return (CAPS & (SYS_ADMIN | PERFMON)) != 0;
    }
  }
  return false;
}

/** @brief "; kernel.perf_event_paranoid=N limits ..." when it restricts this user, else "". */
std::string paranoidNote(const ReadinessContext& ctx) {
  if (ctx.euid() == 0 || hasCounterCapability()) {
    return {};
  }
  std::ifstream in("/proc/sys/kernel/perf_event_paranoid");
  int paranoid = -1;
  if (!(in >> paranoid) || paranoid < 2) {
    return {};
  }
  return "; kernel.perf_event_paranoid=" + std::to_string(paranoid) +
         " limits this user to user-space events";
}

/** @brief How the wait for perf's answer on its control fifo ended. */
enum class AckWait : std::uint8_t { ACKED, ENDED, TIMED_OUT };

/**
 * @brief A private pair of fifos for perf's `--control`: perf reads commands
 * from the first and answers "ack" on the second, from its main loop once its
 * counters are on. Both are opened here read-write and non-blocking, so no
 * open waits for perf, and the "ping" written at open waits in the fifo until
 * perf reads it. The pair is removed on close(); perf keeps its own
 * descriptors.
 */
class ControlFifos {
public:
  ControlFifos() = default;
  ~ControlFifos() { close(); }
  ControlFifos(const ControlFifos&) = delete;
  ControlFifos& operator=(const ControlFifos&) = delete;
  ControlFifos(ControlFifos&&) = delete;
  ControlFifos& operator=(ControlFifos&&) = delete;

  /** @brief Make the pair and write "ping"; "" on success, else why not. */
  std::string openWithPing() {
    std::error_code ec;
    const std::filesystem::path BASE = std::filesystem::temp_directory_path(ec);
    if (ec) {
      return "no temporary directory: " + ec.message();
    }
    std::string pattern = (BASE / "vernier_perf_XXXXXX").string();
    if (::mkdtemp(pattern.data()) == nullptr) {
      return "cannot create a folder in " + BASE.string() + ": " + std::strerror(errno);
    }
    dir_ = pattern;
    for (const char* name : {"/ctl", "/ack"}) {
      if (::mkfifo((dir_ + name).c_str(), 0600) != 0) {
        return "cannot create " + dir_ + name + ": " + std::strerror(errno);
      }
    }
    ctl_ = ::open((dir_ + "/ctl").c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
    ack_ = ::open((dir_ + "/ack").c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
    if (ctl_ < 0 || ack_ < 0) {
      return "cannot open the fifos in " + dir_ + ": " + std::strerror(errno);
    }
    constexpr char PING[] = "ping\n";
    if (::write(ctl_, PING, sizeof(PING) - 1) != static_cast<ssize_t>(sizeof(PING) - 1)) {
      return "cannot write to " + dir_ + "/ctl: " + std::strerror(errno);
    }
    return {};
  }

  /** @brief perf's `--control` value for the pair. */
  [[nodiscard]] std::string option() const { return "fifo:" + dir_ + "/ctl," + dir_ + "/ack"; }

  /** @brief True once perf's "ack" is in the answer fifo; reads without waiting. */
  bool acked() {
    std::array<char, 64> buf{};
    ssize_t n = 0;
    while ((n = ::read(ack_, buf.data(), buf.size())) > 0) {
      answer_.append(buf.data(), static_cast<std::size_t>(n));
    }
    return answer_.find("ack\n") != std::string::npos;
  }

  /**
   * @brief Wait up to @p ms for perf's "ack", asking @p alive between polls;
   * an answer perf gave before it ended still counts.
   */
  AckWait awaitAck(int ms, const std::function<bool()>& alive) {
    using Clock = std::chrono::steady_clock;
    const auto DEADLINE = Clock::now() + std::chrono::milliseconds(ms);
    while (!acked()) {
      if (!alive()) {
        return acked() ? AckWait::ACKED : AckWait::ENDED;
      }
      const auto LEFT =
          std::chrono::duration_cast<std::chrono::milliseconds>(DEADLINE - Clock::now()).count();
      if (LEFT <= 0) {
        return AckWait::TIMED_OUT;
      }
      pollfd answer{ack_, POLLIN, 0};
      (void)::poll(&answer, 1, static_cast<int>(std::min<std::int64_t>(LEFT, 20)));
    }
    return AckWait::ACKED;
  }

  /** @brief Close and remove the pair; perf's own descriptors stay open. */
  void close() {
    for (int* fd : {&ctl_, &ack_}) {
      if (*fd >= 0) {
        ::close(*fd);
        *fd = -1;
      }
    }
    if (!dir_.empty()) {
      std::error_code ec;
      std::filesystem::remove_all(dir_, ec);
      dir_.clear();
    }
  }

private:
  std::string dir_;
  std::string answer_;
  int ctl_ = -1;
  int ack_ = -1;
};
#endif

} // namespace

PerfMode parsePerfMode(const std::string& profileArgs) { return readPerfWords(profileArgs).mode; }

ReadinessResult checkPerfRequest(const ReadinessRequest& request, const ReadinessContext& ctx) {
#ifdef __linux__
  auto plan = std::make_shared<PerfPlan>();
  plan->mode = parsePerfMode(request.profileArgs);
  // perf stat counts the benchmark's process in the measured window and
  // reports to stderr in its default layout. Text that would make it do
  // more, or report otherwise, is refused before anything runs; text the
  // check cannot read as perf reads it is refused with it.
  const std::vector<std::string> STAT_WORDS =
      plan->mode == PerfMode::STAT ? statWords(request.profileArgs) : std::vector<std::string>{};
  if (const auto REFUSED = refusedStatOption(STAT_WORDS)) {
    return refusedStatText(REFUSED->first, REFUSED->second);
  }
  const auto TOOL = resolveExecutable("perf", ctx);
  if (!TOOL) {
    return readinessResult(ReadinessCause::MISSING, "perf not found on PATH",
                           "Install linux-tools-$(uname -r), the perf that matches the running "
                           "kernel.");
  }
  if (!TOOL->executable) {
    return readinessResult(ReadinessCause::UNUSABLE, TOOL->path + " is not an executable file",
                           "Reinstall linux-tools, or fix PATH so it finds a working perf.");
  }
  plan->perf = TOOL->path;

  // The executable runs: a perf wrapper without the kernel-matched build
  // fails here and is never launched.
  const ProbeResult VERSION = runBoundedProbe({plan->perf, "--version"}, 5000, ctx);
  if (auto unseen = unobservedProbe(plan->perf + " --version", VERSION)) {
    return *unseen;
  }
  if (!VERSION.succeeded()) {
    // Ubuntu's launcher names the kernel it has no perf for in its first line,
    // ahead of eight lines of package advice.
    const std::string TAIL = lineWith(VERSION.output, "perf not found for kernel", 3);
    return readinessResult(ReadinessCause::UNUSABLE,
                           plan->perf + " --version: " + VERSION.describe() +
                               (TAIL.empty() ? std::string{} : ": " + TAIL),
                           "Install linux-tools matching the running kernel: apt install "
                           "linux-tools-$(uname -r).");
  }

  // Effective access, not the sysctl: count this process for 100 ms as this
  // user. Root, CAP_PERFMON and container policy all show up here. The probe
  // also finds whether this perf answers a ping on a --control fifo, which
  // the launch waits for before the measured phase.
  const std::string SELF = std::to_string(static_cast<long>(ctx.self()));
  const std::vector<std::string> PROBE = {plan->perf, "stat", "-x,",       "-e", PERF_STAT_EVENTS,
                                          "-p",       SELF,   "--timeout", "100"};
  ControlFifos control;
  const std::string FIFO_PROBLEM = control.openWithPing();
  std::string noAnswer; // Why the launch cannot wait for perf's answer; "" when it can.
  ProbeResult ACCESS;
  if (FIFO_PROBLEM.empty()) {
    std::vector<std::string> withControl = PROBE;
    withControl.insert(withControl.end(), {"--control", control.option()});
    ACCESS = runBoundedProbe(withControl, 5000, ctx);
    if (!ACCESS.succeeded() &&
        ACCESS.output.find("unknown option `control'") != std::string::npos) {
      noAnswer = plan->perf + " does not take --control";
      ACCESS = runBoundedProbe(PROBE, 5000, ctx);
    } else if (ACCESS.succeeded() && !control.acked()) {
      noAnswer = plan->perf + " did not answer a ping on its --control fifo";
    }
  } else {
    noAnswer = "no --control fifo could be made (" + FIFO_PROBLEM + ")";
    ACCESS = runBoundedProbe(PROBE, 5000, ctx);
  }
  control.close();
  plan->answersPing = noAnswer.empty();
  if (auto unseen = unobservedProbe("perf stat -p " + SELF, ACCESS)) {
    return *unseen;
  }
  if (!ACCESS.succeeded()) {
    if (containsAny(ACCESS.output, {"Access to performance monitoring", "Permission denied",
                                    "Operation not permitted", "No permission"})) {
      return readinessResult(
          ReadinessCause::DENIED,
          "perf stat cannot open the counters as this user: " +
              lineWith(ACCESS.output, "Access to performance monitoring"),
          "Grant CAP_PERFMON to the benchmark, lower kernel.perf_event_paranoid (sudo sysctl -w "
          "kernel.perf_event_paranoid=2), or run as root; vernier does not elevate perf.");
    }
    const std::string TAIL = outputTail(ACCESS.output);
    return readinessResult(ReadinessCause::UNUSABLE,
                           "perf stat -p " + SELF + ": " + ACCESS.describe() +
                               (TAIL.empty() ? std::string{} : ": " + TAIL),
                           "Run the same perf stat by hand to see why.");
  }

  // stat's own text, cleared above, is probed as the run gives it to perf:
  // its words after -p, in the run's layout (the access probe's -x, would
  // make perf refuse -B, which the run takes), as argv through no shell.
  if (!STAT_WORDS.empty()) {
    std::vector<std::string> withText = {plan->perf, "stat", "-e",        PERF_STAT_EVENTS,
                                         "-p",       SELF,   "--timeout", "100"};
    withText.insert(withText.end(), STAT_WORDS.begin(), STAT_WORDS.end());
    const ProbeResult TAKEN = runBoundedProbe(withText, 5000, ctx);
    if (!TAKEN.succeeded()) {
      std::string text;
      for (const std::string& WORD : STAT_WORDS) {
        text += (text.empty() ? "" : " ") + WORD;
      }
      // perf names what it refused in its first line; its usage follows.
      const std::string SAID = outputTail(TAKEN.output.substr(0, TAKEN.output.find('\n')), 1);
      return readinessResult(ReadinessCause::CONFIGURATION,
                             "perf stat refused --profile-args '" + text + "' (" +
                                 TAKEN.describe() + ")" + (SAID.empty() ? "" : ": " + SAID),
                             std::string{"Correct or drop --profile-args: the run appends it to "
                                         "perf stat -e "} +
                                 PERF_STAT_EVENTS + " -p <the benchmark's pid>.");
    }
  }

  const std::string UNSUPPORTED = unsupportedEvents(ACCESS.output);
  const std::string NOTE = paranoidNote(ctx);
  const std::string FIXED_START = "the measured phase starts after a fixed " +
                                  std::to_string(PerfStatProfiler::PERF_START_GRACE_MS) + " ms";
  ReadinessResult result;
  if (plan->mode != PerfMode::STAT) {
    std::string message = std::string{"perf stat counts this process; perf "} +
                          modeName(plan->mode) + " itself is not probed before the run";
    if (plan->mode == PerfMode::MEM) {
      message += ", and " + FIXED_START;
    } else if (!noAnswer.empty()) {
      message += "; " + noAnswer + ", so " + FIXED_START;
    }
    result = readinessResult(ReadinessCause::UNVERIFIED, message + NOTE, "");
  } else if (!UNSUPPORTED.empty() || !noAnswer.empty()) {
    std::string caveats;
    if (!UNSUPPORTED.empty()) {
      caveats = UNSUPPORTED + " <not supported> here; those columns stay empty";
    }
    if (!noAnswer.empty()) {
      caveats += (caveats.empty() ? "" : "; and ") + noAnswer + ", so " + FIXED_START +
                 " instead of once perf is counting";
    }
    result = readinessResult(ReadinessCause::CAVEAT,
                             "perf stat counts this process, but " + caveats + NOTE, "");
  } else {
    result = readinessResult(ReadinessCause::READY,
                             std::string{"perf stat counted "} + PERF_STAT_EVENTS +
                                 " on this process (probe with " + plan->perf + ")" + NOTE,
                             "");
  }
  result.plan = std::move(plan);
  return result;
#else
  (void)request;
  (void)ctx;
  return readinessResult(ReadinessCause::UNSUPPORTED, "perf is Linux-only",
                         "Run on Linux or use a different profiler.");
#endif
}

/* ----------------------------- PerfStatProfiler ----------------------------- */

namespace {

#ifdef __linux__
using detail::shellQuote;
#endif

std::shared_ptr<const PerfPlan> readyPlan(const ReadinessResult& result) {
  if (!result.collectionReady()) {
    return nullptr;
  }
  return std::dynamic_pointer_cast<const PerfPlan>(result.plan);
}

ReadinessResult decideNow(const PerfConfig& cfg) {
  const ReadinessContext CTX = ReadinessContext::capture();
  ReadinessRequest request = readinessRequestFor(cfg, ReadinessScope::RUNTIME, CTX);
  request.backend = "perf";
  return checkPerfRequest(request, CTX);
}

} // namespace

PerfStatProfiler::PerfStatProfiler(const PerfConfig& cfg, std::string testName)
    : cfg_(cfg), testName_(std::move(testName)) {
  // Reported as the registry reports its own decisions; a rejected request
  // leaves no folder behind.
  const ReadinessResult DECISION = decideNow(cfg_);
  if (!ProfilerRegistry::instance().reportDecision("perf", DECISION)) {
    return;
  }
  plan_ = readyPlan(DECISION);
  if (!plan_) {
    return;
  }
#ifdef __linux__
  artifactDir_ =
      profiler_env::resolveArtifactDir(cfg_.profileTool, cfg_.artifactRoot, testName_, "perf");
#endif
}

PerfStatProfiler::PerfStatProfiler(const PerfConfig& cfg, std::string testName,
                                   std::shared_ptr<const PerfPlan> plan)
    : cfg_(cfg), testName_(std::move(testName)), plan_(std::move(plan)) {
#ifdef __linux__
  if (plan_) {
    artifactDir_ =
        profiler_env::resolveArtifactDir(cfg_.profileTool, cfg_.artifactRoot, testName_, "perf");
  }
#endif
}

namespace {

#ifdef __linux__
/** @brief How a process ended, from its wait status. */
std::string waitStatusText(int status) {
  if (WIFEXITED(status)) {
    return "exit status " + std::to_string(WEXITSTATUS(status));
  }
  if (WIFSIGNALED(status)) {
    return "signal " + std::to_string(WTERMSIG(status));
  }
  return "an unknown end";
}

/**
 * @brief How perf ended, as a report says it: its wait status when this
 * process read it; otherwise that its end could not be observed, and why. A
 * status not read is never an exit.
 */
std::string endText(int status, bool statusObtained, StatusLoss loss) {
  if (statusObtained) {
    return waitStatusText(status);
  }
  return "an end this process could not observe: " +
         (loss == StatusLoss::NONE ? std::string{"its exit status was not read"}
                                   : describeStatusLoss(loss));
}

/** @brief The remedy for a report on perf's end: how to let it be read, when it was not. */
std::string endRemedy(bool statusObtained) {
  return statusObtained ? std::string{} : std::string{CHILD_STATUS_REMEDY};
}

/** @brief The whole text of @p path, or "" when it cannot be read. */
std::string readText(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  std::ostringstream text;
  text << in.rdbuf();
  return text.str();
}

/** @brief The end of perf's own output in @p path, for a report. */
std::string perfSaid(const std::string& path) {
  const std::string TAIL = outputTail(readText(path));
  return TAIL.empty() ? std::string{"perf wrote nothing to "} + path : "perf: " + TAIL;
}

/**
 * @brief True when @p status is how perf ends once SIGINT has made it write
 * its report: by SIGINT itself, which perf raises again after writing, or
 * with exit status 130 (128 + SIGINT) or 0.
 */
bool endedAsAfterSigint(int status) {
  if (WIFSIGNALED(status)) {
    return WTERMSIG(status) == SIGINT;
  }
  return WIFEXITED(status) && (WEXITSTATUS(status) == 0 || WEXITSTATUS(status) == 128 + SIGINT);
}

/** @brief The little-endian unsigned integer of @p width bytes at @p at. */
std::uint64_t littleEndian(const unsigned char* at, std::size_t width) {
  std::uint64_t value = 0;
  for (std::size_t i = width; i > 0; --i) {
    value = (value << 8U) | at[i - 1];
  }
  return value;
}

/**
 * @brief True when each record in the next @p size bytes of @p in was read and
 * is one that carries no sample, the last ending at @p size. A record starts
 * with a 32-bit type and, at byte 6, a 16-bit size that counts the whole
 * record. The types that carry none are the kernel's but the sample (9), lost
 * events (2, 13) and AUX area data (11), and perf's own but tracing data
 * (66), AUX trace data (71) and compressed records (81); any other type may
 * carry samples or trace data this does not read.
 */
bool recordsCarryNoSample(std::istream& in, std::uint64_t size) {
  const auto CARRIES_NO_SAMPLE = [](std::uint64_t type) {
    return (type >= 1 && type <= 21 && type != 2 && type != 9 && type != 11 && type != 13) ||
           (type >= 64 && type <= 82 && type != 66 && type != 71 && type != 81);
  };
  constexpr std::size_t RECORD_HEADER = 8;
  for (std::uint64_t read = 0; read < size;) {
    std::array<unsigned char, RECORD_HEADER> record{};
    if (size - read < RECORD_HEADER ||
        !in.read(reinterpret_cast<char*>(record.data()), record.size())) {
      return false;
    }
    const std::uint64_t BYTES = littleEndian(record.data() + 6, 2);
    if (!CARRIES_NO_SAMPLE(littleEndian(record.data(), 4)) || BYTES < RECORD_HEADER ||
        BYTES > size - read) {
      return false;
    }
    in.ignore(static_cast<std::streamsize>(BYTES - RECORD_HEADER));
    if (in.gcount() != static_cast<std::streamsize>(BYTES - RECORD_HEADER)) {
      return false;
    }
    read += BYTES;
  }
  return true;
}

/**
 * @brief True when the @p length bytes at @p offset lie within @p fileSize
 * bytes. No sum is formed, so none can wrap.
 */
bool fitsWithin(std::uint64_t offset, std::uint64_t length, std::uint64_t fileSize) {
  return offset <= fileSize && length <= fileSize - offset;
}

/**
 * @brief A perf data file's header as read: where its data section lies, its
 * feature bits 0 to 63, and the size of the file it was read from.
 */
struct DataHeader {
  std::uint64_t dataOffset = 0;
  std::uint64_t dataSize = 0;
  std::uint64_t features = 0;
  std::uint64_t fileSize = 0;
};

/**
 * @brief The header @p in starts with, as perf writes it on a little-endian
 * machine, read from a file of @p fileSize bytes: "PERFILE2", the header's own
 * size at byte 8, the data section's offset and size at bytes 40 and 48, the
 * feature bits from byte 72. nullopt when it is no such header, or when the
 * header it declares (at least the 104 bytes perf writes) or its data section
 * does not lie within the file, or the data section starts inside the header.
 */
std::optional<DataHeader> readDataHeader(std::istream& in, std::uint64_t fileSize) {
  constexpr std::uint64_t HEADER_BYTES = 104;
  std::array<unsigned char, 80> header{};
  if (fileSize < HEADER_BYTES || !in.read(reinterpret_cast<char*>(header.data()), header.size()) ||
      std::memcmp(header.data(), "PERFILE2", 8) != 0) {
    return std::nullopt;
  }
  const std::uint64_t DECLARED = littleEndian(header.data() + 8, 8);
  const DataHeader READ{littleEndian(header.data() + 40, 8), littleEndian(header.data() + 48, 8),
                        littleEndian(header.data() + 72, 8), fileSize};
  if (DECLARED < HEADER_BYTES || DECLARED > fileSize || READ.dataOffset < DECLARED ||
      !fitsWithin(READ.dataOffset, READ.dataSize, fileSize)) {
    return std::nullopt;
  }
  return READ;
}

/** @brief True when the data section @p header gives holds no sample (recordsCarryNoSample()). */
bool dataSectionCarriesNoSample(std::istream& in, const DataHeader& header) {
  return static_cast<bool>(in.seekg(static_cast<std::streamoff>(header.dataOffset))) &&
         recordsCarryNoSample(in, header.dataSize);
}

/**
 * @brief The version of the directory format the header file's DIR_FORMAT
 * feature (bit 24) records, or nullopt without one. The feature sections'
 * table follows the data section: one 16-byte offset and size per feature bit
 * set, in bit order. The table's entry and the section it names must lie
 * within the file; the data section's end, where the table starts, already
 * does (readDataHeader()), so the table's position is formed without a wrap.
 */
std::optional<std::uint64_t> directoryFormat(std::istream& in, const DataHeader& header) {
  constexpr unsigned DIR_FORMAT = 24;
  constexpr std::uint64_t ENTRY_BYTES = 16;
  if (((header.features >> DIR_FORMAT) & 1U) == 0) {
    return std::nullopt;
  }
  const auto BEFORE = static_cast<std::uint64_t>(
      std::popcount(header.features & ((std::uint64_t{1} << DIR_FORMAT) - 1)));
  const std::uint64_t TABLE = header.dataOffset + header.dataSize;
  std::array<unsigned char, ENTRY_BYTES> entry{};
  std::array<unsigned char, 8> version{};
  if (!fitsWithin(TABLE, ENTRY_BYTES * (BEFORE + 1), header.fileSize) ||
      !in.seekg(static_cast<std::streamoff>(TABLE + ENTRY_BYTES * BEFORE)) ||
      !in.read(reinterpret_cast<char*>(entry.data()), entry.size())) {
    return std::nullopt;
  }
  const std::uint64_t SECTION = littleEndian(entry.data(), 8);
  const std::uint64_t SECTION_BYTES = littleEndian(entry.data() + 8, 8);
  if (SECTION_BYTES < version.size() || !fitsWithin(SECTION, SECTION_BYTES, header.fileSize) ||
      !in.seekg(static_cast<std::streamoff>(SECTION)) ||
      !in.read(reinterpret_cast<char*>(version.data()), version.size())) {
    return std::nullopt;
  }
  return littleEndian(version.data(), 8);
}

/**
 * @brief holdsNoSample() for the directory perf record --threads writes
 * (directory format 1): the header file "data", whose data section holds what
 * perf synthesized, and one stream of records per CPU, "data.<n>", with no
 * header of its own. False when the header file records another format or
 * none, or the directory holds anything else.
 */
bool directoryHoldsNoSample(const std::string& dir) {
  std::error_code ec;
  const std::uint64_t HEADER_FILE_BYTES = std::filesystem::file_size(dir + "/data", ec);
  if (ec) {
    return false;
  }
  std::ifstream headerFile(dir + "/data", std::ios::binary);
  const std::optional<DataHeader> HEADER = readDataHeader(headerFile, HEADER_FILE_BYTES);
  if (!HEADER || directoryFormat(headerFile, *HEADER) != 1 ||
      !dataSectionCarriesNoSample(headerFile, *HEADER)) {
    return false;
  }
  for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
    const std::string NAME = it->path().filename().string();
    if (NAME == "data") {
      continue;
    }
    const bool STREAM = NAME.size() > 5 && NAME.compare(0, 5, "data.") == 0 &&
                        NAME.find_first_not_of("0123456789", 5) == std::string::npos;
    std::error_code sizeError;
    const auto SIZE = it->file_size(sizeError);
    std::ifstream stream(it->path(), std::ios::binary);
    if (!STREAM || !it->is_regular_file(sizeError) || sizeError ||
        !recordsCarryNoSample(stream, SIZE)) {
      return false;
    }
  }
  return !ec;
}

/**
 * @brief True when the perf data at @p path, a file or the directory perf
 * record --threads writes, is shown to hold no sample: each of its records
 * was read, and none is a sample or a record that can carry samples.
 *
 * False when it is not what perf writes on a little-endian machine, its
 * header, data section or a feature section read does not lie within the file
 * (readDataHeader(), directoryFormat()), a record does not fit where it lies,
 * or a record may carry samples or trace data this does not read
 * (recordsCarryNoSample()). perf's "Captured and wrote"
 * line is no substitute: it counts the samples only when perf has read them
 * back for build ids and the record traces no AUX area, so perf record -B or
 * --buildid-all omit the count from a file that holds samples.
 */
bool holdsNoSample(const std::string& path) {
  std::error_code ec;
  if (std::filesystem::is_directory(path, ec)) {
    return directoryHoldsNoSample(path);
  }
  const std::uint64_t FILE_BYTES = std::filesystem::file_size(path, ec);
  if (ec) {
    return false;
  }
  std::ifstream in(path, std::ios::binary);
  const std::optional<DataHeader> HEADER = readDataHeader(in, FILE_BYTES);
  return HEADER && dataSectionCarriesNoSample(in, *HEADER);
}
#endif

} // namespace

void PerfStatProfiler::fail(ReadinessCause cause, const std::string& detail, ReadinessStage stage,
                            const std::string& remedy) const {
  ProfilerRegistry::instance().reportFailure("perf", testName_,
                                             readinessResult(cause, detail, remedy, stage));
}

void PerfStatProfiler::beforeMeasure() {
#ifdef __linux__
  if (!plan_) {
    return;
  }

  // The executable the check ran, by its absolute path, as one shell word
  // whatever it contains. --profile-args stays shell text on purpose.
  const std::string PERF = shellQuote(plan_->perf);
  pid_t targetPid = ::getpid();
  const PerfWords WORDS = readPerfWords(cfg_.profileArgs);
  std::string cmd;
  std::string errPath;

  if (plan_->mode == PerfMode::MEM) {
    // perf mem -- memory-access profiling. Captures load/store latency
    // distribution; useful for finding L1/L2/LLC stalls.
    dataPath_ = artifactDir_ + "/perf.mem.data";
    errPath_ = artifactDir_ + "/mem.err.txt";
    cmd = PERF + " mem record" + WORDS.rest + " -p " + std::to_string(targetPid) + " -o " +
          shellQuote(dataPath_);
    errPath = errPath_;
  } else if (plan_->mode == PerfMode::C2C) {
    // perf c2c -- cache-line contention profiling. Surfaces false sharing
    // by attributing HITM events to the source line of the contended write.
    dataPath_ = artifactDir_ + "/perf.c2c.data";
    errPath_ = artifactDir_ + "/c2c.err.txt";
    cmd = PERF + " c2c record" + WORDS.rest + " -p " + std::to_string(targetPid) + " -o " +
          shellQuote(dataPath_);
    errPath = errPath_;
  } else if (plan_->mode == PerfMode::RECORD) {
    // perf record mode
    dataPath_ = artifactDir_ + "/perf.data";
    errPath_ = artifactDir_ + "/record.err.txt";
    // Build: perf record <the text after the mode word> -p PID
    cmd = PERF + " record" + WORDS.rest + " -p " + std::to_string(targetPid) + " -o " +
          shellQuote(dataPath_);
    errPath = errPath_;
  } else {
    // perf stat mode (default); perf stat writes its counts to stderr.
    statPath_ = artifactDir_ + "/stat.txt";
    cmd = PERF + " stat -e " + PERF_STAT_EVENTS + " -p " + std::to_string(targetPid);
    if (!WORDS.rest.empty()) {
      cmd += " " + WORDS.rest;
    }
    errPath = statPath_;
  }

  // With a perf that answers on --control, the measured phase starts once
  // perf has answered the ping, which it does after its counters are on; a
  // perf that cannot answer, and perf mem, get a fixed grace instead.
  const bool HANDSHAKE = plan_->answersPing && plan_->mode != PerfMode::MEM;
  ControlFifos control;
  if (HANDSHAKE) {
    const std::string PROBLEM = control.openWithPing();
    if (!PROBLEM.empty()) {
      fail(ReadinessCause::UNUSABLE, "perf's --control fifos could not be made: " + PROBLEM,
           ReadinessStage::COLLECTION);
      return;
    }
    cmd += " --control " + shellQuote(control.option());
  }

  // `exec` makes perf this process's own child, so the stop can wait for it.
  HelperStopPolicy policy;
  policy.interruptWaitMs = PERF_WRITE_WAIT_MS;
  helper_ = OwnedHelper(policy);
  const HelperStart START = helper_.start({"/bin/sh", "-c", "exec " + cmd}, "", errPath,
                                          HANDSHAKE ? 0 : PERF_START_GRACE_MS);
  if (!START.started) {
    fail(ReadinessCause::UNUSABLE, "perf could not be started: " + START.errorTail,
         ReadinessStage::COLLECTION);
    return;
  }
  if (START.exitedEarly) {
    fail(ReadinessCause::UNUSABLE,
         "perf ended (" + endText(START.waitStatus, START.statusObtained, START.statusLoss) +
             ") before the measured phase: " + perfSaid(errPath),
         ReadinessStage::COLLECTION, endRemedy(START.statusObtained));
    return;
  }
  if (HANDSHAKE) {
    const AckWait WAIT = control.awaitAck(PERF_ACK_WAIT_MS, [this] { return helper_.running(); });
    control.close();
    if (WAIT == AckWait::ENDED) {
      const HelperStopResult GONE = helper_.stop();
      fail(ReadinessCause::UNUSABLE,
           "perf ended (" + endText(GONE.waitStatus, GONE.statusObtained, GONE.statusLoss) +
               ") before the measured phase: " + perfSaid(errPath),
           ReadinessStage::COLLECTION, endRemedy(GONE.statusObtained));
      return;
    }
    if (WAIT == AckWait::TIMED_OUT) {
      (void)helper_.stop();
      fail(ReadinessCause::UNUSABLE,
           "perf did not answer on its --control fifo within " +
               std::to_string(PERF_ACK_WAIT_MS / 1000) +
               " s, so it was not known to be counting; it was stopped, and this case is not "
               "profiled",
           ReadinessStage::COLLECTION);
      return;
    }
  }
  started_ = true;
#endif
}

void PerfStatProfiler::afterMeasure(const Stats& /*s*/) {
#ifdef __linux__
  if (!started_) {
    return;
  }
  started_ = false;
  const std::string OUTPUT = statPath_.empty() ? errPath_ : statPath_;
  const HelperStopResult STOP = helper_.stop();
  if (!STOP.wasRunning) {
    fail(ReadinessCause::UNUSABLE,
         "perf ended (" + endText(STOP.waitStatus, STOP.statusObtained, STOP.statusLoss) +
             ") during the measured phase, so its output covers part of it at most: " +
             perfSaid(OUTPUT),
         ReadinessStage::COMPLETION, endRemedy(STOP.statusObtained));
    return;
  }
  if (STOP.stillAlive) {
    fail(ReadinessCause::UNUSABLE,
         "perf did not end after SIGINT, SIGTERM and SIGKILL; its output is not final",
         ReadinessStage::COMPLETION);
    return;
  }
  if (STOP.stoppedBy != SIGINT) {
    fail(ReadinessCause::UNUSABLE,
         std::string{"perf did not finish writing within "} +
             std::to_string(PERF_WRITE_WAIT_MS / 1000) + " s of SIGINT and was stopped by " +
             (STOP.stoppedBy == SIGTERM ? "SIGTERM" : "SIGKILL") +
             ", so its output may be incomplete",
         ReadinessStage::COMPLETION);
    return;
  }
  if (!STOP.statusObtained) {
    // Gone without a status this process could read: nothing shows that it
    // ended as a perf that has written its report ends.
    fail(ReadinessCause::UNUSABLE,
         "perf ended (" + endText(STOP.waitStatus, false, STOP.statusLoss) +
             ") after SIGINT, so nothing shows that it wrote its report, and its output does not "
             "count: " +
             perfSaid(OUTPUT),
         ReadinessStage::COMPLETION, CHILD_STATUS_REMEDY);
    return;
  }
  if (!endedAsAfterSigint(STOP.waitStatus)) {
    fail(ReadinessCause::UNUSABLE,
         "perf ended (" + waitStatusText(STOP.waitStatus) +
             ") after SIGINT, not as a perf that has written its report ends (by SIGINT, or exit "
             "status 130 or 0), so its output does not count: " +
             perfSaid(OUTPUT),
         ReadinessStage::COMPLETION);
    return;
  }
  checkOutput();
#endif
}

void PerfStatProfiler::abortMeasure() noexcept {
#ifdef __linux__
  if (!started_) {
    return;
  }
  started_ = false;
  try {
    // Stopped as afterMeasure() stops it, and judged by nothing: what perf
    // wrote covers part of a window that did not complete, so it is set
    // aside under a name of its own instead of left as the case's output.
    const HelperStopResult STOP = helper_.stop();
    const std::filesystem::path OUTPUT{statPath_.empty() ? dataPath_ : statPath_};
    const std::filesystem::path ASIDE =
        OUTPUT.parent_path() / (OUTPUT.stem().string() + ".aborted" + OUTPUT.extension().string());
    std::error_code ec;
    // What an earlier window set aside under that name is replaced, as a
    // rename replaces a file; a directory (perf record --threads) cannot be
    // renamed over another, so the earlier one goes first.
    if (std::filesystem::exists(OUTPUT, ec)) {
      std::filesystem::remove_all(ASIDE, ec);
    }
    ec.clear();
    std::filesystem::rename(OUTPUT, ASIDE, ec);
    const std::string ENDED =
        STOP.stillAlive ? "perf did not end on SIGINT, SIGTERM or SIGKILL" : "perf was stopped";
    const std::string LEFT =
        ec == std::errc::no_such_file_or_directory
            ? "it left no output"
            : (ec ? "its output " + OUTPUT.string() + " could not be set aside: " + ec.message()
                  : "its output was set aside as " + ASIDE.string());
    std::fprintf(stderr, "[perf] the measured window ended by an exception: %s; %s\n",
                 ENDED.c_str(), LEFT.c_str());
  } catch (...) {
    // Called while an exception is on its way to the caller: nothing here
    // may replace it.
  }
#endif
}

void PerfStatProfiler::checkOutput() const {
#ifdef __linux__
  if (!statPath_.empty()) {
    // Usable means at least one event counted (a zero count is one). A
    // heading or an error message is no count, an event marked unavailable
    // is named as such, and an error perf adds after its counts fails them.
    const perf_stat::StatReport REPORT = perf_stat::readStatReport(readText(statPath_));
    if (REPORT.counted == 0 && REPORT.unavailable.empty()) {
      fail(ReadinessCause::UNUSABLE, statPath_ + " holds no counts: " + perfSaid(statPath_),
           ReadinessStage::COMPLETION);
    } else if (REPORT.counted == 0) {
      std::string events;
      for (const std::string& EVENT : REPORT.unavailable) {
        events += (events.empty() ? "" : ", ") + EVENT;
      }
      fail(ReadinessCause::UNSUPPORTED,
           statPath_ + " holds no count: perf counted none of its events here (" + events + ")",
           ReadinessStage::COMPLETION);
    } else if (REPORT.error) {
      fail(ReadinessCause::UNUSABLE,
           statPath_ +
               " holds an error from perf after its counts, which therefore do not "
               "count: " +
               perfSaid(statPath_),
           ReadinessStage::COMPLETION);
    }
    return;
  }
  std::error_code ec;
  if (std::filesystem::is_directory(dataPath_, ec)) {
    // perf record --threads writes its capture as a directory: a header file
    // and one stream of records per CPU, which perf reads back with -i.
    const std::string HEADER = dataPath_ + "/data";
    const auto SIZE = std::filesystem::file_size(HEADER, ec);
    if (ec || SIZE == 0) {
      fail(ReadinessCause::MISSING,
           dataPath_ +
               " is a directory, as perf record --threads writes its capture, but its "
               "header file " +
               HEADER + (ec ? " was not written: " : " is empty: ") + perfSaid(errPath_),
           ReadinessStage::COMPLETION);
      return;
    }
  } else {
    const auto SIZE = std::filesystem::file_size(dataPath_, ec);
    if (ec || SIZE == 0) {
      fail(ReadinessCause::MISSING,
           dataPath_ + (ec ? " was not written: " : " is empty: ") + perfSaid(errPath_),
           ReadinessStage::COMPLETION);
      return;
    }
  }
  // perf record, mem and c2c confirm the finished file on their stderr.
  if (readText(errPath_).find("Captured and wrote") == std::string::npos) {
    fail(ReadinessCause::UNUSABLE,
         dataPath_ + " was not confirmed written (no \"Captured and wrote\" in " + errPath_ +
             "): " + perfSaid(errPath_),
         ReadinessStage::COMPLETION);
    return;
  }
  // A complete capture that holds no sample is no failure: perf's report of
  // it is empty, and the line says why and what to change.
  if (holdsNoSample(dataPath_)) {
    std::fprintf(stderr,
                 "[perf] caveat: %s holds no sample: perf confirmed it written, and none of its "
                 "records is a sample. A measured window that runs on the CPU for less than "
                 "perf's sampling period records none: lengthen it (--target-time 250ms sizes "
                 "its cycles)%s.\n",
                 dataPath_.c_str(),
                 plan_->mode == PerfMode::RECORD ? ", or sample more often (-F in --profile-args)"
                                                 : "");
  }
#endif
}

// Factory implementation
std::unique_ptr<Profiler> makePerfProfiler(const PerfConfig& cfg, const std::string& testName) {
  const ReadinessResult DECISION = decideNow(cfg);
  auto plan =
      ProfilerRegistry::instance().reportDecision("perf", DECISION) ? readyPlan(DECISION) : nullptr;
  if (!plan) {
    return nullptr;
  }
  return std::make_unique<PerfStatProfiler>(cfg, testName, std::move(plan));
}

namespace {

std::unique_ptr<Profiler> makePlannedPerfProfiler(const PerfConfig& cfg,
                                                  const std::string& testName,
                                                  const ReadinessResult& result) {
  auto plan = readyPlan(result);
  if (!plan) {
    return nullptr;
  }
  return std::make_unique<PerfStatProfiler>(cfg, testName, std::move(plan));
}

} // namespace

} // namespace bench
} // namespace vernier

VERNIER_REGISTER_READINESS_BACKEND("perf", ::vernier::bench::checkPerfRequest,
                                   ::vernier::bench::makePlannedPerfProfiler,
                                   "Install linux-tools-$(uname -r) or run outside Docker.")
