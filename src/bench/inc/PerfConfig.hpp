#ifndef VERNIER_PERFCONFIG_HPP
#define VERNIER_PERFCONFIG_HPP
/**
 * @file PerfConfig.hpp
 * @brief Common tunables for microbenchmarks and a flag parser that preserves gtest args.
 */

#include <charconv> // std::from_chars
#include <cmath>    // std::isfinite
#include <cstdio>   // std::fprintf
#include <cstdlib>  // std::strtod, std::exit
#include <cstring>  // std::strstr
#include <filesystem>
#include <fstream> // profile-check file reads
#include <limits>  // std::numeric_limits
#include <optional>
#include <system_error> // std::errc
#include <string>
#include <string_view>
#include <vector>

#include "src/bench/inc/ProfilerEnv.hpp"      // isInContainer for CSV path warning
#include "src/bench/inc/ProfilerRegistry.hpp" // backend doctor in --profile-check

namespace vernier {
namespace bench {

/* ----------------------------- PerfConfig ----------------------------- */

/** @brief Common benchmark configuration values (CLI-overridable). */
struct PerfConfig {
  int cycles = 10000;               ///< Operations per repeat
  int repeats = 10;                 ///< Samples collected
  int warmup = 1;                   ///< Warmup repeats (0 = auto-scale: <1k->5, <10k->3, >=10k->1)
  int threads = 1;                  ///< Worker threads
  int msgBytes = 64;                ///< Payload size (bytes) when relevant
  bool console = false;             ///< Echo to console (when relevant)
  bool nonBlocking = false;         ///< Non-blocking mode (when relevant)
  std::string minLevel = "INFO";    ///< DEBUG|INFO|WARNING|ERROR|FATAL
  std::optional<std::string> csv{}; ///< Optional CSV output path

  // ---- Profiling / artifact knobs (default off) ----
  std::string profileTool;             ///< "" or a registered backend (bench doctor lists the 15)
  std::string profileArgs;             ///< The backend's arguments; each backend reads its own
  std::vector<std::string> bpfScripts; ///< bpftrace scripts (--bpf): names or paths
  std::string artifactRoot;            ///< Optional root for artifacts (default chosen by runner)
  int profileFrequency = 0;            ///< gperf CPU sampling rate asked for, Hz; 0: none asked
  bool profileAnalyze = false;         ///< Auto-run analysis after profiling (e.g., pprof top-10)

  // Per-test watchdog under --profile: aborts a measured loop whose wall time
  // exceeds this many seconds, so a drain-loop or blocking-recv test under
  // profiler overhead fails loudly instead of hanging CI. -1 (any negative
  // value) is "not given": parsing sets 300 when profileTool is non-empty.
  // 0 turns the watchdog off; N > 0 is N seconds. Set with
  // --profile-test-timeout N; never armed without --profile.
  int profileTestTimeoutSecs = -1;

  // ---- Quick mode (lighter defaults for fast iteration) ----
  bool quickMode = false; ///< Apply reduced cycles/repeats for development iteration

  // ---- Append-only tail ----
  // libbench reads and copies this struct, so its layout is part of the shared
  // library's ABI. Members above this line sit where the 1.0.3 library expects
  // them; new members go at the very end, never between existing ones, and
  // every change to the members, an append included, raises BENCH_ABI_VERSION
  // (PerfAbi.hpp). PerfAbi_uTest.cpp pins the layout of the current version.
  int targetTimeUs = 0; ///< >0: auto-size cycles so one repeat spans ~this wall time
};

/* --------------------------------- API --------------------------------- */

/**
 * @brief A whole number from @p min to @p max as the count flags read it:
 * ASCII digits only, at least one; leading zeros are digits.
 *
 * Anything else (a sign, a space, a unit, a fraction, an empty text) is
 * std::nullopt, and so is a number outside the range, one too large for an
 * int included.
 */
inline std::optional<int> parseWholeNumber(std::string_view text, int min, int max) {
  for (const char CH : text) {
    if (CH < '0' || CH > '9') {
      return std::nullopt;
    }
  }
  // Digits alone: from_chars reads them all, or fails on an empty text or on
  // one past an int.
  int value = 0;
  if (std::from_chars(text.data(), text.data() + text.size(), value).ec != std::errc{} ||
      value < min || value > max) {
    return std::nullopt;
  }
  return value;
}

/**
 * @brief A number of 0 or more as the duration and speedup flags read it:
 * ASCII digits with at most one '.', at least one digit.
 *
 * Anything else (a sign, a space, an exponent, hexadecimal, `inf`, `nan`, an
 * empty text) is std::nullopt, and so is a number too large for a finite
 * double. The text is checked before it is converted.
 */
inline std::optional<double> parseDecimal(std::string_view text) {
  bool digit = false;
  bool point = false;
  for (const char CH : text) {
    if (CH >= '0' && CH <= '9') {
      digit = true;
    } else if (CH == '.' && !point) {
      point = true;
    } else {
      return std::nullopt;
    }
  }
  if (!digit) {
    return std::nullopt;
  }
  const std::string DIGITS(text);
  const double VALUE = std::strtod(DIGITS.c_str(), nullptr);
  if (!std::isfinite(VALUE)) {
    return std::nullopt;
  }
  return VALUE;
}

/**
 * @brief Parse a duration string to microseconds: "500us", "250ms", "2s",
 * or a bare number (interpreted as milliseconds), the number read as
 * parseDecimal() reads it. Returns -1 when the text is no duration: not such
 * a number, 0, or more microseconds than a long long holds (checked before it
 * converts). A duration under a microsecond is 0.
 */
inline long long parseDurationUs(const std::string& text) {
  std::size_t suffixAt = text.size();
  long long scale = 1000; // bare number: milliseconds
  if (text.size() > 2 && text.compare(text.size() - 2, 2, "us") == 0) {
    suffixAt = text.size() - 2;
    scale = 1;
  } else if (text.size() > 2 && text.compare(text.size() - 2, 2, "ms") == 0) {
    suffixAt = text.size() - 2;
    scale = 1000;
  } else if (text.size() > 1 && text.back() == 's') {
    suffixAt = text.size() - 1;
    scale = 1000000;
  }
  const std::optional<double> VALUE = parseDecimal(std::string_view(text).substr(0, suffixAt));
  if (!VALUE) {
    return -1;
  }
  const double US = *VALUE * static_cast<double>(scale);
  // 2^63, the first value past a long long, is exact as a double.
  if (US <= 0.0 || US >= static_cast<double>(std::numeric_limits<long long>::max())) {
    return -1;
  }
  return static_cast<long long>(US);
}

/// The longest --target-time a repeat may be sized for: 2000 s.
inline constexpr long long MAX_TARGET_TIME_US = 2000000000LL;

/// The most samples a second gperftools takes; it clamps a higher rate to this.
inline constexpr int GPERF_MAX_SAMPLING_HZ = 4000;

/// The environment variable gperftools reads its CPU sampling rate from, once,
/// as the process starts: what a --profile-frequency request is applied through.
inline constexpr const char* SAMPLING_RATE_VARIABLE = "CPUPROFILE_FREQUENCY";

/**
 * @brief A sampling rate as --profile-frequency and CPUPROFILE_FREQUENCY are
 * read: ASCII digits only, a whole number of Hz from 1 to
 * GPERF_MAX_SAMPLING_HZ; leading zeros are digits.
 *
 * Anything else (a sign, a space, a unit, a fraction, 0, a larger number) is
 * std::nullopt. gperftools itself reads such text its own way (as its default
 * rate, as its maximum, or as the digits it finds) without saying which rate
 * it took, which is why it is refused rather than passed on.
 */
inline std::optional<int> parseProfileFrequency(std::string_view text) {
  return parseWholeNumber(text, 1, GPERF_MAX_SAMPLING_HZ);
}

inline void runProfileCheck();
inline void runProfileCheckJson();
inline void runProfileCheck(const PerfConfig& cfg);
inline void runProfileCheckJson(const PerfConfig& cfg);

namespace detail {

/**
 * @brief True for a `--option` that no parser in the process will consume.
 *
 * parsePerfFlags() forwards what it does not recognize. GoogleTest takes its
 * own options from that remainder, and GPU binaries run parseGpuFlags() over
 * it next, so both families are expected there. Anything else that looks
 * like a long option is most likely a typo or an option this build predates.
 */
inline bool isUnclaimedOption(std::string_view arg) {
  if (arg.size() <= 2 || arg.substr(0, 2) != "--") {
    return false;
  }
  if (arg.substr(0, 8) == "--gtest_" || arg == "--help") {
    return false;
  }
  constexpr std::string_view GPU_PARSER_OPTIONS[] = {"--gpu-warmup", "--gpu-device", "--gpu-memory",
                                                     "--min-speedup", "--capture-um"};
  for (const std::string_view OPTION : GPU_PARSER_OPTIONS) {
    if (arg == OPTION) {
      return false;
    }
  }
  return true;
}

/**
 * @brief Whether a `--csv` path earns the container warning: inside a
 * container (@p inContainer), a file outside the mounted workspace, the
 * directory `/home` or `/workspace` and what is below it, stays in the
 * container's filesystem and goes with it. A relative @p path is resolved
 * against @p workingDir, and the path is normalised (`.` and `..` folded, no
 * link followed) before its leading directory is judged, so a sibling such
 * as `/workspace-old` is outside.
 */
inline bool warnsOfContainerCsv(bool inContainer, std::string_view path,
                                std::string_view workingDir) {
  if (!inContainer) {
    return false;
  }
  const std::string WHERE =
      (std::filesystem::path(workingDir) / std::filesystem::path(path)).lexically_normal().string();
  const auto IN = [&WHERE](std::string_view dir) {
    return WHERE.compare(0, dir.size(), dir) == 0 &&
           (WHERE.size() == dir.size() || WHERE[dir.size()] == '/');
  };
  return !IN("/home") && !IN("/workspace");
}

/**
 * @brief Refuse a numeric flag's value, as every numeric flag refuses one:
 * one stderr line, "<flag>: '<value>' is not <what the flag takes>", then
 * exit status 2.
 */
[[noreturn]] inline void refuseFlagValue(std::string_view flag, std::string_view value,
                                         const std::string& takes) {
  std::fprintf(stderr, "%.*s: '%.*s' is not %s\n", static_cast<int>(flag.size()), flag.data(),
               static_cast<int>(value.size()), value.data(), takes.c_str());
  std::exit(2);
}

/**
 * @brief @p value of the count flag @p flag, a whole number from @p min to
 * INT_MAX (parseWholeNumber()); anything else is refused (refuseFlagValue()),
 * with @p note after the range.
 */
inline int countFlagValue(std::string_view flag, std::string_view value, int min,
                          const char* note = "") {
  constexpr int MAX = std::numeric_limits<int>::max();
  const std::optional<int> COUNT = parseWholeNumber(value, min, MAX);
  if (!COUNT) {
    refuseFlagValue(flag, value,
                    "a whole number from " + std::to_string(min) + " to " + std::to_string(MAX) +
                        note);
  }
  return *COUNT;
}

} // namespace detail

/**
 * @brief Parse perf flags, leaving unknown args for gtest. Mutates argc/argv.
 *
 * An unrecognized `--option` is still forwarded, with one stderr line naming
 * it, so a mistyped flag or a binary older than the flag does not run on
 * defaults in silence. GoogleTest's and the GPU parser's options are exempt.
 * `--bpf-scripts DIR` sets PERF_BPF_SCRIPTS in this process's environment,
 * where the bpftrace check reads the scripts directory.
 *
 * Recognized flags:
 *   --cycles N         --repeats N        --warmup N (0 = auto-scale)
 *   --threads N        --msg-bytes N      --console
 *   --nonblocking      --min-level STR    --csv PATH
 *   --profile TOOL     --profile-args STR --bpf LIST(,...) --artifact-root PATH
 *   --bpf-scripts DIR  (bpftrace scripts directory; sets PERF_BPF_SCRIPTS)
 *   --profile-frequency N  (gperf CPU sampling rate, a whole number of Hz from 1 to
 *                       4000; bench run sets it before the process starts; run
 *                       directly, start the process with CPUPROFILE_FREQUENCY=N)
 *   --profile-analyze      (auto-run analysis after profiling)
 *   --profile-test-timeout N  (watchdog seconds per measured loop under --profile;
 *                       300 when omitted, 0 off; N must be a whole number from 0)
 *   --quick            (applies lighter defaults for fast iteration)
 *   --profile-check / --profile-check-json
 *                      (print the doctor, with a row for the --profile request
 *                       the other flags state, and exit; flag order does not matter)
 *
 * @note NOT RT-safe (heap allocation, console I/O, may call exit()).
 */
inline void parsePerfFlags(PerfConfig& cfg, int* argc, char** argv) {
  const auto PARSE_LIST = [](std::string_view s) -> std::vector<std::string> {
    std::vector<std::string> out;
    std::size_t start = 0;
    while (start <= s.size()) {
      std::size_t end = s.find(',', start);
      if (end == std::string_view::npos)
        end = s.size();
      std::string item{s.substr(start, end - start)};
      // trim spaces (simple)
      while (!item.empty() && (item.front() == ' ' || item.front() == '\t'))
        item.erase(item.begin());
      while (!item.empty() && (item.back() == ' ' || item.back() == '\t'))
        item.pop_back();
      if (!item.empty())
        out.emplace_back(std::move(item));
      if (end >= s.size())
        break;
      start = end + 1;
    }
    return out;
  };

  const auto NEED_ARG = [&](const char* name, int i, int argcVal, char** argvVal) -> const char* {
    if (i + 1 >= argcVal) {
      std::fprintf(stderr, "Missing value for %s\n", name);
      std::exit(2);
    }
    return argvVal[i + 1];
  };

  // Track if user explicitly set values (to avoid overriding with --quick)
  bool cyclesSet = false;
  bool repeatsSet = false;
  bool warmupSet = false;

  // The doctor runs after every flag is parsed, so it sees the whole request
  // whatever the order; the first check flag given picks the format.
  enum class ProfileCheck { NONE, TEXT, JSON };
  ProfileCheck profileCheck = ProfileCheck::NONE;

  int w = 1;
  for (int i = 1; i < *argc; ++i) {
    std::string_view a = argv[i];

    // A numeric value is refused unless it is a number of its kind in range,
    // so a typo cannot run a benchmark on another value unnoticed.
    if (a == "--cycles") {
      cfg.cycles = detail::countFlagValue(a, NEED_ARG("--cycles", i, *argc, argv), 1);
      cyclesSet = true;
      ++i;
    } else if (a == "--target-time") {
      const char* RAW = NEED_ARG("--target-time", i, *argc, argv);
      const long long US = parseDurationUs(RAW);
      if (US < 1 || US > MAX_TARGET_TIME_US) {
        detail::refuseFlagValue(a, RAW,
                                "a duration from 1us to 2000s (a number with us, ms or s after "
                                "it; a bare number is milliseconds)");
      }
      cfg.targetTimeUs = static_cast<int>(US);
      ++i;
    } else if (a == "--repeats") {
      cfg.repeats = detail::countFlagValue(a, NEED_ARG("--repeats", i, *argc, argv), 1);
      repeatsSet = true;
      ++i;
    } else if (a == "--warmup") {
      cfg.warmup = detail::countFlagValue(a, NEED_ARG("--warmup", i, *argc, argv), 0,
                                          " (0 scales the warmup to --cycles)");
      warmupSet = true;
      ++i;
    } else if (a == "--threads") {
      cfg.threads = detail::countFlagValue(a, NEED_ARG("--threads", i, *argc, argv), 1);
      ++i;
    } else if (a == "--msg-bytes") {
      cfg.msgBytes = detail::countFlagValue(a, NEED_ARG("--msg-bytes", i, *argc, argv), 1);
      ++i;
    } else if (a == "--console") {
      cfg.console = true;
    } else if (a == "--nonblocking") {
      cfg.nonBlocking = true;
    } else if (a == "--min-level") {
      cfg.minLevel = NEED_ARG("--min-level", i, *argc, argv);
      ++i;
    } else if (a == "--csv") {
      cfg.csv = std::string(NEED_ARG("--csv", i, *argc, argv));
      ++i;
      // Inside a container, a CSV outside the mounted workspace writes to the
      // container fs and disappears on exit; warn the user before they
      // discover that the file isn't visible on the host.
      std::error_code cwdError;
      const std::filesystem::path CWD = std::filesystem::current_path(cwdError);
      if (detail::warnsOfContainerCsv(profiler_env::isInContainer(), *cfg.csv, CWD.string())) {
        std::fprintf(stderr,
                     "\n[csv] writing to '%s' inside a container; this path is unlikely to be\n"
                     "[csv] visible on the host. Prefer a path under /home/$USER/workspace/\n"
                     "[csv] (or wherever your dev volume is mounted) so the file survives the\n"
                     "[csv] container exit.\n\n",
                     cfg.csv->c_str());
      }
    }

    // ---- Profiling / artifact flags ----
    else if (a == "--profile") {
      cfg.profileTool = NEED_ARG("--profile", i, *argc, argv);
      ++i;
    } else if (a == "--profile-args") {
      cfg.profileArgs = NEED_ARG("--profile-args", i, *argc, argv);
      ++i;
    } else if (a == "--bpf") {
      cfg.bpfScripts = PARSE_LIST(NEED_ARG("--bpf", i, *argc, argv));
      ++i;
    } else if (a == "--bpf-scripts") {
      // The bpftrace check reads the scripts directory from PERF_BPF_SCRIPTS,
      // so the flag sets that variable over any inherited value; an empty
      // value selects the bundled scripts.
      ::setenv("PERF_BPF_SCRIPTS", NEED_ARG("--bpf-scripts", i, *argc, argv), 1);
      ++i;
    } else if (a == "--artifact-root" || a == "--profile-output-dir") {
      // --profile-output-dir is the user-friendlier alias; both write the
      // same field. All registered profiler backends consult artifactRoot
      // when building their per-test artifact subdirectory.
      cfg.artifactRoot = NEED_ARG("--profile-output-dir", i, *argc, argv);
      ++i;
    } else if (a == "--profile-frequency") {
      // Refused, not passed on: gperftools would take any other text as its
      // default rate or its maximum, unnoticed.
      const std::string_view RAW = NEED_ARG("--profile-frequency", i, *argc, argv);
      const std::optional<int> HZ = parseProfileFrequency(RAW);
      if (!HZ) {
        const std::string MAX = std::to_string(GPERF_MAX_SAMPLING_HZ);
        detail::refuseFlagValue(a, RAW,
                                "a whole number of Hz from 1 to " + MAX +
                                    " (gperftools samples at most " + MAX + " times a second)");
      }
      cfg.profileFrequency = *HZ;
      ++i;
    } else if (a == "--profile-analyze") {
      cfg.profileAnalyze = true;
    } else if (a == "--profile-test-timeout") {
      // A whole number of seconds from 0; anything else is refused, so a typo
      // cannot turn the watchdog off or shorten it unnoticed.
      const std::string_view RAW = NEED_ARG("--profile-test-timeout", i, *argc, argv);
      constexpr int MAX = std::numeric_limits<int>::max();
      const std::optional<int> SECS = parseWholeNumber(RAW, 0, MAX);
      if (!SECS) {
        detail::refuseFlagValue(a, RAW,
                                "a whole number of seconds from 0 to " + std::to_string(MAX) +
                                    " (0 turns the watchdog off; without the flag, --profile "
                                    "sets 300)");
      }
      cfg.profileTestTimeoutSecs = *SECS;
      ++i;
    }

    // ---- Quick mode flag ----
    else if (a == "--quick") {
      cfg.quickMode = true;
    }

    // ---- Profile check (runs diagnostics and exits) ----
    else if (a == "--profile-check") {
      if (profileCheck == ProfileCheck::NONE) {
        profileCheck = ProfileCheck::TEXT;
      }
    }

    // ---- Machine-readable profile check (for bench doctor --json/--require) ----
    else if (a == "--profile-check-json") {
      if (profileCheck == ProfileCheck::NONE) {
        profileCheck = ProfileCheck::JSON;
      }
    }

    // Pass-through to gtest
    else {
      if (detail::isUnclaimedOption(a)) {
        std::fprintf(stderr,
                     "[WARN] unknown option '%s': not a vernier or GoogleTest option; "
                     "passed through, the run continues.\n",
                     argv[i]);
      }
      argv[w++] = argv[i];
    }
  }
  *argc = w;

  // A rate needs a profiler to take it, or it is dropped unnoticed; cupti
  // selects none (ProfilerRegistry::make() proceeds unprofiled). Before the
  // doctor, which would otherwise answer without it.
  if (cfg.profileFrequency != 0 &&
      (cfg.profileTool.empty() || ProfilerRegistry::canonicalName(cfg.profileTool) == "cupti")) {
    std::fprintf(stderr,
                 "--profile-frequency %d cannot apply: no profiler is selected; add --profile "
                 "gperf, or drop --profile-frequency\n",
                 cfg.profileFrequency);
    std::exit(2);
  }

  if (profileCheck == ProfileCheck::TEXT) {
    runProfileCheck(cfg);
    std::exit(0);
  }
  if (profileCheck == ProfileCheck::JSON) {
    runProfileCheckJson(cfg);
    std::exit(0);
  }

  // Auto-set a generous watchdog when profiling and no timeout was given (an
  // explicit 0 keeps it off). 300 s = 5 min is comfortable headroom for
  // callgrind's 20x overhead while still being short enough to abort
  // genuinely hung tests during a CI run.
  if (!cfg.profileTool.empty() && cfg.profileTestTimeoutSecs < 0) {
    cfg.profileTestTimeoutSecs = 300;
  }

  // Apply quick mode defaults if enabled and user didn't explicitly override
  if (cfg.quickMode) {
    if (!cyclesSet && cfg.cycles == 10000) {
      cfg.cycles = 5000;
    }
    if (!repeatsSet && cfg.repeats == 10) {
      cfg.repeats = 5;
    }
    if (!warmupSet && cfg.warmup == 1) {
      cfg.warmup = 2;
    }
  }
}

/* ----------------------------- Profile Check ----------------------------- */

/**
 * @brief Validate the current binary's profiling readiness.
 *
 * Checks:
 *  - Frame pointers (-fno-omit-frame-pointer)
 *  - DWARF version (v4 preferred for gperftools compatibility)
 *  - ASLR status (/proc/sys/kernel/randomize_va_space)
 *  - gperftools linkage (libprofiler)
 *  - Split DWARF (.dwo files)
 *
 * Prints a diagnostic report to stdout and exits.
 *
 * @note NOT RT-safe (file I/O, console I/O).
 */
/** @brief One readiness-check result; status: 0=ok, 1=warn, 2=fail. */
struct ReadinessRow {
  int status;
  const char* label;
  std::string detail;
};

/** @brief Run the five binary readiness checks and return their rows.
 *  Shared by the text and JSON renderers so the checks cannot drift. */
inline std::vector<ReadinessRow> collectReadinessChecks() {
  std::vector<ReadinessRow> rows;
  auto pass = [&](const char* label, std::string detail) {
    rows.push_back(ReadinessRow{0, label, std::move(detail)});
  };
  auto warn = [&](const char* label, std::string detail) {
    rows.push_back(ReadinessRow{1, label, std::move(detail)});
  };
  auto fail = [&](const char* label, std::string detail) {
    rows.push_back(ReadinessRow{2, label, std::move(detail)});
  };

  // 1. Frame pointers: simplest runtime probe -- __builtin_frame_address.
#if defined(__GCC_HAVE_DWARF2_CFI_ASM) || defined(__clang__)
  {
    volatile void* fp = __builtin_frame_address(0);
    if (fp != nullptr) {
      pass("Frame pointers", "detected (__builtin_frame_address accessible)");
    } else {
      fail("Frame pointers", "not detected; add -fno-omit-frame-pointer");
    }
  }
#else
  warn("Frame pointers", "cannot detect at runtime; ensure -fno-omit-frame-pointer");
#endif

  // 2. Debug info: search /proc/self/exe for a .debug_info section name.
  {
    std::ifstream exe("/proc/self/exe", std::ios::binary);
    if (exe) {
      char buf[8192];
      bool foundDebug = false;
      while (exe.read(buf, sizeof(buf)) || exe.gcount() > 0) {
        auto count = exe.gcount();
        for (std::streamsize i = 0; i <= count - 11; ++i) {
          if (std::memcmp(buf + i, ".debug_info", 11) == 0) {
            foundDebug = true;
            break;
          }
        }
        if (foundDebug) {
          break;
        }
      }
      if (foundDebug) {
        pass("Debug info", "present (.debug_info found in binary)");
      } else {
        fail("Debug info", "not found; rebuild with -g");
      }
    } else {
      warn("Debug info", "cannot read /proc/self/exe");
    }
  }

  // 3. ASLR status
  {
    std::ifstream aslr("/proc/sys/kernel/randomize_va_space");
    if (aslr) {
      int val = -1;
      aslr >> val;
      if (val == 0) {
        pass("ASLR", "disabled (randomize_va_space=0)");
      } else {
        warn("ASLR", "enabled; use 'setarch $(uname -m) -R' for consistent profiles");
      }
    } else {
      warn("ASLR", "cannot read /proc/sys/kernel/randomize_va_space");
    }
  }

  // 4. gperftools linkage via /proc/self/maps
  {
    std::ifstream maps("/proc/self/maps");
    if (maps) {
      std::string line;
      bool found = false;
      while (std::getline(maps, line)) {
        if (line.find("libprofiler") != std::string::npos) {
          found = true;
          break;
        }
      }
      if (found) {
        pass("gperftools", "libprofiler linked");
      } else {
        fail("gperftools", "libprofiler not linked; link with -lprofiler");
      }
    } else {
      warn("gperftools", "cannot read /proc/self/maps");
    }
  }

  // 5. Split DWARF: .dwo references in the binary
  {
    std::ifstream exe("/proc/self/exe", std::ios::binary);
    bool hasSplitDwarf = false;
    if (exe) {
      char buf[8192];
      while (exe.read(buf, sizeof(buf)) || exe.gcount() > 0) {
        auto count = exe.gcount();
        for (std::streamsize i = 0; i <= count - 4; ++i) {
          if (std::memcmp(buf + i, ".dwo", 4) == 0) {
            hasSplitDwarf = true;
            break;
          }
        }
        if (hasSplitDwarf) {
          break;
        }
      }
    }
    if (hasSplitDwarf) {
      warn("Split DWARF", "detected; rebuild without -gsplit-dwarf for profiling");
    } else {
      pass("Split DWARF", "not detected (debug info in main binary)");
    }
  }

  return rows;
}

inline void runProfileCheck() { runProfileCheck(PerfConfig{}); }

/** @brief runProfileCheck() plus the doctor's row for the request @p cfg states. */
inline void runProfileCheck(const PerfConfig& cfg) {
  const std::vector<ReadinessRow> ROWS = collectReadinessChecks();
  int passCount = 0;
  int warnCount = 0;
  int failCount = 0;

  std::fprintf(stdout, "\n=== Profile Readiness Check ===\n\n");
  for (const ReadinessRow& r : ROWS) {
    if (r.status == 0) {
      std::fprintf(stdout, "  [OK]   %-30s %s\n", r.label, r.detail.c_str());
      ++passCount;
    } else if (r.status == 1) {
      std::fprintf(stdout, "  [WARN] %-30s %s\n", r.label, r.detail.c_str());
      ++warnCount;
    } else {
      std::fprintf(stdout, "  [FAIL] %-30s %s\n", r.label, r.detail.c_str());
      ++failCount;
    }
  }

  // Summary
  std::fprintf(stdout, "\n  ---\n  %d passed, %d warnings, %d failures\n", passCount, warnCount,
               failCount);
  if (failCount > 0) {
    std::fprintf(stdout,
                 "\n  Recommendation: rebuild with profiling-friendly flags:\n"
                 "    cmake -B build -DCMAKE_CXX_FLAGS=\"-fno-omit-frame-pointer -gdwarf-4\"\n"
                 "    cmake --build build\n\n");
  } else if (warnCount > 0) {
    std::fprintf(
        stdout, "\n  Binary is mostly ready for profiling. Address warnings for best results.\n\n");
  } else {
    std::fprintf(stdout, "\n  Binary is ready for profiling.\n\n");
  }

  // Backend environment doctor: per-profiler pre-flight (perf_event_paranoid,
  // valgrind installed, nsys/ncu present, etc.). Linked into this binary
  // (which transitively includes ProfilerRegistry via Profiler.hpp), so the
  // call resolves regardless of which backends the user has wired in.
  ProfilerRegistry::instance().printDoctor(cfg);
}

namespace detail {
/** @brief Minimal JSON string escaping (quotes, backslashes, control chars). */
inline std::string jsonEscape(const std::string& in) {
  std::string out;
  out.reserve(in.size() + 8);
  for (const char C : in) {
    switch (C) {
    case '"':
      out += "\\\"";
      break;
    case '\\':
      out += "\\\\";
      break;
    case '\n':
      out += "\\n";
      break;
    case '\t':
      out += "\\t";
      break;
    default:
      if (static_cast<unsigned char>(C) < 0x20) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "\\u%04x", C);
        out += buf;
      } else {
        out += C;
      }
    }
  }
  return out;
}
} // namespace detail

/** @brief Machine-readable twin of runProfileCheck: one JSON document with
 *  the binary readiness rows and every backend's doctor row. Consumed by
 *  `bench doctor --json` (fleet capability records) and `--require`
 *  (profile-lane gating). */
inline void runProfileCheckJson() { runProfileCheckJson(PerfConfig{}); }

/**
 * @brief runProfileCheckJson() for the request @p cfg states.
 *
 * `backendScope` says what the `backends` rows check: each backend's default
 * mode. With `--profile`, `selected` carries the decision for that request,
 * the same report a run of it prints.
 */
inline void runProfileCheckJson(const PerfConfig& cfg) {
  const std::vector<ReadinessRow> ROWS = collectReadinessChecks();
  const auto STATUS = [](int s) { return s == 0 ? "ok" : (s == 1 ? "warn" : "fail"); };

  std::string out = "{\n  \"binary\": {\"checks\": [";
  bool first = true;
  int fails = 0;
  for (const ReadinessRow& r : ROWS) {
    if (!first) {
      out += ",";
    }
    first = false;
    fails += r.status == 2 ? 1 : 0;
    out += "\n    {\"name\": \"" + detail::jsonEscape(r.label) + "\", \"status\": \"" +
           STATUS(r.status) + "\", \"detail\": \"" + detail::jsonEscape(r.detail) + "\"}";
  }
  out += "\n  ], \"failures\": " + std::to_string(fails) +
         "},\n  \"backendScope\": \"default-mode\",\n  \"backends\": [";

  first = true;
  int backendFails = 0;
  for (const auto& [NAME, REPORT] : ProfilerRegistry::instance().runAllChecks()) {
    if (!first) {
      out += ",";
    }
    first = false;
    const char* status = REPORT.status == EnvReport::Status::Ok
                             ? "ok"
                             : (REPORT.status == EnvReport::Status::Warning ? "warn" : "fail");
    backendFails += REPORT.status == EnvReport::Status::Error ? 1 : 0;
    out += "\n    {\"name\": \"" + detail::jsonEscape(NAME) + "\", \"status\": \"" + status +
           "\", \"message\": \"" + detail::jsonEscape(REPORT.message) + "\", \"hint\": \"" +
           detail::jsonEscape(REPORT.hint) + "\"}";
  }
  out += "\n  ],\n  \"backendFailures\": " + std::to_string(backendFails);
  if (!cfg.profileTool.empty()) {
    const ReadinessContext CTX = ReadinessContext::capture();
    const ReadinessRequest REQUEST = readinessRequestFor(cfg, ReadinessScope::PREFLIGHT, CTX);
    const EnvReport SELECTED = ProfilerRegistry::instance().checkRequest(REQUEST, CTX).report;
    const char* status = SELECTED.status == EnvReport::Status::Ok
                             ? "ok"
                             : (SELECTED.status == EnvReport::Status::Warning ? "warn" : "fail");
    out += ",\n  \"selected\": {\"name\": \"" + detail::jsonEscape(REQUEST.backend) +
           "\", \"profileArgs\": \"" + detail::jsonEscape(REQUEST.profileArgs) +
           "\", \"status\": \"" + status + "\", \"message\": \"" +
           detail::jsonEscape(SELECTED.message) + "\", \"hint\": \"" +
           detail::jsonEscape(SELECTED.hint) + "\"}";
  }
  out += "\n}\n";
  std::fwrite(out.data(), 1, out.size(), stdout);
}

} // namespace bench
} // namespace vernier

#endif // VERNIER_PERFCONFIG_HPP