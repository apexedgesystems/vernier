/**
 * @file PerfConfig_uTest.cpp
 * @brief Unit tests for vernier::bench::PerfConfig and parsePerfFlags().
 *
 * Tests default values, flag parsing, and quick mode behavior.
 */

#include "src/bench/inc/PerfConfig.hpp"

#include "src/bench/inc/PerfGpuConfig.hpp"
#include "src/bench/utst/ReadinessFixtures.hpp"
#include "src/bench/utst/SharedTables.hpp"
#include "src/bench/utst/StderrCapture.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <clocale>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using vernier::bench::parseDecimal;
using vernier::bench::parseDurationUs;
using vernier::bench::parseGpuFlags;
using vernier::bench::parsePerfFlags;
using vernier::bench::parseWholeNumber;
using vernier::bench::PerfConfig;
using vernier::bench::PerfGpuConfig;
using vernier::bench::test::ScopedEnv;
using vernier::bench::test::sharedTableRows;
using vernier::bench::test::StderrCapture;
using vernier::bench::test::tableText;

namespace {

/** @brief Helper to create argc/argv from strings. */
class ArgvBuilder {
public:
  explicit ArgvBuilder(std::initializer_list<const char*> args)
      : ArgvBuilder(std::vector<std::string>(args.begin(), args.end())) {}

  explicit ArgvBuilder(std::vector<std::string> args) : storage_(std::move(args)) {
    for (auto& s : storage_) {
      argv_.push_back(const_cast<char*>(s.c_str()));
    }
    argc_ = static_cast<int>(argv_.size());
  }

  int* argc() { return &argc_; }
  char** argv() { return argv_.data(); }

private:
  std::vector<std::string> storage_;
  std::vector<char*> argv_;
  int argc_ = 0;
};

std::size_t countLines(const std::string& text) {
  return static_cast<std::size_t>(std::count(text.begin(), text.end(), '\n'));
}

/** @brief A field's value as text, so that one table holds fields of every type. */
std::string asText(int value) { return std::to_string(value); }
std::string asText(bool value) { return value ? "true" : "false"; }
std::string asText(const std::string& value) { return value; }
std::string asText(const std::optional<std::string>& value) { return value.value_or("<unset>"); }

/** @brief PerfConfig's field @p FIELD as text. */
template <auto FIELD> std::string fieldText(const PerfConfig& cfg) { return asText(cfg.*FIELD); }

/**
 * @brief A flag given alone, its value (nullptr for a switch), the field it
 * sets and the text expected there.
 */
struct FlagCase {
  const char* flag;
  const char* value;
  std::string (*field)(const PerfConfig&);
  const char* expected;
};

/**
 * @brief Parse each case's flag alone: its field holds the text expected, and
 * the flag and its value are consumed.
 */
void parseEachAlone(const std::vector<FlagCase>& cases) {
  for (const FlagCase& row : cases) {
    std::vector<std::string> words{"prog", row.flag};
    if (row.value != nullptr) {
      words.emplace_back(row.value);
    }
    SCOPED_TRACE(words.size() == 3 ? words[1] + " " + words[2] : words[1]);
    ArgvBuilder args(std::move(words));
    PerfConfig cfg;
    parsePerfFlags(cfg, args.argc(), args.argv());
    EXPECT_EQ(row.field(cfg), row.expected);
    EXPECT_EQ(*args.argc(), 1);
  }
}

/** @brief Parse @p args (the program name first), then exit 0 (for death tests). */
[[noreturn]] void parseThenExit(const std::vector<std::string>& args) {
  std::vector<std::string> storage = args;
  std::vector<char*> argv;
  for (std::string& arg : storage) {
    argv.push_back(arg.data());
  }
  int argc = static_cast<int>(argv.size());
  PerfConfig cfg;
  parsePerfFlags(cfg, &argc, argv.data());
  std::exit(0);
}

/** @brief Parse `--gpu-memory <value>` as a GPU binary does, then exit 0 (for death tests). */
[[noreturn]] void parseGpuMemoryThenExit(const char* value) {
  PerfGpuConfig cfg;
  ArgvBuilder args{"prog", "--gpu-memory", value};
  parseGpuFlags(cfg, args.argc(), args.argv());
  std::exit(0);
}

/**
 * @brief Parse `<flag> <value>` with the parser that takes the flag, the GPU
 * parser's for a `--gpu-` flag or a limit's, then exit 0 (for death tests).
 */
[[noreturn]] void parseFlagThenExit(const std::string& flag, const std::string& value) {
  if (flag.rfind("--gpu-", 0) == 0 || flag == "--min-speedup" ||
      flag == "--max-transfer-overhead") {
    PerfGpuConfig cfg;
    ArgvBuilder args(std::vector<std::string>{"prog", flag, value});
    parseGpuFlags(cfg, args.argc(), args.argv());
    std::exit(0);
  }
  parseThenExit({"prog", flag, value});
}

/** @brief A regular expression that matches @p text as written. */
std::string literally(const std::string& text) {
  std::string pattern;
  for (const char CH : text) {
    if (CH != '\0' && std::strchr("\\^$.|?*+()[{", CH) != nullptr) {
      pattern += '\\';
    }
    pattern += CH;
  }
  return pattern;
}

/** @brief Whether the count flags' parse function takes @p text, before a flag's minimum. */
bool isWholeNumber(const std::string& text) {
  return parseWholeNumber(text, 0, std::numeric_limits<int>::max()).has_value();
}

/** @brief Whether the parse function of the two limits' flags takes @p text. */
bool isDecimal(const std::string& text) { return parseDecimal(text).has_value(); }

/** @brief Whether --target-time's parse function takes @p text, before the flag's range. */
bool isDuration(const std::string& text) { return parseDurationUs(text) >= 0; }

/**
 * @brief @p flag refuses each value in @p values. A value its parse function
 * (@p parses, run here, in process) refuses, the flag refuses through it; one
 * the parse function takes only the flag's range can refuse, so the flag is
 * given it and must exit 2 with the line "<flag>: '<value>' is not <takes>",
 * each part as written. When the parse function refuses every value, the
 * flag is given the first, for its status and line.
 */
void expectEachRefused(const std::string& flag, const std::vector<std::string>& values,
                       const std::string& takes, bool (*parses)(const std::string&)) {
  std::vector<std::string> toTheFlag;
  std::copy_if(values.begin(), values.end(), std::back_inserter(toTheFlag), parses);
  if (toTheFlag.empty() && !values.empty()) {
    toTheFlag.push_back(values.front());
  }
  const std::string SAVED = GTEST_FLAG_GET(death_test_style);
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  for (const std::string& value : toTheFlag) {
    EXPECT_EXIT(parseFlagThenExit(flag, value), ::testing::ExitedWithCode(2),
                literally(flag + ": '" + value + "' is not " + takes))
        << flag << " '" << value << "'";
  }
  GTEST_FLAG_SET(death_test_style, SAVED);
}

/// One more digit than a double's largest finite value has.
const std::string PAST_A_DOUBLE = "1" + std::string(309, '0');

/// The table of the numeric flags bench passes on from its options and from
/// .bench.yaml, which the CLI is tested against too.
const char* const NUMERIC_FLAG_TABLE = "numeric_flags.tsv";

/**
 * @brief The field of @p cfg that the numeric-flag table's @p flag sets; -1
 * and a failure for a flag whose field this test does not read.
 */
long long numericField(const PerfConfig& cfg, const std::string& flag) {
  if (flag == "--cycles") {
    return cfg.cycles;
  }
  if (flag == "--repeats") {
    return cfg.repeats;
  }
  if (flag == "--target-time") {
    return cfg.targetTimeUs;
  }
  if (flag == "--profile-test-timeout") {
    return cfg.profileTestTimeoutSecs;
  }
  ADD_FAILURE() << "the numeric-flag table names " << flag
                << ", whose field this test does not read";
  return -1;
}

} // namespace

/* ----------------------------- Default Values Tests ----------------------------- */

/** @test Default config has expected values. */
TEST(PerfConfigTest, DefaultValues) {
  const PerfConfig CFG;

  EXPECT_EQ(CFG.cycles, 10000);
  EXPECT_EQ(CFG.repeats, 10);
  EXPECT_EQ(CFG.warmup, 1);
  EXPECT_EQ(CFG.threads, 1);
  EXPECT_EQ(CFG.msgBytes, 64);
  EXPECT_FALSE(CFG.console);
  EXPECT_FALSE(CFG.nonBlocking);
  EXPECT_EQ(CFG.minLevel, "INFO");
  EXPECT_FALSE(CFG.csv.has_value());
  EXPECT_TRUE(CFG.profileTool.empty());
  EXPECT_TRUE(CFG.profileArgs.empty());
  EXPECT_TRUE(CFG.bpfScripts.empty());
  EXPECT_TRUE(CFG.artifactRoot.empty());
  EXPECT_EQ(CFG.profileFrequency, 0)
      << "no sampling rate is asked for until a flag or code sets one";
  EXPECT_EQ(CFG.profileTestTimeoutSecs, -1)
      << "the timeout is 'not given' until a flag or --profile sets it";
  EXPECT_FALSE(CFG.quickMode);
}

/* ----------------------------- Flag Parsing Tests ----------------------------- */

/**
 * @test Each flag given alone sets its own field to the value given, a switch
 * to true, and is consumed with its value.
 */
TEST(PerfConfigTest, EachFlagSetsItsField) {
  const std::vector<FlagCase> FLAGS{
      {"--cycles", "5000", fieldText<&PerfConfig::cycles>, "5000"},
      {"--repeats", "20", fieldText<&PerfConfig::repeats>, "20"},
      {"--warmup", "3", fieldText<&PerfConfig::warmup>, "3"},
      {"--warmup", "0", fieldText<&PerfConfig::warmup>, "0"},
      {"--threads", "8", fieldText<&PerfConfig::threads>, "8"},
      {"--msg-bytes", "1024", fieldText<&PerfConfig::msgBytes>, "1024"},
      {"--console", nullptr, fieldText<&PerfConfig::console>, "true"},
      {"--nonblocking", nullptr, fieldText<&PerfConfig::nonBlocking>, "true"},
      {"--min-level", "DEBUG", fieldText<&PerfConfig::minLevel>, "DEBUG"},
      {"--csv", "/tmp/results.csv", fieldText<&PerfConfig::csv>, "/tmp/results.csv"},
      {"--profile", "perf", fieldText<&PerfConfig::profileTool>, "perf"},
      {"--profile-args", "record -g", fieldText<&PerfConfig::profileArgs>, "record -g"},
      {"--artifact-root", "/tmp/artifacts", fieldText<&PerfConfig::artifactRoot>, "/tmp/artifacts"},
      {"--profile-output-dir", "/tmp/out", fieldText<&PerfConfig::artifactRoot>, "/tmp/out"},
      {"--profile-analyze", nullptr, fieldText<&PerfConfig::profileAnalyze>, "true"},
      {"--target-time", "40ms", fieldText<&PerfConfig::targetTimeUs>, "40000"},
  };
  parseEachAlone(FLAGS);
}

/* ----------------------------- List Parsing Tests ----------------------------- */

/** @test Parse --bpf with comma-separated list. */
TEST(PerfConfigTest, ParseBpfListFlag) {
  PerfConfig cfg;
  ArgvBuilder args{"prog", "--bpf", "offcpu,syslat,bio"};

  parsePerfFlags(cfg, args.argc(), args.argv());

  ASSERT_EQ(cfg.bpfScripts.size(), 3U);
  EXPECT_EQ(cfg.bpfScripts[0], "offcpu");
  EXPECT_EQ(cfg.bpfScripts[1], "syslat");
  EXPECT_EQ(cfg.bpfScripts[2], "bio");
}

/** @test Parse --bpf with single item. */
TEST(PerfConfigTest, ParseBpfSingleItem) {
  PerfConfig cfg;
  ArgvBuilder args{"prog", "--bpf", "offcpu"};

  parsePerfFlags(cfg, args.argc(), args.argv());

  ASSERT_EQ(cfg.bpfScripts.size(), 1U);
  EXPECT_EQ(cfg.bpfScripts[0], "offcpu");
}

/** @test Parse --bpf trims whitespace. */
TEST(PerfConfigTest, ParseBpfTrimsWhitespace) {
  PerfConfig cfg;
  ArgvBuilder args{"prog", "--bpf", " offcpu , syslat "};

  parsePerfFlags(cfg, args.argc(), args.argv());

  ASSERT_EQ(cfg.bpfScripts.size(), 2U);
  EXPECT_EQ(cfg.bpfScripts[0], "offcpu");
  EXPECT_EQ(cfg.bpfScripts[1], "syslat");
}

/** @test --bpf-scripts sets PERF_BPF_SCRIPTS over an inherited value, without a warning */
TEST(PerfConfigTest, ParseBpfScriptsSetsTheVariable) {
  const ScopedEnv inherited("PERF_BPF_SCRIPTS", "/inherited/scripts");
  PerfConfig cfg;
  ArgvBuilder args{"prog", "--bpf-scripts", "/my/scripts", "--bpf", "write_latency"};

  StderrCapture capture;
  parsePerfFlags(cfg, args.argc(), args.argv());

  EXPECT_EQ(capture.text(), "");
  EXPECT_EQ(*args.argc(), 1);
  const char* value = std::getenv("PERF_BPF_SCRIPTS");
  ASSERT_NE(value, nullptr);
  EXPECT_STREQ(value, "/my/scripts");
  ASSERT_EQ(cfg.bpfScripts.size(), 1U);
  EXPECT_EQ(cfg.bpfScripts[0], "write_latency");
}

/** @test An empty --bpf-scripts value sets the variable empty, which selects the bundled scripts */
TEST(PerfConfigTest, ParseBpfScriptsEmptyValue) {
  const ScopedEnv inherited("PERF_BPF_SCRIPTS", "/inherited/scripts");
  PerfConfig cfg;
  ArgvBuilder args{"prog", "--bpf-scripts", ""};

  parsePerfFlags(cfg, args.argc(), args.argv());

  const char* value = std::getenv("PERF_BPF_SCRIPTS");
  ASSERT_NE(value, nullptr);
  EXPECT_STREQ(value, "");
  EXPECT_EQ(*args.argc(), 1);
}

/* ----------------------------- Quick Mode Tests ----------------------------- */

/** @test Quick mode applies lighter defaults. */
TEST(PerfConfigTest, QuickModeAppliesLighterDefaults) {
  PerfConfig cfg;
  ArgvBuilder args{"prog", "--quick"};

  parsePerfFlags(cfg, args.argc(), args.argv());

  EXPECT_TRUE(cfg.quickMode);
  EXPECT_EQ(cfg.cycles, 5000); // Reduced from 10000
  EXPECT_EQ(cfg.repeats, 5);   // Reduced from 10
  EXPECT_EQ(cfg.warmup, 2);    // Changed from 1
}

/** @test Quick mode doesn't override explicit values. */
TEST(PerfConfigTest, QuickModeDoesNotOverrideExplicit) {
  PerfConfig cfg;
  ArgvBuilder args{"prog", "--cycles", "2000", "--quick"};

  parsePerfFlags(cfg, args.argc(), args.argv());

  EXPECT_TRUE(cfg.quickMode);
  EXPECT_EQ(cfg.cycles, 2000); // Explicit value preserved
  EXPECT_EQ(cfg.repeats, 5);   // Quick mode applied (not explicitly set)
}

/* ----------------------------- Numeric Flag Values ----------------------------- */

/**
 * @test Every count flag no .bench.yaml key stands for refuses a value that
 * is not a whole number in its range (text, trailing text, a number past an
 * int, an empty value, a negative, and 0 where the count starts at 1): exit
 * 2, naming the flag, the value and the range (expectEachRefused() says which
 * values reach the flag). --cycles and --repeats refuse the numeric-flag
 * table's values (RefusesTheSharedTablesValues).
 */
TEST(PerfConfigNumericFlagTest, CountFlagsRefuseWhatIsNotACount) {
  struct Count {
    const char* flag;
    int min;
    const char* note;
  };
  const Count COUNTS[] = {
      {"--warmup", 0, " (0 scales the warmup to --cycles)"},
      {"--threads", 1, ""},
      {"--msg-bytes", 1, ""},
      {"--gpu-warmup", 1, ""},
      {"--gpu-device", 0, ""},
  };
  for (const Count& count : COUNTS) {
    std::vector<std::string> refused{"abc", "12abc", "99999999999", "", "-1"};
    if (count.min == 1) {
      refused.emplace_back("0");
    }
    expectEachRefused(count.flag, refused,
                      "a whole number from " + std::to_string(count.min) + " to 2147483647" +
                          count.note,
                      isWholeNumber);
  }
}

/**
 * @test --min-speedup refuses what is not a number of 0 or more (text,
 * trailing text, a number past a double, an empty value, a negative, NaN,
 * infinity): exit 2, naming the value
 */
TEST(PerfConfigNumericFlagTest, MinSpeedupRefusesWhatIsNotANumber) {
  expectEachRefused("--min-speedup", {"abc", "12abc", PAST_A_DOUBLE, "", "-1", "nan", "inf"},
                    "a number of 0 or more (digits with an optional fraction)", isDecimal);
}

/** @test --max-transfer-overhead refuses what is not a percentage: exit 2, naming the value */
TEST(PerfConfigNumericFlagTest, MaxTransferOverheadRefusesWhatIsNotAPercentage) {
  expectEachRefused("--max-transfer-overhead", {"abc", "50%", "-1", "100.5"},
                    "a percentage from 0 to 100 (digits with an optional fraction)", isDecimal);
}

/**
 * @test Each value the numeric-flag table accepts
 * (tools/rust/tests/fixtures/numeric_flags.tsv, which the CLI's options and
 * its .bench.yaml reader are tested against too), given alone to each flag of
 * its kind, sets the flag's field to the table's value, and the flag is
 * consumed with it
 */
TEST(PerfConfigNumericFlagTest, AcceptsTheSharedTablesValues) {
  const auto FLAGS = sharedTableRows(NUMERIC_FLAG_TABLE, "flag");
  ASSERT_EQ(FLAGS.size(), 4U) << "the shared table was not read";
  for (const auto& flag : FLAGS) {
    ASSERT_EQ(flag.size(), 4U);
    const auto ROWS = sharedTableRows(NUMERIC_FLAG_TABLE, flag[3]);
    ASSERT_GE(ROWS.size(), 15U) << flag[3] << ": the shared table lost its values";
    for (const auto& row : ROWS) {
      ASSERT_EQ(row.size(), 4U);
      if (row[2] != "ok") {
        continue;
      }
      PerfConfig cfg;
      ArgvBuilder args(std::vector<std::string>{"prog", flag[1], tableText(row[1])});
      parsePerfFlags(cfg, args.argc(), args.argv());
      EXPECT_EQ(numericField(cfg, flag[1]), std::stoll(row[3])) << flag[1] << " '" << row[1] << "'";
      EXPECT_EQ(*args.argc(), 1) << flag[1] << " '" << row[1] << "' was not consumed";
    }
  }
}

/**
 * @test Each value the numeric-flag table refuses is refused by each flag of
 * its kind, with the line naming the flag, the value and what the table says
 * the kind takes, and exit 2 (expectEachRefused() says which values reach the
 * flag: 0 for a count, the durations --target-time's range alone refuses, and
 * the first timeout)
 */
TEST(PerfConfigNumericFlagTest, RefusesTheSharedTablesValues) {
  const auto FLAGS = sharedTableRows(NUMERIC_FLAG_TABLE, "flag");
  ASSERT_EQ(FLAGS.size(), 4U) << "the shared table was not read";
  const auto TAKES = sharedTableRows(NUMERIC_FLAG_TABLE, "takes");
  for (const auto& flag : FLAGS) {
    const auto KIND = std::find_if(TAKES.begin(), TAKES.end(),
                                   [&](const auto& row) { return row[1] == flag[3]; });
    ASSERT_NE(KIND, TAKES.end()) << "the shared table does not say what " << flag[3] << " takes";
    std::vector<std::string> refused;
    for (const auto& row : sharedTableRows(NUMERIC_FLAG_TABLE, flag[3])) {
      if (row[2] == "refused") {
        refused.push_back(tableText(row[1]));
      }
    }
    ASSERT_GE(refused.size(), 15U) << flag[3] << ": the shared table lost its values";
    expectEachRefused(flag[1], refused, (*KIND)[2],
                      flag[3] == "duration" ? isDuration : isWholeNumber);
  }
}

/* ----------------------------- Profile Test Timeout ----------------------------- */

/** @test An explicit --profile-test-timeout 0 under --profile stays 0: the watchdog is off. */
TEST(PerfConfigTest, ExplicitZeroTurnsTheWatchdogOff) {
  for (const auto& order :
       {std::vector<const char*>{"--profile", "perf", "--profile-test-timeout", "0"},
        std::vector<const char*>{"--profile-test-timeout", "0", "--profile", "perf"}}) {
    PerfConfig cfg;
    ArgvBuilder args{"prog", order[0], order[1], order[2], order[3]};
    parsePerfFlags(cfg, args.argc(), args.argv());
    EXPECT_EQ(cfg.profileTestTimeoutSecs, 0) << order[0];
  }
}

/** @test Without the flag, --profile sets 300 s; a value given keeps its seconds. */
TEST(PerfConfigTest, OmittedTimeoutIs300UnderProfile) {
  PerfConfig omitted;
  ArgvBuilder plain{"prog", "--profile", "callgrind"};
  parsePerfFlags(omitted, plain.argc(), plain.argv());
  EXPECT_EQ(omitted.profileTestTimeoutSecs, 300);

  PerfConfig given;
  ArgvBuilder thirty{"prog", "--profile-test-timeout", "30", "--profile", "callgrind"};
  parsePerfFlags(given, thirty.argc(), thirty.argv());
  EXPECT_EQ(given.profileTestTimeoutSecs, 30);
}

/** @test Without --profile the timeout stays as given, or "not given" (-1). */
TEST(PerfConfigTest, NoProfileLeavesItUnset) {
  PerfConfig none;
  ArgvBuilder plain{"prog", "--cycles", "10"};
  parsePerfFlags(none, plain.argc(), plain.argv());
  EXPECT_EQ(none.profileTestTimeoutSecs, -1);

  PerfConfig given;
  ArgvBuilder thirty{"prog", "--profile-test-timeout", "30"};
  parsePerfFlags(given, thirty.argc(), thirty.argv());
  EXPECT_EQ(given.profileTestTimeoutSecs, 30);
}

/* ----------------------------- The Doctor's JSON ----------------------------- */

/**
 * @test The JSON text of a string keeps ASCII and well-formed UTF-8 and holds
 * U+FFFD, escaped, for each byte that is part of no well-formed sequence
 */
TEST(PerfConfigJsonTest, TextIsUtf8WhateverTheBytes) {
  using vernier::bench::detail::jsonEscape;
  EXPECT_EQ(jsonEscape("a \"b\" \\ \n\t\x01~\x7f"), "a \\\"b\\\" \\\\ \\n\\t\\u0001~\x7f");
  // The first and the last of two, three and four bytes, and those beside the surrogates.
  const std::string WELL_FORMED = "\u0080\u07ff\u0800\ud7ff\ue000\uffff\U00010000\U0010ffff";
  EXPECT_EQ(jsonEscape(WELL_FORMED), WELL_FORMED);
  // Cut short; no lead byte; overlong; surrogates; above U+10FFFF; no such lead byte.
  for (const std::string STRAY : {"\xe9", "\xe2\x82", "\xf0\x9f\x98", "\x82\x80", "\xc1\xbf",
                                  "\xe0\x9f\xbf", "\xf0\x8f\xbf\xbf", "\xed\xa0\x80",
                                  "\xed\xbf\xbf", "\xf4\x90\x80\x80", "\xf8\x90\x80\x80"}) {
    std::string marks;
    for (std::size_t i = 0; i < STRAY.size(); ++i) {
      marks += "\\ufffd";
    }
    // Before ASCII, before a well-formed sequence and at the end of the string.
    EXPECT_EQ(jsonEscape(STRAY + "b" + STRAY + "\u00e9" + STRAY),
              marks + "b" + marks + "\u00e9" + marks);
  }
}

/** @test With --profile-args that are not UTF-8 the document still is, and marks the byte */
TEST(PerfConfigJsonTest, DocumentIsUtf8WhateverTheArguments) {
  const ScopedEnv NO_TOOLS("PATH", "/nonexistent");
  PerfConfig cfg;
  ArgvBuilder args{"prog", "--profile", "perf", "--profile-args", "caf\xe9"};
  parsePerfFlags(cfg, args.argc(), args.argv());
  testing::internal::CaptureStdout();
  vernier::bench::runProfileCheckJson(cfg);
  const std::string JSON = testing::internal::GetCapturedStdout();
  EXPECT_NE(JSON.find(R"("profileArgs": "caf\ufffd")"), std::string::npos) << JSON;
  std::setlocale(LC_CTYPE, "C.UTF-8");
  EXPECT_NE(std::mbstowcs(nullptr, JSON.c_str(), 0), static_cast<std::size_t>(-1)) << "not UTF-8";
  std::setlocale(LC_CTYPE, "C");
}

/* ----------------------------- Profile Frequency ----------------------------- */

using vernier::bench::test::samplingRateRows;

/** @test Every rate the shared table accepts is kept as its value; the flag is consumed. */
TEST(PerfConfigFrequencyTest, AcceptsTheSharedTablesRates) {
  const auto ROWS = samplingRateRows("rate");
  ASSERT_GE(ROWS.size(), 20U) << "the shared table was not read";
  for (const auto& row : ROWS) {
    ASSERT_EQ(row.size(), 5U);
    if (row[2] != "ok") {
      continue;
    }
    PerfConfig cfg;
    ArgvBuilder args{"prog", "--profile", "gperf", "--profile-frequency", row[1].c_str()};
    parsePerfFlags(cfg, args.argc(), args.argv());
    EXPECT_EQ(cfg.profileFrequency, std::stoi(row[3])) << "'" << row[1] << "'";
    EXPECT_EQ(*args.argc(), 1) << "'" << row[1] << "' was not consumed";
  }
}

/**
 * @test Every rate the shared table refuses (a sign, a space, a unit, a
 * fraction, 0, above 4000, too long, empty) exits 2 naming the flag, the
 * value and the range, so gperftools never turns it into another rate.
 */
TEST(PerfConfigFrequencyTest, RefusesTheSharedTablesRates) {
  const auto ROWS = samplingRateRows("rate");
  ASSERT_GE(ROWS.size(), 20U) << "the shared table was not read";
  const std::string SAVED = GTEST_FLAG_GET(death_test_style);
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  for (const auto& row : ROWS) {
    if (row[2] != "refused") {
      continue;
    }
    const std::string INPUT = tableText(row[1]);
    EXPECT_EXIT(parseThenExit({"prog", "--profile", "gperf", "--profile-frequency", INPUT}),
                ::testing::ExitedWithCode(2),
                "--profile-frequency: '.*' is not a whole number of Hz from 1 to 4000 "
                "\\(gperftools samples at most 4000 times a second\\)")
        << "'" << INPUT << "'";
  }
  GTEST_FLAG_SET(death_test_style, SAVED);
}

/**
 * @test A rate with no profiler to take it exits 2 before the doctor runs:
 * without --profile, and with each name the shared table says selects none
 * (cupti).
 */
TEST(PerfConfigFrequencyTest, RateWithoutAProfilerExits) {
  const auto NONE = samplingRateRows("noprofiler");
  ASSERT_EQ(NONE.size(), 1U) << "the shared table was not read";
  const std::string SAVED = GTEST_FLAG_GET(death_test_style);
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  const char* const MESSAGE = "--profile-frequency 250 cannot apply: no profiler is selected";
  EXPECT_EXIT(parseThenExit({"prog", "--profile-frequency", "250"}), ::testing::ExitedWithCode(2),
              MESSAGE);
  EXPECT_EXIT(parseThenExit({"prog", "--profile-frequency", "250", "--profile-check"}),
              ::testing::ExitedWithCode(2), MESSAGE);
  EXPECT_EXIT(parseThenExit({"prog", "--profile-check-json", "--profile-frequency", "250"}),
              ::testing::ExitedWithCode(2), MESSAGE);
  for (const auto& row : NONE) {
    EXPECT_EXIT(parseThenExit({"prog", "--profile", row[1], "--profile-frequency", "250"}),
                ::testing::ExitedWithCode(2), MESSAGE)
        << row[1];
  }
  GTEST_FLAG_SET(death_test_style, SAVED);
}

/** @test Without the flag no rate is asked for, profiler or not. */
TEST(PerfConfigFrequencyTest, NoFlagAsksForNoRate) {
  PerfConfig cfg;
  ArgvBuilder args{"prog", "--profile", "gperf", "--cycles", "10"};
  parsePerfFlags(cfg, args.argc(), args.argv());
  EXPECT_EQ(cfg.profileFrequency, 0);
}

/** @test Given twice, the last value wins, as it does for every flag of the benchmark. */
TEST(PerfConfigFrequencyTest, LastValueWins) {
  PerfConfig cfg;
  ArgvBuilder args{"prog",  "--profile-frequency", "250", "--profile",
                   "gperf", "--profile-frequency", "1000"};
  parsePerfFlags(cfg, args.argc(), args.argv());
  EXPECT_EQ(cfg.profileFrequency, 1000);
}

/* ----------------------------- Multiple Flags Tests ----------------------------- */

/** @test Multiple flags parsed together. */
TEST(PerfConfigTest, MultipleFlagsParsedTogether) {
  PerfConfig cfg;
  ArgvBuilder args{"prog", "--cycles", "500",     "--repeats", "3",     "--threads",
                   "2",    "--csv",    "out.csv", "--profile", "gperf", "--console"};

  parsePerfFlags(cfg, args.argc(), args.argv());

  EXPECT_EQ(cfg.cycles, 500);
  EXPECT_EQ(cfg.repeats, 3);
  EXPECT_EQ(cfg.threads, 2);
  ASSERT_TRUE(cfg.csv.has_value());
  EXPECT_EQ(cfg.csv.value(), "out.csv");
  EXPECT_EQ(cfg.profileTool, "gperf");
  EXPECT_TRUE(cfg.console);
}

/* ----------------------------- CSV Path Warning ----------------------------- */

/**
 * @test The container warning follows where a --csv path resolves: a
 * relative path is judged from the working directory, a path is normalised
 * first, the mount is matched as a whole directory (a sibling such as
 * /workspace-old warns), and outside a container nothing warns
 */
TEST(PerfConfigTest, CsvContainerWarningFollowsTheResolvedPath) {
  using vernier::bench::detail::warnsOfContainerCsv;
  struct Case {
    const char* path;
    const char* workingDir;
    bool warns;
  };
  const Case CASES[] = {
      {"rows.csv", "/home/dev/workspace", false},
      {"out/../rows.csv", "/workspace/repo", false},
      {"/home/dev/rows.csv", "/tmp", false},
      {"/tmp/rows.csv", "/home/dev/workspace", true},
      {"rows.csv", "/tmp", true},
      {"../../tmp/rows.csv", "/home/dev", true},
      {"/home/../tmp/rows.csv", "/home/dev", true},
      {"/workspace/out/rows.csv", "/tmp", false},
      {"/workspace-old/rows.csv", "/tmp", true},
      {"/workspace2/out.csv", "/workspace", true},
      {"rows.csv", "/workspace-old", true},
      {"../workspace2/rows.csv", "/workspace/repo/..", true},
  };
  for (const Case& c : CASES) {
    SCOPED_TRACE(std::string(c.path) + " from " + c.workingDir);
    EXPECT_EQ(warnsOfContainerCsv(true, c.path, c.workingDir), c.warns);
    EXPECT_FALSE(warnsOfContainerCsv(false, c.path, c.workingDir));
  }

  // The parser asks it: CONTAINER=yes marks the process as in a container.
  const ScopedEnv inContainer("CONTAINER", "yes");
  PerfConfig cfg;
  ArgvBuilder args{"prog", "--csv", "/tmp/rows.csv"};
  StderrCapture capture;
  parsePerfFlags(cfg, args.argc(), args.argv());
  const std::string err = capture.text();
  EXPECT_NE(err.find("[csv] writing to '/tmp/rows.csv' inside a container"), std::string::npos)
      << err;
}

/* ----------------------------- Unknown Option Tests ----------------------------- */

/** @test Names a mistyped option in exactly one stderr line and still passes it through */
TEST(PerfConfigUnknownOptionTest, UnknownOptionWarnsOnceByName) {
  PerfConfig cfg;
  ArgvBuilder args{"prog", "--target-tmie", "60ms", "--cycles", "100"};

  StderrCapture capture;
  parsePerfFlags(cfg, args.argc(), args.argv());
  const std::string err = capture.text();

  EXPECT_EQ(countLines(err), 1u) << err;
  EXPECT_NE(err.find("'--target-tmie'"), std::string::npos) << err;
  EXPECT_EQ(cfg.cycles, 100);
  EXPECT_EQ(cfg.targetTimeUs, 0);
  ASSERT_EQ(*args.argc(), 3);
  EXPECT_STREQ(args.argv()[1], "--target-tmie");
  EXPECT_STREQ(args.argv()[2], "60ms");
}

/** @test Warns once per unknown option, each line naming its own option */
TEST(PerfConfigUnknownOptionTest, EachUnknownOptionGetsItsOwnLine) {
  PerfConfig cfg;
  ArgvBuilder args{"prog", "--bpf-dir", "offcpu", "--repeats", "4", "--no-such-thing"};

  StderrCapture capture;
  parsePerfFlags(cfg, args.argc(), args.argv());
  const std::string err = capture.text();

  EXPECT_EQ(countLines(err), 2u) << err;
  const std::size_t first = err.find("'--bpf-dir'");
  const std::size_t second = err.find("'--no-such-thing'");
  ASSERT_NE(first, std::string::npos) << err;
  ASSERT_NE(second, std::string::npos) << err;
  EXPECT_NE(err.find('\n', first), err.find('\n', second)) << err;
  EXPECT_EQ(cfg.repeats, 4);
}

/** @test Leaves GoogleTest's own options, positionals and short options unremarked */
TEST(PerfConfigUnknownOptionTest, GtestAndNonOptionArgsDoNotWarn) {
  PerfConfig cfg;
  ArgvBuilder args{"prog",
                   "--gtest_filter=Suite.*",
                   "--gtest_list_tests",
                   "--gtest_repeat=2",
                   "--help",
                   "positional",
                   "-v",
                   "--"};

  StderrCapture capture;
  parsePerfFlags(cfg, args.argc(), args.argv());
  const std::string err = capture.text();

  EXPECT_EQ(err, "");
  EXPECT_EQ(*args.argc(), 8);
}

/** @test Accepts every option the parser documents without a warning */
TEST(PerfConfigUnknownOptionTest, KnownOptionsDoNotWarn) {
  const ScopedEnv restoreScriptsDir("PERF_BPF_SCRIPTS", "");
  PerfConfig cfg;
  ArgvBuilder args{"prog",
                   "--cycles",
                   "100",
                   "--target-time",
                   "40ms",
                   "--repeats",
                   "3",
                   "--warmup",
                   "2",
                   "--threads",
                   "2",
                   "--msg-bytes",
                   "128",
                   "--console",
                   "--nonblocking",
                   "--min-level",
                   "DEBUG",
                   "--csv",
                   "/workspace/out.csv",
                   "--profile",
                   "perf",
                   "--profile-args",
                   "record",
                   "--bpf",
                   "offcpu,syslat",
                   "--bpf-scripts",
                   "/workspace/bpf",
                   "--artifact-root",
                   "/workspace/a",
                   "--profile-output-dir",
                   "/workspace/b",
                   "--profile-frequency",
                   "999",
                   "--profile-analyze",
                   "--profile-test-timeout",
                   "30",
                   "--quick"};

  StderrCapture capture;
  parsePerfFlags(cfg, args.argc(), args.argv());
  const std::string err = capture.text();

  EXPECT_EQ(err, "");
  EXPECT_EQ(*args.argc(), 1);
}

/** @test Each GPU numeric flag sets its field to the value given, 0 where the flag takes it */
TEST(PerfGpuConfigTest, NumericFlagsSetTheirFields) {
  PerfGpuConfig cfg;
  ArgvBuilder args{"prog", "--gpu-warmup",  "3",  "--gpu-device", "0", "--max-transfer-overhead",
                   "100",  "--min-speedup", "2.5"};
  cfg.deviceId = 7;
  parseGpuFlags(cfg, args.argc(), args.argv());
  EXPECT_EQ(cfg.gpuWarmup, 3);
  EXPECT_EQ(cfg.deviceId, 0);
  EXPECT_EQ(cfg.minSpeedupVsCpu, 2.5);
  EXPECT_EQ(cfg.maxTransferOverhead, 100.0);
  EXPECT_EQ(*args.argc(), 1);

  ArgvBuilder zero{"prog", "--min-speedup", "0"};
  parseGpuFlags(cfg, zero.argc(), zero.argv());
  EXPECT_EQ(cfg.minSpeedupVsCpu, 0.0);
}

/** @test A limit's flag asks for its check, also at the default value; no flag asks for neither */
TEST(PerfGpuConfigTest, ALimitsFlagIsARequestAtTheDefaultValueToo) {
  const PerfGpuConfig UNASKED;
  EXPECT_FALSE(UNASKED.checkSpeedup);
  EXPECT_FALSE(UNASKED.checkTransferOverhead);

  PerfGpuConfig speedup;
  ArgvBuilder one{"prog", "--min-speedup", "1.0"};
  parseGpuFlags(speedup, one.argc(), one.argv());
  EXPECT_EQ(speedup.minSpeedupVsCpu, UNASKED.minSpeedupVsCpu);
  EXPECT_TRUE(speedup.checkSpeedup);
  EXPECT_FALSE(speedup.checkTransferOverhead);

  PerfGpuConfig overhead;
  ArgvBuilder fifty{"prog", "--max-transfer-overhead", "50"};
  parseGpuFlags(overhead, fifty.argc(), fifty.argv());
  EXPECT_EQ(overhead.maxTransferOverhead, UNASKED.maxTransferOverhead);
  EXPECT_TRUE(overhead.checkTransferOverhead);
  EXPECT_FALSE(overhead.checkSpeedup);
}

/** @test Passes the GPU parser's options through silently so that parser can consume them */
TEST(PerfConfigUnknownOptionTest, GpuParserOptionsDoNotWarn) {
  PerfConfig cfg;
  ArgvBuilder args{"prog",    "--gpu-warmup",
                   "3",       "--gpu-device",
                   "0",       "--gpu-memory",
                   "unified", "--min-speedup",
                   "2.0",     "--max-transfer-overhead",
                   "50",      "--capture-um"};

  StderrCapture capture;
  parsePerfFlags(cfg, args.argc(), args.argv());
  const std::string err = capture.text();

  EXPECT_EQ(err, "");
  ASSERT_EQ(*args.argc(), 12);

  // The GPU parser consumes every one of them: the two lists agree.
  PerfGpuConfig gpuCfg;
  parseGpuFlags(gpuCfg, args.argc(), args.argv());
  EXPECT_EQ(*args.argc(), 1);
}

/* ----------------------------- PerfGpuConfig Tests ----------------------------- */

/**
 * @test Each of the four --gpu-memory values selects its strategy over the one
 * the config held, is consumed, and asks for no unified-memory counters.
 */
TEST(PerfGpuConfigTest, EachMemoryValueSelectsItsStrategy) {
  using Strategy = PerfGpuConfig::MemoryStrategy;
  const std::pair<const char*, Strategy> VALUES[] = {{"explicit", Strategy::Explicit},
                                                     {"unified", Strategy::Unified},
                                                     {"pinned", Strategy::Pinned},
                                                     {"mapped", Strategy::Mapped}};
  for (const auto& [VALUE, STRATEGY] : VALUES) {
    PerfGpuConfig cfg;
    cfg.memStrategy = STRATEGY == Strategy::Mapped ? Strategy::Explicit : Strategy::Mapped;
    ArgvBuilder args{"prog", "--gpu-memory", VALUE};
    parseGpuFlags(cfg, args.argc(), args.argv());

    EXPECT_EQ(cfg.memStrategy, STRATEGY) << VALUE;
    EXPECT_EQ(*args.argc(), 1) << VALUE;
    EXPECT_FALSE(cfg.captureUnifiedMemory) << VALUE;
  }
}

/**
 * @test Any other --gpu-memory value (a misspelling, another case, a name the
 * flag does not take, an empty one) exits 2 naming the value and the four.
 */
TEST(PerfGpuConfigTest, AnUnknownMemoryValueExits) {
  const std::string SAVED = GTEST_FLAG_GET(death_test_style);
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  for (const char* VALUE : {"pinnned", "Unified", "managed", ""}) {
    EXPECT_EXIT(parseGpuMemoryThenExit(VALUE), ::testing::ExitedWithCode(2),
                std::string("--gpu-memory: '") + VALUE +
                    "' is not a memory strategy \\(explicit, unified, pinned or mapped\\)")
        << "'" << VALUE << "'";
  }
  GTEST_FLAG_SET(death_test_style, SAVED);
}

/** @test --capture-um asks for unified-memory counters and leaves the memory strategy as it was */
TEST(PerfGpuConfigTest, CaptureUmAsksForCounters) {
  PerfGpuConfig cfg;
  ArgvBuilder args{"prog", "--capture-um"};
  parseGpuFlags(cfg, args.argc(), args.argv());

  EXPECT_TRUE(cfg.captureUnifiedMemory);
  EXPECT_EQ(cfg.memStrategy, PerfGpuConfig::MemoryStrategy::Explicit);
}

/** @test Given together, the strategy and the request each set their own field */
TEST(PerfGpuConfigTest, StrategyAndRequestAreSeparate) {
  PerfGpuConfig cfg;
  ArgvBuilder args{"prog", "--gpu-memory", "unified", "--capture-um"};
  parseGpuFlags(cfg, args.argc(), args.argv());

  EXPECT_EQ(cfg.memStrategy, PerfGpuConfig::MemoryStrategy::Unified);
  EXPECT_TRUE(cfg.captureUnifiedMemory);
}

/** @test fromPerfConfig() reads "unified" in the profile args as the Unified strategy only */
TEST(PerfGpuConfigTest, ProfileArgsHintSelectsTheStrategyOnly) {
  PerfConfig base;
  base.profileArgs = "unified";
  const PerfGpuConfig gpu = PerfGpuConfig::fromPerfConfig(base);

  EXPECT_EQ(gpu.memStrategy, PerfGpuConfig::MemoryStrategy::Unified);
  EXPECT_FALSE(gpu.captureUnifiedMemory);
}
