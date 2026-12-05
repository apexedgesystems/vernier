/**
 * @file MonitorConfig_uTest.cpp
 * @brief Unit tests for vernier::monitor::configFromEnv(), one case per
 * variable it reads.
 *
 * Each case starts with none of the five variables set and leaves them as it
 * found them.
 */

#include "src/monitor/inc/MonitorConfig.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdlib>

#include <optional>
#include <string>
#include <utility>
#include <vector>

using vernier::monitor::AlertLevel;
using vernier::monitor::configFromEnv;
using vernier::monitor::MonitorConfig;
using vernier::monitor::roundUpPow2;
using vernier::monitor::SINK_CONSOLE;
using vernier::monitor::SINK_FILE;
using vernier::monitor::SINK_NONE;

namespace {

/* ----------------------------- Test Fixture ----------------------------- */

/** @brief The variables configFromEnv() reads. */
constexpr const char* VARIABLES[] = {"VERNIER_MONITOR", "VERNIER_MONITOR_DISABLE",
                                     "VERNIER_MONITOR_FILE", "VERNIER_MONITOR_CONSOLE",
                                     "VERNIER_MONITOR_QUEUE"};

/** @brief Clears the five variables for each case and restores them after it. */
class MonitorConfigTest : public ::testing::Test {
protected:
  void SetUp() override {
    for (const char* name : VARIABLES) {
      const char* value = std::getenv(name);
      saved_.emplace_back(name,
                          value != nullptr ? std::optional<std::string>(value) : std::nullopt);
      ::unsetenv(name);
    }
  }

  void TearDown() override {
    for (const auto& [name, value] : saved_) {
      if (value) {
        ::setenv(name, value->c_str(), 1);
      } else {
        ::unsetenv(name);
      }
    }
  }

  /** @brief configFromEnv() with @p name set to @p value; @p name is unset again after. */
  static MonitorConfig with(const char* name, const char* value) {
    ::setenv(name, value, 1);
    MonitorConfig cfg = configFromEnv();
    ::unsetenv(name);
    return cfg;
  }

private:
  std::vector<std::pair<const char*, std::optional<std::string>>> saved_;
};

} // namespace

/* ----------------------------- configFromEnv ----------------------------- */

/** @test With none of the variables set: enabled, console sink at INFO, no file, 4096 cells. */
TEST_F(MonitorConfigTest, NothingSetGivesTheDefaults) {
  const MonitorConfig CFG = configFromEnv();

  EXPECT_TRUE(CFG.enabled);
  EXPECT_EQ(int{CFG.sinks}, SINK_CONSOLE);
  EXPECT_EQ(CFG.filePath, "");
  EXPECT_EQ(CFG.consoleLevel, AlertLevel::INFO);
  EXPECT_EQ(CFG.fileLevel, AlertLevel::INFO);
  EXPECT_EQ(CFG.queueCapacity, 4096U);
}

/**
 * @test VERNIER_MONITOR: 0, false, off, no and an empty value disable; any
 * other value enables, FALSE and Off included, as the comparison is exact.
 */
TEST_F(MonitorConfigTest, MonitorVariableEnablesOrDisables) {
  const std::pair<const char*, bool> VALUES[] = {{"0", false},  {"false", false}, {"off", false},
                                                 {"no", false}, {"", false},      {"1", true},
                                                 {"yes", true}, {"FALSE", true},  {"Off", true}};
  for (const auto& [VALUE, ENABLED] : VALUES) {
    EXPECT_EQ(with("VERNIER_MONITOR", VALUE).enabled, ENABLED) << "'" << VALUE << "'";
  }
}

/**
 * @test VERNIER_MONITOR_DISABLE: a true value disables, even under
 * VERNIER_MONITOR=1; 0 does not.
 */
TEST_F(MonitorConfigTest, DisableVariableOverridesMonitor) {
  ::setenv("VERNIER_MONITOR", "1", 1);

  EXPECT_FALSE(with("VERNIER_MONITOR_DISABLE", "1").enabled);
  EXPECT_TRUE(with("VERNIER_MONITOR_DISABLE", "0").enabled);
}

/**
 * @test VERNIER_MONITOR_FILE: a path adds the file sink beside the console; an
 * empty one adds none.
 */
TEST_F(MonitorConfigTest, FileVariableAddsTheFileSink) {
  const MonitorConfig CFG = with("VERNIER_MONITOR_FILE", "/tmp/run.vmon");
  EXPECT_EQ(CFG.filePath, "/tmp/run.vmon");
  EXPECT_EQ(int{CFG.sinks}, SINK_CONSOLE | SINK_FILE);

  const MonitorConfig EMPTY = with("VERNIER_MONITOR_FILE", "");
  EXPECT_EQ(EMPTY.filePath, "");
  EXPECT_EQ(int{EMPTY.sinks}, SINK_CONSOLE);
}

/**
 * @test VERNIER_MONITOR_CONSOLE: off and OFF remove the console sink; a level
 * name sets the console's minimum level, not the file's; an unknown name keeps
 * INFO.
 */
TEST_F(MonitorConfigTest, ConsoleVariableSetsTheLevelOrRemovesTheSink) {
  struct Row {
    const char* value;
    int sinks;
    AlertLevel level;
  };
  const Row ROWS[] = {{"off", SINK_NONE, AlertLevel::INFO},
                      {"OFF", SINK_NONE, AlertLevel::INFO},
                      {"WARNING", SINK_CONSOLE, AlertLevel::WARNING},
                      {"warn", SINK_CONSOLE, AlertLevel::WARNING},
                      {"CRITICAL", SINK_CONSOLE, AlertLevel::CRITICAL},
                      {"verbose", SINK_CONSOLE, AlertLevel::INFO}};
  for (const Row& row : ROWS) {
    const MonitorConfig CFG = with("VERNIER_MONITOR_CONSOLE", row.value);
    EXPECT_EQ(int{CFG.sinks}, row.sinks) << row.value;
    EXPECT_EQ(CFG.consoleLevel, row.level) << row.value;
    EXPECT_EQ(CFG.fileLevel, AlertLevel::INFO) << row.value;
  }
}

/**
 * @test VERNIER_MONITOR_QUEUE: a positive count is rounded up to a power of
 * two of at least 64; zero, a negative count and text keep 4096.
 */
TEST_F(MonitorConfigTest, QueueVariableSetsTheCapacity) {
  const std::pair<const char*, std::size_t> VALUES[] = {
      {"8192", 8192}, {"5000", 8192}, {"10", 64}, {"0", 4096}, {"-3", 4096}, {"many", 4096}};
  for (const auto& [VALUE, CAPACITY] : VALUES) {
    EXPECT_EQ(with("VERNIER_MONITOR_QUEUE", VALUE).queueCapacity, CAPACITY) << "'" << VALUE << "'";
  }
}

/** @test Rounds up to a power of two of at least its minimum: 64 unless given another */
TEST(RoundUpPow2Test, TakesItsMinimum) {
  EXPECT_EQ(roundUpPow2(10), 64u);
  EXPECT_EQ(roundUpPow2(64), 64u);
  EXPECT_EQ(roundUpPow2(65), 128u);
  EXPECT_EQ(roundUpPow2(1, 2), 2u);
  EXPECT_EQ(roundUpPow2(3, 2), 4u);
  EXPECT_EQ(roundUpPow2(100, 2), 128u);
}

/**
 * @test VERNIER_MONITOR_QUEUE above 2^20 cells, one past it and one past a
 * long included, is clamped to 2^20 with one stderr line naming the variable,
 * its value and the bound; 2^20 itself is taken as given, silently.
 */
TEST_F(MonitorConfigTest, QueueFromEnvironmentIsClamped) {
  constexpr std::size_t MAX = std::size_t{1} << 20;
  for (const char* VALUE : {"1048577", "2000000", "99999999999999999999999"}) {
    ::testing::internal::CaptureStderr();
    const MonitorConfig CFG = with("VERNIER_MONITOR_QUEUE", VALUE);
    const std::string SAID = ::testing::internal::GetCapturedStderr();
    EXPECT_EQ(CFG.queueCapacity, MAX) << "'" << VALUE << "'";
    EXPECT_EQ(SAID, std::string("vernier::monitor: VERNIER_MONITOR_QUEUE=") + VALUE +
                        " is more than 1048576 cells; using 1048576\n");
  }
  ::testing::internal::CaptureStderr();
  EXPECT_EQ(with("VERNIER_MONITOR_QUEUE", "1048576").queueCapacity, MAX);
  EXPECT_EQ(::testing::internal::GetCapturedStderr(), "");
}
