/**
 * @file PerfCaseHooks_uTest.cpp
 * @brief The order of a PerfCase's hooks around its measurement: the end hook
 * once the last measured call has returned, before the summary, the row's
 * line and the row; the after hook once the row is published.
 *
 * Each hook records how many rows the registry had published when it ran,
 * and the end hook writes a marker to stdout, so a hook's place is read
 * against the row and against the line the harness prints for it.
 */

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdio>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "src/bench/inc/Perf.hpp"

namespace {

using vernier::bench::PerfCase;
using vernier::bench::PerfConfig;
using vernier::bench::PerfRegistry;
using vernier::bench::Profiler;
using vernier::bench::ProfilerRegistry;
using vernier::bench::ReadinessCause;
using vernier::bench::ReadinessContext;
using vernier::bench::ReadinessRequest;
using vernier::bench::ReadinessResult;
using vernier::bench::Stats;

/// What the end hook prints, to place it against the harness's line.
constexpr const char* END_MARK = "<end hook>";

/** @brief Rows the registry has published so far. */
std::size_t published() { return PerfRegistry::instance().summary().size(); }

/** @brief A short measurement: 20 calls a repeat, three repeats, no warmup. */
PerfConfig shortConfig() {
  PerfConfig cfg;
  cfg.cycles = 20;
  cfg.repeats = 3;
  cfg.warmup = 0;
  cfg.threads = 2;
  return cfg;
}

/** @brief A hook's name and the rows published when it ran, e.g. "end 4". */
std::string at(const char* hook) { return std::string{hook} + " " + std::to_string(published()); }

/** @brief Hooks that append at() to @p log; the end hook also prints END_MARK. */
void logHooks(PerfCase& pc, std::vector<std::string>& log) {
  pc.setBeforeMeasureHook([&log](const PerfCase&) { log.push_back(at("before")); });
  pc.setEndMeasureHook([&log](const PerfCase&) {
    log.push_back(at("end"));
    std::printf("%s\n", END_MARK);
  });
  pc.setAfterMeasureHook([&log](const PerfCase&, const Stats&) { log.push_back(at("after")); });
  pc.setAbortMeasureHook([&log](const PerfCase&) { log.push_back(at("abort")); });
}

/** @brief The hooks a measurement that publishes its row runs, from @p rows published. */
std::vector<std::string> publishedOrder(std::size_t rows) {
  return {"before " + std::to_string(rows), "end " + std::to_string(rows),
          "after " + std::to_string(rows + 1)};
}

/** @brief Where @p text has the end hook's mark and the line printed for @p testName. */
void expectMarkBeforeLine(const std::string& text, const std::string& testName) {
  const std::size_t MARK = text.find(END_MARK);
  const std::size_t LINE = text.find("[" + testName + "]");
  ASSERT_NE(MARK, std::string::npos) << text;
  ASSERT_NE(LINE, std::string::npos) << text;
  EXPECT_LT(MARK, LINE) << "the end hook ran after the measurement's line was printed:\n" << text;
}

/** @brief What the end hook throws, with a mark to recognise it by. */
struct EndFailed {
  int mark = 0;
};

} // namespace

/**
 * @test measured(): the end hook runs once the calls are done and before the
 * row is published or its line printed; the after hook follows the row.
 */
TEST(PerfCaseHookOrderTest, EndHookPrecedesSummaryAndRow) {
  std::vector<std::string> log;
  PerfCase pc{"PerfCaseHookOrderTest.Measured", shortConfig()};
  logHooks(pc, log);
  const std::size_t ROWS = published();

  testing::internal::CaptureStdout();
  (void)pc.measured([] {});
  const std::string PRINTED = testing::internal::GetCapturedStdout();

  EXPECT_EQ(log, publishedOrder(ROWS));
  expectMarkBeforeLine(PRINTED, "PerfCaseHookOrderTest.Measured");
  (void)PerfRegistry::instance().takeAll();
}

/** @test contentionRun(): the same order, the end hook after the last repeat's workers. */
TEST(PerfCaseHookOrderTest, ContentionEndHookPrecedesSummaryAndRow) {
  std::vector<std::string> log;
  PerfCase pc{"PerfCaseHookOrderTest.Contention", shortConfig()};
  logHooks(pc, log);
  const std::size_t ROWS = published();

  testing::internal::CaptureStdout();
  (void)pc.contentionRun([] {});
  const std::string PRINTED = testing::internal::GetCapturedStdout();

  EXPECT_EQ(log, publishedOrder(ROWS));
  expectMarkBeforeLine(PRINTED, "PerfCaseHookOrderTest.Contention");
  (void)PerfRegistry::instance().takeAll();
}

/**
 * @test An end hook that throws ends the measurement as the callback's
 * exception does: the abort hook, no row, no after hook, the exception at the
 * caller; the case then measures again through every hook.
 */
TEST(PerfCaseHookOrderTest, EndHookThatThrowsEndsTheMeasurement) {
  for (const bool CONTENTION : {false, true}) {
    std::vector<std::string> log;
    PerfCase pc{"PerfCaseHookOrderTest.EndThrows", shortConfig()};
    logHooks(pc, log);
    pc.setEndMeasureHook([&log](const PerfCase&) {
      log.push_back(at("end"));
      throw EndFailed{5};
    });
    const std::size_t ROWS = published();
    try {
      if (CONTENTION) {
        (void)pc.contentionRun([] {});
      } else {
        (void)pc.measured([] {});
      }
      ADD_FAILURE() << "the end hook's exception did not reach the caller";
    } catch (const EndFailed& failed) {
      EXPECT_EQ(failed.mark, 5) << "another exception reached the caller";
    }
    const std::string R = std::to_string(ROWS);
    EXPECT_EQ(log, (std::vector<std::string>{"before " + R, "end " + R, "abort " + R}))
        << (CONTENTION ? "contentionRun()" : "measured()");
    EXPECT_EQ(published(), ROWS) << "the failed measurement published a row";

    log.clear();
    pc.setEndMeasureHook([&log](const PerfCase&) { log.push_back(at("end")); });
    testing::internal::CaptureStdout();
    if (CONTENTION) {
      (void)pc.contentionRun([] {});
    } else {
      (void)pc.measured([] {});
    }
    (void)testing::internal::GetCapturedStdout();
    EXPECT_EQ(log, publishedOrder(ROWS)) << (CONTENTION ? "contentionRun()" : "measured()");
    (void)PerfRegistry::instance().takeAll();
  }
}

/** @test A callback that throws ends the measurement before its end: no end hook, the abort hook.
 */
TEST(PerfCaseHookOrderTest, CallbackThatThrowsRunsNoEndHook) {
  std::vector<std::string> log;
  PerfCase pc{"PerfCaseHookOrderTest.CallbackThrows", shortConfig()};
  logHooks(pc, log);
  const std::size_t ROWS = published();
  EXPECT_THROW((void)pc.measured([] { throw EndFailed{1}; }), EndFailed);
  const std::string R = std::to_string(ROWS);
  EXPECT_EQ(log, (std::vector<std::string>{"before " + R, "abort " + R}));
}

/* ----------------------------- Through attachProfilerHooks() ----------------------------- */

namespace {

/** @brief The hooks a profiler of the hook-order backend saw. */
std::vector<std::string>& profilerLog() {
  static std::vector<std::string> log;
  return log;
}

/** @brief A profiler that records each of its hooks, as a backend that collects would run them. */
class HookOrderProfiler final : public Profiler {
public:
  std::string toolName() const noexcept override { return "hook-order"; }
  std::string artifactDir() const noexcept override { return "hook-order-dir"; }
  void beforeMeasure() override { profilerLog().push_back(at("before")); }
  void endMeasure() noexcept override {
    try {
      profilerLog().push_back(at("end"));
    } catch (...) {
      // Unrecorded: the missing entry fails the test that looks for it.
    }
  }
  void afterMeasure(const Stats& /*s*/) override { profilerLog().push_back(at("after")); }
  void abortMeasure() noexcept override {
    try {
      profilerLog().push_back(at("abort"));
    } catch (...) {
      // Unrecorded, as above.
    }
  }
};

/** @brief Registers, for one test, a backend whose request always runs. */
class HookOrderBackend {
public:
  static constexpr const char* NAME = "hook-order";
  HookOrderBackend() {
    ProfilerRegistry::instance().registerReadinessBackend(
        NAME,
        [](const ReadinessRequest&, const ReadinessContext&) {
          return vernier::bench::readinessResult(ReadinessCause::READY, "always ready", "");
        },
        [](const PerfConfig&, const std::string&, const ReadinessResult&) {
          return std::unique_ptr<Profiler>(std::make_unique<HookOrderProfiler>());
        },
        "");
  }
  ~HookOrderBackend() { ProfilerRegistry::instance().unregisterBackend(NAME); }
  HookOrderBackend(const HookOrderBackend&) = delete;
  HookOrderBackend& operator=(const HookOrderBackend&) = delete;
};

} // namespace

/**
 * @test attachProfilerHooks(): the profiler's endMeasure() runs before the row
 * is published, its afterMeasure() after it, and the row then names the
 * profiler and its folder.
 */
TEST(ProfilerHookOrderTest, AttachedProfilerEndsItsWindowBeforeTheRow) {
  const HookOrderBackend BACKEND;
  (void)PerfRegistry::instance().takeAll();
  profilerLog().clear();
  PerfConfig cfg = shortConfig();
  cfg.profileTool = HookOrderBackend::NAME;
  PerfCase pc = vernier::bench::makePerfCaseWithProfiler("ProfilerHookOrderTest.Attached", cfg);
  const std::size_t ROWS = published();

  testing::internal::CaptureStdout();
  (void)pc.measured([] {});
  (void)testing::internal::GetCapturedStdout();

  EXPECT_EQ(profilerLog(), publishedOrder(ROWS));
  const std::optional<vernier::bench::PerfRow> ROW = PerfRegistry::instance().take();
  ASSERT_TRUE(ROW.has_value());
  EXPECT_EQ(ROW->profileTool.value_or(""), "hook-order");
  EXPECT_EQ(ROW->profileDir.value_or(""), "hook-order-dir");
}
