/**
 * @file PerfRowSnapshots_uTest.cpp
 * @brief The environment snapshots a measured window costs: none. Whether
 * Nsight Compute profiles the process is one answer for the process, taken
 * before a profiler starts, not a snapshot of the environment for each row
 * the harness publishes inside the window.
 *
 * The program counts snapshots by counting geteuid(2):
 * ReadinessContext::capture() calls it once for each snapshot, and nothing
 * else a measured window runs calls it. The program's own geteuid() takes
 * those calls from libbench, as the executable's definition comes first, and
 * returns the kernel's answer.
 */

#include <gtest/gtest.h>

#include <sys/syscall.h>
#include <unistd.h>

#include <atomic>
#include <cstdlib>
#include <memory>

#include "src/bench/inc/Perf.hpp"
#include "src/bench/inc/ProfilerReadiness.hpp"
#include "src/bench/utst/ScopedEnv.hpp"

namespace {

/// Calls of geteuid() in this process.
std::atomic<unsigned long> g_geteuidCalls{0};

} // namespace

extern "C" uid_t geteuid() noexcept {
  g_geteuidCalls.fetch_add(1, std::memory_order_relaxed);
  return static_cast<uid_t>(::syscall(SYS_geteuid));
}

namespace {

using vernier::bench::PerfCase;
using vernier::bench::PerfConfig;
using vernier::bench::Stats;
using vernier::bench::test::ScopedEnv;

/** @brief A short measurement: one call a repeat, three repeats, no warmup. */
PerfConfig shortConfig() {
  PerfConfig cfg;
  cfg.cycles = 1;
  cfg.repeats = 3;
  cfg.warmup = 0;
  return cfg;
}

/**
 * @brief The snapshots taken inside @p pc's measured windows, from where its
 * before hook returns to where its after hook starts, summed over the windows.
 */
struct WindowSnapshots {
  unsigned long atStart = 0;
  unsigned long inWindows = 0;
  int windows = 0;

  void attach(PerfCase& pc) {
    pc.setBeforeMeasureHook(
        [this](const PerfCase&) { atStart = g_geteuidCalls.load(std::memory_order_relaxed); });
    pc.setAfterMeasureHook([this](const PerfCase&, const Stats&) {
      inWindows += g_geteuidCalls.load(std::memory_order_relaxed) - atStart;
      ++windows;
    });
  }
};

} // namespace

/**
 * @test Once the process has its answer, a measured window takes no
 * snapshot, and an Nsight session's variable set after it changes nothing:
 * the rows of two measurements stay timed. The answer and the run's metadata
 * are taken before any row, as Profiler::make() takes them.
 */
TEST(RowSnapshots, PublishedRowTakesNoSnapshot) {
  const ScopedEnv WRAP("VERNIER_EXTERNAL_WRAP", nullptr);
  const ScopedEnv NSYS("NSYS_PROFILING_SESSION_ID", nullptr);
  const ScopedEnv NCU("NV_NSIGHT_INJECTION_PORT_BASE", nullptr);
  // The count sees libbench's snapshots: one taken on purpose counts one.
  const unsigned long BEFORE = g_geteuidCalls.load(std::memory_order_relaxed);
  (void)vernier::bench::ReadinessContext::capture();
  ASSERT_EQ(g_geteuidCalls.load(std::memory_order_relaxed) - BEFORE, 1U);
  (void)vernier::bench::captureMetadata(/*cacheMetadata=*/true);
  ASSERT_FALSE(vernier::bench::profiledByNcu());

  const ScopedEnv LATER_NCU("NV_NSIGHT_INJECTION_PORT_BASE", "49152");
  PerfCase pc{"RowSnapshots.Steady", shortConfig()};
  WindowSnapshots counted;
  counted.attach(pc);
  volatile int sink = 0;
  const auto BODY = [&] { sink = sink + 1; };
  (void)pc.measured(BODY, "first");
  (void)pc.measured(BODY, "second");

  EXPECT_EQ(counted.windows, 2);
  EXPECT_EQ(counted.inWindows, 0U) << "environment snapshots inside the two windows";
  const auto ROWS = vernier::bench::PerfRegistry::instance().summary();
  ASSERT_GE(ROWS.size(), 2U);
  EXPECT_TRUE(ROWS[ROWS.size() - 2].timed);
  EXPECT_TRUE(ROWS.back().timed);
}

namespace {

/**
 * @brief In this process: Profiler::make() for a no-op profiler, with nothing
 * to start, then one measured window; 0 when that window took no snapshot.
 */
int firstProfiledWindow() {
  PerfConfig cfg = shortConfig();
  cfg.profileTool = "cupti";
  const std::unique_ptr<vernier::bench::Profiler> PROFILER =
      vernier::bench::Profiler::make(cfg, "RowSnapshots.First");
  PerfCase pc{"RowSnapshots.First", cfg};
  WindowSnapshots counted;
  counted.attach(pc);
  volatile int sink = 0;
  (void)pc.measured([&] { sink = sink + 1; }, "first");
  return counted.windows == 1 && counted.inWindows == 0 ? 0 : 1;
}

} // namespace

/**
 * @test In a process of its own, a profiled case's first window takes no
 * snapshot: Profiler::make() takes the process's answer before it starts a
 * profiler, as it takes the run's metadata.
 */
TEST(RowSnapshots, ProfiledProcessAnswersBeforeItsFirstWindow) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(std::_Exit(firstProfiledWindow()), ::testing::ExitedWithCode(0), "");
}
