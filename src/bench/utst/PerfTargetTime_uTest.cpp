/**
 * @file PerfTargetTime_uTest.cpp
 * @brief --target-time building blocks: the duration parser and the
 * calibration math (pure functions; the timed path is exercised live).
 */
#include <gtest/gtest.h>

#include "src/bench/inc/PerfConfig.hpp"
#include "src/bench/inc/PerfHarness.hpp"
#include "src/bench/inc/PerfRegistry.hpp"

#include <chrono>
#include <cstdint>
#include <thread>
#include <vector>

namespace {

using vernier::bench::calibratedCycles;
using vernier::bench::parseDurationUs;

TEST(ParseDurationUs, SuffixesAndBareMilliseconds) {
  EXPECT_EQ(parseDurationUs("500us"), 500);
  EXPECT_EQ(parseDurationUs("250ms"), 250000);
  EXPECT_EQ(parseDurationUs("2s"), 2000000);
  EXPECT_EQ(parseDurationUs("100"), 100000); // bare number = milliseconds
  EXPECT_EQ(parseDurationUs("0.5s"), 500000);
  EXPECT_EQ(parseDurationUs("1.5ms"), 1500);
}

TEST(ParseDurationUs, RejectsGarbage) {
  EXPECT_EQ(parseDurationUs(""), -1);
  EXPECT_EQ(parseDurationUs("abc"), -1);
  EXPECT_EQ(parseDurationUs("10xs"), -1);
  EXPECT_EQ(parseDurationUs("-5ms"), -1);
  EXPECT_EQ(parseDurationUs("0"), -1);
  EXPECT_EQ(parseDurationUs("ms"), -1);
}

/** @test The number is checked before it is converted: only digits with an optional fraction */
TEST(ParseDurationUs, RejectsWhatIsNotADecimalNumber) {
  for (const char* TEXT : {" 5ms", "+5ms", "1e3ms", "0x10ms", "nan", "inf", "nanms", "infs",
                           "1.2.3s", "99999999999999999999s"}) {
    EXPECT_EQ(parseDurationUs(TEXT), -1) << "'" << TEXT << "'";
  }
  EXPECT_EQ(parseDurationUs("0.5us"), 0); // under a microsecond
  EXPECT_EQ(parseDurationUs(".5s"), 500000);
}

TEST(CalibratedCycles, TargetOverEstimate) {
  EXPECT_EQ(calibratedCycles(100000, 10.0), 10000); // 100ms of 10us calls
  EXPECT_EQ(calibratedCycles(1000, 1.0), 1000);
}

TEST(CalibratedCycles, ClampsBothEnds) {
  EXPECT_EQ(calibratedCycles(10, 1000.0), 1);               // floor
  EXPECT_EQ(calibratedCycles(60000, 200000.0), 1);          // 60ms target, 200ms call
  EXPECT_EQ(calibratedCycles(5000, 1000.0), 5);             // below ten is not rounded up
  EXPECT_EQ(calibratedCycles(2000000000, 0.001), 50000000); // ceiling
  // Sub-precision estimates hit the safety floor rather than exploding.
  EXPECT_EQ(calibratedCycles(1000, 0.0), 1000000);
}

} // namespace

/* ----------------------------- API Tests ----------------------------- */

/** @test Sizes a tens-of-nanoseconds operation so one repeat spans about the requested time */
TEST(PerfCaseTargetTimeTest, FastOperationRoundNearTarget) {
  constexpr int TARGET_US = 40000;
  constexpr int REPEATS = 5;
  vernier::bench::PerfConfig cfg;
  cfg.targetTimeUs = TARGET_US;
  cfg.repeats = REPEATS;

  // Sixteen xorshift steps through a volatile: tens of nanoseconds per call,
  // about what the two clock reads around a single timed call cost.
  volatile std::uint64_t state = 88172645463325252ULL;
  const auto op = [&] {
    for (int i = 0; i < 16; ++i) {
      std::uint64_t x = state;
      x ^= x << 13;
      x ^= x >> 7;
      x ^= x << 17;
      state = x;
    }
  };

  // Bring the core out of idle first, as a benchmark's warmup phase does;
  // otherwise the sample measures the frequency ramp, not the operation.
  const auto spinUntil = std::chrono::steady_clock::now() + std::chrono::milliseconds(20);
  while (std::chrono::steady_clock::now() < spinUntil) {
    op();
  }

  vernier::bench::PerfCase perf{"TargetTime.FastOperation", cfg};
  const auto begin = std::chrono::steady_clock::now();
  const vernier::bench::PerfResult result = perf.throughputLoop(op);
  const double wallUs =
      std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count();

  // One repeat = cycles x per-call median. A factor of four either way
  // absorbs scheduler noise; a miscalibration is off by an order of magnitude.
  const double roundUs = result.stats.median * static_cast<double>(perf.cycles());
  EXPECT_GT(roundUs, TARGET_US / 4.0) << "cycles=" << perf.cycles();
  EXPECT_LT(roundUs, TARGET_US * 4.0) << "cycles=" << perf.cycles();

  // Nominal run is calibration plus five 40 ms repeats (0.2 s).
  EXPECT_LT(wallUs, 1e6) << "cycles=" << perf.cycles();
}

/** @test Sizes the repeat from the operation's time when a calibration sample is stretched */
TEST(PerfCaseTargetTimeTest, StretchedCalibrationSampleKeepsTheRoundNearTarget) {
  constexpr int TARGET_US = 40000;
  constexpr int REPEATS = 5;
  vernier::bench::PerfConfig cfg;
  cfg.targetTimeUs = TARGET_US;
  cfg.repeats = REPEATS;

  // The calibration times batches of 1, 2, 4, ... calls, so the 100th call
  // falls in the batch of 64, a few microseconds of work. A 3 ms sleep there
  // stands for another thread holding the core: the sample's wall time counts
  // it as it counts a preemption, and the sample spans the calibration's 1 ms.
  constexpr long long STRETCHED_CALL = 100;
  volatile std::uint64_t state = 88172645463325252ULL;
  bool counting = false;
  long long calls = 0;
  const auto op = [&] {
    if (counting && ++calls == STRETCHED_CALL) {
      std::this_thread::sleep_for(std::chrono::milliseconds(3));
    }
    for (int i = 0; i < 16; ++i) {
      std::uint64_t x = state;
      x ^= x << 13;
      x ^= x >> 7;
      x ^= x << 17;
      state = x;
    }
  };

  const auto spinUntil = std::chrono::steady_clock::now() + std::chrono::milliseconds(20);
  while (std::chrono::steady_clock::now() < spinUntil) {
    op();
  }
  counting = true;

  vernier::bench::PerfCase perf{"TargetTime.StretchedSample", cfg};
  const vernier::bench::PerfResult result = perf.throughputLoop(op);

  // The same bounds as an unstretched calibration: sized from the stretched
  // sample, the round would be a few hundred times too short.
  const double roundUs = result.stats.median * static_cast<double>(perf.cycles());
  EXPECT_GT(roundUs, TARGET_US / 4.0) << "cycles=" << perf.cycles();
  EXPECT_LT(roundUs, TARGET_US * 4.0) << "cycles=" << perf.cycles();
}

/** @test Sizes the repeat from earlier samples when the last calibration sample is stretched */
TEST(PerfCaseTargetTimeTest, StretchedLastCalibrationSampleKeepsTheRoundNearTarget) {
  constexpr int TARGET_US = 40000;
  constexpr int REPEATS = 5;
  vernier::bench::PerfConfig cfg;
  cfg.targetTimeUs = TARGET_US;
  cfg.repeats = REPEATS;

  // Each call spins 5 us on the steady clock, so the calibration's batches
  // do not depend on the core: the batches of 64 (320 us) and 128 (640 us)
  // resolve, and the batch of 256 (1.28 ms) spans the 1 ms sample after them
  // and ends the doubling. Its first call, the 256th, sleeps 10 ms: another
  // thread's slice on the sample that ends the calibration.
  constexpr auto CALL = std::chrono::microseconds(5);
  constexpr long long STRETCHED_CALL = 256;
  long long calls = 0;
  const auto op = [&] {
    if (++calls == STRETCHED_CALL) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    const auto until = std::chrono::steady_clock::now() + CALL;
    while (std::chrono::steady_clock::now() < until) {
    }
  };

  vernier::bench::PerfCase perf{"TargetTime.StretchedLastSample", cfg};
  const vernier::bench::PerfResult result = perf.throughputLoop(op);

  // Sized from the last sample alone, about 44 us a call, the round would be
  // about a tenth of the target.
  const double roundUs = result.stats.median * static_cast<double>(perf.cycles());
  EXPECT_GT(roundUs, TARGET_US / 4.0) << "cycles=" << perf.cycles();
  EXPECT_LT(roundUs, TARGET_US * 4.0) << "cycles=" << perf.cycles();
}

/** @test Keeps sampling when a stretched first call spans the sample but not the target */
TEST(PerfCaseTargetTimeTest, StretchedFirstCallKeepsTheRoundNearTarget) {
  constexpr int TARGET_US = 40000;
  constexpr int REPEATS = 5;
  vernier::bench::PerfConfig cfg;
  cfg.targetTimeUs = TARGET_US;
  cfg.repeats = REPEATS;

  // Each call spins 300 us on the steady clock. The first call, the whole
  // first sample, sleeps 10 ms first: another thread's slice on a single call,
  // which then spans the 1 ms sample but not the 40 ms target. The batches of
  // 2 and 4 that follow resolve at 300 us a call.
  constexpr auto CALL = std::chrono::microseconds(300);
  bool first = true;
  const auto op = [&] {
    if (first) {
      first = false;
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    const auto until = std::chrono::steady_clock::now() + CALL;
    while (std::chrono::steady_clock::now() < until) {
    }
  };

  vernier::bench::PerfCase perf{"TargetTime.StretchedFirstCall", cfg};
  const vernier::bench::PerfResult result = perf.throughputLoop(op);

  // Sized from the first call alone, three cycles of 300 us, the round would
  // be under a millisecond.
  const double roundUs = result.stats.median * static_cast<double>(perf.cycles());
  EXPECT_GT(roundUs, TARGET_US / 4.0) << "cycles=" << perf.cycles();
  EXPECT_LT(roundUs, TARGET_US * 4.0) << "cycles=" << perf.cycles();
}

/**
 * @test Takes one more calibration sample when the only resolved sample before
 * the one that spans the sample is the first call, so two stretched calls in a
 * row do not size the repeats
 */
TEST(PerfCaseTargetTimeTest, StretchedFirstTwoCallsKeepTheRoundNearTarget) {
  constexpr int TARGET_US = 20000;
  constexpr int REPEATS = 3;
  vernier::bench::PerfConfig cfg;
  cfg.targetTimeUs = TARGET_US;
  cfg.repeats = REPEATS;

  // Each call spins 300 us on the steady clock. The first call sleeps 10 ms
  // first and the second 5 ms: the batch of 1 (10.3 ms) and the batch of 2
  // (5.6 ms, 2.8 ms a call) both resolve and span the 1 ms sample, and only
  // the batch of 4 (1.2 ms) shows the operation's 300 us.
  constexpr auto CALL = std::chrono::microseconds(300);
  long long calls = 0;
  const auto op = [&] {
    ++calls;
    if (calls == 1) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    } else if (calls == 2) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    const auto until = std::chrono::steady_clock::now() + CALL;
    while (std::chrono::steady_clock::now() < until) {
    }
  };

  vernier::bench::PerfCase perf{"TargetTime.StretchedFirstTwoCalls", cfg};
  const vernier::bench::PerfResult result = perf.throughputLoop(op);

  // Sized from the batch of 2, seven cycles, the round would be about 2 ms.
  const double roundUs = result.stats.median * static_cast<double>(perf.cycles());
  EXPECT_GT(roundUs, TARGET_US / 4.0) << "cycles=" << perf.cycles();
  EXPECT_LT(roundUs, TARGET_US * 4.0) << "cycles=" << perf.cycles();
  // The batches of 1, 2 and 4, then the measured calls.
  EXPECT_EQ(calls - static_cast<long long>(REPEATS) * perf.cycles(), 1 + 2 + 4);
}

/** @test Runs one cycle per repeat when a single call already exceeds the requested time */
TEST(PerfCaseTargetTimeTest, SlowOperationRunsOneCycle) {
  constexpr int REPEATS = 2;
  vernier::bench::PerfConfig cfg;
  cfg.targetTimeUs = 5000;
  cfg.repeats = REPEATS;

  int calls = 0;
  const auto op = [&] {
    ++calls;
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  };

  vernier::bench::PerfCase perf{"TargetTime.SlowOperation", cfg};
  (void)perf.throughputLoop(op);

  EXPECT_EQ(perf.cycles(), 1);
  // One calibration call, then one call per repeat.
  EXPECT_EQ(calls, 1 + REPEATS);
}

/**
 * @test Sizes each measurement of a case for its own operation: a 20 us and a
 * 1 us operation, then a 5 us worker, each get a round near the target, and
 * each row records the cycles it ran
 */
TEST(PerfCaseTargetTimeTest, SecondMeasurementGetsItsOwnWindow) {
  constexpr int TARGET_US = 20000;
  vernier::bench::PerfConfig cfg;
  cfg.targetTimeUs = TARGET_US;
  cfg.repeats = 3;
  cfg.threads = 1;
  const auto spinFor = [](std::chrono::microseconds duration) {
    const auto UNTIL = std::chrono::steady_clock::now() + duration;
    while (std::chrono::steady_clock::now() < UNTIL) {
    }
  };

  (void)vernier::bench::PerfRegistry::instance().takeAll();
  vernier::bench::PerfCase perf{"TargetTime.ThreeOperations", cfg};
  const vernier::bench::PerfResult TWENTY =
      perf.throughputLoop([&] { spinFor(std::chrono::microseconds(20)); }, "20us");
  const int TWENTY_CYCLES = perf.cycles();
  const vernier::bench::PerfResult ONE =
      perf.throughputLoop([&] { spinFor(std::chrono::microseconds(1)); }, "1us");
  const int ONE_CYCLES = perf.cycles();
  const vernier::bench::PerfResult FIVE =
      perf.contentionRun([&] { spinFor(std::chrono::microseconds(5)); }, "5us");
  const int FIVE_CYCLES = perf.cycles();
  const std::vector<vernier::bench::PerfRow> ROWS =
      vernier::bench::PerfRegistry::instance().takeAll();

  // Each round within the suite's factor of four of the target. Sized by the
  // first operation, the 1 us one would run a twentieth of the target; sized by
  // the one before it, the worker would run five times the target.
  const struct {
    const char* name;
    double medianUs;
    int cycles;
  } MEASURED[] = {{"20us", TWENTY.stats.median, TWENTY_CYCLES},
                  {"1us", ONE.stats.median, ONE_CYCLES},
                  {"5us", FIVE.stats.median, FIVE_CYCLES}};
  ASSERT_EQ(ROWS.size(), 3U);
  for (std::size_t i = 0; i < 3; ++i) {
    SCOPED_TRACE(MEASURED[i].name);
    const double ROUND_US = MEASURED[i].medianUs * static_cast<double>(MEASURED[i].cycles);
    EXPECT_GT(ROUND_US, TARGET_US / 4.0) << "cycles=" << MEASURED[i].cycles;
    EXPECT_LT(ROUND_US, TARGET_US * 4.0) << "cycles=" << MEASURED[i].cycles;
    EXPECT_EQ(ROWS[i].cycles, MEASURED[i].cycles);
  }
}
