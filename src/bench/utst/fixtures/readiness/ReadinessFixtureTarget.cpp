/**
 * @file ReadinessFixtureTarget.cpp
 * @brief A benchmark with two guarded cases and one bare case, for the
 * readiness CLI tests.
 *
 * Built for the tests only, never installed. The guarded cases create their
 * profiler through the profiler guard, so a --profile request is decided,
 * reported and, when it can run, attached exactly as in any benchmark; two
 * cases show that one decision serves every case of a run. The third case is
 * built without the guard and creates no profiler: run alone, it shows what a
 * run reports when no case could be profiled. A fourth, disabled, measures
 * twice; only a run that asks for it (--gtest_also_run_disabled_tests) runs
 * it, so the other runs launch what they launch without it. A fifth,
 * disabled too, checks what the deprecated globalPerfConfig() returns in a
 * PERF_MAIN() benchmark.
 */

#include "src/bench/inc/Perf.hpp"

#include <cstdint>

PERF_TEST(ReadinessFixture, First) {
  UB_PERF_GUARD(perf);
  volatile std::uint64_t acc = 0;
  perf.throughputLoop([&] { acc = acc + 1; });
}

PERF_TEST(ReadinessFixture, Second) {
  UB_PERF_GUARD(perf);
  volatile std::uint64_t acc = 0;
  perf.throughputLoop([&] { acc = acc + 2; });
}

PERF_TEST(ReadinessFixture, Bare) {
  UB_PERF_GUARD_NOPROFILE(perf);
  volatile std::uint64_t acc = 0;
  perf.throughputLoop([&] { acc = acc + 3; });
}

PERF_TEST(ReadinessFixture, DISABLED_TwoWindows) {
  UB_PERF_GUARD(perf);
  volatile std::uint64_t acc = 0;
  perf.throughputLoop([&] { acc = acc + 4; }, "first");
  perf.throughputLoop([&] { acc = acc + 5; }, "second");
}

// globalPerfConfig() is deprecated and still ships: this case checks it.
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
PERF_TEST(ReadinessFixture, DISABLED_GlobalConfigIsTheParsedOne) {
  EXPECT_EQ(vernier::bench::globalPerfConfig(), &vernier::bench::detail::getPerfConfig());
}
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

PERF_MAIN()
