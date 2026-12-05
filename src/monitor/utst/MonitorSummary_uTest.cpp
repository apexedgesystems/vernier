/**
 * @file MonitorSummary_uTest.cpp
 * @brief Unit tests for vernier::monitor::MonitorSummary.
 *
 * Notes:
 *  - Tests are platform-agnostic: assert invariants, not exact values.
 */

#include "src/monitor/inc/MonitorSummary.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include <algorithm>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using vernier::monitor::MonitorSummary;
using vernier::monitor::MonitorTag;
using vernier::monitor::Sample;
using vernier::monitor::SampleKind;
using vernier::monitor::ScopeStats;

/* ----------------------------- Default Construction ----------------------------- */

/** @test Empty summary has zero entries */
TEST(MonitorSummaryDefaultTest, EmptySummary) {
  const MonitorSummary SUMMARY;
  EXPECT_EQ(SUMMARY.size(), 0u);
}

/* ----------------------------- ScopeStats Method Tests ----------------------------- */

/** @test Takes an even count's median as the mean of the two middle values */
TEST(ScopeStatsTest, EvenCountMedianAveragesTheMiddlePair) {
  ScopeStats stats;
  for (const double V : {4.0, 1.0, 3.0, 2.0}) {
    stats.record(V, false);
  }
  EXPECT_DOUBLE_EQ(stats.median(), 2.5);
}

/** @test Takes P99 as the nearest rank: 198 of 1..200, 99 of 1..100, a lone value itself */
TEST(ScopeStatsTest, P99IsTheNearestRank) {
  const auto P99_OF_ONE_TO = [](int n) {
    ScopeStats stats;
    for (int v = n; v >= 1; --v) {
      stats.record(static_cast<double>(v), false);
    }
    return stats.p99();
  };
  EXPECT_DOUBLE_EQ(P99_OF_ONE_TO(200), 198.0);
  EXPECT_DOUBLE_EQ(P99_OF_ONE_TO(100), 99.0);

  // p99() copies and sorts this one value. Inlined here, g++ 13 and 14 at
  // -O3 report the memmove libstdc++ uses for more than one element as past
  // the end (-Warray-bounds, and with that off -Wstringop-overflow and
  // -Wstringop-overread); one element never takes that path. The three are
  // off for these three lines only.
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 11
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Warray-bounds"
#pragma GCC diagnostic ignored "-Wstringop-overflow"
#pragma GCC diagnostic ignored "-Wstringop-overread"
#endif
  ScopeStats lone;
  lone.record(7.5, false);
  EXPECT_DOUBLE_EQ(lone.p99(), 7.5);
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 11
#pragma GCC diagnostic pop
#endif
}

namespace {

/**
 * @brief The exact median and P99 of @p values, as ScopeStats computes them
 * while it keeps every value.
 */
std::pair<double, double> exactMedianAndP99(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  const std::size_t N = values.size();
  const double MEDIAN = N % 2 == 1 ? values[N / 2] : (values[N / 2 - 1] + values[N / 2]) / 2.0;
  const auto P99 = static_cast<std::size_t>(std::ceil(0.99 * static_cast<double>(N)) - 1);
  return {MEDIAN, values[std::min(P99, N - 1)]};
}

} // namespace

/** @test Keeps every value up to the cap: 4096 values give the exact median, one more the histogram
 */
TEST(ScopeStatsTest, KeepsEveryValueUpToTheCap) {
  ScopeStats stats;
  std::vector<double> all;
  for (std::size_t i = 0; i < ScopeStats::EXACT_VALUES; ++i) {
    const double V = 1.0 + static_cast<double>((i * 7919) % 4096) / 1000.0;
    stats.record(V, false);
    all.push_back(V);
  }
  EXPECT_EQ(stats.values.size(), ScopeStats::EXACT_VALUES);
  EXPECT_DOUBLE_EQ(stats.median(), exactMedianAndP99(all).first);
  EXPECT_DOUBLE_EQ(stats.p99(), exactMedianAndP99(all).second);

  stats.record(2.0, false);
  EXPECT_TRUE(stats.values.empty());
  EXPECT_EQ(stats.count, ScopeStats::EXACT_VALUES + 1);
  EXPECT_FALSE(stats.positiveBuckets.empty());
}

/**
 * @test Past the cap a row's storage stops growing with the count: 10^5
 * values store as much as 10^4 of the same spread; the count, sum and maximum
 * stay exact, and the median and P99 lie within 1/128 of the exact values
 */
TEST(ScopeStatsTest, StorageIsBoundedPastTheExactCap) {
  ScopeStats stats;
  std::vector<double> all;
  double sum = 0.0;
  const auto VALUE = [](std::size_t i) {
    return 0.25 + static_cast<double>((i * 7919) % 1000) / 9.7; // 1000 values, 0.25 to 103.2
  };
  std::size_t storedAt10k = 0;
  for (std::size_t i = 0; i < 100000; ++i) {
    const double V = VALUE(i);
    stats.record(V, false);
    all.push_back(V);
    sum += V;
    if (i + 1 == 10000) {
      storedAt10k = stats.storedValues();
    }
  }
  EXPECT_EQ(stats.storedValues(), storedAt10k);
  EXPECT_LT(storedAt10k, ScopeStats::EXACT_VALUES);
  EXPECT_EQ(stats.count, 100000u);
  EXPECT_EQ(stats.sum, sum);
  EXPECT_EQ(stats.maxVal, *std::max_element(all.begin(), all.end()));

  const auto [MEDIAN, P99] = exactMedianAndP99(all);
  EXPECT_NEAR(stats.median(), MEDIAN, MEDIAN / 128.0);
  EXPECT_NEAR(stats.p99(), P99, P99 / 128.0);
}

/**
 * @test Past the cap a value is its bucket's midpoint, within 1/128 at the
 * bottom of a bucket and at its top, and an even count's median is the mean
 * of the two middle values, from their own buckets
 */
TEST(ScopeStatsTest, BucketedValueIsItsBucketsMidpoint) {
  for (const double V : {0.5001, 0.50779}) {
    ScopeStats stats;
    for (std::size_t i = 0; i < 5000; ++i) {
      stats.record(V, false);
    }
    EXPECT_NEAR(stats.median(), V, V / 128.0) << V;
  }

  ScopeStats pair;
  for (std::size_t i = 0; i < 5000; ++i) {
    pair.record(1.0, false);
    pair.record(3.0, false);
  }
  EXPECT_NEAR(pair.median(), 2.0, 2.0 / 128.0);
}

/**
 * @test Past the cap a gauge's negative values, zeros and positive values keep
 * their order: the median and P99 of a spread across zero lie within 1/128 of
 * the exact values, and an infinity counts above every finite value
 */
TEST(ScopeStatsTest, NegativeValuesKeepTheirOrderPastTheCap) {
  ScopeStats stats;
  std::vector<double> all;
  for (std::size_t i = 0; i < 20000; ++i) {
    const double V = i % 10 == 0 ? 0.0 : static_cast<double>((i * 7919) % 2001) / 10.0 - 140.0;
    stats.record(V, false);
    all.push_back(V);
  }
  const auto [MEDIAN, P99] = exactMedianAndP99(all);
  ASSERT_LT(MEDIAN, 0.0);
  EXPECT_NEAR(stats.median(), MEDIAN, -MEDIAN / 128.0);
  EXPECT_NEAR(stats.p99(), P99, P99 / 128.0);
  EXPECT_GT(stats.zeros, 0u);

  for (int i = 0; i < 1000; ++i) {
    stats.record(std::numeric_limits<double>::infinity(), false);
  }
  EXPECT_EQ(stats.p99(), std::numeric_limits<double>::infinity());
  EXPECT_EQ(stats.maxVal, std::numeric_limits<double>::infinity());
}

/* ----------------------------- MonitorSummary Method Tests ----------------------------- */

/** @test Recording scope samples accumulates stats */
TEST(MonitorSummaryTest, ScopeAccumulation) {
  MonitorSummary summary;

  Sample s;
  s.tag = MonitorTag("test", 1);
  std::strncpy(s.scope, "work", sizeof(s.scope));
  s.kind = SampleKind::SCOPE;

  s.durationNs = 1000000; // 1ms
  summary.record(s);

  s.durationNs = 3000000; // 3ms
  summary.record(s);

  s.durationNs = 2000000; // 2ms
  summary.record(s);

  EXPECT_EQ(summary.size(), 1u);

  const auto& ENTRIES = summary.entries();
  const auto IT = ENTRIES.find("test/1::work");
  ASSERT_NE(IT, ENTRIES.end());
  EXPECT_EQ(IT->second.count, 3u);
  EXPECT_DOUBLE_EQ(IT->second.median(), 2.0); // 2ms median
  EXPECT_DOUBLE_EQ(IT->second.maxVal, 3.0);
}

/** @test Breaches are counted separately */
TEST(MonitorSummaryTest, BreachCounting) {
  MonitorSummary summary;

  Sample normal;
  normal.tag = MonitorTag("x", 1);
  std::strncpy(normal.scope, "s", sizeof(normal.scope));
  normal.kind = SampleKind::SCOPE;
  normal.durationNs = 1000000;
  summary.record(normal);

  Sample breach;
  breach.tag = MonitorTag("x", 1);
  std::strncpy(breach.scope, "s", sizeof(breach.scope));
  breach.kind = SampleKind::THRESHOLD_BREACH;
  breach.durationNs = 5000000;
  breach.value = 2000; // threshold in us
  summary.record(breach);

  const auto& ENTRIES = summary.entries();
  const auto IT = ENTRIES.find("x/1::s");
  ASSERT_NE(IT, ENTRIES.end());
  EXPECT_EQ(IT->second.count, 2u);
  EXPECT_EQ(IT->second.breaches, 1u);
}

/** @test Counter samples accumulate sum */
TEST(MonitorSummaryTest, CounterSum) {
  MonitorSummary summary;

  Sample s;
  s.tag = MonitorTag("cnt", 2);
  std::strncpy(s.scope, "frames", sizeof(s.scope));
  s.kind = SampleKind::COUNTER;

  s.value = 1.0;
  summary.record(s);
  s.value = 5.0;
  summary.record(s);

  const auto& ENTRIES = summary.entries();
  const auto IT = ENTRIES.find("cnt/2::frames (c)");
  ASSERT_NE(IT, ENTRIES.end());
  EXPECT_EQ(IT->second.count, 2u);
  EXPECT_DOUBLE_EQ(IT->second.sum, 6.0);
}

/** @test Gauge records point-in-time values, its range starting at the first reading */
TEST(MonitorSummaryTest, GaugeValues) {
  MonitorSummary summary;

  Sample s;
  s.tag = MonitorTag("g", 3);
  std::strncpy(s.scope, "depth", sizeof(s.scope));
  s.kind = SampleKind::GAUGE;

  // All negative: a maximum that started at 0 would stay 0, above every reading.
  s.value = -5.0;
  summary.record(s);
  s.value = -3.0;
  summary.record(s);
  s.value = -9.0;
  summary.record(s);

  const auto& ENTRIES = summary.entries();
  const auto IT = ENTRIES.find("g/3::depth (g)");
  ASSERT_NE(IT, ENTRIES.end());
  EXPECT_DOUBLE_EQ(IT->second.median(), -5.0);
  EXPECT_DOUBLE_EQ(IT->second.maxVal, -3.0);
}

/** @test Multiple tags create separate entries */
TEST(MonitorSummaryTest, SeparateTags) {
  MonitorSummary summary;

  Sample s1;
  s1.tag = MonitorTag("decoder", 1);
  std::strncpy(s1.scope, "work", sizeof(s1.scope));
  s1.kind = SampleKind::SCOPE;
  s1.durationNs = 1000000;
  summary.record(s1);

  Sample s2;
  s2.tag = MonitorTag("encoder", 2);
  std::strncpy(s2.scope, "work", sizeof(s2.scope));
  s2.kind = SampleKind::SCOPE;
  s2.durationNs = 2000000;
  summary.record(s2);

  EXPECT_EQ(summary.size(), 2u);
  EXPECT_NE(summary.entries().find("decoder/1::work"), summary.entries().end());
  EXPECT_NE(summary.entries().find("encoder/2::work"), summary.entries().end());
}

/**
 * @test Each part of a row's key makes a row of its own: the tag's name, its
 * id, the scope and the kind, and a name is read up to its NUL
 */
TEST(MonitorSummaryTest, RowsDifferByEachPartOfTheKey) {
  MonitorSummary summary;
  const auto RECORD = [&summary](const char* tag, std::uint16_t id, const char* scope,
                                 SampleKind kind) {
    Sample s;
    s.tag = MonitorTag(tag, id);
    std::strncpy(s.scope, scope, sizeof(s.scope) - 1);
    s.kind = kind;
    s.value = 1.0;
    summary.record(s);
  };
  RECORD("io", 1, "frames", SampleKind::COUNTER);
  RECORD("io", 1, "frames", SampleKind::COUNTER);
  RECORD("disk", 1, "frames", SampleKind::COUNTER);
  RECORD("io", 2, "frames", SampleKind::COUNTER);
  RECORD("io", 1, "bytes", SampleKind::COUNTER);
  RECORD("io", 1, "frames", SampleKind::GAUGE);

  // Text past a name's NUL is not part of it.
  Sample padded;
  padded.tag = MonitorTag("io", 1);
  std::strncpy(padded.scope, "frames", sizeof(padded.scope) - 1);
  padded.scope[10] = 'x';
  padded.kind = SampleKind::COUNTER;
  padded.value = 1.0;
  summary.record(padded);

  const auto& ENTRIES = summary.entries();
  ASSERT_EQ(ENTRIES.size(), 5u);
  EXPECT_EQ(ENTRIES.at("io/1::frames (c)").count, 3u);
  EXPECT_EQ(ENTRIES.at("disk/1::frames (c)").count, 1u);
  EXPECT_EQ(ENTRIES.at("io/2::frames (c)").count, 1u);
  EXPECT_EQ(ENTRIES.at("io/1::bytes (c)").count, 1u);
  EXPECT_EQ(ENTRIES.at("io/1::frames (g)").count, 1u);
}

/** @test A copied summary records into its own rows, not the original's */
TEST(MonitorSummaryTest, CopyRecordsIntoItsOwnRows) {
  Sample s;
  s.tag = MonitorTag("io", 1);
  std::strncpy(s.scope, "frames", sizeof(s.scope) - 1);
  s.kind = SampleKind::COUNTER;
  s.value = 1.0;

  Sample bytes = s;
  std::strncpy(bytes.scope, "bytes", sizeof(bytes.scope) - 1);

  MonitorSummary original;
  original.record(s);
  MonitorSummary copy = original;
  copy.record(s);
  // A summary assigned over holds the other's rows: what it held before is gone.
  MonitorSummary assigned;
  assigned.record(bytes);
  assigned = original;
  assigned.record(bytes);

  EXPECT_EQ(original.entries().at("io/1::frames (c)").count, 1u);
  EXPECT_EQ(copy.entries().at("io/1::frames (c)").count, 2u);
  ASSERT_EQ(assigned.entries().size(), 2u);
  EXPECT_EQ(assigned.entries().at("io/1::frames (c)").count, 1u);
  EXPECT_EQ(assigned.entries().at("io/1::bytes (c)").count, 1u);
}

/**
 * @test A counter, a gauge and a scope of one name and tag keep rows of their
 * own, keyed as the printed table names them; a breach counts in its scope's row
 */
TEST(MonitorSummaryTest, KindsWithOneNameStaySeparate) {
  MonitorSummary summary;
  Sample s;
  s.tag = MonitorTag("io", 2);
  std::strncpy(s.scope, "frames", sizeof(s.scope));

  s.kind = SampleKind::COUNTER;
  s.value = 1.0;
  summary.record(s);
  summary.record(s);
  s.kind = SampleKind::GAUGE;
  s.value = 7.0;
  summary.record(s);
  s.kind = SampleKind::SCOPE;
  s.value = 0.0;
  s.durationNs = 250000000; // 250 ms
  summary.record(s);
  s.kind = SampleKind::THRESHOLD_BREACH;
  s.durationNs = 300000000;
  summary.record(s);

  const auto& ENTRIES = summary.entries();
  ASSERT_EQ(ENTRIES.size(), 3u);
  const ScopeStats& COUNTER = ENTRIES.at("io/2::frames (c)");
  EXPECT_EQ(COUNTER.count, 2u);
  EXPECT_DOUBLE_EQ(COUNTER.sum, 2.0);
  const ScopeStats& GAUGE = ENTRIES.at("io/2::frames (g)");
  EXPECT_EQ(GAUGE.count, 1u);
  EXPECT_DOUBLE_EQ(GAUGE.maxVal, 7.0);
  const ScopeStats& SCOPE = ENTRIES.at("io/2::frames");
  EXPECT_EQ(SCOPE.count, 2u);
  EXPECT_DOUBLE_EQ(SCOPE.median(), 275.0);
  EXPECT_EQ(SCOPE.breaches, 1u);
}
