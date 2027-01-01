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
  EXPECT_FALSE(stats.buckets.empty());
}

/**
 * @test Past the cap a row's storage stops growing with the count: 10^5
 * values store as much as 10^4 of the same spread; the count, sum, minimum and
 * maximum stay exact, and the median and P99 lie within 1/128 of the exact
 * values
 */
TEST(ScopeStatsTest, StorageIsBoundedPastTheExactCap) {
  ScopeStats stats;
  std::vector<double> all;
  double sum = 0.0;
  const auto VALUE = [](std::size_t i) {
    return 0.25 + static_cast<double>((i * 7919) % 1000) / 9.7; // 1000 values, 0.25 to 103.2
  };
  // What the row's memory grows with: its exact values and its buckets.
  const auto STORED = [&stats] { return stats.values.size() + stats.buckets.size(); };
  std::size_t storedAt10k = 0;
  for (std::size_t i = 0; i < 100000; ++i) {
    const double V = VALUE(i);
    stats.record(V, false);
    all.push_back(V);
    sum += V;
    if (i + 1 == 10000) {
      storedAt10k = STORED();
    }
  }
  EXPECT_EQ(STORED(), storedAt10k);
  EXPECT_LT(storedAt10k, ScopeStats::EXACT_VALUES);
  EXPECT_EQ(stats.count, 100000u);
  EXPECT_EQ(stats.sum, sum);
  EXPECT_EQ(stats.minVal, *std::min_element(all.begin(), all.end()));
  EXPECT_EQ(stats.maxVal, *std::max_element(all.begin(), all.end()));

  const auto [MEDIAN, P99] = exactMedianAndP99(all);
  EXPECT_NEAR(stats.median(), MEDIAN, MEDIAN / 128.0);
  EXPECT_NEAR(stats.p99(), P99, P99 / 128.0);
}

/** @test The minimum is the least value wherever it comes, past the cap and above 1e18 too */
TEST(ScopeStatsTest, MinimumIsTheLeastValueWhereverItComes) {
  for (const int LEAST_AT : {0, 10, 5000}) {
    ScopeStats stats;
    for (int i = 0; i < 6000; ++i) {
      stats.record(i == LEAST_AT ? 2e18 : 3e18, false);
    }
    EXPECT_EQ(stats.minVal, 2e18) << "the least at " << LEAST_AT;
  }
}

/**
 * @test A NaN leaves the minimum and the maximum to the other values, first or
 * among them, and is both only in a row without any
 */
TEST(ScopeStatsTest, NanBoundsNoOtherValue) {
  const double NOT_A_NUMBER = std::numeric_limits<double>::quiet_NaN();
  ScopeStats stats;
  stats.record(NOT_A_NUMBER, false);
  EXPECT_TRUE(std::isnan(stats.minVal) && std::isnan(stats.maxVal));
  for (const double V : {-4.0, NOT_A_NUMBER, 6.0}) {
    stats.record(V, false);
  }
  EXPECT_EQ(stats.minVal, -4.0);
  EXPECT_EQ(stats.maxVal, 6.0);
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
  EXPECT_EQ(stats.buckets.count(0.0), 1u);

  for (int i = 0; i < 1000; ++i) {
    stats.record(std::numeric_limits<double>::infinity(), false);
  }
  EXPECT_EQ(stats.p99(), std::numeric_limits<double>::infinity());
  EXPECT_EQ(stats.maxVal, std::numeric_limits<double>::infinity());
}

/**
 * @test Past the cap an even count's median whose two middle values lie either
 * side of zero is within 1/256 of their magnitudes added, and has no bound
 * relative to itself: 2049 readings each of -1 and 1.0078125 give 0 where the
 * exact median is 1/256. P99, one rank's value, stays within 1/128
 */
TEST(ScopeStatsTest, MedianAcrossZeroIsWithinItsMiddleValuesSizes) {
  ScopeStats stats;
  for (int i = 0; i < 2049; ++i) {
    stats.record(-1.0, false);
    stats.record(1.0078125, false);
  }
  ASSERT_TRUE(stats.values.empty());
  const double EXACT = (-1.0 + 1.0078125) / 2.0; // 1/256
  EXPECT_EQ(stats.median(), 0.0);
  EXPECT_LE(std::fabs(stats.median() - EXACT), (1.0 + 1.0078125) / 256.0);
  EXPECT_GT(std::fabs(stats.median() - EXACT), EXACT / 128.0);
  EXPECT_NEAR(stats.p99(), 1.0078125, 1.0078125 / 128.0);
}

/**
 * @test The mean of two middle values whose sum is past the largest double is
 * finite, kept and bucketed: two readings of 1e308 give 1e308, and 5000
 * readings of -1e308 a median within 1/128 of it
 */
TEST(ScopeStatsTest, LargeMiddleValuesKeepAFiniteMedian) {
  ScopeStats kept;
  kept.record(1e308, false);
  kept.record(1e308, false);
  EXPECT_EQ(kept.median(), 1e308);

  ScopeStats bucketed;
  for (int i = 0; i < 5000; ++i) {
    bucketed.record(-1e308, false);
  }
  ASSERT_TRUE(bucketed.values.empty());
  EXPECT_TRUE(std::isfinite(bucketed.median())) << bucketed.median();
  EXPECT_NEAR(bucketed.median(), -1e308, 1e308 / 128.0);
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
  EXPECT_DOUBLE_EQ(IT->second.minVal, 1.0);
  EXPECT_DOUBLE_EQ(IT->second.maxVal, 3.0);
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
  EXPECT_DOUBLE_EQ(IT->second.minVal, -9.0);
  EXPECT_DOUBLE_EQ(IT->second.maxVal, -3.0);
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

namespace {

/** @brief A sample of @p kind named @p scope under the tag io/1: 1 ms, or the value 42. */
Sample namedSample(const char* scope, SampleKind kind) {
  Sample s;
  s.tag = MonitorTag("io", 1);
  std::strncpy(s.scope, scope, sizeof(s.scope) - 1);
  s.kind = kind;
  s.durationNs = 1000000;
  s.value = 42.0;
  return s;
}

} // namespace

/**
 * @test A scope named as a counter's or a gauge's row is printed keeps a row of
 * its own, in either order and after a copy: its key ends in ` (s)`, and the
 * counter's or gauge's row holds that kind's samples alone
 */
TEST(MonitorSummaryTest, ScopeNamedLikeAKindsRowKeepsItsOwnRow) {
  for (const SampleKind KIND : {SampleKind::COUNTER, SampleKind::GAUGE}) {
    const std::string MARK = KIND == SampleKind::COUNTER ? " (c)" : " (g)";
    const Sample SCOPE = namedSample(("frames" + MARK).c_str(), SampleKind::SCOPE);
    const Sample OTHER = namedSample("frames", KIND);
    for (const bool SCOPE_FIRST : {true, false}) {
      SCOPED_TRACE(MARK + (SCOPE_FIRST ? ", the scope first" : ", the scope second"));
      MonitorSummary summary;
      summary.record(SCOPE_FIRST ? SCOPE : OTHER);
      summary.record(SCOPE_FIRST ? OTHER : SCOPE);
      MonitorSummary copy = summary;
      copy.record(OTHER);
      copy.record(SCOPE);

      for (const auto* rows : {&summary, &copy}) {
        const std::uint64_t EACH = rows == &summary ? 1 : 2;
        ASSERT_EQ(rows->entries().size(), 2u);
        const ScopeStats& NAMED = rows->entries().at("io/1::frames" + MARK + " (s)");
        EXPECT_EQ(NAMED.kind, SampleKind::SCOPE);
        EXPECT_EQ(NAMED.count, EACH);
        EXPECT_DOUBLE_EQ(NAMED.sum, static_cast<double>(EACH)); // 1 ms each
        const ScopeStats& KINDS = rows->entries().at("io/1::frames" + MARK);
        EXPECT_EQ(KINDS.kind, KIND);
        EXPECT_EQ(KINDS.count, EACH);
        EXPECT_DOUBLE_EQ(KINDS.sum, 42.0 * static_cast<double>(EACH));
      }
    }
  }
}

/**
 * @test The table prints each row under the name its key ends in: a scope whose
 * name ends in ` (c)`, ` (g)` or ` (s)` with ` (s)` after it, any other scope
 * as it is, a counter with ` (c)` and a gauge with ` (g)`
 */
TEST(MonitorSummaryTest, TablePrintsEachRowUnderItsKeysName) {
  MonitorSummary summary;
  summary.record(namedSample("frames", SampleKind::SCOPE));
  summary.record(namedSample("frames", SampleKind::COUNTER));
  summary.record(namedSample("frames", SampleKind::GAUGE));
  summary.record(namedSample("frames (c)", SampleKind::SCOPE));
  summary.record(namedSample("frames (g)", SampleKind::SCOPE));
  summary.record(namedSample("frames (c) (s)", SampleKind::THRESHOLD_BREACH));

  std::vector<std::string> keys;
  for (const auto& [KEY, ROW] : summary.entries()) {
    keys.push_back(KEY);
  }
  EXPECT_EQ(keys, (std::vector<std::string>{"io/1::frames", "io/1::frames (c)",
                                            "io/1::frames (c) (s)", "io/1::frames (c) (s) (s)",
                                            "io/1::frames (g)", "io/1::frames (g) (s)"}));

  ::testing::internal::CaptureStderr();
  summary.print(1000000000, 6, 0);
  const std::string TABLE = ::testing::internal::GetCapturedStderr();
  std::string lines; // the table with each run of spaces made one
  for (const char C : TABLE) {
    if (C != ' ' || (!lines.empty() && lines.back() != ' ')) {
      lines += C;
    }
  }
  for (const char* LINE : {"io/1 frames 1 1.000 ms 1.000 ms 1.000 ms 0",
                           "io/1 frames (c) 1 - - 42 -", "io/1 frames (g) 1 42.000 42.000 42.000 -",
                           "io/1 frames (c) (s) 1 1.000 ms 1.000 ms 1.000 ms 0",
                           "io/1 frames (g) (s) 1 1.000 ms 1.000 ms 1.000 ms 0",
                           "io/1 frames (c) (s) (s) 1 1.000 ms 1.000 ms 1.000 ms 1"}) {
    EXPECT_NE(lines.find("\n" + std::string(LINE) + "\n"), std::string::npos) << LINE << " in\n"
                                                                              << TABLE;
  }
}

namespace {

/** @brief A scope sample of @p ms milliseconds named @p scope under the tag @p tag / @p id. */
Sample taggedScope(const char* tag, std::uint16_t id, const char* scope, std::uint64_t ms) {
  Sample s;
  s.tag = MonitorTag(tag, id);
  std::strncpy(s.scope, scope, sizeof(s.scope) - 1);
  s.kind = SampleKind::SCOPE;
  s.durationNs = ms * 1000000;
  return s;
}

} // namespace

/**
 * @test A tag whose name holds a key's `::` keeps a row of its own, in either
 * order and after a copy: its key and label write a colon after a colon as
 * `\:`, so tag a/1 with scope b/2::c and tag a/1::b/2 with scope c differ
 */
TEST(MonitorSummaryTest, TagHoldingTheKeysSeparatorKeepsItsOwnRow) {
  const Sample PLAIN = taggedScope("a", 1, "b/2::c", 1);
  const Sample HOLDING = taggedScope("a/1::b", 2, "c", 3);
  for (const bool PLAIN_FIRST : {true, false}) {
    SCOPED_TRACE(PLAIN_FIRST ? "tag a first" : "tag a second");
    MonitorSummary summary;
    summary.record(PLAIN_FIRST ? PLAIN : HOLDING);
    summary.record(PLAIN_FIRST ? HOLDING : PLAIN);
    MonitorSummary copy = summary;
    copy.record(HOLDING);
    copy.record(PLAIN);

    for (const auto* rows : {&summary, &copy}) {
      const std::uint64_t EACH = rows == &summary ? 1 : 2;
      ASSERT_EQ(rows->entries().size(), 2u);
      const ScopeStats& A = rows->entries().at("a/1::b/2::c");
      EXPECT_EQ(A.label, "a/1");
      EXPECT_EQ(A.count, EACH);
      EXPECT_DOUBLE_EQ(A.sum, 1.0 * static_cast<double>(EACH));
      const ScopeStats& B = rows->entries().at("a/1:\\:b/2::c");
      EXPECT_EQ(B.label, "a/1:\\:b/2");
      EXPECT_EQ(B.count, EACH);
      EXPECT_DOUBLE_EQ(B.sum, 3.0 * static_cast<double>(EACH));
    }
  }
}

/**
 * @test A tag holding a backslash keeps a row apart from the tag whose key it
 * reads as, since a backslash is written `\\`: a:\:b apart from a::b, and
 * a:\:\:b apart from a:::b
 */
TEST(MonitorSummaryTest, TagHoldingABackslashKeepsItsOwnRow) {
  const struct {
    const char* colons;
    const char* colonsKey;
    const char* backslashes;
    const char* backslashesKey;
  } PAIRS[] = {{"a::b", "a:\\:b/1::s", "a:\\:b", "a:\\\\:b/1::s"},
               {"a:::b", "a:\\:\\:b/1::s", "a:\\:\\:b", "a:\\\\:\\\\:b/1::s"}};
  for (const auto& PAIR : PAIRS) {
    SCOPED_TRACE(PAIR.colons);
    MonitorSummary summary;
    summary.record(taggedScope(PAIR.colons, 1, "s", 1));
    summary.record(taggedScope(PAIR.backslashes, 1, "s", 3));
    ASSERT_EQ(summary.entries().size(), 2u);
    ASSERT_EQ(summary.entries().count(PAIR.colonsKey), 1u);
    ASSERT_EQ(summary.entries().count(PAIR.backslashesKey), 1u);
    EXPECT_DOUBLE_EQ(summary.entries().at(PAIR.colonsKey).sum, 1.0);
    EXPECT_DOUBLE_EQ(summary.entries().at(PAIR.backslashesKey).sum, 3.0);
  }
}
