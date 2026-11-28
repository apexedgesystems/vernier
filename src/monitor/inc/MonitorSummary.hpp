#ifndef VERNIER_MONITORSUMMARY_HPP
#define VERNIER_MONITORSUMMARY_HPP
/**
 * @file MonitorSummary.hpp
 * @brief Accumulates per-scope statistics for end-of-run reporting.
 */

#include "src/monitor/inc/MonitorTag.hpp"

#include <cmath>
#include <cstdio>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace vernier {
namespace monitor {

/* ----------------------------- ScopeStats ----------------------------- */

/**
 * @brief Accumulated stats for a single scope+tag combination.
 *
 * A row keeps its first EXACT_VALUES values exactly. Past that it keeps a
 * histogram instead, SUB_BUCKETS buckets per power of two, positive and
 * negative values apart and zeros counted alone, so its memory stops growing
 * with the count: a median or P99 is then a bucket's midpoint, within
 * 1/(2 x SUB_BUCKETS), 1/128, of the exact value. The count, the sum, the
 * maximum and the breaches stay exact.
 */
struct ScopeStats {
  std::string label; ///< "tag_name/id"
  std::string scope; ///< scope name
  SampleKind kind{SampleKind::SCOPE};
  std::uint64_t count{0};
  double maxVal{0.0};
  double sum{0.0};
  std::uint64_t breaches{0};

  /// How many values a row keeps exactly; past them it keeps the histogram.
  static constexpr std::size_t EXACT_VALUES = 4096;
  /// Histogram buckets per power of two.
  static constexpr int SUB_BUCKETS = 64;

  /// Every value while the row holds at most EXACT_VALUES of them; empty once
  /// it holds more, when the buckets hold them all.
  std::vector<double> values;
  /// Past EXACT_VALUES values: the count in each bucket of positive values,
  /// keyed by (power of two, sub-bucket) of the value, in ascending order.
  std::map<std::pair<int, int>, std::uint64_t> positiveBuckets;
  /// The same for negative values, keyed by their magnitude.
  std::map<std::pair<int, int>, std::uint64_t> negativeBuckets;
  /// Past EXACT_VALUES values: how many were zero.
  std::uint64_t zeros{0};

  /**
   * @brief Record a value into the accumulator.
   * @param v The value to record.
   * @param breach True if this sample is a threshold breach.
   * @note NOT RT-safe: Heap allocation via vector push_back.
   */
  void record(double v, bool breach) {
    // The first value sets the maximum, so a gauge whose readings are all
    // negative keeps its own.
    if (count == 0 || v > maxVal)
      maxVal = v;
    count++;
    sum += v;
    if (breach)
      breaches++;
    if (count <= EXACT_VALUES) {
      values.push_back(v);
      return;
    }
    if (!values.empty()) {
      for (const double KEPT : values) {
        bucket(KEPT);
      }
      values.clear();
      values.shrink_to_fit();
    }
    bucket(v);
  }

  /**
   * @brief The values and buckets the row holds: what its memory grows with.
   * @note RT-safe: No allocation.
   */
  [[nodiscard]] std::size_t storedValues() const noexcept {
    return values.size() + positiveBuckets.size() + negativeBuckets.size();
  }

  /**
   * @brief Compute median of recorded values.
   * @return Median value, or 0.0 if empty.
   * @note NOT RT-safe: Heap allocation via vector copy and sort.
   */
  [[nodiscard]] double median() const {
    if (count == 0)
      return 0.0;
    if (count > EXACT_VALUES) {
      if (count % 2 == 1)
        return bucketedAt(count / 2);
      return (bucketedAt(count / 2 - 1) + bucketedAt(count / 2)) / 2.0;
    }
    auto sorted = values;
    std::sort(sorted.begin(), sorted.end());
    const auto N = sorted.size();
    if (N % 2 == 1)
      return sorted[N / 2];
    return (sorted[N / 2 - 1] + sorted[N / 2]) / 2.0;
  }

  /**
   * @brief Compute 99th percentile of recorded values.
   * @return P99 value, or 0.0 if empty.
   * @note NOT RT-safe: Heap allocation via vector copy and sort.
   */
  [[nodiscard]] double p99() const {
    if (count == 0)
      return 0.0;
    auto idx = static_cast<std::size_t>(std::ceil(0.99 * static_cast<double>(count)) - 1);
    if (idx >= count)
      idx = count - 1;
    if (count > EXACT_VALUES)
      return bucketedAt(idx);
    auto sorted = values;
    std::sort(sorted.begin(), sorted.end());
    return sorted[idx];
  }

private:
  /// The key of @p magnitude's bucket: its power of two and sub-bucket. An
  /// infinity or NaN keys a bucket past every finite one.
  static std::pair<int, int> bucketKey(double magnitude) noexcept {
    if (!std::isfinite(magnitude))
      return {std::numeric_limits<int>::max(), 0};
    int exponent = 0;
    const double MANTISSA = std::frexp(magnitude, &exponent); // in [0.5, 1)
    const int SUB =
        std::min(SUB_BUCKETS - 1, static_cast<int>((MANTISSA - 0.5) * 2.0 * SUB_BUCKETS));
    return {exponent, SUB};
  }

  /// The midpoint of the bucket @p key names, as a magnitude.
  static double bucketMidpoint(const std::pair<int, int>& key) noexcept {
    if (key.first == std::numeric_limits<int>::max())
      return std::numeric_limits<double>::infinity();
    return std::ldexp(0.5 + (key.second + 0.5) / (2.0 * SUB_BUCKETS), key.first);
  }

  void bucket(double v) {
    if (v > 0.0 || std::isnan(v)) {
      ++positiveBuckets[bucketKey(v)];
    } else if (v < 0.0) {
      ++negativeBuckets[bucketKey(-v)];
    } else {
      ++zeros;
    }
  }

  /// The bucketed value at @p rank (0 the least): negative buckets from the
  /// largest magnitude, the zeros, then positive buckets from the smallest.
  [[nodiscard]] double bucketedAt(std::uint64_t rank) const {
    for (auto it = negativeBuckets.rbegin(); it != negativeBuckets.rend(); ++it) {
      if (rank < it->second)
        return -bucketMidpoint(it->first);
      rank -= it->second;
    }
    if (rank < zeros)
      return 0.0;
    rank -= zeros;
    for (const auto& [KEY, N] : positiveBuckets) {
      if (rank < N)
        return bucketMidpoint(KEY);
      rank -= N;
    }
    return maxVal;
  }
};

/* ----------------------------- MonitorSummary ----------------------------- */

/** @brief Accumulator that collects samples and produces a summary table. */
class MonitorSummary {
public:
  /**
   * @brief Record a sample into the accumulator.
   * @param sample The sample to record.
   * @note NOT RT-safe: Heap allocation via map insertion and string operations.
   */
  void record(const Sample& sample) {
    // A counter's and a gauge's row are named as the printed table names
    // them, so a counter, a gauge and a scope of one name keep rows of their
    // own; a breach is a scope sample and counts in the scope's row.
    const char* const KIND = sample.kind == SampleKind::COUNTER ? " (c)"
                             : sample.kind == SampleKind::GAUGE ? " (g)"
                                                                : "";
    const std::string KEY = std::string(sample.tag.name) + "/" + std::to_string(sample.tag.id) +
                            "::" + std::string(sample.scope) + KIND;

    auto& stats = entries_[KEY];
    if (stats.count == 0) {
      stats.label = std::string(sample.tag.name) + "/" + std::to_string(sample.tag.id);
      stats.scope = sample.scope;
      stats.kind = sample.kind;
    }

    const double VAL =
        (sample.kind == SampleKind::SCOPE || sample.kind == SampleKind::THRESHOLD_BREACH)
            ? static_cast<double>(sample.durationNs) / 1e6 // ms
            : sample.value;

    const bool BREACH = (sample.kind == SampleKind::THRESHOLD_BREACH);
    stats.record(VAL, BREACH);
  }

  /**
   * @brief Print the summary table to stderr.
   * @param wallTimeNs Wall-clock duration in nanoseconds.
   * @param totalSamples Total number of samples recorded.
   * @param droppedSamples Number of samples dropped due to overflow.
   * @note NOT RT-safe: Console I/O.
   */
  void print(std::uint64_t wallTimeNs, std::uint64_t totalSamples,
             std::uint64_t droppedSamples) const {
    std::fprintf(stderr, "\nvernier::monitor summary\n");
    std::fprintf(stderr, "%-20s %-24s %8s %10s %10s %10s %8s\n", "Tag", "Scope", "Calls", "Median",
                 "P99", "Max", "Breaches");
    std::fprintf(stderr, "%-20s %-24s %8s %10s %10s %10s %8s\n", "--------------------",
                 "------------------------", "--------", "----------", "----------", "----------",
                 "--------");

    for (const auto& [KEY, S] : entries_) {
      if (S.kind == SampleKind::GAUGE) {
        std::fprintf(stderr, "%-20s %-24s %8lu %10.3f %10.3f %10.3f %8s\n", S.label.c_str(),
                     (S.scope + " (g)").c_str(), static_cast<unsigned long>(S.count), S.median(),
                     S.p99(), S.maxVal, "-");
      } else if (S.kind == SampleKind::COUNTER) {
        std::fprintf(stderr, "%-20s %-24s %8lu %10s %10s %10.0f %8s\n", S.label.c_str(),
                     (S.scope + " (c)").c_str(), static_cast<unsigned long>(S.count), "-", "-",
                     S.sum, "-");
      } else {
        char breachStr[16];
        std::snprintf(breachStr, sizeof(breachStr), "%lu", static_cast<unsigned long>(S.breaches));
        std::fprintf(stderr, "%-20s %-24s %8lu %8.3f ms %8.3f ms %8.3f ms %8s\n", S.label.c_str(),
                     S.scope.c_str(), static_cast<unsigned long>(S.count), S.median(), S.p99(),
                     S.maxVal, breachStr);
      }
    }

    const double WALL_SEC = static_cast<double>(wallTimeNs) / 1e9;
    std::fprintf(stderr, "\nTotal samples: %lu | Dropped: %lu | Wall time: %.1f s\n",
                 static_cast<unsigned long>(totalSamples),
                 static_cast<unsigned long>(droppedSamples), WALL_SEC);
  }

  /**
   * @brief Number of distinct scopes recorded.
   * @return Entry count.
   * @note RT-safe: No allocation.
   */
  [[nodiscard]] std::size_t size() const { return entries_.size(); }

  /**
   * @brief The rows, keyed `tag/id::scope`: a counter's key ends ` (c)` and a
   * gauge's ` (g)`, as the printed table names them, so each kind of one name
   * has a row of its own.
   * @return Const reference to the entries map.
   * @note RT-safe: No allocation.
   */
  [[nodiscard]] const auto& entries() const { return entries_; }

private:
  std::map<std::string, ScopeStats> entries_;
};

} // namespace monitor
} // namespace vernier

#endif // VERNIER_MONITORSUMMARY_HPP
