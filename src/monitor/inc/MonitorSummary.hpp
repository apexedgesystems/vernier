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
#include <cstring>
#include <map>
#include <numeric>
#include <string>
#include <unordered_map>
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
 * with the count. A rank is then still exact, and the value at a rank is its
 * bucket's midpoint, within 1/(2 x SUB_BUCKETS), 1/128, of the exact value
 * there: P99 and an odd count's median are each one rank's value. An even
 * count's median is the mean of two, a and b, so it is within
 * (|a| + |b|)/256 of the exact median, apart from the rounding of the mean:
 * within 1/128 of it when a and b do not lie either side of zero, and when
 * they do, within that absolute bound only, however near zero the exact
 * median is. A subnormal value, below about 2.2e-308, can be off by twice as
 * much. The count, the sum, the minimum, the maximum and the breaches stay
 * exact. The minimum and the maximum leave a NaN out: either is one only where
 * every value of the row is.
 */
struct ScopeStats {
  std::string label; ///< "tag/id", a backslash in the tag as `\\` and a colon after a colon as `\:`
  std::string scope; ///< scope name
  SampleKind kind{SampleKind::SCOPE};
  std::uint64_t count{0};
  double minVal{1e18};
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
  /// Past EXACT_VALUES values: the count in each bucket, keyed by the bucket's
  /// midpoint with its values' sign, zero for zeros, so in the values' order.
  std::map<double, std::uint64_t> buckets;

  /**
   * @brief Record a value into the accumulator.
   * @param v The value to record.
   * @param breach True if this sample is a threshold breach.
   * @note NOT RT-safe: Heap allocation via vector push_back.
   */
  void record(double v, bool breach) {
    // The first value sets both, so a gauge whose readings are all negative
    // keeps its own maximum. A NaN gives way to any other value.
    minVal = count == 0 ? v : std::fmin(minVal, v);
    maxVal = count == 0 ? v : std::fmax(maxVal, v);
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
        ++buckets[bucketMidpoint(KEPT)];
      }
      values.clear();
      values.shrink_to_fit();
    }
    ++buckets[bucketMidpoint(v)];
  }

  /**
   * @brief Compute median of recorded values.
   * @return Median value, or 0.0 if empty.
   * @note NOT RT-safe: Heap allocation via vector copy and sort.
   */
  [[nodiscard]] double median() const {
    if (count == 0)
      return 0.0;
    // An even count's median is the mean of the two middle values, taken by
    // std::midpoint(), whose sum cannot overflow.
    if (count > EXACT_VALUES) {
      if (count % 2 == 1)
        return bucketedAt(count / 2);
      return std::midpoint(bucketedAt(count / 2 - 1), bucketedAt(count / 2));
    }
    auto sorted = values;
    std::sort(sorted.begin(), sorted.end());
    const auto N = sorted.size();
    if (N % 2 == 1)
      return sorted[N / 2];
    return std::midpoint(sorted[N / 2 - 1], sorted[N / 2]);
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
  /// The midpoint of @p v's bucket, with @p v's sign. A zero keys 0 and an
  /// infinity itself; a NaN keys +infinity, past every finite value.
  static double bucketMidpoint(double v) noexcept {
    if (std::isnan(v))
      return std::numeric_limits<double>::infinity();
    if (v == 0.0)
      return 0.0; // -0.0 too, which a summary would print as -0
    if (std::isinf(v))
      return v;
    int exponent = 0;
    const double MANTISSA = std::frexp(std::fabs(v), &exponent); // in [0.5, 1)
    const int SUB =
        std::min(SUB_BUCKETS - 1, static_cast<int>((MANTISSA - 0.5) * 2.0 * SUB_BUCKETS));
    return std::copysign(std::ldexp(0.5 + (SUB + 0.5) / (2.0 * SUB_BUCKETS), exponent), v);
  }

  /// The bucketed value at @p rank (0 the least).
  [[nodiscard]] double bucketedAt(std::uint64_t rank) const {
    for (const auto& [MIDPOINT, N] : buckets) {
      if (rank < N)
        return MIDPOINT;
      rank -= N;
    }
    return maxVal;
  }
};

/* ----------------------------- MonitorSummary ----------------------------- */

/** @brief Accumulator that collects samples and produces a summary table. */
class MonitorSummary {
public:
  MonitorSummary() = default;
  /// A copy holds the rows; it indexes them again as it records, since the
  /// index points into the rows of the summary it was copied from.
  MonitorSummary(const MonitorSummary& other) : entries_(other.entries_) {}
  MonitorSummary& operator=(const MonitorSummary& other) {
    if (this != &other) {
      entries_ = other.entries_;
      index_.clear();
    }
    return *this;
  }
  // A move keeps the rows' nodes, so the index stays valid.
  MonitorSummary(MonitorSummary&&) noexcept = default;
  MonitorSummary& operator=(MonitorSummary&&) noexcept = default;
  ~MonitorSummary() = default;

  /**
   * @brief Record a sample into the accumulator.
   * @param sample The sample to record.
   * @note NOT RT-safe: Heap allocation via map insertion and string operations.
   */
  void record(const Sample& sample) {
    // The row is found by the sample's fixed-size key, so a sample of a row
    // that exists builds no string; the row's string key is built once.
    const RowKey ROW_KEY(sample);
    const auto FOUND = index_.find(ROW_KEY);
    ScopeStats& stats = FOUND != index_.end() ? *FOUND->second : addRow(ROW_KEY, sample);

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
      const std::string NAME = shownName(S.scope, S.kind);
      if (S.kind == SampleKind::GAUGE) {
        std::fprintf(stderr, "%-20s %-24s %8lu %10.3f %10.3f %10.3f %8s\n", S.label.c_str(),
                     NAME.c_str(), static_cast<unsigned long>(S.count), S.median(), S.p99(),
                     S.maxVal, "-");
      } else if (S.kind == SampleKind::COUNTER) {
        std::fprintf(stderr, "%-20s %-24s %8lu %10s %10s %10.0f %8s\n", S.label.c_str(),
                     NAME.c_str(), static_cast<unsigned long>(S.count), "-", "-", S.sum, "-");
      } else {
        char breachStr[16];
        std::snprintf(breachStr, sizeof(breachStr), "%lu", static_cast<unsigned long>(S.breaches));
        std::fprintf(stderr, "%-20s %-24s %8lu %8.3f ms %8.3f ms %8.3f ms %8s\n", S.label.c_str(),
                     NAME.c_str(), static_cast<unsigned long>(S.count), S.median(), S.p99(),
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
   * gauge's ` (g)`, and a scope's whose name ends in one of those or in ` (s)`
   * ends ` (s)` after it, as the printed table names them. The tag is written
   * as its row's label writes it, a backslash as `\\` and a colon after a
   * colon as `\:`, so a key's first `::` ends the id. Each row has a key of
   * its own.
   * @return Const reference to the entries map.
   * @note RT-safe: No allocation.
   */
  [[nodiscard]] const auto& entries() const { return entries_; }

private:
  /// A row's name as its key ends and the table prints it: a counter's scope
  /// and ` (c)`, a gauge's and ` (g)`, any other scope as it is unless it
  /// ends in one of those marks or ` (s)`, which takes ` (s)` after it.
  [[nodiscard]] static std::string shownName(const std::string& scope, SampleKind kind) {
    if (kind == SampleKind::COUNTER) {
      return scope + " (c)";
    }
    if (kind == SampleKind::GAUGE) {
      return scope + " (g)";
    }
    for (const char* const MARK : {" (c)", " (g)", " (s)"}) {
      const std::size_t LENGTH = std::strlen(MARK);
      if (scope.size() >= LENGTH && scope.compare(scope.size() - LENGTH, LENGTH, MARK) == 0) {
        return scope + " (s)";
      }
    }
    return scope;
  }

  /// A tag's name as a row's key and label write it: a backslash as `\\` and a
  /// colon that follows a colon as `\:`, so it never holds the `::` that ends
  /// a key's `tag/id`. A name with neither stays as it is.
  [[nodiscard]] static std::string writtenTag(const char* tag) {
    std::string written;
    for (const char* at = tag; *at != '\0'; ++at) {
      if (*at == '\\' || (*at == ':' && at != tag && at[-1] == ':')) {
        written += '\\';
      }
      written += *at;
    }
    return written;
  }

  /// A row's identity as a sample carries it: the tag's name and id, the
  /// scope and the kind's class (a scope and its breaches are one class).
  struct RowKey {
    char tag[sizeof(MonitorTag::name)]{};
    char scope[sizeof(Sample::scope)]{};
    std::uint16_t id{0};
    std::uint8_t kindClass{0}; ///< 0 a scope or breach, 1 a counter, 2 a gauge

    explicit RowKey(const Sample& sample) noexcept
        : id{sample.tag.id}, kindClass{sample.kind == SampleKind::COUNTER ? std::uint8_t{1}
                                       : sample.kind == SampleKind::GAUGE ? std::uint8_t{2}
                                                                          : std::uint8_t{0}} {
      // Up to the NUL; the rest stays zero, so equal names compare equal.
      std::memcpy(tag, sample.tag.name, lengthWithin(sample.tag.name, sizeof(tag) - 1));
      std::memcpy(scope, sample.scope, lengthWithin(sample.scope, sizeof(scope) - 1));
    }

    /// The length of @p text, at most @p most characters.
    static std::size_t lengthWithin(const char* text, std::size_t most) noexcept {
      std::size_t n = 0;
      while (n < most && text[n] != '\0') {
        ++n;
      }
      return n;
    }

    bool operator==(const RowKey& other) const noexcept {
      return id == other.id && kindClass == other.kindClass &&
             std::memcmp(tag, other.tag, sizeof(tag)) == 0 &&
             std::memcmp(scope, other.scope, sizeof(scope)) == 0;
    }
  };

  /// A key's members (never its padding) mixed eight bytes at a time.
  struct RowKeyHash {
    static_assert(sizeof(RowKey::tag) % sizeof(std::uint64_t) == 0 &&
                      sizeof(RowKey::scope) % sizeof(std::uint64_t) == 0,
                  "RowKeyHash reads the names in whole 8-byte words");

    std::size_t operator()(const RowKey& key) const noexcept {
      std::uint64_t h = (std::uint64_t{key.id} << 8) | key.kindClass;
      const auto MIX = [&h](const char* bytes, std::size_t n) {
        for (std::size_t at = 0; at < n; at += sizeof(std::uint64_t)) {
          std::uint64_t word = 0;
          std::memcpy(&word, bytes + at, sizeof(word));
          h = (h ^ word) * 0x9E3779B97F4A7C15ULL;
          h ^= h >> 29;
        }
      };
      MIX(key.tag, sizeof(key.tag));
      MIX(key.scope, sizeof(key.scope));
      return static_cast<std::size_t>(h);
    }
  };

  /**
   * @brief The row of a sample whose key the index does not hold yet: its
   * string key built once, named as the printed table names it (shownName()),
   * and indexed.
   */
  ScopeStats& addRow(const RowKey& key, const Sample& sample) {
    const std::string LABEL = writtenTag(key.tag) + "/" + std::to_string(key.id);
    ScopeStats& stats = entries_[LABEL + "::" + shownName(key.scope, sample.kind)];
    if (stats.count == 0) {
      stats.label = LABEL;
      stats.scope = key.scope;
      stats.kind = sample.kind;
    }
    index_.emplace(key, &stats);
    return stats;
  }

  std::map<std::string, ScopeStats> entries_;
  /// Each row by its fixed-size key; a std::map node, so the pointer stays valid.
  std::unordered_map<RowKey, ScopeStats*, RowKeyHash> index_;
};

} // namespace monitor
} // namespace vernier

#endif // VERNIER_MONITORSUMMARY_HPP
