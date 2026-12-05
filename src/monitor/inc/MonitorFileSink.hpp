#ifndef VERNIER_MONITORFILESINK_HPP
#define VERNIER_MONITORFILESINK_HPP
/**
 * @file MonitorFileSink.hpp
 * @brief File output sink: one run's records, one per line.
 *
 * Writes tab-delimited records, one per line, for post-run analysis. The
 * file is truncated when the sink opens it, at each start() of a monitor, so
 * it holds one run's records; two sinks open on one path overwrite each
 * other.
 * Format: timestamp_ns \t kind \t tag/id \t scope \t duration_ns \t value
 *
 * A file it cannot open, and the first write, flush or close it cannot make,
 * are reported on stderr with the path and the error. At close, after a
 * failure, so is an upper bound on what is missing: the records given after
 * the last write it confirmed (a flush that succeeded) and before a write
 * failed. The C library drops what it still buffered when a write failed,
 * but may already have written some of those records, so up to that many are
 * missing, not all of them. Without a failure nothing is claimed. The
 * program goes on either way.
 */

#include "src/monitor/inc/MonitorSink.hpp"

#include <cstdint>
#include <cstdio>

#include <string>

namespace vernier {
namespace monitor {

/* ----------------------------- MonitorFileSink ----------------------------- */

/** @brief File output sink that writes tab-delimited sample records. */
class MonitorFileSink : public MonitorSink {
public:
  /**
   * @brief Construct a file sink, opening the given path for writing,
   * truncated.
   * @param path File path to write to.
   * @param minLevel Minimum alert level for filtering.
   * @note NOT RT-safe: File I/O.
   */
  explicit MonitorFileSink(const std::string& path, AlertLevel minLevel = AlertLevel::INFO);
  ~MonitorFileSink() override;

  MonitorFileSink(const MonitorFileSink&) = delete;
  MonitorFileSink& operator=(const MonitorFileSink&) = delete;

  /**
   * @brief Write a sample to the file.
   * @param sample The sample to write.
   * @note NOT RT-safe: File I/O.
   */
  void write(const Sample& sample) override;

  /**
   * @brief Flush buffered file output.
   * @note NOT RT-safe: File I/O.
   */
  void flush() override;

  /**
   * @brief True if the file was opened successfully.
   * @return Open status.
   * @note RT-safe: No I/O, reads cached pointer.
   */
  [[nodiscard]] bool isOpen() const noexcept { return fp_ != nullptr; }

private:
  [[nodiscard]] static const char* kindStr(SampleKind k) noexcept;

  /// Settle the records given since the last settlement after a write or
  /// flush that returned @p ok: confirmed, or, on a failure, unconfirmed (and
  /// the first failure reported with @p err).
  void settle(bool ok, int err) noexcept;

  FILE* fp_{nullptr};
  AlertLevel minLevel_;
  std::string path_;             ///< The file, for the reports.
  std::uint64_t given_{0};       ///< Records handed to the stream.
  std::uint64_t settled_{0};     ///< Of those, the ones a write or flush has settled.
  std::uint64_t unconfirmed_{0}; ///< Of those, settled by a failure: up to this many are missing.
  bool failed_{false};           ///< A write, flush or close failed; reported once.
};

} // namespace monitor
} // namespace vernier

#endif // VERNIER_MONITORFILESINK_HPP
