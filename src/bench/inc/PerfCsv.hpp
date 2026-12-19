#ifndef VERNIER_PERFCSV_HPP
#define VERNIER_PERFCSV_HPP
/**
 * @file PerfCsv.hpp
 * @brief CSV helpers for writing benchmark results with support for CPU, GPU, multi-GPU, and
 * Unified Memory metrics.
 */

#include <fstream>
#include <optional>
#include <ostream>
#include <string>

#include "src/bench/inc/PerfRegistry.hpp"
#include "src/bench/inc/PerfStats.hpp"

namespace vernier {
namespace bench {

/* ------------------------------- CSV Cells ------------------------------- */

namespace detail {

/**
 * @brief Write @p text as one CSV cell.
 *
 * Text holding a comma, a double quote, a carriage return or a line feed is
 * written in double quotes with each inner quote doubled (RFC 4180), so a CSV
 * reader takes it as one cell; any other text is written unchanged.
 *
 * @note NOT RT-safe (stream I/O).
 */
inline void writeCsvCell(std::ostream& csv, const std::string& text) {
  if (text.find_first_of(",\"\r\n") == std::string::npos) {
    csv << text;
    return;
  }
  csv << '"';
  for (const char C : text) {
    if (C == '"') {
      csv << '"';
    }
    csv << C;
  }
  csv << '"';
}

} // namespace detail

/* --------------------------------- API --------------------------------- */

/**
 * @brief Write a standard header for per-call wall-time results.
 * @param csv            Output stream (opened in text mode).
 * @param includeProfile When true, append the columns: `profileTool,profileDir`.
 * @param includeMetadata When true, append metadata columns: `timestamp,gitHash,hostname,platform`.
 * @param includeGpu     When true, append GPU-specific columns (29 columns: device, timing and
 * transfer, NVML, CUPTI, multi-GPU, and the five unified-memory columns, which the GPU harness
 * fills only under --capture-um where CUPTI records the counters).
 * @note NOT RT-safe (file I/O).
 */
inline void writeCsvHeader(std::ofstream& csv, bool includeProfile = false,
                           bool includeMetadata = false, bool includeGpu = false) {
  csv << "test,cycles,repeats,warmup,threads,msgBytes,console,nonBlocking,minLevel,"
         "wallMedian,wallP10,wallP90,wallP99,wallP999,wallMin,wallMax,wallMean,wallStddev,"
         "wallCV,callsPerSecond,stable,cvThreshold";

  if (includeProfile) {
    csv << ",profileTool,profileDir";
  }
  if (includeMetadata) {
    csv << ",timestamp,gitHash,hostname,platform";
  }
  if (includeGpu) {
    csv << ",gpuModel,computeCapability,kernelTimeUs,transferTimeUs,"
           "h2dBytes,d2hBytes,speedupVsCpu,memBandwidthGBs,occupancy,"
           "smClockMHz,throttling";
    csv << ",powerDrawW,powerLimitW,temperatureC,temperatureDeltaC";
    csv << ",cuptiKernelLaunches,cuptiRegistersMedian,cuptiRegistersMax,"
           "cuptiStaticSmemBytes,cuptiDynamicSmemBytes";
    csv << ",deviceId,deviceCount,multiGpuEfficiency,p2pBandwidthGBs";
    csv << ",umPageFaults,umH2DMigrations,umD2HMigrations,umMigrationTimeUs,umThrashing";
  }
  csv << "\n";
}

/**
 * @brief Write a single result row under a header written with the same flags.
 *
 * Each enabled group is written whether or not the row has values for it
 * (missing values are empty cells), so every row of a file has the column
 * count of its header: a GPU row that carries no profile metadata, and a CPU
 * row inside a GPU binary's file, both stay under the header names. Every
 * text cell (the test name, minLevel, the profile and metadata cells, the GPU
 * model and compute capability) is written with detail::writeCsvCell(), so
 * text holding a comma, a quote or a line break stays one cell; numbers and
 * the 0/1 flags cannot hold a delimiter and are written as they are.
 *
 * @param csv             Output stream (opened in text mode).
 * @param row             The result row.
 * @param includeProfile  Same value the header was written with.
 * @param includeMetadata Same value the header was written with.
 * @param includeGpu      Same value the header was written with.
 * @note NOT RT-safe (file I/O, heap allocation).
 */
inline void writeCsvRow(std::ofstream& csv, const PerfRow& row, bool includeProfile,
                        bool includeMetadata, bool includeGpu) {
  // A text cell after the first, with the delimiter before it.
  const auto TEXT_CELL = [&csv](const std::string& text) {
    csv << ",";
    detail::writeCsvCell(csv, text);
  };

  detail::writeCsvCell(csv, row.testName);
  csv << "," << row.cycles << "," << row.repeats << "," << row.warmup << "," << row.threads << ","
      << row.msgBytes << "," << (row.console ? "1" : "0") << "," << (row.nonBlocking ? "1" : "0");
  TEXT_CELL(row.minLevel);
  // A measurement the harness did not time (PerfRow::timed) has no timing to
  // write: its wall*, callsPerSecond and stable cells stay empty.
  if (row.timed) {
    csv << "," << row.stats.median << "," << row.stats.p10 << "," << row.stats.p90 << ","
        << row.stats.p99 << "," << row.stats.p999 << "," << row.stats.min << "," << row.stats.max
        << "," << row.stats.mean << "," << row.stats.stddev << "," << row.stats.cv << ","
        << row.callsPerSecond << "," << (row.stable ? "1" : "0");
  } else {
    csv << ",,,,,,,,,,,,";
  }
  csv << "," << row.cvThreshold;

  // Profile columns
  if (includeProfile) {
    TEXT_CELL(row.profileTool.value_or(""));
    TEXT_CELL(row.profileDir.value_or(""));
  }

  // Metadata columns
  if (includeMetadata) {
    TEXT_CELL(row.timestamp);
    TEXT_CELL(row.gitHash);
    TEXT_CELL(row.hostname);
    TEXT_CELL(row.platform);
  }

  // GPU columns (base + multi-GPU + Unified Memory)
  if (includeGpu) {
    TEXT_CELL(row.gpuModel.value_or(""));
    TEXT_CELL(row.computeCapability.value_or(""));
    csv << "," << (row.kernelTimeUs ? std::to_string(*row.kernelTimeUs) : "");
    csv << "," << (row.transferTimeUs ? std::to_string(*row.transferTimeUs) : "");
    csv << "," << (row.h2dBytes ? std::to_string(*row.h2dBytes) : "");
    csv << "," << (row.d2hBytes ? std::to_string(*row.d2hBytes) : "");
    csv << "," << (row.speedupVsCpu ? std::to_string(*row.speedupVsCpu) : "");
    csv << "," << (row.memBandwidthGBs ? std::to_string(*row.memBandwidthGBs) : "");
    csv << "," << (row.occupancy ? std::to_string(*row.occupancy) : "");
    csv << "," << (row.smClockMHz ? std::to_string(*row.smClockMHz) : "");
    csv << "," << (row.throttling ? (*row.throttling ? "1" : "0") : "");

    csv << "," << (row.powerDrawW ? std::to_string(*row.powerDrawW) : "");
    csv << "," << (row.powerLimitW ? std::to_string(*row.powerLimitW) : "");
    csv << "," << (row.temperatureC ? std::to_string(*row.temperatureC) : "");
    csv << "," << (row.temperatureDeltaC ? std::to_string(*row.temperatureDeltaC) : "");

    csv << "," << (row.cuptiKernelLaunches ? std::to_string(*row.cuptiKernelLaunches) : "");
    csv << "," << (row.cuptiRegistersMedian ? std::to_string(*row.cuptiRegistersMedian) : "");
    csv << "," << (row.cuptiRegistersMax ? std::to_string(*row.cuptiRegistersMax) : "");
    csv << "," << (row.cuptiStaticSmemBytes ? std::to_string(*row.cuptiStaticSmemBytes) : "");
    csv << "," << (row.cuptiDynamicSmemBytes ? std::to_string(*row.cuptiDynamicSmemBytes) : "");

    csv << "," << (row.deviceId ? std::to_string(*row.deviceId) : "");
    csv << "," << (row.deviceCount ? std::to_string(*row.deviceCount) : "");
    csv << "," << (row.multiGpuEfficiency ? std::to_string(*row.multiGpuEfficiency) : "");
    csv << "," << (row.p2pBandwidthGBs ? std::to_string(*row.p2pBandwidthGBs) : "");

    csv << "," << (row.umPageFaults ? std::to_string(*row.umPageFaults) : "");
    csv << "," << (row.umH2DMigrations ? std::to_string(*row.umH2DMigrations) : "");
    csv << "," << (row.umD2HMigrations ? std::to_string(*row.umD2HMigrations) : "");
    csv << "," << (row.umMigrationTimeUs ? std::to_string(*row.umMigrationTimeUs) : "");
    csv << "," << (row.umThrashing ? (*row.umThrashing ? "1" : "0") : "");
  }

  csv << "\n";
}

/**
 * @brief Write a single result row, taking the column groups from the row.
 *
 * Its test for the GPU group leaves out the power, temperature and CUPTI
 * cells, so a row holding only those is written without them.
 *
 * @deprecated Pass the flags the header was written with to the overload
 * above.
 * @note NOT RT-safe (file I/O, heap allocation).
 */
[[deprecated("pass the flags the header was written with: writeCsvRow(csv, row, includeProfile, "
             "includeMetadata, includeGpu)")]] inline void
writeCsvRow(std::ofstream& csv, const PerfRow& row) {
  const bool HAS_PROFILE = row.profileTool.has_value() || row.profileDir.has_value();
  const bool HAS_METADATA = !row.timestamp.empty() || !row.gitHash.empty() ||
                            !row.hostname.empty() || !row.platform.empty();
  const bool HAS_GPU = row.gpuModel.has_value() || row.computeCapability.has_value() ||
                       row.kernelTimeUs.has_value() || row.transferTimeUs.has_value() ||
                       row.h2dBytes.has_value() || row.d2hBytes.has_value() ||
                       row.speedupVsCpu.has_value() || row.memBandwidthGBs.has_value() ||
                       row.occupancy.has_value() || row.smClockMHz.has_value() ||
                       row.throttling.has_value() || row.deviceId.has_value() ||
                       row.deviceCount.has_value() || row.multiGpuEfficiency.has_value() ||
                       row.p2pBandwidthGBs.has_value() || row.umPageFaults.has_value() ||
                       row.umH2DMigrations.has_value() || row.umD2HMigrations.has_value() ||
                       row.umMigrationTimeUs.has_value() || row.umThrashing.has_value();
  writeCsvRow(csv, row, HAS_PROFILE, HAS_METADATA, HAS_GPU);
}

} // namespace bench
} // namespace vernier

#endif // VERNIER_PERFCSV_HPP
