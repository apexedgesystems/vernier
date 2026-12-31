#ifndef VERNIER_PERFLISTENER_HPP
#define VERNIER_PERFLISTENER_HPP
/**
 * @file PerfListener.hpp
 * @brief GoogleTest event listener for centralized perf result emission.
 *
 * Handles multi-GPU CSV columns and Unified Memory CSV columns.
 * Passes all UM fields to writeCsvRow for complete data capture.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "src/bench/inc/PerfConfig.hpp"
#include "src/bench/inc/PerfCsv.hpp"
#include "src/bench/inc/PerfGpuConfig.hpp"
#include "src/bench/inc/PerfRegistry.hpp"
#include "src/bench/inc/ProfilerRegistry.hpp"

namespace vernier {
namespace bench {

/* ----------------------------- CsvListener ----------------------------- */

namespace detail {

/**
 * @brief GoogleTest listener that appends one CSV row per completed
 * measurement of each finished test.
 *
 * Takes every row the test published in PerfRegistry, named by the registry
 * (a case that measured more than once has a row per measurement, named
 * `<case>/<label>`), and writes them as recorded, in completion order.
 * The config columns are the case's own (a --target-time case's calibrated
 * cycles, a per-case thread count), which can differ from the process-wide
 * config; the harness that built the row is the only authority on them.
 *
 * The header reaches the file when the listener opens it, and each test's
 * rows reach it at the test's end, as one block written once and flushed, so
 * a run that ends without closing the file (the watchdog's timeout, a kill, a
 * crash) leaves the header and every completed test's rows whole.
 *
 * @note NOT RT-safe (file I/O, heap allocation).
 */
class CsvListener : public ::testing::EmptyTestEventListener {
public:
  explicit CsvListener(std::string path, bool includeProfile, bool includeGpu)
      : path_(std::move(path)), includeProfile_(includeProfile), includeGpu_(includeGpu) {
    errno = 0;
    out_.open(path_, std::ios::out | std::ios::trunc);
    if (out_) {
      writeCsvHeader(out_, includeProfile_, /*includeMetadata=*/true, includeGpu_);
      out_.flush();
    } else {
      openError_ = errno;
    }
  }
  ~CsvListener() override {
    if (out_) {
      out_.flush();
      out_.close();
    }
  }

  void OnTestEnd(const ::testing::TestInfo& /*info*/) override {
    // The test's rows leave the registry whether or not the file opened, so
    // none of them waits into the next test.
    std::vector<PerfRow> rows = PerfRegistry::instance().takeAll();
    if (!out_) {
      return;
    }

    std::ostringstream block;
    for (PerfRow& row : rows) {
      // Clear profile metadata if not including profile columns
      if (!includeProfile_) {
        row.profileTool.reset();
        row.profileDir.reset();
      }

      // The header's own flags, so the row has the header's column count
      // whatever this particular row carries.
      writeCsvRow(block, row, includeProfile_, /*includeMetadata=*/true, includeGpu_);
    }
    out_ << block.str();
    out_.flush();
  }

  /** @return true when the file was opened for writing. */
  [[nodiscard]] bool isOpen() const { return static_cast<bool>(out_); }

  /** @return Why the file could not be opened: errno of the open, 0 if open or unknown. */
  [[nodiscard]] int openError() const noexcept { return openError_; }

private:
  std::string path_;
  std::ofstream out_{};
  bool includeProfile_{false};
  bool includeGpu_{false};
  int openError_{0};
};

} // namespace detail

/* --------------------------------- API --------------------------------- */

/**
 * @brief Print end-of-run summary table from accumulated results.
 *
 * Format, when every test published one row:
 * @code
 * ====================================================================================
 * Test                                 Median (us)     CV%     Calls/s  Status
 * ------------------------------------------------------------------------------------
 * CoreFeatures.BasicThroughput               0.034    4.2%       29.4M  OK
 * CoreFeatures.MemoryProfileTracking         0.089   12.3%       11.2M  UNSTABLE
 * ------------------------------------------------------------------------------------
 * 2 tests | 1 stable | 1 unstable
 * @endcode
 *
 * When a test published more than one row the footer names both counts, and
 * the stable and unstable counts are rows:
 * @code
 * 3 rows from 2 tests | 2 stable | 1 unstable
 * @endcode
 *
 * A row the harness did not time (PerfSummaryEntry::timed: a row measured
 * under Nsight Compute) shows no numbers, and the footer counts it:
 * @code
 * Saxpy.G1                                     -       -           -  NOT TIMED
 * ...
 * 2 tests | 1 stable | 0 unstable | 1 not timed
 * @endcode
 *
 * @param entries One entry per published row.
 * @param tests   Tests that published the entries. When it is at least 1 and
 *                smaller than the number of entries the footer names both
 *                counts; otherwise it counts one test per row.
 * @note NOT RT-safe (console I/O, heap allocation).
 */
inline void printSummaryTable(const std::vector<PerfSummaryEntry>& entries, std::size_t tests = 0) {
  if (entries.empty()) {
    return;
  }

  // Find longest test name for column alignment
  std::size_t maxNameLen = 4; // "Test"
  for (const auto& e : entries) {
    maxNameLen = std::max(maxNameLen, e.testName.size());
  }
  // Cap at 50 to prevent absurd widths
  if (maxNameLen > 50) {
    maxNameLen = 50;
  }

  const int TOTAL_WIDTH = static_cast<int>(maxNameLen) + 50; // name + numeric columns

  // Header
  std::fprintf(stdout, "\n");
  for (int i = 0; i < TOTAL_WIDTH; ++i) {
    std::fputc('=', stdout);
  }
  std::fprintf(stdout, "\n%-*s  %12s  %6s  %10s  %s\n", static_cast<int>(maxNameLen), "Test",
               "Median (us)", "CV%", "Calls/s", "Status");
  for (int i = 0; i < TOTAL_WIDTH; ++i) {
    std::fputc('-', stdout);
  }
  std::fprintf(stdout, "\n");

  // Rows
  int stableCount = 0;
  int unstableCount = 0;
  int untimedCount = 0;
  for (const auto& e : entries) {
    // Truncate long names
    std::string displayName = e.testName;
    if (displayName.size() > maxNameLen) {
      displayName = displayName.substr(0, maxNameLen - 2) + "..";
    }

    // A measurement the harness did not time has no numbers to show.
    if (!e.timed) {
      ++untimedCount;
      std::fprintf(stdout, "%-*s  %12s  %6s  %10s  %s\n", static_cast<int>(maxNameLen),
                   displayName.c_str(), "-", "-", "-", "NOT TIMED");
      continue;
    }

    // Format calls/s compactly
    char cpsBuf[16];
    if (e.callsPerSecond >= 1e9) {
      std::snprintf(cpsBuf, sizeof(cpsBuf), "%.1fG", e.callsPerSecond / 1e9);
    } else if (e.callsPerSecond >= 1e6) {
      std::snprintf(cpsBuf, sizeof(cpsBuf), "%.1fM", e.callsPerSecond / 1e6);
    } else if (e.callsPerSecond >= 1e3) {
      std::snprintf(cpsBuf, sizeof(cpsBuf), "%.1fK", e.callsPerSecond / 1e3);
    } else {
      std::snprintf(cpsBuf, sizeof(cpsBuf), "%.0f", e.callsPerSecond);
    }

    const char* STATUS = e.stable ? "OK" : "UNSTABLE";
    if (e.stable) {
      ++stableCount;
    } else {
      ++unstableCount;
    }

    std::fprintf(stdout, "%-*s  %12.3f  %5.1f%%  %10s  %s\n", static_cast<int>(maxNameLen),
                 displayName.c_str(), e.medianUs, e.cv * 100.0, cpsBuf, STATUS);
  }

  // Footer
  for (int i = 0; i < TOTAL_WIDTH; ++i) {
    std::fputc('-', stdout);
  }
  if (tests > 0 && tests < entries.size()) {
    std::fprintf(stdout, "\n%d rows from %d test%s | %d stable | %d unstable",
                 static_cast<int>(entries.size()), static_cast<int>(tests), (tests == 1) ? "" : "s",
                 stableCount, unstableCount);
  } else {
    std::fprintf(stdout, "\n%d tests | %d stable | %d unstable", static_cast<int>(entries.size()),
                 stableCount, unstableCount);
  }
  if (untimedCount > 0) {
    std::fprintf(stdout, " | %d not timed", untimedCount);
  }
  std::fprintf(stdout, "\n");
}

/* ----------------------------- SummaryListener ----------------------------- */

namespace detail {

/**
 * @brief GoogleTest listener that prints the end-of-run summary table, and
 *        states the limits a run asks its GPU measurements to meet as its
 *        tests start (ProfilerRegistry::expectLimit()).
 *
 * It counts the tests that published rows, for the table's footer. When no CSV
 * listener takes each test's rows (no --csv), this one takes them at the
 * test's end instead, which gives the table's entries the rows' names and
 * keeps no more than one test's rows waiting in the registry.
 *
 * @note NOT RT-safe (console I/O, heap allocation).
 */
class SummaryListener : public ::testing::EmptyTestEventListener {
public:
  explicit SummaryListener(bool takeRows) : takeRows_(takeRows) {}

  // GoogleTest sends no start event for --help or a listing, which therefore
  // ask for nothing.
  void OnTestProgramStart(const ::testing::UnitTest& /*ut*/) override {
    const PerfGpuConfig& GPU = getGlobalGpuConfig();
    const auto ASK_FOR = [](const char* limit, const char* missing) {
      ProfilerRegistry::instance().expectLimit(
          limit, readinessResult(ReadinessCause::MISSING, missing, "", ReadinessStage::LIMIT));
    };
    if (GPU.checkSpeedup) {
      ASK_FOR(MIN_SPEEDUP, "a GPU measurement, so no speedup was checked");
    }
    if (GPU.checkTransferOverhead) {
      ASK_FOR(MAX_TRANSFER_OVERHEAD, "a GPU measurement, so no transfer overhead was checked");
    }
  }

  void OnTestStart(const ::testing::TestInfo& /*info*/) override {
    rowsAtTestStart_ = PerfRegistry::instance().summary().size();
  }

  void OnTestEnd(const ::testing::TestInfo& /*info*/) override {
    // A test counts once in the footer however many rows it published.
    if (PerfRegistry::instance().summary().size() > rowsAtTestStart_) {
      ++testsWithRows_;
    }
    if (takeRows_) {
      static_cast<void>(PerfRegistry::instance().takeAll());
    }
  }

  void OnTestProgramEnd(const ::testing::UnitTest& /*ut*/) override {
    const auto& ENTRIES = PerfRegistry::instance().summary();
    if (ENTRIES.size() >= 2) {
      printSummaryTable(ENTRIES, testsWithRows_);
    }
  }

private:
  bool takeRows_{false};
  std::size_t rowsAtTestStart_{0};
  std::size_t testsWithRows_{0};
};

} // namespace detail

inline void installPerfEventListener(const PerfConfig& cfg, ::testing::UnitTest* ut = nullptr) {
  if (!ut) {
    ut = ::testing::UnitTest::GetInstance();
  }

  // Always install the summary listener (end-of-run table); it takes each
  // test's rows itself only when no CSV listener will.
  auto& listeners = ut->listeners();
  listeners.Append(new detail::SummaryListener(/*takeRows=*/!cfg.csv));

  // CSV listener (only if --csv provided)
  if (!cfg.csv) {
    return;
  }

  const bool INCLUDE_PROFILE = !cfg.profileTool.empty();

  // Auto-detect GPU tests. The reliable signal is PERF_GPU_MAIN having run
  // (which flips a global flag); fall back to a test-name substring scan
  // for legacy / hand-rolled main() functions that don't go through the
  // PERF_GPU_MAIN macro.
  bool hasGpuTests = vernier::bench::detail::isGpuModeActive();
  if (!hasGpuTests) {
    for (int i = 0; i < ut->total_test_suite_count(); ++i) {
      const auto* suite = ut->GetTestSuite(i);
      for (int j = 0; j < suite->total_test_count(); ++j) {
        const auto* info = suite->GetTestInfo(j);
        std::string name = std::string(suite->name()) + "." + info->name();
        if (name.find("Gpu") != std::string::npos || name.find("CUDA") != std::string::npos ||
            name.find("GPU") != std::string::npos) {
          hasGpuTests = true;
          break;
        }
      }
      if (hasGpuTests)
        break;
    }
  }

  // A file that cannot be written is a usage error, stated before any test
  // runs: a run whose rows go nowhere would otherwise look like a success.
  auto csv = std::make_unique<detail::CsvListener>(*cfg.csv, INCLUDE_PROFILE, hasGpuTests);
  if (!csv->isOpen()) {
    const int ERR = csv->openError();
    std::fprintf(stderr, "[csv] cannot write --csv '%s': %s\n", cfg.csv->c_str(),
                 (ERR != 0) ? std::strerror(ERR) : "the file could not be opened for writing");
    std::exit(2);
  }
  listeners.Append(csv.release());
}

} // namespace bench
} // namespace vernier

#endif // VERNIER_PERFLISTENER_HPP