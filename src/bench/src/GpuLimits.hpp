#ifndef VERNIER_BENCH_GPULIMITS_HPP
#define VERNIER_BENCH_GPULIMITS_HPP
/**
 * @file GpuLimits.hpp
 * @brief The two limits a run can ask its GPU measurements to meet
 *        (PerfGpuConfig::checkSpeedup, PerfGpuConfig::checkTransferOverhead),
 *        compared with one measurement.
 *
 * Private to the GPU harness (PerfGpuHarness.cu), which throws and reports
 * what it finds here, and not installed; host code only.
 */

#include "src/bench/inc/PerfGpuConfig.hpp"
#include "src/bench/inc/PerfGpuStats.hpp"

#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace vernier {
namespace bench {
namespace gpu_limits {

/** @brief One limit the run asked for against one measurement; no text when it is met. */
struct Verdict {
  const char* request;   ///< The request's name in a report: its flag's
  const char* remedy;    ///< What to do about a missing part
  std::string unmet{};   ///< The value and the limit it does not meet, or a limit nothing meets
  std::string missing{}; ///< What the comparison needs and the measurement does not have
};

/**
 * @brief @p value and @p limit, two numbers that differ, as text that shows it:
 *        six digits each, or the fewest more that tell the two apart.
 */
inline std::pair<std::string, std::string> figures(double value, double limit) {
  char a[32];
  char b[32];
  int digits = 6;
  do {
    std::snprintf(a, sizeof(a), "%.*g", digits, value);
    std::snprintf(b, sizeof(b), "%.*g", digits, limit);
  } while (std::strcmp(a, b) == 0 && digits++ < std::numeric_limits<double>::max_digits10);
  return {a, b};
}

/**
 * @brief The verdicts on one measurement, one for each limit @p cfg asks for,
 *        the speedup's first. A limit nothing can meet (NaN, an infinite
 *        speedup, an overhead of minus infinity), which the flags refuse and
 *        code can set, is unmet whatever was measured.
 * @param speedup  Its speedupVsCpu: 0 without a CPU baseline to use.
 * @param copies   Its declared copies, no bytes without any.
 * @param kernelUs Its time for one launch (us): 0 without a repeat, and no
 *                 finite number without a launch in one.
 * @param timed    False under Nsight Compute, where no measurement is timed.
 */
inline std::vector<Verdict> compare(const PerfGpuConfig& cfg, double speedup,
                                    const MemoryTransferProfile& copies, double kernelUs,
                                    bool timed) {
  constexpr double INF = std::numeric_limits<double>::infinity();
  const double ROUND_TRIP_US = kernelUs + copies.h2dTimeUs + copies.d2hTimeUs;
  std::string untimed;
  if (!timed) {
    untimed = "a time (Nsight Compute profiles this process)";
  } else if (!(ROUND_TRIP_US > 0.0 && ROUND_TRIP_US < INF)) {
    untimed = "a time (no repeat timed a launch)";
  }
  std::vector<Verdict> verdicts;

  if (cfg.checkSpeedup) {
    Verdict least{detail::MIN_SPEEDUP,
                  "Measure a cpuBaseline() first, in the test or once in its suite, and not under "
                  "Nsight Compute; or run without --min-speedup (or leave "
                  "PerfGpuConfig::checkSpeedup false)."};
    if (!(cfg.minSpeedupVsCpu < INF)) {
      least.unmet =
          "PerfGpuConfig::minSpeedupVsCpu is not a finite number, so no speedup can meet it";
    } else if (!untimed.empty() || speedup <= 0.0) {
      least.missing =
          (untimed.empty() ? "a CPU baseline" : untimed) + ", so its speedup was not checked";
    } else if (speedup < cfg.minSpeedupVsCpu) {
      const auto [MEASURED, LIMIT] = figures(speedup, cfg.minSpeedupVsCpu);
      least.unmet =
          "speedup " + MEASURED + "x is below the limit of " + LIMIT + "x (--min-speedup)";
    }
    verdicts.push_back(least);
  }

  if (cfg.checkTransferOverhead) {
    Verdict most{detail::MAX_TRANSFER_OVERHEAD,
                 "Declare the copies (withHostToDevice(), withDeviceToHost(): cudaKernel() "
                 "measurements only), and not under Nsight Compute; leave a test without them, "
                 "such as any cudaKernelMultiGpu() one, out of the run (--gtest_filter=-<test>); "
                 "or run without --max-transfer-overhead (or leave "
                 "PerfGpuConfig::checkTransferOverhead false)."};
    const double OVERHEAD = copies.transferOverheadPct(kernelUs);
    if (!(cfg.maxTransferOverhead > -INF)) {
      most.unmet = "PerfGpuConfig::maxTransferOverhead is not a finite number, so no transfer "
                   "overhead can meet it";
    } else if (!untimed.empty() || copies.h2dBytes + copies.d2hBytes == 0) {
      most.missing = (untimed.empty() ? "a declared copy" : untimed) +
                     ", so its transfer overhead was not checked";
    } else if (OVERHEAD > cfg.maxTransferOverhead) {
      const auto [MEASURED, LIMIT] = figures(OVERHEAD, cfg.maxTransferOverhead);
      most.unmet = "transfer overhead " + MEASURED + "% is above the limit of " + LIMIT +
                   "% (--max-transfer-overhead)";
    }
    verdicts.push_back(most);
  }
  return verdicts;
}

} // namespace gpu_limits
} // namespace bench
} // namespace vernier

#endif // VERNIER_BENCH_GPULIMITS_HPP
