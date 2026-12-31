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
#include <string>
#include <vector>

namespace vernier {
namespace bench {
namespace gpu_limits {

/** @brief One limit the run asked for against one measurement; no text when it is met. */
struct Verdict {
  const char* request;   ///< The request's name in a report: its flag's
  const char* remedy;    ///< What to do about a missing part
  std::string unmet{};   ///< The measured value and the limit it does not meet
  std::string missing{}; ///< What the comparison needs and the measurement does not have
};

/**
 * @brief The verdicts on one measurement, one for each limit @p cfg asks for,
 *        the speedup's first.
 * @param speedup  Its speedupVsCpu: 0 without a CPU baseline to use.
 * @param copies   Its declared copies, no bytes without any.
 * @param kernelUs Its time for one launch (us).
 * @param timed    False under Nsight Compute, where no measurement is timed.
 */
inline std::vector<Verdict> compare(const PerfGpuConfig& cfg, double speedup,
                                    const MemoryTransferProfile& copies, double kernelUs,
                                    bool timed) {
  const auto FIGURE = [](double value) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.6g", value);
    return std::string(text);
  };
  const std::string UNTIMED = "a time (Nsight Compute profiles this process)";
  std::vector<Verdict> verdicts;

  if (cfg.checkSpeedup) {
    Verdict least{detail::MIN_SPEEDUP,
                  "Measure a cpuBaseline() first, in the test or once in its suite, and not under "
                  "Nsight Compute; or run without --min-speedup (or leave "
                  "PerfGpuConfig::checkSpeedup false)."};
    if (!timed || speedup <= 0.0) {
      least.missing = (timed ? "a CPU baseline" : UNTIMED) + ", so its speedup was not checked";
    } else if (speedup < cfg.minSpeedupVsCpu) {
      least.unmet = "speedup " + FIGURE(speedup) + "x is below the limit of " +
                    FIGURE(cfg.minSpeedupVsCpu) + "x (--min-speedup)";
    }
    verdicts.push_back(least);
  }

  if (cfg.checkTransferOverhead) {
    Verdict most{detail::MAX_TRANSFER_OVERHEAD,
                 "Declare the copies (withHostToDevice(), withDeviceToHost()), and not under "
                 "Nsight Compute; or run without --max-transfer-overhead (or leave "
                 "PerfGpuConfig::checkTransferOverhead false)."};
    const double OVERHEAD = copies.transferOverheadPct(kernelUs);
    if (!timed || copies.h2dBytes + copies.d2hBytes == 0) {
      most.missing =
          (timed ? "a declared copy" : UNTIMED) + ", so its transfer overhead was not checked";
    } else if (OVERHEAD > cfg.maxTransferOverhead) {
      most.unmet = "transfer overhead " + FIGURE(OVERHEAD) + "% is above the limit of " +
                   FIGURE(cfg.maxTransferOverhead) + "% (--max-transfer-overhead)";
    }
    verdicts.push_back(most);
  }
  return verdicts;
}

} // namespace gpu_limits
} // namespace bench
} // namespace vernier

#endif // VERNIER_BENCH_GPULIMITS_HPP
