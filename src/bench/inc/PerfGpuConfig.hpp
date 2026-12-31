#ifndef VERNIER_PERFGPUCONFIG_HPP
#define VERNIER_PERFGPUCONFIG_HPP
/**
 * @file PerfGpuConfig.hpp
 * @brief GPU-specific configuration extensions.
 */

#include <string>
#include "src/bench/inc/PerfConfig.hpp"

namespace vernier {
namespace bench {

/* ----------------------------- PerfGpuConfig ----------------------------- */

/**
 * @brief GPU-specific configuration (extends PerfConfig).
 */
struct PerfGpuConfig {
  // ---- GPU warmup settings ----
  int gpuWarmup = 10;

  // ---- Memory transfer strategy ----
  enum class MemoryStrategy {
    Explicit, ///< Explicit H2D/D2H transfers (default)
    Unified,  ///< CUDA Unified Memory
    Pinned,   ///< Pinned host memory
    Mapped    ///< Zero-copy mapped memory
  };
  /// The memory strategy for the tests that allocate by one: --gpu-memory sets
  /// it (Explicit without the flag). Such a test reads it
  /// (PerfGpuCase::gpuConfig()) and makes its own allocation, as
  /// GpuMemoryStrategies.SelectedStrategy does. The harness reads it nowhere:
  /// it allocates no test's memory, and the choice asks for no unified-memory
  /// counters (captureUnifiedMemory).
  MemoryStrategy memStrategy = MemoryStrategy::Explicit;

  // ---- Profiling options ----
  /// What a row holds besides its times: off leaves the cells empty. No flag
  /// sets these three; a benchmark does, in the configuration it gives
  /// detail::setGlobalGpuConfig() before it builds the case.
  bool captureOccupancy = true;       ///< The occupancy estimate (or why there is none, on stderr)
  bool captureClockSpeeds = true;     ///< NVML's clock, power and temperature readings
  bool captureMemoryBandwidth = true; ///< The copies' rate; they are counted and timed either way

  /// An explicit request for unified-memory counters: --capture-um sets it,
  /// and a caller that sets it makes the same request. Choosing a memory
  /// strategy (memStrategy, --gpu-memory) does not set it. Each measurement
  /// made with this set records CUPTI's unified-memory counters over its
  /// timed window, in a window of the counters alone
  /// (GpuStats::unifiedMemory). Where it cannot (CUPTI refuses them on
  /// a platform without them, or stood down, or this build has none), or a
  /// window's records are incomplete or, in a multi-GPU measurement, it could
  /// not make the caller's device current again, the measurement reports the
  /// request as failed, its counters stay empty, and a run whose tests pass
  /// exits with status 4 (ProfilerRegistry::finishRun()).
  bool captureUnifiedMemory = false;

  // ---- Device selection ----
  int deviceId = 0;

  // ---- Stream configuration ----
  /// Make the case's stream at the device's greatest priority (true) or at
  /// the default one. Either way it is a blocking stream: work a measured
  /// callable puts on the legacy default stream is ordered with it and timed
  /// (PerfGpuCase::cudaKernel() says what is not).
  bool useHighPriorityStream = true;

  // ---- Limits a run can ask for ----
  /// The least speedup that passes under checkSpeedup: a ratio, the CPU
  /// baseline's time per call over the measurement's round trip (the row's
  /// speedupVsCpu).
  double minSpeedupVsCpu = 1.0;
  /// The most transfer overhead that passes under checkTransferOverhead: a
  /// percentage, the declared copies' part of the copies and one launch
  /// (MemoryTransferProfile::transferOverheadPct()).
  double maxTransferOverhead = 50.0;

  /// Requests for the two limits: --min-speedup and --max-transfer-overhead
  /// set one with its value, and a caller that sets one makes the same
  /// request. Without them the limits are compared with nothing. Each GPU
  /// measurement made with one set is compared once its row is published. One
  /// that does not meet the limit fails its test: measure() throws, naming the
  /// measured value and the limit, or the member that holds a limit nothing can
  /// meet, such as NaN. One with nothing to compare (no CPU baseline, no
  /// declared copy, or no times: under Nsight Compute, or without a repeat)
  /// fails the request: the run says what is missing, the test goes on, and a
  /// run whose tests pass exits with status 4 (ProfilerRegistry::finishRun()).
  /// So does a run that has one set when its tests start and makes no GPU
  /// measurement.
  bool checkSpeedup = false;
  bool checkTransferOverhead = false;

  /**
   * @brief GPU settings derived from @p base: the warmup count, and the
   *        Unified memory strategy when the profile args contain "unified".
   *
   * The strategy is recorded in memStrategy only. It does not ask for
   * unified-memory counters (captureUnifiedMemory stays false), and the
   * harness does not allocate a test's memory: the test makes its own
   * allocation.
   */
  static PerfGpuConfig fromPerfConfig(const PerfConfig& base) {
    PerfGpuConfig gpu;

    if (base.warmup <= 3) {
      gpu.gpuWarmup = 10;
    } else {
      gpu.gpuWarmup = 15;
    }

    if (base.profileArgs.find("unified") != std::string::npos) {
      gpu.memStrategy = MemoryStrategy::Unified;
    }

    return gpu;
  }
};

/* --------------------------------- API --------------------------------- */

/**
 * @brief Parse GPU-specific flags (extends parsePerfFlags).
 *
 * Call it after parsePerfFlags(), as PERF_GPU_MAIN() does; the macro then
 * makes the result the process's GPU configuration, which each GPU case
 * copies when it is built (PerfGpuCase::gpuConfig()). A missing value, or a
 * --gpu-memory value other than explicit, unified, pinned or mapped, is a
 * usage error: the parser names it on stderr and exits with status 2.
 */
inline void parseGpuFlags(PerfGpuConfig& cfg, int* argc, char** argv) {
  const auto NEED_ARG = [&](const char* name, int i) -> const char* {
    if (i + 1 >= *argc) {
      std::fprintf(stderr, "Missing value for %s\n", name);
      std::exit(2);
    }
    return argv[i + 1];
  };

  int w = 1;
  for (int i = 1; i < *argc; ++i) {
    std::string_view a = argv[i];

    // A numeric value is refused unless it is a number of its kind in range,
    // as parsePerfFlags() refuses one.
    if (a == "--gpu-warmup") {
      cfg.gpuWarmup = detail::countFlagValue(a, NEED_ARG("--gpu-warmup", i), 1);
      ++i;
    } else if (a == "--gpu-device") {
      cfg.deviceId = detail::countFlagValue(a, NEED_ARG("--gpu-device", i), 0);
      ++i;
    } else if (a == "--gpu-memory") {
      // A memory strategy only: no request for unified-memory counters. Any
      // other value is refused, so a mistyped strategy cannot run another.
      std::string_view strategy = NEED_ARG("--gpu-memory", i);
      if (strategy == "unified") {
        cfg.memStrategy = PerfGpuConfig::MemoryStrategy::Unified;
      } else if (strategy == "pinned") {
        cfg.memStrategy = PerfGpuConfig::MemoryStrategy::Pinned;
      } else if (strategy == "explicit") {
        cfg.memStrategy = PerfGpuConfig::MemoryStrategy::Explicit;
      } else if (strategy == "mapped") {
        cfg.memStrategy = PerfGpuConfig::MemoryStrategy::Mapped;
      } else {
        std::fprintf(stderr,
                     "--gpu-memory: '%.*s' is not a memory strategy (explicit, unified, pinned "
                     "or mapped)\n",
                     static_cast<int>(strategy.size()), strategy.data());
        std::exit(2);
      }
      ++i;
    } else if (a == "--min-speedup") {
      const char* RAW = NEED_ARG("--min-speedup", i);
      const std::optional<double> SPEEDUP = parseDecimal(RAW);
      if (!SPEEDUP) {
        detail::refuseFlagValue(a, RAW, "a number of 0 or more (digits with an optional fraction)");
      }
      cfg.minSpeedupVsCpu = *SPEEDUP;
      cfg.checkSpeedup = true;
      ++i;
    } else if (a == "--max-transfer-overhead") {
      const char* RAW = NEED_ARG("--max-transfer-overhead", i);
      const std::optional<double> PERCENT = parseDecimal(RAW);
      if (!PERCENT || *PERCENT > 100.0) {
        detail::refuseFlagValue(a, RAW,
                                "a percentage from 0 to 100 (digits with an optional fraction)");
      }
      cfg.maxTransferOverhead = *PERCENT;
      cfg.checkTransferOverhead = true;
      ++i;
    } else if (a == "--capture-um") {
      // Asks for unified-memory counters (see captureUnifiedMemory)
      cfg.captureUnifiedMemory = true;
    } else {
      argv[w++] = argv[i];
    }
  }
  *argc = w;
}

/* ------------------------------ GPU Mode Flag ------------------------------ */

/**
 * @brief Lightweight cross-cutting flag: was PERF_GPU_MAIN called in this
 *        process? Read by CPU-side components (PerfListener) that need to
 *        decide whether to emit the GPU section of the schema but can't
 *        pull PerfGpuHarness.hpp (CUDA-dependent).
 *
 * Lives here rather than in a dedicated header because PerfGpuConfig is the
 * existing CUDA-free GPU-configuration boundary already included by both
 * PERF_GPU_MAIN and PerfListener; co-locating the flag avoids a one-file
 * header just for a bool.
 */
namespace detail {

inline bool& gpuModeFlag() {
  static bool active = false;
  return active;
}

inline void markGpuMode() { gpuModeFlag() = true; }
inline bool isGpuModeActive() { return gpuModeFlag(); }

/* ------------------------------ GPU Settings ------------------------------ */

/// The two limits' names in a run's reports: their flags'.
inline constexpr const char* MIN_SPEEDUP = "min-speedup";
inline constexpr const char* MAX_TRANSFER_OVERHEAD = "max-transfer-overhead";

// Global GPU config storage (similar to perfConfigSingleton). It is read where
// each GPU case is built, and by PerfListener's summary listener for the
// limits a run asks for.
inline PerfGpuConfig& gpuConfigSingleton() {
  static PerfGpuConfig cfg{};
  return cfg;
}

inline void setGlobalGpuConfig(const PerfGpuConfig& cfg) {
  gpuConfigSingleton() = cfg;
  // Mark this binary as a GPU run so PerfListener / other CUDA-free
  // consumers emit the GPU section of the CSV / pick GPU-aware defaults.
  markGpuMode();
}

inline const PerfGpuConfig& getGlobalGpuConfig() { return gpuConfigSingleton(); }

} // namespace detail

} // namespace bench
} // namespace vernier

#endif // VERNIER_PERFGPUCONFIG_HPP