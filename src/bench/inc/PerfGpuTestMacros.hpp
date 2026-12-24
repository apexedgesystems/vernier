#ifndef VERNIER_PERFGPUTESTMACROS_HPP
#define VERNIER_PERFGPUTESTMACROS_HPP
/**
 * @file PerfGpuTestMacros.hpp
 * @brief Test declaration macros for GPU benchmarks with multi-GPU support,
 *        and PERF_GPU_MAIN(), which parses the GPU flags as well as the
 *        common ones.
 */

#include <string>

#include "src/bench/inc/PerfAbi.hpp"
#include "src/bench/inc/PerfGpuHarness.hpp"
#include "src/bench/inc/PerfConfig.hpp"
#include "src/bench/inc/PerfGpuConfig.hpp"
#include "src/bench/inc/PerfTestMacros.hpp"

/* ----------------------------- Test Declaration Macros ----------------------------- */

// PERF_GPU_THROUGHPUT, PERF_GPU_LATENCY and PERF_GPU_BANDWIDTH are other names
// for PERF_GPU_TEST: each declares a plain TEST and changes nothing else.
#define PERF_GPU_TEST(Suite, Name) TEST(Suite, Name)
#define PERF_GPU_THROUGHPUT(Suite, Name) TEST(Suite, Name)
#define PERF_GPU_LATENCY(Suite, Name) TEST(Suite, Name)
#define PERF_GPU_COMPARISON(Suite, Name) TEST(Suite, Name)
#define PERF_GPU_BANDWIDTH(Suite, Name) TEST(Suite, Name)

/**
 * @brief Multi-GPU scaling test macro.
 *
 * Use for tests that scale across multiple GPUs or vary launch configurations.
 *
 * Example:
 * @code{.cpp}
 * PERF_GPU_SCALING(MatMul, MultiGpu) {
 *   PERF_GPU_GUARD(perf);
 *
 *   auto results = perf.cudaKernelMultiGpu(4,
 *     [&](int dev, cudaStream_t s) {
 *       kernel<<<grid, block, 0, s>>>(d_data[dev]);
 *     }
 *   ).measure();
 *
 *   EXPECT_LT(results.aggregatedStats.multiGpu->loadImbalance, 1.2);
 * }
 * @endcode
 */
#define PERF_GPU_SCALING(Suite, Name) TEST(Suite, Name)

/* ----------------------------- Scoped Guard ----------------------------- */

// Check the loaded libraries against these headers, construct a PerfGpuCase
// and auto-attach profiler hooks. Multi-statement form (PerfGpuCase is
// non-movable, so a return-by-value helper is not possible); the user's
// trailing semicolon terminates the attach call. The check comes first because
// the PerfGpuCase constructor already hands a PerfConfig to libbench_cuda.
#define UB_PERF_GPU_GUARD(varName)                                                                 \
  vernier::bench::ensureBenchGpuAbi();                                                             \
  vernier::bench::PerfGpuCase varName{                                                             \
      ::testing::UnitTest::GetInstance()->current_test_info()->test_suite_name() +                 \
          std::string(".") + ::testing::UnitTest::GetInstance()->current_test_info()->name(),      \
      vernier::bench::detail::getPerfConfig()};                                                    \
  vernier::bench::attachGpuProfilerHooks(varName, vernier::bench::detail::getPerfConfig())

/** @brief Preferred name for the GPU guard; UB_PERF_GPU_GUARD stays as a
 *  compatibility alias. */
#define PERF_GPU_GUARD(varName) UB_PERF_GPU_GUARD(varName)

/* ----------------------------- GPU Main Macro ----------------------------- */

/**
 * @brief GPU-aware main() that parses both CPU and GPU flags.
 *
 * Use this instead of PERF_MAIN() in GPU test binaries. Calls parseGpuFlags()
 * to read --gpu-device, --gpu-memory, --capture-um and the other GPU options
 * into the process's GPU configuration, which each GPU case copies
 * (PerfGpuCase::gpuConfig()); --gpu-memory selects a strategy for the tests
 * that allocate by one.
 * Returns the run's status as PERF_MAIN() does (ProfilerRegistry::finishRun()).
 *
 * Usage in GPU test files:
 *   PERF_GPU_MAIN()  // Replaces entire main() function
 */
#define PERF_GPU_MAIN()                                                                            \
  int main(int argc, char** argv) {                                                                \
    vernier::bench::ensureBenchGpuAbi();                                                           \
    auto& cfg = vernier::bench::detail::perfConfigSingleton();                                     \
    vernier::bench::parsePerfFlags(cfg, &argc, argv);                                              \
    vernier::bench::PerfGpuConfig gpuCfg;                                                          \
    vernier::bench::parseGpuFlags(gpuCfg, &argc, argv);                                            \
    vernier::bench::detail::setGlobalGpuConfig(gpuCfg);                                            \
    vernier::bench::setGlobalPerfConfig(&cfg);                                                     \
    vernier::bench::installPerfEventListener(cfg);                                                 \
    ::testing::InitGoogleTest(&argc, argv);                                                        \
    const int _vernier_rc = RUN_ALL_TESTS();                                                       \
    VERNIER_WARN_IF_NO_TESTS_RAN_UNDER_PROFILE(cfg);                                               \
    return vernier::bench::ProfilerRegistry::instance().finishRun(                                 \
        cfg, _vernier_rc, ::testing::UnitTest::GetInstance()->test_to_run_count());                \
  }

/* -------------------------------- Detail -------------------------------- */

namespace vernier {
namespace bench {
namespace detail {

// Global GPU config storage (similar to perfConfigSingleton)
inline PerfGpuConfig& gpuConfigSingleton() {
  static PerfGpuConfig cfg{};
  return cfg;
}

inline void setGlobalGpuConfig(const PerfGpuConfig& cfg) {
  gpuConfigSingleton() = cfg;
  // Mark this binary as a GPU run so PerfListener / other CUDA-free
  // consumers emit the GPU section of the CSV / pick GPU-aware defaults.
  ::vernier::bench::detail::markGpuMode();
}

inline const PerfGpuConfig& getGlobalGpuConfig() { return gpuConfigSingleton(); }

} // namespace detail

} // namespace bench
} // namespace vernier

#endif // VERNIER_PERFGPUTESTMACROS_HPP