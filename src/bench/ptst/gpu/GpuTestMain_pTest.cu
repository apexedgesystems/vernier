/**
 * @file GpuTestMain_pTest.cu
 * @brief Main entry point for GPU benchmark tests
 *
 * The GPU test binary's main() is PERF_GPU_MAIN(): it checks the loaded
 * libraries against these headers, parses the CPU and GPU command-line flags,
 * installs the CSV listener when --csv is given, runs the tests, warns when a
 * --profile run's filter selects none, and returns the run's status (a failed
 * --profile request makes it 4 when the tests pass).
 */

#include <gtest/gtest.h>

#include "src/bench/inc/Perf.hpp"
#include "src/bench/inc/PerfGpu.hpp"

PERF_GPU_MAIN()
