/**
 * @file GpuBasics_pTest.cu
 * @brief Basic GPU functionality validation tests
 *
 * This file validates fundamental GPU benchmarking capabilities: kernel timing,
 * memory transfers and basic GPU metrics (suite GpuBasics), and the speedup of
 * a GPU round trip over a CPU baseline (suite GpuSpeedup).
 *
 * Features tested:
 *  - Simple kernel execution and timing
 *  - Host-to-device and device-to-host transfers
 *  - CPU baseline comparison and speedup calculation (GpuSpeedup)
 *  - Basic occupancy tracking
 *  - Leaving the occupancy estimate or the copies' rate out of a row
 *
 * Expected behavior:
 *  - GPU kernels execute correctly
 *  - Transfers complete successfully
 *  - The speedup is reported as measured: with its transfers, a small
 *    memory-bound kernel's round trip can be slower than the CPU loop
 *  - Metrics are reasonable
 *
 * Usage:
 *   @code{.sh}
 *   # Run all GPU basics tests
 *   ./build/native-linux-release/bin/ptests/BenchmarkGPU_PTEST \
 *       --gtest_filter="GpuBasics.*:GpuSpeedup.*"
 *
 *   # With specific GPU device
 *   ./build/native-linux-release/bin/ptests/BenchmarkGPU_PTEST \
 *       --gtest_filter="GpuBasics.*:GpuSpeedup.*" --gpu-device 0
 *   @endcode
 *
 * Performance expectations:
 *  - Runtime: ~10 seconds total
 *  - Pass rate: 100% with CUDA GPU available
 *
 * @see PerfGpuCase
 * @see CudaKernelBuilder
 */

#include <gtest/gtest.h>
#include <cstdio>
#include <vector>
#include <cmath>

#include "src/bench/inc/Perf.hpp"
#include "src/bench/inc/PerfGpu.hpp"
#include "src/bench/ptst/gpu/CudaFloats.hpp"
#include "src/bench/ptst/helpers/TestHelpers.hpp"
#include "src/bench/utst/ScopedGpuConfig.hpp"

namespace ub = vernier::bench;
using vernier::bench::test::CudaFloats;
using vernier::bench::test::deviceCopyOf;
using vernier::bench::test::deviceFloats;
using vernier::bench::test::firstMismatch;
using vernier::bench::test::ScopedGpuConfig;

namespace {

/** @brief Simple vector addition kernel */
__global__ void vectorAddKernel(const float* a, const float* b, float* c, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    c[idx] = a[idx] + b[idx];
  }
}

/** @brief CPU version of vector addition */
void vectorAddCPU(const float* a, const float* b, float* c, int n) {
  for (int i = 0; i < n; ++i) {
    c[i] = a[i] + b[i];
  }
}

/** @brief Simple saxpy kernel */
__global__ void saxpyKernel(float a, const float* x, float* y, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    y[idx] = a * x[idx] + y[idx];
  }
}

} // anonymous namespace

/**
 * @brief Basic GPU kernel execution
 *
 * Validates that simple GPU kernels execute correctly and produce
 * valid timing measurements.
 *
 * @test SimpleKernelExecution
 *
 * Validates:
 *  - Kernel launches without error
 *  - Timing measurements are positive
 *  - Results are correct
 *
 * Expected performance:
 *  - Kernel time >0
 *  - Reasonable throughput
 */
PERF_GPU_TEST(GpuBasics, SimpleKernelExecution) {
  UB_PERF_GPU_GUARD(perf);

  const int N = 1024 * 1024;
  const size_t SIZE = N * sizeof(float);

  // Allocate host memory
  std::vector<float> h_a(N, 1.0f);
  std::vector<float> h_b(N, 2.0f);
  std::vector<float> h_c(N, 0.0f);

  // Allocate device memory, the inputs with their data for the warmup to read
  const CudaFloats d_a = deviceCopyOf(perf, h_a);
  const CudaFloats d_b = deviceCopyOf(perf, h_b);
  const CudaFloats d_c = deviceFloats(perf, N);
  ASSERT_TRUE(d_a && d_b && d_c) << "a CUDA allocation or copy failed";

  // Launch configuration
  const int threadsPerBlock = 256;
  const int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
  dim3 grid(blocksPerGrid);
  dim3 block(threadsPerBlock);

  // Warmup
  const auto LAUNCH = [&](cudaStream_t s) {
    vectorAddKernel<<<grid, block, 0, s>>>(d_a.get(), d_b.get(), d_c.get(), N);
  };
  perf.cudaWarmup(LAUNCH);

  // Measure
  auto result = perf.cudaKernel(LAUNCH)
                    .withHostToDevice(h_a.data(), d_a.get(), SIZE)
                    .withHostToDevice(h_b.data(), d_b.get(), SIZE)
                    .withDeviceToHost(d_c.get(), h_c.data(), SIZE)
                    .withLaunchConfig(grid, block)
                    .measure();

  // Validate measurements
  EXPECT_GT(result.kernelTimeUs, 0.0) << "Kernel time should be positive";
  EXPECT_GT(result.transferTimeUs, 0.0) << "Transfer time should be positive";
  EXPECT_GT(result.totalTimeUs, 0.0) << "Total time should be positive";

  // Validate results
  for (int i = 0; i < 100; ++i) {
    EXPECT_FLOAT_EQ(h_c[i], 3.0f) << "Result incorrect at index " << i;
  }
}

/**
 * @brief Occupancy tracking validation
 *
 * Validates that occupancy metrics are captured correctly when
 * launch configuration is provided.
 *
 * @test OccupancyTracking
 *
 * Validates:
 *  - Occupancy is calculated
 *  - Occupancy is in valid range [0,1]
 *  - Occupancy metrics are reasonable
 *
 * Expected performance:
 *  - Occupancy >0.5 for simple kernels
 */
PERF_GPU_TEST(GpuBasics, OccupancyTracking) {
  UB_PERF_GPU_GUARD(perf);

  const int N = 256 * 1024;
  const size_t SIZE = N * sizeof(float);

  // Allocate memory
  std::vector<float> h_x(N, 2.0f);
  std::vector<float> h_y(N, 1.0f);
  std::vector<float> h_out(N, 0.0f);

  const CudaFloats d_x = deviceCopyOf(perf, h_x);
  const CudaFloats d_y = deviceCopyOf(perf, h_y);
  ASSERT_TRUE(d_x && d_y) << "a CUDA allocation or copy failed";

  // Launch configuration
  const int threadsPerBlock = 256;
  const int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
  dim3 grid(blocksPerGrid);
  dim3 block(threadsPerBlock);

  const float a = 2.5f;

  // Warmup
  const auto LAUNCH = [&](cudaStream_t s) {
    saxpyKernel<<<grid, block, 0, s>>>(a, d_x.get(), d_y.get(), N);
  };
  perf.cudaWarmup(LAUNCH);

  // Measure with launch config (enables occupancy)
  auto result = perf.cudaKernel(LAUNCH)
                    .withHostToDevice(h_x.data(), d_x.get(), SIZE)
                    .withHostToDevice(h_y.data(), d_y.get(), SIZE)
                    .withDeviceToHost(d_y.get(), h_out.data(), SIZE)
                    .withLaunchConfig(grid, block) // THIS enables occupancy
                    .measure();

  // Validate occupancy captured
  const auto& occ = result.stats.occupancy;

  // Validate occupancy in valid range
  EXPECT_GE(occ.achievedOccupancy, 0.0) << "Occupancy should be >= 0";
  EXPECT_LE(occ.achievedOccupancy, 1.0) << "Occupancy should be <= 1";

  // For simple kernels, expect reasonable occupancy
  EXPECT_GT(occ.achievedOccupancy, 0.5)
      << "Occupancy too low for simple kernel: " << occ.achievedOccupancy;
}

/**
 * @brief A row without its occupancy estimate, and one without its copies' rate
 *
 * PerfGpuConfig::captureOccupancy and captureMemoryBandwidth each leave one
 * cell of a row empty when they are off; the copies are counted and timed
 * either way. The saxpy is measured with both on, then with each off:
 *   @code{.sh}
 *   ./build/native-linux-release/bin/ptests/BenchmarkGPU_PTEST \
 *       --gtest_filter=GpuBasics.CaptureSwitches --csv switches.csv
 *   @endcode
 *
 * @test CaptureSwitches
 *
 * Validates:
 *  - Each measurement starts from the same inputs
 *  - Each measurement counts the same copied bytes and times its copies
 *  - The occupancy estimate is there except with captureOccupancy off
 */
PERF_GPU_TEST(GpuBasics, CaptureSwitches) {
  const int N = 256 * 1024;
  const size_t SIZE = N * sizeof(float);
  const std::vector<float> h_x(N, 2.0f);
  const std::vector<float> h_y(N, 1.0f);
  std::vector<float> h_out(N, 0.0f);
  const dim3 block(256);
  const dim3 grid((N + block.x - 1) / block.x);

  // No flag sets the two switches. A case copies the process's GPU settings
  // when it is built, so each measurement's are in place before its case, and
  // the run's own are back however it ends.
  const ub::PerfGpuConfig RUN = ub::detail::getGlobalGpuConfig();
  const auto MEASURE = [&](const ub::PerfGpuConfig& settings, const char* label) {
    const ScopedGpuConfig GPU(settings);
    UB_PERF_GPU_GUARD(perf);
    const CudaFloats d_x = deviceCopyOf(perf, h_x);
    const CudaFloats d_y = deviceCopyOf(perf, h_y);
    ASSERT_TRUE(d_x && d_y) << label << ": a CUDA allocation or copy failed";

    const auto LAUNCH = [&](cudaStream_t s) {
      saxpyKernel<<<grid, block, 0, s>>>(2.5f, d_x.get(), d_y.get(), N);
    };
    perf.cudaWarmup(LAUNCH);
    const auto RESULT = perf.cudaKernel(LAUNCH, label)
                            .withHostToDevice(h_x.data(), d_x.get(), SIZE)
                            .withHostToDevice(h_y.data(), d_y.get(), SIZE)
                            .withDeviceToHost(d_y.get(), h_out.data(), SIZE)
                            .withLaunchConfig(grid, block)
                            .measure();

    // y starts at 1 in every repeat, and each launch adds 2.5 * 2 and rounds
    float expected = 1.0f;
    for (int c = 0; c < perf.cycles(); ++c) {
      expected += 2.5f * 2.0f;
    }
    EXPECT_EQ(h_out[0], expected) << label;
    const auto& COPIES = RESULT.stats.transfers;
    EXPECT_EQ(COPIES.h2dBytes, 2 * SIZE) << label;
    EXPECT_EQ(COPIES.d2hBytes, SIZE) << label;
    EXPECT_GT(RESULT.transferTimeUs, 0.0) << label;
    EXPECT_EQ(RESULT.stats.occupancy.achievedOccupancy > 0.0, settings.captureOccupancy) << label;
    std::printf("[GpuBasics.CaptureSwitches] %s: %zu bytes copied in %.1f us\n", label,
                COPIES.h2dBytes + COPIES.d2hBytes, RESULT.transferTimeUs);
  };

  MEASURE(RUN, "both");
  ub::PerfGpuConfig noOccupancy = RUN;
  noOccupancy.captureOccupancy = false;
  MEASURE(noOccupancy, "no_occupancy");
  ub::PerfGpuConfig noCopyRate = RUN;
  noCopyRate.captureMemoryBandwidth = false;
  MEASURE(noCopyRate, "no_copy_rate");
}

/**
 * @brief Transfer overhead of a memory-bound round trip
 *
 * A vector add copies its two inputs to the device and the sum back, 12 bytes
 * per element across the bus, for one add per element: the copies take most
 * of the round trip. Walkthrough 10's SAXPY, the same kind of work, spends
 * more than 2.5 times its kernel time on its copies, an overhead above 70%.
 *
 * @test TransferOverhead
 *
 * Validates:
 *  - Both copy legs are timed (each time positive)
 *  - The copies take more than half of the round trip
 *  - The sum the D2H leg brings back is a + b, every element, from the
 *    measured launches (the output is cleared after the warmup)
 *
 * Expected performance:
 *  - Transfer overhead above 50%
 */
PERF_GPU_TEST(GpuBasics, TransferOverhead) {
  UB_PERF_GPU_GUARD(perf);

  const int N = 1024 * 1024;
  const size_t SIZE = N * sizeof(float);

  // Allocate memory
  std::vector<float> h_a(N, 1.0f);
  std::vector<float> h_b(N, 2.0f);
  std::vector<float> h_c(N, 0.0f);

  const CudaFloats d_a = deviceCopyOf(perf, h_a);
  const CudaFloats d_b = deviceCopyOf(perf, h_b);
  const CudaFloats d_c = deviceFloats(perf, N);
  ASSERT_TRUE(d_a && d_b && d_c) << "a CUDA allocation or copy failed";

  // Launch configuration
  const int threadsPerBlock = 256;
  const int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
  dim3 grid(blocksPerGrid);
  dim3 block(threadsPerBlock);

  // Warmup
  const auto LAUNCH = [&](cudaStream_t s) {
    vectorAddKernel<<<grid, block, 0, s>>>(d_a.get(), d_b.get(), d_c.get(), N);
  };
  perf.cudaWarmup(LAUNCH);
  // The sum the measured launches write, not the warmup's, is what comes back
  ASSERT_EQ(cudaMemset(d_c.get(), 0, SIZE), cudaSuccess);

  // Measure
  auto result = perf.cudaKernel(LAUNCH)
                    .withHostToDevice(h_a.data(), d_a.get(), SIZE)
                    .withHostToDevice(h_b.data(), d_b.get(), SIZE)
                    .withDeviceToHost(d_c.get(), h_c.data(), SIZE)
                    .withLaunchConfig(grid, block)
                    .measure();

  // Validate transfer metrics captured
  const auto& transfers = result.stats.transfers;

  // Validate transfer times
  EXPECT_GT(transfers.h2dTimeUs, 0.0) << "H2D time should be positive";
  EXPECT_GT(transfers.d2hTimeUs, 0.0) << "D2H time should be positive";

  // The copies' share of the round trip: most of it for a vector add
  const double overhead = transfers.transferOverheadPct(result.kernelTimeUs);
  std::printf("[GpuBasics.TransferOverhead] copies %.1f us, kernel %.1f us: overhead %.1f%%\n",
              transfers.h2dTimeUs + transfers.d2hTimeUs, result.kernelTimeUs, overhead);
  EXPECT_GT(overhead, 50.0) << "the copies take " << overhead
                            << "% of the round trip, not most of it";

  // Every element of the sum the D2H leg brought back
  const std::vector<float> SUM(N, 3.0f);
  const int WRONG = firstMismatch(h_c, SUM);
  EXPECT_EQ(WRONG, -1) << "c[" << WRONG << "] = " << h_c[WRONG] << ", expected 3";
}

/**
 * @brief GPU round trip against a CPU baseline
 *
 * Compares a CPU vector add with the GPU round trip of the same add: both
 * inputs copied to the device, the kernel, and the result copied back. For a
 * memory-bound kernel this small the copies dominate the round trip, so the
 * GPU can be slower than the CPU; the case prints the ratio it measures, with
 * the kernel and transfer times, and requires neither side to win. It is a
 * suite of its own because the harness compares a GPU case that measures no
 * baseline with its suite's baseline, and GpuBasics' cases measure other
 * workloads.
 *
 * @test SpeedupCalculation
 *
 * Validates:
 *  - CPU baseline measured correctly
 *  - The speedup is this case's CPU median over its GPU round trip
 *  - CPU and GPU results agree
 */
PERF_GPU_TEST(GpuSpeedup, SpeedupCalculation) {
  UB_PERF_GPU_GUARD(perf);

  const int N = 128 * 1024;
  const size_t SIZE = N * sizeof(float);

  // Allocate host memory
  std::vector<float> h_a(N, 1.0f);
  std::vector<float> h_b(N, 2.0f);
  std::vector<float> h_c_cpu(N, 0.0f);
  std::vector<float> h_c_gpu(N, 0.0f);

  // CPU baseline
  auto cpuResult = perf.cpuBaseline(
      [&] { vectorAddCPU(h_a.data(), h_b.data(), h_c_cpu.data(), N); }, "cpu_vector_add");

  // Allocate device memory, the inputs with their data for the warmup to read
  const CudaFloats d_a = deviceCopyOf(perf, h_a);
  const CudaFloats d_b = deviceCopyOf(perf, h_b);
  const CudaFloats d_c = deviceFloats(perf, N);
  ASSERT_TRUE(d_a && d_b && d_c) << "a CUDA allocation or copy failed";

  // Launch configuration
  const int threadsPerBlock = 256;
  const int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
  dim3 grid(blocksPerGrid);
  dim3 block(threadsPerBlock);

  // Warmup
  const auto LAUNCH = [&](cudaStream_t s) {
    vectorAddKernel<<<grid, block, 0, s>>>(d_a.get(), d_b.get(), d_c.get(), N);
  };
  perf.cudaWarmup(LAUNCH);

  // Measure GPU
  auto gpuResult = perf.cudaKernel(LAUNCH)
                       .withHostToDevice(h_a.data(), d_a.get(), SIZE)
                       .withHostToDevice(h_b.data(), d_b.get(), SIZE)
                       .withDeviceToHost(d_c.get(), h_c_gpu.data(), SIZE)
                       .withLaunchConfig(grid, block)
                       .measure();

  std::printf("[GpuSpeedup.SpeedupCalculation] CPU %.3f us; GPU round trip %.3f us "
              "(kernel %.3f us, transfers %.3f us); speedup %.4fx\n",
              cpuResult.stats.median, gpuResult.totalTimeUs, gpuResult.kernelTimeUs,
              gpuResult.transferTimeUs, gpuResult.speedupVsCpu);

  // The harness divides this case's CPU median by the round trip's median, the
  // same quotient of the same doubles, so the check is exact: a missing or
  // foreign baseline gives another number (0 without one)
  EXPECT_DOUBLE_EQ(gpuResult.speedupVsCpu, cpuResult.stats.median / gpuResult.totalTimeUs)
      << "The speedup is not this case's CPU median over its GPU round trip";

  // Validate results match
  for (int i = 0; i < 100; ++i) {
    EXPECT_FLOAT_EQ(h_c_cpu[i], h_c_gpu[i]) << "CPU and GPU results differ at index " << i;
  }
}
