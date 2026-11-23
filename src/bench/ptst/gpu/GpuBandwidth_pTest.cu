/**
 * @file GpuBandwidth_pTest.cu
 * @brief GPU memory bandwidth measurement tests
 *
 * This test suite validates GPU memory bandwidth measurements for different
 * transfer types: host-to-device, device-to-host, and device-to-device.
 *
 * Features tested:
 *  - Host-to-device (H2D) transfer bandwidth
 *  - Device-to-host (D2H) transfer bandwidth
 *  - Device-to-device (D2D) copy bandwidth
 *  - Bandwidth calculation accuracy
 *
 * Expected behavior:
 *  - All transfers complete successfully, and every element each one moves
 *    arrives (each case checks its destination after the measurement)
 *  - Bandwidth measurements are positive
 *  - Bandwidth values are reasonable for hardware
 *
 * Usage:
 *   @code{.sh}
 *   # Run all bandwidth tests
 *   ./build/native-linux-release/bin/ptests/BenchmarkGPU_PTEST \
 *       --gtest_filter="GpuBandwidth.*"
 *
 *   # Test specific bandwidth type
 *   ./build/native-linux-release/bin/ptests/BenchmarkGPU_PTEST \
 *       --gtest_filter="GpuBandwidth.HostToDevice"
 *   @endcode
 *
 * Performance expectations:
 *  - Runtime: ~10 seconds total
 *  - Pass rate: 100% with CUDA GPU available
 *  - H2D/D2H: >1 GB/s
 *  - D2D: >10 GB/s
 *
 * @see PerfGpuCase
 * @see TransferMetrics
 */

#include <gtest/gtest.h>
#include <vector>

#include "src/bench/inc/Perf.hpp"
#include "src/bench/inc/PerfGpu.hpp"

namespace ub = vernier::bench;

namespace {

/** @brief Simple copy kernel for D2D testing */
__global__ void copyKernel(const float* src, float* dst, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    dst[idx] = src[idx];
  }
}

/**
 * @brief 1, 2, ..., @p n: every element its own value (exact in a float up
 *        to 2^24), so a copy that misses or misplaces part of a buffer shows,
 *        and none is 0, the value a cleared buffer holds.
 */
std::vector<float> indexPattern(int n) {
  std::vector<float> values(n);
  for (int i = 0; i < n; ++i) {
    values[i] = static_cast<float>(i + 1);
  }
  return values;
}

/** @brief Index of the first element where @p got differs from @p want, or -1 when all agree. */
int firstMismatch(const std::vector<float>& got, const std::vector<float>& want) {
  for (std::size_t i = 0; i < want.size(); ++i) {
    if (got[i] != want[i]) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

} // anonymous namespace

/**
 * @brief Host-to-device transfer bandwidth
 *
 * Times the copy of 16 MB to the device. The callable launches nothing, so
 * the case's kernel leg is an empty event pair and its rate is the copy's.
 *
 * @test HostToDevice
 *
 * Validates:
 *  - The H2D leg is timed, with the declared bytes
 *  - Bandwidth meets minimum threshold
 *  - The device holds the host's data afterwards, every element
 *
 * Expected performance:
 *  - H2D bandwidth >1 GB/s
 */
PERF_GPU_TEST(GpuBandwidth, HostToDevice) {
  UB_PERF_GPU_GUARD(perf);

  const int N = 4 * 1024 * 1024; // 4M floats = 16MB
  const size_t SIZE = N * sizeof(float);

  // Allocate memory
  const std::vector<float> h_data = indexPattern(N);
  float* d_data;
  cudaMalloc(&d_data, SIZE);
  ASSERT_EQ(cudaMemset(d_data, 0, SIZE), cudaSuccess);

  // Copies only: the callable launches nothing
  auto copiesOnly = [](cudaStream_t) {};

  // Warmup
  perf.cudaWarmup(copiesOnly);

  // Measure H2D transfer
  auto result = perf.cudaKernel(copiesOnly).withHostToDevice(h_data.data(), d_data, SIZE).measure();

  // Validate transfer metrics captured
  const auto& transfers = result.stats.transfers;

  // Validate H2D bandwidth
  EXPECT_GT(transfers.h2dBandwidthGBs(), 1.0)
      << "H2D bandwidth too low: " << transfers.h2dBandwidthGBs() << " GB/s";

  EXPECT_GT(transfers.h2dTimeUs, 0.0) << "H2D time should be positive";

  EXPECT_EQ(transfers.h2dBytes, SIZE) << "H2D bytes should match transfer size";

  // The device holds every element the leg copied
  std::vector<float> onDevice(N, 0.0f);
  ASSERT_EQ(cudaMemcpy(onDevice.data(), d_data, SIZE, cudaMemcpyDeviceToHost), cudaSuccess);
  const int WRONG = firstMismatch(onDevice, h_data);
  EXPECT_EQ(WRONG, -1) << "device element " << WRONG << " is " << onDevice[WRONG] << ", expected "
                       << h_data[WRONG];

  // Cleanup
  cudaFree(d_data);
}

/**
 * @brief Device-to-host transfer bandwidth
 *
 * Times the copy of 16 MB from the device. The callable launches nothing, so
 * the case's kernel leg is an empty event pair and its rate is the copy's.
 *
 * @test DeviceToHost
 *
 * Validates:
 *  - The D2H leg is timed, with the declared bytes
 *  - Bandwidth meets minimum threshold
 *  - The host holds the device's data afterwards, every element
 *
 * Expected performance:
 *  - D2H bandwidth >1 GB/s
 */
PERF_GPU_TEST(GpuBandwidth, DeviceToHost) {
  UB_PERF_GPU_GUARD(perf);

  const int N = 4 * 1024 * 1024; // 4M floats = 16MB
  const size_t SIZE = N * sizeof(float);

  // Allocate memory
  std::vector<float> h_data(N, 0.0f);
  float* d_data;
  cudaMalloc(&d_data, SIZE);

  // The device's data
  const std::vector<float> ON_DEVICE = indexPattern(N);
  ASSERT_EQ(cudaMemcpy(d_data, ON_DEVICE.data(), SIZE, cudaMemcpyHostToDevice), cudaSuccess);

  // Copies only: the callable launches nothing
  auto copiesOnly = [](cudaStream_t) {};

  // Warmup
  perf.cudaWarmup(copiesOnly);

  // Measure D2H transfer
  auto result = perf.cudaKernel(copiesOnly).withDeviceToHost(d_data, h_data.data(), SIZE).measure();

  // Validate transfer metrics captured
  const auto& transfers = result.stats.transfers;

  // Validate D2H bandwidth
  EXPECT_GT(transfers.d2hBandwidthGBs(), 1.0)
      << "D2H bandwidth too low: " << transfers.d2hBandwidthGBs() << " GB/s";

  EXPECT_GT(transfers.d2hTimeUs, 0.0) << "D2H time should be positive";

  EXPECT_EQ(transfers.d2hBytes, SIZE) << "D2H bytes should match transfer size";

  // The host holds every element the leg copied
  const int WRONG = firstMismatch(h_data, ON_DEVICE);
  EXPECT_EQ(WRONG, -1) << "host element " << WRONG << " is " << h_data[WRONG] << ", expected "
                       << ON_DEVICE[WRONG];

  // Cleanup
  cudaFree(d_data);
}

/**
 * @brief Device-to-device memory bandwidth
 *
 * Validates D2D memory copy bandwidth which should be significantly
 * faster than H2D/D2H transfers.
 *
 * @test DeviceToDevice
 *
 * Validates:
 *  - The copy kernel's rate, from its time and the bytes it reads and writes
 *  - Every element arrives in the destination, from the measured launches
 *    (the destination is cleared after the warmup)
 *
 * Expected performance:
 *  - D2D bandwidth >10 GB/s (much faster than PCIe)
 */
PERF_GPU_TEST(GpuBandwidth, DeviceToDevice) {
  UB_PERF_GPU_GUARD(perf);

  const int N = 4 * 1024 * 1024; // Reduced for speed (was 16M)
  const size_t SIZE = N * sizeof(float);

  // Allocate device memory
  float *d_src, *d_dst;
  cudaMalloc(&d_src, SIZE);
  cudaMalloc(&d_dst, SIZE);

  // Initialize source
  const std::vector<float> SOURCE = indexPattern(N);
  ASSERT_EQ(cudaMemcpy(d_src, SOURCE.data(), SIZE, cudaMemcpyHostToDevice), cudaSuccess);

  // Launch configuration
  const int threadsPerBlock = 256;
  const int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
  dim3 grid(blocksPerGrid);
  dim3 block(threadsPerBlock);

  // Warmup
  perf.cudaWarmup([&](cudaStream_t s) { copyKernel<<<grid, block, 0, s>>>(d_src, d_dst, N); });
  // The copy the measured launches make, not the warmup's, is what is checked
  ASSERT_EQ(cudaMemset(d_dst, 0, SIZE), cudaSuccess);

  // Measure D2D copy
  auto result =
      perf.cudaKernel([&](cudaStream_t s) { copyKernel<<<grid, block, 0, s>>>(d_src, d_dst, N); })
          .withLaunchConfig(grid, block)
          .measure();

  // Validate kernel executed
  EXPECT_GT(result.kernelTimeUs, 0.0) << "Kernel should execute";

  // Calculate bandwidth from kernel time
  const double expectedBandwidth = (2.0 * SIZE) / (result.kernelTimeUs * 1e-6) / 1e9;

  // D2D should be much faster than PCIe transfers
  EXPECT_GT(expectedBandwidth, 10.0) << "D2D bandwidth too low: " << expectedBandwidth << " GB/s";

  // Every element the measured launches copied
  std::vector<float> copied(N, 0.0f);
  ASSERT_EQ(cudaMemcpy(copied.data(), d_dst, SIZE, cudaMemcpyDeviceToHost), cudaSuccess);
  const int WRONG = firstMismatch(copied, SOURCE);
  EXPECT_EQ(WRONG, -1) << "dst[" << WRONG << "] = " << copied[WRONG] << ", expected "
                       << SOURCE[WRONG];

  // Cleanup
  cudaFree(d_src);
  cudaFree(d_dst);
}

/**
 * @brief Transfer bandwidth both ways
 *
 * Times both legs of a round trip, one after the other, as the harness times
 * every transfer: the H2D copy, an in-place copy kernel, then the D2H copy.
 * The combined rate is both legs' bytes over both legs' times.
 *
 * @test BidirectionalTransfer
 *
 * Validates:
 *  - Both legs are timed
 *  - The combined rate meets its minimum
 *  - The data comes back as it went, every element
 *
 * Expected performance:
 *  - Combined bandwidth >1.5 GB/s
 */
PERF_GPU_TEST(GpuBandwidth, BidirectionalTransfer) {
  UB_PERF_GPU_GUARD(perf);

  const int N = 2 * 1024 * 1024; // 2M floats = 8MB each way
  const size_t SIZE = N * sizeof(float);

  // Allocate memory
  const std::vector<float> h_input = indexPattern(N);
  std::vector<float> h_output(N, 0.0f);
  float* d_data;
  cudaMalloc(&d_data, SIZE);

  // Simple kernel
  const int threadsPerBlock = 256;
  const int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
  dim3 grid(blocksPerGrid);
  dim3 block(threadsPerBlock);

  // Warmup
  perf.cudaWarmup([&](cudaStream_t s) { copyKernel<<<grid, block, 0, s>>>(d_data, d_data, N); });

  // Measure with both H2D and D2H
  auto result =
      perf.cudaKernel([&](cudaStream_t s) { copyKernel<<<grid, block, 0, s>>>(d_data, d_data, N); })
          .withHostToDevice(h_input.data(), d_data, SIZE)
          .withDeviceToHost(d_data, h_output.data(), SIZE)
          .withLaunchConfig(grid, block)
          .measure();

  // Validate both transfers occurred
  const auto& transfers = result.stats.transfers;

  EXPECT_GT(transfers.h2dTimeUs, 0.0) << "H2D should occur";
  EXPECT_GT(transfers.d2hTimeUs, 0.0) << "D2H should occur";

  // Validate total transfer time reasonable
  const double totalTransferTime = transfers.h2dTimeUs + transfers.d2hTimeUs;
  EXPECT_GT(totalTransferTime, 0.0) << "Total transfer time should be positive";

  // Validate combined bandwidth
  const double totalBytes = transfers.h2dBytes + transfers.d2hBytes;
  const double combinedBandwidthGBs = totalBytes / (totalTransferTime * 1e-6) / 1e9;

  EXPECT_GT(combinedBandwidthGBs, 1.5)
      << "Combined bandwidth too low: " << combinedBandwidthGBs << " GB/s";

  // The data came back as it went
  const int WRONG = firstMismatch(h_output, h_input);
  EXPECT_EQ(WRONG, -1) << "output[" << WRONG << "] = " << h_output[WRONG] << ", expected "
                       << h_input[WRONG];

  // Cleanup
  cudaFree(d_data);
}
