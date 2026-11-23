/**
 * @file GpuMemoryCoalescing_pTest.cu
 * @brief Memory coalescing performance impact validation
 *
 * This test suite validates GPU memory coalescing performance and demonstrates
 * the bandwidth impact of different memory access patterns.
 *
 * Features tested:
 *  - Coalesced memory access (stride=1) performance
 *  - Non-coalesced access (large stride) performance
 *  - Stride impact on memory bandwidth
 *  - Access pattern optimization validation
 *
 * Expected behavior:
 *  - Coalesced access shows maximum bandwidth
 *  - Larger strides reduce bandwidth significantly
 *  - Bandwidth decreases as stride increases
 *  - Every output a measured launch writes is its input element (each case
 *    clears its output after the warmup and checks it after the measurement)
 *
 * Usage:
 *   @code{.sh}
 *   # Run all coalescing tests
 *   ./build/native-linux-release/bin/ptests/BenchmarkGPU_PTEST \
 *       --gtest_filter="GpuMemoryCoalescing.*"
 *
 *   # Run specific test
 *   ./build/native-linux-release/bin/ptests/BenchmarkGPU_PTEST \
 *       --gtest_filter="GpuMemoryCoalescing.CoalescedAccess"
 *   @endcode
 *
 * Performance expectations:
 *  - Runtime: ~8 seconds total
 *  - Pass rate: 100% with CUDA GPU
 *  - Coalesced: >50 GB/s
 *  - Stride=32: below half of the coalesced effective bandwidth
 *
 * @see PerfGpuCase
 * @see MemoryTransferProfile
 */

#include <gtest/gtest.h>
#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>
#include <cuda_runtime.h>

#include "src/bench/inc/Perf.hpp"
#include "src/bench/inc/PerfGpu.hpp"

namespace ub = vernier::bench;

namespace {

/** @brief Strided memory read kernel */
__global__ void stridedReadKernel(const float* input, float* output, int n, int stride) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int readIdx = idx * stride;

  if (readIdx < n) {
    output[idx] = input[readIdx];
  }
}

/** @brief Calculate effective bandwidth from kernel time */
double calculateBandwidth(int n, int stride, double kernelTimeUs) {
  // Bytes read + bytes written
  const size_t elementsAccessed = (n + stride - 1) / stride;
  const size_t bytesAccessed = elementsAccessed * sizeof(float) * 2; // read + write
  const double timeS = kernelTimeUs / 1e6;
  return static_cast<double>(bytesAccessed) / timeS / 1e9;
}

/**
 * @brief 1, 2, ..., @p n: every element its own value (exact in a float up
 *        to 2^24), so a read of the wrong element shows, and none is 0, the
 *        value a cleared output holds.
 */
std::vector<float> indexPattern(int n) {
  std::vector<float> values(n);
  for (int i = 0; i < n; ++i) {
    values[i] = static_cast<float>(i + 1);
  }
  return values;
}

/**
 * @brief The first of the @p count outputs stridedReadKernel wrote to
 *        @p d_output that is not input[offset + i * stride]: its index, -1
 *        when every one is, -2 when they cannot be copied back.
 */
int firstWrongOutput(const float* d_output, int count, const std::vector<float>& input, int stride,
                     int offset = 0) {
  std::vector<float> got(count);
  if (cudaMemcpy(got.data(), d_output, count * sizeof(float), cudaMemcpyDeviceToHost) !=
      cudaSuccess) {
    return -2;
  }
  for (int i = 0; i < count; ++i) {
    if (got[i] != input[offset + static_cast<std::size_t>(i) * stride]) {
      return i;
    }
  }
  return -1;
}

/**
 * @brief Measures stridedReadKernel over @p n elements of @p d_input at
 *        @p stride in @p perf, labelled "stride_<stride>", with its output
 *        cleared after the warmup; returns the effective bandwidth (GB/s)
 *        and sets @p wrongOutput to firstWrongOutput() of what it wrote.
 */
double measureStride(ub::PerfGpuCase& perf, const float* d_input, float* d_output,
                     const std::vector<float>& input, int n, int stride, int& wrongOutput) {
  const int threadsPerBlock = 256;
  const int blocksPerGrid = ((n / stride) + threadsPerBlock - 1) / threadsPerBlock;
  const dim3 grid(blocksPerGrid);
  const dim3 block(threadsPerBlock);
  const auto LAUNCH = [&](cudaStream_t s) {
    stridedReadKernel<<<grid, block, 0, s>>>(d_input, d_output, n, stride);
  };

  perf.cudaWarmup(LAUNCH);
  cudaMemset(d_output, 0, (n / stride) * sizeof(float));
  const auto RESULT = perf.cudaKernel(LAUNCH, "stride_" + std::to_string(stride))
                          .withLaunchConfig(grid, block)
                          .measure();

  wrongOutput = firstWrongOutput(d_output, n / stride, input, stride);
  return calculateBandwidth(n, stride, RESULT.kernelTimeUs);
}

} // anonymous namespace

/**
 * @brief Coalesced memory access performance
 *
 * Validates that fully coalesced memory access (stride=1) achieves
 * maximum memory bandwidth.
 *
 * @test CoalescedAccess
 *
 * Validates:
 *  - Stride=1 access pattern
 *  - Bandwidth above the minimum
 *  - Every output is its input element, written by the measured launches
 *
 * Expected performance:
 *  - Bandwidth >50 GB/s
 */
PERF_GPU_TEST(GpuMemoryCoalescing, CoalescedAccess) {
  UB_PERF_GPU_GUARD(perf);

  const int N = 4 * 1024 * 1024; // Reduced for speed (was 16M)
  const size_t SIZE = N * sizeof(float);
  const int STRIDE = 1; // Fully coalesced

  // Allocate memory
  const std::vector<float> h_input = indexPattern(N);

  float *d_input, *d_output;
  cudaMalloc(&d_input, SIZE);
  cudaMalloc(&d_output, SIZE);

  ASSERT_EQ(cudaMemcpy(d_input, h_input.data(), SIZE, cudaMemcpyHostToDevice), cudaSuccess);

  // Launch configuration
  const int threadsPerBlock = 256;
  const int blocksPerGrid = ((N / STRIDE) + threadsPerBlock - 1) / threadsPerBlock;
  dim3 grid(blocksPerGrid);
  dim3 block(threadsPerBlock);

  // Warmup
  perf.cudaWarmup([&](cudaStream_t s) {
    stridedReadKernel<<<grid, block, 0, s>>>(d_input, d_output, N, STRIDE);
  });
  // The output the measured launches write, not the warmup's, is what is checked
  ASSERT_EQ(cudaMemset(d_output, 0, SIZE), cudaSuccess);

  // Measure coalesced access
  auto result = perf.cudaKernel([&](cudaStream_t s) {
                      stridedReadKernel<<<grid, block, 0, s>>>(d_input, d_output, N, STRIDE);
                    })
                    .withLaunchConfig(grid, block)
                    .measure();

  // Calculate bandwidth
  const double bandwidth = calculateBandwidth(N, STRIDE, result.kernelTimeUs);

  // Coalesced access should achieve high bandwidth
  EXPECT_GT(bandwidth, 50.0) << "Coalesced access bandwidth too low: " << bandwidth << " GB/s";

  // Every output is its input element
  const int WRONG = firstWrongOutput(d_output, N / STRIDE, h_input, STRIDE);
  EXPECT_EQ(WRONG, -1) << "output " << WRONG << " is not input element " << WRONG;

  // Cleanup
  cudaFree(d_input);
  cudaFree(d_output);
}

/**
 * @brief Non-coalesced memory access performance
 *
 * Reads every 32nd element of a buffer, against reading every element of the
 * same buffer: at stride 32 each 4-byte read pulls a 32-byte sector of its
 * own, so its effective bandwidth falls well below the coalesced read's.
 *
 * @test StridedAccess
 *
 * Validates:
 *  - Stride=32 and stride=1 reads of one buffer, each output checked
 *  - Stride 32's effective bandwidth below half of stride 1's
 *
 * Expected performance:
 *  - Stride 32 below half of the coalesced effective bandwidth
 */
PERF_GPU_TEST(GpuMemoryCoalescing, StridedAccess) {
  UB_PERF_GPU_GUARD(perf);

  const int N = 4 * 1024 * 1024; // Reduced for speed
  const size_t SIZE = N * sizeof(float);

  // Allocate memory
  const std::vector<float> h_input = indexPattern(N);

  float *d_input, *d_output;
  cudaMalloc(&d_input, SIZE);
  cudaMalloc(&d_output, SIZE);

  ASSERT_EQ(cudaMemcpy(d_input, h_input.data(), SIZE, cudaMemcpyHostToDevice), cudaSuccess);

  // Measure both reads of the buffer
  int wrongCoalesced = 0;
  int wrongStrided = 0;
  const double COALESCED = measureStride(perf, d_input, d_output, h_input, N, 1, wrongCoalesced);
  const double STRIDED = measureStride(perf, d_input, d_output, h_input, N, 32, wrongStrided);
  std::printf("[GpuMemoryCoalescing.StridedAccess] stride 1: %.1f GB/s, stride 32: %.1f GB/s "
              "(%.1fx)\n",
              COALESCED, STRIDED, COALESCED / STRIDED);

  EXPECT_EQ(wrongCoalesced, -1) << "stride-1 output " << wrongCoalesced
                                << " is not its input element";
  EXPECT_EQ(wrongStrided, -1) << "stride-32 output " << wrongStrided << " is not its input element";

  // Strided access shows a far lower effective bandwidth
  EXPECT_LT(STRIDED * 2.0, COALESCED)
      << "stride 32 reads at " << STRIDED << " GB/s, not below half of stride 1's " << COALESCED
      << " GB/s";

  // Cleanup
  cudaFree(d_input);
  cudaFree(d_output);
}

/**
 * @brief Memory access stride comparison
 *
 * Validates that bandwidth decreases as stride increases. Each stride reads
 * n/stride elements, so the effective bandwidth falls both because each read
 * uses less of the sector it pulls and because the launch does less work for
 * its fixed cost.
 *
 * @test StrideComparison
 *
 * Validates:
 *  - Multiple stride values (1, 2, 4, 8, 16, 32), each output checked
 *  - Bandwidth falls at every step
 *
 * Expected performance:
 *  - Bandwidth(stride=1) > Bandwidth(stride=2) > ... > Bandwidth(stride=32)
 */
PERF_GPU_TEST(GpuMemoryCoalescing, StrideComparison) {
  UB_PERF_GPU_GUARD(perf);

  const int N = 2 * 1024 * 1024; // Reduced for speed (was 8M)
  const size_t SIZE = N * sizeof(float);

  // Allocate memory
  const std::vector<float> h_input = indexPattern(N);
  float *d_input, *d_output;
  cudaMalloc(&d_input, SIZE);
  cudaMalloc(&d_output, SIZE);

  ASSERT_EQ(cudaMemcpy(d_input, h_input.data(), SIZE, cudaMemcpyHostToDevice), cudaSuccess);

  // Test different strides
  std::vector<int> strides = {1, 2, 4, 8, 16, 32};
  std::vector<double> bandwidths;

  for (int stride : strides) {
    int wrong = 0;
    bandwidths.push_back(measureStride(perf, d_input, d_output, h_input, N, stride, wrong));
    EXPECT_EQ(wrong, -1) << "stride " << stride << ": output " << wrong
                         << " is not its input element";
  }

  std::printf("[GpuMemoryCoalescing.StrideComparison] GB/s by stride:");
  for (size_t i = 0; i < bandwidths.size(); ++i) {
    std::printf(" %d: %.1f", strides[i], bandwidths[i]);
  }
  std::printf("\n");

  EXPECT_GT(bandwidths[0], 10.0) << "Stride=1 bandwidth should be high: " << bandwidths[0]
                                 << " GB/s";

  // Each step down the list reads at a lower effective bandwidth
  for (size_t i = 1; i < bandwidths.size(); ++i) {
    EXPECT_LT(bandwidths[i], bandwidths[i - 1])
        << "stride " << strides[i] << " reads at " << bandwidths[i] << " GB/s, not below stride "
        << strides[i - 1] << "'s " << bandwidths[i - 1] << " GB/s";
  }

  // Cleanup
  cudaFree(d_input);
  cudaFree(d_output);
}

/**
 * @brief Alignment impact on coalescing
 *
 * Reads a buffer from its start and from one element past it. The offset
 * makes each warp's 128-byte read span two lines, one 32-byte sector more
 * than the aligned read's four, which current GPUs serve at close to the
 * aligned rate.
 *
 * @test AlignmentImpact
 *
 * Validates:
 *  - Aligned and offset reads, each output checked against its input elements
 *  - The two effective bandwidths within a factor of 1.5 of each other
 *
 * Expected performance:
 *  - Aligned and offset reads within a factor of 1.5
 */
PERF_GPU_TEST(GpuMemoryCoalescing, AlignmentImpact) {
  UB_PERF_GPU_GUARD(perf);

  const int N = 2 * 1024 * 1024; // Reduced for speed
  const size_t SIZE = N * sizeof(float);

  // Allocate aligned memory, with extra space for the offset read
  const std::vector<float> h_input = indexPattern(N + 32);
  float *d_input, *d_output;
  cudaMalloc(&d_input, SIZE + 128);
  cudaMalloc(&d_output, SIZE);
  ASSERT_EQ(cudaMemcpy(d_input, h_input.data(), SIZE + 128, cudaMemcpyHostToDevice), cudaSuccess);

  const int threadsPerBlock = 256;
  const int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
  dim3 grid(blocksPerGrid);
  dim3 block(threadsPerBlock);

  // Test 1: Aligned access
  perf.cudaWarmup(
      [&](cudaStream_t s) { stridedReadKernel<<<grid, block, 0, s>>>(d_input, d_output, N, 1); });
  ASSERT_EQ(cudaMemset(d_output, 0, SIZE), cudaSuccess);

  auto alignedResult = perf.cudaKernel(
                               [&](cudaStream_t s) {
                                 stridedReadKernel<<<grid, block, 0, s>>>(d_input, d_output, N, 1);
                               },
                               "aligned")
                           .withLaunchConfig(grid, block)
                           .measure();

  const double alignedBW = calculateBandwidth(N, 1, alignedResult.kernelTimeUs);
  const int WRONG_ALIGNED = firstWrongOutput(d_output, N, h_input, 1, 0);

  // Test 2: Slightly misaligned (offset by 1 float)
  float* d_input_misaligned = d_input + 1;

  perf.cudaWarmup([&](cudaStream_t s) {
    stridedReadKernel<<<grid, block, 0, s>>>(d_input_misaligned, d_output, N, 1);
  });
  ASSERT_EQ(cudaMemset(d_output, 0, SIZE), cudaSuccess);

  auto misalignedResult =
      perf.cudaKernel(
              [&](cudaStream_t s) {
                stridedReadKernel<<<grid, block, 0, s>>>(d_input_misaligned, d_output, N, 1);
              },
              "misaligned")
          .withLaunchConfig(grid, block)
          .measure();

  const double misalignedBW = calculateBandwidth(N, 1, misalignedResult.kernelTimeUs);
  const int WRONG_MISALIGNED = firstWrongOutput(d_output, N, h_input, 1, 1);
  std::printf("[GpuMemoryCoalescing.AlignmentImpact] aligned %.1f GB/s, offset %.1f GB/s\n",
              alignedBW, misalignedBW);

  // Each read's output is its input elements
  EXPECT_EQ(WRONG_ALIGNED, -1) << "aligned output " << WRONG_ALIGNED << " is not input element "
                               << WRONG_ALIGNED;
  EXPECT_EQ(WRONG_MISALIGNED, -1) << "offset output " << WRONG_MISALIGNED
                                  << " is not input element " << WRONG_MISALIGNED + 1;

  // Both reach a usable rate
  EXPECT_GT(alignedBW, 10.0) << "Aligned bandwidth should be reasonable: " << alignedBW << " GB/s";

  EXPECT_GT(misalignedBW, 1.0) << "Misaligned should still work: " << misalignedBW << " GB/s";

  // The offset costs one sector in five per warp: the rates stay close
  EXPECT_LT(misalignedBW, alignedBW * 1.5)
      << "the offset read is more than 1.5 times faster than the aligned one";
  EXPECT_LT(alignedBW, misalignedBW * 1.5)
      << "the offset read is more than 1.5 times slower than the aligned one";

  // Cleanup
  cudaFree(d_input);
  cudaFree(d_output);
}
