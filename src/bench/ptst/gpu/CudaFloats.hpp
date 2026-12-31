#ifndef VERNIER_CUDAFLOATS_HPP
#define VERNIER_CUDAFLOATS_HPP
/**
 * @file CudaFloats.hpp
 * @brief Floats in CUDA memory on a GPU case's device, freed however the test
 *        ends: at its last line, by a fatal assertion, or by an exception, as
 *        measure() throws for a limit it does not meet (--min-speedup,
 *        --max-transfer-overhead).
 *
 * Test support shared by the GPU samples. An allocation takes the case it is
 * for: building the case made the case's device current (--gpu-device), where
 * the allocation then goes.
 */

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstddef>
#include <memory>
#include <vector>

#include "src/bench/inc/PerfGpu.hpp"

namespace vernier {
namespace bench {
namespace test {

/** @brief Frees a CUDA allocation, managed or device, when its owner goes. */
struct CudaFree {
  void operator()(float* p) const noexcept { cudaFree(p); }
};

/** @brief Floats of CUDA memory, managed or device; empty when they could not be had. */
using CudaFloats = std::unique_ptr<float[], CudaFree>;

/** @brief Whether @p perf's device is the current one; the test fails when it is not. */
inline bool caseDeviceIsCurrent(const PerfGpuCase& perf) {
  int current = -1;
  EXPECT_EQ(cudaGetDevice(&current), cudaSuccess);
  EXPECT_EQ(current, perf.gpuConfig().deviceId) << "The case's device is not the current device";
  return current == perf.gpuConfig().deviceId;
}

/** @brief @p n floats of managed memory. */
inline CudaFloats managedFloats(const PerfGpuCase& perf, std::size_t n) {
  float* p = nullptr;
  const bool MADE =
      caseDeviceIsCurrent(perf) && cudaMallocManaged(&p, n * sizeof(float)) == cudaSuccess;
  return CudaFloats(MADE ? p : nullptr);
}

/** @brief @p n floats of device memory. */
inline CudaFloats deviceFloats(const PerfGpuCase& perf, std::size_t n) {
  float* p = nullptr;
  const bool MADE = caseDeviceIsCurrent(perf) && cudaMalloc(&p, n * sizeof(float)) == cudaSuccess;
  return CudaFloats(MADE ? p : nullptr);
}

/** @brief Device memory that holds @p host's floats. */
inline CudaFloats deviceCopyOf(const PerfGpuCase& perf, const std::vector<float>& host) {
  CudaFloats copy = deviceFloats(perf, host.size());
  if (copy && cudaMemcpy(copy.get(), host.data(), host.size() * sizeof(float),
                         cudaMemcpyHostToDevice) != cudaSuccess) {
    copy.reset();
  }
  return copy;
}

} // namespace test
} // namespace bench
} // namespace vernier

#endif // VERNIER_CUDAFLOATS_HPP
