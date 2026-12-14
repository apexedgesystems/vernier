#ifndef VERNIER_BENCH_UTST_FAKE_CUDA_RUNTIME_H
#define VERNIER_BENCH_UTST_FAKE_CUDA_RUNTIME_H
/**
 * @file cuda_runtime.h
 * @brief A stand-in for the CUDA runtime calls CuptiCollector.cu makes around
 *        a window's detach, beside the CUPTI stand-in (cupti.h).
 *
 * Only for TestBenchCuptiDecision, which has no device and no CUDA toolkit:
 * cudaDeviceSynchronize() and cudaGetLastError() join the CUPTI stand-in's
 * call log ("synchronize", "last error"). The synchronize answers the result
 * a test sets (fake_cupti::Behaviour::synchronizeResult); one that fails
 * leaves its error waiting for cudaGetLastError(), as the runtime keeps one
 * for the calling thread, and cudaGetLastError() answers the waiting error
 * and clears it. The values and names are CUDA 13.1's (driver_types.h and
 * cudaGetErrorName()).
 */

#include "cupti.h"

/// The values of CUDA 13.1's driver_types.h this stand-in answers with.
enum cudaError {
  cudaSuccess = 0,
  cudaErrorIllegalAddress = 700, ///< An error a kernel leaves behind (sticky)
};
using cudaError_t = enum cudaError;

/** @brief Answers the behaviour's result; one that fails waits for cudaGetLastError(). */
inline cudaError_t cudaDeviceSynchronize() {
  fake_cupti::calls().log.push_back("synchronize");
  const auto RESULT = static_cast<cudaError_t>(fake_cupti::behaviour().synchronizeResult);
  if (RESULT != cudaSuccess) {
    fake_cupti::waitingCudaError() = RESULT;
  }
  return RESULT;
}

/** @brief The error waiting for it, cleared, as the runtime's does. */
inline cudaError_t cudaGetLastError() {
  fake_cupti::calls().log.push_back("last error");
  const auto WAITING = static_cast<cudaError_t>(fake_cupti::waitingCudaError());
  fake_cupti::waitingCudaError() = cudaSuccess;
  return WAITING;
}

/**
 * @brief Each value above by CUDA 13.1's name; any other as that runtime names
 *        a value it does not know.
 */
inline const char* cudaGetErrorName(cudaError_t error) {
  switch (error) {
  case cudaSuccess:
    return "cudaSuccess";
  case cudaErrorIllegalAddress:
    return "cudaErrorIllegalAddress";
  default:
    return "unrecognized error code";
  }
}

#endif // VERNIER_BENCH_UTST_FAKE_CUDA_RUNTIME_H
