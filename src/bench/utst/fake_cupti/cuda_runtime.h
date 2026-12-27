#ifndef VERNIER_BENCH_UTST_FAKE_CUDA_RUNTIME_H
#define VERNIER_BENCH_UTST_FAKE_CUDA_RUNTIME_H
/**
 * @file cuda_runtime.h
 * @brief A stand-in for the CUDA runtime calls CuptiCollector.cu makes around
 *        a window's detach, beside the CUPTI stand-in (cupti.h).
 *
 * Only for TestBenchCuptiDecision, which has no device and no CUDA toolkit:
 * cudaGetDevice() answers the stand-in's current device; cudaSetDevice()
 * makes a device current and joins the CUPTI stand-in's call log ("device
 * 1"), as cudaDeviceSynchronize() and cudaGetLastError() do ("synchronize",
 * "last error"). Each answers the result a test sets (fake_cupti::Behaviour);
 * the synchronize and the switch only on the device it names, when it names
 * one. One that fails leaves its error waiting for cudaGetLastError(), as the
 * runtime keeps one for the calling thread, and cudaGetLastError() answers the
 * waiting error and clears it. The values and names are CUDA 13.1's
 * (driver_types.h and cudaGetErrorName()).
 */

#include "cupti.h"

/// The values of CUDA 13.1's driver_types.h this stand-in answers with.
enum cudaError {
  cudaSuccess = 0,
  cudaErrorDevicesUnavailable = 46, ///< A device another process holds, or one prohibited
  cudaErrorIllegalAddress = 700,    ///< An error a kernel leaves behind (sticky)
};
using cudaError_t = enum cudaError;

namespace fake_cupti {

/** @brief @p result, left waiting for cudaGetLastError() when it is an error. */
inline cudaError_t answered(int result) {
  if (result != cudaSuccess) {
    waitingCudaError() = result;
  }
  return static_cast<cudaError_t>(result);
}

/** @brief True for the device the behaviour fails: the one it names, or any. */
inline bool failsOn(int device) {
  return behaviour().failingDevice < 0 || behaviour().failingDevice == device;
}

} // namespace fake_cupti

/** @brief The current device, unless the behaviour fails the question. */
inline cudaError_t cudaGetDevice(int* device) {
  const cudaError_t RESULT = fake_cupti::answered(fake_cupti::behaviour().getDeviceResult);
  if (RESULT == cudaSuccess) {
    *device = fake_cupti::currentDevice();
  }
  return RESULT;
}

/** @brief Makes @p device current, unless the behaviour fails the switch to it. */
inline cudaError_t cudaSetDevice(int device) {
  fake_cupti::calls().log.push_back("device " + std::to_string(device));
  const cudaError_t RESULT = fake_cupti::answered(
      fake_cupti::failsOn(device) ? fake_cupti::behaviour().setDeviceResult : cudaSuccess);
  if (RESULT == cudaSuccess) {
    fake_cupti::currentDevice() = device;
  }
  return RESULT;
}

/** @brief Answers the behaviour's result on the device it fails, success on any other. */
inline cudaError_t cudaDeviceSynchronize() {
  fake_cupti::calls().log.push_back("synchronize");
  return fake_cupti::answered(fake_cupti::failsOn(fake_cupti::currentDevice())
                                  ? fake_cupti::behaviour().synchronizeResult
                                  : cudaSuccess);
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
  case cudaErrorDevicesUnavailable:
    return "cudaErrorDevicesUnavailable";
  case cudaErrorIllegalAddress:
    return "cudaErrorIllegalAddress";
  default:
    return "unrecognized error code";
  }
}

#endif // VERNIER_BENCH_UTST_FAKE_CUDA_RUNTIME_H
