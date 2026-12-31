#ifndef VERNIER_PERFGPUHARNESS_HPP
#define VERNIER_PERFGPUHARNESS_HPP
/**
 * @file PerfGpuHarness.hpp
 * @brief GPU performance test harness with multi-GPU support and profiler hook integration.
 */

#include <functional>
#include <string>
#include <vector>
#include <memory>
#include <cuda_runtime.h>

#include "src/bench/inc/PerfConfig.hpp"
#include "src/bench/inc/PerfGpuConfig.hpp"
#include "src/bench/inc/PerfGpuStats.hpp"
#include "src/bench/inc/PerfHarness.hpp"
#include "src/bench/inc/PerfRegistry.hpp"
#include "src/bench/inc/Profiler.hpp"
#include "src/bench/inc/ProfilerNsight.hpp"

namespace vernier {
namespace bench {

/* ----------------------------- Forward Declarations ----------------------------- */

class PerfGpuCaseImpl;

/* ----------------------------- Result Types ----------------------------- */

struct PerfGpuResult {
  GpuStats stats{};
  double kernelTimeUs{};
  double transferTimeUs{};
  double totalTimeUs{};
  double callsPerSecond{};
  double speedupVsCpu{}; ///< CPU baseline / this result; 0 when there is no baseline to use
  std::string label;
  int deviceId{-1}; ///< The CUDA device the measurement ran on
};

struct MultiGpuResult {
  std::vector<PerfGpuResult> perDevice;
  GpuStats aggregatedStats{};
  /// The devices' speedups (perDevice[i].speedupVsCpu), summed; not the row's
  /// speedupVsCpu, which is the CPU baseline over the row's own wallMedian.
  double totalSpeedupVsCpu{};
  std::string label;
};

/* ----------------------------- CudaKernelBuilder ----------------------------- */

class CudaKernelBuilder {
public:
  using KernelFn = std::function<void(cudaStream_t)>;

  struct Transfer {
    const void* src;
    void* dst;
    size_t bytes;
  };

  inline CudaKernelBuilder(PerfGpuCaseImpl* impl, KernelFn kernel, std::string label);

  inline CudaKernelBuilder& withHostToDevice(const void* src, void* dst, size_t bytes);
  inline CudaKernelBuilder& withDeviceToHost(const void* src, void* dst, size_t bytes);

  /**
   * @brief The launch shape the callable launches with, for the occupancy
   *        estimate (GpuStats::occupancy, the CSV's occupancy cell): the
   *        estimate reads the block and the dynamic shared memory each block
   *        declares, and OccupancyMetrics::gridSize holds the grid's blocks.
   *        Without it, or with a dimension of 0 or a block of more threads
   *        than an int holds, the occupancy stays empty and stderr says so.
   */
  inline CudaKernelBuilder& withLaunchConfig(dim3 grid, dim3 block, size_t sharedMemBytes = 0);

  /**
   * @brief Measure on CUDA device @p deviceId instead of the case's device
   *        (--gpu-device); -1, the default, keeps the case's device.
   *
   * The named device is current while measure() runs and the caller's device
   * is current again when it returns or throws. The kernel callable gets that
   * device's stream, and the transfers, timing, telemetry and the row's device
   * columns are that device's; the launch's buffers must be on, or reachable
   * from, that device. cudaWarmup() and stream() stay on the case's device. An
   * id that names no device makes measure() throw std::invalid_argument before
   * anything is timed.
   */
  inline CudaKernelBuilder& withDeviceId(int deviceId);

  /**
   * @brief Run the measurement, with its device current, and publish its row.
   *
   * Throws std::runtime_error naming the test when the CUDA runtime refused a
   * launch of the measured repeats (a block larger than the device allows,
   * more shared memory than it has), when the caller's current device cannot
   * be read, before any device is changed, and when it cannot be made current
   * again: the error is read from cudaGetLastError(), which then reports
   * nothing. Also throws, before the before hook, when an earlier CUDA call
   * left an error waiting in cudaGetLastError(); that error stays there. In
   * each case no row is published and the after hook does not run, but for a
   * switch back to the caller's device refused only after that hook.
   *
   * Throws std::runtime_error too, naming the test, the measured value and the
   * limit, when the measurement does not meet a limit the run asked for
   * (PerfGpuConfig::checkSpeedup, PerfGpuConfig::checkTransferOverhead), or the
   * limit's member when nothing can meet it; its row is then published and the
   * after hook has run.
   */
  PerfGpuResult measure();

private:
  PerfGpuCaseImpl* impl_;
  KernelFn kernel_;
  std::string label_;
  std::vector<Transfer> h2d_;
  std::vector<Transfer> d2h_;
  dim3 grid_{};
  dim3 block_{};
  size_t sharedMemBytes_ = 0;
  bool hasLaunchConfig_ = false;
  int deviceId_ = -1;

  friend class PerfGpuCaseImpl;
};

/* ----------------------------- MultiGpuKernelBuilder ----------------------------- */

class MultiGpuKernelBuilder {
public:
  using MultiGpuKernelFn = std::function<void(int deviceId, cudaStream_t stream)>;

  inline MultiGpuKernelBuilder(PerfGpuCaseImpl* impl, int deviceCount, MultiGpuKernelFn kernel,
                               std::string label);

  /**
   * @brief The launch shape each device's callable launches with, for each
   *        device's occupancy estimate, as CudaKernelBuilder::withLaunchConfig()
   *        reads it.
   */
  inline MultiGpuKernelBuilder& withLaunchConfig(dim3 grid, dim3 block, size_t sharedMemBytes = 0);

  /**
   * @brief Enable peer access, both ways, between every pair of the measured
   *        devices that supports it when measure() runs, before any copy or
   *        kernel.
   *
   * A pair cudaDeviceCanAccessPeer() reports as unable is skipped, as is one
   * it cannot answer for; access an earlier measurement enabled stays
   * enabled, and a pair whose enable fails stays without access while the
   * other pairs are still enabled. None of these answers is left for the
   * caller's next cudaGetLastError(), and none throws. The caller's current
   * device is current again afterwards, or measure() throws.
   */
  inline MultiGpuKernelBuilder& withP2PAccess();

  /**
   * @brief Time one copy of @p bytes from device @p srcDevice to device
   *        @p dstDevice when measure() runs, before the devices' kernels.
   *
   * The copy is a single cudaMemcpyPeerAsync, with no warmup and no repeats,
   * between two buffers the harness allocates, one on each device, on a stream
   * of the source device timed by events of that device. The buffers, stream
   * and events are released after the copy, also when a CUDA call fails, and
   * the device current before the copy is current after it. The result is
   * aggregatedStats.p2pProfile. When the source device cannot access the
   * destination's memory (cudaDeviceCanAccessPeer()), or the query fails for
   * an id that names no device, nothing is copied and no error is left:
   * accessEnabled is false and timeUs stays 0.
   */
  inline MultiGpuKernelBuilder& measureP2PBandwidth(int srcDevice, int dstDevice, size_t bytes);

  /**
   * @brief Measure every device in a thread of its own and publish the row.
   *
   * Throws std::invalid_argument, before the before hook and with nothing
   * run, when the device count is below 1 or above the CUDA devices this
   * process sees. Throws std::runtime_error naming the test when the calling
   * thread's current device cannot be read, before any device is changed, or
   * cannot be made current again after the peer setup, the copy or the
   * unified-memory counters' window. An error in a device's thread (its device
   * that cannot be made current, a launch the runtime refused, a CUDA call
   * that failed) ends that device's measurement; once every thread has ended,
   * the first such error, by device, is rethrown here. After any of these no
   * row is published and the after hook does not run.
   *
   * A limit the run asked for is compared with the row's figures, the first
   * device's, as CudaKernelBuilder::measure() compares it. This builder
   * declares no copies, and measureP2PBandwidth()'s does not count as one, so
   * a requested transfer overhead is reported as not checked.
   */
  MultiGpuResult measure();

private:
  PerfGpuCaseImpl* impl_;
  int deviceCount_;
  MultiGpuKernelFn kernel_;
  std::string label_;
  dim3 grid_{};
  dim3 block_{};
  size_t sharedMemBytes_ = 0;
  bool hasLaunchConfig_ = false;
  bool enableP2P_ = false;
  int p2pSrcDevice_ = -1;
  int p2pDstDevice_ = -1;
  size_t p2pTestBytes_ = 0;

  friend class PerfGpuCaseImpl;
};

/* ----------------------------- PerfGpuCase ----------------------------- */

class PerfGpuCase {
public:
  using CpuFn = std::function<void()>;
  using KernelFn = std::function<void(cudaStream_t)>;
  using MultiGpuKernelFn = std::function<void(int deviceId, cudaStream_t stream)>;
  using BeforeHook = std::function<void(const PerfGpuCase&)>;
  using AfterHook = std::function<void(const PerfGpuCase&, const GpuStats&)>;
  using AbortHook = std::function<void(const PerfGpuCase&)>;

  PerfGpuCase(std::string testName, PerfConfig cpuCfg);
  ~PerfGpuCase();

  PerfGpuCase(const PerfGpuCase&) = delete;
  PerfGpuCase& operator=(const PerfGpuCase&) = delete;

  /**
   * @brief Measure the CPU cost a GPU result is compared against.
   *
   * A GPU case is compared against the baseline its own case measured. A case
   * that measures none is compared against its suite's baseline, but only
   * while exactly one case of that suite has recorded one: once a second case
   * records a baseline there is no single answer, and GPU cases without their
   * own baseline report no speedup (an empty `speedupVsCpu` cell) and the
   * suite is named once on stderr. Call this in the GPU case itself, or keep
   * one baseline case per suite.
   *
   * @note NOT RT-safe (runs a measurement, records the result).
   */
  PerfResult cpuBaseline(CpuFn fn, std::string label = "cpu_baseline");

  /**
   * @brief A kernel measurement of @p kernel, configured on the builder and
   *        run by its measure().
   *
   * @p kernel gets the stream to launch on and must queue its work there: the
   * harness times that stream with CUDA events. The case's stream is a
   * blocking stream, so work the callable puts on the legacy default stream
   * (a launch without a stream, cudaMemset(), a library left on its default
   * stream) is ordered with it and timed too. Work on any other stream is not
   * timed unless the callable joins it back to the stream it was given (an
   * event recorded there, waited for on the given stream), and work on the
   * per-thread default stream (code built with --default-stream per-thread)
   * is not ordered with it either.
   *
   * measure() calls @p kernel cycles x repeats times in its timed repeats.
   * Where the in-process CUPTI collector collects, it then calls @p kernel
   * min(cycles, 1000) times more, untimed, and the cupti* cells describe
   * those launches: no timed launch carries CUPTI's record keeping.
   */
  CudaKernelBuilder cudaKernel(KernelFn kernel, std::string label = "cuda_kernel");

  /**
   * @brief A measurement across @p deviceCount devices, ids 0 to
   *        deviceCount - 1 of the ones this process sees, run by the
   *        builder's measure(): @p kernel gets each device's id and a stream
   *        of that device to launch on, a blocking stream, under
   *        cudaKernel()'s contract.
   */
  MultiGpuKernelBuilder cudaKernelMultiGpu(int deviceCount, MultiGpuKernelFn kernel,
                                           std::string label = "multi_gpu_kernel");

  /**
   * @brief Run @p kernel on the case's stream once and wait, then
   *        PerfGpuConfig::gpuWarmup times more and wait, with the case's
   *        device current. Throws std::runtime_error naming the test when the
   *        runtime refused a launch, when the caller's current device cannot be
   *        read or made current again, or when an earlier CUDA call left an
   *        error waiting in cudaGetLastError().
   */
  void cudaWarmup(KernelFn kernel);

  /**
   * @brief Hooks around every measurement this case makes: cpuBaseline(),
   * cudaKernel(...).measure() and cudaKernelMultiGpu(...).measure().
   *
   * The before hook runs when a measurement starts, ahead of anything timed;
   * the after hook runs once its row is published, with its stats. A builder
   * that is never measured fires neither. The GPU guard installs the selected
   * profiler's hooks here (attachGpuProfilerHooks()).
   */
  void setBeforeMeasureHook(BeforeHook h);
  void setAfterMeasureHook(AfterHook h);

  /**
   * @brief The hook a measurement runs in place of the after hook when it ends
   * by an exception after its before hook ran (a refused launch, a device's
   * thread that failed, a callable that threw), before the exception leaves
   * measure() or cpuBaseline(): it ends what the before hook started, with
   * nothing summarized or published, so the case, kept or not, and other
   * cases can measure again. An exception it throws is dropped, so the caller
   * gets the measurement's own. attachGpuProfilerHooks() installs the
   * profiler's abortMeasure() here.
   *
   * @note attachGpuProfilerHooks() (inline, below) calls it, so a benchmark
   * built with this header needs a library that has it; the start-up check
   * (PerfAbi.hpp) stops a benchmark on a library built from another
   * BENCH_ABI_VERSION.
   */
  void setAbortMeasureHook(AbortHook h);

  [[nodiscard]] int cycles() const noexcept;
  [[nodiscard]] int repeats() const noexcept;
  [[nodiscard]] const PerfConfig& cpuConfig() const noexcept;
  [[nodiscard]] const PerfGpuConfig& gpuConfig() const noexcept;
  [[nodiscard]] const std::string& testName() const noexcept;
  [[nodiscard]] cudaStream_t stream() const noexcept;

private:
  std::unique_ptr<PerfGpuCaseImpl> impl_;
};

/* ----------------------------- Inline Implementations ----------------------------- */

inline CudaKernelBuilder::CudaKernelBuilder(PerfGpuCaseImpl* impl, KernelFn kernel,
                                            std::string label)
    : impl_(impl), kernel_(std::move(kernel)), label_(std::move(label)) {}

inline CudaKernelBuilder& CudaKernelBuilder::withHostToDevice(const void* src, void* dst,
                                                              size_t bytes) {
  h2d_.push_back({src, dst, bytes});
  return *this;
}

inline CudaKernelBuilder& CudaKernelBuilder::withDeviceToHost(const void* src, void* dst,
                                                              size_t bytes) {
  d2h_.push_back({src, dst, bytes});
  return *this;
}

inline CudaKernelBuilder& CudaKernelBuilder::withLaunchConfig(dim3 grid, dim3 block,
                                                              size_t sharedMemBytes) {
  grid_ = grid;
  block_ = block;
  sharedMemBytes_ = sharedMemBytes;
  hasLaunchConfig_ = true;
  return *this;
}

inline CudaKernelBuilder& CudaKernelBuilder::withDeviceId(int deviceId) {
  deviceId_ = deviceId;
  return *this;
}

inline MultiGpuKernelBuilder::MultiGpuKernelBuilder(PerfGpuCaseImpl* impl, int deviceCount,
                                                    MultiGpuKernelFn kernel, std::string label)
    : impl_(impl), deviceCount_(deviceCount), kernel_(std::move(kernel)), label_(std::move(label)) {
}

inline MultiGpuKernelBuilder& MultiGpuKernelBuilder::withLaunchConfig(dim3 grid, dim3 block,
                                                                      size_t sharedMemBytes) {
  grid_ = grid;
  block_ = block;
  sharedMemBytes_ = sharedMemBytes;
  hasLaunchConfig_ = true;
  return *this;
}

inline MultiGpuKernelBuilder& MultiGpuKernelBuilder::withP2PAccess() {
  enableP2P_ = true;
  return *this;
}

inline MultiGpuKernelBuilder&
MultiGpuKernelBuilder::measureP2PBandwidth(int srcDevice, int dstDevice, size_t bytes) {
  p2pSrcDevice_ = srcDevice;
  p2pDstDevice_ = dstDevice;
  p2pTestBytes_ = bytes;
  return *this;
}

/* ----------------------------- GPU Profiler Hooks ----------------------------- */

/**
 * @brief Attach profiler hooks to a GPU test case.
 *
 * Dispatches through the registry so any GPU-aware backend
 * (nsight, compute-sanitizer, future additions) plugs in automatically
 * via VERNIER_REGISTER_PROFILER_BACKEND. No backend special-cases here. The
 * profiler lives through the before, after and abort hooks: a measurement
 * that ends by an exception calls its abortMeasure(), which ends what the
 * before hook started in a backend that implements it: gperf stops its
 * capture, Nsight pops the window's NVTX range, and perf, bpftrace, offcpu
 * and callgrind under a wrap started by hand end their collections.
 */
inline void attachGpuProfilerHooks(PerfGpuCase& pc, const PerfConfig& cfg) {
  auto prof = std::shared_ptr<Profiler>(Profiler::make(cfg, pc.testName()).release());

  pc.setBeforeMeasureHook([prof](const PerfGpuCase&) { prof->beforeMeasure(); });

  pc.setAfterMeasureHook([prof](const PerfGpuCase&, const GpuStats& s) {
    prof->afterMeasure(s.cpuStats);
    PerfRegistry::instance().updateProfileMeta(prof->toolName(), prof->artifactDir());
  });

  pc.setAbortMeasureHook([prof](const PerfGpuCase&) { prof->abortMeasure(); });
}

} // namespace bench
} // namespace vernier

#endif // VERNIER_PERFGPUHARNESS_HPP