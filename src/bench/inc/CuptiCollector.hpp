#ifndef VERNIER_CUPTICOLLECTOR_HPP
#define VERNIER_CUPTICOLLECTOR_HPP
/**
 * @file CuptiCollector.hpp
 * @brief In-process kernel and unified-memory records via the CUPTI Activity API.
 *
 * The GPU harness times kernels with CUDA events. This collector adds what
 * CUPTI's kernel activity records say about the launches in one window: how
 * many there were, the registers per thread each launch was allocated, its
 * static and dynamic shared memory, and the first kernel's name. It reads no
 * time, launch shape or occupancy from the records. A window switches on CUPTI's
 * CONCURRENT_KERNEL records, under which kernels on different streams still
 * run at the same time (the KERNEL kind serializes them), but CUPTI's record
 * keeping still adds time to every launch made while a window is open, most
 * of it on the host, how much depending on the core the launching thread runs
 * on (GPU_GUIDE.md gives the figures measured on a laptop's performance and
 * efficiency cores). Each window attaches CUPTI to the process when it starts
 * and detaches it when it stops (cuptiFinalize()), so a launch made after a
 * window that detached runs without CUPTI; stop() says when a window does not
 * detach. The harness therefore times no launch in a kernel-records window:
 * its kernel records come from an untimed batch of the measured launches
 * after the timed repeats. Asked to
 * (collectUnifiedMemory()), a window also records CUPTI's unified-memory
 * counters: page faults on the GPU and on the host, migrations each way with
 * their bytes and times, and thrashing (UnifiedMemoryProfile says what each
 * record adds); with kernel records switched off (collectKernelRecords()) it
 * records the counters alone, at a fraction of the kernel records' cost.
 *
 * Scope: only what the Activity API's kernel records
 * (`CUpti_ActivityKernel*`) and unified-memory counter records
 * (`CUpti_ActivityUnifiedMemoryCounter*`) carry. Counter metrics (achieved
 * occupancy, warp efficiency, cache hit rates) need kernel replay, which
 * Nsight Compute does (`--profile ncu`); the harness's measured launch
 * sequence runs each launch once.
 *
 * Build-time gate: COMPAT_CUPTI_AVAILABLE, which src/bench/CMakeLists.txt sets
 * to 1 when it links libcupti (VERNIER_USE_CUPTI on and the toolkit's CUPTI
 * found) and to 0 otherwise. Without CUPTI the class is still instantiable and
 * takes the same stand-down decision, but it never collects: isAvailable() is
 * false and stats() and unifiedMemory() stay empty.
 *
 * Every CUPTI call is checked. A collector that cannot collect says why
 * (unavailableReason()); a window whose records are not known to be complete
 * says what went wrong (windowProblem()) and reports no launch and no
 * unified-memory counter, so no count or median is published from part of a
 * window, and so does a window over several devices that could not make its
 * caller's device current again. A platform or device whose CUPTI refuses
 * the unified-memory counters leaves the windows without them, says why
 * (unifiedMemoryRefusal()), and keeps the kernel records.
 *
 * Threading: all calls are serialized on the harness thread. The CUPTI
 * activity buffers fill on whatever thread CUDA dispatches; we only read
 * them inside stop(), which runs on the harness thread after a measurement
 * window. No shared mutable state from the CUDA threads is exposed.
 */

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace vernier {
namespace bench {

struct UnifiedMemoryProfile; // PerfGpuStats.hpp

/* ----------------------------- CuptiKernelStats ----------------------------- */

/**
 * @brief Aggregated kernel-launch metrics over one window.
 *
 * Counts and medians, not per-launch records: the harness times the launches
 * with CUDA events; CUPTI adds the count and resource use of the launches of
 * one window (the harness's untimed batch).
 */
struct CuptiKernelStats {
  std::size_t kernelLaunches{0};     ///< Number of kernels observed in this window
  std::uint16_t registersMedian{0};  ///< Median registers/thread across launches
  std::uint16_t registersMax{0};     ///< Worst-case registers/thread
  std::uint32_t staticSmemBytes{0};  ///< Median static __shared__ allocation
  std::uint32_t dynamicSmemBytes{0}; ///< Median dynamic shared memory at launch
  std::string firstKernelName;       ///< Name of the first observed kernel as reported by CUPTI
};

/* ----------------------------- CuptiCollector ----------------------------- */

class CuptiCollector {
public:
  /**
   * Decides whether the collector collects, and makes no CUPTI call: each
   * window registers the collector's callbacks with CUPTI at its start().
   * @param forceDisabled Skip CUPTI registration entirely. Without it the
   * collector still stands down whenever profiler_env::cuptiMustYield() says
   * so (the explicit override, or an nsys/ncu session): with the collector
   * registered an nsys session records no kernels, so a collector that stands
   * down never registers. The GPU harness passes that same decision here.
   * @throws std::invalid_argument when @p forceDisabled is false and
   *         VERNIER_DISABLE_CUPTI is not a boolean (a configuration error),
   *         before any CUPTI call.
   */
  explicit CuptiCollector(bool forceDisabled = false);
  ~CuptiCollector();

  CuptiCollector(const CuptiCollector&) = delete;
  CuptiCollector& operator=(const CuptiCollector&) = delete;

  /**
   * @return Whether this collector can collect, as this collector last found
   *         out: at its construction and at each of its own start() and
   *         stop() calls, not when another collector fails. True when this
   *         build links CUPTI, the decision did not stand it down, and none
   *         of its start() or stop() calls has since found collection
   *         impossible. A start() of any collector of the process whose
   *         callbacks CUPTI refused, or a stop() whose device work CUDA did
   *         not finish or could not wait for, whose kernel records did not
   *         switch off, whose flush failed or whose detach CUPTI refused, ends
   *         collection for all of them (CUPTI's buffers and records are the
   *         process's, so what CUPTI still holds or records would reach a
   *         later window); a collector built before that still reads true
   *         until its next start(), which checks the process's state before
   *         it calls CUPTI, then reads false and collects nothing.
   */
  [[nodiscard]] bool isAvailable() const noexcept { return available_; }

  /**
   * @return Why isAvailable() is false, as this collector last found out, in
   *         a phrase a message can quote (this build has no CUPTI; the
   *         collector stood down; CUPTI refused to record kernel activity; in
   *         a window of this collector or of an earlier one in the process,
   *         CUDA did not finish the window's work or could not wait for it,
   *         with the device in a window over several and CUDA's name for the
   *         error, CUPTI refused the collector's callbacks, did not stop
   *         recording kernel activity, failed to flush its activity buffers,
   *         with CUPTI's name for the result, or did not detach, with the
   *         result's number). Empty while isAvailable() reads true, which includes a
   *         collector built before another one ended collection, until its
   *         next start().
   */
  [[nodiscard]] const std::string& unavailableReason() const noexcept;

  /**
   * Whether the windows that start from now on record kernel activity
   * (CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL), and so fill stats(). On by
   * default. Off, a window switches no kernel kind on, reads no kernel record
   * CUPTI delivers, and records only the unified-memory counters when they are
   * asked for (collectUnifiedMemory()), whose cost is a fraction of the kernel
   * records'.
   */
  void collectKernelRecords(bool on) noexcept;

  /**
   * Whether the windows that start from now on also record CUPTI's
   * unified-memory counters (CUPTI_ACTIVITY_KIND_UNIFIED_MEMORY_COUNTER). Off
   * by default: a window then records kernel activity only and configures
   * nothing else. Each such window allocates 4 KiB of managed memory and
   * frees it at once, on the current device, after it attaches CUPTI and
   * before it configures the counters: CUPTI records them for unified memory
   * used since it attached, and without that use takes about 2 s to switch
   * the kind off again.
   */
  void collectUnifiedMemory(bool on) noexcept;

  /**
   * Start a window: the last window's stats(), unifiedMemory(),
   * unifiedMemoryRefusal() and windowProblem() are cleared, CUPTI is attached
   * (the collector's callbacks registered, before anything is switched on),
   * then kernel records are switched on unless switched off
   * (collectKernelRecords()) and, when asked (collectUnifiedMemory()), the
   * unified-memory counters are configured and their kind switched on. A
   * no-op otherwise when isAvailable() is false; CUPTI refusing the callbacks
   * or the kernel records makes it false (the latter detaches CUPTI again), as
   * does collection having ended in this process since the collector was
   * built; a refusal of the counters is unifiedMemoryRefusal(). Idempotent.
   */
  void start();

  /**
   * Start a window whose launches run on devices 0 to @p deviceCount - 1, as
   * start() does; its stop() waits for each of those devices' work, not the
   * current device's alone. Below 1, start().
   */
  void startOverDevices(int deviceCount);

  /**
   * Stop collection: wait for the window's work (cudaDeviceSynchronize()):
   * the current device's, or, for a window started over several devices
   * (startOverDevices()), each one's, made current in turn, a device that fails
   * keeping none of the others from theirs, and the device current before
   * made current again. Then flush the activity buffers, switch off the
   * kinds the window switched on (switched off before the flush, the
   * unified-memory kind loses the window's device-side records), aggregate
   * into stats() and unifiedMemory(), and detach CUPTI (cuptiFinalize(), the
   * window's last CUPTI call). CUPTI asks that a detach made outside a CUDA
   * call come after the work it recorded has finished and its buffers are
   * flushed; a window an exception ended may still have launches running.
   * When CUDA does not finish the work, or a device cannot be made current to
   * wait for it, the window has no stats and no counters and names CUDA's
   * error, and the device in a window over several (windowProblem()), read
   * back so that no later CUDA call reports it; the stop still flushes the
   * buffers and tries to switch the window's kinds off, which can fail too;
   * collection ends for the process; and CUPTI is not detached: it stays
   * attached, with nothing switched on unless a kind did not switch off, and
   * no later window attaches it. A failed flush ends the window the same way:
   * no stats and no counters, collection ended, CUPTI not detached. Kernel
   * records that do not switch off, or a detach CUPTI refuses, end collection
   * for the process as well, but the window keeps its stats and counters when
   * its records are complete. When every wait finished but the device current
   * before cannot be made current again, the window has no stats and no
   * counters and names that device and CUDA's error (windowProblem()); the
   * rest of the stop, the flush, the switch-off and the detach, is that of a
   * window whose work finished, and this alone does not end collection. After
   * a failed wait as well, the wait stays the reason. The switch's error is
   * read back either way, and the device last made current stays current.
   */
  void stop();

  /**
   * Discard accumulated records, the last window's counters and its problem
   * without disabling collection.
   */
  void reset();

  /** @return aggregated metrics from the last start/stop window. */
  [[nodiscard]] const CuptiKernelStats& stats() const noexcept { return stats_; }

  /**
   * @return The last start/stop window's unified-memory counters: set when
   *         the window recorded them and its records are complete, zero counts
   *         included (a window that migrates nothing records none); empty when
   *         it was not asked to, could not (unavailableReason(),
   *         unifiedMemoryRefusal()), or its records are not complete or its
   *         caller's device was not made current again (windowProblem()).
   */
  [[nodiscard]] const std::optional<UnifiedMemoryProfile>& unifiedMemory() const noexcept;

  /**
   * @return Why the last window that was to record the unified-memory
   *         counters recorded none while the collector is available, as a
   *         phrase a message can quote: CUPTI refused to configure them
   *         (CUPTI_ERROR_UM_PROFILING_NOT_SUPPORTED where the platform has
   *         none), refused to record their kind, or did not stop recording
   *         them after an earlier window of this process, with CUPTI's name
   *         for the result. Empty otherwise.
   */
  [[nodiscard]] const std::string& unifiedMemoryRefusal() const noexcept;

  /**
   * @return What kept the last start/stop window's records from being
   *         complete, as a phrase a message can quote (CUDA did not finish
   *         the window's work or could not wait for it, with the device in a
   *         window over several and CUDA's name for the error; the flush
   *         failed; CUPTI dropped records or could not count them; CUPTI
   *         could not read all of its records, with its error's name; CUPTI
   *         recorded a unified-memory transfer that ends before it starts),
   *         that a window over several devices could not make its caller's
   *         device current again, with that device and CUDA's name for the
   *         error, or that a window recording kernels had no kernel launch.
   *         stats() is empty for such a window, and so is unifiedMemory()
   *         unless the problem is only the missing launch. Unfinished work and
   *         a failed flush also end collection (isAvailable()); the other
   *         problems do not. Empty when the window's records are complete, its
   *         caller's device is current again and it had a launch or recorded
   *         the counters alone, or when the collector did not collect (see
   *         unavailableReason()).
   */
  [[nodiscard]] const std::string& windowProblem() const noexcept;

private:
  bool available_{false};
  bool running_{false};
  CuptiKernelStats stats_{};
  // The actual record buffer + CUPTI state lives in the .cu file behind a
  // pImpl so this header pulls no CUPTI symbols (and stays usable from CPU
  // TUs that never touch CUDA).
  struct Impl;
  Impl* impl_{nullptr};
};

} // namespace bench
} // namespace vernier

#endif // VERNIER_CUPTICOLLECTOR_HPP
