/**
 * @file CuptiCollector.cu
 * @brief CUPTI Activity API implementation.
 *
 * Buffer-based model, one attach per window: start() registers two callbacks
 * before it switches anything on, which attaches CUPTI to the process; CUPTI
 * fills our buffers with activity records from kernel-launch threads; stop()
 * walks the records to populate the aggregate metrics and detaches CUPTI, as
 * CuptiCollector::stop() says, so a launch made after a window that detached
 * runs without it. Every CUPTI call's result is checked: a refusal to
 * register, or to detach, ends collection for every collector of the process;
 * a refusal to switch kernel records on leaves the collector unavailable with
 * the reason; a refusal of the unified-memory counters leaves the window
 * without them, with the reason; device work CUDA did not finish, a failed
 * flush, dropped records, records CUPTI could not read, a caller's device not
 * made current again or, in a window recording kernels, no record at all
 * leave the window without stats, with the problem named. A window can record
 * the counters alone (collectKernelRecords(false)): it switches no kernel
 * kind on and reads no kernel record. Kernel records that do not switch off,
 * a failed flush or device work CUDA did not finish end collection too, and
 * unified-memory counters that do not switch off end the counters for the
 * process: what CUPTI still holds or records would reach a later window.
 */

#include "src/bench/inc/CuptiCollector.hpp"

#include "src/bench/inc/PerfGpuStats.hpp"
#include "src/bench/inc/ProfilerEnv.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

// The build decides (src/bench/CMakeLists.txt): COMPAT_CUPTI_AVAILABLE is 1
// only when libcupti is linked. The presence of cupti.h decides nothing; it
// sits in the CUDA toolkit's main include directory with or without the
// library. The CUPTI stand-in's tests (utst/fake_cupti/) give both headers
// their own, with the runtime calls made outside a device build's code.
#if defined(COMPAT_CUPTI_AVAILABLE) && COMPAT_CUPTI_AVAILABLE
#define VERNIER_HAS_CUPTI 1
#include <cupti.h>
#include <cuda_runtime.h>
#else
#define VERNIER_HAS_CUPTI 0
#endif

namespace vernier {
namespace bench {

#if VERNIER_HAS_CUPTI

namespace {

// Kernel records are read through CUpti_ActivityKernel9, which CUPTI declares
// from CUDA 12.0 (API version 19) on. CUPTI hands each kernel over as the
// newest kernel record its library knows; the fields read here sit at the same
// offsets in every version from 4 to 11, so this view reads a newer record
// correctly. The asserts hold that for the newest records the header declares.
static_assert(CUPTI_API_VERSION >= 19, "CuptiCollector.cu reads CUpti_ActivityKernel9, which "
                                       "CUPTI declares from CUDA 12.0 (API version 19) on");

/** @brief True when @p Newer keeps the fields read here where Kernel9 has them. */
template <typename Newer> constexpr bool readsThroughKernel9() {
  return offsetof(CUpti_ActivityKernel9, kind) == offsetof(Newer, kind) &&
         offsetof(CUpti_ActivityKernel9, registersPerThread) ==
             offsetof(Newer, registersPerThread) &&
         offsetof(CUpti_ActivityKernel9, staticSharedMemory) ==
             offsetof(Newer, staticSharedMemory) &&
         offsetof(CUpti_ActivityKernel9, dynamicSharedMemory) ==
             offsetof(Newer, dynamicSharedMemory) &&
         offsetof(CUpti_ActivityKernel9, name) == offsetof(Newer, name);
}
#if CUPTI_API_VERSION >= 130000
static_assert(readsThroughKernel9<CUpti_ActivityKernel10>(),
              "CUpti_ActivityKernel10 moves a field read through CUpti_ActivityKernel9");
#endif
#if CUPTI_API_VERSION >= 130100
static_assert(readsThroughKernel9<CUpti_ActivityKernel11>(),
              "CUpti_ActivityKernel11 moves a field read through CUpti_ActivityKernel9");
#endif

// Unified-memory counter records are read through
// CUpti_ActivityUnifiedMemoryCounter2, which every CUPTI this file builds with
// declares. CUPTI 12.8 (API version 26) and later hand over
// CUpti_ActivityUnifiedMemoryCounter3, which appends to Counter2's fields; the
// assert holds that it keeps the ones read here where Counter2 has them.
/** @brief True when @p Newer keeps the fields read here where Counter2 has them. */
template <typename Newer> constexpr bool readsThroughCounter2() {
  return offsetof(CUpti_ActivityUnifiedMemoryCounter2, kind) == offsetof(Newer, kind) &&
         offsetof(CUpti_ActivityUnifiedMemoryCounter2, counterKind) ==
             offsetof(Newer, counterKind) &&
         offsetof(CUpti_ActivityUnifiedMemoryCounter2, value) == offsetof(Newer, value) &&
         offsetof(CUpti_ActivityUnifiedMemoryCounter2, start) == offsetof(Newer, start) &&
         offsetof(CUpti_ActivityUnifiedMemoryCounter2, end) == offsetof(Newer, end);
}
#if CUPTI_API_VERSION >= 26
static_assert(readsThroughCounter2<CUpti_ActivityUnifiedMemoryCounter3>(),
              "CUpti_ActivityUnifiedMemoryCounter3 moves a field read through "
              "CUpti_ActivityUnifiedMemoryCounter2");
#endif

constexpr std::size_t BUFFER_SIZE = 32 * 1024; // bytes per CUPTI activity buffer
constexpr std::size_t BUFFER_ALIGN = 8;        // CUPTI requires 8-byte aligned buffers
constexpr std::size_t RECORD_RESERVE = 1024;   // pre-allocate to avoid reallocation under callback

/// The unified-memory counters a window asks CUPTI for: the records of these
/// kinds are the ones UnifiedMemoryProfile is built from.
constexpr CUpti_ActivityUnifiedMemoryCounterKind UNIFIED_MEMORY_KINDS[] = {
    CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_BYTES_TRANSFER_HTOD,
    CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_BYTES_TRANSFER_DTOH,
    CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_CPU_PAGE_FAULT_COUNT,
    CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_GPU_PAGE_FAULT,
    CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_THRASHING,
};

/// What a window keeps of one kernel record: plain values, which the
/// completion callback copies into the vector each window reserves.
struct KernelRecord {
  std::uint16_t registersPerThread{0};
  std::uint32_t staticSmemBytes{0};
  std::uint32_t dynamicSmemBytes{0};
};

/**
 * @brief What one window's unified-memory counter records add up to, kind by
 *        kind, as UnifiedMemoryProfile documents them.
 */
struct UnifiedMemoryTally {
  std::uint64_t gpuFaultGroups{0};  ///< GPU page-fault records' values: fault groups per page
  std::uint64_t cpuFaults{0};       ///< CPU page-fault records: one fault each
  std::uint64_t h2dMigrations{0};   ///< Host-to-device transfer records
  std::uint64_t h2dBytes{0};        ///< Their values: bytes moved
  std::uint64_t d2hMigrations{0};   ///< Device-to-host transfer records
  std::uint64_t d2hBytes{0};        ///< Their values: bytes moved
  std::uint64_t transferNs{0};      ///< The transfers' end minus start, summed
  std::uint64_t thrashing{0};       ///< Thrashing records
  std::uint64_t endsBeforeStart{0}; ///< Transfers whose end CUPTI put before their start

  /** @brief Adds one record. A kind it does not count was configured elsewhere in the process. */
  void add(const CUpti_ActivityUnifiedMemoryCounter2& record) {
    switch (record.counterKind) {
    case CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_GPU_PAGE_FAULT:
      gpuFaultGroups += record.value;
      break;
    case CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_CPU_PAGE_FAULT_COUNT:
      // The value is the faulting instruction's address, not a count.
      ++cpuFaults;
      break;
    case CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_BYTES_TRANSFER_HTOD:
      ++h2dMigrations;
      h2dBytes += record.value;
      addTransferTime(record);
      break;
    case CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_BYTES_TRANSFER_DTOH:
      ++d2hMigrations;
      d2hBytes += record.value;
      addTransferTime(record);
      break;
    case CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_THRASHING:
      ++thrashing;
      break;
    default:
      break;
    }
  }

  void addTransferTime(const CUpti_ActivityUnifiedMemoryCounter2& record) {
    if (record.end < record.start) {
      ++endsBeforeStart;
      return;
    }
    transferNs += record.end - record.start;
  }
};

// Aggregator state is global because CUPTI's buffer-completion callback is a
// free function. Guarded by a mutex; expected contention is low (one drain
// per measured window) and the mutex never appears in the hot path. It also
// keeps what ends collection for the whole process: CUPTI's activity buffers
// and records are the process's, and each GPU case builds a collector of its
// own, so what one collector's failure leaves in CUPTI would reach the next
// collector's window.
struct Aggregator {
  std::mutex mtx;
  std::vector<KernelRecord> records;
  std::string firstKernelName;             ///< This window's first kernel record's name
  UnifiedMemoryTally unifiedMemory;        ///< This window's unified-memory records
  std::size_t dropped{0};                  ///< Records CUPTI dropped in this window
  CUptiResult droppedCount{CUPTI_SUCCESS}; ///< The first failed count of them, if any
  CUptiResult walkError{CUPTI_SUCCESS};    ///< The first error that ended a buffer's walk early
  bool enabled{false};
  bool countsKernels{false};       ///< The window recording kernels reads their records
  bool countsUnifiedMemory{false}; ///< The window recording the counters reads their records
  /// Why no later window of this process collects (CUDA did not finish a
  /// window's work or could not wait for it, CUPTI refused the callbacks or
  /// the detach, a flush failed, or kernel records did not switch off); empty
  /// while windows collect.
  std::string collectionEnded;
  /// Why no window of this process records the unified-memory counters any
  /// more (their kind did not switch off); empty while windows can.
  std::string unifiedMemoryStuck;

  /** @brief Adds one reading of CUPTI's dropped-record count (call with mtx held). */
  void noteDropped(CUptiResult counted, std::size_t n) {
    if (counted != CUPTI_SUCCESS) {
      if (droppedCount == CUPTI_SUCCESS) {
        droppedCount = counted;
      }
      return;
    }
    dropped += n;
  }

  /** @brief Keeps the first error that left a buffer's records unread (call with mtx held). */
  void noteWalkError(CUptiResult ended) {
    if (walkError == CUPTI_SUCCESS) {
      walkError = ended;
    }
  }

  /** @brief Empties the window's records and counts (call with mtx held). */
  void clearWindow() {
    records.clear();
    firstKernelName.clear();
    unifiedMemory = {};
    dropped = 0;
    droppedCount = CUPTI_SUCCESS;
    walkError = CUPTI_SUCCESS;
  }
};

Aggregator& aggregator() {
  static Aggregator g;
  return g;
}

/** @brief Why collection ended in this process; empty while it goes on. */
std::string collectionEnded() {
  std::lock_guard<std::mutex> guard(aggregator().mtx);
  return aggregator().collectionEnded;
}

/** @brief Ends collection for the process with @p why, unless it has already ended. */
void endCollection(const std::string& why) {
  std::lock_guard<std::mutex> guard(aggregator().mtx);
  if (aggregator().collectionEnded.empty()) {
    aggregator().collectionEnded = why;
  }
}

/**
 * @brief Detaches CUPTI from the process (cuptiFinalize()): the last CUPTI
 *        call of a window that attached it. A refusal ends collection for the
 *        process, quoted by its number: any CUPTI call after it, the name
 *        cuptiGetResultString() gives included, attaches CUPTI again.
 * @return Empty when CUPTI detached; otherwise why collection ended.
 */
std::string detach() {
  const CUptiResult DETACHED = cuptiFinalize();
  if (DETACHED == CUPTI_SUCCESS) {
    return {};
  }
  const std::string ENDS = "CUPTI did not detach (CUPTI result " +
                           std::to_string(static_cast<long long>(DETACHED)) + ")";
  endCollection(ENDS);
  return ENDS;
}

/**
 * @brief @p what, the device when @p device is one, and CUDA's name for
 *        @p error, which is read back from cudaGetLastError() so that no
 *        later CUDA call reports it as its own.
 */
std::string cudaFailure(const std::string& what, int device, cudaError_t error) {
  static_cast<void>(cudaGetLastError());
  return what + (device < 0 ? "" : " on device " + std::to_string(device)) + " (" +
         cudaGetErrorName(error) + ")";
}

/**
 * @brief Waits for the window's work (cudaDeviceSynchronize()), first in
 *        CuptiCollector::stop(), which says why: the current device's when
 *        @p devices is 0; otherwise each of devices 0 to @p devices - 1 made
 *        current in turn for its wait, a device that fails keeping none of
 *        the others from theirs, and the device current before made current
 *        again. Each failure is read back from cudaGetLastError().
 * @param[out] notRestored Set when the device current before could not be
 *             made current again: that device and CUDA's error.
 * @return Empty when the work finished; otherwise the first failure: why the
 *         window's records, and collection, end.
 */
std::string finishDeviceWork(int devices, std::string& notRestored) {
  constexpr const char* NOT_FINISHED = "CUDA did not finish the window's work";
  constexpr const char* NOT_WAITED = "CUDA could not wait for the window's work";
  if (devices == 0) {
    const cudaError_t FINISHED = cudaDeviceSynchronize();
    return (FINISHED == cudaSuccess) ? std::string() : cudaFailure(NOT_FINISHED, -1, FINISHED);
  }
  int caller = 0;
  const cudaError_t NAMED = cudaGetDevice(&caller);
  if (NAMED != cudaSuccess) {
    return cudaFailure(NOT_WAITED, -1, NAMED);
  }
  std::string first;
  for (int device = 0; device < devices; ++device) {
    std::string failed;
    const cudaError_t SWITCHED = cudaSetDevice(device);
    if (SWITCHED != cudaSuccess) {
      failed = cudaFailure(NOT_WAITED, device, SWITCHED);
    } else if (const cudaError_t FINISHED = cudaDeviceSynchronize(); FINISHED != cudaSuccess) {
      failed = cudaFailure(NOT_FINISHED, device, FINISHED);
    }
    if (first.empty()) {
      first = failed;
    }
  }
  if (const cudaError_t RESTORED = cudaSetDevice(caller); RESTORED != cudaSuccess) {
    notRestored = cudaFailure(
        "CUDA could not make device " + std::to_string(caller) + " current again", -1, RESTORED);
  }
  return first;
}

/** @brief CUPTI's name for @p result, or its number when CUPTI gives none. */
std::string resultName(CUptiResult result) {
  const char* text = nullptr;
  if (cuptiGetResultString(result, &text) == CUPTI_SUCCESS && text != nullptr) {
    return text;
  }
  return "CUPTI result " + std::to_string(static_cast<long long>(result));
}

/**
 * @brief Has the process use unified memory after CUPTI attached, before a
 *        window configures the counters.
 *
 * CUPTI records the counters, and switches
 * CUPTI_ACTIVITY_KIND_UNIFIED_MEMORY_COUNTER on and off in about 20 and 12 ms,
 * once the process has used unified memory since CUPTI attached (CUDA 13.1,
 * driver 580). Without that use it takes about 2 s to switch the kind off, and
 * a window attached after a detach reads every counter as zero, whatever
 * managed memory the process used before. One 4 KiB managed allocation, freed
 * at once, is that use; each window asking for the counters makes it, since
 * each window attaches CUPTI anew. Built only where CUDA compiles this file:
 * the CUPTI stand-in's tests have no device.
 */
void engageUnifiedMemory() {
#if defined(__CUDACC__)
  void* page = nullptr;
  if (cudaMallocManaged(&page, 4096) == cudaSuccess) {
    cudaFree(page);
  } else {
    static_cast<void>(cudaGetLastError()); // no managed memory here: nothing to engage
  }
#endif
}

/** @brief The counts a window's records give, in the fields UnifiedMemoryProfile documents. */
UnifiedMemoryProfile profileOf(const UnifiedMemoryTally& tally) {
  UnifiedMemoryProfile profile;
  profile.pageFaults = tally.gpuFaultGroups + tally.cpuFaults;
  profile.h2dMigrations = tally.h2dMigrations;
  profile.d2hMigrations = tally.d2hMigrations;
  profile.migrationTimeUs = static_cast<double>(tally.transferNs) / 1000.0;
  profile.thrashingEvents = tally.thrashing;
  profile.h2dBytes = tally.h2dBytes;
  profile.d2hBytes = tally.d2hBytes;
  return profile;
}

extern "C" void CUPTIAPI cuptiBufferRequested(uint8_t** buffer, size_t* size,
                                              size_t* maxNumRecords) {
  void* allocated = nullptr;
  if (posix_memalign(&allocated, BUFFER_ALIGN, BUFFER_SIZE) != 0) {
    *buffer = nullptr;
    *size = 0;
    *maxNumRecords = 0;
    return;
  }
  *buffer = static_cast<uint8_t*>(allocated);
  *size = BUFFER_SIZE;
  *maxNumRecords = 0; // 0 means "as many as fit"
}

extern "C" void CUPTIAPI cuptiBufferCompleted(CUcontext ctx, uint32_t streamId, uint8_t* buffer,
                                              size_t /*size*/, size_t validSize) {
  // CUPTI counts the records it had no buffer space for; reading the count
  // resets it. It is read with every buffer so that a window knows whether
  // its records are complete.
  std::size_t dropped = 0;
  const CUptiResult COUNTED = cuptiActivityGetNumDroppedRecords(ctx, streamId, &dropped);

  Aggregator& agg = aggregator();
  CUpti_Activity* record = nullptr;
  CUptiResult status = CUPTI_SUCCESS;

  std::lock_guard<std::mutex> guard(agg.mtx);
  if (agg.enabled) {
    agg.noteDropped(COUNTED, dropped);
  }
  if (!agg.enabled || !buffer) {
    std::free(buffer);
    return;
  }

  do {
    status = cuptiActivityGetNextRecord(buffer, validSize, &record);
    if (status != CUPTI_SUCCESS || !record)
      break;

    // The collector enables CONCURRENT_KERNEL records; KERNEL records share
    // their record type, so either kind is read, but only by a window that
    // switched kernel records on itself: a window of the counters alone
    // counts no launch.
    if ((record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL ||
         record->kind == CUPTI_ACTIVITY_KIND_KERNEL) &&
        agg.countsKernels) {
      auto* k = reinterpret_cast<CUpti_ActivityKernel9*>(record);
      KernelRecord r;
      r.registersPerThread = k->registersPerThread;
      r.staticSmemBytes = k->staticSharedMemory;
      r.dynamicSmemBytes = k->dynamicSharedMemory;
      // The window's first record alone gives its name: one string copied a
      // window, not one a record.
      if (agg.records.empty()) {
        agg.firstKernelName = k->name ? k->name : "?";
      }
      agg.records.push_back(r);
    } else if (record->kind == CUPTI_ACTIVITY_KIND_UNIFIED_MEMORY_COUNTER &&
               agg.countsUnifiedMemory) {
      agg.unifiedMemory.add(*reinterpret_cast<CUpti_ActivityUnifiedMemoryCounter2*>(record));
    }
  } while (status == CUPTI_SUCCESS);

  // CUPTI ends a buffer's records with CUPTI_ERROR_MAX_LIMIT_REACHED. Any
  // other error (CUPTI_ERROR_INVALID_KIND for an incomplete or invalid
  // record) leaves the rest of the buffer unread, so the window's records are
  // not complete, whatever was read before it.
  if (status != CUPTI_SUCCESS && status != CUPTI_ERROR_MAX_LIMIT_REACHED) {
    agg.noteWalkError(status);
  }

  std::free(buffer);
}

} // namespace

#endif // VERNIER_HAS_CUPTI

/** @brief What the collector says about itself; kept here, off the class's layout. */
struct CuptiCollector::Impl {
  std::string unavailableReason;    ///< Why the collector does not collect; empty while it can
  std::string windowProblem;        ///< What kept the last window's records from being complete
  bool kernelRecordsAsked{true};    ///< collectKernelRecords(), on unless switched off
  bool kernelRecordsRunning{false}; ///< This window switched the kernel records' kind on
  bool unifiedMemoryAsked{false};   ///< collectUnifiedMemory(true)
  bool unifiedMemoryRunning{false}; ///< This window switched the counters' kind on
  std::string unifiedMemoryRefusal; ///< Why the last window that was to record them did not
  std::optional<UnifiedMemoryProfile> unifiedMemory; ///< The last window's counters
  int windowDevices{0}; ///< startOverDevices()'s, each waited for at stop(); 0, the current one

#if VERNIER_HAS_CUPTI
  /**
   * @brief Asks CUPTI for this window's unified-memory counters, after the
   *        window's attach: unified memory used (engageUnifiedMemory()), the
   *        five kinds configured, then their activity kind switched on. A
   *        refusal leaves the window without them and says why; kernel
   *        records go on. After a window of this process whose counters did
   *        not switch off, no window asks again.
   */
  void startUnifiedMemory() {
    {
      std::lock_guard<std::mutex> guard(aggregator().mtx);
      if (!aggregator().unifiedMemoryStuck.empty()) {
        unifiedMemoryRefusal = aggregator().unifiedMemoryStuck;
        return;
      }
    }
    engageUnifiedMemory();
    CUpti_ActivityUnifiedMemoryCounterConfig config[std::size(UNIFIED_MEMORY_KINDS)];
    for (std::size_t i = 0; i < std::size(UNIFIED_MEMORY_KINDS); ++i) {
      // The scope and device id are deprecated (CUDA 7.0): the counters are
      // the process's, as the kernel records are.
      config[i].scope = CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_SCOPE_PROCESS_SINGLE_DEVICE;
      config[i].kind = UNIFIED_MEMORY_KINDS[i];
      config[i].deviceId = 0;
      config[i].enable = 1;
    }
    const CUptiResult CONFIGURED = cuptiActivityConfigureUnifiedMemoryCounter(
        config, static_cast<uint32_t>(std::size(UNIFIED_MEMORY_KINDS)));
    if (CONFIGURED != CUPTI_SUCCESS) {
      unifiedMemoryRefusal =
          "CUPTI refused to configure the unified-memory counters (" + resultName(CONFIGURED) + ")";
      return;
    }
    {
      std::lock_guard<std::mutex> guard(aggregator().mtx);
      aggregator().countsUnifiedMemory = true;
    }
    const CUptiResult ENABLED = cuptiActivityEnable(CUPTI_ACTIVITY_KIND_UNIFIED_MEMORY_COUNTER);
    if (ENABLED != CUPTI_SUCCESS) {
      {
        std::lock_guard<std::mutex> guard(aggregator().mtx);
        aggregator().countsUnifiedMemory = false;
      }
      unifiedMemoryRefusal =
          "CUPTI refused to record unified-memory counter activity (" + resultName(ENABLED) + ")";
      return;
    }
    unifiedMemoryRunning = true;
  }
#endif
};

CuptiCollector::CuptiCollector(bool forceDisabled) {
  // Only the decision, and no CUPTI call: each window registers the callbacks
  // at its start(), and registering them, before any cuptiActivityEnable, is
  // already enough to keep an nsys session from recording kernels (observed
  // with nsys 2025.3.2), so a collector that stands down never registers. The
  // decision is profiler_env::cuptiMustYield() (the explicit override or an
  // nsys/ncu session), the one the GPU harness passes in as forceDisabled, so
  // a direct caller gets the same rule; an explicit forceDisabled request wins
  // over it. An invalid VERNIER_DISABLE_CUPTI throws here, a configuration
  // error, before any CUPTI call, in a build without CUPTI too. Leaving
  // available_ false keeps start()/stop()/stats() as safe no-ops.
  const bool YIELD = forceDisabled || profiler_env::cuptiMustYield();
  impl_ = new Impl();
  if (YIELD) {
    impl_->unavailableReason =
        "the collector stood down (an Nsight session, VERNIER_DISABLE_CUPTI or its caller)";
    return;
  }
#if VERNIER_HAS_CUPTI
  // An earlier collector of this process ended collection: what CUPTI still
  // holds or records could reach this collector's windows.
  impl_->unavailableReason = collectionEnded();
  if (!impl_->unavailableReason.empty()) {
    return;
  }
  available_ = true;
#else
  impl_->unavailableReason = "this build has no CUPTI";
#endif
}

CuptiCollector::~CuptiCollector() {
  if (running_)
    stop();
  delete impl_;
}

const std::string& CuptiCollector::unavailableReason() const noexcept {
  return impl_->unavailableReason;
}

void CuptiCollector::collectKernelRecords(bool on) noexcept { impl_->kernelRecordsAsked = on; }

void CuptiCollector::collectUnifiedMemory(bool on) noexcept { impl_->unifiedMemoryAsked = on; }

const std::optional<UnifiedMemoryProfile>& CuptiCollector::unifiedMemory() const noexcept {
  return impl_->unifiedMemory;
}

const std::string& CuptiCollector::unifiedMemoryRefusal() const noexcept {
  return impl_->unifiedMemoryRefusal;
}

const std::string& CuptiCollector::windowProblem() const noexcept { return impl_->windowProblem; }

void CuptiCollector::start() { startOverDevices(0); }

void CuptiCollector::startOverDevices(int deviceCount) {
  if (running_)
    return;
  // A new window: nothing of the last one carries over, also when this one
  // collects nothing.
  impl_->windowDevices = (deviceCount > 0) ? deviceCount : 0;
  stats_ = {};
  impl_->windowProblem.clear();
  impl_->unifiedMemory.reset();
  impl_->unifiedMemoryRefusal.clear();
  // A collector that stood down at construction, has no CUPTI, or was
  // refused by CUPTI is not available.
  if (!available_)
    return;
#if VERNIER_HAS_CUPTI
  // Another collector of this process ended collection since this one was
  // built.
  const std::string ENDED = collectionEnded();
  if (!ENDED.empty()) {
    available_ = false;
    impl_->unavailableReason = ENDED;
    return;
  }
  // The attach: the window's first CUPTI call registers the callbacks, before
  // anything is switched on. A refusal ends collection for the process.
  const CUptiResult REGISTERED =
      cuptiActivityRegisterCallbacks(cuptiBufferRequested, cuptiBufferCompleted);
  if (REGISTERED != CUPTI_SUCCESS) {
    available_ = false;
    impl_->unavailableReason =
        "CUPTI refused the collector's activity callbacks (" + resultName(REGISTERED) + ")";
    endCollection(impl_->unavailableReason);
    return;
  }
  {
    std::lock_guard<std::mutex> guard(aggregator().mtx);
    aggregator().clearWindow();
    aggregator().records.reserve(RECORD_RESERVE);
    aggregator().countsKernels = impl_->kernelRecordsAsked;
    aggregator().countsUnifiedMemory = false;
    aggregator().enabled = true;
  }
  // CONCURRENT_KERNEL records only, unless the window is for the counters
  // alone. KERNEL records would serialize every kernel the GPU runs while
  // they are on (cupti_activity.h), so kernels a launch runs on two streams at
  // once would be timed one after the other; the two kinds exclude each other
  // (CUPTI_ERROR_NOT_COMPATIBLE). A refusal leaves the collector unavailable
  // and detaches CUPTI again: the window does not run.
  if (impl_->kernelRecordsAsked) {
    const CUptiResult ENABLED = cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    if (ENABLED != CUPTI_SUCCESS) {
      {
        std::lock_guard<std::mutex> guard(aggregator().mtx);
        aggregator().enabled = false;
        aggregator().countsKernels = false;
      }
      available_ = false;
      impl_->unavailableReason =
          "CUPTI refused to record kernel activity (" + resultName(ENABLED) + ")";
      static_cast<void>(detach());
      return;
    }
    impl_->kernelRecordsRunning = true;
  }
  if (impl_->unifiedMemoryAsked) {
    impl_->startUnifiedMemory();
  }
#endif
  running_ = true;
}

void CuptiCollector::stop() {
  if (!available_ || !running_)
    return;

#if VERNIER_HAS_CUPTI
  // In the order the header gives: the window's work first.
  std::string notRestored;
  const std::string UNFINISHED = finishDeviceWork(impl_->windowDevices, notRestored);

  // 1 = force: partly filled buffers are handed over too. The flush comes
  // before either kind is switched off: switched off first, the
  // unified-memory kind loses the window's device-side records (the
  // host-to-device transfers and the GPU page faults).
  const CUptiResult FLUSHED = cuptiActivityFlushAll(1);
  const CUptiResult DISABLED = impl_->kernelRecordsRunning
                                   ? cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL)
                                   : CUPTI_SUCCESS;
  const CUptiResult UNIFIED_MEMORY_DISABLED =
      impl_->unifiedMemoryRunning ? cuptiActivityDisable(CUPTI_ACTIVITY_KIND_UNIFIED_MEMORY_COUNTER)
                                  : CUPTI_SUCCESS;
  // Records dropped while CUPTI had no buffer to hand over are counted in the
  // same global queue the completion callback reads, but reach no callback.
  std::size_t droppedUnbuffered = 0;
  const CUptiResult COUNTED = cuptiActivityGetNumDroppedRecords(nullptr, 0, &droppedUnbuffered);

  // Aggregate under the mutex. A buffer CUPTI completes after this finds the
  // aggregator disabled and is freed unread; once collection has ended no
  // window of the process enables it again (below).
  std::vector<KernelRecord> snapshot;
  std::string firstKernelName;
  UnifiedMemoryTally unifiedMemory;
  std::size_t dropped = 0;
  CUptiResult droppedCount = CUPTI_SUCCESS;
  CUptiResult walkError = CUPTI_SUCCESS;
  {
    std::lock_guard<std::mutex> guard(aggregator().mtx);
    aggregator().noteDropped(COUNTED, droppedUnbuffered);
    aggregator().enabled = false;
    aggregator().countsKernels = false;
    aggregator().countsUnifiedMemory = false;
    snapshot = std::move(aggregator().records);
    aggregator().records.clear();
    firstKernelName = std::move(aggregator().firstKernelName);
    aggregator().firstKernelName.clear();
    unifiedMemory = aggregator().unifiedMemory;
    dropped = aggregator().dropped;
    droppedCount = aggregator().droppedCount;
    walkError = aggregator().walkError;
  }

  // Records of work CUDA did not finish, kernel records still on, or a
  // buffer a failed flush did not hand over may arrive after this window:
  // each would be read into the next window of any collector of this
  // process, so collection ends for the process, and every collector says
  // why. Unfinished work is the first reason: CUPTI's own failures can
  // follow from it.
  std::string ends;
  if (!UNFINISHED.empty()) {
    ends = UNFINISHED;
  } else if (DISABLED != CUPTI_SUCCESS) {
    ends = "CUPTI did not stop recording kernel activity (" + resultName(DISABLED) + ")";
  } else if (FLUSHED != CUPTI_SUCCESS) {
    ends = "CUPTI failed to flush its activity buffers (" + resultName(FLUSHED) + ")";
  }
  if (!ends.empty()) {
    available_ = false;
    impl_->unavailableReason = ends;
    endCollection(ends);
  }
  // Unified-memory records still on reach no later window (the aggregator
  // reads them only in a window that switched their kind on itself), and no
  // later window of the process switches it on: this one's counts were
  // flushed first.
  if (UNIFIED_MEMORY_DISABLED != CUPTI_SUCCESS) {
    std::lock_guard<std::mutex> guard(aggregator().mtx);
    if (aggregator().unifiedMemoryStuck.empty()) {
      aggregator().unifiedMemoryStuck =
          "CUPTI did not stop recording unified-memory counter activity (" +
          resultName(UNIFIED_MEMORY_DISABLED) + ")";
    }
  }

  // A count or a median from part of a window is not published: the window
  // reports no launch and no counter, and names what went wrong. Nor is one
  // from a window that left another device current than its caller's, which
  // would otherwise read as clean.
  if (!UNFINISHED.empty()) {
    impl_->windowProblem = UNFINISHED;
  } else if (!notRestored.empty()) {
    impl_->windowProblem = notRestored;
  } else if (FLUSHED != CUPTI_SUCCESS) {
    impl_->windowProblem =
        "CUPTI failed to flush its activity buffers (" + resultName(FLUSHED) + ")";
  } else if (droppedCount != CUPTI_SUCCESS) {
    impl_->windowProblem =
        "CUPTI could not count its dropped records (" + resultName(droppedCount) + ")";
  } else if (dropped > 0) {
    impl_->windowProblem = "CUPTI dropped " + std::to_string(dropped) +
                           (dropped == 1 ? " activity record" : " activity records");
  } else if (walkError != CUPTI_SUCCESS) {
    impl_->windowProblem =
        "CUPTI could not read all of its activity records (" + resultName(walkError) + ")";
  } else if (unifiedMemory.endsBeforeStart > 0) {
    impl_->windowProblem = "CUPTI recorded " + std::to_string(unifiedMemory.endsBeforeStart) +
                           (unifiedMemory.endsBeforeStart == 1
                                ? " unified-memory transfer that ends before it starts"
                                : " unified-memory transfers that end before they start");
  }
  // The counters need complete records, not a launch: a window that launched
  // nothing has them all. A window of the counters alone records no launch
  // and misses none.
  const bool COMPLETE = impl_->windowProblem.empty();
  if (COMPLETE && impl_->kernelRecordsRunning && snapshot.empty()) {
    impl_->windowProblem = "CUPTI recorded no kernel launch";
  }
  if (COMPLETE && impl_->unifiedMemoryRunning) {
    impl_->unifiedMemory = profileOf(unifiedMemory);
  }
  impl_->kernelRecordsRunning = false;
  impl_->unifiedMemoryRunning = false;

  stats_ = {};
  if (impl_->windowProblem.empty() && !snapshot.empty()) {
    stats_.kernelLaunches = snapshot.size();

    auto median = [](auto& v) {
      std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
      return v[v.size() / 2];
    };

    std::vector<std::uint16_t> regs;
    std::vector<std::uint32_t> ssmem;
    std::vector<std::uint32_t> dsmem;
    regs.reserve(snapshot.size());
    ssmem.reserve(snapshot.size());
    dsmem.reserve(snapshot.size());
    std::uint16_t regsMax = 0;
    for (const auto& r : snapshot) {
      regs.push_back(r.registersPerThread);
      ssmem.push_back(r.staticSmemBytes);
      dsmem.push_back(r.dynamicSmemBytes);
      if (r.registersPerThread > regsMax)
        regsMax = r.registersPerThread;
    }
    stats_.registersMedian = median(regs);
    stats_.registersMax = regsMax;
    stats_.staticSmemBytes = median(ssmem);
    stats_.dynamicSmemBytes = median(dsmem);
    stats_.firstKernelName = std::move(firstKernelName);
  }

  // The detach, also after a window that ended collection, so that CUPTI
  // stays attached to no later launch; none after unfinished work or a
  // failed flush (the header's stop()). A refusal ends collection; the
  // records are already read.
  if (UNFINISHED.empty() && FLUSHED == CUPTI_SUCCESS) {
    const std::string NOT_DETACHED = detach();
    if (!NOT_DETACHED.empty() && available_) {
      available_ = false;
      impl_->unavailableReason = NOT_DETACHED;
    }
  }
#endif

  running_ = false;
}

void CuptiCollector::reset() {
#if VERNIER_HAS_CUPTI
  {
    std::lock_guard<std::mutex> guard(aggregator().mtx);
    aggregator().clearWindow();
  }
#endif
  stats_ = {};
  impl_->windowProblem.clear();
  impl_->unifiedMemory.reset();
  impl_->unifiedMemoryRefusal.clear();
}

} // namespace bench
} // namespace vernier
