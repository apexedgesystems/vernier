#ifndef VERNIER_BENCH_UTST_FAKE_CUPTI_H
#define VERNIER_BENCH_UTST_FAKE_CUPTI_H
/**
 * @file cupti.h
 * @brief A counting stand-in for the CUPTI Activity API calls CuptiCollector.cu makes.
 *
 * Only for TestBenchCuptiDecision: it lets the real CuptiCollector.cu be
 * compiled and run on a machine without CUPTI. It counts every call that
 * registers with, drives or detaches CUPTI, logs them in order, so a test can
 * show what a decision did, and answers each call with the result a test
 * sets. A flush delivers the kernel records (of the kernel kind last switched
 * on), the unified-memory counter records and the dropped-record count a test
 * sets, through the buffer callbacks the collector registered, as CUPTI does;
 * dropped records can also be left to reach no buffer, as when CUPTI had none
 * to hand over. A walk of a buffer's records ends at the buffer's end, or with
 * the error a test sets after the records it lets through. A failed flush can
 * keep the buffer it filled, which the next flush or the detach then hands
 * over late. A detach (cuptiFinalize) CUPTI accepts forgets the registered
 * callbacks (CUPTI's destroys every resource it holds for the process,
 * cupti_activity.h): a later window gets records only through callbacks it
 * registers again, and a flush with no callbacks registered counts its
 * records as dropped, as CUPTI 13.1 does for a window that did not register
 * again. Any CUPTI call attaches CUPTI to the process, so every call
 * other than a registration made while CUPTI is not attached (before any
 * call, or after an accepted detach) is counted: each attaches CUPTI outside
 * a window. The CUDA runtime calls the collector makes around a detach (the
 * device current asked for and made current, the synchronize, and the
 * reading of the error a failed call leaves) are cuda_runtime.h's, beside
 * this file: a switch and the last two join this call log, and their
 * behaviour, the current device and the error waiting for cudaGetLastError()
 * are kept here.
 *
 * Checked against CUPTI 13.1 (CUPTI_API_VERSION 130100, CUDA 13.1, driver
 * 580.178.04, an RTX 5000 Ada laptop GPU): each result below has CUPTI's value
 * and the name cuptiGetResultString gives it, and a value CUPTI has no name for
 * (50, for one; it names 42) is answered with CUPTI_ERROR_INVALID_PARAMETER and
 * the text "<unknown>"; a walk past a buffer's last record answers
 * CUPTI_ERROR_MAX_LIMIT_REACHED; the unified-memory counter kind switched on
 * with no configuration CUPTI accepted answers CUPTI_ERROR_NOT_READY. A refused
 * configuration, CUPTI_ERROR_UM_PROFILING_NOT_SUPPORTED, is the Jetson AGX
 * Thor's answer (CUPTI 13.0, CUPTI_API_VERSION 130001). The records a flush
 * delivers and the dropped count follow cupti_activity.h.
 */

#include <stddef.h>
#include <stdint.h>

#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CUPTIAPI

/// The API version of CUDA 12.0's CUPTI, the first to declare
/// CUpti_ActivityKernel9, whose shape the stand-in's record imitates.
#define CUPTI_API_VERSION 19

/* ----------------------------- Types ----------------------------- */

/// The values of CUPTI 13.1's cupti_result.h.
using CUptiResult = int;
constexpr CUptiResult CUPTI_SUCCESS = 0;
constexpr CUptiResult CUPTI_ERROR_INVALID_PARAMETER = 1;  ///< Also the answer to an unnamed value
constexpr CUptiResult CUPTI_ERROR_MAX_LIMIT_REACHED = 12; ///< No further record in a buffer
constexpr CUptiResult CUPTI_ERROR_NOT_READY = 13; ///< The kind, after a refused configuration
constexpr CUptiResult CUPTI_ERROR_NOT_COMPATIBLE = 14;
constexpr CUptiResult CUPTI_ERROR_INVALID_KIND = 21; ///< An incomplete or invalid record
constexpr CUptiResult CUPTI_ERROR_UM_PROFILING_NOT_SUPPORTED = 28; ///< The Thor's answer
constexpr CUptiResult CUPTI_ERROR_UNKNOWN = 999;
using CUcontext = void*;

enum CUpti_ActivityKind {
  CUPTI_ACTIVITY_KIND_KERNEL = 3,
  CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL = 10,
  CUPTI_ACTIVITY_KIND_UNIFIED_MEMORY_COUNTER = 25,
};

struct CUpti_Activity {
  CUpti_ActivityKind kind;
};

struct CUpti_ActivityKernel9 {
  CUpti_ActivityKind kind;
  uint16_t registersPerThread;
  int32_t staticSharedMemory;
  int32_t dynamicSharedMemory;
  const char* name;
};

enum CUpti_ActivityUnifiedMemoryCounterScope {
  CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_SCOPE_UNKNOWN = 0,
  CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_SCOPE_PROCESS_SINGLE_DEVICE = 1,
  CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_SCOPE_PROCESS_ALL_DEVICES = 2,
};

enum CUpti_ActivityUnifiedMemoryCounterKind {
  CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_UNKNOWN = 0,
  CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_BYTES_TRANSFER_HTOD = 1,
  CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_BYTES_TRANSFER_DTOH = 2,
  CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_CPU_PAGE_FAULT_COUNT = 3,
  CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_GPU_PAGE_FAULT = 4,
  CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_THRASHING = 5,
  CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_THROTTLING = 6,
  CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_REMOTE_MAP = 7,
  CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_BYTES_TRANSFER_DTOD = 8,
};

struct CUpti_ActivityUnifiedMemoryCounterConfig {
  CUpti_ActivityUnifiedMemoryCounterScope scope;
  CUpti_ActivityUnifiedMemoryCounterKind kind;
  uint32_t deviceId;
  uint32_t enable;
};

/// The layout of CUPTI's own record of this name (64 bytes).
struct CUpti_ActivityUnifiedMemoryCounter2 {
  CUpti_ActivityKind kind;
  CUpti_ActivityUnifiedMemoryCounterKind counterKind;
  uint64_t value;
  uint64_t start;
  uint64_t end;
  uint64_t address;
  uint32_t srcId;
  uint32_t dstId;
  uint32_t streamId;
  uint32_t processId;
  uint32_t flags;
  uint32_t pad;
};

using CUpti_BuffersCallbackRequestFunc = void (*)(uint8_t**, size_t*, size_t*);
using CUpti_BuffersCallbackCompleteFunc = void (*)(CUcontext, uint32_t, uint8_t*, size_t, size_t);

/* ----------------------------- Counting and Behaviour ----------------------------- */

namespace fake_cupti {

/** @brief The calls made so far. */
struct Calls {
  int registrations = 0; ///< cuptiActivityRegisterCallbacks
  int finalizes = 0;     ///< cuptiFinalize
  int enables = 0;       ///< cuptiActivityEnable
  int flushes = 0;       ///< cuptiActivityFlushAll
  int configures = 0;    ///< cuptiActivityConfigureUnifiedMemoryCounter
  /// Calls other than a registration made while CUPTI was not attached: each
  /// attached CUPTI to the process outside a window.
  int detachedCalls = 0;
  std::vector<CUpti_ActivityKind> enabled;  ///< Kinds asked of cuptiActivityEnable, in order
  std::vector<CUpti_ActivityKind> disabled; ///< Kinds asked of cuptiActivityDisable, in order
  std::vector<CUpti_ActivityUnifiedMemoryCounterConfig> configuration; ///< The last one asked for
  std::vector<CUptiResult> walkEnds; ///< cuptiActivityGetNextRecord answers with no record
  /// "register", "enable 10", "configure", "device 1", "synchronize", "last
  /// error", "flush", "disable 25", "finalize", ...
  std::vector<std::string> log;
};

/** @brief What one delivered kernel record holds of what the collector reads. */
struct KernelRecordSpec {
  uint16_t registersPerThread = 0;
  int32_t staticSharedMemory = 0;
  int32_t dynamicSharedMemory = 0;
  const char* name = "fakeKernel"; ///< Must outlive the flush: the record points at it
};

/** @brief How the stand-in answers; every call succeeds and delivers nothing by default. */
struct Behaviour {
  CUptiResult registerResult = CUPTI_SUCCESS;     ///< cuptiActivityRegisterCallbacks
  CUptiResult finalizeResult = CUPTI_SUCCESS;     ///< cuptiFinalize
  CUptiResult enableResult = CUPTI_SUCCESS;       ///< cuptiActivityEnable, the kernel kinds
  CUptiResult flushResult = CUPTI_SUCCESS;        ///< cuptiActivityFlushAll
  CUptiResult disableResult = CUPTI_SUCCESS;      ///< cuptiActivityDisable, the kernel kinds
  CUptiResult droppedCountResult = CUPTI_SUCCESS; ///< cuptiActivityGetNumDroppedRecords
  CUptiResult configureResult = CUPTI_SUCCESS;    ///< cuptiActivityConfigureUnifiedMemoryCounter
  CUptiResult unifiedMemoryEnableResult = CUPTI_SUCCESS;  ///< ...Enable, the unified-memory kind
  CUptiResult unifiedMemoryDisableResult = CUPTI_SUCCESS; ///< ...Disable, the unified-memory kind
  /// cudaDeviceSynchronize, cudaSetDevice and cudaGetDevice (cuda_runtime.h's
  /// stand-ins): cudaError_t values, cudaSuccess (0) by default.
  int synchronizeResult = 0;
  int setDeviceResult = 0;
  int getDeviceResult = 0;
  /// The one device whose synchronize answers synchronizeResult and whose
  /// switch answers setDeviceResult; -1: every device's.
  int failingDevice = -1;
  /// Kernel records one flush delivers, in this order, each with its own
  /// registers, shared memory and name, whether or not a kernel kind is on:
  /// the collector must read them only in a window that switched one on.
  std::vector<KernelRecordSpec> kernelRecords;
  /// Unified-memory records one flush delivers after the kernel records,
  /// whether or not their kind is on: the collector must read only its own.
  std::vector<CUpti_ActivityUnifiedMemoryCounter2> unifiedMemoryRecords;
  size_t droppedPerFlush = 0;                   ///< Records one flush reports as dropped
  bool dropsReachABuffer = true;                ///< false: dropped records come with no buffer
  CUptiResult nextRecordResult = CUPTI_SUCCESS; ///< A walk's error after readableRecords, if set
  size_t readableRecords = 0;                   ///< Records a walk hands over before that error
  /// A failed flush keeps the buffer it filled instead of handing it over, as
  /// CUPTI holding a buffer it could not deliver would; the next flush hands
  /// it over first, or the detach does.
  bool failedFlushHoldsItsBuffer = false;
};

/** @brief A buffer a failed flush kept, with where each of its records starts. */
struct HeldBuffer {
  uint8_t* buffer = nullptr;
  size_t size = 0;
  size_t valid = 0;
  std::vector<size_t> offsets;
};

/** @brief The buffer callbacks the collector registered. */
struct Callbacks {
  CUpti_BuffersCallbackRequestFunc requested = nullptr;
  CUpti_BuffersCallbackCompleteFunc completed = nullptr;
};

/** @brief The one call count of the process. */
inline Calls& calls() {
  static Calls c;
  return c;
}

/** @brief The one behaviour of the process; a test sets it and resets it. */
inline Behaviour& behaviour() {
  static Behaviour b;
  return b;
}

/** @brief The registered callbacks. */
inline Callbacks& callbacks() {
  static Callbacks c;
  return c;
}

/** @brief CUPTI's count of dropped records, which a flush raises and a read resets. */
inline size_t& pendingDropped() {
  static size_t n = 0;
  return n;
}

/** @brief Where each record of the buffer being walked starts, in order. */
inline std::vector<size_t>& recordOffsets() {
  static std::vector<size_t> offsets;
  return offsets;
}

/**
 * @brief The kind a flush's kernel records carry: the kernel kind last
 *        switched on, as CUPTI records the kind that is on.
 */
inline CUpti_ActivityKind& kernelRecordKind() {
  static CUpti_ActivityKind kind = CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL;
  return kind;
}

/** @brief The buffer a failed flush kept (failedFlushHoldsItsBuffer), if any. */
inline HeldBuffer& heldBuffer() {
  static HeldBuffer held;
  return held;
}

/** @brief Whether CUPTI is attached: after any call, until a detach CUPTI accepts. */
inline bool& attached() {
  static bool on = false;
  return on;
}

/**
 * @brief The error a failed CUDA runtime call left waiting for
 *        cudaGetLastError() (cuda_runtime.h's stand-in), as the runtime keeps
 *        one for the calling thread: a cudaError_t value, cudaSuccess (0) when
 *        none waits.
 */
inline int& waitingCudaError() {
  static int error = 0;
  return error;
}

/** @brief The device current in the calling thread (cuda_runtime.h's stand-in): 0 until set. */
inline int& currentDevice() {
  static int device = 0;
  return device;
}

/**
 * @brief Notes one call: counted in detachedCalls when it is not a
 *        registration and CUPTI is not attached; CUPTI is attached after it.
 */
inline void noteCall(bool registration = false) {
  if (!registration && !attached()) {
    ++calls().detachedCalls;
  }
  attached() = true;
}

/**
 * @brief Hands the buffer a failed flush kept to the registered completion
 *        callback, as CUPTI delivering it late would; nothing when none is
 *        held. The callback owns it from here.
 */
inline void handOverHeldBuffer() {
  HeldBuffer held = heldBuffer();
  if (held.buffer == nullptr || callbacks().completed == nullptr) {
    return;
  }
  heldBuffer() = {};
  recordOffsets() = held.offsets;
  callbacks().completed(nullptr, 0, held.buffer, held.size, held.valid);
}

/**
 * @brief No call counted, the default behaviour, no callbacks, nothing dropped
 *        or held, CUPTI not attached, device 0 current and no CUDA error
 *        waiting.
 */
inline void reset() {
  calls() = {};
  behaviour() = {};
  callbacks() = {};
  pendingDropped() = 0;
  recordOffsets().clear();
  kernelRecordKind() = CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL;
  std::free(heldBuffer().buffer);
  heldBuffer() = {};
  attached() = false;
  currentDevice() = 0;
  waitingCudaError() = 0;
}

/** @brief A unified-memory record of @p kind with @p value, from @p start to @p end ns. */
inline CUpti_ActivityUnifiedMemoryCounter2
unifiedMemoryRecord(CUpti_ActivityUnifiedMemoryCounterKind kind, uint64_t value, uint64_t start = 0,
                    uint64_t end = 0) {
  CUpti_ActivityUnifiedMemoryCounter2 record{};
  record.kind = CUPTI_ACTIVITY_KIND_UNIFIED_MEMORY_COUNTER;
  record.counterKind = kind;
  record.value = value;
  record.start = start;
  record.end = end;
  return record;
}

} // namespace fake_cupti

/* ----------------------------- API calls ----------------------------- */

inline CUptiResult cuptiActivityRegisterCallbacks(CUpti_BuffersCallbackRequestFunc requested,
                                                  CUpti_BuffersCallbackCompleteFunc completed) {
  fake_cupti::noteCall(/*registration=*/true);
  ++fake_cupti::calls().registrations;
  fake_cupti::calls().log.push_back("register");
  if (fake_cupti::behaviour().registerResult == CUPTI_SUCCESS) {
    fake_cupti::callbacks() = {requested, completed};
  }
  return fake_cupti::behaviour().registerResult;
}
/**
 * @brief The detach: answers with its result. Accepted, it first hands over a
 *        buffer an earlier failed flush kept, as a CUPTI delivering what it
 *        still holds would, then forgets the callbacks and leaves CUPTI
 *        detached; refused, it changes nothing.
 */
inline CUptiResult cuptiFinalize() {
  fake_cupti::noteCall();
  ++fake_cupti::calls().finalizes;
  fake_cupti::calls().log.push_back("finalize");
  if (fake_cupti::behaviour().finalizeResult != CUPTI_SUCCESS) {
    return fake_cupti::behaviour().finalizeResult;
  }
  fake_cupti::handOverHeldBuffer();
  fake_cupti::callbacks() = {};
  fake_cupti::attached() = false;
  return CUPTI_SUCCESS;
}
inline CUptiResult cuptiActivityEnable(CUpti_ActivityKind kind) {
  fake_cupti::noteCall();
  ++fake_cupti::calls().enables;
  fake_cupti::calls().enabled.push_back(kind);
  fake_cupti::calls().log.push_back("enable " + std::to_string(static_cast<int>(kind)));
  if (kind == CUPTI_ACTIVITY_KIND_KERNEL || kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
    fake_cupti::kernelRecordKind() = kind;
  }
  return kind == CUPTI_ACTIVITY_KIND_UNIFIED_MEMORY_COUNTER
             ? fake_cupti::behaviour().unifiedMemoryEnableResult
             : fake_cupti::behaviour().enableResult;
}
inline CUptiResult cuptiActivityDisable(CUpti_ActivityKind kind) {
  fake_cupti::noteCall();
  fake_cupti::calls().disabled.push_back(kind);
  fake_cupti::calls().log.push_back("disable " + std::to_string(static_cast<int>(kind)));
  return kind == CUPTI_ACTIVITY_KIND_UNIFIED_MEMORY_COUNTER
             ? fake_cupti::behaviour().unifiedMemoryDisableResult
             : fake_cupti::behaviour().disableResult;
}
inline CUptiResult
cuptiActivityConfigureUnifiedMemoryCounter(CUpti_ActivityUnifiedMemoryCounterConfig* config,
                                           uint32_t count) {
  fake_cupti::noteCall();
  ++fake_cupti::calls().configures;
  fake_cupti::calls().configuration.assign(config, config + count);
  fake_cupti::calls().log.push_back("configure");
  return fake_cupti::behaviour().configureResult;
}
/**
 * @brief Hands over a buffer an earlier failed flush kept, then delivers the
 *        behaviour's records in one buffer (the kernel records, then the
 *        unified-memory ones, each at its own size) and counts its dropped
 *        records, then answers with its flush result. A failed flush has still
 *        handed over what it delivered, unless failedFlushHoldsItsBuffer keeps
 *        that buffer back. With no callbacks registered the records are
 *        dropped and counted instead.
 */
inline CUptiResult cuptiActivityFlushAll(uint32_t) {
  fake_cupti::noteCall();
  ++fake_cupti::calls().flushes;
  fake_cupti::calls().log.push_back("flush");
  fake_cupti::handOverHeldBuffer();
  const fake_cupti::Behaviour& b = fake_cupti::behaviour();
  if (b.dropsReachABuffer) {
    fake_cupti::pendingDropped() += b.droppedPerFlush;
  }
  const fake_cupti::Callbacks& cb = fake_cupti::callbacks();
  const bool BUFFER = !b.kernelRecords.empty() || !b.unifiedMemoryRecords.empty() ||
                      (b.droppedPerFlush > 0 && b.dropsReachABuffer);
  if (BUFFER && cb.requested != nullptr && cb.completed != nullptr) {
    uint8_t* buffer = nullptr;
    size_t size = 0;
    size_t maxRecords = 0;
    cb.requested(&buffer, &size, &maxRecords);
    size_t valid = 0;
    std::vector<size_t>& offsets = fake_cupti::recordOffsets();
    offsets.clear();
    const auto PUT = [&](const void* record, size_t bytes) {
      if (buffer == nullptr || valid + bytes > size) {
        return;
      }
      std::memcpy(buffer + valid, record, bytes);
      offsets.push_back(valid);
      valid += bytes;
    };
    for (const fake_cupti::KernelRecordSpec& spec : b.kernelRecords) {
      CUpti_ActivityKernel9 record{};
      record.kind = fake_cupti::kernelRecordKind();
      record.registersPerThread = spec.registersPerThread;
      record.staticSharedMemory = spec.staticSharedMemory;
      record.dynamicSharedMemory = spec.dynamicSharedMemory;
      record.name = spec.name;
      PUT(&record, sizeof(record));
    }
    for (const CUpti_ActivityUnifiedMemoryCounter2& record : b.unifiedMemoryRecords) {
      PUT(&record, sizeof(record));
    }
    if (b.flushResult != CUPTI_SUCCESS && b.failedFlushHoldsItsBuffer) {
      fake_cupti::heldBuffer() = {buffer, size, valid, offsets};
    } else {
      cb.completed(nullptr, 0, buffer, size, valid);
    }
  } else if (cb.requested == nullptr || cb.completed == nullptr) {
    // No callbacks to ask for a buffer: CUPTI drops the records, and counts them.
    fake_cupti::pendingDropped() += b.kernelRecords.size() + b.unifiedMemoryRecords.size();
  }
  if (!b.dropsReachABuffer) {
    fake_cupti::pendingDropped() += b.droppedPerFlush;
  }
  return b.flushResult;
}
/**
 * @brief Walks the records a flush wrote: the first when @p record is null, then
 *        each next, and CUPTI_ERROR_MAX_LIMIT_REACHED past the last. With a
 *        nextRecordResult set, the walk answers it instead, with no record, once
 *        it has handed over readableRecords records. Each answer without a
 *        record is counted.
 */
inline CUptiResult cuptiActivityGetNextRecord(uint8_t* buffer, size_t validSize,
                                              CUpti_Activity** record) {
  fake_cupti::noteCall();
  const fake_cupti::Behaviour& b = fake_cupti::behaviour();
  const std::vector<size_t>& offsets = fake_cupti::recordOffsets();
  size_t next = 0;
  if (*record != nullptr) {
    const size_t AT = static_cast<size_t>(reinterpret_cast<uint8_t*>(*record) - buffer);
    while (next < offsets.size() && offsets[next] <= AT) {
      ++next;
    }
  }
  CUptiResult answer = CUPTI_SUCCESS;
  if (b.nextRecordResult != CUPTI_SUCCESS && next >= b.readableRecords) {
    answer = b.nextRecordResult;
  } else if (buffer == nullptr || next >= offsets.size() || offsets[next] >= validSize) {
    answer = CUPTI_ERROR_MAX_LIMIT_REACHED;
  }
  if (answer != CUPTI_SUCCESS) {
    *record = nullptr;
    fake_cupti::calls().walkEnds.push_back(answer);
    return answer;
  }
  *record = reinterpret_cast<CUpti_Activity*>(buffer + offsets[next]);
  return CUPTI_SUCCESS;
}
/** @brief Reports the dropped count and resets it, as CUPTI does, unless told to fail. */
inline CUptiResult cuptiActivityGetNumDroppedRecords(CUcontext, uint32_t, size_t* dropped) {
  fake_cupti::noteCall();
  if (fake_cupti::behaviour().droppedCountResult != CUPTI_SUCCESS) {
    return fake_cupti::behaviour().droppedCountResult;
  }
  *dropped = fake_cupti::pendingDropped();
  fake_cupti::pendingDropped() = 0;
  return CUPTI_SUCCESS;
}
/**
 * @brief Each result above by the name CUPTI 13.1 gives it. Any other value is
 *        answered as CUPTI 13.1 answers a value it has no name for:
 *        CUPTI_ERROR_INVALID_PARAMETER, with the text "<unknown>".
 */
inline CUptiResult cuptiGetResultString(CUptiResult result, const char** text) {
  fake_cupti::noteCall();
  switch (result) {
  case CUPTI_SUCCESS:
    *text = "CUPTI_SUCCESS";
    return CUPTI_SUCCESS;
  case CUPTI_ERROR_INVALID_PARAMETER:
    *text = "CUPTI_ERROR_INVALID_PARAMETER";
    return CUPTI_SUCCESS;
  case CUPTI_ERROR_MAX_LIMIT_REACHED:
    *text = "CUPTI_ERROR_MAX_LIMIT_REACHED";
    return CUPTI_SUCCESS;
  case CUPTI_ERROR_NOT_COMPATIBLE:
    *text = "CUPTI_ERROR_NOT_COMPATIBLE";
    return CUPTI_SUCCESS;
  case CUPTI_ERROR_INVALID_KIND:
    *text = "CUPTI_ERROR_INVALID_KIND";
    return CUPTI_SUCCESS;
  case CUPTI_ERROR_UM_PROFILING_NOT_SUPPORTED:
    *text = "CUPTI_ERROR_UM_PROFILING_NOT_SUPPORTED";
    return CUPTI_SUCCESS;
  case CUPTI_ERROR_NOT_READY:
    *text = "CUPTI_ERROR_NOT_READY";
    return CUPTI_SUCCESS;
  case CUPTI_ERROR_UNKNOWN:
    *text = "CUPTI_ERROR_UNKNOWN";
    return CUPTI_SUCCESS;
  default:
    *text = "<unknown>";
    return CUPTI_ERROR_INVALID_PARAMETER;
  }
}

#endif // VERNIER_BENCH_UTST_FAKE_CUPTI_H
