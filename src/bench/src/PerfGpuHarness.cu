/**
 * @file PerfGpuHarness.cu
 * @brief Implementation of GPU performance test harness with multi-GPU support.
 */

#include "src/bench/inc/PerfGpuHarness.hpp"
#include "src/bench/inc/PerfGpuConfig.hpp"
#include "src/bench/inc/PerfGpuStats.hpp"
#include "src/bench/inc/PerfGpuTestMacros.hpp"
#include "src/bench/inc/PerfRegistry.hpp"
#include "src/bench/inc/ProfilerEnv.hpp"
#include "src/bench/inc/ProfilerReadiness.hpp"
#include "src/bench/inc/ProfilerRegistry.hpp"
#include "src/bench/src/GpuLimits.hpp"
#include "src/bench/src/NvmlTelemetry.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <cstdio>
#include <thread>
#include <utility>

namespace vernier {
namespace bench {

// ============================================================================
// CUDA error checking
// ============================================================================
// A failed call of the harness's own throws, and its error is read back from
// cudaGetLastError(), so the case's next measurement is not refused for it
// (requireNoErrorWaiting()).
// ============================================================================

#define CUDA_CHECK(call)                                                                           \
  do {                                                                                             \
    cudaError_t err = call;                                                                        \
    if (err != cudaSuccess) {                                                                      \
      static_cast<void>(cudaGetLastError());                                                       \
      std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,                        \
                   cudaGetErrorString(err));                                                       \
      throw std::runtime_error(cudaGetErrorString(err));                                           \
    }                                                                                              \
  } while (0)

namespace {

/**
 * @brief Throws std::runtime_error naming @p test, @p what failed and the
 *        runtime's error, unless @p answer is cudaSuccess.
 */
void requireSuccess(cudaError_t answer, const std::string& test, const std::string& what) {
  if (answer != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    throw std::runtime_error(test + ": " + what + ": " + cudaGetErrorName(answer) + " (" +
                             cudaGetErrorString(answer) + ")");
  }
}

} // namespace

// ============================================================================
// Refused launches
// ============================================================================
// The runtime reports a launch it refuses (a block larger than the device
// allows, more shared memory than it has, a stream of another device) only
// through cudaGetLastError(): nothing runs, and the event pair around the
// launches times its own round trip. Each batch of launches is checked before
// anything is published, and a measurement does not start while an earlier
// call's error waits there, since the check could not tell the two apart.
// ============================================================================

namespace {

/**
 * @brief Throws std::runtime_error naming @p test and @p leg when the runtime
 *        refused a launch of that leg. Reading the error clears it, so the
 *        caller's next check does not report it again.
 */
void requireLaunchesAccepted(const std::string& test, const std::string& leg) {
  const cudaError_t ERR = cudaGetLastError();
  if (ERR != cudaSuccess) {
    throw std::runtime_error(test + ": the CUDA runtime refused a launch in " + leg + ": " +
                             cudaGetErrorName(ERR) + " (" + cudaGetErrorString(ERR) + ")");
  }
}

/**
 * @brief Throws std::runtime_error naming @p test when an earlier CUDA call
 *        left an error waiting in cudaGetLastError(); the error stays there
 *        for whoever made that call.
 */
void requireNoErrorWaiting(const std::string& test, const std::string& what) {
  const cudaError_t ERR = cudaPeekAtLastError();
  if (ERR != cudaSuccess) {
    throw std::runtime_error(test + ": " + what + " did not start: an earlier CUDA call left " +
                             cudaGetErrorName(ERR) + " (" + cudaGetErrorString(ERR) +
                             ") waiting in cudaGetLastError()");
  }
}

} // namespace

// ============================================================================
// Occupancy calculation helper
// ============================================================================
// The harness's occupancy estimate, not a measurement: the warps the launch
// shape can keep resident on an SM, over the SM's maximum warps. A block takes
// whole warps, so its threads are rounded up to a warp; the SM's warps, its
// block limit and the dynamic shared memory the launch configuration declares
// each bound the resident blocks. That memory is taken in 128-byte units, with
// the runtime's reservedSharedMemPerBlock more for each block, as the
// runtime's own calculator counts it. The bound that gives the fewest blocks
// is the limiting factor, the first of the warps, the block limit and the
// shared memory on a tie. Registers and static shared memory are not counted.
// Nsight Compute measures the occupancy a kernel achieves. The shape is the
// test's word, not the launch's: one no launch can have, with a dimension of 0
// or a block of more threads than an int holds, gives no estimate, and the
// metrics stay as they are without a launch configuration.
// ============================================================================

namespace {

/// The unit an SM gives a block's dynamic shared memory in; no cudaDeviceProp
/// field holds it.
constexpr size_t SHARED_MEMORY_UNIT = 128;

/**
 * @brief The product of @p shape's dimensions: 0 when one is 0, INT_MAX + 1
 *        when an int does not hold it. Two dimensions' product fits in 64
 *        bits, and so does the third times at most INT_MAX + 1.
 */
unsigned long long volumeOf(dim3 shape) {
  constexpr unsigned long long TOO_MANY = std::numeric_limits<int>::max() + 1ULL;
  const unsigned long long AREA = static_cast<unsigned long long>(shape.x) * shape.y;
  return std::min(std::min(AREA, TOO_MANY) * shape.z, TOO_MANY);
}

void calculateOccupancy(OccupancyMetrics& occ, dim3 grid, dim3 block, size_t sharedMemBytes,
                        const cudaDeviceProp& prop) {
  constexpr unsigned long long INT_HOLDS = std::numeric_limits<int>::max();
  const unsigned long long THREADS = volumeOf(block);
  const unsigned long long BLOCKS = volumeOf(grid);
  if (THREADS == 0 || THREADS > INT_HOLDS || BLOCKS == 0) {
    return;
  }
  occ.blockSize = static_cast<int>(THREADS);
  occ.gridSize = static_cast<int>(std::min(BLOCKS, INT_HOLDS));
  occ.maxWarpsPerSM = prop.maxThreadsPerMultiProcessor / 32;

  const int WARPS_PER_BLOCK = static_cast<int>((THREADS + 31) / 32);
  int blocksPerSM = occ.maxWarpsPerSM / WARPS_PER_BLOCK;
  occ.limitingFactor = OccupancyMetrics::LimitingFactor::Warps;

  const int MAX_BLOCKS_PER_SM = prop.maxBlocksPerMultiProcessor;
  if (blocksPerSM > MAX_BLOCKS_PER_SM) {
    blocksPerSM = MAX_BLOCKS_PER_SM;
    occ.limitingFactor = OccupancyMetrics::LimitingFactor::BlockSize;
  }

  if (sharedMemBytes > 0) {
    // One byte above the SM's memory already leaves room for no block, and
    // rounding it up cannot wrap.
    const size_t DECLARED = std::min(sharedMemBytes, prop.sharedMemPerMultiprocessor + 1);
    const size_t PER_BLOCK =
        (DECLARED + SHARED_MEMORY_UNIT - 1) / SHARED_MEMORY_UNIT * SHARED_MEMORY_UNIT +
        prop.reservedSharedMemPerBlock;
    const int SHARED_MEMORY_BLOCKS_PER_SM =
        static_cast<int>(prop.sharedMemPerMultiprocessor / PER_BLOCK);
    if (blocksPerSM > SHARED_MEMORY_BLOCKS_PER_SM) {
      blocksPerSM = SHARED_MEMORY_BLOCKS_PER_SM;
      occ.limitingFactor = OccupancyMetrics::LimitingFactor::SharedMemory;
    }
  }

  occ.activeWarpsPerSM = WARPS_PER_BLOCK * blocksPerSM;
  occ.achievedOccupancy =
      static_cast<double>(occ.activeWarpsPerSM) / static_cast<double>(occ.maxWarpsPerSM);
}

} // namespace

// ============================================================================
// Suite-wide CPU baseline
// ============================================================================
// A GoogleTest suite runs each of its cases in a PerfGpuCase of its own, so a
// baseline measured in one case is out of reach of the next unless it is kept
// beside the case objects. The rule: a GPU case is compared against the
// baseline its own case measured; without one it is compared against its
// suite's baseline only while exactly one case of that suite has recorded one.
// Once a second case records a different baseline there is no answer to "which
// one", so a GPU case without its own baseline reports no speedup and the
// suite is named once on stderr. Keying by suite keeps two suites in one
// binary from reading each other's baseline.
// ============================================================================

namespace {

/** @brief "Suite.Case" -> "Suite". */
std::string suiteOf(const std::string& testName) {
  const auto DOT = testName.find('.');
  return (DOT == std::string::npos) ? testName : testName.substr(0, DOT);
}

/** @brief What one suite recorded as its CPU baseline. */
struct SuiteBaseline {
  std::string recordedBy; ///< Full name of the case that recorded the median
  double medianUs = 0.0;  ///< Baseline median (us per call)
  bool ambiguous = false; ///< A second case recorded one: no shared answer
  bool reported = false;  ///< The ambiguity has been named on stderr
};

std::mutex& baselineMutex() {
  static std::mutex mu;
  return mu;
}

std::map<std::string, SuiteBaseline>& baselineTable() {
  static std::map<std::string, SuiteBaseline> table;
  return table;
}

/**
 * @brief Record @p medianUs as the CPU baseline of @p testName's suite.
 *
 * A case that measures a baseline twice (a repeated run) keeps one entry; a
 * second, different case of the same suite makes the shared value ambiguous.
 */
void recordSuiteBaseline(const std::string& testName, double medianUs) {
  if (medianUs <= 0.0) {
    return;
  }
  const std::lock_guard<std::mutex> LOCK(baselineMutex());
  SuiteBaseline& entry = baselineTable()[suiteOf(testName)];
  if (entry.medianUs > 0.0 && entry.recordedBy != testName) {
    entry.ambiguous = true;
    return;
  }
  entry.recordedBy = testName;
  entry.medianUs = medianUs;
}

/**
 * @brief The baseline @p testName's suite shares, for a case with none of its own.
 * @return Median microseconds per call, 0.0 when the suite has no baseline or
 *         more than one case recorded one.
 */
double sharedSuiteBaselineUs(const std::string& testName) {
  const std::string SUITE = suiteOf(testName);
  const std::lock_guard<std::mutex> LOCK(baselineMutex());
  const auto IT = baselineTable().find(SUITE);
  if (IT == baselineTable().end()) {
    return 0.0;
  }
  if (IT->second.ambiguous) {
    if (!IT->second.reported) {
      IT->second.reported = true;
      std::fprintf(stderr,
                   "[gpu] suite %s measures a CPU baseline in more than one test, so a GPU test "
                   "of that suite has no single baseline to be compared against and reports no "
                   "speedup. Call cpuBaseline() in the GPU test itself, or keep one baseline "
                   "test per suite.\n",
                   SUITE.c_str());
    }
    return 0.0;
  }
  return IT->second.medianUs;
}

} // namespace

// ============================================================================
// A GPU cell a run cannot measure is left empty, and the run says why. What
// holds for the whole run (the collector stood down for an Nsight session or
// VERNIER_DISABLE_CUPTI, this build has no CUPTI, a provider refused, the run
// asked for unified-memory counters CUPTI cannot record here, which also fails
// the run) is said once per process, at the first measurement it empties cells
// of; what went wrong in one measured window is said for that window, naming
// the test (for requested unified-memory counters, that also fails the run).
// ============================================================================

namespace {

/// The CSV columns filled from the CUPTI collector's stats.
constexpr const char* CUPTI_CELLS = "cuptiKernelLaunches, cuptiRegistersMedian, "
                                    "cuptiRegistersMax, cuptiStaticSmemBytes and "
                                    "cuptiDynamicSmemBytes";

/// Calls of the measured callable in the untimed batch the CUPTI cells come
/// from: the case's cycles, at most this many. A call in the batch takes its
/// kernel's time plus CUPTI's host time per launch, so the cap bounds what
/// the batch adds to a measurement of many cycles (GPU_GUIDE.md gives the
/// measured cost).
constexpr int CUPTI_BATCH_MAX_CALLS = 1000;

/** @brief Writes @p line and a newline to stderr, the first time this process asks for it. */
void stateOnce(const std::string& line) {
  static std::mutex mu;
  static std::set<std::string> stated;
  const std::lock_guard<std::mutex> LOCK(mu);
  if (stated.insert(line).second) {
    std::fprintf(stderr, "%s\n", line.c_str());
  }
}

/// The CSV columns filled from the unified-memory counters.
constexpr const char* UM_CELLS = "umPageFaults, umH2DMigrations, umD2HMigrations, "
                                 "umMigrationTimeUs and umThrashing";

/// How a run whose request for unified-memory counters cannot be met can pass.
constexpr const char* UM_REMEDY = "Run without --capture-um (or leave "
                                  "PerfGpuConfig::captureUnifiedMemory false); the timing and "
                                  "the CSV do not change.";

/// How a run whose window lost unified-memory records can pass.
constexpr const char* UM_WINDOW_REMEDY = "Run the test again, or without --capture-um.";

/** @brief CUDA device @p deviceId's name, for a message; its number when CUDA cannot say. */
std::string deviceName(int deviceId) {
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, deviceId) == cudaSuccess) {
    return prop.name;
  }
  static_cast<void>(cudaGetLastError()); // the failed query leaves no error behind
  return "CUDA device " + std::to_string(deviceId);
}

/** @brief The current CUDA device's number; @p otherwise when CUDA cannot say. */
int currentDevice(int otherwise) {
  int device = 0;
  if (cudaGetDevice(&device) == cudaSuccess) {
    return device;
  }
  static_cast<void>(cudaGetLastError());
  return otherwise;
}

/**
 * @brief Answers a request for unified-memory counters
 *        (PerfGpuConfig::captureUnifiedMemory) at a measurement whose window
 *        has started: a window that does not record them fails the request,
 *        as a profile that cannot collect does.
 * @param deviceId The device the measurement runs on, which the report names.
 * @return Whether the window records the counters.
 *
 * The window records them unless the collector is unavailable (its reason:
 * it stood down for an Nsight session or VERNIER_DISABLE_CUPTI, this build has
 * no CUPTI, CUPTI refused it) or CUPTI refused the counters
 * (CuptiCollector::unifiedMemoryRefusal(): a platform without them). The
 * profiler registry records the failure and reports it the first time
 * (ProfilerRegistry::reportFailure()); the measurement goes on with the um*
 * cells empty, and ProfilerRegistry::finishRun() gives a run whose tests pass
 * exit status 4.
 */
bool stateUnifiedMemoryRequest(const PerfGpuConfig& cfg, const CuptiCollector& cupti,
                               int deviceId) {
  if (!cfg.captureUnifiedMemory) {
    return false;
  }
  const std::string& WHY =
      cupti.isAvailable() ? cupti.unifiedMemoryRefusal() : cupti.unavailableReason();
  if (WHY.empty()) {
    return true;
  }
  ProfilerRegistry::instance().reportFailure(
      "capture-um", "",
      readinessResult(ReadinessCause::UNSUPPORTED,
                      deviceName(deviceId) + ": " + WHY + ": " + UM_CELLS + " stay empty",
                      UM_REMEDY));
  return false;
}

/**
 * @brief The five um* cells from a window's counters; all empty when it has
 *        none. umThrashing is 1 when CUPTI recorded thrashing in the window.
 */
void fillUnifiedMemoryCells(PerfRow& row, const std::optional<UnifiedMemoryProfile>& um) {
  if (!um.has_value()) {
    return;
  }
  row.umPageFaults = um->pageFaults;
  row.umH2DMigrations = um->h2dMigrations;
  row.umD2HMigrations = um->d2hMigrations;
  row.umMigrationTimeUs = um->migrationTimeUs;
  row.umThrashing = um->thrashingEvents > 0;
}

/**
 * @brief After a window that recorded the unified-memory counters: a window
 *        whose records are not complete, or that could not make its caller's
 *        device current again, fails the request for @p test, naming the
 *        problem, and its row's um* cells stay empty.
 */
void stateIncompleteUnifiedMemory(const CuptiCollector& cupti, const std::string& test) {
  if (cupti.unifiedMemory().has_value()) {
    return;
  }
  // The window's problem; should the collector name none, that it returned no counters.
  const std::string PROBLEM = cupti.windowProblem().empty()
                                  ? std::string("the collector returned no unified-memory counters")
                                  : cupti.windowProblem();
  ProfilerRegistry::instance().reportFailure(
      "capture-um", test,
      readinessResult(ReadinessCause::UNUSABLE,
                      PROBLEM + " in the measured window: " + UM_CELLS + " stay empty",
                      UM_WINDOW_REMEDY, ReadinessStage::COMPLETION));
}

} // namespace

// ============================================================================
// Device selection
// ============================================================================

namespace {

/** @brief Makes @p deviceId current again where nothing can be thrown: stderr says a refusal. */
void makeCurrentAgain(int deviceId) noexcept {
  const cudaError_t ANSWER = cudaSetDevice(deviceId);
  if (ANSWER != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    std::fprintf(stderr, "[gpu] device %d could not be made current again: %s (%s)\n", deviceId,
                 cudaGetErrorName(ANSWER), cudaGetErrorString(ANSWER));
  }
}

/**
 * @brief Keeps the caller's current device for a scope that runs on others:
 *        it is current again when the scope ends, by return or by exception.
 *
 * Making one throws std::runtime_error naming the test when the caller's
 * device cannot be read, before any device is changed, or the scope's device
 * cannot be made current. A measurement calls restore() before it publishes,
 * so a refused switch back ends it with no row; the scope's end, which cannot
 * throw, tries that switch again.
 */
class ScopedDevice {
public:
  /** @brief Keeps the caller's device and changes none: the scope switches as it needs. */
  explicit ScopedDevice(const std::string& test) : test_(test) {
    requireSuccess(cudaGetDevice(&caller_), test_, "the current device could not be read");
  }

  /** @brief Keeps the caller's device and makes @p deviceId current. */
  ScopedDevice(const std::string& test, int deviceId) : ScopedDevice(test) { enter(deviceId); }

  ~ScopedDevice() { makeCurrentAgain(caller_); }

  /** @brief Makes @p deviceId current; throws std::runtime_error when it cannot be. */
  void enter(int deviceId) {
    requireSuccess(cudaSetDevice(deviceId), test_,
                   "device " + std::to_string(deviceId) + " could not be made current");
  }

  /** @brief Makes the caller's device current; throws std::runtime_error when it cannot be. */
  void restore() {
    requireSuccess(cudaSetDevice(caller_), test_,
                   "device " + std::to_string(caller_) + " could not be made current again");
  }

  ScopedDevice(const ScopedDevice&) = delete;
  ScopedDevice& operator=(const ScopedDevice&) = delete;

private:
  const std::string& test_;
  int caller_ = -1;
};

/**
 * @brief Stops a CUPTI collector's window when the scope ends, by return or by
 *        exception (CuptiCollector::stop() says what a stop waits for);
 *        stopping a stopped or unavailable collector does nothing.
 */
class CuptiWindowCloser {
public:
  explicit CuptiWindowCloser(CuptiCollector& collector) : collector_(collector) {}

  ~CuptiWindowCloser() { collector_.stop(); }

  CuptiWindowCloser(const CuptiWindowCloser&) = delete;
  CuptiWindowCloser& operator=(const CuptiWindowCloser&) = delete;

private:
  CuptiCollector& collector_;
};

/**
 * @brief Makes a stream on the current device and owns it until release()
 *        hands it on: if the scope ends first, by exception included, the
 *        stream is destroyed with that device still current.
 */
class OwnedStream {
public:
  /**
   * @param highPriority Make it at the device's greatest stream priority.
   *        Either way it is a blocking stream: work on the legacy default
   *        stream is ordered with it, so a measured callable's launch or
   *        library call that lands there falls between its timing events.
   */
  explicit OwnedStream(bool highPriority) {
    if (highPriority) {
      int leastPriority, greatestPriority;
      CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&leastPriority, &greatestPriority));
      CUDA_CHECK(cudaStreamCreateWithPriority(&stream_, cudaStreamDefault, greatestPriority));
    } else {
      CUDA_CHECK(cudaStreamCreate(&stream_));
    }
  }

  ~OwnedStream() {
    if (stream_ != nullptr) {
      cudaStreamDestroy(stream_);
    }
  }

  OwnedStream(const OwnedStream&) = delete;
  OwnedStream& operator=(const OwnedStream&) = delete;

  /** @brief Hands the stream on: from here the caller destroys it. */
  [[nodiscard]] cudaStream_t release() noexcept { return std::exchange(stream_, nullptr); }

  /** @brief The stream, still owned here. */
  [[nodiscard]] cudaStream_t get() const noexcept { return stream_; }

private:
  cudaStream_t stream_ = nullptr;
};

/**
 * @brief Makes an event on the current device and owns it until release()
 *        hands it on: if the scope ends first, by exception included, the
 *        event is destroyed with that device still current.
 */
class OwnedEvent {
public:
  OwnedEvent() { CUDA_CHECK(cudaEventCreate(&event_)); }

  ~OwnedEvent() {
    if (event_ != nullptr) {
      cudaEventDestroy(event_);
    }
  }

  OwnedEvent(const OwnedEvent&) = delete;
  OwnedEvent& operator=(const OwnedEvent&) = delete;

  /** @brief Hands the event on: from here the caller destroys it. */
  [[nodiscard]] cudaEvent_t release() noexcept { return std::exchange(event_, nullptr); }

  /** @brief The event, still owned here. */
  [[nodiscard]] cudaEvent_t get() const noexcept { return event_; }

private:
  cudaEvent_t event_ = nullptr;
};

/**
 * @brief Allocates device memory on the current device and owns it: when the
 *        scope ends, by exception included, the memory is freed with that
 *        device still current.
 */
class OwnedDeviceMemory {
public:
  explicit OwnedDeviceMemory(size_t bytes) { CUDA_CHECK(cudaMalloc(&memory_, bytes)); }

  ~OwnedDeviceMemory() {
    if (memory_ != nullptr) {
      cudaFree(memory_);
    }
  }

  OwnedDeviceMemory(const OwnedDeviceMemory&) = delete;
  OwnedDeviceMemory& operator=(const OwnedDeviceMemory&) = delete;

  /** @brief The memory, still owned here. */
  [[nodiscard]] void* get() const noexcept { return memory_; }

private:
  void* memory_ = nullptr;
};

/**
 * @brief The runtime's attribute @p attribute of device @p deviceId, or 0 when
 *        the runtime does not report it; the failed call's error is read
 *        back, so no later CUDA call reports it.
 */
int deviceAttribute(cudaDeviceAttr attribute, int deviceId) {
  int value = 0;
  if (cudaDeviceGetAttribute(&value, attribute, deviceId) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return 0;
  }
  return value;
}

/** @brief Device @p deviceId, whose properties are @p prop, as GpuDeviceInfo describes it. */
GpuDeviceInfo deviceInfoOf(const cudaDeviceProp& prop, int deviceId) {
  GpuDeviceInfo info;
  info.name = prop.name;
  info.computeCapability[0] = prop.major;
  info.computeCapability[1] = prop.minor;
  info.totalMemoryMB = prop.totalGlobalMem / (1024 * 1024);
  info.smCount = prop.multiProcessorCount;
  info.maxThreadsPerSM = prop.maxThreadsPerMultiProcessor;
  // The clock rates are in kHz.
  info.clockRateMHz = deviceAttribute(cudaDevAttrClockRate, deviceId) / 1000;
  info.memoryClockRateMHz = deviceAttribute(cudaDevAttrMemoryClockRate, deviceId) / 1000;
  info.memoryBusWidthBits = deviceAttribute(cudaDevAttrGlobalMemoryBusWidth, deviceId);
  return info;
}

/** @brief Throws std::invalid_argument unless @p deviceId is a CUDA device of this process. */
void requireDevice(int deviceId) {
  int count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&count));
  if (deviceId < 0 || deviceId >= count) {
    throw std::invalid_argument("withDeviceId(" + std::to_string(deviceId) +
                                ") names no CUDA device: this process sees " +
                                std::to_string(count) + ", ids 0 to " + std::to_string(count - 1));
  }
}

/**
 * @brief Throws std::invalid_argument unless @p deviceCount is from 1 to the
 *        CUDA devices of this process: a multi-GPU measurement runs on ids 0
 *        to deviceCount - 1.
 */
void requireDeviceCount(int deviceCount) {
  int count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&count));
  if (deviceCount < 1 || deviceCount > count) {
    throw std::invalid_argument("cudaKernelMultiGpu(" + std::to_string(deviceCount) +
                                ") asks for " + std::to_string(deviceCount) +
                                " devices: this process sees " + std::to_string(count) +
                                ", so a multi-GPU measurement takes 1 to " + std::to_string(count));
  }
}

/**
 * @brief Whether device @p device can access device @p peer's memory. A query
 *        that fails, as it does for an id that names no device, answers no:
 *        its error is read here, so the caller's next cudaGetLastError() does
 *        not report it.
 */
bool canAccessPeer(int device, int peer) {
  int canAccess = 0;
  if (cudaDeviceCanAccessPeer(&canAccess, device, peer) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return false;
  }
  return canAccess != 0;
}

} // namespace

// ============================================================================
// PerfGpuCaseImpl - PIMPL
// ============================================================================

class PerfGpuCaseImpl {
public:
  PerfGpuCaseImpl(std::string testName, PerfConfig cpuCfg)
      : testName_(std::move(testName)), cpuCfg_(std::move(cpuCfg)),
        gpuCfg_(detail::getGlobalGpuConfig()) {

    // A case leaves its device current, and a setup that fails the caller's.
    int caller = 0;
    CUDA_CHECK(cudaGetDevice(&caller));
    CUDA_CHECK(cudaSetDevice(gpuCfg_.deviceId));
    try {
      own_ = std::make_unique<DeviceResources>(gpuCfg_.deviceId, gpuCfg_.useHighPriorityStream,
                                               gpuCfg_.captureClockSpeeds);
    } catch (...) {
      makeCurrentAgain(caller);
      throw;
    }
  }

  ~PerfGpuCaseImpl() {
    others_.clear();
    own_.reset();
  }

  PerfGpuCaseImpl(const PerfGpuCaseImpl&) = delete;
  PerfGpuCaseImpl& operator=(const PerfGpuCaseImpl&) = delete;

  void setBeforeMeasureHook(PerfGpuCase::BeforeHook h) { beforeHook_ = std::move(h); }

  void setAfterMeasureHook(PerfGpuCase::AfterHook h) { afterHook_ = std::move(h); }

  void setAbortMeasureHook(PerfGpuCase::AbortHook h) { abortHook_ = std::move(h); }

  PerfResult cpuBaseline(std::function<void()> fn, std::string label) {
    PerfCase cpuPerf(testName_, cpuCfg_);
    // The baseline is a measured window of this case like any other: the
    // inner PerfCase runs the case's hooks around it, and its after hook
    // follows the row it publishes, so the profiler stamps the baseline row;
    // a callable that throws in the window runs the case's abort hook there.
    if (beforeHook_) {
      cpuPerf.setBeforeMeasureHook([this](const PerfCase&) { beforeHook_(*owner_); });
    }
    if (afterHook_) {
      cpuPerf.setAfterMeasureHook([this](const PerfCase&, const Stats& s) {
        GpuStats stats{};
        stats.cpuStats = s;
        afterHook_(*owner_, stats);
      });
    }
    if (abortHook_) {
      cpuPerf.setAbortMeasureHook([this](const PerfCase&) { runAbortHook(); });
    }
    cpuPerf.warmup([&]() {
      for (int i = 0; i < cpuCfg_.cycles; ++i) {
        fn();
      }
    });

    auto result = cpuPerf.throughputLoop(fn, label);
    cpuBaselineMedianUs_ = result.stats.median;
    recordSuiteBaseline(testName_, cpuBaselineMedianUs_);

    return result;
  }

  void cudaWarmup(std::function<void(cudaStream_t)> kernel) {
    // The case's device is current while the warmup launches onto its stream,
    // and the caller's device again afterwards.
    ScopedDevice current(testName_, gpuCfg_.deviceId);
    requireNoErrorWaiting(testName_, "cudaWarmup()");
    kernel(own_->stream);
    requireLaunchesAccepted(testName_, "cudaWarmup()");
    CUDA_CHECK(cudaStreamSynchronize(own_->stream));

    for (int i = 0; i < gpuCfg_.gpuWarmup; ++i) {
      kernel(own_->stream);
    }
    requireLaunchesAccepted(testName_, "cudaWarmup()");
    CUDA_CHECK(cudaStreamSynchronize(own_->stream));
    current.restore();
  }

  PerfGpuResult measureKernel(std::function<void(cudaStream_t)> kernel,
                              const std::vector<CudaKernelBuilder::Transfer>& h2d,
                              const std::vector<CudaKernelBuilder::Transfer>& d2h, dim3 grid,
                              dim3 block, size_t sharedMemBytes, bool hasLaunchConfig, int deviceId,
                              std::string label) {
    // A device named with withDeviceId() is checked, made current and given
    // its resources before anything below runs, and the caller's device is
    // current again when the measurement returns or throws. -1, none named,
    // measures on the case's device, made current the same way: a caller
    // that made another device current would have its launches onto the
    // case's stream refused. CUPTI's activity collection is process-wide, so
    // its cells count launches on any device.
    if (deviceId != -1) {
      requireDevice(deviceId);
    }
    ScopedDevice current(testName_, deviceId == -1 ? gpuCfg_.deviceId : deviceId);
    DeviceResources& dev = (deviceId == -1) ? *own_ : resourcesFor(deviceId);
    requireNoErrorWaiting(testName_, "the measurement");

    // The profiler window opens here, before anything is timed, and closes
    // after the row is published (below), so every hook pair brackets one
    // measurement; an exception from here on closes it through the abort
    // hook instead.
    if (beforeHook_) {
      beforeHook_(*owner_);
    }
    AbortOnException abortOnException(*this);

    std::vector<double> kernelTimes, h2dTimes, d2hTimes, totalTimes;
    kernelTimes.reserve(cpuCfg_.repeats);
    h2dTimes.reserve(cpuCfg_.repeats);
    d2hTimes.reserve(cpuCfg_.repeats);
    totalTimes.reserve(cpuCfg_.repeats);

    // NVML readings at the window's start and end; each one checked.
    nvml_telemetry::WindowReadings nvmlReadings;
    dev.nvml->readStart(nvmlReadings);

    // In-process CUPTI collection. Off when this case yielded to an nsys/ncu
    // session or to the explicit override (cuptiYields_, decided before the
    // collector registered). No timed launch runs in a window that records
    // kernels: CUPTI's record keeping adds host time to every launch made in
    // one. The unified-memory counters, when asked for, are a window of their
    // own around the timed repeats, which records no kernel; the CUPTI cells
    // come from an untimed batch after the repeats (below).
    const bool cuptiEnabled = !cuptiYields_;
    if (!cuptiEnabled) {
      stateOnce("[gpu] in-process CUPTI collection disabled for this run "
                "(external Nsight session or VERNIER_DISABLE_CUPTI); "
                "CUPTI CSV columns will be empty.");
    }
    const bool UM_WINDOW = cuptiEnabled && gpuCfg_.captureUnifiedMemory;
    if (UM_WINDOW) {
      cupti_.collectKernelRecords(false);
      cupti_.collectUnifiedMemory(true);
      cupti_.start();
    }
    // A callback or a CUDA call that throws leaves before a window's stop
    // below; the window then stops here, so this case's next window counts
    // only its own records.
    const CuptiWindowCloser CLOSE_ON_EXIT(cupti_);

    // Unified-memory counters, when asked for: a window that does not record
    // them fails the request.
    const bool UM_RECORDED =
        gpuCfg_.captureUnifiedMemory &&
        stateUnifiedMemoryRequest(gpuCfg_, cupti_, currentDevice(gpuCfg_.deviceId));

    for (int r = 0; r < cpuCfg_.repeats; ++r) {
      // A test that declares no transfer has no leg to time: an event pair
      // around nothing measures the event round trip itself and books it as
      // transfer time.
      float h2dMs = 0.0f;
      if (!h2d.empty()) {
        CUDA_CHECK(cudaEventRecord(dev.eventStart, dev.stream));
        for (const auto& xfer : h2d) {
          CUDA_CHECK(
              cudaMemcpyAsync(xfer.dst, xfer.src, xfer.bytes, cudaMemcpyHostToDevice, dev.stream));
        }
        CUDA_CHECK(cudaEventRecord(dev.eventStop, dev.stream));
        CUDA_CHECK(cudaEventSynchronize(dev.eventStop));
        CUDA_CHECK(cudaEventElapsedTime(&h2dMs, dev.eventStart, dev.eventStop));
      }
      h2dTimes.push_back(h2dMs * 1000.0);

      CUDA_CHECK(cudaEventRecord(dev.eventStart, dev.stream));
      for (int c = 0; c < cpuCfg_.cycles; ++c) {
        kernel(dev.stream);
      }
      requireLaunchesAccepted(testName_, "the measured launches");
      CUDA_CHECK(cudaEventRecord(dev.eventStop, dev.stream));
      CUDA_CHECK(cudaEventSynchronize(dev.eventStop));
      float kernelMs = 0.0f;
      CUDA_CHECK(cudaEventElapsedTime(&kernelMs, dev.eventStart, dev.eventStop));
      kernelTimes.push_back(kernelMs * 1000.0 / cpuCfg_.cycles);

      float d2hMs = 0.0f;
      if (!d2h.empty()) {
        CUDA_CHECK(cudaEventRecord(dev.eventStart, dev.stream));
        for (const auto& xfer : d2h) {
          CUDA_CHECK(
              cudaMemcpyAsync(xfer.dst, xfer.src, xfer.bytes, cudaMemcpyDeviceToHost, dev.stream));
        }
        CUDA_CHECK(cudaEventRecord(dev.eventStop, dev.stream));
        CUDA_CHECK(cudaEventSynchronize(dev.eventStop));
        CUDA_CHECK(cudaEventElapsedTime(&d2hMs, dev.eventStart, dev.eventStop));
      }
      d2hTimes.push_back(d2hMs * 1000.0);

      // One round trip is one H2D leg, one kernel launch and one D2H leg.
      // kernelTimes holds the per-launch time (already divided by the cycle
      // count above) and the transfer legs run once per repeat, so the sum is
      // the per-call wall time.
      totalTimes.push_back(h2dTimes.back() + kernelTimes.back() + d2hTimes.back());
    }

    dev.nvml->readEnd(nvmlReadings);
    ClockSpeedProfile clocks{};
    PowerThermalProfile powerThermal{};
    nvml_telemetry::fillProfiles(nvmlReadings, clocks, powerThermal);
    // NVML cells nothing was read for are stated once per process: every
    // cell, for a session that samples nothing, or the readings NVML did not
    // report and the cells they leave empty.
    const std::string NVML_STATEMENT =
        dev.nvml->ready() ? nvml_telemetry::missingReadingsStatement(nvmlReadings)
                          : nvml_telemetry::absenceStatement(dev.nvml->unavailableReason());
    if (!NVML_STATEMENT.empty()) {
      stateOnce(NVML_STATEMENT);
    }
    const std::string SHORT_WINDOW = nvml_telemetry::shortWindowStatement(nvmlReadings);
    if (!SHORT_WINDOW.empty()) {
      stateOnce(SHORT_WINDOW);
    }

    // The counters' window ends with the timed repeats.
    std::optional<UnifiedMemoryProfile> unifiedMemory;
    if (UM_WINDOW) {
      cupti_.stop();
      if (UM_RECORDED) {
        stateIncompleteUnifiedMemory(cupti_, testName_);
      }
      unifiedMemory = cupti_.unifiedMemory();
    }

    // The CUPTI cells: the callable's launches once more, untimed, in a
    // window of kernel records, at most CUPTI_BATCH_MAX_CALLS calls. No batch
    // runs where the collector cannot collect, so a tool that holds CUPTI
    // sees no extra launch. A window whose records are not known to be
    // complete has no stats.
    CuptiKernelStats kernelRecords{};
    if (cuptiEnabled) {
      cupti_.collectKernelRecords(true);
      cupti_.collectUnifiedMemory(false);
      cupti_.start();
      if (!cupti_.isAvailable()) {
        stateOnce("[gpu] " + cupti_.unavailableReason() + ": " + CUPTI_CELLS + " stay empty.");
      } else {
        const int CALLS = std::min(cpuCfg_.cycles, CUPTI_BATCH_MAX_CALLS);
        for (int c = 0; c < CALLS; ++c) {
          kernel(dev.stream);
        }
        requireLaunchesAccepted(testName_, "the CUPTI batch");
        CUDA_CHECK(cudaStreamSynchronize(dev.stream));
        cupti_.stop();
        if (!cupti_.windowProblem().empty()) {
          std::fprintf(stderr, "[gpu] %s in %s's CUPTI batch, so its %s stay empty.\n",
                       cupti_.windowProblem().c_str(), testName_.c_str(), CUPTI_CELLS);
        }
        kernelRecords = cupti_.stats();
      }
    }

    // A caller's device that cannot be made current again ends the measurement
    // here, with no row. The measured one is current for the after hook, as it
    // was for the before hook.
    current.restore();
    current.enter(dev.deviceId);

    auto kernelVals = kernelTimes;
    auto h2dVals = h2dTimes;
    auto d2hVals = d2hTimes;
    auto totalVals = totalTimes;

    Stats kernelStats = summarize(kernelVals);
    Stats h2dStats = summarize(h2dVals);
    Stats d2hStats = summarize(d2hVals);
    Stats totalStats = summarize(totalVals);

    PerfGpuResult result;
    result.label = std::move(label);
    result.kernelTimeUs = kernelStats.median;
    result.transferTimeUs = h2dStats.median + d2hStats.median;
    result.totalTimeUs = totalStats.median;
    result.callsPerSecond = (totalStats.median > 0.0) ? 1e6 / totalStats.median : 0.0;
    // The device the launches ran on: the one withDeviceId() named, else the
    // case's, which is current for a plain measurement.
    result.deviceId = (deviceId >= 0) ? deviceId : gpuCfg_.deviceId;

    const double BASELINE_US = baselineUs();
    if (BASELINE_US > 0.0 && totalStats.median > 0.0) {
      result.speedupVsCpu = BASELINE_US / totalStats.median;
    }

    result.stats.cpuStats = totalStats;
    result.stats.deviceInfo = deviceInfoOf(dev.prop, dev.deviceId);
    result.stats.kernelTimeMedianUs = result.kernelTimeUs;
    result.stats.transferTimeMedianUs = result.transferTimeUs;
    result.stats.totalTimeMedianUs = result.totalTimeUs;
    result.stats.clocks = clocks;
    result.stats.powerThermal = powerThermal;
    result.stats.cupti = kernelRecords;
    result.stats.unifiedMemory = unifiedMemory;

    size_t totalH2D = 0, totalD2H = 0;
    for (const auto& xfer : h2d)
      totalH2D += xfer.bytes;
    for (const auto& xfer : d2h)
      totalD2H += xfer.bytes;

    result.stats.transfers.h2dBytes = totalH2D;
    result.stats.transfers.d2hBytes = totalD2H;
    result.stats.transfers.h2dTimeUs = h2dStats.median;
    result.stats.transfers.d2hTimeUs = d2hStats.median;

    if (hasLaunchConfig && gpuCfg_.captureOccupancy) {
      calculateOccupancy(result.stats.occupancy, grid, block, sharedMemBytes, dev.prop);
    }

    const double CV_THRESHOLD = recommendedCVThreshold(cpuCfg_);
    const bool IS_STABLE = totalStats.cv < CV_THRESHOLD;

    const std::string LABEL_STR = "[" + testName_ + "]";
    if (profiledByNcu()) {
      printNotTimed(LABEL_STR.c_str());
    } else {
      printStatsWithHints(LABEL_STR.c_str(), totalStats, result.callsPerSecond, cpuCfg_, IS_STABLE,
                          TestKind::GPU);
    }

    const std::string THROTTLING = nvml_telemetry::throttlingWarning(nvmlReadings);
    if (!THROTTLING.empty()) {
      std::fprintf(stderr, "%s\n", THROTTLING.c_str());
    }

    stateMissingOccupancy(hasLaunchConfig, grid, block, result.stats.occupancy);

    publishResult(result, nvml_telemetry::cellsOf(nvmlReadings));
    abortOnException.dismiss();

    // After publishResult(): the hook stamps profileTool/profileDir onto the
    // row just published.
    if (afterHook_) {
      afterHook_(*owner_, result.stats);
    }
    current.restore();

    requireLimits(result);
    return result;
  }

  MultiGpuResult measureMultiGpu(int deviceCount, std::function<void(int, cudaStream_t)> kernel,
                                 dim3 grid, dim3 block, size_t sharedMemBytes, bool hasLaunchConfig,
                                 bool enableP2P, int p2pSrcDevice, int p2pDstDevice,
                                 size_t p2pTestBytes, std::string label) {
    // A count outside this process's devices is refused before anything runs.
    requireDeviceCount(deviceCount);
    if (beforeHook_) {
      beforeHook_(*owner_);
    }
    // A failed peer copy, a device's thread that failed or any other
    // exception from here on ends the profiler window through the abort hook.
    AbortOnException abortOnException(*this);
    // The peer setup, the copy and the counters' window each switch this
    // thread's device. The caller's is current again after each of them, or
    // the measurement ends there.
    ScopedDevice caller(testName_);

    MultiGpuResult result;
    result.label = std::move(label);
    result.perDevice.reserve(deviceCount);

    const bool P2P_ENABLED = enableP2P && enablePeerToPeer(deviceCount, caller);

    if (p2pTestBytes > 0 && p2pSrcDevice >= 0 && p2pDstDevice >= 0) {
      result.aggregatedStats.p2pProfile =
          measureP2PBandwidth(p2pSrcDevice, p2pDstDevice, p2pTestBytes);
      caller.restore();
    }

    // Unified-memory counters, when asked for: the collector's window over
    // the devices' launches (the counters are the process's, so it counts
    // every device's records), opened only under the request, recording the
    // counters alone (a multi-GPU row has no kernel-record cells, and kernel
    // records would add CUPTI's host time to every timed launch), and the
    // request answered as a kernel measurement answers it. Its stop waits
    // for each device's work before it flushes and detaches.
    const bool UM_WINDOW = gpuCfg_.captureUnifiedMemory && !cuptiYields_;
    if (UM_WINDOW) {
      cupti_.collectKernelRecords(false);
      cupti_.collectUnifiedMemory(true);
      cupti_.startOverDevices(deviceCount);
    }
    // Stating the request, sizing the results, starting a worker or a
    // worker's error, rethrown below, can end the measurement before the
    // window's stop below, a worker's launches possibly still running; the
    // window then stops here, so this case's next window counts only its own
    // records.
    const CuptiWindowCloser CLOSE_ON_EXIT(cupti_);
    const bool UM_RECORDED = gpuCfg_.captureUnifiedMemory &&
                             stateUnifiedMemoryRequest(gpuCfg_, cupti_, gpuCfg_.deviceId);

    std::vector<std::thread> threads;
    std::vector<PerfGpuResult> deviceResults(deviceCount);
    // What each worker threw: an exception leaving a thread's function ends
    // the process, so each worker keeps its own, and every worker started is
    // joined, also when a later one could not be started, before the first
    // error is rethrown here.
    std::vector<std::exception_ptr> workerErrors(deviceCount);
    const auto JOIN_ALL = [&threads] {
      for (auto& t : threads) {
        t.join();
      }
    };

    try {
      for (int dev = 0; dev < deviceCount; ++dev) {
        threads.emplace_back([&, dev]() {
          try {
            // A device this thread cannot make current ends its measurement:
            // the thread would otherwise launch on the device it started on.
            requireSuccess(cudaSetDevice(dev), testName_,
                           "device " + std::to_string(dev) +
                               " could not be made current in its thread");

            // Owned, so a worker that throws releases them on its device.
            const OwnedStream devStream(/*highPriority=*/false);
            const OwnedEvent startEvent;
            const OwnedEvent stopEvent;
            const std::string LEG = "device " + std::to_string(dev) + "'s measured launches";

            std::vector<double> kernelTimes;
            kernelTimes.reserve(cpuCfg_.repeats);

            for (int r = 0; r < cpuCfg_.repeats; ++r) {
              CUDA_CHECK(cudaEventRecord(startEvent.get(), devStream.get()));
              for (int c = 0; c < cpuCfg_.cycles; ++c) {
                kernel(dev, devStream.get());
              }
              requireLaunchesAccepted(testName_, LEG);
              CUDA_CHECK(cudaEventRecord(stopEvent.get(), devStream.get()));
              CUDA_CHECK(cudaEventSynchronize(stopEvent.get()));

              float ms = 0.0f;
              CUDA_CHECK(cudaEventElapsedTime(&ms, startEvent.get(), stopEvent.get()));
              kernelTimes.push_back(ms * 1000.0 / cpuCfg_.cycles);
            }

            auto vals = kernelTimes;
            Stats stats = summarize(vals);

            PerfGpuResult devResult;
            devResult.deviceId = dev;
            devResult.kernelTimeUs = stats.median;
            devResult.totalTimeUs = stats.median;
            devResult.callsPerSecond = (stats.median > 0.0) ? 1e6 / stats.median : 0.0;
            devResult.stats.cpuStats = stats;
            devResult.stats.kernelTimeMedianUs = devResult.kernelTimeUs;
            devResult.stats.transferTimeMedianUs = devResult.transferTimeUs;
            devResult.stats.totalTimeMedianUs = devResult.totalTimeUs;

            const double BASELINE_US = baselineUs();
            if (BASELINE_US > 0.0 && stats.median > 0.0) {
              devResult.speedupVsCpu = BASELINE_US / stats.median;
            }

            // The device's own description, for the row, and its limits, for
            // the occupancy estimate, read after its measured repeats.
            cudaDeviceProp prop;
            CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
            devResult.stats.deviceInfo = deviceInfoOf(prop, dev);
            if (hasLaunchConfig && gpuCfg_.captureOccupancy) {
              calculateOccupancy(devResult.stats.occupancy, grid, block, sharedMemBytes, prop);
            }

            deviceResults[dev] = devResult;
          } catch (...) {
            workerErrors[dev] = std::current_exception();
          }
        });
      }
    } catch (...) {
      JOIN_ALL();
      throw;
    }
    JOIN_ALL();
    for (const std::exception_ptr& error : workerErrors) {
      if (error) {
        std::rethrow_exception(error);
      }
    }

    if (UM_WINDOW) {
      cupti_.stop();
      if (UM_RECORDED) {
        stateIncompleteUnifiedMemory(cupti_, testName_);
      }
      result.aggregatedStats.unifiedMemory = cupti_.unifiedMemory();
      caller.restore();
    }

    result.perDevice = std::move(deviceResults);

    double minTime = 1e9, maxTime = 0.0;
    double totalSpeedup = 0.0;

    for (const auto& devRes : result.perDevice) {
      minTime = std::min(minTime, devRes.kernelTimeUs);
      maxTime = std::max(maxTime, devRes.kernelTimeUs);
      totalSpeedup += devRes.speedupVsCpu;
    }

    // The devices' speedups, summed: not the row's speedup, which is the
    // baseline over the row's own time (publishMultiGpuResult()).
    result.totalSpeedupVsCpu = totalSpeedup;

    // No scaling efficiency: it needs one device's time on the whole job,
    // which this measurement does not take, and a sum of CPU speedups over the
    // device count is not one. MultiGpuMetrics::scalingEfficiency stays 0.
    MultiGpuMetrics mgpu;
    mgpu.deviceCount = deviceCount;
    mgpu.loadImbalance = (minTime > 0.0) ? (maxTime / minTime) : 1.0;
    mgpu.p2pEnabled = P2P_ENABLED;
    if (result.aggregatedStats.p2pProfile.has_value()) {
      mgpu.p2pBandwidthGBs = result.aggregatedStats.p2pProfile->bandwidthGBs();
    }

    result.aggregatedStats.multiGpu = mgpu;

    stateMissingOccupancy(hasLaunchConfig, grid, block, result.perDevice.front().stats.occupancy);

    std::printf("\n=== Multi-GPU Results ===\n");
    std::printf("Devices: %d\n", deviceCount);
    if (profiledByNcu()) {
      std::printf("Not timed: Nsight Compute (ncu) profiles this process\n");
    } else {
      std::printf("Total speedup: %.2fx\n", totalSpeedup);
      std::printf("Load imbalance: %.2f (ideal=1.0)\n", mgpu.loadImbalance);
    }
    if (enableP2P) {
      std::printf("P2P enabled: %s\n", P2P_ENABLED ? "yes" : "no");
      if (mgpu.p2pBandwidthGBs > 0.0 && !profiledByNcu()) {
        std::printf("P2P bandwidth: %.2f GB/s\n", mgpu.p2pBandwidthGBs);
      }
    }

    publishMultiGpuResult(result);
    abortOnException.dismiss();

    // The published row carries the first device's times, so the hook gets
    // the same: the aggregated struct holds no timing of its own.
    if (afterHook_) {
      GpuStats stats = result.aggregatedStats;
      if (!result.perDevice.empty()) {
        stats.cpuStats = result.perDevice.front().stats.cpuStats;
      }
      afterHook_(*owner_, stats);
    }

    requireLimits(result.perDevice.front());
    return result;
  }

  int cycles() const noexcept { return cpuCfg_.cycles; }
  int repeats() const noexcept { return cpuCfg_.repeats; }
  const PerfConfig& cpuConfig() const noexcept { return cpuCfg_; }
  const PerfGpuConfig& gpuConfig() const noexcept { return gpuCfg_; }
  const std::string& testName() const noexcept { return testName_; }
  cudaStream_t stream() const noexcept { return own_->stream; }

private:
  /**
   * @brief Runs the abort hook, if any, for a measurement that ended by an
   *        exception after its before hook ran. What the hook throws is
   *        dropped, so the measurement's exception is the one the caller gets.
   */
  void runAbortHook() noexcept {
    if (!abortHook_) {
      return;
    }
    try {
      abortHook_(*owner_);
    } catch (...) {
      // Dropped: the measurement's exception is the one rethrown.
    }
  }

  /**
   * @brief Runs the case's abort hook when a measurement leaves by an
   *        exception: made just after the before hook, dismissed once the
   *        row is published, ahead of the after hook. What the before hook
   *        started then ends at the failure, not with the case, which the
   *        caller may keep and measure again while other cases measure.
   */
  class AbortOnException {
  public:
    explicit AbortOnException(PerfGpuCaseImpl& impl) : impl_(impl) {}

    ~AbortOnException() {
      if (armed_) {
        impl_.runAbortHook();
      }
    }

    AbortOnException(const AbortOnException&) = delete;
    AbortOnException& operator=(const AbortOnException&) = delete;

    /** @brief The measurement reached its row: the after hook ends the window. */
    void dismiss() noexcept { armed_ = false; }

  private:
    PerfGpuCaseImpl& impl_;
    bool armed_ = true;
  };

  /**
   * @brief The CPU baseline a speedup is measured against: this case's own
   *        when it ran one, otherwise the one its suite recorded.
   * @return Median microseconds per call, 0.0 when the suite has no baseline.
   */
  [[nodiscard]] double baselineUs() const {
    return (cpuBaselineMedianUs_ > 0.0) ? cpuBaselineMedianUs_ : sharedSuiteBaselineUs(testName_);
  }

  /**
   * @brief What a measurement uses from the device it runs on: a stream with
   *        the case's priority rule, the event pair that times it, the
   *        device's properties and info, and NVML opened for it by its UUID.
   *        Made while the device is current; released with it current.
   */
  struct DeviceResources {
    DeviceResources(int id, bool highPriorityStream, bool captureClockSpeeds) : deviceId(id) {
      // Each handle is owned from the moment it is made. A later step that
      // throws (an event, the properties, NVML) leaves before this object
      // exists, so its destructor never runs; the owners then destroy what
      // was made, on this device, still current. Once every step succeeded,
      // the handles pass to this object.
      OwnedStream madeStream(highPriorityStream);
      OwnedEvent madeStart;
      OwnedEvent madeStop;

      CUDA_CHECK(cudaGetDeviceProperties(&prop, deviceId));

      nvml = nvml_telemetry::processSession(captureClockSpeeds,
                                            nvml_telemetry::uuidText(prop.uuid.bytes));

      stream = madeStream.release();
      eventStart = madeStart.release();
      eventStop = madeStop.release();
    }

    ~DeviceResources() {
      // The handles are destroyed even when this device cannot be made
      // current or the current one cannot be read.
      const int CALLER = currentDevice(deviceId);
      if (CALLER != deviceId && cudaSetDevice(deviceId) != cudaSuccess) {
        static_cast<void>(cudaGetLastError());
      }
      cudaEventDestroy(eventStart);
      cudaEventDestroy(eventStop);
      cudaStreamDestroy(stream);
      if (CALLER != deviceId) {
        makeCurrentAgain(CALLER);
      }
    }

    DeviceResources(const DeviceResources&) = delete;
    DeviceResources& operator=(const DeviceResources&) = delete;

    const int deviceId;
    cudaStream_t stream = nullptr;
    cudaEvent_t eventStart = nullptr;
    cudaEvent_t eventStop = nullptr;
    cudaDeviceProp prop{};
    // The process's NVML session for this device, found by its UUID (or the
    // reason it samples nothing); set once the device's properties are read.
    std::shared_ptr<const nvml_telemetry::Session> nvml;
  };

  /** @brief @p deviceId's resources, made at its first measurement; it must be current. */
  DeviceResources& resourcesFor(int deviceId) {
    if (deviceId == own_->deviceId) {
      return *own_;
    }
    std::unique_ptr<DeviceResources>& slot = others_[deviceId];
    if (!slot) {
      slot = std::make_unique<DeviceResources>(deviceId, gpuCfg_.useHighPriorityStream,
                                               gpuCfg_.captureClockSpeeds);
    }
    return *slot;
  }

  /**
   * @brief Enables peer access between the devices; true when a pair has it
   *        afterwards. Throws when @p caller's device cannot be made current
   *        again.
   */
  bool enablePeerToPeer(int deviceCount, ScopedDevice& caller) {
    // Access is enabled from the device that will read, made current only
    // for a pair that can have it. The switch to that device can fail even so
    // (a device another process holds in exclusive-process mode cannot be
    // made current), and its pair is then skipped. An enable that does not
    // succeed leaves its pair as it was (access an earlier call enabled
    // stands, and the pair counts as having it; a pair the runtime refuses
    // stays without it). Either way the other pairs are still tried, and the
    // failed switch's or enable's answer is read here rather than left for
    // the caller.
    bool anyPair = false;
    for (int i = 0; i < deviceCount; ++i) {
      for (int j = 0; j < deviceCount; ++j) {
        if (i == j || !canAccessPeer(i, j)) {
          continue;
        }
        if (cudaSetDevice(i) != cudaSuccess) {
          static_cast<void>(cudaGetLastError());
          continue;
        }
        const cudaError_t ENABLED = cudaDeviceEnablePeerAccess(j, 0);
        if (ENABLED != cudaSuccess) {
          static_cast<void>(cudaGetLastError());
        }
        anyPair = anyPair || ENABLED == cudaSuccess || ENABLED == cudaErrorPeerAccessAlreadyEnabled;
      }
    }
    caller.restore();
    return anyPair;
  }

  P2PTransferProfile measureP2PBandwidth(int srcDev, int dstDev, size_t bytes) {
    P2PTransferProfile profile;
    profile.srcDevice = srcDev;
    profile.dstDevice = dstDev;
    profile.bytes = bytes;

    profile.accessEnabled = canAccessPeer(srcDev, dstDev);
    if (!profile.accessEnabled) {
      return profile;
    }

    // One copy on a stream of the source device, timed by events of that
    // same device: CUDA refuses to record an event on another device's stream
    // and to time two events of different devices. Each buffer is allocated
    // and freed with its own device current, and every handle is released,
    // in reverse order, by return or by exception; the device current here
    // is current again after.
    const ScopedDevice ON_DESTINATION(testName_, dstDev);
    const OwnedDeviceMemory dst(bytes);
    const ScopedDevice ON_SOURCE(testName_, srcDev);
    const OwnedDeviceMemory src(bytes);
    const OwnedStream stream(/*highPriority=*/false);
    const OwnedEvent start;
    const OwnedEvent stop;

    CUDA_CHECK(cudaEventRecord(start.get(), stream.get()));
    CUDA_CHECK(cudaMemcpyPeerAsync(dst.get(), dstDev, src.get(), srcDev, bytes, stream.get()));
    CUDA_CHECK(cudaEventRecord(stop.get(), stream.get()));
    CUDA_CHECK(cudaEventSynchronize(stop.get()));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start.get(), stop.get()));
    profile.timeUs = ms * 1000.0;
    return profile;
  }

  /**
   * @brief Says on stderr why @p occ holds no estimate: no launch shape was
   *        declared, which a kernel passed as a callable does not reveal, or
   *        no launch can have the declared one. Silent with captureOccupancy
   *        off, which asks for none.
   */
  void stateMissingOccupancy(bool hasLaunchConfig, dim3 grid, dim3 block,
                             const OccupancyMetrics& occ) const {
    if (!gpuCfg_.captureOccupancy) {
      return;
    }
    if (!hasLaunchConfig) {
      std::fprintf(stderr,
                   "[gpu] %s declares no launch configuration (.withLaunchConfig(grid, block)), "
                   "so its occupancy stays empty.\n",
                   testName_.c_str());
    } else if (occ.blockSize == 0) {
      std::fprintf(stderr,
                   "[gpu] %s declares a launch configuration no launch can have (grid %u x %u x "
                   "%u, block %u x %u x %u), so its occupancy stays empty.\n",
                   testName_.c_str(), grid.x, grid.y, grid.z, block.x, block.y, block.z);
    }
  }

  /**
   * @brief Holds @p result, whose figures the published row carries, against
   *        the limits the run asked for (gpu_limits::compare()), which settles
   *        each (ProfilerRegistry::settleLimit()). A request with nothing to
   *        compare is reported as failed (reportFailure()); then a limit not
   *        met throws std::runtime_error, naming the test.
   */
  void requireLimits(const PerfGpuResult& result) const {
    if (!gpuCfg_.checkSpeedup && !gpuCfg_.checkTransferOverhead) {
      return;
    }
    const ProfilerRegistry& RUN = ProfilerRegistry::instance();
    std::string unmet;
    for (const gpu_limits::Verdict& limit :
         gpu_limits::compare(gpuCfg_, result.speedupVsCpu, result.stats.transfers,
                             result.kernelTimeUs, !profiledByNcu())) {
      RUN.settleLimit(limit.request);
      if (!limit.missing.empty()) {
        RUN.reportFailure(limit.request, testName_,
                          readinessResult(ReadinessCause::MISSING, limit.missing, limit.remedy,
                                          ReadinessStage::LIMIT));
      }
      if (!limit.unmet.empty()) {
        unmet += (unmet.empty() ? ": " : "; ") + limit.unmet;
      }
    }
    if (!unmet.empty()) {
      throw std::runtime_error(testName_ + unmet);
    }
  }

  void publishResult(const PerfGpuResult& result, const nvml_telemetry::Cells& nvml) {
    // The row builder the CPU path uses: the config, metadata and stability
    // columns of a GPU row are then the same columns, filled the same way,
    // and the CSV `stable` verdict is the one the console printed.
    PerfRow row = buildPerfRow(testName_, cpuCfg_, cpuCfg_.warmup, /*threadCount=*/1,
                               result.stats.cpuStats, result.callsPerSecond, result.label);

    row.gpuModel = result.stats.deviceInfo.name;
    row.computeCapability = std::to_string(result.stats.deviceInfo.computeCapability[0]) + "." +
                            std::to_string(result.stats.deviceInfo.computeCapability[1]);
    row.kernelTimeUs = result.kernelTimeUs;
    row.transferTimeUs = result.transferTimeUs;
    row.h2dBytes = result.stats.transfers.h2dBytes;
    row.d2hBytes = result.stats.transfers.d2hBytes;
    // An unknown speedup is an empty cell, not a zero a reader would take for
    // a measurement.
    if (result.speedupVsCpu > 0.0) {
      row.speedupVsCpu = result.speedupVsCpu;
    }
    // A rate needs bytes moved over a measured time: a test that declares no
    // transfer has no bandwidth cell rather than a 0.
    const MemoryTransferProfile& XFER = result.stats.transfers;
    if (gpuCfg_.captureMemoryBandwidth && XFER.h2dBytes + XFER.d2hBytes > 0 &&
        XFER.h2dTimeUs + XFER.d2hTimeUs > 0.0) {
      row.memBandwidthGBs = XFER.bandwidthGBs();
    }
    // Without an estimate (calculateOccupancy()) the block size is 0 and the
    // cell stays empty.
    if (result.stats.occupancy.blockSize > 0) {
      row.occupancy = result.stats.occupancy.achievedOccupancy;
    }
    // The NVML cells, each from the readings NVML reported (empty otherwise).
    row.smClockMHz = nvml.smClockMHz;
    row.throttling = nvml.throttling;
    row.powerDrawW = nvml.powerDrawW;
    row.powerLimitW = nvml.powerLimitW;
    row.temperatureC = nvml.temperatureC;
    row.temperatureDeltaC = nvml.temperatureDeltaC;

    // CUPTI columns are only populated when at least one launch was captured;
    // otherwise the CSV cells stay empty rather than reporting zeros.
    const auto& cu = result.stats.cupti;
    if (cu.kernelLaunches > 0) {
      row.cuptiKernelLaunches = cu.kernelLaunches;
      row.cuptiRegistersMedian = cu.registersMedian;
      row.cuptiRegistersMax = cu.registersMax;
      row.cuptiStaticSmemBytes = cu.staticSmemBytes;
      row.cuptiDynamicSmemBytes = cu.dynamicSmemBytes;
    }

    row.deviceId = result.deviceId;
    row.deviceCount = 1;

    // The um* cells, from the window's unified-memory counters when it has
    // them.
    fillUnifiedMemoryCells(row, result.stats.unifiedMemory);
    untimeUnderNcu(row);
    PerfRegistry::instance().set(row);
  }

  void publishMultiGpuResult(const MultiGpuResult& result) {
    if (result.perDevice.empty())
      return;

    const auto& firstDev = result.perDevice[0];

    PerfRow row = buildPerfRow(testName_, cpuCfg_, cpuCfg_.warmup, /*threadCount=*/1,
                               firstDev.stats.cpuStats, firstDev.callsPerSecond, result.label);

    row.gpuModel = firstDev.stats.deviceInfo.name;
    row.computeCapability = std::to_string(firstDev.stats.deviceInfo.computeCapability[0]) + "." +
                            std::to_string(firstDev.stats.deviceInfo.computeCapability[1]);
    row.kernelTimeUs = firstDev.kernelTimeUs;
    // The row's speedup is the baseline over the row's own time, its
    // wallMedian (the first device's median), as a kernel row's is over its
    // own; the devices' summed speedups are MultiGpuResult::totalSpeedupVsCpu.
    const double BASELINE_US = baselineUs();
    if (BASELINE_US > 0.0 && firstDev.stats.cpuStats.median > 0.0) {
      row.speedupVsCpu = BASELINE_US / firstDev.stats.cpuStats.median;
    }
    if (firstDev.stats.occupancy.blockSize > 0) {
      row.occupancy = firstDev.stats.occupancy.achievedOccupancy;
    }
    // The um* cells, from the window over all the devices' launches.
    fillUnifiedMemoryCells(row, result.aggregatedStats.unifiedMemory);

    // No one device is the row's: its deviceId cell stays empty and
    // deviceCount says how many devices it ran on.
    row.deviceCount = result.aggregatedStats.multiGpu->deviceCount;
    // multiGpuEfficiency stays empty: no scaling efficiency is measured.
    // A rate needs a timed copy: without a peer to copy to, the cell stays
    // empty rather than a 0 a reader would take for a measurement.
    if (result.aggregatedStats.p2pProfile.has_value() &&
        result.aggregatedStats.p2pProfile->timeUs > 0.0) {
      row.p2pBandwidthGBs = result.aggregatedStats.p2pProfile->bandwidthGBs();
    }

    untimeUnderNcu(row);
    PerfRegistry::instance().set(row);
  }

  std::string testName_;
  PerfConfig cpuCfg_;
  PerfGpuConfig gpuCfg_;

  // The case's device (--gpu-device), made by the constructor: every
  // measurement that names no other device, cudaWarmup() and stream() use it.
  std::unique_ptr<DeviceResources> own_;
  // The devices withDeviceId() named, each made at its first measurement.
  std::map<int, std::unique_ptr<DeviceResources>> others_;

  double cpuBaselineMedianUs_ = 0.0;

  PerfGpuCase::BeforeHook beforeHook_{};
  PerfGpuCase::AfterHook afterHook_{};
  PerfGpuCase::AbortHook abortHook_{};
  /// The case this implementation belongs to, for the hook signatures
  /// (non-owning; set by the PerfGpuCase constructor).
  const PerfGpuCase* owner_ = nullptr;

  // Whether this case's CUPTI collection stands down (profiler_env::
  // cuptiMustYield(): an nsys/ncu session, or the explicit override). Decided
  // once, before the collector below is built, which takes it as its
  // decision: a collector that stands down registers with CUPTI at no window,
  // and a registration already keeps an nsys session from recording kernels;
  // the collector, the measurement and its diagnostic all follow this value. An
  // invalid VERNIER_DISABLE_CUPTI throws here, a configuration error, before
  // the collector registers and before the constructor touches the device.
  const bool cuptiYields_ = profiler_env::cuptiMustYield();

  // In-process kernel records; a no-op in a build without CUPTI.
  CuptiCollector cupti_{cuptiYields_};

  friend class PerfGpuCase;
};

// ============================================================================
// CudaKernelBuilder implementation
// ============================================================================

PerfGpuResult CudaKernelBuilder::measure() {
  return impl_->measureKernel(kernel_, h2d_, d2h_, grid_, block_, sharedMemBytes_, hasLaunchConfig_,
                              deviceId_, label_);
}

// ============================================================================
// MultiGpuKernelBuilder implementation
// ============================================================================

MultiGpuResult MultiGpuKernelBuilder::measure() {
  return impl_->measureMultiGpu(deviceCount_, kernel_, grid_, block_, sharedMemBytes_,
                                hasLaunchConfig_, enableP2P_, p2pSrcDevice_, p2pDstDevice_,
                                p2pTestBytes_, label_);
}

// ============================================================================
// PerfGpuCase implementation
// ============================================================================

PerfGpuCase::PerfGpuCase(std::string testName, PerfConfig cpuCfg)
    : impl_(std::make_unique<PerfGpuCaseImpl>(std::move(testName), std::move(cpuCfg))) {
  // PerfGpuCase is neither copyable nor movable, so this address stays valid.
  impl_->owner_ = this;
}

PerfGpuCase::~PerfGpuCase() = default;

PerfResult PerfGpuCase::cpuBaseline(CpuFn fn, std::string label) {
  return impl_->cpuBaseline(std::move(fn), std::move(label));
}

CudaKernelBuilder PerfGpuCase::cudaKernel(KernelFn kernel, std::string label) {
  return CudaKernelBuilder(impl_.get(), std::move(kernel), std::move(label));
}

MultiGpuKernelBuilder PerfGpuCase::cudaKernelMultiGpu(int deviceCount, MultiGpuKernelFn kernel,
                                                      std::string label) {
  return MultiGpuKernelBuilder(impl_.get(), deviceCount, std::move(kernel), std::move(label));
}

void PerfGpuCase::cudaWarmup(KernelFn kernel) { impl_->cudaWarmup(std::move(kernel)); }

void PerfGpuCase::setBeforeMeasureHook(BeforeHook h) { impl_->setBeforeMeasureHook(std::move(h)); }

void PerfGpuCase::setAfterMeasureHook(AfterHook h) { impl_->setAfterMeasureHook(std::move(h)); }

void PerfGpuCase::setAbortMeasureHook(AbortHook h) { impl_->setAbortMeasureHook(std::move(h)); }

int PerfGpuCase::cycles() const noexcept { return impl_->cycles(); }
int PerfGpuCase::repeats() const noexcept { return impl_->repeats(); }
const PerfConfig& PerfGpuCase::cpuConfig() const noexcept { return impl_->cpuConfig(); }
const PerfGpuConfig& PerfGpuCase::gpuConfig() const noexcept { return impl_->gpuConfig(); }
const std::string& PerfGpuCase::testName() const noexcept { return impl_->testName(); }
cudaStream_t PerfGpuCase::stream() const noexcept { return impl_->stream(); }

} // namespace bench
} // namespace vernier