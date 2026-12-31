/**
 * @file PerfGpuHarness_uTest.cu
 * @brief Unit tests for what the GPU harness measures and publishes.
 *
 * These need a CUDA device: they run a small kernel through the public
 * PerfGpuCase API and check the result and the row the harness leaves in
 * PerfRegistry, and one opens the harness's private NVML helper for the device
 * as the harness does. The setup-failure and P2P timing tests count the
 * streams, events and device memory the harness makes, and fail one step,
 * through CudaHandleRecorder, which for the P2P timing tests also lets the one
 * GPU stand in for two; one test fails a multi-GPU measurement's first worker
 * start through the pthread_create this file defines. Built with the address or
 * the thread sanitizer, whose runtime intercepts pthread_create itself, the
 * program gets WORKER_START_SANITIZER, naming that sanitizer, from the build's
 * SANITIZER setting: a definition here would start every thread past the
 * runtime, so the file then defines none and that test skips, naming the
 * sanitizer. The cases on where CUPTI records note each step the collector
 * takes with CUPTI (an attach, an activity kind switched on or off, a
 * detach), and the measured callable's calls by then, through the
 * cuptiActivityRegisterCallbacks, cuptiActivityEnable, cuptiActivityDisable
 * and cuptiFinalize this file defines: the order shows which launches a window
 * spanned, and that none ran while CUPTI attached or detached, with no clock.
 * The cases on a multi-GPU window's stop trace, through the recorder, its
 * waits for each device's work and the cuptiActivityFlushAll and
 * cuptiFinalize this file defines, in order. Without a device every test
 * skips.
 *
 * Each test uses a test-name prefix of its own where process-wide state is
 * involved (the per-suite CPU baseline, the probe backend's call log), so the
 * order tests run in, and repeated runs in one process, cannot change an
 * outcome. Tests that set the variables deciding CUPTI's yield restore them.
 */

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <cupti.h>
#include <dlfcn.h>
#include <pthread.h>
#include <unistd.h>

#include "src/bench/inc/CuptiCollector.hpp"
#include "src/bench/inc/Perf.hpp"
#include "src/bench/inc/PerfGpu.hpp"
#include "src/bench/inc/ProfilerReadiness.hpp"
#include "src/bench/inc/ProfilerRegistry.hpp"
#include "src/bench/src/NvmlTelemetry.hpp"
#include "src/bench/utst/CudaHandleRecorder.hpp"
#include "src/bench/utst/ScopedEnv.hpp"
#include "src/bench/utst/ScopedGpuConfig.hpp"
#include "src/bench/utst/StderrCapture.hpp"

namespace ub = vernier::bench;

namespace {

constexpr int ELEMENTS = 1 << 16;
constexpr int BLOCK = 256;

/** @brief y = a * x + y over ELEMENTS floats. */
__global__ void saxpyKernel(float a, const float* x, float* y, int n) {
  const int IDX = blockIdx.x * blockDim.x + threadIdx.x;
  if (IDX < n) {
    y[IDX] = a * x[IDX] + y[IDX];
  }
}

/** @brief The GPU's global timer, in nanoseconds. */
__device__ unsigned long long globalTimerNs() {
  unsigned long long now = 0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
  return now;
}

/**
 * @brief Busy-waits until @p durationNs have passed on the GPU's timer: a
 *        kernel of a known length, however fast the GPU runs.
 */
__global__ void spinKernel(unsigned long long durationNs) {
  const unsigned long long START = globalTimerNs();
  while (globalTimerNs() - START < durationNs) {
  }
}

/** @brief A distinct suite name per call, so process-wide state never leaks between tests. */
std::string uniqueSuite(const char* stem) {
  static std::atomic<int> counter{0};
  return std::string(stem) + std::to_string(counter.fetch_add(1));
}

/**
 * @brief Calls of the measured callable in the harness's untimed CUPTI batch,
 *        which the cupti* cells describe, for a case of @p cycles: the cycles,
 *        at most 1000 (PerfGpuCase::cudaKernel()).
 */
std::size_t batchCalls(int cycles) { return static_cast<std::size_t>(std::min(cycles, 1000)); }

/** @brief Device and host buffers for one measurement. */
class SaxpyFixtureData {
public:
  SaxpyFixtureData() : hostX_(ELEMENTS, 1.0F), hostY_(ELEMENTS, 2.0F) {
    cudaMalloc(&deviceX_, bytes());
    cudaMalloc(&deviceY_, bytes());
    cudaMemcpy(deviceX_, hostX_.data(), bytes(), cudaMemcpyHostToDevice);
    cudaMemcpy(deviceY_, hostY_.data(), bytes(), cudaMemcpyHostToDevice);
  }

  ~SaxpyFixtureData() {
    cudaFree(deviceX_);
    cudaFree(deviceY_);
  }

  SaxpyFixtureData(const SaxpyFixtureData&) = delete;
  SaxpyFixtureData& operator=(const SaxpyFixtureData&) = delete;

  [[nodiscard]] static std::size_t bytes() { return ELEMENTS * sizeof(float); }
  [[nodiscard]] float* deviceX() const { return deviceX_; }
  [[nodiscard]] float* deviceY() const { return deviceY_; }
  [[nodiscard]] const float* hostX() const { return hostX_.data(); }
  [[nodiscard]] float* hostY() { return hostY_.data(); }

  /** @brief The kernel launch the tests measure. */
  [[nodiscard]] ub::PerfGpuCase::KernelFn launch() const {
    float* x = deviceX_;
    float* y = deviceY_;
    return [x, y](cudaStream_t s) {
      saxpyKernel<<<(ELEMENTS + BLOCK - 1) / BLOCK, BLOCK, 0, s>>>(2.0F, x, y, ELEMENTS);
    };
  }

private:
  std::vector<float> hostX_;
  std::vector<float> hostY_;
  float* deviceX_ = nullptr;
  float* deviceY_ = nullptr;
};

} // namespace

/* ----------------------------- Fixture ----------------------------- */

/**
 * @brief Skips when no CUDA device is present; keeps the registry slot clean,
 *        and clears the profile failures a test records (ProfilerRegistry).
 */
class PerfGpuHarnessTest : public ::testing::Test {
protected:
  ub::PerfConfig cfg_{};

  void SetUp() override {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
      GTEST_SKIP() << "no CUDA device available";
    }
    ub::ensureBenchGpuAbi();

    cfg_.cycles = 50;
    cfg_.repeats = 10;
    cfg_.warmup = 1;
    cfg_.msgBytes = 64; // recommendedCVThreshold(cfg) is 0.10 here, not the 0.05 default
    (void)ub::PerfRegistry::instance().take();
    ub::ProfilerRegistry::instance().resetFailures();
  }

  void TearDown() override {
    (void)ub::PerfRegistry::instance().take();
    ub::ProfilerRegistry::instance().resetFailures();
  }

  /** @brief The row the harness published for the measurement just taken. */
  static ub::PerfRow lastRow() {
    auto row = ub::PerfRegistry::instance().take();
    EXPECT_TRUE(row.has_value()) << "the harness published no row";
    return row.value_or(ub::PerfRow{});
  }

  /**
   * @brief Measure a CPU baseline in a case of its own.
   * @param suite    Suite the case belongs to.
   * @param caseName Case name inside that suite.
   * @param passes   Passes over the vectors per call: the cost knob.
   * @return The baseline median in microseconds.
   */
  double recordBaseline(const std::string& suite, const std::string& caseName, int passes) {
    ub::PerfGpuCase baselineCase{suite + "." + caseName, cfg_};
    std::vector<float> x(ELEMENTS, 1.0F);
    std::vector<float> y(ELEMENTS, 2.0F);
    const ub::PerfResult CPU = baselineCase.cpuBaseline([&] {
      for (int p = 0; p < passes; ++p) {
        for (int i = 0; i < ELEMENTS; ++i) {
          y[i] = 2.0F * x[i] + y[i];
        }
      }
    });
    (void)ub::PerfRegistry::instance().take();
    return CPU.stats.median;
  }

  /**
   * @brief The CUPTI launches recorded while measuring the kernel in a case of
   *        its own whose config names @p profileTool (no profiler attached).
   */
  std::size_t cuptiLaunches(const std::string& suite, const std::string& profileTool,
                            const SaxpyFixtureData& data) {
    ub::PerfConfig cfg = cfg_;
    cfg.profileTool = profileTool;
    ub::PerfGpuCase perf{suite + ".Kernel", cfg};
    perf.cudaWarmup(data.launch());
    const ub::PerfGpuResult RESULT = perf.cudaKernel(data.launch(), "saxpy").measure();
    static_cast<void>(ub::PerfRegistry::instance().take());
    return RESULT.stats.cupti.kernelLaunches;
  }

  /** @brief What a GPU case without a baseline of its own reported. */
  struct KernelOutcome {
    double speedup{};
    bool cellSet{};
  };

  /** @brief Measure a kernel in a case of @p suite that records no baseline. */
  KernelOutcome measureKernelCase(const std::string& suite, const SaxpyFixtureData& data,
                                  const std::string& caseName = "Kernel") {
    ub::PerfGpuCase gpuCase{suite + "." + caseName, cfg_};
    gpuCase.cudaWarmup(data.launch());
    const ub::PerfGpuResult RESULT = gpuCase.cudaKernel(data.launch(), "saxpy").measure();
    const ub::PerfRow ROW = lastRow();
    return KernelOutcome{RESULT.speedupVsCpu, ROW.speedupVsCpu.has_value()};
  }
};

/* ----------------------------- Wall time ----------------------------- */

/**
 * @test The wall time of a transferring test is one round trip: the H2D leg,
 *       one kernel launch and the D2H leg, not that sum divided by the cycle
 *       count.
 */
TEST_F(PerfGpuHarnessTest, RoundTripIsTransfersPlusOneLaunch) {
  SaxpyFixtureData data;
  ub::PerfGpuCase perf{uniqueSuite("GpuRoundTrip") + ".Transfers", cfg_};
  perf.cudaWarmup(data.launch());

  const ub::PerfGpuResult RESULT =
      perf.cudaKernel(data.launch(), "saxpy")
          .withHostToDevice(data.hostX(), data.deviceX(), SaxpyFixtureData::bytes())
          .withDeviceToHost(data.deviceY(), data.hostY(), SaxpyFixtureData::bytes())
          .measure();

  // The wall time and the leg times are medians of separate distributions, so
  // they are close but never equal, and where the clocks are free to move a
  // slow repeat moves one of them more than the other: the ratio measured over
  // 30 runs on an unpinned reference board spans 0.995 to 1.203, and a first
  // run after a rebuild has reached 2.04. The bounds are set so that only a
  // wrong formula can cross them. A wall time divided by the cycle count a
  // second time is 1/50 of the legs at the cycle count used here and 1/10,000
  // at the default, which clears the lower bound by a factor of 25; a wall
  // time that added a leg without dividing it per launch would be about the
  // cycle count times the legs, which clears the upper bound by the same
  // margin the jitter has beneath it.
  const double LEGS = RESULT.kernelTimeUs + RESULT.transferTimeUs;
  ASSERT_GT(RESULT.transferTimeUs, 0.0) << "the transfer legs were not measured at all";
  EXPECT_GT(RESULT.totalTimeUs, 0.5 * LEGS)
      << "a round trip cannot be a fraction of the legs it contains";
  EXPECT_LT(RESULT.totalTimeUs, 10.0 * LEGS)
      << "a round trip is its three legs, not a multiple of them";
  EXPECT_DOUBLE_EQ(RESULT.callsPerSecond, 1e6 / RESULT.totalTimeUs);

  const ub::PerfRow ROW = lastRow();
  ASSERT_TRUE(ROW.kernelTimeUs.has_value());
  EXPECT_DOUBLE_EQ(ROW.stats.median, RESULT.totalTimeUs);
  EXPECT_DOUBLE_EQ(*ROW.kernelTimeUs, RESULT.kernelTimeUs);
}

/**
 * @test A kernel-only test records no transfer time: with no declared
 *       transfers there is no leg to time.
 */
TEST_F(PerfGpuHarnessTest, KernelOnlyRecordsNoTransferTime) {
  SaxpyFixtureData data;
  ub::PerfGpuCase perf{uniqueSuite("GpuKernelOnly") + ".NoTransfers", cfg_};
  perf.cudaWarmup(data.launch());

  const ub::PerfGpuResult RESULT = perf.cudaKernel(data.launch(), "saxpy").measure();

  EXPECT_DOUBLE_EQ(RESULT.transferTimeUs, 0.0);
  EXPECT_DOUBLE_EQ(RESULT.stats.transfers.h2dTimeUs, 0.0);
  EXPECT_DOUBLE_EQ(RESULT.stats.transfers.d2hTimeUs, 0.0);
  EXPECT_EQ(RESULT.stats.transfers.h2dBytes, 0U);
  EXPECT_DOUBLE_EQ(RESULT.totalTimeUs, RESULT.kernelTimeUs);

  const ub::PerfRow ROW = lastRow();
  ASSERT_TRUE(ROW.transferTimeUs.has_value());
  EXPECT_DOUBLE_EQ(*ROW.transferTimeUs, 0.0);
}

/* ----------------------------- Independent Values ----------------------------- */

namespace {

/// A spin of this many nanoseconds of the GPU's timer, the known length the time pins measure.
constexpr unsigned long long PIN_SPIN_NS = 200'000;

/**
 * @brief Pinned host and device buffers of @p h2d and @p d2h bytes, freed however the test
 *        leaves, those allocated before a failed one included; ok() once all four are.
 */
struct CopyBuffers {
  std::size_t h2dBytes;
  std::size_t d2hBytes;
  void* hostIn = nullptr;
  void* hostOut = nullptr;
  void* deviceIn = nullptr;
  void* deviceOut = nullptr;
  bool allocated = false; ///< All four allocations succeeded
  CopyBuffers(std::size_t h2d, std::size_t d2h) : h2dBytes(h2d), d2hBytes(d2h) {
    // A failed allocation stops the ones after it; each one made before it
    // stays set, for the destructor to free.
    allocated = cudaMallocHost(&hostIn, h2d) == cudaSuccess &&
                cudaMallocHost(&hostOut, d2h) == cudaSuccess &&
                cudaMalloc(&deviceIn, h2d) == cudaSuccess &&
                cudaMalloc(&deviceOut, d2h) == cudaSuccess;
    if (!allocated) {
      static_cast<void>(cudaGetLastError());
    }
  }
  ~CopyBuffers() {
    cudaFreeHost(hostIn);
    cudaFreeHost(hostOut);
    cudaFree(deviceIn);
    cudaFree(deviceOut);
  }
  CopyBuffers(const CopyBuffers&) = delete;
  CopyBuffers& operator=(const CopyBuffers&) = delete;
  [[nodiscard]] bool ok() const { return allocated; }
};

/** @brief A launch of a 1 us spin: a kernel the copies around it dwarf. */
void shortSpin(cudaStream_t s) { spinKernel<<<1, 1, 0, s>>>(1'000); }

} // namespace

/**
 * @test kernelTimeUs is one launch's time: a 200 us spin on the GPU's timer
 *       reads 0.9x to 1.5x of 200 us at 4 and at 16 cycles, so a time per
 *       repeat, not per launch, reads 4x or 16x and a spin cut short less
 */
TEST_F(PerfGpuHarnessTest, AKernelTimeIsItsSpinAtTwoCycleCounts) {
  const double SPIN_US = static_cast<double>(PIN_SPIN_NS) / 1000.0;
  for (const int CYCLES : {4, 16}) {
    ub::PerfConfig cfg = cfg_;
    cfg.cycles = CYCLES;
    cfg.repeats = 5;
    ub::PerfGpuCase perf{uniqueSuite("GpuPinSpin") + ".Spin", cfg};
    const ub::PerfGpuCase::KernelFn LAUNCH = [](cudaStream_t s) {
      spinKernel<<<1, 1, 0, s>>>(PIN_SPIN_NS);
    };
    perf.cudaWarmup(LAUNCH);
    const ub::PerfGpuResult RESULT = perf.cudaKernel(LAUNCH, "spin").measure();
    static_cast<void>(lastRow());
    EXPECT_GE(RESULT.kernelTimeUs, 0.9 * SPIN_US) << CYCLES << " cycles";
    EXPECT_LE(RESULT.kernelTimeUs, 1.5 * SPIN_US) << CYCLES << " cycles";
  }
}

/**
 * @test transferTimeUs is the sum of the two declared legs, and the device to
 *       host leg, four times the bytes of the other, takes the longer time
 */
TEST_F(PerfGpuHarnessTest, TheTransferTimeIsBothDeclaredLegs) {
  const CopyBuffers COPIES(std::size_t{4} << 20, std::size_t{16} << 20);
  ASSERT_TRUE(COPIES.ok()) << "pinned or device allocation failed";
  ub::PerfGpuCase perf{uniqueSuite("GpuPinLegs") + ".Copies", cfg_};
  perf.cudaWarmup(shortSpin);
  const ub::PerfGpuResult RESULT =
      perf.cudaKernel(shortSpin, "legs")
          .withHostToDevice(COPIES.hostIn, COPIES.deviceIn, COPIES.h2dBytes)
          .withDeviceToHost(COPIES.deviceOut, COPIES.hostOut, COPIES.d2hBytes)
          .measure();
  static_cast<void>(lastRow());
  const double H2D = RESULT.stats.transfers.h2dTimeUs;
  const double D2H = RESULT.stats.transfers.d2hTimeUs;
  EXPECT_DOUBLE_EQ(RESULT.transferTimeUs, H2D + D2H);
  EXPECT_GT(D2H, H2D) << "16 MiB back took no longer than 4 MiB out";
}

/**
 * @test With declared copies that dwarf the kernel, speedupVsCpu is the CPU
 *       baseline over the round trip (totalTimeUs), and far from the baseline
 *       over the kernel alone
 */
TEST_F(PerfGpuHarnessTest, TheSpeedupIsTheBaselineOverTheRoundTrip) {
  const CopyBuffers COPIES(std::size_t{8} << 20, std::size_t{8} << 20);
  ASSERT_TRUE(COPIES.ok()) << "pinned or device allocation failed";
  ub::PerfGpuCase perf{uniqueSuite("GpuPinSpeedup") + ".Copies", cfg_};
  std::vector<float> values(1 << 16, 1.0F);
  const ub::PerfResult CPU = perf.cpuBaseline([&values] {
    for (float& v : values) {
      v = v * 1.0001F + 0.5F;
    }
  });
  static_cast<void>(lastRow());
  perf.cudaWarmup(shortSpin);
  const ub::PerfGpuResult RESULT =
      perf.cudaKernel(shortSpin, "speedup")
          .withHostToDevice(COPIES.hostIn, COPIES.deviceIn, COPIES.h2dBytes)
          .withDeviceToHost(COPIES.deviceOut, COPIES.hostOut, COPIES.d2hBytes)
          .measure();
  static_cast<void>(lastRow());
  const double BASELINE = CPU.stats.median;
  ASSERT_GT(RESULT.totalTimeUs, 2.0 * RESULT.kernelTimeUs) << "the copies must dominate";
  EXPECT_NEAR(RESULT.speedupVsCpu, BASELINE / RESULT.totalTimeUs,
              1e-9 * BASELINE / RESULT.totalTimeUs);
  EXPECT_GT(std::abs(RESULT.speedupVsCpu - BASELINE / RESULT.kernelTimeUs),
            0.5 * BASELINE / RESULT.totalTimeUs)
      << "the speedup is the baseline over the kernel alone";
}

/* ----------------------------- Speedup ----------------------------- */

/**
 * @test A CPU baseline reaches the GPU cases of the same suite, whichever
 *       object measured it.
 */
TEST_F(PerfGpuHarnessTest, SpeedupUsesTheSuiteBaseline) {
  const std::string SUITE = uniqueSuite("GpuSuiteBaseline");
  SaxpyFixtureData data;

  // A separate PerfGpuCase per test case, as one TEST per case produces.
  ub::PerfGpuCase baselineCase{SUITE + ".CpuBaseline", cfg_};
  std::vector<float> x(ELEMENTS, 1.0F);
  std::vector<float> y(ELEMENTS, 2.0F);
  const ub::PerfResult CPU = baselineCase.cpuBaseline([&] {
    for (int i = 0; i < ELEMENTS; ++i) {
      y[i] = 2.0F * x[i] + y[i];
    }
  });
  (void)ub::PerfRegistry::instance().take();

  ub::PerfGpuCase gpuCase{SUITE + ".Kernel", cfg_};
  gpuCase.cudaWarmup(data.launch());
  const ub::PerfGpuResult RESULT = gpuCase.cudaKernel(data.launch(), "saxpy").measure();

  ASSERT_GT(CPU.stats.median, 0.0);
  EXPECT_NEAR(RESULT.speedupVsCpu, CPU.stats.median / RESULT.totalTimeUs, 1e-9);

  const ub::PerfRow ROW = lastRow();
  ASSERT_TRUE(ROW.speedupVsCpu.has_value());
  EXPECT_DOUBLE_EQ(*ROW.speedupVsCpu, RESULT.speedupVsCpu);
}

/** @test With no baseline anywhere in its suite, a GPU row leaves the speedup cell empty. */
TEST_F(PerfGpuHarnessTest, SpeedupCellIsEmptyWithoutBaseline) {
  SaxpyFixtureData data;
  ub::PerfGpuCase perf{uniqueSuite("GpuNoBaseline") + ".Kernel", cfg_};
  perf.cudaWarmup(data.launch());

  const ub::PerfGpuResult RESULT = perf.cudaKernel(data.launch(), "saxpy").measure();

  EXPECT_DOUBLE_EQ(RESULT.speedupVsCpu, 0.0);
  const ub::PerfRow ROW = lastRow();
  EXPECT_FALSE(ROW.speedupVsCpu.has_value())
      << "an unknown speedup must be an empty cell, not a number";
}

/**
 * @test The multi-GPU path reads the same suite baseline: each device's
 *       speedup is the baseline over its time, the result's total is their
 *       sum, and the row's speedupVsCpu is the baseline over the row's own
 *       wallMedian. No scaling efficiency is measured: the multiGpuEfficiency
 *       cell stays empty and MultiGpuMetrics::scalingEfficiency 0, with a
 *       baseline as without, so scalingQuality() is half the balance score.
 *       With one device the sum and the row's quotient agree; with more the
 *       row's stays the quotient
 */
TEST_F(PerfGpuHarnessTest, MultiGpuScalingUsesTheSuiteBaseline) {
  const std::string SUITE = uniqueSuite("GpuMultiBaseline");
  SaxpyFixtureData data;

  ub::PerfGpuCase baselineCase{SUITE + ".CpuBaseline", cfg_};
  std::vector<float> x(ELEMENTS, 1.0F);
  std::vector<float> y(ELEMENTS, 2.0F);
  const ub::PerfResult CPU = baselineCase.cpuBaseline([&] {
    for (int i = 0; i < ELEMENTS; ++i) {
      y[i] = 2.0F * x[i] + y[i];
    }
  });
  (void)ub::PerfRegistry::instance().take();

  ub::PerfGpuCase gpuCase{SUITE + ".MultiGpu", cfg_};
  const ub::PerfGpuCase::KernelFn LAUNCH = data.launch();
  const ub::MultiGpuResult RESULT =
      gpuCase.cudaKernelMultiGpu(1, [&LAUNCH](int, cudaStream_t s) { LAUNCH(s); }).measure();

  ASSERT_EQ(RESULT.perDevice.size(), 1U);
  ASSERT_GT(CPU.stats.median, 0.0);
  const double DEVICE_TIME = RESULT.perDevice[0].kernelTimeUs;
  EXPECT_NEAR(RESULT.totalSpeedupVsCpu, CPU.stats.median / DEVICE_TIME, 1e-9);
  ASSERT_TRUE(RESULT.aggregatedStats.multiGpu.has_value());
  const ub::MultiGpuMetrics& MGPU = *RESULT.aggregatedStats.multiGpu;
  EXPECT_EQ(MGPU.scalingEfficiency, 0.0) << "not measured";
  EXPECT_DOUBLE_EQ(MGPU.scalingQuality(), 0.5 / std::max(1.0, MGPU.loadImbalance));
  EXPECT_LE(MGPU.scalingQuality(), 0.5);

  const ub::PerfRow ROW = lastRow();
  ASSERT_TRUE(ROW.speedupVsCpu.has_value());
  EXPECT_NEAR(*ROW.speedupVsCpu, CPU.stats.median / ROW.stats.median,
              1e-9 * CPU.stats.median / ROW.stats.median);
  EXPECT_FALSE(ROW.multiGpuEfficiency.has_value())
      << "multiGpuEfficiency " << ROW.multiGpuEfficiency.value_or(-1.0);
}

/**
 * @test A multi-GPU row without a CPU baseline has neither a speedup nor a
 *       multiGpuEfficiency cell: no scaling efficiency is measured, and 0 is
 *       not an unknown
 */
TEST_F(PerfGpuHarnessTest, AMultiGpuRowWithoutABaselineHasNoEfficiencyCell) {
  SaxpyFixtureData data;
  ub::PerfGpuCase gpuCase{uniqueSuite("GpuMultiNoBaseline") + ".MultiGpu", cfg_};
  const ub::PerfGpuCase::KernelFn LAUNCH = data.launch();
  const ub::MultiGpuResult RESULT =
      gpuCase.cudaKernelMultiGpu(1, [&LAUNCH](int, cudaStream_t s) { LAUNCH(s); }).measure();
  ASSERT_TRUE(RESULT.aggregatedStats.multiGpu.has_value());
  const ub::PerfRow ROW = lastRow();
  EXPECT_FALSE(ROW.speedupVsCpu.has_value());
  EXPECT_FALSE(ROW.multiGpuEfficiency.has_value())
      << "multiGpuEfficiency " << ROW.multiGpuEfficiency.value_or(-1.0);
  ASSERT_TRUE(ROW.deviceCount.has_value());
  EXPECT_EQ(*ROW.deviceCount, 1);
}

/**
 * @test A suite whose cases measured two different baselines has no baseline
 *       to share: the GPU case reports no speedup, in either order, rather
 *       than whichever baseline ran last.
 */
TEST_F(PerfGpuHarnessTest, TwoBaselinesInASuiteLeaveTheSpeedupEmpty) {
  SaxpyFixtureData data;

  // The suite is ambiguous because two of its cases record a baseline,
  // whatever their medians are: a rule that kept either one would set the cell.
  const std::string CHEAP_FIRST_SUITE = uniqueSuite("GpuTwoBaselines");
  (void)recordBaseline(CHEAP_FIRST_SUITE, "CheapBaseline", 1);
  (void)recordBaseline(CHEAP_FIRST_SUITE, "ExpensiveBaseline", 8);
  const KernelOutcome CHEAP_FIRST = measureKernelCase(CHEAP_FIRST_SUITE, data);

  const std::string CHEAP_LAST_SUITE = uniqueSuite("GpuTwoBaselines");
  (void)recordBaseline(CHEAP_LAST_SUITE, "ExpensiveBaseline", 8);
  (void)recordBaseline(CHEAP_LAST_SUITE, "CheapBaseline", 1);
  const KernelOutcome CHEAP_LAST = measureKernelCase(CHEAP_LAST_SUITE, data);

  EXPECT_DOUBLE_EQ(CHEAP_FIRST.speedup, CHEAP_LAST.speedup)
      << "the speedup depends on which baseline case ran last";
  EXPECT_DOUBLE_EQ(CHEAP_FIRST.speedup, 0.0);
  EXPECT_FALSE(CHEAP_FIRST.cellSet) << "an ambiguous baseline must leave the cell empty";
  EXPECT_FALSE(CHEAP_LAST.cellSet) << "an ambiguous baseline must leave the cell empty";
}

/** @test A case's own baseline is used even where its suite's is ambiguous. */
TEST_F(PerfGpuHarnessTest, CaseBaselineWinsOverAnAmbiguousSuite) {
  SaxpyFixtureData data;
  const std::string SUITE = uniqueSuite("GpuOwnBaselineWins");
  (void)recordBaseline(SUITE, "CheapBaseline", 1);
  (void)recordBaseline(SUITE, "ExpensiveBaseline", 8);

  ub::PerfGpuCase gpuCase{SUITE + ".KernelWithOwnBaseline", cfg_};
  std::vector<float> x(ELEMENTS, 1.0F);
  std::vector<float> y(ELEMENTS, 2.0F);
  const ub::PerfResult OWN = gpuCase.cpuBaseline([&] {
    for (int i = 0; i < ELEMENTS; ++i) {
      y[i] = 2.0F * x[i] + y[i];
    }
  });
  (void)ub::PerfRegistry::instance().take();

  gpuCase.cudaWarmup(data.launch());
  const ub::PerfGpuResult RESULT = gpuCase.cudaKernel(data.launch(), "saxpy").measure();

  ASSERT_GT(OWN.stats.median, 0.0);
  EXPECT_NEAR(RESULT.speedupVsCpu, OWN.stats.median / RESULT.totalTimeUs, 1e-9);
  const ub::PerfRow ROW = lastRow();
  ASSERT_TRUE(ROW.speedupVsCpu.has_value());
  EXPECT_DOUBLE_EQ(*ROW.speedupVsCpu, RESULT.speedupVsCpu);
}

/** @test The ambiguity is reported once for a suite, naming it, not once per case. */
TEST_F(PerfGpuHarnessTest, AmbiguousSuiteBaselineIsReportedOncePerSuite) {
  SaxpyFixtureData data;
  const std::string SUITE = uniqueSuite("GpuAmbiguousWarning");
  (void)recordBaseline(SUITE, "CheapBaseline", 1);
  (void)recordBaseline(SUITE, "ExpensiveBaseline", 8);

  std::string captured;
  {
    vernier::bench::test::StderrCapture capture;
    (void)measureKernelCase(SUITE, data, "FirstKernel");
    (void)measureKernelCase(SUITE, data, "SecondKernel");
    captured = capture.text();
  }

  // The report itself is counted: other lines of the run name the suite's tests.
  const std::string REPORT = "suite " + SUITE + " measures a CPU baseline";
  std::size_t mentions = 0;
  for (std::size_t at = captured.find(REPORT); at != std::string::npos;
       at = captured.find(REPORT, at + REPORT.size())) {
    ++mentions;
  }
  EXPECT_EQ(mentions, 1U) << "stderr said:\n" << captured;
  EXPECT_NE(captured.find("cpuBaseline"), std::string::npos)
      << "the message must say what to do; stderr said:\n"
      << captured;
}

/* ----------------------------- Stability ----------------------------- */

/** @test A GPU row carries the stability verdict the console prints, not the defaults. */
TEST_F(PerfGpuHarnessTest, RowCarriesTheStabilityVerdict) {
  SaxpyFixtureData data;
  ub::PerfGpuCase perf{uniqueSuite("GpuStability") + ".Kernel", cfg_};
  perf.cudaWarmup(data.launch());

  const ub::PerfGpuResult RESULT = perf.cudaKernel(data.launch(), "saxpy").measure();

  const double THRESHOLD = ub::recommendedCVThreshold(cfg_);
  const ub::PerfRow ROW = lastRow();
  EXPECT_DOUBLE_EQ(ROW.cvThreshold, THRESHOLD);
  EXPECT_EQ(ROW.stable, RESULT.stats.cpuStats.cv < THRESHOLD);
  EXPECT_DOUBLE_EQ(ROW.stats.cv, RESULT.stats.cpuStats.cv);
}

/* ----------------------------- Rows ----------------------------- */

/** @test A CPU baseline runs on the calling thread: its row records one thread at --threads 4 */
TEST_F(PerfGpuHarnessTest, BaselineRowRecordsOneThread) {
  ub::PerfConfig cfg = cfg_;
  cfg.threads = 4;
  ub::PerfGpuCase perf{uniqueSuite("GpuRowThreads") + ".CpuBaseline", cfg};
  std::vector<float> x(ELEMENTS, 1.0F);
  std::vector<float> y(ELEMENTS, 2.0F);

  (void)perf.cpuBaseline([&] {
    for (int i = 0; i < ELEMENTS; ++i) {
      y[i] = 2.0F * x[i] + y[i];
    }
  });

  EXPECT_EQ(lastRow().threads, 1);
}

/** @test A kernel row keeps the one host thread that drove it at --threads 4 */
TEST_F(PerfGpuHarnessTest, KernelRowRecordsOneHostThread) {
  SaxpyFixtureData data;
  ub::PerfConfig cfg = cfg_;
  cfg.threads = 4;
  ub::PerfGpuCase perf{uniqueSuite("GpuRowThreads") + ".Kernel", cfg};
  perf.cudaWarmup(data.launch());

  (void)perf.cudaKernel(data.launch(), "saxpy").measure();

  EXPECT_EQ(lastRow().threads, 1);
}

namespace {

/** @brief Split a CSV line on commas (the names written here hold none). */
std::vector<std::string> splitCells(const std::string& line) {
  std::vector<std::string> cells(1);
  for (const char C : line) {
    if (C == ',') {
      cells.emplace_back();
    } else {
      cells.back() += C;
    }
  }
  return cells;
}

/**
 * @brief Write every waiting row through the CSV listener, as GoogleTest does
 *        at a test's end, and read the file back: one column -> cell map per
 *        row. A row whose cell count is not the header's fails the test.
 */
std::vector<std::map<std::string, std::string>> writeRowsAndRead() {
  static std::atomic<int> files{0};
  const std::string PATH = "/tmp/vernier_gpu_rows_" + std::to_string(::getpid()) + "_" +
                           std::to_string(files.fetch_add(1)) + ".csv";
  {
    ub::detail::CsvListener listener(PATH, /*includeProfile=*/false, /*includeGpu=*/true);
    listener.OnTestEnd(*::testing::UnitTest::GetInstance()->current_test_info());
  }
  std::ifstream in(PATH);
  std::string line;
  std::getline(in, line);
  const std::vector<std::string> NAMES = splitCells(line);
  std::vector<std::map<std::string, std::string>> rows;
  while (std::getline(in, line)) {
    const std::vector<std::string> CELLS = splitCells(line);
    EXPECT_EQ(CELLS.size(), NAMES.size()) << "a row without the header's columns: " << line;
    std::map<std::string, std::string> row;
    for (std::size_t i = 0; i < NAMES.size() && i < CELLS.size(); ++i) {
      row[NAMES[i]] = CELLS[i];
    }
    rows.push_back(row);
  }
  std::remove(PATH.c_str());
  return rows;
}

/** @brief A number as the CSV writer formats a row's statistics. */
std::string csvNumber(double value) {
  std::ostringstream out;
  out << value;
  return out.str();
}

} // namespace

/** @test A CPU baseline and a kernel measured by one case are written as two rows, each its own */
TEST_F(PerfGpuHarnessTest, BaselineAndKernelAreTwoRows) {
  SaxpyFixtureData data;
  const std::string CASE = uniqueSuite("GpuRows") + ".BaselineAndKernel";
  ub::PerfGpuCase perf{CASE, cfg_};
  std::vector<float> x(ELEMENTS, 1.0F);
  std::vector<float> y(ELEMENTS, 2.0F);

  const ub::PerfResult CPU = perf.cpuBaseline(
      [&] {
        for (int i = 0; i < ELEMENTS; ++i) {
          y[i] = 2.0F * x[i] + y[i];
        }
      },
      "cpu");
  perf.cudaWarmup(data.launch());
  const ub::PerfGpuResult GPU = perf.cudaKernel(data.launch(), "saxpy").measure();

  const std::vector<std::map<std::string, std::string>> ROWS = writeRowsAndRead();

  ASSERT_EQ(ROWS.size(), 2U);
  EXPECT_EQ(ROWS[0].at("test"), CASE + "/cpu");
  EXPECT_EQ(ROWS[0].at("threads"), "1");
  EXPECT_EQ(ROWS[0].at("wallMedian"), csvNumber(CPU.stats.median));
  EXPECT_EQ(ROWS[0].at("gpuModel"), "") << "the baseline row carries no GPU cells";
  EXPECT_EQ(ROWS[0].at("kernelTimeUs"), "");
  EXPECT_EQ(ROWS[1].at("test"), CASE + "/saxpy");
  EXPECT_EQ(ROWS[1].at("threads"), "1");
  EXPECT_EQ(ROWS[1].at("wallMedian"), csvNumber(GPU.stats.cpuStats.median));
  EXPECT_NE(ROWS[1].at("gpuModel"), "");
  // The kernel's speedup is over this case's own baseline, the first row.
  EXPECT_DOUBLE_EQ(GPU.speedupVsCpu, CPU.stats.median / GPU.totalTimeUs);
  EXPECT_EQ(ROWS[1].at("speedupVsCpu"), std::to_string(GPU.speedupVsCpu));
}

/* ----------------------------- Profiler Hooks ----------------------------- */

namespace {

/** @brief What one case's hooks saw. */
struct HookLog {
  std::string calls;          ///< 'b' per before hook, 'a' per after hook, in call order
  double afterMedianUs = 0.0; ///< The median the last after hook received
};

/** @brief Hooks that log into @p log and stamp the row, as the GPU guard's hooks do. */
void installLoggingHooks(ub::PerfGpuCase& pc, HookLog& log) {
  pc.setBeforeMeasureHook([&log](const ub::PerfGpuCase&) { log.calls += 'b'; });
  pc.setAfterMeasureHook([&log](const ub::PerfGpuCase&, const ub::GpuStats& s) {
    log.calls += 'a';
    log.afterMedianUs = s.cpuStats.median;
    ub::PerfRegistry::instance().updateProfileMeta("hook-log", "hook-log-dir");
  });
}

/** @brief Hook calls the probe backend saw, per test name. */
std::map<std::string, std::string>& probeCalls() {
  static std::map<std::string, std::string> calls;
  return calls;
}

/**
 * @brief The test whose probe capture runs, empty while none does: one
 *        capture at a time in the process, as gperftools runs its CPU profile.
 */
std::string& probeCaptureOwner() {
  static std::string owner;
  return owner;
}

/**
 * @brief A backend that records its hook calls, 'b' before, 'a' after, 'x'
 *        abort and 'r' for a start refused because another capture runs, and
 *        holds the process's one capture from its before hook to its after or
 *        abort hook: the registry path the GPU guard takes.
 */
class GpuHookProbe final : public ub::Profiler {
public:
  explicit GpuHookProbe(std::string testName) : testName_(std::move(testName)) {}
  std::string toolName() const noexcept override { return "gpu-hook-probe"; }
  std::string artifactDir() const noexcept override { return "probe-dir/" + testName_; }

  void beforeMeasure() override {
    if (!probeCaptureOwner().empty()) {
      probeCalls()[testName_] += 'r';
      return;
    }
    probeCaptureOwner() = testName_;
    probeCalls()[testName_] += 'b';
  }

  void afterMeasure(const ub::Stats& /*s*/) override {
    endCapture();
    probeCalls()[testName_] += 'a';
  }

  void abortMeasure() noexcept override {
    endCapture();
    try {
      probeCalls()[testName_] += 'x';
    } catch (...) {
      // Unrecorded: the missing 'x' fails the test that looks for it.
    }
  }

private:
  void endCapture() noexcept {
    if (probeCaptureOwner() == testName_) {
      probeCaptureOwner().clear();
    }
  }

  std::string testName_;
};

std::unique_ptr<ub::Profiler> makeGpuHookProbe(const ub::PerfConfig& /*cfg*/,
                                               const std::string& testName) {
  return std::make_unique<GpuHookProbe>(testName);
}

ub::EnvReport checkGpuHookProbe() {
  return ub::EnvReport{ub::EnvReport::Status::Ok, "test backend", ""};
}

} // namespace

VERNIER_REGISTER_PROFILER_BACKEND("gpu-hook-probe", makeGpuHookProbe, checkGpuHookProbe,
                                  "Registered by the GPU harness unit tests only.")

/**
 * @test A kernel measurement runs the before hook, then the after hook once its
 *       row is published, with the measured stats
 */
TEST_F(PerfGpuHarnessTest, HooksBracketAKernelMeasurement) {
  SaxpyFixtureData data;
  ub::PerfGpuCase perf{uniqueSuite("GpuHooksKernel") + ".Kernel", cfg_};
  HookLog log;
  installLoggingHooks(perf, log);
  perf.cudaWarmup(data.launch());

  const ub::PerfGpuResult RESULT = perf.cudaKernel(data.launch(), "saxpy").measure();

  EXPECT_EQ(log.calls, "ba");
  EXPECT_DOUBLE_EQ(log.afterMedianUs, RESULT.totalTimeUs);
  const ub::PerfRow ROW = lastRow();
  ASSERT_TRUE(ROW.profileTool.has_value()) << "the after hook did not stamp the published row";
  EXPECT_EQ(*ROW.profileTool, "hook-log");
}

/** @test A kernel builder that is never measured fires no hook */
TEST_F(PerfGpuHarnessTest, UnmeasuredBuilderFiresNoHook) {
  SaxpyFixtureData data;
  ub::PerfGpuCase perf{uniqueSuite("GpuHooksUnmeasured") + ".Kernel", cfg_};
  HookLog log;
  installLoggingHooks(perf, log);

  {
    const ub::CudaKernelBuilder BUILDER = perf.cudaKernel(data.launch(), "saxpy");
    static_cast<void>(BUILDER);
  }

  EXPECT_EQ(log.calls, "");
}

/** @test A CPU baseline is measured inside the hooks, and its row is stamped */
TEST_F(PerfGpuHarnessTest, HooksBracketABaseline) {
  ub::PerfGpuCase perf{uniqueSuite("GpuHooksBaseline") + ".CpuBaseline", cfg_};
  HookLog log;
  installLoggingHooks(perf, log);
  std::vector<float> x(ELEMENTS, 1.0F);
  std::vector<float> y(ELEMENTS, 2.0F);

  const ub::PerfResult CPU = perf.cpuBaseline([&] {
    for (int i = 0; i < ELEMENTS; ++i) {
      y[i] = 2.0F * x[i] + y[i];
    }
  });

  EXPECT_EQ(log.calls, "ba");
  EXPECT_DOUBLE_EQ(log.afterMedianUs, CPU.stats.median);
  const ub::PerfRow ROW = lastRow();
  ASSERT_TRUE(ROW.profileTool.has_value()) << "the after hook did not stamp the baseline row";
  EXPECT_EQ(*ROW.profileTool, "hook-log");
}

/**
 * @test A multi-GPU measurement is bracketed too, and its after hook gets the
 *       times of the device whose row is published
 */
TEST_F(PerfGpuHarnessTest, HooksBracketAMultiGpuMeasurement) {
  SaxpyFixtureData data;
  ub::PerfGpuCase perf{uniqueSuite("GpuHooksMulti") + ".MultiGpu", cfg_};
  HookLog log;
  installLoggingHooks(perf, log);
  const ub::PerfGpuCase::KernelFn LAUNCH = data.launch();

  const ub::MultiGpuResult RESULT =
      perf.cudaKernelMultiGpu(1, [&LAUNCH](int, cudaStream_t s) { LAUNCH(s); }).measure();

  ASSERT_EQ(RESULT.perDevice.size(), 1U);
  EXPECT_EQ(log.calls, "ba");
  EXPECT_DOUBLE_EQ(log.afterMedianUs, RESULT.perDevice[0].stats.cpuStats.median);
  const ub::PerfRow ROW = lastRow();
  ASSERT_TRUE(ROW.profileTool.has_value()) << "the after hook did not stamp the published row";
  EXPECT_EQ(*ROW.profileTool, "hook-log");
}

/**
 * @test Through the GPU guard's attach path, the selected backend brackets the
 *       window and the published row names the backend and its folder
 */
TEST_F(PerfGpuHarnessTest, GuardHooksStampTheRowWithTheBackend) {
  SaxpyFixtureData data;
  const std::string NAME = uniqueSuite("GpuHooksGuard") + ".Kernel";
  cfg_.profileTool = "gpu-hook-probe";
  ub::PerfGpuCase perf{NAME, cfg_};
  ub::attachGpuProfilerHooks(perf, cfg_);
  perf.cudaWarmup(data.launch());

  static_cast<void>(perf.cudaKernel(data.launch(), "saxpy").measure());

  EXPECT_EQ(probeCalls()[NAME], "ba");
  const ub::PerfRow ROW = lastRow();
  ASSERT_TRUE(ROW.profileTool.has_value()) << "the backend's after hook did not stamp the row";
  EXPECT_EQ(*ROW.profileTool, "gpu-hook-probe");
  ASSERT_TRUE(ROW.profileDir.has_value());
  EXPECT_EQ(*ROW.profileDir, "probe-dir/" + NAME);
}

/* ----------------------------- CUPTI Yield ----------------------------- */

namespace {

using vernier::bench::test::ScopedEnv;
using vernier::bench::test::ScopedGpuConfig;

/** @brief Clears, for one test, every variable that decides CUPTI's yield. */
struct YieldEnvCleared {
  ScopedEnv disable{"VERNIER_DISABLE_CUPTI", nullptr};
  ScopedEnv wrap{"VERNIER_EXTERNAL_WRAP", nullptr};
  ScopedEnv nsysSession{"NSYS_PROFILING_SESSION_ID", nullptr};
  ScopedEnv ncuSession{"NV_NSIGHT_INJECTION_PORT_BASE", nullptr};
};

/** @brief The stderr line the harness prints, once per process, when the collector stood down. */
constexpr const char* YIELD_LINE =
    "[gpu] in-process CUPTI collection disabled for this run (external Nsight session or "
    "VERNIER_DISABLE_CUPTI); CUPTI CSV columns will be empty.";

} // namespace

/**
 * @test Without a session every --profile spelling of Nsight still collects
 *       CUPTI records: a spelling starts no session
 */
TEST_F(PerfGpuHarnessTest, CuptiCollectsWithoutASessionWhateverTheSpelling) {
  const YieldEnvCleared CLEARED;
  SaxpyFixtureData data;
  const std::size_t PLAIN = cuptiLaunches(uniqueSuite("GpuCuptiPlain"), "", data);
  if (PLAIN == 0) {
    GTEST_SKIP() << "this build collects no CUPTI records";
  }
  EXPECT_EQ(PLAIN, batchCalls(cfg_.cycles));
  for (const char* tool : {"nsight", "nsys", "ncu"}) {
    EXPECT_EQ(cuptiLaunches(uniqueSuite("GpuCuptiSpelling"), tool, data), PLAIN)
        << "--profile " << tool << " without a session";
  }
}

/** @test Each kind of Nsight session stands the collector down */
TEST_F(PerfGpuHarnessTest, CuptiStandsDownUnderASession) {
  const YieldEnvCleared CLEARED;
  SaxpyFixtureData data;
  if (cuptiLaunches(uniqueSuite("GpuCuptiPlain"), "", data) == 0) {
    GTEST_SKIP() << "this build collects no CUPTI records";
  }
  const struct {
    const char* name;
    const char* value;
  } SESSIONS[] = {{"VERNIER_EXTERNAL_WRAP", "nsight"},
                  {"VERNIER_EXTERNAL_WRAP", "nsys"},
                  {"VERNIER_EXTERNAL_WRAP", "ncu"},
                  {"NSYS_PROFILING_SESSION_ID", "1017521"},
                  {"NV_NSIGHT_INJECTION_PORT_BASE", "49152"}};
  for (const auto& session : SESSIONS) {
    const ScopedEnv SET(session.name, session.value);
    EXPECT_EQ(cuptiLaunches(uniqueSuite("GpuCuptiSession"), "", data), 0U)
        << session.name << "=" << session.value;
  }
}

/* ----------------------------- Under Nsight Compute ----------------------------- */

namespace {

/** @brief The console line of a kernel row the harness did not time. */
std::string untimedLine(const std::string& testName) {
  return "[" + testName + "]  not timed: Nsight Compute (ncu) profiles this process\n";
}

/**
 * @brief Measures a transferring kernel, with a launch configuration, in a
 *        case of @p suite (which has a baseline), under whatever session the
 *        environment names; returns its row and what it printed to stdout.
 */
std::pair<ub::PerfRow, std::string>
measureUnderSession(const ub::PerfConfig& cfg, const std::string& suite, SaxpyFixtureData& data) {
  ub::PerfGpuCase perf{suite + ".Kernel", cfg};
  perf.cudaWarmup(data.launch());
  ::testing::internal::CaptureStdout();
  static_cast<void>(perf.cudaKernel(data.launch(), "saxpy")
                        .withLaunchConfig(dim3((ELEMENTS + BLOCK - 1) / BLOCK), dim3(BLOCK))
                        .withHostToDevice(data.hostX(), data.deviceX(), SaxpyFixtureData::bytes())
                        .withDeviceToHost(data.deviceY(), data.hostY(), SaxpyFixtureData::bytes())
                        .measure());
  std::string printed = ::testing::internal::GetCapturedStdout();
  auto row = ub::PerfRegistry::instance().take();
  EXPECT_TRUE(row.has_value()) << "the harness published no row";
  return {row.value_or(ub::PerfRow{}), printed};
}

} // namespace

/**
 * @test Under Nsight Compute, bench run's ncu route or an ncu wrap typed by
 *       hand, a kernel row's timing cells and the values computed from them
 *       stay empty and its console line says it is not timed, while the cells
 *       that are no timing stay; under Nsight Systems the row is timed
 */
TEST_F(PerfGpuHarnessTest, NsightComputeLeavesTheTimingCellsEmpty) {
  const YieldEnvCleared CLEARED;
  SaxpyFixtureData data;
  const struct {
    const char* name;
    const char* value;
    bool timed;
  } SESSIONS[] = {{"VERNIER_EXTERNAL_WRAP", "ncu", false},
                  {"NV_NSIGHT_INJECTION_PORT_BASE", "49152", false},
                  {"NSYS_PROFILING_SESSION_ID", "1017521", true}};
  for (const auto& session : SESSIONS) {
    const std::string SUITE = uniqueSuite("GpuUnderSession");
    static_cast<void>(recordBaseline(SUITE, "CpuBaseline", 4));
    const ScopedEnv SET(session.name, session.value);
    const auto [ROW, PRINTED] = measureUnderSession(cfg_, SUITE, data);
    const std::string WHAT = std::string(session.name) + "=" + session.value;
    EXPECT_EQ(ROW.timed, session.timed) << WHAT;
    EXPECT_EQ(ROW.kernelTimeUs.has_value(), session.timed) << WHAT;
    EXPECT_EQ(ROW.transferTimeUs.has_value(), session.timed) << WHAT;
    EXPECT_EQ(ROW.speedupVsCpu.has_value(), session.timed) << WHAT;
    EXPECT_EQ(ROW.memBandwidthGBs.has_value(), session.timed) << WHAT;
    EXPECT_EQ(PRINTED.find(untimedLine(SUITE + ".Kernel")) == std::string::npos, session.timed)
        << WHAT << ", stdout said:\n"
        << PRINTED;
    EXPECT_EQ(PRINTED.find(" us/call ") != std::string::npos, session.timed) << WHAT;
    // What is no timing stays.
    EXPECT_TRUE(ROW.gpuModel.has_value()) << WHAT;
    EXPECT_TRUE(ROW.occupancy.has_value()) << WHAT;
    EXPECT_EQ(ROW.h2dBytes, std::optional<std::size_t>(SaxpyFixtureData::bytes())) << WHAT;
    EXPECT_EQ(ROW.deviceCount, std::optional<int>(1)) << WHAT;
  }
}

/**
 * @test Under Nsight Compute a multi-GPU row leaves its speedup, its scaling
 *       efficiency and its kernel time empty, and its console block says it
 *       is not timed
 */
TEST_F(PerfGpuHarnessTest, NsightComputeLeavesTheMultiGpuCellsEmpty) {
  const YieldEnvCleared CLEARED;
  const ScopedEnv NCU("VERNIER_EXTERNAL_WRAP", "ncu");
  const std::string SUITE = uniqueSuite("GpuMultiUnderNcu");
  static_cast<void>(recordBaseline(SUITE, "CpuBaseline", 4));
  SaxpyFixtureData data;
  ub::PerfGpuCase gpuCase{SUITE + ".MultiGpu", cfg_};
  const ub::PerfGpuCase::KernelFn LAUNCH = data.launch();
  ::testing::internal::CaptureStdout();
  static_cast<void>(
      gpuCase.cudaKernelMultiGpu(1, [&LAUNCH](int, cudaStream_t s) { LAUNCH(s); }).measure());
  const std::string PRINTED = ::testing::internal::GetCapturedStdout();
  const ub::PerfRow ROW = lastRow();
  EXPECT_FALSE(ROW.timed);
  EXPECT_FALSE(ROW.kernelTimeUs.has_value());
  EXPECT_FALSE(ROW.speedupVsCpu.has_value());
  EXPECT_FALSE(ROW.multiGpuEfficiency.has_value());
  EXPECT_FALSE(ROW.p2pBandwidthGBs.has_value());
  EXPECT_EQ(ROW.deviceCount, std::optional<int>(1));
  EXPECT_NE(PRINTED.find("Not timed: Nsight Compute (ncu) profiles this process\n"),
            std::string::npos)
      << PRINTED;
  EXPECT_EQ(PRINTED.find("Scaling efficiency"), std::string::npos) << PRINTED;
}

/**
 * @test Each row names its device, on a timed row and on the untimed row
 *       Nsight Compute leaves: a plain measurement's row and result name the
 *       case's device when no withDeviceId() named another; a multi-GPU row's
 *       gpuModel and computeCapability are device 0's name and compute
 *       capability, and its deviceId stays empty
 */
TEST_F(PerfGpuHarnessTest, EachRowNamesItsDevice) {
  cudaDeviceProp prop{};
  ASSERT_EQ(cudaGetDeviceProperties(&prop, 0), cudaSuccess);
  const std::string MODEL = prop.name;
  const std::string CAPABILITY = std::to_string(prop.major) + "." + std::to_string(prop.minor);
  SaxpyFixtureData data;
  const ub::PerfGpuCase::KernelFn LAUNCH = data.launch();
  for (const bool UNDER_NCU : {false, true}) {
    SCOPED_TRACE(UNDER_NCU ? "under Nsight Compute" : "timed");
    const YieldEnvCleared CLEARED;
    std::optional<ScopedEnv> ncu;
    if (UNDER_NCU) {
      ncu.emplace("VERNIER_EXTERNAL_WRAP", "ncu");
    }
    ub::PerfGpuCase plain{uniqueSuite("GpuPlainRowDevice") + ".Kernel", cfg_};
    const int CASE_DEVICE = plain.gpuConfig().deviceId;
    plain.cudaWarmup(LAUNCH);
    const ub::PerfGpuResult RESULT = plain.cudaKernel(LAUNCH, "saxpy").measure();
    const ub::PerfRow ROW = lastRow();
    EXPECT_EQ(RESULT.deviceId, CASE_DEVICE);
    EXPECT_EQ(ROW.timed, !UNDER_NCU);
    EXPECT_EQ(ROW.deviceId, std::optional<int>(CASE_DEVICE));

    ub::PerfGpuCase multi{uniqueSuite("GpuMultiGpuNamesDevice") + ".MultiGpu", cfg_};
    static_cast<void>(
        multi.cudaKernelMultiGpu(1, [&LAUNCH](int, cudaStream_t s) { LAUNCH(s); }).measure());
    const ub::PerfRow MULTI_ROW = lastRow();
    EXPECT_EQ(MULTI_ROW.timed, !UNDER_NCU);
    EXPECT_EQ(MULTI_ROW.gpuModel, std::optional<std::string>(MODEL));
    EXPECT_EQ(MULTI_ROW.computeCapability, std::optional<std::string>(CAPABILITY));
    EXPECT_FALSE(MULTI_ROW.deviceId.has_value())
        << "a multi-GPU row names device " << MULTI_ROW.deviceId.value_or(-99);
  }
}

/** @test VERNIER_DISABLE_CUPTI set to a false spelling, in any case, or to nothing keeps it on */
TEST_F(PerfGpuHarnessTest, CuptiDisableZeroFalseOrEmptyKeepsCollecting) {
  const YieldEnvCleared CLEARED;
  SaxpyFixtureData data;
  const std::size_t PLAIN = cuptiLaunches(uniqueSuite("GpuCuptiPlain"), "", data);
  if (PLAIN == 0) {
    GTEST_SKIP() << "this build collects no CUPTI records";
  }
  for (const char* value : {"0", "false", "False", "no", "OFF", ""}) {
    const ScopedEnv SET("VERNIER_DISABLE_CUPTI", value);
    EXPECT_EQ(cuptiLaunches(uniqueSuite("GpuCuptiDisableOff"), "", data), PLAIN)
        << "VERNIER_DISABLE_CUPTI='" << value << "'";
  }
}

/** @test VERNIER_DISABLE_CUPTI=false does not keep the collector on inside a session */
TEST_F(PerfGpuHarnessTest, CuptiDisableFalseDoesNotOverrideASession) {
  const YieldEnvCleared CLEARED;
  SaxpyFixtureData data;
  if (cuptiLaunches(uniqueSuite("GpuCuptiPlain"), "", data) == 0) {
    GTEST_SKIP() << "this build collects no CUPTI records";
  }
  const ScopedEnv SESSION("NSYS_PROFILING_SESSION_ID", "1017521");
  for (const char* value : {"false", "no", "OFF"}) {
    const ScopedEnv DISABLE("VERNIER_DISABLE_CUPTI", value);
    EXPECT_EQ(cuptiLaunches(uniqueSuite("GpuCuptiFalseInSession"), "", data), 0U)
        << "VERNIER_DISABLE_CUPTI='" << value << "' in a session";
  }
}

/** @test VERNIER_DISABLE_CUPTI set to a true spelling, in any case, stands it down */
TEST_F(PerfGpuHarnessTest, CuptiDisableTrueSpellingsStandItDown) {
  const YieldEnvCleared CLEARED;
  SaxpyFixtureData data;
  if (cuptiLaunches(uniqueSuite("GpuCuptiPlain"), "", data) == 0) {
    GTEST_SKIP() << "this build collects no CUPTI records";
  }
  for (const char* value : {"1", "TRUE", "yes", "On"}) {
    const ScopedEnv DISABLE("VERNIER_DISABLE_CUPTI", value);
    EXPECT_EQ(cuptiLaunches(uniqueSuite("GpuCuptiDisableOn"), "", data), 0U)
        << "VERNIER_DISABLE_CUPTI='" << value << "'";
  }
}

/**
 * @test Any other VERNIER_DISABLE_CUPTI value stops the GPU case before it
 *       registers with CUPTI or touches the device: a configuration error that
 *       names the value and the accepted ones; a later case collects as usual
 */
TEST_F(PerfGpuHarnessTest, InvalidCuptiSettingIsAConfigurationError) {
  const YieldEnvCleared CLEARED;
  SaxpyFixtureData data;
  const std::size_t PLAIN = cuptiLaunches(uniqueSuite("GpuCuptiPlain"), "", data);
  {
    const ScopedEnv DISABLE("VERNIER_DISABLE_CUPTI", "maybe");
    try {
      const ub::PerfGpuCase PERF{uniqueSuite("GpuCuptiInvalid") + ".Kernel", cfg_};
      FAIL() << "the case was built with VERNIER_DISABLE_CUPTI='maybe'";
    } catch (const std::invalid_argument& e) {
      const std::string WHAT = e.what();
      EXPECT_EQ(WHAT.rfind("configuration: VERNIER_DISABLE_CUPTI='maybe' is not a boolean.", 0), 0U)
          << WHAT;
      EXPECT_NE(WHAT.find("1, true, yes or on"), std::string::npos) << WHAT;
    }
  }
  EXPECT_EQ(cuptiLaunches(uniqueSuite("GpuCuptiAfterInvalid"), "", data), PLAIN)
      << "a valid case after the rejected one collects as before";
}

/**
 * @test A collector built directly applies the same decision before it
 *       registers, and an explicit forceDisabled wins over the environment
 */
TEST_F(PerfGpuHarnessTest, CollectorAppliesTheSharedDecision) {
  const YieldEnvCleared CLEARED;
  if (!vernier::bench::CuptiCollector(false).isAvailable()) {
    GTEST_SKIP() << "this build has no CUPTI collector";
  }
  {
    const ScopedEnv SET("VERNIER_DISABLE_CUPTI", "0");
    EXPECT_TRUE(vernier::bench::CuptiCollector(false).isAvailable()) << "0 must not disable";
    EXPECT_FALSE(vernier::bench::CuptiCollector(true).isAvailable()) << "forceDisabled must win";
  }
  {
    const ScopedEnv SET("VERNIER_DISABLE_CUPTI", "1");
    EXPECT_FALSE(vernier::bench::CuptiCollector(false).isAvailable());
  }
  {
    const ScopedEnv SET("NSYS_PROFILING_SESSION_ID", "1017521");
    EXPECT_FALSE(vernier::bench::CuptiCollector(false).isAvailable()) << "a session must win";
  }
  {
    const ScopedEnv SET("VERNIER_DISABLE_CUPTI", "maybe");
    EXPECT_THROW(vernier::bench::CuptiCollector(false), std::invalid_argument)
        << "an invalid value must be rejected";
    EXPECT_FALSE(vernier::bench::CuptiCollector(true).isAvailable())
        << "forceDisabled must win without reading the value";
  }
}

/* ----------------------------- CUPTI's Activity Kinds ----------------------------- */

namespace {

/// CUPTI's kernel records, the kind the collector records kernels with.
constexpr CUpti_ActivityKind KERNEL_RECORDS = CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL;
/// CUPTI's unified-memory counters.
constexpr CUpti_ActivityKind UM_COUNTERS = CUPTI_ACTIVITY_KIND_UNIFIED_MEMORY_COUNTER;

/**
 * @brief The steps of one CUPTI window that switches @p kind, as CuptiSteps
 *        records them: in fake_cupti's log form ("register", "enable 10",
 *        "disable 10", "finalize"), each followed by " after " and the
 *        measured callable's calls made before it. The window opens after
 *        @p opened calls and closes after @p closed.
 */
std::vector<std::string> windowSteps(CUpti_ActivityKind kind, long opened, long closed) {
  const std::string KIND = std::to_string(static_cast<int>(kind));
  const std::string OPENED = " after " + std::to_string(opened);
  const std::string CLOSED = " after " + std::to_string(closed);
  return {"register" + OPENED, "enable " + KIND + OPENED, "disable " + KIND + CLOSED,
          "finalize" + CLOSED};
}

/**
 * @brief What the program's cuptiActivityRegisterCallbacks,
 *        cuptiActivityEnable, cuptiActivityDisable and cuptiFinalize (below)
 *        note while a CuptiSteps records. Never destroyed: CUPTI may be
 *        called until the process exits.
 */
struct CuptiStepState {
  std::mutex mtx;
  bool recording{false};
  std::vector<std::string> steps;
  std::atomic<long> calls{0};
};

CuptiStepState& cuptiStepState() {
  static CuptiStepState* const STATE = new CuptiStepState;
  return *STATE;
}

/** @brief Notes @p step and the calls made before it, while a CuptiSteps records. */
void noteCuptiStep(const std::string& step) {
  CuptiStepState& state = cuptiStepState();
  const std::lock_guard<std::mutex> GUARD(state.mtx);
  if (state.recording) {
    state.steps.push_back(step + " after " + std::to_string(state.calls.load()));
  }
}

/**
 * @brief For its scope, the collector's CUPTI steps (attach, a kind on or off,
 *        detach, as windowSteps() writes them), in order, each with the count
 *        of countCall() calls made by then: the measured callable calls
 *        countCall() once per call, so a step's count says which launches
 *        came before it, without a clock.
 */
class CuptiSteps {
public:
  CuptiSteps() {
    CuptiStepState& state = cuptiStepState();
    const std::lock_guard<std::mutex> GUARD(state.mtx);
    state.steps.clear();
    state.calls.store(0);
    state.recording = true;
  }

  ~CuptiSteps() {
    CuptiStepState& state = cuptiStepState();
    const std::lock_guard<std::mutex> GUARD(state.mtx);
    state.recording = false;
  }

  CuptiSteps(const CuptiSteps&) = delete;
  CuptiSteps& operator=(const CuptiSteps&) = delete;

  /** @brief Counts one call of the measured callable. */
  static void countCall() { cuptiStepState().calls.fetch_add(1); }

  /** @brief The callable's calls so far. */
  [[nodiscard]] long calls() const { return cuptiStepState().calls.load(); }

  /** @brief The steps so far. */
  [[nodiscard]] std::vector<std::string> steps() const {
    CuptiStepState& state = cuptiStepState();
    const std::lock_guard<std::mutex> GUARD(state.mtx);
    return state.steps;
  }
};

/** @brief libcupti's @p name, the one the program's definition passes on to. */
template <typename Fn> Fn nextCupti(const char* name) {
  void* next = dlsym(RTLD_NEXT, name);
  if (next == nullptr) {
    std::fprintf(stderr, "PerfGpuHarness_uTest: no %s after the test program's\n", name);
    std::abort();
  }
  return reinterpret_cast<Fn>(next);
}

} // namespace

// The program's cuptiActivityRegisterCallbacks, cuptiActivityEnable,
// cuptiActivityDisable, cuptiActivityFlushAll and cuptiFinalize. libbench_cuda
// imports them from libcupti, and the dynamic linker binds an import to the
// program's own definition before any library's, so the collector's calls
// arrive here and are passed on to libcupti's: the attach, the kinds and the
// detach are noted while a CuptiSteps records, and the flush and the detach
// in the recorder's trace, among its CUDA calls. The harness has no hook for
// this.
extern "C" __attribute__((visibility("default"))) CUptiResult CUPTIAPI
cuptiActivityRegisterCallbacks(CUpti_BuffersCallbackRequestFunc requested,
                               CUpti_BuffersCallbackCompleteFunc completed) {
  using Fn =
      CUptiResult(CUPTIAPI*)(CUpti_BuffersCallbackRequestFunc, CUpti_BuffersCallbackCompleteFunc);
  static const Fn REAL = nextCupti<Fn>("cuptiActivityRegisterCallbacks");
  noteCuptiStep("register");
  return REAL(requested, completed);
}

extern "C" __attribute__((visibility("default"))) CUptiResult CUPTIAPI
cuptiActivityEnable(CUpti_ActivityKind kind) {
  using Fn = CUptiResult(CUPTIAPI*)(CUpti_ActivityKind);
  static const Fn REAL = nextCupti<Fn>("cuptiActivityEnable");
  noteCuptiStep("enable " + std::to_string(static_cast<int>(kind)));
  return REAL(kind);
}

extern "C" __attribute__((visibility("default"))) CUptiResult CUPTIAPI
cuptiActivityDisable(CUpti_ActivityKind kind) {
  using Fn = CUptiResult(CUPTIAPI*)(CUpti_ActivityKind);
  static const Fn REAL = nextCupti<Fn>("cuptiActivityDisable");
  noteCuptiStep("disable " + std::to_string(static_cast<int>(kind)));
  return REAL(kind);
}

extern "C" __attribute__((visibility("default"))) CUptiResult CUPTIAPI
cuptiActivityFlushAll(uint32_t flag) {
  using Fn = CUptiResult(CUPTIAPI*)(uint32_t);
  static const Fn REAL = nextCupti<Fn>("cuptiActivityFlushAll");
  vernier::bench::test::traceCall("cuptiActivityFlushAll");
  return REAL(flag);
}

extern "C" __attribute__((visibility("default"))) CUptiResult CUPTIAPI cuptiFinalize() {
  using Fn = CUptiResult(CUPTIAPI*)();
  static const Fn REAL = nextCupti<Fn>("cuptiFinalize");
  noteCuptiStep("finalize");
  vernier::bench::test::traceCall("cuptiFinalize");
  return REAL();
}

/* ----------------------------- CUPTI and Concurrent Kernels ----------------------------- */

namespace {

/// How long each of the fork/join launch's two kernels spins on the GPU.
constexpr unsigned long long FORK_SPIN_NS = 200'000;

/**
 * @brief A launch that forks the stream it is given onto a second stream,
 *        spins one kernel on each and joins back: it takes one spin when the
 *        two kernels overlap and two when they run one after the other. Owns
 *        the second stream and the two events.
 */
class ForkJoinLaunch {
public:
  ForkJoinLaunch() {
    cudaStreamCreateWithFlags(&side_, cudaStreamNonBlocking);
    cudaEventCreateWithFlags(&fork_, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&join_, cudaEventDisableTiming);
  }

  ~ForkJoinLaunch() {
    cudaEventDestroy(join_);
    cudaEventDestroy(fork_);
    cudaStreamDestroy(side_);
  }

  ForkJoinLaunch(const ForkJoinLaunch&) = delete;
  ForkJoinLaunch& operator=(const ForkJoinLaunch&) = delete;

  /** @brief The measured launch. */
  [[nodiscard]] ub::PerfGpuCase::KernelFn launch() const {
    return [side = side_, fork = fork_, join = join_](cudaStream_t s) {
      cudaEventRecord(fork, s);
      cudaStreamWaitEvent(side, fork, 0);
      spinKernel<<<1, 1, 0, s>>>(FORK_SPIN_NS);
      spinKernel<<<1, 1, 0, side>>>(FORK_SPIN_NS);
      cudaEventRecord(join, side);
      cudaStreamWaitEvent(s, join, 0);
    };
  }

private:
  cudaStream_t side_ = nullptr;
  cudaEvent_t fork_ = nullptr;
  cudaEvent_t join_ = nullptr;
};

} // namespace

/**
 * @test Kernels a launch runs on two streams at once are recorded with CUPTI's
 *       CONCURRENT_KERNEL kind, under which they still run at the same time
 *       (the KERNEL kind would serialize them, cupti_activity.h), and only in
 *       the batch: for a fork/join of two spins CUPTI is attached and the kind
 *       switched on after the timed calls, the kind switched off and CUPTI
 *       detached after the batch, whose records hold both kernels of each of
 *       its calls. No timed launch runs under kernel records, so none is timed
 *       one kernel after the other
 */
TEST_F(PerfGpuHarnessTest, AForkJoinIsRecordedWithTheConcurrentKind) {
  const YieldEnvCleared CLEARED;
  if (!ub::CuptiCollector(false).isAvailable()) {
    GTEST_SKIP() << "this build collects no CUPTI records";
  }
  ub::PerfConfig cfg = cfg_;
  cfg.cycles = 10;
  cfg.repeats = 5;
  const ForkJoinLaunch FORK_JOIN;
  const ub::PerfGpuCase::KernelFn LAUNCH = FORK_JOIN.launch();
  ub::PerfGpuCase perf{uniqueSuite("GpuCuptiConcurrent") + ".ForkJoin", cfg};
  perf.cudaWarmup(LAUNCH);
  const CuptiSteps STEPS;
  const ub::PerfGpuResult RESULT = perf.cudaKernel(
                                           [&LAUNCH](cudaStream_t s) {
                                             CuptiSteps::countCall();
                                             LAUNCH(s);
                                           },
                                           "fork_join")
                                       .measure();
  static_cast<void>(lastRow());
  const long TIMED = static_cast<long>(cfg.cycles) * cfg.repeats;
  const long BATCH = static_cast<long>(batchCalls(cfg.cycles));
  EXPECT_EQ(STEPS.steps(), windowSteps(KERNEL_RECORDS, TIMED, TIMED + BATCH));
  EXPECT_EQ(RESULT.stats.cupti.kernelLaunches, 2 * batchCalls(cfg.cycles))
      << "the collector's batch did not record both kernels of each of its calls";
}

/* ----------------------------- CUPTI Statements ----------------------------- */

namespace {

/// The CSV columns filled from CUPTI, as the run names them when they stay empty.
constexpr const char* CUPTI_CELLS = "cuptiKernelLaunches, cuptiRegistersMedian, "
                                    "cuptiRegistersMax, cuptiStaticSmemBytes and "
                                    "cuptiDynamicSmemBytes";

/**
 * @brief Measures the kernel in two cases of this process, then writes to
 *        stderr how many lines were @p statement, how many stderr lines said
 *        the CUPTI cells stay empty, and how many rows had CUPTI cells, and
 *        exits 0.
 */
[[noreturn]] void reportCuptiStatements(const ub::PerfConfig& cfg, const std::string& statement) {
  std::size_t filledRows = 0;
  std::string captured;
  {
    SaxpyFixtureData data;
    vernier::bench::test::StderrCapture capture;
    for (int i = 0; i < 2; ++i) {
      ub::PerfGpuCase perf{uniqueSuite("GpuCuptiStatement") + ".Kernel", cfg};
      perf.cudaWarmup(data.launch());
      static_cast<void>(perf.cudaKernel(data.launch(), "saxpy").measure());
      const std::optional<ub::PerfRow> ROW = ub::PerfRegistry::instance().take();
      if (ROW.has_value() && ROW->cuptiKernelLaunches.has_value()) {
        ++filledRows;
      }
    }
    captured = capture.text();
  }
  std::size_t statements = 0;
  std::size_t emptyCuptiLines = 0;
  std::size_t from = 0;
  while (from < captured.size()) {
    std::size_t end = captured.find('\n', from);
    if (end == std::string::npos) {
      end = captured.size();
    }
    const std::string LINE = captured.substr(from, end - from);
    statements += (LINE == statement) ? 1 : 0;
    emptyCuptiLines +=
        (LINE.find(std::string(CUPTI_CELLS) + " stay empty.") != std::string::npos) ? 1 : 0;
    from = end + 1;
  }
  std::fprintf(stderr, "statements=%zu emptyCuptiLines=%zu filledRows=%zu\n", statements,
               emptyCuptiLines, filledRows);
  std::exit(0);
}

} // namespace

/**
 * @test A CUPTI batch in which CUPTI recorded no kernel launch is said for its
 *       test, naming the cells it leaves empty, and they are empty
 */
TEST_F(PerfGpuHarnessTest, AWindowWithoutAKernelRecordIsStatedForItsTest) {
  const YieldEnvCleared CLEARED;
  if (!ub::CuptiCollector(false).isAvailable()) {
    GTEST_SKIP() << "this build collects no CUPTI records";
  }
  const std::string NAME = uniqueSuite("GpuCuptiNoLaunch") + ".Kernel";
  ub::PerfGpuCase perf{NAME, cfg_};
  std::string captured;
  {
    vernier::bench::test::StderrCapture capture;
    static_cast<void>(perf.cudaKernel([](cudaStream_t) {}, "nothing").measure());
    captured = capture.text();
  }
  const ub::PerfRow ROW = lastRow();
  EXPECT_FALSE(ROW.cuptiKernelLaunches.has_value());
  EXPECT_FALSE(ROW.cuptiRegistersMedian.has_value());
  const std::string LINE = "[gpu] CUPTI recorded no kernel launch in " + NAME +
                           "'s CUPTI batch, so its " + CUPTI_CELLS + " stay empty.";
  EXPECT_NE(captured.find(LINE), std::string::npos) << "stderr said:\n" << captured;
}

/** @brief Same fixture, named so GoogleTest schedules the death test first. */
using PerfGpuHarnessDeathTest = PerfGpuHarnessTest;

/**
 * @test Where CUPTI collects, the collector fills both rows' CUPTI cells and
 *       states nothing. In a GPU build without CUPTI the same case expects the
 *       collector's reason stated once per process, naming the cells it leaves
 *       empty, and those cells empty
 */
TEST_F(PerfGpuHarnessDeathTest, ACollectorThatCollectsFillsItsCellsAndStatesNothing) {
  const YieldEnvCleared CLEARED;
  const ub::CuptiCollector PROBE(false);
  const std::string STATEMENT =
      "[gpu] " + PROBE.unavailableReason() + ": " + CUPTI_CELLS + " stay empty.";
  const std::string EXPECTED = PROBE.isAvailable() ? "statements=0 emptyCuptiLines=0 filledRows=2"
                                                   : "statements=1 emptyCuptiLines=1 filledRows=0";

  // "threadsafe" re-executes the test binary for the child, so the
  // once-per-process state starts clear whatever ran before in this process;
  // the default style forks, which would also inherit an initialised CUDA.
  const std::string SAVED_STYLE = GTEST_FLAG_GET(death_test_style);
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(reportCuptiStatements(cfg_, STATEMENT), ::testing::ExitedWithCode(0), EXPECTED);
  GTEST_FLAG_SET(death_test_style, SAVED_STYLE);
}

/**
 * @test A collector that stands down is said once per process, however many
 *       cases measure: the line once, no other CUPTI statement, no CUPTI cell
 *       filled
 */
TEST_F(PerfGpuHarnessDeathTest, ACollectorThatStandsDownIsStatedOncePerProcess) {
  const YieldEnvCleared CLEARED;
  const ScopedEnv DISABLE("VERNIER_DISABLE_CUPTI", "1");
  // "threadsafe" re-executes the test binary for the child, so no stand-down
  // before this case has said the line in the process that counts it.
  const std::string SAVED_STYLE = GTEST_FLAG_GET(death_test_style);
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(reportCuptiStatements(cfg_, YIELD_LINE), ::testing::ExitedWithCode(0),
              "statements=1 emptyCuptiLines=0 filledRows=0");
  GTEST_FLAG_SET(death_test_style, SAVED_STYLE);
}

namespace {

/**
 * @brief In a process of its own: two kernel rows under Nsight Compute, and
 *        how often the run said why their cells stay empty; exits 0.
 */
[[noreturn]] void reportUntimedStatements(const ub::PerfConfig& cfg) {
  std::string captured;
  {
    SaxpyFixtureData data;
    vernier::bench::test::StderrCapture capture;
    for (int i = 0; i < 2; ++i) {
      ub::PerfGpuCase perf{uniqueSuite("GpuUntimedStatement") + ".Kernel", cfg};
      perf.cudaWarmup(data.launch());
      static_cast<void>(perf.cudaKernel(data.launch(), "saxpy").measure());
      static_cast<void>(ub::PerfRegistry::instance().take());
    }
    captured = capture.text();
  }
  const std::string STATEMENT =
      "[bench] Nsight Compute (ncu) profiles this process, and its instrumentation adds to what "
      "host timers and CUDA events measure, so no measurement is timed: every row's "
      "wallMedian, wallP10, wallP90, wallP99, wallP999, wallMin, wallMax, wallMean, wallStddev, "
      "wallCV, callsPerSecond and stable cells stay empty, and so do a GPU row's kernelTimeUs, "
      "transferTimeUs, speedupVsCpu, memBandwidthGBs, multiGpuEfficiency and p2pBandwidthGBs. "
      "ncu's own measurements are in its report.\n";
  std::size_t statements = 0;
  for (std::size_t at = captured.find(STATEMENT); at != std::string::npos;
       at = captured.find(STATEMENT, at + 1)) {
    ++statements;
  }
  std::fprintf(stderr, "untimed statements=%zu\n", statements);
  std::exit(0);
}

} // namespace

/** @test Why the cells stay empty under Nsight Compute is said once per process */
TEST_F(PerfGpuHarnessDeathTest, NsightComputeIsStatedOncePerProcess) {
  const YieldEnvCleared CLEARED;
  const ScopedEnv NCU("VERNIER_EXTERNAL_WRAP", "ncu");
  const std::string SAVED_STYLE = GTEST_FLAG_GET(death_test_style);
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(reportUntimedStatements(cfg_), ::testing::ExitedWithCode(0), "untimed statements=1");
  GTEST_FLAG_SET(death_test_style, SAVED_STYLE);
}

/* ----------------------------- NVML Cells ----------------------------- */

namespace {

/** @brief True when @p line names @p column as a whole word. */
bool namesColumn(const std::string& line, const std::string& column) {
  const auto WORD = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0; };
  for (std::size_t at = line.find(column); at != std::string::npos;
       at = line.find(column, at + 1)) {
    const std::size_t END = at + column.size();
    if ((at == 0 || !WORD(line[at - 1])) && (END == line.size() || !WORD(line[END]))) {
      return true;
    }
  }
  return false;
}

/** @brief True when @p text ends with @p tail. */
bool endsWith(const std::string& text, const std::string& tail) {
  return text.size() >= tail.size() &&
         text.compare(text.size() - tail.size(), tail.size(), tail) == 0;
}

/**
 * @brief True when @p text has a "[gpu] ... stay empty." (or "stays empty.")
 *        line naming @p column.
 */
bool statedEmpty(const std::string& text, const std::string& column) {
  std::size_t from = 0;
  while (from < text.size()) {
    std::size_t end = text.find('\n', from);
    if (end == std::string::npos) {
      end = text.size();
    }
    const std::string LINE = text.substr(from, end - from);
    const bool STATEMENT = LINE.rfind("[gpu] ", 0) == 0 &&
                           (endsWith(LINE, " stay empty.") || endsWith(LINE, " stays empty."));
    if (STATEMENT && namesColumn(LINE, column)) {
      return true;
    }
    from = end + 1;
  }
  return false;
}

/**
 * @brief Measures the kernel in a case of this process and writes to stderr
 *        what is wrong with the row's NVML cells, then exits 0: a cell that is
 *        0 where 0 is not a reading, an empty cell no statement names, or a
 *        named cell that is filled.
 */
[[noreturn]] void reportNvmlCells(const ub::PerfConfig& cfg) {
  std::optional<ub::PerfRow> row;
  std::string captured;
  {
    SaxpyFixtureData data;
    vernier::bench::test::StderrCapture capture;
    ub::PerfGpuCase perf{uniqueSuite("GpuNvmlCells") + ".Kernel", cfg};
    perf.cudaWarmup(data.launch());
    static_cast<void>(perf.cudaKernel(data.launch(), "saxpy").measure());
    row = ub::PerfRegistry::instance().take();
    captured = capture.text();
  }
  std::vector<std::string> problems;
  if (!row.has_value()) {
    problems.emplace_back("no row");
  } else {
    const auto CHECK = [&](const char* column, bool filled, bool zero) {
      const bool STATED = statedEmpty(captured, column);
      if (filled && zero) {
        problems.push_back(std::string(column) + " is 0");
      }
      if (filled && STATED) {
        problems.push_back(std::string(column) + " is filled and stated empty");
      }
      if (!filled && !STATED) {
        problems.push_back(std::string(column) + " is empty and unstated");
      }
    };
    CHECK("smClockMHz", row->smClockMHz.has_value(), row->smClockMHz.value_or(1) == 0);
    CHECK("throttling", row->throttling.has_value(), false);
    CHECK("powerDrawW", row->powerDrawW.has_value(), row->powerDrawW.value_or(1.0) == 0.0);
    CHECK("powerLimitW", row->powerLimitW.has_value(), row->powerLimitW.value_or(1.0) == 0.0);
    CHECK("temperatureC", row->temperatureC.has_value(), row->temperatureC.value_or(1) == 0);
    CHECK("temperatureDeltaC", row->temperatureDeltaC.has_value(), false);
  }
  std::string summary;
  for (const std::string& p : problems) {
    summary += (summary.empty() ? "" : "; ") + p;
  }
  std::fprintf(stderr, "nvml cell problems: %s\n", summary.empty() ? "none" : summary.c_str());
  std::exit(0);
}

} // namespace

/**
 * @test A kernel row's NVML cells are readings or stated empty: none is 0
 *       where 0 is not a reading, every empty one is named by a statement of
 *       the run, and no named one is filled
 */
TEST_F(PerfGpuHarnessDeathTest, NvmlCellsAreReadingsOrStatedEmpty) {
  // A fresh process, so this run's once-per-process statements are its own.
  const std::string SAVED_STYLE = GTEST_FLAG_GET(death_test_style);
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(reportNvmlCells(cfg_), ::testing::ExitedWithCode(0), "nvml cell problems: none");
  GTEST_FLAG_SET(death_test_style, SAVED_STYLE);
}

/**
 * @test NVML, where this build has it and it initializes, finds the CUDA
 *       device by the UUID the harness looks it up by
 */
TEST_F(PerfGpuHarnessTest, NvmlFindsTheCudaDeviceByItsUuid) {
  // Device 0: the one the harness measures on unless --gpu-device says otherwise.
  cudaDeviceProp prop{};
  ASSERT_EQ(cudaGetDeviceProperties(&prop, 0), cudaSuccess);
  const std::string UUID = ub::nvml_telemetry::uuidText(prop.uuid.bytes);
  const ub::nvml_telemetry::Session SESSION(true, UUID);
  const std::string& REASON = SESSION.unavailableReason();
  if (COMPAT_NVML_AVAILABLE == 0 || REASON.rfind("NVML did not initialize", 0) == 0) {
    GTEST_SKIP() << REASON;
  }
  EXPECT_TRUE(SESSION.ready()) << UUID << ": " << REASON;
}

/* ----------------------------- Unified Memory Cells ----------------------------- */

namespace {

/// The CSV columns of the unified-memory counters.
const std::vector<std::string> UM_COLUMNS = {"umPageFaults", "umH2DMigrations", "umD2HMigrations",
                                             "umMigrationTimeUs", "umThrashing"};

/** @brief What parseGpuFlags() makes of @p flags, as a GPU benchmark's main() parses them. */
ub::PerfGpuConfig parsedGpuFlags(const std::vector<std::string>& flags) {
  std::vector<std::string> args{"bench"};
  args.insert(args.end(), flags.begin(), flags.end());
  std::vector<char*> argv;
  argv.reserve(args.size());
  for (std::string& arg : args) {
    argv.push_back(arg.data());
  }
  int argc = static_cast<int>(argv.size());
  ub::PerfGpuConfig parsed;
  ub::parseGpuFlags(parsed, &argc, argv.data());
  return parsed;
}

/** @brief A GPU config whose caller asks for unified-memory counters in code. */
ub::PerfGpuConfig programmaticCapture() {
  ub::PerfGpuConfig cfg;
  cfg.captureUnifiedMemory = true;
  return cfg;
}

/** @brief True when @p row carries any unified-memory field. */
bool hasUnifiedMemoryField(const ub::PerfRow& row) {
  return row.umPageFaults.has_value() || row.umH2DMigrations.has_value() ||
         row.umD2HMigrations.has_value() || row.umMigrationTimeUs.has_value() ||
         row.umThrashing.has_value();
}

/** @brief The recorded failures of the unified-memory request: unsupported, for the whole run. */
std::size_t unifiedMemoryFailures() {
  std::size_t count = 0;
  for (const ub::ProfileFailure& failure : ub::ProfilerRegistry::instance().failures()) {
    count += failure.backend == "capture-um" && failure.test.empty() &&
                     failure.result.cause == ub::ReadinessCause::UNSUPPORTED
                 ? 1
                 : 0;
  }
  return count;
}

/**
 * @brief Why this device records no unified-memory counters, in the
 *        collector's words (it is unavailable, or CUPTI refused the counters),
 *        from one window of a collector asked for them; empty when nothing
 *        refused them. A collector that records none without a reason is not
 *        a device that cannot: the tests that ask then expect the counters.
 */
std::string unifiedMemoryRefusedHere() {
  ub::CuptiCollector probe(false);
  probe.collectUnifiedMemory(true);
  probe.start();
  probe.stop();
  return probe.isAvailable() ? probe.unifiedMemoryRefusal() : probe.unavailableReason();
}

/** @brief The name CUDA gives device 0, the device these tests measure on. */
std::string deviceZeroName() {
  cudaDeviceProp prop{};
  return cudaGetDeviceProperties(&prop, 0) == cudaSuccess ? std::string(prop.name) : std::string();
}

/**
 * @brief The lines of @p text that name all five um* columns, and of those,
 *        the ones that start with @p prefix.
 */
std::pair<std::size_t, std::size_t> linesNamingTheCells(const std::string& text,
                                                        const std::string& prefix) {
  std::size_t naming = 0;
  std::size_t prefixed = 0;
  std::size_t from = 0;
  while (from < text.size()) {
    std::size_t end = text.find('\n', from);
    if (end == std::string::npos) {
      end = text.size();
    }
    const std::string LINE = text.substr(from, end - from);
    bool namesEveryCell = true;
    for (const std::string& column : UM_COLUMNS) {
      namesEveryCell = namesEveryCell && namesColumn(LINE, column);
    }
    if (namesEveryCell) {
      ++naming;
      prefixed += LINE.rfind(prefix, 0) == 0 ? 1 : 0;
    }
    from = end + 1;
  }
  return {naming, prefixed};
}

/** @brief The first line of @p text that starts with @p prefix, or "none". */
std::string firstLineStarting(const std::string& text, const std::string& prefix) {
  for (std::size_t at = text.find(prefix); at != std::string::npos;
       at = text.find(prefix, at + 1)) {
    if (at == 0 || text[at - 1] == '\n') {
      return text.substr(at, text.find('\n', at) - at);
    }
  }
  return "none";
}

/// The registry's report of a request the run cannot meet.
constexpr const char* UM_REPORT = "[FAIL] Profiler 'capture-um': unsupported: ";

/**
 * @brief Runs a GPU benchmark's measurements and end in this process, under
 *        GPU config @p gpu, then exits with the run's status.
 *
 * Measures the kernel through the multi-GPU path on one device, or as two
 * kernel measurements (one with declared copies), and ends the run as a GPU
 * benchmark's main() does, with ProfilerRegistry::finishRun() after tests of
 * status @p testStatus. Writes to stderr how many lines named all five um*
 * cells while measuring and how many of those were the registry's report of
 * the request, how many rows carried a unified-memory field, how many failures
 * the request recorded, how many lines of the run's end named the request, and
 * the run's end's first line; then, on a line of its own, how many results
 * carried unified-memory counters and whether the request's report names the
 * device; and on a third, the report's first line ("none" without one).
 */
[[noreturn]] void endUnifiedMemoryRun(const ub::PerfConfig& cfg, const ub::PerfGpuConfig& gpu,
                                      bool multiGpu, int testStatus) {
  ub::ProfilerRegistry::instance().resetFailures();
  const ScopedGpuConfig GPU(gpu);
  std::size_t umRows = 0;
  std::size_t umResults = 0;
  std::string measured;
  {
    SaxpyFixtureData data;
    vernier::bench::test::StderrCapture capture;
    ub::PerfGpuCase perf{uniqueSuite("GpuUnifiedMemoryOutcome") + ".Kernel", cfg};
    perf.cudaWarmup(data.launch());
    if (multiGpu) {
      const ub::PerfGpuCase::KernelFn LAUNCH = data.launch();
      ub::MultiGpuKernelBuilder multi =
          perf.cudaKernelMultiGpu(1, [&LAUNCH](int, cudaStream_t s) { LAUNCH(s); }, "saxpy");
      umResults += multi.measure().aggregatedStats.unifiedMemory.has_value() ? 1 : 0;
    } else {
      const ub::PerfGpuResult COPIES =
          perf.cudaKernel(data.launch(), "copies")
              .withHostToDevice(data.hostX(), data.deviceX(), SaxpyFixtureData::bytes())
              .withDeviceToHost(data.deviceY(), data.hostY(), SaxpyFixtureData::bytes())
              .measure();
      const ub::PerfGpuResult KERNEL = perf.cudaKernel(data.launch(), "kernel").measure();
      umResults += (COPIES.stats.unifiedMemory.has_value() ? 1 : 0) +
                   (KERNEL.stats.unifiedMemory.has_value() ? 1 : 0);
    }
    for (const ub::PerfRow& row : ub::PerfRegistry::instance().takeAll()) {
      umRows += hasUnifiedMemoryField(row) ? 1 : 0;
    }
    measured = capture.text();
  }
  const std::size_t FAILURES = unifiedMemoryFailures();
  int status = 0;
  std::string ended;
  {
    vernier::bench::test::StderrCapture capture;
    status = ub::ProfilerRegistry::instance().finishRun(cfg, testStatus, 1);
    ended = capture.text();
  }
  const auto [umLines, umReports] = linesNamingTheCells(measured, UM_REPORT);
  const std::string REPORT = firstLineStarting(measured, UM_REPORT);
  const std::string DEVICE = deviceZeroName();
  std::fprintf(stderr,
               "umLines=%zu umReports=%zu umRows=%zu umFailures=%zu umRunEndLines=%zu "
               "runEnd=%s\n",
               umLines, umReports, umRows, FAILURES,
               linesNamingTheCells(ended, "[profile]   capture-um: unsupported: ").second,
               firstLineStarting(ended, "[profile] ").c_str());
  std::fprintf(stderr, "umResults=%zu umDevice=%d\n", umResults,
               !DEVICE.empty() && REPORT.find(UM_REPORT + DEVICE + ": ") == 0 ? 1 : 0);
  std::fprintf(stderr, "umReport=%s\n", REPORT.c_str());
  std::exit(status);
}

/** @brief N floats of managed memory, freed with their owner; null when the allocation failed. */
struct ManagedFloats {
  float* data = nullptr;
  explicit ManagedFloats(std::size_t n) {
    if (cudaMallocManaged(&data, n * sizeof(float)) != cudaSuccess) {
      data = nullptr;
    }
  }
  ~ManagedFloats() { cudaFree(data); }
  ManagedFloats(const ManagedFloats&) = delete;
  ManagedFloats& operator=(const ManagedFloats&) = delete;
};

/** @brief @p bytes rounded up to the 2 MiB blocks unified memory migrates in at most. */
constexpr std::size_t upTo2MiB(std::size_t bytes) {
  constexpr std::size_t BLOCK2M = 2U << 20U;
  return (bytes + BLOCK2M - 1) / BLOCK2M * BLOCK2M;
}

} // namespace

/**
 * @test A --capture-um measurement with declared copies of device memory
 *       records no migration: where CUPTI records the counters they are all
 *       zero (the old byte-count formula gave 64 faults for these copies) and
 *       nothing is recorded as failed; where it cannot, the result has none and
 *       the measurement records the request's failure. Its CSV row keeps the
 *       header's columns, the five um* cells zero or empty accordingly, and the
 *       timing and byte cells of the measurement. Parsing the flag records nothing
 */
TEST_F(PerfGpuHarnessTest, ExplicitCopiesAreNoMigrations) {
  const ScopedGpuConfig CAPTURE(parsedGpuFlags({"--capture-um"}));
  EXPECT_EQ(unifiedMemoryFailures(), 0U) << "parsing --capture-um recorded a failure";
  SaxpyFixtureData data;
  ub::PerfGpuCase perf{uniqueSuite("GpuCaptureUm") + ".Transfers", cfg_};
  ASSERT_TRUE(perf.gpuConfig().captureUnifiedMemory) << "--capture-um did not reach the case";
  perf.cudaWarmup(data.launch());

  ub::PerfGpuResult result;
  {
    vernier::bench::test::StderrCapture capture; // a refusal's report, checked elsewhere
    result = perf.cudaKernel(data.launch(), "saxpy")
                 .withHostToDevice(data.hostX(), data.deviceX(), SaxpyFixtureData::bytes())
                 .withDeviceToHost(data.deviceY(), data.hostY(), SaxpyFixtureData::bytes())
                 .measure();
  }

  const bool RECORDED = result.stats.unifiedMemory.has_value();
  if (RECORDED) {
    EXPECT_EQ(unifiedMemoryFailures(), 0U) << "a request CUPTI met recorded a failure";
    const ub::UnifiedMemoryProfile& UM = *result.stats.unifiedMemory;
    EXPECT_EQ(UM.pageFaults, 0U);
    EXPECT_EQ(UM.h2dMigrations, 0U);
    EXPECT_EQ(UM.d2hMigrations, 0U);
    EXPECT_EQ(UM.h2dBytes + UM.d2hBytes, 0U);
    EXPECT_DOUBLE_EQ(UM.migrationTimeUs, 0.0);
    EXPECT_EQ(UM.thrashingEvents, 0U);
  } else {
    EXPECT_EQ(unifiedMemoryFailures(), 1U) << "a request CUPTI did not meet was not recorded";
  }
  const std::vector<std::map<std::string, std::string>> ROWS = writeRowsAndRead();
  ASSERT_EQ(ROWS.size(), 1U);
  const std::map<std::string, std::string> UM_CELLS_EXPECTED =
      RECORDED ? std::map<std::string, std::string>{{"umPageFaults", "0"},
                                                    {"umH2DMigrations", "0"},
                                                    {"umD2HMigrations", "0"},
                                                    {"umMigrationTimeUs", "0.000000"},
                                                    {"umThrashing", "0"}}
               : std::map<std::string, std::string>{{"umPageFaults", ""},
                                                    {"umH2DMigrations", ""},
                                                    {"umD2HMigrations", ""},
                                                    {"umMigrationTimeUs", ""},
                                                    {"umThrashing", ""}};
  for (const std::string& column : UM_COLUMNS) {
    EXPECT_EQ(ROWS[0].at(column), UM_CELLS_EXPECTED.at(column))
        << column << (RECORDED ? ": not the observed zero" : ": a value nothing recorded");
  }
  EXPECT_EQ(ROWS[0].at("h2dBytes"), std::to_string(SaxpyFixtureData::bytes()));
  EXPECT_EQ(ROWS[0].at("d2hBytes"), std::to_string(SaxpyFixtureData::bytes()));
  EXPECT_EQ(ROWS[0].at("kernelTimeUs"), std::to_string(result.kernelTimeUs));
  EXPECT_EQ(ROWS[0].at("transferTimeUs"), std::to_string(result.transferTimeUs));
}

/**
 * @test Under --capture-um, in every window and not only the first one CUPTI
 *       attaches for, a kernel reading a managed buffer the host wrote is seen
 *       faulting and migrating it: in each of three measurements of one case,
 *       the host writing the buffer again before each, at least one GPU fault
 *       group, at least one host-to-device migration of at least the buffer's
 *       bytes and at most those rounded up to unified memory's 2 MiB blocks,
 *       nothing back to the host while the kernel only reads, a time for the
 *       transfers, no thrashing, and no failure recorded. Through the real CSV
 *       writer each row's five um* cells are those counts. Skipped, with
 *       CUPTI's or the collector's words, on a device where a collector asked
 *       for the counters is refused them
 */
TEST_F(PerfGpuHarnessTest, ManagedBufferCountersAreObservedInEveryWindow) {
  const YieldEnvCleared CLEARED;
  const std::string REFUSED = unifiedMemoryRefusedHere();
  if (!REFUSED.empty()) {
    GTEST_SKIP() << REFUSED;
  }
  const ScopedGpuConfig CAPTURE(parsedGpuFlags({"--capture-um"}));
  const ManagedFloats MANAGED(ELEMENTS);
  ASSERT_NE(MANAGED.data, nullptr) << "cudaMallocManaged failed";
  SaxpyFixtureData data;
  float* x = MANAGED.data;
  float* y = data.deviceY();
  const std::size_t BYTES = SaxpyFixtureData::bytes();
  ub::PerfGpuCase perf{uniqueSuite("GpuUnifiedMemoryObserved") + ".Read", cfg_};
  for (int m = 1; m <= 3; ++m) {
    SCOPED_TRACE("measurement " + std::to_string(m));
    for (int i = 0; i < ELEMENTS; ++i) {
      MANAGED.data[i] = 1.0F; // the host's write leaves every page on the host
    }
    ub::PerfGpuResult result;
    {
      vernier::bench::test::StderrCapture capture; // a refusal's report, if any
      result = perf.cudaKernel(
                       [x, y](cudaStream_t s) {
                         saxpyKernel<<<(ELEMENTS + BLOCK - 1) / BLOCK, BLOCK, 0, s>>>(2.0F, x, y,
                                                                                      ELEMENTS);
                       },
                       "managed_read")
                   .measure();
    }
    ASSERT_TRUE(result.stats.unifiedMemory.has_value())
        << "this device's CUPTI records the counters, and the measurement carries none";
    EXPECT_EQ(unifiedMemoryFailures(), 0U);
    const ub::UnifiedMemoryProfile& UM = *result.stats.unifiedMemory;
    EXPECT_GE(UM.pageFaults, 1U) << "the first launch touched pages that were on the host";
    EXPECT_GE(UM.h2dMigrations, 1U);
    EXPECT_GE(UM.h2dBytes, BYTES) << "less than the buffer reached the device";
    EXPECT_LE(UM.h2dBytes, upTo2MiB(BYTES)) << "more moved than the buffer's blocks hold";
    EXPECT_EQ(UM.d2hMigrations, 0U) << "pages went back to the host while the kernel only read";
    EXPECT_EQ(UM.d2hBytes, 0U);
    EXPECT_GT(UM.migrationTimeUs, 0.0) << "migrations recorded without a time";
    EXPECT_EQ(UM.thrashingEvents, 0U) << "thrashing recorded for a kernel that only read";
    const std::vector<std::map<std::string, std::string>> ROWS = writeRowsAndRead();
    ASSERT_EQ(ROWS.size(), 1U);
    EXPECT_EQ(ROWS[0].at("umPageFaults"), std::to_string(UM.pageFaults));
    EXPECT_EQ(ROWS[0].at("umH2DMigrations"), std::to_string(UM.h2dMigrations));
    EXPECT_EQ(ROWS[0].at("umD2HMigrations"), "0");
    EXPECT_EQ(ROWS[0].at("umMigrationTimeUs"), std::to_string(UM.migrationTimeUs));
    EXPECT_EQ(ROWS[0].at("umThrashing"), "0");
  }
}

namespace {

/**
 * @brief Adds one to one int per page until @p durationNs have passed on the
 *        GPU's timer: the kernel side of a host and a kernel writing the same
 *        managed pages at once, for as long as asked however fast the
 *        additions go.
 */
__global__ void contendKernel(int* pages, int stride, unsigned long long durationNs) {
  const unsigned long long START = globalTimerNs();
  while (globalTimerNs() - START < durationNs) {
    atomicAdd(&pages[threadIdx.x * stride], 1);
  }
}

} // namespace

/**
 * @test Thrashing that CUPTI records sets the row's umThrashing cell: a kernel
 *       and the host writing the same 32 managed pages at once for 20 ms, in
 *       one measured launch, give at least one thrashing record and the cell 1
 *       (CUPTI's report). Skipped where a collector asked for the counters is
 *       refused them, or where the host cannot write managed memory while a
 *       kernel runs
 */
TEST_F(PerfGpuHarnessTest, CuptiThrashingSetsTheThrashingCell) {
  const YieldEnvCleared CLEARED;
  const std::string REFUSED = unifiedMemoryRefusedHere();
  if (!REFUSED.empty()) {
    GTEST_SKIP() << REFUSED;
  }
  int concurrent = 0;
  if (cudaDeviceGetAttribute(&concurrent, cudaDevAttrConcurrentManagedAccess, 0) != cudaSuccess ||
      concurrent != 1) {
    GTEST_SKIP() << "the host cannot write managed memory while a kernel runs on this device";
  }
  const ScopedGpuConfig CAPTURE(parsedGpuFlags({"--capture-um"}));
  constexpr int PAGES = 32;
  constexpr int PAGE = 4096;
  constexpr int STRIDE = PAGE / static_cast<int>(sizeof(int));
  struct ManagedPages {
    int* data = nullptr;
    ManagedPages() {
      if (cudaMallocManaged(&data, PAGES * PAGE) != cudaSuccess) {
        data = nullptr;
      }
    }
    ~ManagedPages() { cudaFree(data); }
    ManagedPages(const ManagedPages&) = delete;
    ManagedPages& operator=(const ManagedPages&) = delete;
  } owned;
  ASSERT_NE(owned.data, nullptr) << "cudaMallocManaged failed";
  std::memset(owned.data, 0, PAGES * PAGE);
  int* pages = owned.data;
  ub::PerfConfig oneLaunch = cfg_;
  oneLaunch.cycles = 1;
  oneLaunch.repeats = 1;
  ub::PerfGpuCase perf{uniqueSuite("GpuUnifiedMemoryThrash") + ".Race", oneLaunch};

  ub::PerfGpuResult result;
  {
    vernier::bench::test::StderrCapture capture; // a one-sample measurement's notes
    result = perf.cudaKernel(
                     [pages](cudaStream_t s) {
                       // A race of a set length: one that ends with a set
                       // number of additions can be over before the host has
                       // written enough for CUPTI to record thrashing.
                       contendKernel<<<1, PAGES, 0, s>>>(pages, STRIDE, 20'000'000ULL);
                       // The host writes the same pages until the kernel ends
                       // (bounded at 5 s).
                       volatile int* host = pages;
                       const auto START = std::chrono::steady_clock::now();
                       while (cudaStreamQuery(s) == cudaErrorNotReady &&
                              std::chrono::steady_clock::now() - START < std::chrono::seconds(5)) {
                         for (int p = 0; p < PAGES; ++p) {
                           host[p * STRIDE + 1] = host[p * STRIDE + 1] + 1;
                         }
                       }
                     },
                     "host_and_kernel")
                 .measure();
  }
  ASSERT_TRUE(result.stats.unifiedMemory.has_value())
      << "this device's CUPTI records the counters, and the measurement carries none";
  EXPECT_GE(result.stats.unifiedMemory->thrashingEvents, 1U)
      << "a host and a kernel writing the same pages at once recorded no thrashing";
  const std::vector<std::map<std::string, std::string>> ROWS = writeRowsAndRead();
  ASSERT_EQ(ROWS.size(), 1U);
  EXPECT_EQ(ROWS[0].at("umThrashing"), "1");
}

/**
 * @test An explicit request for unified-memory counters that the run cannot
 *       meet (here because VERNIER_DISABLE_CUPTI stands the collector down; on
 *       a platform without the counters, because CUPTI refuses them), by
 *       --capture-um or by a caller setting PerfGpuConfig::captureUnifiedMemory,
 *       fails the run: the registry reports it once per process, naming the
 *       device and the reason, for kernel and multi-GPU measurements alike, with
 *       no other line naming the five cells; no result or row carries the
 *       counters; and the run's end names the request and gives a run whose
 *       tests passed status 4
 */
TEST_F(PerfGpuHarnessDeathTest, AnUnmetUnifiedMemoryRequestFailsTheRun) {
  ASSERT_TRUE(parsedGpuFlags({"--capture-um"}).captureUnifiedMemory) << "--capture-um not read";
  // The reason, as a probe window under the same variable gets it.
  const std::string WHY = [] {
    const vernier::bench::test::ScopedEnv OFF("VERNIER_DISABLE_CUPTI", "1");
    return unifiedMemoryRefusedHere();
  }();
  ASSERT_FALSE(WHY.empty()) << "a collector under VERNIER_DISABLE_CUPTI=1 gave no reason";
  const auto FAILED = ::testing::AllOf(
      ::testing::ContainsRegex("umLines=1 umReports=1 umRows=0 umFailures=1 umRunEndLines=1 "
                               "runEnd=\\[profile\\] a profile failed; the run exits with "
                               "status 4:"),
      ::testing::ContainsRegex("umResults=0 umDevice=1"),
      ::testing::HasSubstr("umReport=" + std::string(UM_REPORT) + deviceZeroName() + ": " + WHY +
                           ": "));
  // A fresh process for each run, so each run's once-per-process state is its own.
  const std::string SAVED_STYLE = GTEST_FLAG_GET(death_test_style);
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  const auto UNMET = [this](const ub::PerfGpuConfig& gpu, bool multiGpu) {
    const vernier::bench::test::ScopedEnv OFF("VERNIER_DISABLE_CUPTI", "1");
    endUnifiedMemoryRun(cfg_, gpu, multiGpu, 0);
  };
  EXPECT_EXIT(UNMET(parsedGpuFlags({"--capture-um"}), false), ::testing::ExitedWithCode(4), FAILED);
  EXPECT_EXIT(UNMET(programmaticCapture(), false), ::testing::ExitedWithCode(4), FAILED);
  EXPECT_EXIT(UNMET(parsedGpuFlags({"--capture-um"}), true), ::testing::ExitedWithCode(4), FAILED);
  GTEST_FLAG_SET(death_test_style, SAVED_STYLE);
}

/**
 * @test Without anything standing the collector down, the request follows the
 *       device: where nothing refuses the counters (a probe window says), the
 *       run passes, nothing is reported or recorded, and every result and row
 *       carries them; where CUPTI refuses them, the run fails as an unmet
 *       request does, the report naming the device and CUPTI's answer, the one
 *       the probe window got
 */
TEST_F(PerfGpuHarnessDeathTest, TheRequestFollowsTheDevice) {
  const YieldEnvCleared CLEARED;
  const std::string WHY = unifiedMemoryRefusedHere();
  const bool RECORDS = WHY.empty();
  const std::string SAVED_STYLE = GTEST_FLAG_GET(death_test_style);
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  if (RECORDS) {
    const auto MET = [](const char* measured) {
      return ::testing::AllOf(
          ::testing::ContainsRegex(std::string("umLines=0 umReports=0 umRows=") + measured +
                                   " umFailures=0 umRunEndLines=0 runEnd=none"),
          ::testing::ContainsRegex(std::string("umResults=") + measured + " umDevice=0"));
    };
    EXPECT_EXIT(endUnifiedMemoryRun(cfg_, parsedGpuFlags({"--capture-um"}), false, 0),
                ::testing::ExitedWithCode(0), MET("2"));
    EXPECT_EXIT(endUnifiedMemoryRun(cfg_, programmaticCapture(), false, 0),
                ::testing::ExitedWithCode(0), MET("2"));
    EXPECT_EXIT(endUnifiedMemoryRun(cfg_, parsedGpuFlags({"--capture-um"}), true, 0),
                ::testing::ExitedWithCode(0), MET("1"));
  } else {
    const auto REFUSED = ::testing::AllOf(
        ::testing::ContainsRegex("umLines=1 umReports=1 umRows=0 umFailures=1 umRunEndLines=1 "
                                 "runEnd=\\[profile\\] a profile failed; the run exits with "
                                 "status 4:"),
        ::testing::ContainsRegex("umResults=0 umDevice=1"),
        ::testing::HasSubstr("umReport=" + std::string(UM_REPORT) + deviceZeroName() + ": " + WHY +
                             ": "));
    EXPECT_EXIT(endUnifiedMemoryRun(cfg_, parsedGpuFlags({"--capture-um"}), false, 0),
                ::testing::ExitedWithCode(4), REFUSED);
    EXPECT_EXIT(endUnifiedMemoryRun(cfg_, parsedGpuFlags({"--capture-um"}), true, 0),
                ::testing::ExitedWithCode(4), REFUSED);
  }
  GTEST_FLAG_SET(death_test_style, SAVED_STYLE);
}

/**
 * @test A run whose tests failed keeps their status when it also asked for
 *       unified-memory counters it cannot get; its end still reports the request
 */
TEST_F(PerfGpuHarnessDeathTest, AFailedTestKeepsItsStatusOverTheRequest) {
  const std::string SAVED_STYLE = GTEST_FLAG_GET(death_test_style);
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        const vernier::bench::test::ScopedEnv OFF("VERNIER_DISABLE_CUPTI", "1");
        endUnifiedMemoryRun(cfg_, parsedGpuFlags({"--capture-um"}), false, 1);
      },
      ::testing::ExitedWithCode(1),
      "umLines=1 umReports=1 umRows=0 umFailures=1 umRunEndLines=1 "
      "runEnd=\\[profile\\] a profile failed; the run exits with the tests' status 1:");
  GTEST_FLAG_SET(death_test_style, SAVED_STYLE);
}

/**
 * @test Choosing the managed-memory strategy (--gpu-memory unified) asks for
 *       no unified-memory counters: like a run without GPU flags, it reports
 *       nothing, records nothing, no row carries a unified-memory field, and
 *       the run passes
 */
TEST_F(PerfGpuHarnessDeathTest, ChoosingManagedMemoryAloneFailsNothing) {
  ASSERT_EQ(parsedGpuFlags({"--gpu-memory", "unified"}).memStrategy,
            ub::PerfGpuConfig::MemoryStrategy::Unified)
      << "--gpu-memory unified not read";
  const std::string PASSED =
      "umLines=0 umReports=0 umRows=0 umFailures=0 umRunEndLines=0 runEnd=none";
  const std::string SAVED_STYLE = GTEST_FLAG_GET(death_test_style);
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(endUnifiedMemoryRun(cfg_, parsedGpuFlags({"--gpu-memory", "unified"}), false, 0),
              ::testing::ExitedWithCode(0), PASSED);
  EXPECT_EXIT(endUnifiedMemoryRun(cfg_, parsedGpuFlags({"--gpu-memory", "unified"}), true, 0),
              ::testing::ExitedWithCode(0), PASSED);
  EXPECT_EXIT(endUnifiedMemoryRun(cfg_, parsedGpuFlags({}), false, 0), ::testing::ExitedWithCode(0),
              PASSED);
  GTEST_FLAG_SET(death_test_style, SAVED_STYLE);
}

/**
 * @test Each --gpu-memory value, parsed as a GPU benchmark's main() parses it,
 *       reaches a case built under it: the case's gpuConfig() holds that
 *       strategy, where a test that allocates by it reads it, and no request
 *       for unified-memory counters comes with it
 */
TEST_F(PerfGpuHarnessTest, TheSelectedStrategyReachesTheCase) {
  using Strategy = ub::PerfGpuConfig::MemoryStrategy;
  const std::pair<const char*, Strategy> VALUES[] = {{"explicit", Strategy::Explicit},
                                                     {"unified", Strategy::Unified},
                                                     {"pinned", Strategy::Pinned},
                                                     {"mapped", Strategy::Mapped}};
  for (const auto& [VALUE, STRATEGY] : VALUES) {
    const ScopedGpuConfig GPU(parsedGpuFlags({"--gpu-memory", VALUE}));
    const ub::PerfGpuCase perf{uniqueSuite("GpuSelectedStrategy") + ".Case", cfg_};
    EXPECT_EQ(perf.gpuConfig().memStrategy, STRATEGY) << VALUE;
    EXPECT_FALSE(perf.gpuConfig().captureUnifiedMemory) << VALUE;
  }
}

/* ----------------------------- Limits a Run Asks For ----------------------------- */

namespace {

/** @brief The limits the run recorded as not checked, one a line: the name, the test, why. */
std::string failedRequests() {
  std::string lines;
  for (const ub::ProfileFailure& failure : ub::ProfilerRegistry::instance().failures()) {
    lines += failure.result.stage == ub::ReadinessStage::LIMIT ? "" : "not a limit: ";
    lines += failure.backend + " (" + failure.test + "): " + failure.result.report.message + "\n";
  }
  return lines;
}

/** @brief States the limits the GPU settings ask for, as a run does when its tests start. */
void startRun() {
  ub::detail::SummaryListener(/*takeRows=*/false)
      .OnTestProgramStart(*::testing::UnitTest::GetInstance());
}

/** @brief What a measurement of @p builder throws, or "nothing". */
template <typename Builder> std::string thrownBy(Builder&& builder) {
  try {
    static_cast<void>(builder.measure());
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return "nothing";
}

} // namespace

/**
 * @test A limit is compared when the run asks for it, at its default value
 *       too, and not otherwise. A round trip that loses to its CPU baseline
 *       and whose copies dwarf its kernel passes without a request, and under
 *       limits it meets; under one it does not meet measure() throws, naming
 *       the test, the row's figure and the limit, with the row published, the
 *       after hook run and no request failed, at the run's end either
 */
TEST_F(PerfGpuHarnessTest, ALimitIsComparedWhenTheRunAsksForIt) {
  const CopyBuffers COPIES(std::size_t{8} << 20, std::size_t{8} << 20);
  ASSERT_TRUE(COPIES.ok()) << "pinned or device allocation failed";
  const auto OVERHEAD = [](const ub::PerfRow& row) {
    const double COPIES_US = row.transferTimeUs.value_or(0.0);
    return 100.0 * COPIES_US / (COPIES_US + row.kernelTimeUs.value_or(0.0));
  };
  // What a measurement under these flags threw, and its row.
  const auto MEASURED = [&](const std::vector<std::string>& flags) {
    const ScopedGpuConfig GPU(parsedGpuFlags(flags));
    startRun();
    ub::PerfGpuCase perf{uniqueSuite("GpuLimit") + ".Copies", cfg_};
    float sum = 0.0F;
    static_cast<void>(perf.cpuBaseline([&sum] { sum += 1.0F; }));
    static_cast<void>(lastRow());
    int hooks = 0;
    perf.setAfterMeasureHook([&hooks](const ub::PerfGpuCase&, const ub::GpuStats&) { ++hooks; });
    perf.cudaWarmup(shortSpin);
    const std::string THROWN =
        thrownBy(perf.cudaKernel(shortSpin, "copies")
                     .withHostToDevice(COPIES.hostIn, COPIES.deviceIn, COPIES.h2dBytes)
                     .withDeviceToHost(COPIES.deviceOut, COPIES.hostOut, COPIES.d2hBytes));
    const ub::PerfRow ROW = lastRow();
    EXPECT_LT(ROW.speedupVsCpu.value_or(1.0), 1.0);
    EXPECT_GT(OVERHEAD(ROW), 50.0);
    EXPECT_EQ(hooks, 1);
    EXPECT_EQ(ub::ProfilerRegistry::instance().finishRun(cfg_, /*testStatus=*/0, 1), 0);
    EXPECT_EQ(failedRequests(), "");
    return std::pair{THROWN, ROW};
  };

  EXPECT_EQ(MEASURED({}).first, "nothing");
  EXPECT_EQ(MEASURED({"--min-speedup", "0", "--max-transfer-overhead", "100"}).first, "nothing");
  const auto [SLOW, SLOW_ROW] = MEASURED({"--min-speedup", "1.0"});
  EXPECT_EQ(SLOW, SLOW_ROW.testName + ": speedup " +
                      csvNumber(SLOW_ROW.speedupVsCpu.value_or(-1.0)) +
                      "x is below the limit of 1x (--min-speedup)");
  const auto [COPYING, COPYING_ROW] = MEASURED({"--max-transfer-overhead", "50"});
  EXPECT_EQ(COPYING, COPYING_ROW.testName + ": transfer overhead " +
                         csvNumber(OVERHEAD(COPYING_ROW)) +
                         "% is above the limit of 50% (--max-transfer-overhead)");
}

/**
 * @test A multi-GPU measurement is held to the speedup in its row, and has no
 *       copies for the overhead
 */
TEST_F(PerfGpuHarnessTest, AMultiGpuMeasurementIsHeldToItsRowsSpeedup) {
  const ScopedGpuConfig GPU(
      parsedGpuFlags({"--min-speedup", "1000000000", "--max-transfer-overhead", "50"}));
  const std::string SUITE = uniqueSuite("GpuMultiLimit");
  static_cast<void>(recordBaseline(SUITE, "CpuBaseline", 1));
  const SaxpyFixtureData DATA;
  const ub::PerfGpuCase::KernelFn LAUNCH = DATA.launch();
  ub::PerfGpuCase perf{SUITE + ".MultiGpu", cfg_};
  const std::string THROWN =
      thrownBy(perf.cudaKernelMultiGpu(1, [&LAUNCH](int, cudaStream_t s) { LAUNCH(s); }));
  EXPECT_EQ(THROWN, SUITE + ".MultiGpu: speedup " +
                        csvNumber(lastRow().speedupVsCpu.value_or(-1.0)) +
                        "x is below the limit of 1e+09x (--min-speedup)");
  EXPECT_EQ(failedRequests(), "max-transfer-overhead (" + SUITE +
                                  ".MultiGpu): missing: a declared copy, so its transfer overhead "
                                  "was not checked\n");
}

/**
 * @test A request with nothing to compare fails the run, not the test: without
 *       a CPU baseline or a declared copy, and under Nsight Compute, which
 *       times nothing, measure() throws nothing, each request is recorded
 *       once, with what is missing, and the run ends with status 4 when its
 *       tests passed
 */
TEST_F(PerfGpuHarnessTest, ALimitWithNothingToCompareFailsTheRun) {
  const YieldEnvCleared CLEARED;
  SaxpyFixtureData data;
  const ScopedGpuConfig GPU(
      parsedGpuFlags({"--min-speedup", "1.0", "--max-transfer-overhead", "50"}));
  startRun();
  const std::string BARE = uniqueSuite("GpuLimitBare") + ".Kernel";
  ub::PerfGpuCase bare{BARE, cfg_};
  EXPECT_EQ(thrownBy(bare.cudaKernel(data.launch(), "bare")), "nothing");
  EXPECT_EQ(ub::ProfilerRegistry::instance().finishRun(cfg_, /*testStatus=*/0, 1), 4);
  EXPECT_EQ(failedRequests(),
            "min-speedup (" + BARE +
                "): missing: a CPU baseline, so its speedup was not checked\n"
                "max-transfer-overhead (" +
                BARE + "): missing: a declared copy, so its transfer overhead was not checked\n");
  ub::ProfilerRegistry::instance().resetFailures();

  const std::string SUITE = uniqueSuite("GpuLimitUnderNcu");
  static_cast<void>(recordBaseline(SUITE, "CpuBaseline", 1));
  const ScopedEnv NCU("VERNIER_EXTERNAL_WRAP", "ncu");
  static_cast<void>(measureUnderSession(cfg_, SUITE, data));
  const std::string UNTIMED = " (" + SUITE + ".Kernel): missing: a time (Nsight Compute profiles " +
                              "this process), so its ";
  EXPECT_EQ(failedRequests(), "min-speedup" + UNTIMED + "speedup was not checked\n" +
                                  "max-transfer-overhead" + UNTIMED +
                                  "transfer overhead was not checked\n");
}

/**
 * @test A limit set in code, whose settings no flag checked: a declared copy
 *       in a case with no repeats is not compared, even with 0%, and fails the
 *       run; a limit that is not a number fails the measurement, naming its
 *       member
 */
TEST_F(PerfGpuHarnessTest, ALimitSetInCodeIsNotPassedUnchecked) {
  const SaxpyFixtureData DATA;
  ub::PerfGpuConfig asked;
  asked.checkTransferOverhead = true;
  asked.maxTransferOverhead = 0.0;
  // What measuring a declared copy with these settings throws.
  const auto THROWN = [&](const std::string& name, int repeats) {
    const ScopedGpuConfig GPU(asked);
    ub::PerfConfig cfg = cfg_;
    cfg.repeats = repeats;
    ub::PerfGpuCase perf{name, cfg};
    return thrownBy(perf.cudaKernel(DATA.launch())
                        .withHostToDevice(DATA.hostX(), DATA.deviceX(), DATA.bytes()));
  };
  const std::string EMPTY = uniqueSuite("GpuLimitNoRepeat") + ".Kernel";
  EXPECT_EQ(THROWN(EMPTY, 0), "nothing");
  EXPECT_EQ(failedRequests(), "max-transfer-overhead (" + EMPTY +
                                  "): missing: a time (no repeat timed a launch), so its transfer "
                                  "overhead was not checked\n");
  EXPECT_EQ(ub::ProfilerRegistry::instance().finishRun(cfg_, /*testStatus=*/0, 1), 4);

  asked.maxTransferOverhead = std::numeric_limits<double>::quiet_NaN();
  const std::string UNSET = uniqueSuite("GpuLimitNan") + ".Kernel";
  EXPECT_EQ(THROWN(UNSET, 1), UNSET + ": PerfGpuConfig::maxTransferOverhead is not a finite "
                                      "number, so no transfer overhead can meet it");
}

/* ----------------------------- Where CUPTI Records ----------------------------- */

namespace {

/// The blocks of the kernel these cases launch: 16 x 256 stores.
constexpr int STORE_BLOCKS = 16;

/** @brief Writes 1 to each of its threads' elements of @p out. */
__global__ void storeKernel(float* out) { out[blockIdx.x * blockDim.x + threadIdx.x] = 1.0F; }

/** @brief Device floats, freed however the test leaves. */
struct DeviceFloats {
  float* data = nullptr;
  explicit DeviceFloats(int count) {
    if (cudaMalloc(&data, static_cast<std::size_t>(count) * sizeof(float)) != cudaSuccess) {
      data = nullptr;
    }
  }
  ~DeviceFloats() { cudaFree(data); }
  DeviceFloats(const DeviceFloats&) = delete;
  DeviceFloats& operator=(const DeviceFloats&) = delete;
};

} // namespace

/**
 * @test measure() calls the callable cycles x repeats times in its timed
 *       repeats and, with the collector on, min(cycles, 1000) times more in an
 *       untimed batch, whose launches the cupti* cells count. No timed launch
 *       runs while CUPTI records kernels, or while it attaches or detaches:
 *       the case's construction takes no CUPTI step, CUPTI is attached and the
 *       kernel records switched on after the last timed call, and the records
 *       switched off and CUPTI detached after the batch; no other kind is
 *       switched. With the collector stood down there is no batch and no step
 */
TEST_F(PerfGpuHarnessTest, TheCuptiCellsComeFromABatchAfterTheRepeats) {
  const YieldEnvCleared CLEARED;
  if (!ub::CuptiCollector(false).isAvailable()) {
    GTEST_SKIP() << "this build collects no CUPTI records";
  }
  const DeviceFloats OUT(STORE_BLOCKS * BLOCK);
  ASSERT_NE(OUT.data, nullptr);
  float* out = OUT.data;
  const struct {
    int cycles;
    int repeats;
    bool collectorOff;
    long batch;
  } RUNS[] = {{10, 3, false, 10}, {1200, 2, false, 1000}, {10, 3, true, 0}};
  for (const auto& RUN : RUNS) {
    SCOPED_TRACE("cycles " + std::to_string(RUN.cycles) +
                 (RUN.collectorOff ? ", collector off" : ", collector on"));
    ub::PerfConfig cfg = cfg_;
    cfg.cycles = RUN.cycles;
    cfg.repeats = RUN.repeats;
    std::optional<ScopedEnv> off;
    if (RUN.collectorOff) {
      off.emplace("VERNIER_DISABLE_CUPTI", "1");
    }
    // Recorded from before the case is built: its construction's steps count too.
    const CuptiSteps STEPS;
    ub::PerfGpuCase perf{uniqueSuite("GpuCuptiBatch") + ".Case", cfg};
    const ub::PerfGpuResult RESULT = perf.cudaKernel(
                                             [out](cudaStream_t s) {
                                               CuptiSteps::countCall();
                                               storeKernel<<<STORE_BLOCKS, BLOCK, 0, s>>>(out);
                                             },
                                             "store")
                                         .measure();
    static_cast<void>(lastRow());
    const long TIMED = static_cast<long>(RUN.cycles) * RUN.repeats;
    EXPECT_EQ(STEPS.calls(), TIMED + RUN.batch);
    EXPECT_EQ(RESULT.stats.cupti.kernelLaunches, static_cast<std::size_t>(RUN.batch));
    EXPECT_EQ(STEPS.steps(), RUN.collectorOff
                                 ? std::vector<std::string>{}
                                 : windowSteps(KERNEL_RECORDS, TIMED, TIMED + RUN.batch));
  }
}

/**
 * @test A callable that throws at its first call in the CUPTI batch, inside a
 *       window that records kernels: the exception reaches the caller, no row
 *       is published, and the harness's window closer stops the window, so
 *       the kernel records are switched off and CUPTI detached after the
 *       throw; the case's next measurement counts only its own batch
 */
TEST_F(PerfGpuHarnessTest, AThrowInTheCuptiBatchClosesItsWindow) {
  const YieldEnvCleared CLEARED;
  if (!ub::CuptiCollector(false).isAvailable()) {
    GTEST_SKIP() << "this build collects no CUPTI records";
  }
  const DeviceFloats OUT(STORE_BLOCKS * BLOCK);
  ASSERT_NE(OUT.data, nullptr);
  float* out = OUT.data;
  ub::PerfConfig cfg = cfg_;
  cfg.cycles = 10;
  cfg.repeats = 3;
  const long TIMED = static_cast<long>(cfg.cycles) * cfg.repeats;
  const char* const THROWN = "the batch's first call threw";

  const CuptiSteps STEPS;
  ub::PerfGpuCase perf{uniqueSuite("GpuThrowInBatch") + ".Case", cfg};
  long calls = 0;
  try {
    static_cast<void>(perf.cudaKernel(
                              [out, &calls, TIMED, THROWN](cudaStream_t s) {
                                CuptiSteps::countCall();
                                if (++calls == TIMED + 1) {
                                  throw std::runtime_error(THROWN);
                                }
                                storeKernel<<<STORE_BLOCKS, BLOCK, 0, s>>>(out);
                              },
                              "store")
                          .measure());
    ADD_FAILURE() << "the batch's exception did not reach the caller";
  } catch (const std::runtime_error& e) {
    EXPECT_STREQ(e.what(), THROWN);
  }
  EXPECT_FALSE(ub::PerfRegistry::instance().take().has_value())
      << "the failed measurement published a row";
  EXPECT_EQ(STEPS.steps(), windowSteps(KERNEL_RECORDS, TIMED, TIMED + 1));

  const ub::PerfGpuResult NEXT =
      perf.cudaKernel([out](cudaStream_t s) { storeKernel<<<STORE_BLOCKS, BLOCK, 0, s>>>(out); },
                      "store")
          .measure();
  static_cast<void>(lastRow());
  EXPECT_EQ(NEXT.stats.cupti.kernelLaunches, batchCalls(cfg.cycles))
      << "the next batch counted launches it did not make";
}

/**
 * @test Under --capture-um the counters' window spans the timed repeats and
 *       records no kernel: measure() attaches CUPTI and switches the
 *       unified-memory counters on before its first timed call, switches them
 *       off and detaches after its last, and attaches again for the kernel
 *       records over the batch after them only
 */
TEST_F(PerfGpuHarnessTest, TheCountersWindowOverTheRepeatsRecordsNoKernel) {
  const YieldEnvCleared CLEARED;
  const std::string REFUSED = unifiedMemoryRefusedHere();
  if (!REFUSED.empty()) {
    GTEST_SKIP() << REFUSED;
  }
  const ScopedGpuConfig CAPTURE(parsedGpuFlags({"--capture-um"}));
  const DeviceFloats OUT(STORE_BLOCKS * BLOCK);
  ASSERT_NE(OUT.data, nullptr);
  float* out = OUT.data;
  ub::PerfConfig cfg = cfg_;
  cfg.cycles = 10;
  cfg.repeats = 3;
  ub::PerfGpuCase perf{uniqueSuite("GpuCountersWindow") + ".Kernel", cfg};
  const CuptiSteps STEPS;
  const ub::PerfGpuResult RESULT = perf.cudaKernel(
                                           [out](cudaStream_t s) {
                                             CuptiSteps::countCall();
                                             storeKernel<<<STORE_BLOCKS, BLOCK, 0, s>>>(out);
                                           },
                                           "store")
                                       .measure();
  static_cast<void>(lastRow());
  std::vector<std::string> twoWindows = windowSteps(UM_COUNTERS, 0, 30);
  const std::vector<std::string> KERNELS = windowSteps(KERNEL_RECORDS, 30, 40);
  twoWindows.insert(twoWindows.end(), KERNELS.begin(), KERNELS.end());
  EXPECT_EQ(STEPS.steps(), twoWindows);
  EXPECT_TRUE(RESULT.stats.unifiedMemory.has_value()) << "the window recorded no counters";
  EXPECT_EQ(RESULT.stats.cupti.kernelLaunches, 10U);
}

/**
 * @test A multi-GPU measurement under --capture-um records the counters
 *       alone: it attaches CUPTI and switches the unified-memory counters on
 *       before its devices' first launch, switches them off and detaches after
 *       their last, and never switches the kernel records on
 */
TEST_F(PerfGpuHarnessTest, AMultiGpuCountersWindowRecordsNoKernel) {
  const YieldEnvCleared CLEARED;
  const std::string REFUSED = unifiedMemoryRefusedHere();
  if (!REFUSED.empty()) {
    GTEST_SKIP() << REFUSED;
  }
  const ScopedGpuConfig CAPTURE(parsedGpuFlags({"--capture-um"}));
  const DeviceFloats OUT(STORE_BLOCKS * BLOCK);
  ASSERT_NE(OUT.data, nullptr);
  float* out = OUT.data;
  ub::PerfConfig cfg = cfg_;
  cfg.cycles = 10;
  cfg.repeats = 3;
  ub::PerfGpuCase perf{uniqueSuite("GpuCountersWindow") + ".MultiGpu", cfg};
  const CuptiSteps STEPS;
  const ub::MultiGpuResult RESULT =
      perf.cudaKernelMultiGpu(1,
                              [out](int, cudaStream_t s) {
                                CuptiSteps::countCall();
                                storeKernel<<<STORE_BLOCKS, BLOCK, 0, s>>>(out);
                              })
          .measure();
  static_cast<void>(lastRow());
  EXPECT_EQ(STEPS.steps(), windowSteps(UM_COUNTERS, 0, 30));
  EXPECT_TRUE(RESULT.aggregatedStats.unifiedMemory.has_value())
      << "the window recorded no counters";
}

/* ----------------------------- Bandwidth and Occupancy Cells ----------------------------- */

namespace {

/// The launch shape the tests' saxpyKernel launch uses.
const dim3 GRID((ELEMENTS + BLOCK - 1) / BLOCK);
const dim3 BLOCK_DIM(BLOCK);

/** @brief The line the run writes for @p testName's measurement without a launch configuration. */
std::string noLaunchConfigLine(const std::string& testName) {
  return "[gpu] " + testName +
         " declares no launch configuration (.withLaunchConfig(grid, block)), so its occupancy "
         "stays empty.";
}

} // namespace

/**
 * @test The bandwidth cell is the declared transfers' rate, and a kernel-only
 *       row has none: a rate over no bytes is not a measurement
 */
TEST_F(PerfGpuHarnessTest, BandwidthCellOnlyWhenBytesMoved) {
  SaxpyFixtureData data;
  ub::PerfGpuCase perf{uniqueSuite("GpuBandwidth") + ".Kernel", cfg_};
  perf.cudaWarmup(data.launch());

  static_cast<void>(perf.cudaKernel(data.launch(), "saxpy").measure());
  const ub::PerfRow KERNEL_ONLY = lastRow();
  EXPECT_FALSE(KERNEL_ONLY.memBandwidthGBs.has_value())
      << "a kernel-only row's bandwidth cell holds " << KERNEL_ONLY.memBandwidthGBs.value_or(-1.0);

  const ub::PerfGpuResult MOVED =
      perf.cudaKernel(data.launch(), "saxpy")
          .withHostToDevice(data.hostX(), data.deviceX(), SaxpyFixtureData::bytes())
          .withDeviceToHost(data.deviceY(), data.hostY(), SaxpyFixtureData::bytes())
          .measure();
  const ub::PerfRow TRANSFERRING = lastRow();
  ASSERT_EQ(MOVED.stats.transfers.h2dBytes + MOVED.stats.transfers.d2hBytes,
            2 * SaxpyFixtureData::bytes());
  ASSERT_TRUE(TRANSFERRING.memBandwidthGBs.has_value());
  // The rate from the bytes and the two legs' times, computed here: GB/s is
  // bytes per microsecond over 1000.
  const double LEGS_US = MOVED.stats.transfers.h2dTimeUs + MOVED.stats.transfers.d2hTimeUs;
  const double RATE = static_cast<double>(2 * SaxpyFixtureData::bytes()) / LEGS_US / 1e3;
  EXPECT_NEAR(*TRANSFERRING.memBandwidthGBs, RATE, 1e-9 * RATE);
  EXPECT_GT(*TRANSFERRING.memBandwidthGBs, 1.0) << "slower than any PCIe link";
  EXPECT_LT(*TRANSFERRING.memBandwidthGBs, 1000.0) << "faster than any host link";
}

/**
 * @test A row without a launch configuration has no occupancy cell and the run
 *       names its test; with one, the cell is the measurement's estimate
 *       (OccupancyMatchesTheRuntimeCalculator holds its value to the runtime's)
 */
TEST_F(PerfGpuHarnessTest, OccupancyCellOnlyWithALaunchConfiguration) {
  SaxpyFixtureData data;
  const std::string NAME = uniqueSuite("GpuOccupancy") + ".Kernel";
  ub::PerfGpuCase perf{NAME, cfg_};
  perf.cudaWarmup(data.launch());

  std::string captured;
  ub::PerfGpuResult plain;
  {
    vernier::bench::test::StderrCapture capture;
    plain = perf.cudaKernel(data.launch(), "saxpy").measure();
    captured = capture.text();
  }
  const ub::PerfRow WITHOUT = lastRow();
  EXPECT_FALSE(WITHOUT.occupancy.has_value())
      << "the occupancy cell holds " << WITHOUT.occupancy.value_or(-1.0);
  EXPECT_EQ(plain.stats.occupancy.limitingFactor, ub::OccupancyMetrics::LimitingFactor::Unknown);
  EXPECT_NE(captured.find(noLaunchConfigLine(NAME)), std::string::npos) << "stderr said:\n"
                                                                        << captured;

  const ub::PerfGpuResult WITH =
      perf.cudaKernel(data.launch(), "saxpy").withLaunchConfig(GRID, BLOCK_DIM).measure();
  const ub::PerfRow ROW = lastRow();
  const ub::OccupancyMetrics& OCC = WITH.stats.occupancy;
  ASSERT_EQ(OCC.blockSize, BLOCK);
  ASSERT_GT(OCC.maxWarpsPerSM, 0);
  ASSERT_TRUE(ROW.occupancy.has_value());
  EXPECT_DOUBLE_EQ(*ROW.occupancy, OCC.achievedOccupancy);
}

/**
 * @test The multi-GPU row follows the same rule: no occupancy cell without a
 *       launch configuration, with the run naming its test, and the device's
 *       estimate with one
 */
TEST_F(PerfGpuHarnessTest, MultiGpuOccupancyCellOnlyWithALaunchConfiguration) {
  SaxpyFixtureData data;
  const std::string NAME = uniqueSuite("GpuMultiOccupancy") + ".MultiGpu";
  ub::PerfGpuCase perf{NAME, cfg_};
  const ub::PerfGpuCase::KernelFn LAUNCH = data.launch();
  const auto ON_DEVICE = [&LAUNCH](int, cudaStream_t s) { LAUNCH(s); };

  std::string captured;
  {
    vernier::bench::test::StderrCapture capture;
    static_cast<void>(perf.cudaKernelMultiGpu(1, ON_DEVICE).measure());
    captured = capture.text();
  }
  const ub::PerfRow WITHOUT = lastRow();
  EXPECT_FALSE(WITHOUT.occupancy.has_value())
      << "the occupancy cell holds " << WITHOUT.occupancy.value_or(-1.0);
  EXPECT_NE(captured.find(noLaunchConfigLine(NAME)), std::string::npos) << "stderr said:\n"
                                                                        << captured;

  const ub::MultiGpuResult WITH =
      perf.cudaKernelMultiGpu(1, ON_DEVICE).withLaunchConfig(GRID, BLOCK_DIM).measure();
  const ub::PerfRow ROW = lastRow();
  ASSERT_EQ(WITH.perDevice.size(), 1U);
  ASSERT_TRUE(ROW.occupancy.has_value());
  EXPECT_DOUBLE_EQ(*ROW.occupancy, WITH.perDevice[0].stats.occupancy.achievedOccupancy);
}

/**
 * @test gridSize is the blocks of the grid withLaunchConfig() names, from
 *       either builder, for a one-, two- and three-dimensional grid; INT_MAX for
 *       a grid of more blocks than an int holds; 0 without a launch
 *       configuration
 */
TEST_F(PerfGpuHarnessTest, GridSizeIsTheBlocksOfTheLaunchConfiguration) {
  SaxpyFixtureData data;
  ub::PerfGpuCase perf{uniqueSuite("GpuGridSize") + ".Kernel", cfg_};
  const ub::PerfGpuCase::KernelFn LAUNCH = data.launch();
  const auto ON_DEVICE = [&LAUNCH](int, cudaStream_t s) { LAUNCH(s); };

  {
    vernier::bench::test::StderrCapture capture;
    EXPECT_EQ(perf.cudaKernel(LAUNCH, "saxpy").measure().stats.occupancy.gridSize, 0);
    const ub::MultiGpuResult MULTI = perf.cudaKernelMultiGpu(1, ON_DEVICE).measure();
    ASSERT_EQ(MULTI.perDevice.size(), 1U);
    EXPECT_EQ(MULTI.perDevice[0].stats.occupancy.gridSize, 0);
  }

  // The callable launches its own shape; the configuration is what the
  // estimate reads, so a grid larger than any launch here costs nothing.
  struct Shape {
    dim3 grid;
    int blocks;
  };
  const Shape SHAPES[] = {
      {dim3(7), 7},
      {dim3(7, 5), 35},
      {dim3(7, 5, 3), 105},
      {dim3(2048, 2048, 1024), std::numeric_limits<int>::max()},
  };
  for (const Shape& SHAPE : SHAPES) {
    const std::string WHAT = std::to_string(SHAPE.grid.x) + " x " + std::to_string(SHAPE.grid.y) +
                             " x " + std::to_string(SHAPE.grid.z);
    const ub::PerfGpuResult ONE =
        perf.cudaKernel(LAUNCH, "saxpy").withLaunchConfig(SHAPE.grid, BLOCK_DIM).measure();
    EXPECT_EQ(ONE.stats.occupancy.gridSize, SHAPE.blocks) << WHAT;
    const ub::MultiGpuResult MULTI =
        perf.cudaKernelMultiGpu(1, ON_DEVICE).withLaunchConfig(SHAPE.grid, BLOCK_DIM).measure();
    ASSERT_EQ(MULTI.perDevice.size(), 1U) << WHAT;
    EXPECT_EQ(MULTI.perDevice[0].stats.occupancy.gridSize, SHAPE.blocks) << WHAT << ", multi-GPU";
  }
}

namespace {

/** @brief The kernel the occupancy cases launch: dynamic shared memory only, few registers. */
__global__ void occupancyKernel(int* out) {
  extern __shared__ unsigned char shared[];
  if (out != nullptr && threadIdx.x == 0 && blockIdx.x == 0) {
    shared[0] = 1;
    out[0] = shared[0];
  }
}

/** @brief A launch shape whose occupancy the runtime is asked for. */
struct OccupancyShape {
  std::string name;      ///< For the test's messages
  int blockSize;         ///< Threads per block
  size_t sharedMemBytes; ///< Dynamic shared memory per block
};

/**
 * @brief Block sizes that are not a multiple of a warp, one that is, one warp,
 *        which the SM's block limit decides, and two sizes of dynamic shared
 *        memory taken from @p prop, so that on any device one is decided by
 *        the reserve per block and one by the 128-byte unit.
 */
std::vector<OccupancyShape> occupancyShapes(const cudaDeviceProp& prop) {
  std::vector<OccupancyShape> shapes = {
      {"block 129", 129, 0}, {"block 200", 200, 0}, {"block 256", 256, 0}, {"block 300", 300, 0}};
  // One-warp blocks: the SM's warps would hold more of them than the SM
  // takes, so its block limit decides, with no shared memory and with 1024
  // bytes a block, which would leave room for many more.
  shapes.push_back({"block 32", 32, 0});
  shapes.push_back({"block 32, 1024 bytes", 32, 1024});
  // A sixth of the SM's shared memory in whole units: six 256-thread blocks
  // fit by warps and by bytes, five once each block's reserve is counted.
  const size_t SIXTH = prop.sharedMemPerMultiprocessor / 6 / 128 * 128;
  shapes.push_back({"block 256, " + std::to_string(SIXTH) + " bytes", 256, SIXTH});
  // The most a 64-thread block may declare for T blocks per SM with the
  // reserve, at the first T from the warp limit down where that is not
  // whole units: T blocks fit by bytes, T - 1 once the size is rounded up.
  const int WARP_BLOCKS =
      std::min(prop.maxThreadsPerMultiProcessor / 32 / 2, prop.maxBlocksPerMultiProcessor);
  for (int t = WARP_BLOCKS; t > 1; --t) {
    const size_t BYTES = prop.sharedMemPerMultiprocessor / t - prop.reservedSharedMemPerBlock;
    if (BYTES % 128 != 0) {
      shapes.push_back({"block 64, " + std::to_string(BYTES) + " bytes", 64, BYTES});
      break;
    }
  }
  return shapes;
}

/**
 * @brief The runtime's occupancy for @p shape: the warps of the blocks
 *        cudaOccupancyMaxActiveBlocksPerMultiprocessor keeps resident, over
 *        the SM's maximum; -1 when the runtime does not answer.
 */
double runtimeOccupancy(const cudaDeviceProp& prop, const OccupancyShape& shape) {
  int blocks = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, occupancyKernel, shape.blockSize,
                                                    shape.sharedMemBytes) != cudaSuccess) {
    return -1.0;
  }
  const int WARPS_PER_BLOCK = (shape.blockSize + 31) / 32;
  return static_cast<double>(blocks * WARPS_PER_BLOCK) /
         static_cast<double>(prop.maxThreadsPerMultiProcessor / 32);
}

/**
 * @brief What limits the runtime's figure for @p shape, named as
 *        OccupancyMetrics::limitingFactor names it: the SM's warps when one
 *        more block's warps would not fit, else the SM's block limit when the
 *        runtime keeps that many blocks, else the dynamic shared memory when
 *        the runtime keeps more blocks without it; Unknown when none of these
 *        holds, or the runtime does not answer.
 */
ub::OccupancyMetrics::LimitingFactor runtimeLimit(const cudaDeviceProp& prop,
                                                  const OccupancyShape& shape) {
  using Factor = ub::OccupancyMetrics::LimitingFactor;
  int blocks = 0;
  int withoutShared = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, occupancyKernel, shape.blockSize,
                                                    shape.sharedMemBytes) != cudaSuccess ||
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&withoutShared, occupancyKernel,
                                                    shape.blockSize, 0) != cudaSuccess) {
    return Factor::Unknown;
  }
  const int WARPS_PER_BLOCK = (shape.blockSize + 31) / 32;
  if ((blocks + 1) * WARPS_PER_BLOCK > prop.maxThreadsPerMultiProcessor / 32) {
    return Factor::Warps;
  }
  if (blocks == prop.maxBlocksPerMultiProcessor) {
    return Factor::BlockSize;
  }
  if (blocks < withoutShared) {
    return Factor::SharedMemory;
  }
  return Factor::Unknown;
}

/** @brief The enumerator's name, for the test's messages. */
const char* factorName(ub::OccupancyMetrics::LimitingFactor factor) {
  using Factor = ub::OccupancyMetrics::LimitingFactor;
  switch (factor) {
  case Factor::Registers:
    return "Registers";
  case Factor::SharedMemory:
    return "SharedMemory";
  case Factor::Warps:
    return "Warps";
  case Factor::BlockSize:
    return "BlockSize";
  case Factor::Unknown:
    break;
  }
  return "Unknown";
}

} // namespace

/**
 * @test The occupancy cell is the runtime's: for block sizes that are not a
 *       multiple of a warp, for one-warp blocks the SM's block limit decides,
 *       and for launches dynamic shared memory limits by its reserve per
 *       block or by its 128-byte unit, a kernel row's and a multi-GPU row's
 *       cell is the warps of the blocks
 *       cudaOccupancyMaxActiveBlocksPerMultiprocessor keeps resident on the
 *       case's device, over the SM's maximum, and the result's limiting factor
 *       is what limits the runtime's figure: the SM's warps, its block limit
 *       or the shared memory, each decided by at least one shape here
 */
TEST_F(PerfGpuHarnessTest, OccupancyMatchesTheRuntimeCalculator) {
  ub::PerfGpuCase perf{uniqueSuite("GpuOccupancyRuntime") + ".Kernel", cfg_};
  cudaDeviceProp prop{};
  ASSERT_EQ(cudaGetDeviceProperties(&prop, perf.gpuConfig().deviceId), cudaSuccess);
  ASSERT_GT(prop.maxThreadsPerMultiProcessor / 32, prop.maxBlocksPerMultiProcessor)
      << "one-warp blocks are not decided by the block limit on this device";
  const std::vector<OccupancyShape> SHAPES = occupancyShapes(prop);
  ASSERT_EQ(SHAPES.size(), 8U) << "no shared-memory size the unit decides";
  std::vector<ub::OccupancyMetrics::LimitingFactor> seen;
  for (const OccupancyShape& SHAPE : SHAPES) {
    SCOPED_TRACE(SHAPE.name);
    const double EXPECTED = runtimeOccupancy(prop, SHAPE);
    ASSERT_GT(EXPECTED, 0.0);
    const ub::OccupancyMetrics::LimitingFactor LIMIT = runtimeLimit(prop, SHAPE);
    ASSERT_NE(LIMIT, ub::OccupancyMetrics::LimitingFactor::Unknown)
        << "no counted limit decides the runtime's figure";
    seen.push_back(LIMIT);
    const dim3 GRID_DIM(1);
    const dim3 BLOCK_DIM(SHAPE.blockSize);
    const ub::PerfGpuCase::KernelFn LAUNCH = [&](cudaStream_t s) {
      occupancyKernel<<<GRID_DIM, BLOCK_DIM, SHAPE.sharedMemBytes, s>>>(nullptr);
    };
    const ub::PerfGpuResult KERNEL_RESULT =
        perf.cudaKernel(LAUNCH, "occupancy")
            .withLaunchConfig(GRID_DIM, BLOCK_DIM, SHAPE.sharedMemBytes)
            .measure();
    const ub::PerfRow KERNEL = lastRow();
    ASSERT_TRUE(KERNEL.occupancy.has_value());
    EXPECT_DOUBLE_EQ(*KERNEL.occupancy, EXPECTED) << "the kernel row";
    EXPECT_STREQ(factorName(KERNEL_RESULT.stats.occupancy.limitingFactor), factorName(LIMIT))
        << "the kernel result";
    const ub::MultiGpuResult MULTI_RESULT =
        perf.cudaKernelMultiGpu(1, [&LAUNCH](int, cudaStream_t s) { LAUNCH(s); })
            .withLaunchConfig(GRID_DIM, BLOCK_DIM, SHAPE.sharedMemBytes)
            .measure();
    const ub::PerfRow MULTI = lastRow();
    ASSERT_TRUE(MULTI.occupancy.has_value());
    EXPECT_DOUBLE_EQ(*MULTI.occupancy, EXPECTED) << "the multi-GPU row";
    ASSERT_EQ(MULTI_RESULT.perDevice.size(), 1U);
    EXPECT_STREQ(factorName(MULTI_RESULT.perDevice[0].stats.occupancy.limitingFactor),
                 factorName(LIMIT))
        << "the multi-GPU device's result";
  }
  for (const auto FACTOR : {ub::OccupancyMetrics::LimitingFactor::Warps,
                            ub::OccupancyMetrics::LimitingFactor::BlockSize,
                            ub::OccupancyMetrics::LimitingFactor::SharedMemory}) {
    EXPECT_NE(std::find(seen.begin(), seen.end(), FACTOR), seen.end())
        << "no shape here is limited by " << factorName(FACTOR);
  }
}

namespace {

/** @brief @p occ is what a measurement without a launch configuration has. */
void expectNoEstimate(const ub::OccupancyMetrics& occ) {
  EXPECT_EQ(occ.blockSize, 0);
  EXPECT_EQ(occ.gridSize, 0);
  EXPECT_EQ(occ.activeWarpsPerSM, 0);
  EXPECT_EQ(occ.maxWarpsPerSM, 0);
  EXPECT_EQ(occ.achievedOccupancy, 0.0);
  EXPECT_STREQ(factorName(occ.limitingFactor), "Unknown");
}

} // namespace

/**
 * @test A launch shape no launch can have gives no estimate, from either
 *       builder: with a dimension of 0 in the grid or the block, or a block of
 *       more threads than an int holds, those whose product in 32 bits is 0
 *       or 32 included, the metrics are those without a launch configuration,
 *       the occupancy cell is empty and stderr names the test and the shape.
 *       A block of 33 threads, whose second warp is partial, and one of 32
 *       have the runtime's figure and no such line; shared memory of SIZE_MAX
 *       bytes a block, which no SM has, leaves room for no block
 */
TEST_F(PerfGpuHarnessTest, ALaunchShapeNoLaunchCanHaveGivesNoOccupancyEstimate) {
  const std::string NAME = uniqueSuite("GpuOccupancyShape") + ".Kernel";
  ub::PerfGpuCase perf{NAME, cfg_};
  cudaDeviceProp prop{};
  ASSERT_EQ(cudaGetDeviceProperties(&prop, perf.gpuConfig().deviceId), cudaSuccess);
  const auto MEASURE = [&](const dim3& grid, const dim3& block, size_t sharedMemBytes) {
    const ub::OccupancyMetrics KERNEL = perf.cudaKernel([](cudaStream_t) {})
                                            .withLaunchConfig(grid, block, sharedMemBytes)
                                            .measure()
                                            .stats.occupancy;
    const std::optional<double> KERNEL_CELL = lastRow().occupancy;
    const ub::MultiGpuResult MULTI = perf.cudaKernelMultiGpu(1, [](int, cudaStream_t) {})
                                         .withLaunchConfig(grid, block, sharedMemBytes)
                                         .measure();
    return std::vector<std::pair<ub::OccupancyMetrics, std::optional<double>>>{
        {KERNEL, KERNEL_CELL}, {MULTI.perDevice.at(0).stats.occupancy, lastRow().occupancy}};
  };

  const struct {
    dim3 grid;
    dim3 block;
    int threads;       ///< The block's threads; 0 for a shape without an estimate
    const char* shape; ///< The shape as stderr names it
  } SHAPES[] = {
      {dim3(4, 0, 2), dim3(32), 0, "grid 4 x 0 x 2, block 32 x 1 x 1"},
      {dim3(1), dim3(65536, 32768), 0, "grid 1 x 1 x 1, block 65536 x 32768 x 1"},
      {dim3(1), dim3(0, 1, 1), 0, "grid 1 x 1 x 1, block 0 x 1 x 1"},
      {dim3(1), dim3(65536, 65536), 0, "grid 1 x 1 x 1, block 65536 x 65536 x 1"},
      {dim3(1), dim3(2147483664U, 2), 0, "grid 1 x 1 x 1, block 2147483664 x 2 x 1"},
      {dim3(1), dim3(33), 33, "grid 1 x 1 x 1, block 33 x 1 x 1"},
      {dim3(1), dim3(32), 32, "grid 1 x 1 x 1, block 32 x 1 x 1"},
  };
  for (const auto& SHAPE : SHAPES) {
    SCOPED_TRACE(SHAPE.shape);
    vernier::bench::test::StderrCapture capture;
    for (const auto& [OCC, CELL] : MEASURE(SHAPE.grid, SHAPE.block, 0)) {
      if (SHAPE.threads == 0) {
        expectNoEstimate(OCC);
        EXPECT_FALSE(CELL.has_value()) << "the cell holds " << CELL.value_or(-1.0);
      } else {
        EXPECT_EQ(OCC.blockSize, SHAPE.threads);
        EXPECT_DOUBLE_EQ(CELL.value_or(-1.0), runtimeOccupancy(prop, {"", SHAPE.threads, 0}));
      }
    }
    const std::string LINE = "[gpu] " + NAME +
                             " declares a launch configuration no launch can have (" + SHAPE.shape +
                             "), so its occupancy stays empty.\n";
    const std::string SAID = capture.text();
    EXPECT_EQ(SAID.find(LINE + LINE) != std::string::npos, SHAPE.threads == 0) << SAID;
  }
  for (const auto& [OCC, CELL] : MEASURE(dim3(1), dim3(32), std::numeric_limits<size_t>::max())) {
    EXPECT_EQ(OCC.activeWarpsPerSM, 0);
    EXPECT_STREQ(factorName(OCC.limitingFactor), "SharedMemory");
    EXPECT_EQ(CELL.value_or(-1.0), 0.0);
  }
}

/**
 * @test A capture toggle turned off empties its own cell and no other, the
 *       copies still counted and timed; with the occupancy toggle off, neither
 *       builder makes an estimate or says on stderr why there is none
 */
TEST_F(PerfGpuHarnessTest, ACaptureToggleOffEmptiesItsCellAlone) {
  SaxpyFixtureData data;
  const auto CELLS_WITH = [&](const ub::PerfGpuConfig& gpu) {
    const ScopedGpuConfig SET(gpu);
    ub::PerfRegistry::instance().set(
        measureUnderSession(cfg_, uniqueSuite("GpuToggle"), data).first);
    return writeRowsAndRead().at(0);
  };
  ub::PerfGpuConfig noBandwidth;
  noBandwidth.captureMemoryBandwidth = false;
  ub::PerfGpuConfig noOccupancy;
  noOccupancy.captureOccupancy = false;

  const std::map<std::string, std::string> ON = CELLS_WITH({});
  for (const auto& [CELL, OFF] : {std::pair{"memBandwidthGBs", CELLS_WITH(noBandwidth)},
                                  std::pair{"occupancy", CELLS_WITH(noOccupancy)}}) {
    SCOPED_TRACE(CELL);
    EXPECT_NE(ON.at(CELL), "");
    for (const auto& [COLUMN, VALUE] : ON) {
      EXPECT_EQ(OFF.at(COLUMN).empty(), VALUE.empty() || COLUMN == CELL) << COLUMN;
    }
    EXPECT_EQ(OFF.at("h2dBytes"), ON.at("h2dBytes"));
    EXPECT_EQ(OFF.at("d2hBytes"), ON.at("d2hBytes"));
    EXPECT_GT(std::stod(OFF.at("transferTimeUs")), 0.0);
  }

  const ScopedGpuConfig SET(noOccupancy);
  ub::PerfGpuCase perf{uniqueSuite("GpuToggle") + ".Kernel", cfg_};
  vernier::bench::test::StderrCapture capture;
  static_cast<void>(perf.cudaKernel([](cudaStream_t) {}).measure());
  const ub::MultiGpuResult MULTI = perf.cudaKernelMultiGpu(1, [](int, cudaStream_t) {})
                                       .withLaunchConfig(GRID, BLOCK_DIM)
                                       .measure();
  expectNoEstimate(MULTI.perDevice.at(0).stats.occupancy);
  const std::string SAID = capture.text();
  EXPECT_EQ(SAID.find("occupancy"), std::string::npos) << SAID;
}

/* ----------------------------- Device Selection ----------------------------- */

namespace {

/// What fillKernel writes at index i: FILL_BASE + i, exact in float for ELEMENTS elements.
constexpr float FILL_BASE = 1.0F;

/** @brief out[i] = base + i over n floats. */
__global__ void fillKernel(float* out, int n, float base) {
  const int IDX = blockIdx.x * blockDim.x + threadIdx.x;
  if (IDX < n) {
    out[IDX] = base + static_cast<float>(IDX);
  }
}

/** @brief The current CUDA device, or -1 when the runtime does not say. */
int currentDevice() {
  int device = -1;
  return (cudaGetDevice(&device) == cudaSuccess) ? device : -1;
}

/**
 * @brief A zeroed buffer of ELEMENTS floats on one device, the launch that
 *        fills it and records the device current when it ran, and the check.
 */
class FillOnDevice {
public:
  explicit FillOnDevice(int device) : device_(device) {
    const int CALLER = currentDevice();
    cudaSetDevice(device_);
    cudaMalloc(&buffer_, bytes());
    cudaMemset(buffer_, 0, bytes());
    cudaSetDevice(CALLER);
  }

  ~FillOnDevice() {
    const int CALLER = currentDevice();
    cudaSetDevice(device_);
    cudaFree(buffer_);
    cudaSetDevice(CALLER);
  }

  FillOnDevice(const FillOnDevice&) = delete;
  FillOnDevice& operator=(const FillOnDevice&) = delete;

  /** @brief The measured launch: records the current device, then fills the buffer. */
  [[nodiscard]] ub::PerfGpuCase::KernelFn launch() {
    return [this](cudaStream_t s) {
      seenDevice_ = currentDevice();
      fillKernel<<<(ELEMENTS + BLOCK - 1) / BLOCK, BLOCK, 0, s>>>(buffer_, ELEMENTS, FILL_BASE);
    };
  }

  /** @brief The device that was current when the launch last ran; -2 before it ran. */
  [[nodiscard]] int seenDevice() const { return seenDevice_; }

  /**
   * @brief Index of the first element that is not FILL_BASE + its index: -1
   *        when every element is, -2 when the buffer cannot be read back.
   */
  [[nodiscard]] int firstWrong() const {
    std::vector<float> host(ELEMENTS, 0.0F);
    const int CALLER = currentDevice();
    cudaSetDevice(device_);
    const cudaError_t COPIED = cudaMemcpy(host.data(), buffer_, bytes(), cudaMemcpyDeviceToHost);
    cudaSetDevice(CALLER);
    if (COPIED != cudaSuccess) {
      return -2;
    }
    for (int i = 0; i < ELEMENTS; ++i) {
      if (host[i] != FILL_BASE + static_cast<float>(i)) {
        return i;
      }
    }
    return -1;
  }

private:
  [[nodiscard]] static std::size_t bytes() { return ELEMENTS * sizeof(float); }

  int device_;
  float* buffer_ = nullptr;
  int seenDevice_ = -2;
};

/// What a failing callback throws, so the test can tell it from the harness's own errors.
constexpr const char* CALLBACK_FAILED = "callback failed";

/**
 * @brief A measured launch that runs @p launch and throws CALLBACK_FAILED on
 *        its third call, inside the measured window, after kernels are queued.
 */
ub::PerfGpuCase::KernelFn throwingOnThirdCall(ub::PerfGpuCase::KernelFn launch, int& calls) {
  return [launch = std::move(launch), &calls](cudaStream_t s) {
    launch(s);
    if (++calls == 3) {
      throw std::runtime_error(CALLBACK_FAILED);
    }
  };
}

} // namespace

/**
 * @test withDeviceId() naming the case's own device measures there: the
 *       launch runs with that device current and fills its buffer, and the
 *       result and the row carry its id and GPU model
 */
TEST_F(PerfGpuHarnessTest, WithDeviceIdOnTheCaseDeviceMeasuresThere) {
  ub::PerfGpuCase perf{uniqueSuite("GpuDeviceOwn") + ".Kernel", cfg_};
  const int OWN = perf.gpuConfig().deviceId;
  cudaDeviceProp prop{};
  ASSERT_EQ(cudaGetDeviceProperties(&prop, OWN), cudaSuccess);
  FillOnDevice fill(OWN);

  const ub::PerfGpuResult RESULT =
      perf.cudaKernel(fill.launch(), "fill").withDeviceId(OWN).measure();
  const ub::PerfRow ROW = lastRow();

  EXPECT_EQ(fill.seenDevice(), OWN);
  EXPECT_EQ(fill.firstWrong(), -1) << "the launch did not fill the buffer";
  EXPECT_EQ(currentDevice(), OWN);
  EXPECT_EQ(RESULT.deviceId, OWN);
  EXPECT_EQ(RESULT.stats.deviceInfo.name, prop.name);
  ASSERT_TRUE(ROW.deviceId.has_value());
  EXPECT_EQ(*ROW.deviceId, OWN);
  ASSERT_TRUE(ROW.gpuModel.has_value());
  EXPECT_EQ(*ROW.gpuModel, prop.name);
}

/**
 * @test withDeviceId() naming no device (the device count, or an id below -1)
 *       throws std::invalid_argument naming the id before the measurement
 *       starts: neither hook fires, no row is published and the current device
 *       is unchanged
 */
TEST_F(PerfGpuHarnessTest, WithDeviceIdNamingNoDeviceThrowsBeforeMeasuring) {
  int count = 0;
  ASSERT_EQ(cudaGetDeviceCount(&count), cudaSuccess);
  SaxpyFixtureData data;
  for (const int ID : {count, -2}) {
    ub::PerfGpuCase perf{uniqueSuite("GpuDeviceNone") + ".Kernel", cfg_};
    HookLog log;
    installLoggingHooks(perf, log);
    const int BEFORE = currentDevice();
    try {
      static_cast<void>(perf.cudaKernel(data.launch(), "saxpy").withDeviceId(ID).measure());
      ADD_FAILURE() << "withDeviceId(" << ID << ") measured";
    } catch (const std::invalid_argument& e) {
      const std::string WHAT = e.what();
      EXPECT_NE(WHAT.find("withDeviceId(" + std::to_string(ID) + ")"), std::string::npos) << WHAT;
      EXPECT_NE(WHAT.find("sees " + std::to_string(count)), std::string::npos) << WHAT;
    }
    EXPECT_EQ(log.calls, "") << "withDeviceId(" << ID << ") opened a profiler window";
    EXPECT_FALSE(ub::PerfRegistry::instance().take().has_value())
        << "withDeviceId(" << ID << ") published a row";
    EXPECT_EQ(currentDevice(), BEFORE) << "withDeviceId(" << ID << ") changed the current device";
  }
}

/**
 * @test withDeviceId() naming another device measures there: the launch runs
 *       with that device current and fills that device's buffer, the result
 *       and the row carry its id and GPU model, and afterwards the caller's
 *       device is current again and the case's own stream still works
 */
TEST_F(PerfGpuHarnessTest, WithDeviceIdOnAnotherDeviceMeasuresThere) {
  int count = 0;
  ASSERT_EQ(cudaGetDeviceCount(&count), cudaSuccess);
  if (count < 2) {
    GTEST_SKIP() << "needs two CUDA devices, this machine has " << count;
  }
  ub::PerfGpuCase perf{uniqueSuite("GpuDeviceOther") + ".Kernel", cfg_};
  const int OWN = perf.gpuConfig().deviceId;
  const int OTHER = (OWN + 1) % count;
  cudaDeviceProp prop{};
  ASSERT_EQ(cudaGetDeviceProperties(&prop, OTHER), cudaSuccess);
  FillOnDevice fill(OTHER);

  const ub::PerfGpuResult RESULT =
      perf.cudaKernel(fill.launch(), "fill").withDeviceId(OTHER).measure();
  const ub::PerfRow ROW = lastRow();

  EXPECT_EQ(fill.seenDevice(), OTHER);
  EXPECT_EQ(fill.firstWrong(), -1) << "the launch did not fill the other device's buffer";
  EXPECT_EQ(currentDevice(), OWN) << "the caller's device is not current again";
  EXPECT_EQ(RESULT.deviceId, OTHER);
  EXPECT_EQ(RESULT.stats.deviceInfo.name, prop.name);
  ASSERT_TRUE(ROW.deviceId.has_value());
  EXPECT_EQ(*ROW.deviceId, OTHER);
  ASSERT_TRUE(ROW.gpuModel.has_value());
  EXPECT_EQ(*ROW.gpuModel, prop.name);

  // The case's own stream still serves its own device
  SaxpyFixtureData data;
  EXPECT_NO_THROW(perf.cudaWarmup(data.launch()));
}

/**
 * @test A kernel callback that throws in the measured window: the exception
 *       reaches the caller, no row is published, and the window is closed, so
 *       the case's next measurement and a new case's count only their own
 *       launches and compute the right result
 */
TEST_F(PerfGpuHarnessTest, ThrowingCallbackLeavesTheNextWindowClean) {
  const YieldEnvCleared CLEARED;
  const bool COUNTS = ub::CuptiCollector(false).isAvailable();
  const std::size_t LAUNCHES = batchCalls(cfg_.cycles);
  FillOnDevice fill(currentDevice());
  {
    ub::PerfGpuCase perf{uniqueSuite("GpuThrowDefault") + ".Kernel", cfg_};
    int calls = 0;
    try {
      static_cast<void>(
          perf.cudaKernel(throwingOnThirdCall(fill.launch(), calls), "fill").measure());
      ADD_FAILURE() << "the callback's exception did not reach the caller";
    } catch (const std::runtime_error& e) {
      EXPECT_STREQ(e.what(), CALLBACK_FAILED);
    }
    EXPECT_EQ(calls, 3);
    EXPECT_FALSE(ub::PerfRegistry::instance().take().has_value())
        << "the failed measurement published a row";
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);

    const ub::PerfGpuResult NEXT = perf.cudaKernel(fill.launch(), "fill").measure();
    static_cast<void>(lastRow());
    EXPECT_EQ(fill.firstWrong(), -1);
    if (COUNTS) {
      EXPECT_EQ(NEXT.stats.cupti.kernelLaunches, LAUNCHES)
          << "the case's next CUPTI batch counted launches it did not make";
    }
  }

  ub::PerfGpuCase fresh{uniqueSuite("GpuThrowDefault") + ".Fresh", cfg_};
  const ub::PerfGpuResult FRESH = fresh.cudaKernel(fill.launch(), "fill").measure();
  static_cast<void>(lastRow());
  EXPECT_EQ(fill.firstWrong(), -1);
  if (COUNTS) {
    EXPECT_EQ(FRESH.stats.cupti.kernelLaunches, LAUNCHES);
  }
}

/**
 * @test A callback that throws after withDeviceId() made the case's device
 *       current: the exception reaches the caller, no row is published, the
 *       caller's device is current again, and the case's next measurement on
 *       that device is clean and correct. With one GPU the named device is the
 *       caller's, so this covers the failure path's cleanup and a restoration
 *       to the same device, not a return from another device
 */
TEST_F(PerfGpuHarnessTest, WithDeviceIdRestoresTheCallersDeviceWhenTheCallbackThrows) {
  const YieldEnvCleared CLEARED;
  const bool COUNTS = ub::CuptiCollector(false).isAvailable();
  const std::size_t LAUNCHES = batchCalls(cfg_.cycles);
  ub::PerfGpuCase perf{uniqueSuite("GpuThrowOwn") + ".Kernel", cfg_};
  const int OWN = perf.gpuConfig().deviceId;
  const int CALLER = currentDevice();
  FillOnDevice fill(OWN);

  int calls = 0;
  try {
    static_cast<void>(perf.cudaKernel(throwingOnThirdCall(fill.launch(), calls), "fill")
                          .withDeviceId(OWN)
                          .measure());
    ADD_FAILURE() << "the callback's exception did not reach the caller";
  } catch (const std::runtime_error& e) {
    EXPECT_STREQ(e.what(), CALLBACK_FAILED);
  }
  EXPECT_EQ(calls, 3);
  EXPECT_EQ(fill.seenDevice(), OWN);
  EXPECT_FALSE(ub::PerfRegistry::instance().take().has_value())
      << "the failed measurement published a row";
  EXPECT_EQ(currentDevice(), CALLER) << "the caller's device is not current again";
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);

  const ub::PerfGpuResult NEXT = perf.cudaKernel(fill.launch(), "fill").withDeviceId(OWN).measure();
  const ub::PerfRow ROW = lastRow();
  EXPECT_EQ(fill.firstWrong(), -1);
  EXPECT_EQ(NEXT.deviceId, OWN);
  ASSERT_TRUE(ROW.deviceId.has_value());
  EXPECT_EQ(*ROW.deviceId, OWN);
  EXPECT_EQ(currentDevice(), CALLER);
  if (COUNTS) {
    EXPECT_EQ(NEXT.stats.cupti.kernelLaunches, LAUNCHES)
        << "the case's next CUPTI batch counted launches it did not make";
  }
}

/**
 * @test With two or more devices, a callback that throws after withDeviceId()
 *       made another device current: the caller's device is current again, no
 *       row is published, and the case's next measurement on that device is
 *       clean and correct
 */
TEST_F(PerfGpuHarnessTest, WithDeviceIdOnAnotherDeviceRestoresWhenTheCallbackThrows) {
  int count = 0;
  ASSERT_EQ(cudaGetDeviceCount(&count), cudaSuccess);
  if (count < 2) {
    GTEST_SKIP() << "needs two CUDA devices, this machine has " << count;
  }
  const YieldEnvCleared CLEARED;
  const bool COUNTS = ub::CuptiCollector(false).isAvailable();
  const std::size_t LAUNCHES = batchCalls(cfg_.cycles);
  ub::PerfGpuCase perf{uniqueSuite("GpuThrowOther") + ".Kernel", cfg_};
  const int OWN = perf.gpuConfig().deviceId;
  const int OTHER = (OWN + 1) % count;
  FillOnDevice fill(OTHER);
  ASSERT_EQ(currentDevice(), OWN);

  int calls = 0;
  try {
    static_cast<void>(perf.cudaKernel(throwingOnThirdCall(fill.launch(), calls), "fill")
                          .withDeviceId(OTHER)
                          .measure());
    ADD_FAILURE() << "the callback's exception did not reach the caller";
  } catch (const std::runtime_error& e) {
    EXPECT_STREQ(e.what(), CALLBACK_FAILED);
  }
  EXPECT_EQ(calls, 3);
  EXPECT_EQ(fill.seenDevice(), OTHER);
  EXPECT_FALSE(ub::PerfRegistry::instance().take().has_value())
      << "the failed measurement published a row";
  EXPECT_EQ(currentDevice(), OWN) << "the caller's device is not current again";

  const ub::PerfGpuResult NEXT =
      perf.cudaKernel(fill.launch(), "fill").withDeviceId(OTHER).measure();
  const ub::PerfRow ROW = lastRow();
  EXPECT_EQ(fill.firstWrong(), -1);
  EXPECT_EQ(NEXT.deviceId, OTHER);
  ASSERT_TRUE(ROW.deviceId.has_value());
  EXPECT_EQ(*ROW.deviceId, OTHER);
  EXPECT_EQ(currentDevice(), OWN);
  if (COUNTS) {
    EXPECT_EQ(NEXT.stats.cupti.kernelLaunches, LAUNCHES)
        << "the case's next CUPTI batch counted launches it did not make";
  }
}

/* ----------------------------- Worker Start Failure ----------------------------- */

#ifndef WORKER_START_SANITIZER

namespace {

/**
 * @brief The thread start a test makes fail: the first std::thread start of
 *        the arming thread while it is armed (FirstThreadStartFails). The
 *        program's pthread_create, defined below, reads it.
 */
struct ThreadStartFailure {
  std::atomic<std::thread::id> armedBy{}; ///< The arming thread; no thread while disarmed
  std::atomic<bool> fired{false};         ///< A start failed since the arming
};

/** @brief The process's one; never destroyed, since threads start until the process exits. */
ThreadStartFailure& threadStartFailure() {
  static ThreadStartFailure* const FAILURE = new ThreadStartFailure;
  return *FAILURE;
}

/** @brief True when @p code is in libstdc++, where std::thread's constructor starts its thread. */
bool inLibstdcxx(const void* code) {
  Dl_info origin{};
  return dladdr(code, &origin) != 0 && origin.dli_fname != nullptr &&
         std::strstr(origin.dli_fname, "libstdc++") != nullptr;
}

/**
 * @brief True for the one start to fail: called from @p caller in libstdc++
 *        (a std::thread) on the arming thread, the first since the arming.
 *        Other starts pass on, CUPTI's among them: it starts its threads from
 *        its own library.
 */
bool failsThisStart(const void* caller) {
  ThreadStartFailure& failure = threadStartFailure();
  return failure.armedBy.load() == std::this_thread::get_id() && inLibstdcxx(caller) &&
         !failure.fired.exchange(true);
}

/**
 * @brief For its scope, the first std::thread the constructing thread starts
 *        fails as in a process that can make no more threads: pthread_create
 *        returns EAGAIN, so std::thread throws std::system_error. Every other
 *        start passes on. Disarmed when the scope ends, fired or not.
 */
class FirstThreadStartFails {
public:
  FirstThreadStartFails() {
    threadStartFailure().fired.store(false);
    threadStartFailure().armedBy.store(std::this_thread::get_id());
  }

  ~FirstThreadStartFails() { threadStartFailure().armedBy.store(std::thread::id()); }

  FirstThreadStartFails(const FirstThreadStartFails&) = delete;
  FirstThreadStartFails& operator=(const FirstThreadStartFails&) = delete;

  /** @brief True once a start failed since the arming. */
  [[nodiscard]] bool fired() const { return threadStartFailure().fired.load(); }
};

} // namespace

// The program's pthread_create. libstdc++, CUPTI and the CUDA libraries import
// pthread_create, and the dynamic linker binds an import to the program's own
// definition before any library's, so the threads they start are started
// here; each start is passed on to the C library's, except the one an armed
// FirstThreadStartFails fails. The harness has no hook for this.
extern "C" __attribute__((visibility("default"))) int
pthread_create(pthread_t* thread, const pthread_attr_t* attributes, void* (*start)(void*),
               void* argument) noexcept {
  static const auto REAL = [] {
    void* next = dlsym(RTLD_NEXT, "pthread_create");
    if (next == nullptr) {
      std::fprintf(stderr, "PerfGpuHarness_uTest: no pthread_create after the test program's\n");
      std::abort();
    }
    return reinterpret_cast<decltype(&::pthread_create)>(next);
  }();
  if (failsThisStart(__builtin_return_address(0))) {
    return EAGAIN;
  }
  return REAL(thread, attributes, start, argument);
}

#endif // WORKER_START_SANITIZER

/**
 * @test Under --capture-um, a multi-GPU measurement whose first worker cannot
 *       be started (its std::thread's start fails with EAGAIN): the exception
 *       reaches the caller, no row is published, and the unified-memory window
 *       is closed by then, so the host's use of managed memory after the
 *       failure is in no window: the same case's next measurement, of a kernel
 *       on device memory, counts no fault and no migration, in its result and
 *       in its row. Skipped, with CUPTI's or the collector's words, on a device
 *       where a collector asked for the counters is refused them, and, naming
 *       the sanitizer, in an address- or thread-sanitizer build
 */
TEST_F(PerfGpuHarnessTest, MultiGpuWorkerThatCannotStartLeavesTheNextWindowClean) {
#ifdef WORKER_START_SANITIZER
  GTEST_SKIP() << "this binary is built with the "
               << (std::string(WORKER_START_SANITIZER) == "asan" ? "address" : "thread")
               << " sanitizer (SANITIZER=" << WORKER_START_SANITIZER
               << "), whose runtime intercepts pthread_create itself; a pthread_create "
                  "defined in the program would start every thread past it, so this build "
                  "defines none and fails no worker's start";
#else
  const YieldEnvCleared CLEARED;
  const std::string REFUSED = unifiedMemoryRefusedHere();
  if (!REFUSED.empty()) {
    GTEST_SKIP() << REFUSED;
  }
  const ScopedGpuConfig CAPTURE(parsedGpuFlags({"--capture-um"}));
  // 1 MiB of managed memory a kernel writes, so its pages are on the device
  // when the host touches them after the failed attempt.
  constexpr int MANAGED_FLOATS = 1 << 18;
  constexpr int PAGE_FLOATS = 4096 / static_cast<int>(sizeof(float));
  const ManagedFloats MANAGED(MANAGED_FLOATS);
  ASSERT_NE(MANAGED.data, nullptr) << "cudaMallocManaged failed";
  fillKernel<<<(MANAGED_FLOATS + BLOCK - 1) / BLOCK, BLOCK>>>(MANAGED.data, MANAGED_FLOATS,
                                                              FILL_BASE);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  // Both attempts launch a kernel on device memory, which migrates nothing.
  FillOnDevice fill(currentDevice());
  const ub::PerfGpuCase::KernelFn LAUNCH = fill.launch();
  const auto ON_DEVICE = [&LAUNCH](int, cudaStream_t s) { LAUNCH(s); };
  ub::PerfGpuCase perf{uniqueSuite("GpuWorkerStartFails") + ".MultiGpu", cfg_};

  {
    const FirstThreadStartFails FAIL_FIRST_START;
    try {
      static_cast<void>(perf.cudaKernelMultiGpu(1, ON_DEVICE, "fill").measure());
      ADD_FAILURE() << "the worker's failed start did not reach the caller";
    } catch (const std::system_error& e) {
      EXPECT_EQ(e.code().value(), EAGAIN) << e.what();
    }
    EXPECT_TRUE(FAIL_FIRST_START.fired())
        << "no std::thread start of this thread reached the test program's pthread_create";
  }
  EXPECT_FALSE(ub::PerfRegistry::instance().take().has_value())
      << "the failed measurement published a row";

  // The host reads and writes every page: faults on the host and migrations
  // to it, which a window still open would count.
  volatile float* host = MANAGED.data;
  for (int i = 0; i < MANAGED_FLOATS; i += PAGE_FLOATS) {
    host[i] = host[i] + 1.0F;
  }

  const ub::MultiGpuResult RETRY = perf.cudaKernelMultiGpu(1, ON_DEVICE, "fill").measure();
  EXPECT_EQ(fill.firstWrong(), -1) << "the retry did not fill the buffer";
  EXPECT_TRUE(ub::ProfilerRegistry::instance().failures().empty())
      << "the retry recorded a profile failure";
  ASSERT_TRUE(RETRY.aggregatedStats.unifiedMemory.has_value())
      << "this device's CUPTI records the counters, and the retry carries none";
  const ub::UnifiedMemoryProfile& UM = *RETRY.aggregatedStats.unifiedMemory;
  EXPECT_EQ(UM.pageFaults, 0U) << "the retry counted the host's faults after the failure";
  EXPECT_EQ(UM.h2dMigrations, 0U);
  EXPECT_EQ(UM.d2hMigrations, 0U) << "the retry counted the host's migrations after the failure";
  EXPECT_EQ(UM.h2dBytes + UM.d2hBytes, 0U);
  EXPECT_DOUBLE_EQ(UM.migrationTimeUs, 0.0);
  EXPECT_EQ(UM.thrashingEvents, 0U);
  const std::vector<std::map<std::string, std::string>> ROWS = writeRowsAndRead();
  ASSERT_EQ(ROWS.size(), 1U) << "the retry did not publish its row";
  for (const std::string& column : UM_COLUMNS) {
    EXPECT_EQ(ROWS[0].at(column), column == "umMigrationTimeUs" ? "0.000000" : "0") << column;
  }
#endif
}

/* ----------------------------- Setup Failures ----------------------------- */

namespace {

namespace bt = vernier::bench::test;

/** @brief A step of a device's setup that a test makes fail. */
struct SetupStep {
  bt::CudaSetupFailure failure; ///< What CudaHandleRecorder makes fail
  const char* name;             ///< The step, for the test's messages
  int eventsBefore;             ///< Events the setup made before this step failed
};

/// Every step after the stream: each event, then the properties, read after both.
constexpr SetupStep SETUP_STEPS[] = {
    {bt::CudaSetupFailure::FirstEvent, "the first event", 0},
    {bt::CudaSetupFailure::SecondEvent, "the second event", 1},
    {bt::CudaSetupFailure::Properties, "the device properties", 2},
};

} // namespace

/**
 * @test A case whose device setup fails after it made its stream (at the first
 *       event, the second event, or the properties read after both): the
 *       exception reaches the caller, every stream and event the setup made is
 *       destroyed, the caller's device, the recorder's emulated device 1, is
 *       current again, and a new case on the case's device measures there
 *       and, when it ends, destroys all it made
 */
TEST_F(PerfGpuHarnessTest, CaseSetupThatFailsLeavesNoHandleAndANewCaseMeasures) {
  if (!bt::cudaHandleRecorderAvailable()) {
    GTEST_SKIP() << bt::cudaHandleRecorderUnavailableReason();
  }
  const std::string INJECTED = cudaGetErrorString(bt::injectedCudaError());
  for (const SetupStep& STEP : SETUP_STEPS) {
    SCOPED_TRACE(STEP.name);
    bt::startCudaHandleRecording(STEP.failure, bt::CudaDevices::EmulatedPeer);
    EXPECT_EQ(cudaSetDevice(1), cudaSuccess);
    try {
      const ub::PerfGpuCase PERF{uniqueSuite("GpuSetupFails") + ".Kernel", cfg_};
      ADD_FAILURE() << "the case was made although " << STEP.name << " failed";
    } catch (const std::runtime_error& e) {
      EXPECT_EQ(std::string(e.what()), INJECTED);
    }
    EXPECT_EQ(currentDevice(), 1) << "the caller's device is not current again";
    const bt::CudaHandleCounts FAILED = bt::stopCudaHandleRecording();
    EXPECT_EQ(FAILED.streamsMade, 1) << "the recorder saw no stream made: the setup's calls "
                                        "did not reach it";
    EXPECT_EQ(FAILED.eventsMade, STEP.eventsBefore);
    EXPECT_EQ(FAILED.streamsLeft, 0) << "the failed setup left its stream";
    EXPECT_EQ(FAILED.eventsLeft, 0) << "the failed setup left its events";

    // A new case on the same device is made, measures there, and ends with
    // nothing it made left behind.
    bt::startCudaHandleRecording(bt::CudaSetupFailure::None);
    {
      ub::PerfGpuCase perf{uniqueSuite("GpuSetupRetry") + ".Kernel", cfg_};
      FillOnDevice fill(perf.gpuConfig().deviceId);
      static_cast<void>(perf.cudaKernel(fill.launch(), "fill").measure());
      static_cast<void>(lastRow());
      EXPECT_EQ(fill.seenDevice(), perf.gpuConfig().deviceId);
      EXPECT_EQ(fill.firstWrong(), -1) << "the new case's launch did not fill the buffer";
    }
    const bt::CudaHandleCounts RETRIED = bt::stopCudaHandleRecording();
    EXPECT_EQ(RETRIED.streamsMade, 1);
    EXPECT_EQ(RETRIED.eventsMade, 2);
    EXPECT_EQ(RETRIED.streamsLeft, 0) << "the new case left its stream";
    EXPECT_EQ(RETRIED.eventsLeft, 0) << "the new case left its events";
  }
}

/**
 * @test With two or more devices, withDeviceId() naming another device whose
 *       setup fails after it made its stream: the exception reaches the caller
 *       before any hook or row, every stream and event that setup made is
 *       destroyed, the caller's device is current again, and the retry makes
 *       that device's resources anew (nothing half-made was kept), measures
 *       there, and those resources end with the case
 */
TEST_F(PerfGpuHarnessTest, WithDeviceIdSetupThatFailsLeavesNoHandleAndTheRetryMeasures) {
  int count = 0;
  ASSERT_EQ(cudaGetDeviceCount(&count), cudaSuccess);
  if (count < 2) {
    GTEST_SKIP() << "needs two CUDA devices, this machine has " << count;
  }
  if (!bt::cudaHandleRecorderAvailable()) {
    GTEST_SKIP() << bt::cudaHandleRecorderUnavailableReason();
  }
  const std::string INJECTED = cudaGetErrorString(bt::injectedCudaError());
  for (const SetupStep& STEP : SETUP_STEPS) {
    SCOPED_TRACE(STEP.name);
    {
      ub::PerfGpuCase perf{uniqueSuite("GpuSetupOther") + ".Kernel", cfg_};
      const int OWN = perf.gpuConfig().deviceId;
      const int OTHER = (OWN + 1) % count;
      FillOnDevice fill(OTHER);
      HookLog log;
      installLoggingHooks(perf, log);
      ASSERT_EQ(currentDevice(), OWN);

      bt::startCudaHandleRecording(STEP.failure);
      try {
        static_cast<void>(perf.cudaKernel(fill.launch(), "fill").withDeviceId(OTHER).measure());
        ADD_FAILURE() << "measured although " << STEP.name << " failed";
      } catch (const std::runtime_error& e) {
        EXPECT_EQ(std::string(e.what()), INJECTED);
      }
      const bt::CudaHandleCounts FAILED = bt::stopCudaHandleRecording();
      EXPECT_EQ(FAILED.streamsMade, 1) << "the recorder saw no stream made: the setup's calls "
                                          "did not reach it";
      EXPECT_EQ(FAILED.eventsMade, STEP.eventsBefore);
      EXPECT_EQ(FAILED.streamsLeft, 0) << "the failed setup left its stream";
      EXPECT_EQ(FAILED.eventsLeft, 0) << "the failed setup left its events";
      EXPECT_EQ(currentDevice(), OWN) << "the caller's device is not current again";
      EXPECT_EQ(log.calls, "") << "the failed setup opened a profiler window";
      EXPECT_FALSE(ub::PerfRegistry::instance().take().has_value())
          << "the failed setup published a row";

      bt::startCudaHandleRecording(bt::CudaSetupFailure::None);
      const ub::PerfGpuResult RESULT =
          perf.cudaKernel(fill.launch(), "fill").withDeviceId(OTHER).measure();
      static_cast<void>(lastRow());
      const bt::CudaHandleCounts KEPT = bt::cudaHandleCounts();
      EXPECT_EQ(KEPT.streamsMade, 1) << "the retry did not make the device's resources anew";
      EXPECT_EQ(KEPT.eventsMade, 2);
      EXPECT_EQ(fill.seenDevice(), OTHER);
      EXPECT_EQ(fill.firstWrong(), -1) << "the retry did not fill the other device's buffer";
      EXPECT_EQ(RESULT.deviceId, OTHER);
      EXPECT_EQ(currentDevice(), OWN);
    }
    const bt::CudaHandleCounts ENDED = bt::stopCudaHandleRecording();
    EXPECT_EQ(ENDED.streamsLeft, 0) << "the other device's stream outlived the case";
    EXPECT_EQ(ENDED.eventsLeft, 0) << "the other device's events outlived the case";
  }
}

/* ----------------------------- P2P Timing ----------------------------- */

namespace {

/// The bytes each timed peer copy here moves.
constexpr std::size_t P2P_BYTES = std::size_t{16} << 20;

/// Both directions between devices 0 and 1, as (source, destination).
constexpr std::pair<int, int> DIRECTIONS[] = {{0, 1}, {1, 0}};

/** @brief A multi-GPU kernel that launches nothing: the peer copy is what is measured. */
void noKernel(int /*deviceId*/, cudaStream_t /*stream*/) {}

/**
 * @brief A recording for a scope: started on construction and stopped when the
 *        scope ends, by a failed assertion included, unless stop() came first.
 */
class ScopedRecording {
public:
  ScopedRecording(bt::CudaSetupFailure failure, bt::CudaDevices devices) {
    bt::startCudaHandleRecording(failure, devices);
  }

  ~ScopedRecording() {
    if (running_) {
      static_cast<void>(bt::stopCudaHandleRecording());
    }
  }

  ScopedRecording(const ScopedRecording&) = delete;
  ScopedRecording& operator=(const ScopedRecording&) = delete;

  /** @brief Ends the recording and returns its counts. */
  bt::CudaHandleCounts stop() {
    running_ = false;
    return bt::stopCudaHandleRecording();
  }

private:
  bool running_ = true;
};

/**
 * @brief Makes @p device current for a scope, as a caller would; the device
 *        current before is current again after.
 */
class CallerDevice {
public:
  explicit CallerDevice(int device) : saved_(currentDevice()) { cudaSetDevice(device); }

  ~CallerDevice() { cudaSetDevice(saved_); }

  CallerDevice(const CallerDevice&) = delete;
  CallerDevice& operator=(const CallerDevice&) = delete;

private:
  int saved_;
};

/**
 * @brief The message of the exception @p test's measurement throws when the
 *        recorder refuses what @p what names: a lookup of the current device
 *        or a switch.
 */
std::string deviceRefused(const std::string& test, const std::string& what) {
  return test + ": " + what + ": " + cudaGetErrorName(cudaErrorDevicesUnavailable) + " (" +
         cudaGetErrorString(cudaErrorDevicesUnavailable) + ")";
}

/**
 * @brief The handle calls of a peer copy of P2P_BYTES from @p src to @p dst
 *        timed on its source device, as CudaHandleRecorder traces them: the
 *        destination's buffer, then the source's buffer, stream and two
 *        events; the start record, the copy and the stop record on that
 *        stream and the read of their time; then every release in reverse
 *        order, each with its own device current.
 */
std::vector<std::string> timedPeerCopy(int src, int dst) {
  const std::string SRC = std::to_string(src);
  const std::string DST = std::to_string(dst);
  const std::string ON_STREAM = " S1@" + SRC;
  return {
      "cudaMalloc A1@" + DST,
      "cudaMalloc A2@" + SRC,
      "cudaStreamCreate S1@" + SRC,
      "cudaEventCreate E1@" + SRC,
      "cudaEventCreate E2@" + SRC,
      "cudaEventRecord E1@" + SRC + ON_STREAM,
      "cudaMemcpyPeerAsync A1@" + DST + " " + DST + " A2@" + SRC + " " + SRC + " " +
          std::to_string(P2P_BYTES) + ON_STREAM,
      "cudaEventRecord E2@" + SRC + ON_STREAM,
      "cudaEventElapsedTime E1@" + SRC + " E2@" + SRC,
      "cudaEventDestroy E2@" + SRC + " with " + SRC + " current",
      "cudaEventDestroy E1@" + SRC + " with " + SRC + " current",
      "cudaStreamDestroy S1@" + SRC + " with " + SRC + " current",
      "cudaFree A2@" + SRC + " with " + SRC + " current",
      "cudaFree A1@" + DST + " with " + DST + " current",
  };
}

/**
 * @brief Times a peer copy of P2P_BYTES from @p src to @p dst, peer access
 *        asked for, in a two-device measurement of @p perf (made before), with
 *        device 1 the caller's and @p devices recorded, and checks how it was
 *        timed: the calls of timedPeerCopy(), nothing refused, left or released
 *        off its device, the caller's device current again, and the profile's
 *        time the elapsed time read, its bandwidth in the metrics and the row.
 */
void expectTimedPeerCopy(ub::PerfGpuCase& perf, bt::CudaDevices devices, int src, int dst) {
  SCOPED_TRACE("from device " + std::to_string(src) + " to device " + std::to_string(dst));
  ScopedRecording recording(bt::CudaSetupFailure::None, devices);
  const CallerDevice CALLER(1);
  ASSERT_EQ(currentDevice(), 1);

  std::optional<ub::MultiGpuResult> result;
  try {
    result = perf.cudaKernelMultiGpu(2, noKernel)
                 .withP2PAccess()
                 .measureP2PBandwidth(src, dst, P2P_BYTES)
                 .measure();
  } catch (const std::runtime_error& e) {
    ADD_FAILURE() << "the timed peer copy threw: " << e.what();
  }
  EXPECT_EQ(currentDevice(), 1) << "the caller's device is not current again";
  const std::vector<std::string> TRACE = bt::cudaHandleTrace();
  const std::vector<float> ELAPSED = bt::cudaElapsedTimes();
  const bt::CudaHandleCounts COUNTS = recording.stop();

  // The calls reached the recorder: a record, copy or read bound elsewhere
  // leaves this trace short, never a pass on the runtime's own devices.
  EXPECT_EQ(TRACE, timedPeerCopy(src, dst));
  EXPECT_EQ(COUNTS.refusedCalls, 0);
  EXPECT_EQ(COUNTS.allocationsMade, 2);
  EXPECT_EQ(COUNTS.streamsMade, 3) << "the copy's stream and one per device's kernels";
  EXPECT_EQ(COUNTS.eventsMade, 6) << "the copy's two and two per device's kernels";
  EXPECT_EQ(COUNTS.allocationsLeft, 0);
  EXPECT_EQ(COUNTS.streamsLeft, 0);
  EXPECT_EQ(COUNTS.eventsLeft, 0);
  EXPECT_EQ(COUNTS.releasedOffDevice, 0);

  ASSERT_TRUE(result.has_value());
  const std::optional<ub::PerfRow> ROW = ub::PerfRegistry::instance().take();
  ASSERT_TRUE(ROW.has_value()) << "the harness published no row";
  ASSERT_TRUE(result->aggregatedStats.p2pProfile.has_value());
  const ub::P2PTransferProfile& P2P = *result->aggregatedStats.p2pProfile;
  EXPECT_EQ(P2P.srcDevice, src);
  EXPECT_EQ(P2P.dstDevice, dst);
  EXPECT_EQ(P2P.bytes, P2P_BYTES);
  EXPECT_TRUE(P2P.accessEnabled);
  ASSERT_EQ(ELAPSED.size(), 1U) << "the copy's time was not read once";
  EXPECT_EQ(P2P.timeUs, ELAPSED[0] * 1000.0);
  ASSERT_TRUE(result->aggregatedStats.multiGpu.has_value());
  EXPECT_EQ(result->aggregatedStats.multiGpu->p2pBandwidthGBs, P2P.bandwidthGBs());
  ASSERT_TRUE(ROW->p2pBandwidthGBs.has_value());
  EXPECT_EQ(*ROW->p2pBandwidthGBs, P2P.bandwidthGBs());
}

/** @brief A step of a timed peer copy that a test makes fail, and what was made before it. */
struct CopyStep {
  bt::CudaSetupFailure failure; ///< What CudaHandleRecorder makes fail
  const char* name;             ///< The step, for the test's messages
  int allocationsBefore;        ///< Allocations made before this step failed
  int streamsBefore;            ///< Streams made before it
  int eventsBefore;             ///< Events made before it
};

/// Every step of a timed peer copy that acquires or uses something, in order.
constexpr CopyStep COPY_STEPS[] = {
    {bt::CudaSetupFailure::FirstAllocation, "the first allocation", 0, 0, 0},
    {bt::CudaSetupFailure::SecondAllocation, "the second allocation", 1, 0, 0},
    {bt::CudaSetupFailure::FirstStream, "the stream", 2, 0, 0},
    {bt::CudaSetupFailure::FirstEvent, "the first event", 2, 1, 0},
    {bt::CudaSetupFailure::SecondEvent, "the second event", 2, 1, 1},
    {bt::CudaSetupFailure::PeerCopy, "the peer copy", 2, 1, 2},
    {bt::CudaSetupFailure::ElapsedTime, "the elapsed-time read", 2, 1, 2},
};

} // namespace

/**
 * @test A peer copy is timed with events of its stream's device. Under an
 *       emulated second device that, as CUDA does between two devices,
 *       refuses an event recorded on another device's stream, a copy from
 *       device 0 to 1 and one from 1 to 0, peer access asked for and device 1
 *       the caller's, each make the destination's buffer on the destination,
 *       the source's buffer, stream and both events on the source, record,
 *       copy, record and read the time on that stream, and release everything
 *       with its own device current; the profile's time is the time read,
 *       nothing is refused or left, and the caller's device is current again
 */
TEST_F(PerfGpuHarnessTest, P2PTimingRecordsOnTheCopyStreamsDevice) {
  if (!bt::cudaHandleRecorderAvailable()) {
    GTEST_SKIP() << bt::cudaHandleRecorderUnavailableReason();
  }
  ub::PerfGpuCase perf{uniqueSuite("GpuP2PTiming") + ".Copy", cfg_};
  for (const auto& [SRC, DST] : DIRECTIONS) {
    expectTimedPeerCopy(perf, bt::CudaDevices::EmulatedPeer, SRC, DST);
  }
}

/**
 * @test A timed peer copy whose CUDA call fails at any step, from the first
 *       allocation to the elapsed-time read, in either direction under the
 *       emulated second device: the injected error reaches the caller, every
 *       buffer, stream and event made before it is released with its own
 *       device current, no row is published, the caller's device is current
 *       again, and the same case then times the copy as the test above checks
 */
TEST_F(PerfGpuHarnessTest, P2PTimingThatFailsLeavesNothingAndRestoresTheDevice) {
  if (!bt::cudaHandleRecorderAvailable()) {
    GTEST_SKIP() << bt::cudaHandleRecorderUnavailableReason();
  }
  const std::string INJECTED = cudaGetErrorString(bt::injectedCudaError());
  ub::PerfGpuCase perf{uniqueSuite("GpuP2PFails") + ".Copy", cfg_};
  for (const auto& [SRC, DST] : DIRECTIONS) {
    for (const CopyStep& STEP : COPY_STEPS) {
      SCOPED_TRACE(std::string(STEP.name) + ", from device " + std::to_string(SRC) + " to device " +
                   std::to_string(DST));
      {
        ScopedRecording recording(STEP.failure, bt::CudaDevices::EmulatedPeer);
        const CallerDevice CALLER(1);
        try {
          static_cast<void>(perf.cudaKernelMultiGpu(2, noKernel)
                                .measureP2PBandwidth(SRC, DST, P2P_BYTES)
                                .measure());
          ADD_FAILURE() << "measured although " << STEP.name << " failed";
        } catch (const std::runtime_error& e) {
          EXPECT_EQ(std::string(e.what()), INJECTED);
        }
        EXPECT_EQ(currentDevice(), 1) << "the caller's device is not current again";
        EXPECT_FALSE(ub::PerfRegistry::instance().take().has_value())
            << "the failed measurement published a row";
        const bt::CudaHandleCounts FAILED = recording.stop();
        EXPECT_EQ(FAILED.allocationsMade, STEP.allocationsBefore);
        EXPECT_EQ(FAILED.streamsMade, STEP.streamsBefore);
        EXPECT_EQ(FAILED.eventsMade, STEP.eventsBefore);
        EXPECT_EQ(FAILED.allocationsLeft, 0) << "the failed copy left its buffers";
        EXPECT_EQ(FAILED.streamsLeft, 0) << "the failed copy left its stream";
        EXPECT_EQ(FAILED.eventsLeft, 0) << "the failed copy left its events";
        EXPECT_EQ(FAILED.releasedOffDevice, 0);
        EXPECT_EQ(FAILED.refusedCalls, 0);
      }

      // The same case then times the copy as a case that never failed does.
      expectTimedPeerCopy(perf, bt::CudaDevices::EmulatedPeer, SRC, DST);
    }
  }
}

/**
 * @test With two CUDA devices that are each other's peers, a peer copy from
 *       device 0 to 1 and one from 1 to 0, peer access asked for, are timed
 *       as under the emulated device, on the real devices, whose driver
 *       refuses an event recorded on another device's stream: the stop event,
 *       recorded after the copy on its stream, completed and was read, so the
 *       copy completed. Bandwidth is not checked. Elsewhere it skips, and no
 *       physical peer copy is run
 */
TEST_F(PerfGpuHarnessTest, P2PTimingBetweenTwoPeerDevicesTimesTheCopy) {
  int count = 0;
  ASSERT_EQ(cudaGetDeviceCount(&count), cudaSuccess);
  int forward = 0;
  int backward = 0;
  if (count >= 2) {
    ASSERT_EQ(cudaDeviceCanAccessPeer(&forward, 0, 1), cudaSuccess);
    ASSERT_EQ(cudaDeviceCanAccessPeer(&backward, 1, 0), cudaSuccess);
  }
  if (forward == 0 || backward == 0) {
    GTEST_SKIP() << "needs two CUDA devices that are each other's peers; this machine has " << count
                 << (count >= 2 ? ", and devices 0 and 1 are not peers both ways" : "")
                 << ", so no physical peer copy is run here";
  }
  if (!bt::cudaHandleRecorderAvailable()) {
    GTEST_SKIP() << bt::cudaHandleRecorderUnavailableReason();
  }
  ub::PerfGpuCase perf{uniqueSuite("GpuP2PPeers") + ".Copy", cfg_};
  for (const auto& [SRC, DST] : DIRECTIONS) {
    expectTimedPeerCopy(perf, bt::CudaDevices::Real, SRC, DST);
  }
}

/**
 * @test withP2PAccess() leaves the caller's device current and no error.
 *       Under the emulated second device, with device 0 the caller's, two
 *       two-device measurements each enable peer access both ways, the second
 *       finding it enabled already: each reports P2P enabled, the caller's
 *       device is current after each, and cudaGetLastError() has nothing to
 *       report
 */
TEST_F(PerfGpuHarnessTest, WithP2PAccessRestoresTheDeviceAndLeavesNoError) {
  if (!bt::cudaHandleRecorderAvailable()) {
    GTEST_SKIP() << bt::cudaHandleRecorderUnavailableReason();
  }
  ub::PerfGpuCase perf{uniqueSuite("GpuP2PAccess") + ".Enable", cfg_};
  ScopedRecording recording(bt::CudaSetupFailure::None, bt::CudaDevices::EmulatedPeer);
  const CallerDevice CALLER(0);
  ASSERT_EQ(currentDevice(), 0);
  for (const char* pass : {"access enabled", "access enabled already"}) {
    SCOPED_TRACE(pass);
    ub::MultiGpuResult result;
    EXPECT_NO_THROW(result = perf.cudaKernelMultiGpu(2, noKernel).withP2PAccess().measure());
    static_cast<void>(lastRow());
    ASSERT_TRUE(result.aggregatedStats.multiGpu.has_value());
    EXPECT_TRUE(result.aggregatedStats.multiGpu->p2pEnabled);
    EXPECT_EQ(currentDevice(), 0) << "the caller's device is not current again";
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  }
  const bt::CudaHandleCounts COUNTS = recording.stop();
  EXPECT_EQ(COUNTS.peerAccessEnables, 4) << "the harness's enables did not reach the emulation";
}

/**
 * @test withP2PAccess() whose enable of a pair fails leaves no error either.
 *       Under the emulated second device, with device 0 the caller's, the
 *       first enable fails with cudaErrorTooManyPeers: the measurement goes
 *       on, the other pair's enable is still made, so P2P is reported
 *       enabled, the caller's device is current again, and cudaGetLastError()
 *       has nothing to report
 */
TEST_F(PerfGpuHarnessTest, WithP2PAccessThatCannotEnableAPairLeavesNoError) {
  if (!bt::cudaHandleRecorderAvailable()) {
    GTEST_SKIP() << bt::cudaHandleRecorderUnavailableReason();
  }
  ub::PerfGpuCase perf{uniqueSuite("GpuP2PAccess") + ".Refused", cfg_};
  ScopedRecording recording(bt::CudaSetupFailure::PeerAccess, bt::CudaDevices::EmulatedPeer);
  const CallerDevice CALLER(0);
  ASSERT_EQ(currentDevice(), 0);
  ub::MultiGpuResult result;
  EXPECT_NO_THROW(result = perf.cudaKernelMultiGpu(2, noKernel).withP2PAccess().measure());
  static_cast<void>(lastRow());
  ASSERT_TRUE(result.aggregatedStats.multiGpu.has_value());
  EXPECT_TRUE(result.aggregatedStats.multiGpu->p2pEnabled) << "the other pair has access";
  EXPECT_EQ(currentDevice(), 0) << "the caller's device is not current again";
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  const bt::CudaHandleCounts COUNTS = recording.stop();
  EXPECT_EQ(COUNTS.peerAccessEnables, 2) << "the enable after the failed one was not made";
}

/**
 * @test P2P is reported enabled only when a pair has it: under the emulated
 *       second device, a two-device measurement that did not ask for peer
 *       access reports it off and makes no enable, and one whose every enable
 *       fails with cudaErrorTooManyPeers reports it off too, after trying both
 *       pairs
 */
TEST_F(PerfGpuHarnessTest, P2PIsReportedEnabledOnlyWhenAPairHasIt) {
  if (!bt::cudaHandleRecorderAvailable()) {
    GTEST_SKIP() << bt::cudaHandleRecorderUnavailableReason();
  }
  ub::PerfGpuCase perf{uniqueSuite("GpuP2PAccess") + ".Reported", cfg_};
  const CallerDevice CALLER(0);
  {
    ScopedRecording recording(bt::CudaSetupFailure::None, bt::CudaDevices::EmulatedPeer);
    const ub::MultiGpuResult NOT_ASKED = perf.cudaKernelMultiGpu(2, noKernel).measure();
    static_cast<void>(lastRow());
    ASSERT_TRUE(NOT_ASKED.aggregatedStats.multiGpu.has_value());
    EXPECT_FALSE(NOT_ASKED.aggregatedStats.multiGpu->p2pEnabled) << "not asked for";
    EXPECT_EQ(recording.stop().peerAccessEnables, 0);
  }
  {
    ScopedRecording recording(bt::CudaSetupFailure::EveryPeerAccess, bt::CudaDevices::EmulatedPeer);
    const ub::MultiGpuResult REFUSED =
        perf.cudaKernelMultiGpu(2, noKernel).withP2PAccess().measure();
    static_cast<void>(lastRow());
    ASSERT_TRUE(REFUSED.aggregatedStats.multiGpu.has_value());
    EXPECT_FALSE(REFUSED.aggregatedStats.multiGpu->p2pEnabled) << "every enable refused";
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    EXPECT_EQ(recording.stop().peerAccessEnables, 2);
  }
}

/**
 * @test withP2PAccess() that cannot make a peer current leaves no error
 *       either. Under the emulated second device, with device 0 the caller's,
 *       the first switch to device 1 fails with cudaErrorDevicesUnavailable,
 *       as it does for a device another process holds in exclusive-process
 *       mode: the measurement goes on, device 0's enable is still made and
 *       device 1's is skipped, the caller's device is current again, and
 *       cudaGetLastError() has nothing to report
 */
TEST_F(PerfGpuHarnessTest, WithP2PAccessThatCannotSwitchToAPeerLeavesNoError) {
  if (!bt::cudaHandleRecorderAvailable()) {
    GTEST_SKIP() << bt::cudaHandleRecorderUnavailableReason();
  }
  ub::PerfGpuCase perf{uniqueSuite("GpuP2PAccess") + ".Unavailable", cfg_};
  ScopedRecording recording(bt::CudaSetupFailure::PeerSwitch, bt::CudaDevices::EmulatedPeer);
  const CallerDevice CALLER(0);
  ASSERT_EQ(currentDevice(), 0);
  EXPECT_NO_THROW(
      static_cast<void>(perf.cudaKernelMultiGpu(2, noKernel).withP2PAccess().measure()));
  static_cast<void>(lastRow());
  EXPECT_EQ(currentDevice(), 0) << "the caller's device is not current again";
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  const bt::CudaHandleCounts COUNTS = recording.stop();
  EXPECT_EQ(COUNTS.peerAccessEnables, 1) << "device 0's enable was not made, or device 1's was too";
}

/**
 * @test A multi-GPU measurement over more devices than this process sees, or
 *       over none, is refused before anything runs: std::invalid_argument
 *       naming the count and the devices present, no hook called and no row
 *       published, for one device more than the process has, for 0 and for -1
 */
TEST_F(PerfGpuHarnessTest, MultiGpuCountAboveTheDevicesIsRefused) {
  int count = 0;
  ASSERT_EQ(cudaGetDeviceCount(&count), cudaSuccess);
  for (const int ASKED : {count + 1, 0, -1}) {
    SCOPED_TRACE("cudaKernelMultiGpu(" + std::to_string(ASKED) + ")");
    ub::PerfGpuCase perf{uniqueSuite("GpuMultiGpuCount") + ".MultiGpu", cfg_};
    int hooks = 0;
    perf.setBeforeMeasureHook([&hooks](const ub::PerfGpuCase&) { ++hooks; });
    perf.setAfterMeasureHook([&hooks](const ub::PerfGpuCase&, const ub::GpuStats&) { ++hooks; });
    perf.setAbortMeasureHook([&hooks](const ub::PerfGpuCase&) { ++hooks; });
    std::string refusal;
    try {
      static_cast<void>(perf.cudaKernelMultiGpu(ASKED, noKernel).measure());
    } catch (const std::invalid_argument& e) {
      refusal = e.what();
    }
    EXPECT_EQ(refusal, "cudaKernelMultiGpu(" + std::to_string(ASKED) + ") asks for " +
                           std::to_string(ASKED) + " devices: this process sees " +
                           std::to_string(count) + ", so a multi-GPU measurement takes 1 to " +
                           std::to_string(count));
    EXPECT_EQ(hooks, 0) << "a hook ran for a refused measurement";
    EXPECT_FALSE(ub::PerfRegistry::instance().take().has_value()) << "a row was published";
  }
}

/**
 * @test A device's thread that cannot make its device current ends the
 *       measurement: once every thread has ended, std::runtime_error names
 *       the test, the device and the runtime's error, and no row is published
 */
TEST_F(PerfGpuHarnessTest, AMultiGpuWorkerThatCannotSwitchFailsTheMeasurement) {
  if (!bt::cudaHandleRecorderAvailable()) {
    GTEST_SKIP() << bt::cudaHandleRecorderUnavailableReason();
  }
  const std::string NAME = uniqueSuite("GpuWorkerSwitch") + ".MultiGpu";
  ub::PerfGpuCase perf{NAME, cfg_};
  std::string failure;
  {
    ScopedRecording recording(bt::CudaSetupFailure::WorkerSwitch, bt::CudaDevices::EmulatedPeer);
    try {
      static_cast<void>(perf.cudaKernelMultiGpu(2, noKernel).measure());
    } catch (const std::runtime_error& e) {
      failure = e.what();
    }
  }
  EXPECT_EQ(failure, deviceRefused(NAME, "device 1 could not be made current in its thread"));
  EXPECT_FALSE(ub::PerfRegistry::instance().take().has_value()) << "a row was published";
}

/**
 * @test Without a peer there is nothing to time and no error to leave: a copy
 *       to a device id that names no device leaves the caller's device current
 *       and nothing for cudaGetLastError(), reports no access and no time, and
 *       allocates nothing; a measurement over one device more than this
 *       machine has is refused before anything runs, and leaves the same
 */
TEST_F(PerfGpuHarnessTest, P2PWithoutAPeerLeavesNoError) {
  if (!bt::cudaHandleRecorderAvailable()) {
    GTEST_SKIP() << bt::cudaHandleRecorderUnavailableReason();
  }
  int count = 0;
  ASSERT_EQ(cudaGetDeviceCount(&count), cudaSuccess);
  ub::PerfGpuCase perf{uniqueSuite("GpuP2PNoPeer") + ".Copy", cfg_};
  const int CALLER = currentDevice();
  {
    SCOPED_TRACE("a copy to device " + std::to_string(count));
    static_cast<void>(cudaGetLastError());
    ScopedRecording recording(bt::CudaSetupFailure::None, bt::CudaDevices::Real);
    const ub::MultiGpuResult RESULT =
        perf.cudaKernelMultiGpu(1, noKernel).measureP2PBandwidth(0, count, P2P_BYTES).measure();
    static_cast<void>(lastRow());
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    EXPECT_EQ(currentDevice(), CALLER);
    const bt::CudaHandleCounts COUNTS = recording.stop();
    EXPECT_EQ(COUNTS.allocationsMade, 0);
    ASSERT_TRUE(RESULT.aggregatedStats.p2pProfile.has_value());
    EXPECT_FALSE(RESULT.aggregatedStats.p2pProfile->accessEnabled);
    EXPECT_EQ(RESULT.aggregatedStats.p2pProfile->timeUs, 0.0);
  }
  {
    SCOPED_TRACE("peer access over " + std::to_string(count + 1) + " devices");
    static_cast<void>(cudaGetLastError());
    EXPECT_THROW(
        static_cast<void>(perf.cudaKernelMultiGpu(count + 1, noKernel).withP2PAccess().measure()),
        std::invalid_argument);
    EXPECT_FALSE(ub::PerfRegistry::instance().take().has_value()) << "a row was published";
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    EXPECT_EQ(currentDevice(), CALLER);
  }
}

/**
 * @test A measurement that asked for a peer copy and had no peer to copy to
 *       publishes no bandwidth: its row's p2pBandwidthGBs cell is empty, not a
 *       0 a reader would take for a measured rate
 */
TEST_F(PerfGpuHarnessTest, P2PCellIsEmptyWithoutAPeerCopy) {
  int count = 0;
  ASSERT_EQ(cudaGetDeviceCount(&count), cudaSuccess);
  ub::PerfGpuCase perf{uniqueSuite("GpuP2PNoCell") + ".Copy", cfg_};
  const ub::MultiGpuResult RESULT =
      perf.cudaKernelMultiGpu(1, noKernel).measureP2PBandwidth(0, count, P2P_BYTES).measure();
  const ub::PerfRow ROW = lastRow();
  ASSERT_TRUE(RESULT.aggregatedStats.p2pProfile.has_value());
  EXPECT_FALSE(RESULT.aggregatedStats.p2pProfile->accessEnabled);
  EXPECT_FALSE(ROW.p2pBandwidthGBs.has_value())
      << "the cell holds " << ROW.p2pBandwidthGBs.value_or(-1.0);
}

/* ----------------------------- Multi-GPU Speedup ----------------------------- */

/**
 * @test On two devices a multi-GPU row's speedupVsCpu is still the baseline
 *       over the row's own wallMedian, its first device's median, and not
 *       the devices' speedups summed. Under the emulated second device,
 *       device 0 spins 20 us a launch and device 1 80 us: wallMedian is
 *       device 0's median and the row's speedup the baseline over it, while
 *       totalSpeedupVsCpu sums both devices' quotients; the sum, the mean or
 *       device 1's quotient in the row's place would each differ
 */
TEST_F(PerfGpuHarnessTest, TheRowsSpeedupOnTwoDevicesIsTheBaselineOverItsOwnTime) {
  if (!bt::cudaHandleRecorderAvailable()) {
    GTEST_SKIP() << bt::cudaHandleRecorderUnavailableReason();
  }
  const std::string SUITE = uniqueSuite("GpuMultiSpeedup");
  const double BASELINE_US = recordBaseline(SUITE, "CpuBaseline", 1);
  ASSERT_GT(BASELINE_US, 0.0);
  ub::PerfGpuCase perf{SUITE + ".TwoDevices", cfg_};
  // Device 0 spins 20 us a launch, device 1 80 us.
  const auto UNEQUAL = [](int deviceId, cudaStream_t s) {
    spinKernel<<<1, 1, 0, s>>>(deviceId == 0 ? 20'000ULL : 80'000ULL);
  };
  ScopedRecording recording(bt::CudaSetupFailure::None, bt::CudaDevices::EmulatedPeer);
  const CallerDevice CALLER(0);
  const ub::MultiGpuResult RESULT = perf.cudaKernelMultiGpu(2, UNEQUAL).measure();
  const ub::PerfRow ROW = lastRow();
  EXPECT_EQ(recording.stop().refusedCalls, 0);

  ASSERT_EQ(RESULT.perDevice.size(), 2U);
  const double FIRST = RESULT.perDevice[0].stats.cpuStats.median;
  const double SECOND = RESULT.perDevice[1].stats.cpuStats.median;
  ASSERT_GT(FIRST, 0.0);
  ASSERT_GT(SECOND, 0.0);
  ASSERT_NE(FIRST, SECOND) << "the two devices' spins measured the same";
  EXPECT_NEAR(RESULT.totalSpeedupVsCpu, BASELINE_US / FIRST + BASELINE_US / SECOND,
              1e-9 * RESULT.totalSpeedupVsCpu);
  EXPECT_EQ(ROW.stats.median, FIRST) << "the row's wallMedian is not its first device's median";
  ASSERT_TRUE(ROW.speedupVsCpu.has_value());
  EXPECT_NEAR(*ROW.speedupVsCpu, BASELINE_US / FIRST, 1e-9 * BASELINE_US / FIRST)
      << "the devices' summed speedups are " << RESULT.totalSpeedupVsCpu;
  ASSERT_TRUE(ROW.deviceCount.has_value());
  EXPECT_EQ(*ROW.deviceCount, 2);
}

/* ----------------------------- Recorder Forwarding ----------------------------- */

namespace {

/** @brief The GPU config's stream priority rule set for a scope, the old one back after. */
class StreamPriorityRule {
public:
  explicit StreamPriorityRule(bool highPriority)
      : saved_(ub::detail::getGlobalGpuConfig().useHighPriorityStream) {
    ub::detail::gpuConfigSingleton().useHighPriorityStream = highPriority;
  }

  ~StreamPriorityRule() { ub::detail::gpuConfigSingleton().useHighPriorityStream = saved_; }

  StreamPriorityRule(const StreamPriorityRule&) = delete;
  StreamPriorityRule& operator=(const StreamPriorityRule&) = delete;

private:
  bool saved_;
};

} // namespace

/**
 * @test The recorder forwards each of its nineteen calls to the symbol the
 *       harness's call is linked to. Once all nineteen have run (a case with
 *       a high-priority stream and one with a plain one, each made and ended
 *       while recording, a case timing a peer copy with peer access asked
 *       for, twice, the second finding access enabled, under the emulated
 *       second device, and a wait for the device's work), each call's
 *       definition is exported under a symbol, its forward looked that same
 *       symbol up, this process resolves it to the recorder, and the
 *       definition the forward found is that symbol in another file. Its lines
 *       name the toolkit the run exercised
 */
TEST_F(PerfGpuHarnessTest, CudaHandleRecorderForwardsTheSymbolTheHarnessCalls) {
  if (!bt::cudaHandleRecorderAvailable()) {
    GTEST_SKIP() << bt::cudaHandleRecorderUnavailableReason();
  }
  for (const bool HIGH_PRIORITY : {true, false}) {
    SCOPED_TRACE(HIGH_PRIORITY ? "a high-priority stream" : "a plain stream");
    const StreamPriorityRule RULE(HIGH_PRIORITY);
    bt::startCudaHandleRecording(bt::CudaSetupFailure::None);
    {
      const ub::PerfGpuCase PERF{uniqueSuite("GpuRecorderForward") + ".Case", cfg_};
    }
    const bt::CudaHandleCounts MADE = bt::stopCudaHandleRecording();
    EXPECT_EQ(MADE.streamsMade, 1);
    EXPECT_EQ(MADE.eventsMade, 2);
    EXPECT_EQ(MADE.streamsLeft, 0);
    EXPECT_EQ(MADE.eventsLeft, 0);
  }
  {
    ub::PerfGpuCase perf{uniqueSuite("GpuRecorderForward") + ".PeerCopy", cfg_};
    ScopedRecording recording(bt::CudaSetupFailure::None, bt::CudaDevices::EmulatedPeer);
    for (int pass = 0; pass < 2; ++pass) {
      EXPECT_NO_THROW(static_cast<void>(perf.cudaKernelMultiGpu(2, noKernel)
                                            .withP2PAccess()
                                            .measureP2PBandwidth(0, 1, P2P_BYTES)
                                            .measure()));
      static_cast<void>(ub::PerfRegistry::instance().take());
    }
    const bt::CudaHandleCounts COPIED = recording.stop();
    EXPECT_EQ(COPIED.allocationsMade, 4);
    EXPECT_EQ(COPIED.refusedCalls, 0);
  }
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  const std::vector<bt::CudaForwardedCall> CALLS = bt::cudaHandleRecorderForwarding();
  ASSERT_EQ(CALLS.size(), 19U);
  for (const bt::CudaForwardedCall& CALL : CALLS) {
    SCOPED_TRACE(CALL.api);
    std::printf("[recorder] CUDART_VERSION %d: %s is %s, forwarded to %s in %s\n", CUDART_VERSION,
                CALL.api.c_str(), CALL.definedAs.c_str(), CALL.forwardedTo.c_str(),
                CALL.forwardFile.c_str());
    EXPECT_TRUE(CALL.forwarded) << "the call never ran";
    EXPECT_EQ(CALL.symbol, CALL.definedAs)
        << "the forward looks up another symbol than the one the recorder defines";
    EXPECT_TRUE(CALL.resolvedHere) << "this process resolves " << CALL.symbol << " elsewhere";
    EXPECT_EQ(CALL.forwardedTo, CALL.symbol) << "the forward found another symbol";
    EXPECT_FALSE(CALL.forwardFile.empty());
    EXPECT_NE(CALL.forwardFile, CALL.definedIn)
        << "the forward found the recorder's own definition";
  }
}

/* ----------------------------- Refused Launches ----------------------------- */

namespace {

/** @brief A launch every device refuses: a block of 2048 threads, above the 1024 they allow. */
void refusedLaunch(cudaStream_t s) { spinKernel<<<1, 2048, 0, s>>>(0); }

/** @brief The runtime's answer to refusedLaunch(), from a launch of the test's own. */
cudaError_t refusalError() {
  refusedLaunch(nullptr);
  return cudaGetLastError();
}

/** @brief The message of the std::runtime_error @p measure throws; empty when it throws none. */
template <typename Measure> std::string runtimeErrorOf(Measure measure) {
  try {
    measure();
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return {};
}

} // namespace

/**
 * @test A launch the runtime refuses fails the measurement: measure() throws
 *       naming the test and the runtime's error, no row is published, the
 *       after hook does not run, and cudaGetLastError() has nothing left to
 *       report; the same launch in cudaWarmup() throws the same way
 */
TEST_F(PerfGpuHarnessTest, ARefusedLaunchFailsTheMeasurement) {
  const cudaError_t REFUSAL = refusalError();
  ASSERT_NE(REFUSAL, cudaSuccess) << "the runtime accepted a block of 2048 threads";
  const std::string NAME = uniqueSuite("GpuRefusedLaunch") + ".Kernel";
  ub::PerfGpuCase perf{NAME, cfg_};
  HookLog log;
  installLoggingHooks(perf, log);

  const std::string MEASURED = runtimeErrorOf(
      [&] { static_cast<void>(perf.cudaKernel(refusedLaunch, "refused").measure()); });
  EXPECT_NE(MEASURED.find(NAME), std::string::npos) << "measure() threw: '" << MEASURED << "'";
  EXPECT_NE(MEASURED.find(cudaGetErrorName(REFUSAL)), std::string::npos) << MEASURED;
  EXPECT_EQ(log.calls, "b") << "the after hook ran for a refused launch";
  EXPECT_FALSE(ub::PerfRegistry::instance().take().has_value())
      << "a refused launch published a row";
  EXPECT_EQ(cudaGetLastError(), cudaSuccess) << "the refusal was left for the caller's next check";

  const std::string WARMED = runtimeErrorOf([&] { perf.cudaWarmup(refusedLaunch); });
  EXPECT_NE(WARMED.find(NAME), std::string::npos) << "cudaWarmup() threw: '" << WARMED << "'";
  EXPECT_NE(WARMED.find(cudaGetErrorName(REFUSAL)), std::string::npos) << WARMED;
  EXPECT_EQ(cudaGetLastError(), cudaSuccess) << "the warmup's refusal was left for the caller";
}

/**
 * @test A launch the runtime refuses in a multi-GPU worker fails the
 *       measurement once the worker has ended: measure() throws naming the
 *       test, the device and the runtime's error, no row is published, the
 *       after hook does not run, and the caller's cudaGetLastError() has
 *       nothing to report
 */
TEST_F(PerfGpuHarnessTest, ARefusedLaunchInAMultiGpuWorkerFailsTheMeasurement) {
  const cudaError_t REFUSAL = refusalError();
  ASSERT_NE(REFUSAL, cudaSuccess) << "the runtime accepted a block of 2048 threads";
  const std::string NAME = uniqueSuite("GpuRefusedWorker") + ".MultiGpu";
  ub::PerfGpuCase perf{NAME, cfg_};
  HookLog log;
  installLoggingHooks(perf, log);

  const std::string WHAT = runtimeErrorOf([&] {
    static_cast<void>(
        perf.cudaKernelMultiGpu(1, [](int, cudaStream_t s) { refusedLaunch(s); }).measure());
  });
  EXPECT_NE(WHAT.find(NAME), std::string::npos) << "measure() threw: '" << WHAT << "'";
  EXPECT_NE(WHAT.find("device 0"), std::string::npos) << WHAT;
  EXPECT_NE(WHAT.find(cudaGetErrorName(REFUSAL)), std::string::npos) << WHAT;
  EXPECT_EQ(log.calls, "b") << "the after hook ran for a refused launch";
  EXPECT_FALSE(ub::PerfRegistry::instance().take().has_value())
      << "a refused launch published a row";
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

/**
 * @test A measurement that starts while an earlier CUDA call's error waits in
 *       cudaGetLastError() is refused with a message of its own, before its
 *       profiler window opens: no hook runs, no row is published, and the
 *       error stays for its owner to read. Once it is read, the case measures
 */
TEST_F(PerfGpuHarnessTest, AMeasurementWithAnErrorWaitingIsRefused) {
  SaxpyFixtureData data;
  const std::string NAME = uniqueSuite("GpuErrorWaiting") + ".Kernel";
  ub::PerfGpuCase perf{NAME, cfg_};
  perf.cudaWarmup(data.launch());
  HookLog log;
  installLoggingHooks(perf, log);
  const cudaError_t WAITING = refusalError();
  refusedLaunch(nullptr); // left waiting this time
  ASSERT_EQ(cudaPeekAtLastError(), WAITING);

  const std::string WHAT =
      runtimeErrorOf([&] { static_cast<void>(perf.cudaKernel(data.launch(), "saxpy").measure()); });
  EXPECT_NE(WHAT.find(NAME), std::string::npos) << "measure() threw: '" << WHAT << "'";
  EXPECT_NE(WHAT.find("an earlier CUDA call left"), std::string::npos) << WHAT;
  EXPECT_NE(WHAT.find(cudaGetErrorName(WAITING)), std::string::npos) << WHAT;
  EXPECT_EQ(log.calls, "") << "the refused measurement opened a profiler window";
  EXPECT_FALSE(ub::PerfRegistry::instance().take().has_value());
  EXPECT_EQ(cudaGetLastError(), WAITING) << "the earlier error was not left for its owner";

  static_cast<void>(perf.cudaKernel(data.launch(), "saxpy").measure());
  static_cast<void>(lastRow());
  EXPECT_EQ(log.calls, "ba");
}

/**
 * @test A failed CUDA call of the harness's own is not left for the next
 *       measurement: a case on a device this process does not have throws the
 *       runtime's error, cudaGetLastError() has nothing to report, and the
 *       next case measures
 */
TEST_F(PerfGpuHarnessTest, AFailedCudaCallIsNotLeftForTheNextMeasurement) {
  int count = 0;
  ASSERT_EQ(cudaGetDeviceCount(&count), cudaSuccess);
  {
    const ScopedGpuConfig ABSENT(parsedGpuFlags({"--gpu-device", std::to_string(count)}));
    EXPECT_EQ(runtimeErrorOf([&] {
                const ub::PerfGpuCase PERF{uniqueSuite("GpuAbsentDevice") + ".Kernel", cfg_};
              }),
              cudaGetErrorString(cudaErrorInvalidDevice));
  }
  EXPECT_EQ(cudaPeekAtLastError(), cudaSuccess) << "the failed call's error was left waiting";

  ub::PerfGpuCase perf{uniqueSuite("GpuNextCase") + ".Kernel", cfg_};
  EXPECT_NO_THROW(static_cast<void>(perf.cudaKernel([](cudaStream_t) {}).measure()));
  static_cast<void>(lastRow());
  static_cast<void>(cudaGetLastError()); // an error left above is not the next test's
}

/**
 * @test A CUDA call that fails in a multi-GPU worker (its stream, which the
 *       recorder fails) ends that worker's measurement: the error reaches the
 *       caller once the worker has ended, instead of ending the process, the
 *       worker leaves no stream or event, and no row is published
 */
TEST_F(PerfGpuHarnessTest, AFailingMultiGpuWorkerIsJoinedAndRethrown) {
  if (!bt::cudaHandleRecorderAvailable()) {
    GTEST_SKIP() << bt::cudaHandleRecorderUnavailableReason();
  }
  const std::string INJECTED = cudaGetErrorString(bt::injectedCudaError());
  ub::PerfGpuCase perf{uniqueSuite("GpuWorkerFails") + ".MultiGpu", cfg_};
  HookLog log;
  installLoggingHooks(perf, log);
  ScopedRecording recording(bt::CudaSetupFailure::FirstStream, bt::CudaDevices::Real);

  const std::string WHAT =
      runtimeErrorOf([&] { static_cast<void>(perf.cudaKernelMultiGpu(1, noKernel).measure()); });
  const bt::CudaHandleCounts COUNTS = recording.stop();
  EXPECT_EQ(WHAT, INJECTED) << "the worker's failure did not reach the caller as it was";
  EXPECT_EQ(COUNTS.streamsMade, 0);
  EXPECT_EQ(COUNTS.eventsMade, 0) << "the worker went on past its failed stream";
  EXPECT_EQ(COUNTS.streamsLeft, 0);
  EXPECT_EQ(COUNTS.eventsLeft, 0);
  EXPECT_EQ(log.calls, "b") << "the after hook ran for a failed measurement";
  EXPECT_FALSE(ub::PerfRegistry::instance().take().has_value());
}

/* ----------------------------- A Multi-GPU Window's Teardown ----------------------------- */

namespace {

/// How long device 1's launch spins: still running when its worker throws
/// and its stream is destroyed.
constexpr unsigned long long PENDING_SPIN_NS = 20'000'000;

/// What device 1's worker throws once its launch is enqueued.
constexpr const char* THROWN_AFTER_LAUNCH = "device 1's callable threw after its launch";

/**
 * @brief A multi-GPU callable: on device 1, a spin of PENDING_SPIN_NS
 *        enqueued on the device's stream, then THROWN_AFTER_LAUNCH thrown; on
 *        device 0, nothing.
 */
void throwAfterLaunchOnDeviceOne(int deviceId, cudaStream_t stream) {
  if (deviceId == 1) {
    spinKernel<<<1, 1, 0, stream>>>(PENDING_SPIN_NS);
    throw std::runtime_error(THROWN_AFTER_LAUNCH);
  }
}

/**
 * @brief The recorder's trace of a window's teardown so far: each wait for a
 *        device's work (cudaDeviceSynchronize, with the device current then,
 *        and its error if it failed), the flush (cuptiActivityFlushAll) and
 *        the detach (cuptiFinalize), in order.
 */
std::vector<std::string> teardownCalls() {
  std::vector<std::string> calls;
  for (const std::string& line : bt::cudaHandleTrace()) {
    if (line.rfind("cudaDeviceSynchronize", 0) == 0 || line.rfind("cupti", 0) == 0) {
      calls.push_back(line);
    }
  }
  return calls;
}

/** @brief A two-device window's teardown: device 0's work, device 1's, the flush, the detach. */
std::vector<std::string> twoDeviceTeardown() {
  return {"cudaDeviceSynchronize with 0 current", "cudaDeviceSynchronize with 1 current",
          "cuptiActivityFlushAll", "cuptiFinalize"};
}

/**
 * @brief Why this test cannot watch a two-device window's teardown here, in
 *        the recorder's or the collector's words; empty when it can.
 */
std::string teardownUnwatchable() {
  if (!bt::cudaHandleRecorderAvailable()) {
    return bt::cudaHandleRecorderUnavailableReason();
  }
  return unifiedMemoryRefusedHere();
}

/**
 * @brief Measures throwAfterLaunchOnDeviceOne() over two devices under
 *        --capture-um, device 0 the caller's and the recorder's emulated
 *        device 1 failing its first wait; writes to stderr what the caller
 *        caught, the window's teardown and a later collector's reason, then
 *        one line of what the test expects of them; and exits 0.
 */
[[noreturn]] void reportAFailedWait(const ub::PerfConfig& cfg) {
  const ScopedGpuConfig CAPTURE(parsedGpuFlags({"--capture-um"}));
  ub::PerfGpuCase perf{uniqueSuite("GpuWaitFails") + ".MultiGpu", cfg};
  std::string what;
  std::vector<std::string> teardown;
  cudaError_t left = cudaSuccess;
  {
    ScopedRecording recording(bt::CudaSetupFailure::PeerSynchronize, bt::CudaDevices::EmulatedPeer);
    const CallerDevice CALLER(0);
    what = runtimeErrorOf([&] {
      static_cast<void>(perf.cudaKernelMultiGpu(2, throwAfterLaunchOnDeviceOne).measure());
    });
    teardown = teardownCalls();
    left = cudaGetLastError();
  }
  const ub::CuptiCollector LATER(false);
  const std::vector<std::string> WAITED = {
      "cudaDeviceSynchronize with 0 current",
      "cudaDeviceSynchronize with 1 current -> cudaErrorIllegalAddress", "cuptiActivityFlushAll"};
  const std::string ENDED =
      "CUDA did not finish the window's work on device 1 (cudaErrorIllegalAddress)";
  std::fprintf(stderr, "caught: %s\n", what.c_str());
  for (const std::string& line : teardown) {
    std::fprintf(stderr, "teardown: %s\n", line.c_str());
  }
  std::fprintf(stderr, "later collector: %s\n", LATER.unavailableReason().c_str());
  const auto DETACHES = std::count(teardown.begin(), teardown.end(), "cuptiFinalize");
  std::fprintf(stderr, "caught=%d waited=%d detached=%ld ended=%d errorLeft=%d\n",
               what == THROWN_AFTER_LAUNCH, teardown == WAITED, static_cast<long>(DETACHES),
               LATER.unavailableReason() == ENDED, left != cudaSuccess);
  std::exit(0);
}

} // namespace

/**
 * @test Under --capture-um, a two-device measurement's window waits for each
 *       device's work before its flush and its detach: with the recorder's
 *       emulated device 1 current in the caller, the window's stop waits with
 *       device 0 current, then with device 1 current, then flushes, then
 *       detaches, and device 1 is current again after. Skipped where the
 *       recorder cannot run, the collector does not collect or the device
 *       records no counters
 */
TEST_F(PerfGpuHarnessTest, AMultiGpuWindowWaitsForEachDeviceBeforeItsDetach) {
  const YieldEnvCleared CLEARED;
  const std::string UNWATCHABLE = teardownUnwatchable();
  if (!UNWATCHABLE.empty()) {
    GTEST_SKIP() << UNWATCHABLE;
  }
  const ScopedGpuConfig CAPTURE(parsedGpuFlags({"--capture-um"}));
  ub::PerfGpuCase perf{uniqueSuite("GpuWindowTeardown") + ".MultiGpu", cfg_};
  ScopedRecording recording(bt::CudaSetupFailure::None, bt::CudaDevices::EmulatedPeer);
  const CallerDevice CALLER(1);

  static_cast<void>(perf.cudaKernelMultiGpu(2, noKernel).measure());
  static_cast<void>(lastRow());
  EXPECT_EQ(currentDevice(), 1) << "the caller's device is not current again";
  EXPECT_EQ(teardownCalls(), twoDeviceTeardown());
  EXPECT_EQ(recording.stop().refusedCalls, 0);
}

/**
 * @test Under --capture-um, a two-device measurement whose device-1 worker
 *       throws once it enqueued a launch that still runs: with device 0 the
 *       caller's, the window's stop, reached through that exception, still
 *       waits for device 0's work, then device 1's, before its flush and its
 *       detach; the worker's exception is the one the caller sees, device 0
 *       is current again, no row is published, and collection goes on.
 *       Skipped as the case above
 */
TEST_F(PerfGpuHarnessTest, AWorkerThatThrowsAfterItsLaunchIsWaitedForBeforeTheDetach) {
  const YieldEnvCleared CLEARED;
  const std::string UNWATCHABLE = teardownUnwatchable();
  if (!UNWATCHABLE.empty()) {
    GTEST_SKIP() << UNWATCHABLE;
  }
  const ScopedGpuConfig CAPTURE(parsedGpuFlags({"--capture-um"}));
  ub::PerfGpuCase perf{uniqueSuite("GpuWorkerThrowsAfterLaunch") + ".MultiGpu", cfg_};
  ScopedRecording recording(bt::CudaSetupFailure::None, bt::CudaDevices::EmulatedPeer);
  const CallerDevice CALLER(0);

  const std::string WHAT = runtimeErrorOf([&] {
    static_cast<void>(perf.cudaKernelMultiGpu(2, throwAfterLaunchOnDeviceOne).measure());
  });
  EXPECT_EQ(WHAT, THROWN_AFTER_LAUNCH) << "the worker's exception did not reach the caller";
  EXPECT_EQ(currentDevice(), 0) << "the caller's device is not current again";
  EXPECT_EQ(teardownCalls(), twoDeviceTeardown());
  EXPECT_FALSE(ub::PerfRegistry::instance().take().has_value());
  EXPECT_EQ(recording.stop().refusedCalls, 0);
  const ub::CuptiCollector LATER(false);
  EXPECT_TRUE(LATER.isAvailable()) << LATER.unavailableReason();
}

/**
 * @test Under --capture-um, a two-device measurement whose device-1 worker
 *       throws once it enqueued a launch, and whose wait for device 1's work
 *       fails (the recorder's PeerSynchronize): the worker's exception is the
 *       one the caller sees; the window waits for device 0, then for device
 *       1, which fails, flushes, and does not detach; the wait's error is read
 *       back; and collection ends for the process, a later collector naming
 *       device 1 and CUDA's error. In a child process, as collection, once
 *       ended, stays ended for the process. Skipped as the cases above
 */
TEST_F(PerfGpuHarnessDeathTest, ADeviceWhoseWorkIsNotFinishedEndsCollectionWithoutTheDetach) {
  const YieldEnvCleared CLEARED;
  const std::string UNWATCHABLE = teardownUnwatchable();
  if (!UNWATCHABLE.empty()) {
    GTEST_SKIP() << UNWATCHABLE;
  }
  const std::string SAVED_STYLE = GTEST_FLAG_GET(death_test_style);
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(reportAFailedWait(cfg_), ::testing::ExitedWithCode(0),
              "caught=1 waited=1 detached=0 ended=1 errorLeft=0");
  GTEST_FLAG_SET(death_test_style, SAVED_STYLE);
}

namespace {

/// What the device-0 worker of the second case below throws.
constexpr const char* THROWN_ON_DEVICE_ZERO = "device 0's callable threw";

/// A window over device 0 alone: its wait, the flush, the detach.
const std::vector<std::string> ONE_DEVICE_TEARDOWN = {"cudaDeviceSynchronize with 0 current",
                                                      "cuptiActivityFlushAll", "cuptiFinalize"};

} // namespace

/**
 * @test Under --capture-um, a measurement over device 0 with the recorder's
 *       emulated device 1 current in the caller, whose window cannot make
 *       device 1 current again (the recorder's SecondPeerSwitch: the caller's
 *       own switch is the first): the window waits, flushes and detaches, the
 *       switch's error is read back, the measurement makes device 1 current
 *       itself, the row is published with no unified-memory cell, the request
 *       fails for the test, naming device 1 and CUDA's error, and collection
 *       goes on. Skipped as the cases above
 */
TEST_F(PerfGpuHarnessTest, ACallersDeviceNotMadeCurrentAgainFailsTheCounters) {
  const YieldEnvCleared CLEARED;
  const std::string UNWATCHABLE = teardownUnwatchable();
  if (!UNWATCHABLE.empty()) {
    GTEST_SKIP() << UNWATCHABLE;
  }
  const ScopedGpuConfig CAPTURE(parsedGpuFlags({"--capture-um"}));
  const std::string NAME = uniqueSuite("GpuCallerNotRestored") + ".MultiGpu";
  ub::PerfGpuCase perf{NAME, cfg_};
  {
    ScopedRecording recording(bt::CudaSetupFailure::SecondPeerSwitch,
                              bt::CudaDevices::EmulatedPeer);
    const CallerDevice CALLER(1);
    const ub::MultiGpuResult RESULT = perf.cudaKernelMultiGpu(1, noKernel).measure();
    EXPECT_EQ(currentDevice(), 1) << "the caller's device is not current again";
    EXPECT_EQ(cudaGetLastError(), cudaSuccess) << "the switch's error was left waiting";
    EXPECT_EQ(teardownCalls(), ONE_DEVICE_TEARDOWN);
    EXPECT_FALSE(RESULT.aggregatedStats.unifiedMemory.has_value());
  }
  EXPECT_FALSE(hasUnifiedMemoryField(lastRow()));
  const std::vector<ub::ProfileFailure> FAILURES = ub::ProfilerRegistry::instance().failures();
  ASSERT_EQ(FAILURES.size(), 1U);
  EXPECT_EQ(FAILURES[0].backend, "capture-um");
  EXPECT_EQ(FAILURES[0].test, NAME);
  EXPECT_EQ(FAILURES[0].result.report.message,
            "completion: unusable: CUDA could not make device 1 current again "
            "(cudaErrorDevicesUnavailable) in the measured window: umPageFaults, umH2DMigrations, "
            "umD2HMigrations, umMigrationTimeUs and umThrashing stay empty");
  const ub::CuptiCollector LATER(false);
  EXPECT_TRUE(LATER.isAvailable()) << LATER.unavailableReason();
}

/**
 * @test The case above with a device-0 worker that throws: its exception is
 *       the one the caller sees, the window's stop reached through it waits,
 *       flushes and detaches, the switch's error is read back, device 1 is
 *       current again and no row is published. Skipped as the cases above
 */
TEST_F(PerfGpuHarnessTest, AWorkersExceptionStaysTheCallersWhenItsDeviceIsNotMadeCurrentAgain) {
  const YieldEnvCleared CLEARED;
  const std::string UNWATCHABLE = teardownUnwatchable();
  if (!UNWATCHABLE.empty()) {
    GTEST_SKIP() << UNWATCHABLE;
  }
  const ScopedGpuConfig CAPTURE(parsedGpuFlags({"--capture-um"}));
  ub::PerfGpuCase perf{uniqueSuite("GpuWorkerThrowsNotRestored") + ".MultiGpu", cfg_};
  ScopedRecording recording(bt::CudaSetupFailure::SecondPeerSwitch, bt::CudaDevices::EmulatedPeer);
  const CallerDevice CALLER(1);

  const std::string WHAT = runtimeErrorOf([&] {
    static_cast<void>(
        perf.cudaKernelMultiGpu(
                1, [](int, cudaStream_t) { throw std::runtime_error(THROWN_ON_DEVICE_ZERO); })
            .measure());
  });
  EXPECT_EQ(WHAT, THROWN_ON_DEVICE_ZERO) << "the worker's exception did not reach the caller";
  EXPECT_EQ(currentDevice(), 1) << "the caller's device is not current again";
  EXPECT_EQ(cudaGetLastError(), cudaSuccess) << "the switch's error was left waiting";
  EXPECT_EQ(teardownCalls(), ONE_DEVICE_TEARDOWN);
  EXPECT_FALSE(ub::PerfRegistry::instance().take().has_value());
}

/**
 * @test cudaWarmup() and a measurement that names no device run with the
 *       case's device current, whichever device the caller made current, and
 *       the caller's is current again afterwards. With the case on device 0
 *       and the recorder's emulated device 1 the caller's, the launch sees
 *       device 0 both times and fills its buffer, the measurement's before
 *       and after hooks see device 0 too, and nothing is refused
 */
TEST_F(PerfGpuHarnessTest, TheCasesDeviceIsCurrentWhileItLaunches) {
  if (!bt::cudaHandleRecorderAvailable()) {
    GTEST_SKIP() << bt::cudaHandleRecorderUnavailableReason();
  }
  ub::PerfGpuCase perf{uniqueSuite("GpuCaseDevice") + ".Kernel", cfg_};
  const int OWN = perf.gpuConfig().deviceId;
  ASSERT_EQ(OWN, 0) << "the emulated device is device 1";
  FillOnDevice fill(OWN);
  std::string hooks;
  perf.setBeforeMeasureHook(
      [&hooks](const ub::PerfGpuCase&) { hooks += 'b' + std::to_string(currentDevice()); });
  perf.setAfterMeasureHook([&hooks](const ub::PerfGpuCase&, const ub::GpuStats&) {
    hooks += 'a' + std::to_string(currentDevice());
  });
  ScopedRecording recording(bt::CudaSetupFailure::None, bt::CudaDevices::EmulatedPeer);
  const CallerDevice CALLER(1);
  ASSERT_EQ(currentDevice(), 1);

  perf.cudaWarmup(fill.launch());
  EXPECT_EQ(fill.seenDevice(), OWN) << "the warmup ran with the caller's device current";
  EXPECT_EQ(currentDevice(), 1) << "the caller's device is not current again after the warmup";

  static_cast<void>(perf.cudaKernel(fill.launch(), "fill").measure());
  static_cast<void>(lastRow());
  EXPECT_EQ(fill.seenDevice(), OWN) << "the measurement ran with the caller's device current";
  EXPECT_EQ(hooks, "b0a0") << "a hook ran with the caller's device current";
  EXPECT_EQ(currentDevice(), 1) << "the caller's device is not current again";
  EXPECT_EQ(fill.firstWrong(), -1);
  EXPECT_EQ(recording.stop().refusedCalls, 0);
}

/**
 * @test Under --capture-um, a two-device measurement whose caller's device,
 *       device 0, is refused every time it is to be made current again
 *       publishes no row: the window's own switch back fails the request, and
 *       measure() throws naming the test, device 0 and CUDA's error, which is
 *       not left waiting. Skipped as the cases above
 */
TEST_F(PerfGpuHarnessTest, ACallersDeviceNeverMadeCurrentAgainFailsTheMeasurement) {
  const YieldEnvCleared CLEARED;
  const std::string UNWATCHABLE = teardownUnwatchable();
  if (!UNWATCHABLE.empty()) {
    GTEST_SKIP() << UNWATCHABLE;
  }
  const ScopedGpuConfig CAPTURE(parsedGpuFlags({"--capture-um"}));
  const std::string NAME = uniqueSuite("GpuCallerNeverRestored") + ".MultiGpu";
  ub::PerfGpuCase perf{NAME, cfg_};
  {
    ScopedRecording recording(bt::CudaSetupFailure::EveryReturnSwitch,
                              bt::CudaDevices::EmulatedPeer);
    EXPECT_EQ(
        runtimeErrorOf([&] { static_cast<void>(perf.cudaKernelMultiGpu(2, noKernel).measure()); }),
        deviceRefused(NAME, "device 0 could not be made current again"));
    EXPECT_EQ(cudaGetLastError(), cudaSuccess) << "the switch's error was left waiting";
  }
  EXPECT_FALSE(ub::PerfRegistry::instance().take().has_value()) << "a row was published";
  EXPECT_EQ(ub::ProfilerRegistry::instance().failures().size(), 1U);
}

/**
 * @test What cannot keep the caller's device publishes nothing. Under the
 *       recorder's emulated second device, a refused lookup of the current
 *       device ends a measurement with peer access before any device is
 *       changed or any pair enabled; a refused switch back ends one after its
 *       peer setup or its peer copy, a kernel measurement and cudaWarmup().
 *       Each throws naming the test, the device and CUDA's error, which is not
 *       left waiting, the abort hook ends the profiler's window, and no row
 *       is published. A kernel measurement whose switch back is refused only
 *       after its after hook throws the same with its row published
 */
TEST_F(PerfGpuHarnessTest, ACallersDeviceThatCannotBeKeptFailsTheMeasurement) {
  if (!bt::cudaHandleRecorderAvailable()) {
    GTEST_SKIP() << bt::cudaHandleRecorderUnavailableReason();
  }
  constexpr const char* UNREAD = "the current device could not be read";
  constexpr const char* NOT_0 = "device 0 could not be made current again";
  constexpr const char* NOT_1 = "device 1 could not be made current again";
  using Failure = bt::CudaSetupFailure;
  const auto ACCESS = [](ub::PerfGpuCase& perf) {
    static_cast<void>(perf.cudaKernelMultiGpu(2, noKernel).withP2PAccess().measure());
  };
  const auto COPY = [](ub::PerfGpuCase& perf) {
    static_cast<void>(
        perf.cudaKernelMultiGpu(2, noKernel).measureP2PBandwidth(1, 0, P2P_BYTES).measure());
  };
  const auto KERNEL = [](ub::PerfGpuCase& perf) {
    static_cast<void>(perf.cudaKernel([](cudaStream_t) {}).measure());
  };
  const auto WARMUP = [](ub::PerfGpuCase& perf) { perf.cudaWarmup([](cudaStream_t) {}); };
  // SecondPeerSwitch refuses the switch back to device 1 once, the caller's
  // own switch being the first; EveryReturnSwitch each one back to device 0.
  const struct {
    const char* name;
    Failure failure;
    int caller; ///< The device the caller made current
    std::function<void(ub::PerfGpuCase&)> measure;
    const char* what;  ///< What the exception says of the caller's device
    const char* hooks; ///< The hooks that ran
    int enables;       ///< Peer-access enables made
    int after;         ///< The device current afterwards
  } PATHS[] = {
      {"peer access, the lookup refused", Failure::Lookup, 0, ACCESS, UNREAD, "bx", 0, 0},
      {"peer access", Failure::EveryReturnSwitch, 0, ACCESS, NOT_0, "bx", 2, 1},
      {"a peer copy", Failure::EveryReturnSwitch, 0, COPY, NOT_0, "bx", 0, 1},
      {"a kernel measurement", Failure::SecondPeerSwitch, 1, KERNEL, NOT_1, "bx", 0, 1},
      {"cudaWarmup()", Failure::SecondPeerSwitch, 1, WARMUP, NOT_1, "", 0, 1},
  };
  for (const auto& PATH : PATHS) {
    SCOPED_TRACE(PATH.name);
    const std::string NAME = uniqueSuite("GpuCallerNotKept") + ".Case";
    ub::PerfGpuCase perf{NAME, cfg_};
    HookLog log;
    installLoggingHooks(perf, log);
    perf.setAbortMeasureHook([&log](const ub::PerfGpuCase&) { log.calls += 'x'; });
    ScopedRecording recording(PATH.failure, bt::CudaDevices::EmulatedPeer);
    EXPECT_EQ(cudaSetDevice(PATH.caller), cudaSuccess);

    EXPECT_EQ(runtimeErrorOf([&] { PATH.measure(perf); }), deviceRefused(NAME, PATH.what));
    EXPECT_EQ(cudaGetLastError(), cudaSuccess) << "the refusal was left waiting";
    EXPECT_EQ(currentDevice(), PATH.after);
    EXPECT_EQ(log.calls, PATH.hooks);
    EXPECT_FALSE(ub::PerfRegistry::instance().take().has_value()) << "a row was published";
    EXPECT_EQ(recording.stop().peerAccessEnables, PATH.enables);
  }

  // The after hook starts a recording that refuses the next switch to device 1.
  const std::string NAME = uniqueSuite("GpuCallerNotKeptLast") + ".Kernel";
  ub::PerfGpuCase perf{NAME, cfg_};
  perf.setAfterMeasureHook([](const ub::PerfGpuCase&, const ub::GpuStats&) {
    bt::startCudaHandleRecording(Failure::PeerSwitch, bt::CudaDevices::EmulatedPeer);
  });
  const ScopedRecording RECORDING(Failure::None, bt::CudaDevices::EmulatedPeer);
  EXPECT_EQ(cudaSetDevice(1), cudaSuccess);
  EXPECT_EQ(runtimeErrorOf([&] { KERNEL(perf); }), deviceRefused(NAME, NOT_1));
  EXPECT_EQ(cudaGetLastError(), cudaSuccess) << "the refusal was left waiting";
  EXPECT_EQ(currentDevice(), 1);
  static_cast<void>(lastRow());
}

/**
 * @test Where the harness cannot throw, a refused switch is answered too.
 *       Under the recorder's emulated second device, with device 1 the
 *       caller's: a measured callable's exception stays the caller's when the
 *       switch back to device 1 is refused; a case that ends destroys its
 *       stream and events when that switch, the one to its own device or the
 *       lookup of the current device is refused. A refused switch back is
 *       said on stderr, and no error is left waiting
 */
TEST_F(PerfGpuHarnessTest, ARefusedSwitchWhereNothingCanBeThrownIsNotLeftWaiting) {
  if (!bt::cudaHandleRecorderAvailable()) {
    GTEST_SKIP() << bt::cudaHandleRecorderUnavailableReason();
  }
  const std::string NOT_BACK = "[gpu] device 1 could not be made current again: "
                               "cudaErrorDevicesUnavailable";
  {
    SCOPED_TRACE("a callable that throws");
    ub::PerfGpuCase perf{uniqueSuite("GpuCallableThrows") + ".Kernel", cfg_};
    ScopedRecording recording(bt::CudaSetupFailure::SecondPeerSwitch,
                              bt::CudaDevices::EmulatedPeer);
    EXPECT_EQ(cudaSetDevice(1), cudaSuccess);
    vernier::bench::test::StderrCapture capture;
    EXPECT_EQ(runtimeErrorOf([&] {
                static_cast<void>(perf.cudaKernel([](cudaStream_t) {
                                        throw std::runtime_error(THROWN_ON_DEVICE_ZERO);
                                      })
                                      .measure());
              }),
              THROWN_ON_DEVICE_ZERO);
    EXPECT_NE(capture.text().find(NOT_BACK), std::string::npos);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  }
  const struct {
    const char* name;
    bt::CudaSetupFailure failure;
    int during; ///< The device current while the case's handles are destroyed
    int after;  ///< The device current once the case has ended
    bool said;  ///< Whether stderr names the refused switch back
  } ENDS[] = {
      {"the switch back refused", bt::CudaSetupFailure::SecondPeerSwitch, 0, 0, true},
      {"the switch to its device refused", bt::CudaSetupFailure::EveryReturnSwitch, 1, 1, false},
      {"the lookup refused", bt::CudaSetupFailure::Lookup, 1, 1, false},
  };
  for (const auto& END : ENDS) {
    SCOPED_TRACE(END.name);
    auto perf = std::make_unique<ub::PerfGpuCase>(uniqueSuite("GpuCaseEnds") + ".Case", cfg_);
    ScopedRecording recording(END.failure, bt::CudaDevices::EmulatedPeer);
    EXPECT_EQ(cudaSetDevice(1), cudaSuccess);
    std::string said;
    {
      vernier::bench::test::StderrCapture capture;
      perf.reset();
      said = capture.text();
    }
    const std::string WITH = " unknown with " + std::to_string(END.during) + " current";
    EXPECT_EQ(bt::cudaHandleTrace(),
              (std::vector<std::string>{"cudaEventDestroy" + WITH, "cudaEventDestroy" + WITH,
                                        "cudaStreamDestroy" + WITH}));
    EXPECT_EQ(said.find(NOT_BACK) != std::string::npos, END.said) << said;
    EXPECT_EQ(cudaGetLastError(), cudaSuccess) << "the refusal was left waiting";
    EXPECT_EQ(currentDevice(), END.after);
  }
}

/**
 * @test A measurement that ends by an exception after the selected profiler
 *       started ends that profiler's capture at once, through its
 *       abortMeasure() and with no after hook, while the failed case stays
 *       alive: a refused launch, a refused launch in a multi-GPU worker, and a
 *       CPU baseline whose callable throws once the capture runs. The caller
 *       gets the measurement's own exception and no row is published; another
 *       case's profiler then starts its capture, ends it through its after
 *       hook and stamps that case's row
 */
TEST_F(PerfGpuHarnessTest, AnExceptionalExitEndsTheProfilersCapture) {
  const cudaError_t REFUSAL = refusalError();
  ASSERT_NE(REFUSAL, cudaSuccess) << "the runtime accepted a block of 2048 threads";
  const std::string BASELINE_FAILED = "the baseline's callable threw in its measured window";
  ub::PerfConfig cfg = cfg_;
  cfg.profileTool = "gpu-hook-probe";
  SaxpyFixtureData data;
  struct Path {
    const char* name;
    std::function<void(ub::PerfGpuCase&)> measure;
    bool namesTheRefusal; ///< The exception names the test and the runtime's error
    const char* alsoNamed;
  };
  const Path PATHS[] = {
      {"a refused launch",
       [](ub::PerfGpuCase& perf) {
         static_cast<void>(perf.cudaKernel(refusedLaunch, "refused").measure());
       },
       true, ""},
      {"a refused launch in a multi-GPU worker",
       [](ub::PerfGpuCase& perf) {
         static_cast<void>(
             perf.cudaKernelMultiGpu(1, [](int, cudaStream_t s) { refusedLaunch(s); }).measure());
       },
       true, "device 0"},
      {"a CPU baseline that throws in its window",
       [&BASELINE_FAILED](ub::PerfGpuCase& perf) {
         const std::string OWNER = perf.testName();
         static_cast<void>(perf.cpuBaseline([&] {
           if (probeCaptureOwner() == OWNER) {
             throw std::runtime_error(BASELINE_FAILED);
           }
         }));
       },
       false, ""},
  };
  for (const Path& path : PATHS) {
    SCOPED_TRACE(path.name);
    // A capture a failed check leaves running would refuse the next path's.
    struct CaptureCleared {
      ~CaptureCleared() { probeCaptureOwner().clear(); }
    } const CLEARED;
    const std::string FAILING = uniqueSuite("GpuProfilerAbort") + ".Failing";
    ub::PerfGpuCase failing{FAILING, cfg};
    ub::attachGpuProfilerHooks(failing, cfg);

    const std::string WHAT = runtimeErrorOf([&] { path.measure(failing); });
    if (path.namesTheRefusal) {
      EXPECT_NE(WHAT.find(FAILING), std::string::npos) << "the caller got: '" << WHAT << "'";
      EXPECT_NE(WHAT.find(cudaGetErrorName(REFUSAL)), std::string::npos) << WHAT;
      EXPECT_NE(WHAT.find(path.alsoNamed), std::string::npos) << WHAT;
    } else {
      EXPECT_EQ(WHAT, BASELINE_FAILED);
    }
    EXPECT_EQ(probeCalls()[FAILING], "bx")
        << "the capture did not end through abortMeasure() alone";
    EXPECT_TRUE(probeCaptureOwner().empty())
        << "the failed measurement left " << probeCaptureOwner() << "'s capture running";
    EXPECT_FALSE(ub::PerfRegistry::instance().take().has_value())
        << "the failed measurement published a row";

    // The failed case is still alive: another case measures under its own capture.
    const std::string NEXT = uniqueSuite("GpuProfilerAbort") + ".Next";
    ub::PerfGpuCase next{NEXT, cfg};
    ub::attachGpuProfilerHooks(next, cfg);
    next.cudaWarmup(data.launch());
    static_cast<void>(next.cudaKernel(data.launch(), "saxpy").measure());
    EXPECT_EQ(probeCalls()[NEXT], "ba") << "another case's profiler could not take the capture";
    EXPECT_TRUE(probeCaptureOwner().empty());
    const ub::PerfRow ROW = lastRow();
    ASSERT_TRUE(ROW.profileTool.has_value()) << "the after hook did not stamp the row";
    EXPECT_EQ(*ROW.profileTool, "gpu-hook-probe");
    ASSERT_TRUE(ROW.profileDir.has_value());
    EXPECT_EQ(*ROW.profileDir, "probe-dir/" + NEXT);
  }
}

/* ----------------------------- Legacy Default Stream ----------------------------- */

/**
 * @test Work a measured callable puts on the legacy default stream is timed:
 *       a 200 us spin launched without a stream reads at least 180 us a launch
 *       on the case's high-priority stream and on its plain one
 */
TEST_F(PerfGpuHarnessTest, LegacyDefaultStreamWorkIsTimed) {
  constexpr unsigned long long SPIN_NS = 200'000;
  ub::PerfConfig cfg = cfg_;
  cfg.cycles = 4;
  cfg.repeats = 3;
  const auto ON_STREAM_ZERO = [](cudaStream_t) { spinKernel<<<1, 1>>>(SPIN_NS); };
  for (const bool HIGH_PRIORITY : {true, false}) {
    SCOPED_TRACE(HIGH_PRIORITY ? "the high-priority stream" : "the plain stream");
    const StreamPriorityRule RULE(HIGH_PRIORITY);
    ub::PerfGpuCase perf{uniqueSuite("GpuLegacyStream") + ".Spin", cfg};
    perf.cudaWarmup(ON_STREAM_ZERO);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const ub::PerfGpuResult RESULT = perf.cudaKernel(ON_STREAM_ZERO, "spin").measure();
    static_cast<void>(lastRow());
    // Spins the events did not wait for are still running: they end first.
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_GE(RESULT.kernelTimeUs, 0.9 * static_cast<double>(SPIN_NS) / 1000.0)
        << "a 200 us spin on the legacy default stream read " << RESULT.kernelTimeUs << " us";
  }
}

/* ----------------------------- What a Result Holds ----------------------------- */

namespace {

/**
 * @brief Device @p id as the runtime describes it, read as GpuDeviceInfo
 *        documents: its properties, and its attributes for the clock rates
 *        (kHz) and the memory bus width.
 */
ub::GpuDeviceInfo runtimeDeviceInfo(int id) {
  cudaDeviceProp prop{};
  EXPECT_EQ(cudaGetDeviceProperties(&prop, id), cudaSuccess);
  int clockKHz = 0;
  int memoryClockKHz = 0;
  int busWidth = 0;
  EXPECT_EQ(cudaDeviceGetAttribute(&clockKHz, cudaDevAttrClockRate, id), cudaSuccess);
  EXPECT_EQ(cudaDeviceGetAttribute(&memoryClockKHz, cudaDevAttrMemoryClockRate, id), cudaSuccess);
  EXPECT_EQ(cudaDeviceGetAttribute(&busWidth, cudaDevAttrGlobalMemoryBusWidth, id), cudaSuccess);
  ub::GpuDeviceInfo info;
  info.name = prop.name;
  info.computeCapability[0] = prop.major;
  info.computeCapability[1] = prop.minor;
  info.totalMemoryMB = prop.totalGlobalMem / (1024 * 1024);
  info.smCount = prop.multiProcessorCount;
  info.maxThreadsPerSM = prop.maxThreadsPerMultiProcessor;
  info.clockRateMHz = clockKHz / 1000;
  info.memoryClockRateMHz = memoryClockKHz / 1000;
  info.memoryBusWidthBits = busWidth;
  return info;
}

/** @brief Each of @p got's fields is @p want's. */
void expectSameDevice(const ub::GpuDeviceInfo& got, const ub::GpuDeviceInfo& want) {
  EXPECT_EQ(got.name, want.name);
  EXPECT_EQ(got.computeCapability[0], want.computeCapability[0]);
  EXPECT_EQ(got.computeCapability[1], want.computeCapability[1]);
  EXPECT_EQ(got.totalMemoryMB, want.totalMemoryMB);
  EXPECT_EQ(got.smCount, want.smCount);
  EXPECT_EQ(got.maxThreadsPerSM, want.maxThreadsPerSM);
  EXPECT_EQ(got.clockRateMHz, want.clockRateMHz);
  EXPECT_EQ(got.memoryClockRateMHz, want.memoryClockRateMHz);
  EXPECT_EQ(got.memoryBusWidthBits, want.memoryBusWidthBits);
}

} // namespace

/**
 * @test A result's device is the runtime's own figures for it: a kernel
 *       measurement's for the case's device, and, under the emulated second
 *       device, a two-device measurement's for each device, device 1's being
 *       device 0's, which it runs on
 */
TEST_F(PerfGpuHarnessTest, DeviceInfoIsTheRuntimesFigures) {
  SaxpyFixtureData data;
  ub::PerfGpuCase perf{uniqueSuite("GpuDeviceInfo") + ".Kernel", cfg_};
  const int OWN = perf.gpuConfig().deviceId;
  const ub::GpuDeviceInfo WANT = runtimeDeviceInfo(OWN);
  EXPECT_GT(WANT.totalMemoryMB, 0U);
  EXPECT_GT(WANT.smCount, 0);
  EXPECT_GT(WANT.maxThreadsPerSM, 0);
  const ub::PerfGpuResult RESULT = perf.cudaKernel(data.launch(), "saxpy").measure();
  static_cast<void>(lastRow());
  {
    SCOPED_TRACE("the kernel measurement");
    expectSameDevice(RESULT.stats.deviceInfo, WANT);
  }
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);

  if (!bt::cudaHandleRecorderAvailable()) {
    GTEST_SKIP() << bt::cudaHandleRecorderUnavailableReason();
  }
  const ub::GpuDeviceInfo DEVICE_0 = runtimeDeviceInfo(0);
  ScopedRecording recording(bt::CudaSetupFailure::None, bt::CudaDevices::EmulatedPeer);
  const CallerDevice CALLER(0);
  const ub::MultiGpuResult MULTI = perf.cudaKernelMultiGpu(2, noKernel).measure();
  static_cast<void>(lastRow());
  ASSERT_EQ(MULTI.perDevice.size(), 2U);
  for (const ub::PerfGpuResult& DEVICE : MULTI.perDevice) {
    SCOPED_TRACE("device " + std::to_string(DEVICE.deviceId));
    expectSameDevice(DEVICE.stats.deviceInfo, DEVICE_0);
  }
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

/**
 * @test A result's memory clock is NVML's reading: where NVML reports the
 *       device's memory clock, the window's start and end readings are each
 *       above 0 and at most NVML's maximum memory clock where it reports one;
 *       where it reports none, both are 0
 */
TEST_F(PerfGpuHarnessTest, MemoryClockIsNvmlsReading) {
  SaxpyFixtureData data;
  ub::PerfGpuCase perf{uniqueSuite("GpuMemoryClock") + ".Kernel", cfg_};
  cudaDeviceProp prop{};
  ASSERT_EQ(cudaGetDeviceProperties(&prop, perf.gpuConfig().deviceId), cudaSuccess);
  const std::string UUID = ub::nvml_telemetry::uuidText(prop.uuid.bytes);
  const ub::nvml_telemetry::Session SESSION(true, UUID);
  if (!SESSION.ready()) {
    GTEST_SKIP() << SESSION.unavailableReason();
  }
  ub::nvml_telemetry::WindowReadings own;
  SESSION.readStart(own);
  const ub::PerfGpuResult RESULT = perf.cudaKernel(data.launch(), "saxpy").measure();
  static_cast<void>(lastRow());
  const ub::ClockSpeedProfile& CLOCKS = RESULT.stats.clocks;
  if (own.start.memClockMHz.value.value_or(0) == 0) {
    EXPECT_EQ(CLOCKS.memClockMHzStart, 0) << own.start.memClockMHz.failure;
    EXPECT_EQ(CLOCKS.memClockMHzEnd, 0) << own.start.memClockMHz.failure;
    return;
  }
  EXPECT_GT(CLOCKS.memClockMHzStart, 0);
  EXPECT_GT(CLOCKS.memClockMHzEnd, 0);
#if COMPAT_NVML_AVAILABLE
  nvmlDevice_t device{};
  ASSERT_EQ(nvmlDeviceGetHandleByUUID(UUID.c_str(), &device), NVML_SUCCESS);
  unsigned maxMHz = 0;
  if (nvmlDeviceGetMaxClockInfo(device, NVML_CLOCK_MEM, &maxMHz) == NVML_SUCCESS) {
    EXPECT_LE(CLOCKS.memClockMHzStart, static_cast<int>(maxMHz));
    EXPECT_LE(CLOCKS.memClockMHzEnd, static_cast<int>(maxMHz));
  }
#endif
}

/**
 * @test The stats' medians are the result's own figures: a kernel
 *       measurement's kernel, transfer and total time, each multi-GPU
 *       device's, and 0 in a multi-GPU measurement's aggregated stats
 */
TEST_F(PerfGpuHarnessTest, TheStatsMediansAreTheResultsFigures) {
  SaxpyFixtureData data;
  ub::PerfGpuCase perf{uniqueSuite("GpuStatsMedians") + ".Kernel", cfg_};
  const ub::PerfGpuResult RESULT =
      perf.cudaKernel(data.launch(), "saxpy")
          .withHostToDevice(data.hostX(), data.deviceX(), SaxpyFixtureData::bytes())
          .withDeviceToHost(data.deviceY(), data.hostY(), SaxpyFixtureData::bytes())
          .measure();
  static_cast<void>(lastRow());
  ASSERT_GT(RESULT.transferTimeUs, 0.0);
  EXPECT_EQ(RESULT.stats.kernelTimeMedianUs, RESULT.kernelTimeUs);
  EXPECT_EQ(RESULT.stats.transferTimeMedianUs, RESULT.transferTimeUs);
  EXPECT_EQ(RESULT.stats.totalTimeMedianUs, RESULT.totalTimeUs);

  const ub::PerfGpuCase::KernelFn LAUNCH = data.launch();
  const ub::MultiGpuResult MULTI =
      perf.cudaKernelMultiGpu(1, [&LAUNCH](int, cudaStream_t s) { LAUNCH(s); }).measure();
  static_cast<void>(lastRow());
  ASSERT_EQ(MULTI.perDevice.size(), 1U);
  const ub::PerfGpuResult& DEVICE = MULTI.perDevice[0];
  ASSERT_GT(DEVICE.kernelTimeUs, 0.0);
  EXPECT_EQ(DEVICE.stats.kernelTimeMedianUs, DEVICE.kernelTimeUs);
  EXPECT_EQ(DEVICE.stats.transferTimeMedianUs, DEVICE.transferTimeUs);
  EXPECT_EQ(DEVICE.stats.totalTimeMedianUs, DEVICE.totalTimeUs);
  EXPECT_EQ(MULTI.aggregatedStats.kernelTimeMedianUs, 0.0);
  EXPECT_EQ(MULTI.aggregatedStats.transferTimeMedianUs, 0.0);
  EXPECT_EQ(MULTI.aggregatedStats.totalTimeMedianUs, 0.0);
}

/* ----------------------------- Other Names for PERF_GPU_TEST ----------------------------- */

// A case declared with each, for the case after them, which finds each in GoogleTest's
// registry. ctest does not run the three: gtest_add_tests finds a case by the TEST( spelling
// in its source, which these names lack.

/** @test A plain test declared with PERF_GPU_THROUGHPUT */
PERF_GPU_THROUGHPUT(PerfGpuTestMacros, Throughput) {}

/** @test A plain test declared with PERF_GPU_LATENCY */
PERF_GPU_LATENCY(PerfGpuTestMacros, Latency) {}

/** @test A plain test declared with PERF_GPU_BANDWIDTH */
PERF_GPU_BANDWIDTH(PerfGpuTestMacros, Bandwidth) {}

/**
 * @test PERF_GPU_THROUGHPUT, PERF_GPU_LATENCY and PERF_GPU_BANDWIDTH each
 *       registered a plain test, neither typed nor parameterized, under the
 *       suite and name it was given
 */
TEST(PerfGpuTestMacrosTest, EachOtherNameRegistersAPlainTest) {
  const ::testing::UnitTest& UNIT = *::testing::UnitTest::GetInstance();
  const ::testing::TestSuite* suite = nullptr;
  for (int i = 0; i < UNIT.total_test_suite_count(); ++i) {
    if (std::strcmp(UNIT.GetTestSuite(i)->name(), "PerfGpuTestMacros") == 0) {
      suite = UNIT.GetTestSuite(i);
    }
  }
  ASSERT_NE(suite, nullptr);
  std::vector<std::string> names;
  for (int i = 0; i < suite->total_test_count(); ++i) {
    const ::testing::TestInfo& INFO = *suite->GetTestInfo(i);
    EXPECT_EQ(INFO.type_param(), nullptr) << INFO.name();
    EXPECT_EQ(INFO.value_param(), nullptr) << INFO.name();
    names.emplace_back(INFO.name());
  }
  std::sort(names.begin(), names.end());
  EXPECT_EQ(names, (std::vector<std::string>{"Bandwidth", "Latency", "Throughput"}));
}
