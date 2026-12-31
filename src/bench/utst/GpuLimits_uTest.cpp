/**
 * @file GpuLimits_uTest.cpp
 * @brief Unit tests for the two limits a run can ask its GPU measurements to
 *        meet. The comparison is host code, so they need no device; that the
 *        harness makes it, and fails the test or the run on it, is
 *        PerfGpuHarness_uTest.cu's.
 */

#include "src/bench/src/GpuLimits.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <string>

namespace {

using vernier::bench::MemoryTransferProfile;
using vernier::bench::PerfGpuConfig;
using vernier::bench::gpu_limits::Verdict;

/// Copies that take 60 and 20 us: 80% of them and a launch of LAUNCH_US.
constexpr MemoryTransferProfile COPIES{1 << 20, 1 << 20, 60.0, 20.0};
constexpr double LAUNCH_US = 20.0;

/** @brief The default configuration with both limits asked for. */
PerfGpuConfig bothAsked() {
  PerfGpuConfig cfg;
  cfg.checkSpeedup = true;
  cfg.checkTransferOverhead = true;
  return cfg;
}

/** @brief What the two verdicts say, one text a line, each request's missing part after its name.
 */
std::string said(const PerfGpuConfig& cfg, double speedup, const MemoryTransferProfile& copies,
                 bool timed = true) {
  std::string lines;
  for (const Verdict& limit :
       vernier::bench::gpu_limits::compare(cfg, speedup, copies, LAUNCH_US, timed)) {
    lines += limit.unmet.empty() ? "" : limit.unmet + "\n";
    lines += limit.missing.empty() ? "" : limit.request + (": " + limit.missing) + "\n";
  }
  return lines;
}

} // namespace

/** @test Without a request nothing is compared, whatever the limits and the figures */
TEST(GpuLimitsTest, NoRequestComparesNothing) {
  PerfGpuConfig cfg;
  cfg.minSpeedupVsCpu = 1000.0;
  cfg.maxTransferOverhead = 0.0;
  EXPECT_EQ(said(cfg, 0.5, COPIES), "");
  EXPECT_EQ(said(cfg, 0.0, {}), "");
  EXPECT_EQ(said(cfg, 0.5, COPIES, /*timed=*/false), "");
}

/** @test A request at the default limits is compared, and names the measured value and the limit */
TEST(GpuLimitsTest, ARequestAtTheDefaultsIsCompared) {
  EXPECT_EQ(said(bothAsked(), 0.5, COPIES),
            "speedup 0.5x is below the limit of 1x (--min-speedup)\n"
            "transfer overhead 80% is above the limit of 50% (--max-transfer-overhead)\n");
}

/** @test Each request stands alone: the other limit, unmet as well, has no verdict */
TEST(GpuLimitsTest, EachRequestStandsAlone) {
  PerfGpuConfig speedup;
  speedup.checkSpeedup = true;
  EXPECT_EQ(said(speedup, 0.5, COPIES), "speedup 0.5x is below the limit of 1x (--min-speedup)\n");
  PerfGpuConfig overhead;
  overhead.checkTransferOverhead = true;
  EXPECT_EQ(said(overhead, 0.5, COPIES),
            "transfer overhead 80% is above the limit of 50% (--max-transfer-overhead)\n");
  EXPECT_EQ(vernier::bench::gpu_limits::compare(speedup, 0.5, COPIES, LAUNCH_US, true).size(), 1U);
  EXPECT_EQ(vernier::bench::gpu_limits::compare(overhead, 0.5, COPIES, LAUNCH_US, true).size(), 1U);
}

/** @test A limit equal to the measured value is met, and says nothing */
TEST(GpuLimitsTest, ALimitMetSaysNothing) {
  PerfGpuConfig cfg = bothAsked();
  cfg.minSpeedupVsCpu = 2.5;
  cfg.maxTransferOverhead = 80.0;
  EXPECT_EQ(said(cfg, 2.5, COPIES), "");
}

/**
 * @test Each limit passes at its own value and just inside it, and fails just
 *       past it, where the message gives both figures the digits that tell
 *       them apart
 */
TEST(GpuLimitsTest, ANarrowMissReadsAsAMiss) {
  PerfGpuConfig speedup;
  speedup.checkSpeedup = true; // at 1x
  EXPECT_EQ(said(speedup, 1.0, {}), "");
  EXPECT_EQ(said(speedup, std::nextafter(1.0, 2.0), {}), "");
  EXPECT_EQ(said(speedup, 0.9999999, {}),
            "speedup 0.9999999x is below the limit of 1x (--min-speedup)\n");
  EXPECT_EQ(said(speedup, std::nextafter(1.0, 0.0), {}),
            "speedup 0.9999999999999999x is below the limit of 1x (--min-speedup)\n");

  PerfGpuConfig overhead;
  overhead.checkTransferOverhead = true; // at 50%: copies that take as long as a launch
  const auto COPYING = [&overhead](double copiesUs) {
    return said(overhead, 0.0, MemoryTransferProfile{1 << 20, 0, copiesUs, 0.0});
  };
  EXPECT_EQ(COPYING(LAUNCH_US), "");
  EXPECT_EQ(COPYING(std::nextafter(LAUNCH_US, 0.0)), "");
  EXPECT_EQ(COPYING(LAUNCH_US + 4e-7),
            "transfer overhead 50.0000005% is above the limit of 50% (--max-transfer-overhead)\n");
}

/** @test A request without its data, or where nothing is timed, says what is missing */
TEST(GpuLimitsTest, ARequestWithoutItsDataSaysWhatIsMissing) {
  EXPECT_EQ(said(bothAsked(), 0.0, {}),
            "min-speedup: a CPU baseline, so its speedup was not checked\n"
            "max-transfer-overhead: a declared copy, so its transfer overhead was not checked\n");
  EXPECT_EQ(said(bothAsked(), 0.5, COPIES, /*timed=*/false),
            "min-speedup: a time (Nsight Compute profiles this process), so its speedup was not "
            "checked\n"
            "max-transfer-overhead: a time (Nsight Compute profiles this process), so its "
            "transfer overhead was not checked\n");
}
