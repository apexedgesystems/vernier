/**
 * @file PerfGpuStats_uTest.cpp
 * @brief Unit tests for the arithmetic the GPU stats structs offer over their
 *        fields: the power and temperature of a window, the transfers' share
 *        of a peak bandwidth, the unified-memory ratios and the multi-GPU
 *        quality score, each at zero and at a reading NVML did not report.
 */

#include "src/bench/inc/PerfGpuStats.hpp"

#include <gtest/gtest.h>

using vernier::bench::GpuStats;
using vernier::bench::MultiGpuMetrics;
using vernier::bench::PowerThermalProfile;
using vernier::bench::UnifiedMemoryProfile;

/* ----------------------------- Power and Temperature ----------------------------- */

/** @test The mean power is the two readings' mean, and 0 when either is not reported (0). */
TEST(PerfGpuStatsTest, AvgPowerDrawIsTheMeanOfTwoReportedReadings) {
  PowerThermalProfile p;
  p.powerDrawWStart = 20.0;
  p.powerDrawWEnd = 30.0;
  EXPECT_DOUBLE_EQ(p.avgPowerDrawW(), 25.0);
  p.powerDrawWStart = 0.0;
  EXPECT_DOUBLE_EQ(p.avgPowerDrawW(), 0.0) << "the start not reported";
  p.powerDrawWStart = 20.0;
  p.powerDrawWEnd = 0.0;
  EXPECT_DOUBLE_EQ(p.avgPowerDrawW(), 0.0) << "the end not reported";
  EXPECT_DOUBLE_EQ(PowerThermalProfile{}.avgPowerDrawW(), 0.0);
}

/** @test The temperature delta is end minus start, and 0 when either is not reported (0). */
TEST(PerfGpuStatsTest, TemperatureDeltaNeedsBothReadings) {
  PowerThermalProfile p;
  p.temperatureCStart = 50;
  p.temperatureCEnd = 53;
  EXPECT_EQ(p.temperatureDeltaC(), 3);
  p.temperatureCEnd = 47;
  EXPECT_EQ(p.temperatureDeltaC(), -3) << "a window that cooled";
  p.temperatureCStart = 0;
  EXPECT_EQ(p.temperatureDeltaC(), 0) << "the start not reported";
  p.temperatureCStart = 50;
  p.temperatureCEnd = 0;
  EXPECT_EQ(p.temperatureDeltaC(), 0) << "the end not reported";
}

/* ----------------------------- Bandwidth ----------------------------- */

/** @test The transfers' bandwidth over a peak, in percent; 0 for no peak or no transfer. */
TEST(PerfGpuStatsTest, MemoryBandwidthUtilizationIsAShareOfThePeak) {
  GpuStats s;
  s.transfers.h2dBytes = 2'000'000'000;
  s.transfers.h2dTimeUs = 1'000'000.0; // 2 GB in 1 s
  ASSERT_DOUBLE_EQ(s.transfers.bandwidthGBs(), 2.0);
  EXPECT_DOUBLE_EQ(s.memoryBandwidthUtilization(8.0), 25.0);
  EXPECT_DOUBLE_EQ(s.memoryBandwidthUtilization(0.0), 0.0) << "no peak";
  EXPECT_DOUBLE_EQ(s.memoryBandwidthUtilization(-8.0), 0.0) << "a negative peak";
  EXPECT_DOUBLE_EQ(GpuStats{}.memoryBandwidthUtilization(8.0), 0.0) << "no transfer";
}

/* ----------------------------- Unified Memory ----------------------------- */

/** @test Thrashing is more migrations than the threshold times the page faults; none without. */
TEST(PerfGpuStatsTest, IsThrashingComparesMigrationsWithPageFaults) {
  UnifiedMemoryProfile um;
  um.pageFaults = 10;
  um.h2dMigrations = 15;
  um.d2hMigrations = 5;
  EXPECT_FALSE(um.isThrashing()) << "20 migrations for 10 faults is the default ratio, not above";
  um.d2hMigrations = 6;
  EXPECT_TRUE(um.isThrashing());
  EXPECT_FALSE(um.isThrashing(3.0));
  um.pageFaults = 0;
  EXPECT_FALSE(um.isThrashing()) << "no page fault";
  EXPECT_FALSE(UnifiedMemoryProfile{}.isThrashing());
}

/** @test Migration time per launch over the kernel time, in percent; 0 for no time or no launch. */
TEST(PerfGpuStatsTest, MigrationOverheadIsPerLaunch) {
  UnifiedMemoryProfile um;
  um.migrationTimeUs = 100.0;
  EXPECT_DOUBLE_EQ(um.migrationOverheadPct(5.0, 10), 200.0) << "10 us a launch against 5 us";
  EXPECT_DOUBLE_EQ(um.migrationOverheadPct(0.0, 10), 0.0) << "no kernel time";
  EXPECT_DOUBLE_EQ(um.migrationOverheadPct(-5.0, 10), 0.0);
  EXPECT_DOUBLE_EQ(um.migrationOverheadPct(5.0, 0), 0.0) << "no launch";
  EXPECT_DOUBLE_EQ(UnifiedMemoryProfile{}.migrationOverheadPct(5.0, 10), 0.0) << "no migration";
}

/* ----------------------------- Multi-GPU ----------------------------- */

/**
 * @test With the efficiency not measured (0), the quality is half the balance
 *       score: at most 0.5, and only the balance moves it; a load imbalance
 *       below 1, an unset one included, counts as balanced
 */
TEST(PerfGpuStatsTest, ScalingQualityWithoutAnEfficiencyIsHalfTheBalance) {
  MultiGpuMetrics m;
  EXPECT_DOUBLE_EQ(m.scalingEfficiency, 0.0);
  EXPECT_DOUBLE_EQ(m.scalingQuality(), 0.5) << "an unset imbalance";
  m.loadImbalance = 1.0;
  EXPECT_DOUBLE_EQ(m.scalingQuality(), 0.5);
  m.loadImbalance = 2.0;
  EXPECT_DOUBLE_EQ(m.scalingQuality(), 0.25);
  m.loadImbalance = 4.0;
  EXPECT_DOUBLE_EQ(m.scalingQuality(), 0.125);
  m.scalingEfficiency = 3.0;
  EXPECT_DOUBLE_EQ(m.scalingQuality(), 0.625) << "an efficiency set by the caller counts up to 1";
}
