/**
 * @file PerfStatReport_uTest.cpp
 * @brief Unit tests for PerfStatReport.hpp: perf stat's reports as the perf
 * backend reads them.
 *
 * Notes:
 *  - fixtures/readiness/perf_stat/ holds real reports: hybrid_x86_* are the
 *    stat.txt files the backend wrote with perf 6.8.12 on a hybrid x86 machine
 *    (cpu_atom and cpu_core rows), in its default layout, with an added event
 *    and with -x, -I 100, --per-thread and -j; pi4_* are walkthrough 02's
 *    blocks from the Raspberry Pi 4, steps 3 to 7 and Adding an Event. Each is
 *    the run's bytes without the trailing blanks perf pads its lines with,
 *    which the format lane removes; the reader splits a line on blanks, so it
 *    reads either the same way.
 *  - The denial is perf 6.8.12's text when the kernel refused its counters;
 *    the lines in ShapedLinesAreReadByTheirRules are shaped as perf prints
 *    them, not captured.
 */

#include "src/bench/src/PerfStatReport.hpp"

#include <gtest/gtest.h>

#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using vernier::bench::perf_stat::readStatReport;
using vernier::bench::perf_stat::StatReport;

namespace {

/** @brief The report fixtures/readiness/perf_stat/<name>.txt holds, or "" when it cannot be read.
 */
std::string report(const std::string& name) {
  std::ifstream in(std::string{VERNIER_READINESS_FIXTURE_DIR} + "/perf_stat/" + name + ".txt");
  std::stringstream text;
  text << in.rdbuf();
  return text.str();
}

/** @brief The cpu_core rows a run on the hybrid machine's atom cores leaves <not counted>. */
std::vector<std::string> coreRowsNotCounted() {
  return {"cpu_core/cpu-cycles/ <not counted>", "cpu_core/instructions/ <not counted>",
          "cpu_core/branches/ <not counted>", "cpu_core/branch-misses/ <not counted>",
          "cpu_core/cache-misses/ <not counted>"};
}

} // namespace

/* ----------------------------- API Tests ----------------------------- */

/**
 * @test walkthrough 02's reports count every event but branches, which the
 * Pi's PMU does not support
 */
TEST(PerfStatReportTest, WalkthroughReportsCountTheirEvents) {
  for (const std::string NAME : {"pi4_step3", "pi4_step4", "pi4_step5", "pi4_step6", "pi4_step7"}) {
    const std::string TEXT = report(NAME);
    ASSERT_FALSE(TEXT.empty()) << NAME;
    const StatReport R = readStatReport(TEXT);
    EXPECT_EQ(R.counted, 4) << NAME;
    EXPECT_EQ(R.unavailable, std::vector<std::string>{"branches:u <not supported>"}) << NAME;
    EXPECT_FALSE(R.error) << NAME;
  }
  const StatReport EVENT = readStatReport(report("pi4_adding_an_event"));
  EXPECT_EQ(EVENT.counted, 5) << "the added L1-dcache-load-misses is counted";
  EXPECT_EQ(EVENT.unavailable, std::vector<std::string>{"branches:u <not supported>"});
  EXPECT_FALSE(EVENT.error);
}

/**
 * @test A hybrid machine's report counts each event on the core type that ran
 * the process and names the other type's rows, each with its event and not
 * the share of time perf adds after it
 */
TEST(PerfStatReportTest, HybridReportsCountOneCoreType) {
  const StatReport DEFAULT = readStatReport(report("hybrid_x86_default"));
  EXPECT_EQ(DEFAULT.counted, 5);
  EXPECT_EQ(DEFAULT.unavailable, coreRowsNotCounted());
  EXPECT_FALSE(DEFAULT.error);
  const StatReport ADDED = readStatReport(report("hybrid_x86_l1_event"));
  std::vector<std::string> unavailable = coreRowsNotCounted();
  unavailable.push_back("cpu_atom/L1-dcache-load-misses/ <not supported>");
  unavailable.push_back("cpu_core/L1-dcache-load-misses/ <not counted>");
  EXPECT_EQ(ADDED.counted, 5);
  EXPECT_EQ(ADDED.unavailable, unavailable);
  EXPECT_FALSE(ADDED.error);
}

/**
 * @test The layouts -x, -I, --per-thread and -j give hold no line the reader
 * takes for a count, though each holds every count perf made
 */
TEST(PerfStatReportTest, OtherLayoutsHoldNoCountItReads) {
  for (const std::string NAME :
       {"hybrid_x86_csv", "hybrid_x86_interval", "hybrid_x86_per_thread", "hybrid_x86_json"}) {
    const std::string TEXT = report(NAME);
    ASSERT_FALSE(TEXT.empty()) << NAME;
    const StatReport R = readStatReport(TEXT);
    EXPECT_EQ(R.counted, 0) << NAME;
    EXPECT_TRUE(R.unavailable.empty()) << NAME;
    EXPECT_FALSE(R.error) << NAME;
  }
}

/** @test The kernel's refusal of the counters is perf's error and no count */
TEST(PerfStatReportTest, RefusedCountersAreAnError) {
  const StatReport R = readStatReport("Error:\nNo permission to enable cpu-cycles event.\n");
  EXPECT_EQ(R.counted, 0);
  EXPECT_TRUE(R.unavailable.empty());
  EXPECT_TRUE(R.error);
}

/**
 * @test A count before the heading, a count or a mark with nothing after it, a
 * share alone, a word of separators without a digit and the elapsed time are no
 * events; a comment is no event's name; an error after the counts is perf's
 * error
 */
TEST(PerfStatReportTest, ShapedLinesAreReadByTheirRules) {
  const StatReport R =
      readStatReport("     1,000      cpu-cycles:u\n"
                     "\n"
                     " Performance counter stats for process id '7':\n"
                     "\n"
                     "     1,234      cpu-cycles:u\n"
                     "     5,678\n"
                     "   <not supported>\n"
                     "     9,012      (50.00%)\n"
                     "        ,.      cpu-cycles:u\n"
                     "   <not counted>      instructions:u   # 0.47 insn per cycle\n"
                     "       0.500000000 seconds time elapsed\n"
                     "Error: final read failed\n");
  EXPECT_EQ(R.counted, 1);
  EXPECT_EQ(R.unavailable, std::vector<std::string>{"instructions:u <not counted>"});
  EXPECT_TRUE(R.error);
}
