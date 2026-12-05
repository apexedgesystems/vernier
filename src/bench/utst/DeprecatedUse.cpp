/**
 * @file DeprecatedUse.cpp
 * @brief One use of a deprecated macro or function, the one a
 *        VERNIER_DEPRECATED_USE_* definition names, for the DeprecatedUseTest
 *        cases: compiled with -Werror=deprecated-declarations, each use fails,
 *        naming its replacement, and the file with no use compiles with every
 *        warning an error.
 *
 * Never built into a program: the cases compile it with the include
 * directories and definitions TestBench builds with (utst/CMakeLists.txt).
 */

#include "src/bench/inc/Perf.hpp"
#include "src/bench/inc/PerfConfig.hpp"
#include "src/bench/inc/PerfCsv.hpp"
#include "src/bench/inc/PerfHarness.hpp"
#include "src/bench/inc/PerfRegistry.hpp"
#include "src/bench/inc/PerfValidation.hpp"
#include "src/bench/inc/ProfilerCallgrind.hpp"
#include "src/bench/inc/ProfilerEnv.hpp"
#include "src/bench/inc/ProfilerReadiness.hpp"
#include "src/bench/inc/ProfilerRegistry.hpp"
#include "src/bench/inc/ValgrindTool.hpp"

#include <gtest/gtest.h>

#include <csignal>
#include <fstream>
#include <memory>
#include <string>

namespace ub = vernier::bench;

namespace {

class DeprecatedUseFixture : public ::testing::Test {};

class DeprecatedUseParameters : public ::testing::TestWithParam<int> {};

[[maybe_unused]] std::unique_ptr<ub::Profiler> noProfiler(const ub::PerfConfig& /*cfg*/,
                                                          const std::string& /*testName*/) {
  return nullptr;
}

} // namespace

#if defined(VERNIER_DEPRECATED_USE_PERF_LATENCY)
PERF_LATENCY(DeprecatedUse, Latency) {}
#elif defined(VERNIER_DEPRECATED_USE_PERF_TEST_F)
PERF_TEST_F(DeprecatedUseFixture, Fixture) {}
#elif defined(VERNIER_DEPRECATED_USE_PERF_TEST_P)
PERF_TEST_P(DeprecatedUseParameters, Parameter) {}
#elif defined(VERNIER_DEPRECATED_USE_EXPECT_STABLE_CV_CPU)
TEST(DeprecatedUse, StableCvCpu) { EXPECT_STABLE_CV_CPU(ub::PerfResult{}, ub::PerfConfig{}); }
#elif defined(VERNIER_DEPRECATED_USE_EXPECT_STABLE_CV)
TEST(DeprecatedUse, StableCv) { EXPECT_STABLE_CV(ub::PerfResult{}, ub::PerfConfig{}); }
#elif defined(VERNIER_DEPRECATED_USE_VERNIER_REGISTER_PROFILER_BACKEND)
VERNIER_REGISTER_PROFILER_BACKEND("deprecated-use", noProfiler, {}, "none")
#else
[[maybe_unused]] void deprecatedUse() {
#if defined(VERNIER_DEPRECATED_USE_registerBackend)
  ub::ProfilerRegistry::instance().registerBackend("deprecated-use", noProfiler, {}, "none");
#elif defined(VERNIER_DEPRECATED_USE_globalPerfConfig)
  (void)ub::globalPerfConfig();
#elif defined(VERNIER_DEPRECATED_USE_setGlobalPerfConfig)
  ub::setGlobalPerfConfig(nullptr);
#elif defined(VERNIER_DEPRECATED_USE_gPerfCfg)
  (void)ub::gPerfCfg.load();
#elif defined(VERNIER_DEPRECATED_USE_writeCsvRow)
  std::ofstream csv;
  ub::writeCsvRow(csv, ub::PerfRow{});
#elif defined(VERNIER_DEPRECATED_USE_runProfileCheck)
  ub::runProfileCheck();
#elif defined(VERNIER_DEPRECATED_USE_runProfileCheckJson)
  ub::runProfileCheckJson();
#elif defined(VERNIER_DEPRECATED_USE_captureMetadata)
  (void)ub::captureMetadata(false);
#elif defined(VERNIER_DEPRECATED_USE_isOnPath)
  (void)ub::profiler_env::isOnPath("valgrind");
#elif defined(VERNIER_DEPRECATED_USE_benchSudoActive)
  (void)ub::profiler_env::benchSudoActive();
#elif defined(VERNIER_DEPRECATED_USE_sudoBpftraceUsable)
  (void)ub::profiler_env::sudoBpftraceUsable();
#elif defined(VERNIER_DEPRECATED_USE_bpftraceAttachViable)
  (void)ub::profiler_env::bpftraceAttachViable(false);
#elif defined(VERNIER_DEPRECATED_USE_processAlive)
  (void)ub::profiler_env::processAlive(1);
#elif defined(VERNIER_DEPRECATED_USE_tracerPid)
  (void)ub::profiler_env::tracerPid(1);
#elif defined(VERNIER_DEPRECATED_USE_sudoKill)
  (void)ub::profiler_env::sudoKill(1, SIGTERM);
#elif defined(VERNIER_DEPRECATED_USE_environment)
  (void)ub::ReadinessContext::capture().environment();
#elif defined(VERNIER_DEPRECATED_USE_checkCallgrindRequestWithIdentity)
  (void)ub::checkCallgrindRequestWithIdentity(ub::ReadinessRequest{},
                                              ub::ReadinessContext::capture(),
                                              ub::valgrind_tool::ValgrindIdentity{});
#endif
}
#endif
