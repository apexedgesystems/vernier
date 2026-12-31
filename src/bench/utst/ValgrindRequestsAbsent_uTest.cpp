/**
 * @file ValgrindRequestsAbsent_uTest.cpp
 * @brief The callgrind and helgrind backends in a build without valgrind's
 *        client requests: the doctor and a run say what is lost, also where
 *        they refuse --profile-analyze, and callgrind does not claim a window
 *        it cannot switch.
 *
 * Compiles the real CallgrindRequests.cpp and HelgrindRequests.cpp into this
 * test without VERNIER_VALGRIND_REQUESTS, as a build configured with
 * -DVERNIER_USE_VALGRIND_REQUESTS=OFF does. libbench's calls reach this
 * program's definitions before its own.
 */

#include "src/bench/inc/ProfilerCallgrind.hpp"
#include "src/bench/inc/ProfilerHelgrind.hpp"
#include "src/bench/utst/ReadinessFixtures.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <string>

using vernier::bench::EnvReport;
using vernier::bench::LaunchContext;
using vernier::bench::ReadinessCause;
using vernier::bench::ReadinessRequest;
using vernier::bench::ReadinessResult;
using vernier::bench::ReadinessScope;
using vernier::bench::ReadinessStage;
using vernier::bench::test::FakeToolDir;
using vernier::bench::valgrind_tool::ValgrindIdentity;
using vernier::bench::valgrind_tool::ValgrindMode;
using vernier::bench::valgrind_tool::ValgrindPlan;

namespace {

/**
 * @brief Expects @p refused, @p plain's request with --profile-analyze, to
 * refuse the analysis alone: the plan stays, and the hint, which a run prints
 * once, holds @p plain's warning and its remedy once each.
 */
void expectWarningKept(const ReadinessResult& plain, const ReadinessResult& refused) {
  EXPECT_EQ(refused.stage, ReadinessStage::ANALYSIS);
  EXPECT_EQ(refused.report.status, EnvReport::Status::Error);
  EXPECT_NE(refused.report.message.find("--profile-analyze"), std::string::npos);
  EXPECT_EQ(refused.report.message.find(plain.report.message), std::string::npos);
  EXPECT_NE(refused.plan, nullptr);
  for (const std::string& KEPT : {plain.report.message, plain.report.hint}) {
    const std::size_t AT = refused.report.hint.find(KEPT);
    EXPECT_NE(AT, std::string::npos) << refused.report.hint;
    EXPECT_EQ(refused.report.hint.rfind(KEPT), AT) << refused.report.hint;
  }
}

} // namespace

/** @test The callgrind and helgrind rows warn, naming what is lost and the option; not drd's */
TEST(ValgrindRequestsAbsent, DoctorSaysWhatIsLost) {
  const FakeToolDir DIR;
  ASSERT_TRUE(DIR.ok());
  DIR.install("fake_valgrind.sh", "valgrind");
  ReadinessRequest request; // the doctor's scope, by default
  const ReadinessResult CALLGRIND = vernier::bench::checkCallgrindRequest(request, DIR.context());
  const ReadinessResult HELGRIND = vernier::bench::checkHelgrindRequest(request, DIR.context());
  for (const ReadinessResult& ROW : {CALLGRIND, HELGRIND}) {
    EXPECT_EQ(ROW.cause, ReadinessCause::CAVEAT) << ROW.report.message;
    EXPECT_NE(ROW.report.message.find("built without valgrind's client requests"),
              std::string::npos)
        << ROW.report.message;
    EXPECT_NE(ROW.report.hint.find("-DVERNIER_USE_VALGRIND_REQUESTS=ON"), std::string::npos);
  }
  EXPECT_NE(CALLGRIND.report.message.find("only callgrind_control can switch"), std::string::npos);
  EXPECT_NE(HELGRIND.report.message.find("start gate as data races"), std::string::npos);
  request.analyze = true;
  expectWarningKept(CALLGRIND, vernier::bench::checkCallgrindRequest(request, DIR.context()));
  expectWarningKept(HELGRIND, vernier::bench::checkHelgrindRequest(request, DIR.context()));
  request.analyze = false;
  request.profileArgs = "drd";
  EXPECT_EQ(vernier::bench::checkHelgrindRequest(request, DIR.context()).cause,
            ReadinessCause::READY);
}

/** @test Under either wrap a helgrind run says what is lost and still checks; drd loses nothing */
TEST(ValgrindRequestsAbsent, HelgrindRunSaysWhatIsLost) {
  const FakeToolDir DIR;
  ASSERT_TRUE(DIR.ok());
  const ReadinessResult NO_ANALYSIS = vernier::bench::readinessResult(
      ReadinessCause::UNSUPPORTED, "--profile-analyze", "Read the log.", ReadinessStage::ANALYSIS);
  ReadinessRequest request;
  request.scope = ReadinessScope::RUNTIME;
  for (const char* TOOL : {"helgrind", "drd"}) {
    ValgrindMode mode;
    mode.tool = TOOL;
    ValgrindIdentity identity;
    identity.underValgrind = true;
    identity.executables = {TOOL};
    for (const LaunchContext LAUNCH : {LaunchContext::IN_PROCESS, LaunchContext::RUNNER_WRAPPED}) {
      request.launch = LAUNCH;
      const ReadinessResult RESULT = vernier::bench::valgrind_tool::decideCollection(
          "helgrind", mode, request, DIR.context(), "", &identity);
      const bool LOST = mode.tool == "helgrind";
      EXPECT_EQ(RESULT.cause, LOST ? ReadinessCause::CAVEAT : ReadinessCause::READY);
      EXPECT_EQ(RESULT.report.message.find("start gate as data races") != std::string::npos, LOST);
      EXPECT_EQ(RESULT.report.hint.find("VERNIER_USE_VALGRIND_REQUESTS") != std::string::npos,
                LOST);
      const auto PLAN = vernier::bench::valgrind_tool::readyPlan(RESULT);
      ASSERT_NE(PLAN, nullptr);
      EXPECT_EQ(PLAN->launch == LaunchContext::RUNNER_WRAPPED,
                LAUNCH == LaunchContext::RUNNER_WRAPPED);
      const ReadinessResult REFUSED =
          vernier::bench::valgrind_tool::withAnalysis(RESULT, NO_ANALYSIS);
      if (LOST) {
        expectWarningKept(RESULT, REFUSED);
      } else {
        EXPECT_EQ(REFUSED.report.hint, NO_ANALYSIS.report.hint);
      }
    }
  }
}

/**
 * @test A window neither the process nor callgrind_control can switch is a caveat, not claimed;
 * with callgrind_control it is switched, and the caveat says what else the window needs. Under
 * bench run, which records the whole process, there is none.
 */
TEST(ValgrindRequestsAbsent, CallgrindClaimsNoWindow) {
  FakeToolDir dir;
  ASSERT_TRUE(dir.ok());
  ReadinessRequest request;
  request.scope = ReadinessScope::RUNTIME;
  ValgrindIdentity identity;
  identity.underValgrind = true;
  identity.executables = {"callgrind"};
  for (const bool CONTROL : {false, true}) {
    if (CONTROL) {
      dir.install("fake_helper.sh", "callgrind_control");
    }
    const ReadinessResult RESULT =
        vernier::bench::checkCallgrindRequestWithIdentity(request, dir.context(), identity);
    EXPECT_EQ(RESULT.cause, ReadinessCause::CAVEAT) << RESULT.report.message;
    EXPECT_NE(RESULT.report.message.find("--instr-atstart=no"), std::string::npos);
    EXPECT_EQ(RESULT.report.message.find("before the first window") != std::string::npos, CONTROL)
        << RESULT.report.message;
    request.analyze = true;
    const ReadinessResult REFUSED =
        vernier::bench::checkCallgrindRequestWithIdentity(request, dir.context(), identity);
    request.analyze = false;
    expectWarningKept(RESULT, REFUSED);
    for (const ReadinessResult& KEPT : {RESULT, REFUSED}) {
      const auto PLAN = std::dynamic_pointer_cast<const ValgrindPlan>(KEPT.plan);
      ASSERT_NE(PLAN, nullptr);
      EXPECT_EQ(PLAN->canToggle, CONTROL);
    }
  }
  request.launch = LaunchContext::RUNNER_WRAPPED;
  request.analyze = true;
  const ReadinessResult BY_RUNNER =
      vernier::bench::checkCallgrindRequestWithIdentity(request, dir.context(), identity);
  EXPECT_EQ(BY_RUNNER.cause, ReadinessCause::READY) << BY_RUNNER.report.message;
}
