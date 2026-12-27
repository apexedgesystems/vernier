/**
 * @file ValgrindRequestsAbsent_uTest.cpp
 * @brief The callgrind and helgrind backends in a build without valgrind's
 *        client requests: the doctor says what is lost, and callgrind does not
 *        claim a window it cannot switch.
 *
 * Compiles the real CallgrindRequests.cpp and HelgrindRequests.cpp into this
 * test with NVALGRIND (this target's definition), which is what a build
 * configured with -DVERNIER_USE_VALGRIND_REQUESTS=OFF compiles. libbench's
 * calls reach this program's definitions before its own.
 */

#include "src/bench/inc/ProfilerCallgrind.hpp"
#include "src/bench/inc/ProfilerHelgrind.hpp"
#include "src/bench/utst/ReadinessFixtures.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <string>

using vernier::bench::ReadinessCause;
using vernier::bench::ReadinessRequest;
using vernier::bench::ReadinessResult;
using vernier::bench::ReadinessScope;
using vernier::bench::test::FakeToolDir;
using vernier::bench::valgrind_tool::ValgrindIdentity;
using vernier::bench::valgrind_tool::ValgrindPlan;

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
  request.profileArgs = "drd";
  EXPECT_EQ(vernier::bench::checkHelgrindRequest(request, DIR.context()).cause,
            ReadinessCause::READY);
}

/** @test A window neither the process nor callgrind_control can switch is a caveat, not claimed */
TEST(ValgrindRequestsAbsent, CallgrindClaimsNoWindow) {
  const FakeToolDir DIR;
  ASSERT_TRUE(DIR.ok());
  ReadinessRequest request;
  request.scope = ReadinessScope::RUNTIME;
  ValgrindIdentity identity;
  identity.underValgrind = true;
  identity.executables = {"callgrind"};
  const ReadinessResult RESULT =
      vernier::bench::checkCallgrindRequestWithIdentity(request, DIR.context(), identity);
  EXPECT_EQ(RESULT.cause, ReadinessCause::CAVEAT) << RESULT.report.message;
  const auto PLAN = std::dynamic_pointer_cast<const ValgrindPlan>(RESULT.plan);
  ASSERT_NE(PLAN, nullptr);
  EXPECT_FALSE(PLAN->canToggle);
}
