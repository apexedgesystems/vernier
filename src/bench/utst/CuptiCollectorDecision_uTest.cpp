/**
 * @file CuptiCollectorDecision_uTest.cpp
 * @brief The CUPTI collector applies the shared decision before it registers:
 *        a setting that stands it down, or that is rejected, registers nothing
 *        (one value of each kind here; every spelling of the grammar is
 *        ProfilerEnv_uTest.cpp's to test). Each window attaches CUPTI first,
 *        registering the callbacks before it switches anything on, waits for
 *        the device's work (each device's, in a window over several) before
 *        its flush, and detaches it last
 *        (cuptiFinalize()); the constructor and the time between windows make
 *        no CUPTI call. And it checks what CUPTI and CUDA answer: a refusal
 *        leaves it unavailable with the reason, a refused attach or detach, or
 *        work CUDA did not finish, ends collection, and a window whose records
 *        are not known to be complete, or that could not make its caller's
 *        device current again, reports no launch and names the problem. Asked
 *        for the unified-memory counters, a window configures and reads what
 *        UnifiedMemoryProfile documents, and nothing without the request.
 *
 * Built against the counting stand-in in fake_cupti/ instead of CUPTI (first on
 * this target's include path), so it runs on any machine: it compiles the real
 * CuptiCollector.cu into this test, counts the CUPTI calls it makes and sets
 * what each call answers. Each test sets or clears the variables it depends on
 * and restores them, and starts from the stand-in's defaults.
 */

#include "src/bench/src/CuptiCollector.cu" // the real source, on the counting stand-in

#include "src/bench/utst/ScopedEnv.hpp"

#include <cuda_runtime.h> // the runtime stand-in in fake_cupti/
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using vernier::bench::CuptiCollector;
using vernier::bench::ReadinessCause;
using vernier::bench::ReadinessResult;
using vernier::bench::readinessResult;
using vernier::bench::profiler_env::CuptiDecision;
using vernier::bench::profiler_env::cuptiDecision;
using vernier::bench::test::ScopedEnv;

// start() has one overload, so a caller can take its address with auto; with a
// second one this does not compile either.
static_assert(std::is_same_v<decltype(&CuptiCollector::start), void (CuptiCollector::*)()>);

namespace {

/// One value the common grammar reads as true, one as false and one as
/// neither: these cases show that the collector acts on the decision before
/// it registers, and ProfilerEnv_uTest.cpp reads every spelling of each.
constexpr const char* TRUE_VALUE = "1";
constexpr const char* FALSE_VALUE = "0";
constexpr const char* INVALID_VALUE = "maybe";

/**
 * @brief Forgets what ended collection, or the unified-memory counters, in
 *        this process. CuptiCollector.cu keeps it for the process (its
 *        aggregator), so a test that ends collection would end it for every
 *        later test; each test starts as a new process does.
 */
void forgetEndsOfCollection() {
  vernier::bench::Aggregator& agg = vernier::bench::aggregator();
  const std::lock_guard<std::mutex> GUARD(agg.mtx);
  agg.collectionEnded.clear();
  agg.unifiedMemoryStuck.clear();
}

} // namespace

/** @brief No session, no override, and no registration counted yet. */
class CuptiCollectorDecision : public ::testing::Test {
protected:
  void SetUp() override {
    for (const char* name : {"VERNIER_DISABLE_CUPTI", "VERNIER_EXTERNAL_WRAP",
                             "NSYS_PROFILING_SESSION_ID", "NV_NSIGHT_INJECTION_PORT_BASE"}) {
      scrub_[count_++].emplace(name, nullptr);
    }
    fake_cupti::reset();
    forgetEndsOfCollection();
  }

  void TearDown() override {
    fake_cupti::reset();
    forgetEndsOfCollection();
  }

  /**
   * @brief Registrations made while building one collector for @p value and
   *        running its first window, or -1 when building it threw before any
   *        registration (-2 when after one).
   */
  static int registrationsFor(const char* value, bool forceDisabled = false) {
    const ScopedEnv SETTING("VERNIER_DISABLE_CUPTI", value);
    fake_cupti::calls() = {};
    try {
      CuptiCollector collector(forceDisabled);
      collector.start();
      collector.stop();
      return fake_cupti::calls().registrations;
    } catch (const std::invalid_argument&) {
      return fake_cupti::calls().registrations == 0 ? -1 : -2;
    }
  }

private:
  std::optional<ScopedEnv> scrub_[4];
  int count_ = 0;
};

/** @test A false value leaves it registering. */
TEST_F(CuptiCollectorDecision, AFalseValueKeepsItRegistering) {
  EXPECT_EQ(registrationsFor(FALSE_VALUE), 1) << "VERNIER_DISABLE_CUPTI='" << FALSE_VALUE << "'";
}

/** @test A true value stands it down before it registers. */
TEST_F(CuptiCollectorDecision, ATrueValueStandsItDownFirst) {
  EXPECT_EQ(registrationsFor(TRUE_VALUE), 0) << "VERNIER_DISABLE_CUPTI='" << TRUE_VALUE << "'";
}

/** @test Inside a session a false value does not keep it on: nothing registers. */
TEST_F(CuptiCollectorDecision, ASessionWinsOverFalse) {
  const ScopedEnv SESSION("NSYS_PROFILING_SESSION_ID", "1017521");
  EXPECT_EQ(registrationsFor(FALSE_VALUE), 0) << "VERNIER_DISABLE_CUPTI='" << FALSE_VALUE << "'";
}

/**
 * @test A value that is neither is a configuration error, raised before
 *       anything registers, in the words of its CONFIGURATION readiness report
 */
TEST_F(CuptiCollectorDecision, AnInvalidValueIsRejectedBeforeRegistering) {
  EXPECT_EQ(registrationsFor(INVALID_VALUE), -1)
      << "VERNIER_DISABLE_CUPTI='" << INVALID_VALUE << "' was not rejected before registering";
  const ScopedEnv SETTING("VERNIER_DISABLE_CUPTI", INVALID_VALUE);
  try {
    const CuptiCollector COLLECTOR;
    FAIL() << "an invalid value was accepted";
  } catch (const std::invalid_argument& e) {
    EXPECT_EQ(std::string(e.what()).rfind("configuration: VERNIER_DISABLE_CUPTI='" +
                                              std::string(INVALID_VALUE) +
                                              "' is not a boolean. Use 1, true, yes or on",
                                          0),
              0U)
        << e.what();
    const CuptiDecision DECISION = cuptiDecision();
    const ReadinessResult REPORT =
        readinessResult(ReadinessCause::CONFIGURATION, DECISION.error, DECISION.remedy);
    EXPECT_EQ(std::string(e.what()), REPORT.report.message + ". " + REPORT.report.hint);
  }
}

/** @test An invalid value is still rejected inside a session: the error is never silent. */
TEST_F(CuptiCollectorDecision, AnInvalidValueIsRejectedInsideASession) {
  const ScopedEnv SESSION("NV_NSIGHT_INJECTION_PORT_BASE", "49152");
  EXPECT_EQ(registrationsFor(INVALID_VALUE), -1);
}

/** @test An explicit forceDisabled wins without reading the setting: no error, no registration. */
TEST_F(CuptiCollectorDecision, ForceDisabledWinsWithoutReadingTheSetting) {
  EXPECT_EQ(registrationsFor(INVALID_VALUE, /*forceDisabled=*/true), 0);
  EXPECT_EQ(registrationsFor(nullptr, /*forceDisabled=*/true), 0);
}

/* ----------------------------- Collection Checked ----------------------------- */

namespace {

constexpr std::size_t LAUNCHES = 12;     ///< Kernel records one flush delivers
constexpr std::uint16_t REGISTERS = 16;  ///< Each record's registers per thread
constexpr std::int32_t STATIC_SMEM = 48; ///< Each record's static shared memory (bytes)

/** @brief Records a flush delivers: LAUNCHES kernels of REGISTERS and STATIC_SMEM each. */
void deliverLaunches() {
  fake_cupti::KernelRecordSpec launch;
  launch.registersPerThread = REGISTERS;
  launch.staticSharedMemory = STATIC_SMEM;
  fake_cupti::behaviour().kernelRecords.assign(LAUNCHES, launch);
}

/** @brief One start/stop window of @p collector. */
void window(CuptiCollector& collector) {
  collector.start();
  collector.stop();
}

} // namespace

/**
 * @test A window's records give its count, their registers' median and
 *       maximum, their static and dynamic shared memory's medians and the
 *       first record's name; nothing is reported missing. The five records
 *       differ in every field, and in each field the first, the last, the
 *       smallest and the largest value differ from the median, so a statistic
 *       taken from the wrong record or the wrong field does not pass
 */
TEST_F(CuptiCollectorDecision, CountsTheWindowsRecords) {
  // registers 32 16 255 16 8: median 16, maximum 255
  // static    2048 0 4096 1024 48: median 1024
  // dynamic   256 128 512 0 64: median 128
  fake_cupti::behaviour().kernelRecords = {{32, 2048, 256, "firstKernel"},
                                           {16, 0, 128, "secondKernel"},
                                           {255, 4096, 512, "thirdKernel"},
                                           {16, 1024, 0, "fourthKernel"},
                                           {8, 48, 64, "fifthKernel"}};
  CuptiCollector collector;
  window(collector);
  EXPECT_TRUE(collector.isAvailable());
  EXPECT_TRUE(collector.unavailableReason().empty()) << collector.unavailableReason();
  EXPECT_TRUE(collector.windowProblem().empty()) << collector.windowProblem();
  EXPECT_EQ(collector.stats().kernelLaunches, 5U);
  EXPECT_EQ(collector.stats().registersMedian, 16U);
  EXPECT_EQ(collector.stats().registersMax, 255U);
  EXPECT_EQ(collector.stats().staticSmemBytes, 1024U);
  EXPECT_EQ(collector.stats().dynamicSmemBytes, 128U);
  EXPECT_EQ(collector.stats().firstKernelName, "firstKernel");
}

/**
 * @test Each window names its own first record: a second window of the same
 *       collector, whose first record is another kernel's, names that one,
 *       and a record CUPTI gives no name is "?"
 */
TEST_F(CuptiCollectorDecision, EachWindowNamesItsOwnFirstKernel) {
  CuptiCollector collector;
  fake_cupti::behaviour().kernelRecords = {{32, 0, 0, "firstKernel"}, {32, 0, 0, "secondKernel"}};
  window(collector);
  EXPECT_EQ(collector.stats().firstKernelName, "firstKernel");
  fake_cupti::behaviour().kernelRecords = {{32, 0, 0, "secondKernel"}, {32, 0, 0, "firstKernel"}};
  window(collector);
  EXPECT_EQ(collector.stats().firstKernelName, "secondKernel");
  fake_cupti::behaviour().kernelRecords = {{32, 0, 0, nullptr}};
  window(collector);
  EXPECT_EQ(collector.stats().firstKernelName, "?");
}

/**
 * @test A refused registration leaves it unavailable, says why, switches
 *       nothing on and ends collection: a collector built after it (as the
 *       next GPU case builds one) is unavailable for the same reason and
 *       registers nothing. Nothing is detached: the CUPTI that refused may be
 *       another tool's
 */
TEST_F(CuptiCollectorDecision, ARefusedRegistrationIsStated) {
  const std::string REFUSED =
      "CUPTI refused the collector's activity callbacks (CUPTI_ERROR_UNKNOWN)";
  fake_cupti::behaviour().registerResult = CUPTI_ERROR_UNKNOWN;
  deliverLaunches();
  CuptiCollector collector;
  window(collector);
  EXPECT_FALSE(collector.isAvailable());
  EXPECT_EQ(collector.unavailableReason(), REFUSED);
  EXPECT_EQ(fake_cupti::calls().enables, 0);
  EXPECT_EQ(fake_cupti::calls().finalizes, 0) << "a refused attach detached CUPTI";
  EXPECT_EQ(collector.stats().kernelLaunches, 0U);
  EXPECT_TRUE(collector.windowProblem().empty()) << "a window it did not collect has no problem";

  fake_cupti::behaviour().registerResult = CUPTI_SUCCESS;
  CuptiCollector next;
  window(next);
  EXPECT_FALSE(next.isAvailable());
  EXPECT_EQ(next.unavailableReason(), REFUSED);
  EXPECT_EQ(fake_cupti::calls().registrations, 1) << "a collector built later registered";
  EXPECT_EQ(fake_cupti::calls().enables, 0);
}

/**
 * @test A result CUPTI has no name for is quoted by its number. CUPTI 13.1 has
 *       none for 50 (42 it names CUPTI_ERROR_CMP_DEVICE_NOT_SUPPORTED) and
 *       answers it with CUPTI_ERROR_INVALID_PARAMETER and the text "<unknown>",
 *       as the stand-in does: the collector goes by the answer, not the text
 */
TEST_F(CuptiCollectorDecision, AnUnnamedResultIsQuotedByNumber) {
  fake_cupti::behaviour().registerResult = 50;
  CuptiCollector collector;
  window(collector);
  EXPECT_EQ(collector.unavailableReason(),
            "CUPTI refused the collector's activity callbacks (CUPTI result 50)");
}

/**
 * @test A refused enable leaves it unavailable with the reason and detaches
 *       CUPTI again; the window and every later one collect nothing and
 *       switch nothing on
 */
TEST_F(CuptiCollectorDecision, ARefusedEnableIsStated) {
  fake_cupti::behaviour().enableResult = CUPTI_ERROR_NOT_COMPATIBLE;
  deliverLaunches();
  CuptiCollector collector;
  window(collector);
  EXPECT_FALSE(collector.isAvailable());
  EXPECT_EQ(collector.unavailableReason(),
            "CUPTI refused to record kernel activity (CUPTI_ERROR_NOT_COMPATIBLE)");
  EXPECT_EQ(collector.stats().kernelLaunches, 0U);
  EXPECT_EQ(fake_cupti::calls().flushes, 0) << "a window that never started flushes nothing";
  EXPECT_EQ(fake_cupti::calls().log,
            (std::vector<std::string>{"register", "enable 10", "finalize"}))
      << "the refused window left CUPTI attached";
  EXPECT_EQ(fake_cupti::calls().detachedCalls, 0);
  window(collector);
  EXPECT_EQ(fake_cupti::calls().enables, 1) << "an unavailable collector asks CUPTI nothing";
  EXPECT_EQ(collector.stats().kernelLaunches, 0U);
}

/**
 * @test A failed flush leaves the window without stats, though it delivered
 *       records, names the result, and ends collection with it as the reason
 *       (AFailedFlushLeavesCuptiAttached: the window does not detach)
 */
TEST_F(CuptiCollectorDecision, AFailedFlushEmptiesTheWindow) {
  deliverLaunches();
  fake_cupti::behaviour().flushResult = CUPTI_ERROR_UNKNOWN;
  CuptiCollector collector;
  window(collector);
  EXPECT_EQ(collector.stats().kernelLaunches, 0U);
  EXPECT_EQ(collector.stats().registersMedian, 0U);
  EXPECT_EQ(collector.windowProblem(),
            "CUPTI failed to flush its activity buffers (CUPTI_ERROR_UNKNOWN)");
  EXPECT_FALSE(collector.isAvailable());
  EXPECT_EQ(collector.unavailableReason(),
            "CUPTI failed to flush its activity buffers (CUPTI_ERROR_UNKNOWN)");
}

/**
 * @test After a flush that failed and kept its buffer back, nothing of that
 *       window reaches a later one: no detach or later flush has CUPTI hand
 *       the kept buffer over; collection ends and says why, the collector's
 *       next window collects nothing and asks CUPTI nothing, and a collector
 *       built after it (as the next GPU case builds one) is unavailable for
 *       the same reason and registers nothing
 */
TEST_F(CuptiCollectorDecision, AFailedFlushLeavesNothingStale) {
  const std::string FAILED = "CUPTI failed to flush its activity buffers (CUPTI_ERROR_UNKNOWN)";
  deliverLaunches();
  fake_cupti::behaviour().flushResult = CUPTI_ERROR_UNKNOWN;
  fake_cupti::behaviour().failedFlushHoldsItsBuffer = true;
  CuptiCollector collector;
  window(collector);
  EXPECT_EQ(collector.windowProblem(), FAILED);
  EXPECT_EQ(collector.stats().kernelLaunches, 0U);
  EXPECT_FALSE(collector.isAvailable());
  EXPECT_EQ(collector.unavailableReason(), FAILED);
  EXPECT_NE(fake_cupti::heldBuffer().buffer, nullptr)
      << "a call after the failed flush had CUPTI hand the kept buffer over";
  EXPECT_TRUE(fake_cupti::calls().walkEnds.empty())
      << "a buffer CUPTI handed over after the failed flush was read";

  // Each later window would have launches of its own, after the kept buffer.
  fake_cupti::behaviour().flushResult = CUPTI_SUCCESS;
  const fake_cupti::Calls BEFORE = fake_cupti::calls();
  window(collector);
  EXPECT_EQ(collector.stats().kernelLaunches, 0U) << "the window after the failed flush counted";
  EXPECT_TRUE(collector.windowProblem().empty()) << collector.windowProblem();
  EXPECT_EQ(fake_cupti::calls().enables, BEFORE.enables);
  EXPECT_EQ(fake_cupti::calls().flushes, BEFORE.flushes);

  CuptiCollector next;
  window(next);
  EXPECT_FALSE(next.isAvailable());
  EXPECT_EQ(next.unavailableReason(), FAILED);
  EXPECT_EQ(next.stats().kernelLaunches, 0U) << "a collector built later counted";
  EXPECT_EQ(fake_cupti::calls().registrations, BEFORE.registrations);
  EXPECT_EQ(fake_cupti::calls().enables, BEFORE.enables);
  EXPECT_EQ(fake_cupti::calls().flushes, BEFORE.flushes);
  EXPECT_EQ(fake_cupti::calls().detachedCalls, 0) << "a window after the end called CUPTI";
}

/**
 * @test A collector built before another one's failed flush ended collection
 *       still reads available, with no reason, as it last found out; its next
 *       start() checks the process's state before it calls CUPTI, so its
 *       window attaches nothing, switches nothing on, flushes nothing and
 *       counts nothing, and it then reads unavailable with the failure's
 *       reason
 */
TEST_F(CuptiCollectorDecision, ACollectorBuiltBeforeTheEndRefusesItsNextWindow) {
  const std::string FAILED = "CUPTI failed to flush its activity buffers (CUPTI_ERROR_UNKNOWN)";
  deliverLaunches();
  CuptiCollector earlier;
  CuptiCollector failing;
  fake_cupti::behaviour().flushResult = CUPTI_ERROR_UNKNOWN;
  window(failing);
  ASSERT_EQ(failing.unavailableReason(), FAILED);
  EXPECT_TRUE(earlier.isAvailable()) << "a collector's availability is what it last found out";
  EXPECT_TRUE(earlier.unavailableReason().empty()) << earlier.unavailableReason();

  fake_cupti::behaviour().flushResult = CUPTI_SUCCESS;
  const fake_cupti::Calls BEFORE = fake_cupti::calls();
  window(earlier);
  EXPECT_EQ(fake_cupti::calls().registrations, BEFORE.registrations)
      << "the earlier collector attached";
  EXPECT_EQ(fake_cupti::calls().enables, BEFORE.enables) << "the earlier collector switched on";
  EXPECT_EQ(fake_cupti::calls().flushes, BEFORE.flushes);
  EXPECT_EQ(earlier.stats().kernelLaunches, 0U) << "the earlier collector counted";
  EXPECT_FALSE(earlier.isAvailable());
  EXPECT_EQ(earlier.unavailableReason(), FAILED);
}

/** @test Dropped records leave the window without stats and are counted in the problem. */
TEST_F(CuptiCollectorDecision, DroppedRecordsEmptyTheWindow) {
  deliverLaunches();
  fake_cupti::behaviour().droppedPerFlush = 3;
  CuptiCollector collector;
  window(collector);
  EXPECT_EQ(collector.stats().kernelLaunches, 0U);
  EXPECT_EQ(collector.windowProblem(), "CUPTI dropped 3 activity records");

  fake_cupti::behaviour().droppedPerFlush = 1;
  window(collector);
  EXPECT_EQ(collector.windowProblem(), "CUPTI dropped 1 activity record");
  EXPECT_TRUE(collector.isAvailable());
}

/**
 * @test Records CUPTI dropped without a buffer to hand over, which reach no
 *       completion callback, still empty the window
 */
TEST_F(CuptiCollectorDecision, RecordsDroppedWithoutABufferCount) {
  deliverLaunches();
  fake_cupti::behaviour().droppedPerFlush = 2;
  fake_cupti::behaviour().dropsReachABuffer = false;
  CuptiCollector collector;
  window(collector);
  EXPECT_EQ(collector.stats().kernelLaunches, 0U);
  EXPECT_EQ(collector.windowProblem(), "CUPTI dropped 2 activity records");
}

/** @test A dropped-record count CUPTI cannot give leaves the window without stats. */
TEST_F(CuptiCollectorDecision, AnUncountedDropEmptiesTheWindow) {
  deliverLaunches();
  fake_cupti::behaviour().droppedCountResult = CUPTI_ERROR_UNKNOWN;
  CuptiCollector collector;
  window(collector);
  EXPECT_EQ(collector.stats().kernelLaunches, 0U);
  EXPECT_EQ(collector.windowProblem(),
            "CUPTI could not count its dropped records (CUPTI_ERROR_UNKNOWN)");
}

/** @test A window with no kernel record says so. */
TEST_F(CuptiCollectorDecision, AWindowWithoutARecordSaysSo) {
  CuptiCollector collector;
  window(collector);
  EXPECT_EQ(collector.stats().kernelLaunches, 0U);
  EXPECT_EQ(collector.windowProblem(), "CUPTI recorded no kernel launch");
  EXPECT_TRUE(collector.isAvailable());
}

/**
 * @test A refused disable keeps the window's stats, which were flushed first,
 *       and ends collection, for the collector and for one built after it (as
 *       the next GPU case builds one): records still on would reach their
 *       windows
 */
TEST_F(CuptiCollectorDecision, ARefusedDisableEndsCollection) {
  const std::string STUCK = "CUPTI did not stop recording kernel activity (CUPTI_ERROR_UNKNOWN)";
  deliverLaunches();
  fake_cupti::behaviour().disableResult = CUPTI_ERROR_UNKNOWN;
  CuptiCollector collector;
  window(collector);
  EXPECT_EQ(collector.stats().kernelLaunches, LAUNCHES);
  EXPECT_FALSE(collector.isAvailable());
  EXPECT_EQ(collector.unavailableReason(), STUCK);

  window(collector);
  EXPECT_EQ(collector.stats().kernelLaunches, 0U) << "the next window must not repeat the last";
  EXPECT_EQ(fake_cupti::calls().enables, 1);
  EXPECT_EQ(fake_cupti::calls().flushes, 1);

  CuptiCollector next;
  window(next);
  EXPECT_FALSE(next.isAvailable());
  EXPECT_EQ(next.unavailableReason(), STUCK);
  EXPECT_EQ(next.stats().kernelLaunches, 0U) << "a collector built later counted";
  EXPECT_EQ(fake_cupti::calls().registrations, 1) << "a collector built later registered";
  EXPECT_EQ(fake_cupti::calls().enables, 1);
  EXPECT_EQ(fake_cupti::calls().flushes, 1);
}

/** @test A window after one with a problem is judged on its own records. */
TEST_F(CuptiCollectorDecision, AWindowAfterAProblemCountsAgain) {
  deliverLaunches();
  fake_cupti::behaviour().droppedPerFlush = 3;
  CuptiCollector collector;
  window(collector);
  ASSERT_FALSE(collector.windowProblem().empty());

  fake_cupti::behaviour().droppedPerFlush = 0;
  window(collector);
  EXPECT_TRUE(collector.windowProblem().empty()) << collector.windowProblem();
  EXPECT_EQ(collector.stats().kernelLaunches, LAUNCHES);
}

/** @test reset() clears the last window's stats and problem. */
TEST_F(CuptiCollectorDecision, ResetClearsTheWindow) {
  CuptiCollector collector;
  window(collector);
  ASSERT_FALSE(collector.windowProblem().empty());
  collector.reset();
  EXPECT_TRUE(collector.windowProblem().empty()) << collector.windowProblem();

  deliverLaunches();
  window(collector);
  ASSERT_EQ(collector.stats().kernelLaunches, LAUNCHES);
  collector.reset();
  EXPECT_EQ(collector.stats().kernelLaunches, 0U);
}

/** @test A collector that stood down says so, whichever way it was asked to. */
TEST_F(CuptiCollectorDecision, AStoodDownCollectorSaysWhy) {
  const std::string STOOD_DOWN =
      "the collector stood down (an Nsight session, VERNIER_DISABLE_CUPTI or its caller)";
  EXPECT_EQ(CuptiCollector(true).unavailableReason(), STOOD_DOWN);
  const ScopedEnv SETTING("VERNIER_DISABLE_CUPTI", "1");
  EXPECT_EQ(CuptiCollector(false).unavailableReason(), STOOD_DOWN);
}

/* ----------------------------- Attach and Detach ----------------------------- */

/**
 * @test Each window attaches CUPTI before it switches anything on and detaches
 *       it last: a window's calls are the registration, the CONCURRENT_KERNEL
 *       records on (no other kind, no configuration), the wait for the
 *       device's work, the flush, the records off and the detach; the
 *       collector's second window makes the same calls again, and no CUPTI
 *       call, the constructor's included, falls outside the two windows
 */
TEST_F(CuptiCollectorDecision, EachWindowAttachesFirstAndDetachesLast) {
  const std::vector<std::string> ONE_WINDOW{"register", "enable 10",  "synchronize",
                                            "flush",    "disable 10", "finalize"};
  deliverLaunches();
  CuptiCollector collector;
  window(collector);
  EXPECT_EQ(fake_cupti::calls().log, ONE_WINDOW);
  window(collector);
  std::vector<std::string> twoWindows = ONE_WINDOW;
  twoWindows.insert(twoWindows.end(), ONE_WINDOW.begin(), ONE_WINDOW.end());
  EXPECT_EQ(fake_cupti::calls().log, twoWindows);
  EXPECT_EQ(fake_cupti::calls().registrations, 2);
  EXPECT_EQ(fake_cupti::calls().finalizes, 2);
  EXPECT_EQ(fake_cupti::calls().detachedCalls, 0) << "a CUPTI call outside a window";
  EXPECT_TRUE(collector.isAvailable());
}

/**
 * @test A refused detach keeps the window's stats, read before it, and ends
 *       collection, quoting the result by its number: a CUPTI call after the
 *       detach, cuptiGetResultString() included, would attach CUPTI again. The
 *       collector's next window and a collector built after it (as the next
 *       GPU case builds one) make no CUPTI call
 */
TEST_F(CuptiCollectorDecision, ARefusedDetachEndsCollection) {
  const std::string NOT_DETACHED = "CUPTI did not detach (CUPTI result 999)";
  deliverLaunches();
  fake_cupti::behaviour().finalizeResult = CUPTI_ERROR_UNKNOWN;
  CuptiCollector collector;
  window(collector);
  EXPECT_EQ(collector.stats().kernelLaunches, LAUNCHES);
  EXPECT_TRUE(collector.windowProblem().empty()) << collector.windowProblem();
  EXPECT_FALSE(collector.isAvailable());
  EXPECT_EQ(collector.unavailableReason(), NOT_DETACHED);
  ASSERT_FALSE(fake_cupti::calls().log.empty());
  EXPECT_EQ(fake_cupti::calls().log.back(), "finalize");

  const fake_cupti::Calls BEFORE = fake_cupti::calls();
  window(collector);
  CuptiCollector next;
  window(next);
  EXPECT_FALSE(next.isAvailable());
  EXPECT_EQ(next.unavailableReason(), NOT_DETACHED);
  EXPECT_EQ(next.stats().kernelLaunches, 0U) << "a collector built later counted";
  EXPECT_EQ(fake_cupti::calls().log, BEFORE.log)
      << "a window after the refused detach called CUPTI";
}

/**
 * @test A window whose flush fails does not detach CUPTI, which asks for the
 *       flush first: the window stops with CUPTI attached and nothing switched
 *       on. The flush's failure is the reason, for the collector and for one
 *       built after it, which attaches nothing
 */
TEST_F(CuptiCollectorDecision, AFailedFlushLeavesCuptiAttached) {
  const std::string FAILED = "CUPTI failed to flush its activity buffers (CUPTI_ERROR_UNKNOWN)";
  deliverLaunches();
  fake_cupti::behaviour().flushResult = CUPTI_ERROR_UNKNOWN;
  CuptiCollector collector;
  window(collector);
  EXPECT_EQ(fake_cupti::calls().finalizes, 0) << "the window detached after its failed flush";
  EXPECT_EQ(
      fake_cupti::calls().log,
      (std::vector<std::string>{"register", "enable 10", "synchronize", "flush", "disable 10"}));
  EXPECT_EQ(collector.unavailableReason(), FAILED);
  CuptiCollector next;
  window(next);
  EXPECT_EQ(next.unavailableReason(), FAILED);
  EXPECT_EQ(fake_cupti::calls().registrations, 1) << "a collector built later attached";
}

/**
 * @test After a flush that succeeded, a window that ended collection still
 *       detaches: one whose kernel records did not switch off detaches, and
 *       when CUPTI refuses that detach the first reason, the disable's, stays
 *       the reason for the collector and for one built after it
 */
TEST_F(CuptiCollectorDecision, TheFirstEndOfCollectionStaysItsReason) {
  const std::string STUCK = "CUPTI did not stop recording kernel activity (CUPTI_ERROR_UNKNOWN)";
  deliverLaunches();
  fake_cupti::behaviour().disableResult = CUPTI_ERROR_UNKNOWN;
  fake_cupti::behaviour().finalizeResult = CUPTI_ERROR_UNKNOWN;
  CuptiCollector collector;
  window(collector);
  EXPECT_EQ(fake_cupti::calls().finalizes, 1);
  EXPECT_EQ(collector.unavailableReason(), STUCK);
  CuptiCollector next;
  window(next);
  EXPECT_EQ(next.unavailableReason(), STUCK);
}

/* ----------------------------- Device Work Before the Detach ----------------------------- */

namespace {

/// What a window reports, and ends collection with, when its synchronize fails.
constexpr const char* UNFINISHED =
    "CUDA did not finish the window's work (cudaErrorIllegalAddress)";

} // namespace

/**
 * @test A synchronize that fails leaves the window without stats and names
 *       CUDA's error; the collector reads that error, so no later CUDA call
 *       reports it as its own, switches the window's kind off and flushes,
 *       and ends collection: records of work CUDA did not finish could reach
 *       a later window. It does not detach, since CUPTI asks for the work to
 *       finish first; no later window of the process attaches. The failure
 *       stays the first reason when the flush then fails as well
 */
TEST_F(CuptiCollectorDecision, ASynchronizeThatFailsEndsCollectionAndLeavesCuptiAttached) {
  deliverLaunches();
  fake_cupti::behaviour().synchronizeResult = cudaErrorIllegalAddress;
  CuptiCollector collector;
  window(collector);
  EXPECT_EQ(fake_cupti::calls().log,
            (std::vector<std::string>{"register", "enable 10", "synchronize", "last error", "flush",
                                      "disable 10"}));
  EXPECT_EQ(fake_cupti::waitingCudaError(), cudaSuccess)
      << "the synchronize's error was left waiting for a later CUDA call";
  EXPECT_EQ(collector.windowProblem(), UNFINISHED);
  EXPECT_EQ(collector.stats().kernelLaunches, 0U);
  EXPECT_FALSE(collector.isAvailable());
  EXPECT_EQ(collector.unavailableReason(), UNFINISHED);

  const fake_cupti::Calls BEFORE = fake_cupti::calls();
  CuptiCollector next;
  window(next);
  EXPECT_FALSE(next.isAvailable());
  EXPECT_EQ(next.unavailableReason(), UNFINISHED);
  EXPECT_EQ(fake_cupti::calls().log, BEFORE.log) << "a window after the failed synchronize ran";

  fake_cupti::reset();
  forgetEndsOfCollection();
  deliverLaunches();
  fake_cupti::behaviour().synchronizeResult = cudaErrorIllegalAddress;
  fake_cupti::behaviour().flushResult = CUPTI_ERROR_UNKNOWN;
  CuptiCollector failing;
  window(failing);
  EXPECT_EQ(failing.windowProblem(), UNFINISHED);
  EXPECT_EQ(failing.unavailableReason(), UNFINISHED);
}

/**
 * @test A window over two devices waits for each one's work before its flush,
 *       device 0 then device 1, each made current for its wait, and makes the
 *       caller's device current again before the flush and the detach. The
 *       caller's device here is 1, so a wait for the current device's work
 *       alone does not pass
 */
TEST_F(CuptiCollectorDecision, AWindowOverTwoDevicesWaitsForEachBeforeItsFlush) {
  deliverLaunches();
  fake_cupti::currentDevice() = 1;
  CuptiCollector collector;
  collector.startOverDevices(2);
  collector.stop();
  EXPECT_EQ(
      fake_cupti::calls().log,
      (std::vector<std::string>{"register", "enable 10", "device 0", "synchronize", "device 1",
                                "synchronize", "device 1", "flush", "disable 10", "finalize"}));
  EXPECT_EQ(fake_cupti::currentDevice(), 1) << "the caller's device is not current again";
  EXPECT_TRUE(collector.isAvailable()) << collector.unavailableReason();
  EXPECT_EQ(collector.stats().kernelLaunches, LAUNCHES);
}

namespace {

/** @brief A wait over two devices that cannot be completed, and what the window says. */
struct FailedWait {
  const char* what;               ///< The failure, for the test's messages
  int failingDevice;              ///< The device whose switch or synchronize fails; -1, each
  int getDeviceResult;            ///< cudaGetDevice
  int setDeviceResult;            ///< cudaSetDevice, to the failing device
  int synchronizeResult;          ///< cudaDeviceSynchronize, on the failing device
  std::vector<std::string> waits; ///< The calls between "enable 10" and "flush"
  const char* reason;             ///< windowProblem() and unavailableReason()
};

} // namespace

/**
 * @test A window over two devices whose wait cannot be completed (each
 *       device's work not finished, device 1 not made current, the current
 *       device not named) ends as a window whose work CUDA did not finish:
 *       each error is read back, the devices after a failure are still waited
 *       for, the caller's device is current again, the window flushes, has no
 *       stats, names the first failure, ends collection and does not detach
 */
TEST_F(CuptiCollectorDecision, AWaitThatFailsOnADeviceEndsCollectionWithoutTheDetach) {
  const std::vector<FailedWait> CASES = {
      {"each device's work not finished",
       -1,
       cudaSuccess,
       cudaSuccess,
       cudaErrorIllegalAddress,
       {"device 0", "synchronize", "last error", "device 1", "synchronize", "last error",
        "device 0"},
       "CUDA did not finish the window's work on device 0 (cudaErrorIllegalAddress)"},
      {"device 1 not made current",
       1,
       cudaSuccess,
       cudaErrorDevicesUnavailable,
       cudaSuccess,
       {"device 0", "synchronize", "device 1", "last error", "device 0"},
       "CUDA could not wait for the window's work on device 1 (cudaErrorDevicesUnavailable)"},
      {"the current device not named",
       -1,
       cudaErrorDevicesUnavailable,
       cudaSuccess,
       cudaSuccess,
       {"last error"},
       "CUDA could not wait for the window's work (cudaErrorDevicesUnavailable)"},
  };
  for (const FailedWait& c : CASES) {
    SCOPED_TRACE(c.what);
    fake_cupti::reset();
    forgetEndsOfCollection();
    deliverLaunches();
    fake_cupti::behaviour().failingDevice = c.failingDevice;
    fake_cupti::behaviour().getDeviceResult = c.getDeviceResult;
    fake_cupti::behaviour().setDeviceResult = c.setDeviceResult;
    fake_cupti::behaviour().synchronizeResult = c.synchronizeResult;
    CuptiCollector collector;
    collector.startOverDevices(2);
    collector.stop();
    std::vector<std::string> expected = {"register", "enable 10"};
    expected.insert(expected.end(), c.waits.begin(), c.waits.end());
    expected.insert(expected.end(), {"flush", "disable 10"});
    EXPECT_EQ(fake_cupti::calls().log, expected);
    EXPECT_EQ(fake_cupti::waitingCudaError(), cudaSuccess) << "an error was left waiting";
    EXPECT_EQ(fake_cupti::currentDevice(), 0) << "the caller's device is not current again";
    EXPECT_EQ(collector.windowProblem(), c.reason);
    EXPECT_EQ(collector.stats().kernelLaunches, 0U);
    EXPECT_FALSE(collector.isAvailable());
    EXPECT_EQ(collector.unavailableReason(), c.reason);
    EXPECT_EQ(CuptiCollector().unavailableReason(), c.reason) << "collection did not end";
  }
}

/* ----------------------------- Record Walk ----------------------------- */

namespace {

/// What a window reports when a walk of its records ends in CUPTI_ERROR_INVALID_KIND.
constexpr const char* INVALID_KIND_PROBLEM =
    "CUPTI could not read all of its activity records (CUPTI_ERROR_INVALID_KIND)";

/** @brief A buffer's walk hands over @p readable records, then answers CUPTI_ERROR_INVALID_KIND. */
void failWalkAfter(std::size_t readable) {
  fake_cupti::behaviour().readableRecords = readable;
  fake_cupti::behaviour().nextRecordResult = CUPTI_ERROR_INVALID_KIND;
}

} // namespace

/**
 * @test Control: a walk CUPTI ends at the buffer's end
 *       (CUPTI_ERROR_MAX_LIMIT_REACHED) has read every record, and the window
 *       counts them all
 */
TEST_F(CuptiCollectorDecision, AWalkToTheBuffersEndCountsEveryRecord) {
  deliverLaunches();
  CuptiCollector collector;
  window(collector);
  EXPECT_EQ(fake_cupti::calls().walkEnds, std::vector<CUptiResult>{CUPTI_ERROR_MAX_LIMIT_REACHED});
  EXPECT_TRUE(collector.windowProblem().empty()) << collector.windowProblem();
  EXPECT_EQ(collector.stats().kernelLaunches, LAUNCHES);
  EXPECT_EQ(collector.stats().registersMedian, REGISTERS);
}

/**
 * @test A walk that fails after a valid record leaves the window without stats,
 *       so nothing of the record read before the failure is published (the
 *       harness leaves the cupti* cells of a window without launches empty),
 *       and names CUPTI's answer; the collector stays available
 */
TEST_F(CuptiCollectorDecision, AWalkThatFailsAfterARecordEmptiesTheWindow) {
  deliverLaunches();
  failWalkAfter(1);
  CuptiCollector collector;
  window(collector);
  ASSERT_EQ(fake_cupti::calls().walkEnds, std::vector<CUptiResult>{CUPTI_ERROR_INVALID_KIND});
  EXPECT_EQ(collector.windowProblem(), INVALID_KIND_PROBLEM);
  EXPECT_EQ(collector.stats().kernelLaunches, 0U);
  EXPECT_EQ(collector.stats().registersMedian, 0U);
  EXPECT_EQ(collector.stats().registersMax, 0U);
  EXPECT_EQ(collector.stats().staticSmemBytes, 0U);
  EXPECT_EQ(collector.stats().dynamicSmemBytes, 0U);
  EXPECT_TRUE(collector.stats().firstKernelName.empty()) << collector.stats().firstKernelName;
  EXPECT_TRUE(collector.isAvailable()) << "a window that failed is not a collector that cannot";
  EXPECT_TRUE(collector.unavailableReason().empty()) << collector.unavailableReason();
}

/** @test A walk that fails at its first record says so, not that the window had no launch. */
TEST_F(CuptiCollectorDecision, AWalkThatFailsAtTheFirstRecordSaysSo) {
  deliverLaunches();
  failWalkAfter(0);
  CuptiCollector collector;
  window(collector);
  EXPECT_EQ(collector.windowProblem(), INVALID_KIND_PROBLEM);
  EXPECT_EQ(collector.stats().kernelLaunches, 0U);
}

/**
 * @test Control: a window after one whose walk failed is judged on its own
 *       records; the failure ended that window, not collection
 */
TEST_F(CuptiCollectorDecision, AWindowAfterAFailedWalkCountsAgain) {
  deliverLaunches();
  failWalkAfter(1);
  CuptiCollector collector;
  window(collector);
  ASSERT_EQ(fake_cupti::calls().walkEnds, std::vector<CUptiResult>{CUPTI_ERROR_INVALID_KIND});

  fake_cupti::behaviour().nextRecordResult = CUPTI_SUCCESS;
  window(collector);
  EXPECT_TRUE(collector.windowProblem().empty()) << collector.windowProblem();
  EXPECT_EQ(collector.stats().kernelLaunches, LAUNCHES);
  EXPECT_TRUE(collector.isAvailable());
  EXPECT_EQ(fake_cupti::calls().enables, 2) << "the second window switches kernel records on again";
}

/* ----------------------------- Unified-Memory Counters ----------------------------- */

namespace {

using vernier::bench::UnifiedMemoryProfile;

/// The CPU fault records' value: the faulting instruction's address, never a count.
constexpr std::uint64_t FAULTING_PC = 0x7f00deadbeefULL;

/**
 * @brief Records a flush delivers after the kernel records: two host-to-device
 *        transfers (4096 and 61440 bytes, 2592 and 7424 ns), one device-to-host
 *        (8192 bytes, 1280 ns), three GPU fault records of 12, 4 and 1 fault
 *        groups, five CPU faults and two thrashing records.
 */
void deliverUnifiedMemory() {
  using fake_cupti::unifiedMemoryRecord;
  fake_cupti::behaviour().unifiedMemoryRecords = {
      unifiedMemoryRecord(CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_BYTES_TRANSFER_HTOD, 4096,
                          1000, 3592),
      unifiedMemoryRecord(CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_BYTES_TRANSFER_HTOD, 61440,
                          3592, 11016),
      unifiedMemoryRecord(CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_BYTES_TRANSFER_DTOH, 8192,
                          20000, 21280),
      unifiedMemoryRecord(CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_GPU_PAGE_FAULT, 12, 500, 900),
      unifiedMemoryRecord(CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_GPU_PAGE_FAULT, 4, 950, 990),
      unifiedMemoryRecord(CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_GPU_PAGE_FAULT, 1, 995, 999),
      unifiedMemoryRecord(CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_CPU_PAGE_FAULT_COUNT,
                          FAULTING_PC, 19000),
      unifiedMemoryRecord(CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_CPU_PAGE_FAULT_COUNT,
                          FAULTING_PC, 19100),
      unifiedMemoryRecord(CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_CPU_PAGE_FAULT_COUNT,
                          FAULTING_PC, 19200),
      unifiedMemoryRecord(CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_CPU_PAGE_FAULT_COUNT,
                          FAULTING_PC, 19300),
      unifiedMemoryRecord(CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_CPU_PAGE_FAULT_COUNT,
                          FAULTING_PC, 19400),
      unifiedMemoryRecord(CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_THRASHING, 65536, 30000),
      unifiedMemoryRecord(CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_THRASHING, 65536, 31000),
  };
}

/** @brief A collector asked for the unified-memory counters. */
struct AskingCollector {
  CuptiCollector collector;
  AskingCollector() { collector.collectUnifiedMemory(true); }
};

} // namespace

/**
 * @test Asked for the counters, a window configures the five kinds it reads
 *       (each enabled), switches their kind on after the kernel records, and
 *       at stop flushes before it switches either kind off: switched off
 *       first, the unified-memory kind loses the window's device-side records
 */
TEST_F(CuptiCollectorDecision, ARequestConfiguresTheFiveCountersThenFlushesFirst) {
  AskingCollector asking;
  window(asking.collector);
  ASSERT_EQ(fake_cupti::calls().configures, 1);
  const std::vector<CUpti_ActivityUnifiedMemoryCounterConfig>& CONFIG =
      fake_cupti::calls().configuration;
  ASSERT_EQ(CONFIG.size(), 5U);
  const CUpti_ActivityUnifiedMemoryCounterKind KINDS[] = {
      CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_BYTES_TRANSFER_HTOD,
      CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_BYTES_TRANSFER_DTOH,
      CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_CPU_PAGE_FAULT_COUNT,
      CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_GPU_PAGE_FAULT,
      CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_THRASHING};
  for (std::size_t i = 0; i < CONFIG.size(); ++i) {
    EXPECT_EQ(CONFIG[i].kind, KINDS[i]) << "configuration entry " << i;
    EXPECT_EQ(CONFIG[i].enable, 1U) << "configuration entry " << i;
    EXPECT_EQ(CONFIG[i].scope, CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_SCOPE_PROCESS_SINGLE_DEVICE);
  }
  EXPECT_EQ(
      fake_cupti::calls().log,
      (std::vector<std::string>{"register", "enable 10", "configure", "enable 25", "synchronize",
                                "flush", "disable 10", "disable 25", "finalize"}));
  EXPECT_TRUE(asking.collector.unifiedMemoryRefusal().empty())
      << asking.collector.unifiedMemoryRefusal();
}

/**
 * @test Each record adds to its field: the GPU fault groups and the CPU faults
 *       (one each, whatever their value) to pageFaults; each transfer to its
 *       direction's count and bytes, and its end minus start to the time; each
 *       thrashing record to thrashingEvents. The kernel records beside them
 *       keep their stats
 */
TEST_F(CuptiCollectorDecision, EachUnifiedMemoryRecordAddsToItsField) {
  deliverLaunches();
  deliverUnifiedMemory();
  AskingCollector asking;
  window(asking.collector);
  ASSERT_TRUE(asking.collector.windowProblem().empty()) << asking.collector.windowProblem();
  ASSERT_TRUE(asking.collector.unifiedMemory().has_value());
  const UnifiedMemoryProfile& UM = *asking.collector.unifiedMemory();
  EXPECT_EQ(UM.pageFaults, 17U + 5U);
  EXPECT_EQ(UM.h2dMigrations, 2U);
  EXPECT_EQ(UM.h2dBytes, 65536U);
  EXPECT_EQ(UM.d2hMigrations, 1U);
  EXPECT_EQ(UM.d2hBytes, 8192U);
  EXPECT_DOUBLE_EQ(UM.migrationTimeUs, (2592.0 + 7424.0 + 1280.0) / 1000.0);
  EXPECT_EQ(UM.thrashingEvents, 2U);
  EXPECT_EQ(asking.collector.stats().kernelLaunches, LAUNCHES);
  EXPECT_EQ(asking.collector.stats().registersMedian, REGISTERS);
}

/**
 * @test Records of kinds the counters do not read (configured elsewhere in the
 *       process: CUPTI keeps a kind's configuration) add nothing
 */
TEST_F(CuptiCollectorDecision, RecordsOfOtherKindsAddNothing) {
  deliverLaunches();
  using fake_cupti::unifiedMemoryRecord;
  fake_cupti::behaviour().unifiedMemoryRecords = {
      unifiedMemoryRecord(CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_THROTTLING, 0, 100, 700),
      unifiedMemoryRecord(CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_REMOTE_MAP, 4096, 800),
      unifiedMemoryRecord(CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_BYTES_TRANSFER_DTOD, 4096, 900,
                          950)};
  AskingCollector asking;
  window(asking.collector);
  ASSERT_TRUE(asking.collector.unifiedMemory().has_value());
  const UnifiedMemoryProfile& UM = *asking.collector.unifiedMemory();
  EXPECT_EQ(UM.pageFaults + UM.h2dMigrations + UM.d2hMigrations + UM.thrashingEvents, 0U);
  EXPECT_EQ(UM.h2dBytes + UM.d2hBytes, 0U);
  EXPECT_DOUBLE_EQ(UM.migrationTimeUs, 0.0);
}

/** @test A window that records the counters and gets no record observes zeros. */
TEST_F(CuptiCollectorDecision, AWindowWithoutUnifiedMemoryRecordsObservesZeros) {
  deliverLaunches();
  AskingCollector asking;
  window(asking.collector);
  ASSERT_TRUE(asking.collector.unifiedMemory().has_value());
  EXPECT_EQ(asking.collector.unifiedMemory()->pageFaults, 0U);
  EXPECT_EQ(asking.collector.unifiedMemory()->h2dMigrations, 0U);
  EXPECT_EQ(asking.collector.stats().kernelLaunches, LAUNCHES);
}

/**
 * @test A window without a kernel launch says so and keeps its counters: they
 *       need complete records, not a launch
 */
TEST_F(CuptiCollectorDecision, AWindowWithoutALaunchKeepsItsCounters) {
  deliverUnifiedMemory();
  AskingCollector asking;
  window(asking.collector);
  EXPECT_EQ(asking.collector.windowProblem(), "CUPTI recorded no kernel launch");
  EXPECT_EQ(asking.collector.stats().kernelLaunches, 0U);
  ASSERT_TRUE(asking.collector.unifiedMemory().has_value());
  EXPECT_EQ(asking.collector.unifiedMemory()->h2dMigrations, 2U);
}

/**
 * @test A refused configuration leaves the window without counters and says so
 *       in CUPTI's words; the kind is never switched on, the kernel records are
 *       collected, and the next window asks again
 */
TEST_F(CuptiCollectorDecision, ARefusedConfigurationIsStated) {
  deliverLaunches();
  deliverUnifiedMemory();
  fake_cupti::behaviour().configureResult = CUPTI_ERROR_UM_PROFILING_NOT_SUPPORTED;
  AskingCollector asking;
  window(asking.collector);
  EXPECT_FALSE(asking.collector.unifiedMemory().has_value());
  EXPECT_EQ(asking.collector.unifiedMemoryRefusal(),
            "CUPTI refused to configure the unified-memory counters "
            "(CUPTI_ERROR_UM_PROFILING_NOT_SUPPORTED)");
  EXPECT_EQ(fake_cupti::calls().enabled,
            std::vector<CUpti_ActivityKind>{CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL});
  EXPECT_EQ(fake_cupti::calls().disabled,
            std::vector<CUpti_ActivityKind>{CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL});
  EXPECT_EQ(asking.collector.stats().kernelLaunches, LAUNCHES);
  EXPECT_TRUE(asking.collector.isAvailable());
  EXPECT_TRUE(asking.collector.windowProblem().empty()) << asking.collector.windowProblem();
  window(asking.collector);
  EXPECT_EQ(fake_cupti::calls().configures, 2) << "each window asks again";
  EXPECT_FALSE(asking.collector.unifiedMemoryRefusal().empty());
}

/**
 * @test A refused kind leaves the window without counters, though records
 *       reach the buffer, and says so in CUPTI's words; it is not switched off
 *       at stop, and the kernel records are collected
 */
TEST_F(CuptiCollectorDecision, ARefusedKindIsStated) {
  deliverLaunches();
  deliverUnifiedMemory();
  fake_cupti::behaviour().unifiedMemoryEnableResult = CUPTI_ERROR_NOT_READY;
  AskingCollector asking;
  window(asking.collector);
  EXPECT_FALSE(asking.collector.unifiedMemory().has_value());
  EXPECT_EQ(asking.collector.unifiedMemoryRefusal(),
            "CUPTI refused to record unified-memory counter activity (CUPTI_ERROR_NOT_READY)");
  EXPECT_EQ(fake_cupti::calls().disabled,
            std::vector<CUpti_ActivityKind>{CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL});
  EXPECT_EQ(asking.collector.stats().kernelLaunches, LAUNCHES);
  EXPECT_TRUE(asking.collector.isAvailable());
}

/**
 * @test A kind CUPTI does not switch off keeps that window's counters, which
 *       were flushed first; no later window, of the collector or of one built
 *       after it (as the next GPU case builds one), switches it on or reads
 *       its records, each says why, and kernel windows go on
 */
TEST_F(CuptiCollectorDecision, AKindThatStaysOnEndsTheCounters) {
  const std::string STUCK =
      "CUPTI did not stop recording unified-memory counter activity (CUPTI_ERROR_UNKNOWN)";
  deliverLaunches();
  deliverUnifiedMemory();
  fake_cupti::behaviour().unifiedMemoryDisableResult = CUPTI_ERROR_UNKNOWN;
  AskingCollector asking;
  window(asking.collector);
  ASSERT_TRUE(asking.collector.unifiedMemory().has_value());
  EXPECT_EQ(asking.collector.unifiedMemory()->h2dMigrations, 2U);

  window(asking.collector);
  EXPECT_EQ(fake_cupti::calls().configures, 1) << "a later window configured the counters again";
  EXPECT_FALSE(asking.collector.unifiedMemory().has_value())
      << "a later window read the records of a kind it did not switch on";
  EXPECT_EQ(asking.collector.unifiedMemoryRefusal(), STUCK);
  EXPECT_EQ(asking.collector.stats().kernelLaunches, LAUNCHES);
  EXPECT_TRUE(asking.collector.isAvailable());

  AskingCollector next;
  window(next.collector);
  EXPECT_EQ(fake_cupti::calls().configures, 1)
      << "a collector built later configured the counters again";
  EXPECT_FALSE(next.collector.unifiedMemory().has_value())
      << "a collector built later read the records of a kind it did not switch on";
  EXPECT_EQ(next.collector.unifiedMemoryRefusal(), STUCK);
  EXPECT_EQ(next.collector.stats().kernelLaunches, LAUNCHES);
  EXPECT_TRUE(next.collector.isAvailable());
}

/**
 * @test A transfer that ends before it starts leaves the window without
 *       counters and kernel stats, and says so: its time would wrap
 */
TEST_F(CuptiCollectorDecision, ATransferEndingBeforeItStartsLeavesNoCounters) {
  deliverLaunches();
  fake_cupti::behaviour().unifiedMemoryRecords = {fake_cupti::unifiedMemoryRecord(
      CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_BYTES_TRANSFER_HTOD, 4096, 5000, 4000)};
  AskingCollector asking;
  window(asking.collector);
  EXPECT_EQ(asking.collector.windowProblem(),
            "CUPTI recorded 1 unified-memory transfer that ends before it starts");
  EXPECT_FALSE(asking.collector.unifiedMemory().has_value());
  EXPECT_EQ(asking.collector.stats().kernelLaunches, 0U);
}

/** @test A window that was not asked for the counters reads none of their records. */
TEST_F(CuptiCollectorDecision, AWindowNotAskedReadsNoUnifiedMemoryRecord) {
  deliverLaunches();
  deliverUnifiedMemory();
  CuptiCollector collector;
  window(collector);
  EXPECT_FALSE(collector.unifiedMemory().has_value());
  EXPECT_TRUE(collector.unifiedMemoryRefusal().empty()) << collector.unifiedMemoryRefusal();
  EXPECT_EQ(fake_cupti::calls().configures, 0);
  EXPECT_EQ(collector.stats().kernelLaunches, LAUNCHES);
}

/** @test The request can be withdrawn: the next window configures and switches on nothing. */
TEST_F(CuptiCollectorDecision, AWithdrawnRequestRecordsNoCounters) {
  deliverLaunches();
  deliverUnifiedMemory();
  AskingCollector asking;
  window(asking.collector);
  ASSERT_TRUE(asking.collector.unifiedMemory().has_value());
  asking.collector.collectUnifiedMemory(false);
  fake_cupti::calls() = {};
  window(asking.collector);
  EXPECT_FALSE(asking.collector.unifiedMemory().has_value());
  EXPECT_EQ(fake_cupti::calls().configures, 0);
  EXPECT_EQ(fake_cupti::calls().enabled,
            std::vector<CUpti_ActivityKind>{CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL});
}

/**
 * @test A window asked for the counters alone switches no kernel kind on or
 *       off, counts none of the kernel records CUPTI delivers, and keeps its
 *       counters without saying it had no launch; the collector's next window
 *       asked for kernel records switches them on and counts them again
 */
TEST_F(CuptiCollectorDecision, ACountersOnlyWindowSwitchesOnNoKernelKind) {
  deliverLaunches();
  deliverUnifiedMemory();
  AskingCollector asking;
  asking.collector.collectKernelRecords(false);
  window(asking.collector);
  EXPECT_EQ(fake_cupti::calls().log,
            (std::vector<std::string>{"register", "configure", "enable 25", "synchronize", "flush",
                                      "disable 25", "finalize"}));
  EXPECT_EQ(asking.collector.stats().kernelLaunches, 0U)
      << "the window counted kernel records it did not switch on";
  EXPECT_TRUE(asking.collector.windowProblem().empty()) << asking.collector.windowProblem();
  ASSERT_TRUE(asking.collector.unifiedMemory().has_value());
  EXPECT_EQ(asking.collector.unifiedMemory()->h2dBytes, 65536U);
  EXPECT_TRUE(asking.collector.isAvailable());

  asking.collector.collectKernelRecords(true);
  asking.collector.collectUnifiedMemory(false);
  fake_cupti::calls() = {};
  window(asking.collector);
  EXPECT_EQ(fake_cupti::calls().log,
            (std::vector<std::string>{"register", "enable 10", "synchronize", "flush", "disable 10",
                                      "finalize"}));
  EXPECT_EQ(asking.collector.stats().kernelLaunches, LAUNCHES);
  EXPECT_FALSE(asking.collector.unifiedMemory().has_value());
}

/** @test reset() clears the last window's counters. */
TEST_F(CuptiCollectorDecision, ResetClearsTheCounters) {
  deliverUnifiedMemory();
  AskingCollector asking;
  window(asking.collector);
  ASSERT_TRUE(asking.collector.unifiedMemory().has_value());
  asking.collector.reset();
  EXPECT_FALSE(asking.collector.unifiedMemory().has_value());
}

/* ----------------------------- The Detach Comes Last ----------------------------- */

/**
 * @test Whatever CUPTI refuses or fails in a window, asked for the counters or
 *       not, the collector names it (CUPTI's name for the result, or the
 *       records CUPTI dropped) before the window's detach, which stays the
 *       window's last CUPTI call: no CUPTI call follows it (a refused kernel
 *       kind: ARefusedEnableIsStated). After a failed flush the window does
 *       not detach. A problem that leaves the window's records incomplete
 *       leaves it without counters and kernel stats
 */
TEST_F(CuptiCollectorDecision, EachProblemIsNamedBeforeTheDetach) {
  enum Counters { OFF = 1, ON = 2, BOTH = OFF | ON };
  struct Case {
    const char* name;
    int counters;    ///< Its windows: counters not asked (OFF), asked (ON), or one of each
    bool incomplete; ///< Records left incomplete: no counters, no kernel stats
    void (*set)();
    const char* named = "(CUPTI_ERROR_"; ///< What the collector's words hold
    bool detaches = true;                ///< The window detaches CUPTI
  };
  const Case CASES[] = {
      {"a failed flush", BOTH, true,
       [] { fake_cupti::behaviour().flushResult = CUPTI_ERROR_UNKNOWN; }, "(CUPTI_ERROR_", false},
      {"dropped records", ON, true, [] { fake_cupti::behaviour().droppedPerFlush = 2; },
       "CUPTI dropped 2 activity records"},
      {"an uncounted drop", BOTH, true,
       [] { fake_cupti::behaviour().droppedCountResult = CUPTI_ERROR_UNKNOWN; }},
      {"a walk ended early", BOTH, true, [] { failWalkAfter(1); }},
      {"a kernel kind that stays on", OFF, false,
       [] { fake_cupti::behaviour().disableResult = CUPTI_ERROR_UNKNOWN; }},
      {"a refused configuration", ON, false,
       [] { fake_cupti::behaviour().configureResult = CUPTI_ERROR_UM_PROFILING_NOT_SUPPORTED; }},
      {"a refused counters kind", ON, false,
       [] { fake_cupti::behaviour().unifiedMemoryEnableResult = CUPTI_ERROR_NOT_READY; }},
      {"counters that stay on", ON, false,
       [] { fake_cupti::behaviour().unifiedMemoryDisableResult = CUPTI_ERROR_UNKNOWN; }},
  };
  for (const Case& c : CASES) {
    for (const bool COUNTERS : {false, true}) {
      if ((c.counters & (COUNTERS ? ON : OFF)) == 0) {
        continue;
      }
      const std::string WHAT = std::string(c.name) + (COUNTERS ? ", counters asked" : "");
      fake_cupti::reset();
      forgetEndsOfCollection(); // a failed flush or a stuck kind ends collection or the counters
      deliverLaunches();
      deliverUnifiedMemory();
      c.set();
      CuptiCollector collector;
      collector.collectUnifiedMemory(COUNTERS);
      window(collector);
      std::string named = collector.windowProblem() + collector.unavailableReason() +
                          collector.unifiedMemoryRefusal();
      {
        const std::lock_guard<std::mutex> GUARD(vernier::bench::aggregator().mtx);
        named += vernier::bench::aggregator().unifiedMemoryStuck;
      }
      EXPECT_NE(named.find(c.named), std::string::npos) << WHAT << ": " << named;
      ASSERT_FALSE(fake_cupti::calls().log.empty()) << WHAT;
      EXPECT_EQ(fake_cupti::calls().log.back() == "finalize", c.detaches) << WHAT;
      EXPECT_EQ(fake_cupti::calls().finalizes, c.detaches ? 1 : 0) << WHAT;
      EXPECT_EQ(fake_cupti::calls().detachedCalls, 0) << WHAT << ": a CUPTI call after the detach";
      if (c.incomplete) {
        EXPECT_FALSE(collector.windowProblem().empty()) << WHAT;
        EXPECT_FALSE(collector.unifiedMemory().has_value()) << WHAT;
        EXPECT_EQ(collector.stats().kernelLaunches, 0U) << WHAT;
      }
    }
  }
}

/* ----------------------------- The Caller's Device ----------------------------- */

namespace {

/// What a window over devices 0 and 1 names when device 2, current before
/// its stop, cannot be made current again.
constexpr const char* NOT_RESTORED =
    "CUDA could not make device 2 current again (cudaErrorDevicesUnavailable)";

/**
 * @brief One window of @p collector over devices 0 and 1, recording kernel
 *        records or, with @p countersAlone, the counters alone, from a reset
 *        stand-in that delivers both kinds of record, with device 2 current;
 *        with @p refused the stand-in refuses every switch to device 2. Device
 *        2 is not one of the window's devices, so the stop's one switch to it
 *        is the switch back, after both waits succeeded.
 */
void windowFromDeviceTwo(CuptiCollector& collector, bool countersAlone, bool refused) {
  fake_cupti::reset();
  deliverLaunches();
  deliverUnifiedMemory();
  if (refused) {
    fake_cupti::behaviour().failingDevice = 2;
    fake_cupti::behaviour().setDeviceResult = cudaErrorDevicesUnavailable;
  }
  fake_cupti::currentDevice() = 2;
  collector.collectKernelRecords(!countersAlone);
  collector.collectUnifiedMemory(countersAlone);
  collector.startOverDevices(2);
  collector.stop();
}

/**
 * @brief That window's calls: its attach, the two waits, the switch back to
 *        device 2 (its error read back when @p refused), the flush, its kind
 *        switched off and the detach.
 */
std::vector<std::string> callsFromDeviceTwo(bool countersAlone, bool refused) {
  std::vector<std::string> calls =
      countersAlone ? std::vector<std::string>{"register", "configure", "enable 25"}
                    : std::vector<std::string>{"register", "enable 10"};
  calls.insert(calls.end(), {"device 0", "synchronize", "device 1", "synchronize", "device 2"});
  if (refused) {
    calls.emplace_back("last error");
  }
  calls.insert(calls.end(), {"flush", countersAlone ? "disable 25" : "disable 10", "finalize"});
  return calls;
}

} // namespace

/**
 * @test The control for the case below: with device 2 current, a window over
 *       devices 0 and 1, of kernel records or of the counters alone, waits
 *       for each, makes device 2 current again, flushes, switches its kind
 *       off, detaches and keeps its records' stats or counters; no error is
 *       left waiting
 */
TEST_F(CuptiCollectorDecision, AWindowMakesItsCallersDeviceCurrentAgain) {
  for (const bool COUNTERS_ALONE : {false, true}) {
    SCOPED_TRACE(COUNTERS_ALONE ? "the counters alone" : "kernel records");
    CuptiCollector collector;
    windowFromDeviceTwo(collector, COUNTERS_ALONE, false);
    EXPECT_EQ(fake_cupti::calls().log, callsFromDeviceTwo(COUNTERS_ALONE, false));
    EXPECT_EQ(fake_cupti::currentDevice(), 2);
    EXPECT_EQ(fake_cupti::waitingCudaError(), cudaSuccess);
    EXPECT_TRUE(collector.windowProblem().empty()) << collector.windowProblem();
    EXPECT_EQ(collector.stats().kernelLaunches, COUNTERS_ALONE ? 0U : LAUNCHES);
    EXPECT_EQ(collector.unifiedMemory().has_value(), COUNTERS_ALONE);
    EXPECT_TRUE(collector.isAvailable()) << collector.unavailableReason();
  }
}

/**
 * @test The window above when device 2 cannot be made current again: the
 *       switch's error is read back, device 1, the last one waited for, stays
 *       current, and the window names device 2 and CUDA's error and has no
 *       stats and no counters. Its work finished, so it flushes, switches its
 *       kind off and detaches as above, and collection goes on: the
 *       collector's next window, device 2 made current again, keeps its own
 */
TEST_F(CuptiCollectorDecision, ACallersDeviceNotMadeCurrentAgainLeavesTheWindowWithoutResults) {
  for (const bool COUNTERS_ALONE : {false, true}) {
    SCOPED_TRACE(COUNTERS_ALONE ? "the counters alone" : "kernel records");
    forgetEndsOfCollection();
    CuptiCollector collector;
    windowFromDeviceTwo(collector, COUNTERS_ALONE, true);
    EXPECT_EQ(fake_cupti::calls().log, callsFromDeviceTwo(COUNTERS_ALONE, true));
    EXPECT_EQ(fake_cupti::currentDevice(), 1);
    EXPECT_EQ(fake_cupti::waitingCudaError(), cudaSuccess) << "the switch's error was left waiting";
    EXPECT_EQ(collector.windowProblem(), NOT_RESTORED);
    EXPECT_EQ(collector.stats().kernelLaunches, 0U);
    EXPECT_FALSE(collector.unifiedMemory().has_value());
    EXPECT_TRUE(collector.isAvailable()) << collector.unavailableReason();

    windowFromDeviceTwo(collector, COUNTERS_ALONE, false);
    EXPECT_EQ(fake_cupti::calls().log, callsFromDeviceTwo(COUNTERS_ALONE, false));
    EXPECT_TRUE(collector.windowProblem().empty()) << collector.windowProblem();
    EXPECT_EQ(collector.stats().kernelLaunches, COUNTERS_ALONE ? 0U : LAUNCHES);
    EXPECT_EQ(collector.unifiedMemory().has_value(), COUNTERS_ALONE);
  }
}

/**
 * @test A failed wait stays the reason when the switch back fails too: with
 *       device 2 current and every switch refused, the window names device
 *       0's wait, reads back each refusal, the switch back's included, leaves
 *       device 2 current, ends collection and does not detach
 */
TEST_F(CuptiCollectorDecision, AFailedWaitStaysTheReasonWhenTheSwitchBackFailsToo) {
  const std::string FIRST =
      "CUDA could not wait for the window's work on device 0 (cudaErrorDevicesUnavailable)";
  deliverLaunches();
  fake_cupti::behaviour().setDeviceResult = cudaErrorDevicesUnavailable;
  fake_cupti::currentDevice() = 2;
  CuptiCollector collector;
  collector.startOverDevices(2);
  collector.stop();
  EXPECT_EQ(
      fake_cupti::calls().log,
      (std::vector<std::string>{"register", "enable 10", "device 0", "last error", "device 1",
                                "last error", "device 2", "last error", "flush", "disable 10"}));
  EXPECT_EQ(fake_cupti::currentDevice(), 2);
  EXPECT_EQ(fake_cupti::waitingCudaError(), cudaSuccess) << "an error was left waiting";
  EXPECT_EQ(collector.windowProblem(), FIRST);
  EXPECT_FALSE(collector.isAvailable());
  EXPECT_EQ(collector.unavailableReason(), FIRST);
}
