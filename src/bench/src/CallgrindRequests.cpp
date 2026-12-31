/**
 * @file CallgrindRequests.cpp
 * @brief libbench's callgrind client requests.
 */

#include "src/bench/src/CallgrindRequests.hpp"

#include <atomic>

#include "src/bench/src/ValgrindRequests.hpp"

namespace vernier {
namespace bench {
namespace callgrind {

/* ----------------------------- API ----------------------------- */

#if !VERNIER_MAKES_VALGRIND_REQUESTS

bool requestsBuiltIn() noexcept { return false; }

void zeroStatsOnce() noexcept {}

void startInstrumentation() noexcept {}

void stopInstrumentation() noexcept {}

#else

bool requestsBuiltIn() noexcept { return true; }

void zeroStatsOnce() noexcept {
  static std::atomic<bool> zeroed{false};
  if (zeroed.exchange(true)) {
    return;
  }
  CALLGRIND_ZERO_STATS;
}

void startInstrumentation() noexcept { CALLGRIND_START_INSTRUMENTATION; }

void stopInstrumentation() noexcept { CALLGRIND_STOP_INSTRUMENTATION; }

#endif

} // namespace callgrind
} // namespace bench
} // namespace vernier
