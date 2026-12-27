/**
 * @file CallgrindRequests.cpp
 * @brief libbench's callgrind client requests: the one place it includes
 *        valgrind's callgrind.h.
 */

#include "src/bench/src/CallgrindRequests.hpp"

#include <atomic>

// NVALGRIND compiles the requests out. The build defines it with
// VERNIER_USE_VALGRIND_REQUESTS off, where the header may be absent;
// valgrind.h defines it on a platform it does not support.
#if !defined(NVALGRIND)
#include <valgrind/callgrind.h>
#endif

namespace vernier {
namespace bench {
namespace callgrind {

/* ----------------------------- API ----------------------------- */

#if defined(NVALGRIND)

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
