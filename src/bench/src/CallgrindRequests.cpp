/**
 * @file CallgrindRequests.cpp
 * @brief libbench's callgrind client requests: the one place it includes
 *        valgrind's callgrind.h.
 */

#include "src/bench/src/CallgrindRequests.hpp"

#include <atomic>

// VERNIER_USE_VALGRIND_REQUESTS off defines NVALGRIND: no request, and no header
// needed. valgrind.h also defines it, on a platform it does not support; that
// must not pass for a build with the requests.
#if !defined(NVALGRIND)
#include <valgrind/callgrind.h>
#if defined(NVALGRIND)
#error "valgrind's headers lack this platform: use newer ones or VERNIER_USE_VALGRIND_REQUESTS=OFF"
#endif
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
