/**
 * @file CallgrindRequests.cpp
 * @brief libbench's callgrind client requests: the one place it includes
 *        valgrind's callgrind.h.
 */

#include "src/bench/src/CallgrindRequests.hpp"

#include <atomic>

// A build without the requests (VERNIER_USE_VALGRIND_REQUESTS) leaves
// VERNIER_VALGRIND_REQUESTS undefined: no request, and no header needed. In a
// build with them, NVALGRIND still compiles them out, here and in
// HelgrindRequests.cpp: this source speaks for both.
#if defined(VERNIER_VALGRIND_REQUESTS)
#include <valgrind/callgrind.h>
#if defined(NVALGRIND) && defined(VERNIER_VALGRIND_REQUESTS_REQUIRED)
#error "VERNIER_USE_VALGRIND_REQUESTS=ON, but NVALGRIND is defined for this source and compiles \
valgrind's client requests out. Leave it undefined for vernier, or set the option to AUTO to build \
without them."
#elif defined(NVALGRIND)
#pragma message(                                                                                   \
    "Building without valgrind's client requests: NVALGRIND is defined for this source. "          \
    "Leave it undefined for vernier to have them.")
#endif
#endif

namespace vernier {
namespace bench {
namespace callgrind {

/* ----------------------------- API ----------------------------- */

#if !defined(VERNIER_VALGRIND_REQUESTS) || defined(NVALGRIND)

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
