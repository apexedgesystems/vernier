/**
 * @file HelgrindRequests.cpp
 * @brief libbench's helgrind client requests: the one place it includes
 *        valgrind's helgrind.h.
 */

#include "src/bench/inc/HelgrindRequests.hpp"

// A build without the requests (VERNIER_USE_VALGRIND_REQUESTS) defines NVALGRIND:
// no request, and no header needed.
#if !defined(NVALGRIND)
#include <valgrind/helgrind.h>
#endif

namespace vernier {
namespace bench {
namespace helgrind {

/* ----------------------------- API ----------------------------- */

#if defined(NVALGRIND)

bool requestsBuiltIn() noexcept { return false; }

void disableChecking(void* /*addr*/, std::size_t /*len*/) noexcept {}

void enableChecking(void* /*addr*/, std::size_t /*len*/) noexcept {}

#else

bool requestsBuiltIn() noexcept { return true; }

void disableChecking(void* addr, std::size_t len) noexcept {
  VALGRIND_HG_DISABLE_CHECKING(addr, len);
}

void enableChecking(void* addr, std::size_t len) noexcept {
  VALGRIND_HG_ENABLE_CHECKING(addr, len);
}

#endif

} // namespace helgrind
} // namespace bench
} // namespace vernier
