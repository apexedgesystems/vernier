/**
 * @file HelgrindRequests.cpp
 * @brief libbench's helgrind client requests.
 */

#include "src/bench/inc/HelgrindRequests.hpp"

#include "src/bench/src/ValgrindRequests.hpp"

namespace vernier {
namespace bench {
namespace helgrind {

/* ----------------------------- API ----------------------------- */

#if !VERNIER_MAKES_VALGRIND_REQUESTS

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
