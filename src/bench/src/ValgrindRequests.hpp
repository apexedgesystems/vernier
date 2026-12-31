#ifndef VERNIER_VALGRINDREQUESTS_HPP
#define VERNIER_VALGRINDREQUESTS_HPP
/**
 * @file ValgrindRequests.hpp
 * @brief Whether the source that includes it makes valgrind's client requests:
 *        the one check of libbench's two request sources and of configure, and
 *        the one place libbench includes valgrind's headers.
 *
 * Internal to libbench; not installed.
 */

// Configure defines VERNIER_VALGRIND_REQUESTS where it selected the requests
// (VERNIER_USE_VALGRIND_REQUESTS); elsewhere no header is needed. Valgrind's own
// NVALGRIND still compiles them out, also where only this source has it, which
// configure cannot see: a build that requires the requests stops here, and any
// other goes without them and says so.
#if defined(VERNIER_VALGRIND_REQUESTS)
#if defined(NVALGRIND) && !defined(VERNIER_VALGRIND_REQUESTS_REQUIRED)
#pragma message(                                                                                   \
    "Building without valgrind's client requests: NVALGRIND is defined for this source. "          \
    "Leave it undefined for vernier to have them.")
#endif
// The headers configure checked, by path: the include path may hold another
// valgrind/ first. The pragma makes the rest of this file a system header, and
// so them, as they are in /usr/include: no warning about the casts in their
// macros. The #error comes after them, as valgrind.h may define NVALGRIND.
#pragma GCC system_header
#include VERNIER_CALLGRIND_H
#include VERNIER_HELGRIND_H
#if defined(NVALGRIND) && defined(VERNIER_VALGRIND_REQUESTS_REQUIRED)
#error "VERNIER_USE_VALGRIND_REQUESTS=ON, but NVALGRIND is defined for this source and compiles \
valgrind's client requests out. Leave it undefined for vernier, or set the option to AUTO to build \
without them."
#endif
#endif

/// 1 where this source makes the requests, 0 where it goes without them.
#if defined(VERNIER_VALGRIND_REQUESTS) && !defined(NVALGRIND)
#define VERNIER_MAKES_VALGRIND_REQUESTS 1
#else
#define VERNIER_MAKES_VALGRIND_REQUESTS 0
#endif

#endif // VERNIER_VALGRINDREQUESTS_HPP
