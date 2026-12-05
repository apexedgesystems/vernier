#ifndef VERNIER_JEMALLOCPROFILINGCHECK_HPP
#define VERNIER_JEMALLOCPROFILINGCHECK_HPP
/**
 * @file JemallocProfilingCheck.hpp
 * @brief Test helper: whether a jemalloc with profiling can be preloaded
 *        here, the tests' own check apart from the backend's. The readiness
 *        fixture runs and demo 16's check skip their runs under a real
 *        jemalloc on its answer.
 */

#include "src/bench/inc/ProfilerJemalloc.hpp"
#include "src/bench/inc/ProfilerReadiness.hpp"
#include "src/bench/src/TextLines.hpp"

#include <sys/wait.h>

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <system_error>

namespace vernier {
namespace bench {
namespace test {

/**
 * @brief Why no jemalloc with profiling can be preloaded here, or why that
 * could not be checked; empty when one can.
 *
 * Preloaded into /bin/true with profiling and a dump at exit, jemalloc leaves
 * that dump in @p dir: the dump decides. Without it, the reason quotes the
 * loader's refusal to preload jemalloc or jemalloc's rejection of profiling,
 * read from the check's stderr with the backend's reader, and failing both
 * that stderr whole. std::system's result says whether the check ran: -1 when
 * it could not start the shell or read its end; a shell that never ran leaves
 * no stderr file (glibc reports one it could not start as exit status 127).
 */
inline std::string noProfilingJemalloc(const std::string& dir) {
  const std::string ERR = dir + "/check.err";
  const std::string COMMAND =
      std::string{"/usr/bin/env LD_PRELOAD="} + JEMALLOC_PRELOAD + " " +
      detail::shellQuote("MALLOC_CONF=prof:true,prof_final:true,prof_prefix:" + dir + "/check") +
      " /bin/true 2>" + detail::shellQuote(ERR);
  const int STATUS = std::system(COMMAND.c_str());
  const int SYSTEM_ERRNO = errno;
  const std::string FINAL_DUMP = ".f.heap";
  std::error_code ec;
  for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
    const std::string NAME = entry.path().filename().string();
    if (NAME.size() >= FINAL_DUMP.size() &&
        NAME.compare(NAME.size() - FINAL_DUMP.size(), FINAL_DUMP.size(), FINAL_DUMP) == 0) {
      return "";
    }
  }
  std::ifstream in(ERR);
  std::string said{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  while (!said.empty() && said.back() == '\n') {
    said.pop_back();
  }
  const std::string SAID = said.empty() ? std::string{} : ": " + said;
  if (STATUS == -1) {
    return "the check for a jemalloc with profiling did not complete: std::system could not "
           "start its shell or read its end (" +
           std::string(std::strerror(SYSTEM_ERRNO)) + ")" + SAID;
  }
  const std::string ENDED = WIFEXITED(STATUS) ? "exit status " + std::to_string(WEXITSTATUS(STATUS))
                                              : "wait status " + std::to_string(STATUS);
  if (!std::filesystem::exists(ERR, ec)) {
    return "the check for a jemalloc with profiling did not run: its shell wrote no stderr file (" +
           ENDED + ")";
  }
  if (const std::string REFUSED = text_lines::lineWith(said, "cannot be preloaded");
      !REFUSED.empty()) {
    return "no jemalloc can be preloaded here; the loader said: " + REFUSED;
  }
  if (const std::string REJECTED = text_lines::lineWith(said, "Invalid conf pair: prof:true");
      !REJECTED.empty()) {
    return "the jemalloc preloaded here is built without profiling; it said: " + REJECTED;
  }
  return "jemalloc preloaded into /bin/true with profiling wrote no exit dump (" + ENDED + ")" +
         SAID;
}

} // namespace test
} // namespace bench
} // namespace vernier

#endif // VERNIER_JEMALLOCPROFILINGCHECK_HPP
