#ifndef VERNIER_TEXTLINES_HPP
#define VERNIER_TEXTLINES_HPP
/**
 * @file TextLines.hpp
 * @brief The line of a tool's output that holds a given text: the reader the
 *        jemalloc backend picks the loader's and jemalloc's own words out of
 *        its probe's output with (ProfilerJemalloc.cpp). Private to libbench
 *        and its tests, never installed; demo 16's check and the readiness
 *        tests' jemalloc check read their tools' output through it.
 */

#include <sstream>
#include <string>

namespace vernier {
namespace bench {
namespace text_lines {

/** @brief The first line of @p text that contains @p needle, trimmed; "" when none does. */
inline std::string lineWith(const std::string& text, const std::string& needle) {
  std::istringstream lines(text);
  std::string line;
  while (std::getline(lines, line)) {
    if (line.find(needle) != std::string::npos) {
      while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) {
        line.pop_back();
      }
      return line;
    }
  }
  return {};
}

} // namespace text_lines
} // namespace bench
} // namespace vernier

#endif // VERNIER_TEXTLINES_HPP
