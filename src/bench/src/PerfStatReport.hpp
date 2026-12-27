#ifndef VERNIER_PERFSTATREPORT_HPP
#define VERNIER_PERFSTATREPORT_HPP
/**
 * @file PerfStatReport.hpp
 * @brief perf stat's report as the perf backend reads it: the events it
 *        counted, the ones it marked unavailable, and an error perf printed.
 *        ProfilerPerf.cpp judges a stat window's capture by it, and the
 *        readiness tests hold it to perf's own reports.
 *
 * Internal to libbench; not installed.
 */

#include <cstddef>
#include <sstream>
#include <string>
#include <vector>

namespace vernier {
namespace bench {
namespace perf_stat {

/** @brief What perf stat's report holds. */
struct StatReport {
  int counted = 0;                      ///< Events reported with a count.
  std::vector<std::string> unavailable; ///< "<event> <not supported>" or "<not counted>".
  bool error = false;                   ///< A line of the report begins with "Error".
};

/** @brief True when @p word is a count as perf stat prints one: digits, commas and a point. */
inline bool isCount(const std::string& word) {
  return word.find_first_of("0123456789") != std::string::npos &&
         word.find_first_not_of("0123456789,.") == std::string::npos;
}

/**
 * @brief Read perf stat's report: after its "Performance counter stats"
 * heading, a line is an event's count ("66,055  cpu-cycles:u", a unit such as
 * "msec" between them), or its mark when perf could not count it
 * ("<not supported>", "<not counted>"). The heading, the elapsed, user and
 * system times, notes and comments after '#' are none of these. A line
 * anywhere that begins with "Error" is perf's error.
 */
inline StatReport readStatReport(const std::string& text) {
  StatReport report;
  bool heading = false;
  std::istringstream in(text);
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream words(line.substr(0, line.find('#')));
    std::vector<std::string> tokens;
    for (std::string word; words >> word;) {
      tokens.push_back(word);
    }
    if (tokens.empty()) {
      continue;
    }
    if (tokens[0].rfind("Error", 0) == 0) {
      report.error = true;
      continue;
    }
    if (line.find("Performance counter stats") != std::string::npos) {
      heading = true;
      continue;
    }
    std::string mark;
    std::size_t first = 1;
    if (tokens.size() > 1 && tokens[0] == "<not" &&
        (tokens[1] == "supported>" || tokens[1] == "counted>")) {
      mark = tokens[0] + " " + tokens[1];
      first = 2;
    } else if (!isCount(tokens[0])) {
      continue;
    }
    if (!heading || tokens.size() <= first || tokens.at(first) == "seconds") {
      continue;
    }
    // The event is the last word before the comment that is not a share of
    // the time it was counted, "(50.00%)".
    std::string event;
    for (std::size_t i = tokens.size(); i > first && event.empty(); --i) {
      if (tokens[i - 1].front() != '(') {
        event = tokens[i - 1];
      }
    }
    if (event.empty()) {
      continue;
    }
    if (mark.empty()) {
      ++report.counted;
    } else {
      report.unavailable.push_back(event + " " + mark);
    }
  }
  return report;
}

} // namespace perf_stat
} // namespace bench
} // namespace vernier

#endif // VERNIER_PERFSTATREPORT_HPP
