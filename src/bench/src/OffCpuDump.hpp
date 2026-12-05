#ifndef VERNIER_OFFCPUDUMP_HPP
#define VERNIER_OFFCPUDUMP_HPP
/**
 * @file OffCpuDump.hpp
 * @brief What an off-CPU capture's map dump holds of the capture's own
 *        counts: the reader the offcpu backend judges a dump with
 *        (ProfilerOffCpu.cpp). Private to libbench and its tests, never
 *        installed; demo 13's test reads the rig's captures through it.
 */

#include <sstream>
#include <string>

namespace vernier {
namespace bench {
namespace offcpu_dump {

/** @brief What a map dump holds of the capture's own counts. */
struct DumpCounts {
  bool disarmed = false;  ///< The dump holds "@armed: 2": the maps as the disarm left them.
  bool wellFormed = true; ///< Every @offcpu_blocks entry ends with its count.
  long blocks = 0;        ///< The sum of the @offcpu_blocks counts.
  long recorded = -1;     ///< The @recorded line's value; -1 when there is none.
};

/**
 * @brief Read the @armed line, the @offcpu_blocks entries and the @recorded
 * line of a dump.
 *
 * bpftrace prints its maps in the order of their names, so @armed comes
 * first and @recorded after @offcpu_blocks and @offcpu_ns: an output without
 * @armed holds no dump at all, and a dump cut short loses @recorded. The
 * block counts are not compared with it: count() creates a key with an
 * insert that fails when another CPU created the same key at the same
 * moment, so threads that first sleep at one stack together can leave that
 * entry short.
 */
inline DumpCounts countsIn(const std::string& dump) {
  DumpCounts counts;
  bool inEntry = false;
  std::istringstream lines(dump);
  std::string line;
  while (std::getline(lines, line)) {
    if (line == "@armed: 2") {
      counts.disarmed = true;
      continue;
    }
    if (line.rfind("@offcpu_blocks[", 0) == 0) {
      counts.wellFormed = counts.wellFormed && !inEntry;
      inEntry = true;
      continue;
    }
    const std::size_t CLOSE = line.rfind("]: ");
    if (inEntry && line.rfind(", ", 0) == 0 && CLOSE != std::string::npos) {
      const std::string COUNT = line.substr(CLOSE + 3);
      counts.wellFormed = counts.wellFormed && !COUNT.empty() && COUNT.size() <= 18 &&
                          COUNT.find_first_not_of("0123456789") == std::string::npos;
      if (counts.wellFormed) {
        counts.blocks += std::stol(COUNT);
      }
      inEntry = false;
    } else if (line.rfind("@recorded: ", 0) == 0) {
      const std::string VALUE = line.substr(11);
      if (!VALUE.empty() && VALUE.size() <= 18 &&
          VALUE.find_first_not_of("0123456789") == std::string::npos) {
        counts.recorded = std::stol(VALUE);
      }
    }
  }
  counts.wellFormed = counts.wellFormed && !inEntry;
  return counts;
}

} // namespace offcpu_dump
} // namespace bench
} // namespace vernier

#endif // VERNIER_OFFCPUDUMP_HPP
