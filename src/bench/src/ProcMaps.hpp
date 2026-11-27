#ifndef VERNIER_PROCMAPS_HPP
#define VERNIER_PROCMAPS_HPP
/**
 * @file ProcMaps.hpp
 * @brief The files a process maps, read from /proc/<pid>/maps: the evidence
 *        heaptrack's check (its preload or inject library), its tcmalloc
 *        caveat and jemalloc's checks read.
 *
 * Internal to libbench; not installed.
 */

#include <sys/types.h>

#include <cstddef>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>

namespace vernier {
namespace bench {
namespace proc_maps {

/** @brief The memory map of process @p pid, or "" when it cannot be read. */
inline std::string mapsOf(pid_t pid) {
  std::ifstream maps("/proc/" + std::to_string(static_cast<long>(pid)) + "/maps");
  std::stringstream text;
  text << maps.rdbuf();
  return text.str();
}

/**
 * @brief The path of the first file @p mapsText maps whose name, the path's
 * last component, starts with @p prefix; "" when none does. A map line's path
 * starts at its first '/': the address, flags, offset, device and inode fields
 * before it hold none, and a line without one maps no file. A folder named
 * like a library is no evidence: only the file's own name is compared.
 */
inline std::string firstFileNamed(const std::string& mapsText, std::string_view prefix) {
  std::istringstream lines(mapsText);
  std::string line;
  while (std::getline(lines, line)) {
    const std::size_t SLASH = line.find('/');
    if (SLASH == std::string::npos) {
      continue;
    }
    const std::string PATH = line.substr(SLASH);
    if (std::string_view{PATH}.substr(PATH.rfind('/') + 1).starts_with(prefix)) {
      return PATH;
    }
  }
  return {};
}

} // namespace proc_maps
} // namespace bench
} // namespace vernier

#endif // VERNIER_PROCMAPS_HPP
