/**
 * @file ProfileCheck.cpp
 * @brief The doctor's rows on the program it runs in (collectReadinessChecks()).
 */

#include "src/bench/inc/PerfConfig.hpp"
#include "src/bench/src/FrameNames.hpp"

#include <algorithm>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vernier {
namespace bench {

namespace {

/// The "Debug info" row and the "Split DWARF" row.
using DebugRows = std::pair<ReadinessRow, ReadinessRow>;

DebugRows debugRows(int infoStatus, std::string info, int splitStatus, std::string split) {
  return {{infoStatus, "Debug info", std::move(info)},
          {splitStatus, "Split DWARF", std::move(split)}};
}

#ifdef __linux__

/**
 * @brief The two rows for @p image, a program file's bytes. Its sections decide
 * them; what its text names does not.
 */
DebugRows debugRowsOf(std::string_view image) {
  using frame_names::Section;
  const std::vector<Section> SECTIONS = frame_names::sectionsOf(image);
  if (std::all_of(SECTIONS.begin(), SECTIONS.end(),
                  [](const Section& s) { return s.name.empty(); })) {
    const std::string UNREAD = "not verified; cannot read the sections of /proc/self/exe";
    return debugRows(1, UNREAD, 1, UNREAD);
  }
  const auto named = [&SECTIONS](std::string_view name) {
    const auto FOUND = std::find_if(SECTIONS.begin(), SECTIONS.end(), [name](const Section& s) {
      return s.name == name && !s.bytes.empty();
    });
    return FOUND == SECTIONS.end() ? nullptr : &*FOUND;
  };
  const Section* const INFO = named(".debug_info");
  if (named(".zdebug_info") != nullptr ||
      (INFO != nullptr && (INFO->header.sh_flags & SHF_COMPRESSED) != 0)) {
    return debugRows(0, "present in the binary, compressed", 1,
                     "not verified; the debug info is compressed");
  }
  if (INFO != nullptr) {
    const std::optional<bool> SPLIT =
        frame_names::splitUnits(INFO->bytes, named(".debug_addr") != nullptr);
    if (!SPLIT.has_value()) {
      return debugRows(0, "present in the binary", 1, "not verified; the debug info does not say");
    }
    return *SPLIT ? debugRows(0, "present in the binary", 1,
                              "detected; rebuild without -gsplit-dwarf for profiling")
                  : debugRows(0, "present in the binary", 0, "not detected");
  }
  // The separate file's name is not in the row: it is any bytes, and the JSON document is UTF-8.
  if (named(".gnu_debuglink") != nullptr) {
    return debugRows(1, "not in the binary, which names a separate debug file", 1,
                     "not verified; the debug info is not in the binary");
  }
  return debugRows(2, "not found; rebuild with -g", 0, "not detected");
}

#endif // __linux__

} // namespace

std::vector<ReadinessRow> collectReadinessChecks() {
  std::vector<ReadinessRow> rows;
  auto pass = [&](const char* label, std::string detail) {
    rows.push_back(ReadinessRow{0, label, std::move(detail)});
  };
  auto warn = [&](const char* label, std::string detail) {
    rows.push_back(ReadinessRow{1, label, std::move(detail)});
  };
  auto fail = [&](const char* label, std::string detail) {
    rows.push_back(ReadinessRow{2, label, std::move(detail)});
  };

#ifdef __linux__
  auto [debugInfo, splitDwarf] = frame_names::fromFile("/proc/self/exe", debugRowsOf);
#else
  auto [debugInfo, splitDwarf] = debugRows(1, "not verified", 1, "not verified");
#endif

  // 1. Frame pointers: how the benchmark was compiled leaves nothing to read.
  warn("Frame pointers", "not verified; build with -fno-omit-frame-pointer");

  // 2. Debug info
  rows.push_back(std::move(debugInfo));

  // 3. ASLR status
  {
    std::ifstream aslr("/proc/sys/kernel/randomize_va_space");
    if (aslr) {
      int val = -1;
      aslr >> val;
      if (val == 0) {
        pass("ASLR", "disabled (randomize_va_space=0)");
      } else {
        warn("ASLR", "enabled; use 'setarch $(uname -m) -R' for consistent profiles");
      }
    } else {
      warn("ASLR", "cannot read /proc/sys/kernel/randomize_va_space");
    }
  }

  // 4. gperftools linkage via /proc/self/maps
  {
    std::ifstream maps("/proc/self/maps");
    if (maps) {
      std::string line;
      bool found = false;
      while (std::getline(maps, line)) {
        if (line.find("libprofiler") != std::string::npos) {
          found = true;
          break;
        }
      }
      if (found) {
        pass("gperftools", "libprofiler linked");
      } else {
        fail("gperftools", "libprofiler not linked; link with -lprofiler");
      }
    } else {
      warn("gperftools", "cannot read /proc/self/maps");
    }
  }

  // 5. Split DWARF
  rows.push_back(std::move(splitDwarf));

  return rows;
}

} // namespace bench
} // namespace vernier
