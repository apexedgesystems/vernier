/**
 * @file CacheSweep_pTest.cpp
 * @brief The cost of a dependent load at each cache level the host reports,
 *        and beyond the last one
 *
 * A buffer of 64-byte lines, each holding the address of the next line on one
 * random cycle through all of them. Walking the cycle is one load per line,
 * each at the address the previous load returned, so no two loads overlap and
 * no prefetcher can run ahead: a step costs the latency of whatever holds the
 * buffer. The test walks one buffer per cache level, a quarter of that
 * level's size, and one four times the last level's, which only memory holds.
 *
 * The sizes are the data or unified caches the host reports: sysconf's, and
 * where sysconf says 0, as glibc does on aarch64, the kernel's list for this
 * CPU under /sys/devices/system/cpu/cpu<N>/cache. A level is swept only when
 * a quarter of it is at least twice every reported level below it. A quarter,
 * because a buffer of at most ways x 4 KiB cannot put more lines into one set
 * than the cache has ways, however its pages fall in physical memory: a
 * quarter of the Raspberry Pi 4's 32 KiB two-way L1 is two pages. Four pages
 * can fall so that some sets of that L1 hold three of the buffer's lines,
 * and the walk then misses L1 in those sets.
 *
 * Each buffer publishes a row, <case>/<level>, whose time per call is the time
 * per line, and the test prints nanoseconds per line and each level's ratio to
 * the one before. "Every level costs at least MIN_STEP times the one before"
 * is asserted only under the conditions the rig pages state for a measurement
 * (src/bench/docs/rigs/): an optimized build, the thread pinned to one CPU
 * with taskset, that CPU's frequency fixed (governor performance, or its
 * minimum equal to its maximum), and the other CPUs idle while it runs. There
 * is no absolute floor. Under any other conditions the test prints the same
 * verdict, names what did not hold and skips without asserting.
 *
 * Usage, inside the rig page's measurement procedure:
 *   @code{.sh}
 *   taskset -c 3 ./build/bin/ptests/BenchmarkCPU_PTEST \
 *       --gtest_filter='CacheSweep.*' --repeats 10 --csv cache_sweep.csv
 *   @endcode
 *
 * --repeats applies; --cycles does not: each repeat walks a buffer's whole
 * cycle at least once and at least MIN_STEPS lines. About 5 s on a desktop
 * CPU with a 24 MiB last level, most of it in the memory buffer.
 */

#include <gtest/gtest.h>

#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "src/bench/inc/Perf.hpp"

namespace ub = vernier::bench;

namespace {

/* ----------------------------- Constants ----------------------------- */

/// Every level must cost at least this many times the level before it. A
/// byte sum, a loop bound by its own arithmetic, rises at most 1.35x from one
/// level to the next as this sweep's kernel on a desktop CPU, and 1.02x on
/// the Raspberry Pi 4. On a busy machine the shared levels read alike, which
/// is why the check also needs the machine kept still.
constexpr double MIN_STEP = 1.5;

/// Lines each repeat walks at least: a millisecond or more at any level.
constexpr std::size_t MIN_STEPS = std::size_t{1} << 20;

/// Above this share of the other CPUs' time spent busy during the sweep, the
/// machine was not kept still. On a desktop CPU whose other CPUs were 16%
/// busy, the buffer in its shared 24 MiB L3 already cost nearly what memory
/// did.
constexpr double MAX_OTHER_BUSY = 0.05;

constexpr const char* CASE = "CacheSweep.LoadCostRisesWithEachLevel";

/* ----------------------------- Helpers ----------------------------- */

/// One line of the buffer: the next line's address, padded to 64 bytes.
struct alignas(64) Line {
  const Line* next;
};
static_assert(sizeof(Line) == 64, "one line per 64 bytes");

/// One swept buffer: a cache level's, or memory's beyond the last level.
struct Level {
  std::string name;
  std::size_t cacheBytes;  ///< The level's reported size; 0 for memory
  std::size_t bufferBytes; ///< The buffer walked
  const char* source;      ///< Where the size came from
  double nsPerLine;
};

inline const ub::PerfConfig& config() { return ub::detail::getPerfConfig(); }

/// A file's first line; empty when it cannot be read.
std::string firstLine(const std::string& path) {
  std::ifstream in(path);
  std::string line;
  std::getline(in, line);
  return line;
}

/// A kernel size such as "48K" or "24M" in bytes; 0 when it is not one.
std::size_t parseSize(const std::string& text) {
  char* end = nullptr;
  const unsigned long long VALUE = std::strtoull(text.c_str(), &end, 10);
  if (end == text.c_str()) {
    return 0;
  }
  const int SHIFT = *end == 'K' ? 10 : *end == 'M' ? 20 : *end == 'G' ? 30 : 0;
  return (SHIFT == 0 && *end != '\0') ? 0 : static_cast<std::size_t>(VALUE << SHIFT);
}

/// The data or unified cache of @p level the host reports, and the source.
std::pair<std::size_t, const char*> reportedCacheBytes(int cpu, int level) {
  static const int NAMES[] = {_SC_LEVEL1_DCACHE_SIZE, _SC_LEVEL2_CACHE_SIZE, _SC_LEVEL3_CACHE_SIZE,
                              _SC_LEVEL4_CACHE_SIZE};
  const long FROM_SYSCONF = sysconf(NAMES[level - 1]);
  if (FROM_SYSCONF > 0) {
    return {static_cast<std::size_t>(FROM_SYSCONF), "sysconf"};
  }
  const std::string DIR = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cache/index";
  for (int index = 0;; ++index) {
    const std::string AT = DIR + std::to_string(index) + "/";
    const std::string LEVEL = firstLine(AT + "level");
    if (LEVEL.empty()) {
      return {0, "none"};
    }
    if (LEVEL == std::to_string(level) && firstLine(AT + "type") != "Instruction") {
      return {parseSize(firstLine(AT + "size")), "sysfs"};
    }
  }
}

/// Links the lines into one random cycle through all of them (Sattolo).
void makeCycle(std::vector<Line>& lines) {
  for (Line& line : lines) {
    line.next = &line;
  }
  std::mt19937_64 rng{42};
  for (std::size_t i = lines.size() - 1; i > 0; --i) {
    std::swap(lines[i].next, lines[std::uniform_int_distribution<std::size_t>{0, i - 1}(rng)].next);
  }
}

/// Walks @p steps lines on from @p at: each load at the address the last one returned.
const Line* walk(const Line* at, std::size_t steps) {
  for (std::size_t step = 0; step < steps; ++step) {
    at = at->next;
  }
  return at;
}

/// Busy and total jiffies of each CPU, by CPU number.
using CpuTimes = std::vector<std::pair<unsigned long long, unsigned long long>>;

/// Each CPU's busy and total jiffies from /proc/stat; empty when it cannot be read.
CpuTimes cpuTimes() {
  CpuTimes times;
  std::ifstream in("/proc/stat");
  for (std::string line; std::getline(in, line);) {
    if (line.size() < 4 || line.compare(0, 3, "cpu") != 0 || !std::isdigit(line[3])) {
      continue;
    }
    std::istringstream fields(line.substr(3));
    std::size_t cpu = 0;
    unsigned long long user = 0, nice = 0, system = 0, idle = 0, iowait = 0, irq = 0, soft = 0,
                       steal = 0;
    fields >> cpu >> user >> nice >> system >> idle >> iowait >> irq >> soft >> steal;
    times.resize(std::max(times.size(), cpu + 1));
    const unsigned long long BUSY = user + nice + system + irq + soft + steal;
    times[cpu] = {BUSY, BUSY + idle + iowait};
  }
  return times;
}

/// The other CPUs' share of time spent busy between two cpuTimes() reads,
/// leaving out @p cpu; negative when /proc/stat could not be read.
double otherBusyShare(const CpuTimes& before, const CpuTimes& after, int cpu) {
  if (before.empty() || after.empty()) {
    return -1.0;
  }
  unsigned long long busy = 0;
  unsigned long long total = 0;
  for (std::size_t other = 0; other < std::min(before.size(), after.size()); ++other) {
    if (static_cast<int>(other) != cpu) {
      busy += after[other].first - before[other].first;
      total += after[other].second - before[other].second;
    }
  }
  return total == 0 ? 0.0 : static_cast<double>(busy) / static_cast<double>(total);
}

/// The rig pages' conditions that do not hold, "; "-separated; empty when all do.
std::string unmetConditions(int cpu, double otherBusy) {
  std::string unmet;
  const auto NOTE = [&](const std::string& what) { unmet += (unmet.empty() ? "" : "; ") + what; };
#if !defined(__OPTIMIZE__)
  NOTE("the build is not optimized (the rigs build Release)");
#endif
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof(set), &set) != 0 || CPU_COUNT(&set) != 1) {
    NOTE("the thread is not pinned to one CPU (taskset -c <cpu>)");
  }
  const std::string FREQ = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cpufreq/";
  const std::string GOVERNOR = firstLine(FREQ + "scaling_governor");
  const std::string LOW = firstLine(FREQ + "scaling_min_freq");
  const std::string HIGH = firstLine(FREQ + "scaling_max_freq");
  if (GOVERNOR.empty() && LOW.empty()) {
    NOTE("cpu " + std::to_string(cpu) + " lists no cpufreq settings to show a fixed frequency");
  } else if (GOVERNOR != "performance" && LOW != HIGH) {
    NOTE("cpu " + std::to_string(cpu) + "'s frequency is not fixed (governor " + GOVERNOR + ", " +
         LOW + " to " + HIGH + " kHz)");
  }
  if (otherBusy < 0.0) {
    NOTE("the other CPUs' load is unknown (/proc/stat)");
  } else if (otherBusy > MAX_OTHER_BUSY) {
    char busy[96];
    std::snprintf(busy, sizeof(busy), "the other CPUs were %.1f%% busy (at most %.0f%%)",
                  otherBusy * 100.0, MAX_OTHER_BUSY * 100.0);
    NOTE(busy);
  }
  return unmet;
}

} // anonymous namespace

/* ----------------------------- Tests ----------------------------- */

/** @test Each level's dependent load costs at least MIN_STEP times the last level's. */
PERF_TEST(CacheSweep, LoadCostRisesWithEachLevel) {
  const int CPU = std::max(0, sched_getcpu());
  std::vector<Level> levels;
  std::size_t below = 0;
  for (int level = 1; level <= 4; ++level) {
    const auto [BYTES, SOURCE] = reportedCacheBytes(CPU, level);
    if (BYTES / 4 >= 2 * below && BYTES / 4 >= sizeof(Line)) {
      levels.push_back({"L" + std::to_string(level), BYTES, BYTES / 4, SOURCE, 0.0});
    }
    below = std::max(below, BYTES);
  }
  if (levels.empty()) {
    GTEST_SKIP() << "the host reports no data cache size for cpu " << CPU;
  }
  levels.push_back({"memory", 0, 4 * below, "4x the last level", 0.0});

  const auto BEFORE = cpuTimes();
  const Line* volatile sink = nullptr;
  for (Level& level : levels) {
    std::vector<Line> lines(level.bufferBytes / sizeof(Line));
    makeCycle(lines);
    const std::size_t PASSES = (MIN_STEPS + lines.size() - 1) / lines.size();
    ub::PerfConfig cfg = config();
    cfg.cycles = static_cast<int>(lines.size() * PASSES);
    ub::PerfCase perf{CASE, cfg};
    const Line* at = lines.data();
    perf.warmup([&] { at = walk(at, lines.size()); });
    const ub::PerfResult RESULT =
        perf.measured([&] { at = walk(at, lines.size() * PASSES); }, level.name);
    sink = at;
    level.nsPerLine = RESULT.stats.median * 1000.0;
  }
  const double OTHER_BUSY = otherBusyShare(BEFORE, cpuTimes(), CPU);
  (void)sink;

  std::printf("[%s] cpu %d, one dependent load per 64-byte line:\n", CASE, CPU);
  bool holds = true;
  for (std::size_t i = 0; i < levels.size(); ++i) {
    const Level& at = levels[i];
    std::printf("  %-6s %8zu KiB %9.2f ns/line", at.name.c_str(), at.bufferBytes / 1024,
                at.nsPerLine);
    if (i > 0) {
      const double RATIO = at.nsPerLine / levels[i - 1].nsPerLine;
      holds = holds && RATIO >= MIN_STEP;
      std::printf(" %6.2fx %-6s", RATIO, levels[i - 1].name.c_str());
    } else {
      std::printf(" %15s", "");
    }
    if (at.cacheBytes > 0) {
      std::printf(" a quarter of %zu KiB (%s)\n", at.cacheBytes / 1024, at.source);
    } else {
      std::printf(" %s\n", at.source);
    }
  }
  const std::string UNMET = unmetConditions(CPU, OTHER_BUSY);
  std::printf("  every level at least %.1fx the one before: %s\n", MIN_STEP, holds ? "yes" : "no");
  std::printf("  other CPUs busy during the sweep: %.1f%%\n", OTHER_BUSY * 100.0);
  std::printf("  rig conditions: %s\n", UNMET.empty() ? "hold" : UNMET.c_str());
  if (!UNMET.empty()) {
    GTEST_SKIP() << "not asserted: " << UNMET;
  }
  for (std::size_t i = 1; i < levels.size(); ++i) {
    EXPECT_GE(levels[i].nsPerLine, MIN_STEP * levels[i - 1].nsPerLine)
        << levels[i].name << " costs " << levels[i].nsPerLine << " ns per line, not " << MIN_STEP
        << "x " << levels[i - 1].name << "'s " << levels[i - 1].nsPerLine;
  }
}
