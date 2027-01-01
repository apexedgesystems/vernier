#ifndef VERNIER_DEMO_HARDWARECOUNTER_HPP
#define VERNIER_DEMO_HARDWARECOUNTER_HPP
/**
 * @file HardwareCounter.hpp
 * @brief Test helper: one hardware event counted on the calling thread,
 *        through the kernel's perf interface, for the demos' tests.
 *
 * A test that a demo still shows what its walkthrough reads from the
 * counters needs those counts on exactly the calls the test makes:
 * instructions per call of one version against another, branch misses on
 * random input against sorted, cache misses over one layout against another.
 * perf stat reports them for a whole process from outside; this counter reads
 * the same hardware event from inside, around one callable, with no perf
 * binary involved. It counts user-space work only, as an unprivileged perf
 * stat does. It is test support, linked into no demo: a demo reads the
 * counters through --profile perf.
 *
 * Linux only. Opening the counter can fail: the kernel refuses an unprivileged
 * process above kernel.perf_event_paranoid 2, a container's default seccomp
 * profile refuses the system call, a virtual machine may expose no PMU, and a
 * PMU may lack the event (the Cortex-A72 has no branch-instructions event).
 * failure() gives the error and the cause the counter can tell
 * (openFailure()), so a test can skip with the reason.
 *
 * An open counter can still miss the work: the kernel schedules it on the
 * PMU only while the thread runs on a core whose PMU it belongs to (a hybrid
 * processor's two kinds of core have two), and takes it off when more events
 * are open than the PMU has counters. A count read without knowing that is a
 * number that could be zero for a loop that ran. Every reading therefore
 * carries the time the counter was enabled and the time it was running, as
 * perf stat reads them: the count is scaled by their ratio when the counter
 * ran part of the time, and a reading whose counter ran less than
 * MIN_RUN_FRACTION of the time is refused, with the reason.
 */

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include <array>
#include <initializer_list>
#include <string>
#include <utility>

#ifdef __linux__
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <fstream>
#include <sstream>
#endif

namespace vernier {
namespace bench {
namespace demo {
namespace test {

/* ----------------------------- HardwareEvent ----------------------------- */

/// The generic hardware events perf names instructions, branch-misses and
/// L1-dcache-load-misses: the three the demos' tests read.
enum class HardwareEvent : std::uint8_t { INSTRUCTIONS, BRANCH_MISSES, L1D_LOAD_MISSES };

/// perf's name for @p event, as perf stat prints it.
inline const char* toString(HardwareEvent event) noexcept {
  switch (event) {
  case HardwareEvent::INSTRUCTIONS:
    return "instructions";
  case HardwareEvent::BRANCH_MISSES:
    return "branch-misses";
  case HardwareEvent::L1D_LOAD_MISSES:
    return "L1-dcache-load-misses";
  }
  return "unknown";
}

/* ----------------------------- Constants ----------------------------- */

/// A reading whose counter was on the PMU for less than this share of the
/// time the thread ran is refused: the scaled count would rest more on the
/// assumption that the uncounted part looked like the counted part than on
/// the count. Above it the count is scaled and the share reported.
inline constexpr double MIN_RUN_FRACTION = 0.5;

/* ----------------------------- Reading ----------------------------- */

/// One count, with the share of the thread's time the counter was on the
/// PMU for.
struct Reading {
  double value = 0.0;       ///< The count (per call from perCall()), scaled by enabled/running
  double runFraction = 0.0; ///< Time running over time enabled: 1 throughout, 0 never on the PMU
  std::uint64_t raw = 0;    ///< The count as read, unscaled
  int readError = 0;        ///< Why reading the counter failed: its errno (0: it was read)

  /** @return True when the counter ran at least MIN_RUN_FRACTION of the time. */
  [[nodiscard]] bool counted() const noexcept { return runFraction >= MIN_RUN_FRACTION; }

  /**
   * @brief Why this reading cannot be used, or an empty string when it can.
   * @param zeroIsImpossible True only when a zero is impossible whatever the
   *        code under test does (any code retires instructions), so a zero can
   *        only be a counter that did not count. Never true for a count whose
   *        size is what the test checks, such as the mispredictions of a branch
   *        an optimizer may have removed: there a zero from a counter that ran
   *        is a result, for the test's assertions to judge.
   */
  [[nodiscard]] std::string whyNotCounted(bool zeroIsImpossible) const {
    if (readError != 0) {
      return std::string("reading the counter failed: ") + std::strerror(readError);
    }
    if (!counted()) {
      return "the counter was on the PMU for " +
             std::to_string(static_cast<int>(runFraction * 100.0)) +
             "% of the time the thread ran (a hybrid processor counts an event on one kind of core "
             "only, and a PMU with more events open than counters takes turns): pin the run to one "
             "core of the counted kind";
    }
    if (zeroIsImpossible && raw == 0) {
      return "the counter ran and counted nothing for work that cannot count zero";
    }
    return {};
  }
};

/// The reasons in @p reasons that are not empty, joined with "; ": one
/// string for a test that skips on any of several readings.
inline std::string joinReasons(std::initializer_list<std::string> reasons) {
  std::string joined;
  for (const std::string& reason : reasons) {
    if (reason.empty()) {
      continue;
    }
    joined += (joined.empty() ? "" : "; ") + reason;
  }
  return joined;
}

/// " (counted N% of the time)" when @p reading was scaled, else empty, for
/// a printed figure.
inline std::string scalingNote(const Reading& reading) {
  if (reading.runFraction >= 0.999) {
    return {};
  }
  return " (counted " + std::to_string(static_cast<int>(reading.runFraction * 100.0)) +
         "% of the time)";
}

#ifdef __linux__
/**
 * @brief Why opening a counter for @p event failed with errno @p err, with
 *        the cause the error and @p paranoid (the text of
 *        /proc/sys/kernel/perf_event_paranoid, empty when it could not be
 *        read) can tell.
 *
 * A refusal (EACCES, EPERM) names the setting only at a level above 2, where
 * the kernel refuses an unprivileged process; at 2 or lower the setting lets
 * a user count its own process, so the refusal came from something else; with
 * no level read, no cause is named. An event the PMU lacks (ENOENT,
 * EOPNOTSUPP, ENODEV) is said so; any other error is given alone.
 */
inline std::string openFailure(HardwareEvent event, int err, const std::string& paranoid) {
  std::string text =
      std::string("perf_event_open for ") + toString(event) + ": " + std::strerror(err);
  if (err == EACCES || err == EPERM) {
    std::istringstream setting(paranoid);
    int level = 0;
    if (!(setting >> level)) {
      return text;
    }
    if (level > 2) {
      return text + " (kernel.perf_event_paranoid=" + std::to_string(level) +
             "; 2 or lower lets a user count its own process)";
    }
    return text + " (kernel.perf_event_paranoid=" + std::to_string(level) +
           " lets a user count its own process: something else refused it, such as a "
           "container's seccomp profile or a security module)";
  }
  if (err == ENOENT || err == EOPNOTSUPP || err == ENODEV) {
    return text + " (this processor's PMU has no such event)";
  }
  return text;
}
#endif

/* ----------------------------- HardwareCounter ----------------------------- */

/**
 * @brief A counter for one hardware event on the calling thread's user-space
 *        work, opened on construction.
 * @note NOT RT-safe: a system call to open, and three per count.
 */
class HardwareCounter {
public:
  explicit HardwareCounter(HardwareEvent event);
  ~HardwareCounter();
  HardwareCounter(const HardwareCounter&) = delete;
  HardwareCounter& operator=(const HardwareCounter&) = delete;

  /** @return True when the counter opened and count() can be used. */
  [[nodiscard]] bool isOpen() const noexcept { return fd_ >= 0; }

  /** @return Why the counter did not open; empty when it did. */
  [[nodiscard]] const std::string& failure() const noexcept { return failure_; }

  /**
   * @brief The event's count over one run of @p op, with the share of the
   *        thread's time the counter was on the PMU for.
   * @return A reading; empty (never counted) when the counter is not open,
   *         and empty with readError set when reading it failed.
   */
  template <typename Op> Reading count(Op&& op) {
    Reading reading;
#ifdef __linux__
    if (fd_ < 0) {
      op();
      return reading;
    }
    // The count resets; the two times only accumulate, so the window's
    // share is the difference of two readings around it.
    std::array<std::uint64_t, 3> before{};
    std::array<std::uint64_t, 3> after{};
    ::ioctl(fd_, PERF_EVENT_IOC_RESET, 0);
    const int READ_BEFORE = readCounter(before);
    ::ioctl(fd_, PERF_EVENT_IOC_ENABLE, 0);
    op();
    ::ioctl(fd_, PERF_EVENT_IOC_DISABLE, 0);
    reading.readError = READ_BEFORE != 0 ? READ_BEFORE : readCounter(after);
    if (reading.readError != 0) {
      return reading;
    }
    const std::uint64_t ENABLED = after[1] - before[1];
    const std::uint64_t RUNNING = after[2] - before[2];
    reading.raw = after[0];
    if (ENABLED == 0 || RUNNING == 0) {
      return reading;
    }
    reading.runFraction = static_cast<double>(RUNNING) / static_cast<double>(ENABLED);
    reading.value = static_cast<double>(after[0]) / reading.runFraction;
    return reading;
#else
    op();
    return reading;
#endif
  }

  /**
   * @brief The event's count per call over @p calls calls of @p op, after one
   *        call that is not counted and warms the caches and the allocator.
   */
  template <typename Op> Reading perCall(int calls, Op&& op) {
    op();
    Reading reading = count([&] {
      for (int call = 0; call < calls; ++call) {
        op();
      }
    });
    reading.value /= static_cast<double>(calls);
    return reading;
  }

private:
#ifdef __linux__
  /// Read the count, the time enabled and the time running, in that order.
  /// @return 0, or why the read failed: its errno, or EIO for a short read.
  int readCounter(std::array<std::uint64_t, 3>& out) const noexcept {
    const ssize_t GOT = ::read(fd_, out.data(), sizeof(out));
    if (GOT == static_cast<ssize_t>(sizeof(out))) {
      return 0;
    }
    return GOT < 0 ? errno : EIO;
  }
#endif

  int fd_ = -1;
  std::string failure_;
};

/* ----------------------------- HardwareCounter Methods ----------------------------- */

#ifdef __linux__

inline HardwareCounter::HardwareCounter(HardwareEvent event) {
  perf_event_attr attr{};
  attr.type = PERF_TYPE_HARDWARE;
  attr.size = sizeof(attr);
  switch (event) {
  case HardwareEvent::INSTRUCTIONS:
    attr.config = PERF_COUNT_HW_INSTRUCTIONS;
    break;
  case HardwareEvent::BRANCH_MISSES:
    attr.config = PERF_COUNT_HW_BRANCH_MISSES;
    break;
  case HardwareEvent::L1D_LOAD_MISSES:
    attr.type = PERF_TYPE_HW_CACHE;
    attr.config = PERF_COUNT_HW_CACHE_L1D | (PERF_COUNT_HW_CACHE_OP_READ << 8) |
                  (PERF_COUNT_HW_CACHE_RESULT_MISS << 16);
    break;
  }
  attr.disabled = 1;
  attr.exclude_kernel = 1;
  attr.exclude_hv = 1;
  attr.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;

  // This thread (pid 0), any CPU (-1), no group, no flags.
  const long FD = ::syscall(SYS_perf_event_open, &attr, 0, -1, -1, 0);
  if (FD >= 0) {
    fd_ = static_cast<int>(FD);
    return;
  }

  const int ERR = errno;
  std::ifstream setting("/proc/sys/kernel/perf_event_paranoid");
  std::string paranoid;
  std::getline(setting, paranoid);
  failure_ = openFailure(event, ERR, paranoid);
}

inline HardwareCounter::~HardwareCounter() {
  if (fd_ >= 0) {
    ::close(fd_);
  }
}

#else

inline HardwareCounter::HardwareCounter(HardwareEvent event)
    : failure_(std::string("no hardware counter for ") + toString(event) +
               ": perf_event_open is Linux only") {}

inline HardwareCounter::~HardwareCounter() = default;

#endif

} // namespace test
} // namespace demo
} // namespace bench
} // namespace vernier

#endif // VERNIER_DEMO_HARDWARECOUNTER_HPP
