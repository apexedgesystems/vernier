/**
 * @file HardwareCounter_uTest.cpp
 * @brief Unit tests for the examples' hardware counter (HardwareCounter.hpp):
 *        the reason it gives when it cannot open.
 *
 * Notes:
 *  - openFailure() is read with each error and each setting it tells apart.
 *  - One case opens a real counter in a child process whose seccomp filter
 *    refuses perf_event_open with EPERM, as a container's default profile
 *    refuses it, and reads the counter's own reason, given this machine's
 *    kernel.perf_event_paranoid. It takes a few milliseconds.
 *  - Linux only, as the counter is.
 */

#include "src/bench/demo/examples/utst/HardwareCounter.hpp"

#include <gtest/gtest.h>

#ifdef __linux__
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstddef>
#include <cstring>

#include <fstream>
#include <iterator>
#include <sstream>
#include <string>

using vernier::bench::demo::test::HardwareCounter;
using vernier::bench::demo::test::HardwareEvent;
using vernier::bench::demo::test::openFailure;

namespace {

/// What openFailure() says of an unprivileged process's own count on a
/// setting at or below 2, which allows it.
const char* const ALLOWED = " lets a user count its own process: something else refused it, such "
                            "as a container's seccomp profile or a security module)";

/// What it says on a setting above 2, which refuses it.
const char* const REFUSING = "; 2 or lower lets a user count its own process)";

/**
 * @brief The failure() of a counter for instructions opened in a child
 *        process whose seccomp filter refuses perf_event_open with EPERM;
 *        false, with why in @p failure, when the child could not run so.
 *        The filter reads the system call's number alone: the child makes no
 *        call through another architecture's table.
 */
bool failureUnderFilter(std::string& failure) {
  int ends[2];
  if (::pipe(ends) != 0) {
    failure = std::string("pipe: ") + std::strerror(errno);
    return false;
  }
  const pid_t CHILD = ::fork();
  if (CHILD < 0) {
    failure = std::string("fork: ") + std::strerror(errno);
    return false;
  }
  if (CHILD == 0) {
    ::close(ends[0]);
    sock_filter filter[] = {
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, nr)),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_perf_event_open, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | (EPERM & SECCOMP_RET_DATA)),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
    };
    sock_fprog program{static_cast<unsigned short>(std::size(filter)), filter};
    if (::prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 ||
        ::prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &program) != 0) {
      ::_exit(3);
    }
    const HardwareCounter COUNTER(HardwareEvent::INSTRUCTIONS);
    const std::string TEXT = COUNTER.isOpen() ? "the counter opened" : COUNTER.failure();
    const bool WRITTEN =
        ::write(ends[1], TEXT.data(), TEXT.size()) == static_cast<ssize_t>(TEXT.size());
    ::_exit(WRITTEN ? 0 : 4);
  }
  ::close(ends[1]);
  char buffer[512];
  for (ssize_t got = 0; (got = ::read(ends[0], buffer, sizeof(buffer))) > 0;) {
    failure.append(buffer, static_cast<std::size_t>(got));
  }
  ::close(ends[0]);
  int status = 0;
  if (::waitpid(CHILD, &status, 0) != CHILD || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    failure =
        "the child could not install the filter or report (status " + std::to_string(status) + ")";
    return false;
  }
  return true;
}

} // namespace

/* ----------------------------- openFailure ----------------------------- */

/**
 * @test A refusal names kernel.perf_event_paranoid as its cause only at a
 * level above 2, where the kernel refuses an unprivileged process; at 2 or
 * lower the setting lets a user count its own process, so the reason says
 * that something else refused it.
 */
TEST(HardwareCounterTest, RefusalNamesTheSettingOnlyAboveTwo) {
  const std::string DENIED = "perf_event_open for instructions: Permission denied";
  const std::string NOT_PERMITTED = "perf_event_open for instructions: Operation not permitted";
  EXPECT_EQ(openFailure(HardwareEvent::INSTRUCTIONS, EACCES, "3\n"),
            DENIED + " (kernel.perf_event_paranoid=3" + REFUSING);
  EXPECT_EQ(openFailure(HardwareEvent::INSTRUCTIONS, EPERM, "4\n"),
            NOT_PERMITTED + " (kernel.perf_event_paranoid=4" + REFUSING);
  EXPECT_EQ(openFailure(HardwareEvent::INSTRUCTIONS, EPERM, "2\n"),
            NOT_PERMITTED + " (kernel.perf_event_paranoid=2" + ALLOWED);
  EXPECT_EQ(openFailure(HardwareEvent::INSTRUCTIONS, EACCES, "1\n"),
            DENIED + " (kernel.perf_event_paranoid=1" + ALLOWED);
  EXPECT_EQ(openFailure(HardwareEvent::INSTRUCTIONS, EPERM, "-1\n"),
            NOT_PERMITTED + " (kernel.perf_event_paranoid=-1" + ALLOWED);
}

/**
 * @test A refusal with no level read (the setting unreadable, or not a
 * number) names no cause.
 */
TEST(HardwareCounterTest, RefusalWithNoLevelReadNamesNoCause) {
  EXPECT_EQ(openFailure(HardwareEvent::INSTRUCTIONS, EPERM, ""),
            "perf_event_open for instructions: Operation not permitted");
  EXPECT_EQ(openFailure(HardwareEvent::INSTRUCTIONS, EACCES, "unset\n"),
            "perf_event_open for instructions: Permission denied");
}

/**
 * @test An event the PMU lacks is said so, whatever the setting; any other
 * error is given alone.
 */
TEST(HardwareCounterTest, MissingEventIsThePmusAndOtherErrorsStandAlone) {
  for (const int ERR : {ENOENT, EOPNOTSUPP, ENODEV}) {
    EXPECT_EQ(openFailure(HardwareEvent::BRANCH_MISSES, ERR, "4\n"),
              std::string("perf_event_open for branch-misses: ") + std::strerror(ERR) +
                  " (this processor's PMU has no such event)");
  }
  EXPECT_EQ(openFailure(HardwareEvent::BRANCH_MISSES, EINVAL, "4\n"),
            "perf_event_open for branch-misses: Invalid argument");
}

/* ----------------------------- HardwareCounter ----------------------------- */

/**
 * @test A counter whose open a seccomp filter refuses with EPERM, as a
 * container's default profile refuses it, gives that error and this
 * machine's kernel.perf_event_paranoid, which it names as the cause only
 * above 2.
 */
TEST(HardwareCounterTest, OpenRefusedByAFilterNamesTheSettingOnlyAboveTwo) {
  std::string paranoid;
  {
    std::ifstream setting("/proc/sys/kernel/perf_event_paranoid");
    std::getline(setting, paranoid);
  }
  int level = 0;
  if (!(std::istringstream(paranoid) >> level)) {
    GTEST_SKIP() << "kernel.perf_event_paranoid cannot be read here";
  }
  std::string failure;
  ASSERT_TRUE(failureUnderFilter(failure)) << failure;
  EXPECT_EQ(failure, "perf_event_open for instructions: Operation not permitted "
                     "(kernel.perf_event_paranoid=" +
                         std::to_string(level) + (level > 2 ? REFUSING : ALLOWED));
}

#endif
