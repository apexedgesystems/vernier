/**
 * @file ProfilerReadinessDescriptors_dTest.cpp
 * @brief Component tests for what the readiness processes inherit: an owned
 * helper and a bounded probe's program hold none of this process's
 * descriptors but their standard streams.
 *
 * Each case opens a pipe whose ends stay open across exec, as a benchmark's
 * own files, sockets and copies of its streams do, then starts ls on
 * /proc/self/fd as the helper or as the program: it lists the descriptors it
 * holds, among them the directory it reads them from, at the lowest free
 * number. Once with close_range(2), and once, in a process of its own, with
 * close_range refused, as on a kernel before 5.9 or under a container
 * profile that lacks it: there the descriptors are closed one by one from
 * the /proc/self/fd list, and a start on a program that cannot run must
 * still be reported on the descriptor kept open for that.
 */

#include "src/bench/inc/ProfilerReadiness.hpp"

#include "src/bench/utst/ReadinessFixtures.hpp"

#include <gtest/gtest.h>

#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

#ifdef __linux__
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#endif

#include <cerrno>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <sstream>
#include <string>

using vernier::bench::HelperStart;
using vernier::bench::OwnedHelper;
using vernier::bench::ProbeResult;
using vernier::bench::ReadinessContext;
using vernier::bench::runBoundedProbe;
using vernier::bench::test::FakeToolDir;

namespace {

/** @brief What ls holds when nothing else reaches it: its streams and its directory. */
const std::set<int> ONLY_ITS_OWN = {0, 1, 2, 3};

/** @brief A pipe whose two ends stay open across exec, from descriptor 200 up. */
class InheritablePipe {
public:
  InheritablePipe() {
    int fds[2] = {-1, -1};
    if (::pipe(fds) != 0) {
      return;
    }
    // F_DUPFD, unlike F_DUPFD_CLOEXEC, leaves the copy open across exec.
    readEnd_ = ::fcntl(fds[0], F_DUPFD, 200);
    writeEnd_ = ::fcntl(fds[1], F_DUPFD, 200);
    ::close(fds[0]);
    ::close(fds[1]);
  }
  ~InheritablePipe() {
    for (const int FD : {readEnd_, writeEnd_}) {
      if (FD >= 0) {
        ::close(FD);
      }
    }
  }
  InheritablePipe(const InheritablePipe&) = delete;
  InheritablePipe& operator=(const InheritablePipe&) = delete;

  [[nodiscard]] bool ok() const { return readEnd_ >= 0 && writeEnd_ >= 0; }

private:
  int readEnd_ = -1;
  int writeEnd_ = -1;
};

/** @brief The descriptor numbers in ls's one-per-line listing; -1 for a line that is not one. */
std::set<int> listed(const std::string& listing) {
  std::set<int> numbers;
  std::istringstream lines(listing);
  for (std::string line; std::getline(lines, line);) {
    char* end = nullptr;
    const long NUMBER = std::strtol(line.c_str(), &end, 10);
    numbers.insert(!line.empty() && *end == '\0' ? static_cast<int>(NUMBER) : -1);
  }
  return numbers;
}

/** @brief What ls, started as an owned helper, holds; @p text gets its listing, or why none. */
std::set<int> helperHolds(std::string& text) {
  const FakeToolDir DIR;
  if (!DIR.ok()) {
    text = "no scratch directory";
    return {};
  }
  const std::string LISTING = DIR.path() + "/fds.txt";
  OwnedHelper helper;
  // ls ends by itself; the grace only bounds the wait for that.
  const HelperStart START = helper.start({"/bin/ls", "/proc/self/fd"}, LISTING, "", 5000);
  if (!START.exitedEarly || !START.statusObtained || !WIFEXITED(START.waitStatus) ||
      WEXITSTATUS(START.waitStatus) != 0) {
    text = "ls did not run to its end as a helper: errno " + std::to_string(START.spawnErrno) +
           " " + START.errorTail;
    return {};
  }
  std::ifstream in(LISTING);
  std::stringstream listing;
  listing << in.rdbuf();
  text = listing.str();
  return listed(text);
}

/** @brief What ls, run as a probe's program, holds; @p text gets its listing, or why none. */
std::set<int> programHolds(std::string& text) {
  const ProbeResult PROBE =
      runBoundedProbe({"/bin/ls", "/proc/self/fd"}, 5000, ReadinessContext::capture());
  if (!PROBE.succeeded()) {
    text = "ls did not run to its end as a probe's program: errno " +
           std::to_string(PROBE.spawnErrno) + " " + PROBE.describe() + " " + PROBE.output;
    return {};
  }
  text = PROBE.output;
  return listed(text);
}

/** @brief Why close_range(2) cannot be refused here, or "" when it can. */
std::string closeRangeCannotBeRefused() {
#if defined(__linux__) && defined(SYS_close_range)
  std::ifstream actions("/proc/sys/kernel/seccomp/actions_avail");
  std::string text;
  std::getline(actions, text);
  return text.find("errno") == std::string::npos ? "seccomp cannot make a call fail here" : "";
#else
  return "this system has no close_range(2) to refuse";
#endif
}

/**
 * @brief From now on close_range(2) fails with ENOSYS, for this process and
 * every process it starts. Seccomp, no privilege needed; false when the
 * filter cannot be installed.
 */
bool refuseCloseRange() {
#if defined(__linux__) && defined(SYS_close_range)
  sock_filter filter[] = {
      BPF_STMT(BPF_LD | BPF_W | BPF_ABS, static_cast<__u32>(offsetof(seccomp_data, nr))),
      BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_close_range, 0, 1),
      BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | static_cast<__u32>(ENOSYS)),
      BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
  };
  const sock_fprog PROGRAM{static_cast<unsigned short>(sizeof(filter) / sizeof(filter[0])), filter};
  return ::prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) == 0 &&
         ::prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &PROGRAM) == 0;
#else
  return false;
#endif
}

/** @brief A program that does not exist. */
constexpr const char* ABSENT = "/nonexistent/vernier-program";

/** @brief Whether a helper started on ABSENT is reported unstarted, with the exec's ENOENT. */
bool helperReportsWhatCannotRun() {
  OwnedHelper helper;
  const HelperStart START = helper.start({ABSENT}, "", "", 200);
  return !START.started && START.spawnErrno == ENOENT;
}

/** @brief Whether a probe on ABSENT is reported unstarted, with the exec's ENOENT. */
bool programReportsWhatCannotRun() {
  const ProbeResult PROBE = runBoundedProbe({ABSENT}, 2000, ReadinessContext::capture());
  return !PROBE.started && PROBE.spawnErrno == ENOENT;
}

/**
 * @brief The body of a death test: with close_range refused, a pipe open
 * across exec, prints what @p holds lists and whether @p reports holds; exits
 * 0 when ls holds only its own and a program that cannot run is reported, so
 * the start report's end outlived the descriptors closed around it.
 */
[[noreturn]] void holdsOnlyItsOwnWithoutCloseRange(std::set<int> (*holds)(std::string&),
                                                   bool (*reports)()) {
  if (!refuseCloseRange()) {
    std::fprintf(stderr, "close_range could not be refused\n");
    std::_Exit(3);
  }
  const InheritablePipe PIPE;
  std::string text;
  const std::set<int> HELD = PIPE.ok() ? holds(text) : std::set<int>{};
  const bool REPORTED = reports();
  std::fprintf(stderr, "listed:");
  for (const int FD : HELD) {
    std::fprintf(stderr, " %d", FD);
  }
  std::fprintf(stderr, "\n%s\n", text.c_str());
  std::fprintf(stderr, REPORTED ? "a program that cannot run is reported\n"
                                : "a program that cannot run went unreported\n");
  const bool ONLY = HELD == ONLY_ITS_OWN;
  std::fprintf(stderr, ONLY ? "it holds only its own\n" : "it holds more than its own\n");
  std::_Exit(ONLY && REPORTED ? 0 : 1);
}

} // namespace

/**
 * @test A helper holds its three streams and nothing else of this process's;
 * without close_range too, where a start on a program that cannot run is
 * still reported
 */
TEST(ReadinessOwnedHelper, HelperHoldsNoDescriptorOfThisProcess) {
  const InheritablePipe PIPE;
  ASSERT_TRUE(PIPE.ok());
  std::string text;
  EXPECT_EQ(helperHolds(text), ONLY_ITS_OWN) << text;
  const std::string UNAVAILABLE = closeRangeCannotBeRefused();
  if (!UNAVAILABLE.empty()) {
    GTEST_SKIP() << "without close_range: " << UNAVAILABLE;
  }
  const std::string SAVED = GTEST_FLAG_GET(death_test_style);
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(holdsOnlyItsOwnWithoutCloseRange(helperHolds, helperReportsWhatCannotRun),
              ::testing::ExitedWithCode(0), "it holds only its own")
      << "no close_range";
  GTEST_FLAG_SET(death_test_style, SAVED);
}

/**
 * @test A probe's program holds its three streams and nothing else of this
 * process's; without close_range too, where a probe on a program that cannot
 * run is still reported
 */
TEST(ReadinessProbes, ProgramHoldsNoDescriptorOfThisProcess) {
  const InheritablePipe PIPE;
  ASSERT_TRUE(PIPE.ok());
  std::string text;
  EXPECT_EQ(programHolds(text), ONLY_ITS_OWN) << text;
  const std::string UNAVAILABLE = closeRangeCannotBeRefused();
  if (!UNAVAILABLE.empty()) {
    GTEST_SKIP() << "without close_range: " << UNAVAILABLE;
  }
  const std::string SAVED = GTEST_FLAG_GET(death_test_style);
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(holdsOnlyItsOwnWithoutCloseRange(programHolds, programReportsWhatCannotRun),
              ::testing::ExitedWithCode(0), "it holds only its own")
      << "no close_range";
  GTEST_FLAG_SET(death_test_style, SAVED);
}
