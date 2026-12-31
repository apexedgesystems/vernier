/**
 * @file ReadinessFixtureRun_uTest.cpp
 * @brief Runs of the readiness fixture benchmarks: what a run with a profile
 * request reports and how it ends.
 *
 * Each test starts ReadinessFixtureTarget (two cases built with the profiler
 * guard and one built without it), ReadinessCustomMainTarget (a benchmark
 * with its own main()), ReadinessGpuMainTarget (its cases with
 * PERF_GPU_MAIN()) or RunStatusTarget (a program linked with libbench
 * that ends as its argument says) as a user does, in a working directory of
 * its own, with PATH set to a FakeToolDir that holds only the fakes the test
 * installs (ReadinessFixtures.hpp), with every setting that could change a
 * decision removed from the environment, and with FAKE_LOG naming the log the
 * fakes append their invocations to. It checks what the doctor and the run
 * print for the same request, the run's exit status, what the run leaves in
 * its working directory and what the fakes were asked to do. Every run's
 * command line, exit status and output are printed, so a failure shows them.
 * heaptrack's collection path is run with HeaptrackPreloadStandIn preloaded,
 * a library of heaptrack's preload library's name that records nothing, and
 * under the real heaptrack where one is installed.
 */

#include "src/bench/inc/ProfilerReadiness.hpp"
#include "src/bench/utst/GperfProfileRecords.hpp"
#include "src/bench/utst/JemallocProfilingCheck.hpp"
#include "src/bench/utst/ReadinessFixtures.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <sys/types.h>
#include <sys/wait.h>

#include <algorithm>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <regex>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#ifndef VERNIER_READINESS_FIXTURE_TARGET
#error "VERNIER_READINESS_FIXTURE_TARGET must name the ReadinessFixtureTarget binary"
#endif
#ifndef VERNIER_READINESS_CUSTOM_MAIN_TARGET
#error "VERNIER_READINESS_CUSTOM_MAIN_TARGET must name the ReadinessCustomMainTarget binary"
#endif
#ifndef VERNIER_RUN_STATUS_TARGET
#error "VERNIER_RUN_STATUS_TARGET must name the RunStatusTarget binary"
#endif
#ifndef VERNIER_BENCH_CLI
#error "VERNIER_BENCH_CLI must name where the build puts the bench CLI"
#endif
#ifndef VERNIER_READINESS_HEAP_BUILT
#error "VERNIER_READINESS_HEAP_BUILT must be 1 when heap profiling is compiled in, else 0"
#endif
#ifndef VERNIER_HEAPTRACK_PRELOAD_STAND_IN
#error "VERNIER_HEAPTRACK_PRELOAD_STAND_IN must name the HeaptrackPreloadStandIn library"
#endif

using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::StartsWith;
using vernier::bench::detail::shellQuote;
using vernier::bench::test::csvRows;
using vernier::bench::test::FakeToolDir;
using vernier::bench::test::noProfilingJemalloc;
using vernier::bench::test::readText;
using vernier::bench::test::recordedPeriodUs;
using vernier::bench::test::recordedSamples;

namespace {

/// The benchmark with two guarded cases and one bare case.
constexpr const char* FIXTURE = VERNIER_READINESS_FIXTURE_TARGET;

/// The benchmark with its own main().
constexpr const char* CUSTOM_MAIN = VERNIER_READINESS_CUSTOM_MAIN_TARGET;

/// The mains that read the GPU flags: the benchmark's own and, where the CUDA
/// library is built, PERF_GPU_MAIN(), each with the same cases.
constexpr const char* GPU_FLAG_MAINS[] = {
    CUSTOM_MAIN,
#ifdef VERNIER_READINESS_GPU_MAIN_TARGET
    VERNIER_READINESS_GPU_MAIN_TARGET,
#endif
};

/// The program that ends as its first argument says.
constexpr const char* RUN_STATUS = VERNIER_RUN_STATUS_TARGET;

/// Where the build puts the bench CLI; the file exists only where it builds it.
constexpr const char* BENCH_CLI = VERNIER_BENCH_CLI;

/// Heap profiling is compiled into libbench (VERNIER_LINK_TCMALLOC=ON).
constexpr bool HEAP_BUILT = VERNIER_READINESS_HEAP_BUILT != 0;

/// A library of the file name heaptrack's preload library has, which records nothing.
constexpr const char* HEAPTRACK_STAND_IN = VERNIER_HEAPTRACK_PRELOAD_STAND_IN;

/// The fixtures are built with a sanitizer jemalloc does not profile under,
/// as this test is: the address or thread sanitizer, whose allocator serves
/// the program, or clang's undefined-behaviour sanitizer, whose runtime,
/// linked into the program, keeps a preloaded jemalloc from taking
/// MALLOC_CONF.
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
constexpr bool SANITIZED = true;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) ||                         \
    __has_feature(undefined_behavior_sanitizer)
constexpr bool SANITIZED = true;
#else
constexpr bool SANITIZED = false;
#endif
#else
constexpr bool SANITIZED = false;
#endif

/// The fixtures are built with the address or the thread sanitizer, whose
/// runtime, linked into the program, defines the malloc family there: the
/// program's allocations reach it, never heaptrack's preload, through which
/// heaptrack records them.
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
constexpr bool MALLOC_SANITIZED = true;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
constexpr bool MALLOC_SANITIZED = true;
#else
constexpr bool MALLOC_SANITIZED = false;
#endif
#else
constexpr bool MALLOC_SANITIZED = false;
#endif

/// The options bench run sets for jemalloc, before the dumps' prefix.
constexpr const char* JEMALLOC_OPTIONS = "prof:true,prof_final:true,prof_accum:true";

/// What the fake perf logs after its own directory for a run's launch, up to the pid.
constexpr const char* PERF_STAT =
    "/perf stat -e cpu-cycles,instructions,branches,branch-misses,cache-misses -p ";

/// Fast runs: the tests measure nothing that matters here.
const std::vector<std::string> QUICK = {"--cycles", "50", "--repeats", "2", "--warmup", "0"};

/// Settings removed from a run's environment, so the test alone decides.
const std::vector<std::string> UNSET = {"BENCH_SUDO",
                                        "PERF_BPF",
                                        "PERF_BPF_SUDO",
                                        "PERF_BPF_SCRIPTS",
                                        "PERF_BPF_FMT",
                                        "PERF_BPF_OUT",
                                        "VERNIER_EXTERNAL_WRAP",
                                        "VERNIER_EXTERNAL_WRAP_DIR",
                                        "FAKE_SUDO_DENY",
                                        "LD_PRELOAD",
                                        "MALLOC_CONF",
                                        "CPUPROFILE_FREQUENCY",
                                        "CPUPROFILE",
                                        "CPUPROFILE_REALTIME",
                                        "HEAPPROFILE"};

/// @p args followed by QUICK.
std::vector<std::string> quick(std::vector<std::string> args) {
  args.insert(args.end(), QUICK.begin(), QUICK.end());
  return args;
}

/// How often @p needle occurs in @p text, counting from the end of each match.
std::size_t countOf(const std::string& text, const std::string& needle) {
  std::size_t count = 0;
  for (std::size_t at = text.find(needle); at != std::string::npos;
       at = text.find(needle, at + needle.size())) {
    ++count;
  }
  return count;
}

/// The names in @p dir that end with @p suffix, as the shell's *<suffix> finds them.
std::vector<std::string> namesEndingWith(const std::string& dir, const std::string& suffix) {
  std::vector<std::string> names;
  std::error_code ec;
  for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
    const std::string NAME = entry.path().filename().string();
    if (NAME.size() >= suffix.size() &&
        NAME.compare(NAME.size() - suffix.size(), suffix.size(), suffix) == 0) {
      names.push_back(NAME);
    }
  }
  return names;
}

/**
 * @brief The selected row's @p field in the doctor's JSON, with its escaped
 * quotes, backslashes, newlines and tabs read; empty when the document has no
 * selected row or the row has no such field.
 */
std::string selectedField(const std::string& json, const std::string& field) {
  const std::size_t ROW = json.find("\"selected\": {");
  const std::string KEY = "\"" + field + "\": \"";
  const std::size_t AT = ROW == std::string::npos ? ROW : json.find(KEY, ROW);
  if (AT == std::string::npos) {
    return "";
  }
  std::string value;
  for (std::size_t i = AT + KEY.size(); i < json.size() && json[i] != '"'; ++i) {
    if (json[i] == '\\' && i + 1 < json.size()) {
      ++i;
      value += json[i] == 'n' ? '\n' : (json[i] == 't' ? '\t' : json[i]);
    } else {
      value += json[i];
    }
  }
  return value;
}

/// How one run of a fixture ended.
struct RunResult {
  int status = -1; ///< Its exit status; -1 when it did not exit.
  std::string out; ///< What it wrote to stdout.
  std::string err; ///< What it wrote to stderr.
};

/// A private PATH of fakes, a working directory, and runs of the fixtures in them.
class ReadinessFixtureRun : public ::testing::Test {
protected:
  void SetUp() override {
    ASSERT_TRUE(dir_.ok()) << "no temporary directory for the fakes";
    work_ = dir_.makeDirectory("work");
  }

  /**
   * @brief Run @p program with @p args in work_, with PATH set to the fakes'
   * directory alone, FAKE_LOG to their log, UNSET removed and env_ added, and
   * print what it did.
   */
  RunResult run(const std::vector<std::string>& args, const std::string& program = FIXTURE) const {
    const std::string OUT = dir_.path() + "/run.out";
    const std::string ERR = dir_.path() + "/run.err";
    std::string command = "cd " + shellQuote(work_) + " && exec /usr/bin/env";
    for (const std::string& name : UNSET) {
      command += " -u " + name;
    }
    command +=
        " " + shellQuote("PATH=" + dir_.path()) + " " + shellQuote("FAKE_LOG=" + dir_.logPath());
    for (const std::string& setting : env_) {
      command += " " + shellQuote(setting);
    }
    command += " " + shellQuote(program);
    for (const std::string& arg : args) {
      command += " " + shellQuote(arg);
    }
    command += " >" + shellQuote(OUT) + " 2>" + shellQuote(ERR);
    const int RAW = std::system(command.c_str());

    RunResult result;
    std::string ended = "could not be run";
    if (RAW != -1 && WIFEXITED(RAW)) {
      result.status = WEXITSTATUS(RAW);
      ended = "exit status " + std::to_string(result.status);
    } else if (RAW != -1 && WIFSIGNALED(RAW)) {
      ended = "ended by signal " + std::to_string(WTERMSIG(RAW));
    }
    result.out = readText(OUT);
    result.err = readText(ERR);
    std::cout << "run " << std::filesystem::path(program).filename().string() << ":";
    for (const std::string& setting : env_) {
      std::cout << ' ' << setting;
    }
    for (const std::string& arg : args) {
      std::cout << ' ' << arg;
    }
    std::cout << "\n"
              << ended << "\n--- stdout\n"
              << result.out << "\n--- stderr\n"
              << result.err << std::endl;
    return result;
  }

  /// The doctor's JSON document for the request @p args states.
  std::string doctorJson(std::vector<std::string> args) const {
    args.emplace_back("--profile-check-json");
    return run(args).out;
  }

  /// Why gperf cannot be tested in this build (its row is not ok: gperftools
  /// is not compiled into libbench); empty when it can.
  std::string gperfUnusable() const {
    const std::string JSON = doctorJson({});
    const std::string KEY = "\"name\": \"gperf\", \"status\": \"";
    const std::size_t AT = JSON.find(KEY);
    const std::string STATUS =
        AT == std::string::npos
            ? ""
            : JSON.substr(AT + KEY.size(), JSON.find('"', AT + KEY.size()) - AT - KEY.size());
    return STATUS == "ok" ? "" : "gperf is not usable in this build (" + STATUS + ")";
  }

  /**
   * @brief Fail for every fake tracer the log names ("pid=N") that still
   * runs, killing it, and for every pid a fake kill was asked to signal
   * ("kill -S N") that is not one of them.
   */
  void expectOwnedAndGone(const std::string& what) const {
    const std::string LOG = dir_.log();
    std::vector<std::string> pids;
    const std::regex PID("pid=([0-9]+)");
    for (std::sregex_iterator it(LOG.begin(), LOG.end(), PID), end; it != end; ++it) {
      pids.push_back((*it)[1].str());
    }
    for (const std::string& pid : pids) {
      const auto TRACER = static_cast<pid_t>(std::stol(pid));
      if (::kill(TRACER, 0) == 0) {
        (void)::kill(TRACER, SIGKILL);
        ADD_FAILURE() << what << ": tracer " << pid << " survived the run";
      }
    }
    const std::regex KILL("kill -[0-9]+ ([0-9]+)");
    for (std::sregex_iterator it(LOG.begin(), LOG.end(), KILL), end; it != end; ++it) {
      if (std::find(pids.begin(), pids.end(), (*it)[1].str()) == pids.end()) {
        ADD_FAILURE() << what << ": '" << (*it)[0].str() << "' signalled a pid it does not own";
      }
    }
  }

  FakeToolDir dir_;
  std::string work_;
  std::vector<std::string> env_; ///< Settings ("NAME=value") every later run gets.
};

} // namespace

/* ------------------------- Wrapped Tools, Unwrapped ------------------------- */

/**
 * @test valgrind is on PATH, so the doctor starts massif; the run is not under
 * valgrind, so it collects nothing and fails, printing the wrap command.
 */
TEST_F(ReadinessFixtureRun, MassifUnwrappedFails) {
  dir_.install("fake_valgrind.sh", "valgrind");
  const std::string DOCTOR = doctorJson({"--profile", "massif", "--profile-args", "pages"});
  EXPECT_EQ(selectedField(DOCTOR, "status"), "ok") << "doctor status (the tool starts)";
  EXPECT_THAT(selectedField(DOCTOR, "message"),
              HasSubstr("valgrind starts massif with --pages-as-heap=yes"))
      << "doctor message";
  const std::string BEFORE_RUN = dir_.log();
  const RunResult RUN = run(quick({"--profile", "massif", "--profile-args", "pages"}));
  EXPECT_EQ(RUN.status, 4) << "run exit status";
  const std::string MESSAGE = "missing: massif collects only when valgrind's massif runs the "
                              "process, and valgrind does not run this one";
  const std::string HINT =
      "Wrap it: valgrind --tool=massif --fair-sched=try --pages-as-heap=yes "
      "--massif-out-file=./massif.out <this-binary> --profile massif --profile-args pages [...]; "
      "or run it with bench run "
      "--profile massif --profile-args pages, which wraps it.";
  EXPECT_THAT(RUN.err, HasSubstr("[FAIL] Profiler 'massif': " + MESSAGE + "\n   " + HINT +
                                 "\n   Nothing is collected for this request"))
      << "run notice";
  EXPECT_EQ(countOf(RUN.err, HINT), 1U) << "the wrap command, once for two guarded cases";
  EXPECT_THAT(RUN.err, HasSubstr("[profile]   massif: " + MESSAGE)) << "run-end report";
  EXPECT_THAT(namesEndingWith(work_, ".massif"), IsEmpty())
      << "folders left by a run that collected nothing";
  EXPECT_EQ(dir_.log(), BEFORE_RUN) << "valgrind runs started by the run (none)";
}

/**
 * @test heaptrack records /bin/true for the doctor; the run is not under
 * heaptrack, so it collects nothing and fails, printing the wrap command. In
 * a build with heap profiling the fixture loads tcmalloc, whose operator new
 * heaptrack's malloc hooks never see, so the doctor's row is a caveat that
 * says so instead.
 */
TEST_F(ReadinessFixtureRun, HeaptrackUnwrappedFails) {
  dir_.install("fake_heaptrack.sh", "heaptrack");
  const std::string DOCTOR = doctorJson({"--profile", "heaptrack"});
  if (HEAP_BUILT) {
    EXPECT_EQ(selectedField(DOCTOR, "status"), "warn") << "doctor status (tcmalloc is loaded)";
    EXPECT_EQ(selectedField(DOCTOR, "message"),
              "heaptrack records /bin/true, but libtcmalloc is loaded in this process: C++ "
              "allocations will be missing from its trace")
        << "doctor message";
    EXPECT_EQ(selectedField(DOCTOR, "hint"),
              "Use a build without tcmalloc (-DVERNIER_LINK_TCMALLOC=OFF, the default) and do "
              "not preload it.")
        << "doctor hint";
  } else {
    EXPECT_EQ(selectedField(DOCTOR, "status"), "ok") << "doctor status (heaptrack records)";
  }
  const RunResult RUN = run(quick({"--profile", "heaptrack"}));
  EXPECT_EQ(RUN.status, 4) << "run exit status";
  EXPECT_THAT(RUN.err,
              HasSubstr("[FAIL] Profiler 'heaptrack': missing: heaptrack collects only when "
                        "heaptrack runs the process, and heaptrack does not run this one\n"
                        "   Wrap it: heaptrack -o ./run <this-binary> --profile heaptrack [...]; "
                        "or run it with bench run --profile heaptrack, which wraps it.\n"))
      << "run notice";
  EXPECT_THAT(namesEndingWith(work_, ".heaptrack"), IsEmpty())
      << "folders left by a run that collected nothing";
}

/**
 * @test rocprof on PATH is never ok for the doctor; a run without its
 * injection fails, printing the wrap command, and creates no folder.
 */
TEST_F(ReadinessFixtureRun, RocprofUnwrappedFails) {
  dir_.install("fake_rocprof.sh", "rocprof");
  const std::string DOCTOR = doctorJson({"--profile", "rocprof", "--profile-args", "stats"});
  EXPECT_EQ(selectedField(DOCTOR, "status"), "warn") << "doctor status (never ok)";
  EXPECT_THAT(selectedField(DOCTOR, "message"),
              HasSubstr("unverified: AMD collection is not validated (legacy rocprof)"))
      << "doctor message";
  const RunResult RUN = run(quick({"--profile", "rocprof", "--profile-args", "stats"}));
  EXPECT_EQ(RUN.status, 4) << "run exit status";
  EXPECT_THAT(RUN.err,
              HasSubstr("[FAIL] Profiler 'rocprof': missing: rocprof collects only when rocprof "
                        "runs the process, and rocprof does not run this one\n"
                        "   Wrap it: rocprof --stats -o ./results.csv <this-binary> --profile "
                        "rocprof --profile-args stats [...]; bench run does not wrap rocprof.\n"))
      << "run notice";
  EXPECT_THAT(namesEndingWith(work_, ".rocprof"), IsEmpty())
      << "folders left by a run that collected nothing";
  EXPECT_EQ(dir_.log(), "") << "rocprof started by the doctor or the run (never)";
}

/**
 * @test The fixture is built without CUDA and knows nsight, ncu and
 * compute-sanitizer: the doctor reports each by its own tool, a run the tool
 * did not start fails with the command that captures it and starts nothing,
 * and a run under bench run's wrap is profiled by a passive profiler that
 * names the tool and the wrap's folder.
 */
TEST_F(ReadinessFixtureRun, GpuNamesOnACpuBuild) {
  for (const char* tool : {"nsys", "ncu", "compute-sanitizer"}) {
    dir_.install("fake_nvidia_tool.sh", tool);
  }
  const std::string DOCTOR = doctorJson({});
  for (const char* name : {"nsight", "ncu", "compute-sanitizer"}) {
    const std::string KEY = std::string{"\"name\": \""} + name + "\", \"status\": \"";
    const std::size_t AT = DOCTOR.find(KEY);
    const std::size_t END = AT == std::string::npos ? AT : DOCTOR.find('"', AT + KEY.size());
    const std::string MESSAGE = "\", \"message\": \"unverified: " + dir_.path() + "/";
    if (END == std::string::npos || DOCTOR.compare(END, MESSAGE.size(), MESSAGE) != 0) {
      ADD_FAILURE() << "no unverified inventory row for " << name;
    } else {
      EXPECT_EQ(DOCTOR.substr(AT + KEY.size(), END - AT - KEY.size()), "warn")
          << name << " inventory status";
    }
  }
  std::error_code ec;
  std::filesystem::remove(dir_.logPath(), ec);
  const RunResult RUN = run(quick({"--profile", "nsight"}));
  EXPECT_EQ(RUN.status, 4) << "unwrapped run exit status";
  EXPECT_THAT(RUN.err,
              HasSubstr("[FAIL] Profiler 'nsight': missing: nsight collects only when nsys starts "
                        "the process, and nsys did not start this one\n"
                        "   Wrap it: nsys profile -o ./profile -t cuda,nvtx --force-overwrite true "
                        "<this-binary> --profile nsight [...]; or run it with bench run --profile "
                        "nsight, which wraps it and writes the summary reports.\n"))
      << "unwrapped run notice";
  EXPECT_THAT(RUN.err,
              HasSubstr("[profile] --profile nsight failed; the run exits with status 4:\n"))
      << "run-end report";
  EXPECT_EQ(dir_.log(), "") << "fake log (a run starts no tool)";
  EXPECT_THAT(namesEndingWith(work_, ".nsight"), IsEmpty()) << "folders an unwrapped run made";

  const std::string WRAP_DIR = work_ + "/bench-out/ReadinessFixtureTarget.nsight";
  env_.emplace_back("VERNIER_EXTERNAL_WRAP=nsight");
  env_.push_back("VERNIER_EXTERNAL_WRAP_DIR=" + WRAP_DIR);
  const RunResult WRAPPED = run(quick({"--profile", "nsight", "--csv", "wrapped.csv"}));
  EXPECT_EQ(WRAPPED.status, 0) << "wrapped run exit status";
  EXPECT_THAT(WRAPPED.err,
              HasSubstr("[WARN] Profiler 'nsight': unverified: nsys started this process"))
      << "wrapped run notice";
  std::size_t named = 0;
  for (const auto& row : csvRows(work_ + "/wrapped.csv")) {
    const std::string TEST = row.at("test");
    if (TEST.size() >= 4 && TEST.compare(TEST.size() - 4, 4, "Bare") == 0) {
      EXPECT_EQ(row.at("profileTool"), "") << "profileTool of the bare case";
    } else {
      EXPECT_EQ(row.at("profileTool"), "nsight") << "profileTool of " << TEST;
      EXPECT_EQ(row.at("profileDir"), WRAP_DIR) << "profileDir of " << TEST;
      ++named;
    }
  }
  EXPECT_EQ(named, 2U) << "CSV rows naming the passive profiler";
}

/* ---------------------------- How a Run Ends ---------------------------- */

/**
 * @test An unknown name fails the run: one notice for the guarded cases, the
 * run-end report and exit status 4, and the CSV names no profiler. A run of
 * the bare case alone fails the same way.
 */
TEST_F(ReadinessFixtureRun, RunUnknownProfilerFails) {
  const RunResult RUN = run(quick({"--profile", "nosuch", "--csv", "run.csv"}));
  EXPECT_EQ(RUN.status, 4) << "run exit status";
  const std::string NOTICE = "[FAIL] Profiler 'nosuch': unknown profiler 'nosuch'\n   Available: ";
  EXPECT_THAT(RUN.err, HasSubstr(NOTICE)) << "run notice";
  EXPECT_EQ(countOf(RUN.err, NOTICE), 1U) << "notices for two guarded cases";
  EXPECT_THAT(RUN.err, HasSubstr("[profile] --profile nosuch failed; the run exits with status "
                                 "4:\n[profile]   nosuch: unknown profiler 'nosuch'\n"))
      << "run-end report";
  std::size_t rows = 0;
  for (const auto& row : csvRows(work_ + "/run.csv")) {
    EXPECT_EQ(row.at("profileTool"), "") << "profileTool of " << row.at("test");
    ++rows;
  }
  EXPECT_EQ(rows, 3U) << "CSV rows";
  const RunResult BARE =
      run(quick({"--profile", "nosuch", "--gtest_filter=ReadinessFixture.Bare"}));
  EXPECT_EQ(BARE.status, 4) << "exit status with only the bare case";
  EXPECT_THAT(BARE.err,
              HasSubstr("[profile] --profile nosuch failed; the run exits with status 4:"))
      << "run-end report (bare case)";
}

/** @test Without --profile nothing is decided or reported, and the run exits 0. */
TEST_F(ReadinessFixtureRun, UnprofiledRunExitsZero) {
  const RunResult RUN = run(quick({}));
  EXPECT_EQ(RUN.status, 0) << "run exit status";
  EXPECT_THAT(RUN.err, Not(HasSubstr("[profile]"))) << "run-end report or notice";
  EXPECT_THAT(RUN.err, Not(HasSubstr("Profiler '"))) << "run notice";
}

/** @test cupti is not a capture: its note, no failure and no notice, exit 0. */
TEST_F(ReadinessFixtureRun, CuptiNeedsNoProfile) {
  const RunResult RUN = run(quick({"--profile", "cupti"}));
  EXPECT_EQ(RUN.status, 0) << "run exit status";
  EXPECT_THAT(RUN.err, HasSubstr("[INFO] 'cupti' needs no --profile")) << "cupti note";
  EXPECT_THAT(RUN.err, Not(HasSubstr("[profile]"))) << "run-end report or notice";
  const RunResult BARE = run(quick({"--profile", "cupti", "--gtest_filter=ReadinessFixture.Bare"}));
  EXPECT_EQ(BARE.status, 0) << "exit status with only the bare case";
  EXPECT_THAT(BARE.err, Not(HasSubstr("[profile]"))) << "run-end report or notice (bare case)";
}

/**
 * @test --profile with only a case built without the guard: the run says
 * nothing was profiled, or, under the runner's wrap of that tool, that the
 * wrap recorded the whole process. Neither changes the exit status.
 */
TEST_F(ReadinessFixtureRun, NoProfilerCreatedNotice) {
  dir_.install("fake_perf.sh", "perf");
  const RunResult BARE = run(quick({"--profile", "perf", "--gtest_filter=ReadinessFixture.Bare"}));
  EXPECT_EQ(BARE.status, 0) << "run exit status";
  const std::string NOTICE = "[profile] --profile perf: no case that ran was built with the "
                             "profiler guard, so nothing was profiled.\n";
  EXPECT_THAT(BARE.err, HasSubstr(NOTICE)) << "notice";
  EXPECT_EQ(countOf(BARE.err, NOTICE), 1U) << "notices";
  EXPECT_EQ(dir_.log(), "") << "fake log (nothing decided or launched)";
  env_.emplace_back("VERNIER_EXTERNAL_WRAP=massif");
  const RunResult WRAPPED =
      run(quick({"--profile", "massif", "--gtest_filter=ReadinessFixture.Bare"}));
  EXPECT_EQ(WRAPPED.status, 0) << "wrapped run exit status";
  EXPECT_THAT(WRAPPED.err, HasSubstr("[profile] --profile massif: no case that ran was built with "
                                     "the profiler guard; the massif wrap still recorded the "
                                     "whole process.\n"))
      << "wrapped notice";
}

/**
 * @test A benchmark with its own main(), written as the advanced guide shows,
 * ends as PERF_MAIN() does: 0 unprofiled, 4 with a failed request, and the
 * tests' own status when a test fails as well.
 */
TEST_F(ReadinessFixtureRun, CustomMainReturnsTheRunStatus) {
  const RunResult PLAIN = run(quick({}), CUSTOM_MAIN);
  EXPECT_EQ(PLAIN.status, 0) << "exit status without --profile";
  const RunResult FAILED = run(quick({"--profile", "nosuch"}), CUSTOM_MAIN);
  EXPECT_EQ(FAILED.status, 4) << "exit status with a failed request";
  EXPECT_THAT(FAILED.err,
              HasSubstr("[profile] --profile nosuch failed; the run exits with status 4:\n"))
      << "run-end report";
  env_.emplace_back("READINESS_FIXTURE_FAIL=1");
  const RunResult BOTH = run(quick({"--profile", "nosuch"}), CUSTOM_MAIN);
  EXPECT_EQ(BOTH.status, 1) << "exit status with a failed test and a failed request";
  EXPECT_THAT(BOTH.err, HasSubstr("[profile] --profile nosuch failed; the run exits with the "
                                  "tests' status 1:\n"))
      << "run-end report";
}

/**
 * @test A limit the command line asks for that no GPU measurement reached
 * fails the run: a case that measures on the CPU alone and one that skips end
 * with status 4, a failed one with its own, and the run-end report names each
 * limit once. A listing, and a run that asks for no limit, report nothing. No
 * GPU is needed: every main that reads the GPU flags ends so. The nightly
 * component tests have no CUDA library, so not PERF_GPU_MAIN(); in the dev-cuda
 * service's debug build both mains run, for this case alone by
 * `ctest --test-dir build/native-linux-debug -R LimitsNoGpuMeasurement`.
 */
TEST_F(ReadinessFixtureRun, LimitsNoGpuMeasurementReachedFailTheRun) {
  env_.emplace_back("READINESS_FIXTURE_FAIL=1");
  const std::string UNREACHED =
      "[profile]   min-speedup: missing: a GPU measurement, so no speedup was checked\n"
      "[profile]   max-transfer-overhead: missing: a GPU measurement, so no transfer overhead was "
      "checked\n";
  for (const char* MAIN : GPU_FLAG_MAINS) {
    const auto LIMITED = [&](const std::string& selection) {
      return run(quick({"--min-speedup", "1000", "--max-transfer-overhead", "0", selection}), MAIN);
    };
    for (const auto& [CASE, STATUS] : std::vector<std::pair<std::string, int>>{
             {"Guarded", 4}, {"Skips", 4}, {"FailsOnRequest", 1}}) {
      const RunResult RUN = LIMITED("--gtest_filter=ReadinessCustomMain." + CASE);
      EXPECT_EQ(RUN.status, STATUS) << MAIN << " " << CASE;
      EXPECT_THAT(RUN.err, HasSubstr(UNREACHED)) << MAIN << " " << CASE;
      EXPECT_EQ(countOf(RUN.err, "min-speedup"), 1U) << MAIN << " " << CASE;
      EXPECT_EQ(countOf(RUN.err, "max-transfer-overhead"), 1U) << MAIN << " " << CASE;
    }
    const RunResult LISTED = LIMITED("--gtest_list_tests");
    EXPECT_EQ(LISTED.status, 0) << MAIN;
    EXPECT_THAT(LISTED.err, Not(HasSubstr("[profile]"))) << MAIN;
    const RunResult UNLIMITED = run(quick({"--gtest_filter=ReadinessCustomMain.Skips"}), MAIN);
    EXPECT_EQ(UNLIMITED.status, 0) << MAIN;
    EXPECT_THAT(UNLIMITED.err, Not(HasSubstr("[profile]"))) << MAIN;
  }
}

/**
 * @test The request the doctor fails because valgrind is not on PATH fails
 * the run: the notice says nothing is collected and the run will fail, the
 * run-end report repeats the doctor's message, and the run exits 4.
 */
TEST_F(ReadinessFixtureRun, MissingToolFailsTheRun) {
  const std::string DOCTOR = doctorJson({"--profile", "massif"});
  const std::string MESSAGE = selectedField(DOCTOR, "message");
  EXPECT_EQ(MESSAGE, "missing: valgrind not found on PATH") << "selected message";
  const RunResult RUN = run(quick({"--profile", "massif"}));
  EXPECT_EQ(RUN.status, 4) << "run exit status";
  const std::string NOTICE = "[FAIL] Profiler 'massif': " + MESSAGE + "\n   " +
                             selectedField(DOCTOR, "hint") +
                             "\n   Nothing is collected for this request; the run will fail "
                             "(exit status 4 if the tests pass).";
  EXPECT_THAT(RUN.err, HasSubstr(NOTICE)) << "run notice";
  EXPECT_EQ(countOf(RUN.err, NOTICE), 1U) << "notices for two guarded cases";
  EXPECT_THAT(RUN.err, HasSubstr("[profile] --profile massif failed; the run exits with status "
                                 "4:\n[profile]   massif: " +
                                 MESSAGE + "\n"))
      << "run-end report";
}

/* ----------------------------- bench run Under heaptrack ----------------------------- */

/**
 * @test bench run reads a real benchmark's end alike under a heaptrack that passes the
 * benchmark's exit status through, as heaptrack 1.5 does, and under one that exits 0 whatever
 * its program returns, as heaptrack 1.3's script does, where it takes the status from the shell
 * that waits on the benchmark. Tests that pass pass the run, its trace reported, and so does a
 * main() of its own that returns 0 without finishRun(); a failed test, a failed profile, the ABI
 * check's stop and an abort before finishRun() fail it with their status; so does a benchmark
 * that returns finishRun()'s 0 and then aborts in a destructor on its way out of main() or in
 * its static cleanup, or ends there with a status of its own.
 */
TEST_F(ReadinessFixtureRun, HeaptrackRunEndsAsTheBenchmarkDid) {
  std::error_code ec;
  const std::filesystem::path CLI = std::filesystem::canonical(BENCH_CLI, ec);
  if (ec) {
    GTEST_SKIP() << "the bench CLI is not built (" << BENCH_CLI
                 << "; VERNIER_BUILD_TOOLS on, with cargo, builds it): this test runs a benchmark "
                    "through bench run";
  }
  dir_.install("fake_heaptrack.sh", "heaptrack");
  dir_.link("/bin/bash", "bash");
  const std::string PASSED =
      "[bench] heaptrack wrote bench-out/RunStatusTarget.heaptrack/run.zst (";
  const std::string EXITED = "Error: the benchmark exited with status ";
  struct Ending {
    std::string mode;   ///< RunStatusTarget's mode.
    int status;         ///< bench run's exit status.
    std::string output; ///< What bench run prints, on stdout for a pass, else on stderr.
  };
  const std::vector<Ending> ENDINGS = {
      {"finish 0", 0, PASSED},
      {"return 0", 0, PASSED},
      {"finish 1", 1, EXITED + "1\n"},
      {"finish 0 nosuch", 1,
       "Error: the requested profile failed (the benchmark's report above says why); the "
       "benchmark exited with status 4\n"},
      {"abi", 1, EXITED + "3\n"},
      {"abort", 1, EXITED + "134\n"},
      {"finish-abort-local 0", 1, EXITED + "134\n"},
      {"finish-abort-static 0", 1, EXITED + "134\n"},
      {"finish-exit-local 5", 1, EXITED + "5\n"},
      {"finish-exit-late 5", 1, EXITED + "5\n"},
  };
  for (const char* HEAPTRACK : {"ok", "drops-status"}) {
    for (const Ending& ENDING : ENDINGS) {
      env_ = {std::string{"FAKE_HEAPTRACK_MODE="} + HEAPTRACK,
              "RUN_STATUS_TARGET_MODE=" + ENDING.mode};
      const RunResult RUN = run({"run", RUN_STATUS, "--profile", "heaptrack"}, CLI.string());
      const std::string WHAT = std::string{HEAPTRACK} + ", " + ENDING.mode;
      EXPECT_EQ(RUN.status, ENDING.status) << WHAT << ": bench run's exit status";
      EXPECT_THAT(ENDING.status == 0 ? RUN.out : RUN.err, HasSubstr(ENDING.output)) << WHAT;
    }
  }
}

/* ----------------------------- heaptrack Runs the Fixture ----------------------------- */

namespace {

/// What a run heaptrack runs prints when heaptrack was started by hand.
constexpr const char* HEAPTRACK_BY_HAND =
    "[heaptrack] wrapping detected; heaptrack writes its trace at process\n"
    "[heaptrack] exit, where its -o option points.\n";

/**
 * @brief The test (the case's name) and profileTool of each row of the CSV at
 * @p path, in the file's order.
 */
std::vector<std::pair<std::string, std::string>> profileTools(const std::string& path) {
  std::vector<std::pair<std::string, std::string>> tools;
  for (const auto& row : csvRows(path)) {
    tools.emplace_back(row.at("test"), row.at("profileTool"));
  }
  return tools;
}

/// Each case's row as profileTools() reads it when heaptrack profiles the guarded cases.
const std::vector<std::pair<std::string, std::string>> HEAPTRACK_ROWS = {
    {"ReadinessFixture.First", "heaptrack"},
    {"ReadinessFixture.Second", "heaptrack"},
    {"ReadinessFixture.Bare", ""}};

} // namespace

/**
 * @test A run with heaptrack's preload library mapped, as heaptrack maps it
 * into a program it starts, and no word from bench run: the request is ready
 * as a wrap started by hand, so the guarded cases say where heaptrack writes
 * its trace, their CSV rows name heaptrack, and the run exits 0.
 */
TEST_F(ReadinessFixtureRun, HeaptrackPreloadedByHandCollects) {
  env_ = {std::string{"LD_PRELOAD="} + HEAPTRACK_STAND_IN};
  const RunResult RUN = run(quick({"--profile", "heaptrack", "--csv", "run.csv"}));
  EXPECT_EQ(RUN.status, 0) << "run exit status";
  EXPECT_EQ(countOf(RUN.err, HEAPTRACK_BY_HAND), 2U) << "what each guarded case says";
  EXPECT_THAT(RUN.err, Not(HasSubstr("Artifact directory"))) << "the runner's folder named";
  EXPECT_THAT(RUN.err, Not(HasSubstr("[profile]"))) << "run-end report or notice";
  EXPECT_EQ(profileTools(work_ + "/run.csv"), HEAPTRACK_ROWS) << "each case's profileTool";
}

/**
 * @test The same under bench run's wrap: with its variables naming heaptrack
 * and the wrap's folder, the guarded cases name that folder as where the
 * heap profile is written, their CSV rows name heaptrack and the folder, no
 * case makes a folder of its own, and the run exits 0.
 */
TEST_F(ReadinessFixtureRun, HeaptrackPreloadedByBenchRunCollects) {
  const std::string WRAP_DIR = work_ + "/bench-out/ReadinessFixtureTarget.heaptrack";
  env_ = {std::string{"LD_PRELOAD="} + HEAPTRACK_STAND_IN, "VERNIER_EXTERNAL_WRAP=heaptrack",
          "VERNIER_EXTERNAL_WRAP_DIR=" + WRAP_DIR};
  const RunResult RUN = run(quick({"--profile", "heaptrack", "--csv", "run.csv"}));
  EXPECT_EQ(RUN.status, 0) << "run exit status";
  EXPECT_EQ(countOf(RUN.err, "[heaptrack] wrapping detected; heap profile will be written at "
                             "process\n[heaptrack] exit. Artifact directory: " +
                                 WRAP_DIR + "\n"),
            2U)
      << "what each guarded case says";
  EXPECT_THAT(RUN.err, Not(HasSubstr("where its -o option points"))) << "a wrap by hand named";
  EXPECT_THAT(RUN.err, Not(HasSubstr("[profile]"))) << "run-end report or notice";
  EXPECT_EQ(profileTools(work_ + "/run.csv"), HEAPTRACK_ROWS) << "each case's profileTool";
  for (const auto& row : csvRows(work_ + "/run.csv")) {
    if (!row.at("profileTool").empty()) {
      EXPECT_EQ(row.at("profileDir"), WRAP_DIR) << "profileDir of " << row.at("test");
    }
  }
  EXPECT_THAT(namesEndingWith(work_, ".heaptrack"), IsEmpty()) << "folders the cases made";
}

/**
 * @test Where heaptrack is installed: the fixture run under heaptrack, as a
 * user starts it by hand, exits 0, its guarded cases say where heaptrack
 * writes its trace and name heaptrack in their CSV rows, and heaptrack leaves
 * its trace where its -o option points. Skipped where a sanitizer serves the
 * fixture's malloc.
 */
TEST_F(ReadinessFixtureRun, HeaptrackRecordsTheFixture) {
  if (MALLOC_SANITIZED) {
    GTEST_SKIP() << "the fixture is built with the address or the thread sanitizer, whose runtime "
                    "serves its malloc in place of heaptrack's preload";
  }
  const char* PATH = std::getenv("PATH");
  const vernier::bench::ReadinessContext CTX(::geteuid(), ::getpid(),
                                             {{"PATH", PATH != nullptr ? PATH : ""}});
  const auto HEAPTRACK = vernier::bench::resolveExecutable("heaptrack", CTX);
  if (!HEAPTRACK || !HEAPTRACK->executable) {
    GTEST_SKIP() << "heaptrack is not installed (not on PATH)";
  }
  // heaptrack's script runs the system's utilities by name.
  env_ = {std::string{"PATH="} + PATH};
  const RunResult RUN =
      run({"-o", work_ + "/trace/run", FIXTURE, "--profile", "heaptrack", "--csv",
           work_ + "/run.csv", "--cycles", "50", "--repeats", "2", "--warmup", "0"},
          HEAPTRACK->path);
  EXPECT_EQ(RUN.status, 0) << "heaptrack's exit status (it passes the fixture's through)";
  EXPECT_EQ(countOf(RUN.err, HEAPTRACK_BY_HAND), 2U) << "what each guarded case says";
  EXPECT_THAT(RUN.err, Not(HasSubstr("[profile]"))) << "run-end report or notice";
  EXPECT_EQ(profileTools(work_ + "/run.csv"), HEAPTRACK_ROWS) << "each case's profileTool";
  std::error_code ec;
  std::uintmax_t size = 0;
  for (const char* SUFFIX : {".zst", ".gz"}) {
    const std::uintmax_t FOUND = std::filesystem::file_size(work_ + "/trace/run" + SUFFIX, ec);
    size = ec ? size : FOUND;
  }
  EXPECT_GT(size, 0U) << "heaptrack's trace (run.zst or run.gz) under " << work_ << "/trace";
}

/* --------------------------------- perf --------------------------------- */

/**
 * @test A run whose perf starts and stops reports no failure, launches the
 * perf the check resolved once for each guarded case, and exits 0.
 */
TEST_F(ReadinessFixtureRun, ReadyPerfReportsNoFailure) {
  dir_.install("fake_perf.sh", "perf");
  const RunResult RUN = run(quick({"--profile", "perf"}));
  EXPECT_EQ(RUN.status, 0) << "run exit status";
  EXPECT_THAT(RUN.err, Not(HasSubstr("[profile]")))
      << "run-end report or notice (a profiler was created)";
  EXPECT_EQ(countOf(dir_.log(), "perf " + dir_.path() + PERF_STAT), 2U)
      << "launches of the resolved perf (one per guarded case)\n"
      << dir_.log();
  expectOwnedAndGone("run");
}

/**
 * @test A perf that does not run fails the run before anything is launched,
 * with the doctor's message and remedy as its notice: exit 4.
 */
TEST_F(ReadinessFixtureRun, BrokenPerfFailsTheRun) {
  dir_.install("fake_perf.sh", "perf");
  env_.emplace_back("FAKE_PERF_MODE=broken");
  const std::string DOCTOR = doctorJson({"--profile", "perf"});
  const std::string MESSAGE = selectedField(DOCTOR, "message");
  EXPECT_THAT(MESSAGE, StartsWith("unusable: " + dir_.path() +
                                  "/perf --version: exit status 2: WARNING: perf not found for "
                                  "kernel"))
      << "doctor message";
  const RunResult RUN = run(quick({"--profile", "perf"}));
  EXPECT_EQ(RUN.status, 4) << "run exit status";
  EXPECT_THAT(RUN.err, HasSubstr("[FAIL] Profiler 'perf': " + MESSAGE + "\n   " +
                                 selectedField(DOCTOR, "hint")))
      << "run notice";
  EXPECT_THAT(dir_.log(), Not(HasSubstr(" stat "))) << "a broken perf was asked to count";
}

/**
 * @test A perf that may not open the counters fails the run, with the
 * doctor's message and remedy as its notice: exit 4.
 */
TEST_F(ReadinessFixtureRun, DeniedPerfFailsTheRun) {
  dir_.install("fake_perf.sh", "perf");
  env_.emplace_back("FAKE_PERF_MODE=denied");
  const std::string DOCTOR = doctorJson({"--profile", "perf"});
  const std::string MESSAGE = selectedField(DOCTOR, "message");
  EXPECT_THAT(MESSAGE, StartsWith("denied: perf stat cannot open the counters as this user"))
      << "doctor message";
  const RunResult RUN = run(quick({"--profile", "perf"}));
  EXPECT_EQ(RUN.status, 4) << "run exit status";
  EXPECT_THAT(RUN.err, HasSubstr("[FAIL] Profiler 'perf': " + MESSAGE + "\n   " +
                                 selectedField(DOCTOR, "hint")))
      << "run notice";
}

/**
 * @test The request is ready, and the run's perf fails as it starts: each
 * case reports it with perf's own words, and the run exits 4.
 */
TEST_F(ReadinessFixtureRun, PerfStartFailureFails) {
  dir_.install("fake_perf.sh", "perf");
  env_.emplace_back("FAKE_PERF_MODE=exit-early");
  EXPECT_EQ(selectedField(doctorJson({"--profile", "perf"}), "status"), "ok")
      << "selected status (the probes pass)";
  const RunResult RUN = run(quick({"--profile", "perf"}));
  EXPECT_EQ(RUN.status, 4) << "run exit status";
  for (const char* testCase : {"First", "Second"}) {
    EXPECT_THAT(RUN.err,
                HasSubstr(std::string{"[FAIL] Profiler 'perf' (ReadinessFixture."} + testCase +
                          "): unusable: perf ended (exit status 1) before the measured "
                          "phase: perf: Error: failed to open counters: No such process"))
        << "run report (" << testCase << ")";
  }
}

/**
 * @test A delay in --profile-args, whose -1 starts perf with every counter
 * off, is refused by the doctor and by the run before perf runs, in each
 * spelling: the run exits 4. Text without a delay reaches both launches,
 * and the run exits 0.
 */
TEST_F(ReadinessFixtureRun, PerfDelayFailsTheRun) {
  dir_.install("fake_perf.sh", "perf");
  const std::string WINDOW = " in --profile-args sets when perf stat counts, which the backend "
                             "sets to the measured window";
  const std::string TIMED =
      ": the backend starts and stops perf stat's count with the measured window.";
  const std::vector<std::pair<std::string, std::string>> SPELLINGS = {
      {"-D -1", "-D"}, {"-D-1", "-D"}, {"--delay=-1", "--delay"}};
  for (const auto& [ARGS, NAME] : SPELLINGS) {
    const RunResult RUN = run(quick({"--profile", "perf", "--profile-args", ARGS}));
    EXPECT_EQ(RUN.status, 4) << ARGS << ": run exit status";
    EXPECT_THAT(RUN.err, HasSubstr("[FAIL] Profiler 'perf': configuration: " + NAME + WINDOW +
                                   "\n   Drop " + NAME + TIMED))
        << ARGS << ": run notice";
  }
  EXPECT_EQ(dir_.log(), "") << "perf ran for a refused request";
  const std::string DOCTOR = doctorJson({"--profile", "perf", "--profile-args", "-D -1"});
  EXPECT_EQ(selectedField(DOCTOR, "status"), "fail") << "doctor status";
  EXPECT_EQ(selectedField(DOCTOR, "message"), "configuration: -D" + WINDOW) << "doctor message";

  const RunResult TAKEN = run(quick({"--profile", "perf", "--profile-args", "-B"}));
  EXPECT_EQ(TAKEN.status, 0) << "run exit status (-B)";
  EXPECT_EQ(countOf(dir_.log(), " -B --control fifo:"), 2U)
      << "launches given -B (one per guarded case)\n"
      << dir_.log();
}

/**
 * @test One doctor run asked about --profile perf alone asks perf for its
 * version once, in the JSON and the text alike: the selected row is the perf
 * row's own decision
 */
TEST_F(ReadinessFixtureRun, PerfDoctorAsksPerfOnce) {
  dir_.install("fake_perf.sh", "perf");
  const std::string VERSION = "perf " + dir_.path() + "/perf --version";
  EXPECT_EQ(selectedField(doctorJson({"--profile", "perf"}), "status"), "ok");
  EXPECT_EQ(dir_.logLines(VERSION).size(), 1U) << dir_.log();
  const RunResult TEXT = run({"--profile-check", "--profile", "perf"});
  EXPECT_THAT(TEXT.out, HasSubstr("Selected request: --profile perf\n  [OK]"));
  EXPECT_EQ(dir_.logLines(VERSION).size(), 2U) << dir_.log();
}

/**
 * @test The run's metadata (git describe) is taken when the first profiler is
 * created, so git runs once and before perf is first launched, for the
 * fixture and for a benchmark with its own main().
 */
TEST_F(ReadinessFixtureRun, MetadataBeforeTheProfiledWindow) {
  dir_.install("fake_perf.sh", "perf");
  dir_.install("fake_git.sh", "git");
  const std::string LAUNCH = "perf " + dir_.path() + PERF_STAT;
  for (const std::string& program : {std::string{FIXTURE}, std::string{CUSTOM_MAIN}}) {
    const std::string NAME = std::filesystem::path(program).filename().string();
    std::error_code ec;
    std::filesystem::remove(dir_.logPath(), ec);
    const RunResult RUN = run(quick({"--profile", "perf"}), program);
    EXPECT_EQ(RUN.status, 0) << "run exit status (" << NAME << ")";
    const std::string LOG = dir_.log();
    EXPECT_EQ(countOf(LOG, "git describe "), 1U) << "git describe runs (" << NAME << ")";
    const std::size_t GIT = LOG.find("git describe ");
    const std::size_t LAUNCHED = LOG.find(LAUNCH);
    if (LAUNCHED == std::string::npos) {
      ADD_FAILURE() << "perf was not launched (" << NAME << ")";
    } else if (GIT == std::string::npos || GIT > LAUNCHED) {
      ADD_FAILURE() << "git describe ran after perf was launched (" << NAME << ")";
    }
    expectOwnedAndGone("run (" + NAME + ")");
  }
}

/* --------------------------------- gperf --------------------------------- */

/**
 * @test An analyzer that answers --help, so the doctor's row is ok, but fails
 * on this profile fails the run when it fails: its report keeps the raw
 * profile and says how to run it by hand, and the run-end report names the
 * case.
 */
TEST_F(ReadinessFixtureRun, GperfAnalyzerFailureFailsTheRun) {
  if (const std::string WHY = gperfUnusable(); !WHY.empty()) {
    GTEST_SKIP() << WHY;
  }
  dir_.install("fake_pprof.sh", "google-pprof");
  env_.emplace_back("FAKE_PPROF_MODE=fail-on-profile");
  EXPECT_EQ(selectedField(doctorJson({"--profile", "gperf", "--profile-analyze"}), "status"), "ok")
      << "selected status (the analyzer answers --help)";
  const RunResult RUN = run(quick({"--profile", "gperf", "--profile-analyze"}));
  EXPECT_EQ(RUN.status, 4) << "run exit status";
  EXPECT_THAT(RUN.err, HasSubstr("[FAIL] Profiler 'gperf' (ReadinessFixture.First): analysis: "
                                 "unusable: " +
                                 dir_.path() +
                                 "/google-pprof failed on the profile: exit status 1: fake pprof: "
                                 "cannot read profile; raw profile kept at "))
      << "analysis failure";
  std::error_code ec;
  EXPECT_TRUE(std::filesystem::exists(work_ + "/ReadinessFixture.First.gperf/cpu.prof", ec))
      << "cpu.prof was not kept";
  EXPECT_THAT(RUN.err, HasSubstr("\n   Run it by hand to see why: " + dir_.path() +
                                 "/google-pprof --text --cum --lines "))
      << "analysis failure remedy";
  EXPECT_THAT(RUN.err, HasSubstr("[profile] --profile gperf --profile-analyze failed; the run "
                                 "exits with status 4:\n[profile]   gperf "
                                 "(ReadinessFixture.First): analysis: unusable: "))
      << "run-end report";
}

/**
 * @test A heap request in a build without heap profiling: the doctor refuses
 * it, and the run fails with the same message, gives the remedy once for its
 * two guarded cases and exits 4. With heap profiling compiled in, the heap
 * lane's ReadinessCli.GperfHeapWithoutSupport holds that the request is ready.
 */
TEST_F(ReadinessFixtureRun, GperfHeapWithoutSupportFailsTheRun) {
  if (const std::string WHY = gperfUnusable(); !WHY.empty()) {
    GTEST_SKIP() << WHY;
  }
  if (HEAP_BUILT) {
    GTEST_SKIP() << "heap profiling is compiled in (VERNIER_LINK_TCMALLOC=ON), so a heap request "
                    "is ready";
  }
  const std::string DOCTOR = doctorJson({"--profile", "gperf", "--profile-args", "heap"});
  EXPECT_EQ(selectedField(DOCTOR, "status"), "fail") << "selected status";
  const std::string MESSAGE = selectedField(DOCTOR, "message");
  EXPECT_THAT(MESSAGE, HasSubstr("unsupported: heap profiling is not compiled in"))
      << "selected message";
  const RunResult RUN = run(quick({"--profile", "gperf", "--profile-args", "heap"}));
  EXPECT_EQ(RUN.status, 4) << "run exit status";
  EXPECT_THAT(RUN.err, HasSubstr("[FAIL] Profiler 'gperf': " + MESSAGE)) << "run notice";
  EXPECT_EQ(countOf(RUN.err, "-DVERNIER_LINK_TCMALLOC=ON"), 1U)
      << "the remedy, once for two guarded cases";
}

/**
 * @test A word that is not a gperf mode is refused in every build, with
 * gperftools or without, by the doctor and by the run: the run creates no
 * folder for it, collects nothing and exits 4, its report naming the modes.
 */
TEST_F(ReadinessFixtureRun, GperfUnknownModeFailsTheRun) {
  const std::string MESSAGE =
      "configuration: 'nonsense' is not a mode of gperf; its modes are cpu, heap, both";
  const std::string DOCTOR = doctorJson({"--profile", "gperf", "--profile-args", "nonsense"});
  EXPECT_EQ(selectedField(DOCTOR, "status"), "fail") << "doctor status";
  EXPECT_EQ(selectedField(DOCTOR, "message"), MESSAGE) << "doctor message";
  const RunResult RUN = run(quick({"--profile", "gperf", "--profile-args", "nonsense"}));
  EXPECT_EQ(RUN.status, 4) << "run exit status";
  EXPECT_THAT(RUN.err, HasSubstr("[FAIL] Profiler 'gperf': " + MESSAGE +
                                 "\n   Use one of cpu, heap, both in --profile-args, or drop it."))
      << "run notice";
  EXPECT_THAT(RUN.err, HasSubstr("[profile] --profile gperf --profile-args 'nonsense' failed; the "
                                 "run exits with status 4:\n[profile]   gperf: " +
                                 MESSAGE))
      << "run-end report";
  EXPECT_THAT(namesEndingWith(work_, ".gperf"), IsEmpty()) << "a folder for a refused request";
}

/**
 * @test gperftools sampling on the real-time timer (CPUPROFILE_REALTIME=1,
 * SIGALRM), with the watchdog at its default, over a window of about 0.15 s:
 * the run exits 0 and gperftools reports samples taken.
 */
TEST_F(ReadinessFixtureRun, GperfRealtimeProfileHasSamples) {
  if (const std::string WHY = gperfUnusable(); !WHY.empty()) {
    GTEST_SKIP() << WHY;
  }
  env_ = {"CPUPROFILE_REALTIME=1"};
  const RunResult RUN = run({"--profile", "gperf", "--gtest_filter=ReadinessFixture.First",
                             "--target-time", "50ms", "--repeats", "3", "--warmup", "0"});
  EXPECT_EQ(RUN.status, 0) << "run exit status";
  std::smatch summary;
  ASSERT_TRUE(std::regex_search(RUN.err, summary,
                                std::regex{"PROFILE: interrupts/evictions/bytes = ([0-9]+)/"}))
      << "gperftools' summary line";
  EXPECT_GT(std::stoll(summary[1].str()), 0) << "samples taken in the window";
}

/* --------------------------------- jemalloc --------------------------------- */

/**
 * @test A file that is not a library, first on LD_LIBRARY_PATH, which the
 * loader refuses to preload: the doctor and a run name the same cause. Not
 * wrapped, the run fails with the wrap command; wrapped by hand, the loader
 * says why at start-up and the run fails naming the preload it refused.
 * Nothing is written for the request.
 */
TEST_F(ReadinessFixtureRun, JemallocUnloadableDoctorAndRunAgree) {
  dir_.writeFile("libjemalloc.so.2", "this is not a shared library, only a file with its name\n");
  env_.push_back("LD_LIBRARY_PATH=" + dir_.path());
  const std::string CAUSE = SANITIZED ? "unsupported: " : "missing: ";
  const std::string DOCTOR = doctorJson({"--profile", "jemalloc"});
  EXPECT_EQ(selectedField(DOCTOR, "status"), "fail") << "doctor status";
  EXPECT_THAT(selectedField(DOCTOR, "message"),
              HasSubstr(SANITIZED ? "unsupported: jemalloc does not profile a program built with "
                                  : "missing: the loader cannot preload libjemalloc.so.2 ("))
      << "doctor message";

  const RunResult PLAIN = run(quick({"--profile", "jemalloc"}));
  EXPECT_EQ(PLAIN.status, 4) << "unwrapped run exit status";
  EXPECT_THAT(PLAIN.err, HasSubstr("[FAIL] Profiler 'jemalloc': " + CAUSE)) << "unwrapped notice";
  if (!SANITIZED) {
    EXPECT_THAT(
        PLAIN.err,
        HasSubstr("missing: jemalloc collects only as the process's allocator, and this "
                  "process does not run on jemalloc\n   Wrap it: LD_PRELOAD=libjemalloc.so.2 "
                  "MALLOC_CONF=" +
                  std::string{JEMALLOC_OPTIONS} +
                  ",prof_prefix:./jeprof <this-binary> --profile jemalloc [...]; or run "
                  "it with bench run --profile jemalloc, which wraps it.\n"))
        << "unwrapped notice";
  }

  const std::string DUMPS = dir_.path() + "/dumps";
  env_.push_back("LD_PRELOAD=libjemalloc.so.2");
  env_.push_back(std::string{"MALLOC_CONF="} + JEMALLOC_OPTIONS + ",prof_prefix:" + DUMPS +
                 "/jeprof");
  const RunResult WRAPPED = run(quick({"--profile", "jemalloc"}));
  EXPECT_EQ(WRAPPED.status, 4) << "wrapped run exit status";
  EXPECT_THAT(WRAPPED.err, HasSubstr("from LD_PRELOAD cannot be preloaded"))
      << "the loader's own refusal";
  EXPECT_THAT(WRAPPED.err, HasSubstr("[FAIL] Profiler 'jemalloc': " + CAUSE)) << "wrapped notice";
  if (!SANITIZED) {
    EXPECT_THAT(WRAPPED.err, HasSubstr("missing: LD_PRELOAD names libjemalloc.so.2, but jemalloc "
                                       "is not this process's allocator"))
        << "wrapped notice";
  }
  EXPECT_THAT(namesEndingWith(work_, ".jemalloc"), IsEmpty()) << "folders of a refused request";
  EXPECT_FALSE(std::filesystem::exists(DUMPS)) << "dumps of a refused request";
}

/**
 * @test Where a jemalloc with profiling can be preloaded (the test checks so
 * itself): the doctor is ok and says jeprof is missing without failing; a
 * run wrapped by hand with bench run's options exits 0, announces the dump
 * without claiming it, and after its exit the folder holds one final dump,
 * of the run's own process. With profiling off, or no dump configured, the
 * run fails with a configuration error and writes nothing; with the bytes
 * not accumulated it collects, with a caveat.
 */
TEST_F(ReadinessFixtureRun, JemallocProfilingRunLeavesItsOwnDump) {
  if (SANITIZED) {
    GTEST_SKIP() << "the fixture is built with a sanitizer jemalloc does not profile under (the "
                    "address or thread sanitizer's allocator, or clang's undefined-behaviour "
                    "sanitizer linked in)";
  }
  if (const std::string WHY = noProfilingJemalloc(dir_.makeDirectory("check")); !WHY.empty()) {
    GTEST_SKIP() << WHY;
  }
  const std::string DOCTOR = doctorJson({"--profile", "jemalloc"});
  EXPECT_EQ(selectedField(DOCTOR, "status"), "ok") << "doctor status";
  EXPECT_THAT(selectedField(DOCTOR, "message"),
              HasSubstr(" profiles: preloaded with bench run's options, it wrote its final heap "
                        "dump at exit (probe: /bin/cat /proc/self/maps); jeprof is not on PATH "
                        "(only reading the dumps needs it)"))
      << "doctor message";

  const std::string DUMPS = dir_.makeDirectory("dumps");
  env_ = {"LD_PRELOAD=libjemalloc.so.2",
          std::string{"MALLOC_CONF="} + JEMALLOC_OPTIONS + ",prof_prefix:" + DUMPS + "/jeprof"};
  const RunResult RUN = run(quick({"--profile", "jemalloc"}));
  EXPECT_EQ(RUN.status, 0) << "run exit status";
  EXPECT_THAT(RUN.err, HasSubstr("[jemalloc] jemalloc profiles this process and writes its heap "
                                 "dump when the\n[jemalloc] process exits, as " +
                                 DUMPS + "/jeprof."))
      << "announcement";
  EXPECT_THAT(RUN.err, HasSubstr("[jemalloc] This run does not check that dump; bench run "
                                 "--profile jemalloc does."))
      << "announcement";
  EXPECT_THAT(RUN.err, Not(HasSubstr("written"))) << "a dump announced as written";
  EXPECT_THAT(RUN.err, Not(HasSubstr("Profiler 'jemalloc'"))) << "a notice for a ready request";
  const std::vector<std::string> FINAL = namesEndingWith(DUMPS, ".f.heap");
  ASSERT_EQ(FINAL.size(), 1U) << "final dumps after the run's exit";
  const std::string DUMP = readText(DUMPS + "/" + FINAL.front());
  EXPECT_EQ(DUMP.compare(0, 8, "heap_v2/"), 0) << FINAL.front() << " is not a heap profile";
  EXPECT_THAT(DUMP, HasSubstr(std::filesystem::canonical(FIXTURE).string()))
      << FINAL.front() << " does not map the fixture";

  struct Options {
    const char* what;
    const char* options;
    int status;
    const char* words;
  };
  const Options OTHERS[] = {
      {"profiling off", "prof_final:true", 4,
       "), but its profiling is off: MALLOC_CONF has no prof:true"},
      {"no dump", "prof:true", 4,
       ") but writes no dump: MALLOC_CONF has no prof_final:true, and no interval or growth "
       "dumps"},
      {"bytes not accumulated", "prof:true,prof_final:true", 0,
       "[WARN] Profiler 'jemalloc': jemalloc profiles this process ("},
  };
  int other = 0;
  for (const Options& OTHER : OTHERS) {
    // Named without the options: a ',' in the prefix would end it.
    const std::string FOLDER = dir_.makeDirectory("other_" + std::to_string(other++));
    env_ = {"LD_PRELOAD=libjemalloc.so.2",
            std::string{"MALLOC_CONF="} + OTHER.options + ",prof_prefix:" + FOLDER + "/jeprof"};
    const RunResult OTHER_RUN = run(quick({"--profile", "jemalloc"}));
    EXPECT_EQ(OTHER_RUN.status, OTHER.status) << OTHER.what;
    EXPECT_THAT(OTHER_RUN.err, HasSubstr(OTHER.words)) << OTHER.what;
    EXPECT_EQ(namesEndingWith(FOLDER, ".f.heap").size(), OTHER.status == 0 ? 1U : 0U) << OTHER.what;
  }
}

/**
 * @test Where a jemalloc with profiling can be preloaded (the test checks so
 * itself): bench run's options with an empty prof_prefix, which turns
 * jemalloc's automatic dumps off, fail the run with status 4 before any
 * folder is created, and no dump is written anywhere; the same options with
 * a prefix leave the run's final dump. The prefix is jemalloc's own answer,
 * read in the run.
 */
TEST_F(ReadinessFixtureRun, JemallocEmptyPrefixFailsBeforeAnyFolder) {
  if (SANITIZED) {
    GTEST_SKIP() << "the fixture is built with a sanitizer jemalloc does not profile under (the "
                    "address or thread sanitizer's allocator, or clang's undefined-behaviour "
                    "sanitizer linked in)";
  }
  if (const std::string WHY = noProfilingJemalloc(dir_.makeDirectory("check")); !WHY.empty()) {
    GTEST_SKIP() << WHY;
  }
  env_ = {"LD_PRELOAD=libjemalloc.so.2",
          std::string{"MALLOC_CONF="} + JEMALLOC_OPTIONS + ",prof_prefix:"};
  const RunResult EMPTY = run(quick({"--profile", "jemalloc"}));
  EXPECT_EQ(EMPTY.status, 4) << "run exit status with an empty prefix";
  EXPECT_THAT(EMPTY.err,
              HasSubstr("[FAIL] Profiler 'jemalloc': configuration: jemalloc profiles this "
                        "process ("))
      << "notice";
  EXPECT_THAT(EMPTY.err, HasSubstr(") but writes no dump: its prof_prefix is empty, which turns "
                                   "its automatic dumps off\n   Give prof_prefix a path"))
      << "notice";
  EXPECT_THAT(namesEndingWith(work_, ".jemalloc"), IsEmpty()) << "folders of a refused request";
  EXPECT_THAT(namesEndingWith(work_, ".heap"), IsEmpty()) << "dumps of a refused request";

  const std::string DUMPS = dir_.makeDirectory("dumps");
  env_ = {"LD_PRELOAD=libjemalloc.so.2",
          std::string{"MALLOC_CONF="} + JEMALLOC_OPTIONS + ",prof_prefix:" + DUMPS + "/jeprof"};
  const RunResult NAMED = run(quick({"--profile", "jemalloc"}));
  EXPECT_EQ(NAMED.status, 0) << "run exit status with a prefix";
  EXPECT_THAT(NAMED.err, Not(HasSubstr("Profiler 'jemalloc'"))) << "a notice for a ready request";
  EXPECT_EQ(namesEndingWith(DUMPS, ".f.heap").size(), 1U) << "final dumps with a prefix";
}

/* ------------------------------ gperf: Sampling Rate ------------------------------ */

namespace {

/// The cases of a fixture run that the profiler guard profiles.
const std::vector<std::string> GUARDED = {"ReadinessFixture.First", "ReadinessFixture.Second"};

/// The doctor's message for a gperf CPU request with no analyzer on PATH, then @p clause.
std::string gperfReady(const std::string& clause = "") {
  return std::string{"gperftools profiles cpu (built: "} + (HEAP_BUILT ? "cpu, heap" : "cpu") +
         "); no analyzer on PATH (only --profile-analyze needs one)" +
         (clause.empty() ? "" : "; " + clause);
}

/// The remedy of a rate @p hz the fixture was not started with.
std::string startRemedy(const std::string& hz) {
  const std::string REQUEST = "--profile gperf --profile-frequency " + hz;
  return "Run it through bench run " + shellQuote(FIXTURE) + " " + REQUEST +
         ", which sets CPUPROFILE_FREQUENCY before the benchmark starts, or start it as "
         "CPUPROFILE_FREQUENCY=" +
         hz + " " + shellQuote(FIXTURE) + " " + REQUEST + ".";
}

} // namespace

/**
 * @test A rate asked for and carried by the environment the fixture starts
 * with, at 250, 1000 and 1500 Hz (a period of 666.67 us, which gperftools
 * rounds down): the doctor says so, the run exits 0, each guarded case writes
 * its own folder and profile, both record the rate's period, and each case's
 * rate line gives the samples its profile holds.
 */
TEST_F(ReadinessFixtureRun, GperfRequestedRateIsEveryCasesPeriod) {
  if (const std::string WHY = gperfUnusable(); !WHY.empty()) {
    GTEST_SKIP() << WHY;
  }
  for (const auto& [HZ, PERIOD] : {std::pair<std::string, long long>{"250", 4000},
                                   std::pair<std::string, long long>{"1000", 1000},
                                   std::pair<std::string, long long>{"1500", 666}}) {
    env_ = {"CPUPROFILE_FREQUENCY=" + HZ};
    const std::vector<std::string> REQUEST = {"--profile", "gperf", "--profile-frequency", HZ};
    EXPECT_EQ(selectedField(doctorJson(REQUEST), "message"),
              gperfReady(HZ +
                         " Hz requested; the current environment matches the request "
                         "(CPUPROFILE_FREQUENCY=" +
                         HZ + "); expected period " + std::to_string(PERIOD) +
                         " us, checked in each finished profile"))
        << HZ << " Hz: doctor message";
    // Two repeats of about 20 ms a case, so each profile holds samples to count.
    std::vector<std::string> args = REQUEST;
    args.insert(args.end(), {"--target-time", "20ms", "--repeats", "2", "--warmup", "0"});
    const RunResult RUN = run(args);
    EXPECT_EQ(RUN.status, 0) << HZ << " Hz: run exit status";
    std::vector<std::string> folders = namesEndingWith(work_, ".gperf");
    std::sort(folders.begin(), folders.end());
    EXPECT_EQ(folders, (std::vector<std::string>{"ReadinessFixture.First.gperf",
                                                 "ReadinessFixture.Second.gperf"}))
        << HZ << " Hz: one folder per case";
    for (const std::string& TEST : GUARDED) {
      const std::string PROF = work_ + "/" + TEST + ".gperf/cpu.prof";
      EXPECT_EQ(recordedPeriodUs(PROF), PERIOD) << HZ << " Hz: " << TEST << "'s profile";
      const long long SAMPLES = recordedSamples(PROF);
      EXPECT_GE(SAMPLES, 0) << HZ << " Hz: " << TEST << "'s records do not reach the trailer";
      EXPECT_THAT(RUN.err,
                  HasSubstr("[gperf] " + TEST + ": cpu.prof records a period of " +
                            std::to_string(PERIOD) + " us (" + HZ + " Hz requested), " +
                            std::to_string(SAMPLES) + (SAMPLES == 1 ? " sample\n" : " samples\n")))
          << HZ << " Hz: " << TEST << "'s rate line, with the samples its profile holds";
    }
    EXPECT_EQ(countOf(RUN.err, ": cpu.prof records a period of "), 2U) << HZ << " Hz: rate lines";
  }
}

/**
 * @test A rate in the environment the fixture starts with, none asked for:
 * the doctor and the run take it, and each case's profile records its period.
 */
TEST_F(ReadinessFixtureRun, GperfInheritedRateIsEveryCasesPeriod) {
  if (const std::string WHY = gperfUnusable(); !WHY.empty()) {
    GTEST_SKIP() << WHY;
  }
  env_ = {"CPUPROFILE_FREQUENCY=250"};
  EXPECT_EQ(selectedField(doctorJson({"--profile", "gperf"}), "message"),
            gperfReady("sampling at CPUPROFILE_FREQUENCY=250 from the environment: expected "
                       "period 4000 us, checked in each finished profile"))
      << "doctor message";
  const RunResult RUN = run(quick({"--profile", "gperf"}));
  EXPECT_EQ(RUN.status, 0) << "run exit status";
  for (const std::string& TEST : GUARDED) {
    EXPECT_EQ(recordedPeriodUs(work_ + "/" + TEST + ".gperf/cpu.prof"), 4000) << TEST;
    EXPECT_THAT(RUN.err, HasSubstr("[gperf] " + TEST +
                                   ": cpu.prof records a period of 4000 us "
                                   "(CPUPROFILE_FREQUENCY=250 from the "
                                   "environment), "))
        << TEST << "'s rate line";
  }
}

/**
 * @test A rate the fixture's environment does not carry, absent or another
 * value: the doctor and the run refuse it with the command that starts the
 * fixture with it, the run collects nothing, creates no folder and exits 4.
 */
TEST_F(ReadinessFixtureRun, GperfRateTheProcessDidNotStartWithFails) {
  if (const std::string WHY = gperfUnusable(); !WHY.empty()) {
    GTEST_SKIP() << WHY;
  }
  const std::vector<std::string> REQUEST = {"--profile", "gperf", "--profile-frequency", "1000"};
  for (const std::string& SETTING : {std::string{}, std::string{"CPUPROFILE_FREQUENCY=250"}}) {
    env_.clear();
    if (!SETTING.empty()) {
      env_.push_back(SETTING);
    }
    const std::string MESSAGE =
        "configuration: 1000 Hz requested, and this process's environment has " +
        std::string{SETTING.empty() ? "no CPUPROFILE_FREQUENCY" : "CPUPROFILE_FREQUENCY='250'"} +
        ": gperftools reads the rate only when the process starts";
    const std::string DOCTOR = doctorJson(REQUEST);
    EXPECT_EQ(selectedField(DOCTOR, "status"), "fail") << SETTING << ": doctor status";
    EXPECT_EQ(selectedField(DOCTOR, "message"), MESSAGE) << SETTING << ": doctor message";
    EXPECT_EQ(selectedField(DOCTOR, "hint"), startRemedy("1000")) << SETTING << ": doctor hint";
    const RunResult RUN = run(quick(REQUEST));
    EXPECT_EQ(RUN.status, 4) << SETTING << ": run exit status";
    EXPECT_THAT(RUN.err, HasSubstr("[FAIL] Profiler 'gperf': " + MESSAGE + "\n   " +
                                   startRemedy("1000") + "\n   Nothing is collected"))
        << SETTING << ": run notice";
    EXPECT_THAT(namesEndingWith(work_, ".gperf"), IsEmpty())
        << SETTING << ": a folder for a refused rate";
  }
}

/** @test The highest rate gperftools takes, carried by the environment: a period of 250 us. */
TEST_F(ReadinessFixtureRun, GperfHighestRate) {
  if (const std::string WHY = gperfUnusable(); !WHY.empty()) {
    GTEST_SKIP() << WHY;
  }
  env_ = {"CPUPROFILE_FREQUENCY=4000"};
  const RunResult RUN = run(quick({"--profile", "gperf", "--profile-frequency", "4000"}));
  EXPECT_EQ(RUN.status, 0) << "run exit status";
  for (const std::string& TEST : GUARDED) {
    EXPECT_EQ(recordedPeriodUs(work_ + "/" + TEST + ".gperf/cpu.prof"), 250) << TEST;
  }
}

/**
 * @test A rate above the highest stops the benchmark as its command line is
 * read, in every build: exit 2, nothing run or created.
 */
TEST_F(ReadinessFixtureRun, RateAboveTheHighestStopsTheRun) {
  env_ = {"CPUPROFILE_FREQUENCY=4001"};
  const RunResult RUN = run(quick({"--profile", "gperf", "--profile-frequency", "4001"}));
  EXPECT_EQ(RUN.status, 2) << "run exit status";
  EXPECT_THAT(RUN.err, HasSubstr("--profile-frequency: '4001' is not a whole number of Hz from 1 "
                                 "to 4000 (gperftools samples at most 4000 times a second)"))
      << "refusal";
  EXPECT_THAT(namesEndingWith(work_, ".gperf"), IsEmpty()) << "a folder for a refused rate";
}

/**
 * @test A rate with heap profiling alone is refused by the doctor and the run
 * (in a build without heap profiling, the heap request is refused for that
 * first): exit 4, no folder.
 */
TEST_F(ReadinessFixtureRun, GperfHeapAloneRefusesARate) {
  if (const std::string WHY = gperfUnusable(); !WHY.empty()) {
    GTEST_SKIP() << WHY;
  }
  env_ = {"CPUPROFILE_FREQUENCY=1000"};
  const std::vector<std::string> REQUEST = {
      "--profile", "gperf", "--profile-args", "heap", "--profile-frequency", "1000"};
  const std::string MESSAGE = selectedField(doctorJson(REQUEST), "message");
  if (HEAP_BUILT) {
    EXPECT_EQ(MESSAGE, "configuration: --profile-frequency 1000 sets the CPU sampling rate, and "
                       "--profile-args heap profiles the heap only")
        << "doctor message";
  } else {
    EXPECT_THAT(MESSAGE, HasSubstr("unsupported: heap profiling is not compiled in"))
        << "doctor message";
  }
  const RunResult RUN = run(quick(REQUEST));
  EXPECT_EQ(RUN.status, 4) << "run exit status";
  EXPECT_THAT(RUN.err, HasSubstr("[FAIL] Profiler 'gperf': " + MESSAGE)) << "run notice";
  EXPECT_THAT(namesEndingWith(work_, ".gperf"), IsEmpty()) << "a folder for a refused rate";
}

/**
 * @test A rate for perf, which takes none, in every build: the doctor's row
 * and the run refuse it alike before perf's own check, and the run starts no
 * perf and exits 4.
 */
TEST_F(ReadinessFixtureRun, RateForPerfIsRefusedBeforePerfRuns) {
  dir_.install("fake_perf.sh", "perf");
  env_ = {"CPUPROFILE_FREQUENCY=1000"};
  const std::vector<std::string> REQUEST = {"--profile", "perf", "--profile-frequency", "1000"};
  const std::string MESSAGE = "configuration: --profile-frequency 1000 sets gperftools' CPU "
                              "sampling rate; 'perf' does not take it";
  EXPECT_EQ(selectedField(doctorJson(REQUEST), "message"), MESSAGE) << "doctor message";
  std::error_code ec;
  std::filesystem::remove(dir_.logPath(), ec);
  const RunResult RUN = run(quick(REQUEST));
  EXPECT_EQ(RUN.status, 4) << "run exit status";
  EXPECT_THAT(RUN.err, HasSubstr("[FAIL] Profiler 'perf': " + MESSAGE)) << "run notice";
  EXPECT_EQ(dir_.log(), "") << "perf was run for a refused rate";
}

/**
 * @test Without --profile-analyze or a rate, asked for or in the environment,
 * a gperf request needs no analyzer, and none is on PATH: the doctor's row is
 * ok with gperf's ready message; the run prints no notice, no rate line and
 * no warning about DWARF debug information, exits 0, and both profiles record
 * gperftools' default period, 10000 us.
 */
TEST_F(ReadinessFixtureRun, GperfDefaultRunExitsZero) {
  if (const std::string WHY = gperfUnusable(); !WHY.empty()) {
    GTEST_SKIP() << WHY;
  }
  const std::string DOCTOR = doctorJson({"--profile", "gperf"});
  EXPECT_EQ(selectedField(DOCTOR, "status"), "ok") << "selected status";
  EXPECT_EQ(selectedField(DOCTOR, "message"), gperfReady()) << "doctor message";
  const RunResult RUN = run(quick({"--profile", "gperf"}));
  EXPECT_EQ(RUN.status, 0) << "run exit status";
  EXPECT_THAT(RUN.err, Not(HasSubstr("Profiler 'gperf'"))) << "run notice";
  EXPECT_THAT(RUN.err, Not(HasSubstr("cpu.prof records a period of"))) << "a rate line";
  EXPECT_THAT(RUN.err, Not(HasSubstr("DWARF"))) << "a DWARF warning";
  for (const std::string& TEST : GUARDED) {
    EXPECT_EQ(recordedPeriodUs(work_ + "/" + TEST + ".gperf/cpu.prof"), 10000) << TEST;
  }
}

/**
 * @test CPUPROFILE in the environment, which makes gperftools profile the
 * whole process from its start: the doctor and the run refuse it, and the run
 * exits 4 without a folder.
 */
TEST_F(ReadinessFixtureRun, GperfStartupProfileIsRefused) {
  if (const std::string WHY = gperfUnusable(); !WHY.empty()) {
    GTEST_SKIP() << WHY;
  }
  env_ = {"CPUPROFILE=" + work_ + "/whole.prof"};
  const std::string MESSAGE = "configuration: CPUPROFILE is set in the environment: gperftools "
                              "then profiles the whole process from its start, and no case's own "
                              "CPU profile can start beside that one";
  EXPECT_EQ(selectedField(doctorJson({"--profile", "gperf"}), "message"), MESSAGE)
      << "doctor message";
  const RunResult RUN = run(quick({"--profile", "gperf"}));
  EXPECT_EQ(RUN.status, 4) << "run exit status";
  EXPECT_THAT(RUN.err, HasSubstr("[FAIL] Profiler 'gperf': " + MESSAGE)) << "run notice";
  EXPECT_THAT(namesEndingWith(work_, ".gperf"), IsEmpty()) << "a folder for a refused request";
}

/**
 * @test A value in the environment that is not a whole number from 1 to 4000,
 * with no rate asked for: the doctor and the run refuse it, and the run exits
 * 4 without a folder.
 */
TEST_F(ReadinessFixtureRun, GperfRefusedVariableFails) {
  if (const std::string WHY = gperfUnusable(); !WHY.empty()) {
    GTEST_SKIP() << WHY;
  }
  env_ = {"CPUPROFILE_FREQUENCY=abc"};
  const std::string MESSAGE =
      "configuration: CPUPROFILE_FREQUENCY='abc' in the environment is not a whole number of Hz "
      "from 1 to 4000: gperftools reads such a value without saying what rate it takes from it";
  EXPECT_EQ(selectedField(doctorJson({"--profile", "gperf"}), "message"), MESSAGE)
      << "doctor message";
  const RunResult RUN = run(quick({"--profile", "gperf"}));
  EXPECT_EQ(RUN.status, 4) << "run exit status";
  EXPECT_THAT(RUN.err, HasSubstr("[FAIL] Profiler 'gperf': " + MESSAGE)) << "run notice";
  EXPECT_THAT(namesEndingWith(work_, ".gperf"), IsEmpty()) << "a folder for a refused value";
}
