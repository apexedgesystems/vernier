/**
 * @file ProfilerArtifactDir_uTest.cpp
 * @brief Unit tests for where profiler backends put their artifacts.
 *
 * Notes:
 *  - Backends are given a decision that lets them run, or registered as a
 *    fixture whose request always runs, so the tests do not depend on which
 *    profiling tools are installed; built directly, a backend decides its own
 *    request, and one it refuses creates nothing (the parity table,
 *    DirectConstructionIsTheRegistrys).
 *  - A backend whose tool records the whole process creates no folder: it
 *    names the runner's under bench run's wrap and, under a wrap started by
 *    hand, none (jemalloc the folder of its dump prefix).
 *  - Every test works in its own temporary directory and restores the wrap
 *    environment variables it sets.
 */

#include "src/bench/inc/ProfilerEnv.hpp"

#include "src/bench/inc/PerfConfig.hpp"
#include "src/bench/inc/PerfRegistry.hpp"
#include "src/bench/inc/Profiler.hpp"
#include "src/bench/inc/ProfilerCallgrind.hpp"
#include "src/bench/inc/ProfilerHeaptrack.hpp"
#include "src/bench/inc/ProfilerHelgrind.hpp"
#include "src/bench/inc/ProfilerJemalloc.hpp"
#include "src/bench/inc/ProfilerMassif.hpp"
#include "src/bench/inc/ProfilerMemcheck.hpp"
#include "src/bench/inc/ProfilerBpftrace.hpp"
#include "src/bench/inc/ProfilerGperf.hpp"
#include "src/bench/inc/ProfilerOffCpu.hpp"
#include "src/bench/inc/ProfilerPerf.hpp"
#include "src/bench/inc/ProfilerRAPL.hpp"
#include "src/bench/inc/ProfilerRegistry.hpp"
#include "src/bench/inc/ProfilerRocprof.hpp"
#include "src/bench/inc/ValgrindTool.hpp"
#include "src/bench/utst/ReadinessFixtures.hpp"
#include "src/bench/utst/StderrCapture.hpp"

#include <gtest/gtest.h>

#include <cstdlib>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

using vernier::bench::PerfConfig;
using vernier::bench::PerfPlan;
using vernier::bench::PerfRegistry;
using vernier::bench::PerfRow;
using vernier::bench::ProfileFailure;
using vernier::bench::Profiler;
using vernier::bench::ProfilerRegistry;
using vernier::bench::profiler_env::artifactDirName;
using vernier::bench::profiler_env::caseArtifactDir;
using vernier::bench::profiler_env::resolveArtifactDir;

/* ----------------------------- Fixture ----------------------------- */

class ProfilerArtifactDirTest : public ::testing::Test {
protected:
  fs::path root_;
  /// No wrap for the case unless it sets one; both variables are restored after it.
  const vernier::bench::test::ScopedEnvCleared noWrap_{"VERNIER_EXTERNAL_WRAP",
                                                       "VERNIER_EXTERNAL_WRAP_DIR"};

  static void writeEnv(const char* name, const std::optional<std::string>& value) {
    if (value) {
      ::setenv(name, value->c_str(), 1);
    } else {
      ::unsetenv(name);
    }
  }

  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    root_ = fs::temp_directory_path() / ("vernier_artifact_dir_" + std::string(info->name()) + "_" +
                                         std::to_string(::getpid()));
    fs::remove_all(root_);
    fs::create_directories(root_);
  }

  void TearDown() override {
    std::error_code ec;
    fs::remove_all(root_, ec);
  }

  /// Sets the case's wrap; std::nullopt unsets that variable.
  static void setWrap(const std::optional<std::string>& tool,
                      const std::optional<std::string>& dir) {
    writeEnv("VERNIER_EXTERNAL_WRAP", tool);
    writeEnv("VERNIER_EXTERNAL_WRAP_DIR", dir);
  }

  PerfConfig configFor(const std::string& tool) const {
    PerfConfig cfg;
    cfg.profileTool = tool;
    cfg.artifactRoot = root_.string();
    return cfg;
  }

  /// Names of the entries directly under the test's root, sorted.
  std::vector<std::string> entries() const {
    std::vector<std::string> names;
    for (const auto& entry : fs::directory_iterator(root_)) {
      names.push_back(entry.path().filename().string());
    }
    std::sort(names.begin(), names.end());
    return names;
  }
};

/// Backends `bench run` wraps, with the suffix of their per-test folder,
/// each built from a decision that lets it run.
/// The GPU ones live in libbench_cuda and are covered by the same shared
/// function.
struct WrappedBackend {
  const char* tool;
  const char* suffix;
  std::function<std::unique_ptr<Profiler>(const PerfConfig&, const std::string&)> construct;
};

template <typename T, typename Plan> WrappedBackend wrapped(const char* tool, const char* suffix) {
  return {tool, suffix, [](const PerfConfig& cfg, const std::string& name) {
            return std::unique_ptr<Profiler>(new T(cfg, name, std::make_shared<const Plan>()));
          }};
}

static std::vector<WrappedBackend> wrappedBackends() {
  using vernier::bench::valgrind_tool::ValgrindPlan;
  return {wrapped<vernier::bench::CallgrindProfiler, ValgrindPlan>("callgrind", "callgrind"),
          wrapped<vernier::bench::MassifProfiler, ValgrindPlan>("massif", "massif"),
          wrapped<vernier::bench::MemcheckProfiler, ValgrindPlan>("memcheck", "memcheck"),
          wrapped<vernier::bench::HelgrindProfiler, ValgrindPlan>("helgrind", "helgrind"),
          wrapped<vernier::bench::HeaptrackProfiler, vernier::bench::HeaptrackPlan>("heaptrack",
                                                                                    "heaptrack"),
          wrapped<vernier::bench::JemallocProfiler, vernier::bench::JemallocPlan>("jemalloc",
                                                                                  "jemalloc")};
}

/// A perf decision that lets the profiler run; its tool is never launched here.
static std::shared_ptr<const PerfPlan> perfThatRuns() {
  auto plan = std::make_shared<PerfPlan>();
  plan->perf = "/nonexistent/perf";
  return plan;
}

/// Every backend that takes a per-test folder, built from a decision that
/// lets it run: those that collect in the process.
static std::vector<WrappedBackend> foldedBackends() {
  std::vector<WrappedBackend> backends;
  backends.push_back({"perf", "perf", [](const PerfConfig& cfg, const std::string& name) {
                        return std::unique_ptr<Profiler>(
                            new vernier::bench::PerfStatProfiler(cfg, name, perfThatRuns()));
                      }});
  backends.push_back(
      wrapped<vernier::bench::GperfProfiler, vernier::bench::GperfPlan>("gperf", "gperf"));
  backends.push_back(
      wrapped<vernier::bench::BpftraceProfiler, vernier::bench::BpftracePlan>("bpftrace", "bpf"));
  backends.push_back(
      wrapped<vernier::bench::OffCpuProfiler, vernier::bench::OffCpuPlan>("offcpu", "offcpu"));
  backends.push_back(
      wrapped<vernier::bench::RAPLProfiler, vernier::bench::RaplPlan>("rapl", "rapl"));
  return backends;
}

/* ----------------------------- API Tests ----------------------------- */

/// Inverse of the encoding artifactDirName() applies to a test name: the
/// folder name without its ".<suffix>", decoded left to right.
static std::string decodeTestName(const std::string& folder, const std::string& suffix) {
  const std::string ENCODED = folder.substr(0, folder.size() - suffix.size() - 1);
  std::string name;
  for (std::size_t i = 0; i < ENCODED.size(); ++i) {
    if (ENCODED.compare(i, 3, "+2F") == 0) {
      name += '/';
      i += 2;
    } else if (ENCODED.compare(i, 3, "+2B") == 0) {
      name += '+';
      i += 2;
    } else {
      name += ENCODED[i];
    }
  }
  return name;
}

/** @test A name without '/' or '+' is used as it is; '/' never reaches the folder name */
TEST(ArtifactDirNameTest, OrdinaryNamesUnchangedAndSlashesEncoded) {
  EXPECT_EQ(artifactDirName("Suite.Case", "perf"), "Suite.Case.perf");
  EXPECT_EQ(artifactDirName("My_Suite.Case_1-a b", "gperf"), "My_Suite.Case_1-a b.gperf");
  EXPECT_EQ(artifactDirName("Load.At50%", "perf"), "Load.At50%.perf");
  EXPECT_EQ(artifactDirName("Copy.n=1000", "perf"), "Copy.n=1000.perf");
  EXPECT_EQ(artifactDirName("Parts/Join.V0/n1000", "gperf"), "Parts+2FJoin.V0+2Fn1000.gperf");
  EXPECT_EQ(artifactDirName("Lang.C++/0", "perf"), "Lang.C+2B+2B+2F0.perf");
}

/**
 * @test Encoding a GoogleTest name adds no character that a consumer of the path interprets
 *
 * The folder is passed, unquoted, in output-path options to valgrind and nsys
 * ('%' starts a substitution), inside jemalloc's MALLOC_CONF (',' ends an
 * option), to heaptrack -o and perf -o, and in shell command lines.
 */
TEST(ArtifactDirNameTest, EncodingAddsNoCharacterItsConsumersInterpret) {
  const std::string INTERPRETED = "/%,: \t\n\"'$`\\*?[];&|<>()#!=@{}^";
  // GoogleTest names are letters, digits and '_', with '/' and '.' as separators.
  const std::vector<std::string> NAMES = {
      "A/B.Run/0",   "Sizes/Copy.Run/3",     "P/S/0.T", "/", "//",
      "A_B/C.Run/0", "Deep/er/Suite.Case/12"};
  for (const auto& name : NAMES) {
    for (const char* suffix : {"callgrind", "nsight", "jemalloc", "compute-sanitizer"}) {
      const std::string FOLDER = artifactDirName(name, suffix);
      EXPECT_EQ(FOLDER.find_first_of(INTERPRETED), std::string::npos)
          << "'" << name << "' -> '" << FOLDER << "'";
      EXPECT_NE(FOLDER.front(), '~') << FOLDER;
      EXPECT_NE(FOLDER.front(), '-') << FOLDER;
    }
  }
}

/** @test Names built to collide under a plain substitution map to distinct, decodable folders */
TEST(ArtifactDirNameTest, AdversarialNamesMapToDistinctFolders) {
  const std::vector<std::string> NAMES = {
      "A_B/C.Run/0", "A/B_C.Run/0", "A_B_C.Run_0", "A/B/C.Run/0", "A//B",      "A/_B",
      "A_/B",        "A__B",        "A+2FB",       "A/B",         "A+2B2FB",   "A+/B",
      "A+2B/B",      "A+2F/B",      "+",           "++",          "+2F",       "/",
      "//",          "+/",          "/+",          "A+",          "A+2",       "A+2f/B",
      "S.T/0",       "S.T+2F0",     "S.T_0",       "S.T.0",       ".",         "..",
      "a/b.perf/c",  "a/b",         "a+2Fb.perf",  "trailing/",   "trailing_", "trailing+2F",
      "A%2FB",       "A%/B",        "A=2FB",       "A=/B",
  };
  ASSERT_EQ(std::set<std::string>(NAMES.begin(), NAMES.end()).size(), NAMES.size())
      << "the input names themselves must be distinct";

  std::set<std::string> folders;
  for (const auto& name : NAMES) {
    const std::string FOLDER = artifactDirName(name, "gperf");
    EXPECT_EQ(FOLDER.find('/'), std::string::npos) << name << " -> " << FOLDER;
    EXPECT_EQ(decodeTestName(FOLDER, "gperf"), name) << FOLDER << " does not decode to its name";
    EXPECT_TRUE(folders.insert(FOLDER).second)
        << "'" << name << "' shares the folder name '" << FOLDER << "' with another test";
  }
  EXPECT_EQ(folders.size(), NAMES.size());
}

/** @test A parameterized test name yields one flat folder under the root, not a nested path */
TEST_F(ProfilerArtifactDirTest, ParameterizedNameGetsOneFlatFolder) {
  const vernier::bench::test::StderrCapture QUIET;
  const vernier::bench::PerfStatProfiler PERF(configFor("perf"), "Parts/Join.V0/n1000",
                                              perfThatRuns());
  const vernier::bench::GperfProfiler GPERF(configFor("gperf"), "Parts/Join.V0/n1000",
                                            std::make_shared<const vernier::bench::GperfPlan>());

  EXPECT_EQ(entries(), (std::vector<std::string>{"Parts+2FJoin.V0+2Fn1000.gperf",
                                                 "Parts+2FJoin.V0+2Fn1000.perf"}));
  EXPECT_EQ(PERF.artifactDir(), (root_ / "Parts+2FJoin.V0+2Fn1000.perf").string());
  EXPECT_EQ(GPERF.artifactDir(), (root_ / "Parts+2FJoin.V0+2Fn1000.gperf").string());
}

/** @test Under the runner's wrap no per-test folder appears and the wrap folder is reported */
TEST_F(ProfilerArtifactDirTest, WrappedBackendCreatesNoFolderAndReportsWrapFolder) {
  const vernier::bench::test::StderrCapture QUIET;
  for (const auto& backend : wrappedBackends()) {
    const std::string WRAP_DIR = "bench-out/Binary_PTEST." + std::string(backend.tool);
    setWrap(backend.tool, WRAP_DIR);
    const auto PROF = backend.construct(configFor(backend.tool), "Suite.Case");
    EXPECT_EQ(PROF->artifactDir(), WRAP_DIR) << backend.tool;
    EXPECT_TRUE(entries().empty()) << backend.tool << " left '" << entries().front()
                                   << "' behind for a run whose data is in the wrap folder";
  }
}

/** @test A wrap by another tool does not redirect this backend */
TEST_F(ProfilerArtifactDirTest, WrapByAnotherToolIsIgnored) {
  const vernier::bench::test::StderrCapture QUIET;
  setWrap("massif", "bench-out/Binary_PTEST.massif");
  const vernier::bench::PerfStatProfiler PERF(configFor("perf"), "Suite.Case", perfThatRuns());
  EXPECT_EQ(PERF.artifactDir(), (root_ / "Suite.Case.perf").string());
  EXPECT_EQ(entries(), std::vector<std::string>{"Suite.Case.perf"});
}

/**
 * @test A wrap named by the alias of its backend is that wrap: with
 * VERNIER_EXTERNAL_WRAP=nsys and a request for nsight, nsight and a request
 * named nsys, or the alias on both sides, the folder is the wrap's and none
 * is created; another tool's request under that wrap, and a request with no
 * tool named under no wrap, get their per-test folders.
 */
TEST_F(ProfilerArtifactDirTest, WrapNamedByItsAliasIsTheWrap) {
  const std::string WRAP_DIR = "bench-out/Binary_PTEST.nsight";
  const std::string ROOT = root_.string();
  for (const auto& [WRAP, TOOL] : std::vector<std::pair<std::string, std::string>>{
           {"nsys", "nsight"}, {"nsight", "nsys"}, {"nsys", "nsys"}}) {
    setWrap(WRAP, WRAP_DIR);
    EXPECT_EQ(resolveArtifactDir(TOOL, ROOT, "Suite.Case", "nsight"), WRAP_DIR)
        << "wrap " << WRAP << ", request " << TOOL;
  }
  EXPECT_TRUE(entries().empty()) << "a folder created under the wrap";
  EXPECT_EQ(resolveArtifactDir("perf", ROOT, "Suite.Case", "perf"),
            (root_ / "Suite.Case.perf").string());
  setWrap(std::nullopt, std::nullopt);
  EXPECT_EQ(resolveArtifactDir("", ROOT, "Suite.Case", "bpf"), (root_ / "Suite.Case.bpf").string());
  EXPECT_EQ(entries(), (std::vector<std::string>{"Suite.Case.bpf", "Suite.Case.perf"}));
}

namespace {

/// A backend's own constructor or factory, built directly instead of by the registry.
struct DirectBackend {
  std::string name;
  std::function<std::unique_ptr<Profiler>(const PerfConfig&, const std::string&)> make;
};

template <typename T> DirectBackend constructed(const std::string& name) {
  return {name + " (constructor)", [](const PerfConfig& cfg, const std::string& test) {
            return std::unique_ptr<Profiler>(new T(cfg, test));
          }};
}

/// Every backend's own factory and constructor: each decides its request.
std::vector<DirectBackend> directBackends() {
  using namespace vernier::bench;
  return {{"callgrind", makeCallgrindProfiler},
          {"massif", makeMassifProfiler},
          {"memcheck", makeMemcheckProfiler},
          {"helgrind", makeHelgrindProfiler},
          {"heaptrack", makeHeaptrackProfiler},
          {"rocprof", makeRocprofProfiler},
          {"perf", makePerfProfiler},
          {"gperf", makeGperfProfiler},
          {"bpftrace", makeBpftraceProfiler},
          {"offcpu", makeOffCpuProfiler},
          {"jemalloc", makeJemallocProfiler},
          {"rapl", makeRAPLProfiler},
          constructed<CallgrindProfiler>("callgrind"),
          constructed<MassifProfiler>("massif"),
          constructed<MemcheckProfiler>("memcheck"),
          constructed<HelgrindProfiler>("helgrind"),
          constructed<HeaptrackProfiler>("heaptrack"),
          constructed<RocprofProfiler>("rocprof"),
          constructed<PerfStatProfiler>("perf"),
          constructed<GperfProfiler>("gperf"),
          constructed<BpftraceProfiler>("bpftrace"),
          constructed<OffCpuProfiler>("offcpu"),
          constructed<JemallocProfiler>("jemalloc"),
          constructed<RAPLProfiler>("rapl")};
}

/// What one way of building a profiler for a request led to.
struct Built {
  std::vector<std::string> failures; ///< "<backend>|<test>|<stage>|<message>|<hint>" each.
  int status = -1;                   ///< finishRun()'s status with the tests passed.
  bool profiler = false;             ///< A profiler that names a folder was built.
  std::string tool;                  ///< The profiler's toolName(); "" for none.
  std::string dir;                   ///< The profiler's artifactDir(); "" for none.
};

/// Build a profiler for @p cfg through @p make, run its hooks for two
/// windows, as a case that measures again, and end the run.
Built build(const PerfConfig& cfg,
            const std::function<std::unique_ptr<Profiler>(const PerfConfig&)>& make) {
  ProfilerRegistry& registry = ProfilerRegistry::instance();
  registry.resetFailures();
  registry.resetReadiness();
  Built out;
  const std::unique_ptr<Profiler> PROFILER = make(cfg);
  out.profiler = PROFILER != nullptr && !PROFILER->artifactDir().empty();
  if (PROFILER) {
    out.tool = PROFILER->toolName();
    out.dir = PROFILER->artifactDir();
    for (int window = 0; window < 2; ++window) {
      PROFILER->beforeMeasure();
      PROFILER->afterMeasure(vernier::bench::Stats{});
    }
  }
  for (const ProfileFailure& F : registry.failures()) {
    out.failures.push_back(F.backend + "|" + F.test + "|" +
                           std::to_string(static_cast<int>(F.result.stage)) + "|" +
                           F.result.report.message + "|" + F.result.report.hint);
  }
  out.status = registry.finishRun(cfg, 0, 1);
  registry.resetFailures();
  registry.resetReadiness();
  return out;
}

} // namespace

/**
 * @test A request the registry refuses is refused as the registry refuses it
 * by every backend's own factory and constructor: the same recorded failure
 * (cause, message, remedy), no folder, and a run that exits 4. The requests:
 * a mode word no backend takes; a sampling rate, which the registry refuses
 * for every backend but gperf before its check (gperf's check refuses this
 * one, its variable unset); and a request nothing here can serve, which each
 * backend's check refuses: perf's, bpftrace's and offcpu's with their tools
 * absent, rocprof's in a process rocprof does not run, and gperf's heap
 * profile where the build has none. The tools are made absent with an empty
 * PATH, and rocprof's injection with its variables unset.
 */
TEST_F(ProfilerArtifactDirTest, DirectConstructionIsTheRegistrys) {
  const vernier::bench::test::FakeToolDir empty;
  ASSERT_TRUE(empty.ok());
  const vernier::bench::test::ScopedEnv path("PATH", empty.path());
  const vernier::bench::test::ScopedEnv rate("CPUPROFILE_FREQUENCY", nullptr);
  const vernier::bench::test::ScopedEnv rocprofTool("ROCP_TOOL_LIB", nullptr);
  const vernier::bench::test::ScopedEnv rocprofLibrary("ROCPROFILER_LIBRARY", nullptr);
  const vernier::bench::test::StderrCapture QUIET;
  // Each kind makes the request for one backend, and says whether it is a
  // request the registry refuses for that backend.
  using Refused = std::function<bool(const std::string& name, PerfConfig& cfg)>;
  const std::vector<std::pair<std::string, Refused>> KINDS{
      {"a mode word",
       [](const std::string&, PerfConfig& c) {
         c.profileArgs = "not-a-mode";
         return true;
       }},
      {"a rate",
       [](const std::string&, PerfConfig& c) {
         c.profileFrequency = 250;
         return true;
       }},
      {"what nothing here can serve", [](const std::string& name, PerfConfig& c) {
         if (name == "gperf") {
           c.profileArgs = "heap";
           return UB_HAS_GPERF_HEAP == 0;
         }
         return name == "perf" || name == "bpftrace" || name == "offcpu" || name == "rocprof";
       }}};
  for (const auto& [KIND, REFUSED] : KINDS) {
    for (const DirectBackend& BACKEND : directBackends()) {
      const std::string NAME = BACKEND.name.substr(0, BACKEND.name.find(' '));
      PerfConfig cfg = configFor(NAME);
      if (!REFUSED(NAME, cfg)) {
        continue;
      }
      const std::string ROW = BACKEND.name + ", " + KIND;
      const Built REGISTRY = build(cfg, [&](const PerfConfig& c) {
        return ProfilerRegistry::instance().make(NAME, c, "Pair.Registry");
      });
      const Built DIRECT =
          build(cfg, [&](const PerfConfig& c) { return BACKEND.make(c, "Pair.Direct"); });
      EXPECT_EQ(REGISTRY.failures.size(), 1U) << ROW;
      EXPECT_EQ(DIRECT.failures, REGISTRY.failures) << ROW;
      EXPECT_EQ(REGISTRY.status, 4) << ROW;
      EXPECT_EQ(DIRECT.status, 4) << ROW;
      EXPECT_FALSE(DIRECT.profiler) << ROW << ": a refused request may collect";
      EXPECT_TRUE(entries().empty()) << ROW << " left '" << entries().front() << "'";
    }
  }
}

/**
 * @test One request has one decision whatever builds its profiler: two
 * direct constructions, the direct factory and the registry share it, so
 * perf's check runs once (one `perf --version` of the fake on PATH), and
 * each gets its folder.
 */
TEST_F(ProfilerArtifactDirTest, DirectConstructionsShareTheRegistrysDecision) {
  const vernier::bench::test::FakeToolDir tools;
  ASSERT_TRUE(tools.ok());
  const std::string PERF = tools.install("fake_perf.sh", "perf");
  const vernier::bench::test::ScopedEnv PATH("PATH", tools.path());
  const vernier::bench::test::ScopedEnv LOG("FAKE_LOG", tools.logPath());
  const vernier::bench::test::StderrCapture QUIET;
  ProfilerRegistry& registry = ProfilerRegistry::instance();
  registry.resetFailures();
  registry.resetReadiness();
  const PerfConfig CFG = configFor("perf");
  const vernier::bench::PerfStatProfiler FIRST(CFG, "Once.First");
  const vernier::bench::PerfStatProfiler SECOND(CFG, "Once.Second");
  const std::unique_ptr<Profiler> FACTORY = vernier::bench::makePerfProfiler(CFG, "Once.Factory");
  const std::unique_ptr<Profiler> REGISTRY = registry.make("perf", CFG, "Once.Registry");
  EXPECT_EQ(tools.logLines("perf " + PERF + " --version").size(), 1U) << tools.log();
  ASSERT_NE(FACTORY, nullptr);
  EXPECT_EQ(entries(), (std::vector<std::string>{"Once.Factory.perf", "Once.First.perf",
                                                 "Once.Registry.perf", "Once.Second.perf"}));
  EXPECT_TRUE(registry.failures().empty());
  registry.resetFailures();
  registry.resetReadiness();
}

/**
 * @test A profiler a benchmark builds with no --profile is decided as the
 * backend it is: under the runner's wrap of its tool its request is the
 * wrapped one the registry decides for a guarded case, so the two share one
 * decision (one `perf --version`) and the wrap's folder, and no per-test
 * folder is made.
 */
TEST_F(ProfilerArtifactDirTest, DirectConstructionWithoutAProfileIsTheBackendsRequest) {
  const vernier::bench::test::FakeToolDir tools;
  ASSERT_TRUE(tools.ok());
  const std::string PERF = tools.install("fake_perf.sh", "perf");
  const vernier::bench::test::ScopedEnv PATH("PATH", tools.path());
  const vernier::bench::test::ScopedEnv LOG("FAKE_LOG", tools.logPath());
  const vernier::bench::test::StderrCapture QUIET;
  const std::string WRAP_DIR = "bench-out/Binary_PTEST.perf";
  setWrap("perf", WRAP_DIR);
  ProfilerRegistry& registry = ProfilerRegistry::instance();
  registry.resetFailures();
  registry.resetReadiness();
  const std::unique_ptr<Profiler> GUARDED =
      registry.make("perf", configFor("perf"), "Unnamed.Guarded");
  const vernier::bench::PerfStatProfiler OWN(configFor(""), "Unnamed.Own");
  EXPECT_EQ(tools.logLines("perf " + PERF + " --version").size(), 1U) << tools.log();
  EXPECT_EQ(GUARDED->artifactDir(), WRAP_DIR);
  EXPECT_EQ(OWN.artifactDir(), WRAP_DIR);
  EXPECT_TRUE(entries().empty()) << "a per-test folder under the wrap: " << entries().front();
  EXPECT_TRUE(registry.failures().empty());
  registry.resetFailures();
  registry.resetReadiness();
}

/** @test A decision for a name no backend is registered under fails the run, as make() says. */
TEST_F(ProfilerArtifactDirTest, DecisionForAnUnknownNameIsTheRunsFailure) {
  ProfilerRegistry& registry = ProfilerRegistry::instance();
  registry.resetFailures();
  const vernier::bench::test::StderrCapture QUIET;
  const vernier::bench::ReadinessResult DECIDED =
      registry.decideFor("no-such-profiler", configFor("no-such-profiler"));
  EXPECT_FALSE(DECIDED.collectionReady());
  const std::vector<ProfileFailure> FAILURES = registry.failures();
  ASSERT_EQ(FAILURES.size(), 1U);
  EXPECT_EQ(FAILURES[0].backend, "no-such-profiler");
  EXPECT_EQ(FAILURES[0].result.report.message, "unknown profiler 'no-such-profiler'");
  registry.resetFailures();
}

/**
 * @test A backend's folder follows the wrap of its own tool, whatever the
 * configuration's --profile names: built with none (a benchmark's own
 * construction) under its tool's wrap, it reports the wrap's folder; built
 * for a request that names another tool, under that tool's wrap, it names
 * no folder. Neither creates one.
 */
TEST_F(ProfilerArtifactDirTest, WrapIsReadByTheBackendsName) {
  const vernier::bench::test::StderrCapture QUIET;
  for (const auto& backend : wrappedBackends()) {
    const std::string TOOL = backend.tool;
    const std::string WRAP_DIR = "bench-out/Binary_PTEST." + TOOL;
    setWrap(TOOL, WRAP_DIR);
    EXPECT_EQ(backend.construct(configFor(""), "Suite.Unnamed")->artifactDir(), WRAP_DIR) << TOOL;
    const std::string OTHER = TOOL == "massif" ? "memcheck" : "massif";
    setWrap(OTHER, "bench-out/Binary_PTEST." + OTHER);
    EXPECT_EQ(backend.construct(configFor(OTHER), "Suite.Other")->artifactDir(), "")
        << TOOL << " under " << OTHER << "'s wrap";
  }
  EXPECT_TRUE(entries().empty()) << "a folder: " << entries().front();
}

/**
 * @test rocprof names no folder under any wrap: its reports are where its -o
 * option points, which this process cannot see, and bench run never wraps
 * it. With VERNIER_EXTERNAL_WRAP naming rocprof and a folder, the planned
 * profiler and one built directly under rocprof's injection name none,
 * create none, record no failure, and the run exits 0.
 */
TEST_F(ProfilerArtifactDirTest, RocprofNamesNoFolderUnderAnyWrap) {
  const vernier::bench::test::ScopedEnv injected("ROCPROFILER_LIBRARY", "librocprofiler64.so");
  const vernier::bench::test::StderrCapture QUIET;
  setWrap("rocprof", (root_ / "Binary_PTEST.rocprof").string());
  const Built PLANNED = build(configFor("rocprof"), [](const PerfConfig& c) {
    return std::unique_ptr<Profiler>(new vernier::bench::RocprofProfiler(
        c, "Suite.Planned", std::make_shared<const vernier::bench::RocprofPlan>()));
  });
  const Built DIRECT = build(configFor("rocprof"), [](const PerfConfig& c) {
    return std::unique_ptr<Profiler>(new vernier::bench::RocprofProfiler(c, "Suite.Direct"));
  });
  for (const auto& [WHICH, BUILT] :
       std::vector<std::pair<std::string, Built>>{{"planned", PLANNED}, {"direct", DIRECT}}) {
    EXPECT_EQ(BUILT.tool, "rocprof") << WHICH;
    EXPECT_EQ(BUILT.dir, "") << WHICH;
    EXPECT_TRUE(BUILT.failures.empty()) << WHICH << ": " << BUILT.failures.front();
    EXPECT_EQ(BUILT.status, 0) << WHICH;
  }
  EXPECT_TRUE(entries().empty()) << "a folder: " << entries().front();
}

/**
 * @test A request whose analysis only cannot run still collects when built
 * directly, as through the registry: the backend's profiler, and the same
 * recorded analysis failure; the control, the same request without the
 * analysis, collects and records nothing. rocprof's injection marks the
 * process as one rocprof runs, a wrap started by hand, so no folder is made.
 */
TEST_F(ProfilerArtifactDirTest, DirectAnalysisFailureAndSuccessAreTheRegistrys) {
  const vernier::bench::test::ScopedEnv injected("ROCPROFILER_LIBRARY", "librocprofiler64.so");
  const vernier::bench::test::StderrCapture QUIET;
  for (const bool ANALYZE : {true, false}) {
    PerfConfig cfg = configFor("rocprof");
    cfg.profileAnalyze = ANALYZE;
    const Built REGISTRY = build(cfg, [](const PerfConfig& c) {
      return ProfilerRegistry::instance().make("rocprof", c, "Pair.Registry");
    });
    vernier::bench::test::StderrCapture directErr;
    const Built DIRECT = build(cfg, [](const PerfConfig& c) {
      return vernier::bench::makeRocprofProfiler(c, "Pair.Direct");
    });
    const std::string DIRECT_TEXT = directErr.text();
    EXPECT_EQ(DIRECT_TEXT.find("nothing was profiled"), std::string::npos)
        << "analyze " << ANALYZE << ": a profiler built directly collected\n"
        << DIRECT_TEXT;
    EXPECT_EQ(REGISTRY.tool, "rocprof") << "analyze " << ANALYZE << ": the registry's no-op";
    EXPECT_EQ(DIRECT.failures, REGISTRY.failures) << "analyze " << ANALYZE;
    EXPECT_EQ(REGISTRY.failures.size(), ANALYZE ? 1U : 0U) << "analyze " << ANALYZE;
    EXPECT_EQ(DIRECT.status, ANALYZE ? 4 : 0) << "analyze " << ANALYZE;
    EXPECT_TRUE(entries().empty()) << "analyze " << ANALYZE << ": " << entries().front();
  }
}

/**
 * @test A planned factory builds its backend from the plan of the decision:
 * perf's from a perf plan, which it runs; a decision holding another
 * backend's plan, an error of the check the registry trusts, is the run's
 * internal failure and gives a profiler that names no tool.
 */
TEST_F(ProfilerArtifactDirTest, PlannedProfilerTakesOnlyItsBackendsPlan) {
  using vernier::bench::PerfStatProfiler;
  using vernier::bench::detail::plannedProfiler;
  ProfilerRegistry& registry = ProfilerRegistry::instance();
  registry.resetFailures();
  const vernier::bench::test::StderrCapture QUIET;
  vernier::bench::ReadinessResult decided =
      vernier::bench::readinessResult(vernier::bench::ReadinessCause::READY, "ready", "");
  decided.plan = perfThatRuns();
  const auto PERF =
      plannedProfiler<PerfStatProfiler, PerfPlan>("perf", configFor("perf"), "Plan.Perf", decided);
  EXPECT_NE(dynamic_cast<const PerfStatProfiler*>(PERF.get()), nullptr);
  EXPECT_EQ(PERF->artifactDir(), (root_ / "Plan.Perf.perf").string());
  EXPECT_TRUE(registry.failures().empty());

  decided.plan = std::make_shared<const vernier::bench::GperfPlan>();
  const auto OTHER =
      plannedProfiler<PerfStatProfiler, PerfPlan>("perf", configFor("perf"), "Plan.Other", decided);
  ASSERT_NE(OTHER, nullptr);
  EXPECT_EQ(OTHER->toolName(), "") << "a profiler without its plan";
  const std::vector<ProfileFailure> FAILURES = registry.failures();
  ASSERT_EQ(FAILURES.size(), 1U);
  EXPECT_EQ(FAILURES[0].backend, "perf");
  EXPECT_EQ(FAILURES[0].test, "");
  EXPECT_EQ(FAILURES[0].result.cause, vernier::bench::ReadinessCause::INTERNAL);
  EXPECT_EQ(FAILURES[0].result.report.message,
            "internal: the perf check's decision holds no plan its profiler runs");
  EXPECT_EQ(entries(), std::vector<std::string>{"Plan.Perf.perf"});
  registry.resetFailures();
}

/** @test A wrap that does not say where it writes yields no folder and no claim about one */
TEST_F(ProfilerArtifactDirTest, WrapWithoutFolderReportsNothing) {
  setWrap("massif", std::nullopt);
  EXPECT_EQ(resolveArtifactDir("massif", root_.string(), "Suite.Case", "massif"), "");
  EXPECT_TRUE(entries().empty());
}

/**
 * @test The folder rule says why a folder of this process's is missing: no
 * reason for one it created or found, the reason for one it cannot create,
 * and none for the runner's folder, whatever the caller held before.
 */
TEST_F(ProfilerArtifactDirTest, ResolveSaysWhyTheFolderIsMissing) {
  const std::string OWN = (root_ / "Suite.Case.perf").string();
  for (int call = 0; call < 2; ++call) { // created, then found
    std::error_code ec = std::make_error_code(std::errc::io_error);
    EXPECT_EQ(resolveArtifactDir("perf", root_.string(), "Suite.Case", "perf", ec), OWN);
    EXPECT_FALSE(ec) << "call " << call << ": " << ec.message();
  }
  const fs::path FILE_ROOT = root_ / "results.csv";
  {
    std::ofstream file(FILE_ROOT);
    file << "a regular file\n";
  }
  std::error_code ec;
  EXPECT_EQ(resolveArtifactDir("perf", FILE_ROOT.string(), "Suite.Case", "perf", ec),
            (FILE_ROOT / "Suite.Case.perf").string());
  EXPECT_EQ(ec, std::errc::not_a_directory) << ec.message();
  setWrap("perf", "bench-out/Binary_PTEST.perf");
  EXPECT_EQ(resolveArtifactDir("perf", FILE_ROOT.string(), "Suite.Case", "perf", ec),
            "bench-out/Binary_PTEST.perf");
  EXPECT_FALSE(ec) << "the runner's folder is the runner's to create: " << ec.message();
}

/**
 * @test Each measured window after a case's first has a folder of its own:
 * the case's folder for the first (and for a window numbered 0), the sibling
 * `<case>.<tool>.<n>` for the n-th, each created as it is asked for, with a
 * parameterized name encoded as the case's is. One that cannot be created is
 * the case's failure, as the case's folder is; under the runner's wrap every
 * window's folder is the runner's, and none is created.
 */
TEST_F(ProfilerArtifactDirTest, EachWindowAfterTheFirstHasAFolderOfItsOwn) {
  using vernier::bench::profiler_env::windowArtifactDir;
  ProfilerRegistry& registry = ProfilerRegistry::instance();
  registry.resetFailures();
  const std::string ROOT = root_.string();
  EXPECT_EQ(windowArtifactDir("perf", ROOT, "Suite.Case", "perf", 1), ROOT + "/Suite.Case.perf");
  EXPECT_EQ(windowArtifactDir("perf", ROOT, "Suite.Case", "perf", 0), ROOT + "/Suite.Case.perf");
  EXPECT_EQ(windowArtifactDir("perf", ROOT, "Suite.Case", "perf", 2), ROOT + "/Suite.Case.perf.2");
  EXPECT_EQ(windowArtifactDir("gperf", ROOT, "Parts/Join.V0/n1000", "gperf", 12),
            ROOT + "/Parts+2FJoin.V0+2Fn1000.gperf.12");
  EXPECT_EQ(entries(), (std::vector<std::string>{"Parts+2FJoin.V0+2Fn1000.gperf.12",
                                                 "Suite.Case.perf", "Suite.Case.perf.2"}));
  EXPECT_TRUE(registry.failures().empty());

  const fs::path FILE_ROOT = root_ / "results.csv";
  {
    std::ofstream file(FILE_ROOT);
    file << "a regular file\n";
  }
  const vernier::bench::test::StderrCapture QUIET;
  EXPECT_FALSE(windowArtifactDir("offcpu", FILE_ROOT.string(), "Suite.Case", "offcpu", 3));
  const std::vector<ProfileFailure> FAILURES = registry.failures();
  ASSERT_EQ(FAILURES.size(), 1U);
  EXPECT_EQ(FAILURES[0].backend, "offcpu");
  EXPECT_EQ(FAILURES[0].test, "Suite.Case");
  EXPECT_EQ(FAILURES[0].result.report.message, "unusable: cannot create the artifact folder " +
                                                   (FILE_ROOT / "Suite.Case.offcpu.3").string() +
                                                   ": Not a directory");
  registry.resetFailures();

  setWrap("perf", "bench-out/Binary_PTEST.perf");
  EXPECT_EQ(windowArtifactDir("perf", ROOT, "Wrapped.Case", "perf", 2),
            "bench-out/Binary_PTEST.perf");
  EXPECT_EQ(entries(),
            (std::vector<std::string>{"Parts+2FJoin.V0+2Fn1000.gperf.12", "Suite.Case.perf",
                                      "Suite.Case.perf.2", "results.csv"}));
}

/// Runs in @p dir while it lives, then in the directory it started in.
class ScopedCurrentPath {
public:
  explicit ScopedCurrentPath(const fs::path& dir) : old_(fs::current_path()) {
    fs::current_path(dir);
  }
  ~ScopedCurrentPath() {
    std::error_code ec;
    fs::current_path(old_, ec);
  }
  ScopedCurrentPath(const ScopedCurrentPath&) = delete;
  ScopedCurrentPath& operator=(const ScopedCurrentPath&) = delete;

private:
  fs::path old_;
};

/**
 * @test bpftrace's capture folder: under the artifact root the case's own,
 * whatever PERF_BPF_OUT says; without a root PERF_BPF_OUT's, which every case
 * shares, created; without either the case's own in the working directory.
 * A PERF_BPF_OUT that cannot be created is the case's failure, and the
 * profiler names no folder.
 */
TEST_F(ProfilerArtifactDirTest, BpftraceFolderIsTheCasesOrPerfBpfOuts) {
  using vernier::bench::BpftracePlan;
  using vernier::bench::BpftraceProfiler;
  const auto PLAN = [](const std::string& outputDir) {
    auto plan = std::make_shared<BpftracePlan>();
    plan->outputDir = outputDir;
    return plan;
  };
  const vernier::bench::test::StderrCapture QUIET;
  ProfilerRegistry& registry = ProfilerRegistry::instance();
  registry.resetFailures();
  const std::string SHARED = (root_ / "shared").string();
  EXPECT_EQ(BpftraceProfiler(configFor("bpftrace"), "Bpf.Rooted", PLAN(SHARED)).artifactDir(),
            (root_ / "Bpf.Rooted.bpf").string());
  PerfConfig noRoot = configFor("bpftrace");
  noRoot.artifactRoot.clear();
  EXPECT_EQ(BpftraceProfiler(noRoot, "Bpf.One", PLAN(SHARED)).artifactDir(), SHARED);
  EXPECT_EQ(BpftraceProfiler(noRoot, "Bpf.Two", PLAN(SHARED)).artifactDir(), SHARED);
  {
    const ScopedCurrentPath HERE(root_);
    EXPECT_EQ(BpftraceProfiler(noRoot, "Bpf.Here", PLAN("")).artifactDir(), "./Bpf.Here.bpf");
  }
  EXPECT_EQ(entries(), (std::vector<std::string>{"Bpf.Here.bpf", "Bpf.Rooted.bpf", "shared"}));
  EXPECT_TRUE(registry.failures().empty());

  const fs::path FILE_ROOT = root_ / "results.csv";
  {
    std::ofstream file(FILE_ROOT);
    file << "a regular file\n";
  }
  EXPECT_EQ(
      BpftraceProfiler(noRoot, "Bpf.Blocked", PLAN((FILE_ROOT / "out").string())).artifactDir(),
      "");
  const std::vector<ProfileFailure> FAILURES = registry.failures();
  ASSERT_EQ(FAILURES.size(), 1U);
  EXPECT_EQ(FAILURES[0].test, "Bpf.Blocked");
  EXPECT_EQ(FAILURES[0].result.report.message, "unusable: cannot create the artifact folder " +
                                                   (FILE_ROOT / "out").string() +
                                                   ": Not a directory");
  registry.resetFailures();
}

/* ----------------------------- Parameterized Case Tests ----------------------------- */

// Two real parameterized suites whose full names, "A_B/C.Run/0" and
// "A/B_C.Run/0", differ only in where '/' and '_' sit. Each case profiles
// itself and checks that the folder its CSV row reports is directly under the
// root and is not the folder the other case's name maps to.
class C : public ::testing::TestWithParam<int> {};
class B_C : public ::testing::TestWithParam<int> {};

static fs::path sharedCaptureRoot() {
  return fs::temp_directory_path() /
         ("vernier_artifact_dir_param_cases_" + std::to_string(::getpid()));
}

// One root for the test program's cases, removed when the program exits.
struct SharedCaptureRootCleanup {
  ~SharedCaptureRootCleanup() {
    std::error_code ec;
    fs::remove_all(sharedCaptureRoot(), ec);
  }
};
static const SharedCaptureRootCleanup SHARED_CAPTURE_ROOT_CLEANUP;

/// A profiler that only takes its per-test folder, as every backend takes
/// it: a folder it cannot create is its case's failure, and it names none.
class FolderOnlyProfiler final : public Profiler {
public:
  FolderOnlyProfiler(const PerfConfig& cfg, const std::string& testName)
      : dir_(
            caseArtifactDir("folder-fixture", cfg.artifactRoot, testName, "fixture").value_or("")) {
  }
  std::string toolName() const noexcept override { return "folder-fixture"; }
  std::string artifactDir() const noexcept override { return dir_; }

private:
  std::string dir_;
};

/// Registers, for one case, a backend whose request always runs: its check is
/// always ready and it needs no installed tool.
class FolderFixtureBackend {
public:
  static constexpr const char* NAME = "folder-fixture";
  FolderFixtureBackend() {
    ProfilerRegistry::instance().registerReadinessBackend(
        NAME,
        [](const vernier::bench::ReadinessRequest&, const vernier::bench::ReadinessContext&) {
          return vernier::bench::readinessResult(vernier::bench::ReadinessCause::READY,
                                                 "always ready", "");
        },
        [](const PerfConfig& cfg, const std::string& testName,
           const vernier::bench::ReadinessResult&) {
          return std::unique_ptr<Profiler>(std::make_unique<FolderOnlyProfiler>(cfg, testName));
        },
        "");
  }
  ~FolderFixtureBackend() { ProfilerRegistry::instance().unregisterBackend(NAME); }
  FolderFixtureBackend(const FolderFixtureBackend&) = delete;
  FolderFixtureBackend& operator=(const FolderFixtureBackend&) = delete;
};

/** @test The CSV row's profileDir carries the wrap folder for a wrapped run */
TEST_F(ProfilerArtifactDirTest, CsvProfileDirPointsAtWrapFolder) {
  const vernier::bench::test::StderrCapture QUIET;
  // A registered backend whose request always runs, wrapped by name: the
  // folder rule is the one every backend shares.
  const FolderFixtureBackend BACKEND;
  const std::string WRAP_DIR = std::string{"bench-out/Binary_PTEST."} + FolderFixtureBackend::NAME;
  setWrap(FolderFixtureBackend::NAME, WRAP_DIR);

  PerfConfig cfg = configFor(FolderFixtureBackend::NAME);
  cfg.cycles = 1;
  cfg.repeats = 2;
  cfg.warmup = 0;
  auto perf = vernier::bench::makePerfCaseWithProfiler("Suite.Case", cfg);
  static_cast<void>(PerfRegistry::instance().take());
  perf.throughputLoop([] {});

  const std::optional<PerfRow> ROW = PerfRegistry::instance().take();
  ASSERT_TRUE(ROW.has_value());
  ASSERT_TRUE(ROW->profileDir.has_value());
  EXPECT_EQ(*ROW->profileDir, WRAP_DIR);
  EXPECT_TRUE(entries().empty());
}

/**
 * @test A case whose artifact folder cannot be created fails once, at the
 * collection stage, with one message naming the folder and the reason, here a
 * root that is a regular file: every backend that takes a per-test folder,
 * built from a decision that lets it run; gperf and a registered fixture,
 * built by the registry; perf and gperf built directly. None names a folder
 * or collects in its hooks over two windows, and the run exits 4.
 */
TEST_F(ProfilerArtifactDirTest, UncreatableRootIsOneCollectionFailure) {
  const fs::path FILE_ROOT = root_ / "results.csv";
  {
    std::ofstream file(FILE_ROOT);
    file << "a regular file\n";
  }
  const auto EXPECTED = [&](const std::string& backend, const std::string& suffix) {
    return backend + "|Suite.Case|" +
           std::to_string(static_cast<int>(vernier::bench::ReadinessStage::COLLECTION)) +
           "|unusable: cannot create the artifact folder " +
           (FILE_ROOT / ("Suite.Case." + suffix)).string() +
           ": Not a directory|Choose a --profile-output-dir this user can create folders in.";
  };
  const auto CONFIG = [&](const std::string& tool) {
    PerfConfig cfg = configFor(tool);
    cfg.artifactRoot = FILE_ROOT.string();
    return cfg;
  };
  vernier::bench::test::StderrCapture err;
  for (const WrappedBackend& BACKEND : foldedBackends()) {
    const Built BUILT = build(CONFIG(BACKEND.tool), [&](const PerfConfig& c) {
      return BACKEND.construct(c, "Suite.Case");
    });
    EXPECT_EQ(BUILT.failures, std::vector<std::string>{EXPECTED(BACKEND.tool, BACKEND.suffix)})
        << BACKEND.tool;
    EXPECT_FALSE(BUILT.profiler) << BACKEND.tool << " names a folder it could not create";
    EXPECT_EQ(BUILT.status, 4) << BACKEND.tool;
  }

  ProfilerRegistry& registry = ProfilerRegistry::instance();
  const FolderFixtureBackend FIXTURE;
  std::vector<std::string> byRegistry{FolderFixtureBackend::NAME};
  if (UB_HAS_GPERF_CPU != 0) {
    byRegistry.emplace_back("gperf");
  }
  for (const std::string& NAME : byRegistry) {
    const Built BUILT = build(
        CONFIG(NAME), [&](const PerfConfig& c) { return registry.make(NAME, c, "Suite.Case"); });
    const std::string SUFFIX = NAME == "gperf" ? NAME : "fixture";
    EXPECT_EQ(BUILT.failures, std::vector<std::string>{EXPECTED(NAME, SUFFIX)}) << NAME;
    EXPECT_FALSE(BUILT.profiler) << NAME << " names a folder it could not create";
    EXPECT_EQ(BUILT.status, 4) << NAME;
  }

  // Built directly, where the request can run without a tool here: gperf in
  // the process, perf with a fake on PATH.
  const vernier::bench::test::FakeToolDir tools;
  ASSERT_TRUE(tools.ok());
  tools.install("fake_perf.sh", "perf");
  const vernier::bench::test::ScopedEnv PATH("PATH", tools.path());
  const vernier::bench::test::ScopedEnv LOG("FAKE_LOG", tools.logPath());
  std::vector<DirectBackend> direct{constructed<vernier::bench::PerfStatProfiler>("perf")};
  if (UB_HAS_GPERF_CPU != 0) {
    direct.push_back(constructed<vernier::bench::GperfProfiler>("gperf"));
  }
  for (const DirectBackend& BACKEND : direct) {
    const std::string NAME = BACKEND.name.substr(0, BACKEND.name.find(' '));
    const Built BUILT =
        build(CONFIG(NAME), [&](const PerfConfig& c) { return BACKEND.make(c, "Suite.Case"); });
    EXPECT_EQ(BUILT.failures, std::vector<std::string>{EXPECTED(NAME, NAME)}) << BACKEND.name;
    EXPECT_FALSE(BUILT.profiler) << BACKEND.name << " names a folder it could not create";
    EXPECT_EQ(BUILT.status, 4) << BACKEND.name;
  }
  const std::string TEXT = err.text();
  EXPECT_EQ(TEXT.find("previous run"), std::string::npos) << TEXT;
  EXPECT_EQ(entries(), std::vector<std::string>{"results.csv"});
}

/**
 * @test Under a wrap started by hand a backend whose tool records the whole
 * process creates no folder: the tool writes where the wrap's own options
 * say, so the profiler names no folder, and the CSV's profileDir cell is
 * empty; jemalloc names the folder of its dump prefix, the working directory
 * for a prefix without one. The rows: the six tools bench run wraps and
 * rocprof, built from a decision for a wrap started by hand; libbench's
 * Nsight and Compute Sanitizer profilers, which the registry builds in a
 * session typed by hand. A root that is a regular file changes nothing for
 * them: no failure is recorded and the run exits 0.
 */
TEST_F(ProfilerArtifactDirTest, HandStartedWrapCreatesNoFolder) {
  using vernier::bench::LaunchContext;
  using vernier::bench::valgrind_tool::ValgrindPlan;
  const auto BY_HAND = [](auto plan) {
    plan->launch = LaunchContext::MANUALLY_WRAPPED;
    return plan;
  };
  const auto JEMALLOC = [&](const std::string& prefix) {
    auto plan = BY_HAND(std::make_shared<vernier::bench::JemallocPlan>());
    plan->prefix = prefix;
    return [plan](const PerfConfig& c) {
      return std::unique_ptr<Profiler>(new vernier::bench::JemallocProfiler(c, "Suite.Case", plan));
    };
  };
  const auto VALGRIND = [&](const auto& construct) {
    const auto PLAN = BY_HAND(std::make_shared<ValgrindPlan>());
    return [PLAN, construct](const PerfConfig& c) { return construct(c, PLAN); };
  };
  struct Row {
    std::string tool; ///< The --profile value, and the profiler's tool name.
    std::string dir;  ///< The folder the profiler names.
    std::function<std::unique_ptr<Profiler>(const PerfConfig&)> make;
  };
  const vernier::bench::test::FakeToolDir tools;
  ASSERT_TRUE(tools.ok());
  tools.install("fake_nvidia_tool.sh", "compute-sanitizer");
  ProfilerRegistry& registry = ProfilerRegistry::instance();
  const auto IN_SESSION = [&](const std::string& name, const char* variable) {
    const vernier::bench::ReadinessContext CTX = tools.context({{variable, "49152"}});
    return [&registry, name, CTX](const PerfConfig& c) {
      return registry.make(name, c, "Suite.Case", CTX);
    };
  };
  const std::vector<Row> ROWS{
      {"callgrind", "", VALGRIND([](const PerfConfig& c, std::shared_ptr<const ValgrindPlan> p) {
         return std::unique_ptr<Profiler>(
             new vernier::bench::CallgrindProfiler(c, "Suite.Case", p));
       })},
      {"massif", "", VALGRIND([](const PerfConfig& c, std::shared_ptr<const ValgrindPlan> p) {
         return std::unique_ptr<Profiler>(new vernier::bench::MassifProfiler(c, "Suite.Case", p));
       })},
      {"memcheck", "", VALGRIND([](const PerfConfig& c, std::shared_ptr<const ValgrindPlan> p) {
         return std::unique_ptr<Profiler>(new vernier::bench::MemcheckProfiler(c, "Suite.Case", p));
       })},
      {"helgrind", "", VALGRIND([](const PerfConfig& c, std::shared_ptr<const ValgrindPlan> p) {
         return std::unique_ptr<Profiler>(new vernier::bench::HelgrindProfiler(c, "Suite.Case", p));
       })},
      {"heaptrack", "",
       [&](const PerfConfig& c) {
         return std::unique_ptr<Profiler>(new vernier::bench::HeaptrackProfiler(
             c, "Suite.Case", BY_HAND(std::make_shared<vernier::bench::HeaptrackPlan>())));
       }},
      {"jemalloc", (root_ / "heap").string(), JEMALLOC((root_ / "heap" / "jeprof").string())},
      {"jemalloc", ".", JEMALLOC("jeprof")},
      {"rocprof", "",
       [](const PerfConfig& c) {
         return std::unique_ptr<Profiler>(new vernier::bench::RocprofProfiler(
             c, "Suite.Case", std::make_shared<const vernier::bench::RocprofPlan>()));
       }},
      {"nsight", "", IN_SESSION("nsight", "NSYS_PROFILING_SESSION_ID")},
      {"nsys", "", IN_SESSION("nsys", "NSYS_PROFILING_SESSION_ID")},
      {"ncu", "", IN_SESSION("ncu", "NV_NSIGHT_INJECTION_PORT_BASE")},
      {"compute-sanitizer", "",
       IN_SESSION("compute-sanitizer", "NV_SANITIZER_INJECTION_PORT_BASE")}};
  const fs::path FILE_ROOT = root_ / "results.csv";
  {
    std::ofstream file(FILE_ROOT);
    file << "a regular file\n";
  }
  const vernier::bench::test::StderrCapture QUIET;
  for (const Row& ROW : ROWS) {
    const std::string TOOL = ROW.tool == "nsys" || ROW.tool == "ncu" ? "nsight" : ROW.tool;
    for (const fs::path& ROOT : {root_, FILE_ROOT}) {
      PerfConfig cfg = configFor(ROW.tool);
      cfg.artifactRoot = ROOT.string();
      const Built BUILT = build(cfg, ROW.make);
      const std::string WHAT = ROW.tool + " under the root " + ROOT.string();
      EXPECT_EQ(BUILT.tool, TOOL) << WHAT << ": no profiler of the backend";
      EXPECT_EQ(BUILT.dir, ROW.dir) << WHAT;
      EXPECT_TRUE(BUILT.failures.empty()) << WHAT << ": " << BUILT.failures.front();
      EXPECT_EQ(BUILT.status, 0) << WHAT;
      EXPECT_EQ(entries(), std::vector<std::string>{"results.csv"}) << WHAT;
    }
  }
}

/**
 * @test Built directly from a decision for a wrap started by hand, a backend
 * whose tool records the whole process names the folder its planned
 * constructor names and creates none: none, or jemalloc's dump folder. The
 * decision comes from a check registered in place of the backend's, in a
 * process of its own (a death test), so this program's registrations stay.
 */
TEST_F(ProfilerArtifactDirTest, BuiltDirectlyUnderAHandStartedWrapCreatesNoFolder) {
  using vernier::bench::LaunchContext;
  using vernier::bench::ReadinessPlan;
  const auto BY_HAND = [](auto plan) -> std::shared_ptr<const ReadinessPlan> {
    plan->launch = LaunchContext::MANUALLY_WRAPPED;
    return plan;
  };
  auto jemalloc = std::make_shared<vernier::bench::JemallocPlan>();
  jemalloc->prefix = "heap/jeprof";
  struct Row {
    std::string tool;
    std::string dir; ///< The folder the profiler names.
    std::shared_ptr<const ReadinessPlan> plan;
    std::function<std::unique_ptr<Profiler>(const PerfConfig&, const std::string&)> make;
  };
  using vernier::bench::valgrind_tool::ValgrindPlan;
  const std::vector<Row> ROWS{{"callgrind", "", BY_HAND(std::make_shared<ValgrindPlan>()),
                               constructed<vernier::bench::CallgrindProfiler>("callgrind").make},
                              {"massif", "", BY_HAND(std::make_shared<ValgrindPlan>()),
                               constructed<vernier::bench::MassifProfiler>("massif").make},
                              {"memcheck", "", BY_HAND(std::make_shared<ValgrindPlan>()),
                               constructed<vernier::bench::MemcheckProfiler>("memcheck").make},
                              {"helgrind", "", BY_HAND(std::make_shared<ValgrindPlan>()),
                               constructed<vernier::bench::HelgrindProfiler>("helgrind").make},
                              {"heaptrack", "",
                               BY_HAND(std::make_shared<vernier::bench::HeaptrackPlan>()),
                               constructed<vernier::bench::HeaptrackProfiler>("heaptrack").make},
                              {"jemalloc", "heap", BY_HAND(jemalloc),
                               constructed<vernier::bench::JemallocProfiler>("jemalloc").make},
                              {"rocprof", "", std::make_shared<const vernier::bench::RocprofPlan>(),
                               constructed<vernier::bench::RocprofProfiler>("rocprof").make}};
  const std::string SAVED = GTEST_FLAG_GET(death_test_style);
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  for (const Row& ROW : ROWS) {
    EXPECT_EXIT(
        {
          const std::shared_ptr<const ReadinessPlan> PLAN = ROW.plan;
          ProfilerRegistry::instance().registerReadinessBackend(
              ROW.tool,
              [PLAN](const vernier::bench::ReadinessRequest&,
                     const vernier::bench::ReadinessContext&) {
                vernier::bench::ReadinessResult ready = vernier::bench::readinessResult(
                    vernier::bench::ReadinessCause::READY, "ready", "");
                ready.plan = PLAN;
                return ready;
              },
              [](const PerfConfig&, const std::string&, const vernier::bench::ReadinessResult&) {
                return std::unique_ptr<Profiler>();
              },
              "");
          std::string dir;
          {
            const vernier::bench::test::StderrCapture QUIET;
            dir = ROW.make(configFor(ROW.tool), "Suite.Case")->artifactDir();
          }
          const std::string DIR = dir;
          const bool CREATED = !entries().empty();
          std::fprintf(stderr, "%s named '%s'%s\n", ROW.tool.c_str(), DIR.c_str(),
                       CREATED ? " and created a folder" : "");
          std::exit(DIR == ROW.dir && !CREATED ? 0 : 1);
        },
        ::testing::ExitedWithCode(0), "")
        << ROW.tool;
  }
  GTEST_FLAG_SET(death_test_style, SAVED);
}

/**
 * @test Built directly under bench run's wrap of its tool, a backend whose
 * tool records the whole process names no folder when the run's decision
 * refuses the request: the runner's folder is named only for a decision that
 * lets the request run. The refusal comes from a check registered in place
 * of the backend's, in a process of its own (a death test), so this
 * program's registrations stay.
 */
TEST_F(ProfilerArtifactDirTest, BuiltDirectlyAndRefusedUnderTheRunnersWrapNamesNoFolder) {
  struct Row {
    std::string tool;
    DirectBackend backend;
  };
  const std::vector<Row> ROWS{
      {"callgrind", constructed<vernier::bench::CallgrindProfiler>("callgrind")},
      {"massif", constructed<vernier::bench::MassifProfiler>("massif")},
      {"memcheck", constructed<vernier::bench::MemcheckProfiler>("memcheck")},
      {"helgrind", constructed<vernier::bench::HelgrindProfiler>("helgrind")},
      {"heaptrack", constructed<vernier::bench::HeaptrackProfiler>("heaptrack")}};
  const std::string WRAP_DIR = (root_ / "Binary_PTEST.wrap").string();
  const std::string SAVED = GTEST_FLAG_GET(death_test_style);
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  for (const Row& ROW : ROWS) {
    EXPECT_EXIT(
        {
          ::setenv("VERNIER_EXTERNAL_WRAP", ROW.tool.c_str(), 1);
          ::setenv("VERNIER_EXTERNAL_WRAP_DIR", WRAP_DIR.c_str(), 1);
          ProfilerRegistry::instance().registerReadinessBackend(
              ROW.tool,
              [](const vernier::bench::ReadinessRequest&, const vernier::bench::ReadinessContext&) {
                return vernier::bench::readinessResult(vernier::bench::ReadinessCause::MISSING,
                                                       "refused", "");
              },
              [](const PerfConfig&, const std::string&, const vernier::bench::ReadinessResult&) {
                return std::unique_ptr<Profiler>();
              },
              "");
          std::string dir;
          {
            const vernier::bench::test::StderrCapture QUIET;
            dir = ROW.backend.make(configFor(ROW.tool), "Suite.Case")->artifactDir();
          }
          const std::string DIR = dir;
          const bool CREATED = !entries().empty();
          std::fprintf(stderr, "%s named '%s'%s\n", ROW.tool.c_str(), DIR.c_str(),
                       CREATED ? " and created a folder" : "");
          std::exit(DIR.empty() && !CREATED ? 0 : 1);
        },
        ::testing::ExitedWithCode(0), "")
        << ROW.tool;
  }
  GTEST_FLAG_SET(death_test_style, SAVED);
}

static void captureAndCheckSibling(const std::string& siblingName) {
  const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
  const std::string OWN_NAME = std::string(info->test_suite_name()) + "." + info->name();
  ASSERT_NE(OWN_NAME, siblingName);

  const vernier::bench::test::StderrCapture QUIET;
  const vernier::bench::test::ScopedEnvCleared NO_WRAP{"VERNIER_EXTERNAL_WRAP",
                                                       "VERNIER_EXTERNAL_WRAP_DIR"};
  const fs::path ROOT = sharedCaptureRoot();
  fs::create_directories(ROOT);

  // A registered fixture whose request always runs: the case builds its
  // profiler through the registry like any guarded case, with no installed
  // tool involved, and the profiler takes its folder like every backend.
  const FolderFixtureBackend BACKEND;
  PerfConfig cfg;
  cfg.profileTool = FolderFixtureBackend::NAME;
  cfg.artifactRoot = ROOT.string();
  cfg.cycles = 1;
  cfg.repeats = 2;
  cfg.warmup = 0;
  auto perf = vernier::bench::makePerfCaseWithProfiler(OWN_NAME, cfg);
  static_cast<void>(PerfRegistry::instance().take());
  perf.throughputLoop([] {});
  const std::optional<PerfRow> ROW = PerfRegistry::instance().take();
  ASSERT_TRUE(ROW.has_value());
  ASSERT_TRUE(ROW->profileDir.has_value());

  const fs::path OWN_DIR = *ROW->profileDir;
  const fs::path SIBLING_DIR = ROOT / artifactDirName(siblingName, "fixture");
  EXPECT_EQ(OWN_DIR.parent_path(), ROOT) << "the folder is not directly under the root";
  EXPECT_NE(OWN_DIR, SIBLING_DIR) << "'" << OWN_NAME << "' and '" << siblingName
                                  << "' report the same artifact folder";
  ASSERT_TRUE(fs::is_directory(OWN_DIR));
}

/** @test Case "A_B/C.Run/0" gets a folder of its own, distinct from "A/B_C.Run/0" */
TEST_P(C, Run) { captureAndCheckSibling("A/B_C.Run/0"); }

/** @test Case "A/B_C.Run/0" gets a folder of its own, distinct from "A_B/C.Run/0" */
TEST_P(B_C, Run) { captureAndCheckSibling("A_B/C.Run/0"); }

INSTANTIATE_TEST_SUITE_P(A_B, C, ::testing::Values(1));
INSTANTIATE_TEST_SUITE_P(A, B_C, ::testing::Values(1));
