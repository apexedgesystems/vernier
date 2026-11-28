/**
 * @file ProfilerArtifactDir_uTest.cpp
 * @brief Unit tests for where profiler backends put their artifacts.
 *
 * Notes:
 *  - Backends are given a decision that lets them run, or registered as a
 *    fixture whose request always runs, so the tests do not depend on which
 *    profiling tools are installed; built directly, a backend decides its own
 *    request, and one it refuses creates nothing (the rejection tests).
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
/// lets it run: the wrapped ones, and those that collect in the process.
static std::vector<WrappedBackend> foldedBackends() {
  std::vector<WrappedBackend> backends = wrappedBackends();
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
  backends.push_back(
      wrapped<vernier::bench::RocprofProfiler, vernier::bench::RocprofPlan>("rocprof", "rocprof"));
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
  const vernier::bench::MassifProfiler MASSIF(
      configFor("massif"), "Parts/Join.V0/n1000",
      std::make_shared<const vernier::bench::valgrind_tool::ValgrindPlan>());

  EXPECT_EQ(entries(), (std::vector<std::string>{"Parts+2FJoin.V0+2Fn1000.massif",
                                                 "Parts+2FJoin.V0+2Fn1000.perf"}));
  EXPECT_EQ(PERF.artifactDir(), (root_ / "Parts+2FJoin.V0+2Fn1000.perf").string());
  EXPECT_EQ(MASSIF.artifactDir(), (root_ / "Parts+2FJoin.V0+2Fn1000.massif").string());
}

/** @test Outside a wrap every wrapped backend that may run keeps its per-test folder */
TEST_F(ProfilerArtifactDirTest, UnwrappedBackendOwnsPerTestFolder) {
  const vernier::bench::test::StderrCapture QUIET;
  for (const auto& backend : wrappedBackends()) {
    const auto PROF = backend.construct(configFor(backend.tool), "Suite.Case");
    const fs::path EXPECTED = root_ / (std::string("Suite.Case.") + backend.suffix);
    EXPECT_EQ(PROF->artifactDir(), EXPECTED.string()) << backend.tool;
    EXPECT_TRUE(fs::is_directory(EXPECTED)) << backend.tool;
  }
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

/**
 * @test A backend built for a request that cannot run creates no folder
 *
 * The four backends that decide their own request when constructed directly
 * leave nothing behind when the decision rejects it, like every backend the
 * registry does not build. The tools are made absent with an empty PATH.
 */
TEST_F(ProfilerArtifactDirTest, RejectedRequestCreatesNoFolder) {
  const vernier::bench::test::FakeToolDir empty;
  ASSERT_TRUE(empty.ok());
  const vernier::bench::test::ScopedEnv path("PATH", empty.path());
  const vernier::bench::test::StderrCapture QUIET;
  ProfilerRegistry::instance().resetFailures();
  const vernier::bench::PerfStatProfiler PERF(configFor("perf"), "Suite.Perf");
  const vernier::bench::BpftraceProfiler BPF(configFor("bpftrace"), "Suite.Bpf");
  const vernier::bench::OffCpuProfiler OFFCPU(configFor("offcpu"), "Suite.OffCpu");
  EXPECT_EQ(PERF.artifactDir(), "");
  EXPECT_EQ(BPF.artifactDir(), "");
  EXPECT_EQ(OFFCPU.artifactDir(), "");
  if (UB_HAS_GPERF_HEAP == 0) {
    // Heap mode is not compiled in (or gperftools is absent): rejected either way.
    PerfConfig heap = configFor("gperf");
    heap.profileArgs = "heap";
    const vernier::bench::GperfProfiler GPERF(heap, "Suite.Gperf");
    EXPECT_EQ(GPERF.artifactDir(), "");
  }
  EXPECT_TRUE(entries().empty()) << "a rejected request left '" << entries().front() << "'";
  ProfilerRegistry::instance().resetFailures();
  ProfilerRegistry::instance().resetReadiness();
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

/// Every backend whose direct construction decides its own request.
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
          constructed<PerfStatProfiler>("perf"),
          constructed<GperfProfiler>("gperf"),
          constructed<BpftraceProfiler>("bpftrace"),
          constructed<OffCpuProfiler>("offcpu"),
          constructed<JemallocProfiler>("jemalloc")};
}

/// What one way of building a profiler for a request led to.
struct Built {
  std::vector<std::string> failures; ///< "<backend>|<test>|<stage>|<message>|<hint>" each.
  int status = -1;                   ///< finishRun()'s status with the tests passed.
  bool profiler = false;             ///< A profiler that may collect was built.
};

/// Build a profiler for @p cfg through @p make, run its hooks and end the run.
Built build(const PerfConfig& cfg,
            const std::function<std::unique_ptr<Profiler>(const PerfConfig&)>& make) {
  ProfilerRegistry& registry = ProfilerRegistry::instance();
  registry.resetFailures();
  registry.resetReadiness();
  Built out;
  const std::unique_ptr<Profiler> PROFILER = make(cfg);
  out.profiler = PROFILER != nullptr && !PROFILER->artifactDir().empty();
  if (PROFILER) {
    PROFILER->beforeMeasure();
    PROFILER->afterMeasure(vernier::bench::Stats{});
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
 * @test A request a backend's own constructor or factory refuses is refused as
 * the registry refuses it: the same recorded failure (cause, message, remedy),
 * no folder, and a run that exits 4; for every backend that decides its own
 * request. The tools are made absent with an empty PATH, and the mode is a
 * word no backend takes.
 */
TEST_F(ProfilerArtifactDirTest, DirectRejectionIsTheRegistrys) {
  const vernier::bench::test::FakeToolDir empty;
  ASSERT_TRUE(empty.ok());
  const vernier::bench::test::ScopedEnv path("PATH", empty.path());
  const vernier::bench::test::StderrCapture QUIET;
  for (const DirectBackend& BACKEND : directBackends()) {
    const std::string NAME = BACKEND.name.substr(0, BACKEND.name.find(' '));
    PerfConfig cfg = configFor(NAME);
    cfg.profileArgs = "not-a-mode";
    const Built REGISTRY = build(cfg, [&](const PerfConfig& c) {
      return ProfilerRegistry::instance().make(NAME, c, "Pair.Registry");
    });
    const Built DIRECT =
        build(cfg, [&](const PerfConfig& c) { return BACKEND.make(c, "Pair.Direct"); });
    EXPECT_EQ(REGISTRY.failures.size(), 1U) << BACKEND.name;
    EXPECT_EQ(DIRECT.failures, REGISTRY.failures) << BACKEND.name;
    EXPECT_EQ(REGISTRY.status, 4) << BACKEND.name;
    EXPECT_EQ(DIRECT.status, 4) << BACKEND.name;
    EXPECT_FALSE(DIRECT.profiler) << BACKEND.name << ": a refused request may collect";
    EXPECT_TRUE(entries().empty()) << BACKEND.name << " left '" << entries().front() << "'";
  }
}

/**
 * @test A request whose analysis only cannot run still collects when built
 * directly, as through the registry: the folder, and the same recorded
 * analysis failure; the control, the same request without the analysis,
 * collects and records nothing. rocprof's injection marks the process as one
 * rocprof runs.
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
    const Built DIRECT = build(cfg, [](const PerfConfig& c) {
      return vernier::bench::makeRocprofProfiler(c, "Pair.Direct");
    });
    EXPECT_TRUE(REGISTRY.profiler && DIRECT.profiler) << "analyze " << ANALYZE;
    EXPECT_EQ(DIRECT.failures, REGISTRY.failures) << "analyze " << ANALYZE;
    EXPECT_EQ(REGISTRY.failures.size(), ANALYZE ? 1U : 0U) << "analyze " << ANALYZE;
    EXPECT_EQ(DIRECT.status, ANALYZE ? 4 : 0) << "analyze " << ANALYZE;
    EXPECT_EQ(entries(), (std::vector<std::string>{"Pair.Direct.rocprof", "Pair.Registry.rocprof"}))
        << "analyze " << ANALYZE;
    fs::remove_all(root_ / "Pair.Direct.rocprof");
    fs::remove_all(root_ / "Pair.Registry.rocprof");
  }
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
      : dir_(caseArtifactDir("folder-fixture", cfg.profileTool, cfg.artifactRoot, testName,
                             "fixture")
                 .value_or("")) {}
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
 * built from a decision that lets it run; gperf, Nsight and Compute Sanitizer
 * (libbench's own), and a registered fixture, built by the registry. None
 * names a folder or collects in its hooks, and the run exits 4.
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
  const vernier::bench::test::FakeToolDir tools;
  ASSERT_TRUE(tools.ok());
  tools.install("fake_nvidia_tool.sh", "compute-sanitizer");
  struct ByRegistry {
    std::string name;    ///< The --profile value.
    std::string backend; ///< The backend it names.
    std::string suffix;
    vernier::bench::ReadinessContext ctx;
  };
  const auto NSYS = tools.context({{"NSYS_PROFILING_SESSION_ID", "10121"}});
  std::vector<ByRegistry> byRegistry{
      {FolderFixtureBackend::NAME, FolderFixtureBackend::NAME, "fixture",
       vernier::bench::ReadinessContext::capture()},
      {"nsight", "nsight", "nsight", NSYS},
      {"nsys", "nsight", "nsight", NSYS},
      {"ncu", "ncu", "ncu", tools.context({{"NV_NSIGHT_INJECTION_PORT_BASE", "49152"}})},
      {"compute-sanitizer", "compute-sanitizer", "compute-sanitizer",
       tools.context({{"NV_SANITIZER_INJECTION_PORT_BASE", "49152"}})}};
  if (UB_HAS_GPERF_CPU != 0) {
    byRegistry.push_back({"gperf", "gperf", "gperf", vernier::bench::ReadinessContext::capture()});
  }
  for (const ByRegistry& ROW : byRegistry) {
    const Built BUILT = build(CONFIG(ROW.name), [&](const PerfConfig& c) {
      return registry.make(ROW.name, c, "Suite.Case", ROW.ctx);
    });
    EXPECT_EQ(BUILT.failures, std::vector<std::string>{EXPECTED(ROW.backend, ROW.suffix)})
        << ROW.name;
    EXPECT_FALSE(BUILT.profiler) << ROW.name << " names a folder it could not create";
    EXPECT_EQ(BUILT.status, 4) << ROW.name;
  }

  // Built directly, where the request can run without a tool here: gperf in
  // the process, rocprof under its injection, perf with a fake on PATH.
  tools.install("fake_perf.sh", "perf");
  const vernier::bench::test::ScopedEnv PATH("PATH", tools.path());
  const vernier::bench::test::ScopedEnv LOG("FAKE_LOG", tools.logPath());
  const vernier::bench::test::ScopedEnv INJECTED("ROCPROFILER_LIBRARY", "librocprofiler64.so");
  std::vector<DirectBackend> direct{constructed<vernier::bench::PerfStatProfiler>("perf"),
                                    constructed<vernier::bench::RocprofProfiler>("rocprof")};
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
