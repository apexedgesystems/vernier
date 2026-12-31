#ifndef VERNIER_PROFILERREGISTRY_HPP
#define VERNIER_PROFILERREGISTRY_HPP
/**
 * @file ProfilerRegistry.hpp
 * @brief Self-registration registry for profiler backends.
 *
 * Each backend (perf, gperf, callgrind, bpftrace, rapl, nsight, ...)
 * registers a factory + an availability hint at static-init time via
 * VERNIER_REGISTER_PROFILER_BACKEND, or a readiness check + a planned
 * factory via VERNIER_REGISTER_READINESS_BACKEND. Profiler::make() dispatches
 * by looking up the registered factory rather than a hard-coded if-chain,
 * so new backends slot in by adding a file + one registration line.
 *
 * One decision per request: the doctor rows, the doctor's selected row and
 * the construction of a profiler all ask checkRequest() the same question,
 * so a run reports exactly what the doctor reports for the same request and
 * context. Backends registered without a readiness check are answered by
 * their zero-argument check through an adapter that never claims more than
 * that check verified.
 *
 * One outcome per run: a requested profile that cannot collect, whose
 * promised analysis fails, or whose output does not complete is recorded
 * (reportFailure()), and finishRun() ends the run with a report of every
 * recorded failure and exit status 4 when the tests passed. A limit the run
 * asks its measurements to meet is recorded the same way when a measurement
 * has nothing to compare with it, and at the end when no measurement reached
 * it (expectLimit()).
 *
 * Threading:
 *  - Registration runs during static init (single-threaded); registering or
 *    unregistering is not synchronized against make().
 *  - make() may run on several threads: decisions are memoized per request
 *    and context (ReadinessMemo), computed outside any registry lock.
 *  - reportFailure() may be called from any thread, including a profiler's
 *    hooks; the record is guarded by its own lock.
 *
 * @note NOT RT-safe (std::map, std::string, std::function, fork/exec probes).
 */

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "src/bench/inc/ProfilerReadiness.hpp" // EnvReport and the readiness types

namespace vernier {
namespace bench {

// Forward declarations to keep this header light and avoid a circular include
// (PerfConfig.hpp pulls registry-driven diagnostics back in).
struct PerfConfig;
class Profiler;

/* ------------------------------ Outcome ------------------------------ */

/// Exit status of a run whose tests passed and in which a profile failed or a
/// limit asked of its measurements was not checked.
inline constexpr int BENCH_PROFILE_FAILED_EXIT_CODE = 4;

/** @brief One failed request, as the run records and reports it. */
struct ProfileFailure {
  std::string backend;    ///< Canonical backend name; with ReadinessStage::LIMIT, the limit's.
  std::string test;       ///< The case it concerns; empty for the whole request.
  ReadinessResult result; ///< An Error: its stage, cause, message and remedy.
};

/* ------------------------------ Registry ------------------------------ */

/** @brief What a backend's check reads of a request's scope, as its registration states. */
enum class ScopeReading : std::uint8_t {
  ANY,         ///< Its decision may change with any scope: the doctor asks it about each.
  RUNTIME_ONLY ///< It tells a run's request (RUNTIME) apart and nothing else, so it decides
               ///< a PREFLIGHT request as the same request in DEFAULT_INVENTORY.
};

class ProfilerRegistry {
public:
  using Factory = std::function<std::unique_ptr<Profiler>(const PerfConfig&, const std::string&)>;
  using EnvCheck = std::function<EnvReport()>;

  /** @brief Access the process-wide registry singleton. */
  static ProfilerRegistry& instance();

  /**
   * @brief Register a backend factory and its environment check.
   * @param name           Stable backend name (e.g. "perf", "gperf"); also the `--profile` value.
   * @param factory        Callable returning a Profiler or nullptr if unavailable at runtime.
   * @param check          Pre-flight check of the backend's default mode. Pass {} when there
   *                       is none; the doctor then reports the backend as unverified.
   * @param unavailableHint Actionable hint printed when the factory returns nullptr
   *                       (e.g. "Install linux-tools-$(uname -r) or run outside Docker.").
   *
   * Registration is idempotent: re-registering the same name replaces the prior entry.
   */
  void registerBackend(std::string name, Factory factory, EnvCheck check,
                       std::string unavailableHint);

  /**
   * @brief Register a backend that decides whole requests (mode, scripts, analysis).
   * @param name            Stable backend name; also the `--profile` value.
   * @param check           The backend's decision for one request in one context.
   * @param factory         Builds the profiler from that decision, plan included.
   * @param unavailableHint Printed when the factory still returns nullptr.
   * @param contextKeys     Environment variables the check reads beyond PATH,
   *                        BENCH_SUDO and the runner's wrap variables; a change
   *                        to any of them is a new decision. A backend that
   *                        lists SAMPLING_RATE_VARIABLE takes a sampling rate
   *                        (--profile-frequency); every other backend's
   *                        decision refuses one as a configuration error.
   * @param scopeReading    What @p check reads of a request's scope; with
   *                        RUNTIME_ONLY the doctor decides a selected request
   *                        that differs from the backend's row in nothing but
   *                        its scope by the row's decision.
   *
   * Re-registering a name replaces the prior entry. Startup-only, like registerBackend().
   */
  void registerReadinessBackend(std::string name, ReadinessCheck check, PlannedFactory factory,
                                std::string unavailableHint,
                                std::vector<std::string> contextKeys = {},
                                ScopeReading scopeReading = ScopeReading::ANY);

  /**
   * @brief registerReadinessBackend(), unless @p name is registered already.
   *
   * For a default that a fuller library replaces: libbench registers the
   * Nsight and Compute Sanitizer checks this way with a passive profiler, and
   * the CUDA library registers them with its own profilers, which then win
   * whichever library initializes first.
   * @return True when this call registered the backend.
   */
  bool registerReadinessBackendIfAbsent(std::string name, ReadinessCheck check,
                                        PlannedFactory factory, std::string unavailableHint,
                                        std::vector<std::string> contextKeys = {},
                                        ScopeReading scopeReading = ScopeReading::ANY);

  /**
   * @brief Remove a registration; true when there was one.
   *
   * Startup-only, like registration; for tests and for plugins that unload.
   */
  bool unregisterBackend(const std::string& name);

  /**
   * @brief Map user-facing aliases to registered backend names (nsys -> nsight).
   */
  static std::string canonicalName(const std::string& name);

  /**
   * @brief Construct a profiler for the requested backend, or a no-op.
   *
   * Decides the request first (memoized per request and context):
   *  - Ok: the backend's factory builds the profiler, silently.
   *  - Warning: printed once to stderr; the profiler is built.
   *  - Error at the analysis stage: printed once and recorded as the run's
   *    failure; the profiler is built, collects, and skips the analysis it
   *    cannot run.
   *  - Error at the collection stage: printed once with its remedy and
   *    recorded; a no-op is returned and the factory is not called.
   * An unregistered name and a factory that still returns nullptr (a build or
   * platform guard) are printed once and recorded, and give a no-op too. Such
   * a no-op names no tool, so the CSV records no profiler for its case.
   * `cupti` is not a backend: it says where the CUPTI columns come from and
   * gives a no-op named `cupti`, recording nothing.
   *
   * Never returns nullptr.
   */
  std::unique_ptr<Profiler> make(const std::string& name, const PerfConfig& cfg,
                                 const std::string& testName) const;

  /** @brief make() deciding in @p ctx instead of a snapshot of this process. */
  std::unique_ptr<Profiler> make(const std::string& name, const PerfConfig& cfg,
                                 const std::string& testName, const ReadinessContext& ctx) const;

  /**
   * @brief The one readiness decision for @p request, in a snapshot of this process.
   *
   * Never memoized: the doctor calls it for every row and asks afresh each time.
   * An unregistered backend is an Error.
   */
  ReadinessResult checkRequest(const ReadinessRequest& request) const;

  /** @brief checkRequest() in an explicit context. */
  ReadinessResult checkRequest(const ReadinessRequest& request, const ReadinessContext& ctx) const;

  /**
   * @brief Forget every memoized decision and printed notice.
   *
   * The only reset: a decision is otherwise kept for the life of the
   * process, so a tool, grant or capability changed during a run needs this
   * (or a new process) to be seen.
   */
  void resetReadiness();

  /**
   * @brief Record a failed request, for the run's exit status.
   * @param backend Canonical backend name, e.g. "offcpu"; a limit's name with
   *                ReadinessStage::LIMIT.
   * @param test    The case the failure concerns (the profiler's test name);
   *                empty when it concerns the whole request.
   * @param failure What failed, built with readinessResult(): COLLECTION when
   *                nothing usable was captured, ANALYSIS for a promised
   *                analysis, COMPLETION when the capture ran and its output is
   *                missing, unreadable or not this run's, LIMIT when a
   *                measurement could not be held to a limit.
   *
   * A result that is not an Error is ignored. The first report of a failure
   * (same backend, test, stage and message) is recorded and printed to
   * stderr with its remedy; a repeat changes nothing. Callable from any
   * thread, including a profiler's hooks; never throws.
   */
  void reportFailure(const std::string& backend, const std::string& test,
                     const ReadinessResult& failure) const noexcept;

  /**
   * @brief Report a decision a backend's own constructor or factory made, as
   * make() reports its own: a Warning or an Error is printed once with its
   * cause and remedy, and an Error is recorded as the run's failure.
   * @param backend  Canonical backend name.
   * @param decision The backend's decision for the request it was given.
   * @return The decision's collectionReady(): true when the caller may build
   *         its profiler and create its folder, false when it must create
   *         nothing.
   *
   * So a request a directly built profiler refuses fails the run as it does
   * through make(), with the same words. Callable from any thread; never
   * throws.
   */
  bool reportDecision(const std::string& backend, const ReadinessResult& decision) const noexcept;

  /**
   * @brief State, as the tests start, a limit the run asks its measurements to meet.
   * @param limit     The limit's name in the report, e.g. "min-speedup".
   * @param unreached What finishRun() records when no measurement settles the
   *                  limit: an Error of ReadinessStage::LIMIT, built with
   *                  readinessResult().
   *
   * installPerfEventListener()'s summary listener states the limits the GPU
   * settings ask for, for PERF_GPU_MAIN() and a benchmark's own main() alike.
   */
  void expectLimit(const std::string& limit, const ReadinessResult& unreached) const;

  /**
   * @brief A measurement was held to @p limit, or reported that it could not
   *        be (reportFailure()): the run's end has nothing to add about it.
   */
  void settleLimit(const std::string& limit) const;

  /** @brief Every failure recorded since the last resetFailures(), in order. */
  std::vector<ProfileFailure> failures() const;

  /**
   * @brief Forget the recorded failures, the limits no measurement settled
   *        and whether a profiler was created.
   *
   * For tests and for a process that runs more than once; a new process
   * starts empty.
   */
  void resetFailures();

  /**
   * @brief End a run: report its failed requests and return its exit status.
   * @param cfg        The run's configuration (its `--profile` request).
   * @param testStatus The tests' status, e.g. RUN_ALL_TESTS().
   * @param testsRun   How many tests the run selected to run.
   * @return @p testStatus when it is nonzero; otherwise
   *         BENCH_PROFILE_FAILED_EXIT_CODE when a failure was recorded;
   *         otherwise 0.
   *
   * Prints, to stderr, every recorded failure under one header, which says
   * that a profile failed, that a limit was not checked, or both; it names the
   * `--profile` request when every failed profile is the request's own. An
   * unknown `--profile` name fails here even when no case asked for a profiler,
   * and so does each limit the run asked for (expectLimit()) that no
   * measurement settled.
   * When `--profile` was given, tests ran, nothing failed and no case created
   * a profiler (only cases built with the profiler guard create one), it says
   * that nothing was profiled, or, under `bench run`'s wrap of that tool, that
   * the wrap still recorded the whole process. PERF_MAIN() and PERF_GPU_MAIN()
   * return its result; a benchmark with its own main() calls it the same way.
   */
  int finishRun(const PerfConfig& cfg, int testStatus, int testsRun) const;

  /** @brief True if a backend with this name has been registered. */
  bool hasBackend(const std::string& name) const noexcept;

  /** @brief Sorted list of registered backend names (for help text, bench doctor, etc.). */
  std::vector<std::string> backendNames() const;

  /**
   * @brief Check one backend's default mode (the doctor's inventory row).
   * @param name Registered backend name.
   * @return The backend's report, or an Error report if name is unknown.
   */
  EnvReport runCheck(const std::string& name) const;

  /**
   * @brief Check every registered backend's default mode.
   * @return Map of backend name to its report. Iteration order matches backendNames().
   */
  std::vector<std::pair<std::string, EnvReport>> runAllChecks() const;

  /**
   * @brief Print a human-readable doctor report to stdout.
   *
   * For every registered backend, prints one line of the form:
   *   [OK]   perf       perf stat counted <events> on this process (probe with <perf>)
   *   [OK]   callgrind  valgrind starts callgrind (probe: valgrind --tool=callgrind ... /bin/true)
   *   [FAIL] rapl       denied: cannot open /dev/cpu/0/msr: Permission denied
   *                     RAPL needs access set up beforehand, and Vernier does not raise ...
   * Each row checks the backend's default mode; a footer says what that
   * does and does not cover.
   *
   * @return Number of FAIL-level backends (0 if all backends are usable).
   */
  int printDoctor() const;

  /**
   * @brief printDoctor(), plus the selected row for the request @p cfg states
   * (`--profile` with its `--profile-args`, `--bpf` and `--profile-analyze`),
   * when it names a backend. The selected row does not count toward the
   * returned number. The rows are doctorReports()'s.
   */
  int printDoctor(const PerfConfig& cfg) const;

  /** @brief What one doctor run reports, every report decided in one snapshot. */
  struct DoctorReports {
    std::vector<std::pair<std::string, EnvReport>> rows; ///< Each backend's default mode.
    /// The request the configuration states, and its report; none when it names no backend.
    std::optional<std::pair<ReadinessRequest, EnvReport>> selected;
  };

  /**
   * @brief The doctor's rows (each backend's default mode, as runAllChecks()
   * gives them) and, when @p cfg names a backend, the report for the request
   * it states, decided in one snapshot of the environment. A selected request
   * that differs from its backend's row in nothing but its scope takes the
   * row's report when the two are known to be decided alike, and the
   * backend's check runs once: the check was registered as reading a run's
   * scope alone (ScopeReading::RUNTIME_ONLY), as every shipped backend's is,
   * or it is a zero-argument check, which the registry reads differently only
   * for a request with `--profile-args` text. printDoctor() and
   * runProfileCheckJson() print these.
   */
  DoctorReports doctorReports(const PerfConfig& cfg) const;

  ~ProfilerRegistry();
  ProfilerRegistry(const ProfilerRegistry&) = delete;
  ProfilerRegistry& operator=(const ProfilerRegistry&) = delete;

private:
  ProfilerRegistry();

  struct Outcome; ///< The run's recorded failures and whether a profiler was created.

  struct Entry {
    Factory factory;                      ///< Legacy factory.
    EnvCheck check;                       ///< Legacy default-mode check; empty when none.
    ReadinessCheck readiness;             ///< Request check; empty for legacy backends.
    PlannedFactory planned;               ///< Factory that receives the decision.
    std::string unavailableHint;          ///< Printed when a factory returns nullptr.
    std::vector<std::string> contextKeys; ///< Extra decision inputs (memo key).
    ScopeReading scopeReading{};          ///< What the request check reads of the scope (ANY).
  };

  ReadinessResult decide(const std::string& name, const Entry& entry,
                         const ReadinessRequest& request, const ReadinessContext& ctx) const;

  /** @brief Record @p failure; true for its first report (the caller prints it). */
  bool recordFailure(const std::string& backend, const std::string& test,
                     const ReadinessResult& failure) const;

  /**
   * @brief What make(), finishRun() and reportDecision() do with a decision:
   * print it once per @p noticeKey unless it is Ok, and record it when it is
   * an Error.
   */
  void announce(const std::string& backend, const ReadinessResult& decision,
                const std::string& noticeKey) const;

  /** @brief The decision for a name no backend is registered under. */
  ReadinessResult unknownResult(const std::string& name, const ReadinessContext& ctx) const;

  std::map<std::string, Entry> backends_;
  std::uint64_t generation_ = 0; ///< Bumped by every (un)registration: new memo keys.
  mutable ReadinessMemo memo_;
  std::unique_ptr<Outcome> outcome_;
};

/* ------------------------- Registration helper ------------------------- */

namespace detail {

/**
 * @brief The trailing arguments of a readiness registration macro: context
 * keys, each a string, and a ScopeReading, when one is given.
 */
struct ReadinessOptions {
  std::vector<std::string> contextKeys;
  ScopeReading scopeReading = ScopeReading::ANY;

  template <typename... Options>
  ReadinessOptions(Options&&... options) { // NOLINT(google-explicit-constructor): a macro's tail
    (take(std::forward<Options>(options)), ...);
  }

private:
  void take(std::string key) { contextKeys.push_back(std::move(key)); }
  void take(ScopeReading reading) { scopeReading = reading; }
};

/**
 * @brief RAII registrar; one instance per backend at file scope triggers registration.
 */
struct ProfilerRegistrar {
  ProfilerRegistrar(std::string name, ProfilerRegistry::Factory factory,
                    ProfilerRegistry::EnvCheck check, std::string hint) {
    ProfilerRegistry::instance().registerBackend(std::move(name), std::move(factory),
                                                 std::move(check), std::move(hint));
  }
};

/** @brief RAII registrar for VERNIER_REGISTER_READINESS_BACKEND. */
struct ReadinessRegistrar {
  ReadinessRegistrar(std::string name, ReadinessCheck check, PlannedFactory factory,
                     std::string hint, ReadinessOptions options) {
    ProfilerRegistry::instance().registerReadinessBackend(
        std::move(name), std::move(check), std::move(factory), std::move(hint),
        std::move(options.contextKeys), options.scopeReading);
  }
};

/** @brief RAII registrar for VERNIER_REGISTER_READINESS_FALLBACK. */
struct ReadinessFallbackRegistrar {
  ReadinessFallbackRegistrar(std::string name, ReadinessCheck check, PlannedFactory factory,
                             std::string hint, ReadinessOptions options) {
    (void)ProfilerRegistry::instance().registerReadinessBackendIfAbsent(
        std::move(name), std::move(check), std::move(factory), std::move(hint),
        std::move(options.contextKeys), options.scopeReading);
  }
};

} // namespace detail

/**
 * @brief Register a backend whose check reads only the environment, at file scope.
 *
 * Every shipped backend registers with VERNIER_REGISTER_READINESS_BACKEND
 * (below), whose check decides whole requests. This form takes a factory and
 * an environment check:
 * @code
 * VERNIER_REGISTER_PROFILER_BACKEND(
 *     "my-tool",
 *     makeMyToolProfiler, // unique_ptr<Profiler>(const PerfConfig&, const std::string& testName)
 *     checkMyTool,        // EnvReport(): whether my-tool can run here
 *     "Install my-tool.");
 * @endcode
 */
/* Two-level paste so __LINE__ expands before concatenation; a direct
 * NAME##__LINE__ pastes the literal token and collides as soon as one TU
 * registers two backends (e.g. nsight + ncu in ProfilerNsight.cu). */
#define VERNIER_REG_CONCAT_INNER(a, b) a##b
#define VERNIER_REG_CONCAT(a, b) VERNIER_REG_CONCAT_INNER(a, b)

#define VERNIER_REGISTER_PROFILER_BACKEND(NAME, FACTORY, CHECK, HINT)                              \
  namespace {                                                                                      \
  const ::vernier::bench::detail::ProfilerRegistrar VERNIER_REG_CONCAT(UB_REGISTRAR_, __LINE__){   \
      (NAME), (FACTORY), (CHECK), (HINT)};                                                         \
  }

/**
 * @brief Register a backend that decides whole requests, at file scope.
 *
 * @code
 * VERNIER_REGISTER_READINESS_BACKEND(
 *     "perf",
 *     checkPerfRequest,        // ReadinessResult(const ReadinessRequest&, const ReadinessContext&)
 *     makePlannedPerfProfiler, // unique_ptr<Profiler>(cfg, testName, const ReadinessResult&)
 *     "Install linux-tools-$(uname -r).");
 * @endcode
 *
 * Optional trailing arguments name the environment variables the check reads
 * beyond PATH, BENCH_SUDO and the runner's wrap variables, and may add
 * ScopeReading::RUNTIME_ONLY for a check that tells a run's request apart and
 * reads the scope for nothing else.
 */
#define VERNIER_REGISTER_READINESS_BACKEND(NAME, CHECK, FACTORY, HINT, ...)                        \
  namespace {                                                                                      \
  const ::vernier::bench::detail::ReadinessRegistrar VERNIER_REG_CONCAT(UB_READINESS_REGISTRAR_,   \
                                                                        __LINE__){                 \
      (NAME), (CHECK), (FACTORY), (HINT),                                                          \
      ::vernier::bench::detail::ReadinessOptions{__VA_ARGS__}};                                    \
  }

/**
 * @brief VERNIER_REGISTER_READINESS_BACKEND for a default: registered unless
 * a backend of that name already is, and replaced by a later
 * VERNIER_REGISTER_READINESS_BACKEND of the same name.
 */
#define VERNIER_REGISTER_READINESS_FALLBACK(NAME, CHECK, FACTORY, HINT, ...)                       \
  namespace {                                                                                      \
  const ::vernier::bench::detail::ReadinessFallbackRegistrar                                       \
      VERNIER_REG_CONCAT(UB_READINESS_FALLBACK_,                                                   \
                         __LINE__){(NAME), (CHECK), (FACTORY), (HINT),                             \
                                   ::vernier::bench::detail::ReadinessOptions{__VA_ARGS__}};       \
  }

} // namespace bench
} // namespace vernier

#endif // VERNIER_PROFILERREGISTRY_HPP
