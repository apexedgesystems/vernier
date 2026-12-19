# ==============================================================================
# Unit Tests: bench
#
# Unit tests for benchmarking framework internals.
# ==============================================================================

include(vernier/All)

# ------------------------------------------------------------------------------
# Sources (26 files)
# ------------------------------------------------------------------------------

set(UNIT_TEST_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/PerfStats_uTest.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/PerfAbi_uTest.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/PerfMetadata_uTest.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/PerfTargetTime_uTest.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/PerfMeasuredTime_uTest.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/PerfContention_uTest.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/PerfCaseHooks_uTest.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/PerfCsv_uTest.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/PerfConfig_uTest.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/PerfRegistry_uTest.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/PerfListener_uTest.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/PerfWatchdog_uTest.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ProfilerRegistry_uTest.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ProfilerArtifactDir_uTest.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ProfilerEnv_uTest.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ProfilerTcmalloc_uTest.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ProfilerRAPL_uTest.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ProfilerReadiness_uTest.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ProfilerReadinessChecks_uTest.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ProfilerGperfLifecycle_uTest.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ProfilerGperfSampling_uTest.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ProfilerWrapChecks_uTest.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ProfilerJemalloc_uTest.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ProfilerGpuChecks_uTest.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/BpfScripts_uTest.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ValgrindReaderAssertion_uTest.cpp"
)

# ------------------------------------------------------------------------------
# Unit Tests
# ------------------------------------------------------------------------------
# COVERAGE_FOR names bench, the one library the program's coverage reports:
# bench_test_support (Readiness Fixtures, below) is a test-only interface
# target with no library of its own. RaplRunTest's cases are component: the
# registry, the profiler and its factory decide on this machine's
# /proc/cpuinfo and msr device, which no context can replace. So are the
# watchdog cases that start the helper program and check its protocol end to
# end in either engine (a deadline, a re-arm, a fork, the signal mask, a
# blocked, taken or foreign signal, a process that starts a thread, a thread
# that cannot start, the threads of a run, under callgrind and helgrind),
# whatever they take; the three that check it in-process are unit.
# PerfContentionTest's cases are component too: they start real workers and
# take a run through a worker that throws or cannot start (under a resource
# limit) to the abort hook. So are three of ProfilerArtifactDirTest's, which
# build perf's profiler directly through its readiness protocol, a stand-in
# perf answering its probes, and five of GperfLifecycleTest's, which run
# gperftools' captures from their start to their stop, two of them with
# gperf's analysis of the profile: the heap tree runs those five in
# test-heap-component, not test-heap (mk/test.mk).
# ------------------------------------------------------------------------------

vernier_add_gtest(
  TARGET
  TestBench
  SOURCES
  ${UNIT_TEST_SOURCES}
  LINK
  bench
  bench_test_support
  COVERAGE_FOR
  bench
  LABELS
  benchmarking
  COMPONENT_PATTERNS
  "^RaplRunTest\\."
  "^PerfWatchdogTest\\.(Later)?HungLoop(OnTheThread|WithTheSignalBlocked)?EndsWithStatusTwo$"
  "^PerfWatchdogTest\\.ArmingAfter(TheThreadParked|ADisarm)Fires$"
  "^PerfWatchdogTest\\.ShorterRearm(OnTheThread)?FiresAtTheNewDeadline$"
  "^PerfWatchdogTest\\.TimeoutNamesTestAndToolThenExits$"
  "^PerfWatchdogTest\\.NullNamesBecomePlaceholders$"
  "^PerfWatchdogTest\\.DisarmAndRearmReplaceTheDeadline$"
  "^PerfWatchdogTest\\.RearmBeforeADisarmStopsTheTimerFirst$"
  "^PerfWatchdogTest\\.ForkedChild(OfAThreadedProcess)?ArmsItsOwnWatchdog$"
  "^PerfWatchdogTest\\.ItsThreadTakesNoSignal$"
  "^PerfWatchdogTest\\.TimerArmingLeavesTheSignalMaskAlone$"
  "^PerfWatchdogTest\\.TimerTakesAFreeRealTimeSignal$"
  "^PerfWatchdogTest\\.SignalTakenOverBetweenArmingsStillEndsTheRun$"
  "^PerfWatchdogTest\\.ItsSignalFromElsewhereEndsNothing$"
  "^PerfWatchdogTest\\.StaleTimerSignal(EndsNoLaterLoop|BeforeATimerArmingEndsNothing)$"
  "^PerfWatchdogTest\\.LoopHungAfterAStaleTimerSignalEndsUnderItsOwnName$"
  "^PerfWatchdogTest\\.BecomingThreadedBetweenArmingsMovesToTheThread$"
  "^PerfWatchdogTest\\.BecomingThreadedWhileArmedStillFires$"
  "^PerfWatchdogTest\\.ThreadThatCannotStartEndsTheMeasurement$"
  "^PerfWatchdogTest\\.ThreadThatCannotStartIsStartedByALaterArming$"
  "^PerfWatchdogTest\\.SingleThreadedRunStaysSingleThreaded$"
  "^PerfWatchdogTest\\.ThreadedRunGainsTheWatchdogsThread$"
  "^PerfWatchdogTest\\.CallgrindRunGainsAThreadOnlyWhenThreaded$"
  "^PerfWatchdogTest\\.HelgrindReportsNothingOfTheWatchdog$"
  "^PerfWatchdogTest\\.(HungThreadedLoop|LoopJoiningABusyThread)Under(Callgrind|Memcheck)EndsOnTime$"
  "^PerfContentionTest\\.WorkerThatThrowsEndsTheRunThroughTheAbortHook$"
  "^PerfContentionTest\\.WorkerThatCannotStartEndsTheRunThroughTheAbortHook$"
  "^PerfContentionTest\\.WorkerThatCannotStartAfterOthersEndsTheRunThroughTheAbortHook$"
  "^ProfilerArtifactDirTest\\.DirectConstructionsShareTheRegistrysDecision$"
  "^ProfilerArtifactDirTest\\.DirectConstructionWithoutAProfileIsTheBackendsRequest$"
  "^ProfilerArtifactDirTest\\.UncreatableRootIsOneCollectionFailure$"
  "^GperfLifecycleTest\\.BuiltDirectlyCapturesAsTheRegistrysDoes$"
  "^GperfLifecycleTest\\.EndMeasureEndsTheCapturesAndAfterMeasureChecksThem$"
  "^GperfLifecycleTest\\.AbortAfterTheEndChecksNothing$"
  "^GperfLifecycleTest\\.EndedWindowLeftUncheckedIsNotTheNextOnes$"
  "^GperfLifecycleTest\\.EachWindowKeepsItsOwnProfile$"
  TIMING_PATTERNS
  "^PerfCaseTargetTimeTest\\."
  "^PerfCaseTimingTest\\."
)

# PerfAbi_uTest.cpp describes the layout of the profiler classes and the
# registry, whose members are private: it alone is compiled without access
# checking, so the descriptions can name them.
set_source_files_properties(
  "${CMAKE_CURRENT_SOURCE_DIR}/PerfAbi_uTest.cpp" PROPERTIES COMPILE_OPTIONS "-fno-access-control"
)

# ------------------------------------------------------------------------------
# Host Tests of the CUPTI Collector (2)
# ------------------------------------------------------------------------------
# The real CuptiCollector.cu, compiled into each test, so every configuration,
# CPU-only included, checks it. TestBenchCuptiDecision builds it with CUPTI,
# against a counting stand-in for the CUPTI calls it makes (fake_cupti/): the
# collector applies the CUPTI decision before it registers, and a setting that
# stands it down, or one that is rejected, registers nothing.
# TestBenchCuptiAbsent builds it as a GPU build without CUPTI does
# (COMPAT_CUPTI_AVAILABLE=0): it compiles, never collects and takes the same
# decision. Both link bench, which defines what the decision is built from:
# the shared Boolean parser, the readiness context and the report formatter.
# ------------------------------------------------------------------------------

vernier_add_gtest(
  TARGET
  TestBenchCuptiDecision
  SOURCES
  "${CMAKE_CURRENT_SOURCE_DIR}/CuptiCollectorDecision_uTest.cpp"
  LINK
  bench
  LABELS
  benchmarking
)
target_include_directories(
  TestBenchCuptiDecision BEFORE PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/fake_cupti"
                                        "${PROJECT_SOURCE_DIR}"
)
target_compile_definitions(TestBenchCuptiDecision PRIVATE COMPAT_CUPTI_AVAILABLE=1)

vernier_add_gtest(
  TARGET
  TestBenchCuptiAbsent
  SOURCES
  "${CMAKE_CURRENT_SOURCE_DIR}/CuptiCollectorAbsent_uTest.cpp"
  LINK
  bench
  LABELS
  benchmarking
)
target_include_directories(TestBenchCuptiAbsent BEFORE PRIVATE "${PROJECT_SOURCE_DIR}")
target_compile_definitions(TestBenchCuptiAbsent PRIVATE COMPAT_CUPTI_AVAILABLE=0)

# ------------------------------------------------------------------------------
# Environment Snapshots in a Measured Window
# ------------------------------------------------------------------------------
# A program of its own: it counts the environment snapshots libbench takes
# through a geteuid() of its own, which no other test should share. The
# definition is exported by name, as TestBenchGpu's CUPTI ones are: linked
# with gold or lld, the program would leave it out of its dynamic symbols.
# ------------------------------------------------------------------------------

vernier_add_gtest(
  TARGET
  TestBenchRowSnapshots
  SOURCES
  "${CMAKE_CURRENT_SOURCE_DIR}/PerfRowSnapshots_uTest.cpp"
  LINK
  bench
  EXPORT_SYMBOLS
  geteuid
  LABELS
  benchmarking
)

# ------------------------------------------------------------------------------
# Host Tests of the NVML Readings (2)
# ------------------------------------------------------------------------------
# The GPU harness's NVML readings (src/bench/src/NvmlTelemetry.hpp), compiled
# into each test, so every configuration, CPU-only included, checks them.
# TestBenchNvmlTelemetry builds them with NVML, against a scripted stand-in for
# the NVML calls they make (fake_nvml/): a cell is filled only from readings
# NVML reported, and the statement names the rest. TestBenchNvmlAbsent builds
# them as a GPU build without NVML does (COMPAT_NVML_AVAILABLE=0): they compile
# without any nvml.h and say the build has no NVML.
# ------------------------------------------------------------------------------

vernier_add_gtest(
  TARGET
  TestBenchNvmlTelemetry
  SOURCES
  "${CMAKE_CURRENT_SOURCE_DIR}/NvmlTelemetry_uTest.cpp"
  LINK
  bench
  LABELS
  benchmarking
)
target_include_directories(
  TestBenchNvmlTelemetry BEFORE PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/fake_nvml"
                                        "${PROJECT_SOURCE_DIR}"
)
target_compile_definitions(TestBenchNvmlTelemetry PRIVATE COMPAT_NVML_AVAILABLE=1)

vernier_add_gtest(
  TARGET
  TestBenchNvmlAbsent
  SOURCES
  "${CMAKE_CURRENT_SOURCE_DIR}/NvmlTelemetryAbsent_uTest.cpp"
  LINK
  bench
  LABELS
  benchmarking
)
target_include_directories(TestBenchNvmlAbsent BEFORE PRIVATE "${PROJECT_SOURCE_DIR}")
target_compile_definitions(TestBenchNvmlAbsent PRIVATE COMPAT_NVML_AVAILABLE=0)

# ------------------------------------------------------------------------------
# GPU Tests (5 files)
# ------------------------------------------------------------------------------
# TestBenchGpu: what the GPU harness measures and publishes. Its tests run a
# kernel, so they need the CUDA toolkit (to build) and a device (to run; they
# skip without one): component tests, labelled rig. Its CudaHandleRecorder.cpp
# defines, in the program, the CUDA runtime calls that choose, pair and
# describe devices, make and release streams, events and device memory,
# record, copy and time on them, and read the last error: libbench_cuda's
# calls reach them before libcudart's, so a test can count what the harness
# makes, fail one step, and let the one GPU stand in for two.
# PerfGpuHarness_uTest.cu defines pthread_create the same way, to fail a
# worker's start, except under the address or the thread sanitizer, whose
# runtime intercepts pthread_create itself: WORKER_START_SANITIZER names the
# build's sanitizer there, the program defines none and that test skips. It
# defines cuptiActivityEnable and cuptiActivityDisable the same way, to note
# which CUPTI activity kinds the collector switches, and when.
# TestBenchNsight: the Nsight backend, and the backends the registry builds
# for the GPU names once libbench_cuda's registrations replace libbench's;
# they live in libbench_cuda but make no CUDA call, so they need the toolkit
# and no device. It also describes the layout of the results libbench_cuda
# hands back, declared beside the CUDA runtime's types. Both exist only where
# libbench_cuda does.
# ------------------------------------------------------------------------------

if (TARGET bench_cuda)
  # Its two CUPTI definitions are exported by name: linked with gold or lld,
  # the program leaves them out of its dynamic symbols (mold and bfd export
  # them), and libbench_cuda's calls then reach libcupti's, unobserved.
  vernier_add_gtest(
    TARGET
    TestBenchGpu
    SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/PerfGpuHarness_uTest.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/CudaHandleRecorder.cpp"
    LINK
    bench
    bench_cuda
    ${CMAKE_DL_LIBS}
    EXPORT_SYMBOLS
    cuptiActivityEnable
    cuptiActivityDisable
    LABELS
    benchmarking
    gpu
    rig
    CLASS
    component
    TIMING_ALL
  )
  if (SANITIZER MATCHES "^(asan|tsan)$" AND NOT CMAKE_CROSSCOMPILING)
    target_compile_definitions(TestBenchGpu PRIVATE WORKER_START_SANITIZER="${SANITIZER}")
  endif ()
  vernier_add_gtest(
    TARGET
    TestBenchNsight
    SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/ProfilerNsight_uTest.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ProfilerGpuRegistration_uTest.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/PerfGpuResultLayout_uTest.cpp"
    LINK
    bench
    bench_cuda
    LABELS
    benchmarking
    gpu
  )
endif ()

# ------------------------------------------------------------------------------
# Compute Sanitizer Session Tests (1 file)
# ------------------------------------------------------------------------------
# The detection the compute-sanitizer backend and the demos decide with, on
# snapshots and map texts: CPU-only, so every lane checks it. A target of its
# own, apart from TestBench's source list.
# ------------------------------------------------------------------------------

vernier_add_gtest(
  TARGET
  TestBenchSanitizerSession
  SOURCES
  "${CMAKE_CURRENT_SOURCE_DIR}/ProfilerComputeSanitizerSession_uTest.cpp"
  LINK
  bench
  LABELS
  benchmarking
)

# ------------------------------------------------------------------------------
# Nsight Range Test (1)
# ------------------------------------------------------------------------------
# TestBenchNsightRange: the Nsight backend's NVTX range opens and closes with
# each measurement the guard makes, kernel, baseline, multi-GPU and CPU alike.
# It records the ranges through NvtxRangeRecorder, a stand-in NVTX tool built as
# a shared library of its own, which the test names in NVTX_INJECTION64_PATH
# before anything calls NVTX, as Nsight Systems names its own. Built where
# libbench_cuda and the toolkit's nvtx3 headers are: without the headers the
# backend's push and pop compile to nothing, and there is no range to record.
# Its GPU cases skip without a device: component tests, labelled rig.
# ------------------------------------------------------------------------------

if (TARGET bench_cuda AND TARGET CUDA::nvtx3)
  add_library(NvtxRangeRecorder SHARED "${CMAKE_CURRENT_SOURCE_DIR}/NvtxRangeRecorder.cpp")
  target_include_directories(NvtxRangeRecorder PRIVATE "${PROJECT_SOURCE_DIR}")
  target_link_libraries(NvtxRangeRecorder PRIVATE CUDA::nvtx3)

  vernier_add_gtest(
    TARGET
    TestBenchNsightRange
    SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/ProfilerNsightRange_uTest.cu"
    LINK
    bench
    bench_cuda
    NvtxRangeRecorder
    LABELS
    benchmarking
    gpu
    nsight
    COMPONENT_PATTERNS
    "^NsightRangeGpuTest\\."
    RIG_PATTERNS
    "^NsightRangeGpuTest\\."
  )
  target_compile_definitions(
    TestBenchNsightRange PRIVATE VERNIER_NVTX_RECORDER_PATH="$<TARGET_FILE:NvtxRangeRecorder>"
  )
endif ()

# ------------------------------------------------------------------------------
# Consumer Warning Check
# ------------------------------------------------------------------------------
# Compiles a consumer-style benchmark file against the public headers with
# warnings as errors. The C library marks write(2) and similar calls
# warn_unused_result only in optimized, fortified builds, which is how
# consumers ship, so the check pins that configuration whatever the build type.
# It uses bench alone, as a consumer does: GoogleTest's headers reach it through
# bench's usage requirements. Object library: compiled with every build, never
# linked or run.
# ------------------------------------------------------------------------------

add_library(
  BenchConsumerWarningCheck OBJECT "${CMAKE_CURRENT_SOURCE_DIR}/ConsumerTranslationUnit.cpp"
)
target_link_libraries(
  BenchConsumerWarningCheck
  PRIVATE bench
)
target_compile_options(
  BenchConsumerWarningCheck
  PRIVATE -O2 -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=2 -Werror
)

# ------------------------------------------------------------------------------
# Build Logic Tests (3)
# ------------------------------------------------------------------------------
# Script-mode tests of configure logic; they need no toolkit and no GPU, so
# every configuration has them, CPU-only ones included: the CUDA architecture
# rules (unit); what vernier_add_gtest's NO_REGISTER and WORKER_SOURCES
# register and the class labels it gives (component: a scratch project is
# configured with this build's generator and compiler, once per case, and one
# plain program in it is built and run); and the skip expression it gives each
# case (component: a scratch project with GoogleTest, built from the source
# this build fetched, is built and its cases run through CTest).
# ------------------------------------------------------------------------------

add_test(NAME CudaArchitecturesResolveTest
         COMMAND "${CMAKE_COMMAND}" -P
                 "${PROJECT_SOURCE_DIR}/cmake/vernier/utst/CudaArchitectures_test.cmake"
)
set_tests_properties(CudaArchitecturesResolveTest PROPERTIES LABELS "benchmarking;cmake;unit")

add_test(
  NAME AddGtestNoRegisterTest
  COMMAND
    "${CMAKE_COMMAND}" -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/add_gtest_no_register
    "-DGENERATOR=${CMAKE_GENERATOR}" -DMAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}
    -DCXX_COMPILER=${CMAKE_CXX_COMPILER} -P
    "${PROJECT_SOURCE_DIR}/cmake/vernier/utst/AddGtestNoRegister_test.cmake"
)
set_tests_properties(AddGtestNoRegisterTest PROPERTIES LABELS "benchmarking;cmake;component")

add_test(
  NAME SkipPatternNamesTheCaseTest
  COMMAND
    "${CMAKE_COMMAND}" -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/skip_pattern_names_the_case
    "-DGENERATOR=${CMAKE_GENERATOR}" -DMAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}
    -DCXX_COMPILER=${CMAKE_CXX_COMPILER} -DGOOGLETEST_DIR=${googletest_SOURCE_DIR} -P
    "${PROJECT_SOURCE_DIR}/cmake/vernier/utst/SkipPatternNamesTheCase_test.cmake"
)
set_tests_properties(SkipPatternNamesTheCaseTest PROPERTIES LABELS "benchmarking;cmake;component")

# ------------------------------------------------------------------------------
# Readiness Fixtures
# ------------------------------------------------------------------------------
# Fake tools (POSIX sh templates) that stand in for sudo, kill and the
# profilers' own tools, so the readiness policy, its routing and its error
# reports are tested without privileges or the real tools. The unit and
# component tests copy them into a private directory and hand the checks a
# context whose PATH is it; the command-line tests run a fixture benchmark with
# that PATH. The bpftrace tests also read the bundled scripts, where the
# library looks them up. Both directories belong to bench_test_support, which
# TestBench and TestBenchComponent (../dtst) link for the helpers here they
# share (ReadinessFixtures.hpp, StderrCapture.hpp, ZombieChildren.hpp).
# ------------------------------------------------------------------------------

add_library(bench_test_support INTERFACE)
target_compile_definitions(
  bench_test_support
  INTERFACE VERNIER_READINESS_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures/readiness"
            VERNIER_BUNDLED_BPF_DIR="${PROJECT_SOURCE_DIR}/src/bench/bpf"
)
target_link_libraries(
  bench_test_support
  INTERFACE bench
)

if (TARGET TestBench)
  # Tables both languages are tested against (the Rust tools read them in
  # place), e.g. the profile aliases and the profile-failed exit status.
  target_compile_definitions(
    TestBench PRIVATE VERNIER_SHARED_FIXTURE_DIR="${PROJECT_SOURCE_DIR}/tools/rust/tests/fixtures"
  )
  # The gperf lifecycle tests ask gperftools which captures run, so TestBench
  # links what libbench links for them.
  if (GPERF_PROFILER_LIB)
    target_link_libraries(TestBench PRIVATE ${GPERF_PROFILER_LIB})
  endif ()
  if (VERNIER_LINK_TCMALLOC)
    target_link_libraries(TestBench PRIVATE ${GPERF_TCMALLOC_LIB})
  endif ()
  # With heap profiling, ProfilerGperfLifecycle_uTest.cpp replaces the global
  # allocation functions, through which its tests of both captures at once
  # watch the profile reader. A build with the thread or the address
  # sanitizer replaces none: the thread sanitizer's runtime defines those
  # functions itself, and clang's cannot link beside a replacement; the
  # address sanitizer's serves malloc and free itself, in place of tcmalloc.
  # The file learns which of them the build has here, and the two tests skip,
  # naming it.
  if (SANITIZER MATCHES "^(asan|tsan)$" AND NOT CMAKE_CROSSCOMPILING)
    target_compile_definitions(TestBench PRIVATE GPERF_READER_WATCH_SANITIZER="${SANITIZER}")
  endif ()
endif ()

include("${CMAKE_CURRENT_LIST_DIR}/ReadinessCli.cmake")

# ------------------------------------------------------------------------------
# Deprecated Uses (24)
# ------------------------------------------------------------------------------
# DeprecatedUse.cpp, compiled by the build's own compiler with vernier's
# headers on its plain include path, gtest's as system headers, bench's
# definitions and -Werror=deprecated-declarations, once for each deprecated
# macro or function it can use: each use fails, naming its replacement.
# Compiled with no use, it passes: the headers that declare them warn nowhere
# a deprecated entity is not used. Never built into a program.
# ------------------------------------------------------------------------------

set(_deprecated_use_flags "${CMAKE_CURRENT_BINARY_DIR}/DeprecatedUse.rsp")
set(_deprecated_use_gtest
    "$<FILTER:$<TARGET_PROPERTY:GTest::gtest,INTERFACE_INCLUDE_DIRECTORIES>,EXCLUDE,^$>"
)
set(_deprecated_use_defs
    "$<FILTER:$<TARGET_PROPERTY:bench,INTERFACE_COMPILE_DEFINITIONS>,EXCLUDE,^$>"
)
file(
  GENERATE
  OUTPUT "${_deprecated_use_flags}"
  CONTENT
    "-std=c++17\n-fsyntax-only\n-Werror=deprecated-declarations\n\"-I${PROJECT_SOURCE_DIR}\"\n\"-isystem$<JOIN:${_deprecated_use_gtest},\"\n\"-isystem>\"\n\"-D$<JOIN:${_deprecated_use_defs},\"\n\"-D>\"\n"
)
set(_deprecated_use_source "${CMAKE_CURRENT_SOURCE_DIR}/DeprecatedUse.cpp")

add_test(NAME DeprecatedUseTest.NoUse COMMAND "${CMAKE_CXX_COMPILER}" "@${_deprecated_use_flags}"
                                              "${_deprecated_use_source}"
)
set_tests_properties(DeprecatedUseTest.NoUse PROPERTIES LABELS "benchmarking;component")

# What each use's error names: the entity and its replacement.
set(_stable "is deprecated: use EXPECT_TRUE\\(result\\.stable\\)")
set(_attaches "is deprecated: use checkBpftraceRequest\\(\\), which attaches")
set(_deprecated_PERF_LATENCY "PERF_LATENCY is deprecated: use PERF_TEST")
set(_deprecated_PERF_TEST_F "PERF_TEST_F is deprecated: use TEST_F")
set(_deprecated_PERF_TEST_P "PERF_TEST_P is deprecated: use TEST_P")
set(_deprecated_EXPECT_STABLE_CV_CPU "EXPECT_STABLE_CV_CPU ${_stable}")
set(_deprecated_EXPECT_STABLE_CV "EXPECT_STABLE_CV ${_stable}")
set(_deprecated_VERNIER_REGISTER_PROFILER_BACKEND
    "VERNIER_REGISTER_PROFILER_BACKEND is deprecated: use VERNIER_REGISTER_READINESS_BACKEND"
)
set(_deprecated_registerBackend "registerBackend[^\n]*is deprecated: register a readiness check")
set(_deprecated_globalPerfConfig "globalPerfConfig[^\n]*is deprecated: keep the PerfConfig")
set(_deprecated_setGlobalPerfConfig "setGlobalPerfConfig[^\n]*is deprecated: nothing in vernier")
set(_deprecated_gPerfCfg "gPerfCfg[^\n]*is deprecated: nothing in vernier")
set(_deprecated_writeCsvRow "writeCsvRow[^\n]*is deprecated: pass the flags the header")
set(_deprecated_runProfileCheck "runProfileCheck[^J\n]*is deprecated: pass the request")
set(_deprecated_runProfileCheckJson "runProfileCheckJson[^\n]*is deprecated: pass the request")
set(_deprecated_captureMetadata "captureMetadata[^\n]*is deprecated: call captureMetadata\\(\\)")
set(_deprecated_isOnPath "isOnPath[^\n]*is deprecated: use resolveExecutable")
set(_deprecated_benchSudoActive "benchSudoActive[^\n]*is deprecated: use decidePrivilege")
set(_deprecated_sudoBpftraceUsable "sudoBpftraceUsable[^\n]*${_attaches}")
set(_deprecated_bpftraceAttachViable "bpftraceAttachViable[^\n]*${_attaches}")
set(_deprecated_processAlive "processAlive[^\n]*is deprecated: use OwnedHelper")
set(_deprecated_tracerPid "tracerPid[^\n]*is deprecated: use childProcesses")
set(_deprecated_sudoKill "sudoKill[^\n]*is deprecated: use OwnedHelper::stop")
set(_deprecated_environment "environment[^\n]*is deprecated: read one variable with get")
set(_deprecated_checkCallgrindRequestWithIdentity
    "checkCallgrindRequestWithIdentity[^\n]*is deprecated: use checkCallgrindRequest\\(\\)"
)
foreach (
  _use
  PERF_LATENCY
  PERF_TEST_F
  PERF_TEST_P
  EXPECT_STABLE_CV_CPU
  EXPECT_STABLE_CV
  VERNIER_REGISTER_PROFILER_BACKEND
  registerBackend
  globalPerfConfig
  setGlobalPerfConfig
  gPerfCfg
  writeCsvRow
  runProfileCheck
  runProfileCheckJson
  captureMetadata
  isOnPath
  benchSudoActive
  sudoBpftraceUsable
  bpftraceAttachViable
  processAlive
  tracerPid
  sudoKill
  environment
  checkCallgrindRequestWithIdentity
)
  add_test(NAME DeprecatedUseTest.${_use}
           COMMAND "${CMAKE_CXX_COMPILER}" "@${_deprecated_use_flags}"
                   -DVERNIER_DEPRECATED_USE_${_use} "${_deprecated_use_source}"
  )
  set_tests_properties(
    DeprecatedUseTest.${_use}
    PROPERTIES PASS_REGULAR_EXPRESSION "error: [^\n]*${_deprecated_${_use}}" LABELS
               "benchmarking;component"
  )
endforeach ()

# ------------------------------------------------------------------------------
# Layout Check Consumers (2)
# ------------------------------------------------------------------------------
# Separately compiled programs that exercise the start-up layout check, the
# header tree one of them is built from, and the tests that run them.
# ------------------------------------------------------------------------------

include("${CMAKE_CURRENT_LIST_DIR}/AbiConsumers.cmake")

# ------------------------------------------------------------------------------
# GperfProfiler Layout Consumers (2)
# ------------------------------------------------------------------------------
# A benchmark compiled with and without gperftools' headers on its include
# path lays GperfProfiler out as libbench does.
# ------------------------------------------------------------------------------

include("${CMAKE_CURRENT_LIST_DIR}/AbiGperfLayout.cmake")

# ------------------------------------------------------------------------------
# Virtual Interface Check (2)
# ------------------------------------------------------------------------------
# A benchmark built from these headers against a library built before
# Profiler's endMeasure() slot, and against one built with it.
# ------------------------------------------------------------------------------

include("${CMAKE_CURRENT_LIST_DIR}/AbiProfilerInterface.cmake")

# ------------------------------------------------------------------------------
# Installed Package Consumers (1)
# ------------------------------------------------------------------------------
# An install of this tree used by a project outside it, through
# find_package(vernier) alone.
# ------------------------------------------------------------------------------

include("${CMAKE_CURRENT_LIST_DIR}/InstallConsumers.cmake")

# ------------------------------------------------------------------------------
# Valgrind Reader Assertion Program (1)
# ------------------------------------------------------------------------------
# ValgrindReaderAssertion.hpp's reading as a program, for the callgrind window
# tests' driver, which is written in CMake: valgrind's line when an assertion
# in its debug-information reader stopped it before the program started, with
# the evidence a C++ check asks of it. A test fixture, never installed.
# ------------------------------------------------------------------------------

vernier_add_test_program(
  TARGET ValgrindReaderAssertionCli SOURCES
  "${CMAKE_CURRENT_LIST_DIR}/ValgrindReaderAssertionCli.cpp"
)

# ------------------------------------------------------------------------------
# Watchdog Helper Program (1)
# ------------------------------------------------------------------------------
# The program TestBench's watchdog cases run as a child: the watchdog ends the
# process it guards, so each case in which it fires, or must not, runs there
# and the test reads how it ended. A test fixture, never installed.
# ------------------------------------------------------------------------------

vernier_add_test_program(
  TARGET WatchdogHelper SOURCES "${CMAKE_CURRENT_LIST_DIR}/WatchdogHelper.cpp" LINK bench
)
if (TARGET TestBench AND TARGET WatchdogHelper)
  target_compile_definitions(
    TestBench PRIVATE VERNIER_WATCHDOG_HELPER="$<TARGET_FILE:WatchdogHelper>"
  )
  add_dependencies(TestBench WatchdogHelper)
endif ()

# ------------------------------------------------------------------------------
# Startup-Fault Fixture
# ------------------------------------------------------------------------------
# StartupFaultUnderValgrind.cpp aborts during static initialization when its
# program runs under valgrind: the negative control of the callgrind checks,
# linked by the window probe's copy below and by the join example's
# instruction-count check. An object library, so each program that links it
# carries the object and its initializer, which nothing references: an archive
# would drop the object.
# ------------------------------------------------------------------------------

add_library(
  StartupFaultUnderValgrind OBJECT "${CMAKE_CURRENT_LIST_DIR}/StartupFaultUnderValgrind.cpp"
)
target_include_directories(StartupFaultUnderValgrind PRIVATE "${PROJECT_SOURCE_DIR}")

# ------------------------------------------------------------------------------
# Callgrind Window Probe (6 tests)
# ------------------------------------------------------------------------------
# A benchmark with work before, inside and after its measured windows, one of
# which ends by an exception, run under valgrind by
# CallgrindWindowProbe_test.cmake: the wrap the callgrind backend prints must
# record the windows and none of the work around them, also with
# valgrind's gdbserver off, without --instr-atstart=no and with no
# callgrind_control on PATH; the wrap `bench run` uses the whole process; and
# under that wrap with --profile-analyze the benchmark leaves the annotation to
# `bench run`, which makes it after valgrind has written the profile. A process
# fixture with its own PERF_MAIN, run only by these tests; they skip without
# valgrind, where valgrind cannot read the probe and says so, and in a build
# with the address sanitizer, which the driver learns from the build's
# SANITIZER setting. The three that need callgrind's client requests also skip
# where the probe says libbench was built with NVALGRIND.
# ------------------------------------------------------------------------------

set(_probe_sanitizer "")
if (NOT CMAKE_CROSSCOMPILING)
  set(_probe_sanitizer "${SANITIZER}")
endif ()

vernier_add_gtest(
  TARGET
  CallgrindWindowProbe
  SOURCES
  "${CMAKE_CURRENT_LIST_DIR}/CallgrindWindowProbe.cpp"
  LINK
  bench
  NO_REGISTER
)

if (TARGET CallgrindWindowProbe)
  foreach (_case Hint HintVgdbOff HintInstrAtStart HintNoControl Runner Analyze)
    string(TOLOWER "${_case}" _mode)
    add_test(
      NAME CallgrindWindow${_case}Test
      COMMAND
        "${CMAKE_COMMAND}" -DPROBE=$<TARGET_FILE:CallgrindWindowProbe>
        -DREADER=$<TARGET_FILE:ValgrindReaderAssertionCli> -DCASE=${_mode}
        -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/callgrind_window_${_mode}
        -DPROBE_SANITIZER=${_probe_sanitizer} -P
        "${CMAKE_CURRENT_LIST_DIR}/CallgrindWindowProbe_test.cmake"
    )
    set_tests_properties(
      CallgrindWindow${_case}Test PROPERTIES LABELS "benchmarking;callgrind;component"
                                             SKIP_REGULAR_EXPRESSION "-- SKIPPED: "
    )
  endforeach ()
endif ()

# ------------------------------------------------------------------------------
# Callgrind Window Probe, Instruction Total (1 test)
# ------------------------------------------------------------------------------
# The window tests' driver against a stand-in valgrind that writes a profile
# with every phase named and a chosen "totals:" line: the driver must pass a
# positive total and fail a zero, a missing and a malformed one. Needs neither
# valgrind nor the probe.
# ------------------------------------------------------------------------------

add_test(
  NAME CallgrindWindowTotalsTest
  COMMAND
    "${CMAKE_COMMAND}" -DDRIVER=${CMAKE_CURRENT_LIST_DIR}/CallgrindWindowProbe_test.cmake
    -DFAKE=${CMAKE_CURRENT_LIST_DIR}/CallgrindWindowTotals_fake_valgrind.sh
    -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/callgrind_window_totals -P
    "${CMAKE_CURRENT_LIST_DIR}/CallgrindWindowTotals_test.cmake"
)
set_tests_properties(CallgrindWindowTotalsTest PROPERTIES LABELS "benchmarking;callgrind;unit")

# ------------------------------------------------------------------------------
# Callgrind Window Probe, Reader Assertion (1 test)
# ------------------------------------------------------------------------------
# The window tests' driver against a stand-in valgrind that prints its reader's
# assertion: where valgrind stopped before the probe started, the driver must
# skip quoting the line; after a line of the probe's, or with an exit status
# for a signal, it must fail. Needs neither valgrind nor the probe.
# ------------------------------------------------------------------------------

add_test(
  NAME CallgrindWindowReaderAssertionTest
  COMMAND
    "${CMAKE_COMMAND}" -DDRIVER=${CMAKE_CURRENT_LIST_DIR}/CallgrindWindowProbe_test.cmake
    -DFAKE=${CMAKE_CURRENT_LIST_DIR}/CallgrindWindowReaderAssertion_fake_valgrind.sh
    -DREADER=$<TARGET_FILE:ValgrindReaderAssertionCli>
    -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/callgrind_window_reader_assertion -P
    "${CMAKE_CURRENT_LIST_DIR}/CallgrindWindowReaderAssertion_test.cmake"
)
set_tests_properties(
  CallgrindWindowReaderAssertionTest PROPERTIES LABELS "benchmarking;callgrind;unit"
)

# ------------------------------------------------------------------------------
# Callgrind Window Probe, Startup Fault (1 test)
# ------------------------------------------------------------------------------
# The probe with the startup-fault fixture linked in: it runs plainly, and
# under valgrind it aborts before its tests start. The hint test's driver must
# fail on it and say how the run ended. The test passes on that failure, over
# a run that shows the fixture's abort, and skips only where valgrind is
# missing or stops reading debug information, or, in a build with the address
# sanitizer only, on the driver's skip for that build; any other skip would
# mean the driver hides a real startup fault as a valgrind limitation.
# ------------------------------------------------------------------------------

vernier_add_gtest(
  TARGET
  CallgrindWindowProbeStartupFault
  SOURCES
  "${CMAKE_CURRENT_LIST_DIR}/CallgrindWindowProbe.cpp"
  LINK
  bench
  NO_REGISTER
)

if (TARGET CallgrindWindowProbeStartupFault)
  target_link_libraries(CallgrindWindowProbeStartupFault PRIVATE StartupFaultUnderValgrind)
  add_test(
    NAME CallgrindWindowStartupFaultTest
    COMMAND
      "${CMAKE_COMMAND}" -DPROBE=$<TARGET_FILE:CallgrindWindowProbeStartupFault>
      -DREADER=$<TARGET_FILE:ValgrindReaderAssertionCli> -DCASE=hint
      -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/callgrind_window_startup_fault
      -DPROBE_SANITIZER=${_probe_sanitizer} -P
      "${CMAKE_CURRENT_LIST_DIR}/CallgrindWindowProbe_test.cmake"
  )
  # It passes only on the fatal error CMake prints for the driver's startup
  # failure (CMake wraps its text, so words may be split across lines), after
  # the run's output shows the fixture's own abort: the same words printed any
  # other way, a run that valgrind or a sanitizer stopped first, or a skip, do
  # not pass it. It skips only on evidence that is not the driver's wording:
  # "valgrind is not installed", decided before anything runs; valgrind's own
  # words when it stops reading debug information, which the driver prints as
  # valgrind wrote them, its reader's assertion only where the driver's skip
  # quotes it ("It printed:"), which READER allows only with the evidence that
  # valgrind stopped before the probe started; and, in a build with the
  # address sanitizer only, the driver's skip for that build.
  set(_fault_skips
      "-- SKIPPED: valgrind is not installed"
      "Valgrind: debuginfo reader: [^\n]*\n[^\n]*Valgrind: I can't recover\\.  Giving up\\."
      "It printed:\nvalgrind: m_debuginfo/[^\n]*: Assertion '[^\n]*' failed\\."
  )
  if (_probe_sanitizer STREQUAL "asan")
    list(APPEND _fault_skips
         "-- SKIPPED: the probe is built with the address sanitizer \\(SANITIZER=asan\\)"
    )
  endif ()
  set_tests_properties(
    CallgrindWindowStartupFaultTest
    PROPERTIES
      LABELS
      "benchmarking;callgrind;component"
      PASS_REGULAR_EXPRESSION
      "StartupFaultUnderValgrind: aborting before the tests start, as intended.*CMake Error at [^\n]*\\(message\\):[ \n]+CallgrindWindowProbe[ \n]+\\(hint\\):[ \n]+the[ \n]+probe's[ \n]+tests[ \n]+did[ \n]+not[ \n]+start[ \n]+under[ \n]+valgrind"
      SKIP_REGULAR_EXPRESSION
      "${_fault_skips}"
  )
endif ()

# ------------------------------------------------------------------------------
# Start Gate Under Helgrind (1 program)
# ------------------------------------------------------------------------------
# contentionRun's start gate spins on two atomic flags, which helgrind cannot
# see as synchronisation; the gate marks them unchecked in every libbench but
# one built with NVALGRIND. The program runs itself under helgrind on two probe
# cases: workers that add under a mutex must report no error, workers that add
# without one must still report their race. It learns a build it cannot run
# under valgrind from the build's SANITIZER setting. The racy probe skips
# itself outside valgrind, so it is a worker source, compiled in and not
# registered. The two helgrind runs and the locked probe they run are
# component tests; the check that libbench marks the gate unless built with
# NVALGRIND runs no tool and is a unit test.
# ------------------------------------------------------------------------------

vernier_add_gtest(
  TARGET
  TestStartGateHelgrind
  SOURCES
  "${CMAKE_CURRENT_SOURCE_DIR}/StartGateHelgrind_uTest.cpp"
  WORKER_SOURCES
  "${CMAKE_CURRENT_SOURCE_DIR}/StartGateHelgrind_Probe.cpp"
  LINK
  bench
  LABELS
  benchmarking
  helgrind
  COMPONENT_PATTERNS
  "^StartGateHelgrindTest\\.(GateReportsNothing|WorkerRaceIsStillReported)$"
  "^StartGateProbe\\.LockedWorkers$"
)

if (SANITIZER MATCHES "^(asan|tsan)$" AND NOT CMAKE_CROSSCOMPILING)
  target_compile_definitions(TestStartGateHelgrind PRIVATE START_GATE_SANITIZER="${SANITIZER}")
endif ()

# ------------------------------------------------------------------------------
# Subdirectories
# ------------------------------------------------------------------------------

add_subdirectory(measurement_rows)
