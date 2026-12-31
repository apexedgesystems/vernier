# ==============================================================================
# ReadinessCli.cmake - The readiness fixture benchmarks and the tests that run them
#
# Included from the bench unit-test CMakeLists.txt. ReadinessFixtureTarget is a
# benchmark with two guarded cases and one case built without the guard;
# ReadinessCustomMainTarget is a benchmark with its own main(), and
# ReadinessGpuMainTarget, where the CUDA library is built, the same cases with
# PERF_GPU_MAIN(); RunStatusTarget is a program linked with libbench that ends
# as its argument says, for how bench run reads a benchmark's end under
# heaptrack; HeaptrackPreloadStandIn is a library named as heaptrack's preload
# library, which a run preloads to be what heaptrack's check reads in the
# memory map. The tests run them under a PATH that holds only fake tools
# (fixtures/readiness/) and check what the doctor and a run report for the same
# request, how the run ends, and what the fakes were asked to do.
# TestBenchReadinessRun's GoogleTest cases start the fixtures; each
# ReadinessCli.<Case> runs ReadinessFixtureTarget through
# ReadinessCli_test.cmake. All are component tests: each runs a benchmark end
# to end.
#
# Targets: ReadinessFixtureTarget, ReadinessCustomMainTarget,
#          ReadinessGpuMainTarget, RunStatusTarget (process fixtures with their
#          own main, run only by these tests),
#          HeaptrackPreloadStandIn (a shared library, never installed),
#          TestBenchReadinessRun
# Tests:  ReadinessFixtureRun.<Case> (ReadinessFixtureRun_uTest.cpp);
#         ReadinessCli.<Case>, each a run of ReadinessCli_test.cmake
# ==============================================================================

vernier_add_gtest(
  TARGET
  ReadinessFixtureTarget
  SOURCES
  "${CMAKE_CURRENT_LIST_DIR}/fixtures/readiness/ReadinessFixtureTarget.cpp"
  LINK
  bench
  NO_REGISTER
)

# A benchmark with its own main(), written as the advanced guide shows.
vernier_add_gtest(
  TARGET
  ReadinessCustomMainTarget
  SOURCES
  "${CMAKE_CURRENT_LIST_DIR}/fixtures/readiness/ReadinessCustomMain.cpp"
  LINK
  bench
  NO_REGISTER
)

# The same cases with PERF_GPU_MAIN(), which the definition set below selects.
if (TARGET bench_cuda)
  vernier_add_gtest(
    TARGET
    ReadinessGpuMainTarget
    SOURCES
    "${CMAKE_CURRENT_LIST_DIR}/fixtures/readiness/ReadinessCustomMain.cpp"
    LINK
    bench
    bench_cuda
    NO_REGISTER
  )
endif ()

# A program that ends as its first argument says (RunStatusTarget.cpp).
vernier_add_test_program(
  TARGET RunStatusTarget SOURCES "${CMAKE_CURRENT_LIST_DIR}/fixtures/readiness/RunStatusTarget.cpp"
  LINK bench
)

# The test helper builds nothing for bare metal; the tests go with it.
if (NOT TARGET ReadinessFixtureTarget
    OR NOT TARGET ReadinessCustomMainTarget
    OR NOT TARGET RunStatusTarget
)
  return()
endif ()

# heaptrack's preload library by its file name, libheaptrack_preload.so, in a
# folder of its own, apart from the libraries the build's programs load.
add_library(
  HeaptrackPreloadStandIn SHARED
  "${CMAKE_CURRENT_LIST_DIR}/fixtures/readiness/HeaptrackPreloadStandIn.cpp"
)
set_target_properties(
  HeaptrackPreloadStandIn
  PROPERTIES OUTPUT_NAME heaptrack_preload LIBRARY_OUTPUT_DIRECTORY
                                           "${CMAKE_CURRENT_BINARY_DIR}/heaptrack_stand_in"
)

# The GoogleTest cases find the fixtures and the fakes by these paths.
vernier_add_gtest(
  TARGET
  TestBenchReadinessRun
  SOURCES
  "${CMAKE_CURRENT_LIST_DIR}/ReadinessFixtureRun_uTest.cpp"
  LINK
  bench
  LABELS
  benchmarking
  readiness
  CLASS
  component
)
target_compile_definitions(
  TestBenchReadinessRun
  PRIVATE VERNIER_READINESS_FIXTURE_DIR="${CMAKE_CURRENT_LIST_DIR}/fixtures/readiness"
          VERNIER_READINESS_FIXTURE_TARGET="$<TARGET_FILE:ReadinessFixtureTarget>"
          VERNIER_READINESS_CUSTOM_MAIN_TARGET="$<TARGET_FILE:ReadinessCustomMainTarget>"
          VERNIER_RUN_STATUS_TARGET="$<TARGET_FILE:RunStatusTarget>"
          VERNIER_HEAPTRACK_PRELOAD_STAND_IN="$<TARGET_FILE:HeaptrackPreloadStandIn>"
          # Where the tools build puts the bench CLI; the case that runs a benchmark through
          # bench run skips where it is not built.
          VERNIER_BENCH_CLI="${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/tools/rust/bench"
          VERNIER_READINESS_HEAP_BUILT=$<BOOL:${VERNIER_LINK_TCMALLOC}>
)
add_dependencies(
  TestBenchReadinessRun ReadinessFixtureTarget ReadinessCustomMainTarget RunStatusTarget
  HeaptrackPreloadStandIn
)
if (TARGET ReadinessGpuMainTarget)
  target_compile_definitions(ReadinessGpuMainTarget PRIVATE VERNIER_READINESS_GPU_MAIN)
  target_compile_definitions(
    TestBenchReadinessRun
    PRIVATE VERNIER_READINESS_GPU_MAIN_TARGET="$<TARGET_FILE:ReadinessGpuMainTarget>"
  )
  add_dependencies(TestBenchReadinessRun ReadinessGpuMainTarget)
endif ()

set(_readiness_cli_cases
    DoctorLabel
    DoctorJsonKeys
    SelectedRowMatchesRun
    BpfNoOptInNeverCallsSudo
    BpfConflictNamesWinner
    BpfInvalidValueLaunchesNothing
    BpfProbeRefusedRunDecides
    BpfRunAllowedProbeRefused
    BpfRunStopsThroughRoute
    BpfRunReportsRefusedStop
    BpfBundledScriptFromAnyDirectory
    BpfScriptsFlagSelectsTheDirectory
    OffcpuCurrentUserRun
    OffcpuRunAllowedProbeRefused
    OffcpuRefusedStopLeavesNoTracer
    OffcpuNoStacksClaimWhenKilled
    GperfAnalyzerFoundIsRun
    GperfAnalyzerMissingIsAnalysisError
    GperfAnalyzerBrokenIsAnalysisError
    GperfHeapWithoutSupport
)

foreach (_case IN LISTS _readiness_cli_cases)
  add_test(
    NAME ReadinessCli.${_case}
    COMMAND
      "${CMAKE_COMMAND}" -DTARGET=$<TARGET_FILE:ReadinessFixtureTarget>
      -DFIXTURES=${CMAKE_CURRENT_LIST_DIR}/fixtures/readiness -DCASE=${_case}
      -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/readiness_cli/${_case}
      -DHEAP_BUILT=${VERNIER_LINK_TCMALLOC} -P "${CMAKE_CURRENT_LIST_DIR}/ReadinessCli_test.cmake"
  )
  set_tests_properties(
    ReadinessCli.${_case} PROPERTIES LABELS "benchmarking;readiness;component"
                                     SKIP_REGULAR_EXPRESSION "READINESS_CLI_SKIPPED"
  )
endforeach ()
