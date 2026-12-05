# ==============================================================================
# Component Tests: bench
#
# Backends and readiness processes driven through their real protocol against
# stand-in tools: started, waited on, signalled, stopped and reaped, within the
# bounds a run uses. They take minutes, not seconds, so they are a program of
# their own, beside the unit tests (../utst).
# ==============================================================================

include(vernier/All)

# ------------------------------------------------------------------------------
# Sources (4 files)
# ------------------------------------------------------------------------------

set(COMPONENT_TEST_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/ProfilerBpfLifecycle_dTest.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ProfilerPerfLifecycle_dTest.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ProfilerReadinessDescriptors_dTest.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ProfilerReadinessProcesses_dTest.cpp"
)

# ------------------------------------------------------------------------------
# Component Tests
# ------------------------------------------------------------------------------
# The fake tools and the helpers they share with the unit tests come from
# bench_test_support, a test-only interface target ../utst owns; COVERAGE_FOR
# names bench, the one library the program's coverage reports.
#
# TIMING_PATTERNS names the cases that assert an upper bound on a time they
# measure: they run alone (RUN_SERIAL), since whatever else the lane runs
# beside them can only push them past it. A case that asserts a lower bound
# only is left out: load cannot make it fail.
# ------------------------------------------------------------------------------

vernier_add_devtest(
  TARGET
  TestBenchComponent
  SOURCES
  ${COMPONENT_TEST_SOURCES}
  LINK
  bench
  bench_test_support
  COVERAGE_FOR
  bench
  LABELS
  benchmarking
  TIMING_PATTERNS
  "^BpfCheckTest\\.BpftraceRefusedStopEndsBySelfExit$"
  "^BpfCheckTest\\.BpftraceTracerIgnoringItsSelfExitIsBounded$"
  "^BpfCheckTest\\.BpftraceScriptEndingItselfSoonIsRefused$"
  "^BpfCheckTest\\.BpftraceProbeStillStartingIsUnverified$"
  "^BpfCheckTest\\.BpftraceTracerEndingBeforeItsArmIsAFailedStart$"
  "^BpfCheckTest\\.BpftraceStopLineBeforeTheArmIsOutOfOrder$"
  "^BpfCheckTest\\.OffCpuProbeEndingItselfSoonIsRefused$"
  "^BpfCheckTest\\.OffCpuRefusedStopEndsBySelfExit$"
  "^BpfCheckTest\\.OffCpuUnseenTargetExitStillEnds$"
  "^BpfCheckTest\\.OffCpuSlowAttachWithRefusedStopEnds$"
  "^OffCpuCaptureTest\\.DisarmLineBeforeTheArmIsOutOfOrder$"
  "^OffCpuCaptureTest\\.StopLineDuringTheMeasuredRepeatsIsOutOfOrder$"
  "^ReadinessProbes\\.TimeoutKills$"
  "^ReadinessProbes\\.LeftChildEndsWithTheProbe$"
  "^ReadinessProbes\\.LeftChildEndsWithTheProbeWhateverReapsTheProgram$"
  "^ReadinessProbes\\.WritingChildEndsWithTheProbe$"
  "^ReadinessProbes\\.DrainIsBoundedWhenAWriterLeavesTheGroup$"
  "^ReadinessProbes\\.StartEndsWithinItsBound$"
  "^ReadinessProbes\\.ProgramWhoseStateCannotBeReadStillEnds$"
  "^ReadinessProbes\\.FailedStartSignalsOnlyWhatItOwns$"
)
