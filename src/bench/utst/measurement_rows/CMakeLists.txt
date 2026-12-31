# ==============================================================================
# Component Tests: bench measurement rows
#
# The rows a benchmark publishes for its completed measurements, checked end to
# end through a fixture benchmark with its own PERF_MAIN whose tests measure in
# each shape that decides how rows are named. The checks run the fixture as a
# child; its own Rows.* cases are never registered. The sample whose logger
# follows the logging flags (../../ptst) is run the same way. All are component
# tests: benchmarks run end to end, and the CLI's suite built and run by cargo.
#
# Targets: MeasurementRowsProbe (fixture), TestMeasurementRows
# Tests:   MeasurementRows.Publication, MeasurementRows.LoggerSettings,
#          MeasurementRows.CliAgreement, MeasurementRows.RealRuns
# ==============================================================================

include(vernier/All)

# ------------------------------------------------------------------------------
# Fixture
# ------------------------------------------------------------------------------
# Never installed or compressed, and not registered. Everything that runs it
# takes its path from the target.
# ------------------------------------------------------------------------------

vernier_add_gtest(
  TARGET
  MeasurementRowsProbe
  SOURCES
  "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/MeasurementRowsProbe.cpp"
  LINK
  bench
  NO_REGISTER
)

# The helper skips programs where POSIX is missing; the checks go with them.
if (NOT TARGET MeasurementRowsProbe)
  return()
endif ()

# ------------------------------------------------------------------------------
# Publication and Logger Settings (2 tests)
# ------------------------------------------------------------------------------
# Runs the fixture and checks its CSV, end-of-run table and footer against the
# measurements it reports, and the sample CoreFeatures.LoggerSettings with and
# without its flags; needs no CLI tool.
# ------------------------------------------------------------------------------

vernier_add_gtest(
  TARGET
  TestMeasurementRows
  SOURCES
  "${CMAKE_CURRENT_SOURCE_DIR}/MeasurementRows_uTest.cpp"
  LABELS
  benchmarking
  rows
  CLASS
  component
)
target_compile_definitions(
  TestMeasurementRows PRIVATE MEASUREMENT_ROWS_PROBE="$<TARGET_FILE:MeasurementRowsProbe>"
                              LOGGER_SAMPLE="$<TARGET_FILE:BenchmarkCPU_PTEST>"
)
add_dependencies(TestMeasurementRows MeasurementRowsProbe BenchmarkCPU_PTEST)

# ------------------------------------------------------------------------------
# CLI Agreement, Real Runs (2 tests, where the CLI tools are built)
# ------------------------------------------------------------------------------
# A test of the CLI's own suite, run by cargo with the fixture's path: what
# bench summary and bench compare read from the fixture's CSV. cargo_test.sh
# passes it only when cargo exits 0 and reports the test passed, so a missing
# cargo, crate or fixture, a stale lockfile or a renamed test fails it. Cargo
# removes nothing from the crate cache it shares with the tools build. The
# nested build's jobs are reserved from ctest's parallel slots. Real Runs is
# another: what bench run --profile gperf and bench doctor give for the
# fixture, where libbench is built with gperftools.
# ------------------------------------------------------------------------------

if (VERNIER_BUILD_TOOLS)
  find_program(CARGO_EXECUTABLE cargo)
  set(_rows_cargo_jobs 4)
  add_test(
    NAME MeasurementRows.CliAgreement
    COMMAND
      sh "${CMAKE_CURRENT_SOURCE_DIR}/cargo_test.sh" "${CARGO_EXECUTABLE}"
      measurement_rows_cli_agreement --manifest-path "${PROJECT_SOURCE_DIR}/tools/rust/Cargo.toml"
      --target-dir "${CMAKE_BINARY_DIR}/rust-test-target" --jobs ${_rows_cargo_jobs} --test bench
  )
  set(_rows_cli_tests MeasurementRows.CliAgreement)
  if (GPERF_PROFILER_LIB AND GPERF_PROFILER_INCLUDE_DIR)
    add_test(
      NAME MeasurementRows.RealRuns
      COMMAND
        sh "${CMAKE_CURRENT_SOURCE_DIR}/cargo_test.sh" "${CARGO_EXECUTABLE}"
        measurement_rows_real_runs --manifest-path "${PROJECT_SOURCE_DIR}/tools/rust/Cargo.toml"
        --target-dir "${CMAKE_BINARY_DIR}/rust-test-target" --jobs ${_rows_cargo_jobs} --test bench
    )
    list(APPEND _rows_cli_tests MeasurementRows.RealRuns)
  endif ()
  set_tests_properties(
    ${_rows_cli_tests}
    PROPERTIES
      LABELS
      "benchmarking;rows;component"
      ENVIRONMENT
      "MEASUREMENT_ROWS_PROBE=$<TARGET_FILE:MeasurementRowsProbe>;CARGO_CACHE_AUTO_CLEAN_FREQUENCY=never"
      PROCESSORS
      ${_rows_cargo_jobs}
  )
endif ()
