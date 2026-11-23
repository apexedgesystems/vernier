# ==============================================================================
# Component Tests: bench measurement rows
#
# The rows a benchmark publishes for its completed measurements, checked end to
# end through a fixture benchmark with its own PERF_MAIN whose tests measure in
# each shape that decides how rows are named. The checks run the fixture as a
# child; its own Rows.* cases are never registered. All are component tests:
# a benchmark run end to end, and the CLI's suite built and run by cargo.
#
# Targets: MeasurementRowsProbe (fixture), TestMeasurementRows
# Tests:   MeasurementRows.Publication, MeasurementRows.CliAgreement,
#          MeasurementRows.RealRuns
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
# Publication (1 test)
# ------------------------------------------------------------------------------
# Runs the fixture and checks its CSV, end-of-run table and footer against the
# measurements it reports; needs no CLI tool.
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
)
add_dependencies(TestMeasurementRows MeasurementRowsProbe)

# ------------------------------------------------------------------------------
# CLI Agreement (1 test, where the CLI tools are built)
# ------------------------------------------------------------------------------
# A test of the CLI's own suite, run by cargo with the fixture's path: what
# bench summary and bench compare read from the fixture's CSV. cargo_test.sh
# passes it only when cargo exits 0 and reports the test passed, so a missing
# cargo, crate or fixture, a stale lockfile or a renamed test fails it. Cargo
# removes nothing from the crate cache it shares with the tools build. The
# nested build's jobs are reserved from ctest's parallel slots.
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
  set_tests_properties(
    MeasurementRows.CliAgreement
    PROPERTIES
      LABELS
      "benchmarking;rows;component"
      ENVIRONMENT
      "MEASUREMENT_ROWS_PROBE=$<TARGET_FILE:MeasurementRowsProbe>;CARGO_CACHE_AUTO_CLEAN_FREQUENCY=never"
      PROCESSORS
      ${_rows_cargo_jobs}
  )

  # ----------------------------------------------------------------------------
  # Real Runs (1 test)
  # ----------------------------------------------------------------------------
  # The CLI with this benchmark, as a user runs one: bench run --profile gperf
  # records the profiler and its profile's folder in the row, bench doctor
  # answers for that request, and an unknown profiler fails the run. Run by
  # cargo as CLI Agreement is, in its target directory, so the crate and the
  # CLI are built once for both. Where libbench was built without gperftools
  # (no GPERF_PROFILER_LIB) the test prints why and is skipped; the test's
  # output is shown (RUST_TEST_NOCAPTURE) so that line reaches CTest.
  # ----------------------------------------------------------------------------

  if (GPERF_PROFILER_LIB)
    set(_rows_gperf 1)
  else ()
    set(_rows_gperf 0)
  endif ()
  add_test(
    NAME MeasurementRows.RealRuns
    COMMAND
      sh "${CMAKE_CURRENT_SOURCE_DIR}/cargo_test.sh" "${CARGO_EXECUTABLE}"
      measurement_rows_real_runs --manifest-path "${PROJECT_SOURCE_DIR}/tools/rust/Cargo.toml"
      --target-dir "${CMAKE_BINARY_DIR}/rust-test-target" --jobs ${_rows_cargo_jobs} --test
      real_runs
  )
  set_tests_properties(
    MeasurementRows.RealRuns
    PROPERTIES
      LABELS
      "benchmarking;rows;component"
      ENVIRONMENT
      "MEASUREMENT_ROWS_PROBE=$<TARGET_FILE:MeasurementRowsProbe>;MEASUREMENT_ROWS_GPERF=${_rows_gperf};RUST_TEST_NOCAPTURE=1;CARGO_CACHE_AUTO_CLEAN_FREQUENCY=never"
      PROCESSORS
      ${_rows_cargo_jobs}
      SKIP_REGULAR_EXPRESSION
      "MeasurementRows\\.RealRuns skipped: "
  )
endif ()
