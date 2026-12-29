# ==============================================================================
# vernier/Coverage.cmake - Code coverage infrastructure (LLVM source-based)
# ==============================================================================

include_guard(GLOBAL)

# ------------------------------------------------------------------------------
# Options
# ------------------------------------------------------------------------------

option(ENABLE_COVERAGE "Enable code coverage instrumentation" OFF)

set(VERNIER_COVERAGE_LLVM_VERSION
    "21"
    CACHE STRING "LLVM tools version suffix (e.g., 21 for llvm-cov-21)"
)

set(VERNIER_COVERAGE_OUTPUT_DIR
    "${CMAKE_BINARY_DIR}/coverage"
    CACHE PATH "Coverage report output directory"
)

# Other projects' code is left out: what GoogleTest's fetch brings and what a
# third_party/ folder carries.
set(VERNIER_COVERAGE_IGNORE_REGEX
    ".*/build/_deps/.*|.*/third_party/.*|.*_uTest.*|.*_dTest.*|.*_pTest.*|/usr/local/.*"
    CACHE STRING "Regex for files to ignore in coverage reports"
)

# ------------------------------------------------------------------------------
# Internal state
# ------------------------------------------------------------------------------

define_property(
  GLOBAL
  PROPERTY VERNIER_COVERAGE_MAPPINGS
  BRIEF_DOCS "List of test:library mappings for coverage"
  FULL_DOCS "Semicolon-separated TEST_TARGET:LIBRARY_TARGET pairs"
)
set_property(GLOBAL PROPERTY VERNIER_COVERAGE_MAPPINGS "")

# ------------------------------------------------------------------------------
# vernier_coverage_init()
#
# Initialize coverage infrastructure. Call once after project().
# Creates interface library for coverage flags and locates LLVM tools.
# ------------------------------------------------------------------------------
function (vernier_coverage_init)
  if (NOT ENABLE_COVERAGE)
    return()
  endif ()

  # Coverage requires native execution
  if (CMAKE_CROSSCOMPILING)
    message(WARNING "[Coverage] Disabled for cross-compilation")
    set(ENABLE_COVERAGE
        OFF
        PARENT_SCOPE
    )
    return()
  endif ()

  if (CMAKE_SYSTEM_NAME STREQUAL "Generic")
    message(WARNING "[Coverage] Disabled for bare-metal builds")
    set(ENABLE_COVERAGE
        OFF
        PARENT_SCOPE
    )
    return()
  endif ()

  # LLVM coverage requires Clang
  if (NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    message(WARNING "[Coverage] Requires Clang (found: ${CMAKE_CXX_COMPILER_ID})")
    set(ENABLE_COVERAGE
        OFF
        PARENT_SCOPE
    )
    return()
  endif ()

  # Locate LLVM tools
  set(_ver "${VERNIER_COVERAGE_LLVM_VERSION}")

  find_program(VERNIER_LLVM_PROFDATA NAMES "llvm-profdata-${_ver}" "llvm-profdata")
  find_program(VERNIER_LLVM_COV NAMES "llvm-cov-${_ver}" "llvm-cov")

  if (NOT VERNIER_LLVM_PROFDATA OR NOT VERNIER_LLVM_COV)
    message(FATAL_ERROR "[Coverage] llvm-profdata/llvm-cov not found")
  endif ()

  # Interface library for coverage flags
  if (NOT TARGET vernier_coverage_flags)
    add_library(vernier_coverage_flags INTERFACE)
    add_library(vernier::coverage_flags ALIAS vernier_coverage_flags)

    target_compile_options(
      vernier_coverage_flags
      INTERFACE $<$<AND:$<CONFIG:Debug>,$<COMPILE_LANGUAGE:CXX>>:
                -fprofile-instr-generate
                -fcoverage-mapping
                -fprofile-update=atomic>
                $<$<AND:$<CONFIG:Debug>,$<COMPILE_LANGUAGE:C>>:
                -fprofile-instr-generate
                -fcoverage-mapping
                -fprofile-update=atomic>
    )

    # Link options conditional on Clang linker (CUDA links with GCC)
    target_link_options(
      vernier_coverage_flags
      INTERFACE
      $<$<AND:$<CONFIG:Debug>,$<LINK_LANG_AND_ID:CXX,Clang>>:
      -fprofile-instr-generate
      -fcoverage-mapping>
      $<$<AND:$<CONFIG:Debug>,$<LINK_LANG_AND_ID:C,Clang>>:
      -fprofile-instr-generate
      -fcoverage-mapping>
    )

    install(TARGETS vernier_coverage_flags EXPORT vernierTargets)
  endif ()

  message(STATUS "[Coverage] Enabled (LLVM ${_ver})")
  message(STATUS "[Coverage]   profdata: ${VERNIER_LLVM_PROFDATA}")
  message(STATUS "[Coverage]   cov:      ${VERNIER_LLVM_COV}")
  message(STATUS "[Coverage]   output:   ${VERNIER_COVERAGE_OUTPUT_DIR}")

  # Generate targets at end of configure
  cmake_language(DEFER CALL _vernier_coverage_finalize)
endfunction ()

# ------------------------------------------------------------------------------
# vernier_coverage_register(<test_target> <library_target>)
#
# Register test->library mapping. Called by vernier_add_gtest when COVERAGE_FOR set.
# ------------------------------------------------------------------------------
function (vernier_coverage_register _test _lib)
  if (NOT ENABLE_COVERAGE)
    return()
  endif ()

  set_property(GLOBAL APPEND PROPERTY VERNIER_COVERAGE_MAPPINGS "${_test}:${_lib}")
endfunction ()

# ------------------------------------------------------------------------------
# Internal: coverage-report target
#
# One report over the C and C++ code of every mapped program and library, from
# every profile in the build tree (make coverage removes the old ones first):
# html/, summary.txt and lcov.info. It leaves out the build tree and the test
# folders beside what VERNIER_COVERAGE_IGNORE_REGEX names, and holds nothing
# that nvcc compiles. Code that only a child process runs reads as never run
# when the child ends through _exit() or a signal: it writes no profile.
#
# llvm-cov reads one object, a relocatable link of the mapped targets' own. A
# program that includes an inline function without calling it holds an empty map
# of it, which gives way to a caller's map within one object only: over several,
# llvm-cov warns of mismatched data and can report code that ran as never run.
# ------------------------------------------------------------------------------
function (_vernier_coverage_finalize)
  get_property(_mappings GLOBAL PROPERTY VERNIER_COVERAGE_MAPPINGS)
  if (NOT _mappings)
    message(STATUS "[Coverage] No mappings registered (use COVERAGE_FOR in vernier_add_gtest)")
    return()
  endif ()

  string(REPLACE ":" ";" _targets "${_mappings}")
  list(REMOVE_DUPLICATES _targets)
  set(_objects "")
  foreach (_target IN LISTS _targets)
    get_target_property(_type ${_target} TYPE)
    if (NOT _type STREQUAL "INTERFACE_LIBRARY")
      list(APPEND _objects "$<TARGET_OBJECTS:${_target}>")
    endif ()
  endforeach ()

  set(_out "${VERNIER_COVERAGE_OUTPUT_DIR}")
  set(_map "${_out}/coverage.o")
  set(_profile "${_out}/merged.profdata")
  set(_ignored "${VERNIER_COVERAGE_IGNORE_REGEX}|${CMAKE_BINARY_DIR}/.*|.*/[udp]tst/.*")
  set(_input "${_map}" "-instr-profile=${_profile}" "-ignore-filename-regex=${_ignored}")
  add_custom_target(
    coverage-report
    COMMAND ${CMAKE_COMMAND} -E make_directory "${_out}"
    COMMAND "${CMAKE_LINKER}" -r --strip-debug -z muldefs -o "${_map}" ${_objects}
    COMMAND find "${CMAKE_BINARY_DIR}" -name "*.profraw" -exec "${VERNIER_LLVM_PROFDATA}" merge
            -sparse -o "${_profile}" {} +
    COMMAND "${VERNIER_LLVM_COV}" show ${_input} -format=html "-output-dir=${_out}/html"
    COMMAND "${VERNIER_LLVM_COV}" report ${_input} > "${_out}/summary.txt"
    COMMAND "${VERNIER_LLVM_COV}" export ${_input} -format=lcov > "${_out}/lcov.info"
    COMMENT "[Coverage] Writing ${_out}/html/index.html, summary.txt and lcov.info"
    VERBATIM COMMAND_EXPAND_LISTS
  )
  add_dependencies(coverage-report ${_targets})
endfunction ()
