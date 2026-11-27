# ==============================================================================
# AbiConsumer_test.cmake - Runs one AbiConsumer build and checks how it ends
#
# Run with: cmake -DCONSUMER=<exe> -DPROFILER=<name> -DEXPECT=match|mismatch
#                 -DWORK_DIR=<dir> -P AbiConsumer_test.cmake
#
# match:    exit 0 and PROFILER constructed, not the unprofiled fallback.
# mismatch: the layout message naming both PerfConfig sizes, the mismatch exit
#           status, no profiler constructed and nothing in WORK_DIR/out, the
#           artifact root (the consumer runs in WORK_DIR, where an instrumented
#           build writes its coverage file).
#
# In a sanitizer build a report must fail either expectation, though a
# recovering UBSan prints "runtime error: ..." and exits 0. Two independent
# guards: the consumer runs with halt_on_error=1 appended to the caller's
# UBSAN_OPTIONS and ASAN_OPTIONS (the last value wins), so a report ends the run
# with a failing status; and the output is searched for either report's text.
# ==============================================================================

cmake_minimum_required(VERSION 3.24)

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")
set(_sanitizer_env "")
foreach (_var UBSAN_OPTIONS ASAN_OPTIONS)
  set(_value "halt_on_error=1")
  if (DEFINED ENV{${_var}} AND NOT "$ENV{${_var}}" STREQUAL "")
    set(_value "$ENV{${_var}}:halt_on_error=1")
  endif ()
  list(APPEND _sanitizer_env "${_var}=${_value}")
endforeach ()

execute_process(
  COMMAND "${CMAKE_COMMAND}" -E env ${_sanitizer_env} "${CONSUMER}" "${WORK_DIR}/out" "${PROFILER}"
  WORKING_DIRECTORY "${WORK_DIR}"
  RESULT_VARIABLE _rc
  OUTPUT_VARIABLE _out
  ERROR_VARIABLE _out
)
file(GLOB _left_behind "${WORK_DIR}/out/*")
file(REMOVE_RECURSE "${WORK_DIR}")
message(STATUS "exit status: ${_rc}\n${_out}")

set(_problems "")
if (_out MATCHES "Sanitizer" OR _out MATCHES "runtime error:")
  string(APPEND _problems " sanitizer report in the output;")
endif ()

if (EXPECT STREQUAL "match")
  if (NOT _rc EQUAL 0)
    string(APPEND _problems " expected exit 0;")
  endif ()
  if (PROFILER STREQUAL "" OR NOT _out MATCHES "consumer: constructed profiler '${PROFILER}'")
    string(APPEND _problems " the requested profiler '${PROFILER}' was not constructed;")
  endif ()
elseif (EXPECT STREQUAL "mismatch")
  if (NOT _rc EQUAL 3)
    string(APPEND _problems " expected the mismatch exit status 3;")
  endif ()
  if (NOT _out MATCHES
      "\\[bench\\] ABI mismatch: .*sizeof\\(PerfConfig\\): benchmark [0-9]+, library [0-9]+"
  )
    string(APPEND _problems " no ABI mismatch message naming both PerfConfig sizes;")
  endif ()
  if (_out MATCHES "constructed profiler")
    string(APPEND _problems " a profiler was constructed from a mismatched PerfConfig;")
  endif ()
  if (_left_behind)
    string(APPEND _problems " an artifact was created: ${_left_behind};")
  endif ()
else ()
  message(FATAL_ERROR "EXPECT must be match or mismatch")
endif ()

if (NOT _problems STREQUAL "")
  message(FATAL_ERROR "AbiConsumer (${EXPECT}):${_problems}")
endif ()
