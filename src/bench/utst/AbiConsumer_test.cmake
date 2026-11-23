# ==============================================================================
# AbiConsumer_test.cmake - Runs one AbiConsumer build and checks how it ends
#
# Run with: cmake -DCONSUMER=<exe> -DPROFILER=<name> -DEXPECT=match|mismatch
#                 -DWORK_DIR=<dir> -P AbiConsumer_test.cmake
#
# The consumer requests the profiler PROFILER names, with WORK_DIR as its
# artifact root.
#
# match:    exit 0 and that profiler was constructed (not the unprofiled one
#           a refused request falls back to).
# mismatch: the layout message naming both PerfConfig sizes, the mismatch exit
#           status, no profiler constructed and no folder made in WORK_DIR. A
#           plain file there is not a profiler's: an instrumented consumer
#           opens its coverage file in its working directory at start-up.
#
# In a sanitizer build a report must fail either expectation, and a recovering
# UBSan prints "runtime error: ..." and still exits 0. Two independent guards:
# the consumer runs with halt_on_error=1 appended to the caller's UBSAN_OPTIONS
# and ASAN_OPTIONS (appended, because the last value wins), so a report ends the
# run with a failing status; and the output is searched for the report text of
# either form.
# ==============================================================================

cmake_minimum_required(VERSION 3.24)

if (NOT DEFINED PROFILER OR PROFILER STREQUAL "")
  message(FATAL_ERROR "PROFILER must name the profiler the consumer requests")
endif ()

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
  COMMAND "${CMAKE_COMMAND}" -E env ${_sanitizer_env} "${CONSUMER}" "${WORK_DIR}" "${PROFILER}"
  WORKING_DIRECTORY "${WORK_DIR}"
  RESULT_VARIABLE _rc
  OUTPUT_VARIABLE _out
  ERROR_VARIABLE _out
)
file(
  GLOB _entries
  LIST_DIRECTORIES true
  "${WORK_DIR}/*"
)
set(_left_behind "")
foreach (_entry IN LISTS _entries)
  if (IS_DIRECTORY "${_entry}")
    list(APPEND _left_behind "${_entry}")
  endif ()
endforeach ()
file(REMOVE_RECURSE "${WORK_DIR}")
message(STATUS "exit status: ${_rc}\n${_out}")

set(_problems "")
string(FIND "${_out}" "constructed profiler" _constructed)
string(FIND "${_out}" "consumer: constructed profiler '${PROFILER}'" _requested_built)
if (_out MATCHES "Sanitizer" OR _out MATCHES "runtime error:")
  string(APPEND _problems " sanitizer report in the output;")
endif ()

if (EXPECT STREQUAL "match")
  if (NOT _rc EQUAL 0)
    string(APPEND _problems " expected exit 0;")
  endif ()
  if (_requested_built EQUAL -1)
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
  if (NOT _constructed EQUAL -1)
    string(APPEND _problems " a profiler was constructed from a mismatched PerfConfig;")
  endif ()
  if (_left_behind)
    string(APPEND _problems " an artifact folder was created: ${_left_behind};")
  endif ()
else ()
  message(FATAL_ERROR "EXPECT must be match or mismatch")
endif ()

if (NOT _problems STREQUAL "")
  message(FATAL_ERROR "AbiConsumer (${EXPECT}):${_problems}")
endif ()
