# ==============================================================================
# AbiConsumerDriver_test.cmake - Checks how AbiConsumer_test.cmake reads a run
#
# Run with: cmake -DDRIVER=<AbiConsumer_test.cmake> -DWORK_DIR=<dir>
#                 -P AbiConsumerDriver_test.cmake
#
# Each stand-in consumer is a shell script written here. The driver has to pass
# a clean match and a mismatch that writes only where it runs, and fail each
# other run naming its problems: a sanitizer report, also with exit 0 (a
# recovering UBSan); a match that builds nothing and exits 1, the unprofiled
# fallback, or names no profiler; a mismatch that leaves an artifact, or exits 0
# without the layout message after building one. halt_on_error is not run here.
# ==============================================================================

cmake_minimum_required(VERSION 3.24)

file(REMOVE_RECURSE "${WORK_DIR}")

# The driver runs the stand-in with body _body for PROFILER _profiler; a run
# with a _failure has to fail naming it, one without has to pass.
function (run_driver _name _expect _profiler _body _failure)
  # Written without the execute bit, then copied with it.
  file(WRITE "${WORK_DIR}/plain/${_name}.sh" "#!/bin/sh\n${_body}")
  file(
    COPY "${WORK_DIR}/plain/${_name}.sh"
    DESTINATION "${WORK_DIR}"
    FILE_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE
  )
  execute_process(
    COMMAND "${CMAKE_COMMAND}" -DCONSUMER=${WORK_DIR}/${_name}.sh -DPROFILER=${_profiler}
            -DEXPECT=${_expect} -DWORK_DIR=${WORK_DIR}/${_name}_work -P "${DRIVER}"
    RESULT_VARIABLE _rc
    OUTPUT_VARIABLE _out
    ERROR_VARIABLE _out
  )
  string(REGEX REPLACE "[ \n]+" " " _out "${_out}") # the driver's message unwrapped
  if ((_failure STREQUAL "" AND NOT _rc EQUAL 0)
      OR (NOT _failure STREQUAL "" AND (_rc EQUAL 0 OR NOT _out MATCHES "${_failure}"))
  )
    message(SEND_ERROR "${_name}: expected '${_failure}' (none: a pass), rc=${_rc}:\n${_out}")
  else ()
    message(STATUS "PASS ${_name}")
  endif ()
endfunction ()

set(_built "echo \"consumer: constructed profiler '$2'\" >&2\nexit 0\n")
set(_refused "echo '[bench] ABI mismatch: sizeof(PerfConfig): benchmark 9, library 8' >&2\nexit 3")
set(_not_built "was not constructed")
run_driver(clean match stand-in "${_built}" "")
run_driver(ubsan match stand-in "echo 'runtime error: x' >&2\n${_built}" "sanitizer report")
run_driver(asan match stand-in "echo 'AddressSanitizer: x' >&2\n${_built}" "sanitizer report")
run_driver(silent match stand-in "exit 1" "exit 0;.*${_not_built}")
run_driver(fallback match stand-in "echo \"consumer: constructed profiler ''\" >&2" "${_not_built}")
run_driver(unnamed match "" "${_built}" "${_not_built}")
run_driver(coverage_file mismatch stand-in ": > default.profraw\n${_refused}" "")
run_driver(artifact mismatch stand-in "mkdir -p \"$1/AbiConsumer.Case\"\n${_refused}" "an artifact")
run_driver(wrong_end mismatch stand-in "${_built}" "status 3;.*message.*constructed from")

file(REMOVE_RECURSE "${WORK_DIR}")
