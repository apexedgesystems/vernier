# ==============================================================================
# AbiConsumerDriver_test.cmake - Checks how AbiConsumer_test.cmake reads a
# consumer's run
#
# Run with: cmake -DDRIVER=<AbiConsumer_test.cmake> -DWORK_DIR=<dir>
#                 -P AbiConsumerDriver_test.cmake
#
# Needs no sanitizer and no consumer build: each stand-in consumer is a shell
# script written here, given the artifact root and the requested profiler as
# the driver gives them. The driver has to fail a match run whose output
# carries a sanitizer report (what a recovering UBSan prints, with exit 0), or
# that constructed another profiler than the one requested (the unprofiled
# fallback of a refused request); and a mismatch run that left a folder in its
# artifact root. A clean match, and a mismatch that left only a plain file,
# have to pass. This covers the driver's reading of the run only; that
# halt_on_error reaches a real sanitizer runtime is outside a plain build.
# ==============================================================================

cmake_minimum_required(VERSION 3.24)

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")

set(_mismatch_line "echo '[bench] ABI mismatch: stand-in (sizeof(PerfConfig): benchmark 272, \
library 240)' >&2\nexit 3\n"
)

# Runs the driver on a stand-in whose body is _body; a failing run must name
# _failure in the driver's output.
function (run_driver _name _expect _body _expect_pass _failure)
  # Written without the execute bit, then copied with it.
  file(WRITE "${WORK_DIR}/plain/${_name}.sh" "#!/bin/sh\n${_body}")
  file(
    COPY "${WORK_DIR}/plain/${_name}.sh"
    DESTINATION "${WORK_DIR}"
    FILE_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE
  )
  set(_consumer "${WORK_DIR}/${_name}.sh")
  execute_process(
    COMMAND "${CMAKE_COMMAND}" -DCONSUMER=${_consumer} -DPROFILER=stand-in -DEXPECT=${_expect}
            -DWORK_DIR=${WORK_DIR}/${_name}_work -P "${DRIVER}"
    RESULT_VARIABLE _rc
    OUTPUT_VARIABLE _out
    ERROR_VARIABLE _out
  )
  if (_expect_pass AND NOT _rc EQUAL 0)
    message(SEND_ERROR "${_name}: the driver failed a run it should pass:\n${_out}")
  elseif (NOT _expect_pass AND (_rc EQUAL 0 OR NOT _out MATCHES "${_failure}"))
    message(SEND_ERROR "${_name}: the driver did not fail the run for '${_failure}' "
                       "(rc=${_rc}):\n${_out}"
    )
  else ()
    message(STATUS "PASS ${_name}")
  endif ()
endfunction ()

set(_built "echo \"consumer: constructed profiler '$2'\" >&2\nexit 0\n")

run_driver(clean match "${_built}" TRUE "")
run_driver(
  recovering_ubsan
  match
  "echo 'probe.cpp:3:52: runtime error: signed integer overflow: 2147483647 + 1 cannot be represented' >&2\n${_built}"
  FALSE
  "sanitizer report in the output"
)
run_driver(
  asan_summary match
  "echo 'SUMMARY: AddressSanitizer: heap-use-after-free probe.cpp:3' >&2\n${_built}" FALSE
  "sanitizer report in the output"
)
run_driver(
  refused_profiler match "echo \"consumer: constructed profiler ''\" >&2\nexit 0\n" FALSE
  "the requested profiler 'stand-in' was not constructed"
)
run_driver(stray_file mismatch ": > default.profraw\n${_mismatch_line}" TRUE "")
run_driver(
  artifact_folder mismatch "mkdir \"$1/AbiConsumer.Case.$2\"\n${_mismatch_line}" FALSE
  "an artifact folder was created"
)

file(REMOVE_RECURSE "${WORK_DIR}")
