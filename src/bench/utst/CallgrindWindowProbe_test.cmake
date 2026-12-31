# ==============================================================================
# CallgrindWindowProbe_test.cmake - Runs CallgrindWindowProbe under callgrind
# and checks which of its phases the profile holds
#
# Run with: cmake -DPROBE=<exe> -DREADER=<exe> -DCASE=<case> -DWORK_DIR=<dir>
#                 [-DPROBE_SANITIZER=asan|tsan|ubsan]
#                 -P CallgrindWindowProbe_test.cmake
#
# PROBE_SANITIZER is the build's sanitizer setting (-DSANITIZER), with which
# the probe was compiled. READER is ValgrindReaderAssertionCli, which reads
# valgrind's text for an assertion of its reader before the probe started,
# with the evidence every check asks of it (ValgrindReaderAssertion.hpp).
# libbench switches the window with callgrind's client requests where it was
# built with them; the probe's ClientRequests test prints which, and the two
# cases that need the requests skip without them. Where nothing can switch it,
# as libbench has no requests and PATH no callgrind_control, a hint case expects
# the fallback: the profile of the whole process, and a run that says why.
#
# hint:   run the probe without valgrind, then under the valgrind command the
#         callgrind backend printed, and expect the profile to hold the
#         measured windows and nothing that ran before, between or after them:
#         the work after the window that ended by an exception neither.
# hintvgdboff: the hint case with valgrind's gdbserver off
#         (VALGRIND_OPTS=--vgdb=no): the same profile.
# hintinstratstart: the hint case with the printed command's
#         --instr-atstart=no left out, so callgrind counts from the start:
#         the same profile.
# hintnocontrol: the hint case with no callgrind_control on PATH (PATH holds
#         valgrind's own programs alone): the same profile.
# norequestshint, norequestshintinstratstart, norequestshintnocontrol: those
#         cases of a probe that has no client requests, whose window
#         callgrind_control switches: the same profile, but without
#         --instr-atstart=no also the work before the first window, which
#         nothing drops, and without callgrind_control the fallback. A probe
#         that has the requests fails.
# runner: run the probe the way `bench run --profile callgrind` does: the whole
#         process under callgrind, with VERNIER_EXTERNAL_WRAP and
#         VERNIER_EXTERNAL_WRAP_DIR set as tools/rust/src/bench/runner.rs sets
#         them. Expect all three phases: the backend must leave a recording of
#         the whole process alone.
# analyze: the runner case with --profile-analyze and a stand-in
#         callgrind_annotate first on PATH. The profile is complete only when
#         valgrind exits, so the benchmark must not annotate it itself (bench
#         run does, after the exit): the stand-in must never run.
#
# Prints "SKIPPED: <reason>", the tests' skip expression, in five cases only,
# each with valgrind's own words where it has them: the probe is built with the
# address sanitizer (PROBE_SANITIZER=asan); valgrind is not installed; the
# case needs the client requests and the probe says libbench has none; valgrind
# stopped reading debug information before the probe ran (its reader gave up,
# or failed an assertion before the probe started, as READER reads it); or
# valgrind ran the probe without reading its symbols, so the profile names none
# of the probe's functions and valgrind warned about the probe's debug
# information. Anything else that keeps the
# probe's tests from starting under valgrind fails with the run's output: a
# failed launch, a signal, an early exit, no output. So does a profile that
# names none of the probe's functions without that warning, and a profile
# without a valid instruction total: its "totals:" line missing, zero, or
# anything but a whole number.
# ==============================================================================

cmake_minimum_required(VERSION 3.24)

if (NOT CASE MATCHES "^((norequests)?hint(instratstart|nocontrol)?|hintvgdboff|runner|analyze)$")
  message(FATAL_ERROR "CASE must be one of the cases described above, not '${CASE}'")
endif ()

set(_probe_args
    --profile
    callgrind
    --gtest_filter=CallgrindWindow.Phases
    --cycles
    2
    --repeats
    1
)

# A probe built with the address sanitizer has no window to check: under
# callgrind it ran outside valgrind, or valgrind could not read it. Builds with
# the thread or the undefined-behaviour sanitizer run both cases.
if (PROBE_SANITIZER STREQUAL "asan")
  message(STATUS "SKIPPED: the probe is built with the address sanitizer (SANITIZER=asan), "
                 "which ran it outside valgrind (clang) or stopped valgrind reading it (GCC)"
  )
  return()
endif ()

# From PATH alone, as the runs take valgrind and the backend callgrind_control.
set(_from_path NO_DEFAULT_PATH PATHS ENV PATH)
find_program(_valgrind valgrind ${_from_path})
if (NOT _valgrind)
  message(STATUS "SKIPPED: valgrind is not installed")
  return()
endif ()

# A libbench built without the client requests switches the window with
# callgrind_control, which needs valgrind's gdbserver, the wrap's
# --instr-atstart=no and itself on PATH: the backend says so as a caveat. The
# probe prints which libbench it runs with.
if (CASE MATCHES "hint")
  execute_process(
    COMMAND "${PROBE}" --gtest_filter=CallgrindWindow.ClientRequests
    OUTPUT_VARIABLE _requests
    ERROR_VARIABLE _requests
  )
  if (_requests MATCHES "callgrind client requests: compiled out")
    set(_no_requests TRUE)
  elseif (NOT _requests MATCHES "callgrind client requests: built in")
    message(FATAL_ERROR "the probe did not say whether libbench has callgrind's client "
                        "requests:\n${_requests}"
    )
  elseif (CASE MATCHES "^norequests")
    message(FATAL_ERROR "the case ${CASE} takes a probe without callgrind's client requests, "
                        "and ${PROBE} has them"
    )
  endif ()
  if (_no_requests AND CASE MATCHES "^hint(vgdboff|instratstart)$")
    message(STATUS "SKIPPED: this libbench was built without callgrind's client requests and "
                   "switches the window with callgrind_control"
    )
    return()
  endif ()
endif ()

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")
# The runs go through env, which runs the command in its own place, so how the
# command ended reaches execute_process as it is: a signal by its name. (cmake
# -E env reports a child's signal as exit status 1 and a line of its own.)
set(_clean_env -u VERNIER_EXTERNAL_WRAP -u VERNIER_EXTERNAL_WRAP_DIR)

if (CASE MATCHES "hint")
  set(_env ${_clean_env})
  find_program(_control callgrind_control ${_from_path})
  if (CASE STREQUAL "hintvgdboff")
    list(APPEND _env VALGRIND_OPTS=--vgdb=no)
  elseif (CASE MATCHES "nocontrol$")
    # valgrind and the files beside it named valgrind* (a distribution's
    # valgrind may be a script that runs valgrind.bin beside it), and nothing
    # else: callgrind_control is not among them.
    get_filename_component(_valgrind_dir "${_valgrind}" DIRECTORY)
    file(GLOB _valgrind_files "${_valgrind_dir}/valgrind*")
    file(MAKE_DIRECTORY "${WORK_DIR}/valgrind-only")
    foreach (_file IN LISTS _valgrind_files)
      get_filename_component(_name "${_file}" NAME)
      file(CREATE_LINK "${_file}" "${WORK_DIR}/valgrind-only/${_name}" SYMBOLIC)
    endforeach ()
    list(APPEND _env "PATH=${WORK_DIR}/valgrind-only")
    set(_control "")
  endif ()
  # The plain run prints the command on one line of its readiness report,
  # taken here from "valgrind" up to "<this-binary>":
  #   Wrap it: valgrind --tool=callgrind ... --callgrind-out-file=<file> <this-binary> [...]
  execute_process(
    COMMAND env ${_env} "${PROBE}" ${_probe_args}
    WORKING_DIRECTORY "${WORK_DIR}"
    OUTPUT_VARIABLE _plain
    ERROR_VARIABLE _plain
  )
  string(FIND "${_plain}" "valgrind --tool=callgrind" _from)
  string(FIND "${_plain}" "<this-binary>" _to)
  if (_from EQUAL -1 OR _to LESS _from)
    message(FATAL_ERROR "the backend printed no valgrind command:\n${_plain}")
  endif ()
  math(EXPR _length "${_to} - ${_from}")
  string(SUBSTRING "${_plain}" ${_from} ${_length} _hint)
  separate_arguments(_wrap UNIX_COMMAND "${_hint}")
  set(_present workInsideWindow<1u> workInsideWindow<2u> workInsideWindow<3u>)
  set(_absent workBeforeWindow workBetweenWindows workAfterWindow)
  if (_no_requests AND NOT _control)
    set(_fallback TRUE)
    list(APPEND _present ${_absent})
    set(_absent "")
  elseif (CASE MATCHES "instratstart$")
    list(FIND _wrap --instr-atstart=no _at)
    if (_at EQUAL -1)
      message(FATAL_ERROR "the printed command has no --instr-atstart=no to leave out: ${_wrap}")
    endif ()
    list(REMOVE_ITEM _wrap --instr-atstart=no)
    if (_no_requests)
      list(APPEND _present workBeforeWindow)
      list(REMOVE_ITEM _absent workBeforeWindow)
    endif ()
  endif ()
else ()
  set(_wrap_dir "${WORK_DIR}/wrap")
  file(MAKE_DIRECTORY "${_wrap_dir}")
  set(_wrap valgrind --tool=callgrind --fair-sched=try
            "--callgrind-out-file=${_wrap_dir}/callgrind.out"
  )
  set(_env VERNIER_EXTERNAL_WRAP=callgrind "VERNIER_EXTERNAL_WRAP_DIR=${_wrap_dir}")
  set(_present workBeforeWindow workInsideWindow workAfterWindow)
  set(_absent "")
  if (CASE STREQUAL "analyze")
    file(WRITE "${WORK_DIR}/stage/callgrind_annotate"
         "#!/bin/sh\necho \"callgrind_annotate $*\" >> '${WORK_DIR}/annotate.log'\n"
    )
    file(
      COPY "${WORK_DIR}/stage/callgrind_annotate"
      DESTINATION "${WORK_DIR}/fakebin"
      FILE_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE
    )
    list(APPEND _env "PATH=${WORK_DIR}/fakebin:$ENV{PATH}")
    list(APPEND _probe_args --profile-analyze)
  endif ()
endif ()

set(_profile "")
foreach (_word IN LISTS _wrap)
  if (_word MATCHES "^--callgrind-out-file=(.+)$")
    set(_profile "${CMAKE_MATCH_1}")
  endif ()
endforeach ()
if (_profile STREQUAL "")
  message(FATAL_ERROR "the wrap command names no --callgrind-out-file: ${_wrap}")
endif ()
if (NOT IS_ABSOLUTE "${_profile}")
  set(_profile "${WORK_DIR}/${_profile}")
endif ()

message(STATUS "running: ${_env} ${_wrap} ${PROBE} ${_probe_args}")
execute_process(
  COMMAND env ${_env} ${_wrap} "${PROBE}" ${_probe_args}
  WORKING_DIRECTORY "${WORK_DIR}"
  RESULT_VARIABLE _rc
  OUTPUT_VARIABLE _out
  ERROR_VARIABLE _out
)
if (_rc MATCHES "^[0-9]+$")
  set(_ended exit)
  message(STATUS "exit status: ${_rc}\n${_out}")
else ()
  set(_ended signal)
  message(STATUS "killed: ${_rc}\n${_out}")
endif ()

# GoogleTest's banner says the probe reached its tests under valgrind.
# Without it, the one reason that skips is valgrind's own: its debug
# information reader gave up on a file, or failed an assertion, before the
# program ran. Any other way of not getting there is the probe's or the wrap's
# failure.
string(FIND "${_out}" "[==========]" _started)
if (_started EQUAL -1)
  # The skip quotes valgrind's lines as it printed them, so what it rests on is
  # valgrind's text, not this script's.
  string(
    REGEX
      MATCH
      "[^\n]*Valgrind: debuginfo reader: [^\n]*\n[^\n]*Valgrind: I can't recover\\.  Giving up\\.[^\n]*"
      _gave_up
      "${_out}"
  )
  if (_gave_up STREQUAL "")
    # The other way valgrind stops: an assertion failing in its debug
    # information reader, taken only with the evidence that it stopped valgrind
    # before the probe started. valgrind and the probe share one stream here.
    if (NOT EXISTS "${READER}")
      message(FATAL_ERROR "CallgrindWindowProbe (${CASE}): READER is not a program: '${READER}'")
    endif ()
    file(WRITE "${WORK_DIR}/run.txt" "${_out}")
    execute_process(
      COMMAND "${READER}" ${_ended} - "${WORK_DIR}/run.txt"
      OUTPUT_VARIABLE _gave_up
      OUTPUT_STRIP_TRAILING_WHITESPACE
    )
  endif ()
  if (NOT _gave_up STREQUAL "")
    execute_process(
      COMMAND "${_valgrind}" --version
      OUTPUT_VARIABLE _version
      OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    message(STATUS "SKIPPED: ${_version} stopped reading debug information before the "
                   "probe ran. It printed:\n${_gave_up}"
    )
    return()
  endif ()
  string(REGEX MATCH "Process terminating with default action of signal [0-9]+ \\([A-Z]+\\)"
               _signal "${_out}"
  )
  if (NOT _signal STREQUAL "")
    set(_how "${_signal}")
  elseif (_ended STREQUAL "signal")
    set(_how "killed: ${_rc}")
  elseif (_out STREQUAL "")
    set(_how "no output at all, exit status ${_rc}")
  else ()
    set(_how "exit status ${_rc}")
  endif ()
  message(FATAL_ERROR "CallgrindWindowProbe (${CASE}): the probe's tests did not start "
                      "under valgrind (${_how}); the run's output is printed above"
  )
endif ()

set(_problems "")
if (NOT _rc EQUAL 0)
  string(APPEND _problems " expected exit 0;")
endif ()
if (CASE STREQUAL "analyze" AND EXISTS "${WORK_DIR}/annotate.log")
  file(READ "${WORK_DIR}/annotate.log" _annotated)
  string(APPEND _problems " the benchmark ran callgrind_annotate before valgrind wrote the"
         " profile: ${_annotated};"
  )
endif ()
if (_fallback AND NOT _out MATCHES "callgrind_control is not on PATH")
  string(APPEND _problems " the run does not say that callgrind_control is not on PATH;")
endif ()
if (NOT EXISTS "${_profile}")
  message(FATAL_ERROR "CallgrindWindowProbe (${CASE}): no profile at ${_profile};${_problems}")
endif ()

file(READ "${_profile}" _data)

# The profile's instruction total, its "totals:" line, must be a positive whole
# number: a profile that counted nothing, or that holds no count this script
# can read, fails whatever function names it holds.
set(_totals "")
string(REGEX MATCH "\ntotals: ([^\n]*)" _totals_line "${_data}")
if (NOT _totals_line STREQUAL "")
  set(_totals "${CMAKE_MATCH_1}")
endif ()
if (NOT _totals MATCHES "^[0-9]+$" OR _totals EQUAL 0)
  string(APPEND _problems " the profile holds no valid instruction total (totals: '${_totals}');")
endif ()

# Whether the profile names any function of the probe: its three phases and
# the test body GoogleTest generates. Where valgrind could not read the
# probe's symbols, the probe's code is recorded under addresses, the phase
# checks below cannot tell a right window from a wrong one, and valgrind says
# so in its own output: skip with that reason. Without the warning, a profile
# that names none of them is a window that missed the probe, and fails.
set(_named "")
foreach (_function workBeforeWindow workInsideWindow workAfterWindow CallgrindWindow_Phases_Test)
  string(FIND "${_data}" "${_function}" _at)
  if (NOT _at EQUAL -1)
    list(APPEND _named ${_function})
  endif ()
endforeach ()
if (_named STREQUAL ""
    AND _problems STREQUAL ""
    AND _totals GREATER 0
)
  get_filename_component(_probe_name "${PROBE}" NAME)
  string(REPLACE "." "\\." _probe_name "${_probe_name}")
  string(REGEX MATCH "When reading debug info from [^\n]*/${_probe_name}:\n[^\n]*-- ([^\n]*)"
               _warning "${_out}"
  )
  if (NOT _warning STREQUAL "")
    set(_reason "${CMAKE_MATCH_1}")
    execute_process(
      COMMAND "${_valgrind}" --version
      OUTPUT_VARIABLE _version
      OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    message(STATUS "SKIPPED: ${_version} could not read the probe's debug information "
                   "(${_reason}), so the profile names none of its functions"
    )
    return()
  endif ()
  string(APPEND _problems " the profile names none of the probe's functions, and"
         " valgrind reported no trouble reading the probe's debug information;"
  )
endif ()

foreach (_phase IN LISTS _present)
  string(FIND "${_data}" "${_phase}" _at)
  if (_at EQUAL -1)
    string(APPEND _problems " ${_phase} is missing from the profile;")
  endif ()
endforeach ()
foreach (_phase IN LISTS _absent)
  string(FIND "${_data}" "${_phase}" _at)
  if (NOT _at EQUAL -1)
    string(APPEND _problems " ${_phase} ran outside the measured window and is in the profile;")
  endif ()
endforeach ()

if (NOT _problems STREQUAL "")
  message(FATAL_ERROR "CallgrindWindowProbe (${CASE}), ${_profile} totals ${_totals}:${_problems}")
endif ()
message(STATUS "profile ${_profile}: totals ${_totals}, ${_present} recorded")
