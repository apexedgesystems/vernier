# ==============================================================================
# CudaLauncher_test.cmake - Script-mode test of the launcher rule of
# CUDA_KEEP_INTERMEDIATES, vernier_cuda_launcher_without_cache()
#
# Run with: cmake -P CudaLauncher_test.cmake
#
# Needs no CUDA toolkit. Each case runs the rule in a child cmake process, so
# that its warning can be read. A launcher's words are written with commas,
# which the command line leaves as they are.
# ==============================================================================

cmake_minimum_required(VERSION 3.24)

if (DEFINED LAUNCHER)
  include("${CMAKE_CURRENT_LIST_DIR}/../Cuda.cmake")
  string(REPLACE "," ";" LAUNCHER "${LAUNCHER}")
  vernier_cuda_launcher_without_cache(LAUNCHER ${LAUNCHER})
  string(REPLACE ";" "," LAUNCHER "${LAUNCHER}")
  message("LEFT=[${LAUNCHER}]")
  return()
endif ()

# expect(<launcher> <text> [<warned>]): the child says <text>, and warns once,
# with <warned> ("'<word>' may"), or not at all when none is given.
function (expect _launcher _text)
  execute_process(
    COMMAND "${CMAKE_COMMAND}" "-DLAUNCHER=${_launcher}" -P "${CMAKE_CURRENT_LIST_FILE}"
    ERROR_VARIABLE _said
  )
  string(FIND "${_said}" "${_text}" _at)
  string(REGEX MATCHALL "'[^']*' may" _warned "${_said}")
  if (_at EQUAL -1 OR NOT "${_warned}" STREQUAL "${ARGN}")
    message(SEND_ERROR "'${_launcher}': expected '${_text}' ${ARGN}, got: ${_said}")
  endif ()
endfunction ()

# A cache that the launcher runs, itself or through env, is taken out.
expect("" "LEFT=[]")
expect("ccache" "LEFT=[]")
expect("/opt/bin/sccache" "LEFT=[]")
expect("/usr/bin/env,ccache" "LEFT=[/usr/bin/env]")
expect("env,CCACHE_DIR=/x,TRACE=1,/usr/bin/ccache" "LEFT=[env,CCACHE_DIR=/x,TRACE=1]")
expect("/opt/cmake,-E,env,CCACHE_DIR=/x,ccache" "LEFT=[/opt/cmake,-E,env,CCACHE_DIR=/x]")
expect("ccache,/opt/bin/trace,-v" "LEFT=[/opt/bin/trace,-v]")

# An assignment, an option or another program whose text ends as a cache's stays.
expect("/usr/bin/env,TRACE=/tmp/ccache" "LEFT=[/usr/bin/env,TRACE=/tmp/ccache]")
expect("/usr/bin/env,TRACE=/tmp/ccache,ccache" "LEFT=[/usr/bin/env,TRACE=/tmp/ccache]")
expect("/opt/bin/myccache" "LEFT=[/opt/bin/myccache]")
expect("/opt/bin/trace,--log=/tmp/ccache" "LEFT=[/opt/bin/trace,--log=/tmp/ccache]")

# Behind another command, or env's own options, the word may be either: the
# launcher stays as given, with one warning.
expect("nice,ccache" "LEFT=[nice,ccache]" "'ccache' may")
expect("/opt/bin/trace,-l,/tmp/ccache" "LEFT=[/opt/bin/trace,-l,/tmp/ccache]" "'/tmp/ccache' may")
expect("/usr/bin/env,-u,TRACE,ccache" "LEFT=[/usr/bin/env,-u,TRACE,ccache]" "'ccache' may")
expect("sccache,nice,ccache,sccache" "LEFT=[sccache,nice,ccache,sccache]" "'ccache' may")
