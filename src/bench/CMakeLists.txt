# ==============================================================================
# Module: bench
#
# Performance benchmarking framework for CPU and GPU workloads.
# Provides profiler integrations, harness infrastructure, and statistics.
#
# Libraries:
#   bench       - CPU profilers and registry (perf, gperftools, callgrind,
#                 bpftrace, RAPL, massif, memcheck, off-cpu, heaptrack,
#                 jemalloc, rocprof) plus shared dispatch/env infrastructure.
#   bench_cuda  - GPU harness, NVTX, Nsight, Compute Sanitizer, CUPTI.
# ==============================================================================

include(vernier/All)
vernier_module(bench)

# ------------------------------------------------------------------------------
# Sources
# ------------------------------------------------------------------------------

set(CPP_SOURCES
    "${SRC_DIR}/PerfAbi.cpp"
    "${SRC_DIR}/HelgrindRequests.cpp"
    "${SRC_DIR}/ProfilerRegistry.cpp"
    "${SRC_DIR}/ProfilerReadiness.cpp"
    "${SRC_DIR}/ProfilerPerf.cpp"
    "${SRC_DIR}/ProfilerGperf.cpp"
    "${SRC_DIR}/ProfilerBpftrace.cpp"
    "${SRC_DIR}/ProfilerRAPL.cpp"
    "${SRC_DIR}/ProfilerCallgrind.cpp"
    "${SRC_DIR}/CallgrindRequests.cpp"
    "${SRC_DIR}/ProfilerMassif.cpp"
    "${SRC_DIR}/ProfilerMemcheck.cpp"
    "${SRC_DIR}/ProfilerHelgrind.cpp"
    "${SRC_DIR}/ValgrindTool.cpp"
    "${SRC_DIR}/ProfilerOffCpu.cpp"
    "${SRC_DIR}/ProfilerRocprof.cpp"
    "${SRC_DIR}/ProfilerNsightChecks.cpp"
    "${SRC_DIR}/ProfilerComputeSanitizerChecks.cpp"
    "${SRC_DIR}/ProfilerHeaptrack.cpp"
    "${SRC_DIR}/ProfilerJemalloc.cpp"
)

set(CUDA_SOURCES
    "${SRC_DIR}/PerfGpuAbi.cu" "${SRC_DIR}/PerfGpuHarness.cu" "${SRC_DIR}/ProfilerNsight.cu"
    "${SRC_DIR}/ProfilerComputeSanitizer.cu" "${SRC_DIR}/CuptiCollector.cu"
)

# ------------------------------------------------------------------------------
# Shared-library ABI
# ------------------------------------------------------------------------------
# bench and bench_cuda exchange PerfConfig, Stats and PerfGpuConfig objects
# with header code compiled into the benchmark, and bench_cuda embeds Stats in
# the results it returns. The two therefore carry one object layout and one
# SONAME number, stated here once so the GPU library cannot drift from the
# core one. Raise it whenever that layout changes, an exported signature does,
# or Profiler's virtual functions do (the libraries build the profilers that
# benchmark code calls through); the loader then refuses a benchmark built
# against the previous number instead of binding it to incompatible code.
# While no release has shipped this number, BENCH_ABI_VERSION alone moves
# (PerfAbi.hpp): every library built under it runs that check.
# ------------------------------------------------------------------------------

set(BENCH_ABI_SOVERSION 2)

# ------------------------------------------------------------------------------
# Library
# ------------------------------------------------------------------------------

# The jemalloc backend looks jemalloc's mallctl up at run time (dlsym), which
# C libraries before glibc 2.34 keep in libdl: a private dependency.
vernier_add_library(
  NAME
  ${LIB_NAME}
  TYPE
  SHARED
  INC
  "${INC_DIR}"
  SRC
  ${CPP_SOURCES}
  DEPS_PRIVATE
  ${CMAKE_DL_LIBS}
  REQUIRES
  POSIX
  ABI_VERSION
  ${BENCH_ABI_SOVERSION}
)

# GoogleTest is part of the benchmark API: Perf.hpp includes gtest/gtest.h and
# PERF_MAIN() runs the GoogleTest cases. The requirement is for consumers only;
# the library does not use it. The build tree links the fetched GTest::gtest.
# An install names the GTest::gtest that the package's find_dependency(GTest)
# provides; written through TARGET_NAME_IF_EXISTS, the name reaches the export
# unresolved and is resolved in the consumer. A plain name would be resolved
# here, to the fetched target that is not installed, and install(EXPORT) would
# reject it.
target_link_libraries(
  ${LIB_NAME}
  INTERFACE $<BUILD_INTERFACE:GTest::gtest>
            $<INSTALL_INTERFACE:$<TARGET_NAME_IF_EXISTS:GTest::gtest>>
)

# gperftools (optional): the CPU profiler is built in whenever its library and
# its header are installed (the library alone, without the development
# package, does not build it).
find_library(GPERF_PROFILER_LIB NAMES profiler)
find_path(GPERF_PROFILER_INCLUDE_DIR gperftools/profiler.h)
set(_gperf_cpu 0)
if (GPERF_PROFILER_LIB AND GPERF_PROFILER_INCLUDE_DIR)
  set(_gperf_cpu 1)
  target_link_libraries(${LIB_NAME} PRIVATE ${GPERF_PROFILER_LIB})
  target_include_directories(${LIB_NAME} PRIVATE "${GPERF_PROFILER_INCLUDE_DIR}")
endif ()

# tcmalloc swaps the process allocator, so it links only on request (see
# VERNIER_LINK_TCMALLOC); the heap profiler is built in with it where its
# header is installed.
set(_gperf_heap 0)
if (VERNIER_LINK_TCMALLOC)
  find_library(GPERF_TCMALLOC_LIB NAMES tcmalloc)
  if (NOT GPERF_TCMALLOC_LIB)
    message(FATAL_ERROR "VERNIER_LINK_TCMALLOC=ON but libtcmalloc was not found")
  endif ()
  target_link_libraries(${LIB_NAME} PRIVATE ${GPERF_TCMALLOC_LIB})
  target_compile_definitions(${LIB_NAME} PUBLIC VERNIER_HAS_TCMALLOC=1)
  find_path(GPERF_HEAP_PROFILER_INCLUDE_DIR gperftools/heap-profiler.h)
  if (GPERF_HEAP_PROFILER_INCLUDE_DIR)
    set(_gperf_heap 1)
    target_include_directories(${LIB_NAME} PRIVATE "${GPERF_HEAP_PROFILER_INCLUDE_DIR}")
  endif ()
endif ()

# valgrind's client requests, as VERNIER_USE_VALGRIND_REQUESTS asks for them.
# They need three of valgrind's headers, from one directory, that make all five
# for the target. Each configure tries that again, as headers come and go, in
# every configuration, with its flags and with what this directory inherited.
# NVALGRIND, valgrind's own macro, compiles the requests out: a project may
# define it, and valgrind.h does for a platform it lacks. With ON the build has
# them or stops: here where the headers cannot make them for the target, in the
# compile where NVALGRIND reaches a request source (ValgrindRequests.hpp). The
# library, its tests and the builds nested in them all go by
# BENCH_HAS_VALGRIND_REQUESTS: 1 or 0, or an expression where configurations
# differ.
set(BENCH_HAS_VALGRIND_REQUESTS 0)
if (NOT VERNIER_USE_VALGRIND_REQUESTS STREQUAL "OFF")
  find_path(VALGRIND_INCLUDE_DIR valgrind/callgrind.h NO_CACHE)
  set(_why "")
  foreach (_header callgrind.h valgrind.h helgrind.h)
    if (NOT EXISTS "${VALGRIND_INCLUDE_DIR}/valgrind/${_header}")
      string(APPEND _why "valgrind/${_header} was not found "
             "(VALGRIND_INCLUDE_DIR=${VALGRIND_INCLUDE_DIR}). Install valgrind "
             "(apt install valgrind)"
      )
      break()
    endif ()
  endforeach ()

  get_property(_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
  if (_multi_config)
    set(_configs ${CMAKE_CONFIGURATION_TYPES})
  elseif (CMAKE_BUILD_TYPE)
    set(_configs ${CMAKE_BUILD_TYPE})
  else ()
    set(_configs None) # like no build type, it has no flags of its own
  endif ()
  set(_without ${_configs})
  # By path, as another valgrind/ may come before this one in the include path.
  set(_headers VERNIER_CALLGRIND_H="${VALGRIND_INCLUDE_DIR}/valgrind/callgrind.h"
               VERNIER_HELGRIND_H="${VALGRIND_INCLUDE_DIR}/valgrind/helgrind.h"
  )
  if (NOT _why)
    # What was inherited may hold generator expressions, so a target carries it
    # to the check, but for an entry that names a target, whatever it sets: the
    # check is a project of its own.
    add_library(bench_inherited INTERFACE IMPORTED)
    foreach (_property INCLUDE_DIRECTORIES COMPILE_DEFINITIONS COMPILE_OPTIONS)
      get_directory_property(_inherited ${_property})
      set(_kept "")
      set(_entry "")
      foreach (_part IN LISTS _inherited)
        string(REPLACE ";" "\\;" _part "${_part}")
        list(APPEND _entry "${_part}")
        string(GENEX_STRIP "${_entry}" _unclosed)
        if (_unclosed MATCHES "\\$<") # an expression that holds a list goes on
          continue()
        elseif (NOT _entry MATCHES "<TARGET_")
          list(APPEND _kept "${_entry}")
        endif ()
        set(_entry "")
      endforeach ()
      if (_property STREQUAL "INCLUDE_DIRECTORIES") # a target refuses one that is not there yet
        set(CMAKE_REQUIRED_INCLUDES "${_kept}")
      else ()
        set_target_properties(bench_inherited PROPERTIES INTERFACE_${_property} "${_kept}")
      endif ()
    endforeach ()
    target_compile_definitions(
      bench_inherited INTERFACE ${_headers} VERNIER_VALGRIND_REQUESTS
                                VERNIER_VALGRIND_REQUESTS_REQUIRED
    )
    set(CMAKE_REQUIRED_LIBRARIES bench_inherited)
    # AUTO goes by an NVALGRIND given to the check. ON leaves it to the compile,
    # as a project may undefine it for libbench after the fetch.
    set(_undefine "")
    set(_remedy "Leave it undefined, or install")
    if (VERNIER_USE_VALGRIND_REQUESTS STREQUAL "ON")
      set(_undefine "#undef NVALGRIND")
      set(_remedy "Install")
    endif ()
    set(_target_type "${CMAKE_TRY_COMPILE_TARGET_TYPE}")
    set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY) # inherited options may not link
    include(CheckCXXSourceCompiles)
    foreach (CMAKE_TRY_COMPILE_CONFIGURATION IN LISTS _configs)
      unset(VALGRIND_REQUEST_COMPILES CACHE)
      # The five requests of CallgrindRequests.cpp and HelgrindRequests.cpp.
      check_cxx_source_compiles(
        "${_undefine}
         #include \"${CMAKE_CURRENT_SOURCE_DIR}/src/ValgrindRequests.hpp\"
         int main() {
           int flag = 0;
           CALLGRIND_ZERO_STATS;
           CALLGRIND_START_INSTRUMENTATION;
           CALLGRIND_STOP_INSTRUMENTATION;
           VALGRIND_HG_DISABLE_CHECKING(&flag, sizeof flag);
           VALGRIND_HG_ENABLE_CHECKING(&flag, sizeof flag);
         }"
        VALGRIND_REQUEST_COMPILES
      )
      if (VALGRIND_REQUEST_COMPILES)
        list(REMOVE_ITEM _without ${CMAKE_TRY_COMPILE_CONFIGURATION})
      endif ()
    endforeach ()
    set(CMAKE_TRY_COMPILE_TARGET_TYPE "${_target_type}")
    unset(CMAKE_REQUIRED_LIBRARIES)
    unset(CMAKE_REQUIRED_INCLUDES)
    string(APPEND _why "the headers in ${VALGRIND_INCLUDE_DIR} do not make libbench's requests "
           "for this target: one does not compile, or NVALGRIND compiles them out. ${_remedy} "
           "a valgrind that supports the platform (3.25 or newer for RISC-V)"
    )
  endif ()

  set(_in "")
  set(_severity FATAL_ERROR)
  if (NOT _without STREQUAL _configs)
    message(STATUS "valgrind headers found: ${VALGRIND_INCLUDE_DIR}")
    target_compile_definitions(${LIB_NAME} PRIVATE ${_headers})
    set(BENCH_HAS_VALGRIND_REQUESTS 1)
    if (_without)
      # The configurations that have them stay usable, under ON too.
      list(JOIN _without "," _in)
      set(BENCH_HAS_VALGRIND_REQUESTS "$<NOT:$<CONFIG:${_in}>>")
      string(PREPEND _in " in ")
      set(_severity WARNING)
    endif ()
  endif ()
  if (VERNIER_USE_VALGRIND_REQUESTS STREQUAL "ON")
    target_compile_definitions(
      ${LIB_NAME} PRIVATE VERNIER_VALGRIND_REQUESTS VERNIER_VALGRIND_REQUESTS_REQUIRED
    )
    if (_without)
      message(${_severity}
              "VERNIER_USE_VALGRIND_REQUESTS=ON, but${_in} ${_why}, or set the option "
              "to AUTO to build without valgrind's client requests."
      )
    endif ()
  else ()
    target_compile_definitions(
      ${LIB_NAME} PRIVATE $<${BENCH_HAS_VALGRIND_REQUESTS}:VERNIER_VALGRIND_REQUESTS>
    )
    if (_without)
      message(STATUS "Building without valgrind's client requests${_in}: ${_why} to have them. "
                     "With -DVERNIER_USE_VALGRIND_REQUESTS=ON the build has them or stops."
      )
    endif ()
  endif ()
endif ()

# What was built in, PUBLIC: the backend's source and every consumer of the
# bench target, the tests among them, read the library's answer here instead
# of what their own include path holds (ProfilerGperf.hpp).
target_compile_definitions(
  ${LIB_NAME} PUBLIC UB_HAS_GPERF_CPU=${_gperf_cpu} UB_HAS_GPERF_HEAP=${_gperf_heap}
)

# NVTX3 is header-only and exposed via Nvtx.hpp in this library's public
# include directory; downstream consumers that only link bench should
# still get real NVTX ranges when the CUDA toolkit is present.
vernier_nvtx_enable(${LIB_NAME})

# The bpftrace backend reads its bundled scripts from this source tree by
# absolute path, so a run finds them whatever its working directory.
set_source_files_properties(
  "${SRC_DIR}/ProfilerBpftrace.cpp"
  PROPERTIES COMPILE_DEFINITIONS "VERNIER_BPF_SCRIPTS_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/bpf\""
)

# ------------------------------------------------------------------------------
# CUDA Library (requires CUDA toolkit)
# ------------------------------------------------------------------------------
# Optional GPU benchmarking support. Provides GPU harness and Nsight integration.
# Only built when CUDAToolkit_FOUND is true.
# ------------------------------------------------------------------------------

if (CUDAToolkit_FOUND AND CMAKE_CUDA_COMPILER)
  # NVML samples GPU clocks, power and temperature for the harness's CSV.
  # COMPAT_NVML_AVAILABLE is 1 when it is found and linked, 0 otherwise
  # (vernier_nvml_enable), and 0 with VERNIER_USE_NVML off, which skips it.
  set(_bench_cuda_nvml "")
  if (NOT VERNIER_USE_NVML)
    set(_bench_cuda_nvml NO_NVML)
  endif ()
  vernier_add_library_cuda(
    NAME
    ${LIB_NAME}_cuda
    CORE
    ${LIB_NAME}
    INC
    "${INC_DIR}"
    SRC
    ${CUDA_SOURCES}
    ABI_VERSION
    ${BENCH_ABI_SOVERSION}
    ${_bench_cuda_nvml}
  )
  if (NOT VERNIER_USE_NVML)
    target_compile_definitions(${LIB_NAME}_cuda PUBLIC COMPAT_NVML_AVAILABLE=0)
  endif ()
  vernier_standard_optins(${LIB_NAME}_cuda)

  # bench_cuda links bench for its symbols and so also receives bench's
  # GoogleTest requirement, which it does not use. Linking as needed keeps the
  # build's GoogleTest library out of bench_cuda's runtime dependencies, also
  # with toolchains that do not link that way by default.
  target_link_options(${LIB_NAME}_cuda PRIVATE "LINKER:--as-needed")

  # CUPTI is the CUDA Profiling Tools Interface. find_package(CUDAToolkit)
  # creates the CUDA::cupti imported target, on any system layout, only when
  # it finds both cupti.h and the library. COMPAT_CUPTI_AVAILABLE is the one
  # switch CuptiCollector.cu builds its collection on: 1 with the library
  # linked, 0 otherwise (VERNIER_USE_CUPTI off, or no CUPTI in the toolkit).
  # The header alone decides nothing: cupti.h sits in the toolkit's main
  # include directory whether or not the library is there. BENCH_CUDA_HAS_CUPTI
  # carries the same decision to the demo directory's checks.
  if (VERNIER_USE_CUPTI AND TARGET CUDA::cupti)
    target_link_libraries(${LIB_NAME}_cuda PRIVATE CUDA::cupti)
    target_compile_definitions(${LIB_NAME}_cuda PRIVATE COMPAT_CUPTI_AVAILABLE=1)
    set(BENCH_CUDA_HAS_CUPTI TRUE)
  else ()
    target_compile_definitions(${LIB_NAME}_cuda PRIVATE COMPAT_CUPTI_AVAILABLE=0)
    set(BENCH_CUDA_HAS_CUPTI FALSE)
  endif ()
endif ()

# ------------------------------------------------------------------------------
# Opt-ins (coverage, doxygen, UPX)
# ------------------------------------------------------------------------------

vernier_standard_optins(${LIB_NAME})

# ------------------------------------------------------------------------------
# Production documentation (release builds only)
# ------------------------------------------------------------------------------

vernier_install_docs("${CMAKE_CURRENT_SOURCE_DIR}/docs")
vernier_install_docs("${CMAKE_CURRENT_SOURCE_DIR}/demo/docs" DESTINATION "demos")

# ------------------------------------------------------------------------------
# Subdirectories
# ------------------------------------------------------------------------------

if (PROJECT_IS_TOP_LEVEL)
  if (EXISTS "${UTST_DIR}/CMakeLists.txt")
    add_subdirectory(utst)
  endif ()
  if (EXISTS "${PTST_DIR}/CMakeLists.txt")
    add_subdirectory(ptst)
  endif ()
  if (EXISTS "${DTST_DIR}/CMakeLists.txt")
    add_subdirectory(dtst)
  endif ()
  if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/demo/CMakeLists.txt")
    add_subdirectory(demo)
  endif ()
endif ()
