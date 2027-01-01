cmake_minimum_required(VERSION 3.24)

# ==============================================================================
# Vernier -- Performance Benchmarking Framework
#
# Build examples:
#   cmake --preset native-linux-debug
#   cmake --preset native-linux-release
#   cmake --preset jetson-aarch64-release
#
# Options:
#   -DCUDA_ARCHS="89"           Ada only (fast)
#   -DCUDA_ARCHS="80;86;89"     Ampere + Ada
#   -DENABLE_COVERAGE=ON        Enable coverage (Debug + Clang only)
#   -DENABLE_CLANG_TIDY=ON      Enable clang-tidy
#   -DVERNIER_BUILD_TOOLS=ON     Build CLI tools (Rust + Python)
#   -DSANITIZER=asan|tsan|ubsan Enable sanitizers
#
# ==============================================================================

# ------------------------------------------------------------------------------
# Project
# ------------------------------------------------------------------------------
project(
  vernier
  VERSION 1.0.3
  LANGUAGES C CXX
  DESCRIPTION "Performance benchmarking framework with profiler integrations"
)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

# Build acceleration (ccache, fast linker, split DWARF)
include(vernier/BuildAcceleration)

# Coverage initialization
include(vernier/Coverage)
vernier_coverage_init()

# ------------------------------------------------------------------------------
# Language standard
# ------------------------------------------------------------------------------
# Prefer C++23 where the toolchain supports it; require C++20 as the floor
# (the sources are C++20-clean). A consumer-provided standard is respected.
if (NOT CMAKE_CXX_STANDARD)
  if ("cxx_std_23" IN_LIST CMAKE_CXX_COMPILE_FEATURES)
    set(CMAKE_CXX_STANDARD 23)
  elseif ("cxx_std_20" IN_LIST CMAKE_CXX_COMPILE_FEATURES)
    set(CMAKE_CXX_STANDARD 20)
  else ()
    message(FATAL_ERROR "vernier requires C++20 or newer")
  endif ()
endif ()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ------------------------------------------------------------------------------
# Warnings (C++ only to avoid NVCC noise)
# ------------------------------------------------------------------------------
add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wall> $<$<COMPILE_LANGUAGE:CXX>:-Wextra>)

# ------------------------------------------------------------------------------
# Shared libraries
# ------------------------------------------------------------------------------
# A project that fetches vernier keeps its own setting for its libraries.
if (PROJECT_IS_TOP_LEVEL)
  option(BUILD_SHARED_LIBS "Build shared libraries" ON)
elseif (NOT DEFINED BUILD_SHARED_LIBS)
  set(BUILD_SHARED_LIBS ON)
endif ()

# ------------------------------------------------------------------------------
# Feature toggles
# ------------------------------------------------------------------------------
option(VERNIER_BUILD_GPU "Build GPU/CUDA support (requires CUDA toolkit)" ON)
option(VERNIER_BUILD_TOOLS "Build CLI tools (Rust + Python, requires cargo and poetry)" OFF)
# tcmalloc replaces malloc and operator new for the whole process, so linking it
# changes the allocator every benchmark measures and hides C++ allocations from
# preload heap profilers, which interpose the malloc family only. Needed solely
# for the gperftools heap profiler (--profile gperf --profile-args heap).
option(VERNIER_LINK_TCMALLOC "Link gperftools tcmalloc into bench and ptests" OFF)
# Off builds the GPU harness's CUPTI collector without CUPTI: its cupti* CSV
# cells stay empty. A toolkit without CUPTI builds the same way.
option(VERNIER_USE_CUPTI "Collect CUPTI kernel records in GPU builds when the toolkit has CUPTI" ON)
# Off builds the GPU harness without NVML, so it samples no GPU clock, power or
# temperature. A system without NVML builds the same way.
option(VERNIER_USE_NVML "Sample GPU clocks, power and temperature through NVML when found" ON)
option(PROJECT_BUILD_DOCS "Enable Doxygen doc targets" ON)
option(ENABLE_CLANG_TIDY "Enable clang-tidy integration" OFF)

# ------------------------------------------------------------------------------
# CUDA (optional)
# ------------------------------------------------------------------------------
if (VERNIER_BUILD_GPU)
  find_package(CUDAToolkit QUIET)

  if (CUDAToolkit_FOUND AND (NOT CMAKE_CROSSCOMPILING OR DEFINED CMAKE_CUDA_COMPILER))
    # Architectures: the standard CMAKE_CUDA_ARCHITECTURES (or the CUDAARCHS
    # environment variable) is honored; CUDA_ARCHS is a shorthand for it; 89
    # applies when neither is given. Resolved before the language is enabled,
    # while a user's choice can still be told apart from the compiler default
    # CMake would cache.
    set(CUDA_ARCHS
        ""
        CACHE STRING "CUDA SM architectures (shorthand for CMAKE_CUDA_ARCHITECTURES; default 89)"
    )
    set(VERNIER_CUDA_ARCHITECTURES_DEFAULT "89")
    include(vernier/CudaArchitectures)
    vernier_resolve_cuda_architectures(_cuda_archs _cuda_archs_source)
    set(CMAKE_CUDA_ARCHITECTURES "${_cuda_archs}")
    message(STATUS "[cuda] architectures: ${_cuda_archs} (from ${_cuda_archs_source})")

    enable_language(CUDA)

    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)

    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr")
    set(CMAKE_CUDA_FLAGS_DEBUG "${CMAKE_CUDA_FLAGS_DEBUG} -G")
    set(CMAKE_CUDA_FLAGS_RELWITHDEBINFO "${CMAKE_CUDA_FLAGS_RELWITHDEBINFO} -lineinfo -DNDEBUG")
    set(CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE} --use_fast_math -DNDEBUG")
    set(CMAKE_CUDA_FLAGS_MINSIZEREL "${CMAKE_CUDA_FLAGS_MINSIZEREL} -DNDEBUG")

    # nvcc names these files after the source alone, so each target keeps its
    # own, in its object folder: in one folder for all, two compiles of one
    # source write over each other's. ccache and sccache can answer a compile
    # without running nvcc, so the option takes them out of CUDA's launcher,
    # where it can tell one from an argument, and leaves whatever else is in it.
    option(CUDA_KEEP_INTERMEDIATES "Keep nvcc's intermediate files, a folder per target" OFF)
    if (CUDA_KEEP_INTERMEDIATES)
      include(vernier/Cuda)
      vernier_cuda_launcher_without_cache(
        CMAKE_CUDA_COMPILER_LAUNCHER ${CMAKE_CUDA_COMPILER_LAUNCHER}
      )
      set(_keep_dir "$<TARGET_PROPERTY:BINARY_DIR>/CMakeFiles/$<TARGET_PROPERTY:NAME>.dir")
      add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:--keep;--keep-dir=${_keep_dir}>")
    endif ()
  endif ()
endif ()

# ------------------------------------------------------------------------------
# Sanitizers
# ------------------------------------------------------------------------------
set(SANITIZER
    ""
    CACHE STRING "Enable sanitizer: asan | tsan | ubsan"
)

if (SANITIZER AND NOT CMAKE_CROSSCOMPILING)
  if (SANITIZER STREQUAL "asan")
    add_compile_options(-fsanitize=address -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address -fno-omit-frame-pointer)
  elseif (SANITIZER STREQUAL "tsan")
    add_compile_options(-fsanitize=thread)
    add_link_options(-fsanitize=thread)
  elseif (SANITIZER STREQUAL "ubsan")
    add_compile_options(-fsanitize=undefined)
    add_link_options(-fsanitize=undefined)
  endif ()
endif ()

# ------------------------------------------------------------------------------
# Build parallelism and output directories
# ------------------------------------------------------------------------------
include(ProcessorCount)
processorcount(_N)
if (_N GREATER 0 AND NOT DEFINED CMAKE_BUILD_PARALLEL_LEVEL)
  set(CMAKE_BUILD_PARALLEL_LEVEL ${_N})
endif ()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

# ------------------------------------------------------------------------------
# RPATH configuration
# ------------------------------------------------------------------------------
set(CMAKE_SKIP_BUILD_RPATH OFF)
set(CMAKE_BUILD_WITH_INSTALL_RPATH OFF)
set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)
set(CMAKE_BUILD_RPATH "$ORIGIN/../lib")
set(CMAKE_INSTALL_RPATH "$ORIGIN/../lib")
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH ON)

# ------------------------------------------------------------------------------
# Configure summary
# ------------------------------------------------------------------------------
include(vernier/Summary)
vernier_print_config_summary()

# ------------------------------------------------------------------------------
# External dependencies
# ------------------------------------------------------------------------------
include("${PROJECT_SOURCE_DIR}/ExternalDependencies.cmake" OPTIONAL)

# ------------------------------------------------------------------------------
# Project-wide includes
# ------------------------------------------------------------------------------
include_directories("${PROJECT_SOURCE_DIR}")

# ------------------------------------------------------------------------------
# clang-tidy
# ------------------------------------------------------------------------------
if (ENABLE_CLANG_TIDY)
  find_program(CLANG_TIDY_EXE NAMES clang-tidy)
  if (CLANG_TIDY_EXE)
    set(CMAKE_CXX_CLANG_TIDY "${CLANG_TIDY_EXE}")
  else ()
    message(WARNING "ENABLE_CLANG_TIDY=ON but clang-tidy not found")
  endif ()
endif ()

# ------------------------------------------------------------------------------
# Install directories (needed before subdirectories call vernier_install_docs)
# ------------------------------------------------------------------------------
include(GNUInstallDirs)

# ------------------------------------------------------------------------------
# Subdirectories
# ------------------------------------------------------------------------------

add_subdirectory(src)

if (VERNIER_BUILD_TOOLS AND NOT CMAKE_SYSTEM_NAME STREQUAL "Generic")
  add_subdirectory(tools)
endif ()

# ------------------------------------------------------------------------------
# Package configuration (find_package support)
# ------------------------------------------------------------------------------

include(CMakePackageConfigHelpers)

configure_package_config_file(
  "${PROJECT_SOURCE_DIR}/cmake/vernierConfig.cmake.in" "${CMAKE_BINARY_DIR}/vernierConfig.cmake"
  INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/vernier"
)

write_basic_package_version_file(
  "${CMAKE_BINARY_DIR}/vernierConfigVersion.cmake" COMPATIBILITY SameMajorVersion
)

install(FILES "${CMAKE_BINARY_DIR}/vernierConfig.cmake"
              "${CMAKE_BINARY_DIR}/vernierConfigVersion.cmake"
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/vernier"
)

vernier_install_docs("${PROJECT_SOURCE_DIR}/README.md")
