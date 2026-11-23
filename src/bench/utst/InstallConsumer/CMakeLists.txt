# ==============================================================================
# InstallConsumer - A project that uses an installed vernier
#
# Built against an install of this tree, found through find_package(vernier)
# and nothing else: no include directory or library path of its own. Each
# program is built twice, once per include style ("Perf.hpp" and
# "src/bench/inc/Perf.hpp"). InstallConsumer_test.cmake builds the CPU
# programs; VERNIER_CONSUMER_GPU adds a GPU benchmark against
# vernier::bench_cuda, which the GPU steps of InstallConsumers.cmake build
# against an install made with the GPU.
#
# Executables (4, or 6 with VERNIER_CONSUMER_GPU):
#   bench_consumer_short, bench_consumer_qualified          PERF_MAIN benchmark
#   monitor_consumer_short, monitor_consumer_qualified      monitor with a file sink
#   gpu_bench_consumer_short, gpu_bench_consumer_qualified  PERF_GPU_MAIN benchmark
# ==============================================================================

cmake_minimum_required(VERSION 3.24)
project(vernier_install_consumer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(VERNIER_CONSUMER_GPU "Also build a GPU benchmark against vernier::bench_cuda" OFF)
if (VERNIER_CONSUMER_GPU)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
endif ()

find_package(vernier REQUIRED)

# ------------------------------------------------------------------------------
# Consumer Programs (4, or 6)
# ------------------------------------------------------------------------------
# Each program links its vernier targets and nothing else. PERF_MAIN() and
# PERF_GPU_MAIN() run GoogleTest, which arrives through vernier::bench's usage
# requirements; the GPU benchmark links vernier::bench_cuda beside it.
# ------------------------------------------------------------------------------

foreach (_style short qualified)
  add_executable(bench_consumer_${_style} BenchConsumer.cpp)
  target_link_libraries(bench_consumer_${_style} PRIVATE vernier::bench)

  add_executable(monitor_consumer_${_style} MonitorConsumer.cpp)
  target_link_libraries(monitor_consumer_${_style} PRIVATE vernier::monitor)

  set(_programs bench_consumer_${_style} monitor_consumer_${_style})
  if (VERNIER_CONSUMER_GPU)
    add_executable(gpu_bench_consumer_${_style} GpuBenchConsumer.cu)
    target_link_libraries(gpu_bench_consumer_${_style} PRIVATE vernier::bench vernier::bench_cuda)
    list(APPEND _programs gpu_bench_consumer_${_style})
  endif ()

  if (_style STREQUAL "qualified")
    foreach (_program IN LISTS _programs)
      target_compile_definitions(${_program} PRIVATE VERNIER_CONSUMER_QUALIFIED_INCLUDES)
    endforeach ()
  endif ()
endforeach ()
