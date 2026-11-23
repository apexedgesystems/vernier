# ==============================================================================
# InstallConsumers.cmake - Installed-package consumer tests for the bench unit
# tests
#
# Included from the bench unit-test CMakeLists.txt. Registers the test that
# installs this tree, moves the install, and builds and runs a PERF_MAIN
# benchmark and a monitor program against it through find_package(vernier)
# alone, in both include styles (InstallConsumer_test.cmake says how).
#
# The include directory an install uses is fixed when a tree is configured, so
# the test configures and builds its own CPU-only bench and monitor with a
# non-default one instead of installing the build under test.
#
# Where this tree builds bench_cuda, the package's GPU half is tested too, in
# steps that CTest runs in order through fixtures (GPU Consumer Tests, below).
#
# Tests:
#   InstallConsumerTest
#   InstallConsumerGpu*  (9 steps, with bench_cuda; a device to run on)
# ==============================================================================

# Nothing built by a cross toolchain can run here, and a platform without POSIX
# skips the libraries. The monitor directory is configured after this one, so
# bench, which has the same platform requirement, stands for both.
if (CMAKE_CROSSCOMPILING OR NOT TARGET bench)
  return()
endif ()

# ------------------------------------------------------------------------------
# Tests (1)
# ------------------------------------------------------------------------------
# The nested builds run this many jobs; PROCESSORS reserves them from ctest's
# parallel slots.
# ------------------------------------------------------------------------------

set(_install_consumer_jobs 4)

add_test(
  NAME InstallConsumerTest
  COMMAND
    "${CMAKE_COMMAND}" -DSOURCE_DIR=${PROJECT_SOURCE_DIR}
    -DGTEST_SOURCE_DIR=${googletest_SOURCE_DIR}
    -DCONSUMER_DIR=${CMAKE_CURRENT_LIST_DIR}/InstallConsumer
    -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/install_consumer "-DGENERATOR=${CMAKE_GENERATOR}"
    -DMAKE_PROGRAM=${CMAKE_MAKE_PROGRAM} -DC_COMPILER=${CMAKE_C_COMPILER}
    -DCXX_COMPILER=${CMAKE_CXX_COMPILER} -DJOBS=${_install_consumer_jobs} -P
    "${CMAKE_CURRENT_LIST_DIR}/InstallConsumer_test.cmake"
)
set_tests_properties(
  InstallConsumerTest PROPERTIES LABELS "benchmarking;install;component" PROCESSORS
                                 ${_install_consumer_jobs} TIMEOUT 600
)

# ------------------------------------------------------------------------------
# GPU Consumer Tests (9, with bench_cuda)
# ------------------------------------------------------------------------------
# One step each, ordered by fixtures:
#   Clean       empty the work directory
#   GTest       GoogleTest built and installed to a prefix of its own
#   Package     this tree built with the GPU (bench, monitor, bench_cuda) and
#               installed; ctest --build-and-test configures and builds it,
#               and its test command is the install
#   Build       InstallConsumer/ configured against the install with
#               VERNIER_CONSUMER_GPU, and its two GPU benchmarks built
#   Run_<style> the benchmark run on the device with --csv: its case fails
#               unless the device ran every launch the harness timed
#   Row_<style> the benchmark run again to read the row the first run wrote
#               (the CSV listener writes its file at exit): it must name the
#               GPU and give its compute capability
# A run or row step whose filter selects no case fails.
#   Cleanup     the work directory removed, whatever the outcome (left out,
#               with -E InstallConsumerGpuCleanup -FC install_consumer_gpu,
#               the directory stays)
# Every step runs without CPATH, C_INCLUDE_PATH, CPLUS_INCLUDE_PATH,
# LIBRARY_PATH and LD_LIBRARY_PATH, which add search paths behind CMake's back,
# so the benchmarks load the installed libraries. The builds take this tree's
# compilers and CUDA architectures ($<SEMICOLON> keeps a list one argument) and
# a job pool of the size PROCESSORS reserves. The runs need a device; every
# step is a component test labelled rig, so only the rig lane runs the chain
# and the component lane never runs the builds alone.
# ------------------------------------------------------------------------------

if (TARGET bench_cuda)
  set(_gpu_dir "${CMAKE_CURRENT_BINARY_DIR}/install_consumer_gpu")
  string(REPLACE ";" "$<SEMICOLON>" _gpu_archs "${CMAKE_CUDA_ARCHITECTURES}")
  set(_gpu_generator --build-generator "${CMAKE_GENERATOR}" --build-makeprogram
                     "${CMAKE_MAKE_PROGRAM}" --build-noclean
  )
  set(_gpu_pool -DCMAKE_JOB_POOLS=build=${_install_consumer_jobs} -DCMAKE_JOB_POOL_COMPILE=build
                -DCMAKE_JOB_POOL_LINK=build
  )
  set(_gpu_cuda -DCMAKE_CUDA_COMPILER=${CMAKE_CUDA_COMPILER}
                "-DCMAKE_CUDA_ARCHITECTURES=${_gpu_archs}"
  )

  add_test(NAME InstallConsumerGpuClean COMMAND "${CMAKE_COMMAND}" -E rm -rf "${_gpu_dir}")
  add_test(
    NAME InstallConsumerGpuGTest
    COMMAND
      "${CMAKE_CTEST_COMMAND}" --build-and-test "${googletest_SOURCE_DIR}"
      "${_gpu_dir}/gtest-build" ${_gpu_generator} --build-options
      -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER} -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
      ${_gpu_pool} -DBUILD_GMOCK=OFF -DINSTALL_GTEST=ON -DCMAKE_INSTALL_PREFIX=${_gpu_dir}/gtest
      --test-command "${CMAKE_COMMAND}" --install "${_gpu_dir}/gtest-build"
  )
  add_test(
    NAME InstallConsumerGpuPackage
    COMMAND
      "${CMAKE_CTEST_COMMAND}" --build-and-test "${PROJECT_SOURCE_DIR}" "${_gpu_dir}/vernier-build"
      ${_gpu_generator} --build-target bench --build-target monitor --build-target bench_cuda
      --build-options -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
      -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER} ${_gpu_cuda} ${_gpu_pool} -DVERNIER_BUILD_GPU=ON
      -DVERNIER_BUILD_TOOLS=OFF -DPROJECT_BUILD_DOCS=OFF
      -DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=${googletest_SOURCE_DIR} --test-command
      "${CMAKE_COMMAND}" --install "${_gpu_dir}/vernier-build" --prefix "${_gpu_dir}/prefix"
  )
  add_test(
    NAME InstallConsumerGpuBuild
    COMMAND
      "${CMAKE_CTEST_COMMAND}" --build-and-test "${CMAKE_CURRENT_LIST_DIR}/InstallConsumer"
      "${_gpu_dir}/consumer-build" ${_gpu_generator} --build-target gpu_bench_consumer_short
      --build-target gpu_bench_consumer_qualified --build-options
      -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER} ${_gpu_cuda} ${_gpu_pool}
      -DCMAKE_PREFIX_PATH=${_gpu_dir}/prefix -DGTest_ROOT=${_gpu_dir}/gtest
      -DVERNIER_CONSUMER_GPU=ON
  )
  set_tests_properties(InstallConsumerGpuClean PROPERTIES FIXTURES_SETUP install_consumer_gpu)
  set_tests_properties(
    InstallConsumerGpuGTest PROPERTIES FIXTURES_REQUIRED install_consumer_gpu FIXTURES_SETUP
                                       install_consumer_gpu_gtest
  )
  set_tests_properties(
    InstallConsumerGpuPackage PROPERTIES FIXTURES_REQUIRED install_consumer_gpu FIXTURES_SETUP
                                         install_consumer_gpu_package
  )
  set_tests_properties(
    InstallConsumerGpuBuild
    PROPERTIES FIXTURES_REQUIRED
               "install_consumer_gpu;install_consumer_gpu_gtest;install_consumer_gpu_package"
               FIXTURES_SETUP install_consumer_gpu_build
  )
  set_tests_properties(
    InstallConsumerGpuGTest InstallConsumerGpuPackage InstallConsumerGpuBuild
    PROPERTIES PROCESSORS ${_install_consumer_jobs} TIMEOUT 1800
  )

  set(_gpu_steps InstallConsumerGpuClean InstallConsumerGpuGTest InstallConsumerGpuPackage
                 InstallConsumerGpuBuild
  )
  foreach (_style short qualified)
    set(_exe "${_gpu_dir}/consumer-build/gpu_bench_consumer_${_style}")
    add_test(NAME InstallConsumerGpuRun_${_style}
             COMMAND "${_exe}" --cycles 20 --repeats 2 --csv "${_gpu_dir}/${_style}.csv"
                     --gtest_filter=InstallConsumerGpu.*
    )
    add_test(NAME InstallConsumerGpuRow_${_style} COMMAND "${_exe}"
                                                          --gtest_filter=InstallConsumerGpuRow.*
    )
    set_tests_properties(
      InstallConsumerGpuRun_${_style}
      PROPERTIES FIXTURES_REQUIRED "install_consumer_gpu;install_consumer_gpu_build" FIXTURES_SETUP
                 install_consumer_gpu_row_${_style}
    )
    set_tests_properties(
      InstallConsumerGpuRow_${_style}
      PROPERTIES FIXTURES_REQUIRED "install_consumer_gpu;install_consumer_gpu_row_${_style}"
                 ENVIRONMENT GPU_CONSUMER_CSV=${_gpu_dir}/${_style}.csv
    )
    set_tests_properties(
      InstallConsumerGpuRun_${_style} InstallConsumerGpuRow_${_style}
      PROPERTIES FAIL_REGULAR_EXPRESSION "Running 0 tests from 0 test suites" TIMEOUT 300
    )
    list(APPEND _gpu_steps InstallConsumerGpuRun_${_style} InstallConsumerGpuRow_${_style})
  endforeach ()

  add_test(NAME InstallConsumerGpuCleanup COMMAND "${CMAKE_COMMAND}" -E rm -rf "${_gpu_dir}")
  set_tests_properties(InstallConsumerGpuCleanup PROPERTIES FIXTURES_CLEANUP install_consumer_gpu)
  list(APPEND _gpu_steps InstallConsumerGpuCleanup)

  set(_gpu_env CPATH=unset: C_INCLUDE_PATH=unset: CPLUS_INCLUDE_PATH=unset: LIBRARY_PATH=unset:
               LD_LIBRARY_PATH=unset:
  )
  set_tests_properties(
    ${_gpu_steps} PROPERTIES LABELS "benchmarking;install;gpu;component;rig"
                             ENVIRONMENT_MODIFICATION "${_gpu_env}"
  )
endif ()
