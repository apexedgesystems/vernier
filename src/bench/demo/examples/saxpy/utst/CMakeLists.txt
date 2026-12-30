# ==============================================================================
# Unit Tests: demo_example_saxpy
#
# Tests:
#   TestDemoSaxpyDriving    - on any machine: what each GPU version acquires,
#                             copies, launches and waits on per call, and that
#                             each failure path releases what it had acquired
#   TestDemoSaxpy           - every version answers what the CPU loop answers,
#                             the GPU versions on a device; built only with
#                             the library
# ==============================================================================

include(vernier/All)

# ------------------------------------------------------------------------------
# Host Tests on the Stand-in Runtime (1)
# ------------------------------------------------------------------------------
# The real SaxpyGpu.cpp built against a tracked stand-in for the CUDA runtime
# (fake_cuda) and a recording stand-in for the launch (SaxpyLaunchRecorder.cpp),
# so every configuration, CPU-only included, checks it: the facts a profiler
# reads off the GPU versions, and what each failure path releases. The program
# defines the same functions as the real saxpy library, so it links none.
# ------------------------------------------------------------------------------

vernier_add_gtest(
  TARGET
  TestDemoSaxpyDriving
  SOURCES
  "${CMAKE_CURRENT_SOURCE_DIR}/SaxpyDriving_uTest.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/SaxpyOwnership_uTest.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/SaxpyLaunchRecorder.cpp"
  "${SRC_DIR}/SaxpyGpu.cpp"
  LABELS
  demo
)
target_include_directories(
  TestDemoSaxpyDriving BEFORE PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/fake_cuda"
                                      "${PROJECT_SOURCE_DIR}"
)

# ------------------------------------------------------------------------------
# Device Tests (requires CUDA toolkit)
# ------------------------------------------------------------------------------
# SaxpyVersions' cases run the GPU versions on a device: component tests,
# labelled rig. SaxpyCpuLoop's are unit tests.
# ------------------------------------------------------------------------------

if (TARGET demo_example_saxpy)
  vernier_add_gtest(
    TARGET
    TestDemoSaxpy
    SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/Saxpy_uTest.cu"
    LINK
    demo_example_saxpy
    LABELS
    demo
    COMPONENT_PATTERNS
    "/SaxpyVersions\\."
    RIG_PATTERNS
    "/SaxpyVersions\\."
  )
endif ()
