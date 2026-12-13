# ==============================================================================
# Unit Tests: the examples' test support
#
# Tests:
#   TestDemoHardwareCounter  - the reason HardwareCounter.hpp gives when it
#                              cannot open its counter
# ==============================================================================

include(vernier/All)

# ------------------------------------------------------------------------------
# Unit Tests
# ------------------------------------------------------------------------------

vernier_add_gtest(
  TARGET TestDemoHardwareCounter SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/HardwareCounter_uTest.cpp"
  LABELS demo
)
