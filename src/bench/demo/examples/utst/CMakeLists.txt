# ==============================================================================
# Unit Tests: the examples' test support
#
# Tests:
#   TestDemoHardwareCounter  - the reason HardwareCounter.hpp gives when it
#                              cannot open its counter (component where a
#                              child tries to open it under a filter)
# ==============================================================================

include(vernier/All)

# ------------------------------------------------------------------------------
# Unit Tests
# ------------------------------------------------------------------------------

vernier_add_gtest(
  TARGET
  TestDemoHardwareCounter
  SOURCES
  "${CMAKE_CURRENT_SOURCE_DIR}/HardwareCounter_uTest.cpp"
  LABELS
  demo
  COMPONENT_PATTERNS
  "^HardwareCounterTest\\.OpenRefusedByAFilterNamesTheSettingOnlyAboveTwo$"
)
