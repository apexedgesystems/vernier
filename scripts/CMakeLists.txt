# ==============================================================================
# Repository scripts: their tests
#
# Tests:
#   CheckPinnedDepsTest - check-pinned-deps.sh accepts only immutable pins, on
#                         a table of GIT_TAG values each accepted or refused
#                         as expected (unit)
# ==============================================================================

add_test(
  NAME CheckPinnedDepsTest
  COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/utst/check-pinned-deps_test.sh"
          "${CMAKE_CURRENT_SOURCE_DIR}/check-pinned-deps.sh" "${CMAKE_CURRENT_BINARY_DIR}/pins"
)
set_tests_properties(CheckPinnedDepsTest PROPERTIES LABELS "scripts;unit")
