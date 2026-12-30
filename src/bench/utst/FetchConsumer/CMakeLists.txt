# ==============================================================================
# FetchConsumer - A project that builds vernier from its sources
#
# Fetches this tree with FetchContent and checks, while it configures, that the
# project's own settings are left alone: a library of no given type is made the
# same way after the fetch as before it, and the project can name a target
# docs. Nothing is built.
# ==============================================================================

cmake_minimum_required(VERSION 3.24)
project(vernier_fetch_consumer LANGUAGES CXX)

add_library(before ../InstallConsumer/BenchConsumer.cpp)

include(FetchContent)
fetchcontent_declare(vernier SOURCE_DIR "${VERNIER_SOURCE_DIR}")
fetchcontent_makeavailable(vernier)

# OUTER_REQUESTS says whether the tree under test makes valgrind's client
# requests. The default, AUTO, would decide that here.
if (NOT VERNIER_USE_VALGRIND_REQUESTS STREQUAL OUTER_REQUESTS)
  message(SEND_ERROR "vernier was configured with VERNIER_USE_VALGRIND_REQUESTS="
                     "${VERNIER_USE_VALGRIND_REQUESTS}, not the tree under test's ${OUTER_REQUESTS}"
  )
endif ()

add_library(after ../InstallConsumer/BenchConsumer.cpp)
add_custom_target(
  docs
)

foreach (_property TYPE CXX_COMPILER_LAUNCHER)
  get_property(
    _before
    TARGET before
    PROPERTY ${_property}
  )
  get_property(
    _after
    TARGET after
    PROPERTY ${_property}
  )
  if (NOT "${_before}" STREQUAL "${_after}")
    message(SEND_ERROR "fetching vernier changes ${_property} from '${_before}' to '${_after}'")
  endif ()
endforeach ()
