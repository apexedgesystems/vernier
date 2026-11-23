/**
 * @file AbiConsumer.cpp
 * @brief A benchmark with its own main() that builds one profiler, used to
 * check the start-up layout check with really different headers.
 *
 * Compiled twice against the same libbench: once with the tree's headers
 * (control) and once with a copy in which PerfConfig has one more member. It
 * calls no check itself: Profiler::make() is the first contact with libbench.
 * The profiler it requests is the caller's, so the driver can require that
 * exactly that one was built.
 *
 * Usage: AbiConsumer <artifact-root> <profiler>
 */

#include "src/bench/inc/Profiler.hpp"

#include <cstdio>

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <artifact-root> <profiler>\n", argv[0]);
    return 2;
  }
  vernier::bench::PerfConfig cfg;
  cfg.profileTool = argv[2];
  cfg.artifactRoot = argv[1];
  const vernier::bench::PerfConfig COPIED = cfg;

  std::fprintf(stderr, "consumer: sizeof(PerfConfig)=%zu\n", sizeof(vernier::bench::PerfConfig));
  // A long test name keeps the strings involved off the small-string path.
  const auto PROFILER = vernier::bench::Profiler::make(
      COPIED, "AbiConsumer.ATestNameLongEnoughToBeAllocatedOnTheHeapByStdString");
  std::fprintf(stderr, "consumer: constructed profiler '%s'\n", PROFILER->toolName().c_str());
  return 0;
}
