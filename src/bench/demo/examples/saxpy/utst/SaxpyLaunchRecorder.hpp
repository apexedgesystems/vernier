#ifndef VERNIER_DEMO_EXAMPLES_SAXPY_LAUNCH_RECORDER_HPP
#define VERNIER_DEMO_EXAMPLES_SAXPY_LAUNCH_RECORDER_HPP
/**
 * @file SaxpyLaunchRecorder.hpp
 * @brief The host test program's stand-in for the SAXPY launch: it records
 *        each launch's shape and runs nothing.
 *
 * SaxpyLaunchRecorder.cpp defines launchSaxpy (Saxpy.hpp) for the host test
 * program, in place of SaxpyKernel.cu, which needs CUDA. What the kernel
 * computes is the device tests' concern (Saxpy_uTest.cu).
 */

#include <cstddef>
#include <vector>

namespace saxpy_launch {

/** @brief One recorded launch. */
struct Launch {
  std::size_t n;       ///< Elements the launch covers
  int threadsPerBlock; ///< Block size it was given
};

/** @brief Every launch since the last clear, in order. */
std::vector<Launch>& launches();

} // namespace saxpy_launch

#endif // VERNIER_DEMO_EXAMPLES_SAXPY_LAUNCH_RECORDER_HPP
