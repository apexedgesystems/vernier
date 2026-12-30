/**
 * @file SaxpyLaunchRecorder.cpp
 * @brief The recording stand-in for launchSaxpy in the host test program.
 */

#include "src/bench/demo/examples/saxpy/utst/SaxpyLaunchRecorder.hpp"

#include "src/bench/demo/examples/saxpy/inc/Saxpy.hpp"

namespace saxpy_launch {

std::vector<Launch>& launches() {
  static std::vector<Launch> recorded;
  return recorded;
}

} // namespace saxpy_launch

namespace vernier {
namespace bench {
namespace demo {

/** @brief Record the launch shape; the device work is not part of the host tests. */
void launchSaxpy(float /*a*/, const float* /*dX*/, float* /*dY*/, std::size_t n,
                 int threadsPerBlock, void* /*stream*/) {
  saxpy_launch::launches().push_back(saxpy_launch::Launch{n, threadsPerBlock});
}

} // namespace demo
} // namespace bench
} // namespace vernier
