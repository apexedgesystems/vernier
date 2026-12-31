#ifndef VERNIER_SCOPEDGPUCONFIG_HPP
#define VERNIER_SCOPEDGPUCONFIG_HPP
/**
 * @file ScopedGpuConfig.hpp
 * @brief Test helper: change the process's GPU config for a scope.
 */

#include "src/bench/inc/PerfGpuConfig.hpp"

namespace vernier {
namespace bench {
namespace test {

/**
 * @brief Makes @p cfg the process's GPU config, the one a GPU case reads when
 *        it is built, for a scope; the config it found is restored when the
 *        scope ends.
 */
class ScopedGpuConfig {
public:
  explicit ScopedGpuConfig(const PerfGpuConfig& cfg) : saved_(detail::getGlobalGpuConfig()) {
    detail::setGlobalGpuConfig(cfg);
  }

  ~ScopedGpuConfig() { detail::setGlobalGpuConfig(saved_); }

  ScopedGpuConfig(const ScopedGpuConfig&) = delete;
  ScopedGpuConfig& operator=(const ScopedGpuConfig&) = delete;

private:
  PerfGpuConfig saved_;
};

} // namespace test
} // namespace bench
} // namespace vernier

#endif // VERNIER_SCOPEDGPUCONFIG_HPP
