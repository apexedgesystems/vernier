#ifndef VERNIER_DEMO_04_CACHE_FRIENDLY_PARTICLES_HPP
#define VERNIER_DEMO_04_CACHE_FRIENDLY_PARTICLES_HPP
/**
 * @file 04_CacheFriendly_Particles.hpp
 * @brief The same particles in two layouts, and the sum of their positions
 *        over each.
 *
 * One definition for demo 04 and for the test that holds both layouts to the
 * same answer and counts the cache misses of each.
 */

#include <array>
#include <cstddef>
#include <vector>

namespace vernier {
namespace bench {
namespace demo {
namespace cache_friendly_demo {

/* ----------------------------- Constants ----------------------------- */

/// Particles per call: 51.2 MB of them, where the reference rig has 1 MiB of cache.
inline constexpr std::size_t PARTICLE_COUNT = 400000;

/* ----------------------------- Layouts ----------------------------- */

/// What a particle has besides its position: velocity, mass and the rest.
using ParticleState = std::array<double, 13>;

/// Array of structs: one particle's fields side by side, 128 bytes each.
struct ParticleAoS {
  double x, y, z;
  ParticleState state;
};

/// Struct of arrays: each coordinate in an array of its own.
struct ParticleSoA {
  std::vector<double> x, y, z;
  std::vector<ParticleState> state;
};

/** @brief @p count particles, particle i at (i, 2i, 3i). */
inline std::vector<ParticleAoS> makeParticlesAoS(std::size_t count) {
  std::vector<ParticleAoS> particles(count);
  for (std::size_t i = 0; i < count; ++i) {
    const auto I = static_cast<double>(i);
    particles[i].x = I;
    particles[i].y = 2.0 * I;
    particles[i].z = 3.0 * I;
  }
  return particles;
}

/** @brief The particles makeParticlesAoS() gives, as a struct of arrays. */
inline ParticleSoA makeParticlesSoA(std::size_t count) {
  ParticleSoA particles;
  for (const ParticleAoS& particle : makeParticlesAoS(count)) {
    particles.x.push_back(particle.x);
    particles.y.push_back(particle.y);
    particles.z.push_back(particle.z);
    particles.state.push_back(particle.state);
  }
  return particles;
}

/* ----------------------------- The Sum ----------------------------- */

/** @brief The sum of every particle's x, y and z, read from the structs. */
inline double sumPositionsAoS(const std::vector<ParticleAoS>& particles) {
  double sum = 0.0;
  for (const ParticleAoS& particle : particles) {
    sum += particle.x + particle.y + particle.z;
  }
  return sum;
}

/** @brief The same sum, read from the three coordinate arrays. */
inline double sumPositionsSoA(const ParticleSoA& particles) {
  double sum = 0.0;
  for (std::size_t i = 0; i < particles.x.size(); ++i) {
    sum += particles.x[i] + particles.y[i] + particles.z[i];
  }
  return sum;
}

/** @brief What both sums give for @p count particles: 6 * (0 + 1 + ... + count - 1), exactly. */
inline double positionSum(std::size_t count) {
  const auto N = static_cast<double>(count);
  return 3.0 * N * (N - 1.0);
}

} // namespace cache_friendly_demo
} // namespace demo
} // namespace bench
} // namespace vernier

#endif // VERNIER_DEMO_04_CACHE_FRIENDLY_PARTICLES_HPP
