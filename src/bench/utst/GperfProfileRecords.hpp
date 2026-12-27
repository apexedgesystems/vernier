#ifndef VERNIER_BENCH_UTST_GPERFPROFILERECORDS_HPP
#define VERNIER_BENCH_UTST_GPERFPROFILERECORDS_HPP
/**
 * @file GperfProfileRecords.hpp
 * @brief Reads a gperftools CPU profile's period and samples apart from the
 * backend's own reader, so a test can check what the backend says of a
 * profile against the profile itself.
 *
 * Test support, private to the bench tests. A CPU profile is pointer-sized
 * slots: a header (0, then the count of header slots that follow it, then 0,
 * the period in microseconds, 0), then the records (a count, a depth, that
 * many program counters), then the trailer 0, 1, 0.
 */

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace vernier {
namespace bench {
namespace test {

/**
 * @brief The sampling period the header of the CPU profile at @p path records,
 * in microseconds (its fourth pointer-sized slot); -1 when it has no header.
 */
inline long long recordedPeriodUs(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  std::uintptr_t slots[5] = {};
  if (!in.read(reinterpret_cast<char*>(slots), sizeof slots) || slots[0] != 0 || slots[1] < 3 ||
      slots[2] != 0) {
    return -1;
  }
  return static_cast<long long>(slots[3]);
}

/**
 * @brief The samples the CPU profile at @p path holds: the sum of its
 * records' counts, from the end of its header (two slots plus the count in its
 * second) to the trailer 0, 1, 0; -1 when the records do not reach the
 * trailer.
 */
inline long long recordedSamples(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  std::vector<std::uintptr_t> slots;
  for (std::uintptr_t slot = 0; in.read(reinterpret_cast<char*>(&slot), sizeof slot);) {
    slots.push_back(slot);
  }
  if (slots.size() < 5 || slots[0] != 0 || slots[1] < 3 || slots[2] != 0) {
    return -1;
  }
  long long samples = 0;
  for (std::size_t at = 2 + slots[1]; at + 1 < slots.size();) {
    const std::uintptr_t COUNT = slots[at];
    const std::uintptr_t DEPTH = slots[at + 1];
    if (COUNT == 0 && DEPTH == 1) {
      return samples;
    }
    if (COUNT == 0 || DEPTH == 0 || DEPTH > slots.size() - at - 2) {
      return -1;
    }
    samples += static_cast<long long>(COUNT);
    at += 2 + DEPTH;
  }
  return -1;
}

} // namespace test
} // namespace bench
} // namespace vernier

#endif // VERNIER_BENCH_UTST_GPERFPROFILERECORDS_HPP
