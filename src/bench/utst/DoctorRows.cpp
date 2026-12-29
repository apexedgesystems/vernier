/**
 * @file DoctorRows.cpp
 * @brief Prints the doctor's rows on the build of this program, one a line, for
 *        the DoctorRows tests, which build it with and without debug info.
 */

#include "src/bench/inc/PerfConfig.hpp"

int main() {
  for (const vernier::bench::ReadinessRow& row : vernier::bench::collectReadinessChecks()) {
    std::printf("%d %s: %s\n", row.status, row.label, row.detail.c_str());
  }
}
