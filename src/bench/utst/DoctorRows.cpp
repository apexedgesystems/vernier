/**
 * @file DoctorRows.cpp
 * @brief Prints the doctor's rows on the file of this program, one a line, for
 *        the DoctorRows tests, which build it in several ways.
 */

#include "src/bench/inc/PerfConfig.hpp"

int main() {
  std::puts("Any program can name app.dwo and .debug_info in its text.");
  for (const vernier::bench::ReadinessRow& row : vernier::bench::collectReadinessChecks()) {
    std::printf("%d %s: %s\n", row.status, row.label, row.detail.c_str());
  }
}
