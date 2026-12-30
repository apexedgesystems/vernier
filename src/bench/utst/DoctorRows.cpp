/**
 * @file DoctorRows.cpp
 * @brief Prints the doctor's rows on the file of this program, one a line, for
 *        the DoctorRows tests, which build it in several ways. A row's text is
 *        the one the JSON document holds, or "not UTF-8" where a strict reader
 *        of the document would refuse it.
 */

#include "src/bench/inc/PerfConfig.hpp"

#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <string>

int main() {
  std::setlocale(LC_CTYPE, "C.UTF-8");
  std::puts("Any program can name app.dwo and .debug_info in its text.");
  for (const vernier::bench::ReadinessRow& row : vernier::bench::collectReadinessChecks()) {
    const std::string TEXT = vernier::bench::detail::jsonEscape(row.detail);
    const bool UTF8 = std::mbstowcs(nullptr, TEXT.c_str(), 0) != static_cast<std::size_t>(-1);
    std::printf("%d %s: %s\n", row.status, row.label, UTF8 ? TEXT.c_str() : "not UTF-8");
  }
}
