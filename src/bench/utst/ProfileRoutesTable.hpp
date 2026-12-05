#ifndef VERNIER_BENCH_UTST_PROFILEROUTESTABLE_HPP
#define VERNIER_BENCH_UTST_PROFILEROUTESTABLE_HPP
/**
 * @file ProfileRoutesTable.hpp
 * @brief Reads the route table both languages are tested against
 * (tools/rust/tests/fixtures/profile_routes.tsv, which the Rust tools read
 * in place): the names both languages agree on and what `bench run` starts
 * for each wrapped request.
 *
 * Test support, private to the bench unit tests. The table's own header
 * comment states its kinds and fields.
 */

#include <fstream>
#include <string>
#include <vector>

#ifndef VERNIER_SHARED_FIXTURE_DIR
#error "VERNIER_SHARED_FIXTURE_DIR must name tools/rust/tests/fixtures"
#endif

namespace vernier {
namespace bench {
namespace test {

/**
 * @brief The rows of @p kind in the table, each split at every tab, the kind
 * first; a '-' field is returned empty. Empty when the table cannot be read,
 * which a caller checks by the number of rows it expects.
 */
inline std::vector<std::vector<std::string>> sharedTableRows(const std::string& kind) {
  std::ifstream in(std::string{VERNIER_SHARED_FIXTURE_DIR} + "/profile_routes.tsv");
  std::vector<std::vector<std::string>> rows;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') {
      continue;
    }
    std::vector<std::string> fields;
    std::size_t start = 0;
    for (std::size_t tab = line.find('\t'); tab != std::string::npos;
         start = tab + 1, tab = line.find('\t', start)) {
      fields.push_back(line.substr(start, tab - start));
    }
    fields.push_back(line.substr(start));
    for (auto& field : fields) {
      if (field == "-") {
        field.clear();
      }
    }
    if (fields[0] == kind) {
      rows.push_back(fields);
    }
  }
  return rows;
}

} // namespace test
} // namespace bench
} // namespace vernier

#endif // VERNIER_BENCH_UTST_PROFILEROUTESTABLE_HPP
