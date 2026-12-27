/**
 * @file MonitorConsumer.cpp
 * @brief A program instrumented with the monitor as a consumer of the
 * installed package writes it.
 *
 * Built once per include style, like BenchConsumer.cpp. The file sink is the
 * part of the monitor compiled into libmonitor: the program records one
 * counter sample, reads the file back and exits 0 only when the installed
 * library wrote that sample as its one record, in the documented columns.
 *
 * Usage: MonitorConsumer <sample-file>
 */

#if defined(VERNIER_CONSUMER_QUALIFIED_INCLUDES)
#include "src/monitor/inc/Monitor.hpp"
#else
#include "Monitor.hpp"
#endif

#include <cstdio>

#include <fstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <sample-file>\n", argv[0]);
    return 2;
  }

  {
    vernier::monitor::MonitorConfig cfg;
    cfg.sinks = vernier::monitor::SINK_FILE;
    cfg.filePath = argv[1];

    vernier::monitor::Monitor monitor(cfg);
    monitor.start();
    const vernier::monitor::MonitorTag consumer{"consumer", 1};
    VERNIER_MONITOR_INCREMENT(monitor, "runs", consumer);
    monitor.stop();
  }

  // timestamp_ns, kind, tag/id, scope, duration_ns, value: a counter has no
  // duration and its delta as its value.
  std::ifstream in(argv[1]);
  if (!in) {
    std::fprintf(stderr, "%s: the file sink did not create it\n", argv[1]);
    return 1;
  }
  std::vector<std::string> records;
  for (std::string line; std::getline(in, line);) {
    records.push_back(line);
  }
  if (records.size() != 1) {
    std::fprintf(stderr, "%s: %zu records, expected the one sample\n", argv[1], records.size());
    return 1;
  }
  std::vector<std::string> fields;
  std::size_t start = 0;
  for (std::size_t tab = records[0].find('\t'); tab != std::string::npos;
       tab = records[0].find('\t', start)) {
    fields.push_back(records[0].substr(start, tab - start));
    start = tab + 1;
  }
  fields.push_back(records[0].substr(start));
  const bool AS_WRITTEN = fields.size() == 6 && !fields[0].empty() &&
                          fields[0].find_first_not_of("0123456789") == std::string::npos &&
                          fields[1] == "COUNTER" && fields[2] == "consumer/1" &&
                          fields[3] == "runs" && fields[4] == "0" && fields[5] == "1.000000";
  if (!AS_WRITTEN) {
    std::fprintf(stderr, "%s: unexpected record '%s'\n", argv[1], records[0].c_str());
    return 1;
  }
  return 0;
}
