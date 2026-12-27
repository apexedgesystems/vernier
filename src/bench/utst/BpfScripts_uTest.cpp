/**
 * @file BpfScripts_uTest.cpp
 * @brief Unit tests for the bundled bpftrace scripts' text.
 *
 * Notes:
 *  - The scripts run only under bpftrace with privileges these tests do not
 *    have, so they read each script as text and check the probes the backend
 *    relies on and what each script records, as BPF_SCRIPTS.md describes it;
 *    what bpftrace does with them is checked where it can trace.
 *  - The scripts are read from the source tree (VERNIER_BUNDLED_BPF_DIR), where
 *    the backend looks them up.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

/** @brief Every bundled script's text, by file name without ".bt". */
std::map<std::string, std::string> bundledScripts() {
  std::map<std::string, std::string> scripts;
  for (const auto& entry : std::filesystem::directory_iterator(VERNIER_BUNDLED_BPF_DIR)) {
    if (entry.path().extension() != ".bt") {
      continue;
    }
    std::ifstream in(entry.path());
    std::stringstream text;
    text << in.rdbuf();
    scripts[entry.path().stem().string()] = text.str();
  }
  return scripts;
}

/** @brief The lines of @p text that start with @p prefix. */
std::vector<std::string> linesStartingWith(const std::string& text, const std::string& prefix) {
  std::vector<std::string> lines;
  std::istringstream in(text);
  std::string line;
  while (std::getline(in, line)) {
    if (line.rfind(prefix, 0) == 0) {
      lines.push_back(line);
    }
  }
  return lines;
}

/** @brief The lines of @p text that hold code, neither blank nor a comment, trimmed. */
std::vector<std::string> codeLines(const std::string& text) {
  std::vector<std::string> lines;
  std::istringstream in(text);
  std::string line;
  while (std::getline(in, line)) {
    const std::size_t FIRST = line.find_first_not_of(" \t");
    if (FIRST == std::string::npos || line.compare(FIRST, 2, "//") == 0) {
      continue;
    }
    const std::size_t LAST = line.find_last_not_of(" \t\r");
    lines.push_back(line.substr(FIRST, LAST - FIRST + 1));
  }
  return lines;
}

/**
 * @brief The scripts BPF_SCRIPTS.md lists, one "- `<name>.bt`: ..." line
 *        each, by name. The guide sits beside the scripts' directory.
 */
std::set<std::string> documentedScripts() {
  const std::filesystem::path GUIDE =
      std::filesystem::path(VERNIER_BUNDLED_BPF_DIR).parent_path() / "docs" / "BPF_SCRIPTS.md";
  std::ifstream in(GUIDE);
  std::set<std::string> names;
  const std::string OPEN = "- `";
  const std::string CLOSE = ".bt`:";
  for (std::string line; std::getline(in, line);) {
    const std::size_t END = line.find(CLOSE);
    if (line.rfind(OPEN, 0) == 0 && END != std::string::npos) {
      names.insert(line.substr(OPEN.size(), END - OPEN.size()));
    }
  }
  return names;
}

} // namespace

/* ----------------------------- API Tests ----------------------------- */

/** @test Holds exactly the scripts the guide lists: none missing, none unlisted */
TEST(BundledBpfScriptsTest, BundledSetIsTheDocumentedOne) {
  std::set<std::string> bundled;
  for (const auto& [NAME, TEXT] : bundledScripts()) {
    bundled.insert(NAME);
  }
  const std::set<std::string> DOCUMENTED = documentedScripts();
  ASSERT_FALSE(DOCUMENTED.empty()) << "BPF_SCRIPTS.md lists no script";
  EXPECT_EQ(bundled, DOCUMENTED);
}

/**
 * @test Each script records what the guide says it does: the latency
 * histograms in microseconds (the nanoseconds between the two probes over
 * 1000), timed per thread or per woken task and filtered to the target
 * process; the migrations counted per task and per destination CPU. Every
 * code line of each script is pinned, the exit probe among them.
 */
TEST(BundledBpfScriptsTest, ScriptsRecordWhatTheGuideSays) {
  const std::map<std::string, std::vector<std::string>> EXPECTED = {
      {"write_latency",
       {"tracepoint:syscalls:sys_enter_write /pid == {{PID}}/ {", "@start[tid] = nsecs;", "}",
        "tracepoint:syscalls:sys_exit_write /@start[tid]/ {",
        "@write_latency_us = hist((nsecs - @start[tid]) / 1000);", "delete(@start[tid]);", "}",
        "tracepoint:sched:sched_process_exit /tid == {{PID}}/ {", "exit();", "}"}},
      {"fsync_latency",
       {"tracepoint:syscalls:sys_enter_fsync /pid == {{PID}}/ {", "@start[tid] = nsecs;", "}",
        "tracepoint:syscalls:sys_exit_fsync /@start[tid]/ {",
        "@fsync_latency_us = hist((nsecs - @start[tid]) / 1000);", "delete(@start[tid]);", "}",
        "tracepoint:sched:sched_process_exit /tid == {{PID}}/ {", "exit();", "}"}},
      {"wakeup_latency",
       {"tracepoint:sched:sched_waking /args->pid == {{PID}} || pid == {{PID}}/ {",
        "@woken[args->pid] = nsecs;", "}",
        "tracepoint:sched:sched_switch /@woken[args->next_pid]/ {",
        "@wakeup_latency_us = hist((nsecs - @woken[args->next_pid]) / 1000);",
        "delete(@woken[args->next_pid]);", "}",
        "tracepoint:sched:sched_process_exit /tid == {{PID}}/ {", "exit();", "}"}},
      {"cpu_migrations",
       {"tracepoint:sched:sched_migrate_task /args->pid == {{PID}}/ {",
        "@migrations[args->pid] = count();", "@dest_cpu[args->dest_cpu] = count();", "}",
        "tracepoint:sched:sched_process_exit /tid == {{PID}}/ {", "exit();", "}"}},
  };
  const auto SCRIPTS = bundledScripts();
  for (const auto& [NAME, LINES] : EXPECTED) {
    ASSERT_EQ(SCRIPTS.count(NAME), 1U) << NAME;
    EXPECT_EQ(codeLines(SCRIPTS.at(NAME)), LINES) << NAME;
  }
}

/** @test Ends every script only when the traced process's main thread exits */
TEST(BundledBpfScriptsTest, ExitProbeMatchesTheMainThreadOnly) {
  const auto SCRIPTS = bundledScripts();
  ASSERT_GE(SCRIPTS.size(), 4U);
  for (const auto& [NAME, TEXT] : SCRIPTS) {
    const auto PROBES = linesStartingWith(TEXT, "tracepoint:sched:sched_process_exit");
    ASSERT_EQ(PROBES.size(), 1U) << NAME;
    EXPECT_EQ(PROBES[0], "tracepoint:sched:sched_process_exit /tid == {{PID}}/ {") << NAME;
  }
}

/** @test Records wakeup latency in the waking thread, on sched_waking */
TEST(BundledBpfScriptsTest, WakeupLatencyRecordsInTheWaker) {
  const auto SCRIPTS = bundledScripts();
  ASSERT_EQ(SCRIPTS.count("wakeup_latency"), 1U);
  const std::string& text = SCRIPTS.at("wakeup_latency");
  const auto WAKING = linesStartingWith(text, "tracepoint:sched:sched_waking");
  ASSERT_EQ(WAKING.size(), 1U) << text;
  EXPECT_EQ(WAKING[0], "tracepoint:sched:sched_waking /args->pid == {{PID}} || pid == {{PID}}/ {");
  EXPECT_TRUE(linesStartingWith(text, "tracepoint:sched:sched_wakeup ").empty()) << text;
}
