/**
 * @file GpuBenchConsumer.cu
 * @brief A GPU benchmark as a consumer of the installed package writes it:
 * the two convenience headers, one kernel measured on the device, and the
 * supplied GPU main.
 *
 * Built once per include style, like BenchConsumer.cpp, against
 * vernier::bench and vernier::bench_cuda alone. Two cases:
 *  - InstallConsumerGpu.Count measures a kernel that counts its own launches,
 *    and fails unless the device ran every launch the harness timed;
 *  - InstallConsumerGpuRow.NamesTheGpu reads the CSV row an earlier run of
 *    Count wrote, from the file GPU_CONSUMER_CSV names, and fails unless the
 *    row names the GPU and gives its compute capability. The CSV listener
 *    writes its file out when the program exits, so a run cannot read its own
 *    row; without the variable the case fails.
 *
 * Usage: gpu_bench_consumer_<style> --cycles <n> --repeats <n> --csv <file>
 *          --gtest_filter=InstallConsumerGpu.*
 *        GPU_CONSUMER_CSV=<file> gpu_bench_consumer_<style>
 *          --gtest_filter=InstallConsumerGpuRow.*
 */

#if defined(VERNIER_CONSUMER_QUALIFIED_INCLUDES)
#include "src/bench/inc/Perf.hpp"
#include "src/bench/inc/PerfGpu.hpp"
#else
#include "Perf.hpp"
#include "PerfGpu.hpp"
#endif

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdlib>

#include <algorithm>
#include <fstream>
#include <string>
#include <vector>

namespace {

/** @brief Counts its own launch: one thread adds one. */
__global__ void countLaunch(unsigned* launches) { *launches += 1; }

/** @brief The cells of one CSV line; no cell the benchmark writes holds a comma. */
std::vector<std::string> cells(const std::string& line) {
  std::vector<std::string> out;
  std::size_t start = 0;
  for (std::size_t comma = line.find(','); comma != std::string::npos;
       comma = line.find(',', start)) {
    out.push_back(line.substr(start, comma - start));
    start = comma + 1;
  }
  out.push_back(line.substr(start));
  return out;
}

/** @brief True for "<major>.<minor>", both whole numbers. */
bool isMajorMinor(const std::string& text) {
  const auto DIGITS = [](const std::string& part) {
    return !part.empty() && part.find_first_not_of("0123456789") == std::string::npos;
  };
  const std::size_t DOT = text.find('.');
  return DOT != std::string::npos && DIGITS(text.substr(0, DOT)) && DIGITS(text.substr(DOT + 1));
}

} // namespace

PERF_GPU_TEST(InstallConsumerGpu, Count) {
  PERF_GPU_GUARD(perf);

  unsigned* launches = nullptr;
  ASSERT_EQ(cudaMalloc(&launches, sizeof(unsigned)), cudaSuccess);
  ASSERT_EQ(cudaMemset(launches, 0, sizeof(unsigned)), cudaSuccess);

  const vernier::bench::PerfGpuResult RESULT =
      perf.cudaKernel([&](cudaStream_t s) { countLaunch<<<1, 1, 0, s>>>(launches); }, "count")
          .measure();

  unsigned counted = 0;
  ASSERT_EQ(cudaMemcpy(&counted, launches, sizeof(unsigned), cudaMemcpyDeviceToHost), cudaSuccess);
  cudaFree(launches);
  const auto TIMED = static_cast<unsigned>(perf.cycles() * perf.repeats());
  EXPECT_GE(counted, TIMED) << "the device ran " << counted << " launches of the " << TIMED
                            << " the harness timed (" << perf.cycles() << " cycles x "
                            << perf.repeats() << " repeats)";
  EXPECT_GT(RESULT.kernelTimeUs, 0.0) << "the harness timed no kernel";
}

TEST(InstallConsumerGpuRow, NamesTheGpu) {
  const char* const PATH = std::getenv("GPU_CONSUMER_CSV");
  ASSERT_NE(PATH, nullptr) << "GPU_CONSUMER_CSV names no CSV file: run this case after a run of "
                              "Count, the variable naming that run's --csv file";
  std::ifstream in(PATH);
  ASSERT_TRUE(in) << PATH << ": cannot be read";
  std::string line;
  std::getline(in, line);
  const std::vector<std::string> HEADER = cells(line);
  std::vector<std::string> row;
  while (std::getline(in, line)) {
    if (line.rfind("InstallConsumerGpu.Count,", 0) == 0) {
      row = cells(line);
    }
  }
  ASSERT_FALSE(row.empty()) << PATH << ": no InstallConsumerGpu.Count row";
  ASSERT_EQ(row.size(), HEADER.size())
      << PATH << ": the row has another cell count than the header";

  const auto COLUMN = [&HEADER](const char* name) {
    return static_cast<std::size_t>(std::find(HEADER.begin(), HEADER.end(), name) - HEADER.begin());
  };
  const std::size_t MODEL = COLUMN("gpuModel");
  const std::size_t CAPABILITY = COLUMN("computeCapability");
  ASSERT_LT(MODEL, HEADER.size()) << PATH << ": no gpuModel column";
  ASSERT_LT(CAPABILITY, HEADER.size()) << PATH << ": no computeCapability column";
  EXPECT_FALSE(row[MODEL].empty()) << PATH << ": the row names no GPU";
  EXPECT_TRUE(isMajorMinor(row[CAPABILITY]))
      << PATH << ": the row gives no compute capability ('" << row[CAPABILITY] << "')";
}

PERF_GPU_MAIN()
