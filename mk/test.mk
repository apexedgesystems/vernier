# ==============================================================================
# mk/test.mk - Test execution
#
# CTest wrappers by test class. Every CTest entry is labelled with one class,
# unit or component, and rig beside it where it needs a rig
# (cmake/vernier/Testing.cmake):
#   unit       one unit in isolation, its collaborators values or stand-ins the
#              test controls: about 1 s a test at most, a whole unit program in
#              seconds. make test (serial) and make testp (parallel) run them,
#              and so do make verify and CI on every pull request.
#   component  a component through its real protocol, or an integration (real
#              tools, consumer builds, a benchmark end to end): about 10 s a
#              test. make test-component runs them, and so does the nightly
#              workflow on main (mk/checks.mk).
#   rig        needs hardware, privileges or a device a hosted runner lacks.
#              make test-rig runs them, on a host that has it; no other lane.
# The times are guidance for review, never enforced: no test fails for its
# time, and each lane ends by listing its slowest tests. Supports serial and
# parallel execution with TTY output and logging.
#
# Note: Performance tests (ptst/) are not in CTest. Run them directly:
#   ./build/native-linux-release/bin/ptests/BenchmarkCPU_PTEST
#   ./build/native-linux-release/bin/ptests/BenchmarkGPU_PTEST
# ==============================================================================

ifndef TEST_MK_GUARD
TEST_MK_GUARD := 1

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------
# Note: Tests run on native host builds only. Cross-compiled targets (Jetson,
# RPi) require on-device execution.

# Uses BUILD_DIR and NUM_JOBS from common.mk

# Test labels (must match CMake test properties)
COVERAGE_LABEL  ?= Coverage
TIMING_LABEL    ?= Timing
UNIT_LABEL      ?= unit
COMPONENT_LABEL ?= component
RIG_LABEL       ?= rig

# Log files
TEST_LOG ?= ctest.log

# How many of its slowest tests a lane lists at its end
TEST_SLOWEST ?= 10

# Python tools directory
PY_TOOLS_DIR := tools/py

# Rust tools: the cargo target folder test-rust and lint-rust share, so the
# lint reuses what the tests built
RUST_TARGET_DIR ?= $(CURDIR)/$(BUILD_DIR)/rust-test-target

# Heap-profiling lanes: the debug preset with tcmalloc linked, in a tree of its
# own. It is the one configuration where gperf captures the CPU and the heap at
# once and where heaptrack's doctor row names tcmalloc. Its two lanes run every
# case whose expectation depends on whether tcmalloc is linked; the default
# tree runs the same cases without it, and everything else. make test-heap runs
# the unit cases, TestBench's, on every pull request; make test-heap-component
# runs the component cases in the nightly workflow: those among TestBench's,
# which the unit lane leaves out, and the readiness fixture runs and the
# command-line case, each a benchmark run end to end. The lists are
# space-separated: gtest patterns for TestBench, for the component cases among
# them and for the fixture run, then CTest names. Each must select a test, so
# a renamed suite fails its lane instead of leaving it; no list may be empty,
# and the unit lane's exclusions must leave a test to run.
HEAP_BUILD_DIR      ?= build/native-linux-debug-heap
HEAP_TEST_FILTERS   ?= GperfLifecycleTest.* GperfProfileReader.* TcmallocOptInTest.* \
                       TcmallocOptInDeathTest.* GperfCheckTest.* \
                       GperfSamplingCheck.HeapRefusalsInTheBuildsOrder
HEAP_TEST_COMPONENT ?= GperfLifecycleTest.DestroyedWhileCapturingStopsTheCapture \
                       GperfLifecycleTest.AnalysisLeavesOutTheRowsOnEverySample \
                       GperfCheckTest.PlanCarriesTheAnalysisDecision
HEAP_RUN_FILTERS    ?= ReadinessFixtureRun.HeaptrackUnwrappedFails ReadinessFixtureRun.Gperf*
HEAP_CTEST_TESTS    ?= ReadinessCli.GperfHeapWithoutSupport

# ------------------------------------------------------------------------------
# CTest Command Presets
# ------------------------------------------------------------------------------
# A lane whose selection matches no test fails (--no-tests=error: CTest exits
# 8): a mistyped label or a tree without tests is not a passing run. testp's
# selection is its two passes together, and either pass may match none: it
# lists the whole unit class first and stops as --no-tests=error does only when
# that holds no test. Each label regex is anchored, so a label is matched whole.

# The unit class leaves out the other classes' labels and the coverage runs, so
# a test with no class label runs with the unit tests.
UNIT_EXCLUDE := $(COVERAGE_LABEL)|$(COMPONENT_LABEL)|$(RIG_LABEL)

# The unit class, serial execution
# Note: Perf tests are not in CTest (use bin/ptests/* directly)
CTEST_ALL_SERIAL := ctest \
  -LE "^($(UNIT_EXCLUDE))$$" \
  -j1 --no-tests=error --output-on-failure

# The unit class except Timing, parallel execution (testp's first pass, which
# may match none)
CTEST_ALL_PARALLEL := ctest \
  -LE "^($(UNIT_EXCLUDE)|$(TIMING_LABEL))$$" \
  -j$(NUM_JOBS) --no-tests=ignore --output-on-failure

# The unit class's Timing tests, serial execution (testp's second pass, which
# may match none)
CTEST_TIMING_SERIAL := ctest \
  -L "^$(TIMING_LABEL)$$" -LE "^($(UNIT_EXCLUDE))$$" \
  -j1 --no-tests=ignore --output-on-failure

# The component class, rig tests aside, parallel execution
CTEST_COMPONENT := ctest \
  -L "^$(COMPONENT_LABEL)$$" -LE "^($(COVERAGE_LABEL)|$(RIG_LABEL))$$" \
  -j$(NUM_JOBS) --no-tests=error --output-on-failure

# The rig tests of both classes, serial execution
CTEST_RIG := ctest \
  -L "^$(RIG_LABEL)$$" -LE "^$(COVERAGE_LABEL)$$" \
  -j1 --no-tests=error --output-on-failure

# ------------------------------------------------------------------------------
# Internal Helpers
# ------------------------------------------------------------------------------

# Lists a lane's slowest tests, information only
LANE_REPORT := python3 "$(BUILD_TOOLS)/py/bin/lane-report.py"

# Runs GoogleTest programs on named selections or on their cases of one class
# (mk/sanitizers.mk), or CTest entries by name
RUN_SELECTION := python3 "$(BUILD_TOOLS)/py/bin/run-selection.py"

# A lane log's header and footer (outputs to stdout, caller handles tee)
# Usage: $(call _test_header,title)
#        $(call _test_footer,summary,logfile)
_test_rule_top    := ============================================================
_test_rule_bottom := ------------------------------------------------------------

define _test_header
printf '%s\nctest: %s\ndir: %s\n%s\n' "$(_test_rule_top)" "$(1)" "$$PWD" "$(_test_rule_bottom)"
endef

define _test_footer
printf '%s\ndone: %s\nlog: %s\n%s\n' "$(_test_rule_bottom)" "$(1)" "$(2)" "$(_test_rule_top)"
endef

# Space-separated gtest patterns as one filter field.
_gtest_join = $(subst $(_space),:,$(strip $(1)))

# Fail, naming the variable, when a selection list is empty: a target would
# otherwise run nothing from it and pass. Checked before anything is built.
# Usage: $(call _require_list,VAR,$(VAR))
_require_list = $(if $(strip $(2)),true,\
  printf '%s is empty: the selection names nothing\n' '$(1)' >&2; exit 1)

# The JSON report each program of program[=pattern[:pattern...]] words writes,
# <program>.json, by the program's name without its folder
_selection_reports = $(foreach t,$(1),$(notdir $(firstword $(subst =, ,$(t)))).json)

# ------------------------------------------------------------------------------
# Targets
# ------------------------------------------------------------------------------

# Unit tests (serial) - excludes the component, rig and Coverage labels; ends
# with the slowest
test: debug
	$(call log,test,Running the unit tests (serial))
	@cd "$(BUILD_DIR)" && : > "$(TEST_LOG)"
	@cd "$(BUILD_DIR)" && $(call _test_header,UNIT (serial) - excluding: $(UNIT_EXCLUDE)) \
	  | tee -a "$(TEST_LOG)"
	@cd "$(BUILD_DIR)" && $(call with_lib_path,$(CTEST_ALL_SERIAL)) 2>&1 | tee -a "$(TEST_LOG)"
	@cd "$(BUILD_DIR)" && $(LANE_REPORT) slowest '$(TEST_SLOWEST)' --ctest-log "$(TEST_LOG)" \
	  | tee -a "$(TEST_LOG)"
	@cd "$(BUILD_DIR)" && $(call _test_footer,unit (serial),$(TEST_LOG)) | tee -a "$(TEST_LOG)"

# Unit tests in parallel - runs the non-timing ones parallel, then the timing
# ones serial; either may select none, both may not, and a failed test in the
# first stops the lane before the second; ends with the slowest of both. The
# unit class is listed first: when it holds no test, make test's command runs
# it, and CTest stops the lane with "No tests were found!!!" and status 8.
# grep reads the whole listing: with -q it leaves at the match, ctest dies
# writing the rest, and under pipefail that reads as an empty class.
testp: debug
	$(call log,test,Running the unit tests (parallel + timing serial))
	@cd "$(BUILD_DIR)" && : > "$(TEST_LOG)"
	@cd "$(BUILD_DIR)" && $(CTEST_ALL_SERIAL) -N | grep '^Total Tests: [1-9]' > /dev/null \
	  || $(CTEST_ALL_SERIAL) 2>&1 | tee -a "$(TEST_LOG)"
	@cd "$(BUILD_DIR)" && $(call _test_header,UNIT NON-TIMING (parallel -j$(NUM_JOBS))) \
	  | tee -a "$(TEST_LOG)"
	@cd "$(BUILD_DIR)" && $(call with_lib_path,$(CTEST_ALL_PARALLEL)) 2>&1 \
	  | tee -a "$(TEST_LOG)"
	@cd "$(BUILD_DIR)" && printf '\n' | tee -a "$(TEST_LOG)"
	@cd "$(BUILD_DIR)" && $(call _test_header,UNIT TIMING (serial)) | tee -a "$(TEST_LOG)"
	@cd "$(BUILD_DIR)" && $(call with_lib_path,$(CTEST_TIMING_SERIAL)) 2>&1 \
	  | tee -a "$(TEST_LOG)"
	@cd "$(BUILD_DIR)" && $(LANE_REPORT) slowest '$(TEST_SLOWEST)' --ctest-log "$(TEST_LOG)" \
	  | tee -a "$(TEST_LOG)"
	@cd "$(BUILD_DIR)" && $(call _test_footer,unit parallel + timing,$(TEST_LOG)) \
	  | tee -a "$(TEST_LOG)"

# Component tests (parallel) - excludes the rig and Coverage labels; ends with
# the slowest. The nightly workflow runs them on main (mk/checks.mk); no pull
# request does.
test-component: debug
	$(call log,test,Running the component tests (parallel))
	@cd "$(BUILD_DIR)" && : > "$(TEST_LOG)"
	@cd "$(BUILD_DIR)" && $(call _test_header,COMPONENT (parallel -j$(NUM_JOBS)) - excluding: \
	  $(RIG_LABEL)|$(COVERAGE_LABEL)) | tee -a "$(TEST_LOG)"
	@cd "$(BUILD_DIR)" && $(call with_lib_path,$(CTEST_COMPONENT)) 2>&1 | tee -a "$(TEST_LOG)"
	@cd "$(BUILD_DIR)" && $(LANE_REPORT) slowest '$(TEST_SLOWEST)' --ctest-log "$(TEST_LOG)" \
	  | tee -a "$(TEST_LOG)"
	@cd "$(BUILD_DIR)" && $(call _test_footer,component (parallel),$(TEST_LOG)) \
	  | tee -a "$(TEST_LOG)"

# Rig tests (serial) - the tests labelled rig, of either class, which need
# hardware, privileges or a device a hosted runner lacks; where it is missing
# they skip. Run on a rig host; ends with the slowest.
test-rig: debug
	$(call log,test,Running the rig tests (serial))
	@cd "$(BUILD_DIR)" && : > "$(TEST_LOG)"
	@cd "$(BUILD_DIR)" && $(call _test_header,RIG (serial) - excluding: $(COVERAGE_LABEL)) \
	  | tee -a "$(TEST_LOG)"
	@cd "$(BUILD_DIR)" && $(call with_lib_path,$(CTEST_RIG)) 2>&1 | tee -a "$(TEST_LOG)"
	@cd "$(BUILD_DIR)" && $(LANE_REPORT) slowest '$(TEST_SLOWEST)' --ctest-log "$(TEST_LOG)" \
	  | tee -a "$(TEST_LOG)"
	@cd "$(BUILD_DIR)" && $(call _test_footer,rig (serial),$(TEST_LOG)) | tee -a "$(TEST_LOG)"

# Configure the heap-profiling tree, for both heap lanes.
define _heap_configure
	$(call log,test,Configuring the heap-profiling tree ($(HEAP_BUILD_DIR)))
	@cmake --preset $(HOST_DEBUG_PRESET) -B "$(HEAP_BUILD_DIR)" $(CMAKE_VERBOSE_FLAG) \
	  -DVERNIER_LINK_TCMALLOC=ON -DVERNIER_BUILD_GPU=OFF -DVERNIER_BUILD_TOOLS=OFF
endef

# Allocator-dependent unit tests, built with tcmalloc (VERNIER_LINK_TCMALLOC=ON):
# gperf's lifecycle, reader, check and sampling cases (the captures of both
# kinds at once included) and the tcmalloc opt-in cases, in the gtest selection
# above, without its component cases. Builds TestBench, with the helper program
# its watchdog cases run. Every pull request runs it (ci.yml's C++ job).
test-heap:
	@$(call _require_list,HEAP_TEST_FILTERS,$(HEAP_TEST_FILTERS))
	@$(call _require_list,HEAP_TEST_COMPONENT,$(HEAP_TEST_COMPONENT))
	$(_heap_configure)
	$(call log,test,Building TestBench with tcmalloc)
	@cmake --build "$(HEAP_BUILD_DIR)" -j$(NUM_JOBS) --target TestBench
	$(call log,test,Running the heap-profiling unit tests)
	@cd "$(HEAP_BUILD_DIR)" && $(RUN_SELECTION) patterns \
	  'TestBench=$(call _gtest_join,$(HEAP_TEST_FILTERS) $(addprefix -,$(HEAP_TEST_COMPONENT)))'
	@cd "$(HEAP_BUILD_DIR)" && $(LANE_REPORT) slowest '$(TEST_SLOWEST)' TestBench.json

# Allocator-dependent component tests in the same tree: TestBench's component
# gperf cases and the gperf and heaptrack readiness fixture runs, in the gtest
# selections above, and the command-line heap case through CTest. Builds only
# what they need. The nightly workflow runs it (mk/checks.mk); no pull request
# does.
test-heap-component:
	@$(call _require_list,HEAP_TEST_COMPONENT,$(HEAP_TEST_COMPONENT))
	@$(call _require_list,HEAP_RUN_FILTERS,$(HEAP_RUN_FILTERS))
	@$(call _require_list,HEAP_CTEST_TESTS,$(HEAP_CTEST_TESTS))
	$(_heap_configure)
	$(call log,test,Building TestBench and the readiness fixture run with tcmalloc)
	@cmake --build "$(HEAP_BUILD_DIR)" -j$(NUM_JOBS) --target TestBench TestBenchReadinessRun \
	  ReadinessFixtureTarget ReadinessCustomMainTarget
	$(call log,test,Running the heap-profiling component tests)
	@cd "$(HEAP_BUILD_DIR)" && $(RUN_SELECTION) patterns \
	  'TestBench=$(call _gtest_join,$(HEAP_TEST_COMPONENT))' \
	  'TestBenchReadinessRun=$(call _gtest_join,$(HEAP_RUN_FILTERS))'
	@cd "$(HEAP_BUILD_DIR)" && : > "$(TEST_LOG)"
	@cd "$(HEAP_BUILD_DIR)" && $(RUN_SELECTION) ctest --log "$(TEST_LOG)" '$(HEAP_CTEST_TESTS)'
	@cd "$(HEAP_BUILD_DIR)" && $(LANE_REPORT) slowest '$(TEST_SLOWEST)' \
	  --ctest-log "$(TEST_LOG)" TestBench.json TestBenchReadinessRun.json

# ------------------------------------------------------------------------------
# CUDA lane
# ------------------------------------------------------------------------------
# Every CUDA target compiled and linked in the shipped configuration (the debug
# preset, the GPU, CUPTI and NVML on, the tools off) in build/cuda-check, which
# must have compiled the CUPTI and NVML collection paths; then the cases that
# need no device, in build/cuda-check-nonvml, built without NVML: a
# program linked to NVML cannot start without the driver's libnvidia-ml.so.1,
# and the CUDA images carry only its link stub. A selected case that skips
# fails the lane. Every pull request runs it, in the CUDA build image; the GPU
# programs' component and rig tests, which need a device or a tool, run under
# make test-rig on a GPU host. The CUDA launcher is named on the configure line
# because the preset's build acceleration sets it only once CUDA is known,
# which a new tree is not.
CUDA_TARGETS ?= bench_cuda NvtxRangeRecorder demo_example_saxpy TestBenchGpu TestBenchNsight \
  TestBenchNsightRange TestDemoKernelColumns TestDemoComputeSanitizer TestDemoNvtxRanges \
  TestDemoTranspose TestDemoBankConflicts TestDemoSaxpy BenchDemo_Gpu_01_GpuBasicWorkflow \
  BenchDemo_Gpu_02_NsightProfiler BenchDemo_Gpu_03_SharedMemoryOpt \
  BenchDemo_Gpu_04_ComputeSanitizerProfiler BenchDemo_Gpu_05_NvtxAnnotation BenchmarkGPU_PTEST \
  ReadinessGpuMainTarget
CUDA_NODEVICE_TARGETS ?= TestBenchNsight TestBenchNsightRange TestBenchReadinessRun
CUDA_NODEVICE_TESTS ?= TestBenchNsight=* TestBenchNsightRange=NsightRangeTest.* \
  TestBenchReadinessRun=ReadinessFixtureRun.LimitsNoGpuMeasurementReachedFailTheRun

_cuda_check_needs_nvcc = cuda-check needs the CUDA toolkit (nvcc), which this environment \
  lacks: run it in the CUDA build image, docker compose -f docker-compose.yml -f \
  docker-compose.ci-cache.yml run --rm -T ci-build-cuda make cuda-check
_cuda_check_no_cupti = cuda-check: CuptiCollector.cu was not compiled with CUPTI
_cuda_check_no_nvml  = cuda-check: PerfGpuHarness.cu was not compiled with NVML

cuda-check:
	@$(call _require_list,CUDA_TARGETS,$(CUDA_TARGETS))
	@$(call _require_list,CUDA_NODEVICE_TARGETS,$(CUDA_NODEVICE_TARGETS))
	@$(call _require_list,CUDA_NODEVICE_TESTS,$(CUDA_NODEVICE_TESTS))
	@command -v nvcc >/dev/null 2>&1 \
	  || { printf '%s\n' '$(_cuda_check_needs_nvcc)' >&2; exit 1; }
	$(call log,cuda,Configuring build/cuda-check in the shipped configuration)
	@cmake --preset $(HOST_DEBUG_PRESET) -B build/cuda-check --fresh $(CMAKE_VERBOSE_FLAG) \
	  -DVERNIER_BUILD_TOOLS=OFF -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache
	$(call log,cuda,Building every CUDA target)
	@cmake --build build/cuda-check -j$(NUM_JOBS) --target $(CUDA_TARGETS)
	@grep -qE '"command": .*-DCOMPAT_CUPTI_AVAILABLE=1 .*CuptiCollector\.cu' \
	  build/cuda-check/compile_commands.json \
	  || { printf '%s\n' '$(_cuda_check_no_cupti)' >&2; exit 1; }
	@grep -qE '"command": .*-DCOMPAT_NVML_AVAILABLE=1 .*PerfGpuHarness\.cu' \
	  build/cuda-check/compile_commands.json \
	  || { printf '%s\n' '$(_cuda_check_no_nvml)' >&2; exit 1; }
	$(call log,cuda,Configuring build/cuda-check-nonvml without NVML)
	@cmake --preset $(HOST_DEBUG_PRESET) -B build/cuda-check-nonvml --fresh \
	  $(CMAKE_VERBOSE_FLAG) -DVERNIER_BUILD_TOOLS=OFF -DVERNIER_USE_NVML=OFF \
	  -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache
	@cmake --build build/cuda-check-nonvml -j$(NUM_JOBS) --target $(CUDA_NODEVICE_TARGETS)
	$(call log,cuda,Running the cases that need no device)
	@cd build/cuda-check-nonvml && $(RUN_SELECTION) patterns --no-skips '$(CUDA_NODEVICE_TESTS)'
	@cd build/cuda-check-nonvml && $(LANE_REPORT) slowest '$(TEST_SLOWEST)' \
	  $(call _selection_reports,$(CUDA_NODEVICE_TESTS))

.PHONY: cuda-check

# Python tools unit tests (runs from source, no build dependency), with the
# build tools' tests (tools/build/py/tests)
# Note: Run 'cd tools/py && poetry install' first if deps are missing
test-py:
	$(call log,test,Running Python tools tests)
	@cd "$(PY_TOOLS_DIR)" && poetry install --quiet \
	  && poetry run pytest -v tests ../build/py/tests

# Rust tools unit tests. Inherit CARGO_HOME (the dev image bakes an offline-ready
# registry cache; locally it is ~/.cargo) so tests reuse the shared crate cache
# instead of re-downloading into a per-build throwaway. The compiled test
# artifacts still isolate to the per-build target dir.
test-rust:
	$(call log,test,Running Rust tools tests)
	@cd tools/rust && cargo test --target-dir "$(RUST_TARGET_DIR)"

# Rust tools lint: clippy over every target (the library, the binary and the
# tests) with the default features, every warning an error, the lockfile
# kept, in test-rust's target folder. ci.yml's Rust job runs it after the
# tests, and so does make verify.
lint-rust:
	$(call log,lint,Running clippy over the Rust tools (warnings are errors))
	@cd tools/rust && cargo clippy --locked --all-targets --target-dir "$(RUST_TARGET_DIR)" \
	  -- -D warnings

# ------------------------------------------------------------------------------
# Phony Declarations
# ------------------------------------------------------------------------------

.PHONY: test testp test-component test-rig test-heap test-heap-component test-py test-rust lint-rust

endif  # TEST_MK_GUARD
