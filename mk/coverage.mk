# ==============================================================================
# mk/coverage.mk - Code coverage instrumentation and reporting
#
# LLVM source-based coverage using Clang: one HTML report, text summary and LCOV
# export over the code the test programs cover, in $(BUILD_DIR)/coverage. A
# failed test stops the target before the report; make -i coverage reports all
# the same.
# ==============================================================================

ifndef COVERAGE_MK_GUARD
COVERAGE_MK_GUARD := 1

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------
# Note: Coverage is native-only. Cross-compiled targets (Jetson, RPi)
# don't support host-side coverage instrumentation.

# Uses BUILD_DIR and LLVM_VER from common.mk

# ------------------------------------------------------------------------------
# Targets
# ------------------------------------------------------------------------------

# The run sets GTEST_FILTER so that every test runs, whatever the caller's
# environment selects: a program whose filter matches no test passes.
coverage: prep coverage-clean
	$(call log,coverage,Configuring with coverage instrumentation)
	@cmake -DCMAKE_BUILD_TYPE=Debug \
	       -DCMAKE_C_COMPILER=clang-$(LLVM_VER) \
	       -DCMAKE_CXX_COMPILER=clang++-$(LLVM_VER) \
	       -DENABLE_COVERAGE=ON \
	       -B"$(BUILD_DIR)" -S. -GNinja
	$(call log,coverage,Building)
	@cd "$(BUILD_DIR)" && ninja -j$(NUM_JOBS)
	$(call log,coverage,Running coverage tests)
	@cd "$(BUILD_DIR)" && $(call with_lib_path,GTEST_FILTER='*' ctest -L Coverage -j1 \
	  --no-tests=error --output-on-failure)
	$(call log,coverage,Generating the report)
	@cmake --build "$(BUILD_DIR)" --target coverage-report

coverage-clean:
	$(call log,coverage,Cleaning coverage artifacts)
	@rm -rf "$(BUILD_DIR)/coverage"
	@find "$(BUILD_DIR)" -name '*.profraw' -delete 2>/dev/null || true

# ------------------------------------------------------------------------------
# Phony Declarations
# ------------------------------------------------------------------------------

.PHONY: coverage coverage-clean

endif  # COVERAGE_MK_GUARD
