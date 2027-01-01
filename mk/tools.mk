# ==============================================================================
# mk/tools.mk - Static analysis and CLI tool builds
#
# Analyzes the C and C++ sources with scan-build. Builds the C++, Rust and
# Python tools, and checks that a build made them.
# ==============================================================================

ifndef TOOLS_MK_GUARD
TOOLS_MK_GUARD := 1

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------
# Uses BUILD_DIR, LLVM_VER and NUM_JOBS from common.mk

# ------------------------------------------------------------------------------
# Tool Build Targets
# ------------------------------------------------------------------------------

# Build all tools (C++, Rust, Python)
tools: tools-cpp tools-rust tools-py
	$(call log,tools,All tools built)

# Build C++ tools only (skips if no vernier_cpp_tools target exists)
tools-cpp: prep
	@test -f "$(BUILD_DIR)/CMakeCache.txt" \
	  || cmake --preset $(HOST_DEBUG_PRESET) $(CMAKE_VERBOSE_FLAG)
	@cd "$(BUILD_DIR)" && if ninja -t query vernier_cpp_tools >/dev/null 2>&1; then \
	  printf '[tools] Building C++ tools\n'; ninja vernier_cpp_tools; \
	else printf '[tools] No C++ tools to build\n'; fi

# Build Rust tools only (skips if no target exists)
tools-rust: prep
	@test -f "$(BUILD_DIR)/CMakeCache.txt" \
	  || cmake --preset $(HOST_DEBUG_PRESET) $(CMAKE_VERBOSE_FLAG)
	@cd "$(BUILD_DIR)" && if ninja -t query vernier_rust_tools >/dev/null 2>&1; then \
	  printf '[tools] Building Rust tools\n'; ninja vernier_rust_tools; \
	else printf '[tools] No Rust tools to build\n'; fi

# Build Python tools only (skips if no target exists)
tools-py: prep
	@test -f "$(BUILD_DIR)/CMakeCache.txt" \
	  || cmake --preset $(HOST_DEBUG_PRESET) $(CMAKE_VERBOSE_FLAG)
	@cd "$(BUILD_DIR)" && if ninja -t query vernier_py_tools >/dev/null 2>&1; then \
	  printf '[tools] Building Python tools\n'; ninja vernier_py_tools; \
	else printf '[tools] No Python tools to build\n'; fi

# Check that a build made the CLI tools, naming each one missing: the debug
# tree after make debug unless TOOLS_CHECK_DIR names another. It runs no
# test; ci.yml's C++ job and make verify run it on every pull request, after
# the debug build.
TOOLS_CHECK_DIR   ?= $(HOST_DEBUG_DIR)
TOOLS_CHECK_FILES ?= bin/tools/rust/bench bin/tools/py/bench-plot

tools-check:
	@$(call _require_list,TOOLS_CHECK_FILES,$(TOOLS_CHECK_FILES))
	@head -c1 -- $(foreach f,$(TOOLS_CHECK_FILES),"$(TOOLS_CHECK_DIR)/$(f)") > /dev/null
	$(call log,tools,Every tool is built under $(TOOLS_CHECK_DIR))

.PHONY: tools-check

# ------------------------------------------------------------------------------
# Static Analysis
# ------------------------------------------------------------------------------
# make static builds the project under Clang's scan-build, which compiles each
# C and C++ source with the compiler make debug uses and then analyzes it; the
# CUDA sources, which nvcc compiles, are not analyzed. The build has a tree of
# its own, so the debug tree is not touched, and every run builds all of it
# without the compiler cache: an object already built or cached is not analyzed.
# A finding fails the target, its report kept in the tree's reports/, and so
# does a run that analyzed no source; otherwise the tree's unit tests run.

STATIC_BUILD_DIR ?= build/static

# The name the images install scan-build by, or a host's plain one
SCAN_BUILD ?= $(shell command -v scan-build-$(LLVM_VER) || command -v scan-build)

_static_needs_scan_build = static needs scan-build: install clang-tools-$(LLVM_VER), or name the \
  program with SCAN_BUILD=<path>

# scan-build stands in for the compiler through CC and CXX. These settings
# follow CMAKE_EXTRA_ARGS, so none there takes its place: not another compiler,
# set by itself, by a preset or by a toolchain file, nor a launcher, such as a
# compiler cache, that gives back an object without analyzing its source.
_scan_build = "$(SCAN_BUILD)" --use-cc=clang-$(LLVM_VER) --use-c++=clang++-$(LLVM_VER)
_scan_build_settings = -UCMAKE_C_COMPILER -UCMAKE_CXX_COMPILER -DCMAKE_TOOLCHAIN_FILE= \
  -DCMAKE_C_COMPILER_LAUNCHER= -DCMAKE_CXX_COMPILER_LAUNCHER=

static:
	@command -v "$(SCAN_BUILD)" >/dev/null 2>&1 \
	  || { printf '%s\n' '$(_static_needs_scan_build)' >&2; exit 1; }
	$(call log,static,Configuring $(STATIC_BUILD_DIR) for scan-build)
	@$(_scan_build) cmake --fresh -DCMAKE_BUILD_TYPE=Debug -DVERNIER_USE_CCACHE=OFF \
	  $(CMAKE_VERBOSE_FLAG) $(CMAKE_EXTRA_ARGS) $(_scan_build_settings) \
	  -B "$(STATIC_BUILD_DIR)" -S . -G Ninja
	$(call log,static,Building and analyzing every C and C++ source)
	@rm -rf "$(STATIC_BUILD_DIR)/reports"
	@$(_scan_build) --status-bugs --keep-empty -plist-html -o "$(STATIC_BUILD_DIR)/reports" \
	  cmake --build "$(STATIC_BUILD_DIR)" --clean-first -j$(NUM_JOBS)
	$(call log,static,Compilations analyzed without a finding:)
	@find "$(STATIC_BUILD_DIR)/reports" -name '*.plist' | grep -c .
	$(call log,static,Running the unit tests to verify the build)
	@cd "$(STATIC_BUILD_DIR)" && $(call with_lib_path,$(CTEST_ALL_SERIAL))

# ------------------------------------------------------------------------------
# Phony Declarations
# ------------------------------------------------------------------------------

.PHONY: static tools tools-cpp tools-py tools-rust

endif  # TOOLS_MK_GUARD
