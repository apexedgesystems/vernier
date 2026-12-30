# ==============================================================================
# mk/tools.mk - CLI tool builds
#
# Builds the C++, Rust and Python tools, and checks that a build made them.
# ==============================================================================

ifndef TOOLS_MK_GUARD
TOOLS_MK_GUARD := 1

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------
# Uses BUILD_DIR from common.mk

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
# Phony Declarations
# ------------------------------------------------------------------------------

.PHONY: tools tools-cpp tools-py tools-rust

endif  # TOOLS_MK_GUARD
