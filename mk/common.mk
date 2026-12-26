# ==============================================================================
# mk/common.mk - Shared configuration and utilities
#
# Provides common variables, logging helpers, and environment wrappers used
# across all Vernier Makefile modules.
# ==============================================================================

ifndef COMMON_MK_GUARD
COMMON_MK_GUARD := 1

# ------------------------------------------------------------------------------
# Recipe Shell
# ------------------------------------------------------------------------------
# Recipes run under bash with pipefail and errexit so that a failure propagates
# through a logging pipeline: the test recipes pipe ctest into tee, and without
# pipefail the line's status would be tee's. A recipe that tolerates a status
# says so explicitly (`|| true`).
SHELL       := /bin/bash
.SHELLFLAGS := -o pipefail -ec

# ------------------------------------------------------------------------------
# Build Configuration
# ------------------------------------------------------------------------------

# Parallel jobs (auto-detect CPU count)
# Use nproc --all to ignore OMP_NUM_THREADS (set to 1 by NVIDIA containers)
NUM_JOBS ?= $(shell nproc --all 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)

# LLVM toolchain version
LLVM_VER ?= 21

# Default build directory (native debug)
BUILD_DIR ?= build/native-linux-debug

# Project version: the first VERSION x.y.z in CMakeLists.txt, project()'s
PROJECT_VERSION := $(word 2,$(shell grep -m1 -oE 'VERSION [0-9]+\.[0-9]+\.[0-9]+' CMakeLists.txt))
export PROJECT_VERSION

# The build tools the targets call (tools/build/README.md), by absolute path, as
# a recipe calls one from inside a build tree
BUILD_TOOLS := $(CURDIR)/tools/build

# ------------------------------------------------------------------------------
# Logging Utilities
# ------------------------------------------------------------------------------
# Usage: $(call log,tag,message)
#   $(call log,build,Compiling sources...)
#   $(call log,test,Running unit tests)

define log
	@printf '[%s] %s\n' '$(1)' '$(2)'
endef

# Colored variants (optional, degrades gracefully)
# Usage: $(call log_ok,tag,message) - green
#        $(call log_warn,tag,message) - yellow
#        $(call log_err,tag,message) - red

TERM_GREEN  := $(shell printf '\033[32m')
TERM_YELLOW := $(shell printf '\033[33m')
TERM_RED    := $(shell printf '\033[31m')
TERM_RESET  := $(shell printf '\033[0m')

define log_ok
	@printf '$(TERM_GREEN)[%s]$(TERM_RESET) %s\n' '$(1)' '$(2)'
endef

define log_warn
	@printf '$(TERM_YELLOW)[%s]$(TERM_RESET) %s\n' '$(1)' '$(2)'
endef

define log_err
	@printf '$(TERM_RED)[%s]$(TERM_RESET) %s\n' '$(1)' '$(2)'
endef

# ------------------------------------------------------------------------------
# Environment Wrappers
# ------------------------------------------------------------------------------
# Usage: $(call with_lib_path,command)
#   Runs command with LD_LIBRARY_PATH set to include build/lib

define with_lib_path
env LD_LIBRARY_PATH="$$PWD/lib:$$LD_LIBRARY_PATH" $(1)
endef

# GoogleTest passes a run of no test, and CTest the entry that started it. A
# lane runs the whole of what it selects, so no recipe gets the caller's
# settings for sharding, repeats and disabled tests; run-selection.py leaves
# out the same ones.
unexport GTEST_TOTAL_SHARDS GTEST_SHARD_INDEX GTEST_REPEAT GTEST_ALSO_RUN_DISABLED_TESTS

# ------------------------------------------------------------------------------
# Path Utilities
# ------------------------------------------------------------------------------

# Check if a command exists
# Usage: $(call cmd_exists,command)
define cmd_exists
$(shell command -v $(1) >/dev/null 2>&1 && echo yes || echo no)
endef

# ------------------------------------------------------------------------------
# Text Utilities
# ------------------------------------------------------------------------------
# A space as a value, for the functions that split or join on it (the gtest
# selections in mk/test.mk, the nightly matrix in mk/checks.mk).

_empty :=
_space := $(_empty) $(_empty)

endif  # COMMON_MK_GUARD
