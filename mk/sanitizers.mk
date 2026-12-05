# ==============================================================================
# mk/sanitizers.mk - Runtime sanitizer builds
#
# AddressSanitizer (ASan), ThreadSanitizer (TSan), and UndefinedBehaviorSanitizer
# (UBSan) for detecting memory errors, data races, and undefined behavior.
#
# Each target configures the debug preset into a tree of its own (build/asan,
# build/tsan, build/ubsan) with the GPU and the tools off, builds the programs of
# one named selection, and runs it there through sanitizer-lane.py
# (tools/build/README.md). A failing test, an empty list, a program with no case
# of the selection's class, a case of a program that the tree's CTest inventory
# gives no class, or any sanitizer report, whatever the caller sets in the
# runtime's options, fails the target; the run's output is kept in the tree's
# sanitizer.log (sanitizer-component.log for the component selection). The debug
# tree is not touched. make asan, make tsan and make ubsan run the unit
# selection, make asan-component the component one; every pull request runs make
# asan, and the nightly workflow (mk/checks.mk) runs make asan-component, make
# tsan and make ubsan. For the whole suite under a sanitizer, build the tree and
# run ctest in it.
# ==============================================================================

ifndef SANITIZERS_MK_GUARD
SANITIZERS_MK_GUARD := 1

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------
# Note: Sanitizers are native-only. Cross-compiled targets (Jetson, RPi)
# don't support runtime sanitizer instrumentation. The GPU stays off: nvcc
# compiles the host code of CUDA sources with its default host compiler (GCC),
# whose sanitizer runtimes do not pair with clang's.

# A selection names its programs: a program under bin/tests, or
# dtests/<program> for one under bin/dtests. Each runs on its cases of the
# selection's class, as the tree's CTest inventory labels them once the
# programs are built: a case's class is the one its module's CMake gives it
# (cmake/vernier/Testing.cmake), and no case is named here.

# The unit selection, the unit tests of the CPU unit programs: the targets it
# builds and the programs it runs.
SANITIZER_TARGETS  ?= TestBench TestMonitor
SANITIZER_PROGRAMS ?= TestBench TestMonitor

# The component selection, the targets it builds and the programs it runs, with
# the fixture programs the readiness run starts: TestBench's component cases,
# the readiness fixture run (each case a benchmark run end to end) and the
# component test program (the backends' and readiness processes' lifecycles
# through their real protocol).
SANITIZER_COMPONENT_TARGETS  ?= TestBench TestBenchReadinessRun ReadinessFixtureTarget \
                                ReadinessCustomMainTarget TestBenchComponent
SANITIZER_COMPONENT_PROGRAMS ?= TestBench TestBenchReadinessRun dtests/TestBenchComponent

# ------------------------------------------------------------------------------
# Internal Helpers
# ------------------------------------------------------------------------------

# Runs a selection's programs under a sanitizer in its tree, the runtimes'
# failure policy appended to the caller's options, and fails on any report
SANITIZER_LANE := python3 "$(BUILD_TOOLS)/py/bin/sanitizer-lane.py"

# Each selection's class and CTest label options, the CTest lanes' own
# (mk/test.mk): the unit selection's cases are labelled unit and not component,
# rig or Coverage, the component one's component and not rig or Coverage, as a
# rig case runs under make test-rig alone. A case labelled either class is
# classed.
_sanitizer_unit_class      = --class unit --include '^$(UNIT_LABEL)$$' \
                             --exclude '^($(UNIT_EXCLUDE))$$'
_sanitizer_component_class = --class component --include '^$(COMPONENT_LABEL)$$' \
                             --exclude '^($(COVERAGE_LABEL)|$(RIG_LABEL))$$'
_sanitizer_classed         = --classed '^($(UNIT_LABEL)|$(COMPONENT_LABEL))$$'

# Configure build/<sanitizer> with one sanitizer and build a selection's
# targets there.
# Usage: $(call _sanitizer_build,sanitizer,display name,class,targets)
define _sanitizer_build
	$(call log,$(1),Configuring build/$(1) with $(2))
	@cmake --preset $(HOST_DEBUG_PRESET) -B "build/$(1)" --fresh $(CMAKE_VERBOSE_FLAG) \
	  -DSANITIZER=$(1) -DVERNIER_BUILD_GPU=OFF -DVERNIER_BUILD_TOOLS=OFF
	$(call log,$(1),Building the programs of the $(3) selection)
	@cmake --build "build/$(1)" -j$(NUM_JOBS) --target $(4)
endef

# ------------------------------------------------------------------------------
# Targets
# ------------------------------------------------------------------------------

# AddressSanitizer - detects memory errors (use-after-free, buffer overflow)
asan:
	@$(call _require_list,SANITIZER_TARGETS,$(SANITIZER_TARGETS))
	@$(call _require_list,SANITIZER_PROGRAMS,$(SANITIZER_PROGRAMS))
	$(call _sanitizer_build,asan,AddressSanitizer,unit,$(SANITIZER_TARGETS))
	$(call log,asan,Running the unit selection under AddressSanitizer \
	  (log: build/asan/sanitizer.log))
	@$(SANITIZER_LANE) asan --tree build/asan --log sanitizer.log $(_sanitizer_unit_class) \
	  $(_sanitizer_classed) --slowest='$(TEST_SLOWEST)' $(SANITIZER_PROGRAMS)

# AddressSanitizer on the component selection, in the same tree
asan-component:
	@$(call _require_list,SANITIZER_COMPONENT_TARGETS,$(SANITIZER_COMPONENT_TARGETS))
	@$(call _require_list,SANITIZER_COMPONENT_PROGRAMS,$(SANITIZER_COMPONENT_PROGRAMS))
	$(call _sanitizer_build,asan,AddressSanitizer,component,$(SANITIZER_COMPONENT_TARGETS))
	$(call log,asan,Running the component selection under AddressSanitizer \
	  (log: build/asan/sanitizer-component.log))
	@$(SANITIZER_LANE) asan --tree build/asan --log sanitizer-component.log \
	  $(_sanitizer_component_class) $(_sanitizer_classed) --slowest='$(TEST_SLOWEST)' \
	  $(SANITIZER_COMPONENT_PROGRAMS)

# ThreadSanitizer - detects data races
tsan:
	@$(call _require_list,SANITIZER_TARGETS,$(SANITIZER_TARGETS))
	@$(call _require_list,SANITIZER_PROGRAMS,$(SANITIZER_PROGRAMS))
	$(call _sanitizer_build,tsan,ThreadSanitizer,unit,$(SANITIZER_TARGETS))
	$(call log,tsan,Running the unit selection under ThreadSanitizer \
	  (log: build/tsan/sanitizer.log))
	@$(SANITIZER_LANE) tsan --tree build/tsan --log sanitizer.log $(_sanitizer_unit_class) \
	  $(_sanitizer_classed) --slowest='$(TEST_SLOWEST)' $(SANITIZER_PROGRAMS)

# UndefinedBehaviorSanitizer - detects undefined behavior
ubsan:
	@$(call _require_list,SANITIZER_TARGETS,$(SANITIZER_TARGETS))
	@$(call _require_list,SANITIZER_PROGRAMS,$(SANITIZER_PROGRAMS))
	$(call _sanitizer_build,ubsan,UBSanitizer,unit,$(SANITIZER_TARGETS))
	$(call log,ubsan,Running the unit selection under UBSanitizer \
	  (log: build/ubsan/sanitizer.log))
	@$(SANITIZER_LANE) ubsan --tree build/ubsan --log sanitizer.log $(_sanitizer_unit_class) \
	  $(_sanitizer_classed) --slowest='$(TEST_SLOWEST)' $(SANITIZER_PROGRAMS)

# ------------------------------------------------------------------------------
# Phony Declarations
# ------------------------------------------------------------------------------

.PHONY: asan asan-component tsan ubsan

endif  # SANITIZERS_MK_GUARD
