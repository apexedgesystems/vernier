# ==============================================================================
# mk/format.mk - Code formatting and linting
#
# Runs the hooks of .pre-commit-config.yaml, those of its manual stage aside,
# over every file git tracks, or over the part of the tree PC_SCOPE names, its
# new files included.
# ==============================================================================

ifndef FORMAT_MK_GUARD
FORMAT_MK_GUARD := 1

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------

# Folders or files to run over: make format PC_SCOPE="src/monitor tools"
PC_SCOPE ?=

# Fails on a PC_SCOPE name that no file has
_scope_files = git ls-files -z -co --exclude-standard --error-unmatch -- $(PC_SCOPE)

# Usage: $(call _pre_commit,extra-args). No hook runs unless all of PC_SCOPE is there.
_pre_commit = $(if $(PC_SCOPE),$(_scope_files) > /dev/null \
  && $(_scope_files) | xargs -0 -r pre-commit run $(1) --files,pre-commit run $(1) --all-files)

# ------------------------------------------------------------------------------
# Targets
# ------------------------------------------------------------------------------

# Auto-fix formatting issues
format:
	$(call log,format,Running formatters with auto-fix)
	@$(call _pre_commit,)

# The same hooks; fails with the diff when a fixer changes a file git tracks
# (the change stays) or a linter finds a fault
format-check:
	$(call log,format,Running formatters; a change to a tracked file fails)
	@$(call _pre_commit,--show-diff-on-failure)

# ------------------------------------------------------------------------------
# Phony Declarations
# ------------------------------------------------------------------------------

.PHONY: format format-check

endif  # FORMAT_MK_GUARD
