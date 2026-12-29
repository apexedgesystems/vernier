# ==============================================================================
# mk/format.mk - Code formatting and linting
#
# Runs the hooks of .pre-commit-config.yaml over every file git tracks. A new
# file is checked once it is added to git.
# ==============================================================================

ifndef FORMAT_MK_GUARD
FORMAT_MK_GUARD := 1

# ------------------------------------------------------------------------------
# Targets
# ------------------------------------------------------------------------------

# Auto-fix formatting issues
format:
	$(call log,format,Running formatters with auto-fix)
	@pre-commit run --all-files --hook-stage manual

# The same hooks; fails with the diff when a fixer changes a file git tracks
# (the change stays) or a linter finds a fault
format-check:
	$(call log,format,Running formatters; a change to a tracked file fails)
	@pre-commit run --all-files --hook-stage manual --show-diff-on-failure

# ------------------------------------------------------------------------------
# Phony Declarations
# ------------------------------------------------------------------------------

.PHONY: format format-check

endif  # FORMAT_MK_GUARD
