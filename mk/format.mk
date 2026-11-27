# ==============================================================================
# mk/format.mk - Code formatting and linting
#
# Git-agnostic formatting using pre-commit. Scans filesystem (tracked and
# untracked files), prunes build/cache directories, and batches paths to
# avoid argument limits.
# ==============================================================================

ifndef FORMAT_MK_GUARD
FORMAT_MK_GUARD := 1

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------

# Directories to scan (override: make format PC_SCOPE="src tools")
PC_SCOPE ?= .

# Find command with pruning for build/cache directories. A Python virtual
# environment is pruned at any depth (tools/py/.venv, from a Poetry build that
# keeps environments in the project) and under any PC_SCOPE: its files are
# installed packages, which the fixers would rewrite in place. The same rule
# is .pre-commit-config.yaml's exclude, for runs that bypass this search.
# tools/rust/target is cargo's build folder when cargo runs in tools/rust
# itself: it holds build output, and the scripts tests leave there.
PRECOMMIT_FIND := find $(PC_SCOPE) \
  \( -path ./build -o -path './cmake-build*' -o -path ./dist -o -path ./out \
     -o -path ./tools/rust/target \
     -o -path ./node_modules -o -path ./.git -o -path ./.hg \
     -o -type d -name .venv \
     -o -path ./.mypy_cache -o -path ./.pytest_cache -o -path ./.ruff_cache \
     -o -path ./.cache \) -prune -o \
  -type f -not -name 'compile_commands.json' -print0

# ------------------------------------------------------------------------------
# Internal Helpers
# ------------------------------------------------------------------------------

# Run pre-commit on all files at once
# Usage: $(call _run_precommit,extra-args)
define _run_precommit
	@$(PRECOMMIT_FIND) | xargs -0 -r pre-commit run --hook-stage manual $(1) --files
endef

# ------------------------------------------------------------------------------
# Targets
# ------------------------------------------------------------------------------

# Auto-fix formatting issues
format:
	$(call log,format,Running formatters with auto-fix)
	$(call _run_precommit,)

# Fail when a fixer changes a file, and show the change; the change stays in
# place. pre-commit compares the files git tracks; a file git does not track
# yet is outside what it compares, so the recipe keeps a copy of each file in
# the scope that git neither tracks nor ignores, and fails, with the change,
# when a fixer changed one. A file git ignores is not watched.
format-check:
	$(call log,format,Checking formatting (fails when a fixer changes a file))
	@copy=$$(mktemp -d); trap 'rm -rf "$$copy"' EXIT; \
	$(PRECOMMIT_FIND) | GIT_LITERAL_PATHSPECS=1 xargs -0 -r git ls-files -z --others --exclude-standard -- \
	  | tar --null --files-from=- -cf - | tar -C "$$copy" -xf -; \
	status=0; \
	$(PRECOMMIT_FIND) | xargs -0 -r pre-commit run --hook-stage manual --show-diff-on-failure --files \
	  || status=$$?; \
	changed=0; \
	while IFS= read -r -d '' file; do \
	  cmp -s "$$copy/$$file" "$$file" && continue; \
	  changed=1; \
	  diff -u --label "$$file (before the hooks)" --label "$$file" "$$copy/$$file" "$$file" || true; \
	done < <(cd "$$copy" && find . -type f -printf '%P\0'); \
	if [ "$$changed" -ne 0 ]; then \
	  echo "format-check: a fixer changed the files above, which git does not track yet; the change is in place"; \
	  status=1; \
	fi; \
	exit $$status

# ------------------------------------------------------------------------------
# Phony Declarations
# ------------------------------------------------------------------------------

.PHONY: format format-check

endif  # FORMAT_MK_GUARD
