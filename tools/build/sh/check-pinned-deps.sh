#!/usr/bin/env bash
# ==============================================================================
# check-pinned-deps.sh - fail if any FetchContent GIT_TAG is not immutable.
#
# Usage: check-pinned-deps.sh [file]   (default: ExternalDependencies.cmake)
#
# The dev image bakes each dependency at its tag, so each GIT_TAG must be a
# version tag of three numbers (1.2.3 or v1.2.3, -rc or +meta allowed) or a
# full commit SHA: a shorter one (v1, 1.x, 1.16) names a series that projects
# move. Each tag refused is named. Exit 0 when no tag is refused, 1 when any
# is, 2 when the file is missing, unreadable or a folder.
# ==============================================================================
set -euo pipefail

usage() {
  sed -n '2,/^# ==/{ /^#/s/^# \{0,1\}//p }' "$0"
}

case "${1:-}" in
-h | --help)
  usage
  exit 0
  ;;
esac

file="${1:-ExternalDependencies.cmake}"

# awk's status in the process substitution below is not seen: a file it
# cannot read would leave the loop with no tag to check, and pass.
if [ ! -r "$file" ] || [ -d "$file" ]; then
  echo "$file: cannot read it" >&2
  exit 2
fi

status=0

# A tag is the word after GIT_TAG, on its line or the next, comments left out.
while read -r tag; do
  if [[ "$tag" =~ ^v?[0-9]+\.[0-9]+\.[0-9]+([-+][0-9A-Za-z.]+)?$ ]] ||
    [[ "$tag" =~ ^[0-9a-fA-F]{40}$ ]]; then
    continue
  fi
  echo "$file: GIT_TAG '$tag' is not an immutable ref (use a version tag or a full commit SHA)"
  status=1
done < <(awk '{
  sub(/(^|[ \t])#.*/, "")
  gsub(/[()]/, " & ")
  for (i = 1; i <= NF; i++) { if (tag) print $i; tag = ($i == "GIT_TAG") }
}' "$file")

if [ "$status" -eq 0 ]; then
  echo "ExternalDependencies: all FetchContent GIT_TAGs are immutable pins"
fi
exit "$status"
