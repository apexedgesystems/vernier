#!/usr/bin/env bash
# ==============================================================================
# check-release-assets.sh - resolve and verify the files a release publishes.
#
# Usage:
#   check-release-assets.sh resolve <version> [directory]
#   check-release-assets.sh verify < path-list
#
# resolve prints <directory>/<name> (directory: output by default) for each
# name in release-assets.txt beside this script, {version} replaced; verify
# reads one path a line and prints ok, MISSING, EMPTY or NOT-A-FILE for each.
# Exit 0 when all is well; 1 when verify finds a path that is not a regular,
# non-empty file; 2 when <version> is not MAJOR.MINOR.PATCH, the list is
# missing or names no file, verify reads no path, or on a usage error.
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(dirname "${BASH_SOURCE[0]}")"
readonly ASSET_LIST="$SCRIPT_DIR/release-assets.txt"

usage() {
  sed -n '2,/^# ==/{ /^#/s/^# \{0,1\}//p }' "$0"
  exit 0
}

err() {
  echo "check-release-assets: $1" >&2
}

# ==============================================================================
# resolve
# ==============================================================================

resolve() {
  local version="${1:-}"
  local dir="${2:-output}"
  local name
  local count=0

  if [[ ! "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    err "'$version' is not a MAJOR.MINOR.PATCH version"
    exit 2
  fi
  if [[ ! -f "$ASSET_LIST" ]]; then
    err "asset list not found: $ASSET_LIST"
    exit 2
  fi

  while IFS= read -r name || [[ -n "$name" ]]; do
    [[ -z "$name" || "$name" == \#* ]] && continue
    echo "$dir/${name//\{version\}/$version}"
    count=$((count + 1))
  done <"$ASSET_LIST"

  if [[ "$count" -eq 0 ]]; then
    err "asset list names no files: $ASSET_LIST"
    exit 2
  fi
}

# ==============================================================================
# verify
# ==============================================================================

verify() {
  local path
  local total=0
  local bad=0

  while IFS= read -r path || [[ -n "$path" ]]; do
    [[ -z "$path" ]] && continue
    total=$((total + 1))
    if [[ ! -e "$path" ]]; then
      echo "MISSING     $path"
    elif [[ ! -f "$path" ]]; then
      echo "NOT-A-FILE  $path"
    elif [[ ! -s "$path" ]]; then
      echo "EMPTY       $path"
    else
      echo "ok          $path"
      continue
    fi
    bad=$((bad + 1))
  done

  if [[ "$total" -eq 0 ]]; then
    err "no paths on stdin; nothing would be published"
    exit 2
  fi
  if [[ "$bad" -gt 0 ]]; then
    err "$bad of $total release assets are not publishable"
    exit 1
  fi
  echo "check-release-assets: all $total release assets present"
}

# ==============================================================================
# Dispatch
# ==============================================================================

case "${1:-}" in
--help | -h) usage ;;
resolve)
  shift
  if [[ $# -lt 1 || $# -gt 2 ]]; then
    err "usage: check-release-assets.sh resolve <version> [directory]"
    exit 2
  fi
  resolve "$@"
  ;;
verify)
  if [[ $# -ne 1 ]]; then
    err "usage: check-release-assets.sh verify < path-list"
    exit 2
  fi
  verify
  ;;
*)
  err "usage: check-release-assets.sh resolve <version> [directory] | verify"
  exit 2
  ;;
esac
