#!/usr/bin/env bash
# ==============================================================================
# check-tools-built.sh - check that a build made the command-line tools.
#
# Each file must be a regular file under the build tree. A file that is not is
# named, and the check fails once every file has been looked at, so one run
# names every tool that is missing.
#
# Usage:
#   check-tools-built.sh <directory> <file>...
#
# Options:
#   <directory>   The build tree the tools are built in
#   <file>        A tool's path under it
#   --help        Show this help
#
# Output:
#   "tools-check: <directory>/<file> is missing" on stderr for each file that
#   is not a regular file there; otherwise "[tools] Every tool is built under
#   <directory>" on stdout. Exit 0 when every file is there, 1 when any is
#   missing, 2 for a usage error.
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
if [ $# -lt 2 ]; then
  usage >&2
  exit 2
fi

dir=$1
shift
missing=0
for file in "$@"; do
  if [ ! -f "$dir/$file" ]; then
    printf 'tools-check: %s is missing\n' "$dir/$file" >&2
    missing=1
  fi
done
if [ "$missing" -ne 0 ]; then
  exit 1
fi
printf '[tools] Every tool is built under %s\n' "$dir"
