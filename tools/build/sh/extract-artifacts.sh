#!/usr/bin/env bash
# ==============================================================================
# extract-artifacts.sh - copy the release artifacts out of an image.
#
# A container is created from the image, each path is copied out of it into
# the output folder in order, and the container is removed on every exit: the
# first copy that fails stops the copies, and an interrupt stops the run, and
# either way the container goes.
#
# Usage:
#   extract-artifacts.sh <image> <out-dir> <path>...
#
# Options:
#   <image>       The image that holds the artifacts
#   <out-dir>     The folder they are copied into
#   <path>        An artifact's path in the image, as docker cp takes it (a
#                 folder's path ending in /. copies what the folder holds)
#   --help        Show this help
#
# Output:
#   docker's own: docker rm prints the container's id on stdout. Exit 0 when
#   every path was copied and the container removed; docker's status when the
#   container cannot be created, a copy fails or the removal fails; 2 for a
#   usage error.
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
if [ $# -lt 3 ]; then
  usage >&2
  exit 2
fi

image=$1
out=$2
shift 2
container=$(docker create "$image")
trap 'docker rm "$container"' EXIT
for path in "$@"; do
  docker cp "$container:$path" "$out/"
done
