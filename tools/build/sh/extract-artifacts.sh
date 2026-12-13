#!/usr/bin/env bash
# ==============================================================================
# extract-artifacts.sh - copy the release artifacts out of an image.
#
# Usage: extract-artifacts.sh <image> <out-dir> <path>...
#
# A container is created from the image and each path, as docker cp takes it,
# is copied into <out-dir> in order; the container is removed on every exit, a
# failed copy or an interrupt included. Exit 0 when every path was copied and
# the container removed; docker's status when the container cannot be
# created, a copy fails or the removal fails; 2 on a usage error.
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
