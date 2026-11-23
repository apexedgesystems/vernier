#!/usr/bin/env bash
# ==============================================================================
# check-pinned-deps_test.sh - the pin guard on a table of GIT_TAG values.
#
# Each row is a tag and whether check-pinned-deps.sh must accept it as an
# immutable pin. Each tag goes into a one-declaration file in <work-dir>, and
# the guard's exit status must match its row. Prints one line per row; exits
# nonzero when any row disagrees.
#
# Usage: check-pinned-deps_test.sh <check-pinned-deps.sh> <work-dir>
# ==============================================================================
set -euo pipefail

guard="$1"
work="$2"
mkdir -p "$work"

# tag                                      expected
table=(
  "v1.16.0                                   accept"
  "1.16.0                                    accept"
  "v1.16.0-rc1                               accept"
  "v1.16.0+build.5                           accept"
  "0123456789abcdef0123456789abcdef01234567  accept"
  "v1.16.x                                   reject"
  "1.x                                       reject"
  "v1                                        reject"
  "2                                         reject"
  "v1.16                                     reject"
  "1.16.0.1                                  reject"
  "main                                      reject"
  "release-1.16                              reject"
)

file="$work/ExternalDependencies.cmake"
failures=0
for row in "${table[@]}"; do
  read -r tag expected <<<"$row"
  printf 'fetchcontent_declare(\n  dep\n  GIT_REPOSITORY https://example.invalid/dep.git\n  GIT_TAG %s\n)\n' \
    "$tag" >"$file"
  if bash "$guard" "$file" >/dev/null 2>&1; then
    got=accept
  else
    got=reject
  fi
  if [ "$got" = "$expected" ]; then
    printf 'ok    %-42s %s\n' "$tag" "$got"
  else
    printf 'FAIL  %-42s %s, expected %s\n' "$tag" "$got" "$expected"
    failures=$((failures + 1))
  fi
done

if [ "$failures" -ne 0 ]; then
  printf '%d of %d rows disagree\n' "$failures" "${#table[@]}"
  exit 1
fi
printf 'all %d rows agree\n' "${#table[@]}"
