#!/bin/sh
# Fake kill for the readiness tests: records its arguments in FAKE_LOG, then
# delivers the signal with the system kill; with FAKE_KILL_DIES set, it then
# ends on SIGKILL.

if [ -n "${FAKE_LOG:-}" ]; then
  printf 'kill %s\n' "$*" >>"$FAKE_LOG"
fi
PATH=/usr/bin:/bin
export PATH
if [ -n "${FAKE_KILL_DIES:-}" ]; then
  kill "$@"
  kill -KILL $$
fi
exec kill "$@"
