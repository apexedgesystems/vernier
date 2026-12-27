#!/bin/sh
# Fake sudo for the readiness tests.
#
# Records its arguments in FAKE_LOG, refuses the command lines that
# FAKE_SUDO_DENY names, and runs every other command as the same user.
# FAKE_SUDO_DENY holds patterns separated by '|'; each is matched as a
# substring of the command line after "-n --" (for example "-q|kill -2"),
# or, when it ends in '$', as the end of that command line (" 1234$"). A
# match answers the way `sudo -n` answers without a grant; with
# FAKE_SUDO_DENY_LATE set, a refused `kill -9` answers so only once SIGINT has
# ended the process it names, as a tracer that ends meanwhile. FAKE_SUDO_FAIL,
# when set, is printed for every command instead, which then fails: sudo
# itself cannot run (for example its "no new privileges" refusal).
# FAKE_SUDO_STAYS says how the command runs: unset, executed in this process,
# as sudo can; "child", started as this process's child, which waits for it,
# as sudo usually runs it; "monitor", below a monitor process of this one,
# also named sudo, as sudo runs it with use_pty. A command started in the
# background gets SIGINT's default action, as sudo's command does.

if [ -n "${FAKE_LOG:-}" ]; then
  printf 'sudo %s\n' "$*" >>"$FAKE_LOG"
fi
if [ -n "${FAKE_SUDO_FAIL:-}" ]; then
  printf '%s\n' "$FAKE_SUDO_FAIL" >&2
  exit 1
fi
if [ "${1:-}" = "-n" ]; then
  shift
fi
if [ "${1:-}" = "--" ]; then
  shift
fi
command_line="$*"
refuse() {
  if [ -n "${FAKE_SUDO_DENY_LATE:-}" ] && [ "${command_line#* -9 }" != "$command_line" ]; then
    named=${command_line##* }
    kill -INT "$named"
    # An ended process has no executable left to name, reaped or not.
    while [ -e "/proc/$named/exe" ]; do
      /usr/bin/sleep 0.01
    done
  fi
  echo "sudo: a password is required" >&2
  exit 1
}
if [ -n "${FAKE_SUDO_DENY:-}" ]; then
  saved_ifs=$IFS
  IFS='|'
  for pattern in $FAKE_SUDO_DENY; do
    case "$pattern" in
    *'$')
      case "$command_line" in
      *"${pattern%?}") refuse ;;
      esac
      ;;
    *)
      case "$command_line" in
      *"$pattern"*) refuse ;;
      esac
      ;;
    esac
  done
  IFS=$saved_ifs
fi
case "${FAKE_SUDO_STAYS:-}" in
child)
  /usr/bin/env --default-signal=INT "$@" &
  wait $!
  exit $?
  ;;
monitor)
  (
    /usr/bin/env --default-signal=INT "$@" &
    wait $!
  ) &
  wait $!
  exit $?
  ;;
esac
exec "$@"
