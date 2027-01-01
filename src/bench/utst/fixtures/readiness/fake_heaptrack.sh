#!/bin/sh
# Fake heaptrack for the readiness tests.
#
# Records the path it was run as and its arguments in FAKE_LOG, then acts on
# FAKE_HEAPTRACK_MODE:
#   ok            writes its trace to the -o path with .zst appended, runs the
#                 program after the -o value and exits with its status, as
#                 heaptrack 1.5 does
#   gz            the same with .gz, as a heaptrack built with zlib only does
#   drops-status  the same as ok, then exits 0 whatever the program returned,
#                 as heaptrack 1.3's script does; it starts the program with the
#                 command that script starts it with, "$client" "$@"
#   empty         exits 0 and writes nothing
#   broken        fails at start as heaptrack 1.5 does when its preload library
#                 is missing: its message on stdout, naming where it looked
#                 (beside its own folder), and exit status 1
#   no-interpreter
#                 as heaptrack does without its interpreter: says so and exits
#                 1, except with --raw, which records without looking for it
#
# --help prints FAKE_HEAPTRACK_HELP. After a run it opens the heaptrack_gui
# beside it on the trace, as heaptrack 1.3 and later do, unless --record-only
# or --raw came first; --raw adds .raw to the trace's name and prints the
# command that reads it, which names the interpreter.

PATH=/usr/bin:/bin
export PATH
if [ -n "${FAKE_LOG:-}" ]; then
  printf 'heaptrack %s %s\n' "$0" "$*" >>"$FAKE_LOG"
fi
mode=${FAKE_HEAPTRACK_MODE:-ok}
here=$(dirname "$(readlink -f "$0")")
option=""
case "$1" in
--help)
  echo "${FAKE_HEAPTRACK_HELP:-}"
  exit 0
  ;;
--record-only | --raw)
  option=$1
  shift
  ;;
esac
output=""
previous=""
for arg in "$@"; do
  if [ "$previous" = "-o" ]; then
    output=$arg
  fi
  previous=$arg
done
case "$mode" in
broken)
  echo "Could not find heaptrack preload library $here/../lib/heaptrack/libheaptrack_preload.so"
  exit 1
  ;;
empty)
  exit 0
  ;;
gz)
  trace=$output.gz
  ;;
*)
  trace=$output.zst
  ;;
esac
interpreter=$0
if [ "$mode" = "no-interpreter" ]; then
  interpreter=$here/heaptrack_interpret
fi
if [ "$option" = "--raw" ]; then
  trace=$output.raw.zst
  echo "  zstd -dc < \"$trace\" | $interpreter | zstd -c > \"$output.zst\""
elif [ ! -f "$interpreter" ]; then
  echo "Could not find heaptrack interpreter executable: $interpreter"
  exit 1
fi
echo "fake heaptrack trace" >"$trace"
if [ "$1" = "-o" ]; then
  shift 2
fi
client="$1"
shift
"$client" "$@"
status=$?
if [ -z "$option" ] && [ -x "$here/heaptrack_gui" ]; then
  "$here/heaptrack_gui" "$trace"
fi
if [ "$mode" = "drops-status" ]; then
  exit 0
fi
exit "$status"
