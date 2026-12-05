#!/bin/sh
# Fake perf for the readiness tests.
#
# Records the path it was run as and its arguments in FAKE_LOG, then acts on
# FAKE_PERF_MODE:
#   ok           --version works; `stat ... --timeout N` prints counts; any
#                other invocation (a run's launch) runs until SIGINT and then
#                writes what perf writes: stat's counts to stderr, or record's
#                data file (-o) and its "Captured and wrote" line. Given
#                `--control fifo:<ctl>,<ack>`, it reads the ping waiting in
#                <ctl> and answers "ack" in <ack>, as perf does once it counts.
#                In every mode a `stat ... --timeout N` refuses the event
#                no-such-event, -B beside -x, and --no-event, in perf
#                6.8.12's words
#   broken       --version fails the way a wrapper without the kernel's build does
#   version-fails --version fails with four lines of its own, none naming a kernel
#   signalled    --version ends by SIGUSR1, which it sends itself (a signal
#                that leaves no core dump)
#   denied       stat fails with the kernel's counter-access message
#   refused      stat fails as perf 6.8.12 does when the kernel refuses the
#                counters (EPERM)
#   unsupported  stat counts, but one event is <not supported>
#   no-control   --control is an unknown option, as for a perf without it
#   no-ack       takes --control and never answers on it
# and, for a run's launch only:
#   slow-ack     answers the ping 2 s after it starts
#   exit-early   fails at once with an error message
#   exit-soon    exits (status 3) half a second after it answers, logging
#                "perf exited pid=<pid>" to FAKE_LOG first
#   slow-stop    writes its output 2 s after SIGINT
#   ignore-int   ignores SIGINT; SIGTERM ends it without output
#   hang         ignores SIGINT and SIGTERM (SIGKILL ends it)
#   error-text   answers SIGINT with an error message instead of counts
#   error-exit   answers SIGINT with a count, then "Error: final read
#                failed", and exits 42
#   error-after  the same, but exits 130 as a finished perf does
#   heading-only answers SIGINT with stat's heading and no count
#   none-counted answers SIGINT with stat's heading and every event
#                <not supported> or <not counted>
#   raise-int    answers SIGINT with the counts, then ends by SIGINT itself,
#                as perf does, instead of exiting 130
#   some-unsupported  answers SIGINT with the counts and one event
#                <not supported>, as perf on the Pi reports branches:u
#   unconfirmed  answers SIGINT in record mode by writing its data file, but
#                not perf's "Captured and wrote" line that confirms it
# In record mode the data file holds the bytes of the file FAKE_PERF_DATA
# names, when it is set, and a line of text otherwise. With --threads among
# its arguments it writes the output as perf 6.8 does in that mode, a
# directory: a copy of the directory FAKE_PERF_DATA names, when it is set,
# and otherwise a header file "data" holding a line of text and an empty
# stream "data.0".

PATH=/usr/bin:/bin
export PATH
if [ -n "${FAKE_LOG:-}" ] && [ -z "${FAKE_PERF_RESTORED:-}" ]; then
  printf 'perf %s %s pid=%s\n' "$0" "$*" "$$" >>"$FAKE_LOG"
fi
mode=${FAKE_PERF_MODE:-ok}

if [ "${1:-}" = "--version" ]; then
  if [ "$mode" = "signalled" ]; then
    kill -USR1 $$
  fi
  if [ "$mode" = "broken" ]; then
    # Ubuntu's launcher's nine lines, as it prints them for a kernel without perf.
    echo "WARNING: perf not found for kernel 6.8.0-138" >&2
    echo "" >&2
    echo "  You may need to install the following packages for this specific kernel:" >&2
    echo "    linux-tools-6.8.0-138-generic" >&2
    echo "    linux-cloud-tools-6.8.0-138-generic" >&2
    echo "" >&2
    echo "  You may also want to install one of the following packages to keep up to date:" >&2
    echo "    linux-tools-generic" >&2
    echo "    linux-cloud-tools-generic" >&2
    exit 2
  fi
  if [ "$mode" = "version-fails" ]; then
    echo "perf: this build cannot start here:" >&2
    echo "  first reason" >&2
    echo "  second reason" >&2
    echo "  third reason" >&2
    exit 1
  fi
  echo "perf version 6.8.12"
  exit 0
fi

probe=no
ctl=""
ack=""
separator=no
bignum=no
no_event=no
unknown_event=""
prev=""
for arg in "$@"; do
  if [ "$arg" = "--timeout" ]; then
    probe=yes
  fi
  if [ "$prev" = "--control" ]; then
    spec=${arg#fifo:}
    ctl=${spec%%,*}
    ack=${spec#*,}
  fi
  case "$arg" in
  -x*) separator=yes ;;
  -B) bignum=yes ;;
  --no-event) no_event=yes ;;
  esac
  if [ "$prev" = "-e" ] && [ "$arg" = "no-such-event" ]; then
    unknown_event=$arg
  fi
  prev=$arg
done

# perf 6.8.12 reads its options before it opens any counter.
if [ "${1:-}" = "stat" ] && [ "$probe" = "yes" ] && [ -n "$unknown_event" ]; then
  echo "event syntax error: '$unknown_event'" >&2
  echo "                     \\___ Bad event name" >&2
  echo "" >&2
  echo "Unable to find event on a PMU of '$unknown_event'" >&2
  echo "Run 'perf list' for a list of valid events" >&2
  echo "" >&2
  echo " Usage: perf stat [<options>] [<command>]" >&2
  echo "" >&2
  echo "    -e, --event <event>   event selector. use 'perf list' to list available events" >&2
  exit 129
fi
if [ "${1:-}" = "stat" ] && [ "$probe" = "yes" ] && [ "$no_event" = "yes" ]; then
  echo " Error: option \`no-event' isn't available" >&2
  echo " Usage: perf stat [<options>] [<command>]" >&2
  echo "" >&2
  exit 129
fi
if [ "${1:-}" = "stat" ] && [ "$probe" = "yes" ] && [ "$separator" = "yes" ] &&
  [ "$bignum" = "yes" ]; then
  echo "-B option not supported with -x" >&2
  echo "" >&2
  echo " Usage: perf stat [<options>] [<command>]" >&2
  echo "" >&2
  echo "    -B, --big-num         print large numbers with thousands' separators" >&2
  echo "    -x, --field-separator <separator>" >&2
  echo "                          print counts with custom separator" >&2
  exit 234
fi

if [ -n "$ctl" ] && [ "$mode" = "no-control" ]; then
  echo "  Error: unknown option \`control'" >&2
  echo "" >&2
  echo " Usage: perf stat [<options>] [<command>]" >&2
  exit 129
fi

# Read the ping waiting in the control fifo and answer it, as perf does from
# its main loop once its counters are on. Both fifos are opened read-write,
# so neither open waits.
answer() {
  if [ -n "$ctl" ] && [ "$mode" != "no-ack" ]; then
    exec 5<>"$ctl" 6<>"$ack"
    if read -r cmd <&5 && [ "$cmd" = "ping" ]; then
      printf 'ack\n' >&6
    fi
  fi
}

if [ "${1:-}" = "stat" ] && [ "$probe" = "yes" ]; then
  case "$mode" in
  denied)
    echo "Error:" >&2
    echo "Access to performance monitoring and observability operations is limited." >&2
    echo "Consider adjusting /proc/sys/kernel/perf_event_paranoid setting to open" >&2
    exit 255
    ;;
  refused)
    echo "Error:" >&2
    echo "No permission to enable cpu-cycles event." >&2
    exit 255
    ;;
  unsupported)
    answer
    printf '%s\n' "66055,,cpu-cycles,60563,100.00,," "51605,,instructions,57709,100.00,," \
      "9805,,branches,55840,100.00,," "355,,branch-misses,52953,100.00,," \
      "<not supported>,,cache-misses,0,100.00,," >&2
    exit 0
    ;;
  *)
    answer
    printf '%s\n' "66055,,cpu-cycles,60563,100.00,," "51605,,instructions,57709,100.00,," \
      "9805,,branches,55840,100.00,," "355,,branch-misses,52953,100.00,," \
      "670,,cache-misses,49528,100.00,," >&2
    exit 0
    ;;
  esac
fi

# A run's launch. perf handles SIGINT even when it starts with SIGINT ignored
# (a shell ignores it for a command it starts in the background), and a shell
# cannot trap a signal ignored on entry: start again with the default, once.
if [ -z "${FAKE_PERF_RESTORED:-}" ] && env --default-signal=INT true 2>/dev/null; then
  FAKE_PERF_RESTORED=1 exec env --default-signal=INT /bin/sh "$0" "$@"
fi
if [ "$mode" = "exit-early" ]; then
  echo "Error: failed to open counters: No such process" >&2
  exit 1
fi
out=""
threads=no
prev=""
for arg in "$@"; do
  if [ "$prev" = "-o" ]; then
    out=$arg
  fi
  case "$arg" in
  --threads | --threads=*) threads=yes ;;
  esac
  prev=$arg
done

# What perf record writes for -o: a file, or with --threads a directory. An
# output of the other kind left by an earlier run is removed first (perf
# renames it to <name>.old).
write_data() {
  if [ "$threads" = "yes" ]; then
    rm -rf "$out"
    mkdir -p "$out"
    if [ -n "${FAKE_PERF_DATA:-}" ]; then
      cp -R "$FAKE_PERF_DATA/." "$out/"
    else
      printf 'fake perf data\n' >"$out/data"
      : >"$out/data.0"
    fi
    return
  fi
  if [ -d "$out" ]; then
    rm -rf "$out"
  fi
  if [ -n "${FAKE_PERF_DATA:-}" ]; then
    cat "$FAKE_PERF_DATA" >"$out"
  else
    printf 'fake perf data\n' >"$out"
  fi
}

finish() {
  case "$mode" in
  unconfirmed)
    printf 'fake perf data\n' >"$out"
    echo "[ perf record: Woken up 1 times to write data ]" >&2
    ;;
  error-text)
    echo "Error: the fake perf could not read its counters" >&2
    ;;
  heading-only)
    echo "" >&2
    echo " Performance counter stats for process id '$$':" >&2
    echo "" >&2
    ;;
  none-counted)
    echo "" >&2
    echo " Performance counter stats for process id '$$':" >&2
    echo "" >&2
    echo "     <not supported>      cpu-cycles:u" >&2
    echo "     <not counted> msec   task-clock" >&2
    echo "" >&2
    echo "       0.101234567 seconds time elapsed" >&2
    ;;
  *)
    if [ -n "$out" ]; then
      write_data
      echo "[ perf record: Woken up 1 times to write data ]" >&2
      echo "[ perf record: Captured and wrote 0.001 MB $out ]" >&2
    else
      echo "" >&2
      echo " Performance counter stats for process id '$$':" >&2
      echo "" >&2
      echo "            66,055      cpu-cycles:u" >&2
      echo "            51,605      instructions:u      #    0.78  insn per cycle" >&2
      echo "             9,805      branches:u                                  (79.98%)" >&2
      if [ "$mode" = "some-unsupported" ]; then
        echo "     <not supported>      cache-misses:u" >&2
      fi
      echo "" >&2
      echo "       0.101234567 seconds time elapsed" >&2
      if [ "$mode" = "error-exit" ] || [ "$mode" = "error-after" ]; then
        echo "Error: final read failed" >&2
      fi
    fi
    ;;
  esac
}

on_int() {
  kill "$sleeper" 2>/dev/null
  if [ "$mode" = "slow-stop" ]; then
    sleep 2
  fi
  finish
  if [ "$mode" = "error-exit" ]; then
    exit 42
  fi
  if [ "$mode" = "raise-int" ]; then
    trap - INT
    kill -INT $$
  fi
  exit 130
}

# The signals are handled before the answer: the measured phase, and so the
# stop, may follow it at once.
case "$mode" in
hang) trap '' INT TERM ;;
ignore-int)
  trap '' INT
  trap 'kill "$sleeper" 2>/dev/null; exit 143' TERM
  ;;
*) trap on_int INT ;;
esac
if [ "$mode" = "slow-ack" ]; then
  sleep 2
fi
answer
if [ "$mode" = "exit-soon" ]; then
  sleep 0.5
  echo "Error: the target process exited" >&2
  if [ -n "${FAKE_LOG:-}" ]; then
    printf 'perf exited pid=%s\n' "$$" >>"$FAKE_LOG"
  fi
  exit 3
fi
# Wait in one-second steps: a trapped signal interrupts `wait` at once, and a
# SIGKILL leaves no sleep behind for more than a second.
while :; do
  sleep 1 &
  sleeper=$!
  wait "$sleeper"
done
