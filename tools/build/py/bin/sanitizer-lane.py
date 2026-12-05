#!/usr/bin/env python3
"""Run a selection's programs under a sanitizer, failing on any report.

    sanitizer-lane.py SANITIZER --tree DIR --log LOG --class NAME --include REGEX
                      [--exclude REGEX] --classed REGEX [--slowest COUNT] PROGRAM...

SANITIZER is asan, tsan or ubsan, the one the tree DIR was built with. In DIR,
LOG is started empty, and the programs run through run-selection.py class on
their cases of class NAME (the label options as run-selection.py takes them),
with the sanitizer's failure policy appended to the caller's runtime options.
What they print, standard output and error together, goes to standard output
and to LOG as it comes; the first program that fails stops the run.

LOG is then searched for report lines, a sanitizer's own forms of them:
"==<pid>==ERROR: <name>Sanitizer", "WARNING: ThreadSanitizer:", ": runtime
error: " and "SUMMARY: <name>Sanitizer:". Any fails the run, so a report whose
process exited 0 fails it too. A clean run ends with lane-report.py's listing
of the slowest COUNT tests, printed and appended to LOG.

On standard error, a report found gives "[SANITIZER] A sanitizer report is in
DIR/LOG:" and its first 20 lines; under tsan, a failed run whose LOG holds the
runtime's fatal line for a memory layout it cannot use gives "[tsan]
ThreadSanitizer could not run here: ...", the limitation and the remedy.

Exit status: 0 when every program passed and LOG holds no report; 1 when a
program or a rule of run-selection.py failed, or LOG holds a report; the
listing's own status when lane-report.py fails; 2 on a usage error.
"""

import argparse
import os
import re
import signal
import subprocess
import sys

BIN = os.path.dirname(os.path.abspath(__file__))

# A report must fail the run whatever options the caller gives the runtimes. A
# runtime takes an option's last value, so the policy is appended to the
# caller's options: halt_on_error=1 where a runtime would report and carry on
# (UBSan by default; ASan only when built to recover), and the runtime's own
# nonzero exitcode, which a caller's exitcode=0 would replace. exitcode goes
# into every variable the runtime reads after its own, since a later one
# overrides it: ASan reads LSAN_OPTIONS and UBSAN_OPTIONS, TSan reads
# UBSAN_OPTIONS. TSan keeps reporting every race and sets that status at exit;
# UBSan also gets a stack trace when the caller sets nothing. Then the log is
# searched for report lines, which catches a report whose process still exits
# 0. No clean run prints such a line.
POLICY = {
    "asan": [
        ("ASAN_OPTIONS", "halt_on_error=1:exitcode=1"),
        ("LSAN_OPTIONS", "exitcode=1"),
        ("UBSAN_OPTIONS", "exitcode=1"),
    ],
    "tsan": [("TSAN_OPTIONS", "exitcode=66"), ("UBSAN_OPTIONS", "exitcode=66")],
    "ubsan": [("UBSAN_OPTIONS", "halt_on_error=1:exitcode=1")],
}
UBSAN_UNSET = "print_stacktrace=1"
REPORT = re.compile(
    rb"^==[0-9]+==ERROR: [A-Za-z]+Sanitizer|^WARNING: ThreadSanitizer:"
    rb"|: runtime error: |^SUMMARY: [A-Za-z]+Sanitizer:"
)
REPORT_LINES = 20

# A runtime that cannot start here prints its own fatal line.
TSAN_LIMIT = re.compile(rb"ThreadSanitizer: unexpected memory mapping|incompatible memory layout")
TSAN_REMEDY = (
    "ThreadSanitizer could not run here: it needs ASLR off for its own process, and this"
    " process may not turn it off. Run make compose-tsan (the dev service allows the"
    " personality call that does it), or setarch -R make tsan where that call is allowed."
)


def policy_environment(sanitizer, caller):
    """The caller's environment with the sanitizer's failure policy appended."""
    environment = dict(caller)
    if sanitizer == "ubsan" and "UBSAN_OPTIONS" not in caller:
        environment["UBSAN_OPTIONS"] = UBSAN_UNSET
    for name, value in POLICY[sanitizer]:
        given = environment.get(name, "")
        environment[name] = "%s:%s" % (given, value) if given else value
    return environment


def status_of(returncode):
    """A process's status as the shell reports it: 128 and the signal that ended it."""
    return 128 - returncode if returncode < 0 else returncode


def report_lines(log):
    """The log's report lines, the first REPORT_LINES of them."""
    found = [line for line in log.split(b"\n") if REPORT.search(line)]
    return found[:REPORT_LINES]


def enter(tree):
    """Change to the tree as a shell's cd does, keeping PWD its logical path."""
    pwd = os.environ.get("PWD", "")
    try:
        here = pwd if os.path.isabs(pwd) and os.path.samefile(pwd, ".") else os.getcwd()
    except OSError:
        here = os.getcwd()
    os.chdir(tree)
    os.environ["PWD"] = os.path.normpath(os.path.join(here, tree))


def run_copied(command, environment, log):
    """Run a command, its output and errors copied to standard output and LOG as they come."""
    sys.stdout.flush()
    child = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=environment
    )
    while True:
        chunk = os.read(child.stdout.fileno(), 65536)
        if not chunk:
            break
        sys.stdout.buffer.write(chunk)
        sys.stdout.buffer.flush()
        log.write(chunk)
        log.flush()
    return child.wait()


def lane(args):
    shown_log = os.path.join(args.tree, args.log)
    try:
        enter(args.tree)
    except OSError as error:
        print("sanitizer-lane: cannot enter %s: %s" % (args.tree, error.strerror), file=sys.stderr)
        return 1
    selection = [
        sys.executable,
        os.path.join(BIN, "run-selection.py"),
        "class",
        "--class",
        args.name_of_class,
        "--include",
        args.include,
    ]
    selection += (["--exclude", args.exclude] if args.exclude else []) + ["--classed", args.classed]
    with open(args.log, "wb") as log:
        status = run_copied(
            selection + args.programs, policy_environment(args.sanitizer, os.environ), log
        )
    with open(args.log, "rb") as handle:
        text = handle.read()
    if status != 0:
        if args.sanitizer == "tsan" and TSAN_LIMIT.search(text):
            print("[tsan] " + TSAN_REMEDY, file=sys.stderr)
        return 1
    found = report_lines(text)
    if found:
        print("[%s] A sanitizer report is in %s:" % (args.sanitizer, shown_log), file=sys.stderr)
        sys.stderr.flush()
        sys.stderr.buffer.write(b"".join(line + b"\n" for line in found))
        return 1
    reports = ["%s.json" % os.path.basename(p) for p in args.programs]
    listing = subprocess.run(
        [sys.executable, os.path.join(BIN, "lane-report.py"), "slowest", args.slowest] + reports,
        stdout=subprocess.PIPE,
        check=False,
    )
    sys.stdout.buffer.write(listing.stdout)
    sys.stdout.buffer.flush()
    with open(args.log, "ab") as log:
        log.write(listing.stdout)
    return status_of(listing.returncode)


def parse(argv):
    summary, usage, details = __doc__.split("\n\n", 2)
    parser = argparse.ArgumentParser(
        prog="sanitizer-lane.py",
        usage=" ".join(usage.split()),
        description=summary + "\n\n" + details,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("sanitizer", choices=sorted(POLICY), metavar="SANITIZER")
    parser.add_argument("--tree", required=True, metavar="DIR", help="the sanitizer's tree")
    parser.add_argument("--log", required=True, metavar="LOG", help="the run's log, in DIR")
    parser.add_argument("--class", required=True, dest="name_of_class", metavar="NAME")
    parser.add_argument("--include", required=True, metavar="REGEX", help="ctest -L")
    parser.add_argument("--exclude", metavar="REGEX", help="ctest -LE")
    parser.add_argument("--classed", required=True, metavar="REGEX", help="ctest -L")
    parser.add_argument("--slowest", default="10", metavar="COUNT", help="tests listed")
    parser.add_argument("programs", nargs="+", metavar="PROGRAM")
    return parser.parse_intermixed_args(argv)


def main(argv):
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    return lane(parse(argv))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
