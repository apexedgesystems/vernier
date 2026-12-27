#!/usr/bin/env python3
"""Run GoogleTest programs on named selections, or CTest entries by name.

    run-selection.py patterns [--no-skips] SELECTION...
    run-selection.py class --class NAME --include REGEX [--exclude REGEX] --classed REGEX PROGRAM...
    run-selection.py class --sanitizer SANITIZER --log LOG CLASS-OPTION... PROGRAM...
    run-selection.py ctest --log LOG NAMES...

Run from inside a build tree. A program is named as under bin/tests, or as
dtests/<name> for one under bin/dtests, and runs with the tree's lib folder
first in LD_LIBRARY_PATH and without the caller's GoogleTest settings for
sharding, repeats and disabled tests. GoogleTest passes a run of no test, so a
selection that leaves a program none to run fails, named, before it starts, and
so does a run whose report, <name>.json, is missing or holds fewer tests run
than the selection leaves.

patterns: each PROGRAM=PATTERN[:PATTERN]... word, in order, runs its program
on its patterns; a pattern led by - leaves out the tests it selects, wherever
it stands. Each pattern must select a test on its own, and one at least must
not be led by -. With --no-skips, a skipped test fails.

class: each PROGRAM, in order, runs on its cases that the tree's CTest
inventory labels -L INCLUDE and not -LE EXCLUDE, kept in <name>.<NAME>.flags;
none, or a case outside every entry labelled -L CLASSED, fails, named. With
--sanitizer (asan, tsan or ubsan), the run gets the sanitizer's failure policy
appended to the caller's runtime options, its output is copied to LOG, and a
report line in LOG fails it; under tsan, a runtime that cannot start here
names the remedy.

ctest: each NAME runs as ctest -R '^NAME$', what it prints appended to LOG.

Exit status: 0 when every selection passed; 1 when a rule above failed, or a
program under --sanitizer; otherwise a program's or ctest's own nonzero
status, which stops the run there; 2 on a usage error, blank arguments too.
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys

# In a report, a test that ran, one that skipped included, and one that skipped.
RAN = b'"status": "RUN"'
SKIPPED = b'"result": "SKIPPED"'
UNCLASSED = "has no class label in the CTest inventory, so no selection runs it"
FIRST_FIELD = re.compile(rb"[ \t]*([^ \t]*)")
# GoogleTest lists such a case and leaves it out of a run.
DISABLED = re.compile(rb"(^|[./])DISABLED_")

# GoogleTest's variables that change which of the listed tests a run executes: a
# shard runs its part, GTEST_REPEAT=0 runs none and a negative count never ends,
# and the last one runs the disabled tests too. The others stay the caller's: a
# run's own flags override the filter and the report's name, and the rest change
# what a run prints, its order, or what follows a failure.
NOT_PASSED_ON = (
    "GTEST_TOTAL_SHARDS",
    "GTEST_SHARD_INDEX",
    "GTEST_REPEAT",
    "GTEST_ALSO_RUN_DISABLED_TESTS",
)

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


class Stop(Exception):
    """The run stops with this status."""

    def __init__(self, status, message=None):
        super().__init__(message)
        self.status = status
        self.message = message


def logical_cwd():
    """The working directory as the calling shell names it ($PWD)."""
    pwd = os.environ.get("PWD", "")
    try:
        if os.path.isabs(pwd) and os.path.samefile(pwd, "."):
            return pwd
    except OSError:
        pass
    return os.getcwd()


def tree_environment():
    environment = {k: v for k, v in os.environ.items() if k not in NOT_PASSED_ON}
    caller = os.environ.get("LD_LIBRARY_PATH", "")
    environment["LD_LIBRARY_PATH"] = "%s/lib:%s" % (logical_cwd(), caller)
    return environment


def program_path(name):
    """bin/tests/<name>, or bin/<name> for a name with a folder (dtests/<name>)."""
    return os.path.join("bin", name) if "/" in name else os.path.join("bin", "tests", name)


def status_of(returncode):
    """A process's status as the shell reports it: 128 and the signal that ended it."""
    return 128 - returncode if returncode < 0 else returncode


def cannot_start(command, error):
    """The stop the shell would give a command it cannot start."""
    status = 127 if isinstance(error, FileNotFoundError) else 126
    return Stop(status, "%s: %s" % (command[0], error.strerror))


def run(command, **options):
    """Run a command; return it done, or stop as the shell would for one it cannot start."""
    sys.stdout.flush()
    try:
        return subprocess.run(command, check=False, **options)
    except OSError as error:
        raise cannot_start(command, error)


def run_copied(command, environment, log):
    """Run a command, its output and errors copied to standard output and LOG as they
    come; return its return code."""
    sys.stdout.flush()
    try:
        child = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=environment
        )
    except OSError as error:
        raise cannot_start(command, error)
    while True:
        chunk = os.read(child.stdout.fileno(), 65536)
        if not chunk:
            break
        sys.stdout.buffer.write(chunk)
        sys.stdout.buffer.flush()
        log.write(chunk)
        log.flush()
    return child.wait()


def words(arguments):
    """The arguments' words, in order; a run of none would pass, so none is a usage error."""
    found = [word for argument in arguments for word in argument.split()]
    if not found:
        raise Stop(2, "run-selection: the arguments name nothing to run")
    return found


def selections(arguments):
    """Each PROGRAM=PATTERN[:PATTERN]... word as (program, [patterns])."""
    for word in words(arguments):
        program, _, patterns = word.partition("=")
        yield program, [p for p in patterns.split(":") if p]


def listed(path, selection, environment):
    """The cases the program lists under a selection, a --gtest_filter or --gtest_flagfile."""
    listing = run([path, "--gtest_list_tests", selection], stdout=subprocess.PIPE, env=environment)
    if listing.returncode != 0:
        raise Stop(status_of(listing.returncode))
    return listed_cases(listing.stdout)


def require_each_pattern(path, name, patterns, environment):
    if not any(not p.startswith("-") for p in patterns):
        raise Stop(1, "%s: the selection names no pattern" % name)
    for pattern in patterns:
        if not listed(path, "--gtest_filter=" + pattern.removeprefix("-"), environment):
            raise Stop(1, "%s: %s selects no test" % (name, pattern))


def gtest_filter(patterns):
    """GoogleTest's filter for the patterns: those led by - after its own -."""
    chosen = [p for p in patterns if not p.startswith("-")]
    left_out = [p[1:] for p in patterns if p.startswith("-")]
    return ":".join(chosen) + ("-" + ":".join(left_out) if left_out else "")


def remove(path):
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    except OSError as error:
        raise Stop(1, "run-selection: cannot remove %s: %s" % (path, error.strerror))


def launch(path, name, selection, environment):
    """Run the program on each test a selection leaves it, one at least; return its report."""
    left = sum(not DISABLED.search(case) for case in listed(path, selection, environment))
    if not left:
        raise Stop(1, "%s: the selection leaves no test to run" % name)
    report = name + ".json"
    remove(report)
    done = run([path, selection, "--gtest_output=json:" + report], env=environment)
    if done.returncode != 0:
        raise Stop(status_of(done.returncode))
    leaves = "the %d tests the selection leaves to run" % left
    try:
        with open(report, "rb") as handle:
            data = handle.read()
    except OSError:
        raise Stop(1, "%s: gtest wrote no JSON report of %s" % (name, leaves))
    ran = data.count(RAN)
    if ran < left:
        raise Stop(1, "%s: ran %d of %s" % (name, ran, leaves))
    return data


def run_patterns(arguments, no_skips):
    environment = tree_environment()
    for program, patterns in selections(arguments):
        path, name = program_path(program), os.path.basename(program)
        require_each_pattern(path, name, patterns, environment)
        report = launch(path, name, "--gtest_filter=" + gtest_filter(patterns), environment)
        if no_skips and SKIPPED in report:
            raise Stop(1, "%s: a selected test skipped, and this selection refuses skips" % name)


def inventory(labels):
    """The tree's CTest inventory under label options: ctest --show-only=json-v1."""
    listing = run(["ctest", "--show-only=json-v1"] + labels, stdout=subprocess.PIPE)
    if listing.returncode != 0:
        raise Stop(status_of(listing.returncode))
    try:
        return json.loads(listing.stdout)
    except ValueError:
        raise Stop(1, "run-selection: ctest --show-only=json-v1 printed no inventory")


def program_filter(entries, path):
    """The --gtest_filter of each entry whose command runs the program, joined by colons.

    CTest gives an entry its command once the program is built; an entry that
    runs the whole program, as a coverage run does, adds nothing.
    """
    program = os.path.realpath(path)
    filters = []
    for entry in entries.get("tests", []):
        command = entry.get("command")
        if command and os.path.realpath(command[0]) == program:
            filters += [a.partition("=")[2] for a in command[1:] if a.startswith("--gtest_filter=")]
    return ":".join(filters)


def first_field(line):
    return FIRST_FIELD.match(line).group(1)


def listed_cases(listing):
    """The cases a --gtest_list_tests listing holds: each case line's first word
    after its suite line's, as typed and parameterized suites list them too."""
    suite, cases = b"", []
    for line in listing.split(b"\n"):
        if line and not line.startswith(b" "):
            suite = first_field(line)
        elif line.startswith(b"  "):
            cases.append(suite + first_field(line))
    return cases


def write(path, text):
    with open(path, "w", encoding="utf-8", errors="surrogateescape") as handle:
        handle.write(text + "\n")


def run_class(programs, name_of_class, include, exclude, classed):
    environment = tree_environment()
    selected = ["-L", include] + (["-LE", exclude] if exclude else [])
    for program in programs:
        path, name = program_path(program), os.path.basename(program)
        chosen = program_filter(inventory(selected), path)
        if not chosen:
            raise Stop(
                1, "%s: the CTest inventory labels none of its cases %s" % (name, name_of_class)
            )
        unclassed_flags = name + ".unclassed.flags"
        write(
            unclassed_flags, "--gtest_filter=*-" + program_filter(inventory(["-L", classed]), path)
        )
        unclassed = listed(path, "--gtest_flagfile=" + unclassed_flags, environment)
        if unclassed:
            raise Stop(
                1, "\n".join("%s: %s %s" % (name, os.fsdecode(c), UNCLASSED) for c in unclassed)
            )
        flags = "%s.%s.flags" % (name, name_of_class)
        write(flags, "--gtest_filter=" + chosen)
        print(
            "%s: the cases the CTest inventory labels %s (%s)" % (name, name_of_class, flags),
            flush=True,
        )
        launch(path, name, "--gtest_flagfile=" + flags, environment)


def policy_environment(sanitizer, caller):
    """The caller's environment with the sanitizer's failure policy appended."""
    environment = dict(caller)
    if sanitizer == "ubsan" and "UBSAN_OPTIONS" not in caller:
        environment["UBSAN_OPTIONS"] = UBSAN_UNSET
    for name, value in POLICY[sanitizer]:
        given = environment.get(name, "")
        environment[name] = "%s:%s" % (given, value) if given else value
    return environment


def report_lines(log):
    """The log's report lines, the first REPORT_LINES of them."""
    return [line for line in log.split(b"\n") if REPORT.search(line)][:REPORT_LINES]


def run_sanitized(args):
    """The class run, as a child under the sanitizer's failure policy, copied to LOG;
    then LOG searched for report lines. Returns the run's status."""
    child = [sys.executable, os.path.abspath(__file__), "class", "--class", args.name_of_class]
    child += ["--include", args.include, "--classed", args.classed]
    child += (["--exclude", args.exclude] if args.exclude else []) + args.programs
    with open(args.log, "wb") as log:
        status = run_copied(child, policy_environment(args.sanitizer, os.environ), log)
    with open(args.log, "rb") as handle:
        text = handle.read()
    if status != 0:
        if args.sanitizer == "tsan" and TSAN_LIMIT.search(text):
            print("[tsan] " + TSAN_REMEDY, file=sys.stderr)
        return 1
    found = report_lines(text)
    if found:
        shown = os.path.join(logical_cwd(), args.log)
        print("[%s] A sanitizer report is in %s:" % (args.sanitizer, shown), file=sys.stderr)
        sys.stderr.flush()
        sys.stderr.buffer.write(b"".join(line + b"\n" for line in found))
        return 1
    return 0


def run_ctest(log, arguments):
    environment, names = tree_environment(), words(arguments)
    with open(log, "ab") as copy:
        for name in names:
            pattern = "^%s$" % name.replace(".", "\\.")
            command = ["ctest", "--output-on-failure", "--no-tests=error", "-R", pattern]
            returncode = run_copied(command, environment, copy)
            if returncode != 0:
                raise Stop(status_of(returncode))


def parse(argv):
    summary, usage, details = __doc__.split("\n\n", 2)
    parser = argparse.ArgumentParser(
        prog="run-selection.py",
        usage="\n       ".join(line.strip() for line in usage.splitlines()),
        description=summary + "\n\n" + details,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("form", choices=("patterns", "class", "ctest"), metavar="FORM")
    form = argv[0] if argv else None
    if form == "patterns":
        parser.add_argument("--no-skips", action="store_true", help="a skipped test fails")
        parser.add_argument("selections", nargs="+", metavar="SELECTION")
    elif form == "class":
        parser.add_argument("--class", required=True, dest="name_of_class", metavar="NAME")
        parser.add_argument("--include", required=True, metavar="REGEX", help="ctest -L")
        parser.add_argument("--exclude", metavar="REGEX", help="ctest -LE")
        parser.add_argument("--classed", required=True, metavar="REGEX", help="ctest -L")
        parser.add_argument("--sanitizer", choices=sorted(POLICY), metavar="SANITIZER")
        parser.add_argument("--log", metavar="LOG", help="with --sanitizer, started empty")
        parser.add_argument("programs", nargs="+", metavar="PROGRAM")
    elif form == "ctest":
        parser.add_argument("--log", required=True, metavar="LOG", help="appended to")
        parser.add_argument("names", nargs="+", metavar="NAMES")
    args = parser.parse_intermixed_args(argv)
    if form == "class" and (args.sanitizer is None) != (args.log is None):
        parser.error("--sanitizer and --log go together")
    return args


def main(argv):
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    args = parse(argv)
    try:
        if args.form == "patterns":
            run_patterns(args.selections, args.no_skips)
        elif args.form == "class" and args.sanitizer:
            return run_sanitized(args)
        elif args.form == "class":
            run_class(args.programs, args.name_of_class, args.include, args.exclude, args.classed)
        else:
            run_ctest(args.log, args.names)
    except Stop as stop:
        if stop.message:
            print(stop.message, file=sys.stderr)
        return stop.status
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
