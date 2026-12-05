#!/usr/bin/env python3
"""Run GoogleTest programs on named selections, or CTest entries by name.

    run-selection.py patterns [--no-skips] SELECTION...
    run-selection.py class --class NAME --include REGEX [--exclude REGEX] --classed REGEX PROGRAM...
    run-selection.py ctest --log LOG NAMES...

Run from inside a build tree. A program is named as it is under bin/tests, or
as dtests/<name> for one under bin/dtests; messages and its files go by its
name alone. A program and a ctest run find the tree's libraries:
LD_LIBRARY_PATH is the tree's lib folder, a colon, then the caller's value.

patterns: each SELECTION argument holds one or more PROGRAM=PATTERN[:PATTERN]...
words, separated by blanks, run in order. Each pattern must select a test, so
a renamed suite fails its selection instead of leaving it: the program lists
the tests that pattern alone selects. Then <name>.json is removed and the
program runs once on the patterns together, writing GoogleTest's JSON report
there. With --no-skips, a selection whose report is missing or records a
skipped test fails too.

class: each PROGRAM, in order, runs on its cases of one class, as the tree's
CTest inventory labels them, so a case given another class in its module's
CMake moves with no edit to a caller. Its class's filter is the --gtest_filter
of each inventory entry that runs the program, among the entries ctest
--show-only=json-v1 lists with -L INCLUDE and -LE EXCLUDE, joined by colons;
none fails the run. A case the program holds outside every entry labelled with
a class (-L CLASSED) fails it too, named, as no selection would run it: the
program lists its cases under --gtest_filter=*-<those entries' filters>, kept
in <name>.unclassed.flags. The class's filter goes to <name>.<NAME>.flags, the
record of what ran; then <name>.json is removed and the program runs on that
flag file, writing its report there.

ctest: each NAME runs as ctest --output-on-failure --no-tests=error -R
'^NAME$', its dots escaped; what ctest prints goes to standard output and is
appended to LOG.

A rule that fails names the program on standard error: "<name>: the selection
names no pattern", "<name>: <pattern> selects no test", "<name>: gtest wrote
no JSON report", "<name>: a selected test skipped, and this selection refuses
skips", "<name>: the CTest inventory labels none of its cases <class>",
"<name>: <case> has no class label in the CTest inventory, so no selection
runs it". Before a class's run, standard output says "<name>: the cases the
CTest inventory labels <class> (<name>.<class>.flags)".

Exit status: 0 when every selection passed; 1 when a rule above failed; a
program's or ctest's own nonzero status, which stops the run there; 2 on a
usage error.
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys

SKIPPED = b'"result": "SKIPPED"'
UNCLASSED = "has no class label in the CTest inventory, so no selection runs it"
FIRST_FIELD = re.compile(rb"[ \t]*([^ \t]*)")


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
    environment = dict(os.environ)
    caller = os.environ.get("LD_LIBRARY_PATH", "")
    environment["LD_LIBRARY_PATH"] = "%s/lib:%s" % (logical_cwd(), caller)
    return environment


def program_path(name):
    """bin/tests/<name>, or bin/<name> for a name with a folder (dtests/<name>)."""
    return os.path.join("bin", name) if "/" in name else os.path.join("bin", "tests", name)


def status_of(returncode):
    """A process's status as the shell reports it: 128 and the signal that ended it."""
    return 128 - returncode if returncode < 0 else returncode


def run(command, **options):
    """Run a command; return its status, or stop as the shell would for one it cannot start."""
    sys.stdout.flush()
    try:
        done = subprocess.run(command, check=False, **options)
    except OSError as error:
        raise Stop(
            127 if isinstance(error, FileNotFoundError) else 126,
            "%s: %s" % (command[0], error.strerror),
        )
    return done


def selections(arguments):
    """Each PROGRAM=PATTERN[:PATTERN]... word as (program, [patterns])."""
    for word in (w for argument in arguments for w in argument.split()):
        program, _, patterns = word.partition("=")
        yield program, [p for p in patterns.split(":") if p]


def require_each_pattern(path, name, patterns, environment):
    if not patterns:
        raise Stop(1, "%s: the selection names no pattern" % name)
    for pattern in patterns:
        listing = run(
            [path, "--gtest_list_tests", "--gtest_filter=" + pattern],
            stdout=subprocess.PIPE,
            env=environment,
        )
        if listing.returncode != 0:
            raise Stop(status_of(listing.returncode))
        if not any(line.startswith(b"  ") for line in listing.stdout.split(b"\n")):
            raise Stop(1, "%s: %s selects no test" % (name, pattern))


def refuse_skips(name, report):
    try:
        with open(report, "rb") as handle:
            data = handle.read()
    except OSError:
        data = b""
    if not data:
        raise Stop(1, "%s: gtest wrote no JSON report" % name)
    if SKIPPED in data:
        raise Stop(1, "%s: a selected test skipped, and this selection refuses skips" % name)


def remove(path):
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    except OSError as error:
        raise Stop(1, "run-selection: cannot remove %s: %s" % (path, error.strerror))


def run_patterns(arguments, no_skips):
    environment = tree_environment()
    for program, patterns in selections(arguments):
        path, name = program_path(program), os.path.basename(program)
        require_each_pattern(path, name, patterns, environment)
        report = name + ".json"
        remove(report)
        done = run(
            [path, "--gtest_filter=" + ":".join(patterns), "--gtest_output=json:" + report],
            env=environment,
        )
        if done.returncode != 0:
            raise Stop(status_of(done.returncode))
        if no_skips:
            refuse_skips(name, report)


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
    text = b"\n".join(cases).rstrip(b"\n")
    return text.split(b"\n") if text else []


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
        listing = run(
            [path, "--gtest_list_tests", "--gtest_flagfile=" + unclassed_flags],
            stdout=subprocess.PIPE,
            env=environment,
        )
        if listing.returncode != 0:
            raise Stop(status_of(listing.returncode))
        unclassed = listed_cases(listing.stdout)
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
        report = name + ".json"
        remove(report)
        done = run(
            [path, "--gtest_flagfile=" + flags, "--gtest_output=json:" + report], env=environment
        )
        if done.returncode != 0:
            raise Stop(status_of(done.returncode))


def run_ctest(log, arguments):
    environment = tree_environment()
    with open(log, "ab") as copy:
        for name in (n for argument in arguments for n in argument.split()):
            command = [
                "ctest",
                "--output-on-failure",
                "--no-tests=error",
                "-R",
                "^%s$" % name.replace(".", "\\."),
            ]
            sys.stdout.flush()
            try:
                child = subprocess.Popen(
                    command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=environment
                )
            except OSError as error:
                raise Stop(
                    127 if isinstance(error, FileNotFoundError) else 126,
                    "ctest: %s" % error.strerror,
                )
            while True:
                chunk = os.read(child.stdout.fileno(), 65536)
                if not chunk:
                    break
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()
                copy.write(chunk)
                copy.flush()
            if child.wait() != 0:
                raise Stop(status_of(child.returncode))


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
        parser.add_argument("programs", nargs="+", metavar="PROGRAM")
    elif form == "ctest":
        parser.add_argument("--log", required=True, metavar="LOG", help="appended to")
        parser.add_argument("names", nargs="+", metavar="NAMES")
    return parser.parse_intermixed_args(argv)


def main(argv):
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    args = parse(argv)
    try:
        if args.form == "patterns":
            run_patterns(args.selections, args.no_skips)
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
