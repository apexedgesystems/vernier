#!/usr/bin/env python3
"""List a lane's slowest tests, or stop a lane whose CTest passes select no test.

    lane-report.py slowest COUNT [--ctest-log LOG]... [REPORT]...
    lane-report.py require-tests LOG -- LISTING...

slowest prints "slowest COUNT tests (information only):", then the COUNT
slowest tests that the CTest logs and GoogleTest JSON reports hold, one
"  <seconds> s  <name>" line a test, slowest first. From a CTest log, each
result line ("  3/10 Test  #3: <name> ....   Passed    0.01 sec"); from a
report, each test, disabled ones included, named as the report writes it (a
slash as \\/). Times are compared as printed, two decimals; equal times list
the later line in byte order first. The listing
is information only: it exits 0 whatever it finds, and a file it cannot read
is named on standard error and skipped. COUNT is the word after slowest,
whatever it starts with; one that is not a whole number lists no test.

require-tests runs LISTING, a ctest -N command, with its standard output kept
from the terminal. When the listing's "Total Tests:" line is missing or not a
number above 0, it prints "No tests were found!!!", appends the same line to
LOG, and exits 8, the status ctest gives a run that selects no test.

Exit status: 0; for require-tests, 8 when no test is selected and the
listing's own status when it fails; 2 on a usage error.
"""

import argparse
import json
import math
import os
import re
import signal
import subprocess
import sys
from decimal import Decimal

# A CTest result line, and what awk splits its fields on.
RESULT_LINE = re.compile(rb"^ *[0-9]+/[0-9]+ Test +#[0-9]+: ")
FIELD_BREAK = re.compile(rb"[ \t\n]+")

# The number at the start of a field, as C's strtod reads it: what awk reads a
# field as when it prints it as a number. Anything else reads as 0.
_SPACE = rb"[ \t\n\v\f\r]*([+-]?)"
_SPECIAL = re.compile(_SPACE + rb"(inf(?:inity)?|nan(?:\([0-9A-Za-z_]*\))?)", re.IGNORECASE)
_HEX = re.compile(
    _SPACE + rb"0[xX]((?:[0-9a-fA-F]+\.?[0-9a-fA-F]*|\.[0-9a-fA-F]+)(?:[pP][+-]?[0-9]+)?)"
)
_DECIMAL = re.compile(_SPACE + rb"((?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)")

# The number at the start of a line, as sort -n reads it in the C locale.
_SORT_NUMBER = re.compile(rb"[ \t]*(-?)([0-9]*)(?:\.([0-9]*))?")

# A whole number of tests, and an integer as bash's test reads it.
_COUNT = re.compile(r"[0-9]+")
_INTEGER = re.compile(rb"[ \t]*([+-]?[0-9]+)[ \t]*")

JSON_ESCAPES = {
    "\\": "\\\\",
    '"': '\\"',
    "/": "\\/",
    "\b": "\\b",
    "\t": "\\t",
    "\n": "\\n",
    "\f": "\\f",
    "\r": "\\r",
}

TOTAL = b"Total Tests: "
NO_TESTS = b"No tests were found!!!\n"
NO_TESTS_STATUS = 8


def field_number(field):
    """Return the value at the start of a field, as awk reads it for printf."""
    for pattern in (_SPECIAL, _HEX, _DECIMAL):
        match = pattern.match(field)
        if not match:
            continue
        sign, text = match.group(1), match.group(2).decode("ascii")
        if pattern is _SPECIAL:
            value = math.nan if text[:3].lower() == "nan" else math.inf
        elif pattern is _HEX:
            hex_text = "0x" + text
            value = float.fromhex(hex_text + ("" if "p" in text.lower() else "p0"))
        else:
            value = float(text)
        return -value if sign == b"-" else value
    return 0.0


def time_text(value):
    """Return a time as awk's printf "%8.2f" prints it."""
    if math.isnan(value):
        return b"%8s" % (b"-nan" if math.copysign(1.0, value) < 0 else b"nan")
    return b"%8.2f" % value


def listing_line(seconds, name):
    return b"  " + time_text(seconds) + b" s  " + name + b"\n"


def ctest_times(text):
    """Return a listing line for each result line of a CTest log."""
    lines = []
    for line in text.split(b"\n"):
        if not RESULT_LINE.match(line):
            continue
        fields = FIELD_BREAK.split(line.strip(b" \t\n"))
        name = fields[3] if len(fields) > 3 else b""
        lines.append(listing_line(field_number(fields[-2]), name))
    return lines


def report_times(report):
    """Return a listing line for each test of a GoogleTest JSON report."""
    lines = []
    for suite in report.get("testsuites", []):
        for test in suite.get("testsuite", []):
            if "classname" not in test:
                continue
            # A time is written "0.044s": its number is read from the start.
            seconds = field_number(str(test.get("time", "")).encode("utf-8", "surrogateescape"))
            name = "%s.%s" % (as_written(test["classname"]), as_written(test.get("name", "")))
            lines.append(listing_line(seconds, name.encode("utf-8", "surrogateescape")))
    return lines


def as_written(value):
    """A report's string as GoogleTest's JSON writes it, up to its first quote.

    GoogleTest escapes a backslash, a quote and a slash with a backslash, and a
    control character as \\u00XX.
    """
    text = "".join(JSON_ESCAPES.get(c, "\\u%04X" % ord(c) if c < " " else c) for c in str(value))
    return text.split('"', 1)[0]


def sort_number(line):
    """Return the number at the start of a line, as sort -n compares it."""
    sign, whole, fraction = _SORT_NUMBER.match(line).groups()
    fraction = fraction or b""
    if not (whole or fraction):
        return Decimal(0)
    return Decimal((sign + (whole or b"0") + b"." + (fraction or b"0")).decode("ascii"))


def slowest_first(lines):
    """Order listing lines as sort -rn does: by time, then by bytes, both reversed."""
    return sorted(lines, key=lambda line: (sort_number(line), line), reverse=True)


def read_file(path):
    try:
        with open(path, "rb") as handle:
            return handle.read()
    except OSError as error:
        print("lane-report: cannot read %s: %s" % (path, error.strerror), file=sys.stderr)
        return None


def slowest(count, ctest_logs, reports):
    lines = []
    for path in reports:
        data = read_file(path)
        if data is None:
            continue
        try:
            report = json.loads(data.decode("utf-8", "surrogateescape"))
        except ValueError:
            print("lane-report: %s is not a JSON report" % path, file=sys.stderr)
            continue
        lines.extend(report_times(report) if isinstance(report, dict) else [])
    for path in ctest_logs:
        data = read_file(path)
        if data is not None:
            lines.extend(ctest_times(data))
    out = sys.stdout.buffer
    out.write(b"slowest " + os.fsencode(count) + b" tests (information only):\n")
    if _COUNT.fullmatch(count):
        out.writelines(slowest_first(lines)[: int(count)])
    else:
        out.flush()
        print("lane-report: %r is not a whole number of tests" % count, file=sys.stderr)
    out.flush()
    return 0


def selected_any(listing):
    """Whether a ctest -N listing's one "Total Tests:" line counts more than 0."""
    totals = [line.removeprefix(TOTAL) for line in listing.split(b"\n") if line.startswith(TOTAL)]
    if len(totals) != 1:
        return False
    number = _INTEGER.fullmatch(totals[0])
    return bool(number) and int(number.group(1)) > 0


def require_tests(log, command):
    try:
        listing = subprocess.run(command, stdout=subprocess.PIPE, check=False)
    except OSError as error:
        print("lane-report: %s: %s" % (command[0], error.strerror), file=sys.stderr)
        return 127 if isinstance(error, FileNotFoundError) else 126
    if listing.returncode != 0:
        return 128 - listing.returncode if listing.returncode < 0 else listing.returncode
    if selected_any(listing.stdout):
        return 0
    sys.stdout.buffer.write(NO_TESTS)
    sys.stdout.buffer.flush()
    try:
        with open(log, "ab") as handle:
            handle.write(NO_TESTS)
    except OSError as error:
        print("lane-report: cannot append to %s: %s" % (log, error.strerror), file=sys.stderr)
    return NO_TESTS_STATUS


def parse(argv):
    summary, usage, details = __doc__.split("\n\n", 2)
    parser = argparse.ArgumentParser(
        prog="lane-report.py",
        usage="\n       ".join(line.strip() for line in usage.splitlines()),
        description=summary + "\n\n" + details,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    command = argv[0] if argv else None
    parser.add_argument("command", choices=("slowest", "require-tests"), metavar="ACTION")
    if command == "slowest":
        parser.add_argument("count", metavar="COUNT", help="how many tests to list")
        parser.add_argument(
            "--ctest-log", action="append", default=[], metavar="LOG", help="a CTest log to read"
        )
        parser.add_argument("reports", nargs="*", metavar="REPORT", help="a GoogleTest report")
        # Reports may come before or after the logs. COUNT is the word after
        # slowest whatever it starts with: argparse reads a stand-in word in its
        # place, so a count that reads as an option lists no test.
        count = argv[1:2]
        args = parser.parse_intermixed_args(argv[:1] + ["COUNT"] * len(count) + argv[2:])
        args.count = count[0]
        return args
    if command == "require-tests":
        parser.add_argument("log", metavar="LOG", help="the lane's log, appended to")
        parser.add_argument("listing", nargs="+", metavar="LISTING", help="a ctest -N command")
    return parser.parse_args(argv)


def main(argv):
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    args = parse(argv)
    if args.command == "slowest":
        return slowest(args.count, args.ctest_log, args.reports)
    return require_tests(args.log, args.listing)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
