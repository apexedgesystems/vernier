"""A stand-in for a GoogleTest program, for the build tools' tests.

Copied into a test's folder as an executable program; its cases are the JSON
table at <program>.cases.json: [{"case": "Suite.Name", "outcome": "pass" |
"fail" | "skip" | "killed", "print": "a line"}, ...]. It reads the flags a
GoogleTest program reads: --gtest_list_tests, --gtest_filter=,
--gtest_flagfile= (one flag a line, read where it stands) and
--gtest_output=json:<file>; a filter selects as GoogleTest's does. A run
prints each case's line, writes the report, and exits 1 when a case failed. A
case that is killed ends the program by SIGTERM before any report is written.
With STAND_IN_ENV set, it first prints LD_LIBRARY_PATH and each *SAN_OPTIONS
variable it was given, as NAME=value lines (<unset> for one it was not); with
STAND_IN_NO_REPORT set, it writes no report; a listing exits with the status
STAND_IN_LIST_STATUS names (0 by default).
"""

import json
import os
import re
import signal
import sys

ENVIRONMENT = ("LD_LIBRARY_PATH", "ASAN_OPTIONS", "LSAN_OPTIONS", "TSAN_OPTIONS", "UBSAN_OPTIONS")


def pattern_regex(pattern):
    """A GoogleTest filter pattern: * any text, ? any one character."""
    parts = (".*" if c == "*" else "." if c == "?" else re.escape(c) for c in pattern)
    return re.compile("".join(parts) + r"\Z")


def selects(text, name):
    positive, dash, negative = text.partition("-")
    if dash and not positive:
        positive = "*"
    if not any(pattern_regex(p).match(name) for p in positive.split(":")):
        return False
    return not (dash and any(pattern_regex(p).match(name) for p in negative.split(":")))


def flags(arguments, found=None):
    """The flags given, a flag file's lines taking effect where the file stands."""
    found = found if found is not None else {"filter": "*", "list": False, "output": None}
    for argument in arguments:
        if argument.startswith("--gtest_flagfile="):
            with open(argument.partition("=")[2]) as handle:
                flags([line.strip() for line in handle if line.strip()], found)
        elif argument.startswith("--gtest_filter="):
            found["filter"] = argument.partition("=")[2]
        elif argument == "--gtest_list_tests":
            found["list"] = True
        elif argument.startswith("--gtest_output=json:"):
            found["output"] = argument.partition("json:")[2]
    return found


def report(results):
    suites = {}
    for case, outcome in results:
        suite, _, name = case.partition(".")
        test = {
            "name": name,
            "status": "RUN",
            "result": "SKIPPED" if outcome == "skip" else "COMPLETED",
            "time": "0.001s",
            "classname": suite,
        }
        if outcome == "fail":
            test["failures"] = [{"failure": "stand-in failure", "type": ""}]
        suites.setdefault(suite, []).append(test)
    return {
        "tests": len(results),
        "name": "AllTests",
        "testsuites": [{"name": s, "testsuite": t} for s, t in suites.items()],
    }


def main(arguments):
    with open(sys.argv[0] + ".cases.json") as handle:
        cases = json.load(handle)
    if os.environ.get("STAND_IN_ENV"):
        for name in ENVIRONMENT:
            print("%s=%s" % (name, os.environ.get(name, "<unset>")))
    given = flags(arguments)
    chosen = [c for c in cases if selects(given["filter"], c["case"])]
    if given["list"]:
        suite = None
        for c in chosen:
            name, _, test = c["case"].partition(".")
            if name != suite:
                print(name + ".")
                suite = name
            print("  " + test)
        return int(os.environ.get("STAND_IN_LIST_STATUS", "0"))
    results = []
    for c in chosen:
        print("[ RUN      ] " + c["case"], flush=True)
        if c.get("print"):
            print(c["print"], flush=True)
        if c["outcome"] == "killed":
            os.kill(os.getpid(), signal.SIGTERM)
        results.append((c["case"], c["outcome"]))
    if given["output"] and not os.environ.get("STAND_IN_NO_REPORT"):
        with open(given["output"], "w") as handle:
            json.dump(report(results), handle, indent=2)
    return 1 if any(outcome == "fail" for _, outcome in results) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
