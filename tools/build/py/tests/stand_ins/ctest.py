"""A stand-in for ctest, for the build tools' tests.

Copied into a folder on PATH as ctest. Each call appends its arguments, one
line, to ctest.calls in the working folder, and the LD_LIBRARY_PATH it was
given to ctest.environment.

With --show-only=json-v1 it prints the inventory at STAND_IN_INVENTORY, @TREE@
in it replaced by the working folder, keeping the entries -L selects and -LE
does not: an entry is selected when one of its labels matches the regular
expression, as ctest does. Otherwise it prints "ctest ran <arguments>" and the
LD_LIBRARY_PATH it was given on standard output and "ctest's own error output"
on standard error, and exits with the status that STAND_IN_CTEST_STATUS, a JSON
object of -R argument to status, gives its -R argument (0 otherwise).
"""

import json
import os
import re
import sys


def option(arguments, name):
    return arguments[arguments.index(name) + 1] if name in arguments else None


def labels(entry):
    found = [p["value"] for p in entry.get("properties", []) if p["name"] == "LABELS"]
    return found[0] if found else []


def show_inventory(arguments):
    with open(os.environ["STAND_IN_INVENTORY"]) as handle:
        inventory = json.loads(handle.read().replace("@TREE@", os.getcwd()))
    include, exclude = option(arguments, "-L"), option(arguments, "-LE")
    inventory["tests"] = [
        entry
        for entry in inventory["tests"]
        if (include is None or any(re.search(include, label) for label in labels(entry)))
        and not (exclude and any(re.search(exclude, label) for label in labels(entry)))
    ]
    print(json.dumps(inventory))
    return 0


def main(arguments):
    library_path = os.environ.get("LD_LIBRARY_PATH", "<unset>")
    with open("ctest.calls", "a") as calls:
        calls.write(" ".join(arguments) + "\n")
    with open("ctest.environment", "a") as environment:
        environment.write("LD_LIBRARY_PATH=%s\n" % library_path)
    if "--show-only=json-v1" in arguments:
        return show_inventory(arguments)
    print("ctest ran " + " ".join(arguments))
    print("LD_LIBRARY_PATH=" + library_path, flush=True)
    print("ctest's own error output", file=sys.stderr, flush=True)
    return json.loads(os.environ.get("STAND_IN_CTEST_STATUS", "{}")).get(option(arguments, "-R"), 0)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
