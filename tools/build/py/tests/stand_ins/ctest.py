"""A stand-in for ctest, for the build tools' tests.

Copied into a folder on PATH as ctest. Each call appends its arguments, one
line, to ctest.calls in the working folder, prints "ctest ran <arguments>" and
the LD_LIBRARY_PATH it was given on standard output and "ctest's own error
output" on standard error, and exits with the status that STAND_IN_CTEST_STATUS,
a JSON object of -R argument to status, gives its -R argument (0 otherwise).
"""

import json
import os
import sys


def main(arguments):
    with open("ctest.calls", "a") as calls:
        calls.write(" ".join(arguments) + "\n")
    pattern = arguments[arguments.index("-R") + 1] if "-R" in arguments else ""
    print("ctest ran " + " ".join(arguments))
    print("LD_LIBRARY_PATH=" + os.environ.get("LD_LIBRARY_PATH", "<unset>"), flush=True)
    print("ctest's own error output", file=sys.stderr, flush=True)
    return json.loads(os.environ.get("STAND_IN_CTEST_STATUS", "{}")).get(pattern, 0)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
