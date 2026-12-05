"""A stand-in for docker, for the build tools' tests.

Copied into a folder on PATH as docker. Each call appends its arguments, as
a JSON list on one line, to docker.calls in the working folder. create prints
the container id c0ffee and rm the id it is given, as docker does; any other
call prints nothing. STAND_IN_DOCKER_FAIL, "<command>:<n>:<how>", makes the
n-th call of a command (create, cp, rm, compose) fail: with <how> a number it
exits with that status, with a signal's name (TERM) it sends the signal to
the program that called it and then to itself.
"""

import json
import os
import signal
import sys

CONTAINER = "c0ffee"


def main(arguments):
    command = arguments[0] if arguments else ""
    calls = []
    if os.path.exists("docker.calls"):
        with open("docker.calls") as handle:
            calls = [json.loads(line) for line in handle]
    with open("docker.calls", "a") as handle:
        handle.write(json.dumps(arguments) + "\n")
    count = 1 + sum(1 for call in calls if call[:1] == [command])
    failing, _, rest = os.environ.get("STAND_IN_DOCKER_FAIL", "").partition(":")
    at, _, how = rest.partition(":")
    if (failing, at) == (command, str(count)):
        if how.isdigit():
            print("docker stand-in: this %s fails" % command, file=sys.stderr)
            return int(how)
        number = getattr(signal, "SIG" + how)
        os.kill(os.getppid(), number)
        os.kill(os.getpid(), number)
    if command == "create":
        print(CONTAINER)
    elif command == "rm":
        print(arguments[-1])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
