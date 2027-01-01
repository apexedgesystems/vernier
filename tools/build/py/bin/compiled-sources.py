#!/usr/bin/env python3
"""List the C++ sources of a folder that a compile database compiles.

    compiled-sources.py DATABASE FOLDER

Prints a line for each .cc, .cpp or .cxx file in FOLDER, or in a folder of it,
that DATABASE (a compile_commands.json) has an entry for. The line is a regular
expression that matches the file's path alone, as run-clang-tidy takes one to
choose a file.

Exit status: 0 when it lists a source; 1 when there is none, or DATABASE cannot
be read, which it says on standard error; 2 on a usage error.
"""

import argparse
import json
import os
import pathlib
import re
import sys

SUFFIXES = (".cc", ".cpp", ".cxx")


def compiled_sources(entries, folder):
    """Return the C++ sources of folder in a database's entries, each once.

    A path is the one run-clang-tidy matches: an entry's file from its
    directory, without the links resolved. Which are in folder is decided with
    them resolved, so a checkout reached through a link has its sources.
    """
    root = os.path.realpath(folder)
    paths = {os.path.abspath(os.path.join(entry["directory"], entry["file"])) for entry in entries}
    return sorted(
        path
        for path in paths
        if path.endswith(SUFFIXES) and pathlib.Path(os.path.realpath(path)).is_relative_to(root)
    )


def fail(reason):
    print("compiled-sources: %s: run make debug" % reason, file=sys.stderr)
    return 1


def parse(argv):
    summary, usage, details = __doc__.split("\n\n", 2)
    parser = argparse.ArgumentParser(
        prog="compiled-sources.py",
        usage=usage.strip(),
        description=summary + "\n\n" + details,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("database", metavar="DATABASE", help="a compile_commands.json")
    parser.add_argument("folder", metavar="FOLDER", help="the folder whose sources to list")
    return parser.parse_args(argv)


def main(argv):
    args = parse(argv)
    try:
        entries = json.loads(pathlib.Path(args.database).read_bytes())
        sources = compiled_sources(entries, args.folder)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return fail("cannot read %s (%s)" % (args.database, error))
    if not sources:
        return fail("no C++ source of %s in %s" % (args.folder, args.database))
    for source in sources:
        print("^%s$" % re.escape(source))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
