#!/usr/bin/env python3
"""Fail when a Make file holds a program instead of calling one.

    check-make-files.py FILE...

A Make file names targets and variables and calls tools: a program belongs in
tools/build, where it is tested. Each FILE is read and every finding printed
as "FILE:LINE: RULE: TEXT", and their count on standard error. A line continued
with a backslash is read as one line, reported at its first; a comment is
held to long-line alone.

  long-line      a line over 100 columns, a tab reaching the next stop of 8
  interpreter    python -c, perl, awk (gawk, mawk, nawk) or sed, a word of its
                 own outside quoted text, wherever it is
  substitution   $$(, $${ or a backquote: a command substitution or a shell
                 parameter expansion
  loop           for, while, until or select ...; do, or case ... in, in a
                 recipe
  assignment     a shell variable set as a command of its own (name=value
                 followed by ;, &&, || or the line's end) in a recipe or a
                 define; NAME=value before a command is not one
  make-logic     $(if or $(foreach in a recipe or a define, writing shell
                 for each item
  define         a define whose body holds a shell conditional (if ...; then)
                 or loop
  variable       a variable whose value holds a shell conditional or loop
  computed-name  a variable named by expanding another, $(name_$(x)) or
                 $($(x)): each name is written out

Exit status: 0 when no file holds a finding, 1 when one does, 2 on a usage
error or a file that cannot be read.
"""

import argparse
import re
import sys

WIDTH = 100
TAB = 8

QUOTED = re.compile(r"'[^']*'|\"(?:[^\"\\]|\\.)*\"")
# An interpreter is a word of its own: not part of a name such as lint-sed or x.awk.
INTERPRETER = re.compile(
    r"(?<![\w.-])(?:python[0-9.]*\s+(?:-\w+\s+)*-c|perl|[gmn]?awk|sed)(?![\w.-])"
)
SUBSTITUTION = re.compile(r"\$\$\(|\$\$\{|`")
LOOP = re.compile(r"\b(?:for|while|until|select)\b[^;]*;\s*do\b|\bcase\b[^;]*\bin\b")
CONDITIONAL = re.compile(r"\bif\b[^;]*;\s*then\b")
ASSIGNMENT = re.compile(
    r"(?:^|[;&|({]|\bthen\b|\belse\b|\bdo\b)\s*[A-Za-z_][A-Za-z0-9_]*=\S*\s*(?:;|&&|\|\||$)"
)
MAKE_LOGIC = re.compile(r"\$\((?:if|foreach)\s")
MAKE_VARIABLE = re.compile(
    r"^\s*(?:override\s+|export\s+)*[A-Za-z_][A-Za-z0-9_.-]*\s*(?::{1,3}=|\?=|\+=|!=|=)"
)
COMPUTED_NAME = re.compile(r"\$[({][A-Za-z0-9_.-]*\$(?:[({]|[A-Za-z0-9_])")
SHOWN = 100


def columns(line):
    """A line's width with each tab reaching the next stop of TAB."""
    return len(line.expandtabs(TAB))


def logical_lines(lines):
    """Each logical line: (first line number, its text joined, kind), where the
    kind is "recipe", "define" (a define's body), "comment" or "make"."""
    found = []
    in_define = False
    index = 0
    while index < len(lines):
        start = index
        text = lines[index]
        while text.endswith("\\") and index + 1 < len(lines):
            index += 1
            text = text[:-1] + " " + lines[index].lstrip()
        index += 1
        stripped = text.lstrip()
        if stripped.startswith("#") or not stripped:
            kind = "comment"
        elif re.match(r"(?:override\s+|export\s+)*define\b", stripped):
            in_define = True
            kind = "make"
        elif re.match(r"endef\b", stripped):
            in_define = False
            kind = "make"
        elif in_define:
            kind = "define"
        elif text.startswith("\t"):
            kind = "recipe"
        else:
            kind = "make"
        found.append((start + 1, text, kind))
    return found


def rules_broken(text, kind):
    """The rules other than long-line that a logical line of a kind breaks."""
    bare = QUOTED.sub("''", text)
    broken = []
    if INTERPRETER.search(bare):
        broken.append("interpreter")
    if SUBSTITUTION.search(text):
        broken.append("substitution")
    if kind == "recipe" and LOOP.search(bare):
        broken.append("loop")
    if kind in ("recipe", "define"):
        command = re.sub(r"^\t[@+-]*", "", bare)
        if ASSIGNMENT.search(command):
            broken.append("assignment")
        if MAKE_LOGIC.search(text):
            broken.append("make-logic")
    if kind == "define" and (CONDITIONAL.search(bare) or LOOP.search(bare)):
        broken.append("define")
    if kind == "make" and MAKE_VARIABLE.match(text):
        value = re.split(r":{0,3}=|\?=|\+=|!=", bare, maxsplit=1)[1]
        if CONDITIONAL.search(value) or LOOP.search(value):
            broken.append("variable")
    if COMPUTED_NAME.search(text):
        broken.append("computed-name")
    return broken


def shown(text):
    text = " ".join(text.split())
    return text if len(text) <= SHOWN else text[: SHOWN - 4] + " ..."


def check(path, text):
    """Every finding in a Make file's text: (line, rule, text shown)."""
    lines = text.split("\n")
    found = [
        (number, "long-line", shown(line))
        for number, line in enumerate(lines, 1)
        if columns(line) > WIDTH
    ]
    for number, line, kind in logical_lines(lines):
        if kind != "comment":
            found += [(number, rule, shown(line)) for rule in rules_broken(line, kind)]
    return sorted(found, key=lambda finding: finding[0])


def main(argv):
    summary, usage, details = __doc__.split("\n\n", 2)
    parser = argparse.ArgumentParser(
        prog="check-make-files.py",
        usage=usage.strip(),
        description=summary + "\n\n" + details,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("files", nargs="+", metavar="FILE", help="a Make file")
    args = parser.parse_args(argv)
    findings = 0
    unreadable = False
    for path in args.files:
        try:
            with open(path, encoding="utf-8") as handle:
                text = handle.read()
        except (OSError, UnicodeDecodeError) as error:
            reason = error.strerror if isinstance(error, OSError) else "not UTF-8 text"
            print("check-make-files: cannot read %s: %s" % (path, reason), file=sys.stderr)
            unreadable = True
            continue
        for number, rule, line in check(path, text):
            print("%s:%d: %s: %s" % (path, number, rule, line))
            findings += 1
    sys.stdout.flush()
    if findings:
        files = len(args.files)
        print(
            "check-make-files: %d finding%s in %d file%s"
            % (findings, "" if findings == 1 else "s", files, "" if files == 1 else "s"),
            file=sys.stderr,
        )
    return 2 if unreadable else 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
