#!/usr/bin/env python3
"""check-shipped-text.py - fail on capture stamps and making-of wording in Markdown.

A shipped page says what the code does and what a run printed, not when or
from which copy of the sources a block was produced. This check holds the
narrow part of that rule a pattern can hold; whether a page reads as an
account of the code as it is stays a matter of reading it.

Every file given is checked, the changelog and the walkthrough template
included, and fenced blocks are read too. A line fails, and is reported as
<file>:<line>: [rules] <text>, when it has:

  date      a date (YYYY-MM-DD) or "(UTC)" in prose, or in a comment line of a
            command block (bash, sh, shell, console, zsh). Not reported: a
            date inside inline code (a timestamp or path example), a full
            timestamp (YYYY-MM-DDThh:mm:ssZ), a changelog release heading
            ("## vX.Y.Z - YYYY-MM-DD"), and any date on a line of captured
            output (a fenced line that is not a command block's comment).
  field     a header capture field: a line beginning **Captured:**,
            **Captured on:** or **Versions:**.
  template  a date placeholder, <YYYY-MM-DD>, anywhere; and an instruction to
            stamp a page: "capture date", "Vernier <version>".
  tree      wording that dates a page by the sources it was made from,
            anywhere, fenced lines included: "development tree", "a later
            tree", "an earlier tree", "that day's tree", "this capture's
            tree", "the tree this page ships in", "the tree this report
            comes from", "at project version N", "project version is N",
            "written for the Vernier", "captured with Vernier". A phrase
            wrapped onto the next line is reported where it starts.

Version identifiers ("bench X.Y.Z", "Valgrind-X.Y.Z") are data and never
reported.

Usage: check-shipped-text.py <file.md>...
Exit status 1 when any line fails, else 0; the count goes to stderr.
"""
import re
import sys

COMMAND_LANGS = {"bash", "sh", "shell", "console", "zsh"}
FENCE = re.compile(r"^\s*(```|~~~)\s*([\w+-]*)")
INLINE_CODE = re.compile(r"`[^`]*`")
DATE = re.compile(r"\b20\d\d-\d\d-\d\d\b|\(UTC\)")
RELEASE_HEADING = re.compile(r"^## v\d+\.\d+\.\d+ - 20\d\d-\d\d-\d\d\s*$")
FIELD = re.compile(r"^\*\*(Captured|Captured on|Versions):\*\*")
PLACEHOLDER = re.compile(r"<YYYY-MM-DD|\bcapture\s+date\b|\bVernier\s+<version>", re.I)
TREE = re.compile(
    r"development\s+tree|\b(a|an|the)\s+(later|earlier)\s+tree\b|that\s+day's\s+tree|"
    r"this\s+capture's\s+tree|tree\s+this\s+page\s+ships\s+in|tree\s+this\s+report\s+comes\s+from|"
    r"\bat\s+project\s+version\s+\d|\bproject\s+version\s+is\s+\d|written\s+for\s+the\s+Vernier|"
    r"captured\s+with\s+Vernier",
    re.I,
)


def starts_on_line(rx, line, nxt):
    """Whether rx matches the line, or a phrase that starts on it and wraps."""
    ctx = line + "\n" + nxt[:60]
    return any(m.start() < len(line) for m in rx.finditer(ctx))


def check(path):
    """The report lines for one file."""
    with open(path, encoding="utf-8") as handle:
        lines = handle.read().split("\n")
    reports = []
    fence_lang = None  # None outside a fence, else the fence's info word
    for i, line in enumerate(lines):
        m = FENCE.match(line)
        if m:
            fence_lang = None if fence_lang is not None else (m.group(2) or "").lower()
            continue
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        rules = []
        prose = fence_lang is None
        comment = (not prose) and fence_lang in COMMAND_LANGS and line.lstrip().startswith("#")
        if prose or comment:
            if DATE.search(INLINE_CODE.sub("``", line)) and not RELEASE_HEADING.match(line):
                rules.append("date")
        if prose and FIELD.match(line):
            rules.append("field")
        if starts_on_line(PLACEHOLDER, line, nxt if prose else ""):
            rules.append("template")
        if starts_on_line(TREE, line, nxt if prose else ""):
            rules.append("tree")
        if rules:
            reports.append(f"{path}:{i + 1}: [{','.join(rules)}] {line.strip()[:140]}")
    return reports


def main(paths):
    failed = 0
    for path in paths:
        for report in check(path):
            failed += 1
            print(report)
    print(f"{failed} line(s) fail the shipped-text check", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
