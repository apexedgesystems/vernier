"""Tests for scripts/check-shipped-text.py, the shipped-text check.

Each case is a small Markdown file: the check must exit with the status given
and report exactly the lines given, so a stamp, a template field, an
instruction to stamp a page and wording that dates a page by its sources fail,
and captured data, version identifiers, inline timestamps, path examples and
changelog release headings pass.
"""

import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "check-shipped-text.py"

FENCE = "```"

CASES = {
    "header_stamp": (
        textwrap.dedent(
            """\
            # Demo 10: GPU Basic Workflow

            **Reference rig:** [NVIDIA Jetson AGX Thor](../../docs/rigs/RIG_THOR_AGX.md)
            **Build:** Release
            **Captured:** 2026-09-23 (UTC). Written for the Vernier 1.0.4 release;
            captured from the development tree at project version 1.0.3, whose CLI
            reported `bench 1.0.3`.

            ## Overview
            """
        ),
        1,
        {5: "date,field,tree", 6: "tree"},
    ),
    "dated_body": (
        textwrap.dedent(
            """\
            ## Step 2

            Steps 2, 3 and 4 come from one later session, 2026-09-29 (UTC), with the
            clocks locked as in Step 1.
            """
        ),
        1,
        {3: "date"},
    ),
    "undated_tree_wording": (
        textwrap.dedent(
            """\
            ## Check Against the Reference

            The reference run was captured from a copy of the development tree without
            its git metadata, so its `gitHash` column reads `unknown`; the bench CLI
            built from the tree this page ships in printed it.
            """
        ),
        1,
        {3: "tree", 5: "tree"},
    ),
    "template_field": (
        textwrap.dedent(
            """\
            **Reference rig:** [<rig name>](../../docs/rigs/RIG_<NAME>.md)
            **Build:** Release
            **Captured:** <YYYY-MM-DD>, Vernier <version>
            """
        ),
        1,
        {3: "field,template"},
    ),
    "stamp_instruction": (
        textwrap.dedent(
            """\
            A walkthrough meets this contract:
            - **A named rig.** Output blocks are pasted from that run, with the capture
              date and the Vernier version.
            """
        ),
        1,
        {2: "template"},
    ),
    "wrapped_phrase": (
        textwrap.dedent(
            """\
            A claim can be checked: "4.0x on a Raspberry Pi 4, Release build, captured
            with Vernier 1.0.4" can.
            """
        ),
        1,
        {1: "tree"},
    ),
    "fenced_comment_and_tree": (
        f"{FENCE}bash\n"
        "# Captured on the Pi 4 rig, 2026-10-17 (UTC)\n"
        "taskset -c 3 ./build/bin/ptests/BenchDemo_01_BasicWorkflow --csv run1.csv\n"
        f"{FENCE}\n"
        "\n"
        f"{FENCE}\n"
        "[BasicWorkflow.JoinV0]  1000.531 us/call\n"
        "from the development tree at project version 1.0.3\n"
        f"{FENCE}\n",
        1,
        {2: "date", 8: "tree"},
    ),
    "clean_header": (
        textwrap.dedent(
            """\
            # Demo 03: gperftools CPU Profiler

            **Reference rig:** [Raspberry Pi 4](../../docs/rigs/RIG_PI4.md)
            **Build:** Release
            **Example:** [`join`](../examples/join/inc/Join.hpp)
            **Tools:** gperftools 2.16 (its CPU profiler and `google-pprof`), valgrind 3.24.0

            ## Overview

            Over twelve runs of step 1's command, with the clocks locked, the ratio read
            46.1x to 50.8x.
            """
        ),
        0,
        {},
    ),
    "captured_data": (
        "Captured output, the CSV's first rows:\n"
        "\n"
        f"{FENCE}\n"
        "test,cycles,repeats,wallMedian,timestamp,gitHash,hostname,platform\n"
        "MyComponent.Encode,10,5,12.5,2026-11-14T19:27:31Z,unknown,pi4,aarch64\n"
        "2026-09-28 04:24:09 run started\n"
        "==156225== Using Valgrind-3.24.0 and LibVEX; rerun with -h for copyright info\n"
        "==156225== Copyright (C) 2003-2024, and GNU GPL'd, by Nicholas Nethercote et al.\n"
        "bench 1.0.3\n"
        f"{FENCE}\n"
        "\n"
        "| Column | Type | Description |\n"
        "| --- | --- | --- |\n"
        "| `timestamp` | string | When the row was built, ISO 8601 in UTC "
        "(`2026-11-14T19:27:31Z`) |\n"
        "\n"
        f"{FENCE}bash\n"
        "./MyTest --profile gperf --profile-output-dir bench-out/2026-05-24/\n"
        f"{FENCE}\n"
        "\n"
        "A run given `--profile-output-dir bench-out/2026-05-24/` writes there; the\n"
        "CLI reports `bench 1.0.4`, and valgrind 3.24.0 prints `Valgrind-3.24.0`.\n",
        0,
        {},
    ),
    "changelog": (
        textwrap.dedent(
            """\
            # Changelog

            ## v1.0.3 - 2026-06-28

            - **The tools report the project version** -- `tools/rust/Cargo.toml` and
              the Python package take it from CMake. CSVs captured with `--target-time`
              before this fix carry a wrong `cycles` column.
              ([#41](https://github.com/apexedgesystems/vernier/pull/41))
            """
        ),
        0,
        {},
    ),
}

REPORT = re.compile(r"^(?P<path>.+):(?P<line>\d+): \[(?P<rules>[a-z,]+)\] ")


def run_check(*paths):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, paths)],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("name", sorted(CASES))
def test_case_reports_exactly_its_lines(tmp_path, name):
    text, expected_exit, expected_lines = CASES[name]
    page = tmp_path / f"{name}.md"
    page.write_text(text, encoding="utf-8")

    result = run_check(page)

    reported = {}
    for line in result.stdout.splitlines():
        m = REPORT.match(line)
        assert m, f"unexpected output line: {line!r}"
        assert m.group("path") == str(page)
        reported[int(m.group("line"))] = m.group("rules")
    assert reported == expected_lines
    assert result.returncode == expected_exit
    assert f"{len(expected_lines)} line(s) fail the shipped-text check" in result.stderr


def test_every_file_is_checked_and_the_count_is_the_total(tmp_path):
    failing = tmp_path / "failing.md"
    failing.write_text(CASES["dated_body"][0], encoding="utf-8")
    passing = tmp_path / "passing.md"
    passing.write_text(CASES["changelog"][0], encoding="utf-8")
    template = tmp_path / "template.md"
    template.write_text(CASES["template_field"][0], encoding="utf-8")

    result = run_check(passing, failing, template)

    assert result.returncode == 1
    assert [line.split(":")[0] for line in result.stdout.splitlines()] == [
        str(failing),
        str(template),
    ]
    assert "2 line(s) fail the shipped-text check" in result.stderr


def test_no_files_exits_zero():
    result = run_check()

    assert result.returncode == 0
    assert result.stdout == ""
