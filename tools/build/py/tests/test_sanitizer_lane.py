"""Tests of sanitizer-lane.py: a selection under a sanitizer, failing on any report."""

import pathlib
import shutil
import subprocess
import sys

import pytest

UNIT = [
    "--class",
    "unit",
    "--include",
    "^unit$",
    "--exclude",
    "^(Coverage|component|rig)$",
    "--classed",
    "^(unit|component)$",
]
PASSING = [
    {"case": "PerfStatsTest.EmptyVectorReturnsZeroStats", "outcome": "pass"},
    {"case": "PerfCaseTargetTimeTest.FastOperationRoundNearTarget", "outcome": "pass"},
]
REMEDY = (
    b"[tsan] ThreadSanitizer could not run here: it needs ASLR off for its own process, and"
    b" this process may not turn it off. Run make compose-tsan (the dev service allows the"
    b" personality call that does it), or setarch -R make tsan where that call is allowed.\n"
)


@pytest.fixture(scope="module")
def tool(load_tool):
    return load_tool("sanitizer-lane")


@pytest.fixture()
def lane(run_tool, program, tree, environment, fixtures):
    """Run the tool from the tree's parent folder on the tree, as make runs it
    from the source tree on build/<sanitizer>."""
    environment["STAND_IN_INVENTORY"] = str(fixtures("run-selection") / "inventory.json")
    environment["PWD"] = str(tree.parent)

    def run(sanitizer, *programs, slowest="10"):
        arguments = ["--tree", tree.name, "--log", "sanitizer.log", *UNIT, "--slowest=" + slowest]
        return run_tool(
            "sanitizer-lane", sanitizer, *arguments, *programs, cwd=tree.parent, env=environment
        )

    return run


# =============================================================================
# The failure policy
# =============================================================================


@pytest.mark.parametrize(
    "sanitizer, caller, expected",
    [
        (
            "asan",
            {},
            {
                "ASAN_OPTIONS": "halt_on_error=1:exitcode=1",
                "LSAN_OPTIONS": "exitcode=1",
                "UBSAN_OPTIONS": "exitcode=1",
            },
        ),
        (
            "asan",
            {"ASAN_OPTIONS": "", "LSAN_OPTIONS": "exitcode=0", "UBSAN_OPTIONS": "verbosity=1"},
            {
                "ASAN_OPTIONS": "halt_on_error=1:exitcode=1",
                "LSAN_OPTIONS": "exitcode=0:exitcode=1",
                "UBSAN_OPTIONS": "verbosity=1:exitcode=1",
            },
        ),
        (
            "asan",
            {"ASAN_OPTIONS": "halt_on_error=0:exitcode=0"},
            {
                "ASAN_OPTIONS": "halt_on_error=0:exitcode=0:halt_on_error=1:exitcode=1",
                "LSAN_OPTIONS": "exitcode=1",
                "UBSAN_OPTIONS": "exitcode=1",
            },
        ),
        (
            "tsan",
            {"TSAN_OPTIONS": "exitcode=0", "ASAN_OPTIONS": "kept=1"},
            {
                "TSAN_OPTIONS": "exitcode=0:exitcode=66",
                "UBSAN_OPTIONS": "exitcode=66",
                "ASAN_OPTIONS": "kept=1",
            },
        ),
        ("ubsan", {}, {"UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1:exitcode=1"}),
        ("ubsan", {"UBSAN_OPTIONS": ""}, {"UBSAN_OPTIONS": "halt_on_error=1:exitcode=1"}),
        (
            "ubsan",
            {"UBSAN_OPTIONS": "halt_on_error=0:exitcode=0"},
            {"UBSAN_OPTIONS": "halt_on_error=0:exitcode=0:halt_on_error=1:exitcode=1"},
        ),
    ],
)
def test_the_policy_is_appended_to_whatever_the_caller_sets(tool, sanitizer, caller, expected):
    got = tool.policy_environment(sanitizer, dict(caller, PATH="/bin"))
    names = ("ASAN_OPTIONS", "LSAN_OPTIONS", "TSAN_OPTIONS", "UBSAN_OPTIONS")
    assert {k: v for k, v in got.items() if k in names} == expected
    assert got["PATH"] == "/bin"


def test_the_programs_run_under_the_policy_and_find_the_trees_libraries(
    lane, program, tree, environment
):
    program("TestBench", PASSING)
    environment["STAND_IN_ENV"] = "1"
    environment["ASAN_OPTIONS"] = "halt_on_error=0:exitcode=0"
    done = lane("asan", "TestBench")
    assert done.returncode == 0
    assert b"ASAN_OPTIONS=halt_on_error=0:exitcode=0:halt_on_error=1:exitcode=1\n" in done.stdout
    assert b"LSAN_OPTIONS=exitcode=1\n" in done.stdout
    assert b"LD_LIBRARY_PATH=%s/lib:\n" % bytes(tree) in done.stdout


# =============================================================================
# The search of the log
# =============================================================================


@pytest.mark.parametrize(
    "name, found",
    [
        ("asan_use_after_free.txt", [b"==2322==ERROR: AddressSanitizer:", b"SUMMARY: Address"]),
        ("lsan_leak.txt", [b"==158==ERROR: LeakSanitizer:", b"SUMMARY: AddressSanitizer:"]),
        ("tsan_data_race.txt", [b"WARNING: ThreadSanitizer: data race", b"SUMMARY: Thread"]),
        ("ubsan_signed_overflow.txt", [b"/workspace/src/", b"SUMMARY: Undefined"]),
        ("tsan_mapping_fatal.txt", []),
        ("clean_run.txt", []),
    ],
)
def test_the_log_is_searched_for_each_sanitizers_report_lines(tool, fixtures, name, found):
    lines = tool.report_lines((fixtures("sanitizer-lane") / name).read_bytes())
    assert [line[: len(start)] for line, start in zip(lines, found)] == found
    assert len(lines) == len(found)


def test_report_text_counts_only_where_a_runtime_writes_it(tool):
    log = (
        b"note: ==12==ERROR: AddressSanitizer: quoted by a test\n"
        b"note: WARNING: ThreadSanitizer: quoted by a test\n"
        b"note: SUMMARY: AddressSanitizer: quoted by a test\n"
        b"value.cpp:3:5: runtime error: shift exponent 40 is too large\n"
    )
    assert tool.report_lines(log) == [
        b"value.cpp:3:5: runtime error: shift exponent 40 is too large"
    ]


def test_at_most_twenty_report_lines_are_kept(tool):
    log = b"".join(b"==%d==ERROR: AddressSanitizer: one of many\n" % n for n in range(25))
    lines = tool.report_lines(log)
    assert len(lines) == 20 and lines[0].startswith(b"==0==") and lines[-1].startswith(b"==19==")


# =============================================================================
# The run, end to end
# =============================================================================


def test_a_clean_run_logs_what_ran_and_ends_with_the_listing(lane, program, tree):
    program("TestBench", PASSING)
    (tree / "sanitizer.log").write_text("an earlier run\n")
    done = lane("asan", "TestBench", slowest="1")
    assert (done.returncode, done.stderr) == (0, b"")
    log = (tree / "sanitizer.log").read_bytes()
    assert not log.startswith(b"an earlier run")
    assert log.startswith(
        b"TestBench: the cases the CTest inventory labels unit (TestBench.unit.flags)\n"
    )
    listing = b"slowest 1 tests (information only):\n"
    assert log.endswith(listing + b"      0.00 s  PerfStatsTest.EmptyVectorReturnsZeroStats\n")
    assert done.stdout == log


def test_a_count_that_reads_as_an_option_lists_none_and_the_lane_passes(lane, program, tree):
    program("TestBench", PASSING)
    done = lane("asan", "TestBench", slowest="--bogus")
    assert done.returncode == 0
    assert done.stderr == b"lane-report: '--bogus' is not a whole number of tests\n"
    log = (tree / "sanitizer.log").read_bytes()
    assert log.endswith(b"\nslowest --bogus tests (information only):\n")
    assert done.stdout == log


@pytest.mark.parametrize(
    "listing, status",
    [("raise SystemExit(3)", 3), ("import os, signal\nos.kill(os.getpid(), signal.SIGTERM)", 143)],
    ids=["exit-3", "SIGTERM"],
)
def test_a_listing_that_fails_gives_the_lane_its_status(
    tool, program, tree, environment, fixtures, tmp_path_factory, listing, status
):
    # The tool beside a stand-in lane-report.py that fails as given.
    copy = tmp_path_factory.mktemp("bin")
    for name in ("sanitizer-lane.py", "run-selection.py"):
        shutil.copy(pathlib.Path(tool.__file__).with_name(name), copy / name)
    (copy / "lane-report.py").write_text(listing + "\n")
    program("TestBench", PASSING)
    environment["STAND_IN_INVENTORY"] = str(fixtures("run-selection") / "inventory.json")
    environment["PWD"] = str(tree.parent)
    arguments = ["--tree", tree.name, "--log", "sanitizer.log", *UNIT, "TestBench"]
    done = subprocess.run(
        [sys.executable, str(copy / "sanitizer-lane.py"), "asan", *arguments],
        cwd=tree.parent,
        env=environment,
        capture_output=True,
        check=False,
    )
    assert done.returncode == status
    assert (tree / "TestBench.json").exists()


def test_a_status_is_the_shells_128_and_the_signal_for_a_killed_process(tool):
    assert [tool.status_of(code) for code in (0, 2, -15)] == [0, 2, 143]


def test_a_report_from_a_passing_program_fails_the_lane(lane, program, tree):
    planted = "==4242==ERROR: AddressSanitizer: planted by a passing test"
    program("TestBench", [dict(PASSING[0], print=planted)] + PASSING[1:])
    done = lane("asan", "TestBench")
    assert done.returncode == 1
    assert done.stderr == b"[asan] A sanitizer report is in %s/sanitizer.log:\n%s\n" % (
        tree.name.encode(),
        planted.encode(),
    )
    assert b"slowest" not in (tree / "sanitizer.log").read_bytes()


def test_a_failing_program_fails_the_lane_and_stops_the_run(lane, program, tree):
    program(
        "TestBench", [dict(PASSING[0], outcome="fail", print="==1==ERROR: AddressSanitizer: x")]
    )
    program("TestMonitor", [{"case": "MonitorTagTest.KeepsItsName", "outcome": "pass"}])
    done = lane("asan", "TestBench", "TestMonitor")
    assert (done.returncode, done.stderr) == (1, b"")
    assert not (tree / "TestMonitor.unit.flags").exists()


def test_a_rule_that_fails_goes_to_the_log_and_fails_the_lane(lane, program, tree):
    program("dtests/TestBenchComponent", PASSING)
    done = lane("ubsan", "dtests/TestBenchComponent")
    message = b"TestBenchComponent: the CTest inventory labels none of its cases unit\n"
    assert (done.returncode, done.stdout, done.stderr) == (1, message, b"")
    assert (tree / "sanitizer.log").read_bytes() == message


def test_tsan_names_the_remedy_when_its_runtime_cannot_start(lane, program, tree, fixtures):
    fatal = (fixtures("sanitizer-lane") / "tsan_mapping_fatal.txt").read_text().splitlines()[0]
    program("TestBench", [dict(PASSING[0], outcome="fail", print=fatal)])
    assert lane("tsan", "TestBench").stderr == REMEDY
    assert lane("asan", "TestBench").stderr == b""
    program("TestBench", [dict(PASSING[0], outcome="fail")])
    assert lane("tsan", "TestBench").stderr == b""


def test_a_program_ended_by_a_signal_fails_the_lane_with_status_1(lane, program):
    program("TestBench", [dict(PASSING[0], outcome="killed")])
    assert lane("asan", "TestBench").returncode == 1


def test_the_tree_is_entered_as_a_shell_enters_it(run_tool, program, tree, environment, fixtures):
    program("TestBench", PASSING)
    link = tree.parent / (tree.name + "-link")
    link.symlink_to(tree)
    environment["STAND_IN_INVENTORY"] = str(fixtures("run-selection") / "inventory.json")
    environment["STAND_IN_ENV"] = "1"
    environment["PWD"] = str(tree.parent)
    done = run_tool(
        "sanitizer-lane",
        "asan",
        "--tree",
        link.name,
        "--log",
        "sanitizer.log",
        *UNIT,
        "TestBench",
        cwd=tree.parent,
        env=environment,
    )
    assert done.returncode == 0
    assert b"LD_LIBRARY_PATH=%s/lib:\n" % bytes(link) in done.stdout
