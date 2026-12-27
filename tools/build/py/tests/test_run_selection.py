"""Tests of run-selection.py: a program on a named selection or class, under a sanitizer
or not, and CTest entries by name."""

import json

import pytest

CASES = [
    {"case": "GperfCheckTest.FindsTheAnalyzer", "outcome": "pass"},
    {"case": "GperfCheckTest.ReadsTheProfile", "outcome": "pass"},
    {"case": "TcmallocOptInTest.MappedOnlyWhenRequested", "outcome": "pass"},
]


def report_cases(path):
    report = json.loads(path.read_text())
    return sorted(
        "%s.%s %s" % (t["classname"], t["name"], t["result"])
        for s in report["testsuites"]
        for t in s["testsuite"]
    )


# =============================================================================
# patterns: which program, which cases
# =============================================================================


def test_a_selection_runs_its_program_on_its_patterns_and_keeps_the_report(
    run_tool, program, tree, environment
):
    program("TestBench", CASES)
    done = run_tool(
        "run-selection",
        "patterns",
        "TestBench=GperfCheckTest.*:TcmallocOptInTest.*",
        cwd=tree,
        env=environment,
    )
    assert (done.returncode, done.stderr) == (0, b"")
    assert report_cases(tree / "TestBench.json") == [
        "GperfCheckTest.FindsTheAnalyzer COMPLETED",
        "GperfCheckTest.ReadsTheProfile COMPLETED",
        "TcmallocOptInTest.MappedOnlyWhenRequested COMPLETED",
    ]


def test_a_program_with_a_folder_is_under_bin_and_its_report_takes_its_name(
    run_tool, program, tree, environment
):
    program("dtests/TestBenchComponent", CASES)
    done = run_tool(
        "run-selection", "patterns", "dtests/TestBenchComponent=Gperf*", cwd=tree, env=environment
    )
    assert done.returncode == 0
    assert len(report_cases(tree / "TestBenchComponent.json")) == 2


def test_the_words_of_one_argument_and_of_several_run_in_order(
    run_tool, program, tree, environment
):
    program("TestBenchNsight", CASES)
    program("TestBenchNsightRange", CASES)
    program("TestMonitor", CASES)
    done = run_tool(
        "run-selection",
        "patterns",
        "TestBenchNsight=* TestBenchNsightRange=TcmallocOptInTest.*",
        "TestMonitor=GperfCheckTest.ReadsTheProfile",
        cwd=tree,
        env=environment,
    )
    assert done.returncode == 0
    assert len(report_cases(tree / "TestBenchNsight.json")) == 3
    assert len(report_cases(tree / "TestBenchNsightRange.json")) == 1
    assert len(report_cases(tree / "TestMonitor.json")) == 1


def test_a_selection_without_a_pattern_fails_before_its_program_runs(
    run_tool, program, tree, environment
):
    program("TestBench", CASES)
    done = run_tool("run-selection", "patterns", "TestBench=", cwd=tree, env=environment)
    assert (done.returncode, done.stderr) == (1, b"TestBench: the selection names no pattern\n")
    assert not (tree / "TestBench.json").exists()


def test_each_pattern_must_select_a_test_on_its_own(run_tool, program, tree, environment):
    program("dtests/TestBenchComponent", CASES)
    done = run_tool(
        "run-selection",
        "patterns",
        "dtests/TestBenchComponent=GperfCheckTest.*:GperfRenamedTest.*",
        cwd=tree,
        env=environment,
    )
    assert done.returncode == 1
    assert done.stderr == b"TestBenchComponent: GperfRenamedTest.* selects no test\n"
    assert not (tree / "TestBenchComponent.json").exists()


def test_a_pattern_led_by_a_dash_leaves_out_what_it_selects_wherever_it_stands(
    run_tool, program, tree, environment
):
    program("TestBench", CASES)
    done = run_tool(
        "run-selection",
        "patterns",
        "TestBench=GperfCheckTest.*:-GperfCheckTest.ReadsTheProfile:TcmallocOptInTest.*",
        cwd=tree,
        env=environment,
    )
    assert (done.returncode, done.stderr) == (0, b"")
    assert report_cases(tree / "TestBench.json") == [
        "GperfCheckTest.FindsTheAnalyzer COMPLETED",
        "TcmallocOptInTest.MappedOnlyWhenRequested COMPLETED",
    ]


def test_a_pattern_led_by_a_dash_must_select_a_test_and_cannot_stand_alone(
    run_tool, program, tree, environment
):
    program("TestBench", CASES)
    renamed = run_tool(
        "run-selection",
        "patterns",
        "TestBench=GperfCheckTest.*:-GperfCheckTest.Renamed",
        cwd=tree,
        env=environment,
    )
    assert (renamed.returncode, renamed.stderr) == (
        1,
        b"TestBench: -GperfCheckTest.Renamed selects no test\n",
    )
    alone = run_tool(
        "run-selection", "patterns", "TestBench=-GperfCheckTest.*", cwd=tree, env=environment
    )
    assert (alone.returncode, alone.stderr) == (1, b"TestBench: the selection names no pattern\n")
    assert not (tree / "TestBench.json").exists()


@pytest.mark.parametrize(
    "patterns",
    [
        "GperfCheckTest.ReadsTheProfile:-GperfCheckTest.ReadsTheProfile",
        "GperfCheckTest.*:-GperfCheckTest.FindsTheAnalyzer:-GperfCheckTest.ReadsTheProfile",
        "DISABLED_HeapTest.*",
    ],
)
def test_a_selection_that_leaves_no_test_to_run_fails_before_its_program_runs(
    run_tool, program, tree, environment, patterns
):
    program("TestBench", CASES + [{"case": "DISABLED_HeapTest.ReadsTheProfile", "outcome": "pass"}])
    done = run_tool("run-selection", "patterns", "TestBench=" + patterns, cwd=tree, env=environment)
    assert (done.returncode, done.stderr) == (
        1,
        b"TestBench: the selection leaves no test to run\n",
    )
    assert not (tree / "TestBench.json").exists()


def test_one_case_left_by_the_exclusions_runs(run_tool, program, tree, environment):
    program("TestBench", CASES)
    done = run_tool(
        "run-selection",
        "patterns",
        "TestBench=GperfCheckTest.*:-GperfCheckTest.ReadsTheProfile",
        cwd=tree,
        env=environment,
    )
    assert (done.returncode, done.stderr) == (0, b"")
    assert report_cases(tree / "TestBench.json") == ["GperfCheckTest.FindsTheAnalyzer COMPLETED"]


# =============================================================================
# patterns: the run and its report
# =============================================================================


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"GTEST_TOTAL_SHARDS": "2", "GTEST_SHARD_INDEX": "1"},
        {"GTEST_REPEAT": "0"},
        {"GTEST_ALSO_RUN_DISABLED_TESTS": "1"},
    ],
)
def test_the_callers_gtest_settings_do_not_change_which_tests_run(
    run_tool, program, tree, environment, settings
):
    program("TestBench", CASES[:1] + [{"case": "GperfCheckTest.DISABLED_Flaky", "outcome": "fail"}])
    done = run_tool(
        "run-selection",
        "patterns",
        "TestBench=GperfCheckTest.*",
        cwd=tree,
        env=dict(environment, **settings),
    )
    assert (done.returncode, done.stderr) == (0, b"")
    assert report_cases(tree / "TestBench.json") == [
        "GperfCheckTest.DISABLED_Flaky SUPPRESSED",
        "GperfCheckTest.FindsTheAnalyzer COMPLETED",
    ]


def test_a_run_of_fewer_tests_than_the_selection_leaves_fails(run_tool, program, tree, environment):
    disabled = {"case": "GperfCheckTest.DISABLED_Flaky", "outcome": "fail"}
    program("TestBench", CASES[:2] + [dict(CASES[2], outcome="left out"), disabled])
    done = run_tool("run-selection", "patterns", "TestBench=*", cwd=tree, env=environment)
    assert (done.returncode, done.stderr) == (
        1,
        b"TestBench: ran 2 of the 3 tests the selection leaves to run\n",
    )


def test_a_failing_program_gives_its_status_and_stops_the_run(run_tool, program, tree, environment):
    program("TestBench", [{"case": "Heap.IsKilled", "outcome": "killed"}])
    program("TestMonitor", CASES)
    done = run_tool(
        "run-selection", "patterns", "TestBench=Heap.*", "TestMonitor=*", cwd=tree, env=environment
    )
    assert done.returncode == 143  # 128 and SIGTERM, as the shell reports it
    assert not (tree / "TestMonitor.json").exists()


def test_a_skipped_test_passes_unless_skips_are_refused(run_tool, program, tree, environment):
    program("TestBenchNsightRange", CASES + [{"case": "NsightRangeTest.Skips", "outcome": "skip"}])
    selection = "TestBenchNsightRange=NsightRangeTest.*"
    plain = run_tool("run-selection", "patterns", selection, cwd=tree, env=environment)
    assert plain.returncode == 0
    refused = run_tool(
        "run-selection", "patterns", "--no-skips", selection, cwd=tree, env=environment
    )
    assert refused.returncode == 1
    assert refused.stderr == (
        b"TestBenchNsightRange: a selected test skipped, and this selection refuses skips\n"
    )


def test_a_missing_report_fails_and_an_earlier_one_is_removed_first(
    run_tool, program, tree, environment
):
    program("TestBenchNsight", CASES)
    (tree / "TestBenchNsight.json").write_text('{"from": "an earlier run"}')
    environment["STAND_IN_NO_REPORT"] = "1"
    done = run_tool("run-selection", "patterns", "TestBenchNsight=*", cwd=tree, env=environment)
    assert (done.returncode, done.stderr) == (
        1,
        b"TestBenchNsight: gtest wrote no JSON report of the 3 tests the selection leaves to run\n",
    )
    assert not (tree / "TestBenchNsight.json").exists()


def test_a_program_finds_the_trees_libraries_before_the_callers(
    run_tool, program, tree, environment
):
    program("TestBench", CASES)
    environment["STAND_IN_ENV"] = "1"
    unset = run_tool("run-selection", "patterns", "TestBench=Gperf*", cwd=tree, env=environment)
    assert b"LD_LIBRARY_PATH=%s/lib:\n" % bytes(tree) in unset.stdout
    environment["LD_LIBRARY_PATH"] = "/opt/caller/lib"
    set_ = run_tool("run-selection", "patterns", "TestBench=Gperf*", cwd=tree, env=environment)
    assert b"LD_LIBRARY_PATH=%s/lib:/opt/caller/lib\n" % bytes(tree) in set_.stdout


def test_a_listing_that_fails_gives_its_status_and_stops_before_the_run(
    run_tool, program, tree, environment
):
    program("TestBench", CASES)
    environment["STAND_IN_LIST_STATUS"] = "3"
    done = run_tool("run-selection", "patterns", "TestBench=Gperf*", cwd=tree, env=environment)
    assert (done.returncode, done.stderr) == (3, b"")
    assert not (tree / "TestBench.json").exists()


def test_a_program_that_cannot_start_is_named_with_the_shells_status(run_tool, tree, environment):
    done = run_tool("run-selection", "patterns", "TestBench=*", cwd=tree, env=environment)
    assert done.returncode == 127
    assert done.stderr == b"bin/tests/TestBench: No such file or directory\n"


# =============================================================================
# ctest: CTest entries by name
# =============================================================================


def test_each_name_runs_alone_anchored_with_its_dots_escaped(run_tool, tree, environment):
    done = run_tool(
        "run-selection",
        "ctest",
        "--log",
        "ctest.log",
        "ReadinessCli.GperfHeapWithoutSupport ReadinessCli.Other",
        cwd=tree,
        env=environment,
    )
    assert done.returncode == 0
    assert (tree / "ctest.calls").read_text().splitlines() == [
        "--output-on-failure --no-tests=error -R ^ReadinessCli\\.GperfHeapWithoutSupport$",
        "--output-on-failure --no-tests=error -R ^ReadinessCli\\.Other$",
    ]


def test_ctests_output_goes_to_the_terminal_and_is_appended_to_the_log(run_tool, tree, environment):
    (tree / "ctest.log").write_text("earlier\n")
    done = run_tool(
        "run-selection", "ctest", "--log", "ctest.log", "Readiness.One", cwd=tree, env=environment
    )
    printed = (
        b"ctest ran --output-on-failure --no-tests=error -R ^Readiness\\.One$\n"
        b"LD_LIBRARY_PATH=%s/lib:\n"
        b"ctest's own error output\n" % bytes(tree)
    )
    assert (done.returncode, done.stdout) == (0, printed)
    assert (tree / "ctest.log").read_bytes() == b"earlier\n" + printed


def test_the_first_failing_name_gives_ctests_status_and_stops_the_run(run_tool, tree, environment):
    environment["STAND_IN_CTEST_STATUS"] = json.dumps({"^Readiness\\.Gone$": 8})
    done = run_tool(
        "run-selection",
        "ctest",
        "--log",
        "ctest.log",
        "Readiness.Gone Readiness.Next",
        cwd=tree,
        env=environment,
    )
    assert done.returncode == 8
    assert len((tree / "ctest.calls").read_text().splitlines()) == 1


def test_a_form_without_its_arguments_is_a_usage_error(run_tool, tree, environment):
    assert run_tool("run-selection", "patterns", cwd=tree, env=environment).returncode == 2
    assert run_tool("run-selection", "ctest", "X", cwd=tree, env=environment).returncode == 2
    for blank in (["patterns", " "], ["ctest", "--log", "ctest.log", ""]):
        assert run_tool("run-selection", *blank, cwd=tree, env=environment).returncode == 2
    for alone in (["--sanitizer", "asan"], ["--log", "sanitizer.log"]):
        arguments = ["class", *UNIT, *CLASSED, *alone, "TestBench"]
        assert run_tool("run-selection", *arguments, cwd=tree, env=environment).returncode == 2


# =============================================================================
# class: a program's cases of one class, from the tree's CTest inventory
# =============================================================================

UNIT = ["--class", "unit", "--include", "^unit$", "--exclude", "^(Coverage|component|rig)$"]
COMPONENT = ["--class", "component", "--include", "^component$", "--exclude", "^(Coverage|rig)$"]
CLASSED = ["--classed", "^(unit|component)$"]
CLASSED_CASES = [
    {"case": "PerfStatsTest.EmptyVectorReturnsZeroStats", "outcome": "pass"},
    {"case": "PerfCaseTargetTimeTest.FastOperationRoundNearTarget", "outcome": "pass"},
    {"case": "PerfContentionTest.WorkerThatThrowsEndsTheRun", "outcome": "pass"},
    {"case": "RaplRunTest.ReadsTheEnergyCounter", "outcome": "pass"},
    {"case": "TypedQueueTest/0.PushesAndPops", "outcome": "pass"},
]
UNIT_FILTER = (
    "PerfStatsTest.EmptyVectorReturnsZeroStats:PerfCaseTargetTimeTest.FastOperationRoundNearTarget"
    ":TypedQueueTest/0.PushesAndPops"
)
CLASSED_FILTER = (
    "PerfStatsTest.EmptyVectorReturnsZeroStats:PerfCaseTargetTimeTest.FastOperationRoundNearTarget"
    ":PerfContentionTest.WorkerThatThrowsEndsTheRun:RaplRunTest.ReadsTheEnergyCounter"
    ":TypedQueueTest/0.PushesAndPops"
)


def with_inventory(environment, fixtures):
    environment["STAND_IN_INVENTORY"] = str(fixtures("run-selection") / "inventory.json")
    return environment


def test_a_class_runs_its_programs_cases_as_the_inventory_labels_them(
    run_tool, program, tree, environment, fixtures
):
    program("TestBench", CLASSED_CASES)
    env = with_inventory(environment, fixtures)
    done = run_tool("run-selection", "class", *UNIT, *CLASSED, "TestBench", cwd=tree, env=env)
    assert (done.returncode, done.stderr) == (0, b"")
    assert done.stdout.startswith(
        b"TestBench: the cases the CTest inventory labels unit (TestBench.unit.flags)\n"
    )
    assert (tree / "TestBench.unit.flags").read_text() == "--gtest_filter=%s\n" % UNIT_FILTER
    assert (tree / "TestBench.unclassed.flags").read_text() == "--gtest_filter=*-%s\n" % (
        CLASSED_FILTER
    )
    assert report_cases(tree / "TestBench.json") == [
        "PerfCaseTargetTimeTest.FastOperationRoundNearTarget COMPLETED",
        "PerfStatsTest.EmptyVectorReturnsZeroStats COMPLETED",
        "TypedQueueTest/0.PushesAndPops COMPLETED",
    ]
    # The inventory is read with the class's options, then the classed ones.
    assert (tree / "ctest.calls").read_text().splitlines() == [
        "--show-only=json-v1 -L ^unit$ -LE ^(Coverage|component|rig)$",
        "--show-only=json-v1 -L ^(unit|component)$",
    ]


def test_the_component_class_leaves_a_rig_case_to_the_rig_lane(
    run_tool, program, tree, environment, fixtures
):
    program("TestBench", CLASSED_CASES)
    env = with_inventory(environment, fixtures)
    done = run_tool("run-selection", "class", *COMPONENT, *CLASSED, "TestBench", cwd=tree, env=env)
    assert done.returncode == 0
    assert (tree / "TestBench.component.flags").read_text() == (
        "--gtest_filter=PerfContentionTest.WorkerThatThrowsEndsTheRun\n"
    )


def test_a_program_with_no_case_of_the_class_fails_before_it_runs(
    run_tool, program, tree, environment, fixtures
):
    program("TestMonitor", [{"case": "MonitorTagTest.KeepsItsName", "outcome": "pass"}])
    env = with_inventory(environment, fixtures)
    done = run_tool(
        "run-selection", "class", *COMPONENT, *CLASSED, "TestMonitor", cwd=tree, env=env
    )
    assert (done.returncode, done.stdout) == (1, b"")
    assert done.stderr == b"TestMonitor: the CTest inventory labels none of its cases component\n"
    assert not list(tree.glob("TestMonitor.*flags")) and not (tree / "TestMonitor.json").exists()


def test_a_program_that_holds_none_of_the_cases_labelled_fails_before_it_runs(
    run_tool, program, tree, environment, fixtures
):
    # The inventory labels unit cases of TestBench; this build of it has none.
    program("TestBench", [{"case": "RaplRunTest.ReadsTheEnergyCounter", "outcome": "pass"}])
    env = with_inventory(environment, fixtures)
    done = run_tool("run-selection", "class", *UNIT, *CLASSED, "TestBench", cwd=tree, env=env)
    assert (done.returncode, done.stderr) == (
        1,
        b"TestBench: the selection leaves no test to run\n",
    )
    assert not (tree / "TestBench.json").exists()


def test_a_case_outside_every_classed_entry_is_named_and_fails_the_run(
    run_tool, program, tree, environment, fixtures
):
    program(
        "TestBench",
        CLASSED_CASES
        + [
            {"case": "ScratchClassTest.InNoInventoryEntry", "outcome": "pass"},
            {"case": "ScratchClassTest.RegisteredWithoutAClass", "outcome": "pass"},
        ],
    )
    env = with_inventory(environment, fixtures)
    done = run_tool("run-selection", "class", *UNIT, *CLASSED, "TestBench", cwd=tree, env=env)
    assert (done.returncode, done.stdout) == (1, b"")
    assert done.stderr == (
        b"TestBench: ScratchClassTest.InNoInventoryEntry has no class label in the CTest"
        b" inventory, so no selection runs it\n"
        b"TestBench: ScratchClassTest.RegisteredWithoutAClass has no class label in the CTest"
        b" inventory, so no selection runs it\n"
    )
    assert not (tree / "TestBench.unit.flags").exists() and not (tree / "TestBench.json").exists()


def test_a_program_finds_the_trees_libraries_and_ctest_the_callers(
    run_tool, program, tree, environment, fixtures
):
    program("TestBench", CLASSED_CASES)
    env = with_inventory(environment, fixtures)
    env["STAND_IN_ENV"] = "1"
    done = run_tool("run-selection", "class", *UNIT, *CLASSED, "TestBench", cwd=tree, env=env)
    assert b"LD_LIBRARY_PATH=%s/lib:\n" % bytes(tree) in done.stdout
    assert (tree / "ctest.environment").read_text() == "LD_LIBRARY_PATH=<unset>\n" * 2


def test_a_failing_program_stops_the_class_run_with_its_status(
    run_tool, program, tree, environment, fixtures
):
    program("TestBench", [dict(CLASSED_CASES[0], outcome="killed")] + CLASSED_CASES[1:])
    program("TestMonitor", [{"case": "MonitorTagTest.KeepsItsName", "outcome": "pass"}])
    env = with_inventory(environment, fixtures)
    done = run_tool(
        "run-selection", "class", *UNIT, *CLASSED, "TestBench", "TestMonitor", cwd=tree, env=env
    )
    assert done.returncode == 143
    assert not (tree / "TestMonitor.unit.flags").exists()


def test_a_class_run_without_its_report_fails_and_an_earlier_one_is_removed_first(
    run_tool, program, tree, environment, fixtures
):
    program("TestBench", CLASSED_CASES)
    (tree / "TestBench.json").write_text('{"from": "an earlier run"}')
    env = with_inventory(environment, fixtures)
    env["STAND_IN_NO_REPORT"] = "1"
    done = run_tool("run-selection", "class", *UNIT, *CLASSED, "TestBench", cwd=tree, env=env)
    assert (done.returncode, done.stderr) == (
        1,
        b"TestBench: gtest wrote no JSON report of the 3 tests the selection leaves to run\n",
    )
    assert not (tree / "TestBench.json").exists()


def test_a_programs_filter_is_its_own_entries_found_by_their_real_path(load_tool, fixtures, tree):
    tool = load_tool("run-selection")
    inventory = json.loads(
        (fixtures("run-selection") / "inventory.json").read_text().replace("@TREE@", str(tree))
    )
    (tree / "bin" / "tests").mkdir(parents=True)
    (tree / "bin" / "tests" / "TestBench").write_text("")
    path = str(tree / "bin" / "tests" / "TestBench")
    # Not TestMonitor's entry, the entry with no command or the cmake script;
    # the entry naming the program through tests/../tests is the program's;
    # the coverage entry runs the whole program and adds no filter.
    assert tool.program_filter(inventory, path).split(":") == [
        "PerfStatsTest.EmptyVectorReturnsZeroStats",
        "PerfCaseTargetTimeTest.FastOperationRoundNearTarget",
        "PerfContentionTest.WorkerThatThrowsEndsTheRun",
        "RaplRunTest.ReadsTheEnergyCounter",
        "TypedQueueTest/0.PushesAndPops",
        "ScratchClassTest.RegisteredWithoutAClass",
    ]


def test_a_listing_gives_each_case_with_its_suite_as_gtest_lists_them(load_tool, fixtures):
    tool = load_tool("run-selection")
    listing = (fixtures("run-selection") / "listing.txt").read_bytes()
    assert tool.listed_cases(listing) == [
        b"PerfStatsTest.EmptyVectorReturnsZeroStats",
        b"PerfStatsTest.SingleValueAllStatsMatch",
        b"TypedQueueTest/0.PushesAndPops",
        b"TypedQueueTest/1.PushesAndPops",
        b"SizesTest/BufferSizesTest.FitsTheBuffer/0",
        b"SizesTest/BufferSizesTest.FitsTheBuffer/1",
    ]


def test_a_class_listing_that_fails_gives_its_status_and_stops_before_the_run(
    run_tool, program, tree, environment, fixtures
):
    program("TestBench", CLASSED_CASES)
    env = with_inventory(environment, fixtures)
    env["STAND_IN_LIST_STATUS"] = "3"
    done = run_tool("run-selection", "class", *UNIT, *CLASSED, "TestBench", cwd=tree, env=env)
    assert (done.returncode, done.stderr) == (3, b"")
    assert not (tree / "TestBench.unit.flags").exists()


# =============================================================================
# class --sanitizer: the run under a sanitizer's failure policy, failing on any report
# =============================================================================

PASSING = CLASSED_CASES[:2]
REMEDY = (
    b"[tsan] ThreadSanitizer could not run here: it needs ASLR off for its own process, and"
    b" this process may not turn it off. Run make compose-tsan (the dev service allows the"
    b" personality call that does it), or setarch -R make tsan where that call is allowed.\n"
)


@pytest.fixture()
def sanitized(run_tool, tree, environment, fixtures):
    """The class form under a sanitizer, run in the tree as make runs it there."""
    env = with_inventory(environment, fixtures)

    def run(sanitizer, *programs, cwd=tree):
        arguments = ["--sanitizer", sanitizer, "--log", "sanitizer.log", *UNIT, *CLASSED]
        return run_tool("run-selection", "class", *arguments, *programs, cwd=cwd, env=env)

    return run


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
def test_the_policy_is_appended_to_whatever_the_caller_sets(load_tool, sanitizer, caller, expected):
    got = load_tool("run-selection").policy_environment(sanitizer, dict(caller, PATH="/bin"))
    names = ("ASAN_OPTIONS", "LSAN_OPTIONS", "TSAN_OPTIONS", "UBSAN_OPTIONS")
    assert {k: v for k, v in got.items() if k in names} == expected
    assert got["PATH"] == "/bin"


def test_the_programs_run_under_the_policy_and_find_the_libraries_of_the_tree_as_entered(
    sanitized, program, tree, environment
):
    program("TestBench", PASSING)
    link = tree.parent / (tree.name + "-link")
    link.symlink_to(tree)
    environment.update(PWD=str(link), STAND_IN_ENV="1", ASAN_OPTIONS="halt_on_error=0:exitcode=0")
    done = sanitized("asan", "TestBench", cwd=link)
    assert done.returncode == 0
    assert b"ASAN_OPTIONS=halt_on_error=0:exitcode=0:halt_on_error=1:exitcode=1\n" in done.stdout
    assert b"LSAN_OPTIONS=exitcode=1\n" in done.stdout
    assert b"LD_LIBRARY_PATH=%s/lib:\n" % bytes(link) in done.stdout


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
def test_the_log_is_searched_for_each_sanitizers_report_lines(load_tool, fixtures, name, found):
    log = (fixtures("run-selection") / name).read_bytes()
    lines = load_tool("run-selection").report_lines(log)
    assert [line[: len(start)] for line, start in zip(lines, found)] == found
    assert len(lines) == len(found)


def test_report_text_counts_only_where_a_runtime_writes_it(load_tool):
    log = (
        b"note: ==12==ERROR: AddressSanitizer: quoted by a test\n"
        b"note: WARNING: ThreadSanitizer: quoted by a test\n"
        b"note: SUMMARY: AddressSanitizer: quoted by a test\n"
        b"value.cpp:3:5: runtime error: shift exponent 40 is too large\n"
    )
    assert load_tool("run-selection").report_lines(log) == [
        b"value.cpp:3:5: runtime error: shift exponent 40 is too large"
    ]


def test_at_most_twenty_report_lines_are_kept(load_tool):
    log = b"".join(b"==%d==ERROR: AddressSanitizer: one of many\n" % n for n in range(25))
    lines = load_tool("run-selection").report_lines(log)
    assert len(lines) == 20 and lines[0].startswith(b"==0==") and lines[-1].startswith(b"==19==")


def test_a_clean_run_starts_its_log_empty_and_copies_what_ran_to_it(sanitized, program, tree):
    program("TestBench", PASSING)
    (tree / "sanitizer.log").write_text("an earlier run\n")
    done = sanitized("asan", "TestBench")
    assert (done.returncode, done.stderr) == (0, b"")
    log = (tree / "sanitizer.log").read_bytes()
    assert log.startswith(
        b"TestBench: the cases the CTest inventory labels unit (TestBench.unit.flags)\n"
    )
    assert done.stdout == log


def test_a_report_from_a_passing_program_fails_the_run(sanitized, program, tree):
    planted = b"==4242==ERROR: AddressSanitizer: planted by a passing test"
    program("TestBench", [dict(PASSING[0], print=planted.decode())] + PASSING[1:])
    done = sanitized("asan", "TestBench")
    assert done.returncode == 1
    assert done.stderr == b"[asan] A sanitizer report is in %s/sanitizer.log:\n%s\n" % (
        bytes(tree),
        planted,
    )


@pytest.mark.parametrize("outcome", ["fail", "killed"])
def test_a_failing_program_fails_the_run_with_status_1_and_stops_it(
    sanitized, program, tree, outcome
):
    program(
        "TestBench", [dict(PASSING[0], outcome=outcome, print="==1==ERROR: AddressSanitizer: x")]
    )
    program("TestMonitor", [{"case": "MonitorTagTest.KeepsItsName", "outcome": "pass"}])
    done = sanitized("asan", "TestBench", "TestMonitor")
    assert (done.returncode, done.stderr) == (1, b"")
    assert not (tree / "TestMonitor.unit.flags").exists()


def test_a_rule_that_fails_goes_to_the_log_and_fails_the_run(sanitized, program, tree):
    program("dtests/TestBenchComponent", PASSING)
    done = sanitized("ubsan", "dtests/TestBenchComponent")
    message = b"TestBenchComponent: the CTest inventory labels none of its cases unit\n"
    assert (done.returncode, done.stdout, done.stderr) == (1, message, b"")
    assert (tree / "sanitizer.log").read_bytes() == message


def test_tsan_names_the_remedy_when_its_runtime_cannot_start(sanitized, program, fixtures):
    fatal = (fixtures("run-selection") / "tsan_mapping_fatal.txt").read_text().splitlines()[0]
    program("TestBench", [dict(PASSING[0], outcome="fail", print=fatal)])
    assert sanitized("tsan", "TestBench").stderr == REMEDY
    assert sanitized("asan", "TestBench").stderr == b""
    program("TestBench", [dict(PASSING[0], outcome="fail")])
    assert sanitized("tsan", "TestBench").stderr == b""
