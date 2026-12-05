"""Tests of run-selection.py: a program on a named selection, CTest entries by name."""

import json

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


# =============================================================================
# patterns: the run and its report
# =============================================================================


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


def test_a_missing_report_fails_when_skips_are_refused(run_tool, program, tree, environment):
    program("TestBenchNsight", CASES)
    environment["STAND_IN_NO_REPORT"] = "1"
    plain = run_tool("run-selection", "patterns", "TestBenchNsight=*", cwd=tree, env=environment)
    assert plain.returncode == 0
    refused = run_tool(
        "run-selection", "patterns", "--no-skips", "TestBenchNsight=*", cwd=tree, env=environment
    )
    assert (refused.returncode, refused.stderr) == (
        1,
        b"TestBenchNsight: gtest wrote no JSON report\n",
    )


def test_the_report_of_an_earlier_run_is_removed_first(run_tool, program, tree, environment):
    program("TestBenchNsight", CASES)
    (tree / "TestBenchNsight.json").write_text('{"from": "an earlier run"}')
    environment["STAND_IN_NO_REPORT"] = "1"
    done = run_tool(
        "run-selection", "patterns", "--no-skips", "TestBenchNsight=*", cwd=tree, env=environment
    )
    assert (done.returncode, done.stderr) == (1, b"TestBenchNsight: gtest wrote no JSON report\n")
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


def test_the_inventory_is_read_with_the_class_options_then_the_classed_ones(
    run_tool, program, tree, environment, fixtures
):
    program("TestBench", CLASSED_CASES)
    env = with_inventory(environment, fixtures)
    run_tool("run-selection", "class", *UNIT, *CLASSED, "TestBench", cwd=tree, env=env)
    assert (tree / "ctest.calls").read_text().splitlines() == [
        "--show-only=json-v1 -L ^unit$ -LE ^(Coverage|component|rig)$",
        "--show-only=json-v1 -L ^(unit|component)$",
    ]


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


def test_the_report_of_an_earlier_class_run_is_removed_first(
    run_tool, program, tree, environment, fixtures
):
    program("TestBench", CLASSED_CASES)
    (tree / "TestBench.json").write_text('{"from": "an earlier run"}')
    env = with_inventory(environment, fixtures)
    env["STAND_IN_NO_REPORT"] = "1"
    done = run_tool("run-selection", "class", *UNIT, *CLASSED, "TestBench", cwd=tree, env=env)
    assert done.returncode == 0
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
