"""Tests of lane-report.py: the slowest-tests listing and the no-tests stop."""

import json
import sys

import pytest

HEADER = b"slowest 10 tests (information only):\n"


@pytest.fixture(scope="module")
def tool(load_tool):
    return load_tool("lane-report")


@pytest.fixture(scope="module")
def data(fixtures):
    return fixtures("lane-report")


# =============================================================================
# The listing: which lines and reports it reads
# =============================================================================


def test_a_ctest_log_lists_each_result_line_and_nothing_else(tool, data):
    lines = tool.ctest_times((data / "ctest_log.txt").read_bytes())
    names = sorted(line.split()[-1] for line in lines)
    # Twelve result lines of two passes; not the start lines, the summaries,
    # the failed-test list or a result line echoed inside a test's output.
    assert names == sorted(
        [
            b"PerfStatsTest.EmptyVectorReturnsZeroStats",
            b"PerfCsvTest.HeaderEndsWithNewline",
            b"PerfCsvTest.RowEndsWithNewline",
            b"ProfilerEnv.BpftraceAttachViableNeedsNoTimeout",
            b"CsvTest.FailsOnPurpose",
            b"GpuTest.NeedsADevice",
            b"Crash.SegFaults",
            b"MonitorTest.Starts",
            b"MonitorTest.Stops",
            b"ReadinessCli.WatchdogStopsAHungRun",
            b"PerfCaseTargetTimeTest.FastOperationRoundNearTarget",
            b"ZombieCount.ChildStillReleasingAfterTheGraceCounts",
        ]
    )


def test_a_result_line_gives_its_fourth_field_and_the_field_before_the_last(tool):
    line = b" 7/10 Test  #8: Crash.SegFaults ......***Exception: SegFault   0.05 sec"
    assert tool.ctest_times(line) == [b"      0.05 s  Crash.SegFaults\n"]


def test_a_report_lists_its_tests_disabled_ones_included_and_no_suite(tool, data):
    report = json.loads((data / "gtest_report.txt").read_text())
    assert sorted(tool.report_times(report)) == sorted(
        [
            b"      0.04 s  CsvOpenFailureDeathTest.AMissingDirectoryStopsTheRun\n",
            b"      1.23 s  CsvOpenFailureDeathTest.ADirectoryAsThePathStopsTheRun\n",
            b"      0.00 s  CsvOpenFailureDeathTest.DISABLED_KeepsItsTime\n",
            b"      0.00 s  GperfCheckTest.SkipsWithoutTheAnalyzer\n",
            b"      0.00 s  GperfCheckTest.FailsOnPurpose\n",
            b"      0.00 s  GperfCheckTest.TakesTwoMilliseconds\n",
            b"     12.35 s  ReadinessFixtureRun.GperfHeapCapture\n",
            b"      2.50 s  SizesTest\\/BufferSizesTest.FitsTheBuffer\\/0\n",
        ]
    )


def test_a_name_is_listed_as_the_report_writes_it_up_to_its_first_quote(tool):
    assert tool.as_written("SizesTest/BufferSizesTest") == "SizesTest\\/BufferSizesTest"
    assert tool.as_written("Back\\slash\ttab\x01") == "Back\\\\slash\\ttab\\u0001"
    assert tool.as_written('Quoted"Rest') == "Quoted\\"


@pytest.mark.parametrize(
    "field, value",
    [
        (b"0.47", 0.47),
        (b"12abc", 12.0),
        (b"sec", 0.0),
        (b"", 0.0),
        (b"1.5e+2x", 150.0),
        (b"1e", 1.0),
        (b"0x10", 16.0),
        (b"0x", 0.0),
        (b"-0.5", -0.5),
        (b".5", 0.5),
        (b"+3", 3.0),
        (b"Infinity", float("inf")),
    ],
)
def test_a_time_reads_as_awk_reads_a_number(tool, field, value):
    assert tool.field_number(field) == value


def test_a_time_prints_with_two_decimals_as_awk_prints_it(tool):
    assert tool.time_text(2.675) == b"    2.67"
    assert tool.time_text(tool.field_number(b"nan")) == b"     nan"
    assert tool.time_text(tool.field_number(b"-nan")) == b"    -nan"
    assert tool.time_text(float("-inf")) == b"    -inf"


# =============================================================================
# The listing: order and count
# =============================================================================


def test_times_compare_as_printed_and_ties_list_the_later_line_first(tool):
    # 0.004 and 0.001 both print 0.00: their order is the lines' bytes,
    # reversed, as sort -rn breaks a tie, not their raw values. sort -n reads
    # -0.00 and nan as 0 as well. The expected order is GNU sort -rn's.
    lines = [
        tool.listing_line(0.004, b"Alpha.Slower"),
        tool.listing_line(0.001, b"Zeta.Faster"),
        tool.listing_line(0.3, b"Header"),
        tool.listing_line(0.3, b"Row"),
        tool.listing_line(-0.001, b"Below"),
        tool.listing_line(float("nan"), b"Unknown"),
    ]
    assert tool.slowest_first(lines) == [
        b"      0.30 s  Row\n",
        b"      0.30 s  Header\n",
        b"     -0.00 s  Below\n",
        b"      0.00 s  Zeta.Faster\n",
        b"      0.00 s  Alpha.Slower\n",
        b"       nan s  Unknown\n",
    ]


def test_the_listing_of_a_log_matches_its_expected_file(run_tool, data):
    done = run_tool("lane-report", "slowest", "10", "--ctest-log", "ctest_log.txt", cwd=data)
    assert (done.returncode, done.stderr) == (0, b"")
    assert done.stdout == (data / "ctest_log.slowest10.txt").read_bytes()


def test_the_listing_of_reports_and_a_log_together_matches_its_expected_file(run_tool, data):
    done = run_tool(
        "lane-report",
        "slowest",
        "5",
        "gtest_report.txt",
        "--ctest-log",
        "ctest_log.txt",
        cwd=data,
    )
    assert (done.returncode, done.stderr) == (0, b"")
    assert done.stdout == (data / "both.slowest5.txt").read_bytes()


def test_the_listing_holds_count_lines_at_most(run_tool, data):
    done = run_tool("lane-report", "slowest", "3", "--ctest-log", "ctest_log.txt", cwd=data)
    ten = (data / "ctest_log.slowest10.txt").read_bytes().splitlines()
    assert done.stdout.splitlines() == [b"slowest 3 tests (information only):"] + ten[1:4]


def test_a_count_of_zero_lists_the_header_alone(run_tool, data):
    done = run_tool("lane-report", "slowest", "0", "--ctest-log", "ctest_log.txt", cwd=data)
    assert (done.returncode, done.stdout) == (0, b"slowest 0 tests (information only):\n")


# =============================================================================
# The listing: information only
# =============================================================================


def test_a_file_it_cannot_read_is_named_and_skipped_and_the_listing_passes(run_tool, data):
    done = run_tool(
        "lane-report", "slowest", "10", "absent.json", "--ctest-log", "ctest_log.txt", cwd=data
    )
    assert done.returncode == 0
    assert done.stdout == (data / "ctest_log.slowest10.txt").read_bytes()
    assert done.stderr == b"lane-report: cannot read absent.json: No such file or directory\n"


def test_a_report_that_is_not_json_is_named_and_skipped(run_tool, tmp_path):
    (tmp_path / "cut.json").write_bytes(b'{"testsuites": [')
    done = run_tool("lane-report", "slowest", "10", "cut.json", cwd=tmp_path)
    assert (done.returncode, done.stdout) == (0, HEADER)
    assert done.stderr == b"lane-report: cut.json is not a JSON report\n"


def test_a_count_that_is_not_a_whole_number_lists_none_and_passes(run_tool, data):
    done = run_tool("lane-report", "slowest", "ten", "--ctest-log", "ctest_log.txt", cwd=data)
    assert (done.returncode, done.stdout) == (0, b"slowest ten tests (information only):\n")
    assert done.stderr == b"lane-report: 'ten' is not a whole number of tests\n"


@pytest.mark.parametrize("count", ["--bogus", "-h", "--ctest-log"])
def test_the_count_is_the_word_after_slowest_whatever_it_starts_with(run_tool, data, count):
    # A lane passes TEST_SLOWEST as it is given: one that reads as an option
    # is a count that is not a whole number, not an option or a usage error.
    done = run_tool("lane-report", "slowest", count, "--ctest-log", "ctest_log.txt", cwd=data)
    header = b"slowest %s tests (information only):\n" % count.encode()
    assert (done.returncode, done.stdout) == (0, header)
    assert done.stderr == b"lane-report: '%s' is not a whole number of tests\n" % count.encode()


def test_slowest_with_no_count_is_a_usage_error(run_tool, data):
    done = run_tool("lane-report", "slowest", cwd=data)
    assert (done.returncode, done.stdout) == (2, b"")
    assert b"the following arguments are required: COUNT" in done.stderr


# =============================================================================
# The no-tests stop
# =============================================================================


def listing(text):
    """A stand-in for ctest -N: a command that prints the text given."""
    return [sys.executable, "-c", "import sys; sys.stdout.write(sys.argv[1])", text]


def test_a_listing_that_selects_tests_passes_and_shows_nothing(run_tool, tmp_path):
    log = tmp_path / "ctest.log"
    done = run_tool("lane-report", "require-tests", log, "--", *listing("Total Tests: 768\n"))
    assert (done.returncode, done.stdout, log.exists()) == (0, b"", False)


@pytest.mark.parametrize(
    "text",
    ["Test project /tree\n\nTotal Tests: 0\n", "Test project /tree\n", "Total Tests: none\n"],
)
def test_a_listing_that_selects_none_stops_the_lane_as_ctest_does(run_tool, tmp_path, text):
    log = tmp_path / "ctest.log"
    log.write_bytes(b"earlier\n")
    done = run_tool("lane-report", "require-tests", log, "--", *listing(text))
    assert (done.returncode, done.stdout) == (8, b"No tests were found!!!\n")
    assert log.read_bytes() == b"earlier\nNo tests were found!!!\n"


def test_a_log_it_cannot_append_to_is_named_and_the_lane_still_stops(run_tool, tmp_path):
    log = tmp_path / "absent" / "ctest.log"
    done = run_tool("lane-report", "require-tests", log, "--", *listing("Total Tests: 0\n"))
    assert (done.returncode, done.stdout) == (8, b"No tests were found!!!\n")
    assert done.stderr == b"lane-report: cannot append to %s: No such file or directory\n" % bytes(
        log
    )


def test_two_totals_are_not_a_count(run_tool, tmp_path):
    log = tmp_path / "ctest.log"
    done = run_tool(
        "lane-report", "require-tests", log, "--", *listing("Total Tests: 2\nTotal Tests: 3\n")
    )
    assert done.returncode == 8


def test_a_listing_that_fails_gives_its_own_status_and_writes_nothing(run_tool, tmp_path):
    log = tmp_path / "ctest.log"
    failing = [sys.executable, "-c", "print('Total Tests: 0'); raise SystemExit(3)"]
    done = run_tool("lane-report", "require-tests", log, "--", *failing)
    assert (done.returncode, done.stdout, log.exists()) == (3, b"", False)


def test_a_listing_that_cannot_start_is_named_with_the_shells_status(run_tool, tmp_path):
    done = run_tool("lane-report", "require-tests", tmp_path / "log", "--", tmp_path / "ctest")
    assert done.returncode == 127
    assert done.stderr.endswith(b"ctest: No such file or directory\n")


def test_no_command_is_a_usage_error(run_tool, tmp_path):
    assert run_tool("lane-report", "require-tests", tmp_path / "log").returncode == 2
