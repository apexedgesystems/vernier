"""Tests of lane-report.py: the slowest-tests listing."""

import json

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
        (b"-0.5", -0.5),
        (b".5", 0.5),
        (b"+3", 3.0),
    ],
)
def test_a_time_reads_as_awk_reads_a_number(tool, field, value):
    assert tool.field_number(field) == value


def test_a_time_prints_with_two_decimals_as_awk_prints_it(tool):
    assert tool.listing_line(2.675, b"Suite.Case") == b"      2.67 s  Suite.Case\n"


# =============================================================================
# The listing: order and count
# =============================================================================


def test_times_compare_as_printed_and_ties_list_the_later_line_first(tool):
    # 0.004 and 0.001 both print 0.00: their order is the lines' bytes,
    # reversed, as sort -rn breaks a tie, not their raw values. sort -n reads
    # -0.00 as 0 as well. The expected order is GNU sort -rn's.
    lines = [
        tool.listing_line(0.004, b"Alpha.Slower"),
        tool.listing_line(0.001, b"Zeta.Faster"),
        tool.listing_line(0.3, b"Header"),
        tool.listing_line(0.3, b"Row"),
        tool.listing_line(-0.001, b"Below"),
    ]
    assert tool.slowest_first(lines) == [
        b"      0.30 s  Row\n",
        b"      0.30 s  Header\n",
        b"     -0.00 s  Below\n",
        b"      0.00 s  Zeta.Faster\n",
        b"      0.00 s  Alpha.Slower\n",
    ]


# The log's twelve result lines of two passes, every one listed: not its start
# lines, summaries, failed-test list or a result line echoed in a test's output.
@pytest.mark.parametrize(
    "arguments, expected",
    [
        (["20", "--ctest-log", "ctest_log.txt"], "ctest_log.slowest20.txt"),
        (["5", "gtest_report.txt", "--ctest-log", "ctest_log.txt"], "both.slowest5.txt"),
    ],
)
def test_the_listing_matches_its_expected_file(run_tool, data, arguments, expected):
    done = run_tool("lane-report", "slowest", *arguments, cwd=data)
    assert (done.returncode, done.stdout, done.stderr) == (0, (data / expected).read_bytes(), b"")


@pytest.mark.parametrize("count", [0, 3])
def test_the_listing_holds_count_lines_at_most(run_tool, data, count):
    done = run_tool("lane-report", "slowest", count, "--ctest-log", "ctest_log.txt", cwd=data)
    listed = (data / "ctest_log.slowest20.txt").read_bytes().splitlines(keepends=True)[1:]
    header = b"slowest %d tests (information only):\n" % count
    assert (done.returncode, done.stdout) == (0, header + b"".join(listed[:count]))


# =============================================================================
# The listing: information only
# =============================================================================


def test_a_file_it_cannot_read_is_named_and_skipped_and_the_listing_passes(run_tool, data):
    done = run_tool(
        "lane-report", "slowest", "20", "absent.json", "--ctest-log", "ctest_log.txt", cwd=data
    )
    assert done.returncode == 0
    assert done.stdout == (data / "ctest_log.slowest20.txt").read_bytes()
    assert done.stderr == b"lane-report: cannot read absent.json: No such file or directory\n"


@pytest.mark.parametrize(
    "text",
    [
        '{"testsuites": [',
        "{}",
        "null",
        '{"testsuites": [{}]}',
        '{"testsuites": [{"testsuite": [{"classname": "A", "name": "b"}]}]}',
        '{"testsuites": [{"testsuite": [{"classname": "A", "name": "b", "time": 1.5}]}]}',
    ],
    ids=["cut", "object", "null", "suite-without-tests", "test-without-time", "time-not-text"],
)
def test_a_report_that_is_not_a_googletest_report_is_named_and_skipped(run_tool, tmp_path, text):
    (tmp_path / "bad.json").write_text(text)
    done = run_tool("lane-report", "slowest", "10", "bad.json", cwd=tmp_path)
    assert (done.returncode, done.stdout) == (0, HEADER)
    assert done.stderr == b"lane-report: bad.json is not a JSON report\n"


def test_a_bad_report_between_good_inputs_is_skipped_whole_and_the_rest_listed(
    run_tool, data, tmp_path
):
    # Its first test would list first if a report were read in part.
    (tmp_path / "bad.json").write_text(
        '{"testsuites": [{"testsuite": [{"classname": "A", "name": "b", "time": "99s"},'
        ' {"classname": "A", "name": "c"}]}]}'
    )
    done = run_tool(
        "lane-report",
        "slowest",
        "5",
        data / "gtest_report.txt",
        "bad.json",
        "--ctest-log",
        data / "ctest_log.txt",
        cwd=tmp_path,
    )
    assert (done.returncode, done.stdout) == (0, (data / "both.slowest5.txt").read_bytes())
    assert done.stderr == b"lane-report: bad.json is not a JSON report\n"


@pytest.mark.parametrize("count", ["ten", "--bogus", "-h", "--ctest-log"])
def test_a_count_that_is_not_a_whole_number_lists_none_and_passes(run_tool, data, count):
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
