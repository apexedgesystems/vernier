"""Tests of extract-artifacts.sh: the release artifacts copied out of an image."""

import json

import pytest

PATHS = [
    "/output/vernier-1.0.4-x86_64-linux.tar.gz",
    "/output/vernier-tools-1.0.4-x86_64-linux.tar.gz",
    "/output/tools-py-staging/.",
]
CREATE = ["create", "vernier.final"]
COPIES = [["cp", "c0ffee:" + path, "output/"] for path in PATHS]
REMOVE = ["rm", "c0ffee"]


@pytest.fixture()
def extract(run_script, tree, environment):
    """Run the tool in the tree with docker's stand-in (stand_ins/docker.py)
    failing as asked; return the finished process and the calls docker got."""

    def run(*arguments, fail=""):
        environment["STAND_IN_DOCKER_FAIL"] = fail
        done = run_script("extract-artifacts", *arguments, cwd=tree, env=environment)
        calls = tree / "docker.calls"
        lines = calls.read_text().splitlines() if calls.exists() else []
        return done, [json.loads(line) for line in lines]

    return run


def test_a_container_is_created_copied_from_in_order_and_removed(extract):
    done, calls = extract("vernier.final", "output", *PATHS)
    assert (done.returncode, done.stdout, done.stderr) == (0, b"c0ffee\n", b"")
    assert calls == [CREATE, *COPIES, REMOVE]


@pytest.mark.parametrize(
    "fail, status, stdout, expected",
    [
        ("cp:2:3", 3, b"c0ffee\n", [CREATE, *COPIES[:2], REMOVE]),
        ("cp:2:TERM", -15, b"c0ffee\n", [CREATE, *COPIES[:2], REMOVE]),
        ("create:1:125", 125, b"", [CREATE]),
        ("rm:1:1", 1, b"", [CREATE, *COPIES, REMOVE]),
    ],
    ids=["copy-fails", "copy-interrupted", "create-fails", "removal-fails"],
)
def test_a_failing_docker_call_stops_the_run_and_a_created_container_goes(
    extract, fail, status, stdout, expected
):
    done, calls = extract("vernier.final", "output", *PATHS, fail=fail)
    assert (done.returncode, done.stdout, calls) == (status, stdout, expected)


def test_the_image_and_folder_are_the_ones_given(extract):
    done, calls = extract("vernier.final:rehearsal", "out dir", PATHS[0])
    assert done.returncode == 0
    assert calls == [
        ["create", "vernier.final:rehearsal"],
        ["cp", "c0ffee:" + PATHS[0], "out dir/"],
        REMOVE,
    ]


def test_no_path_is_a_usage_error(extract):
    for arguments in ([], ["vernier.final"], ["vernier.final", "output"]):
        done, calls = extract(*arguments)
        assert (done.returncode, done.stdout, calls) == (2, b"", [])
        assert b"extract-artifacts.sh <image> <out-dir> <path>..." in done.stderr


def test_help_says_what_it_does(extract):
    done, calls = extract("--help")
    assert (done.returncode, done.stderr, calls) == (0, b"", [])
    assert b"extract-artifacts.sh - copy the release artifacts out of an image." in done.stdout
