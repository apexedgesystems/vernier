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


def test_a_failing_copy_stops_the_copies_with_its_status_and_the_container_goes(extract):
    done, calls = extract("vernier.final", "output", *PATHS, fail="cp:2:3")
    assert (done.returncode, done.stdout) == (3, b"c0ffee\n")
    assert calls == [CREATE, *COPIES[:2], REMOVE]


def test_an_interrupted_copy_still_removes_the_container(extract):
    done, calls = extract("vernier.final", "output", *PATHS, fail="cp:2:TERM")
    assert done.returncode == -15
    assert calls == [CREATE, *COPIES[:2], REMOVE]


def test_a_container_that_cannot_be_created_stops_the_run_with_dockers_status(extract):
    done, calls = extract("vernier.final", "output", *PATHS, fail="create:1:125")
    assert (done.returncode, done.stdout, calls) == (125, b"", [CREATE])


def test_a_removal_that_fails_fails_the_run(extract):
    done, calls = extract("vernier.final", "output", *PATHS, fail="rm:1:1")
    assert done.returncode == 1
    assert calls == [CREATE, *COPIES, REMOVE]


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
