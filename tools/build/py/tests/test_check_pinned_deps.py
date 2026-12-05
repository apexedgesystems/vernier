"""Tests of check-pinned-deps.sh: every FetchContent GIT_TAG an immutable pin."""

import os
import pathlib

import pytest

BUILD_TOOLS = pathlib.Path(__file__).resolve().parents[2]
TABLE = (BUILD_TOOLS / "fixtures" / "check-pinned-deps" / "tags.txt").read_text().splitlines()
ROWS = [line.split() for line in TABLE if line and not line.startswith("#")]
DECLARATION = (
    "FetchContent_Declare(\n"
    "  dep\n"
    "  GIT_REPOSITORY https://example.invalid/dep.git\n"
    "  GIT_TAG %s\n"
    ")\n"
)
PINNED = b"ExternalDependencies: all FetchContent GIT_TAGs are immutable pins\n"
REFUSED = b"%s: GIT_TAG '%s' is not an immutable ref (use a version tag or a full commit SHA)\n"
STATUSES = (
    b"Exit 0 when no tag is refused, 1 when any is, "
    b"2 when the file is missing, unreadable or a folder."
)


def refused(path, tag):
    return REFUSED % (str(path).encode(), tag.encode())


@pytest.mark.parametrize("tag, verdict", ROWS, ids=[tag for tag, _ in ROWS])
def test_each_tag_gets_its_verdict(run_script, tmp_path, tag, verdict):
    path = tmp_path / "ExternalDependencies.cmake"
    path.write_text(DECLARATION % tag)
    done = run_script("check-pinned-deps", path)
    if verdict == "accept":
        assert (done.returncode, done.stdout) == (0, PINNED)
    else:
        assert (done.returncode, done.stdout) == (1, refused(path, tag))


def test_every_tag_refused_is_named_before_the_check_fails(run_script, tmp_path):
    path = tmp_path / "ExternalDependencies.cmake"
    path.write_text("".join(DECLARATION % tag for tag, _ in ROWS))
    done = run_script("check-pinned-deps", path)
    names = [refused(path, tag) for tag, verdict in ROWS if verdict == "refuse"]
    assert (done.returncode, done.stdout) == (1, b"".join(names))


def test_a_tag_is_the_word_after_git_tag_on_a_line_of_its_own(run_script, tmp_path):
    path = tmp_path / "ExternalDependencies.cmake"
    commented = DECLARATION % "v1.16.0  # the release the build is tested with"
    path.write_text("# GIT_TAG main\n" + commented + "set(NOT_A_GIT_TAG main)\n")
    assert run_script("check-pinned-deps", path).stdout == PINNED


def test_the_file_is_external_dependencies_in_the_working_folder_by_default(run_script, tmp_path):
    (tmp_path / "ExternalDependencies.cmake").write_text(DECLARATION % "main")
    done = run_script("check-pinned-deps", cwd=tmp_path)
    assert (done.returncode, done.stdout) == (1, refused("ExternalDependencies.cmake", "main"))


def no_file(path):
    pass


def a_folder(path):
    path.mkdir()


def a_file_without_read_permission(path):
    path.write_text(DECLARATION % "main")
    path.chmod(0o000)


@pytest.mark.parametrize(
    "make",
    [
        no_file,
        a_folder,
        pytest.param(
            a_file_without_read_permission,
            marks=pytest.mark.skipif(os.geteuid() == 0, reason="root reads it whatever its mode"),
        ),
    ],
    ids=["no-file", "folder", "no-read-permission"],
)
def test_what_it_cannot_read_is_named_and_the_check_fails(run_script, tmp_path, make):
    path = tmp_path / "ExternalDependencies.cmake"
    make(path)
    done = run_script("check-pinned-deps", path)
    named = b"%s: cannot read it\n" % str(path).encode()
    assert (done.returncode, done.stdout, done.stderr) == (2, b"", named)


def test_the_repositorys_own_pins_pass(run_script):
    repository = BUILD_TOOLS.parents[1]
    assert (repository / "ExternalDependencies.cmake").is_file()
    done = run_script("check-pinned-deps", cwd=repository)
    assert (done.returncode, done.stdout, done.stderr) == (0, PINNED, b"")


@pytest.mark.parametrize("option", ["-h", "--help"])
def test_help_says_what_it_does_and_what_it_exits_with(run_script, option):
    done = run_script("check-pinned-deps", option)
    words = b" ".join(done.stdout.split())
    assert (done.returncode, done.stderr) == (0, b"")
    assert b"check-pinned-deps.sh - fail if any FetchContent GIT_TAG is not immutable." in words
    assert STATUSES in words
