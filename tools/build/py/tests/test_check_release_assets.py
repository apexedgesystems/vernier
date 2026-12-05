"""Tests of check-release-assets.sh: the files a release publishes, resolved and verified."""

import pathlib
import shutil
import subprocess

import pytest

SCRIPT = pathlib.Path(__file__).resolve().parents[2] / "sh" / "check-release-assets.sh"
RESOLVED = [
    b"output/pkg-1.0.4-x86_64-linux.tar.gz",
    b"output/pkg-1.0.4-docs-1.0.4.zip",
    b"output/NOTICE.txt",
]


@pytest.fixture()
def script(tmp_path, fixtures):
    """The script copied into a folder beside an asset list, as it reads its
    sibling release-assets.txt; run from tmp_path, the folder of the assets."""
    folder = tmp_path / "sh"
    folder.mkdir()
    shutil.copy(SCRIPT, folder)
    shutil.copy(fixtures("check-release-assets") / "assets.txt", folder / "release-assets.txt")

    def run(*arguments, stdin=b""):
        return subprocess.run(
            ["bash", str(folder / SCRIPT.name), *map(str, arguments)],
            input=stdin,
            cwd=tmp_path,
            capture_output=True,
            check=False,
        )

    run.folder = folder
    return run


def lines(*paths):
    return b"".join(path + b"\n" for path in paths)


# =============================================================================
# resolve
# =============================================================================


def test_resolve_names_each_listed_file_in_output_for_the_version(script):
    done = script("resolve", "1.0.4")
    assert (done.returncode, done.stdout, done.stderr) == (0, lines(*RESOLVED), b"")


def test_resolve_puts_the_files_in_the_folder_given(script):
    done = script("resolve", "1.0.4", "dist/v1")
    assert done.stdout.splitlines()[0] == b"dist/v1/pkg-1.0.4-x86_64-linux.tar.gz"


def test_resolve_reads_a_last_name_with_no_line_end(script):
    (script.folder / "release-assets.txt").write_text("# names\nfirst-{version}\nlast-{version}")
    assert script("resolve", "2.0.0").stdout == lines(b"output/first-2.0.0", b"output/last-2.0.0")


@pytest.mark.parametrize("version", ["1.0", "v1.0.4", "1.0.4-rc1", "1.0.4.1", "", "a.b.c"])
def test_resolve_refuses_a_version_that_is_not_three_numbers(script, version):
    done = script("resolve", version)
    assert (done.returncode, done.stdout) == (2, b"")
    message = b"check-release-assets: '%s' is not a MAJOR.MINOR.PATCH version\n"
    assert done.stderr == message % version.encode()


def test_resolve_refuses_a_missing_list(script):
    (script.folder / "release-assets.txt").unlink()
    done = script("resolve", "1.0.4")
    assert (done.returncode, done.stdout) == (2, b"")
    message = b"check-release-assets: asset list not found: %s/release-assets.txt\n"
    assert done.stderr == message % bytes(script.folder)


def test_resolve_refuses_a_list_that_names_no_file(script):
    (script.folder / "release-assets.txt").write_text("# only a comment\n\n")
    done = script("resolve", "1.0.4")
    assert (done.returncode, done.stdout) == (2, b"")
    message = b"check-release-assets: asset list names no files: %s/release-assets.txt\n"
    assert done.stderr == message % bytes(script.folder)


def test_the_shipped_list_resolves_to_the_seven_release_files():
    done = subprocess.run(
        ["bash", str(SCRIPT), "resolve", "1.0.4"], capture_output=True, check=False
    )
    assert (done.returncode, done.stderr) == (0, b"")
    assert done.stdout == lines(
        b"output/vernier-1.0.4-x86_64-linux.tar.gz",
        b"output/vernier-1.0.4-x86_64-linux-cuda.tar.gz",
        b"output/vernier-1.0.4-aarch64-jetson.tar.gz",
        b"output/vernier-1.0.4-aarch64-rpi.tar.gz",
        b"output/vernier-1.0.4-riscv64-linux.tar.gz",
        b"output/vernier-tools-1.0.4-x86_64-linux.tar.gz",
        b"output/vernier_py_tools-1.0.4-py3-none-any.whl",
    )


# =============================================================================
# verify
# =============================================================================


def test_verify_passes_when_every_path_is_a_file_that_holds_something(script, tmp_path):
    (tmp_path / "a.tar.gz").write_bytes(b"a package")
    (tmp_path / "b.whl").write_bytes(b"a wheel")
    (tmp_path / "link.whl").symlink_to(tmp_path / "b.whl")
    done = script("verify", stdin=lines(b"a.tar.gz", b"", b"b.whl", b"link.whl"))
    assert (done.returncode, done.stderr) == (0, b"")
    assert done.stdout == lines(
        b"ok          a.tar.gz",
        b"ok          b.whl",
        b"ok          link.whl",
        b"check-release-assets: all 3 release assets present",
    )


def test_verify_names_each_path_it_cannot_publish_and_fails(script, tmp_path):
    (tmp_path / "a.tar.gz").write_bytes(b"a package")
    (tmp_path / "empty.whl").write_bytes(b"")
    (tmp_path / "folder").mkdir()
    done = script("verify", stdin=lines(b"a.tar.gz", b"absent.zip", b"empty.whl", b"folder"))
    assert done.returncode == 1
    assert done.stdout == lines(
        b"ok          a.tar.gz",
        b"MISSING     absent.zip",
        b"EMPTY       empty.whl",
        b"NOT-A-FILE  folder",
    )
    message = b"check-release-assets: 3 of 4 release assets are not publishable\n"
    assert done.stderr == message


def test_verify_reads_a_last_path_with_no_line_end(script, tmp_path):
    done = script("verify", stdin=b"a.tar.gz\nabsent.zip")
    assert done.stdout.splitlines() == [b"MISSING     a.tar.gz", b"MISSING     absent.zip"]


@pytest.mark.parametrize("stdin", [b"", b"\n\n"])
def test_verify_refuses_no_path_at_all(script, stdin):
    done = script("verify", stdin=stdin)
    assert (done.returncode, done.stdout) == (2, b"")
    message = b"check-release-assets: no paths on stdin; nothing would be published\n"
    assert done.stderr == message


# =============================================================================
# The command line
# =============================================================================


@pytest.mark.parametrize(
    "arguments, usage",
    [
        ([], b"resolve <version> [directory] | verify"),
        (["publish"], b"resolve <version> [directory] | verify"),
        (["resolve"], b"resolve <version> [directory]"),
        (["resolve", "1.0.4", "output", "extra"], b"resolve <version> [directory]"),
        (["verify", "extra"], b"verify < path-list"),
    ],
)
def test_a_command_line_it_does_not_take_is_a_usage_error(script, arguments, usage):
    done = script(*arguments)
    assert (done.returncode, done.stdout) == (2, b"")
    assert done.stderr == b"check-release-assets: usage: check-release-assets.sh %s\n" % usage


def test_help_says_what_it_does(script):
    done = script("--help")
    assert (done.returncode, done.stderr) == (0, b"")
    assert b"check-release-assets.sh - resolve and verify the files a release publishes." in (
        done.stdout
    )
