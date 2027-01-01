"""Tests of compiled-sources.py: which entries of a compile database are a folder's sources."""

import json
import re

import pytest


@pytest.fixture()
def listed(run_tool, tmp_path):
    """List the sources of a checkout's src/ that a database with these files names."""

    def run(files, checkout="vernier", separators=None):
        folder = tmp_path / checkout
        (folder / "build").mkdir(parents=True, exist_ok=True)
        entries = [{"directory": str(folder / "build"), "file": str(file)} for file in files]
        database = folder / "build" / "compile_commands.json"
        database.write_text(json.dumps(entries, separators=separators))
        done = run_tool("compiled-sources", "build/compile_commands.json", "src", cwd=folder)
        return done.returncode, done.stdout.decode().splitlines(), done.stderr.decode()

    return run


@pytest.mark.parametrize("separators", [(",", ":"), (" , ", " : ")])
def test_a_source_is_read_however_the_json_is_spaced(listed, tmp_path, separators):
    source = tmp_path / "vernier/src/bench/a.cpp"
    assert listed([source], separators=separators) == (0, ["^%s$" % re.escape(str(source))], "")


def test_a_relative_file_is_taken_from_its_entrys_directory(listed, tmp_path):
    source = tmp_path / "vernier/src/bench/a.cpp"
    lines = ["^%s$" % re.escape(str(source))]
    assert listed(["../src/bench/a.cpp", "../src/./b/../bench/a.cpp"]) == (0, lines, "")


@pytest.mark.parametrize("name", ["vernier+cuda", "vernier.1", "vernier (2) [x]"])
def test_a_checkouts_name_is_no_pattern(listed, tmp_path, name):
    source = tmp_path / name / "src/a.cpp"
    status, lines, _ = listed([source, tmp_path / "vernier_1/src/a.cpp"], checkout=name)
    assert (status, len(lines)) == (0, 1)
    assert re.search(lines[0], str(source))
    assert not re.search(lines[0], str(tmp_path / "vernier_1/src/a.cpp"))


def test_a_checkout_reached_through_a_link_has_its_sources(listed, tmp_path):
    (tmp_path / "link").symlink_to("vernier")
    source = tmp_path / "link/src/a.cpp"
    assert listed([source]) == (0, ["^%s$" % re.escape(str(source))], "")


def test_a_database_without_a_source_of_the_folder_fails(listed, tmp_path):
    others = ["../vernier_1/src/a.cpp", "vernier.1/src-old/a.cpp", "vernier.1/build/dep/src/a.cc"]
    others += ["vernier.1/src/a.cu", "vernier.1/src/a.hpp", "vernier.1/src/../a.cpp"]
    none = "compiled-sources: no C++ source of src in build/compile_commands.json: run make debug\n"
    assert listed([], checkout="vernier.1") == (1, [], none)
    assert listed([tmp_path / file for file in others], checkout="vernier.1") == (1, [], none)


@pytest.mark.parametrize("text", [None, "", "{", "[1]", '[{"file": "a.cpp"}]'])
def test_a_database_that_cannot_be_read_fails(run_tool, tmp_path, text):
    if text is not None:
        (tmp_path / "db.json").write_text(text)
    done = run_tool("compiled-sources", "db.json", "src", cwd=tmp_path)
    assert (done.returncode, done.stdout) == (1, b"")
    assert done.stderr.startswith(b"compiled-sources: cannot read db.json (")
