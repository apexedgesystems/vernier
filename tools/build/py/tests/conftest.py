"""Fixtures of the build tools' tests: each tool loaded from its file, or run."""

import importlib.util
import json
import os
import pathlib
import subprocess
import sys

import pytest

BUILD_TOOLS = pathlib.Path(__file__).resolve().parents[2]
BIN = BUILD_TOOLS / "py" / "bin"
SH = BUILD_TOOLS / "sh"
STAND_INS = pathlib.Path(__file__).resolve().parent / "stand_ins"


def _load(name):
    path = BIN / ("%s.py" % name)
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _program(path, stand_in):
    """Write a stand-in as an executable program at path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!%s\n%s" % (sys.executable, (STAND_INS / stand_in).read_text()))
    path.chmod(0o755)
    return path


@pytest.fixture(scope="session")
def load_tool():
    """Load a tool of py/bin, named as its file without .py, as a module."""
    return _load


@pytest.fixture(scope="session")
def fixtures():
    """The folder of a tool's fixtures, named as the tool."""
    return lambda tool: BUILD_TOOLS / "fixtures" / tool


@pytest.fixture(scope="session")
def run_tool():
    """Run a tool of py/bin with arguments; return the finished process, bytes."""

    def run(name, *args, cwd=None, env=None, stdin=None):
        return subprocess.run(
            [sys.executable, str(BIN / ("%s.py" % name)), *map(str, args)],
            cwd=cwd,
            env=env,
            input=stdin,
            capture_output=True,
            check=False,
        )

    return run


@pytest.fixture(scope="session")
def run_script():
    """Run a shell tool of sh/ with bash and arguments; return the finished process, bytes."""

    def run(name, *args, cwd=None, env=None):
        return subprocess.run(
            ["bash", str(SH / ("%s.sh" % name)), *map(str, args)],
            cwd=cwd,
            env=env,
            capture_output=True,
            check=False,
        )

    return run


@pytest.fixture()
def tree(tmp_path):
    """A build tree to run tools in: tmp_path, with a folder on PATH."""
    (tmp_path / "path").mkdir()
    return tmp_path


@pytest.fixture()
def program(tree):
    """Put a stand-in GoogleTest program in the tree: its name as a selection
    names it (TestBench in bin/tests, dtests/TestBenchComponent in bin/dtests)
    and its case table (stand_ins/gtest.py)."""

    def add(name, cases):
        folder = "bin" if "/" in name else "bin/tests"
        path = _program(tree / folder / name, "gtest.py")
        path.with_name(path.name + ".cases.json").write_text(json.dumps(cases))
        return path

    return add


@pytest.fixture()
def environment(tree):
    """The environment a tool runs in, with the tree's stand-ins on PATH first;
    the caller's LD_LIBRARY_PATH and sanitizer options are left out."""
    _program(tree / "path" / "ctest", "ctest.py")
    _program(tree / "path" / "docker", "docker.py")
    keep = {
        k: v
        for k, v in os.environ.items()
        if k != "LD_LIBRARY_PATH" and not k.endswith("SAN_OPTIONS") and not k.startswith("STAND_IN")
    }
    keep["PATH"] = "%s:%s" % (tree / "path", os.environ.get("PATH", ""))
    keep["PWD"] = str(tree)
    return keep
