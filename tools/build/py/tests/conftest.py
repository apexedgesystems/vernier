"""Fixtures of the build tools' tests: each tool loaded from its file, or run."""

import importlib.util
import pathlib
import subprocess
import sys

import pytest

BUILD_TOOLS = pathlib.Path(__file__).resolve().parents[2]
BIN = BUILD_TOOLS / "py" / "bin"


def _load(name):
    path = BIN / ("%s.py" % name)
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
