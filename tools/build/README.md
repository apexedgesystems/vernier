# tools/build

The programs vernier's own build, CI and release run: what a Make lane does
beyond configuring, building and calling CTest, the include check's list of
sources, and the checks of the dependency pins and the release's files. Each
runs in place from the source tree, called by its path; nothing builds or
installs them. The Python tools need Python 3.10 or later and its standard
library only, the shell tools bash. The command-line tools a user runs are
elsewhere: `bench` in `tools/rust`, `bench-plot` in `tools/py`.

---

## Tools

| Tool                              | What it does                                                                                                                                                         | Invoked by                                                                                                                |
| --------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| `py/bin/compiled-sources.py`      | Lists the C++ sources of a folder that a compile database compiles, as patterns for run-clang-tidy; fails when there is none                                         | the `iwyu-local` pre-commit hook                                                                                          |
| `py/bin/lane-report.py`           | Lists a lane's slowest tests                                                                                                                                         | `make test`, `testp`, `test-component`, `test-rig`, `test-heap`, `test-heap-component`, `cuda-check`, the sanitizer lanes |
| `py/bin/run-selection.py`         | Runs GoogleTest programs on named selections: each pattern selects a test, one led by - leaves tests out, and the rest, never none, all run; CTest entries by name   | `make test-heap`, `test-heap-component`, `cuda-check`                                                                     |
| `py/bin/run-selection.py` (class) | Runs a program on its cases of one class, as the tree's CTest inventory labels them; fails on a case no class covers, and with `--sanitizer` on any sanitizer report | `make asan`, `asan-component`, `tsan`, `ubsan`                                                                            |
| `sh/extract-artifacts.sh`         | Copies the release artifacts out of the final image, removing its container on every exit                                                                            | `make artifacts`                                                                                                          |
| `sh/check-pinned-deps.sh`         | Fails when a FetchContent `GIT_TAG` in `ExternalDependencies.cmake` is not an immutable pin                                                                          | the `pinned-deps-local` pre-commit hook                                                                                   |
| `sh/check-release-assets.sh`      | Resolves the files a release publishes from `sh/release-assets.txt`, and verifies each one                                                                           | `release.yml`                                                                                                             |

Each tool's `--help` says what it does and what it exits with.

---

## Layout

```
py/bin/             the Python tools, one file each, named as the Make files call them
sh/                 the shell tools, the same way, and release-assets.txt beside the one that reads it
py/tests/           their tests, one test_<tool>.py a tool
py/tests/stand_ins/ programs the tests run in place of a GoogleTest program, ctest and docker
fixtures/<tool>/    what the tests read: logs, reports, and the output expected
```

A fixture that a formatter would rewrite, or a hook take for a file of its
own, is named `.txt`: a GoogleTest report keeps the slashes the program
escapes, as the lanes read them.

---

## The Make rule

A Make file names targets and variables and calls the tools above: a recipe
is configure, build and run lines, one plain line a step, and a program goes
here, with its tests. Two pre-commit hooks that `make format-check` runs
hold it in `Makefile` and `mk/*.mk`, line by line: one fails on a line over
100 columns, a leading tab counted as 8; the other fails on a line that is not
a comment and holds an inline Python (`python -c`), perl, awk or sed program,
a command substitution or shell parameter expansion (`$$(`, `$${`, a
backquote), a shell loop (`for`, `while` or `until` with its `; do` on the
same line), a shell variable set as a command of its own (`name=value`
followed by `;`, `&&`, `||` or the line's end), or a variable name computed
from another (`$(name_$(x))`). A guard, a test and one call
(`if [ -d build ]; then ...; fi`) stays in its recipe, and so does a
`NAME=value` that sets one command's environment.

---

## Tests

`make test-py` runs `py/tests` beside the command-line tools' Python tests,
and so do CI's Python job and `make verify`; a shell tool's tests run it with
bash. A rule a tool holds has a test that fails when the rule is changed.
