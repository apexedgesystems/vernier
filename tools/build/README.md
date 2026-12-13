# tools/build

The programs vernier's own build, CI and release run: what a Make lane does
beyond configuring, building and calling CTest, and the checks of the
dependency pins and the release's files. Each runs in place from the source
tree, called by its path; nothing builds or installs them. The Python tools
need Python 3.10 or later and its standard library only, the shell tools
bash. The command-line tools a user runs are elsewhere: `bench` in
`tools/rust`, `bench-plot` in `tools/py`.

---

## Tools

| Tool                              | What it does                                                                                                                                                         | Invoked by                                                                                                                |
| --------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| `py/bin/lane-report.py`           | Lists a lane's slowest tests; stops a lane whose CTest passes select no test                                                                                         | `make test`, `testp`, `test-component`, `test-rig`, `test-heap`, `test-heap-component`, `cuda-check`, the sanitizer lanes |
| `py/bin/run-selection.py`         | Runs GoogleTest programs on named selections, each pattern required to select a test; runs CTest entries by name                                                     | `make test-heap`, `test-heap-component`, `cuda-check`                                                                     |
| `py/bin/run-selection.py` (class) | Runs a program on its cases of one class, as the tree's CTest inventory labels them; fails on a case no class covers, and with `--sanitizer` on any sanitizer report | `make asan`, `asan-component`, `tsan`, `ubsan`                                                                            |
| `sh/check-tools-built.sh`         | Checks that a build made the command-line tools, naming each one missing                                                                                             | `make tools-check`                                                                                                        |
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
backquote), or a variable name computed from another (`$(name_$(x))`). A
guard, a test and one call (`if [ -d build ]; then ...; fi`) stays in its
recipe.

---

## Tests

`make test-py` runs `py/tests` beside the command-line tools' Python tests,
and so do CI's Python job and `make verify`; a shell tool's tests run it with
bash. A rule a tool holds has a test that fails when the rule is changed.
