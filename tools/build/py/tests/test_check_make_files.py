"""Tests of check-make-files.py: a Make file calls programs and holds none."""

import pathlib

import pytest

REPOSITORY = pathlib.Path(__file__).resolve().parents[4]


@pytest.fixture(scope="module")
def tool(load_tool):
    return load_tool("check-make-files")


@pytest.fixture(scope="module")
def data(fixtures):
    return fixtures("check-make-files")


def rules(tool, text):
    return [(line, rule) for line, rule, _ in tool.check("Makefile", text)]


# =============================================================================
# The files
# =============================================================================


def test_each_planted_program_is_found_at_its_line(run_tool, data):
    done = run_tool("check-make-files", "planted.mk.txt", cwd=data)
    assert done.returncode == 1
    assert done.stdout == (data / "planted.expected.txt").read_bytes()
    assert done.stderr == b"check-make-files: 10 findings in 1 file\n"


def test_the_forms_a_make_file_may_hold_are_no_finding(run_tool, data):
    done = run_tool("check-make-files", "clean.mk.txt", "clean.mk.txt", cwd=data)
    assert (done.returncode, done.stdout, done.stderr) == (0, b"", b"")


def test_the_repositorys_make_files_hold_no_program(run_tool):
    files = ["Makefile"] + sorted(
        str(p.relative_to(REPOSITORY)) for p in REPOSITORY.glob("mk/*.mk")
    )
    assert len(files) > 1
    done = run_tool("check-make-files", *files, cwd=REPOSITORY)
    assert (done.returncode, done.stdout) == (0, b"")


# =============================================================================
# The rules
# =============================================================================


def test_a_tab_reaches_the_next_stop_of_eight(tool):
    assert [tool.columns(t) for t in ("\tx", "abc\tx", "abcdefgh\tx", "x")] == [9, 9, 17, 1]
    assert rules(tool, "\t" + "x" * 92) == []
    assert rules(tool, "\t" + "x" * 93) == [(1, "long-line")]


def test_a_continued_line_is_read_whole_and_found_at_its_first_line(tool):
    text = "x:\n\t@echo start\n\t@while true \\\n\t  ; do \\\n\t  break; done\n"
    assert rules(tool, text) == [(3, "loop")]


def test_a_line_continued_from_a_comment_is_a_comment(tool):
    assert rules(tool, "# sed \\\n  awk\nX := 1\n") == []


@pytest.mark.parametrize(
    "line",
    [
        "\t@python3 -c 'print(1)'",
        "\t@python3 -I -c 'print(1)'",
        "\t@perl -ne 'print' x",
        "\t@gawk '{ print }' x",
        "X := $(shell mawk 1 x)",
        "\t@sed -i s/a/b/ x",
        "\t@ls |/usr/bin/awk 1",
    ],
)
def test_an_interpreter_is_a_program_wherever_it_runs(tool, line):
    assert rules(tool, "x:\n" + line) == [(2, "interpreter")]


@pytest.mark.parametrize(
    "line",
    [
        "\t@printf '%s\\n' 'run sed or awk'",
        '\t@echo "no python -c here"',
        "\t@python3 tool.py -c x",
        "lint-sed: planted-awk",
        "\t@cp rules.awk build/perl.d/",
    ],
)
def test_an_interpreter_named_in_quoted_text_an_option_or_a_name_is_not_one(tool, line):
    assert rules(tool, "x:\n" + line) == []


@pytest.mark.parametrize(
    "line", ["\t@cid=`docker create x`", "\t@echo $${HOME:-/}", "\t@cd $$(pwd)"]
)
def test_a_substitution_is_shell_state(tool, line):
    assert "substitution" in [rule for _, rule in rules(tool, "x:\n" + line)]


@pytest.mark.parametrize(
    "line, rule",
    [
        ("\t@for f in a; do echo $$f; done", "loop"),
        ("\t@until false; do break; done", "loop"),
        ("\t@case x in x) true;; esac", "loop"),
        ("\t@done=1; exit $$done", "assignment"),
        ("\t@test -f x || status=1", "assignment"),
        ("\t@true && ok=yes && echo", "assignment"),
        ("\t@$(if $(X),echo x)", "make-logic"),
    ],
)
def test_a_recipe_holds_no_loop_assignment_or_make_logic(tool, line, rule):
    assert rules(tool, "x:\n" + line) == [(2, rule)]


@pytest.mark.parametrize(
    "line",
    [
        "\t@VERBOSE=1 ctest -N",
        "\t@env LD_LIBRARY_PATH=lib ctest -N",
        "\t@cmake -B build -DSANITIZER=asan",
        "\t@if [ -d build ]; then rm -r build; fi",
        "\t@$(call log,x,Running the tests for each case)",
    ],
)
def test_a_recipe_may_set_a_command_s_environment_and_guard_a_call(tool, line):
    assert rules(tool, "x:\n" + line) == []


def test_a_define_holds_calls_and_no_conditional_or_loop(tool):
    calls = "define calls\n\t$(call log,x,y)\n\t@cmake -B build\nendef\n"
    guard = "define guard\n[ -s x ] || { if true; then exit 1; fi; }\nendef\n"
    loop = "define loop\nfor f in a; do echo; done\nendef\n"
    assert rules(tool, calls) == []
    assert rules(tool, guard) == [(2, "define")]
    assert rules(tool, loop) == [(2, "define")]
    assert rules(tool, "define d\n\tX=1; true\nendef\n") == [(2, "assignment")]


def test_a_variable_holds_no_conditional_or_loop(tool):
    assert rules(tool, "X = ; if true; then exit 1; fi") == [(1, "variable")]
    assert rules(tool, "export X ?= for f in a; do echo; done") == [(1, "variable")]
    assert rules(tool, "X = for its own process; then for each one") == []


@pytest.mark.parametrize("line", ["X = $($(Y))", "X = $(prefix_$(1))", "\t@echo ${a$(b)}"])
def test_a_variable_name_is_written_out_not_computed(tool, line):
    assert "computed-name" in [rule for _, rule in rules(tool, "x:\n" + line)]


@pytest.mark.parametrize("line", ["X = $(word 2,$(Y))", "X = $(call f,$(1))", "\t@echo $$PWD"])
def test_a_function_call_or_a_shell_variable_is_not_a_computed_name(tool, line):
    assert rules(tool, "x:\n" + line) == []


# =============================================================================
# The command line
# =============================================================================


def test_a_file_it_cannot_read_is_named_and_the_rest_still_checked(run_tool, data):
    done = run_tool("check-make-files", "absent.mk", "planted.mk.txt", cwd=data)
    assert done.returncode == 2
    assert done.stdout == (data / "planted.expected.txt").read_bytes()
    assert done.stderr == (
        b"check-make-files: cannot read absent.mk: No such file or directory\n"
        b"check-make-files: 10 findings in 2 files\n"
    )


def test_no_file_is_a_usage_error(run_tool):
    done = run_tool("check-make-files")
    assert (done.returncode, done.stdout) == (2, b"")
    assert b"check-make-files.py FILE..." in done.stderr
