"""Tests of check-tools-built.sh: the command-line tools a build made."""

FILES = ["bin/tools/rust/bench", "bin/tools/py/bench-plot"]


def build_tree(tree, *built):
    """A build tree under tree holding the files named, each a regular file."""
    build = tree / "build"
    build.mkdir()
    for name in built:
        path = build / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("a tool\n")
    return build


def missing(build, *names):
    return b"".join(b"tools-check: %s/%s is missing\n" % (bytes(build), n.encode()) for n in names)


def test_every_tool_built_passes_and_says_so(run_script, tree):
    build = build_tree(tree, *FILES)
    done = run_script("check-tools-built", build, *FILES)
    assert (done.returncode, done.stderr) == (0, b"")
    assert done.stdout == b"[tools] Every tool is built under %s\n" % bytes(build)


def test_every_missing_tool_is_named_before_the_check_fails(run_script, tree):
    build = build_tree(tree)
    done = run_script("check-tools-built", build, *FILES)
    assert (done.returncode, done.stdout) == (1, b"")
    assert done.stderr == missing(build, *FILES)


def test_a_folder_where_a_tool_should_be_is_missing(run_script, tree):
    build = build_tree(tree, FILES[1])
    (build / FILES[0]).mkdir(parents=True)
    done = run_script("check-tools-built", build, *FILES)
    assert (done.returncode, done.stderr) == (1, missing(build, FILES[0]))


def test_a_link_to_a_built_tool_counts_as_built(run_script, tree):
    build = build_tree(tree, FILES[1], "bin/tools/rust/bench-1")
    (build / FILES[0]).symlink_to(build / "bin/tools/rust/bench-1")
    assert run_script("check-tools-built", build, *FILES).returncode == 0


def test_the_path_named_is_the_folder_a_slash_and_the_file(run_script, tree):
    done = run_script("check-tools-built", "", "no/such/tool", cwd=tree)
    assert (done.returncode, done.stderr) == (1, b"tools-check: /no/such/tool is missing\n")


def test_no_file_is_a_usage_error(run_script, tree):
    for arguments in ([], [tree]):
        done = run_script("check-tools-built", *arguments)
        assert (done.returncode, done.stdout) == (2, b"")
        assert b"check-tools-built.sh <directory> <file>..." in done.stderr


def test_help_says_what_it_does(run_script):
    done = run_script("check-tools-built", "--help")
    assert (done.returncode, done.stderr) == (0, b"")
    assert b"check-tools-built.sh - check that a build made the command-line tools." in done.stdout
