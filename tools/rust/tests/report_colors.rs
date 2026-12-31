//! Where the text reports of `bench` hold colour codes: on a terminal, unless
//! NO_COLOR is set.

use std::process::Command;

/// @test A report in a pipe is plain text, and so is one with NO_COLOR set
/// where colours are forced (CLICOLOR_FORCE, which here stands in for a
/// terminal: each report has some to lose).
#[test]
fn a_report_in_a_pipe_or_under_no_color_is_plain_text() {
    let dir = tempfile::tempdir().expect("tempdir");
    let file = |name: &str, text: &str| {
        let path = dir.path().join(name).display().to_string();
        std::fs::write(&path, text).expect("write");
        path
    };
    let one = file(
        "one.json",
        r#"{"timestamp":"t","devices":[{"index":0,"name":"G"}]}"#,
    );
    let none = file("none.json", r#"{"timestamp":"t","devices":[]}"#);
    let csv = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/sample_bench.csv"
    );
    for args in [
        &["summary", csv][..],
        &["compare", csv, csv],
        &["validate"],
        &["gpu-env"],
        &["gpu-topo"],
        &["gpu-monitor", "diff", &one, &none],
    ] {
        // PATH finds no tool, so each report is the same on every host.
        let has_codes = |force: &str, no_color: &str| {
            let run = Command::new(env!("CARGO_BIN_EXE_bench"))
                .args(args)
                .env("PATH", dir.path())
                .env("CLICOLOR_FORCE", force)
                .env("NO_COLOR", no_color)
                .output();
            run.expect("bench runs").stdout.contains(&0x1b)
        };
        assert_eq!(
            [has_codes("", ""), has_codes("1", ""), has_codes("1", "1")],
            [false, true, false],
            "{args:?}: in a pipe, forced, forced under NO_COLOR"
        );
    }
}
