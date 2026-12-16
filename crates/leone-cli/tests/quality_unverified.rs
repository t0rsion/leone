//! A run without a quality oracle prints the line `quality: unverified`.
//! These tests pin that line in the `generate` and `bench` output.

use std::process::{Command, Output};

const QUALITY_LINE: &str = "quality: unverified";

fn has_quality_line(stream: &[u8]) -> bool {
    String::from_utf8_lossy(stream)
        .lines()
        .any(|line| line == QUALITY_LINE)
}

fn describe(output: &Output) -> String {
    format!(
        "status {}\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

#[test]
fn cpu_generate_prints_quality_unverified_on_stderr() {
    let directory = tempfile::tempdir().expect("temporary directory");
    let model = directory.path().join("model.gguf");
    std::fs::write(&model, leone::test_support::cpu_fixture::bytes()).expect("write CPU fixture");
    let output = Command::new(env!("CARGO_BIN_EXE_leone"))
        .args(["generate", "-m"])
        .arg(&model)
        .args(["-p", "a", "-n", "2", "--backend", "cpu"])
        .output()
        .expect("generation process starts");
    assert!(output.status.success(), "{}", describe(&output));
    assert!(has_quality_line(&output.stderr), "{}", describe(&output));
}

fn json_model() -> tempfile::NamedTempFile {
    let mut tokens = vec!["a".to_owned(); 256];
    tokens[1] = r#"{"answer":42"#.into();
    tokens[2] = "}".into();
    let model = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(
        model.path(),
        leone::test_support::cpu_fixture::bytes_with_tokens(&tokens),
    )
    .unwrap();
    model
}

#[test]
fn cpu_generate_json_captures_raw_logits_before_penalties_and_masking() {
    let model = json_model();
    let logits = tempfile::NamedTempFile::new().unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_leone"))
        .args(["generate", "-m"])
        .arg(model.path())
        .args(["--backend", "cpu", "-p", "a", "-n", "2", "--json-object"])
        .args(["--presence-penalty", "1", "--debug-logits"])
        .arg(logits.path())
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", describe(&output));
    assert_eq!(output.stdout, b"{\"answer\":42}\n");
    // Zero weights tie every raw logit. The mask forces tokens 1 and 2.
    let top = (0..5)
        .map(|id| format!("{id}:0.000000000:0x00000000"))
        .collect::<Vec<_>>()
        .join(",");
    assert_eq!(
        std::fs::read_to_string(logits.path()).unwrap(),
        format!("position=0 sampled=1 top={top}\nposition=1 sampled=2 top={top}\n")
    );
}

#[test]
fn cpu_generate_json_object_requires_complete_output() {
    let model = json_model();
    let generate = |flags: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_leone"))
            .args(["generate", "-m"])
            .arg(model.path())
            .args(["--backend", "cpu", "-p", "a"])
            .args(flags)
            .output()
            .unwrap()
    };
    let text = generate(&["-n", "2"]);
    assert!(text.status.success(), "{}", describe(&text));
    assert_eq!(text.stdout, b"aa");
    let json = generate(&["-n", "2", "--json-object"]);
    assert!(json.status.success(), "{}", describe(&json));
    assert_eq!(json.stdout, b"{\"answer\":42}\n");
    assert!(has_quality_line(&json.stderr));
    let short = generate(&["--json-object", "-n", "1"]);
    assert!(!short.status.success());
    assert!(short.stdout.is_empty());
    assert!(String::from_utf8_lossy(&short.stderr).contains("incomplete JSON object"));
    assert!(has_quality_line(&short.stderr));

    // This vocabulary has no whitespace or EOS token after the closing brace.
    let failed = generate(&["--json-object", "-n", "3"]);
    assert!(!failed.status.success());
    assert!(failed.stdout.is_empty());
    assert!(String::from_utf8_lossy(&failed.stderr).contains("no vocabulary token"));
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "requires models/Qwen3-8B-Q4_K_M.gguf and an idle RTX 4090"]
fn cuda_bench_prints_quality_unverified_on_stdout() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let output = Command::new(env!("CARGO_BIN_EXE_leone"))
        .current_dir(root)
        .args(["bench", "--capacity-only", "--prefill-context", "512"])
        .output()
        .expect("bench process starts");
    assert!(output.status.success(), "{}", describe(&output));
    assert!(has_quality_line(&output.stdout), "{}", describe(&output));
}
