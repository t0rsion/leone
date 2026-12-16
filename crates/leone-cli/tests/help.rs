use std::io;
use std::process::Command;

#[test]
fn receipt_help_covers_verify_response_and_parent_commands() {
    for arguments in [
        ["receipt", "--help"].as_slice(),
        ["receipt", "verify-response", "--help"].as_slice(),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_leone"))
            .args(arguments)
            .output()
            .unwrap();
        assert!(output.status.success());
        assert_eq!(
            output.stdout,
            b"Usage: leone receipt verify-response <json>\nVerify a signed response receipt.\n"
        );
        assert!(output.stderr.is_empty());
    }
}

#[test]
fn help_accepts_a_closed_pipe() {
    for arguments in [
        ["--help"].as_slice(),
        ["generate", "--help"].as_slice(),
        ["bench", "branches", "--help"].as_slice(),
    ] {
        let (reader, writer) = io::pipe().unwrap();
        drop(reader);
        let output = Command::new(env!("CARGO_BIN_EXE_leone"))
            .args(arguments)
            .stdout(writer)
            .output()
            .unwrap();
        assert!(output.status.success(), "{arguments:?}: {output:?}");
        assert!(output.stderr.is_empty(), "{arguments:?}: {output:?}");
    }
}
