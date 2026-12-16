use std::process::Command;

#[test]
fn model_list_distinguishes_downloads_from_local_conversions() {
    let output = Command::new(env!("CARGO_BIN_EXE_leone"))
        .arg("models")
        .output()
        .unwrap();
    assert!(output.status.success());
    let catalog = String::from_utf8(output.stdout).unwrap();
    for (id, source) in [("qwen3.5:9b", "local"), ("qwen3.5:9b-atomicchat", "https")] {
        let row = catalog
            .lines()
            .find(|line| line.starts_with(&format!("{id}\t")))
            .unwrap();
        assert_eq!(row.split('\t').nth(3), Some(source));
    }
}

#[test]
fn generate_and_audit_resolve_ids_without_creating_a_cache() {
    let directory = tempfile::tempdir().unwrap();
    let cache = directory.path().join("cache");
    let invoke = |command: &[&str], model: &str, args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_leone"))
            .args(command)
            .args(["-m", model])
            .args(args)
            .env("LEONE_HOME", &cache)
            .current_dir(directory.path())
            .output()
            .unwrap()
    };
    let audit = |model: &str| invoke(&["audit", "check"], model, &["transcript.json"]);
    let generate = |model: &str| {
        invoke(
            &["generate"],
            model,
            &["-p", "a", "-n", "1", "--backend", "cpu"],
        )
    };
    let alias = "qwen3.5-9b";
    let id = "qwen3.5:9b-atomicchat";
    for (name, target) in [(id, id), (alias, "qwen3.5:9b")] {
        for output in [audit(name), generate(name)] {
            assert!(!output.status.success());
            assert!(output.stdout.is_empty());
            let message = String::from_utf8_lossy(&output.stderr);
            assert!(
                message.contains(&format!("leone pull {target}")),
                "{message}"
            );
        }
    }
    let no_pull = |name: &str| {
        for output in [audit(name), generate(name)] {
            assert!(!output.status.success());
            assert!(!String::from_utf8_lossy(&output.stderr).contains("leone pull"));
        }
    };
    no_pull("./qwen3.5-9b");
    let path = directory.path().join(alias);
    std::fs::write(&path, leone::test_support::cpu_fixture::bytes()).unwrap();
    assert!(String::from_utf8_lossy(&audit(alias).stderr).contains("transcript.json"));
    assert!(generate(alias).status.success());
    #[cfg(unix)]
    {
        std::fs::remove_file(&path).unwrap();
        std::os::unix::fs::symlink("missing.gguf", path).unwrap();
        no_pull(alias);
    }
    assert!(!cache.exists());
}
