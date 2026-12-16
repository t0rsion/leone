use super::*;
use leone_receipt::sha256_bytes;
use std::io::{Read, Write};
use std::net::TcpListener;
#[cfg(unix)]
use std::os::unix::fs::symlink;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;
use tempfile::tempdir;

#[test]
fn builtin_registry_resolves_the_release_alias() {
    let registry = Registry::parse(BUILTIN_REGISTRY).unwrap();
    let model = registry.resolve("qwen3:8b").unwrap();
    assert_eq!(model.artifact, "Qwen3-8B-Q4_K_M.gguf");
    assert_eq!(
        model.sha256,
        "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785"
    );
    assert_eq!(model.size_bytes, Some(5027783488));
    assert!(registry.resolve_draft("qwen3:8b-dflash", model).is_ok());
    let nine = registry.resolve("qwen3.5:9b").unwrap();
    assert!(registry.resolve_draft("qwen3.5:9b-dflash", nine).is_ok());
    assert!(registry.resolve_draft("qwen3.8:27b-dflash2", nine).is_err());
}

#[test]
fn downloadable_qwen35_is_distinct_from_the_local_draft_target() {
    let registry = Registry::parse(BUILTIN_REGISTRY).unwrap();
    let public = registry.resolve("qwen3.5:9b-atomicchat").unwrap();
    let local = registry.resolve("qwen3.5:9b").unwrap();
    assert!(public.url.starts_with("https://"));
    assert!(local.url.starts_with("local://"));
    assert_ne!(public.sha256, local.sha256);
    assert!(registry.resolve_draft("qwen3.5:9b-dflash", public).is_err());
}

#[test]
fn cached_model_requires_registry_size_and_hash_without_writing() {
    let directory = tempdir().unwrap();
    let mut model = ModelEntry {
        id: "test".into(),
        aliases: Vec::new(),
        artifact: "test.gguf".into(),
        url: "local://test.gguf".into(),
        sha256: sha256_bytes(b"model"),
        size_bytes: Some(5),
    };
    let root = directory.path();
    let artifact = model_cache_path(root, &model);
    let lock = digest_lock_path(&root.join("models-v04"), &model);
    assert!(cached_model_at(&model, root).unwrap().is_none());
    assert_eq!(fs::read_dir(root).unwrap().count(), 0);

    fs::create_dir_all(artifact.parent().unwrap()).unwrap();
    fs::create_dir_all(lock.parent().unwrap()).unwrap();
    fs::write(&artifact, b"model").unwrap();
    let error = |model: &ModelEntry| cached_model_at(model, root).err().unwrap().to_string();
    assert!(error(&model).contains("lock is missing"));
    assert!(!lock.exists());

    fs::write(&lock, b"").unwrap();
    let verified = cached_model_at(&model, root).unwrap().unwrap();
    assert_eq!(verified.path(), artifact);
    assert_eq!(verified.sha256(), model.sha256);
    assert!(acquire_lock(&lock, LockMode::Exclusive).is_err());
    drop(verified);

    model.size_bytes = Some(6);
    assert!(error(&model).contains("size differs"));
    model.size_bytes = Some(5);
    fs::write(&artifact, b"wrong").unwrap();
    assert!(error(&model).contains("SHA-256 differs"));
    assert_eq!(fs::read(&artifact).unwrap(), b"wrong");
    assert_eq!(fs::read_dir(artifact.parent().unwrap()).unwrap().count(), 1);
    assert!(fs::read(&lock).unwrap().is_empty());
}

#[test]
fn builtin_pair_artifacts_match_pinned_metadata() {
    let registry = Registry::parse(BUILTIN_REGISTRY).unwrap();
    let headers: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../research/model_configs/dflash-checkpoint-headers.json"
    ))
    .unwrap();
    for (target, drafter, checkpoint) in [
        ("qwen3:8b", "qwen3:8b-dflash", "qwen3-8b-dflash"),
        ("qwen3.5:9b", "qwen3.5:9b-dflash", "qwen3.5-9b-dflash"),
        ("qwen3.8:27b", "qwen3.8:27b-dflash2", "qwen3.8-27b-dflash2"),
    ] {
        let model = registry.resolve(target).unwrap();
        let draft = registry.resolve_draft(drafter, model).unwrap();
        let source = &headers["checkpoints"][checkpoint]["source"];
        assert_eq!(source["publisher_sha256"], draft.sha256);
        assert_eq!(source["size_bytes"], draft.size_bytes);
        assert_eq!(source["url"], draft.url);
    }
    let conversion: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../research/model_quality/qwen35-conversion-manifest.json"
    ))
    .unwrap();
    let nine = registry.resolve("qwen3.5:9b").unwrap();
    assert_eq!(conversion["subject_model"]["sha256"], nine.sha256);
    assert_eq!(
        conversion["subject_model"]["bytes"],
        nine.size_bytes.unwrap()
    );
    let header: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../research/model_configs/qwen3.8-27b-q4_k_m-gguf-header.json"
    ))
    .unwrap();
    let twenty_seven = registry.resolve("qwen3.8:27b").unwrap();
    assert_eq!(header["artifact"]["publisher_sha256"], twenty_seven.sha256);
    assert_eq!(
        header["artifact"]["size_bytes"],
        twenty_seven.size_bytes.unwrap()
    );
    assert_eq!(header["artifact"]["url"], twenty_seven.url);
}

#[test]
fn local_models_arguments_keep_catalog_mode_bare() {
    assert_eq!(parse_models_options(&[]).unwrap(), (None, false));
    assert_eq!(
        parse_models_options(&["--local".to_owned()]).unwrap(),
        (None, true)
    );
    assert_eq!(
        parse_models_options(&[
            "--registry".to_owned(),
            "registry.toml".to_owned(),
            "--local".to_owned(),
        ])
        .unwrap(),
        (Some("registry.toml".into()), true)
    );
    for args in [
        "--unknown",
        "--local --local",
        "--registry a --registry b",
        "--registry --local",
    ] {
        let args = args
            .split_whitespace()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        assert!(parse_models_options(&args).is_err());
    }
}

#[test]
fn local_models_list_reads_temporary_leone_home_without_writing() {
    let directory = tempdir().unwrap();
    let registry_path = directory.path().join("registry.toml");
    let target_sha = sha256_bytes(b"target");
    let missing_sha = sha256_bytes(b"missing");
    let draft_sha = sha256_bytes(b"draft");
    fs::write(
        &registry_path,
        format!(
            "schema_version = 1\n[[models]]\nid = \"target\"\naliases = []\nartifact = \"target.gguf\"\nurl = \"file:///target\"\nsha256 = \"{target_sha}\"\n[[models]]\nid = \"missing\"\naliases = []\nartifact = \"missing.gguf\"\nurl = \"file:///missing\"\nsha256 = \"{missing_sha}\"\n[[drafts]]\nid = \"draft\"\naliases = []\ntarget = \"target\"\ntarget_sha256 = \"{target_sha}\"\nartifact = \"draft.safetensors\"\nurl = \"file:///draft\"\nsha256 = \"{draft_sha}\"\nsize_bytes = 5\n"
        ),
    )
    .unwrap();
    let registry = Registry::parse(&fs::read_to_string(&registry_path).unwrap()).unwrap();
    let root = directory.path().join("cache");
    let target = registry.models.first().unwrap();
    let target_path = model_cache_path(&root, target);
    fs::create_dir_all(target_path.parent().unwrap()).unwrap();
    fs::write(&target_path, b"target").unwrap();
    fs::write(partial_path(&target_path), b"stale").unwrap();
    let draft = registry.drafts.first().unwrap().artifact_entry();
    let draft_path = model_cache_path(&root, &draft);
    fs::create_dir_all(draft_path.parent().unwrap()).unwrap();
    fs::write(&draft_path, b"draft").unwrap();
    let before = fs::read_dir(&root)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect::<Vec<_>>();

    let output = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "registry::tests::local_models_list_child",
            "--nocapture",
        ])
        .env("LEONE_TEST_LOCAL_MODELS_REGISTRY", &registry_path)
        .env("LEONE_HOME", &root)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains("id\tstate\tbytes\tpath\n"));
    assert!(text
        .lines()
        .any(|line| { line == format!("target\tpresent\t6\t{}", target_path.display()) }));
    assert!(text.lines().any(|line| {
        line == format!(
            "target\tpartial\t5\t{}",
            partial_path(&target_path).display()
        )
    }));
    assert!(text.lines().any(|line| line == "missing\tmissing\t-\t-"));
    assert!(text
        .lines()
        .any(|line| { line == format!("draft:draft\tpresent\t5\t{}", draft_path.display()) }));
    let after = fs::read_dir(&root)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect::<Vec<_>>();
    assert_eq!(before, after);
}

#[test]
fn local_models_list_child() {
    let Some(registry) = std::env::var_os("LEONE_TEST_LOCAL_MODELS_REGISTRY") else {
        return;
    };
    list(&[
        "--local".to_owned(),
        "--registry".to_owned(),
        PathBuf::from(registry).to_str().unwrap().to_owned(),
    ])
    .unwrap();
}

#[test]
fn incompatible_drafter_rejects_before_download() {
    let arguments = [
        "qwen3:8b".to_owned(),
        "--drafter".to_owned(),
        "qwen3.5:9b-dflash".to_owned(),
    ];
    assert!(pull(&arguments)
        .unwrap_err()
        .to_string()
        .contains("incompatible"));
    assert!(run(&arguments)
        .unwrap_err()
        .to_string()
        .contains("incompatible"));
}

#[test]
fn selected_drafter_rejects_before_device_allocation() {
    let arguments = [
        "qwen3.5:9b".to_owned(),
        "--drafter".to_owned(),
        "qwen3.5:9b-dflash".to_owned(),
    ];
    assert!(run(&arguments)
        .unwrap_err()
        .to_string()
        .contains("trained draft execution is unavailable"));
}

#[test]
fn pair_pull_verifies_both_artifacts() {
    let directory = tempdir().unwrap();
    let target_source = directory.path().join("target.gguf");
    let draft_source = directory.path().join("draft.safetensors");
    fs::write(&target_source, b"target").unwrap();
    fs::write(&draft_source, b"draft").unwrap();
    let target_sha = sha256_bytes(b"target");
    let draft_sha = sha256_bytes(b"draft");
    let registry_path = directory.path().join("registry.toml");
    fs::write(
        &registry_path,
        format!(
            "schema_version = 1\n[[models]]\nid = \"target\"\naliases = []\nartifact = \"target.gguf\"\nurl = \"file://{}\"\nsha256 = \"{target_sha}\"\nsize_bytes = 6\n[[drafts]]\nid = \"draft\"\naliases = []\ntarget = \"target\"\ntarget_sha256 = \"{target_sha}\"\nartifact = \"draft.safetensors\"\nurl = \"file://{}\"\nsha256 = \"{draft_sha}\"\nsize_bytes = 5\n",
            target_source.display(),
            draft_source.display()
        ),
    )
    .unwrap();
    let output = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "registry::tests::pair_pull_child", "--nocapture"])
        .env("LEONE_TEST_PAIR_REGISTRY", &registry_path)
        .env("LEONE_HOME", directory.path().join("cache"))
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains("ready target:"));
    assert!(text.contains("ready drafter:"));
    let cache = directory.path().join("cache/models-v04");
    assert_eq!(
        fs::read(cache.join(target_sha).join("target.gguf")).unwrap(),
        b"target"
    );
    assert_eq!(
        fs::read(cache.join(draft_sha).join("draft.safetensors")).unwrap(),
        b"draft"
    );
}

#[test]
fn pair_pull_child() {
    let Some(path) = std::env::var_os("LEONE_TEST_PAIR_REGISTRY") else {
        return;
    };
    pull(&[
        "target".to_owned(),
        "--drafter".to_owned(),
        "draft".to_owned(),
        "--registry".to_owned(),
        PathBuf::from(path).to_str().unwrap().to_owned(),
    ])
    .unwrap();
}

#[test]
fn local_source_resumes_an_interrupted_copy() {
    let directory = tempdir().unwrap();
    let source_dir = directory.path().join("source");
    fs::create_dir(&source_dir).unwrap();
    let payload: Vec<u8> = (0..262_144).map(|index| (index % 251) as u8).collect();
    fs::write(source_dir.join("model.gguf"), &payload).unwrap();
    let output = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "registry::tests::local_resume_child",
            "--nocapture",
        ])
        .env("LEONE_TEST_LOCAL_RESUME", &source_dir)
        .env("LEONE_MODEL_SOURCE_DIR", &source_dir)
        .env("LEONE_HOME", directory.path().join("cache"))
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let log = String::from_utf8_lossy(&output.stderr);
    assert!(log
        .contains("resuming local model copy: source local://model.gguf, starting at 70001 bytes"));
    let cache = directory.path().join("cache/models-v04");
    let artifact = cache.join(sha256_bytes(&payload)).join("model.gguf");
    assert_eq!(fs::read(artifact).unwrap(), payload);
}

#[test]
fn local_resume_child() {
    let Some(directory) = std::env::var_os("LEONE_TEST_LOCAL_RESUME") else {
        return;
    };
    let payload = fs::read(Path::new(&directory).join("model.gguf")).unwrap();
    let model = ModelEntry {
        id: "local".to_owned(),
        aliases: Vec::new(),
        artifact: "model.gguf".to_owned(),
        url: "local://model.gguf".to_owned(),
        sha256: sha256_bytes(&payload),
        size_bytes: Some(u64::try_from(payload.len()).unwrap()),
    };
    let paths = prepare_model_paths(&model).unwrap();
    let partial = paths.destination.with_extension("gguf.part");
    prepare_partial(&model, &partial).unwrap();
    fs::write(&partial, &payload[..70_001]).unwrap();
    let artifact = ensure_model(&model).unwrap();
    assert_eq!(fs::read(artifact.path()).unwrap(), payload);
}

#[test]
fn invalid_local_prefix_restarts_and_short_source_preserves_partial() {
    let directory = tempdir().unwrap();
    let source = directory.path().join("source.gguf");
    let partial = directory.path().join("model.gguf.part");
    let payload = b"expected local source bytes";
    fs::write(&source, payload).unwrap();
    fs::write(&partial, b"wrong prefix").unwrap();
    let mut model = test_model("local", &source, payload);
    model.size_bytes = Some(u64::try_from(payload.len()).unwrap());
    copy_local_source(&model, &source, &partial).unwrap();
    verify_download(&model, &partial).unwrap();
    assert_eq!(fs::read(&partial).unwrap(), payload);
    assert_eq!(fs::read(&source).unwrap(), payload);

    fs::write(&source, b"short").unwrap();
    fs::write(&partial, b"kept prefix").unwrap();
    assert!(copy_local_source(&model, &source, &partial)
        .unwrap_err()
        .to_string()
        .contains("source size differs"));
    assert_eq!(fs::read(&partial).unwrap(), b"kept prefix");
}

#[cfg(unix)]
#[test]
fn local_copy_rejects_a_partial_hard_linked_to_source() {
    let directory = tempdir().unwrap();
    let source = directory.path().join("source.gguf");
    let partial = directory.path().join("model.gguf.part");
    let payload = b"source bytes stay intact";
    fs::write(&source, payload).unwrap();
    fs::hard_link(&source, &partial).unwrap();
    let model = test_model("local", &source, payload);
    assert!(copy_local_source(&model, &source, &partial)
        .unwrap_err()
        .to_string()
        .contains("identical"));
    assert_eq!(fs::read(&source).unwrap(), payload);
}

#[test]
fn fit_marks_target_and_load_peak_unresolved() {
    let registry = Registry::parse(BUILTIN_REGISTRY).unwrap();
    let model = registry.resolve("qwen3.5:9b").unwrap();
    let draft = registry.resolve_draft("qwen3.5:9b-dflash", model).unwrap();
    let options = fit::Options::parse(&[
        "--context".to_owned(),
        "8192".to_owned(),
        "--feature-chunk".to_owned(),
        "8".to_owned(),
        "--verify-width".to_owned(),
        "8".to_owned(),
        "--budget-bytes".to_owned(),
        "68719476736".to_owned(),
    ])
    .unwrap();
    let report = fit::render(model, draft, options, fit::TargetInspection::NotCached).unwrap();
    assert!(report.contains("draft resident plan bytes:"));
    assert!(report.contains("target resident uploaded weights: unknown"));
    assert!(report.contains("target load peak and draft host staging: unknown"));
    assert!(report.ends_with("fit: unresolved\n"));
}

#[test]
fn duplicate_aliases_are_rejected() {
    let source = r#"
schema_version = 1
[[models]]
id = "one"
aliases = ["same"]
artifact = "one.gguf"
url = "file:///one"
sha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
[[models]]
id = "two"
aliases = ["same"]
artifact = "two.gguf"
url = "file:///two"
sha256 = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
"#;
    assert!(Registry::parse(source).is_err());
}

#[test]
fn run_rejects_a_model_path_override() {
    assert!(reject_model_override(&["--model".to_owned(), "other.gguf".to_owned()]).is_err());
    assert!(reject_model_override(&["--backend".to_owned(), "cpu".to_owned()]).is_ok());
}

#[test]
fn run_rejects_invalid_options_before_model_download() {
    let directory = tempdir().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let address = listener.local_addr().unwrap();
    let request_count = Arc::new(AtomicUsize::new(0));
    let stop_server = Arc::new(AtomicBool::new(false));
    let server_requests = Arc::clone(&request_count);
    let server_stop = Arc::clone(&stop_server);
    let server = thread::spawn(move || {
        while !server_stop.load(Ordering::Acquire) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    server_requests.fetch_add(1, Ordering::Relaxed);
                    let _ = stream.set_read_timeout(Some(Duration::from_millis(100)));
                    let mut request = [0_u8; 4096];
                    let _ = stream.read(&mut request);
                    let _ = stream.write_all(
                        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    );
                }
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(1));
                }
                Err(_) => break,
            }
        }
    });
    let registry = directory.path().join("registry.toml");
    fs::write(
        &registry,
        format!(
            "schema_version = 1\n[[models]]\nid = \"test\"\naliases = []\nartifact = \"model.gguf\"\nurl = \"http://{address}/model.gguf?token=private\"\nsha256 = \"{}\"\n",
            "a".repeat(64)
        ),
    )
    .unwrap();
    let registry = registry.to_string_lossy().into_owned();
    let mut cases = vec![
        (
            vec![
                "test".to_owned(),
                "--registry".to_owned(),
                registry.clone(),
                "--tokens".to_owned(),
                "bad".to_owned(),
            ],
            "chat token count is invalid",
        ),
        (
            vec![
                "test".to_owned(),
                "--registry".to_owned(),
                registry.clone(),
                "--backend".to_owned(),
                "unknown".to_owned(),
            ],
            "backend is invalid",
        ),
        (
            vec![
                "test".to_owned(),
                "--registry".to_owned(),
                registry.clone(),
                "--serve".to_owned(),
                "--bind".to_owned(),
                "bad".to_owned(),
            ],
            "bind address is invalid",
        ),
    ];
    let (missing_backend, expected) = if cfg!(feature = "metal") {
        ("cuda", "the cuda backend is unavailable")
    } else {
        ("metal", "the metal backend is unavailable")
    };
    if !cfg!(all(feature = "cuda", feature = "metal")) {
        cases.push((
            vec![
                "test".to_owned(),
                "--registry".to_owned(),
                registry.clone(),
                "--backend".to_owned(),
                missing_backend.to_owned(),
            ],
            expected,
        ));
    }

    let payload = serde_json::to_string(&cases).unwrap();
    let child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "registry::tests::preflight_child", "--nocapture"])
        .env("LEONE_HOME", directory.path())
        .env("LEONE_PREFLIGHT_CASES", payload)
        .output()
        .unwrap();
    stop_server.store(true, Ordering::Release);
    server.join().unwrap();
    assert!(
        child.status.success(),
        "{}",
        String::from_utf8_lossy(&child.stderr)
    );
    assert_eq!(request_count.load(Ordering::Acquire), 0);
}

#[test]
fn preflight_child() {
    let Some(payload) = std::env::var_os("LEONE_PREFLIGHT_CASES") else {
        return;
    };
    let cases: Vec<(Vec<String>, String)> =
        serde_json::from_str(payload.to_string_lossy().as_ref()).unwrap();
    for (arguments, expected) in cases {
        let error = run(&arguments).unwrap_err().to_string();
        assert!(error.contains(&expected), "{error}");
    }
}

#[test]
fn download_diagnostic_keeps_category_and_is_bounded() {
    let diagnostic = curl_failure_diagnostic(Some(22), b"404");
    assert_eq!(diagnostic, "the HTTP request failed with HTTP status 404");
    let bounded = bound_download_diagnostic(&"x".repeat(800));
    assert!(bounded.len() <= MAX_DOWNLOAD_DIAGNOSTIC_BYTES + 3);
    assert!(bounded.ends_with("..."));
}

#[test]
fn curl_failure_keeps_status_without_source_or_cache_path() {
    let directory = tempdir().unwrap();
    let partial = directory.path().join("model.gguf.part");
    fs::write(&partial, b"").unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut request = [0_u8; 4096];
        let _ = stream.read(&mut request).unwrap();
        stream
            .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            .unwrap();
    });
    let source =
        format!("http://user%3Asecret@{address}/model%2Egguf?token=private%26other#fragment");

    let error = run_curl(&source, &partial).unwrap_err().to_string();
    server.join().unwrap();

    assert!(error.contains("curl"), "{error}");
    assert!(error.contains("22"), "{error}");
    assert!(!error.contains("user%3Asecret"));
    assert!(!error.contains("token=private"));
    assert!(!error.contains("private%26other"));
    assert!(!error.contains("#fragment"));
    assert!(!error.contains(directory.path().to_str().unwrap()));
}

#[test]
fn verified_server_rejects_a_different_model_path() {
    let directory = tempdir().unwrap();
    let source = directory.path().join("source.gguf");
    let destination = directory.path().join("model.gguf");
    let payload = b"server model bytes";
    fs::write(&source, payload).unwrap();
    let model = test_model("server", &source, payload);
    let artifact = ensure_locked_model(&model, &destination).unwrap();
    let arguments = vec![
        "-m".to_owned(),
        directory
            .path()
            .join("other.gguf")
            .to_string_lossy()
            .into_owned(),
    ];

    let error = crate::server::run_verified(&arguments, &artifact)
        .unwrap_err()
        .to_string();
    assert!(error.contains("verified model path does not match server model"));
}

#[test]
fn advisory_lock_recovers_from_existing_lock_file() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("model.gguf.lock");
    fs::write(&path, b"lock left by an exited process").unwrap();

    let first = acquire_lock(&path, LockMode::Exclusive).unwrap();
    assert!(acquire_lock(&path, LockMode::Exclusive).is_err());
    drop(first);
    assert!(acquire_lock(&path, LockMode::Exclusive).is_ok());
    assert!(path.exists());
}

#[test]
fn advisory_lock_release_does_not_wait_for_a_duplicated_descriptor() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("model.gguf.lock");
    let lease = acquire_lock(&path, LockMode::Exclusive).unwrap();
    let duplicate = lease._file.try_clone().unwrap();
    drop(lease);
    let next = acquire_lock(&path, LockMode::Exclusive).unwrap();
    drop(duplicate);
    assert!(acquire_lock(&path, LockMode::Exclusive).is_err());
    drop(next);
    assert!(acquire_lock(&path, LockMode::Exclusive).is_ok());
}

#[test]
fn lock_is_released_after_the_owner_process_is_killed() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("model.gguf.lock");
    let executable = std::env::current_exe().unwrap();
    let mut child = Command::new(executable)
        .args(["--exact", "registry::tests::lock_child", "--nocapture"])
        .env("LEONE_LOCK_CHILD", &path)
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    let mut ready = false;
    let ready_path = path.with_extension("ready");
    for _ in 0..100 {
        if ready_path.exists() {
            ready = true;
            break;
        }
        thread::sleep(Duration::from_millis(10));
    }
    let held = acquire_lock(&path, LockMode::Exclusive).is_err();
    let _ = child.kill();
    let _ = child.wait();

    assert!(ready);
    assert!(held);
    assert!(acquire_lock(&path, LockMode::Exclusive).is_ok());
}

#[test]
fn lock_child() {
    let Some(path) = std::env::var_os("LEONE_LOCK_CHILD") else {
        return;
    };
    let _lock = acquire_lock(Path::new(&path), LockMode::Exclusive).unwrap();
    fs::write(Path::new(&path).with_extension("ready"), b"ready").unwrap();
    loop {
        thread::sleep(Duration::from_secs(1));
    }
}

#[test]
fn verified_partial_is_installed_without_source_access() {
    let directory = tempdir().unwrap();
    let payload = b"verified model payload";
    let destination = directory.path().join("model.gguf");
    let partial = destination.with_extension("gguf.part");
    let model = ModelEntry {
        id: "test".to_owned(),
        aliases: Vec::new(),
        artifact: "model.gguf".to_owned(),
        url: "file:///source-that-is-not-present".to_owned(),
        sha256: sha256_bytes(payload),
        size_bytes: None,
    };

    prepare_partial(&model, &partial).unwrap();
    fs::write(&partial, payload).unwrap();
    ensure_locked_model(&model, &destination).unwrap();

    assert_eq!(fs::read(&destination).unwrap(), payload);
    assert!(!partial.exists());
    assert!(!partial_identity_path(&partial).exists());
}

#[test]
fn file_source_copy_does_not_alias_the_source() {
    let directory = tempdir().unwrap();
    let source = directory.path().join("source.gguf");
    let destination = directory.path().join("model.gguf");
    let original = b"original source bytes";
    let model = ModelEntry {
        id: "test".to_owned(),
        aliases: Vec::new(),
        artifact: "model.gguf".to_owned(),
        url: format!("file://{}", source.display()),
        sha256: sha256_bytes(original),
        size_bytes: None,
    };
    fs::write(&source, original).unwrap();

    let artifact = ensure_locked_model(&model, &destination).unwrap();
    fs::write(&source, b"mutated source bytes").unwrap();

    assert_eq!(fs::read(artifact.path()).unwrap(), original);
    assert_eq!(sha256_file(artifact.path()).unwrap(), model.sha256);
}

#[cfg(unix)]
#[test]
fn file_source_permissions_do_not_make_cached_model_public() {
    use std::os::unix::fs::PermissionsExt;

    let directory = tempdir().unwrap();
    let source = directory.path().join("source.gguf");
    let destination = directory.path().join("model.gguf");
    let payload = b"private cached model";
    fs::write(&source, payload).unwrap();
    fs::set_permissions(&source, fs::Permissions::from_mode(0o666)).unwrap();
    let model = test_model("private", &source, payload);

    let artifact = ensure_locked_model(&model, &destination).unwrap();
    let mode = fs::metadata(artifact.path()).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o600);
    assert_eq!(fs::read(artifact.path()).unwrap(), payload);
}

#[cfg(unix)]
#[test]
fn non_utf8_verified_path_is_not_replaced_for_run() {
    use std::os::unix::ffi::OsStrExt;

    let directory = tempdir().unwrap();
    let source = directory.path().join("source.gguf");
    let destination = directory.path().join(OsStr::from_bytes(b"model-\xff.gguf"));
    let payload = b"exact path identity";
    fs::write(&source, payload).unwrap();
    let model = test_model("exact", &source, payload);

    let result = ensure_locked_model(&model, &destination);
    #[cfg(target_os = "macos")]
    if let Err(error) = &result {
        // APFS rejects a name that is not valid UTF-8 with EILSEQ (os error 92).
        let error = error.downcast_ref::<io::Error>().expect("filesystem error");
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        let message = error.to_string();
        assert!(message.starts_with("cannot create partial download "));
        assert!(message.ends_with("(os error 92)"));
        let mut names: Vec<_> = fs::read_dir(directory.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        names.sort();
        assert_eq!(names, [".locks", "source.gguf"]);
        return;
    }
    let artifact = result.unwrap();
    assert_eq!(artifact.path(), destination);
    assert!(artifact.cli_path().is_err());
}

#[test]
fn verified_readers_share_the_cache_lock() {
    let directory = tempdir().unwrap();
    let source = directory.path().join("source.gguf");
    let destination = directory.path().join("model.gguf");
    let bytes = b"shared model bytes";
    fs::write(&source, bytes).unwrap();
    let model = test_model("test", &source, bytes);

    let first = ensure_locked_model(&model, &destination).unwrap();
    let second = ensure_locked_model(&model, &destination).unwrap();

    assert_eq!(first.path(), second.path());
    drop(second);
    drop(first);
}

#[test]
fn repair_is_blocked_while_a_verified_reader_holds_the_shared_lock() {
    let directory = tempdir().unwrap();
    let source_a = directory.path().join("source-a.gguf");
    let source_b = directory.path().join("source-b.gguf");
    let destination = directory.path().join("model.gguf");
    let bytes_a = b"first model bytes";
    let bytes_b = b"second model bytes";
    fs::write(&source_a, bytes_a).unwrap();
    fs::write(&source_b, bytes_b).unwrap();
    let model_a = test_model("a", &source_a, bytes_a);
    let model_b = test_model("a", &source_b, bytes_b);
    let lock_path = directory.path().join("digest.lock");

    let artifact_a = ensure_locked_model_at_lock(&model_a, &destination, &lock_path).unwrap();
    assert!(ensure_locked_model_at_lock(&model_b, &destination, &lock_path).is_err());
    drop(artifact_a);
    let artifact_b = ensure_locked_model_at_lock(&model_b, &destination, &lock_path).unwrap();
    assert_eq!(fs::read(artifact_b.path()).unwrap(), bytes_b);
}

#[test]
fn content_addressed_cache_paths_do_not_merge_ids() {
    let root = Path::new("cache");
    let source = Path::new("source");
    let first = test_model("a:b", source, b"first");
    let second = test_model("a/b", source, b"second");

    assert_ne!(
        model_cache_path(root, &first),
        model_cache_path(root, &second)
    );
    assert_eq!(
        model_cache_path(root, &first).parent().unwrap().file_name(),
        Some(OsStr::new(&first.sha256))
    );
}

#[test]
fn digest_lock_does_not_collide_with_an_artifact_named_like_a_lock() {
    let directory = tempdir().unwrap();
    let root = directory.path().join("cache");
    let namespace = root.join("models-v04");
    let digest_dir = namespace.join(sha256_bytes(b"shared payload"));
    let source = directory.path().join("source.gguf");
    let bytes = b"shared payload";
    fs::create_dir_all(&digest_dir).unwrap();
    fs::create_dir_all(namespace.join(".locks")).unwrap();
    fs::write(&source, bytes).unwrap();
    let first = test_model_with_artifact("first", &source, "model.gguf", bytes);
    let second = test_model_with_artifact("second", &source, "model.gguf.lock", bytes);
    let first_destination = model_cache_path(&root, &first);
    let second_destination = model_cache_path(&root, &second);
    fs::write(&first_destination, bytes).unwrap();
    let lock_path = digest_lock_path(&namespace, &first);

    let reader = ensure_locked_model_at_lock(&first, &first_destination, &lock_path).unwrap();
    assert_eq!(
        lock_path,
        namespace
            .join(".locks")
            .join(format!("{}.lock", first.sha256))
    );
    assert!(ensure_locked_model_at_lock(&second, &second_destination, &lock_path).is_err());
    drop(reader);

    ensure_locked_model_at_lock(&second, &second_destination, &lock_path).unwrap();
    assert_eq!(fs::read(second_destination).unwrap(), bytes);
}

#[test]
fn partial_identity_does_not_store_url_credentials() {
    let directory = tempdir().unwrap();
    let partial = directory.path().join("model.gguf.part");
    let userinfo = "user:credential";
    let host = "example.invalid";
    let query_value = "query-value";
    let model = ModelEntry {
        id: "test".to_owned(),
        aliases: Vec::new(),
        artifact: "model.gguf".to_owned(),
        url: format!("https://{userinfo}@{host}/model.gguf?access_key={query_value}"),
        sha256: sha256_bytes(b"model"),
        size_bytes: None,
    };

    prepare_partial(&model, &partial).unwrap();
    let metadata = fs::read_to_string(partial_identity_path(&partial)).unwrap();
    assert!(!metadata.contains(userinfo));
    assert!(!metadata.contains(query_value));
    assert_eq!(
        redacted_url(&model.url),
        "https://example.invalid/model.gguf"
    );
}

#[test]
fn rejected_resume_retries_from_an_empty_partial() {
    check_resume(b"partial", false);
}

#[test]
fn invalid_resumed_bytes_retry_without_quarantine() {
    check_resume(b"invalid!", true);
}

#[test]
fn successful_resume_verifies_after_download() {
    check_resume(b"complete", true);
}

fn check_resume(prefix: &[u8], accept_range: bool) {
    let directory = tempdir().unwrap();
    let partial = directory.path().join("model.gguf.part");
    let payload = b"complete model bytes";
    let offset = prefix.len();
    let valid = accept_range && payload.starts_with(prefix);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = thread::spawn(move || {
        let mut resumed = false;
        for _ in 0..8 {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = [0_u8; 4096];
            let length = stream.read(&mut request).unwrap();
            let request = String::from_utf8_lossy(&request[..length]);
            if !request.contains("Range: bytes=") {
                assert!(resumed && !valid, "{request}");
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    payload.len()
                )
                .unwrap();
                stream.write_all(payload).unwrap();
                return;
            }
            assert!(
                request.contains(&format!("Range: bytes={offset}-")),
                "{request}"
            );
            resumed = true;
            if !accept_range {
                stream.write_all(b"HTTP/1.1 416 Range Not Satisfiable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").unwrap();
                continue;
            }
            let suffix = &payload[offset..];
            write!(stream, "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {}-{}/{}\r\nConnection: close\r\n\r\n", suffix.len(), offset, payload.len() - 1, payload.len()).unwrap();
            stream.write_all(suffix).unwrap();
            if valid {
                return;
            }
        }
        panic!("resume did not finish");
    });
    let model = ModelEntry {
        id: "test".to_owned(),
        aliases: Vec::new(),
        artifact: "model.gguf".to_owned(),
        url: format!("http://{address}/model.gguf"),
        sha256: sha256_bytes(payload),
        size_bytes: None,
    };
    prepare_partial(&model, &partial).unwrap();
    fs::write(&partial, prefix).unwrap();
    ensure_partial(&model, &partial).unwrap();
    server.join().unwrap();
    assert_eq!(fs::read(&partial).unwrap(), payload);
    assert!(partial_identity_matches(&model, &partial).unwrap());
    assert_eq!(fs::read_dir(directory.path()).unwrap().count(), 2);
}

#[test]
fn hash_mismatch_quarantines_partial() {
    let directory = tempdir().unwrap();
    let partial = directory.path().join("model.gguf.part");
    let model = ModelEntry {
        id: "test".to_owned(),
        aliases: Vec::new(),
        artifact: "model.gguf".to_owned(),
        url: "file:///source".to_owned(),
        sha256: sha256_bytes(b"expected"),
        size_bytes: None,
    };
    fs::write(&partial, b"wrong").unwrap();

    let error = verify_download(&model, &partial).unwrap_err().to_string();
    let actual = sha256_bytes(b"wrong");
    let quarantine = directory
        .path()
        .join(format!("model.gguf.part.invalid-{}", &actual[..12]));
    assert!(error.contains(&actual));
    assert!(quarantine.exists());
    assert!(!partial.exists());
}

#[test]
fn invalid_destination_is_quarantined_before_install() {
    let directory = tempdir().unwrap();
    let source = directory.path().join("source.gguf");
    let destination = directory.path().join("model.gguf");
    let payload = b"verified source";
    fs::write(&source, payload).unwrap();
    fs::write(&destination, b"wrong destination").unwrap();
    let model = ModelEntry {
        id: "test".to_owned(),
        aliases: Vec::new(),
        artifact: "model.gguf".to_owned(),
        url: format!("file://{}", source.display()),
        sha256: sha256_bytes(payload),
        size_bytes: None,
    };

    ensure_locked_model(&model, &destination).unwrap();

    assert_eq!(fs::read(&destination).unwrap(), payload);
    let invalid = directory.path().join(format!(
        "model.gguf.invalid-{}",
        &sha256_bytes(b"wrong destination")[..12]
    ));
    assert_eq!(fs::read(invalid).unwrap(), b"wrong destination");
}

#[test]
fn install_recovery_quarantines_an_invalid_existing_destination() {
    let directory = tempdir().unwrap();
    let destination = directory.path().join("model.gguf");
    let partial = destination.with_extension("gguf.part");
    let payload = b"verified partial";
    let invalid = b"invalid destination";
    let model = ModelEntry {
        id: "test".to_owned(),
        aliases: Vec::new(),
        artifact: "model.gguf".to_owned(),
        url: "file:///source".to_owned(),
        sha256: sha256_bytes(payload),
        size_bytes: None,
    };
    fs::write(&destination, invalid).unwrap();
    fs::write(&partial, payload).unwrap();
    fs::write(partial_identity_path(&partial), b"identity").unwrap();

    recover_install_error(
        &model,
        &partial,
        &destination,
        io::Error::new(io::ErrorKind::AlreadyExists, "destination exists"),
    )
    .unwrap();

    assert_eq!(fs::read(&destination).unwrap(), payload);
    let quarantine = directory.path().join(format!(
        "model.gguf.invalid-{}",
        &sha256_bytes(invalid)[..12]
    ));
    assert_eq!(fs::read(quarantine).unwrap(), invalid);
    assert!(!partial.exists());
    assert!(!partial_identity_path(&partial).exists());
}

#[test]
fn stale_partial_identity_starts_a_new_download() {
    let directory = tempdir().unwrap();
    let source = directory.path().join("source.gguf");
    let destination = directory.path().join("model.gguf");
    let partial = destination.with_extension("gguf.part");
    let old = b"old model bytes";
    let current = b"current model bytes";
    fs::write(&source, current).unwrap();
    let old_model = test_model("test", &source, old);
    let current_model = test_model("test", &source, current);
    prepare_partial(&old_model, &partial).unwrap();
    fs::write(&partial, old).unwrap();

    ensure_locked_model(&current_model, &destination).unwrap();

    assert_eq!(fs::read(destination).unwrap(), current);
}

#[test]
fn failed_source_does_not_publish_an_artifact() {
    let directory = tempdir().unwrap();
    let source = directory.path().join("source.gguf");
    let destination = directory.path().join("model.gguf");
    let payload = b"verified source";
    let model = ModelEntry {
        id: "test".to_owned(),
        aliases: Vec::new(),
        artifact: "model.gguf".to_owned(),
        url: format!("file://{}", source.display()),
        sha256: sha256_bytes(payload),
        size_bytes: None,
    };

    assert!(ensure_locked_model(&model, &destination).is_err());
    assert!(!destination.exists());
    fs::write(&source, payload).unwrap();
    ensure_locked_model(&model, &destination).unwrap();
    assert_eq!(fs::read(destination).unwrap(), payload);
}

fn test_model(id: &str, source: &Path, bytes: &[u8]) -> ModelEntry {
    test_model_with_artifact(id, source, "model.gguf", bytes)
}

fn test_model_with_artifact(id: &str, source: &Path, artifact: &str, bytes: &[u8]) -> ModelEntry {
    ModelEntry {
        id: id.to_owned(),
        aliases: Vec::new(),
        artifact: artifact.to_owned(),
        url: format!("file://{}", source.display()),
        sha256: sha256_bytes(bytes),
        size_bytes: None,
    }
}

#[cfg(unix)]
#[test]
fn lock_symlink_is_rejected_without_touching_target() {
    let directory = tempdir().unwrap();
    let target = directory.path().join("outside");
    let link = directory.path().join("model.lock");
    fs::write(&target, b"outside").unwrap();
    symlink(&target, &link).unwrap();

    assert!(acquire_lock(&link, LockMode::Exclusive).is_err());
    assert_eq!(fs::read(target).unwrap(), b"outside");
}

#[cfg(unix)]
#[test]
fn destination_symlink_is_rejected_without_touching_target() {
    let directory = tempdir().unwrap();
    let target = directory.path().join("outside");
    let destination = directory.path().join("model.gguf");
    fs::write(&target, b"outside").unwrap();
    symlink(&target, &destination).unwrap();
    let model = test_model("test", &target, b"expected");

    assert!(ensure_locked_model(&model, &destination).is_err());
    assert_eq!(fs::read(target).unwrap(), b"outside");
}

#[cfg(unix)]
#[test]
fn partial_symlink_is_rejected_without_touching_target() {
    let directory = tempdir().unwrap();
    let target = directory.path().join("outside");
    let destination = directory.path().join("model.gguf");
    let partial = destination.with_extension("gguf.part");
    fs::write(&target, b"outside").unwrap();
    symlink(&target, &partial).unwrap();
    let model = test_model("test", &target, b"expected");

    assert!(ensure_locked_model(&model, &destination).is_err());
    assert_eq!(fs::read(target).unwrap(), b"outside");
}

#[cfg(unix)]
#[test]
fn partial_identity_symlink_is_rejected_without_touching_target() {
    let directory = tempdir().unwrap();
    let target = directory.path().join("outside");
    let destination = directory.path().join("model.gguf");
    let partial = destination.with_extension("gguf.part");
    let identity = partial_identity_path(&partial);
    fs::write(&target, b"outside").unwrap();
    fs::write(&partial, b"partial").unwrap();
    symlink(&target, &identity).unwrap();
    let model = test_model("test", &target, b"expected");

    assert!(ensure_locked_model(&model, &destination).is_err());
    assert_eq!(fs::read(target).unwrap(), b"outside");
}
