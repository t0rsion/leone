use super::*;
use std::process::Command;

const CHILD_MODE: &str = "LEONE_TEST_SERVE_RECEIPTS_MODE";
const CHILD_ROOT: &str = "LEONE_TEST_SERVE_RECEIPTS_ROOT";

fn serve_arguments(model: &Path, extra: &[&str]) -> ServeArgs {
    let model = model.to_str().expect("UTF-8 model path");
    let arguments = ["-m", model, "--backend", "cpu"]
        .into_iter()
        .chain(["--sessions", "4"])
        .chain(extra.iter().copied())
        .map(str::to_owned)
        .collect::<Vec<_>>();
    parse(&arguments).expect("serve arguments")
}

/// Builds the scheduled service that `leone serve` runs after startup binds `arguments`.
fn start(arguments: ServeArgs, binding: ServeBinding) -> ChatService<CpuBackend> {
    let mut backend = CpuBackend::new();
    let memory = prepare_service_memory(
        &mut backend,
        BackendChoice::Cpu,
        ServiceBudgetArgs::default(),
    )
    .expect("service memory");
    let mut setup = build_serve_setup(backend, arguments, binding, memory).expect("serve setup");
    // The CPU backend decodes one row per pass, which limits `serve` to one choice.
    setup.server.max_choices = NonZeroUsize::new(2).expect("two choices");
    let policy = server_scheduler_policy(&setup.server, setup.max_sessions, setup.batch_size)
        .expect("scheduler policy");
    ScheduledService::new(policy, test_server_executor_from_server(setup.server)).expect("service")
}

fn chat(service: &mut ChatService<CpuBackend>, session: &str, stream: bool, n: usize) -> String {
    let mut plan = test_chat_plan(
        session,
        ChatPlanSource::Continue,
        &[1, 2, 3],
        cpu_options(2),
    );
    plan.completion_id = new_completion_id();
    plan.request_sha256 = sha256_bytes(plan.completion_id.as_bytes());
    plan.request.stream = stream;
    plan.request.n = Some(n);
    let mut queued = branch_group::admit_group_plan(service, plan);
    let wire = run_queued_chat(service, &mut queued);
    assert!(wire.starts_with("HTTP/1.1 200"), "{wire}");
    wire
}

/// Sends a single, a streaming, a two-choice, and a streaming two-choice chat.
fn chat_wires(service: &mut ChatService<CpuBackend>) -> [String; 4] {
    [
        chat(service, "single", false, 1),
        chat(service, "stream", true, 1),
        chat(service, "group", false, 2),
        chat(service, "group-stream", true, 2),
    ]
}

/// Runs `serve_child` in a new process with its own working directory and `HOME`.
fn run_serve_child(mode: &str) -> tempfile::TempDir {
    let root = tempfile::tempdir().expect("child root");
    for directory in ["cwd", "home", "model"] {
        fs::create_dir(root.path().join(directory)).expect("child directory");
    }
    cpu_fixture_model(&root.path().join("model"));
    let output = Command::new(std::env::current_exe().expect("test executable"))
        .args([
            "--exact",
            "server::session_store_tests::serve_receipts::serve_child",
            "--nocapture",
        ])
        .env(CHILD_MODE, mode)
        .env(CHILD_ROOT, root.path())
        .env("HOME", root.path().join("home"))
        .output()
        .expect("run serve child");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "{stdout}{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        stdout.contains(&format!("serve child finished: {mode}")),
        "{stdout}"
    );
    root
}

#[test]
fn serve_child() {
    let Some(mode) = std::env::var_os(CHILD_MODE) else {
        return;
    };
    let mode = mode.into_string().expect("UTF-8 child mode");
    let root = PathBuf::from(std::env::var_os(CHILD_ROOT).expect("child root"));
    std::env::set_current_dir(root.join("cwd")).expect("enter child working directory");
    let model = root.join("model/model.gguf");
    let receipts = mode == "receipt-dir";
    let extra: &[&str] = if receipts {
        &["--receipt-dir", "receipts"]
    } else {
        &[]
    };
    let arguments = serve_arguments(&model, extra);
    let binding = load_serve_binding(&arguments, None).expect("serve binding");
    assert_eq!(binding.receipt_signer.is_some(), receipts);
    let expected_sha256 = receipts.then(|| sha256_file(&model).expect("model hash"));
    assert_eq!(binding.model_sha256, expected_sha256);
    let mut service = start(arguments, binding);
    let identity = String::from_utf8(
        identity_response(&service.executor().server.identity).expect("identity response"),
    )
    .expect("UTF-8 identity");
    assert_eq!(
        identity.contains("\"model_sha256\""),
        receipts,
        "{identity}"
    );
    for wire in chat_wires(&mut service) {
        assert_eq!(wire.contains("\"leone_receipt\":{"), receipts, "{wire}");
    }
    println!("serve child finished: {mode}");
}

fn assert_empty(directory: &Path) {
    let entries: Vec<_> = fs::read_dir(directory)
        .expect("read directory")
        .map(|entry| entry.expect("directory entry").path())
        .collect();
    assert!(entries.is_empty(), "{}: {entries:?}", directory.display());
}

#[test]
fn serve_without_receipt_flags_writes_nothing_and_omits_receipts() {
    let root = run_serve_child("default");
    assert_empty(&root.path().join("cwd"));
    assert_empty(&root.path().join("home"));
}

#[test]
fn serve_receipt_dir_writes_receipts_that_verify() {
    let root = run_serve_child("receipt-dir");
    let key = root.path().join("home/.config/leone/response.key");
    assert_eq!(fs::read(&key).expect("default signing key").len(), 32);
    let receipts: Vec<_> = fs::read_dir(root.path().join("cwd/receipts"))
        .expect("receipt directory")
        .map(|entry| entry.expect("receipt entry").path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.contains("-response-") && name.ends_with(".json"))
        })
        .collect();
    assert_eq!(receipts.len(), 6, "one receipt per choice");
    let model_sha256 = sha256_file(root.path().join("model/model.gguf")).expect("model hash");
    for path in receipts {
        verify_response_receipt(&path).expect("receipt verifies");
        let receipt = ResponseReceipt::from_json(&fs::read(&path).expect("read receipt"))
            .expect("parse receipt");
        assert_eq!(receipt.claim.model_sha256, model_sha256);
    }
}

#[test]
fn serve_receipt_flags_enable_receipts_and_audit_digests_require_them() {
    let model = Path::new("model.gguf");
    assert!(serve_arguments(model, &[]).receipts.is_none());
    let directory = serve_arguments(model, &["--receipt-dir", "out"])
        .receipts
        .expect("receipt directory enables receipts");
    assert_eq!(directory.directory, Path::new("out"));
    let key = serve_arguments(model, &["--signing-key", "server.key"])
        .receipts
        .expect("signing key enables receipts");
    assert_eq!(key.directory, Path::new("receipts"));
    assert_eq!(key.signing_key, Path::new("server.key"));
    let arguments = ["-m", "model.gguf", "--audit-digests"].map(str::to_owned);
    let error = parse(&arguments).expect_err("audit digests without receipts");
    assert_eq!(error.to_string(), "--audit-digests requires --receipt-dir");
    serve_arguments(model, &["--audit-digests", "--signing-key", "server.key"]);
}

#[test]
fn session_store_without_receipts_binds_the_model_and_refuses_a_foreign_archive() {
    let root = tempfile::tempdir().expect("store root");
    let store = root.path().join("sessions");
    let store_flag = ["--session-store", store.to_str().expect("UTF-8 store path")];
    let first = crate::logit_digest::fixture::hybrid_model(Some(7));
    let first_sha256 = sha256_file(first.path()).expect("first model hash");
    let arguments = serve_arguments(first.path(), &store_flag);
    let binding = load_serve_binding(&arguments, None).expect("first binding");
    assert!(binding.receipt_signer.is_none());
    assert_eq!(binding.model_sha256.as_deref(), Some(first_sha256.as_str()));
    let mut service = start(arguments, binding);
    let wire = chat(&mut service, "durable", false, 1);
    assert!(!wire.contains("\"leone_receipt\""), "{wire}");
    drop(service);

    let second = crate::logit_digest::fixture::hybrid_model(Some(9));
    let second_sha256 = sha256_file(second.path()).expect("second model hash");
    assert_ne!(first_sha256, second_sha256);
    let arguments = serve_arguments(second.path(), &store_flag);
    let binding = load_serve_binding(&arguments, None).expect("second binding");
    assert_eq!(
        binding.model_sha256.as_deref(),
        Some(second_sha256.as_str())
    );
    let mut service = start(arguments, binding);
    let server = &mut service.executor_mut().server;
    let session_store = server.session_store.as_ref().expect("session store");
    let archive = session_store
        .load_metadata("durable")
        .expect("load durable reference")
        .expect("durable reference");
    session_store
        .load_archive("durable", &archive, None, &first_sha256)
        .expect("the archive binds the first model");
    let error = server
        .restore_persisted_continuation("durable", archive, server.context_limit)
        .err()
        .expect("the second model refuses the archive");
    assert!(
        matches!(
            error.downcast_ref::<leone::SessionArchiveError>(),
            Some(leone::SessionArchiveError::ModelMismatch { .. })
        ),
        "{error}"
    );
}

#[test]
fn uncommitted_prefill_returns_an_error_without_receipts() {
    let (root, mut executor) = test_server_fixture("uncommitted-prefill-unsigned", None);
    executor.server.receipt_signer = None;
    let (transport, mut client, incoming) = test_server_incoming();
    let mut task = test_chat_task(incoming, false, "uncommitted");
    task.request_replay = None;
    executor.tasks.insert(RequestId(1), task);
    executor
        .finish(RequestId(1), RequestStatus::Cancelled)
        .expect("typed response");
    let response = read_test_response(&mut client);
    assert!(response.contains("\"error\""), "{response}");
    assert!(!response.starts_with("HTTP/1.1 200"), "{response}");
    assert!(!executor.server.sessions.contains_key("uncommitted"));
    drop(transport);
    remove_test_server_root(root);
}
