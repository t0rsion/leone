use super::*;

fn assert_session_absent_after_restart(root: PathBuf, server: Server<CpuBackend>) {
    drop(server);
    let (_, reopened, _) = SessionStore::open(root.clone(), 8).expect("restart store");
    assert!(reopened.is_empty());
    assert_eq!(
        fs::read_dir(root.join("quarantine"))
            .expect("quarantine directory")
            .count(),
        0
    );
    fs::remove_dir_all(root).expect("remove test store");
}

#[test]
fn persisted_update_retires_old_lease_before_hibernation() {
    let root =
        std::env::temp_dir().join(format!("leone-session-update-hibernate-{}", Uuid::new_v4()));
    let (store, persisted, clock) = SessionStore::open(root.clone(), 8).expect("new store");
    let empty = GenerationSession::<CpuBackend>::new().checkpoint();
    store
        .persist("session", MODEL, empty, 1)
        .expect("old session");
    let fixture = cpu_fixture();
    let mut server = cpu_server(fixture.path());
    server.session_store = Some(store);
    install_test_archives(&mut server, persisted);
    server.clock = clock;
    resident_cpu_source(&mut server, "session", cpu_options(1));
    let mut stored = server.sessions.remove("session").expect("resident session");
    stored.reference_lease = server
        .lease_session_reference("session")
        .expect("lease old reference");
    assert!(stored
        .reference_lease
        .as_ref()
        .is_some_and(|lease| { lease.state == SessionReferenceLeaseState::Restore }));

    let mut stored = Some(stored);
    persist_chat_session(&mut server, "session", &mut stored, false).expect("publish update");
    let published = server
        .persisted
        .get("session")
        .expect("published metadata")
        .blob_sha256
        .clone();
    assert!(server
        .sessions
        .get("session")
        .is_some_and(|session| session.reference_lease.is_none()));

    let stored = server.sessions.remove("session").expect("updated session");
    server
        .hibernate_stored("session".to_owned(), stored)
        .expect("hibernate updated session");
    let current = server
        .session_store
        .as_ref()
        .expect("session store")
        .load_metadata("session")
        .expect("load published metadata")
        .expect("published reference");
    assert_eq!(current.blob_sha256, published);
    let (_, reopened, _) = SessionStore::open(root.clone(), 8).expect("restart store");
    assert_eq!(
        reopened
            .iter()
            .find(|archive| archive.session_id == "session")
            .map(|archive| &archive.archive.blob_sha256),
        Some(&published)
    );
    fs::remove_dir_all(root).expect("remove test store");
}

#[test]
fn persisted_update_cancellation_discards_current_reference() {
    let root = std::env::temp_dir().join(format!("leone-session-update-cancel-{}", Uuid::new_v4()));
    let (store, persisted, clock) = SessionStore::open(root.clone(), 8).expect("new store");
    let empty = GenerationSession::<CpuBackend>::new().checkpoint();
    store
        .persist("session", MODEL, empty, 1)
        .expect("old session");
    let fixture = cpu_fixture();
    let mut server = cpu_server(fixture.path());
    server.session_store = Some(store);
    install_test_archives(&mut server, persisted);
    server.clock = clock;
    resident_cpu_source(&mut server, "session", cpu_options(1));
    let mut stored = server.sessions.remove("session").expect("resident session");
    stored.reference_lease = server
        .lease_session_reference("session")
        .expect("lease old reference");
    let mut stored = Some(stored);
    persist_chat_session(&mut server, "session", &mut stored, false).expect("publish update");

    server
        .discard_session("session")
        .expect("cancel updated session");
    assert!(server
        .session_store
        .as_ref()
        .expect("session store")
        .load_metadata("session")
        .expect("load cancelled metadata")
        .is_none());
    let quarantine_entries = fs::read_dir(root.join("quarantine"))
        .expect("quarantine directory")
        .count();
    assert_eq!(quarantine_entries, 0);
    let (_, reopened, _) = SessionStore::open(root.clone(), 8).expect("restart store");
    assert!(reopened.is_empty());
    fs::remove_dir_all(root).expect("remove test store");
}

#[test]
fn owner_held_discard_retries_without_a_recovery_slot() {
    let fixture = cpu_fixture();
    let mut server = cpu_server(fixture.path());
    resident_cpu_source(&mut server, "session", cpu_options(1));
    let prompt = server
        .sessions
        .get("session")
        .expect("resident session")
        .generation
        .evaluated_tokens()
        .to_vec();
    assert_eq!(
        server
            .select_session(&prompt, &cpu_options(1))
            .expect("select source")
            .as_deref(),
        Some("session")
    );

    let root = std::env::temp_dir().join(format!(
        "leone-session-owner-held-discard-{}",
        Uuid::new_v4()
    ));
    let (store, _, _) = SessionStore::open(root.clone(), 1).expect("new store");
    let checkpoint = server
        .sessions
        .get("session")
        .expect("resident session")
        .generation
        .checkpoint();
    store
        .persist("session", MODEL, checkpoint, 1)
        .expect("persist session");
    let recovery_slot = store
        .acquire_recovery_slot()
        .expect("fill recovery capacity");
    server.session_store = Some(store);

    fs::remove_dir(root.join("quarantine")).expect("remove quarantine directory");
    fs::write(root.join("quarantine"), b"blocked").expect("block quarantine path");
    server
        .discard_session("session")
        .expect_err("retain failed owner-held discard");
    assert!(server.session_discard_pending("session"));
    assert!(server
        .session_store
        .as_ref()
        .expect("session store")
        .reference_path("session")
        .exists());
    assert!(server
        .select_session(&prompt, &cpu_options(1))
        .expect("skip pending source")
        .is_none());
    assert_eq!(
        scheduler_prefix_reused_tokens(
            &server,
            "session",
            &ChatPlanSource::Continue,
            &prompt,
            &cpu_options(1),
        )
        .expect("pending prefix credit"),
        0
    );
    assert!(server.persisted_metadata("session").is_err());
    assert!(fork_chat_session(&server, Some("child"), "session").is_err());
    assert!(server
        .lease_prefix_reuse("session", server.context_limit)
        .is_err());
    assert!(server
        .lease_available_fork_session("session", server.context_limit)
        .is_err());
    assert!(server
        .lease_continue_session("session", server.context_limit)
        .is_err());
    assert!(server.session_discard_pending("session"));

    fs::remove_file(root.join("quarantine")).expect("remove quarantine blocker");
    fs::create_dir(root.join("quarantine")).expect("restore quarantine directory");
    let cold = server
        .lease_continue_session("session", server.context_limit)
        .expect("retry terminal cleanup");
    assert!(cold.generation.is_empty());
    assert!(!server.sessions.contains_key("session"));
    assert!(!server.hibernated.contains_key("session"));
    drop(cold);
    drop(recovery_slot);
    assert_session_absent_after_restart(root, server);
}

#[test]
fn hibernated_eviction_retries_an_owner_held_discard() {
    let fixture = cpu_fixture();
    let mut server = cpu_server(fixture.path());
    resident_cpu_source(&mut server, "session", cpu_options(1));
    let root = std::env::temp_dir().join(format!(
        "leone-session-hibernated-discard-{}",
        Uuid::new_v4()
    ));
    let (store, _, _) = SessionStore::open(root.clone(), 1).expect("new store");
    let checkpoint = server
        .sessions
        .get("session")
        .expect("resident session")
        .generation
        .checkpoint();
    store
        .persist("session", MODEL, checkpoint, 1)
        .expect("persist session");
    server.session_store = Some(store);
    let stored = server.sessions.remove("session").expect("resident session");
    server
        .hibernate_stored("session".to_owned(), stored)
        .expect("hibernate session");
    assert!(server.hibernated.contains_key("session"));

    let recovery_slot = server
        .session_store
        .as_ref()
        .expect("session store")
        .acquire_recovery_slot()
        .expect("fill recovery capacity");
    fs::remove_dir(root.join("quarantine")).expect("remove quarantine directory");
    fs::write(root.join("quarantine"), b"blocked").expect("block quarantine path");
    server
        .discard_session("session")
        .expect_err("retain failed hibernated discard");
    assert!(server.session_discard_pending("session"));
    assert!(server.hibernated.contains_key("session"));

    fs::remove_file(root.join("quarantine")).expect("remove quarantine blocker");
    fs::create_dir(root.join("quarantine")).expect("restore quarantine directory");
    assert!(server
        .discard_oldest_hibernated()
        .expect("retry hibernated cleanup"));
    assert!(!server.hibernated.contains_key("session"));
    drop(recovery_slot);
    assert_session_absent_after_restart(root, server);
}

#[test]
fn deadline_discards_the_task_held_reference() {
    let (root, mut server) = persisted_cpu_server_default("session-deadline");
    let (_transport, client, incoming) = test_server_incoming();
    let mut task = test_chat_task(incoming, false, "session");
    task.stored.reference_lease = server
        .lease_session_reference("session")
        .expect("lease task reference");
    server
        .finish_deadline_task(task)
        .expect("finish deadline task");
    drop(client);
    assert_session_absent_after_restart(root, server);
}

#[test]
fn disconnect_discards_the_task_held_reference() {
    let (root, mut server) = persisted_cpu_server_default("session-disconnect");
    let (_transport, client, incoming) = test_server_incoming();
    let mut task = test_chat_task(incoming, false, "session");
    task.stored.reference_lease = server
        .lease_session_reference("session")
        .expect("lease task reference");
    server
        .finish_disconnected_task(task)
        .expect("finish disconnected task");
    drop(client);
    assert_session_absent_after_restart(root, server);
}

#[test]
fn quarantine_discards_the_task_held_reference() {
    let (root, mut server) = persisted_cpu_server_default("session-quarantine");
    let (_transport, client, incoming) = test_server_incoming();
    let mut task = test_chat_task(incoming, false, "session");
    task.stored.reference_lease = server
        .lease_session_reference("session")
        .expect("lease task reference");
    task.failure = Some("injected session failure".to_owned());
    task.failure_effect = Some(SessionFailureEffect::Quarantine);
    server
        .finish_failed_task(task)
        .expect("finish quarantined task");
    drop(client);
    assert_session_absent_after_restart(root, server);
}

#[test]
fn cancelled_persist_discards_the_task_held_reference() {
    let (root, mut server) = persisted_cpu_server_default("session-cancelled-persist");
    let mut stored = Some(StoredSession {
        generation: GenerationSession::new(),
        metadata_allocation: None,
        reference_lease: server
            .lease_session_reference("session")
            .expect("lease task reference"),
        last_used: 0,
    });
    persist_chat_session(&mut server, "session", &mut stored, true).expect("cancel persisted task");
    assert_session_absent_after_restart(root, server);
}

#[test]
fn failed_persist_retains_the_task_checkpoint_and_source_reference() {
    let (root, mut server) = persisted_cpu_server_default("session-persist-failure");
    let mut generation = GenerationSession::new();
    server
        .runtime
        .generate_session_tokens(
            &mut generation,
            &[1, 2, 3, 4],
            cpu_options(1),
            |_| Ok(()),
            || false,
        )
        .expect("generate task checkpoint");
    let expected_tokens = generation.evaluated_tokens().to_vec();
    let mut stored = Some(StoredSession {
        generation,
        metadata_allocation: None,
        reference_lease: server
            .lease_session_reference("session")
            .expect("lease task reference"),
        last_used: 0,
    });
    let blocker = fill_host_budget(&server);
    let error = persist_chat_session(&mut server, "session", &mut stored, false)
        .expect_err("reject persistence allocation");
    assert!(preserves_session_on_failure(error.as_ref()));
    assert!(stored.is_some());
    drop(blocker);

    server.resolve_response_session_error("session", &mut stored, error.as_ref());
    assert!(stored.is_none());
    assert_eq!(
        server
            .sessions
            .get("session")
            .expect("retained task session")
            .generation
            .evaluated_tokens(),
        expected_tokens
    );
    assert!(server
        .session_store
        .as_ref()
        .expect("session store")
        .load_metadata("session")
        .expect("load source reference")
        .is_some());
    drop(server);
    let (_, reopened, _) = SessionStore::open(root.clone(), 8).expect("restart store");
    assert!(reopened
        .iter()
        .any(|archive| archive.session_id == "session"));
    fs::remove_dir_all(root).expect("remove test store");
}

#[test]
fn unchanged_prefill_failure_retains_a_replay_only_session_under_pressure() {
    let fixture = cpu_fixture();
    let mut server = cpu_server(fixture.path());
    let mut source_options = cpu_options(1);
    source_options.mirostat = Some(MirostatConfig::new(5.0, 0.1).expect("Mirostat config"));
    resident_cpu_source(&mut server, "source", source_options);
    let checkpoint = server
        .sessions
        .remove("source")
        .expect("source session")
        .generation
        .checkpoint();
    let expected_tokens = checkpoint.evaluated_tokens().to_vec();
    assert!(!expected_tokens.is_empty());
    assert!(checkpoint.mirostat().is_some());

    let root =
        std::env::temp_dir().join(format!("leone-session-replay-retention-{}", Uuid::new_v4()));
    let (store, persisted, clock) = SessionStore::open(root.clone(), 8).expect("new store");
    store
        .persist("session", MODEL, checkpoint, 1)
        .expect("persist replay source");
    server.session_store = Some(store);
    install_test_archives(&mut server, persisted);
    server.clock = clock;
    let archive = server
        .persisted_metadata("session")
        .expect("load persisted metadata")
        .expect("persisted session");
    let restored = server
        .restore_persisted_continuation("session", archive, server.context_limit)
        .expect("restore replay-only continuation");

    let (_transport, client, incoming) = test_server_incoming();
    let mut task = test_chat_task(incoming, false, "session");
    task.stored = restored;
    task.prompt_tokens = vec![u32::MAX];
    task.transcript = task.prompt_tokens.clone();
    let mut continuation_options = cpu_options(1);
    continuation_options.mirostat = Some(MirostatConfig::new(5.0, 0.1).expect("Mirostat config"));
    task.options = continuation_options.clone();
    execute_task_prefill(&mut server, &mut task, 1).expect("run rejected prefill");
    assert_eq!(task.failure_effect, Some(SessionFailureEffect::Unchanged));
    assert!(task.stored.generation.checkpoint().mirostat().is_some());

    let blocker = fill_host_budget(&server);
    server
        .finish_failed_task(task)
        .expect("retain failed replay-only session");
    let mut retained = server
        .sessions
        .remove("session")
        .expect("retained replay-only session");
    assert!(retained.generation.checkpoint().mirostat().is_some());
    server
        .runtime
        .generate_session_tokens(
            &mut retained.generation,
            &expected_tokens,
            continuation_options,
            |_| Ok(()),
            || false,
        )
        .expect("retry retained continuation");
    assert!(retained.generation.checkpoint().mirostat().is_some());
    drop(blocker);
    drop(client);
    drop(server);
    fs::remove_dir_all(root).expect("remove test store");
}
