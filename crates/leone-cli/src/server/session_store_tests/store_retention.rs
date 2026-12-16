use super::*;

#[test]
fn failed_cold_sessions_skip_retention_without_hibernating_empty_state() {
    let fixture = cpu_fixture();
    let mut server = cpu_server(fixture.path());
    server.max_sessions = 1;
    for id in ["first", "second"] {
        let cold = StoredSession {
            generation: GenerationSession::new(),
            metadata_allocation: None,
            reference_lease: None,
            last_used: 0,
        };
        let retention = server
            .retain_failed_session(id.to_owned(), cold)
            .expect("skip empty failed session");
        assert_eq!(retention, FailedSessionRetention::SkippedEmpty);
    }
    assert!(server.sessions.is_empty());
    assert!(server.hibernated.is_empty());

    resident_cpu_source(&mut server, "live", cpu_options(1));
    let live = server.sessions.remove("live").expect("live session");
    let retention = server
        .retain_failed_session("live".to_owned(), live)
        .expect("retain live failed session");
    assert_eq!(retention, FailedSessionRetention::Retained);
    assert!(server.sessions.contains_key("live"));
}

#[test]
fn session_count_limit_releases_a_checkpoint_only_resident_and_keeps_its_checkpoint() {
    let (root, mut server) = persisted_cpu_server_default("offline-resident");
    server
        .session_store
        .as_ref()
        .expect("session store")
        .persist("session", MODEL, populated_cpu_checkpoint(), 2)
        .expect("persist populated checkpoint");
    server.persisted.remove("session");
    let mut restored = server
        .lease_continue_session("session", server.context_limit)
        .expect("restore checkpoint");
    assert!(!restored.generation.is_empty() && !restored.generation.has_live_state());
    restored.last_used = 0;
    server.sessions.insert("session".to_owned(), restored);
    resident_cpu_source(&mut server, "live", cpu_options(1));
    server.max_sessions = 1;

    server
        .hibernate_until_capacity()
        .expect("release the checkpoint-only resident");
    assert!(!server.sessions.contains_key("session"));
    assert!(server.sessions.contains_key("live"));
    assert!(server.hibernated.is_empty());
    assert!(server
        .has_persisted_session("session")
        .expect("persisted lookup"));
    drop(server);
    fs::remove_dir_all(root).expect("remove test store");
}

#[test]
#[cfg(target_os = "macos")]
fn idle_retirement_keeps_resident_state_when_checkpoint_lookup_fails() {
    let (root, mut server) = persisted_cpu_server_default("idle-lookup-failure");
    resident_cpu_source(&mut server, "session", cpu_options(1));
    let expected = server.sessions["session"]
        .generation
        .evaluated_tokens()
        .to_vec();
    let reference = server
        .session_store
        .as_ref()
        .expect("store")
        .reference_path("session");
    fs::write(reference, b"invalid reference").expect("corrupt reference");

    let error = server
        .discard_idle_session("session")
        .expect_err("lookup fails");
    assert_eq!(
        error.session_failure_effect(),
        Some(SessionFailureEffect::Unchanged)
    );
    assert_eq!(
        server.sessions["session"].generation.evaluated_tokens(),
        expected
    );
    drop(server);
    fs::remove_dir_all(root).expect("remove store");
}

#[test]
#[cfg(target_os = "macos")]
fn idle_retirement_requires_a_persisted_checkpoint() {
    let fixture = cpu_fixture();
    let mut server = cpu_server(fixture.path());
    resident_cpu_source(&mut server, "session", cpu_options(1));
    assert!(!server
        .discard_idle_session("session")
        .expect("lookup completes"));
    assert!(server.sessions.contains_key("session"));
}

#[test]
fn identical_sessions_share_one_immutable_blob() {
    let root = std::env::temp_dir().join(format!("leone-session-store-{}", Uuid::new_v4()));
    let (store, loaded, _) = SessionStore::open(root.clone(), 8).expect("new store");
    assert!(loaded.is_empty());
    let checkpoint = GenerationSession::<CpuBackend>::new().checkpoint();

    store
        .persist("left", MODEL, checkpoint.clone(), 1)
        .expect("left session");
    store
        .persist("right", MODEL, checkpoint, 2)
        .expect("right session");

    assert_eq!(fs::read_dir(root.join("blobs")).expect("blobs").count(), 1);
    let (_, reopened, _) = SessionStore::open(root.clone(), 8).expect("reopen store");
    assert_eq!(reopened.len(), 2);
    fs::remove_dir_all(root).expect("remove test store");
}

fn archive_json(ids: impl Iterator<Item = u32>, tokens: usize, chunks: &[usize]) -> Vec<u8> {
    let ids: Vec<String> = ids.map(|id| id.to_string()).collect();
    let chunks: Vec<String> = chunks.iter().map(usize::to_string).collect();
    format!(
        r#"{{"schema_version":2,"model_sha256":"{MODEL}","evaluated_tokens":[{}],"prefill_boundary":{tokens},"prefill_chunks":[{}],"mirostat":null}}"#,
        ids.join(","),
        chunks.join(",")
    )
    .into_bytes()
}

#[test]
fn persist_bound_covers_the_checkpoint_clone_and_serializer_capacity() {
    let tokens = 150_000;
    let unit_chunks = vec![1; tokens];
    let cases = [
        archive_json((0..tokens as u32).map(|index| 100_000 + index), tokens, &[]),
        archive_json(std::iter::repeat_n(u32::MAX, tokens), tokens, &[tokens]),
        archive_json(std::iter::repeat_n(u32::MAX, tokens), tokens, &unit_chunks),
    ];
    for json in cases {
        let archive = leone::SessionArchive::from_json(&json, MODEL).expect("archive");
        let chunks = archive
            .checkpoint()
            .expect("checkpoint")
            .prefill_chunks()
            .len();
        let blob = archive.to_json().expect("JSON");
        let peak = 4 * tokens + 8 * chunks + blob.capacity();

        let bound = session_archive_persist_bound(tokens).expect("bound");
        assert!(peak as u64 <= bound, "peak {peak} exceeds bound {bound}");
        assert!(blob.len() as u64 <= session_archive_json_bound(tokens).unwrap());
    }
}
