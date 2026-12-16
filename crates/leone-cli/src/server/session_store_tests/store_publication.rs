use super::*;

#[test]
fn failed_blob_write_does_not_publish_a_truncated_canonical_file() {
    let root = std::env::temp_dir().join(format!("leone-session-blob-write-{}", Uuid::new_v4()));
    let (store, _, _) = SessionStore::open(root.clone(), 8).expect("new store");
    let blob = b"complete session archive";
    let path = root
        .join("blobs")
        .join(format!("{}.json", sha256_bytes(blob)));
    let fail_write = |mut file: File, bytes: &[u8]| {
        file.write_all(&bytes[..bytes.len() / 2])?;
        Err(io::Error::other("injected blob write failure"))
    };
    assert!(write_session_blob_with(&path, blob, &fail_write, &sync_directory).is_err());
    assert!(!path.exists());
    assert_eq!(
        fs::read_dir(root.join("blobs"))
            .expect("blob directory")
            .count(),
        0
    );

    let sync_calls = std::cell::Cell::new(0);
    let count_sync = |directory: &Path| {
        assert_eq!(directory, root.join("blobs"));
        sync_calls.set(sync_calls.get() + 1);
        sync_directory(directory)
    };
    write_session_blob_with(&path, blob, &write_new_session_blob, &count_sync)
        .expect("publish complete blob");
    assert_eq!(sync_calls.get(), 1);
    assert_eq!(fs::read(path).expect("read canonical blob"), blob);
    drop(store);
    fs::remove_dir_all(root).expect("remove test store");
}

#[test]
fn session_reference_rejects_a_blob_path_before_io() {
    let root = std::env::temp_dir().join(format!("leone-session-blob-path-{}", Uuid::new_v4()));
    let (store, _, _) = SessionStore::open(root.clone(), 8).expect("new store");
    let session_id = "session";
    let path = store.reference_path(session_id);
    let reference = SessionReference {
        schema_version: SessionStore::REFERENCE_SCHEMA_VERSION,
        session_id: session_id.to_owned(),
        blob_sha256: "../outside".to_owned(),
        last_used: 1,
    };
    fs::write(
        &path,
        serde_json::to_vec(&reference).expect("reference JSON"),
    )
    .expect("write invalid reference");
    let error = store
        .load_metadata(session_id)
        .expect_err("reject blob path");
    assert!(error.to_string().contains("blob digest is invalid"));
    fs::remove_dir_all(root).expect("remove test store");
}

#[test]
fn existing_blob_retries_a_failed_directory_sync() {
    let root = std::env::temp_dir().join(format!("leone-session-blob-sync-{}", Uuid::new_v4()));
    let (store, _, _) = SessionStore::open(root.clone(), 8).expect("new store");
    let blob = b"durable session archive";
    let path = root
        .join("blobs")
        .join(format!("{}.json", sha256_bytes(blob)));
    let fail_sync = |_directory: &Path| Err(io::Error::other("injected blob sync failure"));
    assert!(write_session_blob_with(&path, blob, &write_new_session_blob, &fail_sync).is_err());
    assert_eq!(fs::read(&path).expect("read linked blob"), blob);

    let sync_calls = std::cell::Cell::new(0);
    let retry_sync = |directory: &Path| {
        assert_eq!(directory, root.join("blobs"));
        sync_calls.set(sync_calls.get() + 1);
        sync_directory(directory)
    };
    write_session_blob_with(&path, blob, &write_new_session_blob, &retry_sync)
        .expect("retry blob directory sync");
    assert_eq!(sync_calls.get(), 1);
    drop(store);
    fs::remove_dir_all(root).expect("remove test store");
}

#[test]
fn recovery_keeps_a_published_successor_before_supersede_intent() {
    let root = std::env::temp_dir().join(format!("leone-session-successor-{}", Uuid::new_v4()));
    let (store, _, _) = SessionStore::open(root.clone(), 8).expect("new store");
    let empty = GenerationSession::<CpuBackend>::new().checkpoint();
    store
        .persist("session", MODEL, empty, 1)
        .expect("persist predecessor");
    let lease = store
        .lease_reference("session")
        .expect("lease predecessor")
        .expect("persisted predecessor");
    let successor = populated_cpu_checkpoint();
    let expected_tokens = successor.evaluated_tokens().to_vec();
    let published = store
        .persist("session", MODEL, successor, 2)
        .expect("publish successor");

    drop(lease);
    drop(store);
    let (reopened_store, reopened, _) =
        SessionStore::open(root.clone(), 8).expect("recover successor");
    let recovered = reopened
        .iter()
        .find(|archive| archive.session_id == "session")
        .expect("recovered successor");
    assert_eq!(recovered.archive.blob_sha256, published.blob_sha256);
    let archive = reopened_store
        .load_archive("session", &recovered.archive, None, MODEL)
        .expect("load recovered successor");
    assert_eq!(
        archive
            .checkpoint()
            .expect("successor checkpoint")
            .evaluated_tokens(),
        expected_tokens
    );
    assert_eq!(
        fs::read_dir(root.join("quarantine"))
            .expect("quarantine directory")
            .count(),
        0
    );
    fs::remove_dir_all(root).expect("remove test store");
}

#[test]
fn recovery_lookup_leases_the_published_successor() {
    let root =
        std::env::temp_dir().join(format!("leone-session-successor-lookup-{}", Uuid::new_v4()));
    let (store, _, _) = SessionStore::open(root.clone(), 8).expect("new store");
    let empty = GenerationSession::<CpuBackend>::new().checkpoint();
    store
        .persist("session", MODEL, empty, 1)
        .expect("persist predecessor");
    let lease = store
        .lease_reference("session")
        .expect("lease predecessor")
        .expect("persisted predecessor");
    let published = store
        .persist("session", MODEL, populated_cpu_checkpoint(), 2)
        .expect("publish successor");
    let mut lease = Some(lease);
    store
        .retain_recovery_lease("session", &mut lease)
        .expect("retain predecessor recovery lease");

    let mut successor_lease = store
        .lease_reference("session")
        .expect("resolve recovery lease")
        .expect("lease successor");
    let successor_reference = read_session_reference(successor_lease.active_path(), "session")
        .expect("read successor reference");
    assert_eq!(successor_reference.blob_sha256, published.blob_sha256);
    successor_lease.restore().expect("restore successor");
    drop(successor_lease);
    drop(store);
    fs::remove_dir_all(root).expect("remove test store");
}

#[test]
fn superseded_cleanup_failure_preserves_the_published_successor() {
    let root = std::env::temp_dir().join(format!(
        "leone-session-successor-cleanup-{}",
        Uuid::new_v4()
    ));
    let (store, _, _) = SessionStore::open(root.clone(), 8).expect("new store");
    let empty = GenerationSession::<CpuBackend>::new().checkpoint();
    store
        .persist("session", MODEL, empty, 1)
        .expect("persist predecessor");
    let mut lease = store
        .lease_reference("session")
        .expect("lease predecessor")
        .expect("persisted predecessor");
    let successor = populated_cpu_checkpoint();
    let expected_tokens = successor.evaluated_tokens().to_vec();
    let published = store
        .persist("session", MODEL, successor, 2)
        .expect("publish successor");
    let failed_path = lease.quarantine.superseded.clone();
    let fail_cleanup = |path: &Path| {
        if path == failed_path {
            Err(io::Error::other("injected superseded cleanup failure"))
        } else {
            fs::remove_file(path)
        }
    };
    assert!(lease.retire_with_remove(&fail_cleanup).is_err());
    assert_eq!(lease.state, SessionReferenceLeaseState::Superseded);

    drop(lease);
    drop(store);
    let (reopened_store, reopened, _) =
        SessionStore::open(root.clone(), 8).expect("recover successor");
    let recovered = reopened
        .iter()
        .find(|archive| archive.session_id == "session")
        .expect("recovered successor");
    assert_eq!(recovered.archive.blob_sha256, published.blob_sha256);
    let archive = reopened_store
        .load_archive("session", &recovered.archive, None, MODEL)
        .expect("load recovered successor");
    assert_eq!(
        archive
            .checkpoint()
            .expect("successor checkpoint")
            .evaluated_tokens(),
        expected_tokens
    );
    fs::remove_dir_all(root).expect("remove test store");
}

#[test]
fn discard_cleanup_failure_never_restores_the_identity() {
    let root = std::env::temp_dir().join(format!("leone-session-discard-{}", Uuid::new_v4()));
    let (store, _, _) = SessionStore::open(root.clone(), 8).expect("new store");
    let empty = GenerationSession::<CpuBackend>::new().checkpoint();
    store
        .persist("session", MODEL, empty, 1)
        .expect("persist session");
    let mut lease = store
        .lease_reference("session")
        .expect("lease session")
        .expect("persisted session");
    let failed_path = lease.quarantine.discard.clone();
    let fail_cleanup = |path: &Path| {
        if path == failed_path {
            Err(io::Error::other("injected discard cleanup failure"))
        } else {
            fs::remove_file(path)
        }
    };
    assert!(lease.discard_with_remove(&fail_cleanup).is_err());
    assert_eq!(lease.state, SessionReferenceLeaseState::Discard);
    assert!(!lease.namespace_sync_pending);

    let key = sha256_bytes(b"session");
    let stale = root
        .join("quarantine")
        .join(format!("{key}-{}.restore.json", Uuid::new_v4().simple()));
    fs::write(&stale, b"invalid stale restore").expect("write stale restore");
    sync_directory(&root.join("quarantine")).expect("sync stale restore");

    drop(lease);
    drop(store);
    let (_, reopened, _) = SessionStore::open(root.clone(), 8).expect("recover discard");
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
fn restored_lease_retries_pending_directory_syncs() {
    let root = std::env::temp_dir().join(format!("leone-session-sync-retry-{}", Uuid::new_v4()));
    let (store, _, _) = SessionStore::open(root.clone(), 8).expect("new store");
    let empty = GenerationSession::<CpuBackend>::new().checkpoint();
    store
        .persist("session", MODEL, empty, 1)
        .expect("persist session");
    let mut lease = store
        .lease_reference("session")
        .expect("lease session")
        .expect("persisted session");
    let failed_calls = std::cell::Cell::new(0);
    let fail_first_sync = |_path: &Path| {
        failed_calls.set(failed_calls.get() + 1);
        Err(io::Error::other("injected restore sync failure"))
    };
    assert!(lease.restore_with_sync(&fail_first_sync).is_err());
    assert_eq!(lease.state, SessionReferenceLeaseState::Active);
    assert!(lease.namespace_sync_pending);

    let retry_calls = std::cell::Cell::new(0);
    let retry_sync = |_path: &Path| {
        retry_calls.set(retry_calls.get() + 1);
        Ok(())
    };
    lease
        .restore_with_sync(&retry_sync)
        .expect("retry namespace sync");
    assert_eq!(retry_calls.get(), 2);
    assert!(!lease.namespace_sync_pending);
    drop(lease);
    drop(store);
    fs::remove_dir_all(root).expect("remove test store");
}

#[test]
fn wake_restore_retries_published_successor_cleanup() {
    let root = std::env::temp_dir().join(format!(
        "leone-session-successor-restore-{}",
        Uuid::new_v4()
    ));
    let (store, _, _) = SessionStore::open(root.clone(), 8).expect("new store");
    let empty = GenerationSession::<CpuBackend>::new().checkpoint();
    store
        .persist("session", MODEL, empty, 1)
        .expect("persist predecessor");
    let mut reference_lease = store.lease_reference("session").expect("lease predecessor");
    let published = store
        .persist("session", MODEL, populated_cpu_checkpoint(), 2)
        .expect("publish successor");

    let sync_calls = std::cell::Cell::new(0);
    let fail_sync = |_directory: &Path| {
        sync_calls.set(sync_calls.get() + 1);
        Err(io::Error::other("injected successor cleanup sync failure"))
    };
    assert!(reference_lease
        .as_mut()
        .expect("predecessor lease")
        .restore_with_sync(&fail_sync)
        .is_err());
    assert_eq!(sync_calls.get(), 1);
    assert_eq!(
        reference_lease
            .as_ref()
            .expect("retained predecessor lease")
            .state,
        SessionReferenceLeaseState::Superseded
    );
    restore_hibernation_reference(&mut reference_lease)
        .expect("retry successor cleanup through wake restoration");
    assert!(reference_lease.is_none());
    let current = store
        .load_metadata("session")
        .expect("load current reference")
        .expect("published successor");
    assert_eq!(current.blob_sha256, published.blob_sha256);
    assert_eq!(
        fs::read_dir(root.join("quarantine"))
            .expect("quarantine directory")
            .count(),
        0
    );
    fs::remove_dir_all(root).expect("remove test store");
}

#[test]
fn failed_successor_publication_invalidates_predecessor_metadata() {
    let (root, mut server) = persisted_cpu_server_default("session-successor-cache");
    let predecessor = server
        .persisted_metadata("session")
        .expect("load predecessor metadata")
        .expect("cached predecessor")
        .blob_sha256;
    resident_cpu_source(&mut server, "session", cpu_options(1));
    let mut stored = server.sessions.remove("session").expect("resident session");
    stored.reference_lease = server
        .lease_session_reference("session")
        .expect("lease predecessor reference");
    let expected_tokens = stored.generation.evaluated_tokens().to_vec();
    let sync_calls = std::cell::Cell::new(0);
    let fail_reference_sync = |_directory: &Path| {
        sync_calls.set(sync_calls.get() + 1);
        Err(io::Error::other("injected reference sync failure"))
    };
    server
        .session_store
        .as_ref()
        .expect("session store")
        .persist_with_reference_sync(
            "session",
            MODEL,
            stored.generation.checkpoint(),
            2,
            &fail_reference_sync,
        )
        .expect_err("fail after publishing successor reference");
    assert_eq!(sync_calls.get(), 1);
    let successor = server
        .session_store
        .as_ref()
        .expect("session store")
        .load_metadata("session")
        .expect("load successor metadata")
        .expect("published successor");
    assert_ne!(successor.blob_sha256, predecessor);

    let cleanup_sync_calls = std::cell::Cell::new(0);
    let fail_cleanup_sync = |_directory: &Path| {
        cleanup_sync_calls.set(cleanup_sync_calls.get() + 1);
        Err(io::Error::other("injected successor cleanup sync failure"))
    };
    server
        .retain_failed_session_with_sync("session".to_owned(), stored, &fail_cleanup_sync)
        .expect_err("retain owner after successor cleanup failure");
    assert_eq!(cleanup_sync_calls.get(), 1);
    assert!(!server.persisted.contains_key("session"));
    let stored = server
        .sessions
        .remove("session")
        .expect("retained session after cleanup failure");
    assert!(stored
        .reference_lease
        .as_ref()
        .is_some_and(|lease| { lease.state == SessionReferenceLeaseState::Superseded }));
    server
        .retain_failed_session("session".to_owned(), stored)
        .expect("retry successor cleanup");
    drop(server.sessions.remove("session").expect("retained session"));
    let metadata = server
        .persisted_metadata("session")
        .expect("reload successor metadata")
        .expect("successor metadata");
    assert_eq!(metadata.blob_sha256, successor.blob_sha256);
    let mut restored = server
        .restore_persisted_continuation("session", metadata, server.context_limit)
        .expect("restore published successor");
    assert!(!restored.generation.is_empty());
    restore_hibernation_reference(&mut restored.reference_lease)
        .expect("restore successor reference");
    drop(restored);
    drop(server);

    let (reopened_store, reopened, _) = SessionStore::open(root.clone(), 8).expect("restart store");
    let metadata = reopened
        .iter()
        .find(|archive| archive.session_id == "session")
        .expect("restarted successor");
    let archive = reopened_store
        .load_archive("session", &metadata.archive, None, MODEL)
        .expect("load restarted successor");
    assert_eq!(
        archive
            .checkpoint()
            .expect("successor checkpoint")
            .evaluated_tokens(),
        expected_tokens
    );
    fs::remove_dir_all(root).expect("remove test store");
}

#[test]
fn hibernation_restore_uses_the_session_host_context() {
    let root =
        std::env::temp_dir().join(format!("leone-session-restore-context-{}", Uuid::new_v4()));
    let fixture = cpu_fixture();
    let mut server = cpu_server(fixture.path());
    let host = server.memory.host.clone();
    let (store, persisted, clock) = SessionStore::open_with_archive_limit_and_host(
        root.clone(),
        8,
        DEFAULT_SESSION_ARCHIVE_BYTES,
        host.clone(),
    )
    .expect("new store");
    store
        .persist(
            "session",
            MODEL,
            GenerationSession::<CpuBackend>::new().checkpoint(),
            1,
        )
        .expect("persist session");
    server.session_store = Some(store);
    install_test_archives(&mut server, persisted);
    server.clock = clock;
    resident_cpu_source(&mut server, "session", cpu_options(1));
    let mut stored = server.sessions.remove("session").expect("resident session");
    stored.reference_lease = server
        .lease_session_reference("session")
        .expect("lease predecessor reference");
    server
        .session_store
        .as_ref()
        .expect("session store")
        .persist_with_reference_sync(
            "session",
            MODEL,
            stored.generation.checkpoint(),
            2,
            &sync_directory,
        )
        .expect("publish successor reference");
    drop(stored.metadata_allocation.take());

    let ledger = server.memory.session_memory.clone();
    let policy = SchedulerPolicy {
        max_active_requests: 1,
        max_queued_requests: 1,
        max_batch_requests: 1,
        max_reserved_kv_bytes: u64::MAX,
        kv_bytes_per_token: 1,
        session_state_bytes: 0,
        request_memory: Default::default(),
        kv_page_tokens: 1,
        max_prompt_tokens: 1,
        max_output_tokens: 1,
        service_quantum_tokens: 1,
        prefill_chunk_tokens: 1,
        urgent_window_ns: 1,
        max_prefix_credit_tokens: 1,
    };
    let mut scheduler =
        leone::scheduler::ContinuousScheduler::new(policy).expect("scheduler policy");
    scheduler
        .bind_memory_ledger(ledger.clone())
        .expect("bind session memory ledger");
    scheduler
        .admit(
            RequestSpec {
                memory_plan: None,
                decode_width: std::num::NonZeroU32::MIN,
                id: RequestId(1),
                arrival_ns: 0,
                prompt_tokens: 1,
                prefix_reused_tokens: 0,
                session_state_copies: NonZeroU64::MIN,
                max_output_tokens: 1,
                priority: 1,
                deadline_ns: None,
            },
            0,
        )
        .expect("admit session");
    let reservation = ledger
        .reservation(RequestId(1))
        .expect("session reservation");
    let previous_context = server
        .memory
        .host
        .replace_allocation_context(reservation.allocation_context());
    let before_host = host.snapshot();
    server
        .retain_failed_session_with_sync("session".to_owned(), stored, &sync_directory)
        .expect("restore predecessor reference");
    let after_host = host.snapshot();
    assert!(after_host.peak_live_bytes > before_host.live_bytes);
    assert!(ledger.peak_bytes() >= after_host.peak_live_bytes - before_host.live_bytes);
    let retained_charge = ledger.total_bytes();
    assert!(retained_charge > 0);
    let active_context = server
        .memory
        .host
        .replace_allocation_context(previous_context);
    drop(active_context);
    drop(reservation);
    drop(scheduler);
    assert!(ledger.total_bytes() > 0);
    drop(server.sessions.remove("session").expect("retained session"));
    assert_eq!(ledger.total_bytes(), 0);
    fs::remove_dir_all(root).expect("remove test store");
}

#[test]
fn successor_without_its_blob_does_not_replace_recovery_evidence() {
    let root =
        std::env::temp_dir().join(format!("leone-session-successor-blob-{}", Uuid::new_v4()));
    let (store, _, _) = SessionStore::open(root.clone(), 8).expect("new store");
    store
        .persist(
            "session",
            MODEL,
            GenerationSession::<CpuBackend>::new().checkpoint(),
            1,
        )
        .expect("persist predecessor");
    let mut lease = store
        .lease_reference("session")
        .expect("lease predecessor")
        .expect("persisted predecessor");
    write_session_reference(&store, "session", &"0".repeat(64), 2)
        .expect("publish malformed successor");

    assert!(lease.restore().is_err());
    assert!(lease.quarantine.restore.exists());
    assert!(store.reference_path("session").exists());
    drop(lease);
    drop(store);
    assert!(SessionStore::open(root.clone(), 8).is_err());
    assert_eq!(
        fs::read_dir(root.join("quarantine"))
            .expect("quarantine directory")
            .count(),
        1
    );
    fs::remove_dir_all(root).expect("remove test store");
}

#[test]
fn failed_discard_intent_blocks_in_process_restore() {
    let root =
        std::env::temp_dir().join(format!("leone-session-discard-intent-{}", Uuid::new_v4()));
    let (store, _, _) = SessionStore::open(root.clone(), 8).expect("new store");
    let empty = GenerationSession::<CpuBackend>::new().checkpoint();
    store
        .persist("session", MODEL, empty, 1)
        .expect("persist session");
    let mut lease = store
        .lease_reference("session")
        .expect("lease session")
        .expect("persisted session");
    let blocked_path = lease.quarantine.discard.clone();
    fs::create_dir(&blocked_path).expect("block discard rename");
    assert!(lease.discard().is_err());
    assert!(lease.discard_requested);
    assert_eq!(lease.state, SessionReferenceLeaseState::Restore);
    let mut lease = Some(lease);
    store
        .retain_recovery_lease("session", &mut lease)
        .expect("retain pending discard lease");

    assert!(store.has_reference("session").is_err());
    assert!(store.lease_reference("session").is_err());
    fs::remove_dir(blocked_path).expect("unblock discard rename");
    assert!(store
        .lease_reference("session")
        .expect("finish pending discard")
        .is_none());
    fs::remove_dir_all(root).expect("remove test store");
}

#[test]
fn recovery_requarantines_an_active_reference_after_sync_failure() {
    let root =
        std::env::temp_dir().join(format!("leone-session-active-recovery-{}", Uuid::new_v4()));
    let (store, _, _) = SessionStore::open(root.clone(), 8).expect("new store");
    store
        .persist(
            "session",
            MODEL,
            GenerationSession::<CpuBackend>::new().checkpoint(),
            1,
        )
        .expect("persist session");
    let fail_sync = |_directory: &Path| Err(io::Error::other("injected sync failure"));
    assert!(store
        .lease_reference_with_sync("session", &fail_sync)
        .is_err());

    let retry_calls = std::cell::Cell::new(0);
    let retry_sync = |_directory: &Path| {
        retry_calls.set(retry_calls.get() + 1);
        Ok(())
    };
    let mut lease = store
        .lease_reference_with_sync("session", &retry_sync)
        .expect("retry active recovery")
        .expect("recovered reference");
    assert_eq!(retry_calls.get(), 4);
    assert_eq!(lease.state, SessionReferenceLeaseState::Restore);
    assert!(!lease.namespace_sync_pending);
    assert!(!store.reference_path("session").exists());
    assert!(lease.quarantine.restore.exists());
    lease.restore().expect("restore recovered reference");
    fs::remove_dir_all(root).expect("remove test store");
}

#[test]
fn metadata_lookup_reads_a_recovery_owned_reference() {
    let root = std::env::temp_dir().join(format!(
        "leone-session-recovery-metadata-{}",
        Uuid::new_v4()
    ));
    let (store, _, _) = SessionStore::open(root.clone(), 8).expect("new store");
    let persisted = store
        .persist(
            "session",
            MODEL,
            GenerationSession::<CpuBackend>::new().checkpoint(),
            7,
        )
        .expect("persist session");
    let lease = store
        .lease_reference("session")
        .expect("lease session")
        .expect("persisted reference");
    let mut lease = Some(lease);
    store
        .retain_recovery_lease("session", &mut lease)
        .expect("retain recovery lease");

    let metadata = store
        .load_metadata("session")
        .expect("load recovery metadata")
        .expect("recovery metadata");
    assert_eq!(metadata.blob_sha256, persisted.blob_sha256);
    assert_eq!(metadata.last_used, 7);
    assert!(!store.reference_path("session").exists());
    let mut recovered = store
        .lease_reference("session")
        .expect("lease retained recovery reference")
        .expect("retained recovery reference");
    recovered.restore().expect("restore retained reference");
    fs::remove_dir_all(root).expect("remove test store");
}
