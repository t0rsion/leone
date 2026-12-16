use super::*;

#[test]
fn post_rename_sync_failure_retains_a_recoverable_reference_lease() {
    let root = std::env::temp_dir().join(format!("leone-session-recovery-{}", Uuid::new_v4()));
    let (store, _, _) = SessionStore::open(root.clone(), 8).expect("new store");
    let checkpoint = GenerationSession::<CpuBackend>::new().checkpoint();
    store
        .persist("recover", MODEL, checkpoint, 1)
        .expect("persist session");
    let refs = root.join("refs");
    let removed = std::cell::Cell::new(false);
    let fail_sync = |path: &Path| {
        if path == refs && !removed.replace(true) {
            fs::remove_dir_all(&refs).expect("remove refs directory");
        }
        Err(io::Error::other("injected directory sync failure"))
    };
    assert!(store
        .lease_reference_with_sync("recover", &fail_sync)
        .is_err());
    fs::create_dir_all(&refs).expect("recreate refs directory");
    let mut lease = store
        .lease_reference("recover")
        .expect("recovery lookup")
        .expect("retained recovery lease");
    assert_eq!(lease.state, SessionReferenceLeaseState::Restore);
    lease.restore().expect("restore recovered reference");
    assert!(regular_reference_exists(&store.reference_path("recover")).expect("reference check"));
    fs::remove_dir_all(root).expect("remove test store");
}

#[test]
fn reference_recovery_capacity_blocks_a_second_lease() {
    let root = std::env::temp_dir().join(format!("leone-session-recovery-cap-{}", Uuid::new_v4()));
    let (store, _, _) = SessionStore::open(root.clone(), 1).expect("new store");
    let checkpoint = GenerationSession::<CpuBackend>::new().checkpoint();
    store
        .persist("left", MODEL, checkpoint.clone(), 1)
        .expect("left session");
    store
        .persist("right", MODEL, checkpoint, 2)
        .expect("right session");
    let mut left = store
        .lease_reference("left")
        .expect("left lease")
        .expect("left reference");
    assert!(store.lease_reference("right").is_err());
    assert!(regular_reference_exists(&store.reference_path("right")).expect("right reference"));
    left.restore().expect("restore left");
    drop(left);
    let mut right = store
        .lease_reference("right")
        .expect("right lease")
        .expect("right reference");
    right.restore().expect("restore right");
    fs::remove_dir_all(root).expect("remove test store");
}

#[test]
fn batch_lookup_failure_retains_the_task_held_reference() {
    let (root, server) = persisted_cpu_server("session-batch-lookup", 8);
    let reference = server
        .session_store
        .as_ref()
        .expect("session store")
        .reference_path("session");
    let (transport, client, incoming) = test_server_incoming();
    let mut task = test_chat_task(incoming, false, "session");
    task.stored.reference_lease = server
        .lease_session_reference("session")
        .expect("lease task reference");
    let trace = ServiceTraceRecorder::new(
        &server.runtime,
        MetricsMemoryTopology::BackendChildFallback,
        None,
    );
    let mut executor = ServerExecutor {
        audits: audits::AuditQueue::default(),
        server,
        tasks: BTreeMap::from([(RequestId(1), task)]),
        terminal_outputs: VecDeque::new(),
        trace,
    };
    let dispatch = |request_id| Dispatch {
        request_id: RequestId(request_id),
        token_budget: 1,
        dispatch_ns: 0,
        kind: DispatchKind::Decode,
    };

    let error = executor
        .execute_batch(&[dispatch(1), dispatch(2)])
        .expect_err("reject unknown batch request");
    assert_eq!(error.to_string(), "unknown request 2");
    let mut task = executor
        .tasks
        .remove(&RequestId(1))
        .expect("restore prior batch task");
    let mut lease = task
        .stored
        .reference_lease
        .take()
        .expect("retain task reference lease");
    lease.restore().expect("restore task reference");
    assert!(regular_reference_exists(&reference).expect("active reference"));
    assert_eq!(
        fs::read_dir(root.join("quarantine"))
            .expect("quarantine directory")
            .count(),
        0
    );

    drop(lease);
    drop(task);
    drop(client);
    drop(transport);
    drop(executor);
    fs::remove_dir_all(root).expect("remove test store");
}

#[test]
fn session_store_error_returns_a_private_server_error() {
    let (root, mut server) = persisted_cpu_server("session-private-error", 8);
    let reference = server
        .session_store
        .as_ref()
        .expect("session store")
        .reference_path("session");
    let mut value: Value =
        serde_json::from_slice(&fs::read(&reference).expect("read persisted session reference"))
            .expect("parse persisted session reference");
    value["schema_version"] = json!(u32::MAX);
    fs::write(
        &reference,
        serde_json::to_vec(&value).expect("encode corrupt reference"),
    )
    .expect("write corrupt reference");
    let (transport, mut client, incoming) = test_server_incoming();
    let mut pending = test_pending_chat(incoming, "session");

    let error = match lease_pending_chat(&mut server, &mut pending) {
        Ok(_) => panic!("corrupt persisted session was accepted"),
        Err(error) => error,
    };
    assert_eq!(error.to_string(), SESSION_PREPARATION_ERROR);
    drop(pending);
    let response = read_test_response(&mut client);
    assert!(response.starts_with("HTTP/1.1 500 Error\r\n"));
    assert!(response.contains("\"type\":\"server_error\""));
    assert!(response.contains(SESSION_PREPARATION_ERROR));
    assert!(!response.contains(&root.display().to_string()));
    assert!(!response.contains("unsupported session reference schema"));

    drop(transport);
    drop(server);
    fs::remove_dir_all(root).expect("remove test store");
}

#[test]
fn session_recovery_capacity_returns_a_typed_overload() {
    let (root, mut server) = persisted_cpu_server("session-capacity-error", 1);
    let held = {
        let store = server.session_store.as_ref().expect("session store");
        store
            .persist(
                "held",
                MODEL,
                GenerationSession::<CpuBackend>::new().checkpoint(),
                2,
            )
            .expect("persist held session");
        store
            .lease_reference("held")
            .expect("lease held reference")
            .expect("held reference")
    };
    let (transport, mut client, incoming) = test_server_incoming();
    let mut pending = test_pending_chat(incoming, "session");

    let error = match lease_pending_chat(&mut server, &mut pending) {
        Ok(_) => panic!("exhausted recovery capacity was accepted"),
        Err(error) => error,
    };
    assert_eq!(error.to_string(), SESSION_PREPARATION_ERROR);
    drop(pending);
    let response = read_test_response(&mut client);
    assert!(response.starts_with("HTTP/1.1 429 Error\r\n"));
    assert!(response.contains("\"type\":\"server_overloaded\""));
    assert!(response.contains("\"code\":\"session-capacity\""));
    assert!(!response.contains("session reference recovery capacity is full"));

    drop(transport);
    drop(held);
    drop(server);
    fs::remove_dir_all(root).expect("remove test store");
}

#[test]
fn session_recovery_memory_returns_a_typed_overload() {
    let root =
        std::env::temp_dir().join(format!("leone-session-memory-capacity-{}", Uuid::new_v4()));
    let fixture = cpu_fixture();
    let mut server = cpu_server(fixture.path());
    let (store, _, clock) = SessionStore::open_with_archive_limit_and_host(
        root.clone(),
        1,
        DEFAULT_SESSION_ARCHIVE_BYTES,
        server.memory.host.clone(),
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
    server.clock = clock;
    let host_capacity = fill_host_budget(&server);
    let (transport, mut client, incoming) = test_server_incoming();
    let mut pending = test_pending_chat(incoming, "session");

    let error = match lease_pending_chat(&mut server, &mut pending) {
        Ok(_) => panic!("exhausted session memory was accepted"),
        Err(error) => error,
    };
    assert_eq!(error.to_string(), SESSION_PREPARATION_ERROR);
    drop(pending);
    let response = read_test_response(&mut client);
    assert!(response.starts_with("HTTP/1.1 429 Error\r\n"));
    assert!(response.contains("\"type\":\"server_overloaded\""));
    assert!(response.contains("\"code\":\"session-capacity\""));
    assert!(!response.contains("allocation of"));

    drop(transport);
    drop(host_capacity);
    drop(server);
    fs::remove_dir_all(root).expect("remove test store");
}

#[test]
fn recovery_table_bound_covers_growth_thresholds() {
    let entry = u64::try_from(std::mem::size_of::<(String, SessionReferenceLease)>())
        .expect("recovery table entry size");
    let cases = [1_usize, 4, 8, 15, 29];
    assert_eq!(recovery_table_bound(0).expect("empty table bound"), 0);
    for limit in cases {
        let expected = u64::try_from(limit)
            .expect("recovery table limit")
            .checked_mul(entry)
            .and_then(|bytes| bytes.checked_add(64))
            .expect("recovery table bound");
        assert_eq!(
            recovery_table_bound(limit).expect("recovery table bound"),
            expected
        );

        let table = RecoveryTable::with_capacity(limit).expect("reserve recovery table");
        assert_eq!(table.capacity(), limit);
    }
}

#[test]
fn bounded_table_full_insert_returns_the_unstored_entry() {
    let mut table = BoundedTable::with_capacity(1).expect("bounded table");
    table.insert("stored".to_owned(), 1).expect("first entry");
    let (key, value) = table
        .insert("rejected".to_owned(), 2)
        .expect_err("full table");
    assert_eq!(key, "rejected");
    assert_eq!(value, 2);
    assert_eq!(table.len(), 1);
    assert_eq!(table.capacity(), 1);
}

#[test]
fn recovery_table_capacity_stays_fixed_through_lease_churn() {
    let root = std::env::temp_dir().join(format!(
        "leone-session-recovery-table-churn-{}",
        Uuid::new_v4()
    ));
    let (store, _, _) = SessionStore::open(root.clone(), 16).expect("new store");
    let checkpoint = GenerationSession::<CpuBackend>::new().checkpoint();
    let session_ids: Vec<String> = (0..16).map(|index| format!("session-{index}")).collect();
    for (index, session_id) in session_ids.iter().enumerate() {
        store
            .persist(session_id, MODEL, checkpoint.clone(), index as u64)
            .expect("persist session");
    }
    for session_id in &session_ids {
        let lease = store
            .lease_reference(session_id)
            .expect("lease session")
            .expect("session reference");
        let mut lease = Some(lease);
        store
            .retain_recovery_lease(session_id, &mut lease)
            .expect("retain recovery lease");
    }
    let initial_capacity = store
        .recovery
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .capacity();
    for index in 0..128 {
        let session_id = &session_ids[index % session_ids.len()];
        let lease = store
            .take_recovery_lease(session_id)
            .expect("take recovery lease");
        let mut lease = Some(lease);
        store
            .retain_recovery_lease(session_id, &mut lease)
            .expect("retain churned recovery lease");
    }
    let final_capacity = store
        .recovery
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .capacity();
    assert_eq!(final_capacity, initial_capacity);
    drop(store);
    fs::remove_dir_all(root).expect("remove recovery table root");
}

#[test]
fn persisted_cache_tables_hold_their_capacity_charge() {
    let cases = [1_usize, 3, 8, 15];
    for limit in cases {
        let memory = test_server_memory();
        let tables = allocate_persisted_cache_tables(&memory, limit)
            .expect("allocate persisted cache tables");
        assert_eq!(tables.entries.capacity(), limit);
        assert_eq!(
            memory.host.snapshot().live_bytes,
            persisted_cache_table_bound(limit).expect("persisted table bound")
        );
        drop(tables);
        assert_eq!(memory.host.snapshot().live_bytes, 0);
    }
}

#[test]
fn reference_recovery_lease_charges_host_bytes() {
    let root =
        std::env::temp_dir().join(format!("leone-session-recovery-bytes-{}", Uuid::new_v4()));
    let lease_bytes = recovery_lease_bound_for_root(&root).expect("recovery lease bound");
    let table_bytes = recovery_table_bound(8).expect("recovery table bound");
    let host_limit = table_bytes
        .checked_add(lease_bytes)
        .expect("recovery host limit");
    let host = HostMemoryLedger::new(NonZeroU64::new(host_limit).expect("recovery host limit"));
    let (store, _, _) = SessionStore::open_with_archive_limit_and_host(
        root.clone(),
        8,
        DEFAULT_SESSION_ARCHIVE_BYTES,
        host.clone(),
    )
    .expect("new store");
    let checkpoint = GenerationSession::<CpuBackend>::new().checkpoint();
    store
        .persist("left", MODEL, checkpoint.clone(), 1)
        .expect("left session");
    store
        .persist("right", MODEL, checkpoint, 2)
        .expect("right session");
    let left = store
        .lease_reference("left")
        .expect("left lease")
        .expect("left reference");
    assert!(host.snapshot().live_bytes >= table_bytes + lease_bytes);
    assert!(store.lease_reference("right").is_err());
    drop(left);
    assert_eq!(host.snapshot().live_bytes, table_bytes);
    drop(store);
    assert_eq!(host.snapshot().live_bytes, 0);
    fs::remove_dir_all(root).expect("remove test store");
}

#[test]
fn bounded_reference_read_charges_and_releases_host_bytes() {
    let root = std::env::temp_dir().join(format!("leone-session-read-{}", Uuid::new_v4()));
    let table_bytes = recovery_table_bound(8).expect("recovery table bound");
    let archive = StoredArchive {
        blob_sha256: sha256_bytes(b"reference metadata"),
        last_used: 1,
    };
    let metadata_bytes =
        stored_archive_metadata_bound("reference", &archive).expect("archive metadata bound");
    let host_limit = table_bytes
        .checked_add(MAX_SESSION_REFERENCE_BYTES)
        .and_then(|bytes| bytes.checked_add(SESSION_REFERENCE_PARSE_BYTES))
        .and_then(|bytes| bytes.checked_add(metadata_bytes))
        .expect("reference read host limit");
    let host =
        HostMemoryLedger::new(NonZeroU64::new(host_limit).expect("reference read host limit"));
    let (store, _, _) = SessionStore::open_with_archive_limit_and_host(
        root.clone(),
        8,
        DEFAULT_SESSION_ARCHIVE_BYTES,
        host.clone(),
    )
    .expect("new store");
    store
        .persist(
            "reference",
            MODEL,
            GenerationSession::<CpuBackend>::new().checkpoint(),
            1,
        )
        .expect("persist reference");
    store
        .load_metadata("reference")
        .expect("load reference")
        .expect("reference metadata");
    let accounting = host.snapshot();
    assert_eq!(accounting.live_bytes, table_bytes);
    assert!(
        accounting.peak_live_bytes
            >= table_bytes + MAX_SESSION_REFERENCE_BYTES + SESSION_REFERENCE_PARSE_BYTES
    );
    drop(store);
    assert_eq!(host.snapshot().live_bytes, 0);
    fs::remove_dir_all(root).expect("remove test store");
}

#[test]
fn open_refuses_a_store_written_with_the_earlier_archive_format() {
    let root = std::env::temp_dir().join(format!("leone-session-v1-{}", Uuid::new_v4()));
    fs::create_dir_all(root.join("blobs")).expect("blob directory");
    fs::create_dir_all(root.join("refs")).expect("reference directory");
    let blob = format!(
        r#"{{"schema_version":1,"model_sha256":"{MODEL}","evaluated_tokens":[1,2],"prefill_boundary":2,"mirostat":null}}"#
    );
    let blob_sha256 = sha256_bytes(blob.as_bytes());
    let blob_path = root.join("blobs").join(format!("{blob_sha256}.json"));
    fs::write(&blob_path, &blob).expect("v1 blob");
    let reference = format!(
        r#"{{"schema_version":1,"session_id":"old","blob_sha256":"{blob_sha256}","last_used":1}}"#
    );
    let reference_path = root
        .join("refs")
        .join(format!("{}.json", sha256_bytes(b"old")));
    fs::write(&reference_path, &reference).expect("v1 reference");

    let error = SessionStore::open(root.clone(), 4).expect_err("v1 store");
    let format = error
        .downcast_ref::<io::Error>()
        .and_then(io::Error::get_ref)
        .and_then(|inner| inner.downcast_ref::<SessionStoreFormat>())
        .expect("typed format refusal");
    assert_eq!(
        (format.store.as_path(), format.found, format.expected),
        (root.as_path(), 1, 2)
    );
    assert_eq!(
        error.to_string(),
        format!(
            "session store {} uses format 1, and this build reads format 2: the session archive \
             format changed. Move the store aside to start an empty one",
            root.display()
        )
    );
    assert_eq!(fs::read_to_string(&blob_path).expect("blob kept"), blob);
    assert_eq!(
        fs::read_to_string(&reference_path).expect("reference kept"),
        reference
    );
    fs::remove_dir_all(root).expect("remove v1 store");
}

#[test]
fn reference_parse_reserves_its_peak_before_deserialization() {
    let root = std::env::temp_dir().join(format!("leone-session-parse-{}", Uuid::new_v4()));
    fs::create_dir_all(&root).expect("reference parse root");
    let session_id = "parse";
    let path = root.join(format!("{}.json", sha256_bytes(session_id.as_bytes())));
    let mut reference = SessionReference {
        schema_version: SessionStore::REFERENCE_SCHEMA_VERSION,
        session_id: String::new(),
        blob_sha256: sha256_bytes(b"parse"),
        last_used: 1,
    };
    let fixed_json = serde_json::to_vec(&reference).expect("reference JSON");
    let oversized_id_bytes = usize::try_from(MAX_SESSION_REFERENCE_BYTES)
        .expect("reference size")
        .checked_sub(fixed_json.len())
        .and_then(|bytes| bytes.checked_sub(1))
        .expect("near-limit session ID");
    reference.session_id = "x".repeat(oversized_id_bytes);
    let oversized = serde_json::to_vec(&reference).expect("oversized reference JSON");
    assert_eq!(
        oversized.len(),
        usize::try_from(MAX_SESSION_REFERENCE_BYTES).expect("reference size") - 1
    );
    fs::write(&path, oversized).expect("write oversized reference");

    let insufficient = MAX_SESSION_REFERENCE_BYTES
        .checked_add(SESSION_REFERENCE_PARSE_BYTES)
        .and_then(|bytes| bytes.checked_sub(1))
        .expect("insufficient parse budget");
    let host = HostMemoryLedger::new(NonZeroU64::new(insufficient).expect("parse budget"));
    let error = read_stored_session_reference_charged(&path, &host)
        .expect_err("reject missing parse reservation");
    assert!(io_session_capacity_error(&error));
    assert_eq!(host.snapshot().live_bytes, 0);

    let exact = insufficient.checked_add(1).expect("exact parse budget");
    let host = HostMemoryLedger::new(NonZeroU64::new(exact).expect("parse budget"));
    let error = read_stored_session_reference_charged(&path, &host)
        .expect_err("reject oversized session ID");
    assert!(error.to_string().contains(&format!(
        "stored session_id exceeds the {MAX_SESSION_ID_BYTES}-byte limit"
    )));
    assert_eq!(host.snapshot().live_bytes, 0);
    assert!(host.snapshot().peak_live_bytes >= exact);

    reference.session_id = session_id.to_owned();
    fs::write(
        &path,
        serde_json::to_vec(&reference).expect("reference JSON"),
    )
    .expect("write reference");
    let loaded = read_stored_session_reference_charged(&path, &host).expect("parse reference");
    assert_eq!(host.snapshot().live_bytes, SESSION_REFERENCE_PARSE_BYTES);
    drop(loaded);
    assert_eq!(host.snapshot().live_bytes, 0);
    fs::remove_dir_all(root).expect("remove reference parse root");
}

#[test]
fn existing_blob_verification_charges_its_read_buffer() {
    let root = std::env::temp_dir().join(format!("leone-session-blob-{}", Uuid::new_v4()));
    fs::create_dir_all(&root).expect("blob test root");
    let blob = br#"{"schema_version":1}"#;
    let host = HostMemoryLedger::new(NonZeroU64::new(blob.len() as u64).expect("blob length"));
    let path = root.join("blob.json");
    write_session_blob(&path, blob, &host).expect("write blob");
    write_session_blob(&path, blob, &host).expect("verify blob");
    let accounting = host.snapshot();
    assert_eq!(accounting.live_bytes, 0);
    assert!(accounting.peak_live_bytes >= blob.len() as u64);
    fs::remove_dir_all(root).expect("remove blob test root");
}

#[test]
fn startup_archive_metadata_has_a_host_lease() {
    let root =
        std::env::temp_dir().join(format!("leone-session-startup-memory-{}", Uuid::new_v4()));
    let (store, _, _) = SessionStore::open(root.clone(), 8).expect("new store");
    let stored = store
        .persist(
            "startup",
            MODEL,
            GenerationSession::<CpuBackend>::new().checkpoint(),
            1,
        )
        .expect("persist startup archive");
    drop(store);

    let transition = startup_archive_transition_bound(1).expect("startup transition bound");
    let metadata_bytes =
        stored_archive_metadata_bound("startup", &stored).expect("startup archive metadata bound");
    let table_bytes = recovery_table_bound(8).expect("recovery table bound");
    let host_limit = MAX_SESSION_REFERENCE_BYTES
        .checked_add(table_bytes)
        .and_then(|bytes| bytes.checked_add(SESSION_REFERENCE_PARSE_BYTES))
        .and_then(|bytes| bytes.checked_add(transition))
        .and_then(|bytes| bytes.checked_add(metadata_bytes))
        .expect("startup host limit");
    let metadata = HostMemoryLedger::new(NonZeroU64::new(host_limit).expect("startup host limit"));
    let (store, archives, _) = SessionStore::open_with_archive_limit_and_host(
        root.clone(),
        8,
        DEFAULT_SESSION_ARCHIVE_BYTES,
        metadata.clone(),
    )
    .expect("reload startup archive");
    assert_eq!(archives.len(), 1);
    assert!(store.startup_archive_transition.is_some());
    assert!(metadata.snapshot().live_bytes >= transition + metadata_bytes);
    drop(store);
    drop(archives);
    assert_eq!(metadata.snapshot().live_bytes, 0);
    fs::remove_dir_all(root).expect("remove startup store");
}

#[test]
fn oversized_archive_is_rejected_before_parse() {
    let root = std::env::temp_dir().join(format!("leone-session-archive-limit-{}", Uuid::new_v4()));
    let (store, _, _) =
        SessionStore::open_with_archive_limit(root.clone(), 8, 1).expect("new bounded store");
    let checkpoint = GenerationSession::<CpuBackend>::new().checkpoint();
    store
        .persist("bounded", MODEL, checkpoint, 1)
        .expect("persist archive");
    let stored = store
        .load_metadata("bounded")
        .expect("archive metadata")
        .expect("stored archive");
    assert!(store.load_archive("bounded", &stored, None, MODEL).is_err());
    fs::remove_dir_all(root).expect("remove test store");
}
