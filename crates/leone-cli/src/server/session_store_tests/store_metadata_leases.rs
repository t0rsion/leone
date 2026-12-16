use super::*;

#[test]
fn resident_metadata_lease_covers_later_session_growth() {
    let fixture = cpu_fixture();
    let mut server = cpu_server(fixture.path());
    resident_cpu_source(&mut server, "source", cpu_options(1));
    let mut stored = server.sessions.remove("source").expect("source resident");
    assert!(stored.metadata_allocation.is_some());
    stored.metadata_allocation = Some(ResidentMetadataLease::single(
        server.memory.host.allocate(1).expect("small lease"),
    ));
    let prompt = [1, 2, 3, 4, 5, 6];
    server
        .runtime
        .generate_session_tokens(
            &mut stored.generation,
            &prompt,
            cpu_options(4),
            |_| Ok(()),
            || false,
        )
        .expect("grow resident session");
    let required = server
        .resident_metadata_requirement(&stored.generation, prompt.len())
        .expect("metadata requirement");
    server
        .ensure_resident_metadata(&mut stored, prompt.len())
        .expect("grow metadata lease");
    let grown = stored
        .metadata_allocation
        .as_ref()
        .expect("grown metadata lease")
        .bytes();
    assert_eq!(grown, required);
    server.sessions.insert("source".to_owned(), stored);
}

#[test]
fn cold_session_lease_uses_request_context_metadata_bound() {
    let fixture = cpu_fixture();
    let mut server = cpu_server(fixture.path());
    let prompt = [1, 2, 3];
    let options = cpu_options(1);
    let request_context = prompt.len() + options.max_tokens;
    let full_context = server
        .runtime
        .resident_metadata_bound(server.context_limit)
        .expect("full metadata bound");
    let request_bound = server
        .runtime
        .resident_metadata_bound(request_context)
        .expect("request metadata bound");
    assert!(request_bound < full_context);
    let accounting = server.memory.host.snapshot();
    let owned = accounting
        .live_bytes
        .checked_add(accounting.reserved_bytes)
        .expect("host accounting sum");
    server
        .memory
        .host
        .set_limit(NonZeroU64::new(owned + request_bound).expect("finite test limit"))
        .expect("lower host limit");
    assert!(server.memory.host.allocate(full_context).is_err());

    let plan = test_chat_plan("cold", ChatPlanSource::Continue, &prompt, options);
    let stored = server.lease_session(&plan).expect("request metadata fits");
    assert_eq!(
        stored
            .metadata_allocation
            .as_ref()
            .expect("metadata allocation")
            .bytes(),
        request_bound
    );
}

#[test]
fn persisted_archive_cache_evicts_oldest_metadata() {
    let fixture = cpu_fixture();
    let mut server = cpu_server(fixture.path());
    server.persisted_cache_limit = 3;
    let persisted_tables =
        allocate_persisted_cache_tables(&server.memory, 3).expect("three-entry persisted cache");
    server.persisted = persisted_tables.entries;
    server._persisted_table_allocation = persisted_tables.allocation;
    let archive_capacity = server.persisted.capacity();
    let before = server.memory.host.snapshot().live_bytes;
    for index in 0..5 {
        server
            .cache_persisted_archive(
                format!("session-{index}"),
                StoredArchive {
                    blob_sha256: format!("digest-{index}"),
                    last_used: index,
                },
            )
            .expect("cache persisted archive");
    }
    assert!(server.memory.host.snapshot().live_bytes > before);
    assert_eq!(server.persisted.capacity(), archive_capacity);
    assert_eq!(server.persisted.len(), 3);
    assert!(!server.persisted.contains_key("session-0"));
    assert!(!server.persisted.contains_key("session-1"));
    assert!(server.persisted.contains_key("session-2"));
    assert!(server.persisted.contains_key("session-3"));
    assert!(server.persisted.contains_key("session-4"));
}

#[test]
fn fork_admission_checks_uncached_durable_identities() {
    let root = std::env::temp_dir().join(format!("leone-session-fork-index-{}", Uuid::new_v4()));
    let (store, _, _) = SessionStore::open(root.clone(), 1).expect("new store");
    let empty = GenerationSession::<CpuBackend>::new().checkpoint();
    store
        .persist("parent", MODEL, empty.clone(), 1)
        .expect("persist parent");
    store
        .persist("destination", MODEL, empty.clone(), 2)
        .expect("persist destination");
    store
        .persist("cached", MODEL, empty, 3)
        .expect("persist cached session");
    drop(store);
    let (store, persisted, clock) = SessionStore::open(root.clone(), 1).expect("reopen store");
    assert_eq!(persisted.len(), 1);
    assert!(persisted
        .iter()
        .any(|archive| archive.session_id == "cached"));

    let fixture = cpu_fixture();
    let mut server = cpu_server(fixture.path());
    server.session_store = Some(store);
    install_test_archives(&mut server, persisted);
    server.clock = clock;
    let (_, source) =
        fork_chat_session(&server, Some("child"), "parent").expect("fork uncached parent");
    assert!(matches!(
        source,
        ChatPlanSource::ExplicitFork { ref parent_id } if parent_id == "parent"
    ));
    let error = match fork_chat_session(&server, Some("destination"), "parent") {
        Ok(_) => panic!("uncached destination replaced"),
        Err(error) => error,
    };
    assert!(error
        .to_string()
        .contains("must not replace an existing session"));
    drop(server);
    fs::remove_dir_all(root).expect("remove test store");
}

#[test]
fn metadata_growth_failure_keeps_the_session_owner() {
    let fixture = cpu_fixture();
    let mut server = cpu_server(fixture.path());
    resident_cpu_source(&mut server, "session", cpu_options(1));
    let mut stored = server.sessions.remove("session").expect("resident session");
    let expected_tokens = stored.generation.evaluated_tokens().to_vec();
    stored.metadata_allocation = Some(ResidentMetadataLease::single(
        server
            .memory
            .host
            .allocate(1)
            .expect("small metadata lease"),
    ));
    let blocker = fill_host_budget(&server);

    assert!(server.insert_session("session".to_owned(), stored).is_err());
    assert_eq!(
        server
            .sessions
            .get("session")
            .expect("retained session owner")
            .generation
            .evaluated_tokens(),
        expected_tokens
    );
    drop(blocker);
}

#[test]
fn persisted_table_charge_reduces_shared_logical_kv() {
    let fixture = cpu_fixture();
    let mut server = cpu_server(fixture.path());
    let limit = NonZeroU64::new(1 << 30).expect("shared memory limit");
    server.memory = shared_test_server_memory(limit);
    let unconstrained = server
        .memory
        .resolve_logical_kv(
            &server.runtime,
            server.kv_cache_dtype,
            server.context_limit,
            server.max_sessions,
        )
        .expect("unconstrained logical KV");
    let table_bytes = persisted_cache_table_bound(3).expect("persisted table bound");
    assert!(unconstrained > table_bytes);
    let blocker_bytes = limit
        .get()
        .checked_sub(unconstrained)
        .expect("logical KV fits shared memory");
    let blocker = server
        .memory
        .host
        .allocate(blocker_bytes)
        .expect("constrain shared memory");
    assert_eq!(
        server
            .memory
            .resolve_logical_kv(
                &server.runtime,
                server.kv_cache_dtype,
                server.context_limit,
                server.max_sessions,
            )
            .expect("logical KV before cache"),
        unconstrained
    );

    let tables =
        allocate_persisted_cache_tables(&server.memory, 3).expect("persisted cache tables");
    assert_eq!(
        server
            .memory
            .resolve_logical_kv(
                &server.runtime,
                server.kv_cache_dtype,
                server.context_limit,
                server.max_sessions,
            )
            .expect("logical KV after cache"),
        unconstrained - table_bytes
    );
    drop(tables);
    drop(blocker);
}
