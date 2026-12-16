use super::*;

#[derive(Clone, Copy, Debug)]
enum RestoreMode {
    Continuation,
    Fork,
}

impl RestoreMode {
    fn restore(
        self,
        server: &mut Server<CpuBackend>,
        archive: StoredArchive,
    ) -> Result<Option<SessionReferenceLease>, Box<dyn Error>> {
        match self {
            Self::Continuation => server
                .restore_persisted_continuation("session", archive, server.context_limit)
                .map(|stored| stored.reference_lease),
            Self::Fork => server
                .restore_persisted_fork("session", &archive, server.context_limit)
                .map(|_| None),
        }
    }
}

fn checkpoint_server() -> (
    PathBuf,
    Server<CpuBackend>,
    StoredArchive,
    leone::GenerationCheckpoint,
) {
    let (root, server) = persisted_cpu_server_default("checkpoint-acquisition");
    let expected = populated_cpu_checkpoint();
    let archive = server
        .session_store
        .as_ref()
        .expect("session store")
        .persist("session", MODEL, expected.clone(), 2)
        .expect("persist populated checkpoint");
    (root, server, archive, expected)
}

fn assert_reference_restored(server: &Server<CpuBackend>, expected: &StoredArchive) {
    let store = server.session_store.as_ref().expect("session store");
    let reference = store
        .load_metadata("session")
        .expect("load restored reference")
        .expect("restored reference");
    assert_eq!(reference.blob_sha256, expected.blob_sha256);
    assert_eq!(reference.last_used, expected.last_used);
    assert_eq!(
        fs::read_dir(store.root.join("quarantine")).unwrap().count(),
        0
    );
    assert_eq!(*store.recovery_slots.lock().unwrap(), 0);
}

fn assert_reopened_checkpoint(
    root: PathBuf,
    server: Server<CpuBackend>,
    expected: leone::GenerationCheckpoint,
) {
    drop(server);
    let (store, references, _) = SessionStore::open(root.clone(), 8).expect("reopen store");
    let reference = references
        .iter()
        .find(|reference| reference.session_id == "session")
        .expect("reopened reference");
    let archive = store
        .load_archive("session", &reference.archive, None, MODEL)
        .expect("reopened checkpoint archive");
    assert_eq!(archive.checkpoint().expect("reopened checkpoint"), expected);
    fs::remove_dir_all(root).expect("remove checkpoint store");
}

#[test]
fn archive_read_failure_restores_continuation_and_fork_references() {
    for mode in [RestoreMode::Continuation, RestoreMode::Fork] {
        let (root, mut server, archive, expected) = checkpoint_server();
        let before = server.memory.host.snapshot();
        server.model_sha256 = Some(sha256_bytes(b"different model"));
        let error = mode
            .restore(&mut server, archive.clone())
            .expect_err("reject archive from another model");
        assert!(matches!(
            error.downcast_ref::<leone::SessionArchiveError>(),
            Some(leone::SessionArchiveError::ModelMismatch { .. })
        ));
        assert_eq!(server.memory.host.snapshot().live_bytes, before.live_bytes);
        assert_eq!(
            server.memory.host.snapshot().reserved_bytes,
            before.reserved_bytes
        );
        assert_reference_restored(&server, &archive);
        assert_reopened_checkpoint(root, server, expected);
    }
}

#[test]
fn archive_reservation_failure_restores_continuation_and_fork_references() {
    for mode in [RestoreMode::Continuation, RestoreMode::Fork] {
        let (root, mut server, archive, expected) = checkpoint_server();
        let before = server.memory.host.snapshot();
        server
            .memory
            .host
            .set_limit(NonZeroU64::new(before.live_bytes).expect("owned host bytes"))
            .expect("deny archive reservation");
        let error = mode
            .restore(&mut server, archive.clone())
            .expect_err("reject archive reservation");
        assert!(error
            .downcast_ref::<RuntimeError>()
            .and_then(budget_error)
            .is_some());
        assert_eq!(server.memory.host.snapshot().live_bytes, before.live_bytes);
        assert_eq!(
            server.memory.host.snapshot().reserved_bytes,
            before.reserved_bytes
        );
        assert_reference_restored(&server, &archive);
        assert_reopened_checkpoint(root, server, expected);
    }
}

#[test]
fn resident_metadata_failure_restores_continuation_and_fork_references() {
    for mode in [RestoreMode::Continuation, RestoreMode::Fork] {
        let (root, mut server, archive, expected) = checkpoint_server();
        let before = server.memory.host.snapshot();
        let reservation = server.reserve_persisted_archive(&archive).unwrap();
        let metadata_bytes = server
            .runtime
            .resident_metadata_bound(server.context_limit)
            .unwrap();
        let limit = before.live_bytes + reservation._allocation.bytes() + metadata_bytes - 1;
        drop(reservation);
        server
            .memory
            .host
            .set_limit(NonZeroU64::new(limit).expect("resident metadata limit"))
            .expect("deny resident metadata");
        let error = mode
            .restore(&mut server, archive.clone())
            .expect_err("reject resident metadata allocation");
        assert!(error
            .downcast_ref::<RuntimeError>()
            .and_then(budget_error)
            .is_some());
        assert_eq!(server.memory.host.snapshot().live_bytes, before.live_bytes);
        assert_eq!(
            server.memory.host.snapshot().reserved_bytes,
            before.reserved_bytes
        );
        assert_reference_restored(&server, &archive);
        assert_reopened_checkpoint(root, server, expected);
    }
}

#[test]
fn successful_restore_keeps_each_reference_disposition() {
    for mode in [RestoreMode::Continuation, RestoreMode::Fork] {
        let (root, mut server, archive, expected) = checkpoint_server();
        let mut lease = mode
            .restore(&mut server, archive.clone())
            .expect("restore checkpoint");
        let store = server.session_store.as_ref().expect("session store");
        match mode {
            RestoreMode::Continuation => {
                assert!(lease.is_some());
                assert!(!store.reference_path("session").exists());
                restore_loaded_reference(&mut lease).expect("release continuation reference");
            }
            RestoreMode::Fork => assert!(lease.is_none()),
        }
        assert_reference_restored(&server, &archive);
        assert_reopened_checkpoint(root, server, expected);
    }
}
