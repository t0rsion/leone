use super::*;
use crate::sessions::{Action, SessionRequest};

fn control_service() -> (tempfile::TempDir, ChatService<CpuBackend>) {
    let root = tempfile::tempdir().expect("session control directory");
    let fixture = cpu_fixture();
    let mut service = cpu_chat_service(root.path(), fixture.path());
    let (store, _, _) = SessionStore::open(root.path().join("sessions"), 8).expect("session store");
    service.executor_mut().server.session_store = Some(store);
    (root, service)
}

fn persist_control_session(service: &mut ChatService<CpuBackend>, id: &str) -> StoredArchive {
    let server = &mut service.executor_mut().server;
    resident_cpu_source(server, id, cpu_options(1));
    server
        .session_store
        .as_ref()
        .expect("store")
        .persist(id, MODEL, server.sessions[id].generation.checkpoint(), 1)
        .expect("persist session")
}

fn control_body(
    service: &mut ChatService<CpuBackend>,
    action: Action,
    body: Vec<u8>,
) -> (u16, Value) {
    let (_transport, mut client, incoming) = test_server_request("POST", action.path(), body);
    admit_incoming_request(service, incoming).expect("session control request");
    let response = read_test_response(&mut client);
    let status = response
        .split_whitespace()
        .nth(1)
        .expect("HTTP status")
        .parse()
        .expect("numeric status");
    let (_, body) = response.split_once("\r\n\r\n").expect("response body");
    (status, serde_json::from_str(body).expect("response JSON"))
}

fn control(service: &mut ChatService<CpuBackend>, action: Action, id: &str) -> (u16, Value) {
    let body = serde_json::to_vec(&SessionRequest {
        session_id: id.to_owned(),
    })
    .expect("request JSON");
    control_body(service, action, body)
}

#[test]
fn inspection_reads_idle_states_without_loading_the_checkpoint() {
    let (root, mut service) = control_service();
    let id = "part/next?#%\"\\suffix";
    let archive = persist_control_session(&mut service, id);
    let (status, resident) = control(&mut service, Action::Inspect, id);
    assert_eq!(status, 200);
    assert_eq!(resident["session_id"], id);
    assert_eq!(resident["state"], "resident");
    assert_eq!(resident["persistence"], "referenced");
    let server = &mut service.executor_mut().server;
    let stored = server.sessions.remove(id).expect("resident session");
    server
        .hibernate_stored(id.to_owned(), stored)
        .expect("hibernate session");
    assert_eq!(
        control(&mut service, Action::Inspect, id).1["state"],
        "hibernated"
    );
    let server = &mut service.executor_mut().server;
    release_hibernation(server.hibernated.remove(id).expect("hibernated session"));
    server.persisted.remove(id);
    let blob = root
        .path()
        .join("sessions/blobs")
        .join(format!("{}.json", archive.blob_sha256));
    fs::write(blob, b"checkpoint is deliberately unreadable").expect("replace checkpoint");
    let (status, persisted) = control(&mut service, Action::Inspect, id);
    assert_eq!(status, 200);
    assert_eq!(persisted["state"], "persisted");
    assert_eq!(persisted["persistence"], "referenced");
    assert_eq!(service.executor().server.persisted.len(), 0);
}

#[test]
fn forgetting_is_idempotent_and_does_not_remove_a_shared_blob() {
    let (root, mut service) = control_service();
    let archive = persist_control_session(&mut service, "parent");
    let server = &mut service.executor_mut().server;
    server
        .session_store
        .as_ref()
        .expect("store")
        .persist(
            "child",
            MODEL,
            server.sessions["parent"].generation.checkpoint(),
            2,
        )
        .expect("persist shared checkpoint");
    for _ in 0..2 {
        let (status, forgotten) = control(&mut service, Action::Forget, "parent");
        assert_eq!(status, 200);
        assert_eq!(forgotten["state"], "absent");
        assert_eq!(forgotten["persistence"], "absent");
    }
    drop(service);
    let (store, reopened, _) =
        SessionStore::open(root.path().join("sessions"), 8).expect("restart store");
    assert_eq!(reopened.len(), 1);
    assert_eq!(reopened[0].session_id, "child");
    assert!(store
        .load_metadata("parent")
        .expect("forgotten metadata")
        .is_none());
    assert!(root
        .path()
        .join("sessions/blobs")
        .join(format!("{}.json", archive.blob_sha256))
        .is_file());
}

#[test]
fn forgetting_rejects_queued_and_running_sessions() {
    let (_root, mut service) = control_service();
    let chat = admit_planned_chat(
        &mut service,
        Some("busy"),
        None,
        &[1, 2, 3, 4],
        &cpu_options(4),
    );
    for processed in [0, 4] {
        assert_eq!(
            service.executor().tasks[&chat.request_id].prefill_processed,
            processed
        );
        let (status, info) = control(&mut service, Action::Inspect, "busy");
        assert_eq!(status, 200);
        assert_eq!(info["state"], "in_use");
        let (status, rejection) = control(&mut service, Action::Forget, "busy");
        assert_eq!(status, 409);
        assert_eq!(rejection["error"]["code"], "session-busy");
        assert!(service.executor().tasks.contains_key(&chat.request_id));
        service
            .tick_batch(scheduler_now_ns())
            .expect("advance admitted request");
    }
}

#[test]
fn malformed_control_bodies_cannot_forget_a_session() {
    let (_root, mut service) = control_service();
    persist_control_session(&mut service, "session");
    let bodies = [
        br#"{"session_id":"session","session_id":"other"}"#.to_vec(),
        br#"{"session_id":"session","unknown":true}"#.to_vec(),
        br#"{"session_id":"bad\r\nheader"}"#.to_vec(),
        br#"{"session_id":""}"#.to_vec(),
        br#"[]"#.to_vec(),
        serde_json::to_vec(&json!({"session_id": "x".repeat(129)})).unwrap(),
        vec![b' '; 1025],
    ];
    for body in bodies {
        assert_eq!(control_body(&mut service, Action::Forget, body).0, 400);
    }
    assert_eq!(
        control(&mut service, Action::Inspect, "session").1["state"],
        "resident"
    );
}

fn fail_forget_reference_sync(service: &mut ChatService<CpuBackend>, root: &Path) {
    persist_control_session(service, "session");
    let server = &mut service.executor_mut().server;
    let lease = server
        .lease_session_reference("session")
        .expect("lease persisted reference");
    server
        .sessions
        .get_mut("session")
        .expect("resident session")
        .reference_lease = lease;
    fs::remove_dir(root.join("sessions/refs")).expect("remove empty reference directory");
    let (status, failure) = control(service, Action::Forget, "session");
    assert_eq!(status, 500);
    assert_eq!(failure["error"]["code"], "session-cleanup-pending");
    let (status, pending) = control(service, Action::Inspect, "session");
    assert_eq!(status, 200);
    assert_eq!(pending["state"], "cleanup_pending");
    assert_eq!(pending["persistence"], "cleanup_pending");
    assert!(!root.join("sessions/refs").exists());
}

#[test]
fn reference_sync_failure_keeps_cleanup_pending_until_retry() {
    let (root, mut service) = control_service();
    fail_forget_reference_sync(&mut service, root.path());
    fs::create_dir(root.path().join("sessions/refs")).expect("restore reference directory");
    assert_eq!(control(&mut service, Action::Forget, "session").0, 200);
    assert_eq!(
        control(&mut service, Action::Inspect, "session").1["state"],
        "absent"
    );
    drop(service);
    let (_, reopened, _) =
        SessionStore::open(root.path().join("sessions"), 8).expect("restart store");
    assert!(reopened.is_empty());
}

#[test]
fn restart_does_not_restore_a_pending_discard() {
    let (root, mut service) = control_service();
    fail_forget_reference_sync(&mut service, root.path());
    drop(service);
    let (_, reopened, _) =
        SessionStore::open(root.path().join("sessions"), 8).expect("restart store");
    assert!(reopened.is_empty());
}

#[test]
fn cli_inspection_and_forgetting_use_the_http_routes() {
    let (_root, mut service) = control_service();
    persist_control_session(&mut service, "cli/session?#");
    let (transport, client, incoming) = test_server_incoming();
    drop(incoming);
    drop(client);
    let address = transport.local_addr().to_string();
    let worker = thread::spawn(move || {
        for action in ["inspect", "forget"] {
            crate::sessions::run(&[
                action.to_owned(),
                "cli/session?#".to_owned(),
                "--server".to_owned(),
                address.clone(),
            ])
            .map_err(|error| error.to_string())?;
        }
        Ok::<_, String>(())
    });
    for _ in 0..2 {
        let incoming = receive_transport_request(&transport);
        admit_incoming_request(&mut service, incoming).expect("CLI HTTP request");
    }
    worker.join().expect("CLI worker").expect("CLI commands");
    assert_eq!(
        control(&mut service, Action::Inspect, "cli/session?#").1["state"],
        "absent"
    );
}
