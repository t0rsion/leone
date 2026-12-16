use crate::invalid_data;
use leone::SessionReuseClass;
use serde::{Deserialize, Serialize};
use std::error::Error;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::{Duration, Instant};

pub(crate) fn reuse_class_name(class: SessionReuseClass) -> &'static str {
    match class {
        SessionReuseClass::Cold => "cold",
        SessionReuseClass::ExactRepeat => "exact-repeat",
        SessionReuseClass::AppendOnly => "append-only",
        SessionReuseClass::ArbitraryBranch => "arbitrary-branch",
        SessionReuseClass::RestoreReplay => "restore-replay",
        SessionReuseClass::DeviceFork => "device-fork",
        SessionReuseClass::HostWake => "host-wake",
    }
}

pub(crate) const MAX_SESSION_ID_BYTES: usize = 128;
const MAX_RESPONSE_BYTES: usize = 16 * 1024;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Action {
    Inspect,
    Forget,
}

impl Action {
    pub(crate) fn path(self) -> &'static str {
        match self {
            Self::Inspect => "/v1/leone/sessions/inspect",
            Self::Forget => "/v1/leone/sessions/forget",
        }
    }

    pub(crate) fn from_path(path: &str) -> Option<Self> {
        match path {
            "/v1/leone/sessions/inspect" => Some(Self::Inspect),
            "/v1/leone/sessions/forget" => Some(Self::Forget),
            _ => None,
        }
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SessionRequest {
    pub session_id: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ForkRequest {
    pub parent: String,
    pub children: Vec<String>,
}

#[derive(Debug, Deserialize, Serialize)]
pub(crate) struct SessionInfo {
    pub schema_version: u32,
    pub session_id: String,
    pub state: SessionState,
    pub persistence: PersistenceState,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum SessionState {
    Absent,
    InUse,
    Resident,
    Hibernated,
    Persisted,
    CleanupPending,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum PersistenceState {
    Disabled,
    Absent,
    Referenced,
    Leased,
    CleanupPending,
}

pub(crate) fn validate_session_identifier(name: &str, value: &str) -> io::Result<()> {
    if value.is_empty() {
        return Err(invalid_data(format!("{name} must not be empty")));
    }
    if value.len() > MAX_SESSION_ID_BYTES {
        return Err(invalid_data(format!(
            "{name} exceeds the {MAX_SESSION_ID_BYTES}-byte limit"
        )));
    }
    if value
        .bytes()
        .any(|byte| !(0x21..=0x7e).contains(&byte) || byte == b',')
    {
        return Err(invalid_data(format!(
            "{name} must contain visible ASCII characters without commas"
        )));
    }
    Ok(())
}

pub(super) const HELP: &str = "Usage: leone sessions inspect|forget <id> [--server <address>]
Inspect or forget one session on a running server. Output is JSON.
  --server <address>  HTTP server IP and port. Default: 127.0.0.1:8080
Forget removes session state and its persisted reference. Checkpoint blobs remain.
";

pub(crate) fn run(arguments: &[String]) -> Result<(), Box<dyn Error>> {
    let (action, request, server) = parse_arguments(arguments)?;
    let info = request_session(action, &request, server)?;
    println!("{}", serde_json::to_string_pretty(&info)?);
    Ok(())
}

fn parse_arguments(arguments: &[String]) -> io::Result<(Action, SessionRequest, SocketAddr)> {
    let [action, session_id, options @ ..] = arguments else {
        return Err(invalid_data(
            "sessions requires inspect|forget and a session ID",
        ));
    };
    let action = match action.as_str() {
        "inspect" => Action::Inspect,
        "forget" => Action::Forget,
        _ => return Err(invalid_data("sessions requires inspect or forget")),
    };
    validate_session_identifier("session ID", session_id)?;
    Ok((
        action,
        SessionRequest {
            session_id: session_id.clone(),
        },
        server_address(options)?,
    ))
}

fn server_address(options: &[String]) -> io::Result<SocketAddr> {
    let address = match options {
        [] => "127.0.0.1:8080",
        [flag, address] if flag == "--server" => address,
        _ => return Err(invalid_data("expected --server <IP:port>")),
    };
    address
        .parse()
        .map_err(|_| invalid_data("server must be an IP address and port"))
}

fn request_session(
    action: Action,
    request: &SessionRequest,
    server: SocketAddr,
) -> Result<SessionInfo, Box<dyn Error>> {
    let deadline = Instant::now() + REQUEST_TIMEOUT;
    let mut stream = TcpStream::connect_timeout(&server, REQUEST_TIMEOUT)?;
    stream.set_write_timeout(Some(deadline.saturating_duration_since(Instant::now())))?;
    let body = serde_json::to_vec(request)?;
    write!(
        stream,
        "POST {} HTTP/1.1\r\nHost: {server}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        action.path(),
        body.len()
    )?;
    stream.write_all(&body)?;
    let response = read_response(&mut stream, deadline)?;
    session_response(&response, action, &request.session_id)
}

fn session_response(
    response: &[u8],
    action: Action,
    session_id: &str,
) -> Result<SessionInfo, Box<dyn Error>> {
    let (status, body) = response_body(response)?;
    if status != 200 {
        let error: serde_json::Value = serde_json::from_slice(body)?;
        return Err(invalid_data(format!("server returned HTTP {status}: {error}")).into());
    }
    let info: SessionInfo = serde_json::from_slice(body)?;
    if info.schema_version != 1 || info.session_id != session_id {
        return Err(invalid_data("server returned a different session or schema").into());
    }
    if action == Action::Forget && info.state != SessionState::Absent {
        return Err(invalid_data("server did not confirm that the session is absent").into());
    }
    Ok(info)
}

fn read_response(stream: &mut TcpStream, deadline: Instant) -> io::Result<Vec<u8>> {
    let mut response = Vec::new();
    let mut buffer = [0_u8; 1024];
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "session request deadline expired",
            ));
        }
        stream.set_read_timeout(Some(remaining))?;
        let read = stream.read(&mut buffer)?;
        if read == 0 {
            return Ok(response);
        }
        if response.len() + read > MAX_RESPONSE_BYTES {
            return Err(invalid_data("session response exceeds 16 KiB"));
        }
        response.extend_from_slice(&buffer[..read]);
    }
}

fn response_body(response: &[u8]) -> io::Result<(u16, &[u8])> {
    let split = response
        .windows(4)
        .position(|part| part == b"\r\n\r\n")
        .ok_or_else(|| invalid_data("server response headers ended early"))?;
    let head = std::str::from_utf8(&response[..split])
        .map_err(|_| invalid_data("server response headers are not UTF-8"))?;
    let mut lines = head.split("\r\n");
    let status = response_status(lines.next().unwrap_or_default())?;
    let length = response_length(lines)?;
    let body = &response[split + 4..];
    if body.len() != length {
        return Err(invalid_data(
            "server response length differs from Content-Length",
        ));
    }
    Ok((status, body))
}

fn response_status(line: &str) -> io::Result<u16> {
    let mut fields = line.split_whitespace();
    if fields.next() != Some("HTTP/1.1") {
        return Err(invalid_data("server response is not HTTP/1.1"));
    }
    fields
        .next()
        .unwrap_or_default()
        .parse()
        .map_err(|_| invalid_data("server response status is invalid"))
}

fn response_length<'a>(lines: impl Iterator<Item = &'a str>) -> io::Result<usize> {
    let mut length = None;
    for line in lines {
        let (name, value) = line
            .split_once(':')
            .ok_or_else(|| invalid_data("server response header is malformed"))?;
        if name.eq_ignore_ascii_case("transfer-encoding") {
            return Err(invalid_data("session response must use Content-Length"));
        }
        if name.eq_ignore_ascii_case("content-length") {
            if length.is_some() {
                return Err(invalid_data("server response repeats Content-Length"));
            }
            length = Some(
                value
                    .trim()
                    .parse()
                    .map_err(|_| invalid_data("server response Content-Length is invalid"))?,
            );
        }
    }
    length.ok_or_else(|| invalid_data("server response Content-Length is missing"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::net::TcpListener;

    fn response(status: u16, body: serde_json::Value) -> Vec<u8> {
        let body = serde_json::to_string(&body).expect("response JSON");
        format!(
            "HTTP/1.1 {status} Reply\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .into_bytes()
    }

    #[test]
    fn client_rejects_truncated_ambiguous_and_chunked_responses() {
        for response in [
            "HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\n{}",
            "HTTP/1.1 200 OK\r\nContent-Length: 1\r\n\r\n{}",
            "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\n{}",
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Length: 2\r\n\r\n{}",
            "HTTP/1.1 200 OK\r\n\r\n{}",
        ] {
            assert!(response_body(response.as_bytes()).is_err());
        }
    }

    #[test]
    fn client_requires_matching_identity_and_confirmed_forgetting() {
        let mut body = json!({"schema_version": 1, "session_id": "session", "state": "resident", "persistence": "disabled"});
        assert!(session_response(&response(200, body.clone()), Action::Inspect, "session").is_ok());
        assert!(session_response(&response(200, body.clone()), Action::Forget, "session").is_err());
        body["state"] = json!("absent");
        assert!(session_response(&response(200, body.clone()), Action::Forget, "session").is_ok());
        assert!(
            session_response(&response(200, body.clone()), Action::Forget, "different").is_err()
        );
        body["schema_version"] = json!(2);
        assert!(session_response(&response(200, body), Action::Forget, "session").is_err());
    }

    #[test]
    fn client_preserves_the_cleanup_pending_error_code() {
        let body = json!({"error": {"code": "session-cleanup-pending"}});
        let error = session_response(&response(500, body), Action::Forget, "session")
            .expect_err("cleanup failed");
        assert!(error.to_string().contains("HTTP 500"));
        assert!(error.to_string().contains("session-cleanup-pending"));
    }

    #[test]
    fn client_bounds_response_bytes_and_total_read_time() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("listener");
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).expect("client");
        let (mut peer, _) = listener.accept().expect("peer");
        peer.write_all(&vec![b'x'; MAX_RESPONSE_BYTES + 1])
            .expect("oversized response");
        assert_eq!(
            read_response(&mut client, Instant::now())
                .unwrap_err()
                .kind(),
            io::ErrorKind::TimedOut
        );
        let error =
            read_response(&mut client, Instant::now() + Duration::from_secs(1)).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }
}
