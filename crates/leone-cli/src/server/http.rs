//! HTTP request parsing and response framing for the chat service.

use super::{invalid_data, invalid_input, invalid_json};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::{self, Read, Write};
use std::net::TcpStream;

const MAX_HEADER_BYTES: usize = 64 * 1024;
pub(super) const MAX_BODY_BYTES: usize = 4 * 1024 * 1024;

pub(super) struct HttpRequest {
    pub(super) method: String,
    pub(super) path: String,
    pub(super) headers: BTreeMap<String, String>,
    pub(super) body: Vec<u8>,
}

pub(super) fn read_request(
    stream: &mut TcpStream,
    deadline: std::time::Instant,
) -> Result<Option<HttpRequest>, io::Error> {
    let Some((mut bytes, header_end)) = read_request_headers(stream, deadline)? else {
        return Ok(None);
    };
    let (method, path, headers) = parse_request_head(&bytes[..header_end])?;
    let content_length = request_content_length(&headers)?;
    if content_length > MAX_BODY_BYTES {
        return Err(invalid_input("HTTP body exceeds 4 MiB"));
    }
    read_request_body(stream, &mut bytes, header_end, content_length, deadline)?;
    Ok(Some(HttpRequest {
        method,
        path,
        headers,
        body: bytes[header_end..header_end + content_length].to_vec(),
    }))
}

fn read_request_headers(
    stream: &mut TcpStream,
    deadline: std::time::Instant,
) -> Result<Option<(Vec<u8>, usize)>, io::Error> {
    let mut bytes = Vec::new();
    let mut buffer = [0_u8; 8192];
    let header_end = loop {
        let read = read_before_deadline(stream, &mut buffer, deadline)?;
        if read == 0 {
            return Ok(None);
        }
        bytes.extend_from_slice(&buffer[..read]);
        if bytes.len() > MAX_HEADER_BYTES {
            return Err(invalid_data("HTTP headers exceed 64 KiB"));
        }
        if let Some(end) = find_bytes(&bytes, b"\r\n\r\n") {
            break end + 4;
        }
    };
    Ok(Some((bytes, header_end)))
}

fn parse_request_head(
    bytes: &[u8],
) -> Result<(String, String, BTreeMap<String, String>), io::Error> {
    let head =
        std::str::from_utf8(bytes).map_err(|_| invalid_data("HTTP headers are not UTF-8"))?;
    let mut lines = head.split("\r\n");
    let (method, path) = parse_request_line(
        lines
            .next()
            .ok_or_else(|| invalid_data("HTTP request line is missing"))?,
    )?;
    let headers = parse_request_headers(lines)?;
    Ok((method, path, headers))
}

fn parse_request_line(line: &str) -> Result<(String, String), io::Error> {
    let mut parts = line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| invalid_data("HTTP method is missing"))?
        .to_owned();
    let path = parts
        .next()
        .ok_or_else(|| invalid_data("HTTP path is missing"))?
        .split('?')
        .next()
        .unwrap_or("/")
        .to_owned();
    Ok((method, path))
}

fn parse_request_headers<'a>(
    lines: impl Iterator<Item = &'a str>,
) -> Result<BTreeMap<String, String>, io::Error> {
    let mut headers: BTreeMap<String, String> = BTreeMap::new();
    for line in lines.filter(|line| !line.is_empty()) {
        let (name, value) = line
            .split_once(':')
            .ok_or_else(|| invalid_data("HTTP header is malformed"))?;
        let name = name.trim().to_ascii_lowercase();
        let value = value.trim();
        if name == "x-leone-session" && headers.contains_key(&name) {
            return Err(invalid_data("x-leone-session must appear once"));
        }
        headers
            .entry(name)
            .and_modify(|current| {
                current.push(',');
                current.push_str(value);
            })
            .or_insert_with(|| value.to_owned());
    }
    Ok(headers)
}

fn request_content_length(headers: &BTreeMap<String, String>) -> Result<usize, io::Error> {
    headers
        .get("content-length")
        .map(|value| {
            value
                .parse::<usize>()
                .map_err(|_| invalid_data("Content-Length is invalid"))
        })
        .transpose()
        .map(|length| length.unwrap_or(0))
}

fn read_request_body(
    stream: &mut TcpStream,
    bytes: &mut Vec<u8>,
    header_end: usize,
    content_length: usize,
    deadline: std::time::Instant,
) -> Result<(), io::Error> {
    let mut buffer = [0_u8; 8192];
    while bytes.len() - header_end < content_length {
        let read = read_before_deadline(stream, &mut buffer, deadline)?;
        if read == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "HTTP body ended early",
            ));
        }
        bytes.extend_from_slice(&buffer[..read]);
    }
    Ok(())
}

fn read_before_deadline(
    stream: &mut TcpStream,
    buffer: &mut [u8],
    deadline: std::time::Instant,
) -> io::Result<usize> {
    let remaining = deadline.saturating_duration_since(std::time::Instant::now());
    if remaining.is_zero() {
        return Err(io::Error::new(
            io::ErrorKind::TimedOut,
            "request deadline expired",
        ));
    }
    stream.set_read_timeout(Some(remaining))?;
    stream.read(buffer)
}

pub(super) fn write_json_with_origin<W: Write + ?Sized, T: Serialize>(
    stream: &mut W,
    status: u16,
    value: &T,
    origin: Option<&str>,
) -> io::Result<()> {
    write_json_with_session_origin(stream, status, "", value, origin)
}

pub(super) fn write_json_with_session_origin<W: Write + ?Sized, T: Serialize>(
    stream: &mut W,
    status: u16,
    session: &str,
    value: &T,
    origin: Option<&str>,
) -> io::Result<()> {
    let body = serde_json::to_vec(value).map_err(invalid_json)?;
    let reason = response_reason(status);
    let mut response = Vec::new();
    write!(
        &mut response,
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    )?;
    write_cors_headers(&mut response, origin)?;
    if !session.is_empty() {
        write!(&mut response, "X-Leone-Session: {session}\r\n")?;
    }
    write!(&mut response, "\r\n")?;
    response.extend_from_slice(&body);
    stream.write_all(&response)
}

fn response_reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        202 => "Accepted",
        _ => "Error",
    }
}

pub(super) fn write_error_with_origin<W: Write + ?Sized>(
    stream: &mut W,
    status: u16,
    message: &str,
    origin: Option<String>,
) -> io::Result<()> {
    write_json_with_origin(
        stream,
        status,
        &error_body(status, message),
        origin.as_deref(),
    )
}

fn error_body(status: u16, message: &str) -> Value {
    json!({"error": {"message": message, "type": error_type_for_status(status)}})
}

fn error_type_for_status(status: u16) -> &'static str {
    if status >= 500 {
        "server_error"
    } else {
        "invalid_request_error"
    }
}

pub(super) fn write_empty_with_origin<W: Write + ?Sized>(
    stream: &mut W,
    status: u16,
    reason: &str,
    origin: Option<String>,
) -> io::Result<()> {
    let mut response = Vec::new();
    write!(
        &mut response,
        "HTTP/1.1 {status} {reason}\r\nContent-Length: 0\r\n"
    )?;
    write_cors_headers(&mut response, origin.as_deref())?;
    write!(
        &mut response,
        "Access-Control-Allow-Headers: authorization, content-type, x-leone-session\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n"
    )?;
    stream.write_all(&response)
}

pub(super) fn write_stream_headers_origin<W: Write + ?Sized>(
    stream: &mut W,
    session: &str,
    origin: Option<&str>,
) -> io::Result<()> {
    let mut response = Vec::new();
    write!(
        &mut response,
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n"
    )?;
    write_cors_headers(&mut response, origin)?;
    if !session.is_empty() {
        write!(&mut response, "X-Leone-Session: {session}\r\n")?;
    }
    write!(&mut response, "\r\n")?;
    stream.write_all(&response)
}

fn write_cors_headers<W: Write + ?Sized>(stream: &mut W, origin: Option<&str>) -> io::Result<()> {
    if let Some(origin) = origin {
        write!(
            stream,
            "Access-Control-Allow-Origin: {origin}\r\nVary: Origin\r\nAccess-Control-Expose-Headers: X-Leone-Session\r\n"
        )?;
    }
    Ok(())
}

pub(super) fn write_stream_error<W: Write + ?Sized>(
    stream: &mut W,
    headers_written: bool,
    status: u16,
    message: &str,
    origin: Option<String>,
) -> io::Result<()> {
    write_terminal_error(
        stream,
        headers_written,
        status,
        &error_body(status, message),
        origin.as_deref(),
    )
}

pub(super) fn write_prefill_cancellation<W: Write + ?Sized>(
    stream: &mut W,
    headers_written: bool,
    origin: Option<&str>,
) -> io::Result<()> {
    let status = 409;
    let mut body = error_body(status, "the request was cancelled before prefill completed");
    body["error"]["code"] = json!("request-cancelled");
    write_terminal_error(stream, headers_written, status, &body, origin)
}

fn write_terminal_error<W: Write + ?Sized>(
    stream: &mut W,
    headers_written: bool,
    status: u16,
    body: &Value,
    origin: Option<&str>,
) -> io::Result<()> {
    if headers_written {
        write_sse(stream, body)?;
        return finish_sse(stream);
    }
    write_json_with_origin(stream, status, body, origin)
}

pub(super) fn write_sse<W: Write + ?Sized>(stream: &mut W, value: &Value) -> io::Result<()> {
    let mut payload = b"data: ".to_vec();
    payload.extend(serde_json::to_vec(value).map_err(invalid_json)?);
    payload.extend_from_slice(b"\n\n");
    write_chunk(stream, &payload)
}

fn write_chunk<W: Write + ?Sized>(stream: &mut W, payload: &[u8]) -> io::Result<()> {
    let mut frame = Vec::with_capacity(payload.len().saturating_add(32));
    write!(&mut frame, "{:x}\r\n", payload.len())?;
    frame.extend_from_slice(payload);
    frame.extend_from_slice(b"\r\n");
    stream.write_all(&frame)?;
    stream.flush()
}

pub(super) fn finish_sse<W: Write + ?Sized>(stream: &mut W) -> io::Result<()> {
    write_chunk(stream, b"data: [DONE]\n\n")?;
    stream.write_all(b"0\r\n\r\n")?;
    stream.flush()
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::time::{Duration, Instant};

    #[test]
    fn header_eof_closes_an_incomplete_request() {
        let mut stream = completed_request_stream(b"POST /v1/chat/completions HTTP/1.1\r\n");
        let result =
            read_request(&mut stream, Instant::now() + Duration::from_secs(5)).expect("header EOF");
        assert!(result.is_none());
    }

    #[test]
    fn body_eof_reports_truncated_content() {
        let mut stream = completed_request_stream(
            b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 4\r\n\r\n{}",
        );
        let error = read_request(&mut stream, Instant::now() + Duration::from_secs(5))
            .err()
            .expect("body EOF");
        assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
        assert_eq!(error.to_string(), "HTTP body ended early");
    }

    #[test]
    fn expired_deadline_rejects_buffered_request_bytes() {
        let mut stream = completed_request_stream(b"GET /health HTTP/1.1\r\n\r\n");
        let error = read_request(&mut stream, Instant::now())
            .err()
            .expect("expired deadline");
        assert_eq!(error.kind(), io::ErrorKind::TimedOut);
        assert_eq!(error.to_string(), "request deadline expired");
    }

    fn completed_request_stream(request: &[u8]) -> TcpStream {
        let listener = TcpListener::bind("127.0.0.1:0").expect("request listener");
        let mut client = TcpStream::connect(listener.local_addr().expect("listener address"))
            .expect("request client");
        let (server, _) = listener.accept().expect("request server");
        client.write_all(request).expect("request bytes");
        server
    }

    #[test]
    fn streamed_errors_keep_one_response_shape_after_headers() {
        let mut response = Vec::new();
        write_stream_error(&mut response, true, 400, "runtime failed", None).expect("stream error");
        let response = String::from_utf8(response).expect("UTF-8 response");
        assert!(!response.starts_with("HTTP/1.1"));
        assert!(response.contains("\"message\":\"runtime failed\""));
        assert!(response.contains("\"type\":\"invalid_request_error\""));
        assert!(response.contains("data: [DONE]"));
        assert!(response.ends_with("0\r\n\r\n"));
    }

    #[test]
    fn server_errors_use_server_error_type() {
        let mut response = Vec::new();
        write_error_with_origin(&mut response, 500, "receipt failed", None).expect("server error");
        let response = String::from_utf8(response).expect("UTF-8 response");
        assert!(response.contains("\"type\":\"server_error\""));
    }

    #[test]
    fn streamed_error_after_headers_has_one_wire_response() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind test listener");
        let mut client = TcpStream::connect(listener.local_addr().expect("listener address"))
            .expect("connect test client");
        let (mut server, _) = listener.accept().expect("accept test client");
        write_stream_headers_origin(&mut server, "session", Some("https://client.example"))
            .expect("stream headers");
        write_stream_error(&mut server, true, 500, "receipt failed", None).expect("stream error");
        drop(server);

        let mut response = String::new();
        client
            .read_to_string(&mut response)
            .expect("read stream response");
        assert!(response.starts_with("HTTP/1.1 200 OK\r\n"));
        assert_eq!(response.matches("HTTP/1.1").count(), 1);
        assert!(response.contains("Access-Control-Expose-Headers: X-Leone-Session\r\n"));
        assert!(response.contains("receipt failed"));
        assert!(response.contains("data: [DONE]"));
        assert!(response.ends_with("0\r\n\r\n"));
    }

    #[test]
    fn streamed_errors_before_headers_use_http_error_response() {
        let mut response = Vec::new();
        write_stream_error(
            &mut response,
            false,
            408,
            "the request deadline expired",
            Some("https://client.example".to_owned()),
        )
        .expect("HTTP error");
        let response = String::from_utf8(response).expect("UTF-8 response");
        assert!(response.starts_with("HTTP/1.1 408 Error\r\n"));
        assert!(response.contains("Access-Control-Allow-Origin: https://client.example\r\n"));
        assert!(response.contains("Access-Control-Expose-Headers: X-Leone-Session\r\n"));
        assert!(!response.contains("data: [DONE]"));
    }

    #[test]
    fn repeated_forwarded_headers_are_combined_in_order() {
        let headers = parse_request_headers(
            ["X-Forwarded-For: 192.0.2.44", "X-Forwarded-For: 192.0.2.1"].into_iter(),
        )
        .expect("headers");
        assert_eq!(
            headers.get("x-forwarded-for").map(String::as_str),
            Some("192.0.2.44,192.0.2.1")
        );
    }

    #[test]
    fn repeated_session_headers_are_rejected_before_folding() {
        let error = parse_request_headers(
            ["X-Leone-Session: first", "X-Leone-Session: second"].into_iter(),
        )
        .expect_err("repeated session header");
        assert!(error
            .to_string()
            .contains("x-leone-session must appear once"));
    }
}
