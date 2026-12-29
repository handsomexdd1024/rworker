//! Small in-process MCP Streamable HTTP mock server used by integration tests.
//!
//! The server speaks HTTP/1.1 over a real loopback TCP socket and implements
//! just enough of the MCP JSON-RPC protocol for the rmcp 3.17.1 client:
//! `initialize` (with an `Mcp-Session-Id` response header), `tools/list`,
//! `tools/call`, and `DELETE` session teardown. `GET` returns 405 so the
//! client's optional standalone SSE stream is skipped.

#![allow(dead_code)]

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinHandle;

pub const MOCK_SESSION_ID: &str = "mock-session-1";

#[derive(Debug, Clone)]
pub struct RecordedRequest {
    pub http_method: String,
    pub path: String,
    pub headers: HashMap<String, String>,
    pub body: Option<Value>,
}

impl RecordedRequest {
    pub fn rpc_method(&self) -> Option<&str> {
        self.body
            .as_ref()
            .and_then(|body| body.get("method"))
            .and_then(Value::as_str)
    }

    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(&name.to_ascii_lowercase()).map(String::as_str)
    }
}

struct MockState {
    requests: Arc<Mutex<Vec<RecordedRequest>>>,
}

pub struct MockServer {
    pub url: String,
    requests: Arc<Mutex<Vec<RecordedRequest>>>,
    handle: JoinHandle<()>,
}

impl MockServer {
    pub async fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock HTTP listener");
        let addr = listener.local_addr().expect("mock listener address");
        let requests = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::new(MockState {
            requests: Arc::clone(&requests),
        });
        let handle = tokio::spawn(async move {
            loop {
                match listener.accept().await {
                    Ok((stream, _peer)) => {
                        let state = Arc::clone(&state);
                        tokio::spawn(async move {
                            handle_connection(stream, state).await;
                        });
                    }
                    Err(_) => break,
                }
            }
        });
        Self {
            url: format!("http://{addr}/mcp"),
            requests,
            handle,
        }
    }

    pub fn requests(&self) -> Vec<RecordedRequest> {
        self.requests.lock().expect("mock requests lock").clone()
    }

    /// Polls recorded requests until `predicate` holds or `timeout` elapses.
    pub async fn wait_until<F>(&self, timeout: Duration, predicate: F) -> bool
    where
        F: Fn(&[RecordedRequest]) -> bool,
    {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            if predicate(&self.requests()) {
                return true;
            }
            if tokio::time::Instant::now() >= deadline {
                return false;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }
}

impl Drop for MockServer {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

fn find_header_end(buffer: &[u8]) -> Option<usize> {
    buffer.windows(4).position(|window| window == b"\r\n\r\n")
}

async fn handle_connection(mut stream: TcpStream, state: Arc<MockState>) {
    let mut buffer: Vec<u8> = Vec::with_capacity(4096);
    let mut chunk = [0u8; 1024];
    let header_end = loop {
        let read = match stream.read(&mut chunk).await {
            Ok(0) | Err(_) => return,
            Ok(read) => read,
        };
        buffer.extend_from_slice(&chunk[..read]);
        if let Some(position) = find_header_end(&buffer) {
            break position;
        }
        if buffer.len() > 64 * 1024 {
            return;
        }
    };

    let head = String::from_utf8_lossy(&buffer[..header_end]).to_string();
    let mut lines = head.split("\r\n");
    let request_line = lines.next().unwrap_or_default();
    let mut parts = request_line.split_whitespace();
    let http_method = parts.next().unwrap_or_default().to_string();
    let path = parts.next().unwrap_or("/").to_string();

    let mut headers: HashMap<String, String> = HashMap::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        if let Some((name, value)) = line.split_once(':') {
            headers
                .entry(name.trim().to_ascii_lowercase())
                .or_insert_with(|| value.trim().to_string());
        }
    }

    let content_length = headers
        .get("content-length")
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(0);
    let mut body_bytes = buffer[header_end + 4..].to_vec();
    while body_bytes.len() < content_length {
        let read = match stream.read(&mut chunk).await {
            Ok(0) | Err(_) => break,
            Ok(read) => read,
        };
        body_bytes.extend_from_slice(&chunk[..read]);
    }
    body_bytes.truncate(content_length);

    let parsed_body: Option<Value> = if content_length > 0 {
        serde_json::from_slice(&body_bytes).ok()
    } else {
        None
    };

    state.requests.lock().expect("mock requests lock").push(RecordedRequest {
        http_method: http_method.clone(),
        path,
        headers,
        body: parsed_body.clone(),
    });

    match http_method.as_str() {
        "GET" => {
            write_response(&mut stream, 405, "Method Not Allowed", &[], None).await;
        }
        "DELETE" => {
            write_response(&mut stream, 200, "OK", &[], None).await;
        }
        "POST" => {
            let Some(message) = parsed_body else {
                write_response(&mut stream, 400, "Bad Request", &[], None).await;
                return;
            };
            let rpc_method = message
                .get("method")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            let id = message.get("id").cloned();
            if id.is_none() || rpc_method.starts_with("notifications/") {
                write_response(&mut stream, 202, "Accepted", &[], None).await;
                return;
            }
            let id = id.unwrap();
            let (status, body, extra_headers) = rpc_response(&rpc_method, &message, id);
            let reason = if status == 200 { "OK" } else { "Error" };
            write_response(&mut stream, status, reason, &extra_headers, Some(&body)).await;
        }
        _ => {
            write_response(&mut stream, 405, "Method Not Allowed", &[], None).await;
        }
    }
}

fn rpc_response(
    rpc_method: &str,
    message: &Value,
    id: Value,
) -> (u16, String, Vec<(&'static str, &'static str)>) {
    match rpc_method {
        "initialize" => {
            // Advertise the legacy session-bearing protocol so the client uses
            // Mcp-Session-Id, the standalone SSE GET stream and DELETE teardown.
            let protocol_version = "2025-11-25";
            let response = json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "protocolVersion": protocol_version,
                    "capabilities": { "tools": {} },
                    "serverInfo": { "name": "mock-mcp", "version": "0.1.0" }
                }
            });
            (
                200,
                response.to_string(),
                vec![("Mcp-Session-Id", MOCK_SESSION_ID)],
            )
        }
        "tools/list" => {
            let response = json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "tools": [
                        {
                            "name": "zeta_tool",
                            "description": "zeta description",
                            "inputSchema": {
                                "type": "object",
                                "properties": { "text": { "type": "string" } },
                                "required": ["text"]
                            }
                        },
                        {
                            "name": "fail_tool",
                            "description": "always returns isError",
                            "inputSchema": { "type": "object", "properties": {} }
                        },
                        {
                            "name": "alpha_tool",
                            "description": "alpha description",
                            "inputSchema": {
                                "type": "object",
                                "properties": { "text": { "type": "string" } },
                                "required": ["text"]
                            }
                        },
                        {
                            "name": "rpc_error_tool",
                            "description": "returns a JSON-RPC error",
                            "inputSchema": { "type": "object", "properties": {} }
                        },
                        {
                            "name": "structured_tool",
                            "description": "returns structured content only",
                            "inputSchema": { "type": "object", "properties": {} }
                        }
                    ]
                }
            });
            (200, response.to_string(), Vec::new())
        }
        "tools/call" => {
            let tool_name = message
                .get("params")
                .and_then(|params| params.get("name"))
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            let arguments = message
                .get("params")
                .and_then(|params| params.get("arguments"))
                .cloned()
                .unwrap_or(Value::Null);
            let text = arguments
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            match tool_name.as_str() {
                "alpha_tool" => {
                    let response = json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "content": [
                                { "type": "text", "text": format!("echo:{text}") }
                            ]
                        }
                    });
                    (200, response.to_string(), Vec::new())
                }
                "fail_tool" => {
                    let response = json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "content": [
                                { "type": "text", "text": "intentional failure" }
                            ],
                            "isError": true
                        }
                    });
                    (200, response.to_string(), Vec::new())
                }
                "structured_tool" => {
                    let response = json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "content": [],
                            "structuredContent": { "answer": 42 }
                        }
                    });
                    (200, response.to_string(), Vec::new())
                }
                "rpc_error_tool" => {
                    let response = json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": { "code": -32602, "message": "mock rpc failure" }
                    });
                    (200, response.to_string(), Vec::new())
                }
                other => {
                    let response = json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": {
                            "code": -32602,
                            "message": format!("unknown tool: {other}")
                        }
                    });
                    (200, response.to_string(), Vec::new())
                }
            }
        }
        other => {
            let response = json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": {
                    "code": -32601,
                    "message": format!("method not found: {other}")
                }
            });
            (200, response.to_string(), Vec::new())
        }
    }
}

async fn write_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    extra_headers: &[(&str, &str)],
    body: Option<&str>,
) {
    let body = body.unwrap_or("");
    let mut out = format!("HTTP/1.1 {status} {reason}\r\n");
    if !body.is_empty() {
        out.push_str("Content-Type: application/json\r\n");
    }
    out.push_str(&format!(
        "Content-Length: {}\r\nConnection: close\r\n",
        body.len()
    ));
    for (name, value) in extra_headers {
        out.push_str(&format!("{name}: {value}\r\n"));
    }
    out.push_str("\r\n");
    let _ = stream.write_all(out.as_bytes()).await;
    if !body.is_empty() {
        let _ = stream.write_all(body.as_bytes()).await;
    }
    let _ = stream.flush().await;
    let _ = stream.shutdown().await;
}
