use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};

use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinHandle;

#[derive(Debug, Clone)]
pub struct CapturedRequest {
    pub path: String,
    pub headers: HashMap<String, String>,
    pub body: Vec<u8>,
}

impl CapturedRequest {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .get(&name.to_ascii_lowercase())
            .map(String::as_str)
    }

    pub fn body_json(&self) -> Value {
        serde_json::from_slice(&self.body).expect("request body must be valid JSON")
    }
}

#[derive(Debug, Clone)]
pub enum MockResponse {
    Sse(Vec<String>),
    Http { status: u16, body: String },
}

pub type HandlerFn = Arc<dyn Fn(CapturedRequest, usize) -> MockResponse + Send + Sync>;

pub struct MockResponsesServer {
    addr: SocketAddr,
    #[allow(dead_code)]
    requests: Arc<Mutex<Vec<CapturedRequest>>>,
    task: JoinHandle<()>,
}

impl MockResponsesServer {
    pub async fn start(handler: HandlerFn) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock responses server");
        let addr = listener.local_addr().expect("mock server addr");
        let requests: Arc<Mutex<Vec<CapturedRequest>>> = Arc::new(Mutex::new(Vec::new()));
        let reqs_bg = Arc::clone(&requests);

        let task = tokio::spawn(async move {
            loop {
                let (mut stream, _) = match listener.accept().await {
                    Ok(pair) => pair,
                    Err(_) => break,
                };
                let reqs = Arc::clone(&reqs_bg);
                let h = Arc::clone(&handler);
                tokio::spawn(async move {
                    let req = match read_http_request(&mut stream).await {
                        Ok(r) => r,
                        Err(_) => return,
                    };
                    let idx = {
                        let mut guard = reqs.lock().expect("reqs lock");
                        let i = guard.len();
                        guard.push(req.clone());
                        i
                    };
                    match h(req, idx) {
                        MockResponse::Sse(events) => write_sse_response(&mut stream, &events).await,
                        MockResponse::Http { status, body } => {
                            write_http_response(&mut stream, status, &body).await;
                        }
                    }
                });
            }
        });

        Self {
            addr,
            requests,
            task,
        }
    }

    pub fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    #[allow(dead_code)]
    pub fn requests(&self) -> Vec<CapturedRequest> {
        self.requests.lock().expect("reqs lock").clone()
    }
}

impl Drop for MockResponsesServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

pub fn sse_event(data: &Value) -> String {
    let event_type = data
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("message");
    format!("event: {event_type}\ndata: {data}\n\n")
}

pub fn sse_function_call(
    response_id: &str,
    item_id: &str,
    call_id: &str,
    name: &str,
    args_json: &Value,
    input_tokens: u64,
    cached_tokens: u64,
    output_tokens: u64,
) -> Vec<String> {
    let args_str = serde_json::to_string(args_json).expect("encode args JSON");
    vec![
        sse_event(&json!({
            "type": "response.created",
            "response": { "id": response_id }
        })),
        sse_event(&json!({
            "type": "response.output_item.added",
            "item": {
                "type": "function_call",
                "id": item_id,
                "call_id": call_id,
                "name": name,
                "arguments": ""
            }
        })),
        sse_event(&json!({
            "type": "response.function_call_arguments.delta",
            "item_id": item_id,
            "call_id": call_id,
            "delta": args_str
        })),
        sse_event(&json!({
            "type": "response.output_item.done",
            "item": {
                "type": "function_call",
                "id": item_id,
                "call_id": call_id,
                "name": name,
                "arguments": args_str
            }
        })),
        sse_event(&json!({
            "type": "response.completed",
            "response": {
                "id": response_id,
                "usage": {
                    "input_tokens": input_tokens,
                    "input_tokens_details": { "cached_tokens": cached_tokens },
                    "output_tokens": output_tokens,
                    "output_tokens_details": { "reasoning_tokens": 0 }
                }
            }
        })),
    ]
}

pub fn sse_chat_message(
    response_id: &str,
    text: &str,
    input_tokens: u64,
    cached_tokens: u64,
    output_tokens: u64,
) -> Vec<String> {
    vec![
        sse_event(&json!({
            "id": response_id,
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": null}]
        })),
        sse_event(&json!({
            "id": response_id,
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": null}]
        })),
        sse_event(&json!({
            "id": response_id,
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
        })),
        sse_event(&json!({
            "id": response_id,
            "object": "chat.completion.chunk",
            "choices": [],
            "usage": {
                "prompt_tokens": input_tokens,
                "completion_tokens": output_tokens,
                "prompt_tokens_details": { "cached_tokens": cached_tokens }
            }
        })),
        "data: [DONE]\n\n".to_string(),
    ]
}

pub fn sse_message(
    response_id: &str,
    item_id: &str,
    text: &str,
    input_tokens: u64,
    cached_tokens: u64,
    output_tokens: u64,
) -> Vec<String> {
    vec![
        sse_event(&json!({
            "type": "response.created",
            "response": { "id": response_id }
        })),
        sse_event(&json!({
            "type": "response.output_item.added",
            "item": {
                "type": "message",
                "id": item_id,
                "role": "assistant",
                "status": "in_progress",
                "content": []
            }
        })),
        sse_event(&json!({
            "type": "response.output_text.delta",
            "item_id": item_id,
            "delta": text
        })),
        sse_event(&json!({
            "type": "response.output_item.done",
            "item": {
                "type": "message",
                "id": item_id,
                "role": "assistant",
                "status": "completed",
                "content": [{ "type": "output_text", "text": text }]
            }
        })),
        sse_event(&json!({
            "type": "response.completed",
            "response": {
                "id": response_id,
                "usage": {
                    "input_tokens": input_tokens,
                    "input_tokens_details": { "cached_tokens": cached_tokens },
                    "output_tokens": output_tokens,
                    "output_tokens_details": { "reasoning_tokens": 0 }
                }
            }
        })),
    ]
}

pub fn sse_anthropic_message(
    response_id: &str,
    text: &str,
    input_tokens: u64,
    cache_read_tokens: u64,
    output_tokens: u64,
) -> Vec<String> {
    let uncached = input_tokens.saturating_sub(cache_read_tokens);
    vec![
        sse_event(&json!({
            "type": "message_start",
            "message": {
                "id": response_id,
                "type": "message",
                "role": "assistant",
                "content": [],
                "usage": {
                    "input_tokens": uncached,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": cache_read_tokens,
                    "output_tokens": 1
                }
            }
        })),
        sse_event(&json!({
            "type": "content_block_start",
            "index": 0,
            "content_block": { "type": "text", "text": "" }
        })),
        sse_event(&json!({
            "type": "content_block_delta",
            "index": 0,
            "delta": { "type": "text_delta", "text": text }
        })),
        sse_event(&json!({
            "type": "content_block_stop",
            "index": 0
        })),
        sse_event(&json!({
            "type": "message_delta",
            "delta": { "stop_reason": "end_turn", "stop_sequence": null },
            "usage": { "output_tokens": output_tokens }
        })),
        sse_event(&json!({ "type": "message_stop" })),
    ]
}

pub fn sse_anthropic_tool_use(
    response_id: &str,
    call_id: &str,
    name: &str,
    args_json: &Value,
    input_tokens: u64,
    cache_read_tokens: u64,
    output_tokens: u64,
) -> Vec<String> {
    let args_str = serde_json::to_string(args_json).expect("encode Anthropic tool arguments");
    let uncached = input_tokens.saturating_sub(cache_read_tokens);
    vec![
        sse_event(&json!({
            "type": "message_start",
            "message": {
                "id": response_id,
                "type": "message",
                "role": "assistant",
                "content": [],
                "usage": {
                    "input_tokens": uncached,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": cache_read_tokens,
                    "output_tokens": 1
                }
            }
        })),
        sse_event(&json!({
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "tool_use",
                "id": call_id,
                "name": name,
                "input": {}
            }
        })),
        sse_event(&json!({
            "type": "content_block_delta",
            "index": 0,
            "delta": { "type": "input_json_delta", "partial_json": args_str }
        })),
        sse_event(&json!({
            "type": "content_block_stop",
            "index": 0
        })),
        sse_event(&json!({
            "type": "message_delta",
            "delta": { "stop_reason": "tool_use", "stop_sequence": null },
            "usage": { "output_tokens": output_tokens }
        })),
        sse_event(&json!({ "type": "message_stop" })),
    ]
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

async fn read_http_request(stream: &mut TcpStream) -> std::io::Result<CapturedRequest> {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        let n = stream.read(&mut tmp).await?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "EOF before HTTP headers",
            ));
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
            break pos;
        }
    };

    let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut lines = head.split("\r\n");
    let request_line = lines.next().unwrap_or_default();
    let mut parts = request_line.split_whitespace();
    let _method = parts.next().unwrap_or_default();
    let path = parts.next().unwrap_or_default().to_string();

    let mut headers = HashMap::new();
    let mut content_length = 0usize;
    let mut is_chunked = false;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().to_string();
            if key == "content-length" {
                content_length = val.parse().unwrap_or(0);
            } else if key == "transfer-encoding" && val.to_ascii_lowercase().contains("chunked") {
                is_chunked = true;
            }
            headers.insert(key, val);
        }
    }

    let body_start = header_end + 4;
    let mut body = buf[body_start..].to_vec();
    if is_chunked {
        while !find_subslice(&body, b"0\r\n\r\n").is_some() {
            let n = stream.read(&mut tmp).await?;
            if n == 0 {
                break;
            }
            body.extend_from_slice(&tmp[..n]);
        }
        body = decode_chunked(&body);
    } else {
        while body.len() < content_length {
            let n = stream.read(&mut tmp).await?;
            if n == 0 {
                break;
            }
            body.extend_from_slice(&tmp[..n]);
        }
        body.truncate(content_length);
    }

    Ok(CapturedRequest {
        path,
        headers,
        body,
    })
}

fn decode_chunked(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut i = 0;
    while let Some(rel_end) = find_subslice(&raw[i..], b"\r\n") {
        let size_line = String::from_utf8_lossy(&raw[i..i + rel_end]);
        let size_hex = size_line.split(';').next().unwrap_or("").trim();
        let Ok(size) = usize::from_str_radix(size_hex, 16) else {
            break;
        };
        if size == 0 {
            break;
        }
        let start = i + rel_end + 2;
        let end = start + size;
        if end > raw.len() {
            break;
        }
        out.extend_from_slice(&raw[start..end]);
        i = end + 2;
    }
    out
}

async fn write_sse_response(stream: &mut TcpStream, events: &[String]) {
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    let _ = stream.write_all(head.as_bytes()).await;
    for ev in events {
        if stream.write_all(ev.as_bytes()).await.is_err() {
            return;
        }
        let _ = stream.flush().await;
    }
}

async fn write_http_response(stream: &mut TcpStream, status: u16, body: &str) {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        500 => "Internal Server Error",
        _ => "Error",
    };
    let resp = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes()).await;
    let _ = stream.flush().await;
}
