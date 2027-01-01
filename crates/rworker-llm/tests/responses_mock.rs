use std::collections::{HashMap, VecDeque};
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::StreamExt;
use rworker_llm::{
    LlmDriver, LlmError, LlmRequest, LlmStreamEvent, ResponsesClientConfig, ResponsesDriver,
};
use rworker_wire::{
    AssistantItem, NormalizedUsage, ReasoningSummaryPart, ToolCallOutput, TurnEntry,
    UserContentPart,
};
use serde_json::value::RawValue;
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio_util::sync::CancellationToken;

const SESSION_ID: &str = "11111111-2222-4333-8444-555555555555";
const MODEL: &str = "byr/deepseek-v4.1-flash-coder";
const API_KEY: &str = "sk-test-123";

#[derive(Debug, Clone)]
struct CapturedRequest {
    method: String,
    path: String,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

#[derive(Debug, Clone)]
enum Script {
    Http {
        status: u16,
        headers: Vec<(String, String)>,
        body: String,
    },
    Sse {
        chunks: Vec<(u64, String)>,
        keep_open: bool,
    },
    /// Drops the TCP connection immediately after reading the request without
    /// writing any HTTP response, simulating an abrupt upstream reset / EOF.
    DropConnection,
}

impl Script {
    fn http(status: u16, headers: &[(&str, &str)], body: &str) -> Self {
        Script::Http {
            status,
            headers: headers
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect(),
            body: body.to_string(),
        }
    }

    fn sse(chunks: Vec<(u64, String)>) -> Self {
        Script::Sse {
            chunks,
            keep_open: false,
        }
    }
}

struct MockServer {
    addr: SocketAddr,
    captured: Arc<Mutex<Vec<CapturedRequest>>>,
    scripts: Arc<Mutex<VecDeque<Script>>>,
    accept_task: tokio::task::JoinHandle<()>,
}

impl MockServer {
    async fn start(scripts: Vec<Script>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock HTTP listener");
        let addr = listener.local_addr().expect("mock listener address");
        let captured = Arc::new(Mutex::new(Vec::new()));
        let scripts = Arc::new(Mutex::new(scripts.into_iter().collect::<VecDeque<_>>()));

        let cap_loop = captured.clone();
        let scripts_loop = scripts.clone();
        let accept_task = tokio::spawn(async move {
            loop {
                let (mut stream, _) = match listener.accept().await {
                    Ok(pair) => pair,
                    Err(_) => break,
                };
                let cap = cap_loop.clone();
                let scr = scripts_loop.clone();
                tokio::spawn(async move {
                    let req = match read_http_request(&mut stream).await {
                        Ok(req) => req,
                        Err(_) => return,
                    };
                    cap.lock().unwrap().push(req);
                    let script = scr.lock().unwrap().pop_front();
                    match script {
                        Some(Script::Http {
                            status,
                            headers,
                            body,
                        }) => {
                            write_http_response(&mut stream, status, &headers, &body).await;
                        }
                        Some(Script::Sse { chunks, keep_open }) => {
                            write_sse_response(&mut stream, &chunks, keep_open).await;
                        }
                        Some(Script::DropConnection) => {
                            drop(stream);
                        }
                        None => {
                            write_http_response(
                                &mut stream,
                                500,
                                &[],
                                r#"{"error":{"code":"mock_no_script","message":"no queued mock script"}}"#,
                            )
                            .await;
                        }
                    }
                });
            }
        });

        Self {
            addr,
            captured,
            scripts,
            accept_task,
        }
    }

    fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    fn requests(&self) -> Vec<CapturedRequest> {
        self.captured.lock().unwrap().clone()
    }

    #[allow(dead_code)]
    fn push_script(&self, script: Script) {
        self.scripts.lock().unwrap().push_back(script);
    }
}

impl Drop for MockServer {
    fn drop(&mut self) {
        self.accept_task.abort();
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

async fn read_http_request(stream: &mut TcpStream) -> std::io::Result<CapturedRequest> {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    let header_end;
    loop {
        let n = stream.read(&mut tmp).await?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "EOF before HTTP headers completed",
            ));
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
            header_end = pos;
            break;
        }
    }

    let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut lines = head.split("\r\n");
    let request_line = lines.next().unwrap_or_default();
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid HTTP request line",
        ));
    }
    let method = parts[0].to_string();
    let path = parts[1].to_string();
    let mut headers = HashMap::new();
    for line in lines {
        if let Some((key, value)) = line.split_once(':') {
            headers.insert(
                key.trim().to_ascii_lowercase(),
                value.trim().to_string(),
            );
        }
    }

    let mut body = buf[header_end + 4..].to_vec();
    if let Some(length) = headers
        .get("content-length")
        .and_then(|v| v.parse::<usize>().ok())
    {
        while body.len() < length {
            let n = stream.read(&mut tmp).await?;
            if n == 0 {
                break;
            }
            body.extend_from_slice(&tmp[..n]);
        }
        body.truncate(length);
    } else if headers
        .get("transfer-encoding")
        .map(|v| v.to_ascii_lowercase().contains("chunked"))
        .unwrap_or(false)
    {
        body = read_chunked_body(stream, body).await?;
    }

    Ok(CapturedRequest {
        method,
        path,
        headers,
        body,
    })
}

async fn read_chunked_body(
    stream: &mut TcpStream,
    mut raw: Vec<u8>,
) -> std::io::Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut tmp = [0u8; 4096];
    loop {
        while !raw.windows(2).any(|w| w == b"\r\n") {
            let n = stream.read(&mut tmp).await?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "EOF while reading chunk size",
                ));
            }
            raw.extend_from_slice(&tmp[..n]);
        }
        let line_end = raw.windows(2).position(|w| w == b"\r\n").unwrap();
        let size_line = String::from_utf8_lossy(&raw[..line_end]).into_owned();
        let size_hex = size_line.split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(size_hex, 16).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid chunk size")
        })?;
        raw.drain(..line_end + 2);
        if size == 0 {
            break;
        }
        while raw.len() < size + 2 {
            let n = stream.read(&mut tmp).await?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "EOF while reading chunk body",
                ));
            }
            raw.extend_from_slice(&tmp[..n]);
        }
        out.extend_from_slice(&raw[..size]);
        raw.drain(..size + 2);
    }
    Ok(out)
}

fn status_reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        429 => "Too Many Requests",
        500 => "Internal Server Error",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        _ => "Status",
    }
}

async fn write_http_response(
    stream: &mut TcpStream,
    status: u16,
    headers: &[(String, String)],
    body: &str,
) {
    let mut head = format!("HTTP/1.1 {} {}\r\n", status, status_reason(status));
    let mut has_content_type = false;
    let mut has_content_length = false;
    for (key, value) in headers {
        if key.eq_ignore_ascii_case("content-type") {
            has_content_type = true;
        }
        if key.eq_ignore_ascii_case("content-length") {
            has_content_length = true;
        }
        head.push_str(&format!("{key}: {value}\r\n"));
    }
    if !has_content_type {
        head.push_str("Content-Type: application/json\r\n");
    }
    if !has_content_length {
        head.push_str(&format!("Content-Length: {}\r\n", body.len()));
    }
    head.push_str("Connection: close\r\n\r\n");
    if stream.write_all(head.as_bytes()).await.is_err() {
        return;
    }
    if stream.write_all(body.as_bytes()).await.is_err() {
        return;
    }
    let _ = stream.flush().await;
}

async fn write_sse_response(
    stream: &mut TcpStream,
    chunks: &[(u64, String)],
    keep_open: bool,
) {
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    if stream.write_all(head.as_bytes()).await.is_err() {
        return;
    }
    if stream.flush().await.is_err() {
        return;
    }
    for (delay_ms, chunk) in chunks {
        if *delay_ms > 0 {
            tokio::time::sleep(Duration::from_millis(*delay_ms)).await;
        }
        if stream.write_all(chunk.as_bytes()).await.is_err() {
            return;
        }
        if stream.flush().await.is_err() {
            return;
        }
    }
    if keep_open {
        tokio::time::sleep(Duration::from_secs(2)).await;
    }
}

fn sse_event(event_name: &str, payload: &str) -> String {
    format!("event: {event_name}\ndata: {payload}\n\n")
}

fn ev(event_name: &str, payload: Value) -> (u64, String) {
    (0, sse_event(event_name, &payload.to_string()))
}

fn minimal_chunks(
    response_id: &str,
    text: &str,
    input: u64,
    cached: u64,
    output: u64,
    reasoning: u64,
) -> Vec<(u64, String)> {
    vec![
        ev(
            "response.created",
            json!({
                "type": "response.created",
                "response": {"id": response_id, "status": "in_progress"}
            }),
        ),
        ev(
            "response.output_text.delta",
            json!({
                "type": "response.output_text.delta",
                "item_id": format!("msg_{response_id}"),
                "delta": text
            }),
        ),
        ev(
            "response.output_item.done",
            json!({
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "type": "message",
                    "id": format!("msg_{response_id}"),
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": text}]
                }
            }),
        ),
        ev(
            "response.completed",
            json!({
                "type": "response.completed",
                "response": {
                    "id": response_id,
                    "status": "completed",
                    "usage": {
                        "input_tokens": input,
                        "input_tokens_details": {"cached_tokens": cached},
                        "output_tokens": output,
                        "output_tokens_details": {"reasoning_tokens": reasoning}
                    }
                }
            }),
        ),
    ]
}

fn instructions() -> String {
    format!("You are concise.\n<!-- session_id: {SESSION_ID} -->")
}

fn tools_raw() -> Box<RawValue> {
    RawValue::from_string(
        r#"[{"type":"function","name":"read_file","description":"Read a file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"],"additionalProperties":false},"strict":false}]"#
            .to_string(),
    )
    .expect("valid frozen tools raw JSON")
}

fn base_request(history: Vec<TurnEntry>) -> LlmRequest {
    LlmRequest {
        session_id: SESSION_ID.to_string(),
        model: MODEL.to_string(),
        instructions: instructions(),
        history,
        tools_raw: tools_raw(),
        reasoning_effort: Some("high".to_string()),
        thinking_budget: None,
    }
}

fn user_turn() -> TurnEntry {
    TurnEntry::User {
        id: "user_turn_1".to_string(),
        client_message_id: Some("client_msg_1".to_string()),
        content: vec![
            UserContentPart::Text {
                text: "hello".to_string(),
            },
            UserContentPart::Image {
                mime_type: "image/png".to_string(),
                data_base64: "iVBORw0KGgo=".to_string(),
            },
        ],
        is_steer: false,
        timestamp_ms: 100,
    }
}

fn loopback_client() -> reqwest::Client {
    reqwest::Client::builder()
        .no_proxy()
        .connect_timeout(Duration::from_secs(5))
        .build()
        .expect("build loopback client")
}

fn driver_for(base_url: &str, bili: Option<String>, max_retries: u32) -> ResponsesDriver {
    let cfg = ResponsesClientConfig {
        upstream_base_url: base_url.to_string(),
        bili_proxy_url: bili,
        api_key: Some(API_KEY.to_string()),
        max_retries,
        connect_timeout_ms: 5_000,
    };
    ResponsesDriver::new(loopback_client(), loopback_client(), cfg)
}

async fn collect_ok(
    driver: &ResponsesDriver,
    req: LlmRequest,
) -> Result<Vec<LlmStreamEvent>, LlmError> {
    let mut stream = driver
        .stream_response(req, CancellationToken::new())
        .await?;
    let mut events = Vec::new();
    while let Some(item) = stream.next().await {
        match item {
            Ok(event) => events.push(event),
            Err(err) => return Err(err),
        }
    }
    Ok(events)
}

async fn expect_stream_error(driver: &ResponsesDriver, req: LlmRequest) -> LlmError {
    let mut stream = driver
        .stream_response(req, CancellationToken::new())
        .await
        .expect("HTTP request should succeed and return an SSE stream");
    let first = stream
        .next()
        .await
        .expect("fatal SSE error should be surfaced as a stream item");
    let err = first.expect_err("expected a fatal SSE error item");
    assert!(
        stream.next().await.is_none(),
        "stream must stop after a fatal error"
    );
    err
}

fn expect_completed(events: &[LlmStreamEvent]) -> (&str, &NormalizedUsage) {
    match events.last().expect("at least one stream event") {
        LlmStreamEvent::Completed {
            response_id,
            usage,
        } => (response_id.as_str(), usage),
        other => panic!("expected final Completed event, got {other:?}"),
    }
}

#[tokio::test]
async fn multi_turn_byte_fidelity_reasoning_and_parallel_tool_outputs() {
    let reasoning_item_raw = r#"{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"think hard"}],"encrypted_content":"enc_round1","status":"completed","z_extra":  7,"a_extra":{"x": 1,  "y":2}}"#;
    let function_call_done_raw = r#"{"type":"response.output_item.done","output_index":2,"item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"read_file","arguments":"{\"path\":   \"a.rs\"}","status":"completed"}}"#;

    let round1_chunks = vec![
        ev(
            "response.created",
            json!({
                "type": "response.created",
                "response": {"id": "resp_1", "status": "in_progress"}
            }),
        ),
        ev(
            "response.in_progress",
            json!({"type": "response.in_progress", "response": {"id": "resp_1"}}),
        ),
        ev(
            "response.output_item.added",
            json!({
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "type": "reasoning",
                    "id": "rs_1",
                    "summary": [],
                    "status": "in_progress"
                }
            }),
        ),
        ev(
            "response.reasoning_summary_text.delta",
            json!({
                "type": "response.reasoning_summary_text.delta",
                "item_id": "rs_1",
                "output_index": 0,
                "summary_index": 0,
                "delta": "think "
            }),
        ),
        ev(
            "response.reasoning_summary_text.delta",
            json!({
                "type": "response.reasoning_summary_text.delta",
                "item_id": "rs_1",
                "output_index": 0,
                "summary_index": 0,
                "delta": "hard"
            }),
        ),
        ev(
            "response.reasoning_text.delta",
            json!({
                "type": "response.reasoning_text.delta",
                "item_id": "rs_1",
                "output_index": 0,
                "content_index": 0,
                "delta": "raw"
            }),
        ),
        ev(
            "response.reasoning_summary_text.done",
            json!({
                "type": "response.reasoning_summary_text.done",
                "item_id": "rs_1",
                "text": "think hard"
            }),
        ),
        ev(
            "response.reasoning_summary_part.done",
            json!({
                "type": "response.reasoning_summary_part.done",
                "item_id": "rs_1"
            }),
        ),
        (
            0,
            sse_event(
                "response.output_item.done",
                &format!(
                    r#"{{"type":"response.output_item.done","output_index":0,"item":{reasoning_item_raw}}}"#
                ),
            ),
        ),
        ev(
            "response.output_item.added",
            json!({
                "type": "response.output_item.added",
                "output_index": 1,
                "item": {
                    "type": "message",
                    "id": "msg_1",
                    "status": "in_progress",
                    "role": "assistant",
                    "content": []
                }
            }),
        ),
        ev(
            "response.output_text.delta",
            json!({
                "type": "response.output_text.delta",
                "item_id": "msg_1",
                "output_index": 1,
                "content_index": 0,
                "delta": "Hel"
            }),
        ),
        ev(
            "response.output_text.delta",
            json!({
                "type": "response.output_text.delta",
                "item_id": "msg_1",
                "output_index": 1,
                "content_index": 0,
                "delta": "lo"
            }),
        ),
        ev(
            "response.output_text.done",
            json!({
                "type": "response.output_text.done",
                "item_id": "msg_1",
                "text": "Hello"
            }),
        ),
        (
            0,
            sse_event(
                "response.output_item.done",
                r#"{"type":"response.output_item.done","output_index":1,"item":{"type":"message","id":"msg_1","status":"completed","role":"assistant","content":[{"type":"output_text","text":"Hello","annotations":[]}]}}"#,
            ),
        ),
        ev(
            "response.output_item.added",
            json!({
                "type": "response.output_item.added",
                "output_index": 2,
                "item": {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_1",
                    "name": "read_file",
                    "arguments": "",
                    "status": "in_progress"
                }
            }),
        ),
        ev(
            "response.function_call_arguments.delta",
            json!({
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_1",
                "output_index": 2,
                "delta": "{\"path\":"
            }),
        ),
        ev(
            "response.function_call_arguments.delta",
            json!({
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_1",
                "output_index": 2,
                "delta": "\"a.rs\"}"
            }),
        ),
        ev(
            "response.function_call_arguments.done",
            json!({
                "type": "response.function_call_arguments.done",
                "item_id": "fc_1",
                "arguments": "{\"path\":\"a.rs\"}"
            }),
        ),
        (0, sse_event("response.output_item.done", function_call_done_raw)),
        ev("ping", json!({"type": "ping"})),
        ev(
            "response.completed",
            json!({
                "type": "response.completed",
                "response": {
                    "id": "resp_1",
                    "status": "completed",
                    "usage": {
                        "input_tokens": 1200,
                        "input_tokens_details": {"cached_tokens": 900},
                        "output_tokens": 250,
                        "output_tokens_details": {"reasoning_tokens": 60},
                        "total_tokens": 1450
                    }
                }
            }),
        ),
    ];

    let round2_chunks = minimal_chunks("resp_2", "done", 1500, 1200, 50, 0);
    let server = MockServer::start(vec![
        Script::sse(round1_chunks),
        Script::sse(round2_chunks),
    ])
    .await;
    let driver = driver_for(&format!("{}/v1", server.url()), None, 0);

    let history = vec![user_turn()];
    let events = collect_ok(&driver, base_request(history)).await.expect("round 1 stream");

    let mut saw_created = false;
    let mut reasoning_deltas = Vec::new();
    let mut text_deltas = Vec::new();
    let mut function_calls_added = Vec::new();
    let mut arg_deltas = Vec::new();
    let mut done_items = Vec::new();
    for event in &events {
        match event {
            LlmStreamEvent::ResponseCreated { response_id } => {
                assert_eq!(response_id, "resp_1");
                saw_created = true;
            }
            LlmStreamEvent::ReasoningDelta { item_id, delta } => {
                assert_eq!(item_id, "rs_1");
                reasoning_deltas.push(delta.as_str());
            }
            LlmStreamEvent::TextDelta { item_id, delta } => {
                assert_eq!(item_id, "msg_1");
                text_deltas.push(delta.as_str());
            }
            LlmStreamEvent::FunctionCallAdded {
                item_id,
                call_id,
                name,
            } => {
                function_calls_added.push((item_id.as_str(), call_id.as_str(), name.as_str()));
            }
            LlmStreamEvent::FunctionCallArgsDelta {
                item_id,
                call_id,
                delta,
            } => {
                arg_deltas.push((item_id.as_str(), call_id.as_str(), delta.as_str()));
            }
            LlmStreamEvent::ItemDone(item) => done_items.push(item.clone()),
            LlmStreamEvent::Completed { .. } => {}
        }
    }
    assert!(saw_created, "response.created must be observed");
    assert_eq!(reasoning_deltas, vec!["think ", "hard", "raw"]);
    assert_eq!(text_deltas, vec!["Hel", "lo"]);
    assert_eq!(
        function_calls_added,
        vec![("fc_1", "call_1", "read_file")]
    );
    assert_eq!(
        arg_deltas,
        vec![
            ("fc_1", "call_1", "{\"path\":"),
            ("fc_1", "call_1", "\"a.rs\"}")
        ]
    );
    assert_eq!(done_items.len(), 3, "reasoning, message, function_call");

    match &done_items[0] {
        AssistantItem::Reasoning {
            id,
            encrypted_content,
            summary,
            status,
            extra,
        } => {
            assert_eq!(id, "rs_1");
            assert_eq!(encrypted_content.as_deref(), Some("enc_round1"));
            assert_eq!(
                summary,
                &vec![ReasoningSummaryPart {
                    kind: "summary_text".to_string(),
                    text: "think hard".to_string(),
                }]
            );
            assert_eq!(status.as_deref(), Some("completed"));
            let keys: Vec<&str> = extra.keys().map(String::as_str).collect();
            assert_eq!(keys, vec!["z_extra", "a_extra"], "extra key order preserved");
            assert_eq!(extra.get("z_extra").unwrap().get(), "7");
            assert_eq!(
                extra.get("a_extra").unwrap().get(),
                r#"{"x": 1,  "y":2}"#,
                "nested raw extra bytes must be preserved"
            );
        }
        other => panic!("expected reasoning item, got {other:?}"),
    }
    match &done_items[1] {
        AssistantItem::Message { id, text, status } => {
            assert_eq!(id, "msg_1");
            assert_eq!(text, "Hello");
            assert_eq!(status.as_deref(), Some("completed"));
        }
        other => panic!("expected message item, got {other:?}"),
    }
    match &done_items[2] {
        AssistantItem::FunctionCall {
            id,
            call_id,
            name,
            arguments_raw,
        } => {
            assert_eq!(id, "fc_1");
            assert_eq!(call_id, "call_1");
            assert_eq!(name, "read_file");
            assert_eq!(
                arguments_raw.get(),
                r#""{\"path\":   \"a.rs\"}""#,
                "arguments raw string literal must be preserved exactly"
            );
            assert_eq!(
                rworker_wire::AssistantItem::decode_arguments_json_str(arguments_raw).unwrap(),
                r#"{"path":   "a.rs"}"#
            );
        }
        other => panic!("expected function_call item, got {other:?}"),
    }

    let (response_id, usage) = expect_completed(&events);
    assert_eq!(response_id, "resp_1");
    assert_eq!(
        usage,
        &NormalizedUsage {
            input_tokens: 1200,
            cached_input_tokens: 900,
            output_tokens: 250,
            reasoning_tokens: 60,
            total_context_tokens: 1200,
            context_window_max_tokens: None,
        }
    );

    // ---- Inspect captured round 1 request bytes and headers ----
    let requests = server.requests();
    assert_eq!(requests.len(), 1, "round 1 must issue exactly one HTTP request");
    let first = &requests[0];
    assert_eq!(first.method, "POST");
    assert_eq!(first.path, "/v1/responses");
    assert_eq!(
        first.headers.get("content-type").map(String::as_str),
        Some("application/json")
    );
    assert_eq!(
        first.headers.get("accept").map(String::as_str),
        Some("text/event-stream")
    );
    assert_eq!(
        first.headers.get("x-session-id").map(String::as_str),
        Some(SESSION_ID)
    );
    let expected_auth = format!("Bearer {API_KEY}");
    assert_eq!(
        first.headers.get("authorization").map(String::as_str),
        Some(expected_auth.as_str())
    );
    let expected_len = first.body.len().to_string();
    assert_eq!(
        first.headers.get("content-length").map(String::as_str),
        Some(expected_len.as_str()),
        "content-length must equal the exact body byte count"
    );

    let body1 = String::from_utf8(first.body.clone()).expect("request body is UTF-8 JSON");
    assert!(body1.starts_with(&format!("{{\"model\":\"{MODEL}\",\"instructions\":")));
    let pos = |needle: &str| {
        body1
            .find(needle)
            .unwrap_or_else(|| panic!("missing {needle:?} in request body: {body1}"))
    };
    let p_model = pos("\"model\":");
    let p_instructions = pos("\"instructions\":");
    let p_input = pos("\"input\":");
    let p_tools = pos("\"tools\":");
    let p_store = pos("\"store\":");
    let p_stream = pos("\"stream\":");
    let p_include = pos("\"include\":");
    let p_cache_key = pos("\"prompt_cache_key\":");
    let p_reasoning = pos("\"reasoning\":");
    assert!(
        p_model < p_instructions
            && p_instructions < p_input
            && p_input < p_tools
            && p_tools < p_store
            && p_store < p_stream
            && p_stream < p_include
            && p_include < p_cache_key
            && p_cache_key < p_reasoning,
        "top-level request key order must be model,instructions,input,tools,store,stream,include,prompt_cache_key,reasoning; body={body1}"
    );
    assert!(
        body1.contains(
            r#","store":false,"stream":true,"include":["reasoning.encrypted_content"],"prompt_cache_key":"11111111-2222-4333-8444-555555555555","reasoning":{"effort":"high","summary":"auto"}}"#
        ),
        "fixed request flags must be present in order; body={body1}"
    );
    assert!(!body1.contains("previous_response_id"));
    assert!(body1.contains(
        r#""tools":[{"type":"function","name":"read_file","description":"Read a file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"],"additionalProperties":false},"strict":false}]"#
    ));
    assert!(body1.contains(
        r#""input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"hello"},{"type":"input_image","image_url":"data:image/png;base64,iVBORw0KGgo="}]}]"#
    ));

    // ---- Round 2: replay reasoning + tool batch outputs ----
    let assistant_turn = TurnEntry::Assistant {
        id: "assistant_turn_1".to_string(),
        turn_id: "turn_1".to_string(),
        items: done_items.clone(),
        usage: None,
        timestamp_ms: 200,
    };
    let tool_turn = TurnEntry::ToolBatchResult {
        id: "tool_batch_1".to_string(),
        turn_id: "turn_1".to_string(),
        results: vec![
            ToolCallOutput {
                call_id: "call_1".to_string(),
                tool_name: "read_file".to_string(),
                content: "contents of a.rs".to_string(),
                is_error: false,
                truncated: false,
                spill_path: None,
            },
            ToolCallOutput {
                call_id: "call_2".to_string(),
                tool_name: "read_file".to_string(),
                content: "parallel other".to_string(),
                is_error: false,
                truncated: false,
                spill_path: None,
            },
        ],
        timestamp_ms: 300,
    };
    let history2 = vec![user_turn(), assistant_turn, tool_turn];
    let events2 = collect_ok(&driver, base_request(history2))
        .await
        .expect("round 2 stream");
    let (response_id2, usage2) = expect_completed(&events2);
    assert_eq!(response_id2, "resp_2");
    assert_eq!(usage2.total_context_tokens, 1500);
    assert_eq!(usage2.cached_input_tokens, 1200);
    assert_eq!(usage2.output_tokens, 50);
    assert_eq!(usage2.reasoning_tokens, 0);
    assert_eq!(usage2.input_tokens, 1500);

    let requests = server.requests();
    assert_eq!(requests.len(), 2, "round 2 must issue the second HTTP request");
    assert_eq!(
        requests[1].headers.get("x-session-id").map(String::as_str),
        Some(SESSION_ID)
    );
    let body2 = String::from_utf8(requests[1].body.clone()).expect("round 2 body UTF-8");
    assert!(!body2.contains("previous_response_id"));
    assert!(body2.contains(
        r#","store":false,"stream":true,"include":["reasoning.encrypted_content"],"prompt_cache_key":"11111111-2222-4333-8444-555555555555","reasoning":{"effort":"high","summary":"auto"}}"#
    ));
    assert!(
        body2.contains(
            r#"{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"think hard"}],"encrypted_content":"enc_round1","z_extra":7,"a_extra":{"x": 1,  "y":2}}"#
        ),
        "reasoning replay must include encrypted_content, omit status, keep extra order and exact bytes; body={body2}"
    );
    assert!(!body2.contains("\"status\""));
    assert!(body2.contains(
        r#"{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Hello"}]}"#
    ));
    assert!(body2.contains(
        r#"{"type":"function_call","id":"fc_1","call_id":"call_1","name":"read_file","arguments":"{\"path\":   \"a.rs\"}"}"#
    ));
    assert!(body2.contains(
        r#"{"type":"function_call_output","call_id":"call_1","output":"contents of a.rs"}"#
    ));
    assert!(body2.contains(
        r#"{"type":"function_call_output","call_id":"call_2","output":"parallel other"}"#
    ));

    let parsed: Value = serde_json::from_str(&body2).expect("round 2 body parses");
    let input = parsed["input"]
        .as_array()
        .expect("input must be a JSON array");
    assert_eq!(input.len(), 6, "user, reasoning, message, function_call, 2 tool outputs");
    assert_eq!(input[0]["role"], "user");
    assert_eq!(
        input[0]["content"][1]["image_url"],
        "data:image/png;base64,iVBORw0KGgo="
    );
    assert_eq!(input[1]["type"], "reasoning");
    assert_eq!(input[1]["encrypted_content"], "enc_round1");
    assert_eq!(input[1]["z_extra"], 7);
    assert_eq!(input[1]["a_extra"], json!({"x": 1, "y": 2}));
    assert!(input[1].get("status").is_none());
    assert_eq!(input[2]["type"], "message");
    assert_eq!(input[2]["role"], "assistant");
    assert_eq!(input[3]["type"], "function_call");
    assert_eq!(input[3]["arguments"], "{\"path\":   \"a.rs\"}");
    assert_eq!(input[4]["type"], "function_call_output");
    assert_eq!(input[4]["call_id"], "call_1");
    assert_eq!(input[5]["type"], "function_call_output");
    assert_eq!(input[5]["call_id"], "call_2");
}

#[tokio::test]
async fn bili_rewrite_uses_no_proxy_client_and_off_disables_proxy() {
    let server = MockServer::start(vec![
        Script::sse(minimal_chunks("resp_bili", "bili ok", 10, 0, 2, 0)),
        Script::sse(minimal_chunks("resp_direct", "direct ok", 11, 0, 3, 0)),
    ])
    .await;

    let lo = reqwest::Client::builder()
        .no_proxy()
        .connect_timeout(Duration::from_secs(5))
        .build()
        .expect("build no_proxy client");
    let ext = reqwest::Client::builder()
        .proxy(
            reqwest::Proxy::all("http://127.0.0.1:1")
                .expect("build unreachable proxy for external client"),
        )
        .connect_timeout(Duration::from_secs(5))
        .build()
        .expect("build external client");
    // Prove the external client actively routes through an unreachable proxy so
    // that success below depends on the loopback `.no_proxy()` client, without
    // mutating process-global environment variables in parallel tests.
    let ext_probe = ext
        .get(format!("{}/proxy-probe", server.url()))
        .send()
        .await;
    assert!(
        ext_probe.is_err(),
        "external client configured with an unreachable proxy must fail"
    );

    let cfg = ResponsesClientConfig {
        upstream_base_url: "https://llmgw.byr.ink/v1".to_string(),
        bili_proxy_url: Some(server.url()),
        api_key: Some("sk-bili".to_string()),
        max_retries: 0,
        connect_timeout_ms: 5_000,
    };
    let driver = ResponsesDriver::new(lo.clone(), ext.clone(), cfg);
    let events = collect_ok(&driver, base_request(vec![]))
        .await
        .expect("bili-routed stream must bypass proxy");
    assert_eq!(expect_completed(&events).0, "resp_bili");

    let requests = server.requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(
        requests[0].path, "/bili/https://llmgw.byr.ink/v1/responses",
        "bili endpoint rewrite must embed upstream base and /v1/responses"
    );
    assert_eq!(
        requests[0].headers.get("x-session-id").map(String::as_str),
        Some(SESSION_ID)
    );
    assert_eq!(
        requests[0].headers.get("authorization").map(String::as_str),
        Some("Bearer sk-bili")
    );

    // bili off/false must route directly to the normalized upstream endpoint.
    let cfg_off = ResponsesClientConfig {
        upstream_base_url: format!("{}/v1", server.url()),
        bili_proxy_url: Some("off".to_string()),
        api_key: Some("sk-direct".to_string()),
        max_retries: 0,
        connect_timeout_ms: 5_000,
    };
    let driver_off = ResponsesDriver::new(lo, ext, cfg_off);
    let events_off = collect_ok(&driver_off, base_request(vec![]))
        .await
        .expect("direct stream");
    assert_eq!(expect_completed(&events_off).0, "resp_direct");

    let requests = server.requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[1].path, "/v1/responses");
    assert_eq!(
        requests[1].headers.get("authorization").map(String::as_str),
        Some("Bearer sk-direct")
    );
}

#[tokio::test]
async fn retries_429_and_5xx_then_succeeds_with_identical_requests() {
    let server = MockServer::start(vec![
        Script::http(
            429,
            &[("retry-after-ms", "5")],
            r#"{"error":{"code":"rate_limit_exceeded","message":"slow down"}}"#,
        ),
        Script::http(
            500,
            &[],
            r#"{"error":{"type":"server_error","message":"upstream oops"}}"#,
        ),
        Script::sse(minimal_chunks("resp_after_retry", "recovered", 100, 20, 7, 1)),
    ])
    .await;
    let driver = driver_for(&server.url(), None, 2);
    let events = collect_ok(&driver, base_request(vec![]))
        .await
        .expect("retry sequence should eventually stream");
    let (response_id, usage) = expect_completed(&events);
    assert_eq!(response_id, "resp_after_retry");
    assert_eq!(usage.input_tokens, 100);
    assert_eq!(usage.cached_input_tokens, 20);
    assert_eq!(usage.output_tokens, 7);
    assert_eq!(usage.reasoning_tokens, 1);
    assert_eq!(usage.total_context_tokens, 100);

    let requests = server.requests();
    assert_eq!(requests.len(), 3, "two retries plus the successful attempt");
    for request in &requests {
        assert_eq!(request.method, "POST");
        assert_eq!(request.path, "/v1/responses");
        assert_eq!(request.body, requests[0].body, "retries must replay identical bytes");
        assert_eq!(
            request.headers.get("x-session-id").map(String::as_str),
            Some(SESSION_ID)
        );
    }
}

#[tokio::test]
async fn exhausted_retries_and_non_retryable_http_errors_are_classified() {
    let server = MockServer::start(vec![
        Script::http(
            502,
            &[],
            r#"{"error":{"code":"bad_gateway","message":"bad gw"}}"#,
        ),
        Script::http(
            502,
            &[],
            r#"{"error":{"code":"bad_gateway","message":"bad gw"}}"#,
        ),
        Script::http(
            400,
            &[],
            r#"{"error":{"code":"invalid_request_error","message":"bad request"}}"#,
        ),
    ])
    .await;
    let driver = driver_for(&server.url(), None, 1);

    let err = driver
        .stream_response(base_request(vec![]), CancellationToken::new())
        .await
        .err()
        .expect("exhausted retries must fail");
    match err {
        LlmError::HttpStatus {
            status,
            code,
            message,
            retryable,
            retry_after_ms,
        } => {
            assert_eq!(status, 502);
            assert_eq!(code.as_deref(), Some("bad_gateway"));
            assert_eq!(message, "bad gw");
            assert!(retryable);
            assert_eq!(retry_after_ms, None);
        }
        other => panic!("expected HttpStatus error, got {other:?}"),
    }
    assert_eq!(server.requests().len(), 2, "max_retries=1 means two attempts");

    let err2 = driver
        .stream_response(base_request(vec![]), CancellationToken::new())
        .await
        .err()
        .expect("non-retryable 400 must fail");
    match err2 {
        LlmError::HttpStatus {
            status,
            code,
            message,
            retryable,
            retry_after_ms,
        } => {
            assert_eq!(status, 400);
            assert_eq!(code.as_deref(), Some("invalid_request_error"));
            assert_eq!(message, "bad request");
            assert!(!retryable);
            assert_eq!(retry_after_ms, None);
        }
        other => panic!("expected HttpStatus error, got {other:?}"),
    }
    assert_eq!(server.requests().len(), 3, "400 must not be retried");
}

#[tokio::test]
async fn retries_transport_reset_and_503_circuit_open_with_gateway_backoff() {
    // 1. Abrupt TCP drop (simulating ECONNRESET / premature close) retries after ~3s gateway backoff.
    let reset_server = MockServer::start(vec![
        Script::DropConnection,
        Script::sse(minimal_chunks("resp_after_reset", "back online", 80, 0, 5, 0)),
    ])
    .await;
    let driver = driver_for(&reset_server.url(), None, 3);
    let started = std::time::Instant::now();
    let events = collect_ok(&driver, base_request(vec![]))
        .await
        .expect("transport reset should retry and recover");
    let elapsed = started.elapsed();
    let (response_id, _) = expect_completed(&events);
    assert_eq!(response_id, "resp_after_reset");
    assert_eq!(
        reset_server.requests().len(),
        2,
        "dropped connection must trigger retry"
    );
    assert!(
        elapsed >= Duration::from_millis(2_900),
        "gateway/transport retry 1 should wait >= 3s (got {elapsed:?})"
    );

    // 2. bili 503 circuit-open wait honors immediate cancellation during the 3s/8s/12s sleep.
    let circuit_server = MockServer::start(vec![
        Script::http(
            503,
            &[],
            r#"{"error":{"message":"circuit open, next probe +10s"}}"#,
        ),
        Script::sse(minimal_chunks("resp_never", "unused", 10, 0, 1, 0)),
    ])
    .await;
    let driver = driver_for(&circuit_server.url(), None, 3);
    let cancel = CancellationToken::new();
    let cancel_trigger = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(120)).await;
        cancel_trigger.cancel();
    });
    let started = std::time::Instant::now();
    let err = driver
        .stream_response(base_request(vec![]), cancel)
        .await
        .err()
        .expect("cancelled during 503 backoff must fail with Canceled");
    assert!(matches!(err, LlmError::Canceled), "expected Canceled, got {err:?}");
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "cancellation must interrupt 503 gateway backoff immediately"
    );
    assert_eq!(
        circuit_server.requests().len(),
        1,
        "cancelled 503 wait must not issue a second attempt"
    );
}

#[tokio::test]
async fn failed_incomplete_error_and_malformed_sse_events_surface_api_errors() {
    let server = MockServer::start(vec![
        Script::sse(vec![ev(
            "response.failed",
            json!({
                "type": "response.failed",
                "response": {
                    "id": "resp_fail",
                    "status": "failed",
                    "error": {
                        "code": "server_error",
                        "message": "upstream failed",
                        "retryable": true
                    }
                }
            }),
        )]),
        Script::sse(vec![ev(
            "response.incomplete",
            json!({
                "type": "response.incomplete",
                "response": {
                    "id": "resp_inc",
                    "status": "incomplete",
                    "incomplete_details": {"reason": "max_output_tokens"}
                }
            }),
        )]),
        Script::sse(vec![ev(
            "error",
            json!({
                "type": "error",
                "code": "invalid_prompt",
                "message": "bad prompt",
                "retryable": false
            }),
        )]),
        Script::sse(vec![(
            0,
            sse_event(
                "response.output_text.delta",
                r#"{"type":"response.output_text.delta","item_id":"m1","delta":"unterminated"#,
            ),
        )]),
    ])
    .await;
    let driver = driver_for(&server.url(), None, 0);

    match expect_stream_error(&driver, base_request(vec![])).await {
        LlmError::ApiError {
            code,
            message,
            retryable,
        } => {
            assert_eq!(code.as_deref(), Some("server_error"));
            assert_eq!(message, "upstream failed");
            assert!(retryable);
        }
        other => panic!("expected failed ApiError, got {other:?}"),
    }
    match expect_stream_error(&driver, base_request(vec![])).await {
        LlmError::ApiError {
            code,
            message,
            retryable,
        } => {
            assert_eq!(code.as_deref(), Some("incomplete"));
            assert!(message.contains("max_output_tokens"), "message={message}");
            assert!(!retryable);
        }
        other => panic!("expected incomplete ApiError, got {other:?}"),
    }
    match expect_stream_error(&driver, base_request(vec![])).await {
        LlmError::ApiError {
            code,
            message,
            retryable,
        } => {
            assert_eq!(code.as_deref(), Some("invalid_prompt"));
            assert_eq!(message, "bad prompt");
            assert!(!retryable);
        }
        other => panic!("expected error-event ApiError, got {other:?}"),
    }
    match expect_stream_error(&driver, base_request(vec![])).await {
        LlmError::Stream(message) => {
            assert!(
                message.contains("invalid Responses SSE JSON"),
                "message={message}"
            );
        }
        other => panic!("expected Stream error, got {other:?}"),
    }
    assert_eq!(server.requests().len(), 4);
}

#[tokio::test]
async fn completed_response_output_fallback_is_raw_byte_faithful_and_dedupes() {
    let dedup_message_raw = r#"{"type":"message","id":"m1","status":"completed","content":[{"type":"output_text","text":"Already done"}]}"#;
    let reasoning_out_raw = r#"{"type":"reasoning","id":"rs_out","summary":[{"type":"summary_text","text":"thought out"}],"encrypted_content":"enc_out","status":"completed","z_extra":  7,"a_extra":{"x": 1,  "y":2}}"#;
    let message_out_raw = r#"{"type":"message","id":"m2","status":"completed","content":[{"type":"output_text","text":"World"}]}"#;
    let function_out_raw = r#"{"type":"function_call","id":"fc_out","call_id":"call_out","name":"read_file","arguments":"{\"path\":   \"b.rs\", \"flag\":true}","status":"completed"}"#;
    let completed_data = format!(
        r#"{{"type":"response.completed","response":{{"status":"completed","usage":{{"input_tokens":30,"output_tokens":9,"output_tokens_details":{{"reasoning_tokens":2}}}},"output":[{reasoning_out_raw},{dedup_message_raw},{message_out_raw},{function_out_raw}]}}}}"#
    );
    let done_m1_data = format!(
        r#"{{"type":"response.output_item.done","output_index":0,"item":{dedup_message_raw}}}"#
    );
    let chunks = vec![
        ev(
            "response.created",
            json!({
                "type": "response.created",
                "response": {"id": "resp_out", "status": "in_progress"}
            }),
        ),
        ev(
            "response.output_text.delta",
            json!({
                "type": "response.output_text.delta",
                "item_id": "m1",
                "delta": "Already done"
            }),
        ),
        (0, sse_event("response.output_item.done", &done_m1_data)),
        (0, sse_event("response.completed", &completed_data)),
    ];
    let server = MockServer::start(vec![Script::sse(chunks)]).await;
    let driver = driver_for(&server.url(), None, 0);

    let events = collect_ok(&driver, base_request(vec![]))
        .await
        .expect("response.completed with response.output should stream");
    let done_items: Vec<&AssistantItem> = events
        .iter()
        .filter_map(|event| match event {
            LlmStreamEvent::ItemDone(item) => Some(item),
            _ => None,
        })
        .collect();
    assert_eq!(
        done_items.len(),
        4,
        "m1 must be emitted once via output_item.done; rs_out, m2, fc_out via completed fallback"
    );

    match done_items[0] {
        AssistantItem::Message { id, text, .. } => {
            assert_eq!(id, "m1");
            assert_eq!(text, "Already done");
        }
        other => panic!("expected deduplicated message m1 first, got {other:?}"),
    }
    match done_items[1] {
        AssistantItem::Reasoning {
            id,
            encrypted_content,
            summary,
            status,
            extra,
        } => {
            assert_eq!(id, "rs_out");
            assert_eq!(encrypted_content.as_deref(), Some("enc_out"));
            assert_eq!(status.as_deref(), Some("completed"));
            assert_eq!(summary.len(), 1);
            assert_eq!(summary[0].kind, "summary_text");
            assert_eq!(summary[0].text, "thought out");
            let keys: Vec<&str> = extra.keys().map(String::as_str).collect();
            assert_eq!(
                keys,
                vec!["z_extra", "a_extra"],
                "response.output reasoning extra must keep insertion order"
            );
            assert_eq!(extra["z_extra"].get().trim(), "7");
            assert_eq!(
                extra["a_extra"].get(),
                r#"{"x": 1,  "y":2}"#,
                "response.output reasoning extra raw bytes must survive completed finalization"
            );
        }
        other => panic!("expected reasoning rs_out second, got {other:?}"),
    }
    match done_items[2] {
        AssistantItem::Message { id, text, .. } => {
            assert_eq!(id, "m2");
            assert_eq!(text, "World");
        }
        other => panic!("expected message m2 third, got {other:?}"),
    }
    match done_items[3] {
        AssistantItem::FunctionCall {
            id,
            call_id,
            name,
            arguments_raw,
        } => {
            assert_eq!(id, "fc_out");
            assert_eq!(call_id, "call_out");
            assert_eq!(name, "read_file");
            assert_eq!(
                arguments_raw.get(),
                r#""{\"path\":   \"b.rs\", \"flag\":true}""#,
                "response.output function_call arguments_raw must remain byte-identical"
            );
        }
        other => panic!("expected function_call fc_out fourth, got {other:?}"),
    }

    let (response_id, usage) = expect_completed(&events);
    assert_eq!(
        response_id, "resp_out",
        "completed without response.id must preserve earlier response_id"
    );
    assert_eq!(usage.input_tokens, 30);
    assert_eq!(usage.output_tokens, 9);
    assert_eq!(usage.reasoning_tokens, 2);
    assert_eq!(usage.total_context_tokens, 30);
    assert_eq!(usage.cached_input_tokens, 0);
}

#[tokio::test]
async fn completed_without_output_finalizes_accumulated_deltas_and_done_events() {
    let chunks = vec![
        ev(
            "response.created",
            json!({
                "type": "response.created",
                "response": {"id": "resp_delta", "status": "in_progress"}
            }),
        ),
        ev(
            "response.output_text.delta",
            json!({
                "type": "response.output_text.delta",
                "item_id": "m_delta",
                "delta": "Hel"
            }),
        ),
        ev(
            "response.output_text.delta",
            json!({
                "type": "response.output_text.delta",
                "item_id": "m_delta",
                "delta": "lo"
            }),
        ),
        ev(
            "response.output_text.done",
            json!({
                "type": "response.output_text.done",
                "item_id": "m_delta",
                "text": "Hello!"
            }),
        ),
        ev(
            "response.reasoning_summary_text.delta",
            json!({
                "type": "response.reasoning_summary_text.delta",
                "item_id": "rs_delta",
                "summary_index": 0,
                "delta": "think "
            }),
        ),
        ev(
            "response.reasoning_summary_text.delta",
            json!({
                "type": "response.reasoning_summary_text.delta",
                "item_id": "rs_delta",
                "summary_index": 0,
                "delta": "more"
            }),
        ),
        ev(
            "response.reasoning_summary_text.done",
            json!({
                "type": "response.reasoning_summary_text.done",
                "item_id": "rs_delta",
                "summary_index": 0,
                "text": "think more"
            }),
        ),
        ev(
            "response.reasoning_summary_part.done",
            json!({
                "type": "response.reasoning_summary_part.done",
                "item_id": "rs_delta",
                "summary_index": 0,
                "part": {"type": "summary_text", "text": "think more"}
            }),
        ),
        ev(
            "response.output_item.added",
            json!({
                "type": "response.output_item.added",
                "output_index": 2,
                "item": {
                    "type": "function_call",
                    "id": "fc_delta",
                    "call_id": "call_delta",
                    "name": "write_file"
                }
            }),
        ),
        ev(
            "response.function_call_arguments.delta",
            json!({
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_delta",
                "call_id": "call_delta",
                "delta": "{\"path\":"
            }),
        ),
        ev(
            "response.function_call_arguments.delta",
            json!({
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_delta",
                "delta": "\"c.rs\"}"
            }),
        ),
        ev(
            "response.function_call_arguments.done",
            json!({
                "type": "response.function_call_arguments.done",
                "item_id": "fc_delta",
                "arguments": "{\"path\":   \"c.rs\"}"
            }),
        ),
        ev(
            "response.output_item.added",
            json!({
                "type": "response.output_item.added",
                "output_index": 3,
                "item": {
                    "type": "function_call",
                    "id": "fc_delta2",
                    "call_id": "call_delta2",
                    "name": "read_file"
                }
            }),
        ),
        ev(
            "response.function_call_arguments.delta",
            json!({
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_delta2",
                "delta": "{\"path\":"
            }),
        ),
        ev(
            "response.function_call_arguments.delta",
            json!({
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_delta2",
                "delta": "\"d.rs\"}"
            }),
        ),
        ev(
            "response.completed",
            json!({
                "type": "response.completed",
                "response": {
                    "id": "resp_delta",
                    "status": "completed",
                    "usage": {"input_tokens": 20, "output_tokens": 5}
                }
            }),
        ),
    ];
    let server = MockServer::start(vec![Script::sse(chunks)]).await;
    let driver = driver_for(&server.url(), None, 0);

    let events = collect_ok(&driver, base_request(vec![]))
        .await
        .expect("completed without response.output should finalize accumulated deltas");
    let added_calls: Vec<(&str, &str, &str)> = events
        .iter()
        .filter_map(|event| match event {
            LlmStreamEvent::FunctionCallAdded {
                item_id,
                call_id,
                name,
            } => Some((item_id.as_str(), call_id.as_str(), name.as_str())),
            _ => None,
        })
        .collect();
    assert_eq!(
        added_calls,
        vec![
            ("fc_delta", "call_delta", "write_file"),
            ("fc_delta2", "call_delta2", "read_file")
        ]
    );

    let done_items: Vec<&AssistantItem> = events
        .iter()
        .filter_map(|event| match event {
            LlmStreamEvent::ItemDone(item) => Some(item),
            _ => None,
        })
        .collect();
    assert_eq!(
        done_items.len(),
        4,
        "message, reasoning, and both function_call items must be finalized before Completed"
    );
    match done_items[0] {
        AssistantItem::Message { id, text, .. } => {
            assert_eq!(id, "m_delta");
            assert_eq!(text, "Hello!", "output_text.done text must finalize the message");
        }
        other => panic!("expected message m_delta first, got {other:?}"),
    }
    match done_items[1] {
        AssistantItem::Reasoning {
            id,
            encrypted_content,
            summary,
            status,
            extra,
        } => {
            assert_eq!(id, "rs_delta");
            assert_eq!(encrypted_content, &None);
            assert_eq!(status, &None);
            assert!(extra.is_empty());
            assert_eq!(summary.len(), 1);
            assert_eq!(summary[0].kind, "summary_text");
            assert_eq!(summary[0].text, "think more");
        }
        other => panic!("expected reasoning rs_delta second, got {other:?}"),
    }
    match done_items[2] {
        AssistantItem::FunctionCall {
            id,
            call_id,
            name,
            arguments_raw,
        } => {
            assert_eq!(id, "fc_delta");
            assert_eq!(call_id, "call_delta");
            assert_eq!(name, "write_file");
            assert_eq!(
                arguments_raw.get(),
                r#""{\"path\":   \"c.rs\"}""#,
                "function_call_arguments.done must override accumulated arguments"
            );
        }
        other => panic!("expected function_call fc_delta third, got {other:?}"),
    }
    match done_items[3] {
        AssistantItem::FunctionCall {
            id,
            call_id,
            name,
            arguments_raw,
        } => {
            assert_eq!(id, "fc_delta2");
            assert_eq!(call_id, "call_delta2");
            assert_eq!(name, "read_file");
            assert_eq!(
                arguments_raw.get(),
                r#""{\"path\":\"d.rs\"}""#,
                "accumulated function_call_arguments.delta must become arguments_raw"
            );
        }
        other => panic!("expected function_call fc_delta2 fourth, got {other:?}"),
    }

    let (response_id, usage) = expect_completed(&events);
    assert_eq!(response_id, "resp_delta");
    assert_eq!(usage.input_tokens, 20);
    assert_eq!(usage.output_tokens, 5);
    assert_eq!(usage.total_context_tokens, 20);
}

#[tokio::test]
async fn sse_event_name_fallback_and_premature_eof_surfaces_stream_error() {
    let server = MockServer::start(vec![
        Script::sse(vec![
            (
                0,
                sse_event(
                    "response.created",
                    r#"{"response":{"id":"resp_legacy","status":"in_progress"}}"#,
                ),
            ),
            (
                0,
                sse_event(
                    "response.output_text.delta",
                    r#"{"item_id":"m1","delta":"a"}"#,
                ),
            ),
            ev(
                "response.in_progress",
                json!({"type": "response.in_progress", "response": {"id": "resp_legacy"}}),
            ),
            (0, sse_event("ping", "{}")),
            (
                0,
                sse_event(
                    "response.completed",
                    r#"{"response":{"id":"resp_legacy","status":"completed","usage":{"input_tokens":10,"output_tokens":2}}}"#,
                ),
            ),
        ]),
        Script::sse(vec![
            ev(
                "response.created",
                json!({
                    "type": "response.created",
                    "response": {"id": "resp_eof", "status": "in_progress"}
                }),
            ),
        ]),
        Script::sse(vec![]),
        Script::http(
            200,
            &[("content-type", "application/json")],
            r#"{"error":{"code":"invalid_api_key","message":"bad key"}}"#,
        ),
    ])
    .await;
    let driver = driver_for(&server.url(), None, 0);

    let events = collect_ok(&driver, base_request(vec![]))
        .await
        .expect("fallback-named SSE events should stream");
    assert!(matches!(
        events.first(),
        Some(LlmStreamEvent::ResponseCreated { response_id }) if response_id == "resp_legacy"
    ));
    assert!(matches!(
        events.get(1),
        Some(LlmStreamEvent::TextDelta { item_id, delta }) if item_id == "m1" && delta == "a"
    ));
    let (response_id, usage) = expect_completed(&events);
    assert_eq!(response_id, "resp_legacy");
    assert_eq!(
        usage,
        &NormalizedUsage {
            input_tokens: 10,
            cached_input_tokens: 0,
            output_tokens: 2,
            reasoning_tokens: 0,
            total_context_tokens: 10,
            context_window_max_tokens: None,
        }
    );

    let mut stream_eof = driver
        .stream_response(base_request(vec![]), CancellationToken::new())
        .await
        .expect("HTTP request for truncated stream should start");
    let first_eof = stream_eof
        .next()
        .await
        .expect("truncated stream must first yield response.created")
        .expect("response.created event ok");
    assert!(matches!(
        first_eof,
        LlmStreamEvent::ResponseCreated { response_id } if response_id == "resp_eof"
    ));
    let eof_err = stream_eof
        .next()
        .await
        .expect("premature EOF without response.completed must surface an error item");
    match eof_err {
        Err(LlmError::Stream(message)) => {
            assert!(
                message.contains("response.completed"),
                "stream error must mention response.completed, message={message}"
            );
        }
        other => panic!("expected Stream error for premature EOF, got {other:?}"),
    }
    assert!(
        stream_eof.next().await.is_none(),
        "stream must stop after premature EOF error"
    );

    let mut empty_stream = driver
        .stream_response(base_request(vec![]), CancellationToken::new())
        .await
        .expect("empty 200 HTTP body still yields a stream wrapper");
    let empty_item = empty_stream
        .next()
        .await
        .expect("empty SSE body must not fabricate a successful completion");
    assert!(
        matches!(empty_item, Err(LlmError::Stream(_))),
        "empty SSE body must yield LlmError::Stream, got {empty_item:?}"
    );
    assert!(empty_stream.next().await.is_none());

    let mut json_stream = driver
        .stream_response(base_request(vec![]), CancellationToken::new())
        .await
        .expect("non-SSE 200 JSON body still yields a stream wrapper");
    let json_item = json_stream
        .next()
        .await
        .expect("non-SSE 200 JSON body must surface an error");
    match json_item {
        Err(LlmError::Stream(_)) | Err(LlmError::ApiError { .. }) => {}
        other => panic!(
            "non-SSE 200 JSON error body must not fabricate completion, got {other:?}"
        ),
    }
    assert!(json_stream.next().await.is_none());
}

#[tokio::test]
async fn cancellation_prevents_request_and_interrupts_live_stream() {
    let mut chunks = vec![ev(
        "response.created",
        json!({
            "type": "response.created",
            "response": {"id": "resp_cancel", "status": "in_progress"}
        }),
    )];
    chunks.push((
        300,
        sse_event(
            "response.completed",
            r#"{"type":"response.completed","response":{"id":"resp_cancel","status":"completed","usage":{"input_tokens":1,"output_tokens":1}}}"#,
        ),
    ));
    let server = MockServer::start(vec![Script::sse(chunks)]).await;
    let driver = driver_for(&server.url(), None, 0);

    let cancelled = CancellationToken::new();
    cancelled.cancel();
    let result = driver
        .stream_response(base_request(vec![]), cancelled)
        .await;
    assert!(
        matches!(result, Err(LlmError::Canceled)),
        "pre-canceled token must fail before issuing a request"
    );
    assert!(
        server.requests().is_empty(),
        "pre-canceled stream must not issue any HTTP request"
    );

    let token = CancellationToken::new();
    let mut stream = driver
        .stream_response(base_request(vec![]), token.clone())
        .await
        .expect("live request");
    let first = stream
        .next()
        .await
        .expect("first event")
        .expect("first event ok");
    assert!(matches!(
        first,
        LlmStreamEvent::ResponseCreated { response_id } if response_id == "resp_cancel"
    ));
    assert_eq!(server.requests().len(), 1);

    token.cancel();
    let next = tokio::time::timeout(Duration::from_secs(1), stream.next())
        .await
        .expect("cancellation must interrupt promptly");
    assert!(
        matches!(next, Some(Err(LlmError::Canceled))),
        "mid-stream cancel must yield Canceled, got {next:?}"
    );
    assert!(stream.next().await.is_none());
}

#[tokio::test]
async fn cancellation_preempts_buffered_events_before_yielding_completed() {
    let chunks = vec![
        ev(
            "response.created",
            json!({
                "type": "response.created",
                "response": {"id": "resp_buffered", "status": "in_progress"}
            }),
        ),
        ev(
            "response.completed",
            json!({
                "type": "response.completed",
                "response": {
                    "id": "resp_buffered",
                    "status": "completed",
                    "usage": {"input_tokens": 4, "output_tokens": 2}
                }
            }),
        ),
    ];
    let server = MockServer::start(vec![Script::sse(chunks)]).await;
    let driver = driver_for(&server.url(), None, 0);

    let token = CancellationToken::new();
    let mut stream = driver
        .stream_response(base_request(vec![]), token.clone())
        .await
        .expect("live request");
    let first = stream
        .next()
        .await
        .expect("first event")
        .expect("first event ok");
    assert!(matches!(
        first,
        LlmStreamEvent::ResponseCreated { response_id } if response_id == "resp_buffered"
    ));

    // Give the mock server time to flush response.completed into the client's
    // buffered SSE stream, then cancel before polling the next item.
    tokio::time::sleep(Duration::from_millis(25)).await;
    token.cancel();
    let next = tokio::time::timeout(Duration::from_secs(1), stream.next())
        .await
        .expect("cancellation must preempt buffered events promptly");
    assert!(
        matches!(next, Some(Err(LlmError::Canceled))),
        "cancellation must deterministically preempt buffered Completed, got {next:?}"
    );
    assert!(stream.next().await.is_none());
}
