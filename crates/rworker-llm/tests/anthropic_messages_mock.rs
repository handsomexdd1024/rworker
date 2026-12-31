use std::collections::{HashMap, VecDeque};
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::StreamExt;
use rworker_llm::{
    AnthropicMessagesClientConfig, AnthropicMessagesDriver, LlmDriver, LlmError, LlmRequest,
    LlmStreamEvent, ANTHROPIC_API_VERSION, DEFAULT_ANTHROPIC_MAX_TOKENS,
};
use rworker_wire::{AssistantItem, NormalizedUsage, ToolCallOutput, TurnEntry, UserContentPart};
use serde_json::value::RawValue;
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio_util::sync::CancellationToken;

const SESSION_ID: &str = "11111111-2222-4333-8444-555555555555";
const MODEL: &str = "claude-mock-test";
const API_KEY: &str = "sk-ant-mock-test";

// ---------------------------------------------------------------------------
// Mock HTTP/SSE server
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct CapturedRequest {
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
    },
}

impl Script {
    fn http(status: u16, headers: &[(&str, &str)], body: &str) -> Self {
        Self::Http {
            status,
            headers: headers
                .iter()
                .map(|(key, value)| (key.to_string(), value.to_string()))
                .collect(),
            body: body.to_string(),
        }
    }

    fn sse(chunks: Vec<(u64, String)>) -> Self {
        Self::Sse { chunks }
    }
}

struct MockServer {
    addr: SocketAddr,
    captured: Arc<Mutex<Vec<CapturedRequest>>>,
    accept_task: tokio::task::JoinHandle<()>,
}

impl MockServer {
    async fn start(scripts: Vec<Script>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind Anthropic mock listener");
        let addr = listener.local_addr().expect("Anthropic mock address");
        let captured = Arc::new(Mutex::new(Vec::new()));
        let scripts = Arc::new(Mutex::new(scripts.into_iter().collect::<VecDeque<_>>()));
        let captured_loop = captured.clone();
        let scripts_loop = scripts.clone();
        let accept_task = tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let captured = captured_loop.clone();
                let scripts = scripts_loop.clone();
                tokio::spawn(async move {
                    let Ok(request) = read_http_request(&mut stream).await else {
                        return;
                    };
                    captured.lock().unwrap().push(request);
                    let script = scripts.lock().unwrap().pop_front();
                    match script {
                        Some(Script::Http {
                            status,
                            headers,
                            body,
                        }) => write_http_response(&mut stream, status, &headers, &body).await,
                        Some(Script::Sse { chunks }) => {
                            write_sse_response(&mut stream, &chunks).await
                        }
                        None => {
                            write_http_response(
                                &mut stream,
                                500,
                                &[],
                                r#"{"type":"error","error":{"type":"api_error","message":"no queued Anthropic mock script"}}"#,
                            )
                            .await
                        }
                    }
                });
            }
        });
        Self {
            addr,
            captured,
            accept_task,
        }
    }

    fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    fn requests(&self) -> Vec<CapturedRequest> {
        self.captured.lock().unwrap().clone()
    }
}

impl Drop for MockServer {
    fn drop(&mut self) {
        self.accept_task.abort();
    }
}

async fn read_http_request(stream: &mut TcpStream) -> std::io::Result<CapturedRequest> {
    let mut bytes = Vec::new();
    let mut buffer = [0u8; 4096];
    let header_end = loop {
        let count = stream.read(&mut buffer).await?;
        if count == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "EOF before request headers",
            ));
        }
        bytes.extend_from_slice(&buffer[..count]);
        if let Some(position) = bytes.windows(4).position(|window| window == b"\r\n\r\n") {
            break position;
        }
    };
    let head = String::from_utf8_lossy(&bytes[..header_end]);
    let mut lines = head.split("\r\n");
    let request_line = lines.next().unwrap_or_default();
    let path = request_line
        .split_whitespace()
        .nth(1)
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid request"))?
        .to_string();
    let mut headers = HashMap::new();
    for line in lines {
        if let Some((key, value)) = line.split_once(':') {
            headers.insert(key.trim().to_ascii_lowercase(), value.trim().to_string());
        }
    }
    let mut body = bytes[header_end + 4..].to_vec();
    let length = headers
        .get("content-length")
        .and_then(|value| value.parse::<usize>().ok())
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Anthropic mock requires content-length requests",
            )
        })?;
    while body.len() < length {
        let count = stream.read(&mut buffer).await?;
        if count == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "EOF before request body completed",
            ));
        }
        body.extend_from_slice(&buffer[..count]);
    }
    body.truncate(length);
    Ok(CapturedRequest {
        path,
        headers,
        body,
    })
}

async fn write_http_response(
    stream: &mut TcpStream,
    status: u16,
    headers: &[(String, String)],
    body: &str,
) {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        429 => "Too Many Requests",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        529 => "Overloaded",
        _ => "Status",
    };
    let mut head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    );
    for (key, value) in headers {
        head.push_str(&format!("{key}: {value}\r\n"));
    }
    head.push_str("\r\n");
    if stream.write_all(head.as_bytes()).await.is_err() {
        return;
    }
    let _ = stream.write_all(body.as_bytes()).await;
    let _ = stream.flush().await;
}

async fn write_sse_response(stream: &mut TcpStream, chunks: &[(u64, String)]) {
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    if stream.write_all(head.as_bytes()).await.is_err() {
        return;
    }
    let _ = stream.flush().await;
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
}

// ---------------------------------------------------------------------------
// Anthropic SSE event helpers
// ---------------------------------------------------------------------------

fn data(value: Value) -> (u64, String) {
    (0, format!("data: {value}\n\n"))
}

fn delayed_data(delay_ms: u64, value: Value) -> (u64, String) {
    (delay_ms, format!("data: {value}\n\n"))
}

fn event_only(event: &str, value: Value) -> (u64, String) {
    (0, format!("event: {event}\ndata: {value}\n\n"))
}

fn raw_data(payload: &str) -> (u64, String) {
    (0, format!("data: {payload}\n\n"))
}

fn message_start(
    id: &str,
    input_tokens: u64,
    cache_creation_input_tokens: u64,
    cache_read_input_tokens: u64,
    output_tokens: u64,
) -> Value {
    json!({
        "type": "message_start",
        "message": {
            "id": id,
            "type": "message",
            "role": "assistant",
            "model": MODEL,
            "content": [],
            "stop_reason": null,
            "stop_sequence": null,
            "usage": {
                "input_tokens": input_tokens,
                "cache_creation_input_tokens": cache_creation_input_tokens,
                "cache_read_input_tokens": cache_read_input_tokens,
                "output_tokens": output_tokens
            }
        }
    })
}

fn content_block_start(index: usize, content_block: Value) -> Value {
    json!({
        "type": "content_block_start",
        "index": index,
        "content_block": content_block
    })
}

fn content_block_delta(index: usize, delta: Value) -> Value {
    json!({
        "type": "content_block_delta",
        "index": index,
        "delta": delta
    })
}

fn content_block_stop(index: usize) -> Value {
    json!({"type": "content_block_stop", "index": index})
}

fn message_delta(stop_reason: &str, output_tokens: u64) -> Value {
    json!({
        "type": "message_delta",
        "delta": {"stop_reason": stop_reason, "stop_sequence": null},
        "usage": {"output_tokens": output_tokens}
    })
}

fn message_stop() -> Value {
    json!({"type": "message_stop"})
}

fn minimal_chunks(id: &str, text: &str) -> Vec<(u64, String)> {
    vec![
        data(message_start(id, 10, 0, 0, 1)),
        data(content_block_start(0, json!({"type": "text", "text": ""}))),
        data(content_block_delta(
            0,
            json!({"type": "text_delta", "text": text}),
        )),
        data(content_block_stop(0)),
        data(message_delta("end_turn", 5)),
        data(message_stop()),
    ]
}

// ---------------------------------------------------------------------------
// Request / driver helpers
// ---------------------------------------------------------------------------

fn tools_raw() -> Box<RawValue> {
    RawValue::from_string(
        r#"[{"type":"function","name":"read_file","description":"Read a file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"],  "additionalProperties":false},"strict":false},{"type":"function","name":"write_file","description":"","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}}},"strict":false}]"#.to_string(),
    )
    .expect("valid frozen tools")
}

fn empty_tools_raw() -> Box<RawValue> {
    RawValue::from_string("[]".to_string()).expect("valid empty tools")
}

fn user_turn() -> TurnEntry {
    TurnEntry::User {
        id: "user_1".to_string(),
        client_message_id: Some("client_1".to_string()),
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
        timestamp_ms: 1,
    }
}

fn request(history: Vec<TurnEntry>) -> LlmRequest {
    LlmRequest {
        session_id: SESSION_ID.to_string(),
        model: MODEL.to_string(),
        instructions: "You are concise.\n<!-- session_id: test -->".to_string(),
        history,
        tools_raw: tools_raw(),
        reasoning_effort: Some("high".to_string()),
        thinking_budget: None,
    }
}

fn client() -> reqwest::Client {
    reqwest::Client::builder()
        .no_proxy()
        .connect_timeout(Duration::from_secs(5))
        .build()
        .expect("build Anthropic mock client")
}

fn driver_for(
    base_url: &str,
    bili: Option<String>,
    max_retries: u32,
) -> AnthropicMessagesDriver {
    AnthropicMessagesDriver::new(
        client(),
        client(),
        AnthropicMessagesClientConfig {
            upstream_base_url: base_url.to_string(),
            bili_proxy_url: bili,
            api_key: Some(API_KEY.to_string()),
            max_retries,
            connect_timeout_ms: 5_000,
            max_tokens: None,
        },
    )
}

async fn collect_ok(
    driver: &AnthropicMessagesDriver,
    request: LlmRequest,
) -> Result<Vec<LlmStreamEvent>, LlmError> {
    let mut stream = driver
        .stream_response(request, CancellationToken::new())
        .await?;
    let mut events = Vec::new();
    while let Some(item) = stream.next().await {
        events.push(item?);
    }
    Ok(events)
}

async fn expect_stream_error(
    driver: &AnthropicMessagesDriver,
    request: LlmRequest,
) -> LlmError {
    let mut stream = driver
        .stream_response(request, CancellationToken::new())
        .await
        .expect("HTTP 200 should return stream");
    let result = loop {
        match stream.next().await {
            Some(Ok(_)) => continue,
            Some(Err(err)) => break err,
            None => panic!("stream ended without expected error"),
        }
    };
    let trailing = stream.next().await;
    assert!(trailing.is_none(), "event after {result:?}: {trailing:?}");
    result
}

fn completed(events: &[LlmStreamEvent]) -> (&str, &NormalizedUsage) {
    match events.last().expect("at least one event") {
        LlmStreamEvent::Completed { response_id, usage } => (response_id, usage),
        other => panic!("expected Completed, got {other:?}"),
    }
}

fn top_level_keys(body: &[u8]) -> Vec<String> {
    let mut keys = Vec::new();
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    let mut string_start = 0usize;
    let mut i = 0usize;
    while i < body.len() {
        let byte = body[i];
        if in_string {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_string = false;
                if depth == 1 {
                    let mut next = i + 1;
                    while next < body.len() && body[next].is_ascii_whitespace() {
                        next += 1;
                    }
                    if next < body.len() && body[next] == b':' {
                        keys.push(String::from_utf8_lossy(&body[string_start..i]).to_string());
                    }
                }
            }
            i += 1;
            continue;
        }
        match byte {
            b'"' => {
                in_string = true;
                string_start = i + 1;
            }
            b'{' | b'[' => depth += 1,
            b'}' | b']' => depth = depth.saturating_sub(1),
            _ => {}
        }
        i += 1;
    }
    keys
}

fn assert_top_level_order(body: &[u8], expected: &[&str]) {
    let keys = top_level_keys(body);
    let expected: Vec<String> = expected.iter().map(|key| key.to_string()).collect();
    assert_eq!(keys, expected, "unexpected top-level JSON key order");
}

fn parsed_body(request: &CapturedRequest) -> Value {
    serde_json::from_slice(&request.body).expect("request body is valid JSON")
}

fn assert_anthropic_headers(request: &CapturedRequest) {
    assert!(
        !request.headers.contains_key("authorization"),
        "Anthropic driver must never send Authorization: Bearer"
    );
    assert_eq!(
        request.headers.get("content-type").map(String::as_str),
        Some("application/json")
    );
    assert_eq!(
        request.headers.get("accept").map(String::as_str),
        Some("text/event-stream")
    );
    assert_eq!(
        request.headers.get("anthropic-version").map(String::as_str),
        Some(ANTHROPIC_API_VERSION)
    );
    assert_eq!(
        request.headers.get("x-api-key").map(String::as_str),
        Some(API_KEY)
    );
    assert_eq!(
        request.headers.get("x-session-id").map(String::as_str),
        Some(SESSION_ID)
    );
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[tokio::test]
async fn anthropic_request_headers_ordering_tools_usage_and_multi_turn_replay() {
    let round1_chunks = vec![
        data(message_start("msg_round1", 100, 20, 30, 1)),
        data(json!({"type": "ping"})),
        data(content_block_start(
            0,
            json!({"type": "thinking", "thinking": "", "signature": ""}),
        )),
        data(content_block_delta(
            0,
            json!({"type": "thinking_delta", "thinking": "plan "}),
        )),
        data(content_block_delta(
            0,
            json!({"type": "thinking_delta", "thinking": "more"}),
        )),
        data(content_block_delta(
            0,
            json!({"type": "signature_delta", "signature": "sig-part-"}),
        )),
        data(content_block_delta(
            0,
            json!({"type": "signature_delta", "signature": "xyz"}),
        )),
        data(content_block_stop(0)),
        data(content_block_start(1, json!({"type": "text", "text": ""}))),
        data(content_block_delta(
            1,
            json!({"type": "text_delta", "text": "Hel"}),
        )),
        data(content_block_delta(
            1,
            json!({"type": "text_delta", "text": "lo"}),
        )),
        data(content_block_stop(1)),
        data(content_block_start(
            2,
            json!({"type": "tool_use", "id": "call_a", "name": "read_file", "input": {}}),
        )),
        data(content_block_delta(
            2,
            json!({"type": "input_json_delta", "partial_json": "{\"path\":"}),
        )),
        data(content_block_delta(
            2,
            json!({"type": "input_json_delta", "partial_json": "\"a.rs\"}"}),
        )),
        data(content_block_stop(2)),
        data(message_delta("tool_use", 50)),
        data(message_stop()),
    ];
    let round2_chunks = vec![
        data(message_start("msg_round2", 200, 0, 150, 1)),
        data(content_block_start(
            0,
            json!({"type": "redacted_thinking", "data": "encdata"}),
        )),
        data(content_block_stop(0)),
        data(content_block_start(1, json!({"type": "text", "text": ""}))),
        data(content_block_delta(
            1,
            json!({"type": "text_delta", "text": "done"}),
        )),
        data(content_block_stop(1)),
        data(message_delta("end_turn", 20)),
        data(message_stop()),
    ];
    let round3_chunks = minimal_chunks("msg_round3", "again");
    let server = MockServer::start(vec![
        Script::sse(round1_chunks),
        Script::sse(round2_chunks),
        Script::sse(round3_chunks),
    ])
    .await;
    let driver = driver_for(&format!("{}/v1", server.url()), None, 0);

    let events = collect_ok(&driver, request(vec![user_turn()]))
        .await
        .expect("round 1 Anthropic stream");
    assert!(matches!(
        events.first(),
        Some(LlmStreamEvent::ResponseCreated { response_id }) if response_id == "msg_round1"
    ));
    let reasoning_deltas: Vec<(&str, &str)> = events
        .iter()
        .filter_map(|event| match event {
            LlmStreamEvent::ReasoningDelta { item_id, delta } => {
                Some((item_id.as_str(), delta.as_str()))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        reasoning_deltas,
        [
            ("rs_msg_round1_0", "plan "),
            ("rs_msg_round1_0", "more")
        ]
    );
    let text_deltas: Vec<(&str, &str)> = events
        .iter()
        .filter_map(|event| match event {
            LlmStreamEvent::TextDelta { item_id, delta } => {
                Some((item_id.as_str(), delta.as_str()))
            }
            _ => None,
        })
        .collect();
    assert_eq!(text_deltas, [("msg_msg_round1_1", "Hel"), ("msg_msg_round1_1", "lo")]);
    let added: Vec<(&str, &str, &str)> = events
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
        added,
        [("fc_msg_round1_2", "call_a", "read_file")]
    );
    let args_deltas: Vec<(&str, &str, &str)> = events
        .iter()
        .filter_map(|event| match event {
            LlmStreamEvent::FunctionCallArgsDelta {
                item_id,
                call_id,
                delta,
            } => Some((item_id.as_str(), call_id.as_str(), delta.as_str())),
            _ => None,
        })
        .collect();
    assert_eq!(
        args_deltas,
        [
            ("fc_msg_round1_2", "call_a", "{\"path\":"),
            ("fc_msg_round1_2", "call_a", "\"a.rs\"}"),
        ]
    );
    let items: Vec<AssistantItem> = events
        .iter()
        .filter_map(|event| match event {
            LlmStreamEvent::ItemDone(item) => Some(item.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(items.len(), 3, "thinking, text, and one tool call");
    match &items[0] {
        AssistantItem::Reasoning {
            id,
            encrypted_content,
            summary,
            status,
            extra,
        } => {
            assert_eq!(id, "rs_msg_round1_0");
            assert_eq!(encrypted_content.as_deref(), None);
            assert_eq!(summary.len(), 1);
            assert_eq!(summary[0].kind, "summary_text");
            assert_eq!(summary[0].text, "plan more");
            assert_eq!(status.as_deref(), Some("completed"));
            assert_eq!(
                extra.get("anthropic_type").map(|raw| raw.get()),
                Some("\"thinking\"")
            );
            assert_eq!(
                extra.get("signature").map(|raw| raw.get()),
                Some("\"sig-part-xyz\"")
            );
        }
        other => panic!("expected thinking item, got {other:?}"),
    }
    match &items[1] {
        AssistantItem::Message { id, text, status } => {
            assert_eq!(id, "msg_msg_round1_1");
            assert_eq!(text, "Hello");
            assert_eq!(status.as_deref(), Some("completed"));
        }
        other => panic!("expected message item, got {other:?}"),
    }
    match &items[2] {
        AssistantItem::FunctionCall {
            id,
            call_id,
            name,
            arguments_raw,
        } => {
            assert_eq!(id, "fc_msg_round1_2");
            assert_eq!(call_id, "call_a");
            assert_eq!(name, "read_file");
            assert_eq!(
                AssistantItem::decode_arguments_json_str(arguments_raw).unwrap(),
                "{\"path\":\"a.rs\"}"
            );
        }
        other => panic!("expected tool call item, got {other:?}"),
    }
    let (response_id, usage) = completed(&events);
    assert_eq!(response_id, "msg_round1");
    assert_eq!(
        *usage,
        NormalizedUsage {
            input_tokens: 150,
            cached_input_tokens: 30,
            output_tokens: 50,
            reasoning_tokens: 0,
            total_context_tokens: 150,
            context_window_max_tokens: None,
        }
    );

    let first_request = server.requests().remove(0);
    assert_eq!(first_request.path, "/v1/messages");
    assert_anthropic_headers(&first_request);
    assert_top_level_order(
        &first_request.body,
        &[
            "model",
            "max_tokens",
            "system",
            "tools",
            "thinking",
            "output_config",
            "messages",
            "stream",
        ],
    );
    let raw_body = String::from_utf8(first_request.body.clone()).unwrap();
    assert!(raw_body.contains(
        "\"input_schema\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}},\"required\":[\"path\"],  \"additionalProperties\":false}"
    ));
    let body = parsed_body(&first_request);
    assert_eq!(body["model"], MODEL);
    assert_eq!(body["max_tokens"], 16_384);
    assert_eq!(body["stream"], true);
    assert_eq!(body["system"][0]["type"], "text");
    assert_eq!(body["system"][0]["text"], "You are concise.\n<!-- session_id: test -->");
    assert_eq!(
        body["system"][0]["cache_control"],
        json!({"type": "ephemeral"})
    );
    assert_eq!(body["thinking"], json!({"type": "adaptive"}));
    assert_eq!(body["output_config"], json!({"effort": "high"}));
    assert_eq!(body["tools"].as_array().unwrap().len(), 2);
    assert_eq!(body["tools"][0]["name"], "read_file");
    assert_eq!(body["tools"][0]["description"], "Read a file");
    assert!(body["tools"][0].get("cache_control").is_none());
    assert_eq!(body["tools"][1]["name"], "write_file");
    assert!(body["tools"][1].get("description").is_none());
    assert_eq!(
        body["tools"][1]["cache_control"],
        json!({"type": "ephemeral"})
    );
    assert_eq!(body["messages"].as_array().unwrap().len(), 1);
    assert_eq!(body["messages"][0]["role"], "user");
    assert_eq!(
        body["messages"][0]["content"],
        json!([
            {"type": "text", "text": "hello"},
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": "iVBORw0KGgo="
                }
            }
        ])
    );

    // Round 2: replay the assistant turn, tool result, and a merged steer user turn.
    let mut history = vec![
        user_turn(),
        TurnEntry::Assistant {
            id: "asst_1".to_string(),
            turn_id: "turn_1".to_string(),
            items: items.clone(),
            usage: Some(usage.clone()),
            timestamp_ms: 2,
        },
        TurnEntry::ToolBatchResult {
            id: "tool_batch_1".to_string(),
            turn_id: "turn_1".to_string(),
            results: vec![ToolCallOutput {
                call_id: "call_a".to_string(),
                tool_name: "read_file".to_string(),
                content: "file not found".to_string(),
                is_error: true,
                truncated: false,
                spill_path: None,
            }],
            timestamp_ms: 3,
        },
        TurnEntry::User {
            id: "user_2".to_string(),
            client_message_id: None,
            content: vec![UserContentPart::Text {
                text: "continue".to_string(),
            }],
            is_steer: true,
            timestamp_ms: 4,
        },
    ];
    let round2_events = collect_ok(&driver, request(history.clone()))
        .await
        .expect("round 2 Anthropic stream");
    let round2_items: Vec<AssistantItem> = round2_events
        .iter()
        .filter_map(|event| match event {
            LlmStreamEvent::ItemDone(item) => Some(item.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(round2_items.len(), 2);
    match &round2_items[0] {
        AssistantItem::Reasoning {
            id,
            encrypted_content,
            summary,
            extra,
            ..
        } => {
            assert_eq!(id, "rs_msg_round2_0");
            assert_eq!(encrypted_content.as_deref(), Some("encdata"));
            assert!(summary.is_empty());
            assert_eq!(
                extra.get("anthropic_type").map(|raw| raw.get()),
                Some("\"redacted_thinking\"")
            );
            assert!(extra.get("signature").is_none());
        }
        other => panic!("expected redacted_thinking item, got {other:?}"),
    }
    let (_, round2_usage) = completed(&round2_events);
    assert_eq!(round2_usage.input_tokens, 350);
    assert_eq!(round2_usage.cached_input_tokens, 150);

    let second_request = server.requests().remove(1);
    let second_body = parsed_body(&second_request);
    assert_eq!(second_body["messages"].as_array().unwrap().len(), 3);
    assert_eq!(second_body["messages"][1]["role"], "assistant");
    assert_eq!(
        second_body["messages"][1]["content"],
        json!([
            {
                "type": "thinking",
                "thinking": "plan more",
                "signature": "sig-part-xyz"
            },
            {"type": "text", "text": "Hello"},
            {
                "type": "tool_use",
                "id": "call_a",
                "name": "read_file",
                "input": {"path": "a.rs"}
            }
        ])
    );
    assert_eq!(second_body["messages"][2]["role"], "user");
    assert_eq!(
        second_body["messages"][2]["content"],
        json!([
            {
                "type": "tool_result",
                "tool_use_id": "call_a",
                "content": "file not found",
                "is_error": true
            },
            {"type": "text", "text": "continue"}
        ])
    );

    // Round 3: redacted_thinking bytes survive replay alongside regular blocks.
    history.push(TurnEntry::Assistant {
        id: "asst_2".to_string(),
        turn_id: "turn_2".to_string(),
        items: round2_items,
        usage: Some(round2_usage.clone()),
        timestamp_ms: 5,
    });
    history.push(TurnEntry::User {
        id: "user_3".to_string(),
        client_message_id: None,
        content: vec![UserContentPart::Text {
            text: "next".to_string(),
        }],
        is_steer: false,
        timestamp_ms: 6,
    });
    let round3_events = collect_ok(&driver, request(history))
        .await
        .expect("round 3 Anthropic stream");
    let (round3_id, round3_usage) = completed(&round3_events);
    assert_eq!(round3_id, "msg_round3");
    assert_eq!(round3_usage.total_context_tokens, 10);
    let third_request = server.requests().remove(2);
    let third_body = parsed_body(&third_request);
    assert_eq!(third_body["messages"].as_array().unwrap().len(), 5);
    assert_eq!(
        third_body["messages"][3]["content"],
        json!([
            {"type": "redacted_thinking", "data": "encdata"},
            {"type": "text", "text": "done"}
        ])
    );
}

#[tokio::test]
async fn anthropic_alternation_merging_and_tool_input_fallbacks() {
    let raw_object_args = RawValue::from_string(r#"{"x": 1}"#.to_string()).unwrap();
    let invalid_string_args = RawValue::from_string("\"not json\"".to_string()).unwrap();
    let empty_string_args = RawValue::from_string("\"\"".to_string()).unwrap();
    let pretty_string_args =
        RawValue::from_string("\"{\\\"a\\\":  1}\"".to_string()).unwrap();

    let history = vec![
        TurnEntry::User {
            id: "u1".to_string(),
            client_message_id: None,
            content: vec![UserContentPart::Text {
                text: "one".to_string(),
            }],
            is_steer: false,
            timestamp_ms: 1,
        },
        TurnEntry::User {
            id: "u2".to_string(),
            client_message_id: None,
            content: vec![UserContentPart::Text {
                text: "two".to_string(),
            }],
            is_steer: true,
            timestamp_ms: 2,
        },
        TurnEntry::Assistant {
            id: "a1".to_string(),
            turn_id: "t1".to_string(),
            items: vec![
                AssistantItem::Reasoning {
                    id: "r_unsigned".to_string(),
                    encrypted_content: None,
                    summary: vec![rworker_wire::ReasoningSummaryPart {
                        kind: "summary_text".to_string(),
                        text: "unsigned".to_string(),
                    }],
                    status: None,
                    extra: Default::default(),
                },
                AssistantItem::Message {
                    id: "m_empty".to_string(),
                    text: String::new(),
                    status: None,
                },
                AssistantItem::Message {
                    id: "m_one".to_string(),
                    text: "answer".to_string(),
                    status: None,
                },
                AssistantItem::FunctionCall {
                    id: "f_raw".to_string(),
                    call_id: "call_raw".to_string(),
                    name: "raw".to_string(),
                    arguments_raw: raw_object_args,
                },
                AssistantItem::FunctionCall {
                    id: "f_bad".to_string(),
                    call_id: "call_bad".to_string(),
                    name: "bad".to_string(),
                    arguments_raw: invalid_string_args,
                },
                AssistantItem::FunctionCall {
                    id: "f_empty".to_string(),
                    call_id: "call_empty".to_string(),
                    name: "empty".to_string(),
                    arguments_raw: empty_string_args,
                },
                AssistantItem::FunctionCall {
                    id: "f_pretty".to_string(),
                    call_id: "call_pretty".to_string(),
                    name: "pretty".to_string(),
                    arguments_raw: pretty_string_args,
                },
            ],
            usage: None,
            timestamp_ms: 3,
        },
        TurnEntry::Assistant {
            id: "a2".to_string(),
            turn_id: "t1".to_string(),
            items: vec![AssistantItem::Message {
                id: "m_two".to_string(),
                text: "second assistant".to_string(),
                status: None,
            }],
            usage: None,
            timestamp_ms: 4,
        },
        TurnEntry::ToolBatchResult {
            id: "tb".to_string(),
            turn_id: "t1".to_string(),
            results: vec![
                ToolCallOutput {
                    call_id: "call_a".to_string(),
                    tool_name: "a".to_string(),
                    content: "ok".to_string(),
                    is_error: false,
                    truncated: false,
                    spill_path: None,
                },
                ToolCallOutput {
                    call_id: "call_b".to_string(),
                    tool_name: "b".to_string(),
                    content: "bad".to_string(),
                    is_error: true,
                    truncated: false,
                    spill_path: None,
                },
            ],
            timestamp_ms: 5,
        },
        TurnEntry::User {
            id: "u3".to_string(),
            client_message_id: None,
            content: vec![
                UserContentPart::Text {
                    text: "steer after tool".to_string(),
                },
                UserContentPart::Image {
                    mime_type: "image/jpeg".to_string(),
                    data_base64: "AAAA".to_string(),
                },
            ],
            is_steer: true,
            timestamp_ms: 6,
        },
    ];

    let req = LlmRequest {
        session_id: SESSION_ID.to_string(),
        model: MODEL.to_string(),
        instructions: "   ".to_string(),
        history,
        tools_raw: empty_tools_raw(),
        reasoning_effort: None,
        thinking_budget: None,
    };
    let body_bytes = AnthropicMessagesDriver::build_request_body(&req, None)
        .expect("serialize Anthropic request body");
    assert_top_level_order(
        &body_bytes,
        &["model", "max_tokens", "messages", "stream"],
    );
    let body: Value = serde_json::from_slice(&body_bytes).unwrap();
    assert_eq!(body["max_tokens"], DEFAULT_ANTHROPIC_MAX_TOKENS);
    assert!(body.get("instructions").is_none());
    assert!(body.get("system").is_none());
    assert!(body.get("tools").is_none());
    assert!(body.get("thinking").is_none());
    assert_eq!(body["stream"], true);
    let messages = body["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 3, "user, merged assistant, merged tool+steer user");
    assert_eq!(
        messages[0],
        json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "one"},
                {"type": "text", "text": "two"}
            ]
        })
    );
    let assistant_content = messages[1]["content"].as_array().unwrap();
    assert_eq!(assistant_content.len(), 6, "text, 4 tool uses, second text");
    assert_eq!(assistant_content[0], json!({"type": "text", "text": "answer"}));
    assert_eq!(
        assistant_content[1],
        json!({"type": "tool_use", "id": "call_raw", "name": "raw", "input": {"x": 1}})
    );
    assert_eq!(
        assistant_content[2],
        json!({"type": "tool_use", "id": "call_bad", "name": "bad", "input": {}})
    );
    assert_eq!(
        assistant_content[3],
        json!({"type": "tool_use", "id": "call_empty", "name": "empty", "input": {}})
    );
    assert_eq!(
        assistant_content[4],
        json!({"type": "tool_use", "id": "call_pretty", "name": "pretty", "input": {"a": 1}})
    );
    assert!(String::from_utf8(body_bytes).unwrap().contains("\"input\":{\"a\":  1}"));
    assert_eq!(
        assistant_content[5],
        json!({"type": "text", "text": "second assistant"})
    );
    assert_eq!(
        messages[2],
        json!({
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "call_a", "content": "ok"},
                {
                    "type": "tool_result",
                    "tool_use_id": "call_b",
                    "content": "bad",
                    "is_error": true
                },
                {"type": "text", "text": "steer after tool"},
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": "AAAA"
                    }
                }
            ]
        })
    );
}

#[tokio::test]
async fn anthropic_request_body_thinking_effort_and_budgets() {
    for (effort, expected_effort) in [
        (None, None),
        (Some("none"), None),
        (Some("off"), None),
        (Some(""), None),
        (Some("unknown"), None),
        (Some("minimal"), None),
        (Some("low"), Some("low")),
        (Some("medium"), Some("medium")),
        (Some("high"), Some("high")),
        (Some("xhigh"), Some("xhigh")),
        (Some("max"), Some("max")),
        (Some(" HIGH "), Some("high")),
    ] {
        let req = LlmRequest {
            session_id: SESSION_ID.to_string(),
            model: MODEL.to_string(),
            instructions: "system".to_string(),
            history: vec![user_turn()],
            tools_raw: empty_tools_raw(),
            reasoning_effort: effort.map(str::to_string),
            thinking_budget: None,
        };
        let bytes = AnthropicMessagesDriver::build_request_body(&req, None).unwrap();
        let mut keys = vec!["model", "max_tokens", "system"];
        if expected_effort.is_some() {
            keys.extend(["thinking", "output_config"]);
        }
        keys.extend(["messages", "stream"]);
        assert_top_level_order(&bytes, &keys);
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        match expected_effort {
            Some(effort) => {
                assert_eq!(body["thinking"], json!({"type": "adaptive"}));
                assert_eq!(body["output_config"], json!({"effort": effort}));
                assert_eq!(body["max_tokens"], DEFAULT_ANTHROPIC_MAX_TOKENS);
            }
            None => {
                assert!(body.get("thinking").is_none());
                assert!(body.get("output_config").is_none());
                assert_eq!(body["max_tokens"], DEFAULT_ANTHROPIC_MAX_TOKENS);
            }
        }
    }

    let budget_request = |effort: Option<&str>, budget: Option<u32>| LlmRequest {
        session_id: SESSION_ID.to_string(),
        model: MODEL.to_string(),
        instructions: "system".to_string(),
        history: vec![user_turn()],
        tools_raw: empty_tools_raw(),
        reasoning_effort: effort.map(str::to_string),
        thinking_budget: budget,
    };

    // Explicit budgets override adaptive effort and force max_tokens > budget.
    let bytes = AnthropicMessagesDriver::build_request_body(
        &budget_request(Some("low"), Some(8_192)),
        Some(1_000),
    )
    .unwrap();
    assert_top_level_order(
        &bytes,
        &["model", "max_tokens", "system", "thinking", "messages", "stream"],
    );
    let body: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(
        body["thinking"],
        json!({"type": "enabled", "budget_tokens": 8_192})
    );
    assert!(body.get("output_config").is_none());
    assert_eq!(body["max_tokens"], 8_192 + 4_096);

    let body: Value = serde_json::from_slice(
        &AnthropicMessagesDriver::build_request_body(
            &budget_request(None, Some(32_768)),
            Some(1_000),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        body["thinking"],
        json!({"type": "enabled", "budget_tokens": 32_768})
    );
    assert_eq!(body["max_tokens"], 32_768 + 4_096);

    // Default max_tokens is already larger than a 8K budget.
    let body: Value = serde_json::from_slice(
        &AnthropicMessagesDriver::build_request_body(&budget_request(None, Some(8_192)), None)
            .unwrap(),
    )
    .unwrap();
    assert_eq!(body["max_tokens"], DEFAULT_ANTHROPIC_MAX_TOKENS);

    // Adaptive effort uses the base max_tokens unchanged.
    let body: Value = serde_json::from_slice(
        &AnthropicMessagesDriver::build_request_body(&budget_request(Some("low"), None), Some(1_000))
            .unwrap(),
    )
    .unwrap();
    assert_eq!(body["thinking"], json!({"type": "adaptive"}));
    assert_eq!(body["output_config"], json!({"effort": "low"}));
    assert_eq!(body["max_tokens"], 1_000);

    // A zero budget is ignored and falls back to adaptive effort.
    let body: Value = serde_json::from_slice(
        &AnthropicMessagesDriver::build_request_body(&budget_request(Some("high"), Some(0)), None)
            .unwrap(),
    )
    .unwrap();
    assert_eq!(body["thinking"], json!({"type": "adaptive"}));
    assert_eq!(body["output_config"], json!({"effort": "high"}));
    assert_eq!(body["max_tokens"], DEFAULT_ANTHROPIC_MAX_TOKENS);

    let body: Value = serde_json::from_slice(
        &AnthropicMessagesDriver::build_request_body(&budget_request(None, None), Some(2_000))
            .unwrap(),
    )
    .unwrap();
    assert_eq!(body["max_tokens"], 2_000);

    let body: Value = serde_json::from_slice(
        &AnthropicMessagesDriver::build_request_body(&budget_request(None, None), Some(0)).unwrap(),
    )
    .unwrap();
    assert_eq!(body["max_tokens"], DEFAULT_ANTHROPIC_MAX_TOKENS);
}

#[tokio::test]
async fn anthropic_sse_variants_ids_fallback_inputs_and_usage_fold() {
    let chunks = vec![
        event_only(
            "message_start",
            json!({
                "message": {
                    "id": "   ",
                    "usage": {
                        "input_tokens": 10,
                        "cache_creation_input_tokens": 5,
                        "cache_read_input_tokens": 7,
                        "output_tokens": 1
                    }
                }
            }),
        ),
        data(json!({"type": "ping"})),
        data(content_block_start(0, json!({"type": "text", "text": "Hi"}))),
        event_only(
            "content_block_delta",
            json!({
                "index": 0,
                "delta": {"type": "text_delta", "text": "!"}
            }),
        ),
        data(content_block_stop(0)),
        data(content_block_start(
            1,
            json!({"type": "tool_use", "name": "missing_id", "input": {"x": 1}}),
        )),
        data(content_block_stop(1)),
        data(content_block_start(
            2,
            json!({"type": "tool_use", "id": "call_full", "name": "empty_input", "input": {}}),
        )),
        data(content_block_stop(2)),
        data(content_block_start(
            3,
            json!({"type": "thinking", "thinking": "seed", "signature": "sig-seed"}),
        )),
        data(content_block_delta(
            3,
            json!({"type": "thinking_delta", "thinking": " more"}),
        )),
        data(content_block_delta(
            3,
            json!({"type": "signature_delta", "signature": "-tail"}),
        )),
        data(content_block_stop(3)),
        data(json!({
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {
                "output_tokens": 9,
                "input_tokens": 11,
                "cache_creation_input_tokens": 6,
                "cache_read_input_tokens": 8
            }
        })),
        data(message_stop()),
    ];
    let server = MockServer::start(vec![Script::sse(chunks)]).await;
    let driver = driver_for(&format!("{}/v1/messages", server.url()), None, 0);

    let events = collect_ok(&driver, request(vec![user_turn()]))
        .await
        .expect("Anthropic variants stream");
    let response_id = match events.first() {
        Some(LlmStreamEvent::ResponseCreated { response_id }) => response_id.clone(),
        other => panic!("expected ResponseCreated, got {other:?}"),
    };
    assert!(response_id.starts_with("anthropic_stream_"), "synthesized id: {response_id}");

    let text_deltas: Vec<(&str, &str)> = events
        .iter()
        .filter_map(|event| match event {
            LlmStreamEvent::TextDelta { item_id, delta } => {
                Some((item_id.as_str(), delta.as_str()))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        text_deltas,
        [
            (format!("msg_{response_id}_0").as_str(), "Hi"),
            (format!("msg_{response_id}_0").as_str(), "!")
        ]
    );
    let reasoning_deltas: Vec<&str> = events
        .iter()
        .filter_map(|event| match event {
            LlmStreamEvent::ReasoningDelta { delta, .. } => Some(delta.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(reasoning_deltas, ["seed", " more"]);
    let added: Vec<(&str, &str, &str)> = events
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
    let synthesized_call = format!("call_{response_id}_1");
    assert_eq!(
        added,
        [
            (
                format!("fc_{response_id}_1").as_str(),
                synthesized_call.as_str(),
                "missing_id"
            ),
            (
                format!("fc_{response_id}_2").as_str(),
                "call_full",
                "empty_input"
            ),
        ]
    );
    let items: Vec<AssistantItem> = events
        .iter()
        .filter_map(|event| match event {
            LlmStreamEvent::ItemDone(item) => Some(item.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(items.len(), 4);
    match &items[1] {
        AssistantItem::FunctionCall {
            id,
            call_id,
            arguments_raw,
            ..
        } => {
            assert_eq!(id, &format!("fc_{response_id}_1"));
            assert_eq!(call_id, &synthesized_call);
            assert_eq!(
                AssistantItem::decode_arguments_json_str(arguments_raw).unwrap(),
                "{\"x\":1}"
            );
        }
        other => panic!("expected fallback tool call, got {other:?}"),
    }
    match &items[2] {
        AssistantItem::FunctionCall { arguments_raw, .. } => {
            assert_eq!(
                AssistantItem::decode_arguments_json_str(arguments_raw).unwrap(),
                "{}"
            );
        }
        other => panic!("expected empty-input tool call, got {other:?}"),
    }
    match &items[3] {
        AssistantItem::Reasoning {
            id,
            summary,
            extra,
            ..
        } => {
            assert_eq!(id, &format!("rs_{response_id}_3"));
            assert_eq!(summary[0].text, "seed more");
            assert_eq!(
                extra.get("signature").map(|raw| raw.get()),
                Some("\"sig-seed-tail\"")
            );
        }
        other => panic!("expected thinking item, got {other:?}"),
    }
    let (completed_id, usage) = completed(&events);
    assert_eq!(completed_id, &response_id);
    assert_eq!(
        *usage,
        NormalizedUsage {
            input_tokens: 25,
            cached_input_tokens: 8,
            output_tokens: 9,
            reasoning_tokens: 0,
            total_context_tokens: 25,
            context_window_max_tokens: None,
        }
    );
}

#[tokio::test]
async fn anthropic_stream_errors_malformed_json_and_premature_eof() {
    let error_overloaded = vec![
        data(message_start("msg_err", 1, 0, 0, 1)),
        data(json!({"type": "ping"})),
        data(json!({
            "type": "error",
            "error": {"type": "overloaded_error", "message": "Overloaded"}
        })),
    ];
    let error_rate = vec![data(json!({
        "type": "error",
        "error": {"type": "rate_limit_error", "message": "Slow down"}
    }))];
    let error_api = vec![data(json!({
        "type": "error",
        "error": {"type": "api_error", "message": "Internal"}
    }))];
    let error_invalid = vec![data(json!({
        "type": "error",
        "error": {"type": "invalid_request_error", "message": "Bad request"}
    }))];
    let malformed = vec![raw_data("{not valid json")];
    let premature_eof = vec![
        data(message_start("msg_eof", 1, 0, 0, 1)),
        data(json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})),
        data(json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "partial"}})),
    ];
    let server = MockServer::start(vec![
        Script::sse(error_overloaded),
        Script::sse(error_rate),
        Script::sse(error_api),
        Script::sse(error_invalid),
        Script::sse(malformed),
        Script::sse(premature_eof),
    ])
    .await;
    let driver = driver_for(&server.url(), None, 0);

    match expect_stream_error(&driver, request(vec![user_turn()])).await {
        LlmError::ApiError {
            code,
            message,
            retryable,
        } => {
            assert_eq!(code.as_deref(), Some("overloaded_error"));
            assert_eq!(message, "Overloaded");
            assert!(retryable);
        }
        other => panic!("expected overloaded ApiError, got {other:?}"),
    }
    match expect_stream_error(&driver, request(vec![user_turn()])).await {
        LlmError::ApiError {
            code, retryable, ..
        } => {
            assert_eq!(code.as_deref(), Some("rate_limit_error"));
            assert!(retryable);
        }
        other => panic!("expected rate_limit ApiError, got {other:?}"),
    }
    match expect_stream_error(&driver, request(vec![user_turn()])).await {
        LlmError::ApiError {
            code, retryable, ..
        } => {
            assert_eq!(code.as_deref(), Some("api_error"));
            assert!(retryable);
        }
        other => panic!("expected api_error ApiError, got {other:?}"),
    }
    match expect_stream_error(&driver, request(vec![user_turn()])).await {
        LlmError::ApiError {
            code,
            message,
            retryable,
        } => {
            assert_eq!(code.as_deref(), Some("invalid_request_error"));
            assert_eq!(message, "Bad request");
            assert!(!retryable);
        }
        other => panic!("expected invalid_request ApiError, got {other:?}"),
    }
    match expect_stream_error(&driver, request(vec![user_turn()])).await {
        LlmError::Stream(message) => {
            assert!(
                message.contains("invalid Anthropic Messages SSE JSON payload"),
                "malformed JSON error: {message}"
            );
        }
        other => panic!("expected malformed JSON Stream error, got {other:?}"),
    }
    match expect_stream_error(&driver, request(vec![user_turn()])).await {
        LlmError::Stream(message) => {
            assert!(
                message.contains("ended before message_stop"),
                "premature EOF error: {message}"
            );
        }
        other => panic!("expected premature EOF Stream error, got {other:?}"),
    }
}

#[tokio::test]
async fn anthropic_max_tokens_and_refusal_terminate_without_completion() {
    let max_tokens_chunks = vec![
        data(message_start("msg_max", 10, 0, 0, 1)),
        data(content_block_start(0, json!({"type": "text", "text": ""}))),
        data(content_block_delta(
            0,
            json!({"type": "text_delta", "text": "partial"}),
        )),
        data(content_block_stop(0)),
        data(message_delta("max_tokens", 16_384)),
        data(message_stop()),
    ];
    let refusal_chunks = vec![
        data(message_start("msg_refuse", 10, 0, 0, 1)),
        data(content_block_start(0, json!({"type": "text", "text": ""}))),
        data(content_block_delta(
            0,
            json!({"type": "text_delta", "text": "no"}),
        )),
        data(content_block_stop(0)),
        data(message_delta("refusal", 3)),
        data(message_stop()),
    ];
    let server = MockServer::start(vec![
        Script::sse(max_tokens_chunks),
        Script::sse(refusal_chunks),
    ])
    .await;
    let driver = driver_for(&server.url(), None, 0);

    match expect_stream_error(&driver, request(vec![user_turn()])).await {
        LlmError::ApiError {
            code,
            message,
            retryable,
        } => {
            assert_eq!(code.as_deref(), Some("incomplete"));
            assert!(message.contains("max_tokens"), "message: {message}");
            assert!(!retryable);
        }
        other => panic!("expected max_tokens ApiError, got {other:?}"),
    }
    match expect_stream_error(&driver, request(vec![user_turn()])).await {
        LlmError::ApiError {
            code,
            message,
            retryable,
        } => {
            assert_eq!(code.as_deref(), Some("refusal"));
            assert!(message.contains("refusal"), "message: {message}");
            assert!(!retryable);
        }
        other => panic!("expected refusal ApiError, got {other:?}"),
    }
}

#[tokio::test]
async fn anthropic_bili_no_proxy_and_429_529_5xx_retries() {
    let server = MockServer::start(vec![
        Script::http(
            429,
            &[("retry-after-ms", "1")],
            r#"{"type":"error","error":{"type":"rate_limit_error","message":"rate limited"}}"#,
        ),
        Script::http(
            529,
            &[("retry-after-ms", "1")],
            r#"{"type":"error","error":{"type":"overloaded_error","message":"overloaded"}}"#,
        ),
        Script::http(
            503,
            &[("retry-after-ms", "1")],
            r#"{"type":"error","error":{"type":"api_error","message":"temporary failure"}}"#,
        ),
        Script::sse(minimal_chunks("msg_after_retry", "ok")),
    ])
    .await;
    let driver = driver_for(
        &format!("{}/v1", server.url()),
        Some(format!("{}/bili/", server.url())),
        3,
    );

    let events = collect_ok(&driver, request(vec![user_turn()]))
        .await
        .expect("stream succeeds after retries");
    let (response_id, usage) = completed(&events);
    assert_eq!(response_id, "msg_after_retry");
    assert_eq!(usage.output_tokens, 5);

    let requests = server.requests();
    assert_eq!(requests.len(), 4, "429, 529, 503, then success");
    let expected_path = format!("/bili/{}/v1/messages", server.url());
    for request in &requests {
        assert_eq!(request.path, expected_path);
        assert_eq!(
            request.path.matches("/bili/").count(),
            1,
            "double /bili/ guard in path {}",
            request.path
        );
        assert_anthropic_headers(request);
    }
}

#[tokio::test]
async fn anthropic_http_error_retry_policy_and_exhaustion() {
    let server = MockServer::start(vec![
        Script::http(
            429,
            &[("retry-after-ms", "1")],
            r#"{"type":"error","error":{"type":"rate_limit_error","message":"rate limited"}}"#,
        ),
        Script::http(
            529,
            &[("retry-after-ms", "1")],
            r#"{"type":"error","error":{"type":"overloaded_error","message":"still overloaded"}}"#,
        ),
    ])
    .await;
    let driver = driver_for(&server.url(), None, 1);
    let err = match driver
        .stream_response(request(vec![user_turn()]), CancellationToken::new())
        .await
    {
        Ok(_) => panic!("expected exhausted 529 error"),
        Err(err) => err,
    };
    match err {
        LlmError::HttpStatus {
            status,
            code,
            message,
            retryable,
            retry_after_ms,
        } => {
            assert_eq!(status, 529);
            assert_eq!(code.as_deref(), Some("overloaded_error"));
            assert_eq!(message, "still overloaded");
            assert!(retryable);
            assert_eq!(retry_after_ms, Some(1));
        }
        other => panic!("expected HttpStatus 529, got {other:?}"),
    }
    assert_eq!(server.requests().len(), 2, "initial attempt plus one retry");

    let non_retryable = MockServer::start(vec![Script::http(
        400,
        &[],
        r#"{"type":"error","error":{"type":"invalid_request_error","message":"bad body"}}"#,
    )])
    .await;
    let driver = driver_for(&non_retryable.url(), None, 3);
    let err = match driver
        .stream_response(request(vec![user_turn()]), CancellationToken::new())
        .await
    {
        Ok(_) => panic!("expected 400 error"),
        Err(err) => err,
    };
    match err {
        LlmError::HttpStatus {
            status,
            code,
            message,
            retryable,
            ..
        } => {
            assert_eq!(status, 400);
            assert_eq!(code.as_deref(), Some("invalid_request_error"));
            assert_eq!(message, "bad body");
            assert!(!retryable);
        }
        other => panic!("expected HttpStatus 400, got {other:?}"),
    }
    assert_eq!(non_retryable.requests().len(), 1, "400 must not retry");
}

#[tokio::test]
async fn anthropic_cancellation_interrupts_request_stream_and_retry_wait() {
    let pre_cancel_server =
        MockServer::start(vec![Script::sse(minimal_chunks("msg_never", "never"))]).await;
    let driver = driver_for(&pre_cancel_server.url(), None, 0);
    let token = CancellationToken::new();
    token.cancel();
    match driver
        .stream_response(request(vec![user_turn()]), token)
        .await
    {
        Err(LlmError::Canceled) => {}
        Ok(_) => panic!("pre-cancelled request must not return a stream"),
        Err(other) => panic!("expected Canceled before request, got {other:?}"),
    }
    assert!(
        pre_cancel_server.requests().is_empty(),
        "pre-cancelled request must not hit the server"
    );

    let stream_server = MockServer::start(vec![Script::sse(vec![
        data(message_start("msg_cancel", 1, 0, 0, 1)),
        delayed_data(
            500,
            json!({
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""}
            }),
        ),
        delayed_data(
            500,
            json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "late"}
            }),
        ),
    ])])
    .await;
    let driver = driver_for(&stream_server.url(), None, 0);
    let token = CancellationToken::new();
    let mut stream = driver
        .stream_response(request(vec![user_turn()]), token.clone())
        .await
        .expect("stream starts");
    assert!(matches!(
        stream.next().await,
        Some(Ok(LlmStreamEvent::ResponseCreated { response_id })) if response_id == "msg_cancel"
    ));
    token.cancel();
    let next = stream.next().await;
    assert!(
        matches!(next, Some(Err(LlmError::Canceled))),
        "expected Canceled during stream, got {next:?}"
    );
    assert!(stream.next().await.is_none(), "no events after cancellation");
    assert_eq!(stream_server.requests().len(), 1);

    let retry_server = MockServer::start(vec![
        Script::http(
            529,
            &[("retry-after-ms", "5000")],
            r#"{"type":"error","error":{"type":"overloaded_error","message":"overloaded"}}"#,
        ),
        Script::sse(minimal_chunks("msg_after_cancel", "never")),
    ])
    .await;
    let driver = driver_for(&retry_server.url(), None, 2);
    let token = CancellationToken::new();
    let cancel_token = token.clone();
    let cancel_task = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(40)).await;
        cancel_token.cancel();
    });
    let result = driver
        .stream_response(request(vec![user_turn()]), token)
        .await;
    match result {
        Err(LlmError::Canceled) => {}
        Ok(_) => panic!("cancelled retry wait must not return a stream"),
        Err(other) => panic!("expected Canceled during retry wait, got {other:?}"),
    }
    cancel_task.await.unwrap();
    assert_eq!(
        retry_server.requests().len(),
        1,
        "cancelled retry wait must not issue the next attempt"
    );
}

#[test]
fn anthropic_public_constants_and_config_debug_redaction() {
    assert_eq!(DEFAULT_ANTHROPIC_MAX_TOKENS, 16_384);
    assert_eq!(ANTHROPIC_API_VERSION, "2023-06-01");
    let config = AnthropicMessagesClientConfig {
        upstream_base_url: "https://api.anthropic.test".to_string(),
        bili_proxy_url: Some("http://127.0.0.1:9".to_string()),
        api_key: Some("sk-ant-super-secret".to_string()),
        max_retries: 2,
        connect_timeout_ms: 5_000,
        max_tokens: Some(4_096),
    };
    let debug = format!("{config:?}");
    assert!(debug.contains("[REDACTED]"), "debug output: {debug}");
    assert!(!debug.contains("sk-ant-super-secret"), "debug leaked api key: {debug}");
    assert!(debug.contains("api.anthropic.test"));
    assert!(debug.contains("4096"));
}
