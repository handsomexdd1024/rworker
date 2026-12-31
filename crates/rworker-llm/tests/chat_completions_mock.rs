use std::collections::{HashMap, VecDeque};
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::StreamExt;
use rworker_llm::{
    ChatCompletionsClientConfig, ChatCompletionsDriver, LlmDriver, LlmError, LlmRequest,
    LlmStreamEvent,
};
use rworker_wire::{AssistantItem, NormalizedUsage, ToolCallOutput, TurnEntry, UserContentPart};
use serde_json::value::RawValue;
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio_util::sync::CancellationToken;

const SESSION_ID: &str = "11111111-2222-4333-8444-555555555555";
const MODEL: &str = "gpt-test";
const API_KEY: &str = "sk-chat-test";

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
            .expect("bind Chat mock listener");
        let addr = listener.local_addr().expect("Chat mock address");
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
                                r#"{"error":{"message":"no queued Chat mock script"}}"#,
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
                "Chat mock requires content-length requests",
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

fn data(value: Value) -> (u64, String) {
    (0, format!("data: {value}\n\n"))
}

fn delayed_data(delay_ms: u64, value: Value) -> (u64, String) {
    (delay_ms, format!("data: {value}\n\n"))
}

fn raw_data(payload: &str) -> (u64, String) {
    (0, format!("data: {payload}\n\n"))
}

fn done() -> (u64, String) {
    (0, "data: [DONE]\n\n".to_string())
}

fn role_chunk(id: &str) -> Value {
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": 1,
        "model": MODEL,
        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": null}]
    })
}

fn delta_chunk(id: &str, delta: Value, finish_reason: Option<&str>) -> Value {
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": 1,
        "model": MODEL,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]
    })
}

fn usage_chunk(id: &str, prompt: u64, cached: u64, completion: u64, reasoning: u64) -> Value {
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": 1,
        "model": MODEL,
        "choices": [],
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
            "prompt_tokens_details": {"cached_tokens": cached},
            "completion_tokens_details": {"reasoning_tokens": reasoning}
        }
    })
}

fn minimal_chunks(id: &str, text: &str) -> Vec<(u64, String)> {
    vec![
        data(role_chunk(id)),
        data(delta_chunk(id, json!({"content": text}), None)),
        data(delta_chunk(id, json!({}), Some("stop"))),
        data(usage_chunk(id, 100, 20, 7, 1)),
        done(),
    ]
}

fn tools_raw() -> Box<RawValue> {
    RawValue::from_string(
        r#"[{"type":"function","name":"read_file","description":"Read a file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"],  "additionalProperties":false},"strict":false}]"#
            .to_string(),
    )
    .expect("valid frozen tools")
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
        instructions: format!("You are concise.\n<!-- session_id: {SESSION_ID} -->"),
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
        .expect("build Chat mock client")
}

fn driver_for(base_url: &str, bili: Option<String>, max_retries: u32) -> ChatCompletionsDriver {
    ChatCompletionsDriver::new(
        client(),
        client(),
        ChatCompletionsClientConfig {
            upstream_base_url: base_url.to_string(),
            bili_proxy_url: bili,
            api_key: Some(API_KEY.to_string()),
            max_retries,
            connect_timeout_ms: 5_000,
        },
    )
}

async fn collect_ok(
    driver: &ChatCompletionsDriver,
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

async fn expect_stream_error(driver: &ChatCompletionsDriver, request: LlmRequest) -> LlmError {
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

#[tokio::test]
async fn chat_request_streaming_tools_usage_and_multi_turn_replay() {
    let chunks = vec![
        data(role_chunk("chatcmpl_1")),
        data(delta_chunk(
            "chatcmpl_1",
            json!({"reasoning_content": "think "}),
            None,
        )),
        data(delta_chunk("chatcmpl_1", json!({"content": "Hel"}), None)),
        data(delta_chunk("chatcmpl_1", json!({"content": "lo"}), None)),
        data(delta_chunk(
            "chatcmpl_1",
            json!({"reasoning_content": "hard"}),
            None,
        )),
        data(delta_chunk(
            "chatcmpl_1",
            json!({"tool_calls": [
                {"index": 0, "id": "call_a", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":   "}},
                {"index": 1, "id": "call_b", "type": "function", "function": {"name": "write_file", "arguments": "{\"path\":"}}
            ]}),
            None,
        )),
        data(delta_chunk(
            "chatcmpl_1",
            json!({"tool_calls": [
                {"index": 0, "function": {"arguments": "\"a.rs\"}"}},
                {"index": 1, "function": {"arguments": "\"b.rs\"}"}}
            ]}),
            None,
        )),
        data(delta_chunk("chatcmpl_1", json!({}), Some("tool_calls"))),
        data(usage_chunk("chatcmpl_1", 1200, 900, 250, 60)),
        done(),
    ];
    let server = MockServer::start(vec![
        Script::sse(chunks),
        Script::sse(minimal_chunks("chatcmpl_2", "done")),
    ])
    .await;
    let driver = driver_for(&format!("{}/v1", server.url()), None, 0);

    let events = collect_ok(&driver, request(vec![user_turn()]))
        .await
        .expect("round 1 Chat stream");
    assert!(matches!(
        events.first(),
        Some(LlmStreamEvent::ResponseCreated { response_id }) if response_id == "chatcmpl_1"
    ));
    let text_deltas: Vec<&str> = events
        .iter()
        .filter_map(|event| match event {
            LlmStreamEvent::TextDelta { delta, .. } => Some(delta.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(text_deltas, ["Hel", "lo"]);
    let reasoning_deltas: Vec<&str> = events
        .iter()
        .filter_map(|event| match event {
            LlmStreamEvent::ReasoningDelta { delta, .. } => Some(delta.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(reasoning_deltas, ["think ", "hard"]);
    let added: Vec<(&str, &str)> = events
        .iter()
        .filter_map(|event| match event {
            LlmStreamEvent::FunctionCallAdded { call_id, name, .. } => {
                Some((call_id.as_str(), name.as_str()))
            }
            _ => None,
        })
        .collect();
    assert_eq!(added, [("call_a", "read_file"), ("call_b", "write_file")]);
    let items: Vec<AssistantItem> = events
        .iter()
        .filter_map(|event| match event {
            LlmStreamEvent::ItemDone(item) => Some(item.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(items.len(), 4, "reasoning, text, and two tool calls");
    match &items[0] {
        AssistantItem::Reasoning { summary, .. } => {
            assert_eq!(summary[0].text, "think hard")
        }
        other => panic!("expected reasoning first, got {other:?}"),
    }
    match &items[1] {
        AssistantItem::Message { text, .. } => assert_eq!(text, "Hello"),
        other => panic!("expected message second, got {other:?}"),
    }
    match &items[2] {
        AssistantItem::FunctionCall {
            id,
            call_id,
            arguments_raw,
            ..
        } => {
            assert!(events.iter().any(|event| matches!(
                event,
                LlmStreamEvent::FunctionCallAdded { item_id, call_id: added_call_id, .. }
                    if item_id == id && added_call_id == call_id
            )));
            assert_eq!(call_id, "call_a");
            assert_eq!(arguments_raw.get(), r#""{\"path\":   \"a.rs\"}""#);
        }
        other => panic!("expected first function call, got {other:?}"),
    }
    match &items[3] {
        AssistantItem::FunctionCall { call_id, name, .. } => {
            assert_eq!(call_id, "call_b");
            assert_eq!(name, "write_file");
        }
        other => panic!("expected second function call, got {other:?}"),
    }
    assert_eq!(
        completed(&events),
        (
            "chatcmpl_1",
            &NormalizedUsage {
                input_tokens: 1200,
                cached_input_tokens: 900,
                output_tokens: 250,
                reasoning_tokens: 60,
                total_context_tokens: 1200,
                context_window_max_tokens: None,
            }
        )
    );

    let requests = server.requests();
    assert_eq!(requests.len(), 1);
    let first = &requests[0];
    assert_eq!(first.path, "/v1/chat/completions");
    assert_eq!(first.headers["accept"], "text/event-stream");
    assert_eq!(first.headers["x-session-id"], SESSION_ID);
    assert_eq!(first.headers["authorization"], format!("Bearer {API_KEY}"));
    let body1: Value = serde_json::from_slice(&first.body).expect("round 1 request JSON");
    assert_eq!(body1["model"], MODEL);
    assert_eq!(body1["stream"], true);
    assert!(body1.get("store").is_none());
    assert_eq!(body1["stream_options"], json!({"include_usage": true}));
    assert!(body1.get("prompt_cache_key").is_none());
    assert_eq!(body1["reasoning_effort"], "high");
    assert!(body1.get("instructions").is_none());
    assert!(body1.get("include").is_none());
    assert!(body1.get("input").is_none());
    assert_eq!(body1["tools"][0]["type"], "function");
    assert_eq!(body1["tools"][0]["function"]["name"], "read_file");
    assert_eq!(body1["tools"][0]["function"]["strict"], false);
    assert!(body1["tools"][0].get("name").is_none());
    let body1_raw = String::from_utf8(first.body.clone()).unwrap();
    assert!(
        body1_raw.contains(r#""required":["path"],  "additionalProperties":false"#),
        "nested raw parameter bytes must be preserved: {body1_raw}"
    );
    assert_eq!(body1["messages"][0]["role"], "system");
    assert!(body1["messages"][0]["content"]
        .as_str()
        .unwrap()
        .contains("You are concise."));
    assert_eq!(body1["messages"][1]["role"], "user");
    assert_eq!(
        body1["messages"][1]["content"][0],
        json!({"type":"text", "text":"hello"})
    );
    assert_eq!(
        body1["messages"][1]["content"][1]["image_url"]["url"],
        "data:image/png;base64,iVBORw0KGgo="
    );

    let history = vec![
        user_turn(),
        TurnEntry::Assistant {
            id: "assistant_1".to_string(),
            turn_id: "turn_1".to_string(),
            items: items.clone(),
            usage: None,
            timestamp_ms: 2,
        },
        TurnEntry::ToolBatchResult {
            id: "batch_1".to_string(),
            turn_id: "turn_1".to_string(),
            results: vec![
                ToolCallOutput {
                    call_id: "call_a".to_string(),
                    tool_name: "read_file".to_string(),
                    content: "contents a".to_string(),
                    is_error: false,
                    truncated: false,
                    spill_path: None,
                },
                ToolCallOutput {
                    call_id: "call_b".to_string(),
                    tool_name: "write_file".to_string(),
                    content: "contents b".to_string(),
                    is_error: false,
                    truncated: false,
                    spill_path: None,
                },
            ],
            timestamp_ms: 3,
        },
    ];
    let events2 = collect_ok(&driver, request(history))
        .await
        .expect("round 2 Chat replay");
    assert_eq!(completed(&events2).0, "chatcmpl_2");
    let requests = server.requests();
    assert_eq!(requests.len(), 2);
    let body2: Value = serde_json::from_slice(&requests[1].body).expect("round 2 request JSON");
    let messages = body2["messages"].as_array().expect("messages array");
    assert_eq!(messages.len(), 5, "system, user, assistant, and two tools");
    assert_eq!(messages[2]["role"], "assistant");
    assert_eq!(messages[2]["content"], "Hello");
    assert!(messages[2].get("reasoning_content").is_none());
    assert_eq!(messages[2]["tool_calls"].as_array().unwrap().len(), 2);
    assert_eq!(messages[2]["tool_calls"][0]["id"], "call_a");
    assert_eq!(
        messages[2]["tool_calls"][0]["function"]["arguments"],
        r#"{"path":   "a.rs"}"#
    );
    assert_eq!(
        messages[3],
        json!({"role":"tool", "tool_call_id":"call_a", "content":"contents a"})
    );
    assert_eq!(
        messages[4],
        json!({"role":"tool", "tool_call_id":"call_b", "content":"contents b"})
    );
}

#[tokio::test]
async fn bili_no_proxy_retries_and_direct_chat_route() {
    let server = MockServer::start(vec![
        Script::http(
            429,
            &[("retry-after-ms", "1")],
            r#"{"error":{"code":"rate_limit_exceeded","message":"slow down"}}"#,
        ),
        Script::http(
            500,
            &[],
            r#"{"error":{"code":"server_error","message":"bad gateway"}}"#,
        ),
        Script::sse(minimal_chunks("chat_retry", "retried")),
        Script::sse(minimal_chunks("chat_direct", "direct")),
    ])
    .await;
    let lo = client();
    let ext = reqwest::Client::builder()
        .proxy(reqwest::Proxy::all("http://127.0.0.1:1").unwrap())
        .connect_timeout(Duration::from_secs(5))
        .build()
        .unwrap();
    let driver = ChatCompletionsDriver::new(
        lo,
        ext,
        ChatCompletionsClientConfig {
            upstream_base_url: "https://upstream.example/v1".to_string(),
            bili_proxy_url: Some(server.url()),
            api_key: Some(API_KEY.to_string()),
            max_retries: 2,
            connect_timeout_ms: 5_000,
        },
    );
    let events = collect_ok(&driver, request(vec![]))
        .await
        .expect("retry through bili");
    assert_eq!(completed(&events).0, "chat_retry");
    let requests = server.requests();
    assert_eq!(requests.len(), 3);
    for request in &requests {
        assert_eq!(
            request.path,
            "/bili/https://upstream.example/v1/chat/completions"
        );
        assert_eq!(request.headers["x-session-id"], SESSION_ID);
        assert_eq!(request.body, requests[0].body);
    }

    let direct = driver_for(&format!("{}/v1", server.url()), Some("off".to_string()), 0);
    let events = collect_ok(&direct, request(vec![]))
        .await
        .expect("direct Chat stream");
    assert_eq!(completed(&events).0, "chat_direct");
    let requests = server.requests();
    assert_eq!(requests[3].path, "/v1/chat/completions");
}

#[tokio::test]
async fn chat_errors_malformed_json_and_premature_eof_are_fatal() {
    let server = MockServer::start(vec![
        Script::sse(vec![data(json!({
            "error": {"code": "invalid_prompt", "message": "bad prompt", "retryable": false}
        }))]),
        Script::sse(vec![data(delta_chunk(
            "chat_length",
            json!({"content": "partial"}),
            Some("length"),
        ))]),
        Script::sse(vec![raw_data(r#"{"id":"broken""#)]),
        Script::sse(vec![data(role_chunk("chat_eof"))]),
    ])
    .await;
    let driver = driver_for(&server.url(), None, 0);
    match expect_stream_error(&driver, request(vec![])).await {
        LlmError::ApiError { code, message, .. } => {
            assert_eq!(code.as_deref(), Some("invalid_prompt"));
            assert_eq!(message, "bad prompt");
        }
        other => panic!("expected API error, got {other:?}"),
    }
    match expect_stream_error(&driver, request(vec![])).await {
        LlmError::ApiError { code, message, .. } => {
            assert_eq!(code.as_deref(), Some("incomplete"));
            assert!(message.contains("length"), "{message}");
        }
        other => panic!("expected incomplete API error, got {other:?}"),
    }
    match expect_stream_error(&driver, request(vec![])).await {
        LlmError::Stream(message) => {
            assert!(
                message.contains("invalid Chat Completions SSE JSON"),
                "{message}"
            )
        }
        other => panic!("expected malformed SSE stream error, got {other:?}"),
    }
    match expect_stream_error(&driver, request(vec![])).await {
        LlmError::Stream(message) => assert!(message.contains("before [DONE]"), "{message}"),
        other => panic!("expected premature EOF error, got {other:?}"),
    }
}

#[tokio::test]
async fn terminal_finish_reason_allows_clean_eof_without_done_marker() {
    let server = MockServer::start(vec![Script::sse(vec![
        data(role_chunk("chat_eof_complete")),
        data(delta_chunk(
            "chat_eof_complete",
            json!({"content": "complete"}),
            None,
        )),
        data(delta_chunk("chat_eof_complete", json!({}), Some("stop"))),
        data(usage_chunk("chat_eof_complete", 20, 5, 4, 0)),
    ])])
    .await;
    let driver = driver_for(&server.url(), None, 0);
    let events = collect_ok(&driver, request(vec![]))
        .await
        .expect("finish_reason terminal EOF must complete");
    let (id, usage) = completed(&events);
    assert_eq!(id, "chat_eof_complete");
    assert_eq!(usage.input_tokens, 20);
    assert!(events.iter().any(|event| matches!(
        event,
        LlmStreamEvent::ItemDone(AssistantItem::Message { text, .. }) if text == "complete"
    )));
}

#[tokio::test]
async fn chat_cancellation_interrupts_stream_and_pre_cancel_skips_http() {
    let server = MockServer::start(vec![Script::sse(vec![
        data(role_chunk("chat_cancel")),
        delayed_data(
            300,
            delta_chunk("chat_cancel", json!({"content": "late"}), Some("stop")),
        ),
        delayed_data(0, usage_chunk("chat_cancel", 1, 0, 1, 0)),
        done(),
    ])])
    .await;
    let driver = driver_for(&server.url(), None, 0);
    let token = CancellationToken::new();
    let mut stream = driver
        .stream_response(request(vec![]), token.clone())
        .await
        .expect("start live Chat stream");
    let first = stream.next().await.expect("first event").expect("first ok");
    assert!(matches!(first, LlmStreamEvent::ResponseCreated { .. }));
    token.cancel();
    let next = tokio::time::timeout(Duration::from_secs(1), stream.next())
        .await
        .expect("prompt Chat cancellation");
    assert!(matches!(next, Some(Err(LlmError::Canceled))));
    assert!(stream.next().await.is_none());
    assert_eq!(server.requests().len(), 1);

    let cancelled = CancellationToken::new();
    cancelled.cancel();
    let result = driver.stream_response(request(vec![]), cancelled).await;
    assert!(matches!(result, Err(LlmError::Canceled)));
    assert_eq!(server.requests().len(), 1, "pre-cancel must not issue HTTP");
}

#[tokio::test]
async fn late_or_missing_response_ids_have_stable_unique_item_ids() {
    let late_id = vec![
        data(delta_chunk(
            "",
            json!({"content": "A", "reasoning_content": "R"}),
            None,
        )),
        data(role_chunk("chat_late")),
        data(delta_chunk(
            "chat_late",
            json!({"content": "B", "reasoning_content": "2"}),
            Some("stop"),
        )),
        data(usage_chunk("chat_late", 20, 0, 4, 2)),
        done(),
    ];
    let no_id = vec![
        data(role_chunk("")),
        data(delta_chunk(
            "",
            json!({
                "content": "second",
                "tool_calls": [{
                    "index": 0,
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{\"path\":\"a\"}"}
                }]
            }),
            None,
        )),
        data(delta_chunk("", json!({}), Some("tool_calls"))),
        data(usage_chunk("", 10, 0, 4, 0)),
        done(),
    ];
    let server = MockServer::start(vec![Script::sse(late_id), Script::sse(no_id)]).await;
    let driver = driver_for(&server.url(), None, 0);
    let late = collect_ok(&driver, request(vec![]))
        .await
        .expect("late response ID stream");
    let second = collect_ok(&driver, request(vec![]))
        .await
        .expect("response without a provider ID");

    let created_id = |events: &[LlmStreamEvent]| match events.first() {
        Some(LlmStreamEvent::ResponseCreated { response_id }) => response_id.clone(),
        other => panic!("expected ResponseCreated, got {other:?}"),
    };
    let first_id = created_id(&late);
    let second_id = created_id(&second);
    assert!(first_id.starts_with("chat_stream_"), "{first_id}");
    assert_ne!(first_id, second_id);
    assert_ne!(second_id, "chat_late");
    assert_eq!(completed(&late).0, first_id);
    assert_eq!(completed(&second).0, second_id);

    for event in &late {
        match event {
            LlmStreamEvent::TextDelta { item_id, .. } => {
                assert_eq!(item_id, &format!("msg_{first_id}_0"))
            }
            LlmStreamEvent::ReasoningDelta { item_id, .. } => {
                assert_eq!(item_id, &format!("rs_{first_id}_0"))
            }
            _ => {}
        }
    }
    let second_items: Vec<AssistantItem> = second
        .iter()
        .filter_map(|event| match event {
            LlmStreamEvent::ItemDone(item) => Some(item.clone()),
            _ => None,
        })
        .collect();
    assert!(second_items.iter().any(|item| matches!(
        item,
        AssistantItem::Message { id, text, .. }
            if id == &format!("msg_{second_id}_0") && text == "second"
    )));
    let call = second_items
        .iter()
        .find_map(|item| match item {
            AssistantItem::FunctionCall {
                id,
                call_id,
                arguments_raw,
                ..
            } => Some((id, call_id, arguments_raw)),
            _ => None,
        })
        .expect("tool call without a provider-generated ID");
    assert_eq!(call.0, &format!("fc_{second_id}_0_0"));
    assert!(call.1.starts_with(&format!("chat_{second_id}_0_call_")));
    assert_eq!(call.2.get(), r#""{\"path\":\"a\"}""#);
    assert!(second.iter().any(|event| matches!(
        event,
        LlmStreamEvent::FunctionCallAdded { item_id, call_id, .. }
            if item_id == call.0 && call_id == call.1
    )));

    let late_message_id = late.iter().find_map(|event| match event {
        LlmStreamEvent::ItemDone(AssistantItem::Message { id, .. }) => Some(id),
        _ => None,
    });
    assert!(!second_items.iter().any(|item| match item {
        AssistantItem::Message { id, .. }
        | AssistantItem::FunctionCall { id, .. }
        | AssistantItem::Reasoning { id, .. } => Some(id) == late_message_id,
    }));
}
