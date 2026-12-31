//! Regression tests covering all round-1 review findings (F1–F10).

use std::collections::{BTreeMap, VecDeque};
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::future::BoxFuture;
use futures::{stream, Stream};
use rworker_core::batch::detect_builtin_spill;
use rworker_core::{
    extract_provider_models_overlay, parse_models_value, resolve_endpoint_config,
    resolve_endpoint_config_with_model, LlmDriverFactory, ResolvedEndpointConfig, RuntimeHub,
    RuntimeOverrides, SessionMetricsState, SessionSettings,
};
use rworker_llm::{LlmDriver, LlmError, LlmRequest, LlmStreamEvent};
use rworker_wire::{
    ApiProtocol, AssistantItem, HistoryReplayMode, IpcConfigChanges, IpcContentBlock,
    IpcMcpServerConfig, IpcOutbound, IpcPersistence, IpcPersistenceData, IpcPromptInput,
    IpcPromptResult, IpcRequest, IpcSessionConfig, IpcTimelineItem, IpcToolCallDetail,
    NullablePatch, NormalizedUsage, SessionEventPayload, SessionHeader, TranscriptRecord,
    TurnEntry, UserContentPart, IPC_PROTOCOL_VERSION,
};
use serde_json::value::RawValue;
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, Notify};
use tokio_util::sync::CancellationToken;

type EventRx = mpsc::UnboundedReceiver<IpcOutbound>;
type EventStream = Pin<Box<dyn Stream<Item = Result<LlmStreamEvent, LlmError>> + Send>>;

// ---------------------------------------------------------------------------
// Shared test helpers
// ---------------------------------------------------------------------------

struct ScriptedStep {
    events: Vec<Result<LlmStreamEvent, LlmError>>,
    /// Optional delay before emitting each event index (in ms).
    delays_ms: Vec<u64>,
    err: Option<LlmError>,
    notify_on_start: Option<Arc<Notify>>,
    wait_on_start: Option<Arc<Notify>>,
}

impl ScriptedStep {
    fn ok(events: Vec<LlmStreamEvent>) -> Self {
        Self {
            events: events.into_iter().map(Ok).collect(),
            delays_ms: Vec::new(),
            err: None,
            notify_on_start: None,
            wait_on_start: None,
        }
    }

    fn err(e: LlmError) -> Self {
        Self {
            events: Vec::new(),
            delays_ms: Vec::new(),
            err: Some(e),
            notify_on_start: None,
            wait_on_start: None,
        }
    }
}

struct ScriptedDriver {
    steps: Arc<Mutex<VecDeque<ScriptedStep>>>,
    captured: Arc<Mutex<Vec<LlmRequest>>>,
}

impl LlmDriver for ScriptedDriver {
    fn stream_response(
        &self,
        req: LlmRequest,
        cancel: CancellationToken,
    ) -> BoxFuture<'_, Result<EventStream, LlmError>> {
        Box::pin(async move {
            self.captured.lock().unwrap().push(req);
            let step = self.steps.lock().unwrap().pop_front().ok_or_else(|| {
                LlmError::Stream("ScriptedDriver ran out of scripted steps".to_string())
            })?;
            if let Some(n) = step.notify_on_start {
                n.notify_waiters();
            }
            if let Some(w) = step.wait_on_start {
                tokio::select! {
                    _ = w.notified() => {}
                    _ = cancel.cancelled() => return Err(LlmError::Canceled),
                }
            }
            if let Some(err) = step.err {
                return Err(err);
            }
            let pairs: Vec<(u64, Result<LlmStreamEvent, LlmError>)> = step
                .events
                .into_iter()
                .enumerate()
                .map(|(idx, ev)| (step.delays_ms.get(idx).copied().unwrap_or(0), ev))
                .collect();
            let s = stream::unfold(
                (VecDeque::from(pairs), cancel),
                |(mut queue, cancel)| async move {
                    let (delay_ms, ev) = queue.pop_front()?;
                    if delay_ms > 0 {
                        tokio::select! {
                            _ = tokio::time::sleep(Duration::from_millis(delay_ms)) => {}
                            _ = cancel.cancelled() => {
                                return Some((Err(LlmError::Canceled), (queue, cancel)));
                            }
                        }
                    }
                    Some((ev, (queue, cancel)))
                },
            );
            Ok(Box::pin(s) as EventStream)
        })
    }
}

struct ScriptedFactory {
    steps: Arc<Mutex<VecDeque<ScriptedStep>>>,
    captured: Arc<Mutex<Vec<LlmRequest>>>,
}

impl ScriptedFactory {
    fn new(steps: Vec<ScriptedStep>) -> (Arc<Self>, Arc<Mutex<Vec<LlmRequest>>>) {
        let captured = Arc::new(Mutex::new(Vec::new()));
        let factory = Arc::new(Self {
            steps: Arc::new(Mutex::new(VecDeque::from(steps))),
            captured: captured.clone(),
        });
        (factory, captured)
    }
}

impl LlmDriverFactory for ScriptedFactory {
    fn build(
        &self,
        _endpoint: &ResolvedEndpointConfig,
        _lo: &reqwest::Client,
        _ext: &reqwest::Client,
        _overrides: &RuntimeOverrides,
    ) -> Arc<dyn LlmDriver> {
        Arc::new(ScriptedDriver {
            steps: self.steps.clone(),
            captured: self.captured.clone(),
        })
    }
}

fn usage(input: u64, cached: u64, output: u64) -> NormalizedUsage {
    NormalizedUsage {
        input_tokens: input,
        cached_input_tokens: cached,
        output_tokens: output,
        reasoning_tokens: 0,
        total_context_tokens: input + output,
        context_window_max_tokens: Some(128_000),
    }
}

fn fn_call(id: &str, call_id: &str, name: &str, args: Value) -> AssistantItem {
    let args_json = serde_json::to_string(&args).unwrap();
    let raw_str = serde_json::to_string(&args_json).unwrap();
    AssistantItem::FunctionCall {
        id: id.to_string(),
        call_id: call_id.to_string(),
        name: name.to_string(),
        arguments_raw: RawValue::from_string(raw_str).unwrap(),
    }
}

fn msg_item(id: &str, text: &str) -> AssistantItem {
    AssistantItem::Message {
        id: id.to_string(),
        text: text.to_string(),
        status: None,
    }
}

fn base_config(cwd: &std::path::Path) -> IpcSessionConfig {
    IpcSessionConfig {
        cwd: cwd.display().to_string(),
        model: Some("byr/deepseek-v4.1-flash-coder".to_string()),
        mode: Some("auto".to_string()),
        thinking_option: None,
        system_prompt: Some("sys".to_string()),
        append_system_prompt: None,
        provider_options: BTreeMap::new(),
        env: BTreeMap::new(),
        mcp_servers: BTreeMap::new(),
        tool_policy: None,
        title: None,
        persist: true,
    }
}

async fn init_hub(hub: &RuntimeHub, rx: &mut EventRx, caps: Vec<&str>) {
    hub.handle_request(IpcRequest::Initialize {
        request_id: "init-1".to_string(),
        protocol_version: IPC_PROTOCOL_VERSION,
        capabilities: caps.into_iter().map(str::to_string).collect(),
        defaults: None,
    })
    .await;
    let ev = tokio::time::timeout(Duration::from_secs(3), rx.recv())
        .await
        .unwrap()
        .unwrap();
    assert!(matches!(ev, IpcOutbound::Initialized { .. }));
}

async fn recv_until<F>(rx: &mut EventRx, pred: F) -> Vec<IpcOutbound>
where
    F: Fn(&IpcOutbound) -> bool,
{
    let mut out = Vec::new();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        let ev = tokio::time::timeout_at(deadline, rx.recv())
            .await
            .expect("timed out waiting for expected IPC event")
            .expect("IPC event channel closed");
        let done = pred(&ev);
        out.push(ev);
        if done {
            break;
        }
    }
    out
}

async fn drain_available(rx: &mut EventRx) -> Vec<IpcOutbound> {
    let mut out = Vec::new();
    while let Ok(ev) = rx.try_recv() {
        out.push(ev);
    }
    out
}

struct MockMcpState {
    tools_list_calls: AtomicUsize,
    delete_calls: AtomicUsize,
    auth_headers: Mutex<Vec<String>>,
    large_tool_payload: Mutex<Option<String>>,
}

async fn start_mock_mcp_server(large_payload: Option<String>) -> (String, Arc<MockMcpState>) {
    let state = Arc::new(MockMcpState {
        tools_list_calls: AtomicUsize::new(0),
        delete_calls: AtomicUsize::new(0),
        auth_headers: Mutex::new(Vec::new()),
        large_tool_payload: Mutex::new(large_payload),
    });
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let state_bg = state.clone();

    tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let st = state_bg.clone();
            tokio::spawn(async move {
                loop {
                    let mut buf = Vec::new();
                    let mut tmp = [0u8; 4096];
                    let header_end = loop {
                        let Ok(n) = stream.read(&mut tmp).await else {
                            return;
                        };
                        if n == 0 {
                            return;
                        }
                        buf.extend_from_slice(&tmp[..n]);
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            break pos + 4;
                        }
                    };
                    let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
                    let mut method = String::new();
                    let mut content_len = 0usize;
                    let mut auth = String::new();
                    for (idx, line) in head.lines().enumerate() {
                        if idx == 0 {
                            method = line.split_whitespace().next().unwrap_or("").to_string();
                        } else if let Some((k, v)) = line.split_once(':') {
                            if k.eq_ignore_ascii_case("content-length") {
                                content_len = v.trim().parse().unwrap_or(0);
                            } else if k.eq_ignore_ascii_case("authorization") {
                                auth = v.trim().to_string();
                            }
                        }
                    }
                    let mut body = buf[header_end..].to_vec();
                    while body.len() < content_len {
                        let Ok(n) = stream.read(&mut tmp).await else {
                            return;
                        };
                        if n == 0 {
                            break;
                        }
                        body.extend_from_slice(&tmp[..n]);
                    }
                    body.truncate(content_len);

                    if method.eq_ignore_ascii_case("DELETE") {
                        st.delete_calls.fetch_add(1, Ordering::SeqCst);
                        let resp = "HTTP/1.1 200 OK\r\ncontent-length: 0\r\n\r\n";
                        let _ = stream.write_all(resp.as_bytes()).await;
                        continue;
                    }
                    if !auth.is_empty() {
                        st.auth_headers.lock().unwrap().push(auth);
                    }
                    let req: Value = match serde_json::from_slice(&body) {
                        Ok(v) => v,
                        Err(_) => {
                            let resp = "HTTP/1.1 202 Accepted\r\ncontent-length: 0\r\n\r\n";
                            let _ = stream.write_all(resp.as_bytes()).await;
                            continue;
                        }
                    };
                    let rpc_method = req.get("method").and_then(Value::as_str).unwrap_or("");
                    let id = req.get("id").cloned();
                    let result = match rpc_method {
                        "initialize" => Some(json!({
                            "protocolVersion": "2025-03-26",
                            "capabilities": { "tools": {} },
                            "serverInfo": { "name": "mock-mcp", "version": "1.0.0" }
                        })),
                        "notifications/initialized" => None,
                        "tools/list" => {
                            st.tools_list_calls.fetch_add(1, Ordering::SeqCst);
                            Some(json!({
                                "tools": [{
                                    "name": "echo",
                                    "description": "Echo tool",
                                    "inputSchema": {
                                        "type": "object",
                                        "properties": { "msg": { "type": "string" } }
                                    }
                                }]
                            }))
                        }
                        "tools/call" => {
                            let text = st
                                .large_tool_payload
                                .lock()
                                .unwrap()
                                .clone()
                                .unwrap_or_else(|| "echo-ok".to_string());
                            Some(json!({
                                "content": [{ "type": "text", "text": text }],
                                "isError": false
                            }))
                        }
                        _ => Some(json!({})),
                    };

                    if let (Some(id_val), Some(res_val)) = (id, result) {
                        let resp_body = serde_json::to_vec(&json!({
                            "jsonrpc": "2.0",
                            "id": id_val,
                            "result": res_val
                        }))
                        .unwrap();
                        let header = format!(
                            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\nmcp-session-id: mock-sess-1\r\ncontent-length: {}\r\n\r\n",
                            resp_body.len()
                        );
                        if stream.write_all(header.as_bytes()).await.is_err() {
                            return;
                        }
                        if stream.write_all(&resp_body).await.is_err() {
                            return;
                        }
                    } else {
                        let resp = "HTTP/1.1 202 Accepted\r\ncontent-length: 0\r\n\r\n";
                        if stream.write_all(resp.as_bytes()).await.is_err() {
                            return;
                        }
                    }
                }
            });
        }
    });

    (format!("http://{addr}/mcp"), state)
}

// ---------------------------------------------------------------------------
// F1: Torn trailing multi-byte UTF-8 JSONL line is physically truncated &
//     cold-reopens cleanly a SECOND time.
// ---------------------------------------------------------------------------
#[tokio::test]
async fn f1_crash_recovery_truncates_torn_utf8_tail_and_reopens_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().join("repo");
    let tdir = dir.path().join("transcripts");
    std::fs::create_dir_all(&cwd).unwrap();
    std::fs::create_dir_all(&tdir).unwrap();

    let sid = "f1-torn-utf8";
    let path = tdir.join(format!("{sid}.jsonl"));

    let header = TranscriptRecord::SessionHeader(SessionHeader {
        schema_version: 1,
        session_id: sid.to_string(),
        cwd: cwd.display().to_string(),
        model: "byr/deepseek-v4.1-flash-coder".to_string(),
        created_at_ms: 1000,
        frozen_system_prompt: "frozen-sys".to_string(),
        frozen_tools_raw: RawValue::from_string("[]".to_string()).unwrap(),
        title: Some("Recovered Title".to_string()),
    });
    let user = TranscriptRecord::TurnEntry {
        entry: TurnEntry::User {
            id: "u1".to_string(),
            client_message_id: Some("cm1".to_string()),
            content: vec![UserContentPart::Text {
                text: "run something".to_string(),
            }],
            is_steer: false,
            timestamp_ms: 1001,
        },
    };
    let unclosed = TranscriptRecord::TurnEntry {
        entry: TurnEntry::Assistant {
            id: "a1".to_string(),
            turn_id: "t1".to_string(),
            items: vec![fn_call("fc1", "call_1", "read", json!({"path": "a.txt"}))],
            usage: Some(usage(100, 50, 20)),
            timestamp_ms: 1002,
        },
    };

    let mut raw = Vec::new();
    for rec in [&header, &user, &unclosed] {
        raw.extend_from_slice(serde_json::to_string(rec).unwrap().as_bytes());
        raw.push(b'\n');
    }
    // Torn trailing line containing an incomplete 3-byte UTF-8 sequence (0xE4 0xB8).
    raw.extend_from_slice(b"{\"record_type\":\"turn_entry\",\"partial\":\"\xe4\xb8");
    std::fs::write(&path, &raw).unwrap();

    // Cold reopen #1 (recovers, truncates torn tail, appends healed ToolBatchResult).
    let (tx, mut rx) = mpsc::unbounded_channel();
    let (factory, _) = ScriptedFactory::new(vec![]);
    let hub1 = RuntimeHub::with_options(tdir.clone(), tx, RuntimeOverrides::default(), factory).unwrap();
    init_hub(&hub1, &mut rx, vec!["session.metrics"]).await;
    let mut cfg = base_config(&cwd);
    cfg.model = None; // Also verify F8: header.model restored!
    cfg.title = None; // Also verify F8: header.title restored!
    hub1.handle_request(IpcRequest::SessionOpen {
        request_id: "open-1".to_string(),
        session_id: sid.to_string(),
        config: cfg.clone(),
        persistence: None,
        history: HistoryReplayMode::Replay,
    })
    .await;
    let open1 = recv_until(&mut rx, |ev| {
        matches!(ev, IpcOutbound::Event { payload: SessionEventPayload::SessionReady { .. }, .. })
    })
    .await;
    assert!(open1.iter().any(|ev| matches!(
        ev,
        IpcOutbound::Event {
            payload: SessionEventPayload::SessionOpened { title: Some(t), .. },
            ..
        } if t == "Recovered Title"
    )));
    hub1.shutdown().await;

    // Every non-empty line on disk MUST now parse as valid UTF-8 and valid TranscriptRecord!
    let disk = std::fs::read_to_string(&path).expect("transcript must be valid UTF-8 after heal");
    let records: Vec<TranscriptRecord> = disk
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str::<TranscriptRecord>(l).expect("every line must be valid JSONL"))
        .collect();
    assert!(records.iter().any(|r| matches!(
        r,
        TranscriptRecord::TurnEntry {
            entry: TurnEntry::ToolBatchResult { results, .. }
        } if results.len() == 1 && results[0].is_error && results[0].content == "Interrupted by process termination"
    )));

    // Cold reopen #2 on the healed transcript must succeed without 'corrupt JSONL'.
    let (tx2, mut rx2) = mpsc::unbounded_channel();
    let (factory2, _) = ScriptedFactory::new(vec![]);
    let hub2 = RuntimeHub::with_options(tdir.clone(), tx2, RuntimeOverrides::default(), factory2).unwrap();
    init_hub(&hub2, &mut rx2, vec![]).await;
    hub2.handle_request(IpcRequest::SessionOpen {
        request_id: "open-2".to_string(),
        session_id: sid.to_string(),
        config: cfg,
        persistence: None,
        history: HistoryReplayMode::Replay,
    })
    .await;
    let open2 = recv_until(&mut rx2, |ev| {
        matches!(ev, IpcOutbound::Event { payload: SessionEventPayload::SessionReady { .. }, .. })
    })
    .await;
    assert!(!open2.iter().any(|ev| matches!(ev, IpcOutbound::RequestFailed { .. })));
    hub2.shutdown().await;
}

// ---------------------------------------------------------------------------
// F2: Closing a session mid-tool-execution awaits turn task, persists canceled
//     ToolBatchResult, emits terminal TurnState BEFORE SessionClosed, and warm
//     reopens cleanly.
// ---------------------------------------------------------------------------
#[tokio::test]
async fn f2_close_mid_tool_execution_awaits_turn_and_orders_events() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().join("repo");
    let tdir = dir.path().join("transcripts");
    std::fs::create_dir_all(&cwd).unwrap();
    std::fs::create_dir_all(&tdir).unwrap();

    let (factory, _) = ScriptedFactory::new(vec![
        ScriptedStep::ok(vec![
            LlmStreamEvent::ItemDone(fn_call("fc1", "call_slow", "bash", json!({"command": "sleep 0.5"}))),
            LlmStreamEvent::Completed {
                response_id: "r1".to_string(),
                usage: usage(10, 0, 5),
            },
        ]),
        ScriptedStep::ok(vec![
            LlmStreamEvent::ItemDone(msg_item("m1", "done")),
            LlmStreamEvent::Completed {
                response_id: "r2".to_string(),
                usage: usage(10, 0, 5),
            },
        ]),
    ]);
    let (tx, mut rx) = mpsc::unbounded_channel();
    let hub = RuntimeHub::with_options(tdir.clone(), tx, RuntimeOverrides::default(), factory).unwrap();
    init_hub(&hub, &mut rx, vec![]).await;

    let sid = "f2-close-mid-tool";
    hub.handle_request(IpcRequest::SessionOpen {
        request_id: "open-1".to_string(),
        session_id: sid.to_string(),
        config: base_config(&cwd),
        persistence: None,
        history: HistoryReplayMode::Skip,
    })
    .await;
    recv_until(&mut rx, |ev| matches!(ev, IpcOutbound::Event { payload: SessionEventPayload::SessionReady { .. }, .. })).await;

    hub.handle_request(IpcRequest::SessionPrompt {
        session_id: sid.to_string(),
        client_message_id: "cm-1".to_string(),
        input: IpcPromptInput::Message {
            content: vec![IpcContentBlock::Text { text: "run slow bash".to_string() }],
        },
        clear_pending_permissions: false,
    })
    .await;

    // Wait until the bash tool call starts running.
    recv_until(&mut rx, |ev| matches!(
        ev,
        IpcOutbound::Event {
            payload: SessionEventPayload::TimelineItem {
                item: IpcTimelineItem::ToolCall { status: rworker_wire::IpcToolCallStatus::Running, .. }
            },
            ..
        }
    )).await;

    // Close mid-tool-execution.
    hub.handle_request(IpcRequest::SessionClose {
        request_id: "close-1".to_string(),
        session_id: sid.to_string(),
    })
    .await;
    let close_events = recv_until(&mut rx, |ev| matches!(
        ev,
        IpcOutbound::RequestCompleted { request_id } if request_id == "close-1"
    )).await;

    let turn_canceled_idx = close_events.iter().position(|ev| matches!(
        ev,
        IpcOutbound::Event { payload: SessionEventPayload::TurnState { state, .. }, .. } if state == "canceled"
    )).expect("must emit TurnState(canceled) before closing");
    let closed_idx = close_events.iter().position(|ev| matches!(
        ev,
        IpcOutbound::Event { payload: SessionEventPayload::SessionClosed { .. }, .. }
    )).expect("must emit SessionClosed");
    assert!(turn_canceled_idx < closed_idx, "TurnState(canceled) must precede SessionClosed");

    // Verify JSONL contains the closed ToolBatchResult.
    let disk = std::fs::read_to_string(tdir.join(format!("{sid}.jsonl"))).unwrap();
    let recs: Vec<TranscriptRecord> = disk
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert!(recs.iter().any(|r| matches!(
        r,
        TranscriptRecord::TurnEntry { entry: TurnEntry::ToolBatchResult { results, .. } }
        if results.iter().any(|res| res.call_id == "call_slow" && res.is_error)
    )));

    // Warm reopen succeeds cleanly.
    hub.handle_request(IpcRequest::SessionOpen {
        request_id: "open-2".to_string(),
        session_id: sid.to_string(),
        config: base_config(&cwd),
        persistence: None,
        history: HistoryReplayMode::Replay,
    })
    .await;
    recv_until(&mut rx, |ev| matches!(ev, IpcOutbound::Event { payload: SessionEventPayload::SessionReady { .. }, .. })).await;
    hub.shutdown().await;
}

// ---------------------------------------------------------------------------
// F2/F3/F8: persist=false creates no JSONL, emits persistence=None, hidden
//           from sessions.list, AND shuts down MCP cleanly on close & shutdown.
// ---------------------------------------------------------------------------
#[tokio::test]
async fn f2_f3_persist_false_no_jsonl_and_mcp_shutdown_runs() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().join("repo");
    let tdir = dir.path().join("transcripts");
    std::fs::create_dir_all(&cwd).unwrap();
    std::fs::create_dir_all(&tdir).unwrap();

    let (mcp_url, mcp_state) = start_mock_mcp_server(None).await;
    let (factory, _) = ScriptedFactory::new(vec![]);
    let (tx, mut rx) = mpsc::unbounded_channel();
    let hub = RuntimeHub::with_options(tdir.clone(), tx, RuntimeOverrides::default(), factory).unwrap();
    init_hub(&hub, &mut rx, vec![]).await;

    let mut cfg = base_config(&cwd);
    cfg.persist = false;
    cfg.mcp_servers.insert(
        "mock".to_string(),
        IpcMcpServerConfig::Http {
            url: mcp_url.clone(),
            headers: BTreeMap::from([("Authorization".to_string(), "Bearer t1".to_string())]),
            always_load: true,
        },
    );

    hub.handle_request(IpcRequest::SessionOpen {
        request_id: "open-ephemeral".to_string(),
        session_id: "ephemeral-1".to_string(),
        config: cfg.clone(),
        persistence: None,
        history: HistoryReplayMode::Skip,
    })
    .await;
    let evs = recv_until(&mut rx, |ev| matches!(ev, IpcOutbound::Event { payload: SessionEventPayload::SessionReady { .. }, .. })).await;
    assert!(evs.iter().any(|ev| matches!(
        ev,
        IpcOutbound::Event { payload: SessionEventPayload::SessionOpened { persistence: None, .. }, .. }
    )));
    assert_eq!(std::fs::read_dir(&tdir).unwrap().count(), 0, "persist=false must not create JSONL");

    // sessions.list must be empty.
    hub.handle_request(IpcRequest::SessionsList {
        request_id: "list-1".to_string(),
        query: None,
        cwd: None,
        limit: None,
    })
    .await;
    let list_evs = recv_until(&mut rx, |ev| matches!(ev, IpcOutbound::Sessions { .. })).await;
    assert!(list_evs.iter().any(|ev| matches!(ev, IpcOutbound::Sessions { sessions, .. } if sessions.is_empty())));

    // Close persist=false session -> MCP shutdown() must send DELETE!
    hub.handle_request(IpcRequest::SessionClose {
        request_id: "close-ephemeral".to_string(),
        session_id: "ephemeral-1".to_string(),
    })
    .await;
    recv_until(&mut rx, |ev| matches!(ev, IpcOutbound::RequestCompleted { request_id } if request_id == "close-ephemeral")).await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    let deletes_after_close = mcp_state.delete_calls.load(Ordering::SeqCst);
    assert!(deletes_after_close >= 1, "MCP shutdown must send DELETE on persist=false close");

    // Now open a persistent session and verify RuntimeManager::shutdown() sends DELETE too!
    cfg.persist = true;
    hub.handle_request(IpcRequest::SessionOpen {
        request_id: "open-persist".to_string(),
        session_id: "persist-1".to_string(),
        config: cfg,
        persistence: None,
        history: HistoryReplayMode::Skip,
    })
    .await;
    recv_until(&mut rx, |ev| matches!(ev, IpcOutbound::Event { payload: SessionEventPayload::SessionReady { .. }, .. })).await;

    hub.shutdown().await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    let deletes_after_shutdown = mcp_state.delete_calls.load(Ordering::SeqCst);
    assert!(
        deletes_after_shutdown > deletes_after_close,
        "MCP shutdown must send DELETE during RuntimeManager::shutdown()"
    );
}

// ---------------------------------------------------------------------------
// F3: Queued steer discarded on cancel/error so can_stop_runtime becomes true
//     and stale steer never leaks into the next turn.
// ---------------------------------------------------------------------------
#[tokio::test]
async fn f3_steer_cleared_on_cancel_and_error_unwedges_can_stop_runtime() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().join("repo");
    let tdir = dir.path().join("transcripts");
    std::fs::create_dir_all(&cwd).unwrap();
    std::fs::create_dir_all(&tdir).unwrap();

    let wait_notify = Arc::new(Notify::new());
    let started_notify = Arc::new(Notify::new());
    let (factory, captured) = ScriptedFactory::new(vec![
        // Turn 1: waits until steer is queued, then gets canceled.
        ScriptedStep {
            events: vec![Ok(LlmStreamEvent::ItemDone(msg_item("m1", "never")))],
            delays_ms: Vec::new(),
            err: None,
            notify_on_start: Some(started_notify.clone()),
            wait_on_start: Some(wait_notify.clone()),
        },
        // Turn 2: errors immediately after steer is queued.
        ScriptedStep::err(LlmError::Stream("boom".to_string())),
        // Turn 3: clean prompt must NOT contain stale steers from Turn 1 or Turn 2.
        ScriptedStep::ok(vec![
            LlmStreamEvent::ItemDone(msg_item("m3", "clean")),
            LlmStreamEvent::Completed {
                response_id: "r3".to_string(),
                usage: usage(10, 0, 5),
            },
        ]),
    ]);

    let (tx, mut rx) = mpsc::unbounded_channel();
    let hub = RuntimeHub::with_options(tdir, tx, RuntimeOverrides::default(), factory).unwrap();
    init_hub(&hub, &mut rx, vec![]).await;

    let sid = "f3-steer-cancel";
    hub.handle_request(IpcRequest::SessionOpen {
        request_id: "open-1".to_string(),
        session_id: sid.to_string(),
        config: base_config(&cwd),
        persistence: None,
        history: HistoryReplayMode::Skip,
    })
    .await;
    recv_until(&mut rx, |ev| matches!(ev, IpcOutbound::Event { payload: SessionEventPayload::SessionReady { .. }, .. })).await;

    // Start turn 1.
    hub.handle_request(IpcRequest::SessionPrompt {
        session_id: sid.to_string(),
        client_message_id: "p1".to_string(),
        input: IpcPromptInput::Message {
            content: vec![IpcContentBlock::Text { text: "turn one".to_string() }],
        },
        clear_pending_permissions: false,
    })
    .await;
    started_notify.notified().await;

    // Queue steer during turn 1, then cancel turn 1.
    hub.handle_request(IpcRequest::SessionSteer {
        session_id: sid.to_string(),
        client_message_id: "steer-stale".to_string(),
        content: vec![IpcContentBlock::Text { text: "STALE STEER DO NOT LEAK".to_string() }],
    })
    .await;
    recv_until(&mut rx, |ev| matches!(
        ev,
        IpcOutbound::Event {
            payload: SessionEventPayload::PromptResult {
                client_message_id,
                result: IpcPromptResult::Steer { .. }
            },
            ..
        } if client_message_id == "steer-stale"
    )).await;

    hub.handle_request(IpcRequest::SessionCancel {
        request_id: "cancel-1".to_string(),
        session_id: sid.to_string(),
    })
    .await;
    recv_until(&mut rx, |ev| matches!(
        ev,
        IpcOutbound::Event { payload: SessionEventPayload::TurnState { state, .. }, .. } if state == "canceled"
    )).await;

    // Wait briefly for Finishing -> Idle transition.
    tokio::time::sleep(Duration::from_millis(30)).await;
    let handle = hub.session(sid).await.unwrap();
    assert!(handle.can_stop_runtime(), "can_stop_runtime must be true after canceled turn with queued steer");

    // Turn 2 errors.
    hub.handle_request(IpcRequest::SessionPrompt {
        session_id: sid.to_string(),
        client_message_id: "p2".to_string(),
        input: IpcPromptInput::Message {
            content: vec![IpcContentBlock::Text { text: "turn two".to_string() }],
        },
        clear_pending_permissions: false,
    })
    .await;
    recv_until(&mut rx, |ev| matches!(
        ev,
        IpcOutbound::Event { payload: SessionEventPayload::TurnState { state, .. }, .. } if state == "failed"
    )).await;
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert!(handle.can_stop_runtime());

    // Turn 3 must NOT contain the canceled turn's steer.
    hub.handle_request(IpcRequest::SessionPrompt {
        session_id: sid.to_string(),
        client_message_id: "p3".to_string(),
        input: IpcPromptInput::Message {
            content: vec![IpcContentBlock::Text { text: "turn three".to_string() }],
        },
        clear_pending_permissions: false,
    })
    .await;
    recv_until(&mut rx, |ev| matches!(
        ev,
        IpcOutbound::Event { payload: SessionEventPayload::TurnState { state, .. }, .. } if state == "completed"
    )).await;

    {
        let reqs = captured.lock().unwrap();
        let last_req = reqs.last().unwrap();
        let history_json = serde_json::to_string(&last_req.history).unwrap();
        assert!(!history_json.contains("STALE STEER DO NOT LEAK"));
    }
    hub.shutdown().await;
}

// ---------------------------------------------------------------------------
// F4: Timer-driven 40ms StreamThrottler flushes intermediate snapshots across
//     stream pauses before ItemDone.
// ---------------------------------------------------------------------------
#[tokio::test]
async fn f4_stream_throttler_flushes_intermediate_snapshot_during_pause() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().join("repo");
    let tdir = dir.path().join("transcripts");
    std::fs::create_dir_all(&cwd).unwrap();
    std::fs::create_dir_all(&tdir).unwrap();

    let step = ScriptedStep {
        events: vec![
            Ok(LlmStreamEvent::TextDelta {
                item_id: "m1".to_string(),
                delta: "Hello".to_string(),
            }),
            Ok(LlmStreamEvent::TextDelta {
                item_id: "m1".to_string(),
                delta: " world".to_string(),
            }),
            Ok(LlmStreamEvent::ItemDone(msg_item("m1", "Hello world!"))),
            Ok(LlmStreamEvent::Completed {
                response_id: "r1".to_string(),
                usage: usage(10, 0, 5),
            }),
        ],
        // Pause 120ms (> 40ms throttle) after second delta so timer flush MUST fire!
        delays_ms: vec![0, 5, 120, 0],
        err: None,
        notify_on_start: None,
        wait_on_start: None,
    };

    let (factory, _) = ScriptedFactory::new(vec![step]);
    let (tx, mut rx) = mpsc::unbounded_channel();
    let hub = RuntimeHub::with_options(
        tdir,
        tx,
        RuntimeOverrides {
            throttle_interval_ms: Some(40),
            ..Default::default()
        },
        factory,
    )
    .unwrap();
    init_hub(&hub, &mut rx, vec![]).await;

    let sid = "f4-throttle";
    hub.handle_request(IpcRequest::SessionOpen {
        request_id: "open-1".to_string(),
        session_id: sid.to_string(),
        config: base_config(&cwd),
        persistence: None,
        history: HistoryReplayMode::Skip,
    })
    .await;
    recv_until(&mut rx, |ev| matches!(ev, IpcOutbound::Event { payload: SessionEventPayload::SessionReady { .. }, .. })).await;

    hub.handle_request(IpcRequest::SessionPrompt {
        session_id: sid.to_string(),
        client_message_id: "p1".to_string(),
        input: IpcPromptInput::Message {
            content: vec![IpcContentBlock::Text { text: "stream pause".to_string() }],
        },
        clear_pending_permissions: false,
    })
    .await;
    let evs = recv_until(&mut rx, |ev| matches!(
        ev,
        IpcOutbound::Event { payload: SessionEventPayload::TurnState { state, .. }, .. } if state == "completed"
    )).await;

    let texts: Vec<String> = evs
        .iter()
        .filter_map(|ev| match ev {
            IpcOutbound::Event {
                payload:
                    SessionEventPayload::TimelineItem {
                        item: IpcTimelineItem::AssistantMessage { text, .. },
                    },
                ..
            } => Some(text.clone()),
            _ => None,
        })
        .collect();
    assert!(
        texts.iter().any(|t| t == "Hello world"),
        "expected timer-flushed intermediate snapshot 'Hello world', got: {texts:?}"
    );
    hub.shutdown().await;
}

// ---------------------------------------------------------------------------
// F5: Warm cache keyed by persistence_session_id when IPC sessionId changes,
//     consistent x-session-id / <!-- session_id -->, and transactional header
//     validation keeps warm entry intact on failure.
// ---------------------------------------------------------------------------
#[tokio::test]
async fn f5_warm_cache_uses_persistence_session_id_and_preserves_on_bad_header() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().join("repo");
    let tdir = dir.path().join("transcripts");
    std::fs::create_dir_all(&cwd).unwrap();
    std::fs::create_dir_all(&tdir).unwrap();

    let (mcp_url, mcp_state) = start_mock_mcp_server(None).await;
    let (factory, captured) = ScriptedFactory::new(vec![
        ScriptedStep::ok(vec![
            LlmStreamEvent::ItemDone(msg_item("m1", "first")),
            LlmStreamEvent::Completed {
                response_id: "r1".to_string(),
                usage: usage(10, 0, 5),
            },
        ]),
        ScriptedStep::ok(vec![
            LlmStreamEvent::ItemDone(msg_item("m2", "second")),
            LlmStreamEvent::Completed {
                response_id: "r2".to_string(),
                usage: usage(20, 10, 5),
            },
        ]),
    ]);
    let (tx, mut rx) = mpsc::unbounded_channel();
    let hub = RuntimeHub::with_options(tdir, tx, RuntimeOverrides::default(), factory).unwrap();
    init_hub(&hub, &mut rx, vec![]).await;

    let persist_ref = Some(IpcPersistence {
        version: 1,
        data: IpcPersistenceData {
            session_id: "persist-shared".to_string(),
            transcript_path: None,
        },
    });
    let mut cfg = base_config(&cwd);
    cfg.mcp_servers.insert(
        "mock".to_string(),
        IpcMcpServerConfig::Http {
            url: mcp_url.clone(),
            headers: BTreeMap::from([("Authorization".to_string(), "Bearer tok-1".to_string())]),
            always_load: true,
        },
    );

    hub.handle_request(IpcRequest::SessionOpen {
        request_id: "open-alpha".to_string(),
        session_id: "ipc-alpha".to_string(),
        config: cfg.clone(),
        persistence: persist_ref.clone(),
        history: HistoryReplayMode::Skip,
    })
    .await;
    recv_until(&mut rx, |ev| matches!(ev, IpcOutbound::Event { payload: SessionEventPayload::SessionReady { .. }, .. })).await;
    hub.handle_request(IpcRequest::SessionPrompt {
        session_id: "ipc-alpha".to_string(),
        client_message_id: "p1".to_string(),
        input: IpcPromptInput::Message {
            content: vec![IpcContentBlock::Text { text: "hi".to_string() }],
        },
        clear_pending_permissions: false,
    })
    .await;
    recv_until(&mut rx, |ev| matches!(ev, IpcOutbound::Event { payload: SessionEventPayload::TurnState { state, .. }, .. } if state == "completed")).await;

    hub.handle_request(IpcRequest::SessionClose {
        request_id: "close-alpha".to_string(),
        session_id: "ipc-alpha".to_string(),
    })
    .await;
    recv_until(&mut rx, |ev| matches!(ev, IpcOutbound::RequestCompleted { request_id } if request_id == "close-alpha")).await;

    // Attempt warm reopen with an invalid/reserved HTTP header (`accept`): must FAIL without dropping warm cache!
    let mut bad_cfg = cfg.clone();
    bad_cfg.mcp_servers.insert(
        "mock".to_string(),
        IpcMcpServerConfig::Http {
            url: mcp_url.clone(),
            headers: BTreeMap::from([("accept".to_string(), "text/plain".to_string())]),
            always_load: true,
        },
    );
    hub.handle_request(IpcRequest::SessionOpen {
        request_id: "open-bad".to_string(),
        session_id: "ipc-beta".to_string(),
        config: bad_cfg,
        persistence: persist_ref.clone(),
        history: HistoryReplayMode::Skip,
    })
    .await;
    recv_until(&mut rx, |ev| matches!(ev, IpcOutbound::RequestFailed { request_id, .. } if request_id == "open-bad")).await;

    // Valid warm reopen under DIFFERENT IPC session_id must STILL hit warm cache (tools/list == 1)!
    hub.handle_request(IpcRequest::SessionOpen {
        request_id: "open-beta".to_string(),
        session_id: "ipc-beta".to_string(),
        config: cfg,
        persistence: persist_ref,
        history: HistoryReplayMode::Skip,
    })
    .await;
    recv_until(&mut rx, |ev| matches!(ev, IpcOutbound::Event { payload: SessionEventPayload::SessionReady { .. }, .. })).await;
    assert_eq!(
        mcp_state.tools_list_calls.load(Ordering::SeqCst),
        1,
        "warm cache hit must not reconnect MCP or call tools/list twice"
    );

    hub.handle_request(IpcRequest::SessionPrompt {
        session_id: "ipc-beta".to_string(),
        client_message_id: "p2".to_string(),
        input: IpcPromptInput::Message {
            content: vec![IpcContentBlock::Text { text: "again".to_string() }],
        },
        clear_pending_permissions: false,
    })
    .await;
    recv_until(&mut rx, |ev| matches!(ev, IpcOutbound::Event { payload: SessionEventPayload::TurnState { state, .. }, .. } if state == "completed")).await;

    {
        let reqs = captured.lock().unwrap();
        assert_eq!(reqs.len(), 2);
        assert_eq!(reqs[0].session_id, "persist-shared");
        assert_eq!(reqs[1].session_id, "persist-shared");
        assert!(reqs[0].instructions.contains("<!-- session_id: persist-shared -->"));
        assert_eq!(reqs[0].instructions, reqs[1].instructions);
    }
    hub.shutdown().await;
}

// ---------------------------------------------------------------------------
// F6: Concurrent SessionOpen requests serialize cleanly (single SessionHeader,
//     single MCP connection).
// ---------------------------------------------------------------------------
#[tokio::test]
async fn f6_concurrent_session_open_serializes_header_and_mcp() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().join("repo");
    let tdir = dir.path().join("transcripts");
    std::fs::create_dir_all(&cwd).unwrap();
    std::fs::create_dir_all(&tdir).unwrap();

    let (mcp_url, mcp_state) = start_mock_mcp_server(None).await;
    let (factory, _) = ScriptedFactory::new(vec![]);
    let (tx, mut rx) = mpsc::unbounded_channel();
    let hub = Arc::new(RuntimeHub::with_options(tdir.clone(), tx, RuntimeOverrides::default(), factory).unwrap());
    init_hub(&hub, &mut rx, vec![]).await;

    let mut cfg = base_config(&cwd);
    cfg.mcp_servers.insert(
        "mock".to_string(),
        IpcMcpServerConfig::Http {
            url: mcp_url,
            headers: BTreeMap::new(),
            always_load: true,
        },
    );
    let sid = "f6-concurrent";
    let h1 = hub.clone();
    let h2 = hub.clone();
    let c1 = cfg.clone();
    let c2 = cfg;

    let ((), ()) = tokio::join!(
        h1.handle_request(IpcRequest::SessionOpen {
            request_id: "open-a".to_string(),
            session_id: sid.to_string(),
            config: c1,
            persistence: None,
            history: HistoryReplayMode::Skip,
        }),
        h2.handle_request(IpcRequest::SessionOpen {
            request_id: "open-b".to_string(),
            session_id: sid.to_string(),
            config: c2,
            persistence: None,
            history: HistoryReplayMode::Skip,
        })
    );

    let evs = drain_available(&mut rx).await;
    let ready_count = evs
        .iter()
        .filter(|ev| matches!(ev, IpcOutbound::Event { payload: SessionEventPayload::SessionReady { .. }, .. }))
        .count();
    assert_eq!(ready_count, 2);
    assert_eq!(mcp_state.tools_list_calls.load(Ordering::SeqCst), 1);

    let disk = std::fs::read_to_string(tdir.join(format!("{sid}.jsonl"))).unwrap();
    let headers = disk
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str::<TranscriptRecord>(l).unwrap())
        .filter(|r| matches!(r, TranscriptRecord::SessionHeader(_)))
        .count();
    assert_eq!(headers, 1, "concurrent opens must emit exactly one SessionHeader");
    hub.shutdown().await;
}

// ---------------------------------------------------------------------------
// F7: Single approval.resolved on cancel, clearPendingPermissions rejected
//     while turn is active, and oversized MCP detail payload is bounded.
// ---------------------------------------------------------------------------
#[tokio::test]
async fn f7_single_approval_resolved_clear_rejected_and_mcp_detail_bounded() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().join("repo");
    let tdir = dir.path().join("transcripts");
    std::fs::create_dir_all(&cwd).unwrap();
    std::fs::create_dir_all(&tdir).unwrap();

    let huge = "X".repeat(20_000);
    let (mcp_url, _) = start_mock_mcp_server(Some(huge)).await;

    let (factory, _) = ScriptedFactory::new(vec![
        // Turn 1: triggers bash needing approval under mode="ask".
        ScriptedStep::ok(vec![
            LlmStreamEvent::ItemDone(fn_call("fc1", "call_perm", "bash", json!({"command": "echo hi"}))),
            LlmStreamEvent::Completed {
                response_id: "r1".to_string(),
                usage: usage(10, 0, 5),
            },
        ]),
        // Turn 2: calls oversized MCP tool.
        ScriptedStep::ok(vec![
            LlmStreamEvent::ItemDone(fn_call("fc2", "call_huge", "mcp__mock__echo", json!({}))),
            LlmStreamEvent::Completed {
                response_id: "r2".to_string(),
                usage: usage(10, 0, 5),
            },
        ]),
        ScriptedStep::ok(vec![
            LlmStreamEvent::ItemDone(msg_item("m2", "after huge")),
            LlmStreamEvent::Completed {
                response_id: "r3".to_string(),
                usage: usage(10, 0, 5),
            },
        ]),
    ]);

    let (tx, mut rx) = mpsc::unbounded_channel();
    let hub = RuntimeHub::with_options(
        tdir,
        tx,
        RuntimeOverrides {
            max_tool_output_chars: Some(400),
            ..Default::default()
        },
        factory,
    )
    .unwrap();
    init_hub(&hub, &mut rx, vec![]).await;

    let mut cfg = base_config(&cwd);
    cfg.mode = Some("ask".to_string());
    cfg.mcp_servers.insert(
        "mock".to_string(),
        IpcMcpServerConfig::Http {
            url: mcp_url,
            headers: BTreeMap::new(),
            always_load: true,
        },
    );
    let sid = "f7-approval";
    hub.handle_request(IpcRequest::SessionOpen {
        request_id: "open-1".to_string(),
        session_id: sid.to_string(),
        config: cfg,
        persistence: None,
        history: HistoryReplayMode::Skip,
    })
    .await;
    recv_until(&mut rx, |ev| matches!(ev, IpcOutbound::Event { payload: SessionEventPayload::SessionReady { .. }, .. })).await;

    hub.handle_request(IpcRequest::SessionPrompt {
        session_id: sid.to_string(),
        client_message_id: "p1".to_string(),
        input: IpcPromptInput::Message {
            content: vec![IpcContentBlock::Text { text: "run bash".to_string() }],
        },
        clear_pending_permissions: false,
    })
    .await;
    let req_evs = recv_until(&mut rx, |ev| matches!(
        ev,
        IpcOutbound::Event { payload: SessionEventPayload::ApprovalRequest { .. }, .. }
    )).await;
    let perm_id = req_evs
        .iter()
        .find_map(|ev| match ev {
            IpcOutbound::Event {
                payload: SessionEventPayload::ApprovalRequest { request },
                ..
            } => Some(request.id.clone()),
            _ => None,
        })
        .unwrap();

    // Send overlapping prompt with clearPendingPermissions=true -> must FAIL with turn_in_progress
    // and must NOT resolve the live approval!
    hub.handle_request(IpcRequest::SessionPrompt {
        session_id: sid.to_string(),
        client_message_id: "p-overlap".to_string(),
        input: IpcPromptInput::Message {
            content: vec![IpcContentBlock::Text { text: "overlap".to_string() }],
        },
        clear_pending_permissions: true,
    })
    .await;
    let overlap_evs = recv_until(&mut rx, |ev| matches!(
        ev,
        IpcOutbound::Event {
            payload: SessionEventPayload::PromptResult {
                client_message_id,
                result: IpcPromptResult::Failed { .. }
            },
            ..
        } if client_message_id == "p-overlap"
    )).await;
    assert!(!overlap_evs.iter().any(|ev| matches!(
        ev,
        IpcOutbound::Event { payload: SessionEventPayload::ApprovalResolved { .. }, .. }
    )));

    // Cancel turn -> MUST emit approval.resolved EXACTLY ONCE for perm_id!
    hub.handle_request(IpcRequest::SessionCancel {
        request_id: "cancel-1".to_string(),
        session_id: sid.to_string(),
    })
    .await;
    let cancel_evs = recv_until(&mut rx, |ev| matches!(
        ev,
        IpcOutbound::Event { payload: SessionEventPayload::TurnState { state, .. }, .. } if state == "canceled"
    )).await;
    let resolved_count = cancel_evs
        .iter()
        .filter(|ev| matches!(
            ev,
            IpcOutbound::Event {
                payload: SessionEventPayload::ApprovalResolved { permission_id },
                ..
            } if permission_id == &perm_id
        ))
        .count();
    assert_eq!(resolved_count, 1, "approval.resolved must be emitted exactly once on cancel");

    // Turn 2: call oversized MCP tool (auto-approved mcp__? Wait: switch to auto mode first).
    hub.handle_request(IpcRequest::SessionConfigure {
        request_id: "cfg-auto".to_string(),
        session_id: sid.to_string(),
        changes: rworker_wire::IpcConfigChanges {
            mode: rworker_wire::NullablePatch::Set("auto".to_string()),
            ..Default::default()
        },
    })
    .await;
    recv_until(&mut rx, |ev| matches!(ev, IpcOutbound::RequestCompleted { request_id } if request_id == "cfg-auto")).await;

    hub.handle_request(IpcRequest::SessionPrompt {
        session_id: sid.to_string(),
        client_message_id: "p2".to_string(),
        input: IpcPromptInput::Message {
            content: vec![IpcContentBlock::Text { text: "huge mcp".to_string() }],
        },
        clear_pending_permissions: false,
    })
    .await;
    let huge_evs = recv_until(&mut rx, |ev| matches!(
        ev,
        IpcOutbound::Event { payload: SessionEventPayload::TurnState { state, .. }, .. } if state == "completed"
    )).await;
    let huge_detail_len = huge_evs
        .iter()
        .filter_map(|ev| match ev {
            IpcOutbound::Event {
                payload:
                    SessionEventPayload::TimelineItem {
                        item:
                            IpcTimelineItem::ToolCall {
                                call_id,
                                status: rworker_wire::IpcToolCallStatus::Completed,
                                detail: IpcToolCallDetail::Unknown { output, .. },
                                ..
                            },
                    },
                ..
            } if call_id == "call_huge" => Some(output.to_string().len()),
            _ => None,
        })
        .next()
        .expect("must emit completed tool_call for call_huge");
    assert!(
        huge_detail_len < 2000,
        "oversized MCP detail must be bounded, got len={huge_detail_len}"
    );
    hub.shutdown().await;
}

// ---------------------------------------------------------------------------
// F8, F9, F10: empty --bili / env disables bili, multi-step metrics recovery,
//              replay skips active turn & gates metrics, and detect_builtin_spill
//              ignores fake literals.
// ---------------------------------------------------------------------------
#[test]
fn f8_f9_f10_unit_regressions() {
    // F8: empty string override or env var disables bili instead of defaulting to :8787.
    let ep_override = resolve_endpoint_config(
        &RuntimeOverrides {
            bili_proxy_url: Some(String::new()),
            ..Default::default()
        },
        &BTreeMap::new(),
        &BTreeMap::new(),
    )
    .unwrap();
    assert_eq!(ep_override.bili_proxy_url, None);

    let ep_env = resolve_endpoint_config(
        &RuntimeOverrides::default(),
        &BTreeMap::new(),
        &BTreeMap::from([("BILLION_CONTEXT_ATTACH".to_string(), String::new())]),
    )
    .unwrap();
    assert_eq!(ep_env.bili_proxy_url, None);

    // F9: multi-step tool turn reconciles turn_index vs llm_step_index cleanly.
    let history = vec![
        TurnEntry::Assistant {
            id: "a1".to_string(),
            turn_id: "t1".to_string(),
            items: vec![],
            usage: Some(usage(100, 0, 20)),
            timestamp_ms: 1,
        },
        TurnEntry::Assistant {
            id: "a2".to_string(),
            turn_id: "t1".to_string(),
            items: vec![],
            usage: Some(usage(150, 100, 30)),
            timestamp_ms: 2,
        },
    ];
    let metas = vec![TranscriptRecord::TurnMeta {
        turn_id: "t1".to_string(),
        elapsed_ms: 500,
        usage: Some(usage(150, 100, 30)),
        metrics: vec![],
        timestamp_ms: 3,
    }];
    let restored = SessionMetricsState::from_history_and_metas(&history, &metas);
    assert_eq!(restored.turn_index, 1);
    assert_eq!(restored.llm_step_index, 2);
    assert_eq!(restored.total_input_tokens, 250);
    assert_eq!(restored.total_cached_tokens, 100);
    assert_eq!(restored.total_output_tokens, 50);

    // F10: detect_builtin_spill rejects literal text inside source files.
    let root = std::path::Path::new("/tmp/rworker-spill");
    assert_eq!(
        detect_builtin_spill("const MARKER = \"... [output truncated:\";", root, "call_1"),
        (false, None)
    );
    let real = "head\n... [output truncated: 1234 chars omitted; full output saved to /tmp/rworker-spill/sess/call_1.log (99 lines total)] ...\ntail";
    assert_eq!(
        detect_builtin_spill(real, root, "call_1"),
        (true, Some("/tmp/rworker-spill/sess/call_1.log".to_string()))
    );
    // Rejects wrong root or wrong call_id.
    assert_eq!(
        detect_builtin_spill(real, std::path::Path::new("/other/root"), "call_1"),
        (false, None)
    );
    assert_eq!(detect_builtin_spill(real, root, "call_2"), (false, None));

    // R5: literal PREFIX earlier in file content must not mask a real spill marker later.
    let prefix_then_real = format!(
        "fn example() {{ let s = \"\\n... [output truncated: fake\"; }}\n{real}"
    );
    assert_eq!(
        detect_builtin_spill(&prefix_then_real, root, "call_1"),
        (true, Some("/tmp/rworker-spill/sess/call_1.log".to_string()))
    );
}

#[test]
fn api_protocol_resolution_precedence_and_validation() {
    let default_endpoint = resolve_endpoint_config(
        &RuntimeOverrides::default(),
        &BTreeMap::new(),
        &BTreeMap::new(),
    )
    .unwrap();
    assert_eq!(default_endpoint.api_protocol, ApiProtocol::Responses);

    let responses_env = BTreeMap::from([(
        "RWORKER_API_PROTOCOL".to_string(),
        "responses".to_string(),
    )]);
    let provider_chat = BTreeMap::from([("apiProtocol".to_string(), json!("chat-completions"))]);
    let endpoint = resolve_endpoint_config(
        &RuntimeOverrides::default(),
        &provider_chat,
        &responses_env,
    )
    .unwrap();
    assert_eq!(endpoint.api_protocol, ApiProtocol::ChatCompletions);

    let chat_env = BTreeMap::from([(
        "RWORKER_API_PROTOCOL".to_string(),
        "chat-completions".to_string(),
    )]);
    let endpoint = resolve_endpoint_config(
        &RuntimeOverrides::default(),
        &BTreeMap::new(),
        &chat_env,
    )
    .unwrap();
    assert_eq!(endpoint.api_protocol, ApiProtocol::ChatCompletions);

    let provider_chat_compat =
        BTreeMap::from([("apiProtocol".to_string(), json!("chat_completions"))]);
    let endpoint = resolve_endpoint_config(
        &RuntimeOverrides::default(),
        &provider_chat_compat,
        &BTreeMap::new(),
    )
    .unwrap();
    assert_eq!(endpoint.api_protocol, ApiProtocol::ChatCompletions);

    let provider_responses = BTreeMap::from([("apiProtocol".to_string(), json!("responses"))]);
    for (cli_protocol, options, env) in [
        (ApiProtocol::Responses, &provider_chat, &chat_env),
        (ApiProtocol::ChatCompletions, &provider_responses, &responses_env),
        (ApiProtocol::AnthropicMessages, &provider_chat, &chat_env),
    ] {
        let endpoint = resolve_endpoint_config(
            &RuntimeOverrides {
                api_protocol: Some(cli_protocol),
                ..Default::default()
            },
            options,
            env,
        )
        .unwrap();
        assert_eq!(endpoint.api_protocol, cli_protocol);
    }

    let provider_messages_alias = BTreeMap::from([("apiProtocol".to_string(), json!("messages"))]);
    let endpoint = resolve_endpoint_config(
        &RuntimeOverrides::default(),
        &provider_messages_alias,
        &BTreeMap::new(),
    )
    .unwrap();
    assert_eq!(endpoint.api_protocol, ApiProtocol::AnthropicMessages);

    let anthropic_env = BTreeMap::from([(
        "RWORKER_API_PROTOCOL".to_string(),
        "anthropic".to_string(),
    )]);
    let endpoint = resolve_endpoint_config(
        &RuntimeOverrides::default(),
        &BTreeMap::new(),
        &anthropic_env,
    )
    .unwrap();
    assert_eq!(endpoint.api_protocol, ApiProtocol::AnthropicMessages);

    let invalid_value = BTreeMap::from([("apiProtocol".to_string(), json!("bogus-protocol"))]);
    let error = resolve_endpoint_config(
        &RuntimeOverrides::default(),
        &invalid_value,
        &BTreeMap::new(),
    )
    .unwrap_err();
    assert!(error
        .to_string()
        .contains("unsupported API protocol 'bogus-protocol'"));

    let invalid_type = BTreeMap::from([("apiProtocol".to_string(), json!(42))]);
    let error = resolve_endpoint_config(
        &RuntimeOverrides::default(),
        &invalid_type,
        &BTreeMap::new(),
    )
    .unwrap_err();
    assert_eq!(
        error.to_string(),
        "config error: providerOptions.apiProtocol must be a string or null"
    );

    let invalid_env = BTreeMap::from([(
        "RWORKER_API_PROTOCOL".to_string(),
        "invalid-protocol".to_string(),
    )]);
    let error = resolve_endpoint_config(
        &RuntimeOverrides::default(),
        &BTreeMap::new(),
        &invalid_env,
    )
    .unwrap_err();
    assert!(error
        .to_string()
        .contains("unsupported API protocol 'invalid-protocol'"));

    let provider_null = BTreeMap::from([("apiProtocol".to_string(), Value::Null)]);
    let endpoint = resolve_endpoint_config(
        &RuntimeOverrides::default(),
        &provider_null,
        &chat_env,
    )
    .unwrap();
    assert_eq!(endpoint.api_protocol, ApiProtocol::ChatCompletions);
}

#[test]
fn anthropic_protocol_env_fallback_max_tokens_and_model_acceptance() {
    // Anthropic-only env fallback: tiered between RWORKER_* and OPENAI_*.
    let anthropic_opts = BTreeMap::from([(
        "apiProtocol".to_string(),
        json!("anthropic-messages"),
    )]);
    let env_all = BTreeMap::from([
        (
            "RWORKER_UPSTREAM_URL".to_string(),
            "https://rw.example/v1".to_string(),
        ),
        (
            "ANTHROPIC_BASE_URL".to_string(),
            "https://anthropic.example".to_string(),
        ),
        (
            "OPENAI_BASE_URL".to_string(),
            "https://openai.example/v1".to_string(),
        ),
        ("RWORKER_API_KEY".to_string(), "rw-key".to_string()),
        (
            "ANTHROPIC_API_KEY".to_string(),
            "anthropic-key".to_string(),
        ),
        ("OPENAI_API_KEY".to_string(), "openai-key".to_string()),
    ]);
    let endpoint = resolve_endpoint_config(
        &RuntimeOverrides::default(),
        &anthropic_opts,
        &env_all,
    )
    .unwrap();
    assert_eq!(endpoint.api_protocol, ApiProtocol::AnthropicMessages);
    assert_eq!(endpoint.upstream_base_url, "https://rw.example/v1");
    assert_eq!(endpoint.api_key.as_deref(), Some("rw-key"));

    let env_anthropic_vs_openai = BTreeMap::from([
        (
            "ANTHROPIC_BASE_URL".to_string(),
            "https://anthropic.example".to_string(),
        ),
        (
            "OPENAI_BASE_URL".to_string(),
            "https://openai.example/v1".to_string(),
        ),
        (
            "ANTHROPIC_API_KEY".to_string(),
            "anthropic-key".to_string(),
        ),
        ("OPENAI_API_KEY".to_string(), "openai-key".to_string()),
    ]);
    let endpoint = resolve_endpoint_config(
        &RuntimeOverrides::default(),
        &anthropic_opts,
        &env_anthropic_vs_openai,
    )
    .unwrap();
    assert_eq!(endpoint.upstream_base_url, "https://anthropic.example");
    assert_eq!(endpoint.api_key.as_deref(), Some("anthropic-key"));

    // OpenAI protocols ignore ANTHROPIC_* and keep the original fallback order.
    let endpoint = resolve_endpoint_config(
        &RuntimeOverrides::default(),
        &BTreeMap::new(),
        &env_anthropic_vs_openai,
    )
    .unwrap();
    assert_eq!(endpoint.api_protocol, ApiProtocol::Responses);
    assert_eq!(endpoint.upstream_base_url, "https://openai.example/v1");
    assert_eq!(endpoint.api_key.as_deref(), Some("openai-key"));

    // Provider overrides win over all env fallbacks.
    let provider_opts = BTreeMap::from([
        ("apiProtocol".to_string(), json!("anthropic-messages")),
        ("upstreamBaseUrl".to_string(), json!("https://provider.example")),
        ("apiKey".to_string(), json!("provider-key")),
        ("maxTokens".to_string(), json!(20_480)),
    ]);
    let endpoint = resolve_endpoint_config(
        &RuntimeOverrides::default(),
        &provider_opts,
        &env_all,
    )
    .unwrap();
    assert_eq!(endpoint.upstream_base_url, "https://provider.example");
    assert_eq!(endpoint.api_key.as_deref(), Some("provider-key"));
    assert_eq!(endpoint.max_tokens, Some(20_480));

    // maxTokens parsing and validation.
    let with_max = |value: Value| {
        BTreeMap::from([
            ("apiProtocol".to_string(), json!("anthropic-messages")),
            ("maxTokens".to_string(), value),
        ])
    };
    let plain_opts = anthropic_opts.clone();
    assert_eq!(
        resolve_endpoint_config(&RuntimeOverrides::default(), &plain_opts, &BTreeMap::new())
            .unwrap()
            .max_tokens,
        None
    );
    assert_eq!(
        resolve_endpoint_config(
            &RuntimeOverrides::default(),
            &with_max(Value::Null),
            &BTreeMap::new()
        )
        .unwrap()
        .max_tokens,
        None
    );
    assert_eq!(
        resolve_endpoint_config(
            &RuntimeOverrides::default(),
            &with_max(json!(1)),
            &BTreeMap::new()
        )
        .unwrap()
        .max_tokens,
        Some(1)
    );
    assert_eq!(
        resolve_endpoint_config(
            &RuntimeOverrides::default(),
            &with_max(json!(u32::MAX)),
            &BTreeMap::new()
        )
        .unwrap()
        .max_tokens,
        Some(u32::MAX)
    );
    for bad in [
        json!(0),
        json!(-1),
        json!(1.5),
        json!(4_294_967_296u64),
        json!("1024"),
        json!(true),
        json!([]),
        json!({}),
    ] {
        let error = resolve_endpoint_config(
            &RuntimeOverrides::default(),
            &with_max(bad.clone()),
            &BTreeMap::new(),
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("providerOptions.maxTokens must be a positive integer"),
            "bad maxTokens {bad} -> {error}"
        );
    }

    // Models: anthropic/* accepted in parse_models_value, defaults, and sessions.
    let parsed = rworker_core::parse_models_value(&json!([
        "anthropic/claude-sonnet-4",
        { "id": "anthropic/claude-opus-4", "label": "Claude Opus" },
        "byr/deepseek-v4.1-flash-coder"
    ]))
    .expect("anthropic models must be accepted");
    let ids: Vec<&str> = parsed.iter().map(|m| m.id.as_str()).collect();
    assert_eq!(
        ids,
        vec![
            "anthropic/claude-sonnet-4",
            "anthropic/claude-opus-4",
            "byr/deepseek-v4.1-flash-coder"
        ]
    );

    let extras = rworker_core::extract_default_extra_models(Some(&json!({
        "models": ["anthropic/claude-sonnet-4"]
    })));
    assert!(extras.iter().any(|m| m.id == "anthropic/claude-sonnet-4"));

    let cwd = std::path::Path::new("/tmp/rworker-anthropic");
    let mut cfg = base_config(cwd);
    cfg.model = Some("anthropic/claude-sonnet-4".to_string());
    cfg.provider_options = BTreeMap::from([
        ("apiProtocol".to_string(), json!("anthropic-messages")),
        ("maxTokens".to_string(), json!(4_096)),
        (
            "models".to_string(),
            json!([{ "id": "anthropic/claude-opus-4", "label": "Claude Opus" }]),
        ),
    ]);
    cfg.env = BTreeMap::from([
        (
            "ANTHROPIC_BASE_URL".to_string(),
            "https://api.anthropic.com".to_string(),
        ),
        (
            "ANTHROPIC_API_KEY".to_string(),
            "anthropic-session-key".to_string(),
        ),
    ]);
    let mut settings = rworker_core::SessionSettings::from_ipc(
        &cfg,
        &RuntimeOverrides::default(),
        &[],
    )
    .expect("session open must accept anthropic model and options");
    assert_eq!(settings.model, "anthropic/claude-sonnet-4");
    assert!(settings
        .models
        .iter()
        .any(|m| m.id == "anthropic/claude-opus-4"));
    assert_eq!(settings.endpoint.api_protocol, ApiProtocol::AnthropicMessages);
    assert_eq!(
        settings.endpoint.upstream_base_url,
        "https://api.anthropic.com"
    );
    assert_eq!(
        settings.endpoint.api_key.as_deref(),
        Some("anthropic-session-key")
    );
    assert_eq!(settings.endpoint.max_tokens, Some(4_096));

    settings
        .apply_changes(
            &rworker_wire::IpcConfigChanges {
                model: rworker_wire::NullablePatch::Set(
                    "anthropic/claude-opus-4".to_string(),
                ),
                provider_options: Some(BTreeMap::from([(
                    "maxTokens".to_string(),
                    json!(8_192),
                )])),
                ..Default::default()
            },
            &RuntimeOverrides::default(),
            &[],
        )
        .expect("configure must accept anthropic model");
    assert_eq!(settings.model, "anthropic/claude-opus-4");
    assert_eq!(settings.endpoint.max_tokens, Some(8_192));

    let error = settings
        .apply_changes(
            &rworker_wire::IpcConfigChanges {
                provider_options: Some(BTreeMap::from([(
                    "maxTokens".to_string(),
                    json!(0),
                )])),
                ..Default::default()
            },
            &RuntimeOverrides::default(),
            &[],
        )
        .unwrap_err();
    assert!(error
        .to_string()
        .contains("providerOptions.maxTokens must be a positive integer"));
    // Failed configure leaves existing settings sealed atomically.
    assert_eq!(settings.endpoint.max_tokens, Some(8_192));
    assert_eq!(settings.model, "anthropic/claude-opus-4");

    // Default catalog without config file has no default Anthropic models.
    let catalog = rworker_core::build_catalog(&RuntimeOverrides::default(), &[]).unwrap();
    assert!(catalog
        .models
        .iter()
        .all(|m| !m.id.to_ascii_lowercase().contains("anthropic")));
}

#[test]
fn per_model_protocol_precedence_and_model_config_validation() {
    let env = BTreeMap::from([
        (
            "ANTHROPIC_BASE_URL".to_string(),
            "https://anthropic.example".to_string(),
        ),
        (
            "OPENAI_BASE_URL".to_string(),
            "https://openai.example/v1".to_string(),
        ),
        (
            "ANTHROPIC_API_KEY".to_string(),
            "anthropic-key".to_string(),
        ),
        ("OPENAI_API_KEY".to_string(), "openai-key".to_string()),
    ]);
    let provider_opts = BTreeMap::from([
        ("apiProtocol".to_string(), json!("responses")),
        (
            "models".to_string(),
            json!([
                {
                    "id": "anthropic/claude-sonnet-4.5",
                    "label": "Sonnet",
                    "apiProtocol": "anthropic-messages",
                    "thinkingOptions": [
                        {"id": "none", "label": "Off", "effort": "none"},
                        {"id": "medium", "label": "Medium", "effort": " MEDIUM "},
                        {"id": "budget-8k", "label": "8K Budget", "budgetTokens": 8192}
                    ],
                    "defaultThinkingOptionId": "medium"
                },
                {
                    "id": "byr/custom-chat",
                    "label": "Custom Chat",
                    "apiProtocol": "chat_completions",
                    "thinkingOptions": [
                        {"id": "off", "label": "Off"},
                        {"id": "high", "label": "High", "isDefault": true}
                    ]
                }
            ]),
        ),
    ]);

    let parsed = extract_provider_models_overlay(&provider_opts)
        .expect("models overlay parse")
        .expect("models present");
    assert_eq!(parsed.len(), 2);
    let anthropic = &parsed[0];
    assert_eq!(anthropic.api_protocol, Some(ApiProtocol::AnthropicMessages));
    let options = anthropic.thinking_options.as_ref().expect("thinking options");
    assert_eq!(options[0].effort.as_deref(), Some("none"));
    assert_eq!(options[1].effort.as_deref(), Some("medium"));
    assert_eq!(options[2].budget_tokens, Some(8_192));
    assert_eq!(options[2].effort, None);
    assert_eq!(anthropic.default_thinking_option_id.as_deref(), Some("medium"));
    let chat = &parsed[1];
    assert_eq!(chat.api_protocol, Some(ApiProtocol::ChatCompletions));
    let chat_options = chat.thinking_options.as_ref().expect("chat options");
    assert_eq!(chat_options[0].effort.as_deref(), Some("none"));
    assert_eq!(chat.default_thinking_option_id.as_deref(), Some("high"));
    assert_eq!(chat_options.iter().filter(|option| option.is_default == Some(true)).count(), 1);

    // Per-model protocol overrides providerOptions.apiProtocol and selects its env tier.
    let endpoint = resolve_endpoint_config_with_model(
        &RuntimeOverrides::default(),
        &provider_opts,
        &env,
        Some(ApiProtocol::AnthropicMessages),
    )
    .unwrap();
    assert_eq!(endpoint.api_protocol, ApiProtocol::AnthropicMessages);
    assert_eq!(endpoint.upstream_base_url, "https://anthropic.example");
    assert_eq!(endpoint.api_key.as_deref(), Some("anthropic-key"));

    // CLI --api-protocol still wins over the selected model's protocol.
    let endpoint = resolve_endpoint_config_with_model(
        &RuntimeOverrides {
            api_protocol: Some(ApiProtocol::ChatCompletions),
            ..Default::default()
        },
        &provider_opts,
        &env,
        Some(ApiProtocol::AnthropicMessages),
    )
    .unwrap();
    assert_eq!(endpoint.api_protocol, ApiProtocol::ChatCompletions);
    assert_eq!(endpoint.upstream_base_url, "https://openai.example/v1");
    assert_eq!(endpoint.api_key.as_deref(), Some("openai-key"));

    // Without a model protocol providerOptions.apiProtocol still controls.
    let chat_provider = BTreeMap::from([(
        "apiProtocol".to_string(),
        json!("chat-completions"),
    )]);
    let endpoint = resolve_endpoint_config_with_model(
        &RuntimeOverrides::default(),
        &chat_provider,
        &BTreeMap::new(),
        None,
    )
    .unwrap();
    assert_eq!(endpoint.api_protocol, ApiProtocol::ChatCompletions);

    // A model protocol also outranks an invalid lower-priority provider value.
    let invalid_lower = BTreeMap::from([("apiProtocol".to_string(), json!("bogus"))]);
    let endpoint = resolve_endpoint_config_with_model(
        &RuntimeOverrides::default(),
        &invalid_lower,
        &BTreeMap::new(),
        Some(ApiProtocol::Responses),
    )
    .unwrap();
    assert_eq!(endpoint.api_protocol, ApiProtocol::Responses);
    assert!(resolve_endpoint_config(
        &RuntimeOverrides::default(),
        &invalid_lower,
        &BTreeMap::new()
    )
    .is_err());

    // Legacy string/object models inherit the default effort options.
    let parsed = parse_models_value(&json!([
        "byr/legacy",
        {"id": "byr/object", "label": "Object"}
    ]))
    .expect("legacy models parse");
    for model in &parsed {
        assert_eq!(model.api_protocol, None);
        let options = model.thinking_options.as_ref().expect("default options");
        assert_eq!(options.len(), 5);
        assert_eq!(options[0].effort.as_deref(), Some("none"));
        assert_eq!(model.default_thinking_option_id.as_deref(), Some("medium"));
    }

    for (entry, needle) in [
        (
            json!({
                "id": "m", "label": "M",
                "thinkingOptions": [
                    {"id": "both", "label": "Both", "effort": "high", "budgetTokens": 2048}
                ]
            }),
            "must set either effort or budgetTokens, not both",
        ),
        (
            json!({
                "id": "m", "label": "M",
                "thinkingOptions": [{"id": "tiny", "label": "Tiny", "budgetTokens": 512}]
            }),
            "budgetTokens must be at least 1024",
        ),
        (
            json!({
                "id": "m", "label": "M",
                "thinkingOptions": [{"id": "weird", "label": "Weird", "effort": "turbo"}]
            }),
            "invalid effort 'turbo'",
        ),
        (
            json!({
                "id": "m", "label": "M",
                "thinkingOptions": [
                    {"id": "high", "label": "High"},
                    {"id": "high", "label": "High again"}
                ]
            }),
            "duplicate thinking option id 'high'",
        ),
        (
            json!({
                "id": "m", "label": "M",
                "thinkingOptions": [],
                "defaultThinkingOptionId": "none"
            }),
            "thinkingOptions must not be empty",
        ),
        (
            json!({
                "id": "m", "label": "M",
                "thinkingOptions": [{"id": "low", "label": "Low"}],
                "defaultThinkingOptionId": "missing"
            }),
            "defaultThinkingOptionId 'missing' is not one of its thinkingOptions",
        ),
        (
            json!({
                "id": "m", "label": "M",
                "thinkingOptions": [{"id": "", "label": "Empty"}]
            }),
            "thinking option with empty id",
        ),
        (
            json!({
                "id": "m", "label": "M", "apiProtocol": "responses",
                "thinkingOptions": [
                    {"id": "budget-8k", "label": "8K Budget", "budgetTokens": 8192}
                ]
            }),
            "uses budgetTokens, which requires apiProtocol 'anthropic-messages'",
        ),
        (
            json!({
                "id": "m", "label": "M", "apiProtocol": "anthropic-messages",
                "thinkingOptions": [{"id": "min", "label": "Min", "effort": "minimal"}]
            }),
            "effort 'minimal' is not supported by apiProtocol 'anthropic-messages'",
        ),
        (
            json!({"id": "m", "label": "M", "apiProtocol": "bogus"}),
            "unsupported API protocol 'bogus'",
        ),
    ] {
        let error = parse_models_value(&json!([entry])).unwrap_err().to_string();
        assert!(
            error.contains(needle),
            "expected {needle:?} in model validation error, got {error}"
        );
    }
}

#[test]
fn per_model_thinking_options_session_configure_and_default_effort() {
    let cwd = std::path::Path::new("/tmp/rworker-per-model");
    let models = json!([
        {
            "id": "byr/limited",
            "label": "Limited",
            "thinkingOptions": [
                {"id": "off", "label": "Off"},
                {"id": "low", "label": "Low"},
                {"id": "high", "label": "High", "isDefault": true}
            ],
            "defaultThinkingOptionId": "high"
        },
        {
            "id": "byr/chat-only",
            "label": "Chat Only",
            "apiProtocol": "chat-completions"
        },
        {
            "id": "anthropic/claude-sonnet-4",
            "label": "Sonnet",
            "apiProtocol": "anthropic-messages",
            "thinkingOptions": [
                {"id": "none", "label": "Off", "effort": "none"},
                {"id": "medium", "label": "Medium", "effort": "medium", "isDefault": true},
                {"id": "budget-8k", "label": "8K Budget", "budgetTokens": 8192}
            ],
            "defaultThinkingOptionId": "medium"
        },
        {
            "id": "byr/untyped-budget",
            "label": "Untyped Budget",
            "thinkingOptions": [
                {"id": "budget-8k", "label": "8K Budget", "budgetTokens": 8192}
            ],
            "defaultThinkingOptionId": "budget-8k"
        }
    ]);
    let provider_opts = BTreeMap::from([
        ("apiProtocol".to_string(), json!("responses")),
        ("models".to_string(), models),
    ]);

    let mut limited_cfg = base_config(cwd);
    limited_cfg.model = Some("byr/limited".to_string());
    limited_cfg.provider_options = provider_opts.clone();
    let settings =
        SessionSettings::from_ipc(&limited_cfg, &RuntimeOverrides::default(), &[]).unwrap();
    assert_eq!(settings.model, "byr/limited");
    assert_eq!(settings.thinking_option, "high");
    let option_ids: Vec<&str> = settings
        .thinking_options
        .iter()
        .map(|option| option.id.as_str())
        .collect();
    assert_eq!(option_ids, vec!["off", "low", "high"]);
    assert_eq!(settings.endpoint.api_protocol, ApiProtocol::Responses);
    assert_eq!(settings.effective_reasoning_effort().as_deref(), Some("high"));
    assert_eq!(settings.effective_thinking_budget(), None);
    assert_eq!(
        settings
            .to_ipc_state()
            .thinking_options
            .iter()
            .map(|option| option.id.as_str())
            .collect::<Vec<_>>(),
        vec!["off", "low", "high"]
    );

    // Explicitly requesting an option unavailable for the selected model fails.
    let mut invalid_limited_cfg = limited_cfg.clone();
    invalid_limited_cfg.thinking_option = Some("medium".to_string());
    let error =
        SessionSettings::from_ipc(&invalid_limited_cfg, &RuntimeOverrides::default(), &[])
            .unwrap_err()
            .to_string();
    assert!(
        error.contains("unknown thinkingOption 'medium' for model 'byr/limited'"),
        "{error}"
    );

    // Anthropic model protocol wins over global responses; default medium is sent as effort.
    let mut anthropic_cfg = base_config(cwd);
    anthropic_cfg.model = Some("anthropic/claude-sonnet-4".to_string());
    anthropic_cfg.provider_options = provider_opts.clone();
    let mut settings =
        SessionSettings::from_ipc(&anthropic_cfg, &RuntimeOverrides::default(), &[]).unwrap();
    assert_eq!(settings.endpoint.api_protocol, ApiProtocol::AnthropicMessages);
    assert_eq!(settings.thinking_option, "medium");
    assert_eq!(settings.effective_reasoning_effort().as_deref(), Some("medium"));
    assert_eq!(settings.effective_thinking_budget(), None);

    settings
        .apply_changes(
            &IpcConfigChanges {
                thinking_option: NullablePatch::Set("budget-8k".to_string()),
                ..Default::default()
            },
            &RuntimeOverrides::default(),
            &[],
        )
        .expect("select explicit budget option");
    assert_eq!(settings.thinking_option, "budget-8k");
    assert_eq!(settings.effective_reasoning_effort(), None);
    assert_eq!(settings.effective_thinking_budget(), Some(8_192));

    let error = settings
        .apply_changes(
            &IpcConfigChanges {
                thinking_option: NullablePatch::Set("max".to_string()),
                ..Default::default()
            },
            &RuntimeOverrides::default(),
            &[],
        )
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("unknown thinkingOption 'max' for model 'anthropic/claude-sonnet-4'"),
        "{error}"
    );
    assert_eq!(settings.thinking_option, "budget-8k");
    assert_eq!(settings.effective_thinking_budget(), Some(8_192));

    // Switching to a model without that option falls back to that model's default.
    settings
        .apply_changes(
            &IpcConfigChanges {
                model: NullablePatch::Set("byr/limited".to_string()),
                ..Default::default()
            },
            &RuntimeOverrides::default(),
            &[],
        )
        .expect("switch model");
    assert_eq!(settings.model, "byr/limited");
    assert_eq!(settings.thinking_option, "high");
    assert_eq!(settings.endpoint.api_protocol, ApiProtocol::Responses);
    assert_eq!(settings.effective_reasoning_effort().as_deref(), Some("high"));
    assert_eq!(
        settings
            .thinking_options
            .iter()
            .map(|option| option.id.as_str())
            .collect::<Vec<_>>(),
        vec!["off", "low", "high"]
    );

    // Model without thinkingOptions inherits defaults; protocol comes from the model.
    settings
        .apply_changes(
            &IpcConfigChanges {
                model: NullablePatch::Set("byr/chat-only".to_string()),
                ..Default::default()
            },
            &RuntimeOverrides::default(),
            &[],
        )
        .expect("switch chat model");
    assert_eq!(settings.endpoint.api_protocol, ApiProtocol::ChatCompletions);
    assert_eq!(settings.thinking_option, "high");
    assert_eq!(
        settings
            .thinking_options
            .iter()
            .map(|option| option.id.as_str())
            .collect::<Vec<_>>(),
        vec!["none", "low", "medium", "high", "xhigh"]
    );

    settings
        .apply_changes(
            &IpcConfigChanges {
                thinking_option: NullablePatch::Reset,
                ..Default::default()
            },
            &RuntimeOverrides::default(),
            &[],
        )
        .expect("reset thinking option");
    assert_eq!(settings.thinking_option, "medium");

    // Reset also uses the newly selected model's default.
    settings
        .apply_changes(
            &IpcConfigChanges {
                model: NullablePatch::Set("anthropic/claude-sonnet-4".to_string()),
                thinking_option: NullablePatch::Set("budget-8k".to_string()),
                ..Default::default()
            },
            &RuntimeOverrides::default(),
            &[],
        )
        .expect("switch to anthropic with budget");
    assert_eq!(settings.endpoint.api_protocol, ApiProtocol::AnthropicMessages);
    settings
        .apply_changes(
            &IpcConfigChanges {
                thinking_option: NullablePatch::Reset,
                ..Default::default()
            },
            &RuntimeOverrides::default(),
            &[],
        )
        .expect("reset anthropic thinking");
    assert_eq!(settings.thinking_option, "medium");
    assert_eq!(settings.effective_reasoning_effort().as_deref(), Some("medium"));
    assert_eq!(settings.effective_thinking_budget(), None);

    // Budget options require a resolved Anthropic protocol.
    let mut untyped_cfg = base_config(cwd);
    untyped_cfg.model = Some("byr/untyped-budget".to_string());
    untyped_cfg.provider_options = provider_opts.clone();
    let error = SessionSettings::from_ipc(&untyped_cfg, &RuntimeOverrides::default(), &[])
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("uses budgetTokens, which requires apiProtocol 'anthropic-messages'"),
        "{error}"
    );
    let mut anthropic_provider = provider_opts.clone();
    anthropic_provider.insert("apiProtocol".to_string(), json!("anthropic-messages"));
    untyped_cfg.provider_options = anthropic_provider;
    let untyped =
        SessionSettings::from_ipc(&untyped_cfg, &RuntimeOverrides::default(), &[]).unwrap();
    assert_eq!(untyped.endpoint.api_protocol, ApiProtocol::AnthropicMessages);
    assert_eq!(untyped.effective_reasoning_effort(), None);
    assert_eq!(untyped.effective_thinking_budget(), Some(8_192));
}

// ---------------------------------------------------------------------------
// R1: Steer during close/Finishing never hangs and closed handle rejects steers.
// ---------------------------------------------------------------------------
#[tokio::test]
async fn r1_steer_rejects_after_close_and_finishing_race_never_hangs() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().join("repo");
    let tdir = dir.path().join("transcripts");
    std::fs::create_dir_all(&cwd).unwrap();
    std::fs::create_dir_all(&tdir).unwrap();

    for iter in 0..10 {
        let (factory, _) = ScriptedFactory::new(vec![ScriptedStep::ok(vec![
            LlmStreamEvent::ItemDone(msg_item("m1", "quick")),
            LlmStreamEvent::Completed {
                response_id: format!("r{iter}"),
                usage: usage(10, 0, 5),
            },
        ])]);
        let (tx, mut rx) = mpsc::unbounded_channel();
        let hub = RuntimeHub::with_options(tdir.clone(), tx, RuntimeOverrides::default(), factory).unwrap();
        init_hub(&hub, &mut rx, vec![]).await;

        let sid = format!("r1-race-{iter}");
        hub.handle_request(IpcRequest::SessionOpen {
            request_id: "open".to_string(),
            session_id: sid.clone(),
            config: base_config(&cwd),
            persistence: None,
            history: HistoryReplayMode::Skip,
        })
        .await;
        recv_until(&mut rx, |ev| matches!(ev, IpcOutbound::Event { payload: SessionEventPayload::SessionReady { .. }, .. })).await;
        let handle = hub.session(&sid).await.unwrap();

        let h_prompt = handle.clone();
        let h_steer = handle.clone();
        let h_close = handle.clone();

        // Race prompt, steer, and close concurrently; must ALWAYS terminate within timeout.
        tokio::time::timeout(Duration::from_secs(3), async move {
            let t1 = tokio::spawn(async move {
                h_prompt
                    .submit_prompt(
                        "p1".to_string(),
                        IpcPromptInput::Message {
                            content: vec![IpcContentBlock::Text {
                                text: "hi".to_string(),
                            }],
                        },
                        false,
                    )
                    .await;
            });
            let t2 = tokio::spawn(async move {
                h_steer
                    .submit_steer(
                        "s1".to_string(),
                        vec![IpcContentBlock::Text {
                            text: "steer".to_string(),
                        }],
                    )
                    .await;
            });
            let t3 = tokio::spawn(async move {
                let _ = h_close.close_and_extract().await;
            });
            let _ = tokio::join!(t1, t2, t3);
        })
        .await
        .expect("concurrent prompt/steer/close must never hang");

        // Closed handle must reject subsequent steer with session_closed.
        let _ = drain_available(&mut rx).await;
        handle
            .submit_steer(
                "s-after".to_string(),
                vec![IpcContentBlock::Text {
                    text: "late".to_string(),
                }],
            )
            .await;
        let evs = recv_until(&mut rx, |ev| matches!(
            ev,
            IpcOutbound::Event {
                payload: SessionEventPayload::PromptResult { client_message_id, .. },
                ..
            } if client_message_id == "s-after"
        )).await;
        assert!(evs.iter().any(|ev| matches!(
            ev,
            IpcOutbound::Event {
                payload: SessionEventPayload::PromptResult {
                    client_message_id,
                    result: IpcPromptResult::Failed { error }
                },
                ..
            } if client_message_id == "s-after" && error.code.as_deref() == Some("session_closed")
        )));
        hub.shutdown().await;
    }
}

// ---------------------------------------------------------------------------
// R2: Concurrent prompt + close never leaves SessionClosed before terminal
//     TurnState and never starts a ghost turn after close.
// ---------------------------------------------------------------------------
#[tokio::test]
async fn r2_concurrent_prompt_and_close_preserve_terminal_event_ordering() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().join("repo");
    let tdir = dir.path().join("transcripts");
    std::fs::create_dir_all(&cwd).unwrap();
    std::fs::create_dir_all(&tdir).unwrap();

    for iter in 0..15 {
        let (factory, _) = ScriptedFactory::new(vec![ScriptedStep::ok(vec![
            LlmStreamEvent::ItemDone(fn_call("fc1", "c1", "bash", json!({"command": "sleep 0.1"}))),
            LlmStreamEvent::Completed {
                response_id: format!("r{iter}"),
                usage: usage(10, 0, 5),
            },
        ])]);
        let (tx, mut rx) = mpsc::unbounded_channel();
        let hub = Arc::new(RuntimeHub::with_options(tdir.clone(), tx, RuntimeOverrides::default(), factory).unwrap());
        init_hub(&hub, &mut rx, vec![]).await;

        let sid = format!("r2-race-{iter}");
        hub.handle_request(IpcRequest::SessionOpen {
            request_id: "open".to_string(),
            session_id: sid.clone(),
            config: base_config(&cwd),
            persistence: None,
            history: HistoryReplayMode::Skip,
        })
        .await;
        recv_until(&mut rx, |ev| matches!(ev, IpcOutbound::Event { payload: SessionEventPayload::SessionReady { .. }, .. })).await;

        let h1 = hub.clone();
        let h2 = hub.clone();
        let sid1 = sid.clone();
        let sid2 = sid.clone();
        let ((), ()) = tokio::join!(
            h1.handle_request(IpcRequest::SessionPrompt {
                session_id: sid1,
                client_message_id: "p1".to_string(),
                input: IpcPromptInput::Message {
                    content: vec![IpcContentBlock::Text {
                        text: "go".to_string(),
                    }],
                },
                clear_pending_permissions: false,
            }),
            h2.handle_request(IpcRequest::SessionClose {
                request_id: "close".to_string(),
                session_id: sid2,
            })
        );

        let evs = recv_until(&mut rx, |ev| matches!(
            ev,
            IpcOutbound::RequestCompleted { request_id } if request_id == "close"
        )).await;

        if let Some(closed_idx) = evs.iter().position(|ev| matches!(
            ev,
            IpcOutbound::Event { payload: SessionEventPayload::SessionClosed { .. }, .. }
        )) {
            let started_before = evs[..closed_idx].iter().any(|ev| matches!(
                ev,
                IpcOutbound::Event { payload: SessionEventPayload::TurnState { state, .. }, .. } if state == "started"
            ));
            if started_before {
                let terminal_before = evs[..closed_idx].iter().any(|ev| matches!(
                    ev,
                    IpcOutbound::Event { payload: SessionEventPayload::TurnState { state, .. }, .. }
                        if matches!(state.as_str(), "completed" | "failed" | "canceled")
                ));
                assert!(terminal_before, "iter {iter}: TurnState terminal must precede SessionClosed");
            }
            let any_turn_after = evs[closed_idx + 1..].iter().any(|ev| matches!(
                ev,
                IpcOutbound::Event { payload: SessionEventPayload::TurnState { .. }, .. }
                    | IpcOutbound::Event { payload: SessionEventPayload::TimelineItem { .. }, .. }
            ));
            assert!(!any_turn_after, "iter {iter}: no TurnState/TimelineItem may arrive after SessionClosed");
        }
        hub.shutdown().await;
    }
}

// ---------------------------------------------------------------------------
// R3: Two distinct live IPC session_ids cannot share one persistence_session_id,
//     and concurrent close(old_ipc) + open(new_ipc, same persist_id) serialize
//     cleanly onto the warm cache with a single MCP connection and header.
// ---------------------------------------------------------------------------
#[tokio::test]
async fn r3_persistence_lock_prevents_dual_live_and_serializes_close_open() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().join("repo");
    let tdir = dir.path().join("transcripts");
    std::fs::create_dir_all(&cwd).unwrap();
    std::fs::create_dir_all(&tdir).unwrap();

    let (mcp_url, mcp_state) = start_mock_mcp_server(None).await;
    let (factory, _) = ScriptedFactory::new(vec![]);
    let (tx, mut rx) = mpsc::unbounded_channel();
    let hub = Arc::new(RuntimeHub::with_options(tdir.clone(), tx, RuntimeOverrides::default(), factory).unwrap());
    init_hub(&hub, &mut rx, vec![]).await;

    let persist_ref = Some(IpcPersistence {
        version: 1,
        data: IpcPersistenceData {
            session_id: "r3-shared-persist".to_string(),
            transcript_path: None,
        },
    });
    let mut cfg = base_config(&cwd);
    cfg.mcp_servers.insert(
        "mock".to_string(),
        IpcMcpServerConfig::Http {
            url: mcp_url,
            headers: BTreeMap::new(),
            always_load: true,
        },
    );

    hub.handle_request(IpcRequest::SessionOpen {
        request_id: "open-1".to_string(),
        session_id: "ipc-one".to_string(),
        config: cfg.clone(),
        persistence: persist_ref.clone(),
        history: HistoryReplayMode::Skip,
    })
    .await;
    recv_until(&mut rx, |ev| matches!(ev, IpcOutbound::Event { payload: SessionEventPayload::SessionReady { .. }, .. })).await;

    // Second live IPC session_id sharing the SAME persistence_session_id MUST be rejected!
    hub.handle_request(IpcRequest::SessionOpen {
        request_id: "open-dup".to_string(),
        session_id: "ipc-two".to_string(),
        config: cfg.clone(),
        persistence: persist_ref.clone(),
        history: HistoryReplayMode::Skip,
    })
    .await;
    let dup_evs = recv_until(&mut rx, |ev| matches!(
        ev,
        IpcOutbound::RequestFailed { request_id, .. } if request_id == "open-dup"
    )).await;
    assert!(dup_evs.iter().any(|ev| matches!(
        ev,
        IpcOutbound::RequestFailed { error, .. } if error.message.contains("already open")
    )));

    // Now race close(ipc-one) with open(ipc-two, same persist_id) -> both hold sorted lock keys.
    let h1 = hub.clone();
    let h2 = hub.clone();
    let ((), ()) = tokio::join!(
        h1.handle_request(IpcRequest::SessionClose {
            request_id: "close-1".to_string(),
            session_id: "ipc-one".to_string(),
        }),
        h2.handle_request(IpcRequest::SessionOpen {
            request_id: "open-2".to_string(),
            session_id: "ipc-two".to_string(),
            config: cfg,
            persistence: persist_ref,
            history: HistoryReplayMode::Skip,
        })
    );
    let _ = drain_available(&mut rx).await;
    // Regardless of which won the mutex first, MCP tools/list must ONLY have been called once
    // and JSONL must contain exactly ONE SessionHeader!
    assert_eq!(mcp_state.tools_list_calls.load(Ordering::SeqCst), 1);
    let disk = std::fs::read_to_string(tdir.join("r3-shared-persist.jsonl")).unwrap();
    let headers = disk
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str::<TranscriptRecord>(l).unwrap())
        .filter(|r| matches!(r, TranscriptRecord::SessionHeader(_)))
        .count();
    assert_eq!(headers, 1);
    hub.shutdown().await;
}
