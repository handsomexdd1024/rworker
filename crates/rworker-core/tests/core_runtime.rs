use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use futures::future::BoxFuture;
use futures::stream::{self, BoxStream, StreamExt};
use futures::FutureExt;
use rworker_core::{
    evaluate_approval, partition_contiguous_runs, ApprovalOutcome, CircuitBreaker,
    LlmDriverFactory, ResolvedEndpointConfig, RuntimeHub, RuntimeOverrides, StreamThrottler,
};
use rworker_llm::{LlmDriver, LlmError, LlmRequest, LlmStreamEvent};
use rworker_wire::{
    ApprovalDecision, AssistantItem, HistoryReplayMode, IpcConfigChanges, IpcContentBlock,
    IpcMcpServerConfig, IpcOutbound, IpcPersistence, IpcPersistenceData, IpcPreapprovedMcpTool,
    IpcPromptInput, IpcPromptResult, IpcRequest, IpcSessionConfig, IpcTimelineItem, IpcToolCallStatus,
    IpcToolPolicy, McpToolIdentity, NormalizedUsage, NullablePatch, SessionEventPayload,
    SessionHeader, ToolCategory, TranscriptRecord, TurnEntry, UserContentPart,
    IPC_PROTOCOL_VERSION,
};
use serde_json::value::RawValue;
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, Notify};
use tokio_util::sync::CancellationToken;

// ---------------------------------------------------------------------------
// Test harness helpers (mock LLM driver + event collector)
// ---------------------------------------------------------------------------

type ScriptedResponseFn =
    Box<dyn Fn(LlmRequest, CancellationToken) -> BoxFuture<'static, Result<Vec<LlmStreamEvent>, LlmError>> + Send + Sync>;

struct MockLlmDriver {
    recorded: Arc<Mutex<Vec<LlmRequest>>>,
    queue: Arc<Mutex<VecDeque<ScriptedResponseFn>>>,
}

impl LlmDriver for MockLlmDriver {
    fn stream_response(
        &self,
        req: LlmRequest,
        cancel: CancellationToken,
    ) -> BoxFuture<'_, Result<BoxStream<'static, Result<LlmStreamEvent, LlmError>>, LlmError>> {
        self.recorded.lock().expect("recorded lock").push(req.clone());
        let step = self.queue.lock().expect("queue lock").pop_front();
        async move {
            let Some(func) = step else {
                return Err(LlmError::Stream("mock LLM queue exhausted".to_string()));
            };
            let events = func(req, cancel).await?;
            Ok(stream::iter(events.into_iter().map(Ok)).boxed())
        }
        .boxed()
    }
}

struct MockDriverFactory {
    recorded: Arc<Mutex<Vec<LlmRequest>>>,
    queue: Arc<Mutex<VecDeque<ScriptedResponseFn>>>,
}

impl MockDriverFactory {
    fn new() -> Self {
        Self {
            recorded: Arc::new(Mutex::new(Vec::new())),
            queue: Arc::new(Mutex::new(VecDeque::new())),
        }
    }

    fn push_events(&self, events: Vec<LlmStreamEvent>) {
        self.queue.lock().expect("queue lock").push_back(Box::new(move |_, _| {
            let evs = events.clone();
            async move { Ok(evs) }.boxed()
        }));
    }

    fn push_fn<F>(&self, f: F)
    where
        F: Fn(LlmRequest, CancellationToken) -> BoxFuture<'static, Result<Vec<LlmStreamEvent>, LlmError>>
            + Send
            + Sync
            + 'static,
    {
        self.queue.lock().expect("queue lock").push_back(Box::new(f));
    }

    fn requests(&self) -> Vec<LlmRequest> {
        self.recorded.lock().expect("recorded lock").clone()
    }
}

impl LlmDriverFactory for MockDriverFactory {
    fn build(
        &self,
        _endpoint: &ResolvedEndpointConfig,
        _lo: &reqwest::Client,
        _ext: &reqwest::Client,
        _overrides: &RuntimeOverrides,
    ) -> Arc<dyn LlmDriver> {
        Arc::new(MockLlmDriver {
            recorded: Arc::clone(&self.recorded),
            queue: Arc::clone(&self.queue),
        })
    }
}

fn fn_call_item(id: &str, call_id: &str, name: &str, args_json_obj: &str) -> AssistantItem {
    let encoded_str = serde_json::to_string(args_json_obj).expect("encode args str");
    let raw = RawValue::from_string(encoded_str).expect("raw value");
    AssistantItem::FunctionCall {
        id: id.to_string(),
        call_id: call_id.to_string(),
        name: name.to_string(),
        arguments_raw: raw,
    }
}

fn msg_events(id: &str, text: &str, usage: NormalizedUsage) -> Vec<LlmStreamEvent> {
    vec![
        LlmStreamEvent::ResponseCreated {
            response_id: format!("resp_{id}"),
        },
        LlmStreamEvent::TextDelta {
            item_id: id.to_string(),
            delta: text.to_string(),
        },
        LlmStreamEvent::ItemDone(AssistantItem::Message {
            id: id.to_string(),
            text: text.to_string(),
            status: Some("completed".to_string()),
        }),
        LlmStreamEvent::Completed {
            response_id: format!("resp_{id}"),
            usage,
        },
    ]
}

fn call_events(item: AssistantItem, usage: NormalizedUsage) -> Vec<LlmStreamEvent> {
    let id = match &item {
        AssistantItem::FunctionCall { id, .. } => id.clone(),
        _ => "fc".to_string(),
    };
    vec![
        LlmStreamEvent::ResponseCreated {
            response_id: format!("resp_{id}"),
        },
        LlmStreamEvent::ItemDone(item),
        LlmStreamEvent::Completed {
            response_id: format!("resp_{id}"),
            usage,
        },
    ]
}

fn default_usage(input: u64, cached: u64, output: u64) -> NormalizedUsage {
    NormalizedUsage {
        input_tokens: input,
        cached_input_tokens: cached,
        output_tokens: output,
        reasoning_tokens: 0,
        total_context_tokens: input,
        context_window_max_tokens: Some(128_000),
    }
}

fn base_session_config(cwd: &Path) -> IpcSessionConfig {
    IpcSessionConfig {
        cwd: cwd.display().to_string(),
        env: BTreeMap::new(),
        system_prompt: Some("You are a test agent.".to_string()),
        append_system_prompt: None,
        mcp_servers: BTreeMap::new(),
        tool_policy: None,
        model: Some("byr/deepseek-v4.1-flash-coder".to_string()),
        mode: Some("auto".to_string()),
        thinking_option: Some("medium".to_string()),
        provider_options: BTreeMap::new(),
        title: Some("Test Session".to_string()),
        persist: true,
    }
}

async fn recv_until<F>(rx: &mut mpsc::UnboundedReceiver<IpcOutbound>, mut pred: F) -> Vec<IpcOutbound>
where
    F: FnMut(&IpcOutbound) -> bool,
{
    let mut seen = Vec::new();
    let deadline = tokio::time::sleep(Duration::from_secs(10));
    tokio::pin!(deadline);
    loop {
        tokio::select! {
            _ = &mut deadline => panic!("timed out waiting for IPC event; seen={seen:#?}"),
            maybe = rx.recv() => {
                let Some(ev) = maybe else {
                    panic!("IPC channel closed early; seen={seen:#?}");
                };
                let done = pred(&ev);
                seen.push(ev);
                if done {
                    return seen;
                }
            }
        }
    }
}

async fn init_hub(hub: &RuntimeHub, rx: &mut mpsc::UnboundedReceiver<IpcOutbound>) {
    hub.handle_request(IpcRequest::Initialize {
        request_id: "init-1".to_string(),
        protocol_version: IPC_PROTOCOL_VERSION,
        capabilities: vec![
            "prompt.steer".to_string(),
            "prompt.command".to_string(),
            "session.metrics".to_string(),
            "session.can_stop_runtime".to_string(),
        ],
        defaults: None,
    })
    .await;
    let _ = recv_until(rx, |ev| matches!(ev, IpcOutbound::Initialized { .. })).await;
}

// ---------------------------------------------------------------------------
// 1. Crash recovery heals unclosed trailing Assistant.tool_calls & continues
// ---------------------------------------------------------------------------

#[tokio::test]
async fn crash_recovery_heals_unclosed_tool_calls_and_continues() {
    let dir = tempfile::tempdir().unwrap();
    let transcripts_dir = dir.path().join("transcripts");
    std::fs::create_dir_all(&transcripts_dir).unwrap();
    let cwd = dir.path().join("repo");
    std::fs::create_dir_all(&cwd).unwrap();

    // Non-canonical whitespace in frozen_tools_raw MUST survive byte-for-byte.
    let raw_tools = r#"[ { "type": "function",   "name": "read", "description": "r", "parameters": {}, "strict": false } ]"#;
    let transcript_path = transcripts_dir.join("sess-crash.jsonl");

    let header = SessionHeader {
        schema_version: 1,
        session_id: "sess-crash".to_string(),
        cwd: cwd.display().to_string(),
        model: "byr/deepseek-v4.1-flash-coder".to_string(),
        created_at_ms: 1000,
        frozen_system_prompt: "FROZEN SYS\n<!-- session_id: sess-crash -->".to_string(),
        frozen_tools_raw: RawValue::from_string(raw_tools.to_string()).unwrap(),
        title: Some("Crash Recovery".to_string()),
    };
    let user_entry = TurnEntry::User {
        id: "u1".to_string(),
        client_message_id: Some("cm1".to_string()),
        content: vec![UserContentPart::Text {
            text: "Run diagnostic".to_string(),
        }],
        is_steer: false,
        timestamp_ms: 1001,
    };
    let unclosed_assistant = TurnEntry::Assistant {
        id: "a1".to_string(),
        turn_id: "t1".to_string(),
        items: vec![
            fn_call_item("fc1", "call_1", "bash", r#"{"command":"sleep 10"}"#),
            fn_call_item("fc2", "call_2", "read", r#"{"file_path":"a.rs"}"#),
        ],
        usage: Some(default_usage(2000, 0, 50)),
        timestamp_ms: 1002,
    };

    let mut jsonl = String::new();
    jsonl.push_str(&serde_json::to_string(&TranscriptRecord::SessionHeader(header)).unwrap());
    jsonl.push('\n');
    jsonl.push_str(&serde_json::to_string(&TranscriptRecord::TurnEntry { entry: user_entry }).unwrap());
    jsonl.push('\n');
    jsonl.push_str(
        &serde_json::to_string(&TranscriptRecord::TurnEntry {
            entry: unclosed_assistant,
        })
        .unwrap(),
    );
    jsonl.push('\n');
    // Simulate torn/partial trailing JSONL line from hard crash.
    jsonl.push_str(r#"{"record_type":"turn_entry","entry":{"role":"tool_"#);
    std::fs::write(&transcript_path, jsonl).unwrap();

    let factory = Arc::new(MockDriverFactory::new());
    factory.push_events(msg_events("m_after", "Recovered cleanly.", default_usage(2200, 1500, 20)));

    let (tx, mut rx) = mpsc::unbounded_channel();
    let hub = RuntimeHub::with_options(
        transcripts_dir.clone(),
        tx,
        RuntimeOverrides::default(),
        factory.clone(),
    )
    .unwrap();
    init_hub(&hub, &mut rx).await;

    hub.handle_request(IpcRequest::SessionOpen {
        request_id: "open-1".to_string(),
        session_id: "sess-crash".to_string(),
        config: base_session_config(&cwd),
        persistence: Some(IpcPersistence {
            version: 1,
            data: IpcPersistenceData {
                session_id: "sess-crash".to_string(),
                transcript_path: Some(transcript_path.display().to_string()),
            },
        }),
        history: HistoryReplayMode::Replay,
    })
    .await;

    let open_events = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::Event {
                payload: SessionEventPayload::SessionReady { .. },
                ..
            }
        )
    })
    .await;

    // Replay must include healed failed tool calls with exact message.
    let healed_replay_items: Vec<_> = open_events
        .iter()
        .filter_map(|ev| match ev {
            IpcOutbound::Event {
                payload:
                    SessionEventPayload::TimelineItem {
                        item:
                            IpcTimelineItem::ToolCall {
                                call_id,
                                status,
                                error,
                                ..
                            },
                    },
                ..
            } => Some((call_id.clone(), *status, error.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(healed_replay_items.len(), 2);
    for (idx, expected_call_id) in ["call_1", "call_2"].iter().enumerate() {
        assert_eq!(healed_replay_items[idx].0, *expected_call_id);
        assert_eq!(healed_replay_items[idx].1, IpcToolCallStatus::Failed);
        assert_eq!(
            healed_replay_items[idx].2.as_ref().and_then(|e| e.get("message")).and_then(Value::as_str),
            Some("Interrupted by process termination")
        );
    }

    // Verify healed ToolBatchResult was appended to JSONL on disk.
    let on_disk = std::fs::read_to_string(&transcript_path).unwrap();
    assert!(on_disk.contains("Interrupted by process termination"));

    // Send continuation prompt and verify LLM receives healed batch + byte-identical frozen_tools_raw.
    hub.handle_request(IpcRequest::SessionPrompt {
        session_id: "sess-crash".to_string(),
        client_message_id: "cm2".to_string(),
        input: IpcPromptInput::Message {
            content: vec![IpcContentBlock::Text {
                text: "Continue please".to_string(),
            }],
        },
        clear_pending_permissions: false,
    })
    .await;

    let _ = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::Event {
                payload: SessionEventPayload::TurnState { state, .. },
                ..
            } if state == "completed"
        )
    })
    .await;

    let reqs = factory.requests();
    assert_eq!(reqs.len(), 1);
    assert_eq!(reqs[0].tools_raw.get(), raw_tools);
    assert_eq!(
        reqs[0].instructions,
        "FROZEN SYS\n<!-- session_id: sess-crash -->"
    );
    assert_eq!(reqs[0].history.len(), 4); // User, Assistant, healed ToolBatchResult, User(Continue)
    match &reqs[0].history[2] {
        TurnEntry::ToolBatchResult { results, .. } => {
            assert_eq!(results.len(), 2);
            assert!(results[0].is_error && results[1].is_error);
            assert_eq!(results[0].content, "Interrupted by process termination");
            assert_eq!(results[1].content, "Interrupted by process termination");
        }
        other => panic!("expected healed ToolBatchResult, got {other:?}"),
    }

    hub.shutdown().await;
}

// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// 2. Steer inserts at batch boundary without interrupting tool or mutating prefix
// ---------------------------------------------------------------------------

#[tokio::test]
async fn steer_inserts_at_batch_boundary_without_interrupting_tool_or_mutating_prefix() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().join("repo");
    std::fs::create_dir_all(&cwd).unwrap();

    let factory = Arc::new(MockDriverFactory::new());
    // Step 1: emit a bash tool call that takes ~120ms so steer arrives mid-execution.
    factory.push_events(call_events(
        fn_call_item(
            "fc_slow",
            "call_slow",
            "bash",
            r#"{"command":"sleep 0.15 && echo tool-finished-ok"}"#,
        ),
        default_usage(1000, 0, 30),
    ));
    // Step 2: after ToolBatchResult + steer, finish with a message.
    factory.push_events(msg_events(
        "m_done",
        "Saw steer after tool finished.",
        default_usage(1500, 900, 20),
    ));

    let (tx, mut rx) = mpsc::unbounded_channel();
    let hub = RuntimeHub::with_options(
        dir.path().join("transcripts"),
        tx,
        RuntimeOverrides::default(),
        factory.clone(),
    )
    .unwrap();
    init_hub(&hub, &mut rx).await;

    hub.handle_request(IpcRequest::SessionOpen {
        request_id: "open-steer".to_string(),
        session_id: "sess-steer".to_string(),
        config: base_session_config(&cwd),
        persistence: None,
        history: HistoryReplayMode::Skip,
    })
    .await;
    let _ = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::Event {
                payload: SessionEventPayload::SessionReady { .. },
                ..
            }
        )
    })
    .await;

    hub.handle_request(IpcRequest::SessionPrompt {
        session_id: "sess-steer".to_string(),
        client_message_id: "cm-start".to_string(),
        input: IpcPromptInput::Message {
            content: vec![IpcContentBlock::Text {
                text: "Start slow tool".to_string(),
            }],
        },
        clear_pending_permissions: false,
    })
    .await;

    let started = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::Event {
                payload: SessionEventPayload::TimelineItem {
                    item: IpcTimelineItem::ToolCall { status: IpcToolCallStatus::Running, .. }
                },
                ..
            }
        )
    })
    .await;
    let active_turn_id = started
        .iter()
        .find_map(|ev| match ev {
            IpcOutbound::Event {
                payload:
                    SessionEventPayload::PromptResult {
                        result: IpcPromptResult::Turn { turn_id },
                        ..
                    },
                ..
            } => Some(turn_id.clone()),
            _ => None,
        })
        .expect("turn id");

    // Inject steer WHILE bash is actively running.
    hub.handle_request(IpcRequest::SessionSteer {
        session_id: "sess-steer".to_string(),
        client_message_id: "steer-42".to_string(),
        content: vec![IpcContentBlock::Text {
            text: "Focus on wire tests next.".to_string(),
        }],
    })
    .await;

    let rest = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::Event {
                payload: SessionEventPayload::TurnState { state, .. },
                ..
            } if state == "completed"
        )
    })
    .await;

    // Steer ack must reference the active turnId.
    let steer_ack = rest.iter().find_map(|ev| match ev {
        IpcOutbound::Event {
            payload:
                SessionEventPayload::PromptResult {
                    client_message_id,
                    result: IpcPromptResult::Steer { turn_id },
                },
            ..
        } if client_message_id == "steer-42" => Some(turn_id.clone()),
        _ => None,
    });
    assert_eq!(steer_ack.as_deref(), Some(active_turn_id.as_str()));

    // Verify tool_call completed (NOT canceled) and steer timeline.item arrived AFTER it.
    let tool_done_pos = rest
        .iter()
        .position(|ev| {
            matches!(
                ev,
                IpcOutbound::Event {
                    payload: SessionEventPayload::TimelineItem {
                        item: IpcTimelineItem::ToolCall {
                            status: IpcToolCallStatus::Completed,
                            error: None,
                            ..
                        }
                    },
                    ..
                }
            )
        })
        .expect("bash completed without interruption");
    let steer_item_pos = rest
        .iter()
        .position(|ev| {
            matches!(
                ev,
                IpcOutbound::Event {
                    payload: SessionEventPayload::TimelineItem {
                        item: IpcTimelineItem::UserMessage {
                            client_message_id: Some(cid),
                            ..
                        }
                    },
                    ..
                } if cid == "steer-42"
            )
        })
        .expect("steer timeline item emitted");
    assert!(
        tool_done_pos < steer_item_pos,
        "steer must appear only after ToolBatchResult closes"
    );

    // Verify prior history prefix bytes are 100% identical across LLM requests.
    let reqs = factory.requests();
    assert_eq!(reqs.len(), 2);
    assert_eq!(reqs[0].tools_raw.get(), reqs[1].tools_raw.get());
    assert_eq!(reqs[0].instructions, reqs[1].instructions);
    let prefix_req0 = serde_json::to_vec(&reqs[0].history[0]).unwrap();
    let prefix_req1 = serde_json::to_vec(&reqs[1].history[0]).unwrap();
    assert_eq!(prefix_req0, prefix_req1);

    assert_eq!(reqs[1].history.len(), 4);
    match &reqs[1].history[2] {
        TurnEntry::ToolBatchResult { results, .. } => {
            assert!(!results[0].is_error);
            assert!(results[0].content.contains("tool-finished-ok"));
        }
        other => panic!("expected ToolBatchResult at index 2, got {other:?}"),
    }
    match &reqs[1].history[3] {
        TurnEntry::User {
            is_steer,
            client_message_id,
            ..
        } => {
            assert!(*is_steer);
            assert_eq!(client_message_id.as_deref(), Some("steer-42"));
        }
        other => panic!("expected steer User entry at index 3, got {other:?}"),
    }

    hub.shutdown().await;
}

// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// 3. Circuit breaker trips after 3 consecutive identical failures
// ---------------------------------------------------------------------------

#[tokio::test]
async fn circuit_breaker_trips_after_three_identical_failures_and_normalizes_keys() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().join("repo");
    std::fs::create_dir_all(&cwd).unwrap();

    // Unit-check canonical hash key-order independence and reset on success.
    let mut cb = CircuitBreaker::new();
    let a = RawValue::from_string(serde_json::to_string(r#"{"z":1,"a":2}"#).unwrap()).unwrap();
    let b = RawValue::from_string(serde_json::to_string(r#"{"a":2, "z": 1}"#).unwrap()).unwrap();
    assert_eq!(
        CircuitBreaker::canonical_args_hash(&a),
        CircuitBreaker::canonical_args_hash(&b)
    );
    assert!(!cb.record("read", &a, true));
    assert!(!cb.record("read", &b, true));
    assert!(cb.record("read", &a, true));
    assert!(!cb.record("read", &a, false)); // success resets streak
    assert!(!cb.record("read", &b, true));

    // Integration test via SessionActor TurnLoop.
    let factory = Arc::new(MockDriverFactory::new());
    factory.push_events(call_events(
        fn_call_item("f1", "c1", "read", r#"{"file_path":"nope.txt","limit":10}"#),
        default_usage(500, 0, 20),
    ));
    factory.push_events(call_events(
        fn_call_item("f2", "c2", "read", r#"{"limit":10,"file_path":"nope.txt"}"#),
        default_usage(600, 400, 20),
    ));
    factory.push_events(call_events(
        fn_call_item("f3", "c3", "read", r#"{ "file_path": "nope.txt", "limit": 10 }"#),
        default_usage(700, 500, 20),
    ));
    factory.push_events(msg_events("m_cb", "Stopped retrying.", default_usage(800, 600, 15)));

    let (tx, mut rx) = mpsc::unbounded_channel();
    let hub = RuntimeHub::with_options(
        dir.path().join("transcripts"),
        tx,
        RuntimeOverrides::default(),
        factory.clone(),
    )
    .unwrap();
    init_hub(&hub, &mut rx).await;

    hub.handle_request(IpcRequest::SessionOpen {
        request_id: "open-cb".to_string(),
        session_id: "sess-cb".to_string(),
        config: base_session_config(&cwd),
        persistence: None,
        history: HistoryReplayMode::Skip,
    })
    .await;
    let _ = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::Event {
                payload: SessionEventPayload::SessionReady { .. },
                ..
            }
        )
    })
    .await;

    hub.handle_request(IpcRequest::SessionPrompt {
        session_id: "sess-cb".to_string(),
        client_message_id: "cm-cb".to_string(),
        input: IpcPromptInput::Message {
            content: vec![IpcContentBlock::Text {
                text: "Read missing file".to_string(),
            }],
        },
        clear_pending_permissions: false,
    })
    .await;

    let _ = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::Event {
                payload: SessionEventPayload::TurnState { state, .. },
                ..
            } if state == "completed"
        )
    })
    .await;

    let reqs = factory.requests();
    assert_eq!(reqs.len(), 4);
    let batch_contents: Vec<String> = reqs[3]
        .history
        .iter()
        .filter_map(|e| match e {
            TurnEntry::ToolBatchResult { results, .. } => Some(results[0].content.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(batch_contents.len(), 3);
    assert!(!batch_contents[0].contains("[HARNESS CIRCUIT BREAKER]"));
    assert!(!batch_contents[1].contains("[HARNESS CIRCUIT BREAKER]"));
    assert!(batch_contents[2].contains(CircuitBreaker::MESSAGE));

    hub.shutdown().await;
}

// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// 4. toolPolicy approval gate (ask/auto/plan, exempt MCP, preapproved) & can_stop_runtime
// ---------------------------------------------------------------------------

#[tokio::test]
async fn approval_gate_and_can_stop_runtime() {
    // Policy matrix check.
    let orch_mcp = McpToolIdentity {
        server: "orchestrator".to_string(),
        tool: "member_report".to_string(),
    };
    let custom_mcp = McpToolIdentity {
        server: "db".to_string(),
        tool: "drop_table".to_string(),
    };
    let policy = IpcToolPolicy {
        preapproved: vec![IpcPreapprovedMcpTool {
            kind: "mcp".to_string(),
            server: "db".to_string(),
            tool: "query".to_string(),
        }],
    };
    let query_mcp = McpToolIdentity {
        server: "db".to_string(),
        tool: "query".to_string(),
    };

    assert_eq!(
        evaluate_approval("ask", "read", ToolCategory::ReadOnly, None, Some(&policy)),
        ApprovalOutcome::Allow
    );
    assert_eq!(
        evaluate_approval(
            "ask",
            "mcp__orchestrator__member_report",
            ToolCategory::Mutating,
            Some(&orch_mcp),
            Some(&policy)
        ),
        ApprovalOutcome::Allow
    );
    assert_eq!(
        evaluate_approval(
            "ask",
            "member_note",
            ToolCategory::Mutating,
            None,
            Some(&policy)
        ),
        ApprovalOutcome::Allow
    );
    assert_eq!(
        evaluate_approval(
            "ask",
            "mcp__db__query",
            ToolCategory::Mutating,
            Some(&query_mcp),
            Some(&policy)
        ),
        ApprovalOutcome::Allow
    );
    assert_eq!(
        evaluate_approval(
            "ask",
            "mcp__db__drop_table",
            ToolCategory::Mutating,
            Some(&custom_mcp),
            Some(&policy)
        ),
        ApprovalOutcome::Ask
    );
    assert!(matches!(
        evaluate_approval(
            "plan",
            "bash",
            ToolCategory::Mutating,
            None,
            Some(&policy)
        ),
        ApprovalOutcome::Deny(_)
    ));
    assert_eq!(
        evaluate_approval("auto", "bash", ToolCategory::Mutating, None, None),
        ApprovalOutcome::Allow
    );

    // Live SessionActor approval suspension + can_stop_runtime veto.
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().join("repo");
    std::fs::create_dir_all(&cwd).unwrap();

    let factory = Arc::new(MockDriverFactory::new());
    factory.push_events(call_events(
        fn_call_item("fb", "cb1", "bash", r#"{"command":"echo approved-run"}"#),
        default_usage(500, 0, 20),
    ));
    factory.push_events(msg_events("m_ok", "Done.", default_usage(600, 400, 10)));

    let (tx, mut rx) = mpsc::unbounded_channel();
    let hub = RuntimeHub::with_options(
        dir.path().join("transcripts"),
        tx,
        RuntimeOverrides::default(),
        factory.clone(),
    )
    .unwrap();
    init_hub(&hub, &mut rx).await;

    let mut cfg = base_session_config(&cwd);
    cfg.mode = Some("ask".to_string());
    hub.handle_request(IpcRequest::SessionOpen {
        request_id: "open-ask".to_string(),
        session_id: "sess-ask".to_string(),
        config: cfg,
        persistence: None,
        history: HistoryReplayMode::Skip,
    })
    .await;
    let _ = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::Event {
                payload: SessionEventPayload::SessionReady { .. },
                ..
            }
        )
    })
    .await;

    // Idle session can stop runtime; reply must ONLY be session.can_stop_runtime.
    hub.handle_request(IpcRequest::SessionCanStopRuntime {
        request_id: "csr-idle".to_string(),
        session_id: "sess-ask".to_string(),
    })
    .await;
    let idle_reply = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::CanStopRuntime { request_id, .. } if request_id == "csr-idle"
        )
    })
    .await;
    assert!(idle_reply.iter().any(|ev| matches!(
        ev,
        IpcOutbound::CanStopRuntime { can_stop: true, .. }
    )));
    assert!(!idle_reply.iter().any(|ev| matches!(
        ev,
        IpcOutbound::RequestCompleted { request_id } if request_id == "csr-idle"
    )));

    // Trigger bash in ask mode -> must suspend on approval.request.
    hub.handle_request(IpcRequest::SessionPrompt {
        session_id: "sess-ask".to_string(),
        client_message_id: "cm-ask".to_string(),
        input: IpcPromptInput::Message {
            content: vec![IpcContentBlock::Text {
                text: "Run bash".to_string(),
            }],
        },
        clear_pending_permissions: false,
    })
    .await;

    let perm_events = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::Event {
                payload: SessionEventPayload::ApprovalRequest { .. },
                ..
            }
        )
    })
    .await;
    let perm_id = perm_events
        .iter()
        .find_map(|ev| match ev {
            IpcOutbound::Event {
                payload: SessionEventPayload::ApprovalRequest { request },
                ..
            } => Some(request.id.clone()),
            _ => None,
        })
        .expect("permission id");

    // While approval is pending, can_stop_runtime MUST return false.
    hub.handle_request(IpcRequest::SessionCanStopRuntime {
        request_id: "csr-busy".to_string(),
        session_id: "sess-ask".to_string(),
    })
    .await;
    let busy_reply = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::CanStopRuntime { request_id, .. } if request_id == "csr-busy"
        )
    })
    .await;
    assert!(busy_reply.iter().any(|ev| matches!(
        ev,
        IpcOutbound::CanStopRuntime { can_stop: false, .. }
    )));

    // Resolve with Allow -> bash executes and turn completes.
    hub.handle_request(IpcRequest::ApprovalResolve {
        session_id: "sess-ask".to_string(),
        permission_id: perm_id.clone(),
        decision: ApprovalDecision::Allow,
        selected_action_id: None,
        updated_input: None,
        message: None,
        interrupt: false,
    })
    .await;

    let done = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::Event {
                payload: SessionEventPayload::TurnState { state, .. },
                ..
            } if state == "completed"
        )
    })
    .await;
    assert!(done.iter().any(|ev| matches!(
        ev,
        IpcOutbound::Event {
            payload: SessionEventPayload::ApprovalResolved { permission_id },
            ..
        } if permission_id == &perm_id
    )));
    assert!(factory.requests()[1]
        .history
        .iter()
        .any(|e| matches!(e, TurnEntry::ToolBatchResult { results, .. } if results[0].content.contains("approved-run"))));

    // Background process counter also vetoes can_stop_runtime.
    let handle = hub.session("sess-ask").await.unwrap();
    let bg = handle.background_counter();
    bg.fetch_add(1, Ordering::SeqCst);
    assert!(!handle.can_stop_runtime());
    bg.fetch_sub(1, Ordering::SeqCst);
    assert!(handle.can_stop_runtime());

    hub.shutdown().await;
}

// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// 5. Warm reopen hot-updates MCP HTTP headers, preserves schema bytes, and replays
// ---------------------------------------------------------------------------

async fn spawn_mock_mcp_http_server() -> (String, Arc<AtomicUsize>, Arc<Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let list_calls = Arc::new(AtomicUsize::new(0));
    let seen_leases = Arc::new(Mutex::new(Vec::new()));
    let list_calls_c = Arc::clone(&list_calls);
    let seen_leases_c = Arc::clone(&seen_leases);

    tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                break;
            };
            let list_calls = Arc::clone(&list_calls_c);
            let seen_leases = Arc::clone(&seen_leases_c);
            tokio::spawn(async move {
                let mut buf = vec![0u8; 65_536];
                let n = match socket.read(&mut buf).await {
                    Ok(n) if n > 0 => n,
                    _ => return,
                };
                let raw = String::from_utf8_lossy(&buf[..n]);
                let (head, body) = raw.split_once("\r\n\r\n").unwrap_or((&raw, ""));
                let mut lease = None;
                let method_line = head.lines().next().unwrap_or_default();
                let mut content_length: usize = 0;
                for line in head.lines().skip(1) {
                    if let Some((k, v)) = line.split_once(':') {
                        let kl = k.trim().to_ascii_lowercase();
                        if kl == "x-orch-lease" {
                            lease = Some(v.trim().to_string());
                        } else if kl == "content-length" {
                            content_length = v.trim().parse().unwrap_or(0);
                        }
                    }
                }
                let mut body_bytes = body.as_bytes().to_vec();
                while body_bytes.len() < content_length {
                    let mut more = vec![0u8; 4096];
                    let m = match socket.read(&mut more).await {
                        Ok(m) if m > 0 => m,
                        _ => break,
                    };
                    body_bytes.extend_from_slice(&more[..m]);
                }

                if method_line.starts_with("DELETE ") {
                    let resp = "HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                    let _ = socket.write_all(resp.as_bytes()).await;
                    return;
                }
                if method_line.starts_with("GET ") {
                    let resp = "HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                    let _ = socket.write_all(resp.as_bytes()).await;
                    return;
                }

                let Ok(req_json) = serde_json::from_slice::<Value>(&body_bytes) else {
                    let resp = "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                    let _ = socket.write_all(resp.as_bytes()).await;
                    return;
                };
                let rpc_method = req_json.get("method").and_then(Value::as_str).unwrap_or("");
                let id = req_json.get("id").cloned();

                // Notification (no id): 202 Accepted.
                if id.is_none() {
                    let resp = "HTTP/1.1 202 Accepted\r\nMcp-Session-Id: mcp-s1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                    let _ = socket.write_all(resp.as_bytes()).await;
                    return;
                }

                let result = match rpc_method {
                    "initialize" => json!({
                        "protocolVersion": "2025-03-26",
                        "capabilities": { "tools": {} },
                        "serverInfo": { "name": "mock-orch", "version": "1.0.0" }
                    }),
                    "tools/list" => {
                        list_calls.fetch_add(1, Ordering::SeqCst);
                        json!({
                            "tools": [{
                                "name": "member_report",
                                "description": "Report status",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": { "text": { "type": "string" } },
                                    "required": ["text"]
                                }
                            }]
                        })
                    }
                    "tools/call" => {
                        let observed = lease.unwrap_or_default();
                        seen_leases.lock().expect("leases lock").push(observed.clone());
                        json!({
                            "content": [{ "type": "text", "text": format!("ok lease={observed}") }],
                            "isError": false
                        })
                    }
                    _ => json!({}),
                };

                let reply = json!({
                    "jsonrpc": "2.0",
                    "id": id.unwrap(),
                    "result": result
                })
                .to_string();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: mcp-s1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                    reply.len()
                );
                let _ = socket.write_all(resp.as_bytes()).await;
                let _ = method_line;
            });
        }
    });

    (format!("http://{addr}/mcp"), list_calls, seen_leases)
}

#[tokio::test]
async fn warm_reopen_hot_updates_mcp_headers_preserves_schema_and_replays() {
    let (mcp_url, list_calls, seen_leases) = spawn_mock_mcp_http_server().await;
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().join("repo");
    std::fs::create_dir_all(&cwd).unwrap();

    let factory = Arc::new(MockDriverFactory::new());
    // Turn 1
    factory.push_events(call_events(
        fn_call_item(
            "fm1",
            "cm_call_1",
            "mcp__orchestrator__member_report",
            r#"{"text":"hello1"}"#,
        ),
        default_usage(1200, 0, 20),
    ));
    factory.push_events(msg_events("m1", "First turn done.", default_usage(1400, 1000, 15)));
    // Turn 2 (after close + warm reopen with rotated header)
    factory.push_events(call_events(
        fn_call_item(
            "fm2",
            "cm_call_2",
            "mcp__orchestrator__member_report",
            r#"{"text":"hello2"}"#,
        ),
        default_usage(1600, 1400, 20),
    ));
    factory.push_events(msg_events("m2", "Second turn done.", default_usage(1800, 1600, 15)));

    let (tx, mut rx) = mpsc::unbounded_channel();
    let hub = RuntimeHub::with_options(
        dir.path().join("transcripts"),
        tx,
        RuntimeOverrides::default(),
        factory.clone(),
    )
    .unwrap();
    init_hub(&hub, &mut rx).await;

    let make_cfg = |lease: &str| {
        let mut cfg = base_session_config(&cwd);
        cfg.mode = Some("ask".to_string()); // exempt mcp__orchestrator__* allowed without prompt
        let mut headers = BTreeMap::new();
        headers.insert("x-orch-lease".to_string(), lease.to_string());
        cfg.mcp_servers.insert(
            "orchestrator".to_string(),
            IpcMcpServerConfig::Http {
                url: mcp_url.clone(),
                headers,
                always_load: true,
            },
        );
        cfg
    };

    hub.handle_request(IpcRequest::SessionOpen {
        request_id: "open-1".to_string(),
        session_id: "sess-warm".to_string(),
        config: make_cfg("lease-v1"),
        persistence: None,
        history: HistoryReplayMode::Skip,
    })
    .await;
    let _ = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::Event {
                payload: SessionEventPayload::SessionReady { .. },
                ..
            }
        )
    })
    .await;

    hub.handle_request(IpcRequest::SessionPrompt {
        session_id: "sess-warm".to_string(),
        client_message_id: "p1".to_string(),
        input: IpcPromptInput::Message {
            content: vec![IpcContentBlock::Text {
                text: "First".to_string(),
            }],
        },
        clear_pending_permissions: false,
    })
    .await;
    let _ = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::Event {
                payload: SessionEventPayload::TurnState { state, .. },
                ..
            } if state == "completed"
        )
    })
    .await;

    // Close session (retains warm entry because persist=true).
    hub.handle_request(IpcRequest::SessionClose {
        request_id: "close-1".to_string(),
        session_id: "sess-warm".to_string(),
    })
    .await;
    let _ = recv_until(&mut rx, |ev| matches!(ev, IpcOutbound::RequestCompleted { .. })).await;

    // Reopen with rotated x-orch-lease header and history="replay".
    hub.handle_request(IpcRequest::SessionOpen {
        request_id: "open-2".to_string(),
        session_id: "sess-warm".to_string(),
        config: make_cfg("lease-v2"),
        persistence: None,
        history: HistoryReplayMode::Replay,
    })
    .await;
    let reopen_events = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::Event {
                payload: SessionEventPayload::SessionReady { .. },
                ..
            }
        )
    })
    .await;

    // Verify replay emitted user, assistant, completed tool_call (with explicit JSON null error), and turn.state.
    let replayed_tool = reopen_events.iter().find_map(|ev| match ev {
        IpcOutbound::Event {
            payload:
                SessionEventPayload::TimelineItem {
                    item: item @ IpcTimelineItem::ToolCall { .. },
                },
            ..
        } => Some(serde_json::to_value(item).unwrap()),
        _ => None,
    });
    let replayed_tool = replayed_tool.expect("replayed tool call");
    assert_eq!(replayed_tool["status"], "completed");
    assert!(replayed_tool.as_object().unwrap().contains_key("error"));
    assert!(replayed_tool["error"].is_null());

    // Run turn 2: MCP must receive lease-v2 with zero reconnect / zero schema rebuild.
    hub.handle_request(IpcRequest::SessionPrompt {
        session_id: "sess-warm".to_string(),
        client_message_id: "p2".to_string(),
        input: IpcPromptInput::Message {
            content: vec![IpcContentBlock::Text {
                text: "Second".to_string(),
            }],
        },
        clear_pending_permissions: false,
    })
    .await;
    let _ = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::Event {
                payload: SessionEventPayload::TurnState { state, .. },
                ..
            } if state == "completed"
        )
    })
    .await;

    assert_eq!(
        list_calls.load(Ordering::SeqCst),
        1,
        "warm reopen must NOT reconnect MCP or re-list tools"
    );
    assert_eq!(
        *seen_leases.lock().unwrap(),
        vec!["lease-v1".to_string(), "lease-v2".to_string()]
    );

    let reqs = factory.requests();
    assert_eq!(reqs.len(), 4);
    assert_eq!(reqs[0].tools_raw.get(), reqs[2].tools_raw.get());
    assert_eq!(reqs[0].instructions, reqs[2].instructions);

    hub.shutdown().await;
}

// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// 6. Skill commands, configure/redaction, low-cache warning, throttle, and multi-session mux
// ---------------------------------------------------------------------------

#[tokio::test]
async fn skills_configure_redaction_metrics_and_multiplexing() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().join("repo");
    let skill_dir = cwd.join(".agents").join("skills").join("alpha");
    std::fs::create_dir_all(&skill_dir).unwrap();
    std::fs::write(
        skill_dir.join("SKILL.md"),
        "---\nname: alpha\ndescription: Alpha skill\n---\nBody\n",
    )
    .unwrap();

    let factory = Arc::new(MockDriverFactory::new());
    // Turn 1: cold cache (no warning).
    factory.push_events(msg_events("m1", "Alpha executed.", default_usage(2000, 0, 40)));
    // Turn 2: warm turn with low cache hit (200/2000 = 10% -> warning!).
    factory.push_events(msg_events("m2", "Low cache.", default_usage(2000, 200, 40)));
    // Turn 3 for concurrent session B.
    factory.push_events(msg_events("mb", "Session B ok.", default_usage(1500, 1200, 25)));

    let (tx, mut rx) = mpsc::unbounded_channel();
    let hub = RuntimeHub::with_options(
        dir.path().join("transcripts"),
        tx,
        RuntimeOverrides::default(),
        factory.clone(),
    )
    .unwrap();
    init_hub(&hub, &mut rx).await;

    let mut cfg = base_session_config(&cwd);
    cfg.provider_options
        .insert("apiKey".to_string(), json!("sk-super-secret"));

    hub.handle_request(IpcRequest::SessionOpen {
        request_id: "oA".to_string(),
        session_id: "sess-a".to_string(),
        config: cfg,
        persistence: None,
        history: HistoryReplayMode::Skip,
    })
    .await;
    let open_a = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::Event {
                payload: SessionEventPayload::SessionReady { .. },
                ..
            }
        )
    })
    .await;

    // apiKey must be redacted from session.config.
    let cfg_json = serde_json::to_string(&open_a).unwrap();
    assert!(!cfg_json.contains("sk-super-secret"));

    // session.commands must advertise discovered alpha skill.
    assert!(open_a.iter().any(|ev| matches!(
        ev,
        IpcOutbound::Event {
            payload: SessionEventPayload::SessionCommands { commands },
            ..
        } if commands.len() == 1 && commands[0].name == "alpha" && commands[0].kind.as_deref() == Some("skill")
    )));

    // Unknown command fails without starting a turn.
    hub.handle_request(IpcRequest::SessionPrompt {
        session_id: "sess-a".to_string(),
        client_message_id: "bad-cmd".to_string(),
        input: IpcPromptInput::Command {
            name: "/nope".to_string(),
            arguments: "".to_string(),
        },
        clear_pending_permissions: false,
    })
    .await;
    let bad = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::Event {
                payload: SessionEventPayload::PromptResult { client_message_id, .. },
                ..
            } if client_message_id == "bad-cmd"
        )
    })
    .await;
    assert!(bad.iter().any(|ev| matches!(
        ev,
        IpcOutbound::Event {
            payload: SessionEventPayload::PromptResult {
                result: IpcPromptResult::Failed { error },
                ..
            },
            ..
        } if error.code.as_deref() == Some("unknown_command")
    )));

    // Known command starts turn 1.
    hub.handle_request(IpcRequest::SessionPrompt {
        session_id: "sess-a".to_string(),
        client_message_id: "ok-cmd".to_string(),
        input: IpcPromptInput::Command {
            name: "alpha".to_string(),
            arguments: "  arg1 ".to_string(),
        },
        clear_pending_permissions: false,
    })
    .await;
    let _ = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::Event {
                payload: SessionEventPayload::TurnState { state, .. },
                ..
            } if state == "completed"
        )
    })
    .await;

    // Turn 2: warm low cache hit triggers Cache tone = "warning".
    hub.handle_request(IpcRequest::SessionPrompt {
        session_id: "sess-a".to_string(),
        client_message_id: "t2".to_string(),
        input: IpcPromptInput::Message {
            content: vec![IpcContentBlock::Text {
                text: "Second".to_string(),
            }],
        },
        clear_pending_permissions: false,
    })
    .await;
    let t2_events = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::Event {
                payload: SessionEventPayload::TurnState { state, .. },
                ..
            } if state == "completed"
        )
    })
    .await;
    let cache_metric = t2_events.iter().find_map(|ev| match ev {
        IpcOutbound::Event {
            payload:
                SessionEventPayload::TurnState {
                    metrics: Some(metrics),
                    ..
                },
            ..
        } => metrics.iter().find(|m| m.label == "Cache").cloned(),
        _ => None,
    });
    let cache_metric = cache_metric.expect("Cache metric emitted");
    assert_eq!(cache_metric.value, "10.0%");
    assert_eq!(cache_metric.tone.as_deref(), Some("warning"));

    // session.configure accepts anthropic/* models and supports NullablePatch::Reset.
    hub.handle_request(IpcRequest::SessionConfigure {
        request_id: "cfg-anthro".to_string(),
        session_id: "sess-a".to_string(),
        changes: IpcConfigChanges {
            model: NullablePatch::Set("anthropic/claude-sonnet-4".to_string()),
            provider_options: Some(BTreeMap::from([
                (
                    "apiProtocol".to_string(),
                    serde_json::json!("anthropic-messages"),
                ),
                ("maxTokens".to_string(), serde_json::json!(20_480)),
            ])),
            ..Default::default()
        },
    })
    .await;
    let _ = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::RequestCompleted { request_id } if request_id == "cfg-anthro"
        )
    })
    .await;

    hub.handle_request(IpcRequest::SessionConfigure {
        request_id: "cfg-reset".to_string(),
        session_id: "sess-a".to_string(),
        changes: IpcConfigChanges {
            mode: NullablePatch::Reset,
            thinking_option: NullablePatch::Set("high".to_string()),
            ..Default::default()
        },
    })
    .await;
    let _ = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::RequestCompleted { request_id } if request_id == "cfg-reset"
        )
    })
    .await;

    // Multiplex second session B concurrently on the same RuntimeHub.
    hub.handle_request(IpcRequest::SessionOpen {
        request_id: "oB".to_string(),
        session_id: "sess-b".to_string(),
        config: base_session_config(&cwd),
        persistence: None,
        history: HistoryReplayMode::Skip,
    })
    .await;
    let _ = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::Event {
                session_id,
                payload: SessionEventPayload::SessionReady { .. },
                ..
            } if session_id == "sess-b"
        )
    })
    .await;
    hub.handle_request(IpcRequest::SessionPrompt {
        session_id: "sess-b".to_string(),
        client_message_id: "b1".to_string(),
        input: IpcPromptInput::Message {
            content: vec![IpcContentBlock::Text {
                text: "Hello B".to_string(),
            }],
        },
        clear_pending_permissions: false,
    })
    .await;
    let _ = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::Event {
                session_id,
                payload: SessionEventPayload::TurnState { state, .. },
                ..
            } if session_id == "sess-b" && state == "completed"
        )
    })
    .await;

    // Verify StreamThrottler coalesces rapid deltas inside a 40ms window.
    let mut throttler = StreamThrottler::new(40);
    let t0 = Instant::now();
    assert_eq!(throttler.offer_at("msg1", "a".into(), t0), Some("a".into()));
    assert_eq!(
        throttler.offer_at("msg1", "ab".into(), t0 + Duration::from_millis(10)),
        None
    );
    assert_eq!(
        throttler.offer_at("msg1", "abc".into(), t0 + Duration::from_millis(25)),
        None
    );
    assert_eq!(
        throttler.take_due_at(t0 + Duration::from_millis(45)),
        vec![("msg1".into(), "abc".into())]
    );

    // Verify partition_contiguous_runs batches adjacent ReadOnly calls and isolates Mutating calls.
    let cats = vec![
        ToolCategory::ReadOnly,
        ToolCategory::ReadOnly,
        ToolCategory::Mutating,
        ToolCategory::ReadOnly,
    ];
    let runs = partition_contiguous_runs(&cats, |c| *c);
    assert_eq!(
        runs,
        vec![(true, vec![0, 1]), (false, vec![2]), (true, vec![3])]
    );

    hub.shutdown().await;
}

// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// 7. End-to-end integration with real ResponsesDriver + local bili HTTP mock
// ---------------------------------------------------------------------------

#[tokio::test]
async fn real_responses_driver_end_to_end_via_local_mock() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let captured_paths = Arc::new(Mutex::new(Vec::<String>::new()));
    let captured_bodies = Arc::new(Mutex::new(Vec::<Value>::new()));
    let captured_sessions = Arc::new(Mutex::new(Vec::<String>::new()));
    let paths_c = Arc::clone(&captured_paths);
    let bodies_c = Arc::clone(&captured_bodies);
    let sessions_c = Arc::clone(&captured_sessions);

    tokio::spawn(async move {
        if let Ok((mut socket, _)) = listener.accept().await {
            let mut buf = vec![0u8; 65_536];
            let n = socket.read(&mut buf).await.unwrap_or(0);
            let raw = String::from_utf8_lossy(&buf[..n]).to_string();
            let (head, body) = raw.split_once("\r\n\r\n").unwrap_or((&raw, ""));
            let first = head.lines().next().unwrap_or_default();
            let path = first.split_whitespace().nth(1).unwrap_or_default().to_string();
            let mut cl = 0usize;
            for line in head.lines().skip(1) {
                if let Some((k, v)) = line.split_once(':') {
                    let kl = k.trim().to_ascii_lowercase();
                    if kl == "x-session-id" {
                        sessions_c.lock().unwrap().push(v.trim().to_string());
                    } else if kl == "content-length" {
                        cl = v.trim().parse().unwrap_or(0);
                    }
                }
            }
            let mut body_bytes = body.as_bytes().to_vec();
            while body_bytes.len() < cl {
                let mut more = vec![0u8; 4096];
                let m = socket.read(&mut more).await.unwrap_or(0);
                if m == 0 {
                    break;
                }
                body_bytes.extend_from_slice(&more[..m]);
            }
            paths_c.lock().unwrap().push(path);
            if let Ok(v) = serde_json::from_slice::<Value>(&body_bytes) {
                bodies_c.lock().unwrap().push(v);
            }

            let sse = concat!(
                "data: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\"}}\n\n",
                "data: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg1\",\"delta\":\"Hello from mock\"}\n\n",
                "data: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"message\",\"id\":\"msg1\",\"text\":\"Hello from mock\",\"status\":\"completed\"}}\n\n",
                "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"usage\":{\"input_tokens\":1024,\"input_tokens_details\":{\"cached_tokens\":512},\"output_tokens\":12,\"output_tokens_details\":{\"reasoning_tokens\":0}}}}\n\n"
            );
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse}",
                sse.len()
            );
            let _ = socket.write_all(resp.as_bytes()).await;
        }
    });

    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().join("repo");
    std::fs::create_dir_all(&cwd).unwrap();

    let (tx, mut rx) = mpsc::unbounded_channel();
    let hub = RuntimeHub::new(dir.path().join("transcripts"), tx).unwrap();
    init_hub(&hub, &mut rx).await;

    let mut cfg = base_session_config(&cwd);
    let mut opts = HashMap::new();
    opts.insert("upstreamBaseUrl".to_string(), json!("https://upstream.example"));
    opts.insert("biliProxyUrl".to_string(), json!(format!("http://{addr}")));
    cfg.provider_options = opts.into_iter().collect();

    hub.handle_request(IpcRequest::SessionOpen {
        request_id: "open-e2e".to_string(),
        session_id: "sess-e2e".to_string(),
        config: cfg,
        persistence: None,
        history: HistoryReplayMode::Skip,
    })
    .await;
    let _ = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::Event {
                payload: SessionEventPayload::SessionReady { .. },
                ..
            }
        )
    })
    .await;

    hub.handle_request(IpcRequest::SessionPrompt {
        session_id: "sess-e2e".to_string(),
        client_message_id: "e2e-1".to_string(),
        input: IpcPromptInput::Message {
            content: vec![IpcContentBlock::Text {
                text: "Ping".to_string(),
            }],
        },
        clear_pending_permissions: false,
    })
    .await;
    let events = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::Event {
                payload: SessionEventPayload::TurnState { state, .. },
                ..
            } if state == "completed"
        )
    })
    .await;

    assert!(events.iter().any(|ev| matches!(
        ev,
        IpcOutbound::Event {
            payload: SessionEventPayload::TimelineItem {
                item: IpcTimelineItem::AssistantMessage { text, .. }
            },
            ..
        } if text == "Hello from mock"
    )));
    assert_eq!(
        *captured_paths.lock().unwrap(),
        vec!["/bili/https://upstream.example/v1/responses".to_string()]
    );
    assert_eq!(
        *captured_sessions.lock().unwrap(),
        vec!["sess-e2e".to_string()]
    );
    {
        let bodies = captured_bodies.lock().unwrap();
        let body = &bodies[0];
        assert_eq!(body["store"], false);
        assert_eq!(body["stream"], true);
        assert!(body.get("previous_response_id").is_none());
        assert_eq!(body["prompt_cache_key"], "sess-e2e");
    }

    hub.shutdown().await;
}

// ---------------------------------------------------------------------------
// 8. Active-turn can_stop_runtime veto, cancel, and transcript path confinement
// ---------------------------------------------------------------------------
#[tokio::test]
async fn active_turn_veto_cancel_and_path_traversal_rejection() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().join("repo");
    std::fs::create_dir_all(&cwd).unwrap();

    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let entered_c = Arc::clone(&entered);
    let release_c = Arc::clone(&release);

    let factory = Arc::new(MockDriverFactory::new());
    factory.push_fn(move |_req, cancel| {
        let entered = Arc::clone(&entered_c);
        let release = Arc::clone(&release_c);
        async move {
            entered.notify_waiters();
            tokio::select! {
                biased;
                _ = cancel.cancelled() => Err(LlmError::Canceled),
                _ = release.notified() => Ok(msg_events("m_rel", "Released", default_usage(500, 0, 10))),
            }
        }
        .boxed()
    });

    let (tx, mut rx) = mpsc::unbounded_channel();
    let hub = RuntimeHub::with_options(
        dir.path().join("transcripts"),
        tx,
        RuntimeOverrides::default(),
        factory,
    )
    .unwrap();
    init_hub(&hub, &mut rx).await;

    // Reject path traversal transcriptPath on session.open.
    hub.handle_request(IpcRequest::SessionOpen {
        request_id: "open-evil".to_string(),
        session_id: "sess-evil".to_string(),
        config: base_session_config(&cwd),
        persistence: Some(IpcPersistence {
            version: 1,
            data: IpcPersistenceData {
                session_id: "sess-evil".to_string(),
                transcript_path: Some("../escape.jsonl".to_string()),
            },
        }),
        history: HistoryReplayMode::Skip,
    })
    .await;
    let _ = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::RequestFailed { request_id, .. } if request_id == "open-evil"
        )
    })
    .await;

    // Open valid session and block inside active LLM turn.
    hub.handle_request(IpcRequest::SessionOpen {
        request_id: "open-live".to_string(),
        session_id: "sess-live".to_string(),
        config: base_session_config(&cwd),
        persistence: None,
        history: HistoryReplayMode::Skip,
    })
    .await;
    let _ = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::Event {
                payload: SessionEventPayload::SessionReady { .. },
                ..
            }
        )
    })
    .await;

    hub.handle_request(IpcRequest::SessionPrompt {
        session_id: "sess-live".to_string(),
        client_message_id: "live-1".to_string(),
        input: IpcPromptInput::Message {
            content: vec![IpcContentBlock::Text {
                text: "Hold open".to_string(),
            }],
        },
        clear_pending_permissions: false,
    })
    .await;
    entered.notified().await;

    hub.handle_request(IpcRequest::SessionCanStopRuntime {
        request_id: "csr-active".to_string(),
        session_id: "sess-live".to_string(),
    })
    .await;
    let active_reply = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::CanStopRuntime { request_id, .. } if request_id == "csr-active"
        )
    })
    .await;
    assert!(active_reply.iter().any(|ev| matches!(
        ev,
        IpcOutbound::CanStopRuntime { can_stop: false, .. }
    )));

    // Cancel active turn -> emits turn.state(canceled) and becomes stoppable again.
    hub.handle_request(IpcRequest::SessionCancel {
        request_id: "cancel-live".to_string(),
        session_id: "sess-live".to_string(),
    })
    .await;
    let _ = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::Event {
                payload: SessionEventPayload::TurnState { state, .. },
                ..
            } if state == "canceled"
        )
    })
    .await;

    let handle = hub.session("sess-live").await.unwrap();
    assert!(handle.can_stop_runtime());

    hub.shutdown().await;
}

// ---------------------------------------------------------------------------
// 9. ask_user (kind: "question") + update_plan (todo + plan-mode transition)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn ask_user_and_update_plan_with_plan_mode_transition() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().join("ws");
    std::fs::create_dir_all(&cwd).unwrap();

    let ask_args = json!({
        "title": "Clarify target",
        "questions": [{
            "header": "Target",
            "question": "Which file should be created?",
            "options": [
                { "label": "hello.txt", "description": "Greeting file" },
                { "label": "notes.txt" }
            ]
        }]
    })
    .to_string();

    let plan_update_args = json!({
        "steps": [
            { "title": "Clarify target", "status": "completed" },
            { "title": "Draft plan", "status": "in_progress", "active_form": "Drafting plan" }
        ]
    })
    .to_string();

    let plan_approve_args = json!({
        "summary": "Create hello.txt after approval.",
        "request_approval": true,
        "steps": [
            { "title": "Clarify target", "status": "completed" },
            { "title": "Create hello.txt", "status": "pending" }
        ]
    })
    .to_string();

    let write_args = json!({
        "file_path": "hello.txt",
        "content": "approved implementation\n"
    })
    .to_string();

    let factory = Arc::new(MockDriverFactory::new());
    // Step 1: ask_user in plan mode
    factory.push_events(call_events(
        fn_call_item("fc_ask", "call_ask", "ask_user", &ask_args),
        default_usage(500, 0, 20),
    ));
    // Step 2: update_plan (checklist only) + update_plan (request_approval=true) in plan mode
    factory.push_events(vec![
        LlmStreamEvent::ItemDone(fn_call_item(
            "fc_plan1",
            "call_plan1",
            "update_plan",
            &plan_update_args,
        )),
        LlmStreamEvent::ItemDone(fn_call_item(
            "fc_plan2",
            "call_plan2",
            "update_plan",
            &plan_approve_args,
        )),
        LlmStreamEvent::Completed {
            response_id: "r2".to_string(),
            usage: default_usage(600, 400, 20),
        },
    ]);
    // Step 3: now in auto mode -> write executes without approval prompt
    factory.push_events(call_events(
        fn_call_item("fc_write", "call_write", "write", &write_args),
        default_usage(700, 500, 20),
    ));
    // Step 4: final answer
    factory.push_events(msg_events("m_final", "All done.", default_usage(800, 600, 10)));

    let (tx, mut rx) = mpsc::unbounded_channel();
    let hub = RuntimeHub::with_options(
        dir.path().join("transcripts"),
        tx,
        RuntimeOverrides::default(),
        factory.clone(),
    )
    .unwrap();
    init_hub(&hub, &mut rx).await;

    let mut cfg = base_session_config(&cwd);
    cfg.mode = Some("plan".to_string());
    hub.handle_request(IpcRequest::SessionOpen {
        request_id: "open-plan".to_string(),
        session_id: "sess-plan".to_string(),
        config: cfg,
        persistence: None,
        history: HistoryReplayMode::Skip,
    })
    .await;
    let _ = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::Event {
                payload: SessionEventPayload::SessionReady { .. },
                ..
            }
        )
    })
    .await;

    hub.handle_request(IpcRequest::SessionPrompt {
        session_id: "sess-plan".to_string(),
        client_message_id: "plan-1".to_string(),
        input: IpcPromptInput::Message {
            content: vec![IpcContentBlock::Text {
                text: "Plan and create a file".to_string(),
            }],
        },
        clear_pending_permissions: false,
    })
    .await;

    // 1. Expect native question card (`kind: "question"`)
    let ask_events = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::Event {
                payload: SessionEventPayload::ApprovalRequest { .. },
                ..
            }
        )
    })
    .await;
    let ask_req = ask_events
        .iter()
        .find_map(|ev| match ev {
            IpcOutbound::Event {
                payload: SessionEventPayload::ApprovalRequest { request },
                ..
            } => Some(request.clone()),
            _ => None,
        })
        .expect("question approval request");
    assert_eq!(ask_req.kind, "question");
    assert_eq!(ask_req.name, "ask_user");
    let questions = ask_req.input.as_ref().unwrap()["questions"]
        .as_array()
        .unwrap();
    assert_eq!(questions[0]["header"], "Target");

    hub.handle_request(IpcRequest::ApprovalResolve {
        session_id: "sess-plan".to_string(),
        permission_id: ask_req.id,
        decision: ApprovalDecision::Allow,
        selected_action_id: None,
        updated_input: Some(json!({ "answers": { "Target": "hello.txt" } })),
        message: None,
        interrupt: false,
    })
    .await;

    // 2. Expect Todo timeline item(s) and native plan approval (`kind: "plan"`)
    let plan_events = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::Event {
                payload: SessionEventPayload::ApprovalRequest { .. },
                ..
            }
        )
    })
    .await;
    assert!(plan_events.iter().any(|ev| matches!(
        ev,
        IpcOutbound::Event {
            payload: SessionEventPayload::TimelineItem {
                item: IpcTimelineItem::Todo { id, items, .. }
            },
            ..
        } if id == "rworker-plan" && items.len() == 2
    )));
    let plan_req = plan_events
        .iter()
        .find_map(|ev| match ev {
            IpcOutbound::Event {
                payload: SessionEventPayload::ApprovalRequest { request },
                ..
            } => Some(request.clone()),
            _ => None,
        })
        .expect("plan approval request");
    assert_eq!(plan_req.kind, "plan");
    assert_eq!(plan_req.name, "update_plan");
    assert!(plan_req
        .actions
        .as_ref()
        .unwrap()
        .iter()
        .any(|a| a.id == "implement_auto" && a.intent.as_deref() == Some("implement")));

    // Approve with `implement_auto` -> switches session from `plan` to `auto`!
    hub.handle_request(IpcRequest::ApprovalResolve {
        session_id: "sess-plan".to_string(),
        permission_id: plan_req.id,
        decision: ApprovalDecision::Allow,
        selected_action_id: Some("implement_auto".to_string()),
        updated_input: None,
        message: Some("Go ahead".to_string()),
        interrupt: false,
    })
    .await;

    // 3. Turn finishes cleanly, emits SessionConfig(mode="auto"), and writes hello.txt!
    let finish_events = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::Event {
                payload: SessionEventPayload::TurnState { state, .. },
                ..
            } if state == "completed"
        )
    })
    .await;
    assert!(finish_events.iter().any(|ev| matches!(
        ev,
        IpcOutbound::Event {
            payload: SessionEventPayload::SessionConfig { config },
            ..
        } if config.mode.as_deref() == Some("auto")
    )));
    assert_eq!(
        std::fs::read_to_string(cwd.join("hello.txt")).unwrap(),
        "approved implementation\n"
    );

    // Verify LLM received formatted user answer in step 2 history.
    let reqs = factory.requests();
    assert!(reqs[1].history.iter().any(|e| matches!(
        e,
        TurnEntry::ToolBatchResult { results, .. }
            if results.iter().any(|r| r.content.contains("- Target: hello.txt"))
    )));

    hub.shutdown().await;
}

#[tokio::test]
async fn local_config_context_window_precedence_live_reload_configure_and_replay() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().join("repo");
    std::fs::create_dir_all(&cwd).unwrap();
    let config_path = dir.path().join("config.json");

    let write_config = |kimi_ctx: u64, deepseek_ctx: u64| {
        std::fs::write(
            &config_path,
            serde_json::to_string_pretty(&json!({
                "options": {
                    "models": [
                        {
                            "id": "kimi-k3.1-pro",
                            "label": "Kimi K3.1 Pro",
                            "contextWindowMaxTokens": kimi_ctx
                        },
                        {
                            "id": "deepseek-v4.1-flash",
                            "label": "DeepSeek V4.1 Flash",
                            "contextWindowMaxTokens": deepseek_ctx
                        }
                    ]
                }
            }))
            .unwrap(),
        )
        .unwrap();
    };
    write_config(1_000_000, 512_000);

    let factory = Arc::new(MockDriverFactory::new());
    // Turn 1: upstream reports stale 128_000, configured 1_000_000 must win.
    factory.push_events(msg_events("t1", "turn 1 ok", default_usage(20_000, 10_000, 100)));
    // Turn 2: after live config edit to 2_000_000.
    factory.push_events(msg_events("t2", "turn 2 ok", default_usage(25_000, 20_000, 150)));

    let mut overrides = RuntimeOverrides::default();
    overrides.config_file = Some(config_path.clone());
    let (tx, mut rx) = mpsc::unbounded_channel();
    let hub = RuntimeHub::with_options(
        dir.path().join("transcripts"),
        tx,
        overrides,
        factory,
    )
    .unwrap();
    init_hub(&hub, &mut rx).await;

    // 1. Open with stale Paseo providerOptions.models (256_000 / 128_000) + an extra fallback model.
    let mut cfg = base_session_config(&cwd);
    cfg.model = Some("kimi-k3.1-pro".to_string());
    cfg.provider_options.insert(
        "models".to_string(),
        json!([
            { "id": "kimi-k3.1-pro", "label": "Stale Kimi", "contextWindowMaxTokens": 256_000 },
            { "id": "deepseek-v4.1-flash", "label": "Stale DeepSeek", "contextWindowMaxTokens": 128_000 },
            { "id": "extra-only", "label": "Extra Only", "contextWindowMaxTokens": 64_000 }
        ]),
    );
    hub.handle_request(IpcRequest::SessionOpen {
        request_id: "open-1".to_string(),
        session_id: "sess-ctx".to_string(),
        config: cfg.clone(),
        persistence: None,
        history: HistoryReplayMode::Skip,
    })
    .await;
    let open_events = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::Event {
                payload: SessionEventPayload::SessionReady { .. },
                ..
            }
        )
    })
    .await;
    let open_cfg = open_events
        .iter()
        .find_map(|ev| match ev {
            IpcOutbound::Event {
                payload: SessionEventPayload::SessionConfig { config },
                ..
            } => Some(config),
            _ => None,
        })
        .expect("session.config on open");
    assert_eq!(
        open_cfg
            .models
            .iter()
            .find(|m| m.id == "kimi-k3.1-pro")
            .and_then(|m| m.context_window_max_tokens),
        Some(1_000_000)
    );
    assert_eq!(
        open_cfg
            .models
            .iter()
            .find(|m| m.id == "deepseek-v4.1-flash")
            .and_then(|m| m.context_window_max_tokens),
        Some(512_000)
    );
    assert_eq!(
        open_cfg
            .models
            .iter()
            .find(|m| m.id == "extra-only")
            .and_then(|m| m.context_window_max_tokens),
        Some(64_000)
    );

    // 2. Turn 1 reports configured 1_000_000 despite stale upstream usage (128_000).
    hub.handle_request(IpcRequest::SessionPrompt {
        session_id: "sess-ctx".to_string(),
        client_message_id: "m1".to_string(),
        input: IpcPromptInput::Message {
            content: vec![IpcContentBlock::Text {
                text: "hello".to_string(),
            }],
        },
        clear_pending_permissions: false,
    })
    .await;
    let t1_events = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::Event {
                payload: SessionEventPayload::TurnState { state, .. },
                ..
            } if state == "completed"
        )
    })
    .await;
    let t1_usage = t1_events
        .iter()
        .find_map(|ev| match ev {
            IpcOutbound::Event {
                payload: SessionEventPayload::Usage { usage, .. },
                ..
            } => Some(usage),
            _ => None,
        })
        .expect("turn 1 usage");
    assert_eq!(t1_usage.context_window_max_tokens, Some(1_000_000));

    // 3. Edit config.json on disk while session stays open -> Turn 2 refreshes live!
    write_config(2_000_000, 512_000);
    hub.handle_request(IpcRequest::SessionPrompt {
        session_id: "sess-ctx".to_string(),
        client_message_id: "m2".to_string(),
        input: IpcPromptInput::Message {
            content: vec![IpcContentBlock::Text {
                text: "next".to_string(),
            }],
        },
        clear_pending_permissions: false,
    })
    .await;
    let t2_events = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::Event {
                payload: SessionEventPayload::TurnState { state, .. },
                ..
            } if state == "completed"
        )
    })
    .await;
    assert!(t2_events.iter().any(|ev| matches!(
        ev,
        IpcOutbound::Event {
            payload: SessionEventPayload::SessionConfig { config },
            ..
        } if config
            .models
            .iter()
            .find(|m| m.id == "kimi-k3.1-pro")
            .and_then(|m| m.context_window_max_tokens)
            == Some(2_000_000)
    )));
    let t2_usage = t2_events
        .iter()
        .find_map(|ev| match ev {
            IpcOutbound::Event {
                payload: SessionEventPayload::Usage { usage, .. },
                ..
            } => Some(usage),
            _ => None,
        })
        .expect("turn 2 usage");
    assert_eq!(t2_usage.context_window_max_tokens, Some(2_000_000));

    // 4. Switching model via session.configure immediately emits Usage with new model's window.
    hub.handle_request(IpcRequest::SessionConfigure {
        request_id: "cfg-1".to_string(),
        session_id: "sess-ctx".to_string(),
        changes: IpcConfigChanges {
            model: NullablePatch::Set("deepseek-v4.1-flash".to_string()),
            mode: NullablePatch::Unchanged,
            thinking_option: NullablePatch::Unchanged,
            provider_options: None,
        },
    })
    .await;
    let cfg_events = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::RequestCompleted { request_id } if request_id == "cfg-1"
        )
    })
    .await;
    assert!(cfg_events.iter().any(|ev| matches!(
        ev,
        IpcOutbound::Event {
            payload: SessionEventPayload::Usage { usage, .. },
            ..
        } if usage.context_window_max_tokens == Some(512_000)
    )));

    // 5. Close, update config.json to 768_000, reopen with Replay -> replayed Usage has 768_000.
    hub.handle_request(IpcRequest::SessionClose {
        request_id: "close-1".to_string(),
        session_id: "sess-ctx".to_string(),
    })
    .await;
    let _ = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::RequestCompleted { request_id } if request_id == "close-1"
        )
    })
    .await;

    write_config(2_000_000, 768_000);
    cfg.model = Some("deepseek-v4.1-flash".to_string());
    hub.handle_request(IpcRequest::SessionOpen {
        request_id: "open-2".to_string(),
        session_id: "sess-ctx".to_string(),
        config: cfg,
        persistence: None,
        history: HistoryReplayMode::Replay,
    })
    .await;
    let replay_events = recv_until(&mut rx, |ev| {
        matches!(
            ev,
            IpcOutbound::Event {
                payload: SessionEventPayload::SessionReady { .. },
                ..
            }
        )
    })
    .await;
    assert!(replay_events.iter().any(|ev| matches!(
        ev,
        IpcOutbound::Event {
            payload: SessionEventPayload::Usage { usage, .. },
            ..
        } if usage.context_window_max_tokens == Some(768_000)
            && usage.total_context_tokens == 25_000
    )));

    hub.shutdown().await;
}
