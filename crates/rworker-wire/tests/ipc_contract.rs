//! Integration tests for IPC wire contract, three-state patches, and endpoint resolution.

use std::collections::BTreeMap;

use rworker_wire::*;
use serde_json::{json, Value};

fn sample_config() -> IpcSessionConfig {
    IpcSessionConfig {
        cwd: "/repo".to_string(),
        env: BTreeMap::new(),
        system_prompt: None,
        append_system_prompt: None,
        mcp_servers: BTreeMap::new(),
        tool_policy: None,
        model: None,
        mode: None,
        thinking_option: None,
        provider_options: BTreeMap::new(),
        title: None,
        persist: true,
    }
}

fn tool_call_item(status: IpcToolCallStatus, error: Option<Value>) -> IpcTimelineItem {
    IpcTimelineItem::ToolCall {
        id: "tc1".to_string(),
        revert_token: None,
        call_id: "call_1".to_string(),
        name: "read".to_string(),
        mcp: None,
        detail: IpcToolCallDetail::Read {
            file_path: "src/lib.rs".to_string(),
            content: None,
            offset: Some(1),
            limit: Some(20),
        },
        metadata: None,
        status,
        error,
    }
}

#[test]
fn tool_call_serializes_error_null_for_non_failed_and_value_for_failed() {
    for (status, wire_status) in [
        (IpcToolCallStatus::Running, "running"),
        (IpcToolCallStatus::Completed, "completed"),
        (IpcToolCallStatus::Canceled, "canceled"),
    ] {
        let item = tool_call_item(status, None);
        let encoded = serde_json::to_string(&item).expect("serialize tool_call");
        assert!(
            encoded.contains(r#""error":null"#),
            "non-failed status {wire_status} must emit error:null, got {encoded}"
        );
        let value = serde_json::to_value(&item).expect("to_value");
        assert_eq!(value["type"], "tool_call");
        assert_eq!(value["status"], wire_status);
        assert_eq!(value["callId"], "call_1");
        assert_eq!(value["detail"]["type"], "read");
        assert_eq!(value["detail"]["filePath"], "src/lib.rs");
        assert_eq!(value["detail"]["offset"], 1);
        assert_eq!(value["detail"]["limit"], 20);
        assert_eq!(value.get("error"), Some(&Value::Null));
        assert_eq!(value.get("revertToken"), None);

        // Round-trip from JSON keeps error None and re-emits null.
        let decoded: IpcTimelineItem = serde_json::from_value(value).expect("deserialize");
        assert_eq!(decoded, item);
    }

    // Omitted error field on input defaults to None and still serializes null.
    let mut without_error = serde_json::to_value(tool_call_item(
        IpcToolCallStatus::Running,
        None,
    ))
    .unwrap();
    without_error.as_object_mut().unwrap().remove("error");
    let decoded: IpcTimelineItem = serde_json::from_value(without_error).expect("default error");
    let reencoded = serde_json::to_string(&decoded).unwrap();
    assert!(reencoded.contains(r#""error":null"#));

    let failed_error = json!({"code": "E_IO", "message": "disk full"});
    let failed = tool_call_item(IpcToolCallStatus::Failed, Some(failed_error.clone()));
    let encoded = serde_json::to_string(&failed).expect("serialize failed");
    assert!(encoded.contains(r#""error":{"code":"E_IO","message":"disk full"}"#));
    let value = serde_json::to_value(&failed).unwrap();
    assert_eq!(value["status"], "failed");
    assert_eq!(value["error"], failed_error);
    let roundtrip: IpcTimelineItem = serde_json::from_value(value).unwrap();
    assert_eq!(roundtrip, failed);
}

#[test]
fn history_replay_and_approval_enums_use_snake_case_wire_tags() {
    assert_eq!(serde_json::to_string(&HistoryReplayMode::Replay).unwrap(), "\"replay\"");
    assert_eq!(serde_json::to_string(&HistoryReplayMode::Skip).unwrap(), "\"skip\"");
    assert_eq!(serde_json::to_string(&ApprovalDecision::Allow).unwrap(), "\"allow\"");
    assert_eq!(serde_json::to_string(&ApprovalDecision::Deny).unwrap(), "\"deny\"");
    assert_eq!(serde_json::to_string(&IpcToolCallStatus::Running).unwrap(), "\"running\"");
    assert_eq!(serde_json::to_string(&IpcToolCallStatus::Completed).unwrap(), "\"completed\"");
    assert_eq!(serde_json::to_string(&IpcToolCallStatus::Failed).unwrap(), "\"failed\"");
    assert_eq!(serde_json::to_string(&IpcToolCallStatus::Canceled).unwrap(), "\"canceled\"");

    assert_eq!(
        serde_json::from_str::<HistoryReplayMode>("\"replay\"").unwrap(),
        HistoryReplayMode::Replay
    );
    assert_eq!(
        serde_json::from_str::<HistoryReplayMode>("\"skip\"").unwrap(),
        HistoryReplayMode::Skip
    );
    assert_eq!(
        serde_json::from_str::<ApprovalDecision>("\"allow\"").unwrap(),
        ApprovalDecision::Allow
    );
    assert_eq!(
        serde_json::from_str::<ApprovalDecision>("\"deny\"").unwrap(),
        ApprovalDecision::Deny
    );
}

#[test]
fn ipc_requests_use_dotted_tags_and_camel_case_fields() {
    let requests = vec![
        (
            IpcRequest::Initialize {
                request_id: "r1".to_string(),
                protocol_version: 1,
                capabilities: vec!["streaming".to_string()],
                defaults: None,
            },
            "initialize",
        ),
        (
            IpcRequest::Catalog {
                request_id: "r2".to_string(),
                cwd: Some("/repo".to_string()),
            },
            "catalog",
        ),
        (
            IpcRequest::SessionsList {
                request_id: "r3".to_string(),
                query: None,
                cwd: None,
                limit: Some(10),
            },
            "sessions.list",
        ),
        (
            IpcRequest::SessionOpen {
                request_id: "r4".to_string(),
                session_id: "sess-1".to_string(),
                config: sample_config(),
                persistence: None,
                history: HistoryReplayMode::Replay,
            },
            "session.open",
        ),
        (
            IpcRequest::SessionClose {
                request_id: "r5".to_string(),
                session_id: "sess-1".to_string(),
            },
            "session.close",
        ),
        (
            IpcRequest::SessionPrompt {
                session_id: "sess-1".to_string(),
                client_message_id: "cm1".to_string(),
                input: IpcPromptInput::Message {
                    content: vec![
                        IpcContentBlock::Text {
                            text: "hi".to_string(),
                        },
                        IpcContentBlock::Image {
                            data: "AAAA".to_string(),
                            mime_type: "image/png".to_string(),
                        },
                    ],
                },
                clear_pending_permissions: true,
            },
            "session.prompt",
        ),
        (
            IpcRequest::SessionSteer {
                session_id: "sess-1".to_string(),
                client_message_id: "cm2".to_string(),
                content: vec![IpcContentBlock::Text {
                    text: "steer".to_string(),
                }],
            },
            "session.steer",
        ),
        (
            IpcRequest::SessionCancel {
                request_id: "r6".to_string(),
                session_id: "sess-1".to_string(),
            },
            "session.cancel",
        ),
        (
            IpcRequest::SessionCanStopRuntime {
                request_id: "r7".to_string(),
                session_id: "sess-1".to_string(),
            },
            "session.can_stop_runtime",
        ),
        (
            IpcRequest::SessionConfigure {
                request_id: "r8".to_string(),
                session_id: "sess-1".to_string(),
                changes: IpcConfigChanges {
                    model: NullablePatch::Set("m".to_string()),
                    mode: NullablePatch::Reset,
                    thinking_option: NullablePatch::Unchanged,
                    provider_options: Some(BTreeMap::from([("apiKey".to_string(), json!("k"))])),
                },
            },
            "session.configure",
        ),
        (
            IpcRequest::ApprovalResolve {
                session_id: "sess-1".to_string(),
                permission_id: "perm-1".to_string(),
                decision: ApprovalDecision::Allow,
                selected_action_id: Some("allow_once".to_string()),
                updated_input: None,
                message: None,
                interrupt: true,
            },
            "approval.resolve",
        ),
        (
            IpcRequest::RequestCancel {
                request_id: "r9".to_string(),
            },
            "request.cancel",
        ),
        (
            IpcRequest::Shutdown { request_id: None },
            "shutdown",
        ),
    ];

    for (request, expected_tag) in requests {
        let value = serde_json::to_value(&request).expect("serialize request");
        assert_eq!(value["type"], expected_tag);
        if expected_tag != "shutdown" {
            assert!(
                value.get("requestId").is_some() || value.get("sessionId").is_some(),
                "camelCase identity field missing for {expected_tag}: {value}"
            );
        }
        assert!(value.get("request_id").is_none(), "snake_case leak for {expected_tag}");
        assert!(value.get("session_id").is_none(), "snake_case leak for {expected_tag}");
        assert!(value.get("client_message_id").is_none(), "snake_case leak for {expected_tag}");
        assert!(value.get("clear_pending_permissions").is_none(), "snake_case leak for {expected_tag}");
        assert!(value.get("selected_action_id").is_none(), "snake_case leak for {expected_tag}");
        assert!(value.get("protocol_version").is_none(), "snake_case leak for {expected_tag}");
        let decoded: IpcRequest = serde_json::from_value(value).expect("deserialize request");
        assert_eq!(decoded, request, "round-trip mismatch for {expected_tag}");
    }

    // Focused field-level checks.
    let open = serde_json::to_value(IpcRequest::SessionOpen {
        request_id: "r4".to_string(),
        session_id: "sess-1".to_string(),
        config: sample_config(),
        persistence: None,
        history: HistoryReplayMode::Skip,
    })
    .unwrap();
    assert_eq!(open["history"], "skip");
    assert_eq!(open["config"]["cwd"], "/repo");
    assert_eq!(open["config"]["persist"], true);
    assert_eq!(open["config"]["mcpServers"], json!({}));

    let prompt = serde_json::to_value(IpcRequest::SessionPrompt {
        session_id: "sess-1".to_string(),
        client_message_id: "cm1".to_string(),
        input: IpcPromptInput::Command {
            name: "compact".to_string(),
            arguments: "now".to_string(),
        },
        clear_pending_permissions: false,
    })
    .unwrap();
    assert_eq!(prompt["clientMessageId"], "cm1");
    assert_eq!(prompt["clearPendingPermissions"], false);
    assert_eq!(prompt["input"]["type"], "command");
    assert_eq!(prompt["input"]["name"], "compact");
    assert_eq!(prompt["input"]["arguments"], "now");

    // Minimal session.open payload picks up serde defaults (persist = true).
    let minimal: IpcRequest = serde_json::from_str(
        r#"{"type":"session.open","requestId":"r1","sessionId":"s1","config":{"cwd":"/repo"},"history":"replay"}"#,
    )
    .unwrap();
    let IpcRequest::SessionOpen {
        history, config, ..
    } = &minimal
    else {
        panic!("expected session.open");
    };
    assert_eq!(*history, HistoryReplayMode::Replay);
    assert!(config.persist);
    assert_eq!(config.cwd, "/repo");

    // Approval deny and command input use snake_case enum values.
    let deny = serde_json::to_value(IpcRequest::ApprovalResolve {
        session_id: "s1".to_string(),
        permission_id: "p1".to_string(),
        decision: ApprovalDecision::Deny,
        selected_action_id: None,
        updated_input: None,
        message: Some("no".to_string()),
        interrupt: false,
    })
    .unwrap();
    assert_eq!(deny["decision"], "deny");
    assert_eq!(deny["message"], "no");
    assert_eq!(deny["interrupt"], false);
    assert!(deny.get("selectedActionId").is_none());
}

#[test]
fn nullable_patch_distinguishes_omitted_null_and_value() {
    // Omitted fields deserialize as Unchanged and are skipped when re-serialized.
    let empty: IpcConfigChanges = serde_json::from_str("{}").expect("empty changes");
    assert_eq!(empty.model, NullablePatch::Unchanged);
    assert_eq!(empty.mode, NullablePatch::Unchanged);
    assert_eq!(empty.thinking_option, NullablePatch::Unchanged);
    assert_eq!(empty.provider_options, None);
    assert_eq!(serde_json::to_string(&empty).unwrap(), "{}");

    // Explicit null -> Reset, explicit value -> Set.
    let changes: IpcConfigChanges = serde_json::from_str(
        r#"{"model":null,"mode":"auto","thinkingOption":null,"providerOptions":{"upstreamBaseUrl":null,"apiKey":"sk-test"}}"#,
    )
    .expect("parse changes");
    assert_eq!(changes.model, NullablePatch::Reset);
    assert_eq!(changes.mode, NullablePatch::Set("auto".to_string()));
    assert_eq!(changes.thinking_option, NullablePatch::Reset);
    let provider = changes.provider_options.as_ref().expect("providerOptions");
    assert_eq!(provider.get("upstreamBaseUrl"), Some(&Value::Null));
    assert_eq!(provider.get("apiKey"), Some(&json!("sk-test")));

    let encoded = serde_json::to_value(&changes).expect("serialize changes");
    assert_eq!(
        encoded,
        json!({
            "model": null,
            "mode": "auto",
            "thinkingOption": null,
            "providerOptions": {"apiKey": "sk-test", "upstreamBaseUrl": null}
        })
    );
    let text = serde_json::to_string(&changes).unwrap();
    assert!(text.contains(r#""model":null"#));
    assert!(text.contains(r#""thinkingOption":null"#));
    assert!(text.contains(r#""providerOptions":"#));

    // Round-trip preserves three states.
    let decoded: IpcConfigChanges = serde_json::from_str(&text).unwrap();
    assert_eq!(decoded, changes);

    // Direct patch semantics.
    let unchanged: NullablePatch<String> = NullablePatch::default();
    assert!(unchanged.is_unchanged());
    assert_eq!(
        serde_json::from_str::<NullablePatch<String>>("null").unwrap(),
        NullablePatch::Reset
    );
    assert_eq!(
        serde_json::from_str::<NullablePatch<String>>("\"x\"").unwrap(),
        NullablePatch::Set("x".to_string())
    );
    assert_eq!(
        serde_json::to_string(&NullablePatch::Set("x".to_string())).unwrap(),
        "\"x\""
    );
    assert_eq!(
        serde_json::to_string(&NullablePatch::<String>::Reset).unwrap(),
        "null"
    );

    // session.configure with an omitted field emits only changed keys.
    let configure = serde_json::to_value(IpcRequest::SessionConfigure {
        request_id: "r1".to_string(),
        session_id: "s1".to_string(),
        changes: IpcConfigChanges {
            model: NullablePatch::Unchanged,
            mode: NullablePatch::Reset,
            thinking_option: NullablePatch::Set("high".to_string()),
            provider_options: None,
        },
    })
    .unwrap();
    assert_eq!(configure["type"], "session.configure");
    assert_eq!(configure["changes"], json!({"mode": null, "thinkingOption": "high"}));
}

#[test]
fn ipc_outbound_and_event_payloads_use_dotted_tags() {
    let outbound_cases = [
        (
            r#"{"type":"session.can_stop_runtime","requestId":"r9","sessionId":"s1","canStop":false}"#,
            "session.can_stop_runtime",
        ),
        (
            r#"{"type":"request.completed","requestId":"r2"}"#,
            "request.completed",
        ),
        (
            r#"{"type":"request.failed","requestId":"r3","error":{"message":"bad","code":"E_BAD"}}"#,
            "request.failed",
        ),
    ];
    for (raw, expected_tag) in outbound_cases {
        let decoded: IpcOutbound = serde_json::from_str(raw).expect("parse outbound");
        let value = serde_json::to_value(&decoded).unwrap();
        assert_eq!(value["type"], expected_tag);
        assert_eq!(serde_json::to_string(&decoded).unwrap(), raw);
    }
    assert_eq!(
        serde_json::from_str::<IpcOutbound>(
            r#"{"type":"session.can_stop_runtime","requestId":"r9","sessionId":"s1","canStop":false}"#
        )
        .unwrap(),
        IpcOutbound::CanStopRuntime {
            request_id: "r9".to_string(),
            session_id: "s1".to_string(),
            can_stop: false,
        }
    );

    let events = [
        (
            r#"{"type":"event","sessionId":"s1","seq":1,"timestamp":"2026-01-01T00:00:00Z","payload":{"kind":"session.opened","requestId":"r1","capabilities":["streaming"],"restoration":"fresh","cwd":"/repo"}}"#,
            "session.opened",
        ),
        (
            r#"{"type":"event","sessionId":"s1","seq":2,"timestamp":"2026-01-01T00:00:01Z","payload":{"kind":"session.config","config":{"model":"m","mode":"ask","thinkingOption":"high","models":[],"modes":[],"thinkingOptions":[]}}}"#,
            "session.config",
        ),
        (
            r#"{"type":"event","sessionId":"s1","seq":3,"timestamp":"t","payload":{"kind":"session.commands","commands":[{"name":"compact","description":"Compact"}]}}"#,
            "session.commands",
        ),
        (
            r#"{"type":"event","sessionId":"s1","seq":4,"timestamp":"t","payload":{"kind":"session.ready","requestId":"r1"}}"#,
            "session.ready",
        ),
        (
            r#"{"type":"event","sessionId":"s1","seq":5,"timestamp":"t","payload":{"kind":"session.persistence","persistence":{"version":1,"data":{"sessionId":"s1"}}}}"#,
            "session.persistence",
        ),
        (
            r#"{"type":"event","sessionId":"s1","seq":6,"timestamp":"t","payload":{"kind":"session.closed"}}"#,
            "session.closed",
        ),
        (
            r#"{"type":"event","sessionId":"s1","seq":7,"timestamp":"t","payload":{"kind":"session.runtime_failed","error":{"message":"boom"}}}"#,
            "session.runtime_failed",
        ),
        (
            r#"{"type":"event","sessionId":"s1","seq":8,"timestamp":"t","payload":{"kind":"prompt.result","clientMessageId":"cm1","result":{"type":"turn","turnId":"t1"}}}"#,
            "prompt.result",
        ),
        (
            r#"{"type":"event","sessionId":"s1","seq":9,"timestamp":"t","payload":{"kind":"turn.state","turnId":"t1","state":"running"}}"#,
            "turn.state",
        ),
        (
            r#"{"type":"event","sessionId":"s1","seq":10,"timestamp":"t","payload":{"kind":"usage","turnId":"t1","usage":{"inputTokens":1,"cachedInputTokens":0,"outputTokens":2,"reasoningTokens":0,"totalContextTokens":1}}}"#,
            "usage",
        ),
        (
            r#"{"type":"event","sessionId":"s1","seq":11,"timestamp":"t","payload":{"kind":"metrics","metrics":[{"label":"turns","value":"1"}]}}"#,
            "metrics",
        ),
        (
            r#"{"type":"event","sessionId":"s1","seq":12,"timestamp":"t","payload":{"kind":"notice","notice":{"id":"n1","severity":"info","title":"hello"}}}"#,
            "notice",
        ),
        (
            r#"{"type":"event","sessionId":"s1","seq":13,"timestamp":"t","payload":{"kind":"approval.request","request":{"id":"p1","name":"bash","kind":"shell"}}}"#,
            "approval.request",
        ),
        (
            r#"{"type":"event","sessionId":"s1","seq":14,"timestamp":"t","payload":{"kind":"approval.resolved","permissionId":"p1"}}"#,
            "approval.resolved",
        ),
        (
            r#"{"type":"event","sessionId":"s1","seq":15,"timestamp":"t","payload":{"kind":"timeline.item","item":{"type":"tool_call","id":"tc","callId":"c1","name":"read","detail":{"type":"read","filePath":"a.rs"},"status":"running","error":null}}}"#,
            "timeline.item",
        ),
    ];
    for (raw, expected_kind) in events {
        let decoded: IpcOutbound = serde_json::from_str(raw).expect("parse event");
        let value = serde_json::to_value(&decoded).unwrap();
        assert_eq!(value["type"], "event");
        assert_eq!(value["sessionId"], "s1");
        assert_eq!(value["payload"]["kind"], expected_kind);
        assert_eq!(
            serde_json::to_string(&decoded).unwrap(),
            raw,
            "event payload round-trip mismatch for {expected_kind}"
        );
        let again: IpcOutbound = serde_json::from_str(&serde_json::to_string(&decoded).unwrap()).unwrap();
        assert_eq!(again, decoded);
    }

    // Nested timeline.item tool_call keeps "error":null through Event serialization.
    let event: IpcOutbound = serde_json::from_str(
        r#"{"type":"event","sessionId":"s1","seq":15,"timestamp":"t","payload":{"kind":"timeline.item","item":{"type":"tool_call","id":"tc","callId":"c1","name":"read","detail":{"type":"read","filePath":"a.rs"},"status":"canceled","error":null}}}"#,
    )
    .unwrap();
    let IpcOutbound::Event {
        payload: SessionEventPayload::TimelineItem { item },
        ..
    } = &event
    else {
        panic!("expected timeline.item");
    };
    assert_eq!(
        *item,
        IpcTimelineItem::ToolCall {
            id: "tc".to_string(),
            revert_token: None,
            call_id: "c1".to_string(),
            name: "read".to_string(),
            mcp: None,
            detail: IpcToolCallDetail::Read {
                file_path: "a.rs".to_string(),
                content: None,
                offset: None,
                limit: None,
                // Read struct fields set below.
            },
            metadata: None,
            status: IpcToolCallStatus::Canceled,
            error: None,
        }
    );
    assert!(serde_json::to_string(&event).unwrap().contains(r#""error":null"#));
}

#[test]
fn responses_endpoint_bili_rewrite_and_double_bili_guard() {
    assert_eq!(
        resolve_responses_endpoint(DEFAULT_UPSTREAM_BASE_URL, None).unwrap(),
        "https://llmgw.byr.ink/v1/responses"
    );
    // Trailing slashes and /v1 or /v1/responses suffixes normalize to the same endpoint.
    for upstream in [
        "https://llmgw.byr.ink/",
        "https://llmgw.byr.ink/v1",
        "https://llmgw.byr.ink/v1/",
        "https://llmgw.byr.ink/v1/responses",
        "https://llmgw.byr.ink/v1/responses/",
        "  https://llmgw.byr.ink/v1/responses  ",
    ] {
        assert_eq!(
            resolve_responses_endpoint(upstream, None).unwrap(),
            "https://llmgw.byr.ink/v1/responses",
            "upstream {upstream}"
        );
    }

    // Default bili rewrite wraps the upstream into the local proxy path.
    assert_eq!(
        resolve_responses_endpoint(DEFAULT_UPSTREAM_BASE_URL, Some(DEFAULT_BILI_PROXY_URL)).unwrap(),
        "http://127.0.0.1:8787/bili/https://llmgw.byr.ink/v1/responses"
    );
    assert_eq!(
        resolve_responses_endpoint(
            "https://llmgw.byr.ink/v1",
            Some("http://127.0.0.1:8787/")
        )
        .unwrap(),
        "http://127.0.0.1:8787/bili/https://llmgw.byr.ink/v1/responses"
    );
    // bili value ending in /bili must not double the prefix.
    assert_eq!(
        resolve_responses_endpoint(
            "https://llmgw.byr.ink/v1/responses",
            Some("http://127.0.0.1:8787/bili")
        )
        .unwrap(),
        "http://127.0.0.1:8787/bili/https://llmgw.byr.ink/v1/responses"
    );
    assert_eq!(
        resolve_responses_endpoint(
            "https://llmgw.byr.ink",
            Some("http://127.0.0.1:8787/bili/")
        )
        .unwrap(),
        "http://127.0.0.1:8787/bili/https://llmgw.byr.ink/v1/responses"
    );

    // Already-wrapped upstream must never receive a second /bili/ segment.
    let wrapped = "http://127.0.0.1:8787/bili/https://llmgw.byr.ink/v1/responses";
    for bili in [
        Some("http://127.0.0.1:8787"),
        Some("http://127.0.0.1:8787/bili"),
        Some("http://127.0.0.1:8787/bili/"),
    ] {
        let endpoint = resolve_responses_endpoint(wrapped, bili).unwrap();
        assert_eq!(endpoint, wrapped);
        assert_eq!(endpoint.matches("/bili/").count(), 1);
    }
    let wrapped_v1 = "http://127.0.0.1:8787/bili/https://llmgw.byr.ink/v1";
    assert_eq!(
        resolve_responses_endpoint(wrapped_v1, Some("http://127.0.0.1:8787")).unwrap(),
        wrapped
    );
    // Empty / whitespace bili disables rewrites.
    for bili in [None, Some(""), Some("   ")] {
        assert_eq!(
            resolve_responses_endpoint("https://llmgw.byr.ink", bili).unwrap(),
            "https://llmgw.byr.ink/v1/responses"
        );
    }

    // Loopback detection for rewritten and direct endpoints.
    assert!(is_loopback_url(wrapped));
    assert!(is_loopback_url("http://127.0.0.1:8787/bili/https://llmgw.byr.ink/v1/responses"));
    assert!(is_loopback_url("http://127.255.0.1:9/x"));
    assert!(is_loopback_url("https://localhost:8443/v1/responses"));
    assert!(is_loopback_url("http://LOCALHOST/x"));
    assert!(is_loopback_url("http://[::1]:8787/bili/x"));
    assert!(!is_loopback_url("https://llmgw.byr.ink/v1/responses"));
    assert!(!is_loopback_url("https://127.0.0.1.example.com/x"));
    assert!(!is_loopback_url("ftp://127.0.0.1/x"));
    assert!(!is_loopback_url(""));

    // Invalid URLs are rejected.
    assert!(resolve_responses_endpoint("", None).is_err());
    assert!(resolve_responses_endpoint("ftp://example.com", None).is_err());
    assert!(resolve_responses_endpoint("https://llmgw.byr.ink", Some("not a url")).is_err());
    assert!(resolve_responses_endpoint("https://llmgw.byr.ink", Some("ftp://127.0.0.1:1")).is_err());
}

#[test]
fn chat_completions_endpoint_normalizes_bili_and_rejects_protocol_mismatch() {
    for upstream in [
        "https://api.openai.com",
        "https://api.openai.com/v1",
        "https://api.openai.com/v1/chat/completions",
        "https://api.openai.com/v1/chat/completions/",
    ] {
        assert_eq!(
            resolve_chat_completions_endpoint(upstream, None).unwrap(),
            "https://api.openai.com/v1/chat/completions",
            "upstream {upstream}"
        );
        assert_eq!(
            resolve_api_endpoint(upstream, None, rworker_wire::ApiProtocol::ChatCompletions)
                .unwrap(),
            "https://api.openai.com/v1/chat/completions"
        );
    }
    assert_eq!(
        resolve_chat_completions_endpoint(
            "https://api.openai.com/v1",
            Some("http://127.0.0.1:8787/bili/")
        )
        .unwrap(),
        "http://127.0.0.1:8787/bili/https://api.openai.com/v1/chat/completions"
    );
    let wrapped = "http://127.0.0.1:8787/bili/https://api.openai.com/v1/chat/completions";
    assert_eq!(
        resolve_chat_completions_endpoint(wrapped, Some("http://127.0.0.1:8787")).unwrap(),
        wrapped
    );
    assert!(resolve_responses_endpoint("https://api.openai.com/v1/chat/completions", None).is_err());
    assert!(resolve_chat_completions_endpoint("https://llmgw.byr.ink/v1/responses", None).is_err());
    assert!("not-a-protocol".parse::<rworker_wire::ApiProtocol>().is_err());
    assert_eq!(
        "chat_completions".parse::<rworker_wire::ApiProtocol>().unwrap(),
        rworker_wire::ApiProtocol::ChatCompletions
    );
}

#[test]
fn anthropic_messages_endpoint_aliases_suffix_mismatch_and_bili_rewrite() {
    // Protocol spelling and endpoint path.
    let anthropic = rworker_wire::ApiProtocol::AnthropicMessages;
    assert_eq!(anthropic.as_str(), "anthropic-messages");
    assert_eq!(anthropic.endpoint_path(), "/v1/messages");
    for alias in [
        "anthropic-messages",
        "ANTHROPIC_MESSAGES",
        "  anthropic  ",
        "messages",
        "anthropic_messages",
    ] {
        assert_eq!(
            alias.parse::<rworker_wire::ApiProtocol>().unwrap(),
            anthropic,
            "alias {alias}"
        );
    }
    assert_eq!(
        "messages".parse::<rworker_wire::ApiProtocol>().unwrap().as_str(),
        "anthropic-messages"
    );
    assert_eq!(
        "not-a-protocol"
            .parse::<rworker_wire::ApiProtocol>()
            .unwrap_err(),
        "unsupported API protocol 'not-a-protocol': expected responses, chat-completions, or anthropic-messages"
    );
    assert_eq!(
        "  bogus  "
            .parse::<rworker_wire::ApiProtocol>()
            .unwrap_err(),
        "unsupported API protocol 'bogus': expected responses, chat-completions, or anthropic-messages"
    );

    // Endpoint resolution normalizes /v1 and /v1/messages suffixes.
    assert_eq!(
        resolve_anthropic_messages_endpoint(DEFAULT_UPSTREAM_BASE_URL, None).unwrap(),
        "https://llmgw.byr.ink/v1/messages"
    );
    for upstream in [
        "https://api.anthropic.com",
        "https://api.anthropic.com/",
        "https://api.anthropic.com/v1",
        "https://api.anthropic.com/v1/",
        "https://api.anthropic.com/v1/messages",
        "https://api.anthropic.com/v1/messages/",
        "  https://api.anthropic.com/v1/messages  ",
    ] {
        assert_eq!(
            resolve_anthropic_messages_endpoint(upstream, None).unwrap(),
            "https://api.anthropic.com/v1/messages",
            "upstream {upstream}"
        );
        assert_eq!(
            resolve_api_endpoint(upstream, None, anthropic).unwrap(),
            "https://api.anthropic.com/v1/messages"
        );
    }

    // All three protocol endpoint suffixes are mutually exclusive.
    let resolve_responses: fn(&str, Option<&str>) -> Result<String, WireError> =
        resolve_responses_endpoint;
    let resolve_chat: fn(&str, Option<&str>) -> Result<String, WireError> =
        resolve_chat_completions_endpoint;
    let resolve_anthropic: fn(&str, Option<&str>) -> Result<String, WireError> =
        resolve_anthropic_messages_endpoint;
    let cases = [
        (
            resolve_responses,
            "https://example.com/v1/chat/completions",
            "upstream ends with /v1/chat/completions, which is incompatible with apiProtocol 'responses'",
        ),
        (
            resolve_responses,
            "https://example.com/v1/messages",
            "upstream ends with /v1/messages, which is incompatible with apiProtocol 'responses'",
        ),
        (
            resolve_chat,
            "https://example.com/v1/responses",
            "upstream ends with /v1/responses, which is incompatible with apiProtocol 'chat-completions'",
        ),
        (
            resolve_chat,
            "https://example.com/v1/messages",
            "upstream ends with /v1/messages, which is incompatible with apiProtocol 'chat-completions'",
        ),
        (
            resolve_anthropic,
            "https://example.com/v1/responses",
            "upstream ends with /v1/responses, which is incompatible with apiProtocol 'anthropic-messages'",
        ),
        (
            resolve_anthropic,
            "https://example.com/v1/chat/completions",
            "upstream ends with /v1/chat/completions, which is incompatible with apiProtocol 'anthropic-messages'",
        ),
    ];
    for (resolve, upstream, expected) in cases {
        let err = resolve(upstream, None).unwrap_err();
        assert_eq!(err.to_string(), format!("invalid url: {expected}"));
    }

    // bili rewrite and double-/bili/ guard.
    assert_eq!(
        resolve_anthropic_messages_endpoint(
            DEFAULT_UPSTREAM_BASE_URL,
            Some(DEFAULT_BILI_PROXY_URL)
        )
        .unwrap(),
        "http://127.0.0.1:8787/bili/https://llmgw.byr.ink/v1/messages"
    );
    assert_eq!(
        resolve_anthropic_messages_endpoint(
            "https://api.anthropic.com/v1",
            Some("http://127.0.0.1:8787/bili/")
        )
        .unwrap(),
        "http://127.0.0.1:8787/bili/https://api.anthropic.com/v1/messages"
    );
    assert_eq!(
        resolve_anthropic_messages_endpoint(
            "https://api.anthropic.com/v1/messages",
            Some("http://127.0.0.1:8787/bili")
        )
        .unwrap(),
        "http://127.0.0.1:8787/bili/https://api.anthropic.com/v1/messages"
    );
    let wrapped =
        "http://127.0.0.1:8787/bili/https://api.anthropic.com/v1/messages";
    for bili in [
        Some("http://127.0.0.1:8787"),
        Some("http://127.0.0.1:8787/bili"),
        Some("http://127.0.0.1:8787/bili/"),
    ] {
        let endpoint = resolve_anthropic_messages_endpoint(wrapped, bili).unwrap();
        assert_eq!(endpoint, wrapped);
        assert_eq!(endpoint.matches("/bili/").count(), 1);
    }
    let wrapped_v1 = "http://127.0.0.1:8787/bili/https://api.anthropic.com/v1";
    assert_eq!(
        resolve_anthropic_messages_endpoint(wrapped_v1, Some("http://127.0.0.1:8787")).unwrap(),
        wrapped
    );
    for bili in [None, Some(""), Some("   ")] {
        assert_eq!(
            resolve_anthropic_messages_endpoint("https://api.anthropic.com", bili).unwrap(),
            "https://api.anthropic.com/v1/messages"
        );
    }

    // Invalid URLs are rejected.
    assert!(resolve_anthropic_messages_endpoint("", None).is_err());
    assert!(resolve_anthropic_messages_endpoint("ftp://example.com", None).is_err());
    assert!(resolve_anthropic_messages_endpoint("https://api.anthropic.com", Some("not a url")).is_err());
}

#[test]
fn catalog_modes_thinking_and_frozen_tools_match_frozen_contract() {
    assert_eq!(DEFAULT_MODEL_ID, "byr/deepseek-v4.1-flash-coder");
    assert_eq!(DEFAULT_MODE_ID, "ask");
    assert_eq!(DEFAULT_THINKING_OPTION_ID, "medium");
    assert_eq!(
        default_config_file().file_name().and_then(|s| s.to_str()),
        Some(CONFIG_FILE_NAME)
    );

    let modes = default_modes();
    let mode_ids: Vec<&str> = modes.iter().map(|m| m.id.as_str()).collect();
    assert_eq!(mode_ids, vec!["ask", "auto", "plan"]);

    let thinking_options = default_thinking_options();
    let thinking_ids: Vec<&str> = thinking_options
        .iter()
        .map(|t| t.id.as_str())
        .collect();
    assert_eq!(thinking_ids, vec!["none", "low", "medium", "high", "xhigh"]);
    assert_eq!(
        thinking_options
            .iter()
            .map(|option| option.effort.as_deref())
            .collect::<Vec<_>>(),
        vec![
            Some("none"),
            Some("low"),
            Some("medium"),
            Some("high"),
            Some("xhigh"),
        ]
    );

    // freeze_responses_tools emits flat Responses function tools with strict:false.
    let tools = vec![
        ToolDefinition {
            name: "read".to_string(),
            description: "Read a file".to_string(),
            parameters: json!({"type": "object", "properties": {"path": {"type": "string"}}}),
            category: ToolCategory::ReadOnly,
            mcp: None,
        },
        ToolDefinition {
            name: "bash".to_string(),
            description: "Run a command".to_string(),
            parameters: json!({"type": "object", "properties": {"cmd": {"type": "string"}}}),
            category: ToolCategory::Mutating,
            mcp: Some(McpToolIdentity {
                server: "local".to_string(),
                tool: "bash".to_string(),
            }),
        },
    ];
    let frozen = freeze_responses_tools(&tools).expect("freeze tools");
    let raw = frozen.get();
    assert!(raw.starts_with(r#"[{"type":"function","name":"read","description":"Read a file","parameters":"#));
    assert!(raw.contains(r#","strict":false}]"#));
    assert!(!raw.contains(r#""function":{"#), "tools must be flat, not nested");
    let parsed: Value = serde_json::from_str(raw).unwrap();
    let arr = parsed.as_array().unwrap();
    assert_eq!(arr.len(), 2);
    // Key order is checked against raw bytes (serde_json::Value sorts keys).
    let raw_entries: Vec<indexmap::IndexMap<String, Box<serde_json::value::RawValue>>> =
        serde_json::from_str(raw).unwrap();
    for entry in &raw_entries {
        let keys: Vec<&str> = entry.keys().map(String::as_str).collect();
        assert_eq!(keys, vec!["type", "name", "description", "parameters", "strict"]);
    }
    for tool in arr {
        assert_eq!(tool["type"], "function");
        assert_eq!(tool["strict"], false);
    }
    assert_eq!(arr[1]["name"], "bash");
    assert_eq!(
        arr[1]["parameters"],
        json!({"type": "object", "properties": {"cmd": {"type": "string"}}})
    );
}

#[test]
fn validation_helpers_enforce_security_contract() {
    let valid_uuid = "6f9d3e8a-3a8a-4d2e-9bba-37f5e5e8c1a2";
    assert!(is_safe_session_id(valid_uuid));
    assert!(is_safe_session_id("session_1"));
    for bad in ["", ".", "..", "a/b", "a\\b", "a..b", "a\0b"] {
        assert!(!is_safe_session_id(bad), "session id {bad:?} must be rejected");
    }

    assert!(is_secret_header_name("Authorization"));
    assert!(is_secret_header_name("proxy-authorization"));
    assert!(is_secret_header_name("X-API-Key"));
    assert!(is_secret_header_name("x-orch-token"));
    assert!(!is_secret_header_name("x-session-id"));
    assert!(!is_secret_header_name("content-type"));

    let provider = BTreeMap::from([
        ("apiKey".to_string(), json!("secret-1")),
        ("API_KEY".to_string(), json!("secret-2")),
        ("upstreamBaseUrl".to_string(), json!("https://llmgw.byr.ink")),
    ]);
    let redacted = redact_provider_options(&provider);
    assert_eq!(redacted.len(), 1);
    assert_eq!(
        redacted.get("upstreamBaseUrl"),
        Some(&json!("https://llmgw.byr.ink"))
    );
    assert!(!redacted.contains_key("apiKey"));
    assert!(!redacted.contains_key("API_KEY"));

    assert!(validate_http_url("https://llmgw.byr.ink/v1").is_ok());
    assert!(validate_http_url("http://127.0.0.1:8787/bili/x").is_ok());
    assert!(validate_http_url("").is_err());
    assert!(validate_http_url("llmgw.byr.ink").is_err());
    assert!(validate_http_url("https://llmgw.byr.ink/with space").is_err());
    assert!(validate_http_url("http://").is_err());
}
