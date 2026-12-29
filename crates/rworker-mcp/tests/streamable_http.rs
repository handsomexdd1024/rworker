//! Integration tests for the rmcp Streamable HTTP MCP pool.
//!
//! These tests spin up a real loopback HTTP mock and exercise tool discovery,
//! tool invocation, custom header injection, hot header rotation without
//! reconnecting or mutating frozen schemas, reserved-header protection and
//! error handling.

mod common;

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;

use common::{MockServer, MOCK_SESSION_ID};
use rworker_mcp::McpManager;
use rworker_wire::{
    freeze_responses_tools, IpcMcpServerConfig, IpcToolCallDetail, McpToolIdentity, ToolCategory,
    ToolDefinition,
};
use serde_json::json;
use tokio_util::sync::CancellationToken;

fn no_proxy_client() -> reqwest::Client {
    reqwest::Client::builder()
        .no_proxy()
        .connect_timeout(Duration::from_secs(5))
        .timeout(Duration::from_secs(10))
        .build()
        .expect("build loopback no_proxy reqwest client")
}

fn headers(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|(name, value)| (name.to_string(), value.to_string()))
        .collect()
}

fn http_config(url: &str, header_pairs: &[(&str, &str)]) -> IpcMcpServerConfig {
    IpcMcpServerConfig::Http {
        url: url.to_string(),
        headers: headers(header_pairs),
        always_load: false,
    }
}

fn expected_tool_names(server: &str) -> Vec<String> {
    ["alpha_tool", "fail_tool", "rpc_error_tool", "structured_tool", "zeta_tool"]
        .iter()
        .map(|tool| format!("mcp__{server}__{tool}"))
        .collect()
}

fn tool_definitions(manager: &McpManager) -> Vec<ToolDefinition> {
    manager
        .tools()
        .iter()
        .map(|entry| entry.definition.clone())
        .collect()
}

#[tokio::test]
async fn streamable_http_discovers_calls_rotates_headers_and_preserves_frozen_schemas() {
    let mock = MockServer::start().await;
    let client = no_proxy_client();

    let mut cfgs = BTreeMap::new();
    cfgs.insert(
        "mock".to_string(),
        http_config(
            &mock.url,
            &[("x-orch-lease", "lease-1"), ("x-custom-init", "init-value")],
        ),
    );

    let manager = McpManager::connect_all(
        &cfgs,
        client.clone(),
        client.clone(),
        Path::new("."),
    )
    .await
    .expect("connect mock Streamable HTTP MCP server");

    // The rmcp worker opens the optional standalone SSE GET stream after the
    // handshake; our mock answers 405 which rmcp treats as "SSE not supported".
    assert!(
        mock.wait_until(Duration::from_secs(2), |requests| {
            requests.iter().any(|request| request.http_method == "GET")
        })
        .await,
        "expected GET SSE probe after initialize, saw {:?}",
        mock.requests()
    );

    let requests = mock.requests();
    let initialize = requests
        .iter()
        .find(|request| request.rpc_method() == Some("initialize"))
        .expect("initialize request");
    assert_eq!(initialize.header("x-orch-lease"), Some("lease-1"));
    assert_eq!(initialize.header("x-custom-init"), Some("init-value"));

    let tools_list = requests
        .iter()
        .find(|request| request.rpc_method() == Some("tools/list"))
        .expect("tools/list request");
    assert_eq!(tools_list.header("x-orch-lease"), Some("lease-1"));
    assert_eq!(tools_list.header("x-custom-init"), Some("init-value"));
    assert_eq!(tools_list.header("mcp-session-id"), Some(MOCK_SESSION_ID));

    let get = requests
        .iter()
        .find(|request| request.http_method == "GET")
        .expect("GET request");
    assert_eq!(get.header("x-orch-lease"), Some("lease-1"));
    assert_eq!(get.header("x-custom-init"), Some("init-value"));
    assert_eq!(get.header("mcp-session-id"), Some(MOCK_SESSION_ID));

    // Discovery is namespaced and deterministically sorted even though the
    // mock returned tools out of order.
    assert_eq!(manager.tool_names(), expected_tool_names("mock"));
    assert_eq!(manager.tools().len(), 5);
    let alpha = &manager.tools()[0];
    assert_eq!(alpha.exposed_name, "mcp__mock__alpha_tool");
    assert_eq!(alpha.definition.name, "mcp__mock__alpha_tool");
    assert_eq!(alpha.definition.description, "alpha description");
    assert_eq!(alpha.definition.category, ToolCategory::Mutating);
    assert_eq!(
        alpha.identity,
        McpToolIdentity {
            server: "mock".to_string(),
            tool: "alpha_tool".to_string(),
        }
    );
    assert_eq!(
        alpha.definition.mcp,
        Some(McpToolIdentity {
            server: "mock".to_string(),
            tool: "alpha_tool".to_string(),
        })
    );
    assert_eq!(alpha.definition.parameters["type"], "object");
    assert_eq!(alpha.definition.parameters["required"], json!(["text"]));
    let looked_up = manager
        .lookup("mcp__mock__alpha_tool")
        .expect("lookup frozen alpha entry");
    assert_eq!(looked_up, alpha);
    assert!(manager.lookup("mcp__mock__does_not_exist").is_none());

    let frozen_before = freeze_responses_tools(&tool_definitions(&manager))
        .expect("freeze tools before hot swap")
        .get()
        .to_owned();
    let tools_before = manager.tools().to_vec();

    // Rotate headers in place; no reconnect, no schema mutation.
    let rotated = headers(&[("x-orch-lease", "lease-2"), ("x-tenant", "switched")]);
    assert!(manager
        .update_http_headers("mock", &rotated)
        .expect("hot-update HTTP headers"));
    assert_eq!(
        manager.http_header_names("mock"),
        Some(vec![
            "x-orch-lease".to_string(),
            "x-tenant".to_string()
        ])
    );

    let result = manager
        .call_tool(
            "mcp__mock__alpha_tool",
            json!({"text": "hello"}),
            CancellationToken::new(),
        )
        .await
        .expect("call alpha_tool");
    assert_eq!(result.output, "echo:hello");
    assert!(!result.is_error);
    match &result.detail {
        IpcToolCallDetail::Unknown { input, output } => {
            assert_eq!(input, &json!({"text": "hello"}));
            assert_eq!(output["content"][0]["text"], "echo:hello");
        }
        other => panic!("expected Unknown call detail, got {other:?}"),
    }

    let requests = mock.requests();
    let call = requests
        .iter()
        .find(|request| request.rpc_method() == Some("tools/call"))
        .expect("tools/call request");
    assert_eq!(call.header("x-orch-lease"), Some("lease-2"));
    assert_eq!(call.header("x-tenant"), Some("switched"));
    assert_eq!(call.header("x-custom-init"), None);
    assert_eq!(call.header("mcp-session-id"), Some(MOCK_SESSION_ID));
    assert_eq!(
        requests
            .iter()
            .filter(|request| request.rpc_method() == Some("initialize"))
            .count(),
        1,
        "hot header rotation must not reconnect or re-initialize the session"
    );

    // Frozen schemas and order are byte-for-byte unchanged.
    let frozen_after = freeze_responses_tools(&tool_definitions(&manager))
        .expect("freeze tools after hot swap")
        .get()
        .to_owned();
    assert_eq!(frozen_before, frozen_after);
    assert_eq!(manager.tools(), &tools_before[..]);

    // Session teardown also honors the rotated header map.
    manager.shutdown().await;
    assert!(
        mock.wait_until(Duration::from_secs(2), |requests| {
            requests
                .iter()
                .any(|request| request.http_method == "DELETE")
        })
        .await,
        "expected DELETE session request on shutdown, saw {:?}",
        mock.requests()
    );
    let delete = mock
        .requests()
        .into_iter()
        .find(|request| request.http_method == "DELETE")
        .expect("DELETE request");
    assert_eq!(delete.header("x-orch-lease"), Some("lease-2"));
    assert_eq!(delete.header("x-tenant"), Some("switched"));
    assert_eq!(delete.header("x-custom-init"), None);
    assert_eq!(delete.header("mcp-session-id"), Some(MOCK_SESSION_ID));
}

#[tokio::test]
async fn multiple_servers_are_sorted_together_and_hot_updates_are_isolated() {
    let alpha_mock = MockServer::start().await;
    let zebra_mock = MockServer::start().await;
    let client = no_proxy_client();

    let mut cfgs = BTreeMap::new();
    // Insert "zebra" before "alpha" to show ordering never depends on insertion
    // order (the sorted pool defines the frozen order).
    cfgs.insert(
        "zebra".to_string(),
        http_config(&zebra_mock.url, &[("x-orch-lease", "lease-zebra")]),
    );
    cfgs.insert(
        "alpha".to_string(),
        http_config(&alpha_mock.url, &[("x-orch-lease", "lease-alpha")]),
    );

    let manager = McpManager::connect_all(
        &cfgs,
        client.clone(),
        client.clone(),
        Path::new("."),
    )
    .await
    .expect("connect both mock servers");

    let mut expected = expected_tool_names("alpha");
    expected.extend(expected_tool_names("zebra"));
    assert_eq!(manager.tool_names(), expected);

    // Hot rotate only "alpha"; "zebra" keeps its original header.
    let rotated = headers(&[("x-orch-lease", "lease-alpha-2")]);
    assert!(manager
        .hot_update_headers("alpha", &rotated)
        .expect("hot-update alpha headers"));

    let alpha_result = manager
        .call_tool(
            "mcp__alpha__alpha_tool",
            json!({"text": "from-alpha"}),
            CancellationToken::new(),
        )
        .await
        .expect("call alpha server tool");
    assert_eq!(alpha_result.output, "echo:from-alpha");

    let zebra_result = manager
        .call_tool(
            "mcp__zebra__alpha_tool",
            json!({"text": "from-zebra"}),
            CancellationToken::new(),
        )
        .await
        .expect("call zebra server tool");
    assert_eq!(zebra_result.output, "echo:from-zebra");

    let alpha_calls: Vec<_> = alpha_mock
        .requests()
        .into_iter()
        .filter(|request| request.rpc_method() == Some("tools/call"))
        .collect();
    assert_eq!(alpha_calls.len(), 1);
    assert_eq!(alpha_calls[0].header("x-orch-lease"), Some("lease-alpha-2"));

    let zebra_calls: Vec<_> = zebra_mock
        .requests()
        .into_iter()
        .filter(|request| request.rpc_method() == Some("tools/call"))
        .collect();
    assert_eq!(zebra_calls.len(), 1);
    assert_eq!(zebra_calls[0].header("x-orch-lease"), Some("lease-zebra"));

    manager.shutdown().await;
}

#[tokio::test]
async fn reserved_headers_are_protected_and_errors_are_sanitized() {
    let mock = MockServer::start().await;
    let client = no_proxy_client();

    // Reserved headers must be rejected for initial configuration before any
    // network traffic occurs.
    let clean_mock = MockServer::start().await;
    for reserved in [
        ("Host", "evil.example"),
        ("Content-Length", "999"),
        ("Transfer-Encoding", "chunked"),
        ("Mcp-Session-Id", "forged-session"),
        ("Accept", "text/plain"),
    ] {
        let mut bad_cfgs = BTreeMap::new();
        bad_cfgs.insert(
            "bad".to_string(),
            http_config(&clean_mock.url, &[reserved]),
        );
        let error = McpManager::connect_all(
            &bad_cfgs,
            client.clone(),
            client.clone(),
            Path::new("."),
        )
        .await
        .err()
        .expect("reserved initial header must be rejected");
        assert!(
            error.to_string().contains("reserved"),
            "expected reserved-header error, got {error}"
        );
    }
    assert!(
        clean_mock.requests().is_empty(),
        "reserved header validation must reject before connecting"
    );

    // Unsupported SSE and invalid HTTP URLs fail fast without connecting.
    let mut bad_cfgs = BTreeMap::new();
    bad_cfgs.insert(
        "sse".to_string(),
        IpcMcpServerConfig::Sse {
            url: mock.url.clone(),
            headers: BTreeMap::new(),
            always_load: false,
        },
    );
    assert!(McpManager::connect_all(
        &bad_cfgs,
        client.clone(),
        client.clone(),
        Path::new(".")
    )
    .await
    .is_err());
    let mut invalid_url_cfgs = BTreeMap::new();
    invalid_url_cfgs.insert("bad".to_string(), http_config("not a url", &[]));
    assert!(McpManager::connect_all(
        &invalid_url_cfgs,
        client.clone(),
        client.clone(),
        Path::new(".")
    )
    .await
    .is_err());

    // Connect one healthy server with a live lease header.
    let mut cfgs = BTreeMap::new();
    cfgs.insert(
        "mock".to_string(),
        http_config(&mock.url, &[("x-orch-lease", "lease-1")]),
    );
    let manager = McpManager::connect_all(
        &cfgs,
        client.clone(),
        client.clone(),
        Path::new("."),
    )
    .await
    .expect("connect healthy mock server");

    let call_count = |requests: &[common::RecordedRequest]| {
        requests
            .iter()
            .filter(|request| request.rpc_method() == Some("tools/call"))
            .count()
    };

    // Unknown tool / malformed args / cancelled calls fail locally, sending no
    // HTTP request.
    let error = manager
        .call_tool("mcp__mock__nope", json!({}), CancellationToken::new())
        .await
        .expect_err("unknown tool name must fail");
    assert!(error.to_string().contains("unknown MCP tool"), "{error}");
    let error = manager
        .call_tool(
            "mcp__mock__alpha_tool",
            json!(["not", "an", "object"]),
            CancellationToken::new(),
        )
        .await
        .expect_err("non-object arguments must fail");
    assert!(error.to_string().contains("JSON object"), "{error}");
    let cancelled = CancellationToken::new();
    cancelled.cancel();
    let error = manager
        .call_tool(
            "mcp__mock__alpha_tool",
            json!({"text": "never"}),
            cancelled,
        )
        .await
        .expect_err("cancelled call must fail");
    assert!(error.to_string().contains("cancelled"), "{error}");
    assert_eq!(call_count(&mock.requests()), 0);

    // Reserved-header hot updates fail and leave the live header map untouched.
    for reserved in [
        ("host", "evil.example"),
        ("content-length", "999"),
        ("transfer-encoding", "chunked"),
        ("accept", "application/json"),
        ("mcp-session-id", "forged-session"),
    ] {
        let error = manager
            .update_http_headers("mock", &headers(&[reserved]))
            .expect_err("reserved hot-update header must be rejected");
        assert!(
            error.to_string().contains("reserved"),
            "expected reserved-header error, got {error}"
        );
    }
    assert_eq!(
        manager.http_header_names("mock"),
        Some(vec!["x-orch-lease".to_string()])
    );
    // Malformed header name / value are rejected too.
    assert!(manager
        .update_http_headers("mock", &headers(&[("bad name", "value")]))
        .is_err());
    assert!(manager
        .update_http_headers("mock", &headers(&[("x-tenant", "bad\nvalue")]))
        .is_err());
    assert!(manager
        .update_http_headers("unknown-server", &headers(&[("x-tenant", "ok")]))
        .is_err());

    // A successful call after the rejected updates still carries the original
    // lease header and no forged reserved header reached the server.
    let result = manager
        .call_tool(
            "mcp__mock__alpha_tool",
            json!({"text": "still-lease-1"}),
            CancellationToken::new(),
        )
        .await
        .expect("call after rejected header updates");
    assert_eq!(result.output, "echo:still-lease-1");
    let requests = mock.requests();
    let latest_call = requests
        .iter()
        .rev()
        .find(|request| request.rpc_method() == Some("tools/call"))
        .expect("tools/call request");
    assert_eq!(latest_call.header("x-orch-lease"), Some("lease-1"));
    assert_ne!(latest_call.header("host"), Some("evil.example"));
    assert_ne!(
        latest_call.header("mcp-session-id"),
        Some("forged-session")
    );
    assert_eq!(latest_call.header("mcp-session-id"), Some(MOCK_SESSION_ID));

    // Tool-level error and protocol-level JSON-RPC error handling.
    let failed = manager
        .call_tool(
            "mcp__mock__fail_tool",
            json!({}),
            CancellationToken::new(),
        )
        .await
        .expect("isError tool still returns a result");
    assert!(failed.is_error);
    assert_eq!(failed.output, "intentional failure");
    match &failed.detail {
        IpcToolCallDetail::Unknown { input, output } => {
            assert_eq!(input, &json!({}));
            assert!(output.to_string().contains("intentional failure"));
        }
        other => panic!("expected Unknown call detail, got {other:?}"),
    }

    let proto_error = manager
        .call_tool(
            "mcp__mock__rpc_error_tool",
            json!({}),
            CancellationToken::new(),
        )
        .await
        .expect_err("JSON-RPC error must propagate");
    assert!(
        proto_error.to_string().contains("mock rpc failure"),
        "expected server JSON-RPC error message, got {proto_error}"
    );

    let structured = manager
        .call_tool(
            "mcp__mock__structured_tool",
            json!({}),
            CancellationToken::new(),
        )
        .await
        .expect("structured-only tool succeeds");
    assert_eq!(structured.output, r#"{"answer":42}"#);
    assert!(!structured.is_error);
    match &structured.detail {
        IpcToolCallDetail::Unknown { input, output } => {
            assert_eq!(input, &json!({}));
            assert!(output.to_string().contains("42"));
        }
        other => panic!("expected Unknown call detail, got {other:?}"),
    }

    manager.shutdown().await;
}
