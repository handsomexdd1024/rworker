//! Integration tests for stdio child-process MCP servers.
//!
//! A tiny POSIX shell script implements the subset of MCP JSON-RPC needed for
//! the test. The child's stdin/stdout/stderr are all pipes: protocol traffic
//! uses stdout, and a burst of stderr output checks that `McpManager` drains
//! the child's stderr instead of letting the pipe fill and deadlock.

use std::collections::BTreeMap;
use std::time::Duration;

use rworker_mcp::McpManager;
use rworker_wire::{IpcMcpServerConfig, McpToolIdentity, ToolCategory};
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

fn mock_stdio_script() -> &'static str {
    r#"#!/bin/sh
printf 'stdio-mock booting on stderr\n' >&2
i=0
while [ "$i" -lt 1000 ]; do
  printf 'stdio-mock boot stderr filler 0123456789abcdefghijklmnopqrstuvwxyz 0123456789abcdefghijklmnopqrstuvwxyz\n' >&2
  i=$((i+1))
done
while IFS= read -r line; do
  printf 'stdio-mock request stderr noise\n' >&2
  id=$(printf '%s\n' "$line" | sed -n 's/.*"id"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p')
  if [ -z "$id" ]; then
    id=$(printf '%s\n' "$line" | sed -n 's/.*"id"[[:space:]]*:[[:space:]]*\([0-9][0-9]*\).*/\1/p')
  fi
  case "$line" in
    *'"method":"initialize"'*)
      pv=$(printf '%s\n' "$line" | sed -n 's/.*"protocolVersion"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p')
      [ -n "$pv" ] || pv=2025-11-25
      printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":"%s","capabilities":{"tools":{}},"serverInfo":{"name":"stdio-mock","version":"0.1.0"}}}\n' "$id" "$pv"
      ;;
    *'"method":"notifications/initialized"'*)
      ;;
    *'"method":"tools/list"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"tools":[{"name":"say","description":"say hello","inputSchema":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}},{"name":"secret","description":"hidden tool","inputSchema":{"type":"object","properties":{}}}]}}\n' "$id"
      ;;
    *'"method":"tools/call"'*)
      text=$(printf '%s\n' "$line" | sed -n 's/.*"text"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p')
      tag=${MOCK_ENV:-default}
      printf '{"jsonrpc":"2.0","id":%s,"result":{"content":[{"type":"text","text":"stdio:%s:%s"}]}}\n' "$id" "$tag" "$text"
      ;;
    *)
      if [ -n "$id" ]; then
        printf '{"jsonrpc":"2.0","id":%s,"error":{"code":-32601,"message":"method not found"}}\n' "$id"
      fi
      ;;
  esac
done
"#
}

#[tokio::test]
async fn stdio_child_process_handshake_tools_calls_and_errors() {
    let client = no_proxy_client();
    let cwd = tempfile::tempdir().expect("create temp cwd for stdio child");
    let mut env = BTreeMap::new();
    env.insert("MOCK_ENV".to_string(), "from-config".to_string());

    let mut cfgs = BTreeMap::new();
    cfgs.insert(
        "std".to_string(),
        IpcMcpServerConfig::Stdio {
            command: "/bin/sh".to_string(),
            args: vec!["-c".to_string(), mock_stdio_script().to_string()],
            env,
            always_load: false,
        },
    );

    let manager = McpManager::connect_all(
        &cfgs,
        client.clone(),
        client.clone(),
        cwd.path(),
    )
    .await
    .expect("connect stdio mock MCP server");

    assert_eq!(
        manager.tool_names(),
        vec![
            "mcp__std__say".to_string(),
            "mcp__std__secret".to_string()
        ]
    );
    let say = &manager.tools()[0];
    assert_eq!(say.exposed_name, "mcp__std__say");
    assert_eq!(say.definition.description, "say hello");
    assert_eq!(say.definition.category, ToolCategory::Mutating);
    assert_eq!(
        say.identity,
        McpToolIdentity {
            server: "std".to_string(),
            tool: "say".to_string(),
        }
    );
    assert_eq!(
        say.definition.mcp,
        Some(McpToolIdentity {
            server: "std".to_string(),
            tool: "say".to_string(),
        })
    );

    let result = manager
        .call_tool(
            "mcp__std__say",
            json!({"text": "hello"}),
            CancellationToken::new(),
        )
        .await
        .expect("call stdio say tool");
    assert_eq!(result.output, "stdio:from-config:hello");
    assert!(!result.is_error);

    let second = manager
        .call_tool(
            "mcp__std__say",
            json!({"text": "second"}),
            CancellationToken::new(),
        )
        .await
        .expect("second stdio call on the same live child");
    assert_eq!(second.output, "stdio:from-config:second");

    let unknown = manager
        .call_tool("mcp__std__unknown", json!({}), CancellationToken::new())
        .await
        .expect_err("unknown stdio tool must fail locally");
    assert!(unknown.to_string().contains("unknown MCP tool"), "{unknown}");

    let mut rotated = BTreeMap::new();
    rotated.insert("x-orch-lease".to_string(), "lease-2".to_string());
    let error = manager
        .update_http_headers("std", &rotated)
        .expect_err("stdio servers cannot hot-update HTTP headers");
    assert!(error.to_string().contains("not a connected HTTP server"), "{error}");

    assert_eq!(manager.http_header_names("std"), None);

    // Shutting down must terminate the child process and complete promptly.
    tokio::time::timeout(Duration::from_secs(5), manager.shutdown())
        .await
        .expect("stdio shutdown must not hang");
}

#[tokio::test]
async fn empty_stdio_command_is_rejected_before_spawn() {
    let client = no_proxy_client();
    let cwd = tempfile::tempdir().expect("create temp cwd");
    let mut cfgs = BTreeMap::new();
    cfgs.insert(
        "empty".to_string(),
        IpcMcpServerConfig::Stdio {
            command: "   ".to_string(),
            args: Vec::new(),
            env: BTreeMap::new(),
            always_load: false,
        },
    );
    let error = McpManager::connect_all(&cfgs, client.clone(), client.clone(), cwd.path())
        .await
        .err()
        .expect("empty stdio command must be rejected");
    assert!(
        error.to_string().contains("must not be empty"),
        "expected command validation error, got {error}"
    );
}
