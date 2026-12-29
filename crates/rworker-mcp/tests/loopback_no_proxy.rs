//! Verifies that the loopback client supplied to `McpManager::connect_all`
//! (built with `.no_proxy()`) completely ignores hostile host proxy
//! environment variables when talking to `127.0.0.1` MCP servers.
//!
//! This test lives in its own integration-test binary because it mutates
//! process-wide proxy environment variables.

mod common;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use common::MockServer;
use rworker_mcp::McpManager;
use rworker_wire::IpcMcpServerConfig;
use serde_json::json;
use tokio::io::AsyncWriteExt;
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

#[tokio::test]
async fn loopback_no_proxy_client_ignores_proxy_environment() {
    // Start a fake "proxy" that counts any connection attempt and fails it.
    // If the loopback request accidentally honored HTTP_PROXY/ALL_PROXY, the
    // pool would talk to this listener instead of the mock MCP server.
    let proxy_listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind fake proxy listener");
    let proxy_addr = proxy_listener.local_addr().expect("fake proxy address");
    let proxy_hits = Arc::new(AtomicUsize::new(0));
    let proxy_hits_for_task = Arc::clone(&proxy_hits);
    let proxy_task = tokio::spawn(async move {
        loop {
            match proxy_listener.accept().await {
                Ok((mut stream, _peer)) => {
                    proxy_hits_for_task.fetch_add(1, Ordering::SeqCst);
                    let _ = stream
                        .write_all(
                            b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                        )
                        .await;
                    let _ = stream.shutdown().await;
                }
                Err(_) => break,
            }
        }
    });

    let proxy_url = format!("http://{proxy_addr}");
    for key in [
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ] {
        std::env::set_var(key, &proxy_url);
    }
    for key in ["NO_PROXY", "no_proxy"] {
        std::env::remove_var(key);
    }

    let mock = MockServer::start().await;
    let loopback_client = reqwest::Client::builder()
        .no_proxy()
        .connect_timeout(Duration::from_secs(5))
        .timeout(Duration::from_secs(10))
        .build()
        .expect("build loopback .no_proxy() client");
    // Use a separate external client that also has `.no_proxy()` (the real
    // runtime supplies its own loopback/external clients); this test focuses on
    // the loopback path through 127.0.0.1.
    let external_client = loopback_client.clone();

    let mut headers = BTreeMap::new();
    headers.insert("x-orch-lease".to_string(), "lease-proxy-free".to_string());
    let mut cfgs = BTreeMap::new();
    cfgs.insert(
        "mock".to_string(),
        IpcMcpServerConfig::Http {
            url: mock.url.clone(),
            headers,
            always_load: false,
        },
    );

    let manager = McpManager::connect_all(
        &cfgs,
        loopback_client.clone(),
        external_client,
        Path::new("."),
    )
    .await
    .expect("connect 127.0.0.1 mock through no_proxy loopback client");

    assert_eq!(manager.tool_names().len(), 5);
    let result = manager
        .call_tool(
            "mcp__mock__alpha_tool",
            json!({"text": "proxy-free"}),
            CancellationToken::new(),
        )
        .await
        .expect("call loopback tool while hostile proxy env is set");
    assert_eq!(result.output, "echo:proxy-free");

    let requests = mock.requests();
    assert!(!requests.is_empty(), "direct mock server must receive traffic");
    let call = requests
        .iter()
        .find(|request| request.rpc_method() == Some("tools/call"))
        .expect("tools/call request reached direct mock server");
    assert_eq!(call.header("x-orch-lease"), Some("lease-proxy-free"));

    assert_eq!(
        proxy_hits.load(Ordering::SeqCst),
        0,
        "no_proxy loopback client must never contact the configured proxy"
    );

    manager.shutdown().await;
    proxy_task.abort();
    for key in [
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ] {
        std::env::remove_var(key);
    }
}
