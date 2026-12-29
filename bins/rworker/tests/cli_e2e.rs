mod common;

use std::collections::HashMap;
use std::process::Stdio;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use common::{sse_function_call, sse_message, MockResponsesServer, MockResponse};
use rworker_wire::{IpcOutbound, IpcPromptResult, IpcTimelineItem, SessionEventPayload};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::mpsc;

const BIN: &str = env!("CARGO_BIN_EXE_rworker");

struct StdioClient {
    child: Child,
    stdin: Option<ChildStdin>,
    rx: mpsc::UnboundedReceiver<String>,
    stderr_task: tokio::task::JoinHandle<String>,
    seen: Vec<IpcOutbound>,
}

impl StdioClient {
    fn spawn(upstream: &str, transcripts_dir: &std::path::Path, rust_log: &str) -> Self {
        let mut child = Command::new(BIN)
            .args([
                "serve",
                "--stdio",
                "--upstream",
                upstream,
                "--bili",
                "off",
                "--transcripts-dir",
                &transcripts_dir.display().to_string(),
            ])
            .env("RUST_LOG", rust_log)
            .env("RWORKER_API_KEY", "test-key-not-real")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn rworker serve --stdio");

        let stdin = child.stdin.take().expect("piped stdin");
        let stdout = child.stdout.take().expect("piped stdout");
        let mut stderr = child.stderr.take().expect("piped stderr");

        let (tx, rx) = mpsc::unbounded_channel();
        tokio::spawn(async move {
            let mut lines = BufReader::new(stdout).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                if tx.send(line).is_err() {
                    break;
                }
            }
        });

        let stderr_task = tokio::spawn(async move {
            let mut buf = String::new();
            let _ = stderr.read_to_string(&mut buf).await;
            buf
        });

        Self {
            child,
            stdin: Some(stdin),
            rx,
            stderr_task,
            seen: Vec::new(),
        }
    }

    async fn send(&mut self, value: Value) {
        let stdin = self.stdin.as_mut().expect("stdin still open");
        let mut line = serde_json::to_string(&value).expect("serialize request");
        line.push('\n');
        stdin.write_all(line.as_bytes()).await.expect("write stdin");
        stdin.flush().await.expect("flush stdin");
    }

    async fn send_raw(&mut self, raw: &str) {
        let stdin = self.stdin.as_mut().expect("stdin still open");
        stdin.write_all(raw.as_bytes()).await.expect("write raw stdin");
        stdin.write_all(b"\n").await.expect("write newline");
        stdin.flush().await.expect("flush stdin");
    }

    async fn recv_frame(&mut self, timeout_dur: Duration) -> IpcOutbound {
        let line = tokio::time::timeout(timeout_dur, self.rx.recv())
            .await
            .expect("timed out waiting for stdout frame")
            .expect("stdout closed prematurely");
        let trimmed = line.trim();
        assert!(!trimmed.is_empty(), "unexpected blank line on stdout");
        let frame: IpcOutbound = serde_json::from_str(trimmed)
            .unwrap_or_else(|e| panic!("non-NDJSON or invalid IpcOutbound on stdout: {e}\nline: {trimmed}"));
        self.seen.push(frame.clone());
        frame
    }

    async fn wait_for<F>(&mut self, timeout_dur: Duration, mut pred: F) -> IpcOutbound
    where
        F: FnMut(&IpcOutbound) -> bool,
    {
        let deadline = tokio::time::Instant::now() + timeout_dur;
        loop {
            let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
            let frame = self.recv_frame(rem).await;
            if pred(&frame) {
                return frame;
            }
        }
    }

    async fn finish_with_eof(mut self, timeout_dur: Duration) -> (std::process::ExitStatus, Vec<IpcOutbound>, String) {
        drop(self.stdin.take());
        while let Ok(Some(line)) = tokio::time::timeout(Duration::from_millis(500), self.rx.recv()).await {
            if !line.trim().is_empty() {
                let frame: IpcOutbound = serde_json::from_str(line.trim())
                    .unwrap_or_else(|e| panic!("invalid NDJSON line during shutdown: {e}\nline: {line}"));
                self.seen.push(frame);
            }
        }
        let status = tokio::time::timeout(timeout_dur, self.child.wait())
            .await
            .expect("rworker did not exit after stdin EOF")
            .expect("wait on child");
        while let Some(line) = self.rx.recv().await {
            if !line.trim().is_empty() {
                let frame: IpcOutbound = serde_json::from_str(line.trim())
                    .unwrap_or_else(|e| panic!("invalid trailing NDJSON line: {e}\nline: {line}"));
                self.seen.push(frame);
            }
        }
        let stderr = self.stderr_task.await.expect("stderr task");
        (status, self.seen, stderr)
    }
}

#[tokio::test]
async fn serve_stdio_stdout_is_pure_ndjson_with_debug_logs_and_noisy_bash() {
    let cwd = tempfile::tempdir().expect("cwd tempdir");
    let transcripts = tempfile::tempdir().expect("transcripts tempdir");
    let step = Arc::new(AtomicUsize::new(0));
    let step_h = Arc::clone(&step);

    let server = MockResponsesServer::start(Arc::new(move |req, _| {
        assert_eq!(req.path, "/v1/responses");
        let n = step_h.fetch_add(1, Ordering::SeqCst);
        if n == 0 {
            MockResponse::Sse(sse_function_call(
                "resp_1",
                "fc_1",
                "call_1",
                "bash",
                &json!({
                    "command": "echo NOISE_STDOUT_NOT_JSON; echo NOISE_STDERR_NOT_JSON >&2; printf 'raw{broken\\nline\\n'"
                }),
                400,
                0,
                30,
            ))
        } else {
            let body = req.body_json();
            let input_str = serde_json::to_string(&body["input"]).unwrap();
            assert!(
                input_str.contains("NOISE_STDOUT_NOT_JSON"),
                "expected bash stdout in tool output: {input_str}"
            );
            assert!(
                input_str.contains("NOISE_STDERR_NOT_JSON"),
                "expected bash stderr in tool output: {input_str}"
            );
            MockResponse::Sse(sse_message(
                "resp_2",
                "msg_2",
                "Verified noisy bash output",
                500,
                350,
                20,
            ))
        }
    }))
    .await;

    let mut client = StdioClient::spawn(&server.url(), transcripts.path(), "debug");

    client
        .send(json!({
            "type": "initialize",
            "requestId": "init-1",
            "protocolVersion": 1,
            "capabilities": ["prompt.message", "session.metrics"]
        }))
        .await;
    client
        .wait_for(Duration::from_secs(5), |f| matches!(f, IpcOutbound::Initialized { .. }))
        .await;

    client
        .send(json!({
            "type": "session.open",
            "requestId": "open-1",
            "sessionId": "s-pure",
            "history": "skip",
            "config": {
                "cwd": cwd.path().display().to_string(),
                "env": {},
                "mcpServers": {},
                "model": "byr/deepseek-v4.1-flash-coder",
                "mode": "auto",
                "persist": false
            }
        }))
        .await;
    client
        .wait_for(Duration::from_secs(5), |f| {
            matches!(
                f,
                IpcOutbound::Event {
                    payload: SessionEventPayload::SessionReady { .. },
                    ..
                }
            )
        })
        .await;

    client
        .send(json!({
            "type": "session.prompt",
            "sessionId": "s-pure",
            "clientMessageId": "m-1",
            "input": {
                "type": "message",
                "content": [{ "type": "text", "text": "Run noisy bash" }]
            }
        }))
        .await;

    client
        .wait_for(Duration::from_secs(10), |f| {
            matches!(
                f,
                IpcOutbound::Event {
                    payload: SessionEventPayload::TurnState { state, .. },
                    ..
                } if state == "completed"
            )
        })
        .await;

    let (status, frames, stderr) = client.finish_with_eof(Duration::from_secs(5)).await;
    assert!(status.success(), "expected exit 0, got {status}; stderr:\n{stderr}");
    assert!(!frames.is_empty());
    assert!(
        stderr.contains("DEBUG") || stderr.contains("stdin EOF"),
        "expected RUST_LOG=debug output on stderr, got:\n{stderr}"
    );
    assert!(frames.iter().any(|f| {
        matches!(
            f,
            IpcOutbound::Event {
                payload: SessionEventPayload::TimelineItem {
                    item: IpcTimelineItem::AssistantMessage { text, .. }
                },
                ..
            } if text.contains("Verified noisy bash output")
        )
    }));
}

#[tokio::test]
async fn serve_stdio_multiplex_steer_reopen_can_stop_and_eof() {
    let cwd = tempfile::tempdir().expect("cwd tempdir");
    let transcripts = tempfile::tempdir().expect("transcripts tempdir");
    let persist_a = "11111111-1111-4111-8111-111111111111";
    let persist_b = "22222222-2222-4222-8222-222222222222";

    let per_session_step: Arc<std::sync::Mutex<HashMap<String, usize>>> =
        Arc::new(std::sync::Mutex::new(HashMap::new()));
    let step_map = Arc::clone(&per_session_step);

    let server = MockResponsesServer::start(Arc::new(move |req, _| {
        let sid = req.header("x-session-id").unwrap_or("").to_string();
        let step = {
            let mut m = step_map.lock().expect("step map lock");
            let e = m.entry(sid.clone()).or_insert(0);
            let cur = *e;
            *e += 1;
            cur
        };

        if sid == persist_a {
            if step == 0 {
                MockResponse::Sse(sse_function_call(
                    "resp_a1",
                    "fc_a1",
                    "call_a1",
                    "bash",
                    &json!({ "command": "sleep 0.35 && echo STEP_A_OK" }),
                    1000,
                    0,
                    40,
                ))
            } else {
                let body = req.body_json();
                let input_str = serde_json::to_string(&body["input"]).unwrap();
                assert!(
                    input_str.contains("STEP_A_OK"),
                    "missing tool output in replay: {input_str}"
                );
                assert!(
                    input_str.contains("Focus on steer note"),
                    "missing drained steer message in replay: {input_str}"
                );
                MockResponse::Sse(sse_message(
                    "resp_a2",
                    "msg_a2",
                    "Session A complete after steer",
                    1200,
                    900,
                    50,
                ))
            }
        } else if sid == persist_b {
            MockResponse::Sse(sse_message(
                "resp_b1",
                "msg_b1",
                "Session B complete concurrently",
                300,
                200,
                20,
            ))
        } else {
            MockResponse::Http {
                status: 400,
                body: format!(r#"{{"error":{{"message":"unexpected x-session-id {sid}"}}}}"#),
            }
        }
    }))
    .await;

    let mut client = StdioClient::spawn(&server.url(), transcripts.path(), "info");

    client
        .send(json!({
            "type": "initialize",
            "requestId": "init-mux",
            "protocolVersion": 1,
            "capabilities": [
                "prompt.message",
                "prompt.steer",
                "session.can_stop_runtime",
                "session.metrics",
                "session.persistence"
            ]
        }))
        .await;
    client
        .wait_for(Duration::from_secs(5), |f| matches!(f, IpcOutbound::Initialized { .. }))
        .await;

    // Open two concurrent sessions on one single `rworker serve --stdio` process.
    for (req_id, sid, pid) in [("open-a", "sess-a", persist_a), ("open-b", "sess-b", persist_b)] {
        client
            .send(json!({
                "type": "session.open",
                "requestId": req_id,
                "sessionId": sid,
                "history": "replay",
                "persistence": {
                    "version": 1,
                    "data": { "sessionId": pid }
                },
                "config": {
                    "cwd": cwd.path().display().to_string(),
                    "env": {},
                    "mcpServers": {},
                    "model": "byr/deepseek-v4.1-flash-coder",
                    "mode": "auto",
                    "persist": true
                }
            }))
            .await;
    }

    let mut ready_a = false;
    let mut ready_b = false;
    while !(ready_a && ready_b) {
        match client.recv_frame(Duration::from_secs(5)).await {
            IpcOutbound::Event {
                session_id,
                payload: SessionEventPayload::SessionReady { .. },
                ..
            } => {
                if session_id == "sess-a" {
                    ready_a = true;
                } else if session_id == "sess-b" {
                    ready_b = true;
                }
            }
            _ => {}
        }
    }

    // Malformed inbound JSON with requestId returns request.failed without crashing daemon.
    client
        .send_raw(r#"{"type":"does_not_exist","requestId":"bad-1"}"#)
        .await;
    client
        .wait_for(Duration::from_secs(5), |f| {
            matches!(f, IpcOutbound::RequestFailed { request_id, .. } if request_id == "bad-1")
        })
        .await;

    // Trigger both sessions concurrently.
    client
        .send(json!({
            "type": "session.prompt",
            "sessionId": "sess-a",
            "clientMessageId": "msg-a1",
            "input": { "type": "message", "content": [{ "type": "text", "text": "Start A" }] }
        }))
        .await;
    client
        .send(json!({
            "type": "session.prompt",
            "sessionId": "sess-b",
            "clientMessageId": "msg-b1",
            "input": { "type": "message", "content": [{ "type": "text", "text": "Start B" }] }
        }))
        .await;

    // Wait until sess-a enters its bash tool call (guaranteed active turn).
    client
        .wait_for(Duration::from_secs(5), |f| {
            matches!(
                f,
                IpcOutbound::Event {
                    session_id,
                    payload: SessionEventPayload::TimelineItem {
                        item: IpcTimelineItem::ToolCall { .. }
                    },
                    ..
                } if session_id == "sess-a"
            )
        })
        .await;

    // While sess-a is active, can_stop_runtime must reply false (and never request.completed).
    client
        .send(json!({
            "type": "session.can_stop_runtime",
            "requestId": "stop-busy",
            "sessionId": "sess-a"
        }))
        .await;
    let can_stop_busy = client
        .wait_for(Duration::from_secs(5), |f| {
            matches!(f, IpcOutbound::CanStopRuntime { request_id, .. } if request_id == "stop-busy")
        })
        .await;
    assert!(matches!(
        can_stop_busy,
        IpcOutbound::CanStopRuntime {
            can_stop: false,
            ..
        }
    ));

    // Send mid-turn steer to sess-a while bash is still sleeping.
    client
        .send(json!({
            "type": "session.steer",
            "sessionId": "sess-a",
            "clientMessageId": "steer-a1",
            "content": [{ "type": "text", "text": "Focus on steer note" }]
        }))
        .await;
    let steer_res = client
        .wait_for(Duration::from_secs(5), |f| {
            matches!(
                f,
                IpcOutbound::Event {
                    session_id,
                    payload: SessionEventPayload::PromptResult { client_message_id, .. },
                    ..
                } if session_id == "sess-a" && client_message_id == "steer-a1"
            )
        })
        .await;
    assert!(matches!(
        steer_res,
        IpcOutbound::Event {
            payload: SessionEventPayload::PromptResult {
                result: IpcPromptResult::Steer { .. },
                ..
            },
            ..
        }
    ));

    // Wait for both turns to complete.
    let mut done_a = client.seen.iter().any(|f| {
        matches!(
            f,
            IpcOutbound::Event {
                session_id,
                payload: SessionEventPayload::TurnState { state, .. },
                ..
            } if session_id == "sess-a" && state == "completed"
        )
    });
    let mut done_b = client.seen.iter().any(|f| {
        matches!(
            f,
            IpcOutbound::Event {
                session_id,
                payload: SessionEventPayload::TurnState { state, .. },
                ..
            } if session_id == "sess-b" && state == "completed"
        )
    });
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while !(done_a && done_b) {
        let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
        if let IpcOutbound::Event {
            session_id,
            payload: SessionEventPayload::TurnState { state, .. },
            ..
        } = client.recv_frame(rem).await
        {
            if state == "completed" {
                if session_id == "sess-a" {
                    done_a = true;
                } else if session_id == "sess-b" {
                    done_b = true;
                }
            }
        }
    }

    // Idle can_stop_runtime must return true.
    client
        .send(json!({
            "type": "session.can_stop_runtime",
            "requestId": "stop-idle",
            "sessionId": "sess-a"
        }))
        .await;
    let can_stop_idle = client
        .wait_for(Duration::from_secs(5), |f| {
            matches!(f, IpcOutbound::CanStopRuntime { request_id, .. } if request_id == "stop-idle")
        })
        .await;
    assert!(matches!(
        can_stop_idle,
        IpcOutbound::CanStopRuntime { can_stop: true, .. }
    ));

    // Close sess-a and warm-reopen under a new IPC sessionId referencing the same persistence ID.
    client
        .send(json!({
            "type": "session.close",
            "requestId": "close-a",
            "sessionId": "sess-a"
        }))
        .await;
    client
        .wait_for(Duration::from_secs(5), |f| {
            matches!(f, IpcOutbound::RequestCompleted { request_id } if request_id == "close-a")
        })
        .await;

    client
        .send(json!({
            "type": "session.open",
            "requestId": "reopen-a",
            "sessionId": "sess-a-reopen",
            "history": "replay",
            "persistence": {
                "version": 1,
                "data": { "sessionId": persist_a }
            },
            "config": {
                "cwd": cwd.path().display().to_string(),
                "env": {},
                "mcpServers": {},
                "model": "byr/deepseek-v4.1-flash-coder",
                "mode": "auto",
                "persist": true
            }
        }))
        .await;

    let mut replayed_steer = false;
    let mut replayed_final = false;
    loop {
        match client.recv_frame(Duration::from_secs(5)).await {
            IpcOutbound::Event {
                session_id,
                payload:
                    SessionEventPayload::TimelineItem {
                        item: IpcTimelineItem::UserMessage { text, .. },
                    },
                ..
            } if session_id == "sess-a-reopen" && text.contains("Focus on steer note") => {
                replayed_steer = true;
            }
            IpcOutbound::Event {
                session_id,
                payload:
                    SessionEventPayload::TimelineItem {
                        item: IpcTimelineItem::AssistantMessage { text, .. },
                    },
                ..
            } if session_id == "sess-a-reopen"
                && text.contains("Session A complete after steer") =>
            {
                replayed_final = true;
            }
            IpcOutbound::Event {
                session_id,
                payload: SessionEventPayload::SessionReady { .. },
                ..
            } if session_id == "sess-a-reopen" => break,
            _ => {}
        }
    }
    assert!(replayed_steer, "warm reopen must replay steered user message");
    assert!(replayed_final, "warm reopen must replay final assistant message");

    let (status, frames, stderr) = client.finish_with_eof(Duration::from_secs(5)).await;
    assert!(status.success(), "expected exit 0, got {status}; stderr:\n{stderr}");

    // Ensure session.can_stop_runtime NEVER emitted request.completed.
    assert!(!frames.iter().any(|f| {
        matches!(
            f,
            IpcOutbound::RequestCompleted { request_id }
                if request_id == "stop-busy" || request_id == "stop-idle"
        )
    }));
}

#[cfg(unix)]
#[tokio::test]
async fn serve_stdio_sigterm_exits_cleanly() {
    let transcripts = tempfile::tempdir().expect("transcripts tempdir");
    let server = MockResponsesServer::start(Arc::new(|_, _| MockResponse::Http {
        status: 500,
        body: "{}".to_string(),
    }))
    .await;

    let mut client = StdioClient::spawn(&server.url(), transcripts.path(), "info");
    client
        .send(json!({
            "type": "initialize",
            "requestId": "init-sig",
            "protocolVersion": 1,
            "capabilities": []
        }))
        .await;
    client
        .wait_for(Duration::from_secs(5), |f| matches!(f, IpcOutbound::Initialized { .. }))
        .await;

    let pid = client.child.id().expect("child pid");
    let kill_status = Command::new("kill")
        .args(["-TERM", &pid.to_string()])
        .status()
        .await
        .expect("invoke kill -TERM");
    assert!(kill_status.success(), "kill -TERM failed: {kill_status}");

    let status = tokio::time::timeout(Duration::from_secs(5), client.child.wait())
        .await
        .expect("timed out waiting for SIGTERM shutdown")
        .expect("wait on child");
    assert!(status.success(), "expected clean exit 0 on SIGTERM, got {status}");
}

#[tokio::test]
async fn exec_end_to_end_tool_call_and_metrics() {
    let cwd = tempfile::tempdir().expect("cwd tempdir");
    let step = Arc::new(AtomicUsize::new(0));
    let step_h = Arc::clone(&step);

    let server = MockResponsesServer::start(Arc::new(move |req, _| {
        let n = step_h.fetch_add(1, Ordering::SeqCst);
        if n == 0 {
            MockResponse::Sse(sse_function_call(
                "resp_e1",
                "fc_e1",
                "call_e1",
                "bash",
                &json!({ "command": "echo EXEC_TOOL_OK" }),
                1000,
                800,
                20,
            ))
        } else {
            let input_str = serde_json::to_string(&req.body_json()["input"]).unwrap();
            assert!(input_str.contains("EXEC_TOOL_OK"));
            MockResponse::Sse(sse_message(
                "resp_e2",
                "msg_e2",
                "Final exec answer",
                1000,
                800,
                50,
            ))
        }
    }))
    .await;

    let output = Command::new(BIN)
        .args([
            "exec",
            "--cwd",
            &cwd.path().display().to_string(),
            "--upstream",
            &server.url(),
            "--bili",
            "off",
            "--mode",
            "auto",
            "Run a quick check",
        ])
        .env("RWORKER_API_KEY", "test-key-not-real")
        .output()
        .await
        .expect("run rworker exec");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "exec failed: stdout={stdout}\nstderr={stderr}");
    assert!(stdout.contains("Final exec answer"), "missing final text in stdout: {stdout}");
    assert!(stderr.contains("[tool:completed]"), "missing tool activity in stderr: {stderr}");
    assert!(stderr.contains("Cache: 80.0%"), "missing cache hit metric in stderr: {stderr}");
}

#[tokio::test]
async fn exec_json_mode_and_error_exit_code() {
    let cwd = tempfile::tempdir().expect("cwd tempdir");
    let server_ok = MockResponsesServer::start(Arc::new(|_, _| {
        MockResponse::Sse(sse_message("resp_j", "msg_j", "json ok", 100, 50, 10))
    }))
    .await;

    let out_ok = Command::new(BIN)
        .args([
            "exec",
            "--cwd",
            &cwd.path().display().to_string(),
            "--upstream",
            &server_ok.url(),
            "--bili",
            "off",
            "--json",
            "Say hi",
        ])
        .env("RWORKER_API_KEY", "test-key-not-real")
        .output()
        .await
        .expect("run rworker exec --json");
    assert!(out_ok.status.success());
    let stdout = String::from_utf8_lossy(&out_ok.stdout);
    let mut saw_completed = false;
    for line in stdout.lines().filter(|l| !l.trim().is_empty()) {
        let frame: IpcOutbound = serde_json::from_str(line)
            .unwrap_or_else(|e| panic!("invalid NDJSON line in exec --json: {e}\n{line}"));
        if matches!(
            frame,
            IpcOutbound::Event {
                payload: SessionEventPayload::TurnState { state, .. },
                ..
            } if state == "completed"
        ) {
            saw_completed = true;
        }
    }
    assert!(saw_completed, "expected turn.state(completed) in exec --json output");

    let server_err = MockResponsesServer::start(Arc::new(|_, _| MockResponse::Http {
        status: 400,
        body: r#"{"error":{"code":"bad_request","message":"mock failure"}}"#.to_string(),
    }))
    .await;

    let out_err = Command::new(BIN)
        .args([
            "exec",
            "--cwd",
            &cwd.path().display().to_string(),
            "--upstream",
            &server_err.url(),
            "--bili",
            "off",
            "Fail me",
        ])
        .env("RWORKER_API_KEY", "test-key-not-real")
        .output()
        .await
        .expect("run failing rworker exec");
    assert!(
        !out_err.status.success(),
        "expected non-zero exit code on upstream error"
    );
}

#[tokio::test]
async fn catalog_outputs_valid_json_without_anthropic() {
    let out = Command::new(BIN)
        .args(["catalog"])
        .output()
        .await
        .expect("run rworker catalog");
    assert!(out.status.success());
    let val: Value = serde_json::from_slice(&out.stdout).expect("catalog must be valid JSON");
    let models = val["models"].as_array().expect("catalog.models must be an array");
    assert!(!models.is_empty());
    assert!(models.iter().all(|m| {
        let id = m["id"].as_str().unwrap_or("");
        !id.starts_with("anthropic/")
    }));
}
