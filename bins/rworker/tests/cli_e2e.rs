mod common;

use std::collections::HashMap;
use std::process::Stdio;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use common::{
    sse_chat_message, sse_function_call, sse_message, MockResponse, MockResponsesServer,
};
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
async fn exec_chat_completions_cli_and_env_protocol() {
    let cwd = tempfile::tempdir().expect("cwd tempdir");
    let server = MockResponsesServer::start(Arc::new(|req, index| {
        assert_eq!(req.path, "/v1/chat/completions");
        let body = req.body_json();
        assert_eq!(body["stream"], true);
        assert_eq!(body["stream_options"]["include_usage"], true);
        assert!(body["messages"].is_array());
        assert!(body.get("input").is_none());
        assert!(body.get("instructions").is_none());
        MockResponse::Sse(sse_chat_message(
            &format!("chat_exec_{index}"),
            "Chat exec answer",
            100,
            50,
            10,
        ))
    }))
    .await;

    for use_env in [false, true] {
        let mut command = Command::new(BIN);
        command.args([
            "exec",
            "--cwd",
            &cwd.path().display().to_string(),
            "--upstream",
            &server.url(),
            "--bili",
            "off",
            "Say hello with Chat",
        ]);
        if use_env {
            command.env("RWORKER_API_PROTOCOL", "chat_completions");
        } else {
            command.args(["--api-protocol", "chat-completions"]);
            command.env("RWORKER_API_PROTOCOL", "responses");
        }
        let output = command
            .env("RWORKER_API_KEY", "test-key-not-real")
            .output()
            .await
            .expect("run rworker exec using Chat Completions");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success() && stdout.contains("Chat exec answer"),
            "Chat exec failed (use_env={use_env}): stdout={stdout}\nstderr={stderr}"
        );
    }
    assert_eq!(server.requests().len(), 2);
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

#[tokio::test]
async fn catalog_broken_pipe_exits_cleanly() {
    let mut child = Command::new(BIN)
        .args(["catalog"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn rworker catalog");

    let mut stdout = child.stdout.take().expect("piped stdout");
    let mut stderr = child.stderr.take().expect("piped stderr");

    let mut first_line = String::new();
    let mut reader = BufReader::new(&mut stdout);
    let n = reader.read_line(&mut first_line).await.expect("read first line");
    assert!(n > 0, "expected catalog output");
    // Drop stdout immediately to trigger BrokenPipe on the remaining JSON payload.
    drop(reader);
    drop(stdout);

    let mut err_buf = String::new();
    let _ = stderr.read_to_string(&mut err_buf).await;
    let status = tokio::time::timeout(Duration::from_secs(5), child.wait())
        .await
        .expect("catalog timed out after BrokenPipe")
        .expect("wait on catalog");
    assert!(
        status.success(),
        "expected exit 0 on BrokenPipe, got {status}; stderr:\n{err_buf}"
    );
    assert!(
        !err_buf.contains("Broken pipe"),
        "BrokenPipe should be handled silently, stderr:\n{err_buf}"
    );
}

#[tokio::test]
async fn doctor_health_redaction_bili_off_and_transcripts_env() {
    let secret_rw = "sk-rworker-secret-MUST-NOT-LEAK-111";
    let secret_oai = "sk-openai-secret-MUST-NOT-LEAK-222";
    let custom_transcripts = tempfile::tempdir().expect("transcripts tempdir");
    let custom_dir_str = custom_transcripts.path().display().to_string();

    // 1. Healthy mock /__bili/stats -> exit 0, text + JSON, redaction + RWORKER_TRANSCRIPTS_DIR.
    let ok_server = MockResponsesServer::start(Arc::new(|req, _| {
        assert_eq!(req.path, "/__bili/stats");
        MockResponse::Http {
            status: 200,
            body: r#"{"ok":true,"requests":7}"#.to_string(),
        }
    }))
    .await;

    let out_text = Command::new(BIN)
        .args([
            "doctor",
            "--upstream",
            "https://llmgw.byr.ink",
            "--bili",
            &ok_server.url(),
        ])
        .env("RWORKER_API_KEY", secret_rw)
        .env("OPENAI_API_KEY", secret_oai)
        .env("RWORKER_TRANSCRIPTS_DIR", &custom_dir_str)
        .output()
        .await
        .expect("run rworker doctor text");
    let text_out = String::from_utf8_lossy(&out_text.stdout);
    let text_err = String::from_utf8_lossy(&out_text.stderr);
    assert!(
        out_text.status.success(),
        "doctor 200 failed: stdout={text_out}\nstderr={text_err}"
    );
    assert!(text_out.contains("http_200"), "missing http_200: {text_out}");
    assert!(text_out.contains("[SET]"), "missing redacted [SET]: {text_out}");
    assert!(
        text_out.contains(&custom_dir_str),
        "doctor should honor RWORKER_TRANSCRIPTS_DIR: {text_out}"
    );
    assert!(!text_out.contains(secret_rw) && !text_err.contains(secret_rw));
    assert!(!text_out.contains(secret_oai) && !text_err.contains(secret_oai));

    let out_json = Command::new(BIN)
        .args([
            "doctor",
            "--upstream",
            "https://llmgw.byr.ink",
            "--bili",
            &ok_server.url(),
            "--json",
        ])
        .env("RWORKER_API_KEY", secret_rw)
        .env("OPENAI_API_KEY", secret_oai)
        .env("RWORKER_TRANSCRIPTS_DIR", &custom_dir_str)
        .output()
        .await
        .expect("run rworker doctor --json");
    let json_out = String::from_utf8_lossy(&out_json.stdout);
    let json_err = String::from_utf8_lossy(&out_json.stderr);
    assert!(
        out_json.status.success(),
        "doctor --json failed: stdout={json_out}\nstderr={json_err}"
    );
    let parsed: Value = serde_json::from_str(&json_out).expect("doctor --json valid JSON");
    assert_eq!(parsed["ok"], true);
    assert_eq!(parsed["biliStats"]["status"], "http_200");
    assert_eq!(parsed["transcriptsDir"], custom_dir_str);
    assert_eq!(parsed["env"]["RWORKER_API_KEY"], "[SET]");
    assert_eq!(parsed["env"]["OPENAI_API_KEY"], "[SET]");
    assert!(!json_out.contains(secret_rw) && !json_err.contains(secret_rw));
    assert!(!json_out.contains(secret_oai) && !json_err.contains(secret_oai));

    // 2. Unhealthy mock /__bili/stats (HTTP 500) -> non-zero exit code.
    let err_server = MockResponsesServer::start(Arc::new(|_, _| MockResponse::Http {
        status: 500,
        body: r#"{"error":"boom"}"#.to_string(),
    }))
    .await;
    let out_fail = Command::new(BIN)
        .args([
            "doctor",
            "--upstream",
            "https://llmgw.byr.ink",
            "--bili",
            &err_server.url(),
            "--json",
        ])
        .output()
        .await
        .expect("run failing rworker doctor");
    assert!(!out_fail.status.success(), "expected non-zero exit on 500");
    let parsed_fail: Value =
        serde_json::from_slice(&out_fail.stdout).expect("failing doctor --json valid JSON");
    assert_eq!(parsed_fail["ok"], false);
    assert_eq!(parsed_fail["biliStats"]["status"], "http_500");

    // 3. --bili off -> exit 0, disabled.
    let out_off = Command::new(BIN)
        .args([
            "doctor",
            "--upstream",
            "https://llmgw.byr.ink",
            "--bili",
            "off",
            "--json",
        ])
        .output()
        .await
        .expect("run doctor --bili off");
    assert!(out_off.status.success());
    let parsed_off: Value =
        serde_json::from_slice(&out_off.stdout).expect("doctor --bili off valid JSON");
    assert_eq!(parsed_off["ok"], true);
    assert_eq!(parsed_off["biliStats"]["status"], "disabled");
}

#[tokio::test]
async fn doctor_chat_completions_cli_and_env_endpoint() {
    let cli = Command::new(BIN)
        .args([
            "doctor",
            "--upstream",
            "https://api.openai.com/v1/chat/completions",
            "--api-protocol",
            "chat-completions",
            "--bili",
            "off",
            "--json",
        ])
        .env("RWORKER_API_PROTOCOL", "responses")
        .output()
        .await
        .expect("run Chat doctor CLI");
    assert!(cli.status.success(), "stderr={}", String::from_utf8_lossy(&cli.stderr));
    let parsed: Value = serde_json::from_slice(&cli.stdout).expect("Chat doctor JSON");
    assert_eq!(parsed["apiProtocol"], "chat-completions");
    assert_eq!(
        parsed["resolvedEndpoint"],
        "https://api.openai.com/v1/chat/completions"
    );
    assert!(parsed["resolvedResponsesEndpoint"].is_null());
    assert_eq!(parsed["env"]["RWORKER_API_PROTOCOL"], "responses");

    let env = Command::new(BIN)
        .args([
            "doctor",
            "--upstream",
            "https://api.openai.com/v1",
            "--bili",
            "off",
            "--json",
        ])
        .env("RWORKER_API_PROTOCOL", "chat_completions")
        .output()
        .await
        .expect("run Chat doctor via env");
    assert!(env.status.success(), "stderr={}", String::from_utf8_lossy(&env.stderr));
    let parsed: Value = serde_json::from_slice(&env.stdout).expect("Chat doctor env JSON");
    assert_eq!(
        parsed["resolvedEndpoint"],
        "https://api.openai.com/v1/chat/completions"
    );
}

#[tokio::test]
async fn serve_stdio_explicit_shutdown_during_active_turn_is_fast() {
    for with_request_id in [true, false] {
        let cwd = tempfile::tempdir().expect("cwd tempdir");
        let transcripts = tempfile::tempdir().expect("transcripts tempdir");
        let server = MockResponsesServer::start(Arc::new(|_, _| {
            MockResponse::Sse(sse_function_call(
                "resp_sd",
                "fc_sd",
                "call_sd",
                "bash",
                &json!({ "command": "sleep 5 && echo SHOULD_BE_CANCELED" }),
                100,
                0,
                10,
            ))
        }))
        .await;

        let mut client = StdioClient::spawn(&server.url(), transcripts.path(), "info");
        client
            .send(json!({
                "type": "initialize",
                "requestId": "init-sd",
                "protocolVersion": 1,
                "capabilities": ["prompt.message"]
            }))
            .await;
        client
            .wait_for(Duration::from_secs(5), |f| {
                matches!(f, IpcOutbound::Initialized { .. })
            })
            .await;

        client
            .send(json!({
                "type": "session.open",
                "requestId": "open-sd",
                "sessionId": "s-sd",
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
                "sessionId": "s-sd",
                "clientMessageId": "p-sd",
                "input": { "type": "message", "content": [{ "type": "text", "text": "Sleep long" }] }
            }))
            .await;
        client
            .wait_for(Duration::from_secs(5), |f| {
                matches!(
                    f,
                    IpcOutbound::Event {
                        payload: SessionEventPayload::TimelineItem {
                            item: IpcTimelineItem::ToolCall { .. }
                        },
                        ..
                    }
                )
            })
            .await;

        let start = tokio::time::Instant::now();
        if with_request_id {
            client
                .send(json!({ "type": "shutdown", "requestId": "sd-req-1" }))
                .await;
            client
                .wait_for(Duration::from_millis(1400), |f| {
                    matches!(f, IpcOutbound::RequestCompleted { request_id } if request_id == "sd-req-1")
                })
                .await;
        } else {
            client.send(json!({ "type": "shutdown" })).await;
        }

        let status = tokio::time::timeout(Duration::from_millis(1400), client.child.wait())
            .await
            .expect("shutdown exceeded 1400ms budget")
            .expect("wait on child");
        let elapsed = start.elapsed();
        assert!(
            status.success(),
            "expected exit 0 on explicit shutdown (with_request_id={with_request_id}), got {status}"
        );
        assert!(
            elapsed < Duration::from_millis(1500),
            "shutdown took {elapsed:?}, exceeding plugin 1500ms budget"
        );
    }
}

#[tokio::test]
async fn serve_stdio_same_session_causal_ordering() {
    let cwd = tempfile::tempdir().expect("cwd tempdir");
    let transcripts = tempfile::tempdir().expect("transcripts tempdir");
    let step_map: Arc<std::sync::Mutex<HashMap<String, usize>>> =
        Arc::new(std::sync::Mutex::new(HashMap::new()));
    let step_h = Arc::clone(&step_map);

    let server = MockResponsesServer::start(Arc::new(move |req, _| {
        let sid = req.header("x-session-id").unwrap_or("").to_string();
        let step = {
            let mut m = step_h.lock().expect("step map lock");
            let e = m.entry(sid.clone()).or_insert(0);
            let cur = *e;
            *e += 1;
            cur
        };
        if sid == "ord-steer" {
            if step == 0 {
                MockResponse::Sse(sse_function_call(
                    "resp_os1",
                    "fc_os1",
                    "call_os1",
                    "bash",
                    &json!({ "command": "sleep 0.15 && echo ORD_STEP1" }),
                    200,
                    0,
                    20,
                ))
            } else {
                let input_str = serde_json::to_string(&req.body_json()["input"]).unwrap();
                assert!(input_str.contains("ORD_STEP1"));
                assert!(input_str.contains("causal-steer-text"));
                MockResponse::Sse(sse_message("resp_os2", "msg_os2", "ord done", 250, 150, 15))
            }
        } else {
            MockResponse::Sse(sse_message(
                "resp_other",
                "msg_other",
                "unexpected",
                100,
                0,
                10,
            ))
        }
    }))
    .await;

    let mut client = StdioClient::spawn(&server.url(), transcripts.path(), "info");
    client
        .send(json!({
            "type": "initialize",
            "requestId": "init-ord",
            "protocolVersion": 1,
            "capabilities": ["prompt.message", "prompt.steer", "session.can_stop_runtime"]
        }))
        .await;
    client
        .wait_for(Duration::from_secs(5), |f| {
            matches!(f, IpcOutbound::Initialized { .. })
        })
        .await;

    // 1. Back-to-back session.open + session.prompt + session.steer in one pipe write.
    let batch1 = [
        json!({
            "type": "session.open",
            "requestId": "open-ord-1",
            "sessionId": "ord-steer",
            "history": "skip",
            "config": {
                "cwd": cwd.path().display().to_string(),
                "env": {},
                "mcpServers": {},
                "model": "byr/deepseek-v4.1-flash-coder",
                "mode": "auto",
                "persist": false
            }
        }),
        json!({
            "type": "session.prompt",
            "sessionId": "ord-steer",
            "clientMessageId": "p-ord-1",
            "input": { "type": "message", "content": [{ "type": "text", "text": "Run ord" }] }
        }),
        json!({
            "type": "session.steer",
            "sessionId": "ord-steer",
            "clientMessageId": "s-ord-1",
            "content": [{ "type": "text", "text": "causal-steer-text" }]
        }),
    ]
    .iter()
    .map(|v| serde_json::to_string(v).unwrap())
    .collect::<Vec<_>>()
    .join("\n");
    client.send_raw(&batch1).await;

    let mut prompt_turn_id = None;
    let mut steer_turn_id = None;
    let mut ord_done = false;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while !(prompt_turn_id.is_some() && steer_turn_id.is_some() && ord_done) {
        let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
        match client.recv_frame(rem).await {
            IpcOutbound::Event {
                session_id,
                payload:
                    SessionEventPayload::PromptResult {
                        client_message_id,
                        result,
                    },
                ..
            } if session_id == "ord-steer" => {
                if client_message_id == "p-ord-1" {
                    match result {
                        IpcPromptResult::Turn { turn_id } => prompt_turn_id = Some(turn_id),
                        other => panic!("expected Turn for p-ord-1, got {other:?}"),
                    }
                } else if client_message_id == "s-ord-1" {
                    match result {
                        IpcPromptResult::Steer { turn_id } => steer_turn_id = Some(turn_id),
                        other => panic!("expected Steer for s-ord-1, got {other:?}"),
                    }
                }
            }
            IpcOutbound::Event {
                session_id,
                payload: SessionEventPayload::TurnState { state, .. },
                ..
            } if session_id == "ord-steer" && state == "completed" => {
                ord_done = true;
            }
            _ => {}
        }
    }
    assert_eq!(prompt_turn_id, steer_turn_id, "steer must attach to prompt turn");

    // 2. Back-to-back session.open + session.prompt + session.cancel in one pipe write.
    let batch2 = [
        json!({
            "type": "session.open",
            "requestId": "open-ord-2",
            "sessionId": "ord-cancel",
            "history": "skip",
            "config": {
                "cwd": cwd.path().display().to_string(),
                "env": {},
                "mcpServers": {},
                "model": "byr/deepseek-v4.1-flash-coder",
                "mode": "auto",
                "persist": false
            }
        }),
        json!({
            "type": "session.prompt",
            "sessionId": "ord-cancel",
            "clientMessageId": "p-ord-2",
            "input": { "type": "message", "content": [{ "type": "text", "text": "Never start" }] }
        }),
        json!({
            "type": "session.cancel",
            "requestId": "cancel-ord-2",
            "sessionId": "ord-cancel"
        }),
    ]
    .iter()
    .map(|v| serde_json::to_string(v).unwrap())
    .collect::<Vec<_>>()
    .join("\n");
    client.send_raw(&batch2).await;

    let mut saw_cancel_completed = false;
    let mut saw_prompt_result = false;
    let deadline2 = tokio::time::Instant::now() + Duration::from_secs(5);
    while !(saw_cancel_completed && saw_prompt_result) {
        let rem = deadline2.saturating_duration_since(tokio::time::Instant::now());
        match client.recv_frame(rem).await {
            IpcOutbound::RequestCompleted { request_id } if request_id == "cancel-ord-2" => {
                saw_cancel_completed = true;
            }
            IpcOutbound::Event {
                session_id,
                payload:
                    SessionEventPayload::PromptResult {
                        client_message_id,
                        result,
                    },
                ..
            } if session_id == "ord-cancel" && client_message_id == "p-ord-2" => {
                assert!(
                    matches!(result, IpcPromptResult::Failed { .. }),
                    "expected canceled/failed prompt result for p-ord-2, got {result:?}"
                );
                saw_prompt_result = true;
            }
            _ => {}
        }
    }

    // 3. Back-to-back session.open + request.cancel in one pipe write.
    let batch3 = [
        json!({
            "type": "session.open",
            "requestId": "open-cancel-me",
            "sessionId": "ord-open-cancel",
            "history": "skip",
            "config": {
                "cwd": cwd.path().display().to_string(),
                "env": {},
                "mcpServers": {},
                "model": "byr/deepseek-v4.1-flash-coder",
                "mode": "auto",
                "persist": false
            }
        }),
        json!({
            "type": "request.cancel",
            "requestId": "open-cancel-me"
        }),
    ]
    .iter()
    .map(|v| serde_json::to_string(v).unwrap())
    .collect::<Vec<_>>()
    .join("\n");
    client.send_raw(&batch3).await;

    client
        .wait_for(Duration::from_secs(5), |f| {
            matches!(f, IpcOutbound::RequestFailed { request_id, .. } if request_id == "open-cancel-me")
        })
        .await;

    client
        .send(json!({
            "type": "session.can_stop_runtime",
            "requestId": "stop-after-ord",
            "sessionId": "ord-open-cancel"
        }))
        .await;
    let can_stop = client
        .wait_for(Duration::from_secs(5), |f| {
            matches!(f, IpcOutbound::CanStopRuntime { request_id, .. } if request_id == "stop-after-ord")
        })
        .await;
    assert!(matches!(
        can_stop,
        IpcOutbound::CanStopRuntime { can_stop: true, .. }
    ));

    let (status, _, stderr) = client.finish_with_eof(Duration::from_secs(5)).await;
    assert!(status.success(), "expected exit 0, got {status}; stderr:\n{stderr}");
}
