#![cfg(unix)]

mod common;

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use common::{assert_error, assert_success, make_call, make_ctx, process_alive};
use rworker_tools::{
    run_shell_command, BuiltInToolRegistry, DEFAULT_BASH_TIMEOUT_MS, KILL_GRACE,
    MAX_BASH_TIMEOUT_MS,
};
use rworker_wire::{IpcToolCallDetail, ProgressSink, ToolProgressEvent};
use serde_json::json;
use tokio_util::sync::CancellationToken;

fn read_pid(path: &Path) -> Option<i32> {
    fs::read_to_string(path)
        .ok()
        .and_then(|text| text.trim().parse::<i32>().ok())
        .filter(|pid| *pid > 0)
}

async fn wait_for_pid_file(path: &Path) -> i32 {
    for _ in 0..250 {
        if let Some(pid) = read_pid(path) {
            return pid;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("pid file was never written: {}", path.display());
}

#[tokio::test]
async fn shell_constants_match_contract() {
    assert_eq!(DEFAULT_BASH_TIMEOUT_MS, 120_000);
    assert_eq!(MAX_BASH_TIMEOUT_MS, 600_000);
    assert_eq!(KILL_GRACE, Duration::from_secs(2));
}

#[tokio::test]
async fn shell_captures_streams_env_cwd_and_progress_with_null_stdin() {
    let dir = tempfile::tempdir().expect("cwd");
    let cwd = dir.path();
    fs::write(cwd.join("marker.txt"), "marker").unwrap();
    let mut env = BTreeMap::new();
    env.insert("RW_TEST_ENV".to_string(), "value-42".to_string());

    let result = run_shell_command(
        "printf 'out-%s' \"$RW_TEST_ENV\"; printf 'err-%s' \"$RW_TEST_ENV\" >&2; test -f marker.txt && printf ' cwd-ok'; exit 7",
        cwd,
        &env,
        5_000,
        CancellationToken::new(),
        "cid-basic",
        None,
    )
    .await
    .expect("shell should run");
    assert_eq!(result.stdout, "out-value-42 cwd-ok");
    assert_eq!(result.stderr, "err-value-42");
    assert_eq!(result.exit_code, Some(7));
    assert!(!result.timed_out);
    assert!(!result.canceled);

    // Progress sink receives stdout/stderr chunks tagged with the call id.
    let captured: Arc<Mutex<Vec<(String, String)>>> = Arc::new(Mutex::new(Vec::new()));
    let captured_for_sink = captured.clone();
    let sink: ProgressSink = Arc::new(move |event: ToolProgressEvent| {
        let ToolProgressEvent::OutputChunk { call_id, chunk } = event;
        captured_for_sink.lock().unwrap().push((call_id, chunk));
    });
    let streamed = run_shell_command(
        "printf hello; printf world >&2",
        cwd,
        &env,
        5_000,
        CancellationToken::new(),
        "cid-progress",
        Some(sink),
    )
    .await
    .expect("shell with progress");
    assert_eq!(streamed.exit_code, Some(0));
    let events = captured.lock().unwrap().clone();
    assert!(!events.is_empty(), "expected progress chunks");
    assert!(events.iter().all(|(call_id, _)| call_id == "cid-progress"));
    let joined: String = events.iter().map(|(_, chunk)| chunk.as_str()).collect();
    assert!(joined.contains("hello"), "joined chunks: {joined:?}");
    assert!(joined.contains("world"), "joined chunks: {joined:?}");

    // stdin is Stdio::null(): `cat` sees EOF immediately instead of hanging.
    let started = Instant::now();
    let cat = run_shell_command(
        "cat",
        cwd,
        &env,
        2_000,
        CancellationToken::new(),
        "cid-stdin",
        None,
    )
    .await
    .expect("cat with null stdin");
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_millis(1_500),
        "cat hung waiting for stdin: {elapsed:?}"
    );
    assert_eq!(cat.stdout, "");
    assert_eq!(cat.exit_code, Some(0));
    assert!(!cat.timed_out);
    assert!(!cat.canceled);

    // Spawning in a missing directory is reported as an I/O error.
    let missing_cwd = cwd.join("does-not-exist");
    let err = run_shell_command(
        "true",
        &missing_cwd,
        &env,
        1_000,
        CancellationToken::new(),
        "cid-missing",
        None,
    )
    .await;
    assert!(err.is_err());
}

#[tokio::test]
async fn shell_timeout_kills_shell_and_background_children() {
    let dir = tempfile::tempdir().expect("cwd");
    let cwd = dir.path();
    let cmd = "echo $$ > shell.pid; sleep 60 & echo $! > child.pid; wait";

    let started = Instant::now();
    let result = run_shell_command(
        cmd,
        cwd,
        &BTreeMap::new(),
        500,
        CancellationToken::new(),
        "cid-timeout",
        None,
    )
    .await
    .expect("shell timeout run");
    let elapsed = started.elapsed();
    assert!(result.timed_out);
    assert!(!result.canceled);
    assert!(
        elapsed >= Duration::from_millis(450),
        "timed out too early: {elapsed:?}"
    );
    assert!(
        elapsed < Duration::from_secs(6),
        "process-group teardown took too long: {elapsed:?}"
    );

    let shell_pid = read_pid(&cwd.join("shell.pid")).expect("shell pid file");
    let child_pid = read_pid(&cwd.join("child.pid")).expect("child pid file");
    assert!(
        !process_alive(shell_pid),
        "shell process {shell_pid} survived timeout"
    );
    assert!(
        !process_alive(child_pid),
        "background child {child_pid} survived timeout"
    );
}

#[tokio::test]
async fn shell_cancel_kills_inner_shell_and_grandchild_process_group() {
    let dir = tempfile::tempdir().expect("cwd");
    let cwd = dir.path();
    // Mirrors the required acceptance case: a shell running
    // `sh -c "sleep 60 & wait"` with a grandchild process in the group.
    let cmd =
        "echo $$ > outer.pid; sh -c 'echo $$ > inner.pid; sleep 60 & echo $! > sleep.pid; wait'";

    let token = CancellationToken::new();
    let task_token = token.clone();
    let task_cmd = cmd.to_string();
    let task_cwd = cwd.to_path_buf();
    let handle = tokio::spawn(async move {
        run_shell_command(
            &task_cmd,
            &task_cwd,
            &BTreeMap::new(),
            30_000,
            task_token,
            "cid-cancel",
            None,
        )
        .await
    });

    let outer_pid = wait_for_pid_file(&cwd.join("outer.pid")).await;
    let inner_pid = wait_for_pid_file(&cwd.join("inner.pid")).await;
    let sleep_pid = wait_for_pid_file(&cwd.join("sleep.pid")).await;
    assert!(process_alive(outer_pid), "outer shell should be running");
    assert!(process_alive(inner_pid), "inner sh should be running");
    assert!(
        process_alive(sleep_pid),
        "sleep grandchild should be running"
    );

    let started = Instant::now();
    token.cancel();
    let joined = tokio::time::timeout(Duration::from_secs(8), handle)
        .await
        .expect("cancel teardown deadline")
        .expect("shell task join")
        .expect("shell command result");
    let elapsed = started.elapsed();

    assert!(joined.canceled, "expected canceled result: {joined:?}");
    assert!(!joined.timed_out, "cancel must not be reported as timeout");
    assert!(
        elapsed < Duration::from_secs(6),
        "cancel process-group teardown took too long: {elapsed:?}"
    );
    assert!(
        !process_alive(outer_pid),
        "outer shell {outer_pid} survived cancellation"
    );
    assert!(
        !process_alive(inner_pid),
        "inner sh {inner_pid} survived cancellation"
    );
    assert!(
        !process_alive(sleep_pid),
        "sleep grandchild {sleep_pid} survived cancellation"
    );
}

#[tokio::test]
async fn shell_timeout_escalates_to_sigkill_after_grace_when_sigterm_ignored() {
    let dir = tempfile::tempdir().expect("cwd");
    let cwd = dir.path();
    // SIG_IGN for SIGTERM is inherited by the background sleep, forcing the
    // SIGTERM -> 2s grace -> SIGKILL escalation path.
    let cmd =
        "echo $$ > stubborn-shell.pid; trap '' TERM; sleep 60 & echo $! > stubborn-child.pid; wait";

    let started = Instant::now();
    let result = run_shell_command(
        cmd,
        cwd,
        &BTreeMap::new(),
        300,
        CancellationToken::new(),
        "cid-sigkill",
        None,
    )
    .await
    .expect("stubborn shell run");
    let elapsed = started.elapsed();
    assert!(result.timed_out);
    assert!(!result.canceled);
    assert!(
        elapsed >= Duration::from_millis(1_900),
        "expected ~2s SIGTERM grace before SIGKILL, got {elapsed:?}"
    );
    assert!(
        elapsed < Duration::from_secs(7),
        "SIGKILL escalation took too long: {elapsed:?}"
    );

    let shell_pid = read_pid(&cwd.join("stubborn-shell.pid")).expect("shell pid");
    let child_pid = read_pid(&cwd.join("stubborn-child.pid")).expect("child pid");
    assert!(
        !process_alive(shell_pid),
        "SIGTERM-ignoring shell {shell_pid} survived SIGKILL"
    );
    assert!(
        !process_alive(child_pid),
        "SIGTERM-ignoring child {child_pid} survived SIGKILL"
    );
}

#[tokio::test]
async fn registry_bash_defaults_reports_exit_timeout_and_cancel() {
    let cwd_dir = tempfile::tempdir().expect("cwd");
    let spill_dir = tempfile::tempdir().expect("spill");
    let cwd = cwd_dir.path();
    let ctx = make_ctx(cwd, spill_dir.path(), "session-bash");
    let registry = BuiltInToolRegistry::new();

    let ok = registry
        .execute(
            &make_call("bash", json!({"command": "printf 'bash-ok'"})),
            &ctx,
        )
        .await;
    assert_success(&ok, "bash printf");
    assert_eq!(ok.output, "bash-ok");
    match &ok.detail {
        IpcToolCallDetail::Shell {
            command,
            cwd: detail_cwd,
            output,
            exit_code,
        } => {
            assert_eq!(command, "printf 'bash-ok'");
            assert_eq!(detail_cwd.as_deref(), Some(cwd.to_string_lossy().as_ref()));
            assert_eq!(output.as_deref(), Some("bash-ok"));
            assert_eq!(*exit_code, Some(0));
        }
        other => panic!("unexpected detail: {other:?}"),
    }

    let failing = registry
        .execute(&make_call("bash", json!({"command": "exit 3"})), &ctx)
        .await;
    assert_error(&failing, "bash nonzero exit");
    assert!(failing.output.contains("[exit code: 3]"));
    assert!(matches!(
        failing.detail,
        IpcToolCallDetail::Shell {
            exit_code: Some(3),
            ..
        }
    ));

    let started = Instant::now();
    let timed_out = registry
        .execute(
            &make_call("bash", json!({"command": "sleep 60", "timeout_ms": 250})),
            &ctx,
        )
        .await;
    let elapsed = started.elapsed();
    assert_error(&timed_out, "bash timeout");
    assert!(timed_out
        .output
        .contains("[command timed out after 250 ms]"));
    assert!(elapsed < Duration::from_secs(6));

    // Cancel token already canceled before execution.
    let cancel_ctx = make_ctx(cwd, spill_dir.path(), "session-cancel");
    cancel_ctx.cancel.cancel();
    let started = Instant::now();
    let canceled = registry
        .execute(
            &make_call("bash", json!({"command": "sleep 60"})),
            &cancel_ctx,
        )
        .await;
    assert_error(&canceled, "bash canceled");
    assert!(canceled.output.contains("[command canceled]"));
    assert!(
        started.elapsed() < Duration::from_secs(6),
        "canceled bash should return promptly"
    );
}

#[tokio::test]
async fn registry_bash_large_output_truncates_shell_detail_and_spills() {
    let cwd_dir = tempfile::tempdir().expect("cwd");
    let spill_dir = tempfile::tempdir().expect("spill");
    let cwd = cwd_dir.path();
    let ctx = make_ctx(cwd, spill_dir.path(), "session-big-bash");
    let registry = BuiltInToolRegistry::new();
    let command = "i=0; while [ \"$i\" -lt 1200 ]; do printf 'bash-line-%04d-%s\\n' \"$i\" 'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx'; i=$((i+1)); done";

    let call = common::make_call_with_id("bash", json!({"command": command}), "large-bash");
    let result = registry.execute(&call, &ctx).await;
    assert_success(&result, "large bash output");
    assert!(result.output.contains("output truncated"));
    match &result.detail {
        IpcToolCallDetail::Shell {
            output: Some(detail),
            exit_code,
            ..
        } => {
            assert_eq!(*exit_code, Some(0));
            assert_eq!(detail, &result.output);
            let detail_chars = detail.chars().count();
            assert_eq!(detail_chars, result.output.chars().count());
            assert!(
                detail_chars <= ctx.spill.max_tool_output_chars + 512,
                "shell detail too large: {detail_chars}"
            );
        }
        other => panic!("unexpected detail: {other:?}"),
    }
    let spill_path = spill_dir
        .path()
        .join("session-big-bash")
        .join("large-bash.log");
    assert!(result.output.contains(&spill_path.display().to_string()));
    assert!(result.output.contains("1200 lines total"));
    let spilled = fs::read_to_string(&spill_path).expect("spill log exists");
    assert!(spilled.contains("bash-line-0000-"));
    assert!(spilled.contains("bash-line-1199-"));
    assert!(spilled.chars().count() > 32_000);
    assert!(result.truncated);
    assert_eq!(
        result.spill_path.as_deref(),
        Some(spill_path.to_string_lossy().as_ref())
    );
}

#[tokio::test]
async fn shell_supports_bashisms_and_preserves_multibyte_utf8_across_chunks() {
    let dir = tempfile::tempdir().expect("cwd");
    let cwd = dir.path();
    let spill_dir = tempfile::tempdir().expect("spill");
    let ctx = make_ctx(cwd, spill_dir.path(), "session-utf8");
    let registry = BuiltInToolRegistry::new();

    // Emit >24 KiB of 3-byte UTF-8 characters so reads straddle 8 KiB buffers.
    let res = run_shell_command(
        "if [[ -n \"${BASH_VERSION:-}\" ]]; then printf 'bash-yes\\n'; fi; i=0; while [ \"$i\" -lt 300 ]; do printf '你好世界你好世界你好世界你好世界你好世界你好世界你好世界你好世界\\n'; i=$((i+1)); done",
        cwd,
        &BTreeMap::new(),
        10_000,
        CancellationToken::new(),
        "cid-utf8",
        None,
    )
    .await
    .expect("utf8 shell run");
    assert_eq!(res.exit_code, Some(0));
    assert!(
        !res.stdout.contains('\u{FFFD}'),
        "spurious replacement char in stdout"
    );
    assert!(
        !res.combined.contains('\u{FFFD}'),
        "spurious replacement char in combined"
    );
    if Path::new("/bin/bash").is_file() || Path::new("/usr/bin/bash").is_file() {
        assert!(res.stdout.starts_with("bash-yes\n"));
    }

    // Interleaved stdout/stderr ordering is preserved in bash tool output.
    let interleaved = registry
        .execute(
            &make_call(
                "bash",
                json!({"command": "printf 'step1\\n'; sleep 0.05; printf 'err2\\n' >&2; sleep 0.05; printf 'step3\\n'"}),
            ),
            &ctx,
        )
        .await;
    assert_success(&interleaved, "interleaved bash");
    let p1 = interleaved.output.find("step1").expect("step1");
    let p2 = interleaved.output.find("err2").expect("err2");
    let p3 = interleaved.output.find("step3").expect("step3");
    assert!(p1 < p2 && p2 < p3, "expected chronological interleaving: {:?}", interleaved.output);
}
