//! `rworker exec` headless single/multi-step tool-turn execution mode.

use std::collections::{BTreeMap, HashMap};
use std::io::{self, IsTerminal, Read, Write};
use std::time::Duration;

use anyhow::{bail, Context, Result};
use rworker_core::{
    format_elapsed, format_tokens, ResponsesDriverFactory, RuntimeManager, RuntimeOverrides,
};
use rworker_wire::{
    default_config_file, ApprovalDecision, HistoryReplayMode, IpcContentBlock, IpcError,
    IpcOutbound, IpcPromptInput, IpcPromptResult, IpcRequest, IpcSessionConfig, IpcTimelineItem,
    IpcToolCallDetail, IpcToolCallStatus, NormalizedUsage, SessionEventPayload,
    IPC_PROTOCOL_VERSION,
};
use tokio::sync::mpsc;
use uuid_fallback::new_session_id;

use crate::ExecArgs;

// Generates a unique session ID without requiring a direct `uuid` dependency in `bins/rworker`.
mod uuid_fallback {
    use std::time::{SystemTime, UNIX_EPOCH};

    pub fn new_session_id() -> String {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let pid = std::process::id();
        format!("exec-{pid}-{nanos:x}")
    }
}

#[derive(Default)]
struct AggregatedUsage {
    input_tokens: u64,
    cached_input_tokens: u64,
    output_tokens: u64,
    reasoning_tokens: u64,
    last_context_tokens: u64,
    saw_usage: bool,
}

impl AggregatedUsage {
    fn record(&mut self, u: &NormalizedUsage) {
        self.saw_usage = true;
        self.input_tokens = self.input_tokens.saturating_add(u.input_tokens);
        self.cached_input_tokens = self
            .cached_input_tokens
            .saturating_add(u.cached_input_tokens);
        self.output_tokens = self.output_tokens.saturating_add(u.output_tokens);
        self.reasoning_tokens = self.reasoning_tokens.saturating_add(u.reasoning_tokens);
        self.last_context_tokens = u.total_context_tokens;
    }

    fn cache_hit_pct(&self) -> Option<f64> {
        if self.input_tokens == 0 {
            None
        } else {
            Some((self.cached_input_tokens as f64 / self.input_tokens as f64) * 100.0)
        }
    }
}

fn read_prompt(args: &ExecArgs) -> Result<String> {
    if let Some(p) = args.prompt_flag.as_ref().or(args.prompt_arg.as_ref()) {
        if p.trim().is_empty() {
            bail!("prompt must not be empty");
        }
        return Ok(p.clone());
    }
    if io::stdin().is_terminal() {
        bail!("missing prompt: pass a positional PROMPT, --prompt <TEXT>, or pipe via stdin");
    }
    let mut buf = String::new();
    io::stdin()
        .read_to_string(&mut buf)
        .context("failed to read prompt from stdin")?;
    if buf.trim().is_empty() {
        bail!("prompt read from stdin is empty");
    }
    Ok(buf)
}

fn write_json_line(out: &mut impl Write, event: &IpcOutbound) -> Result<()> {
    serde_json::to_writer(&mut *out, event).context("failed to serialize outbound event")?;
    out.write_all(b"\n")?;
    out.flush()?;
    Ok(())
}

fn format_tool_summary(name: &str, detail: &IpcToolCallDetail) -> String {
    match detail {
        IpcToolCallDetail::Shell { command, .. } => {
            let short = truncate_inline(command, 120);
            format!("{name} `{short}`")
        }
        IpcToolCallDetail::Read { file_path, .. }
        | IpcToolCallDetail::Write { file_path, .. }
        | IpcToolCallDetail::Edit { file_path, .. } => format!("{name} {file_path}"),
        IpcToolCallDetail::Search { query, .. } => {
            format!("{name} `{}`", truncate_inline(query, 80))
        }
        IpcToolCallDetail::PlainText { label, .. } => match label {
            Some(l) => format!("{name} ({l})"),
            None => name.to_string(),
        },
        IpcToolCallDetail::Plan { .. } | IpcToolCallDetail::Unknown { .. } => name.to_string(),
    }
}

fn truncate_inline(text: &str, max_chars: usize) -> String {
    let one_line = text.replace('\n', " ");
    let trimmed = one_line.trim();
    if trimmed.chars().count() <= max_chars {
        trimmed.to_string()
    } else {
        let mut s: String = trimmed.chars().take(max_chars).collect();
        s.push_str("...");
        s
    }
}

fn print_usage_summary(usage: &AggregatedUsage, elapsed_ms: Option<u64>) {
    let mut err = io::stderr().lock();
    if let Some(ms) = elapsed_ms {
        let _ = write!(err, "[metrics] Elapsed: {}", format_elapsed(ms));
    } else {
        let _ = write!(err, "[metrics]");
    }
    if usage.saw_usage {
        let cache_str = match usage.cache_hit_pct() {
            Some(pct) => format!("{pct:.1}%"),
            None => "N/A".to_string(),
        };
        let _ = writeln!(
            err,
            " | Tokens: {} ↑ · {} ↓ (input={} cached={} output={} reasoning={} context={}) | Cache: {}",
            format_tokens(usage.input_tokens),
            format_tokens(usage.output_tokens),
            usage.input_tokens,
            usage.cached_input_tokens,
            usage.output_tokens,
            usage.reasoning_tokens,
            usage.last_context_tokens,
            cache_str,
        );
    } else {
        let _ = writeln!(err, " | Usage: unavailable");
    }
    let _ = err.flush();
}

pub async fn run_exec(args: ExecArgs) -> Result<()> {
    let prompt = read_prompt(&args)?;
    let cwd = match args.cwd {
        Some(dir) => dir,
        None => std::env::current_dir().context("failed to determine current directory")?,
    };
    let cwd_str = cwd
        .canonicalize()
        .unwrap_or_else(|_| cwd.clone())
        .display()
        .to_string();

    let temp_transcripts = tempfile_dir_path();
    let _ = std::fs::create_dir_all(&temp_transcripts);

    let (tx, mut rx) = mpsc::unbounded_channel::<IpcOutbound>();
    let config_file = args.config.unwrap_or_else(default_config_file);
    let overrides = RuntimeOverrides {
        upstream_base_url: args.upstream,
        bili_proxy_url: args.bili,
        api_protocol: args.api_protocol,
        default_model: args.model.clone(),
        config_file: Some(config_file),
        ..RuntimeOverrides::default()
    };

    let manager = RuntimeManager::with_options(
        temp_transcripts.clone(),
        tx,
        overrides,
        std::sync::Arc::new(ResponsesDriverFactory),
    )
    .context("failed to initialize RuntimeManager")?;

    let session_id = new_session_id();
    let open_req_id = "exec-open".to_string();

    manager
        .handle_request(IpcRequest::Initialize {
            request_id: "exec-init".to_string(),
            protocol_version: IPC_PROTOCOL_VERSION,
            capabilities: vec![
                "prompt.message".to_string(),
                "session.metrics".to_string(),
                "permission".to_string(),
            ],
            defaults: None,
        })
        .await;

    manager
        .handle_request(IpcRequest::SessionOpen {
            request_id: open_req_id.clone(),
            session_id: session_id.clone(),
            config: IpcSessionConfig {
                cwd: cwd_str,
                env: BTreeMap::new(),
                system_prompt: args.system_prompt,
                append_system_prompt: args.append_system_prompt,
                mcp_servers: BTreeMap::new(),
                tool_policy: None,
                model: args.model,
                mode: Some(args.mode),
                thinking_option: args.thinking,
                provider_options: BTreeMap::new(),
                title: Some("rworker exec".to_string()),
                persist: false,
            },
            persistence: None,
            history: HistoryReplayMode::Skip,
        })
        .await;

    let mut prompt_sent = false;
    let mut printed_assistant: HashMap<String, String> = HashMap::new();
    let mut tool_statuses: HashMap<String, IpcToolCallStatus> = HashMap::new();
    let mut saw_assistant_output = false;
    let mut last_char_was_newline = true;
    let mut usage = AggregatedUsage::default();
    let outcome: Result<Option<u64>>;

    let mut stdout = io::stdout();

    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                manager
                    .handle_request(IpcRequest::SessionCancel {
                        request_id: "exec-cancel".to_string(),
                        session_id: session_id.clone(),
                    })
                    .await;
                outcome = Err(anyhow::anyhow!("interrupted by SIGINT"));
                break;
            }
            maybe_event = rx.recv() => {
                let Some(event) = maybe_event else {
                    outcome = Err(anyhow::anyhow!("runtime event channel closed unexpectedly"));
                    break;
                };

                if args.json {
                    write_json_line(&mut stdout, &event)?;
                }

                match event {
                    IpcOutbound::RequestFailed { request_id, error } if request_id == open_req_id => {
                        outcome = Err(format_ipc_error("session.open failed", &error));
                        break;
                    }
                    IpcOutbound::Event { payload, .. } => match payload {
                        SessionEventPayload::SessionReady { request_id }
                            if request_id.as_deref() == Some(open_req_id.as_str()) && !prompt_sent =>
                        {
                            prompt_sent = true;
                            manager
                                .handle_request(IpcRequest::SessionPrompt {
                                    session_id: session_id.clone(),
                                    client_message_id: "exec-msg-1".to_string(),
                                    input: IpcPromptInput::Message {
                                        content: vec![IpcContentBlock::Text { text: prompt.clone() }],
                                    },
                                    clear_pending_permissions: false,
                                })
                                .await;
                        }
                        SessionEventPayload::PromptResult {
                            result: IpcPromptResult::Failed { error },
                            ..
                        } => {
                            outcome = Err(format_ipc_error("prompt failed", &error));
                            break;
                        }
                        SessionEventPayload::ApprovalRequest { request } => {
                            tracing::warn!(
                                permission_id = %request.id,
                                tool = %request.name,
                                "auto-denying approval request in non-interactive exec mode"
                            );
                            manager
                                .handle_request(IpcRequest::ApprovalResolve {
                                    session_id: session_id.clone(),
                                    permission_id: request.id,
                                    decision: ApprovalDecision::Deny,
                                    selected_action_id: None,
                                    updated_input: None,
                                    message: Some(
                                        "Denied automatically: rworker exec is non-interactive (use --mode auto to allow tools)."
                                            .to_string(),
                                    ),
                                    interrupt: false,
                                })
                                .await;
                        }
                        SessionEventPayload::Usage { usage: step_usage, .. } => {
                            usage.record(&step_usage);
                        }
                        SessionEventPayload::TimelineItem { item } if !args.json => {
                            match item {
                                IpcTimelineItem::AssistantMessage { id, text, .. } => {
                                    let is_new_item = !printed_assistant.contains_key(&id);
                                    if is_new_item && saw_assistant_output && !last_char_was_newline {
                                        stdout.write_all(b"\n")?;
                                        stdout.flush()?;
                                        last_char_was_newline = true;
                                    }
                                    let prev = printed_assistant.get(&id).cloned().unwrap_or_default();
                                    if let Some(delta) = text.strip_prefix(&prev) {
                                        if !delta.is_empty() {
                                            stdout.write_all(delta.as_bytes())?;
                                            stdout.flush()?;
                                            saw_assistant_output = true;
                                            last_char_was_newline = delta.ends_with('\n');
                                        }
                                    } else if text != prev && !text.is_empty() {
                                        stdout.write_all(text.as_bytes())?;
                                        stdout.flush()?;
                                        saw_assistant_output = true;
                                        last_char_was_newline = text.ends_with('\n');
                                    }
                                    printed_assistant.insert(id, text);
                                }
                                IpcTimelineItem::ToolCall {
                                    call_id,
                                    name,
                                    detail,
                                    status,
                                    error,
                                    ..
                                } => {
                                    let prev_status = tool_statuses.get(&call_id).copied();
                                    if prev_status != Some(status) {
                                        let label = match status {
                                            IpcToolCallStatus::Running => "running",
                                            IpcToolCallStatus::Completed => "completed",
                                            IpcToolCallStatus::Failed => "failed",
                                            IpcToolCallStatus::Canceled => "canceled",
                                        };
                                        let summary = format_tool_summary(&name, &detail);
                                        if let Some(err_val) = error.as_ref().filter(|v| !v.is_null()) {
                                            eprintln!("[tool:{label}] {summary} ({err_val})");
                                        } else if let IpcToolCallDetail::Shell { exit_code: Some(code), .. } = &detail {
                                            eprintln!("[tool:{label}] {summary} (exit {code})");
                                        } else {
                                            eprintln!("[tool:{label}] {summary}");
                                        }
                                        tool_statuses.insert(call_id, status);
                                    }
                                }
                                IpcTimelineItem::Error { message, .. } => {
                                    eprintln!("[error] {message}");
                                }
                                IpcTimelineItem::Notification { level, message, .. } => {
                                    eprintln!("[{level}] {message}");
                                }
                                IpcTimelineItem::Todo { items, .. } => {
                                    let done = items.iter().filter(|i| i.completed).count();
                                    eprintln!("[plan] {done}/{} steps completed", items.len());
                                }
                                IpcTimelineItem::UserMessage { .. }
                                | IpcTimelineItem::Reasoning { .. } => {}
                            }
                        }
                        SessionEventPayload::TurnState {
                            state,
                            error,
                            elapsed_ms,
                            ..
                        } => match state.as_str() {
                            "completed" => {
                                outcome = Ok(elapsed_ms);
                                break;
                            }
                            "failed" => {
                                let msg = error
                                    .as_ref()
                                    .map(|e| format_ipc_error("turn failed", e))
                                    .unwrap_or_else(|| anyhow::anyhow!("turn failed"));
                                outcome = Err(msg);
                                break;
                            }
                            "canceled" => {
                                outcome = Err(anyhow::anyhow!("turn canceled"));
                                break;
                            }
                            _ => {}
                        },
                        SessionEventPayload::SessionRuntimeFailed { error } => {
                            outcome = Err(format_ipc_error("runtime failed", &error));
                            break;
                        }
                        _ => {}
                    },
                    _ => {}
                }
            }
        }
    }

    let _ = tokio::time::timeout(Duration::from_secs(3), manager.shutdown()).await;
    drop(manager);
    let _ = std::fs::remove_dir_all(&temp_transcripts);

    if !args.json {
        if saw_assistant_output && !last_char_was_newline {
            let _ = writeln!(stdout);
            let _ = stdout.flush();
        }
        let elapsed_ms = outcome.as_ref().ok().copied().flatten();
        print_usage_summary(&usage, elapsed_ms);
    }

    outcome.map(|_| ())
}

fn format_ipc_error(prefix: &str, err: &IpcError) -> anyhow::Error {
    match err.code.as_deref() {
        Some(code) => anyhow::anyhow!("{prefix} ({code}): {}", err.message),
        None => anyhow::anyhow!("{prefix}: {}", err.message),
    }
}

fn tempfile_dir_path() -> std::path::PathBuf {
    std::env::temp_dir().join(format!("rworker-exec-{}", new_session_id()))
}
