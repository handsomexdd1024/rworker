//! Contiguous ReadOnly-parallel / Mutating-serial tool batch execution with
//! approval gating, spill detection, circuit breaker, and atomic closure.

use std::sync::{Arc, Mutex};

use futures::future::join_all;
use rworker_mcp::McpManager;
use rworker_tools::{
    truncate_and_spill, AskUserRequest, BuiltInToolRegistry, UpdatePlanRequest,
};
use rworker_wire::{
    ApprovalDecision, AssistantItem, IpcError, IpcPermissionRequest, IpcTimelineItem,
    IpcToolCallDetail, IpcToolCallStatus, IpcToolPolicy, McpToolIdentity, ProgressSink,
    SessionEventPayload, SpillConfig, ToolCall, ToolCallOutput, ToolCategory,
    ToolExecutionContext, ToolExecutionResult, ToolProgressEvent,
};
use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;

use crate::approval::{
    build_permission_request, build_plan_approval_request, build_question_request,
    evaluate_approval, ApprovalGate, ApprovalOutcome,
};
use crate::circuit_breaker::CircuitBreaker;
use crate::throttle::StreamThrottler;

/// Shared emission callback used by batch execution to push IPC events.
pub type EventEmitter = Arc<dyn Fn(SessionEventPayload) + Send + Sync>;

/// Parameters shared across every tool call inside a single batch.
pub struct BatchContext {
    pub session_id: String,
    pub cwd: std::path::PathBuf,
    pub env: std::collections::BTreeMap<String, String>,
    pub spill: SpillConfig,
    pub mode: String,
    pub tool_policy: Option<IpcToolPolicy>,
    pub cancel: CancellationToken,
    pub builtin: Arc<BuiltInToolRegistry>,
    pub mcp: Arc<McpManager>,
    pub approval_gate: Arc<Mutex<ApprovalGate>>,
    pub emit: EventEmitter,
    pub throttle_interval_ms: u64,
}

/// Extracted metadata for a single call inside a batch.
struct PreparedCall {
    call: ToolCall,
    category: ToolCategory,
    mcp: Option<McpToolIdentity>,
    is_mcp: bool,
    parsed_input: Value,
}

/// Groups contiguous `ReadOnly` calls into parallel runs and keeps `Mutating`
/// calls as single-item sequential runs.
pub fn partition_contiguous_runs<T, F>(items: &[T], mut category_of: F) -> Vec<(bool, Vec<usize>)>
where
    F: FnMut(&T) -> ToolCategory,
{
    let mut runs: Vec<(bool, Vec<usize>)> = Vec::new();
    for (idx, item) in items.iter().enumerate() {
        let is_ro = category_of(item) == ToolCategory::ReadOnly;
        if is_ro {
            if let Some((last_ro, indices)) = runs.last_mut() {
                if *last_ro {
                    indices.push(idx);
                    continue;
                }
            }
            runs.push((true, vec![idx]));
        } else {
            runs.push((false, vec![idx]));
        }
    }
    runs
}

/// Upper bound on live streamed bash output held in memory per tool call.
const MAX_LIVE_BASH_OUTPUT_CHARS: usize = 32_000;

/// Truncates a string to its UTF-8-safe last `max_chars` characters.
fn tail_chars(s: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let count = s.chars().count();
    if count <= max_chars {
        return s.to_string();
    }
    let skip = count - max_chars;
    s.char_indices()
        .nth(skip)
        .map(|(idx, _)| s[idx..].to_string())
        .unwrap_or_default()
}

struct BashProgressState {
    output: String,
    throttler: StreamThrottler,
}

impl BashProgressState {
    fn push_chunk(&mut self, chunk: &str) {
        self.output.push_str(chunk);
        if self.output.chars().count() > MAX_LIVE_BASH_OUTPUT_CHARS {
            self.output = tail_chars(&self.output, MAX_LIVE_BASH_OUTPUT_CHARS);
        }
    }
}

/// Outcome of executing an entire tool batch.
pub struct BatchOutcome {
    pub outputs: Vec<ToolCallOutput>,
    pub interrupted_by_user: bool,
    pub mode_transition: Option<String>,
}

/// Executes all `K` tool calls from an assistant turn and atomically returns
/// all `K` `ToolCallOutput` entries in the original call order.
pub async fn execute_tool_batch(
    calls: Vec<ToolCall>,
    ctx: &BatchContext,
    circuit_breaker: &mut CircuitBreaker,
) -> BatchOutcome {
    let prepared: Vec<PreparedCall> = calls
        .into_iter()
        .map(|call| prepare_call(call, &ctx.builtin, &ctx.mcp))
        .collect();

    let runs = partition_contiguous_runs(&prepared, |p| p.category);
    let mut outputs: Vec<Option<ToolCallOutput>> = vec![None; prepared.len()];
    let mut interrupted_by_user = false;
    let mut active_mode = ctx.mode.clone();
    let mut mode_transition: Option<String> = None;

    for (is_parallel_ro, indices) in runs {
        if ctx.cancel.is_cancelled() || interrupted_by_user {
            for idx in indices {
                let p = &prepared[idx];
                emit_tool_call_item(
                    &ctx.emit,
                    &p.call,
                    p.mcp.clone(),
                    canceled_detail(&p.call.name, &p.parsed_input),
                    IpcToolCallStatus::Canceled,
                    None,
                );
                outputs[idx] = Some(ToolCallOutput {
                    call_id: p.call.call_id.clone(),
                    tool_name: p.call.name.clone(),
                    content: "Canceled by user".to_string(),
                    is_error: true,
                    truncated: false,
                    spill_path: None,
                });
            }
            continue;
        }

        if is_parallel_ro && indices.len() > 1 {
            let mode_snapshot = active_mode.clone();
            let futs = indices
                .iter()
                .map(|&idx| execute_single_call(&prepared[idx], ctx, &mode_snapshot));
            let results = join_all(futs).await;
            for (idx, (mut output, interrupt, effective_override, _new_mode)) in
                indices.into_iter().zip(results)
            {
                if interrupt {
                    interrupted_by_user = true;
                }
                let p = &prepared[idx];
                if !ctx.cancel.is_cancelled()
                    && circuit_breaker.record_effective(
                        &p.call.name,
                        &p.call.arguments_raw,
                        effective_override.as_ref(),
                        output.is_error,
                    )
                {
                    output.content.push('\n');
                    output.content.push_str(CircuitBreaker::MESSAGE);
                }
                outputs[idx] = Some(output);
            }
        } else {
            for idx in indices {
                if ctx.cancel.is_cancelled() || interrupted_by_user {
                    let p = &prepared[idx];
                    emit_tool_call_item(
                        &ctx.emit,
                        &p.call,
                        p.mcp.clone(),
                        canceled_detail(&p.call.name, &p.parsed_input),
                        IpcToolCallStatus::Canceled,
                        None,
                    );
                    outputs[idx] = Some(ToolCallOutput {
                        call_id: p.call.call_id.clone(),
                        tool_name: p.call.name.clone(),
                        content: "Canceled by user".to_string(),
                        is_error: true,
                        truncated: false,
                        spill_path: None,
                    });
                    continue;
                }
                let p = &prepared[idx];
                let (mut output, interrupt, effective_override, new_mode) =
                    execute_single_call(p, ctx, &active_mode).await;
                if let Some(next_mode) = new_mode {
                    active_mode = next_mode.clone();
                    mode_transition = Some(next_mode);
                }
                if interrupt {
                    interrupted_by_user = true;
                }
                if !ctx.cancel.is_cancelled()
                    && circuit_breaker.record_effective(
                        &p.call.name,
                        &p.call.arguments_raw,
                        effective_override.as_ref(),
                        output.is_error,
                    )
                {
                    output.content.push('\n');
                    output.content.push_str(CircuitBreaker::MESSAGE);
                }
                outputs[idx] = Some(output);
            }
        }
    }

    let finalized: Vec<ToolCallOutput> = outputs
        .into_iter()
        .zip(prepared.iter())
        .map(|(maybe, p)| {
            maybe.unwrap_or_else(|| ToolCallOutput {
                call_id: p.call.call_id.clone(),
                tool_name: p.call.name.clone(),
                content: "Canceled by user".to_string(),
                is_error: true,
                truncated: false,
                spill_path: None,
            })
        })
        .collect();

    BatchOutcome {
        outputs: finalized,
        interrupted_by_user,
        mode_transition,
    }
}

fn prepare_call(
    call: ToolCall,
    builtin: &BuiltInToolRegistry,
    mcp: &McpManager,
) -> PreparedCall {
    let parsed_input = decode_call_input(&call);
    if let Some(cat) = builtin.category(&call.name) {
        PreparedCall {
            call,
            category: cat,
            mcp: None,
            is_mcp: false,
            parsed_input,
        }
    } else if let Some(entry) = mcp.lookup(&call.name) {
        PreparedCall {
            call,
            category: entry.definition.category,
            mcp: Some(entry.identity.clone()),
            is_mcp: true,
            parsed_input,
        }
    } else {
        PreparedCall {
            call,
            category: ToolCategory::Mutating,
            mcp: None,
            is_mcp: false,
            parsed_input,
        }
    }
}

fn decode_call_input(call: &ToolCall) -> Value {
    if let Some(override_input) = &call.override_input {
        return override_input.clone();
    }
    match AssistantItem::decode_arguments_json_str(&call.arguments_raw) {
        Ok(inner) => serde_json::from_str::<Value>(&inner).unwrap_or(Value::Null),
        Err(_) => serde_json::from_str::<Value>(call.arguments_raw.get()).unwrap_or(Value::Null),
    }
}

async fn execute_ask_user_call(
    prepared: &PreparedCall,
    ctx: &BatchContext,
) -> (ToolCallOutput, bool, Option<Value>, Option<String>) {
    let call = &prepared.call;
    let req = match AskUserRequest::parse(&prepared.parsed_input) {
        Ok(req) => req,
        Err(message) => {
            emit_tool_call_item(
                &ctx.emit,
                call,
                None,
                IpcToolCallDetail::PlainText {
                    label: Some("ask_user".to_string()),
                    text: Some(message.clone()),
                    icon: Some("brain".to_string()),
                },
                IpcToolCallStatus::Failed,
                Some(json!({ "message": message })),
            );
            return (
                ToolCallOutput {
                    call_id: call.call_id.clone(),
                    tool_name: call.name.clone(),
                    content: message,
                    is_error: true,
                    truncated: false,
                    spill_path: None,
                },
                false,
                call.override_input.clone(),
                None,
            );
        }
    };

    emit_tool_call_item(
        &ctx.emit,
        call,
        None,
        IpcToolCallDetail::PlainText {
            label: Some("ask_user".to_string()),
            text: Some(req.title.clone()),
            icon: Some("brain".to_string()),
        },
        IpcToolCallStatus::Running,
        None,
    );

    let perm_id = format!("perm_{}", uuid::Uuid::new_v4());
    let rx = {
        let mut gate = ctx.approval_gate.lock().expect("approval gate lock");
        gate.register(perm_id.clone())
    };
    let request = build_question_request(perm_id.clone(), &req);
    (ctx.emit)(SessionEventPayload::ApprovalRequest { request });

    let resolution = tokio::select! {
        biased;
        _ = ctx.cancel.cancelled() => {
            let removed = {
                let mut gate = ctx.approval_gate.lock().expect("approval gate lock");
                gate.remove(&perm_id)
            };
            if removed {
                (ctx.emit)(SessionEventPayload::ApprovalResolved {
                    permission_id: perm_id,
                });
            }
            emit_tool_call_item(
                &ctx.emit,
                call,
                None,
                IpcToolCallDetail::PlainText {
                    label: Some("ask_user".to_string()),
                    text: Some(req.title),
                    icon: Some("brain".to_string()),
                },
                IpcToolCallStatus::Canceled,
                None,
            );
            return (
                ToolCallOutput {
                    call_id: call.call_id.clone(),
                    tool_name: call.name.clone(),
                    content: "Canceled by user".to_string(),
                    is_error: true,
                    truncated: false,
                    spill_path: None,
                },
                false,
                call.override_input.clone(),
                None,
            );
        }
        res = rx => res,
    };

    let Ok(resolution) = resolution else {
        emit_tool_call_item(
            &ctx.emit,
            call,
            None,
            IpcToolCallDetail::PlainText {
                label: Some("ask_user".to_string()),
                text: Some(req.title),
                icon: Some("brain".to_string()),
            },
            IpcToolCallStatus::Canceled,
            None,
        );
        return (
            ToolCallOutput {
                call_id: call.call_id.clone(),
                tool_name: call.name.clone(),
                content: "Question canceled".to_string(),
                is_error: true,
                truncated: false,
                spill_path: None,
            },
            false,
            call.override_input.clone(),
            None,
        );
    };

    match resolution.decision {
        ApprovalDecision::Allow => {
            let formatted = req.format_answers(
                resolution.updated_input.as_ref(),
                resolution.selected_action_id.as_deref(),
                resolution.message.as_deref(),
            );
            emit_tool_call_item(
                &ctx.emit,
                call,
                None,
                IpcToolCallDetail::PlainText {
                    label: Some("ask_user".to_string()),
                    text: Some(formatted.clone()),
                    icon: Some("brain".to_string()),
                },
                IpcToolCallStatus::Completed,
                None,
            );
            (
                ToolCallOutput {
                    call_id: call.call_id.clone(),
                    tool_name: call.name.clone(),
                    content: formatted,
                    is_error: false,
                    truncated: false,
                    spill_path: None,
                },
                false,
                call.override_input.clone(),
                None,
            )
        }
        ApprovalDecision::Deny => {
            let msg = match resolution.message.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                Some(extra) => format!("User dismissed the question without answering: {extra}"),
                None => "User dismissed the question without answering.".to_string(),
            };
            if resolution.interrupt {
                ctx.cancel.cancel();
            }
            emit_tool_call_item(
                &ctx.emit,
                call,
                None,
                IpcToolCallDetail::PlainText {
                    label: Some("ask_user".to_string()),
                    text: Some(msg.clone()),
                    icon: Some("brain".to_string()),
                },
                if resolution.interrupt {
                    IpcToolCallStatus::Canceled
                } else {
                    IpcToolCallStatus::Completed
                },
                None,
            );
            (
                ToolCallOutput {
                    call_id: call.call_id.clone(),
                    tool_name: call.name.clone(),
                    content: msg,
                    is_error: false,
                    truncated: false,
                    spill_path: None,
                },
                resolution.interrupt,
                call.override_input.clone(),
                None,
            )
        }
    }
}

async fn execute_update_plan_call(
    prepared: &PreparedCall,
    ctx: &BatchContext,
    active_mode: &str,
) -> (ToolCallOutput, bool, Option<Value>, Option<String>) {
    let call = &prepared.call;
    let req = match UpdatePlanRequest::parse(&prepared.parsed_input) {
        Ok(req) => req,
        Err(message) => {
            emit_tool_call_item(
                &ctx.emit,
                call,
                None,
                IpcToolCallDetail::Plan {
                    text: message.clone(),
                },
                IpcToolCallStatus::Failed,
                Some(json!({ "message": message })),
            );
            return (
                ToolCallOutput {
                    call_id: call.call_id.clone(),
                    tool_name: call.name.clone(),
                    content: message,
                    is_error: true,
                    truncated: false,
                    spill_path: None,
                },
                false,
                call.override_input.clone(),
                None,
            );
        }
    };

    let markdown = req.render_markdown();
    let summary = req.format_summary();

    // Always publish the live checklist as a Paseo-native `todo` item with a
    // stable id so updates replace the checklist in place.
    (ctx.emit)(SessionEventPayload::TimelineItem {
        item: IpcTimelineItem::Todo {
            id: "rworker-plan".to_string(),
            revert_token: None,
            items: req.to_ipc_todo_items(),
        },
    });

    if !req.request_approval {
        emit_tool_call_item(
            &ctx.emit,
            call,
            None,
            IpcToolCallDetail::Plan { text: markdown },
            IpcToolCallStatus::Completed,
            None,
        );
        return (
            ToolCallOutput {
                call_id: call.call_id.clone(),
                tool_name: call.name.clone(),
                content: summary,
                is_error: false,
                truncated: false,
                spill_path: None,
            },
            false,
            call.override_input.clone(),
            None,
        );
    }

    emit_tool_call_item(
        &ctx.emit,
        call,
        None,
        IpcToolCallDetail::Plan {
            text: markdown.clone(),
        },
        IpcToolCallStatus::Running,
        None,
    );

    let perm_id = format!("perm_{}", uuid::Uuid::new_v4());
    let rx = {
        let mut gate = ctx.approval_gate.lock().expect("approval gate lock");
        gate.register(perm_id.clone())
    };
    let request = build_plan_approval_request(perm_id.clone(), markdown.clone());
    (ctx.emit)(SessionEventPayload::ApprovalRequest { request });

    let resolution = tokio::select! {
        biased;
        _ = ctx.cancel.cancelled() => {
            let removed = {
                let mut gate = ctx.approval_gate.lock().expect("approval gate lock");
                gate.remove(&perm_id)
            };
            if removed {
                (ctx.emit)(SessionEventPayload::ApprovalResolved {
                    permission_id: perm_id,
                });
            }
            emit_tool_call_item(
                &ctx.emit,
                call,
                None,
                IpcToolCallDetail::Plan { text: markdown },
                IpcToolCallStatus::Canceled,
                None,
            );
            return (
                ToolCallOutput {
                    call_id: call.call_id.clone(),
                    tool_name: call.name.clone(),
                    content: "Canceled by user".to_string(),
                    is_error: true,
                    truncated: false,
                    spill_path: None,
                },
                false,
                call.override_input.clone(),
                None,
            );
        }
        res = rx => res,
    };

    let Ok(resolution) = resolution else {
        emit_tool_call_item(
            &ctx.emit,
            call,
            None,
            IpcToolCallDetail::Plan { text: markdown },
            IpcToolCallStatus::Canceled,
            None,
        );
        return (
            ToolCallOutput {
                call_id: call.call_id.clone(),
                tool_name: call.name.clone(),
                content: "Plan approval canceled".to_string(),
                is_error: true,
                truncated: false,
                spill_path: None,
            },
            false,
            call.override_input.clone(),
            None,
        );
    };

    match resolution.decision {
        ApprovalDecision::Allow => {
            let requested_mode = match resolution.selected_action_id.as_deref() {
                Some("implement_auto") => Some("auto".to_string()),
                Some("implement_ask") => Some("ask".to_string()),
                _ if active_mode == "plan" => Some("ask".to_string()),
                _ => None,
            };
            let effective_mode = requested_mode.as_deref().unwrap_or(active_mode);
            let mut content = format!(
                "{summary}\nPlan approved by user. Active mode is now `{effective_mode}`; proceed with implementation."
            );
            if let Some(msg) = resolution.message.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                content.push_str(&format!("\nUser note: {msg}"));
            }
            emit_tool_call_item(
                &ctx.emit,
                call,
                None,
                IpcToolCallDetail::Plan { text: markdown },
                IpcToolCallStatus::Completed,
                None,
            );
            (
                ToolCallOutput {
                    call_id: call.call_id.clone(),
                    tool_name: call.name.clone(),
                    content,
                    is_error: false,
                    truncated: false,
                    spill_path: None,
                },
                false,
                call.override_input.clone(),
                requested_mode,
            )
        }
        ApprovalDecision::Deny => {
            let mut content = format!(
                "{summary}\nUser chose to keep planning (mode remains `{active_mode}`)."
            );
            if let Some(msg) = resolution.message.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                content.push_str(&format!(" Feedback: {msg}"));
            }
            if resolution.interrupt {
                ctx.cancel.cancel();
            }
            emit_tool_call_item(
                &ctx.emit,
                call,
                None,
                IpcToolCallDetail::Plan { text: markdown },
                if resolution.interrupt {
                    IpcToolCallStatus::Canceled
                } else {
                    IpcToolCallStatus::Completed
                },
                None,
            );
            (
                ToolCallOutput {
                    call_id: call.call_id.clone(),
                    tool_name: call.name.clone(),
                    content,
                    is_error: false,
                    truncated: false,
                    spill_path: None,
                },
                resolution.interrupt,
                call.override_input.clone(),
                None,
            )
        }
    }
}

async fn execute_single_call(
    prepared: &PreparedCall,
    ctx: &BatchContext,
    active_mode: &str,
) -> (ToolCallOutput, bool, Option<Value>, Option<String>) {
    if !prepared.is_mcp && prepared.call.name == "ask_user" {
        return execute_ask_user_call(prepared, ctx).await;
    }
    if !prepared.is_mcp && prepared.call.name == "update_plan" {
        return execute_update_plan_call(prepared, ctx, active_mode).await;
    }

    let mut call = prepared.call.clone();
    let mut input_value = prepared.parsed_input.clone();
    let outcome = evaluate_approval(
        active_mode,
        &call.name,
        prepared.category,
        prepared.mcp.as_ref(),
        ctx.tool_policy.as_ref(),
    );

    match outcome {
        ApprovalOutcome::Allow => {}
        ApprovalOutcome::Deny(reason) => {
            let detail = canceled_detail(&call.name, &input_value);
            emit_tool_call_item(
                &ctx.emit,
                &call,
                prepared.mcp.clone(),
                detail,
                IpcToolCallStatus::Failed,
                Some(json!({ "message": reason })),
            );
            return (
                ToolCallOutput {
                    call_id: call.call_id,
                    tool_name: call.name,
                    content: reason,
                    is_error: true,
                    truncated: false,
                    spill_path: None,
                },
                false,
                call.override_input,
                None,
            );
        }
        ApprovalOutcome::Ask => {
            let perm_id = format!("perm_{}", uuid::Uuid::new_v4());
            let rx = {
                let mut gate = ctx.approval_gate.lock().expect("approval gate lock");
                gate.register(perm_id.clone())
            };
            let request: IpcPermissionRequest = build_permission_request(
                perm_id.clone(),
                call.name.clone(),
                prepared.mcp.clone(),
                &input_value,
                Some(running_detail(&call.name, &input_value, &ctx.cwd)),
            );
            (ctx.emit)(SessionEventPayload::ApprovalRequest { request });

            let resolution = tokio::select! {
                biased;
                _ = ctx.cancel.cancelled() => {
                    let removed = {
                        let mut gate = ctx.approval_gate.lock().expect("approval gate lock");
                        gate.remove(&perm_id)
                    };
                    if removed {
                        (ctx.emit)(SessionEventPayload::ApprovalResolved {
                            permission_id: perm_id,
                        });
                    }
                    emit_tool_call_item(
                        &ctx.emit,
                        &call,
                        prepared.mcp.clone(),
                        canceled_detail(&call.name, &input_value),
                        IpcToolCallStatus::Canceled,
                        None,
                    );
                    return (
                        ToolCallOutput {
                            call_id: call.call_id,
                            tool_name: call.name,
                            content: "Canceled by user".to_string(),
                            is_error: true,
                            truncated: false,
                            spill_path: None,
                        },
                        false,
                        call.override_input,
                        None,
                    );
                }
                res = rx => res,
            };

            let Ok(resolution) = resolution else {
                emit_tool_call_item(
                    &ctx.emit,
                    &call,
                    prepared.mcp.clone(),
                    canceled_detail(&call.name, &input_value),
                    IpcToolCallStatus::Canceled,
                    None,
                );
                return (
                    ToolCallOutput {
                        call_id: call.call_id,
                        tool_name: call.name,
                        content: "Permission request canceled".to_string(),
                        is_error: true,
                        truncated: false,
                        spill_path: None,
                    },
                    false,
                    call.override_input,
                    None,
                );
            };

            match resolution.decision {
                ApprovalDecision::Allow => {
                    if let Some(updated) = resolution.updated_input {
                        input_value = updated.clone();
                        call.override_input = Some(updated);
                    }
                }
                ApprovalDecision::Deny => {
                    let msg = resolution
                        .message
                        .unwrap_or_else(|| format!("Permission denied for tool '{}'", call.name));
                    emit_tool_call_item(
                        &ctx.emit,
                        &call,
                        prepared.mcp.clone(),
                        canceled_detail(&call.name, &input_value),
                        IpcToolCallStatus::Failed,
                        Some(json!({ "message": msg })),
                    );
                    if resolution.interrupt {
                        ctx.cancel.cancel();
                    }
                    return (
                        ToolCallOutput {
                            call_id: call.call_id,
                            tool_name: call.name,
                            content: msg,
                            is_error: true,
                            truncated: false,
                            spill_path: None,
                        },
                        resolution.interrupt,
                        call.override_input,
                        None,
                    );
                }
            }
        }
    }

    // Emit running timeline item immediately.
    let initial_detail = running_detail(&call.name, &input_value, &ctx.cwd);
    emit_tool_call_item(
        &ctx.emit,
        &call,
        prepared.mcp.clone(),
        initial_detail,
        IpcToolCallStatus::Running,
        None,
    );

    // Optional streaming progress sink with bounded 30-50ms timer-flushed snapshots for bash.
    let (progress_sink, progress_stop, progress_task) = if call.name == "bash" {
        let emit = ctx.emit.clone();
        let call_clone = call.clone();
        let mcp_clone = prepared.mcp.clone();
        let command = input_value
            .get("command")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let cwd_str = ctx.cwd.display().to_string();
        let interval_ms = ctx.throttle_interval_ms.max(1);
        let state = Arc::new(Mutex::new(BashProgressState {
            output: String::new(),
            throttler: StreamThrottler::new(interval_ms),
        }));
        let state_sink = Arc::clone(&state);
        let emit_sink = Arc::clone(&emit);
        let call_sink = call_clone.clone();
        let mcp_sink = mcp_clone.clone();
        let cmd_sink = command.clone();
        let cwd_sink = cwd_str.clone();
        let sink: ProgressSink = Arc::new(move |ev: ToolProgressEvent| {
            let ToolProgressEvent::OutputChunk { chunk, .. } = ev;
            let snapshot = {
                let mut guard = state_sink.lock().expect("bash throttle lock");
                guard.push_chunk(&chunk);
                let full = guard.output.clone();
                guard.throttler.offer(&call_sink.call_id, full)
            };
            if let Some(output) = snapshot {
                emit_tool_call_item(
                    &emit_sink,
                    &call_sink,
                    mcp_sink.clone(),
                    IpcToolCallDetail::Shell {
                        command: cmd_sink.clone(),
                        cwd: Some(cwd_sink.clone()),
                        output: Some(output),
                        exit_code: None,
                    },
                    IpcToolCallStatus::Running,
                    None,
                );
            }
        });

        let stop = CancellationToken::new();
        let stop_task = stop.clone();
        let task = tokio::spawn(async move {
            let mut ticker = tokio::time::interval(std::time::Duration::from_millis(interval_ms));
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                tokio::select! {
                    biased;
                    _ = stop_task.cancelled() => {
                        let flushed = {
                            let mut guard = state.lock().expect("bash throttle lock");
                            guard.throttler.flush_all()
                        };
                        for (_, output) in flushed {
                            emit_tool_call_item(
                                &emit,
                                &call_clone,
                                mcp_clone.clone(),
                                IpcToolCallDetail::Shell {
                                    command: command.clone(),
                                    cwd: Some(cwd_str.clone()),
                                    output: Some(output),
                                    exit_code: None,
                                },
                                IpcToolCallStatus::Running,
                                None,
                            );
                        }
                        break;
                    }
                    _ = ticker.tick() => {
                        let due = {
                            let mut guard = state.lock().expect("bash throttle lock");
                            guard.throttler.take_due()
                        };
                        for (_, output) in due {
                            emit_tool_call_item(
                                &emit,
                                &call_clone,
                                mcp_clone.clone(),
                                IpcToolCallDetail::Shell {
                                    command: command.clone(),
                                    cwd: Some(cwd_str.clone()),
                                    output: Some(output),
                                    exit_code: None,
                                },
                                IpcToolCallStatus::Running,
                                None,
                            );
                        }
                    }
                }
            }
        });
        (Some(sink), Some(stop), Some(task))
    } else {
        (None, None, None)
    };

    let (result, truncated, spill_path) = if prepared.is_mcp {
        let raw_result = match ctx
            .mcp
            .call_tool(&call.name, input_value.clone(), ctx.cancel.clone())
            .await
        {
            Ok(res) => res,
            Err(err) => ToolExecutionResult {
                output: err.message.to_string(),
                is_error: true,
                detail: IpcToolCallDetail::Unknown {
                    input: input_value.clone(),
                    output: json!({ "error": err.message.to_string() }),
                },
                truncated: false,
                spill_path: None,
            },
        };
        let spill = truncate_and_spill(
            &raw_result.output,
            &ctx.session_id,
            &call.call_id,
            &ctx.spill,
        )
        .await;
        let path_str = spill.spill_path.as_ref().map(|p| p.display().to_string());
        let detail = if spill.truncated {
            bound_mcp_detail(
                raw_result.detail,
                &spill.content,
                path_str.as_deref(),
                ctx.spill.max_tool_output_chars,
            )
        } else {
            bound_mcp_detail_if_large(raw_result.detail, ctx.spill.max_tool_output_chars)
        };
        let final_result = ToolExecutionResult {
            output: spill.content,
            is_error: raw_result.is_error,
            detail,
            truncated: spill.truncated,
            spill_path: path_str.clone(),
        };
        (final_result, spill.truncated, path_str)
    } else {
        let exec_ctx = ToolExecutionContext {
            session_id: ctx.session_id.clone(),
            cwd: ctx.cwd.clone(),
            env: ctx.env.clone(),
            spill: ctx.spill.clone(),
            cancel: ctx.cancel.clone(),
            progress: progress_sink,
        };
        let res = ctx.builtin.execute(&call, &exec_ctx).await;
        // BuiltInToolRegistry populates structured truncated/spill_path directly.
        let (is_trunc, spill_path) = if res.truncated || res.spill_path.is_some() {
            (res.truncated, res.spill_path.clone())
        } else {
            detect_builtin_spill(&res.output, &ctx.spill.spill_root_dir, &call.call_id)
        };
        (res, is_trunc, spill_path)
    };

    if let Some(stop) = progress_stop {
        stop.cancel();
    }
    if let Some(task) = progress_task {
        let _ = task.await;
    }

    let canceled = ctx.cancel.is_cancelled() && result.is_error;
    let status = if canceled {
        IpcToolCallStatus::Canceled
    } else if result.is_error {
        IpcToolCallStatus::Failed
    } else {
        IpcToolCallStatus::Completed
    };
    let error = if status == IpcToolCallStatus::Failed {
        Some(json!({ "message": result.output }))
    } else {
        None
    };

    emit_tool_call_item(
        &ctx.emit,
        &call,
        prepared.mcp.clone(),
        result.detail,
        status,
        error,
    );

    let content = if canceled {
        "Canceled by user".to_string()
    } else {
        result.output
    };

    (
        ToolCallOutput {
            call_id: call.call_id,
            tool_name: call.name,
            content,
            is_error: result.is_error || canceled,
            truncated,
            spill_path,
        },
        false,
        call.override_input,
        None,
    )
}

fn bound_mcp_detail(
    detail: IpcToolCallDetail,
    truncated_content: &str,
    spill_path: Option<&str>,
    _max_chars: usize,
) -> IpcToolCallDetail {
    match detail {
        IpcToolCallDetail::Unknown { input, .. } => IpcToolCallDetail::Unknown {
            input,
            output: json!({
                "content": truncated_content,
                "truncated": true,
                "spillPath": spill_path,
            }),
        },
        other => other,
    }
}

fn bound_mcp_detail_if_large(detail: IpcToolCallDetail, max_chars: usize) -> IpcToolCallDetail {
    if max_chars == 0 {
        return detail;
    }
    match detail {
        IpcToolCallDetail::Unknown { input, output } => {
            let serialized = output.to_string();
            if serialized.chars().count() > max_chars {
                let head: String = serialized.chars().take(max_chars / 2).collect();
                let tail = tail_chars(&serialized, max_chars - max_chars / 2);
                IpcToolCallDetail::Unknown {
                    input,
                    output: json!({
                        "content": format!("{head}\n... [detail truncated] ...\n{tail}"),
                        "truncated": true,
                    }),
                }
            } else {
                IpcToolCallDetail::Unknown { input, output }
            }
        }
        other => other,
    }
}

/// Detects the exact spill marker emitted by `rworker-tools::truncate_and_spill`
/// and validates that the referenced spill path resides under `spill_root_dir`
/// for `call_id`, preventing false positives when reading source files that
/// contain the marker literal.
///
/// Scans all occurrences of the marker prefix so a literal prefix appearing
/// earlier in file content never masks a real spill marker later in output.
pub fn detect_builtin_spill(
    output: &str,
    spill_root_dir: &std::path::Path,
    call_id: &str,
) -> (bool, Option<String>) {
    const PREFIX: &str = "\n... [output truncated: ";
    const MID: &str = " chars omitted; full output saved to ";
    const SUFFIX: &str = " lines total)] ...\n";

    let cleaned: String = call_id
        .chars()
        .map(|c| match c {
            '/' | '\\' | '\0' => '_',
            _ => c,
        })
        .collect();
    let trimmed = cleaned.trim_matches('.').trim();
    let expected_name = if trimmed.is_empty() {
        "_.log".to_string()
    } else {
        format!("{trimmed}.log")
    };
    let mut search_from = 0usize;
    while let Some(rel) = output[search_from..].find(PREFIX) {
        let start = search_from + rel;
        let rest = &output[start + PREFIX.len()..];
        search_from = start + PREFIX.len();

        let Some(mid_pos) = rest.find(MID) else {
            continue;
        };
        let omitted = &rest[..mid_pos];
        if omitted.is_empty() || !omitted.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let after_mid = &rest[mid_pos + MID.len()..];
        let Some(suffix_pos) = after_mid.find(SUFFIX) else {
            continue;
        };
        let path_and_lines = &after_mid[..suffix_pos];
        let Some((path_str, lines_str)) = path_and_lines.rsplit_once(" (") else {
            continue;
        };
        if lines_str.is_empty() || !lines_str.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let path = std::path::Path::new(path_str);
        if !path.starts_with(spill_root_dir) {
            continue;
        }
        if path.file_name().and_then(|n| n.to_str()) != Some(expected_name.as_str()) {
            continue;
        }
        return (true, Some(path_str.to_string()));
    }
    (false, None)
}

fn emit_tool_call_item(
    emit: &EventEmitter,
    call: &ToolCall,
    mcp: Option<McpToolIdentity>,
    detail: IpcToolCallDetail,
    status: IpcToolCallStatus,
    error: Option<Value>,
) {
    let err_value = match status {
        IpcToolCallStatus::Failed => error.or_else(|| {
            Some(
                serde_json::to_value(IpcError {
                    message: "Tool call failed".to_string(),
                    code: None,
                    diagnostic: None,
                })
                .unwrap_or(Value::Null),
            )
        }),
        IpcToolCallStatus::Running | IpcToolCallStatus::Completed | IpcToolCallStatus::Canceled => {
            None
        }
    };
    emit(SessionEventPayload::TimelineItem {
        item: IpcTimelineItem::ToolCall {
            id: call.call_id.clone(),
            revert_token: None,
            call_id: call.call_id.clone(),
            name: call.name.clone(),
            mcp,
            detail,
            metadata: None,
            status,
            error: err_value,
        },
    });
}

fn running_detail(name: &str, input: &Value, cwd: &std::path::Path) -> IpcToolCallDetail {
    let s = |k: &str| input.get(k).and_then(Value::as_str).unwrap_or_default().to_string();
    match name {
        "read" => IpcToolCallDetail::Read {
            file_path: s("file_path"),
            content: None,
            offset: input.get("offset").and_then(Value::as_u64),
            limit: input.get("limit").and_then(Value::as_u64),
        },
        "write" => IpcToolCallDetail::Write {
            file_path: s("file_path"),
            content: input.get("content").and_then(Value::as_str).map(str::to_string),
        },
        "edit" => IpcToolCallDetail::Edit {
            file_path: s("file_path"),
            old_string: input.get("old_string").and_then(Value::as_str).map(str::to_string),
            new_string: input.get("new_string").and_then(Value::as_str).map(str::to_string),
            unified_diff: None,
        },
        "grep" => IpcToolCallDetail::Search {
            query: s("pattern"),
            tool_name: Some("grep".to_string()),
            content: None,
            file_paths: None,
            num_files: None,
            num_matches: None,
            duration_ms: None,
            duration_seconds: None,
            truncated: None,
            mode: Some("content".to_string()),
        },
        "glob" => IpcToolCallDetail::Search {
            query: s("pattern"),
            tool_name: Some("glob".to_string()),
            content: None,
            file_paths: None,
            num_files: None,
            num_matches: None,
            duration_ms: None,
            duration_seconds: None,
            truncated: None,
            mode: Some("files_with_matches".to_string()),
        },
        "bash" => IpcToolCallDetail::Shell {
            command: s("command"),
            cwd: Some(cwd.display().to_string()),
            output: None,
            exit_code: None,
        },
        "ask_user" => IpcToolCallDetail::PlainText {
            label: Some("ask_user".to_string()),
            text: input.get("title").and_then(Value::as_str).map(str::to_string),
            icon: Some("brain".to_string()),
        },
        "update_plan" => IpcToolCallDetail::Plan {
            text: UpdatePlanRequest::parse(input)
                .map(|r| r.render_markdown())
                .unwrap_or_default(),
        },
        _ => IpcToolCallDetail::Unknown {
            input: input.clone(),
            output: Value::Null,
        },
    }
}

fn canceled_detail(name: &str, input: &Value) -> IpcToolCallDetail {
    running_detail(name, input, std::path::Path::new(""))
}
