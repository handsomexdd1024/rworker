//! Contiguous ReadOnly-parallel / Mutating-serial tool batch execution with
//! approval gating, spill detection, circuit breaker, and atomic closure.

use std::sync::{Arc, Mutex};

use futures::future::join_all;
use rworker_mcp::McpManager;
use rworker_tools::{truncate_and_spill, BuiltInToolRegistry};
use rworker_wire::{
    ApprovalDecision, AssistantItem, IpcError, IpcPermissionRequest, IpcTimelineItem,
    IpcToolCallDetail, IpcToolCallStatus, IpcToolPolicy, McpToolIdentity, ProgressSink,
    SessionEventPayload, SpillConfig, ToolCall, ToolCallOutput, ToolCategory,
    ToolExecutionContext, ToolExecutionResult, ToolProgressEvent,
};
use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;

use crate::approval::{
    build_permission_request, evaluate_approval, ApprovalGate, ApprovalOutcome,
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

/// Executes all `K` tool calls from an assistant turn and atomically returns
/// all `K` `ToolCallOutput` entries in the original call order.
pub async fn execute_tool_batch(
    calls: Vec<ToolCall>,
    ctx: &BatchContext,
    circuit_breaker: &mut CircuitBreaker,
) -> (Vec<ToolCallOutput>, bool) {
    let prepared: Vec<PreparedCall> = calls
        .into_iter()
        .map(|call| prepare_call(call, &ctx.builtin, &ctx.mcp))
        .collect();

    let runs = partition_contiguous_runs(&prepared, |p| p.category);
    let mut outputs: Vec<Option<ToolCallOutput>> = vec![None; prepared.len()];
    let mut interrupted_by_user = false;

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
            let futs = indices
                .iter()
                .map(|&idx| execute_single_call(&prepared[idx], ctx));
            let results = join_all(futs).await;
            for (idx, (mut output, interrupt)) in indices.into_iter().zip(results) {
                if interrupt {
                    interrupted_by_user = true;
                }
                let p = &prepared[idx];
                if !ctx.cancel.is_cancelled()
                    && circuit_breaker.record(&p.call.name, &p.call.arguments_raw, output.is_error)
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
                let (mut output, interrupt) = execute_single_call(p, ctx).await;
                if interrupt {
                    interrupted_by_user = true;
                }
                if !ctx.cancel.is_cancelled()
                    && circuit_breaker.record(&p.call.name, &p.call.arguments_raw, output.is_error)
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

    (finalized, interrupted_by_user)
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

async fn execute_single_call(
    prepared: &PreparedCall,
    ctx: &BatchContext,
) -> (ToolCallOutput, bool) {
    let mut call = prepared.call.clone();
    let mut input_value = prepared.parsed_input.clone();
    let outcome = evaluate_approval(
        &ctx.mode,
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
                    let mut gate = ctx.approval_gate.lock().expect("approval gate lock");
                    gate.remove(&perm_id);
                    (ctx.emit)(SessionEventPayload::ApprovalResolved {
                        permission_id: perm_id,
                    });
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

    // Optional streaming progress sink with 30-50ms snapshot coalescing for bash.
    let progress_sink = if call.name == "bash" {
        let emit = ctx.emit.clone();
        let call_clone = call.clone();
        let mcp_clone = prepared.mcp.clone();
        let command = input_value
            .get("command")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let cwd_str = ctx.cwd.display().to_string();
        let buffer = Arc::new(Mutex::new((
            String::new(),
            StreamThrottler::new(ctx.throttle_interval_ms),
        )));
        let sink: ProgressSink = Arc::new(move |ev: ToolProgressEvent| {
            let ToolProgressEvent::OutputChunk { chunk, .. } = ev;
            let snapshot = {
                let mut guard = buffer.lock().expect("bash throttle lock");
                guard.0.push_str(&chunk);
                let full = guard.0.clone();
                guard.1.offer(&call_clone.call_id, full)
            };
            if let Some(output) = snapshot {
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
        });
        Some(sink)
    } else {
        None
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
        let final_result = ToolExecutionResult {
            output: spill.content,
            is_error: raw_result.is_error,
            detail: raw_result.detail,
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
        // BuiltInToolRegistry already calls truncate_and_spill internally; avoid
        // re-spilling (which would overwrite the full log file).
        let (is_trunc, spill_path) = detect_builtin_spill(&res.output);
        (res, is_trunc, spill_path)
    };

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
    )
}

fn detect_builtin_spill(output: &str) -> (bool, Option<String>) {
    const MARKER: &str = "... [output truncated:";
    const SAVED: &str = "full output saved to ";
    let Some(marker_pos) = output.find(MARKER) else {
        return (false, None);
    };
    let tail = &output[marker_pos..];
    let Some(saved_pos) = tail.find(SAVED) else {
        return (true, None);
    };
    let after = &tail[saved_pos + SAVED.len()..];
    let end = after.find(" (").unwrap_or(after.len());
    let path = after[..end].trim();
    if path.is_empty() {
        (true, None)
    } else {
        (true, Some(path.to_string()))
    }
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
        _ => IpcToolCallDetail::Unknown {
            input: input.clone(),
            output: Value::Null,
        },
    }
}

fn canceled_detail(name: &str, input: &Value) -> IpcToolCallDetail {
    running_detail(name, input, std::path::Path::new(""))
}
