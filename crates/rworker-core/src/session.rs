//! SessionActor state machine, TurnLoop, streaming throttle, native steer,
//! skill command dispatch, and warm/cold persistence helpers.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use futures::StreamExt;
use rworker_llm::{LlmDriver, LlmError, LlmRequest, LlmStreamEvent, ResponsesClientConfig, ResponsesDriver};
use rworker_mcp::McpManager;
use rworker_tools::{resolve_skill_command, BuiltInToolRegistry, SkillMeta};
use rworker_wire::{
    ApprovalDecision, AssistantItem, IpcConfigChanges, IpcContentBlock, IpcError, IpcMetric,
    IpcModel, IpcPersistence, IpcPersistenceData, IpcPromptInput, IpcPromptResult,
    IpcTimelineItem, IpcToolCallDetail, IpcToolCallStatus, NormalizedUsage, RworkerError,
    SessionEventPayload, SpillConfig, ToolCall, TranscriptRecord, TurnEntry, UserContentPart,
};
use serde_json::value::RawValue;
use serde_json::Value;
use tokio::sync::{mpsc, Mutex as AsyncMutex};
use tokio_util::sync::CancellationToken;

use crate::approval::{ApprovalGate, ApprovalResolution};
use crate::batch::{execute_tool_batch, BatchContext, EventEmitter};
use crate::circuit_breaker::CircuitBreaker;
use crate::config::{ResolvedEndpointConfig, RuntimeOverrides, SessionSettings};
use crate::metrics::{format_session_metrics, format_turn_metrics, now_millis};
use crate::throttle::StreamThrottler;
use crate::transcript::TranscriptWriterHandle;

/// Factory creating an [`LlmDriver`] for a turn from the session's resolved endpoint config.
pub trait LlmDriverFactory: Send + Sync {
    fn build(
        &self,
        endpoint: &ResolvedEndpointConfig,
        lo: &reqwest::Client,
        ext: &reqwest::Client,
        overrides: &RuntimeOverrides,
    ) -> Arc<dyn LlmDriver>;
}

/// Default factory constructing `ResponsesDriver` over the shared `reqwest` pools.
#[derive(Debug, Default)]
pub struct ResponsesDriverFactory;

impl LlmDriverFactory for ResponsesDriverFactory {
    fn build(
        &self,
        endpoint: &ResolvedEndpointConfig,
        lo: &reqwest::Client,
        ext: &reqwest::Client,
        overrides: &RuntimeOverrides,
    ) -> Arc<dyn LlmDriver> {
        let cfg = ResponsesClientConfig {
            upstream_base_url: endpoint.upstream_base_url.clone(),
            bili_proxy_url: endpoint.bili_proxy_url.clone(),
            api_key: endpoint.api_key.clone(),
            max_retries: overrides.max_retries.unwrap_or(3),
            connect_timeout_ms: overrides.connect_timeout_ms.unwrap_or(15_000),
        };
        Arc::new(ResponsesDriver::new(lo.clone(), ext.clone(), cfg))
    }
}

/// Queued mid-turn user steer message.
#[derive(Debug, Clone)]
pub struct PendingSteer {
    pub client_message_id: String,
    pub content: Vec<UserContentPart>,
    pub text: String,
}

/// Cumulative session metrics restored across warm reopen and cold JSONL recovery.
#[derive(Debug, Clone, Default)]
pub struct SessionMetricsState {
    pub turn_index: u64,
    pub last_context_tokens: u64,
    pub total_input_tokens: u64,
    pub total_cached_tokens: u64,
    pub total_output_tokens: u64,
}

impl SessionMetricsState {
    pub fn from_metas(metas: &[TranscriptRecord]) -> Self {
        let mut st = Self::default();
        for meta in metas {
            if let TranscriptRecord::TurnMeta {
                usage: Some(u), ..
            } = meta
            {
                st.record_turn(u);
            }
        }
        st
    }

    pub fn record_turn(&mut self, usage: &NormalizedUsage) {
        self.turn_index = self.turn_index.saturating_add(1);
        self.last_context_tokens = usage.total_context_tokens;
        self.total_input_tokens = self.total_input_tokens.saturating_add(usage.input_tokens);
        self.total_cached_tokens = self
            .total_cached_tokens
            .saturating_add(usage.cached_input_tokens);
        self.total_output_tokens = self.total_output_tokens.saturating_add(usage.output_tokens);
    }

    pub fn to_ipc_metrics(&self) -> Vec<IpcMetric> {
        format_session_metrics(
            self.turn_index,
            self.last_context_tokens,
            self.total_input_tokens,
            self.total_cached_tokens,
            self.total_output_tokens,
        )
    }
}

/// Active turn synchronization state (guarded by a short std Mutex so steer/cancel/
/// can_stop_runtime never block behind an executing LLM stream or tool).
#[derive(Default)]
struct TurnSyncState {
    active_turn_id: Option<String>,
    active_cancel: Option<CancellationToken>,
}

/// State persisted in the in-memory warm cache across `session.close` / `session.open`.
pub struct WarmSessionState {
    pub session_id: String,
    pub persistence_session_id: String,
    pub transcript_path: PathBuf,
    pub cwd: PathBuf,
    pub frozen_system_prompt: String,
    pub frozen_tools_raw: Box<RawValue>,
    pub skills: Vec<SkillMeta>,
    pub history: Vec<TurnEntry>,
    pub metas: Vec<TranscriptRecord>,
    pub metrics: SessionMetricsState,
    pub settings: SessionSettings,
    pub builtin: Arc<BuiltInToolRegistry>,
    pub mcp: Arc<McpManager>,
    pub circuit_breaker: CircuitBreaker,
}

/// Mutable inner state owned by a live `SessionHandle`.
struct SessionCoreState {
    cwd: PathBuf,
    frozen_system_prompt: String,
    frozen_tools_raw: Box<RawValue>,
    skills: Vec<SkillMeta>,
    history: Vec<TurnEntry>,
    metas: Vec<TranscriptRecord>,
    metrics: SessionMetricsState,
    settings: SessionSettings,
    builtin: Arc<BuiltInToolRegistry>,
    mcp: Arc<McpManager>,
    circuit_breaker: CircuitBreaker,
    writer: TranscriptWriterHandle,
    persistence_session_id: String,
    transcript_path: PathBuf,
    emit_metrics: bool,
}

/// Non-blocking handle held by `RuntimeManager` for one open session.
pub struct SessionHandle {
    pub session_id: String,
    lo: reqwest::Client,
    ext: reqwest::Client,
    overrides: RuntimeOverrides,
    driver_factory: Arc<dyn LlmDriverFactory>,
    emit: EventEmitter,
    core: Arc<AsyncMutex<SessionCoreState>>,
    turn_sync: Arc<Mutex<TurnSyncState>>,
    approval_gate: Arc<Mutex<ApprovalGate>>,
    steer_tx: mpsc::UnboundedSender<PendingSteer>,
    steer_rx: Arc<AsyncMutex<mpsc::UnboundedReceiver<PendingSteer>>>,
    steer_pending: Arc<AtomicUsize>,
    active_bg_count: Arc<AtomicUsize>,
    turn_counter: AtomicU64,
}

impl SessionHandle {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        state: WarmSessionState,
        writer: TranscriptWriterHandle,
        lo: reqwest::Client,
        ext: reqwest::Client,
        overrides: RuntimeOverrides,
        driver_factory: Arc<dyn LlmDriverFactory>,
        emit: EventEmitter,
        emit_metrics: bool,
    ) -> Self {
        let (steer_tx, steer_rx) = mpsc::unbounded_channel();
        let session_id = state.session_id.clone();
        let turn_counter = AtomicU64::new(state.metrics.turn_index);
        let core = SessionCoreState {
            cwd: state.cwd,
            frozen_system_prompt: state.frozen_system_prompt,
            frozen_tools_raw: state.frozen_tools_raw,
            skills: state.skills,
            history: state.history,
            metas: state.metas,
            metrics: state.metrics,
            settings: state.settings,
            builtin: state.builtin,
            mcp: state.mcp,
            circuit_breaker: state.circuit_breaker,
            writer,
            persistence_session_id: state.persistence_session_id,
            transcript_path: state.transcript_path,
            emit_metrics,
        };
        Self {
            session_id,
            lo,
            ext,
            overrides,
            driver_factory,
            emit,
            core: Arc::new(AsyncMutex::new(core)),
            turn_sync: Arc::new(Mutex::new(TurnSyncState::default())),
            approval_gate: Arc::new(Mutex::new(ApprovalGate::new())),
            steer_tx,
            steer_rx: Arc::new(AsyncMutex::new(steer_rx)),
            steer_pending: Arc::new(AtomicUsize::new(0)),
            active_bg_count: Arc::new(AtomicUsize::new(0)),
            turn_counter,
        }
    }

    /// Returns a handle to the active background process/task counter so external
    /// callers or tests can mark background work in flight for `can_stop_runtime`.
    pub fn background_counter(&self) -> Arc<AtomicUsize> {
        self.active_bg_count.clone()
    }

    /// Returns `true` only when no turn, pending approval, queued steer, or
    /// active background process is in flight.
    pub fn can_stop_runtime(&self) -> bool {
        let turn_active = self
            .turn_sync
            .lock()
            .expect("turn sync lock")
            .active_turn_id
            .is_some();
        let approvals_pending = !self
            .approval_gate
            .lock()
            .expect("approval gate lock")
            .is_empty();
        let steers_pending = self.steer_pending.load(Ordering::SeqCst) > 0;
        let bg_active = self.active_bg_count.load(Ordering::SeqCst) > 0;
        !turn_active && !approvals_pending && !steers_pending && !bg_active
    }

    /// Returns the session's current `IpcPersistence` descriptor.
    pub async fn persistence(&self) -> IpcPersistence {
        let st = self.core.lock().await;
        IpcPersistence {
            version: 1,
            data: IpcPersistenceData {
                session_id: st.persistence_session_id.clone(),
                transcript_path: Some(st.transcript_path.display().to_string()),
            },
        }
    }

    /// Hot-updates HTTP MCP headers and mutable settings on a warm reopen without
    /// touching `frozen_system_prompt`, `frozen_tools_raw`, or `history`.
    pub async fn warm_reopen_update(
        &self,
        mcp_servers: &BTreeMap<String, rworker_wire::IpcMcpServerConfig>,
        new_settings: SessionSettings,
        emit_metrics: bool,
    ) -> Result<(), RworkerError> {
        let mut st = self.core.lock().await;
        for (server_name, cfg) in mcp_servers {
            if let rworker_wire::IpcMcpServerConfig::Http { headers, .. } = cfg {
                if st.mcp.http_header_names(server_name).is_some() {
                    st.mcp
                        .update_http_headers(server_name, headers)
                        .map_err(|err| {
                            RworkerError::Config(format!(
                                "failed to hot-update MCP HTTP headers for '{server_name}': {}",
                                err.message
                            ))
                        })?;
                }
            }
        }
        st.settings = new_settings;
        st.emit_metrics = emit_metrics;
        Ok(())
    }

    /// Emits `session.config`, `session.commands`, optional history replay, and `session.ready`.
    pub async fn emit_open_sequence(
        &self,
        request_id: &str,
        capabilities: &[String],
        replay: bool,
    ) {
        let (persistence, title, cwd, config_state, commands, history_snapshot, metas_snapshot) = {
            let st = self.core.lock().await;
            let persistence = IpcPersistence {
                version: 1,
                data: IpcPersistenceData {
                    session_id: st.persistence_session_id.clone(),
                    transcript_path: Some(st.transcript_path.display().to_string()),
                },
            };
            let cmds = rworker_tools::skill_commands(&st.skills);
            let (hist, metas) = if replay {
                (st.history.clone(), st.metas.clone())
            } else {
                (Vec::new(), Vec::new())
            };
            (
                persistence,
                st.settings.title.clone(),
                st.cwd.display().to_string(),
                st.settings.to_ipc_state(),
                cmds,
                hist,
                metas,
            )
        };

        (self.emit)(SessionEventPayload::SessionOpened {
            request_id: Some(request_id.to_string()),
            capabilities: capabilities.to_vec(),
            restoration: "core".to_string(),
            persistence: Some(persistence),
            title,
            description: None,
            cwd,
        });
        (self.emit)(SessionEventPayload::SessionConfig {
            config: config_state,
        });
        (self.emit)(SessionEventPayload::SessionCommands { commands });

        if replay {
            replay_history(&self.emit, &history_snapshot, &metas_snapshot);
        }

        (self.emit)(SessionEventPayload::SessionReady {
            request_id: Some(request_id.to_string()),
        });
    }

    /// Applies a `session.configure` patch atomically and emits `session.config`.
    pub async fn configure(
        &self,
        changes: &IpcConfigChanges,
        extra_defaults: &[IpcModel],
    ) -> Result<(), RworkerError> {
        let config_state = {
            let mut st = self.core.lock().await;
            st.settings
                .apply_changes(changes, &self.overrides, extra_defaults)?;
            st.settings.to_ipc_state()
        };
        (self.emit)(SessionEventPayload::SessionConfig {
            config: config_state,
        });
        Ok(())
    }

    /// Handles `session.prompt` (`Message` or skill `Command`).
    pub async fn submit_prompt(
        self: &Arc<Self>,
        client_message_id: String,
        input: IpcPromptInput,
        clear_pending_permissions: bool,
    ) {
        if clear_pending_permissions {
            let cleared = {
                let mut gate = self.approval_gate.lock().expect("approval gate lock");
                gate.clear_pending("Cleared by new prompt")
            };
            for perm_id in cleared {
                (self.emit)(SessionEventPayload::ApprovalResolved {
                    permission_id: perm_id,
                });
            }
        }

        let (content, display_text) = match input {
            IpcPromptInput::Message { content } => {
                let parts = ipc_blocks_to_user_parts(&content);
                let text = user_parts_to_display_text(&parts);
                (parts, text)
            }
            IpcPromptInput::Command { name, arguments } => {
                let resolved = {
                    let st = self.core.lock().await;
                    resolve_skill_command(&st.skills, &name, &arguments)
                };
                match resolved {
                    Some(turn_text) => (
                        vec![UserContentPart::Text {
                            text: turn_text.clone(),
                        }],
                        turn_text,
                    ),
                    None => {
                        (self.emit)(SessionEventPayload::PromptResult {
                            client_message_id,
                            result: IpcPromptResult::Failed {
                                error: IpcError {
                                    message: format!("Unknown command '/{}'", name.trim_start_matches('/')),
                                    code: Some("unknown_command".to_string()),
                                    diagnostic: None,
                                },
                            },
                        });
                        return;
                    }
                }
            }
        };

        let turn_id = self.next_turn_id();
        let cancel = CancellationToken::new();
        {
            let mut sync = self.turn_sync.lock().expect("turn sync lock");
            if sync.active_turn_id.is_some() {
                drop(sync);
                (self.emit)(SessionEventPayload::PromptResult {
                    client_message_id,
                    result: IpcPromptResult::Failed {
                        error: IpcError {
                            message: "A turn is already in progress; use steer to inject a message"
                                .to_string(),
                            code: Some("turn_in_progress".to_string()),
                            diagnostic: None,
                        },
                    },
                });
                return;
            }
            sync.active_turn_id = Some(turn_id.clone());
            sync.active_cancel = Some(cancel.clone());
        }

        let user_entry_id = format!("usr_{}", uuid::Uuid::new_v4());
        let user_entry = TurnEntry::User {
            id: user_entry_id.clone(),
            client_message_id: Some(client_message_id.clone()),
            content,
            is_steer: false,
            timestamp_ms: now_millis(),
        };
        {
            let mut st = self.core.lock().await;
            st.history.push(user_entry.clone());
            if let Err(err) = st
                .writer
                .append(&TranscriptRecord::TurnEntry { entry: user_entry })
            {
                tracing::error!(session_id = %self.session_id, error = %err, "failed to persist user entry");
            }
        }

        (self.emit)(SessionEventPayload::TimelineItem {
            item: IpcTimelineItem::UserMessage {
                id: user_entry_id.clone(),
                revert_token: None,
                text: display_text,
                message_id: Some(user_entry_id),
                client_message_id: Some(client_message_id.clone()),
            },
        });
        (self.emit)(SessionEventPayload::PromptResult {
            client_message_id,
            result: IpcPromptResult::Turn {
                turn_id: turn_id.clone(),
            },
        });
        (self.emit)(SessionEventPayload::TurnState {
            turn_id: turn_id.clone(),
            state: "started".to_string(),
            error: None,
            elapsed_ms: None,
            metrics: None,
        });

        let this = Arc::clone(self);
        tokio::spawn(async move {
            this.run_turn_loop(turn_id, cancel).await;
        });
    }

    /// Handles `session.steer`. Never cancels or interrupts in-flight tools.
    pub async fn submit_steer(
        self: &Arc<Self>,
        client_message_id: String,
        blocks: Vec<IpcContentBlock>,
    ) {
        let content = ipc_blocks_to_user_parts(&blocks);
        let text = user_parts_to_display_text(&content);

        let active_turn_id = {
            let sync = self.turn_sync.lock().expect("turn sync lock");
            if let Some(tid) = sync.active_turn_id.clone() {
                self.steer_pending.fetch_add(1, Ordering::SeqCst);
                let _ = self.steer_tx.send(PendingSteer {
                    client_message_id: client_message_id.clone(),
                    content: content.clone(),
                    text: text.clone(),
                });
                Some(tid)
            } else {
                None
            }
        };

        if let Some(turn_id) = active_turn_id {
            (self.emit)(SessionEventPayload::PromptResult {
                client_message_id,
                result: IpcPromptResult::Steer { turn_id },
            });
            return;
        }

        // No active turn: fall back to starting a normal turn so no steer message is lost.
        self.submit_prompt(
            client_message_id,
            IpcPromptInput::Message { content: blocks },
            false,
        )
        .await;
    }

    /// Resolves a pending permission prompt and emits `approval.resolved`.
    pub fn resolve_approval(
        &self,
        permission_id: &str,
        decision: ApprovalDecision,
        updated_input: Option<Value>,
        message: Option<String>,
        interrupt: bool,
    ) -> bool {
        let resolved = {
            let mut gate = self.approval_gate.lock().expect("approval gate lock");
            gate.resolve(
                permission_id,
                ApprovalResolution {
                    decision,
                    updated_input,
                    message,
                    interrupt,
                },
            )
        };
        if resolved {
            (self.emit)(SessionEventPayload::ApprovalResolved {
                permission_id: permission_id.to_string(),
            });
        }
        resolved
    }

    /// Cancels the active turn (if any) and clears pending approvals.
    pub fn cancel_active_turn(&self) {
        let cancel = {
            let sync = self.turn_sync.lock().expect("turn sync lock");
            sync.active_cancel.clone()
        };
        if let Some(token) = cancel {
            token.cancel();
        }
        let cleared = {
            let mut gate = self.approval_gate.lock().expect("approval gate lock");
            gate.clear_pending("Canceled by user")
        };
        for perm_id in cleared {
            (self.emit)(SessionEventPayload::ApprovalResolved {
                permission_id: perm_id,
            });
        }
    }

    /// Flushes JSONL, cancels any active turn, and extracts warm session state for caching.
    pub async fn close_and_extract(self: &Arc<Self>) -> Result<WarmSessionState, RworkerError> {
        self.cancel_active_turn();
        let st = self.core.lock().await;
        let _ = st.writer.shutdown().await;
        Ok(WarmSessionState {
            session_id: self.session_id.clone(),
            persistence_session_id: st.persistence_session_id.clone(),
            transcript_path: st.transcript_path.clone(),
            cwd: st.cwd.clone(),
            frozen_system_prompt: st.frozen_system_prompt.clone(),
            frozen_tools_raw: st.frozen_tools_raw.clone(),
            skills: st.skills.clone(),
            history: st.history.clone(),
            metas: st.metas.clone(),
            metrics: st.metrics.clone(),
            settings: st.settings.clone(),
            builtin: st.builtin.clone(),
            mcp: st.mcp.clone(),
            circuit_breaker: st.circuit_breaker.clone(),
        })
    }

    fn next_turn_id(&self) -> String {
        let idx = self.turn_counter.fetch_add(1, Ordering::SeqCst) + 1;
        format!("turn_{idx}_{}", uuid::Uuid::new_v4().simple())
    }

    async fn drain_steers_into_history(&self) -> Vec<PendingSteer> {
        let mut drained = Vec::new();
        {
            let mut rx = self.steer_rx.lock().await;
            while let Ok(steer) = rx.try_recv() {
                self.steer_pending.fetch_sub(1, Ordering::SeqCst);
                drained.push(steer);
            }
        }
        if drained.is_empty() {
            return drained;
        }
        let mut st = self.core.lock().await;
        for steer in &drained {
            let entry_id = format!("usr_{}", uuid::Uuid::new_v4());
            let entry = TurnEntry::User {
                id: entry_id.clone(),
                client_message_id: Some(steer.client_message_id.clone()),
                content: steer.content.clone(),
                is_steer: true,
                timestamp_ms: now_millis(),
            };
            st.history.push(entry.clone());
            if let Err(err) = st
                .writer
                .append(&TranscriptRecord::TurnEntry { entry })
            {
                tracing::error!(session_id = %self.session_id, error = %err, "failed to persist steer entry");
            }
            (self.emit)(SessionEventPayload::TimelineItem {
                item: IpcTimelineItem::UserMessage {
                    id: entry_id.clone(),
                    revert_token: None,
                    text: steer.text.clone(),
                    message_id: Some(entry_id),
                    client_message_id: Some(steer.client_message_id.clone()),
                },
            });
        }
        drained
    }

    async fn run_turn_loop(self: Arc<Self>, turn_id: String, cancel: CancellationToken) {
        let started_at = Instant::now();
        let throttle_ms = self.overrides.throttle_interval_ms.unwrap_or(40);
        let mut last_usage: Option<NormalizedUsage> = None;
        let mut last_model = String::new();
        let mut final_error: Option<IpcError> = None;
        let mut was_canceled = false;

        loop {
            if cancel.is_cancelled() {
                was_canceled = true;
                break;
            }

            let (req, driver, cwd, env, mode, tool_policy, builtin, mcp, spill, emit_metrics, ctx_max) = {
                let st = self.core.lock().await;
                last_model = st.settings.model.clone();
                let req = LlmRequest {
                    session_id: self.session_id.clone(),
                    model: st.settings.model.clone(),
                    instructions: st.frozen_system_prompt.clone(),
                    history: st.history.clone(),
                    tools_raw: st.frozen_tools_raw.clone(),
                    reasoning_effort: st.settings.effective_reasoning_effort(),
                };
                let driver = self.driver_factory.build(
                    &st.settings.endpoint,
                    &self.lo,
                    &self.ext,
                    &self.overrides,
                );
                let mut spill = SpillConfig::default();
                if let Some(root) = &self.overrides.spill_root_dir {
                    spill.spill_root_dir = root.clone();
                }
                if let Some(max) = self.overrides.max_tool_output_chars {
                    spill.max_tool_output_chars = max;
                }
                (
                    req,
                    driver,
                    st.cwd.clone(),
                    st.settings.env.clone(),
                    st.settings.mode.clone(),
                    st.settings.tool_policy.clone(),
                    st.builtin.clone(),
                    st.mcp.clone(),
                    spill,
                    st.emit_metrics,
                    st.settings.context_window_max_tokens(),
                )
            };

            let mut stream = match driver.stream_response(req, cancel.clone()).await {
                Ok(s) => s,
                Err(LlmError::Canceled) => {
                    was_canceled = true;
                    break;
                }
                Err(err) => {
                    final_error = Some(IpcError {
                        message: err.to_string(),
                        code: Some("llm_error".to_string()),
                        diagnostic: None,
                    });
                    break;
                }
            };

            let mut text_buffers: BTreeMap<String, String> = BTreeMap::new();
            let mut reasoning_buffers: BTreeMap<String, String> = BTreeMap::new();
            let mut throttler = StreamThrottler::new(throttle_ms);
            let mut items: Vec<AssistantItem> = Vec::new();
            let mut usage_this_step: Option<NormalizedUsage> = None;
            let mut stream_err: Option<LlmError> = None;

            while let Some(ev) = stream.next().await {
                match ev {
                    Ok(LlmStreamEvent::ResponseCreated { .. }) => {}
                    Ok(LlmStreamEvent::TextDelta { item_id, delta }) => {
                        let buf = text_buffers.entry(item_id.clone()).or_default();
                        buf.push_str(&delta);
                        if let Some(snapshot) = throttler.offer(&item_id, buf.clone()) {
                            (self.emit)(SessionEventPayload::TimelineItem {
                                item: IpcTimelineItem::AssistantMessage {
                                    id: item_id.clone(),
                                    revert_token: None,
                                    text: snapshot,
                                    message_id: Some(item_id),
                                },
                            });
                        }
                    }
                    Ok(LlmStreamEvent::ReasoningDelta { item_id, delta }) => {
                        let buf = reasoning_buffers.entry(item_id.clone()).or_default();
                        buf.push_str(&delta);
                        if let Some(snapshot) = throttler.offer(&item_id, buf.clone()) {
                            (self.emit)(SessionEventPayload::TimelineItem {
                                item: IpcTimelineItem::Reasoning {
                                    id: item_id,
                                    revert_token: None,
                                    text: snapshot,
                                },
                            });
                        }
                    }
                    Ok(LlmStreamEvent::FunctionCallAdded { .. })
                    | Ok(LlmStreamEvent::FunctionCallArgsDelta { .. }) => {}
                    Ok(LlmStreamEvent::ItemDone(item)) => {
                        match &item {
                            AssistantItem::Message { id, text, .. } => {
                                let _ = throttler.flush_item(id);
                                text_buffers.remove(id);
                                (self.emit)(SessionEventPayload::TimelineItem {
                                    item: IpcTimelineItem::AssistantMessage {
                                        id: id.clone(),
                                        revert_token: None,
                                        text: text.clone(),
                                        message_id: Some(id.clone()),
                                    },
                                });
                            }
                            AssistantItem::Reasoning { id, summary, .. } => {
                                let _ = throttler.flush_item(id);
                                let fallback = reasoning_buffers.remove(id);
                                let text = if !summary.is_empty() {
                                    summary
                                        .iter()
                                        .map(|s| s.text.as_str())
                                        .collect::<Vec<_>>()
                                        .join("\n")
                                } else {
                                    fallback.unwrap_or_default()
                                };
                                if !text.is_empty() {
                                    (self.emit)(SessionEventPayload::TimelineItem {
                                        item: IpcTimelineItem::Reasoning {
                                            id: id.clone(),
                                            revert_token: None,
                                            text,
                                        },
                                    });
                                }
                            }
                            AssistantItem::FunctionCall { .. } => {}
                        }
                        items.push(item);
                    }
                    Ok(LlmStreamEvent::Completed { mut usage, .. }) => {
                        if usage.context_window_max_tokens.is_none() {
                            usage.context_window_max_tokens = ctx_max;
                        }
                        usage_this_step = Some(usage);
                    }
                    Err(err) => {
                        stream_err = Some(err);
                        break;
                    }
                }
            }

            // Flush any buffered streaming snapshots at stream boundary.
            for (id, text) in throttler.flush_all() {
                if text_buffers.contains_key(&id) {
                    (self.emit)(SessionEventPayload::TimelineItem {
                        item: IpcTimelineItem::AssistantMessage {
                            id: id.clone(),
                            revert_token: None,
                            text,
                            message_id: Some(id),
                        },
                    });
                } else if reasoning_buffers.contains_key(&id) {
                    (self.emit)(SessionEventPayload::TimelineItem {
                        item: IpcTimelineItem::Reasoning {
                            id,
                            revert_token: None,
                            text,
                        },
                    });
                }
            }

            if let Some(err) = stream_err {
                if matches!(err, LlmError::Canceled) || cancel.is_cancelled() {
                    was_canceled = true;
                } else {
                    final_error = Some(IpcError {
                        message: err.to_string(),
                        code: Some("llm_stream_error".to_string()),
                        diagnostic: None,
                    });
                }
                break;
            }

            if let Some(ref u) = usage_this_step {
                last_usage = Some(u.clone());
                (self.emit)(SessionEventPayload::Usage {
                    turn_id: Some(turn_id.clone()),
                    usage: u.clone(),
                });
                let mut st = self.core.lock().await;
                st.metrics.record_turn(u);
                if emit_metrics {
                    let sm = st.metrics.to_ipc_metrics();
                    drop(st);
                    (self.emit)(SessionEventPayload::Metrics { metrics: sm });
                }
            }

            // Append Assistant TurnEntry strictly append-only (never trimmed).
            let tool_calls: Vec<ToolCall> = items
                .iter()
                .filter_map(|it| match it {
                    AssistantItem::FunctionCall {
                        id,
                        call_id,
                        name,
                        arguments_raw,
                    } => Some(ToolCall {
                        id: id.clone(),
                        call_id: call_id.clone(),
                        name: name.clone(),
                        arguments_raw: arguments_raw.clone(),
                        override_input: None,
                    }),
                    _ => None,
                })
                .collect();

            if !items.is_empty() {
                let assistant_entry = TurnEntry::Assistant {
                    id: format!("ast_{}", uuid::Uuid::new_v4()),
                    turn_id: turn_id.clone(),
                    items,
                    usage: usage_this_step.clone(),
                    timestamp_ms: now_millis(),
                };
                let mut st = self.core.lock().await;
                st.history.push(assistant_entry.clone());
                if let Err(err) = st.writer.append(&TranscriptRecord::TurnEntry {
                    entry: assistant_entry,
                }) {
                    tracing::error!(session_id = %self.session_id, error = %err, "failed to persist assistant entry");
                }
            }

            if !tool_calls.is_empty() {
                let mut cb = {
                    let st = self.core.lock().await;
                    st.circuit_breaker.clone()
                };
                let batch_ctx = BatchContext {
                    session_id: self.session_id.clone(),
                    cwd,
                    env,
                    spill,
                    mode,
                    tool_policy,
                    cancel: cancel.clone(),
                    builtin,
                    mcp,
                    approval_gate: self.approval_gate.clone(),
                    emit: self.emit.clone(),
                    throttle_interval_ms: throttle_ms,
                };
                let (results, interrupted_by_user) =
                    execute_tool_batch(tool_calls, &batch_ctx, &mut cb).await;

                // Commit updated circuit breaker and atomic ToolBatchResult.
                let batch_entry = TurnEntry::ToolBatchResult {
                    id: format!("tbr_{}", uuid::Uuid::new_v4()),
                    turn_id: turn_id.clone(),
                    results,
                    timestamp_ms: now_millis(),
                };
                {
                    let mut st = self.core.lock().await;
                    st.circuit_breaker = cb;
                    st.history.push(batch_entry.clone());
                    if let Err(err) = st
                        .writer
                        .append(&TranscriptRecord::TurnEntry { entry: batch_entry })
                    {
                        tracing::error!(session_id = %self.session_id, error = %err, "failed to persist tool batch result");
                    }
                }

                if interrupted_by_user || cancel.is_cancelled() {
                    was_canceled = true;
                    break;
                }

                // Drain queued steer messages ONLY after ToolBatchResult closes.
                let _ = self.drain_steers_into_history().await;
                continue;
            }

            // No tool calls: check if any steer arrived before exiting the turn loop.
            let steers = self.drain_steers_into_history().await;
            if !steers.is_empty() && !cancel.is_cancelled() {
                continue;
            }

            // Atomically check for last-instant steers and clear active turn state.
            let has_late_steer = {
                let mut sync = self.turn_sync.lock().expect("turn sync lock");
                if self.steer_pending.load(Ordering::SeqCst) > 0 {
                    true
                } else {
                    sync.active_turn_id = None;
                    sync.active_cancel = None;
                    false
                }
            };
            if has_late_steer {
                let _ = self.drain_steers_into_history().await;
                continue;
            }
            break;
        }

        // Ensure active turn state is cleared on error / cancel paths as well.
        {
            let mut sync = self.turn_sync.lock().expect("turn sync lock");
            if sync.active_turn_id.as_deref() == Some(turn_id.as_str()) {
                sync.active_turn_id = None;
                sync.active_cancel = None;
            }
        }

        let elapsed_ms = started_at.elapsed().as_millis() as u64;
        let (turn_metrics, emit_metrics_flag) = {
            let mut st = self.core.lock().await;
            let metrics = last_usage.as_ref().map(|u| {
                format_turn_metrics(&last_model, elapsed_ms, u, st.metrics.turn_index)
            });
            let meta = TranscriptRecord::TurnMeta {
                turn_id: turn_id.clone(),
                elapsed_ms,
                usage: last_usage.clone(),
                metrics: metrics.clone().unwrap_or_default(),
                timestamp_ms: now_millis(),
            };
            st.metas.push(meta.clone());
            let _ = st.writer.append(&meta);
            let _ = st.writer.flush().await;
            (metrics, st.emit_metrics)
        };

        if let Some(err) = final_error {
            (self.emit)(SessionEventPayload::TurnState {
                turn_id,
                state: "failed".to_string(),
                error: Some(err),
                elapsed_ms: Some(elapsed_ms),
                metrics: if emit_metrics_flag {
                    turn_metrics
                } else {
                    None
                },
            });
        } else if was_canceled {
            (self.emit)(SessionEventPayload::TurnState {
                turn_id,
                state: "canceled".to_string(),
                error: None,
                elapsed_ms: Some(elapsed_ms),
                metrics: if emit_metrics_flag {
                    turn_metrics
                } else {
                    None
                },
            });
        } else {
            (self.emit)(SessionEventPayload::TurnState {
                turn_id,
                state: "completed".to_string(),
                error: None,
                elapsed_ms: Some(elapsed_ms),
                metrics: if emit_metrics_flag {
                    turn_metrics
                } else {
                    None
                },
            });
        }
    }
}

fn ipc_blocks_to_user_parts(blocks: &[IpcContentBlock]) -> Vec<UserContentPart> {
    blocks
        .iter()
        .map(|b| match b {
            IpcContentBlock::Text { text } => UserContentPart::Text { text: text.clone() },
            IpcContentBlock::Image { data, mime_type } => UserContentPart::Image {
                mime_type: mime_type.clone(),
                data_base64: data.clone(),
            },
        })
        .collect()
}

fn user_parts_to_display_text(parts: &[UserContentPart]) -> String {
    parts
        .iter()
        .map(|p| match p {
            UserContentPart::Text { text } => text.clone(),
            UserContentPart::Image { mime_type, .. } => format!("[image:{mime_type}]"),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Replays persisted conversation history and completed turn metadata as IPC events.
fn replay_history(emit: &EventEmitter, history: &[TurnEntry], metas: &[TranscriptRecord]) {
    let mut tool_calls_by_id: BTreeMap<String, (String, String)> = BTreeMap::new();
    let mut meta_by_turn: BTreeMap<String, (u64, Vec<IpcMetric>)> = BTreeMap::new();
    for m in metas {
        if let TranscriptRecord::TurnMeta {
            turn_id,
            elapsed_ms,
            metrics,
            ..
        } = m
        {
            meta_by_turn.insert(turn_id.clone(), (*elapsed_ms, metrics.clone()));
        }
    }

    let mut replayed_turns: Vec<String> = Vec::new();
    for entry in history {
        match entry {
            TurnEntry::User {
                id,
                client_message_id,
                content,
                ..
            } => {
                emit(SessionEventPayload::TimelineItem {
                    item: IpcTimelineItem::UserMessage {
                        id: id.clone(),
                        revert_token: None,
                        text: user_parts_to_display_text(content),
                        message_id: Some(id.clone()),
                        client_message_id: client_message_id.clone(),
                    },
                });
            }
            TurnEntry::Assistant { turn_id, items, .. } => {
                if !replayed_turns.contains(turn_id) {
                    replayed_turns.push(turn_id.clone());
                }
                for item in items {
                    match item {
                        AssistantItem::Reasoning { id, summary, .. } => {
                            let text = summary
                                .iter()
                                .map(|s| s.text.as_str())
                                .collect::<Vec<_>>()
                                .join("\n");
                            if !text.is_empty() {
                                emit(SessionEventPayload::TimelineItem {
                                    item: IpcTimelineItem::Reasoning {
                                        id: id.clone(),
                                        revert_token: None,
                                        text,
                                    },
                                });
                            }
                        }
                        AssistantItem::Message { id, text, .. } => {
                            emit(SessionEventPayload::TimelineItem {
                                item: IpcTimelineItem::AssistantMessage {
                                    id: id.clone(),
                                    revert_token: None,
                                    text: text.clone(),
                                    message_id: Some(id.clone()),
                                },
                            });
                        }
                        AssistantItem::FunctionCall {
                            call_id,
                            name,
                            arguments_raw,
                            ..
                        } => {
                            tool_calls_by_id.insert(
                                call_id.clone(),
                                (name.clone(), arguments_raw.get().to_string()),
                            );
                        }
                    }
                }
            }
            TurnEntry::ToolBatchResult { results, .. } => {
                for r in results {
                    let input_val = tool_calls_by_id
                        .get(&r.call_id)
                        .and_then(|(_, raw)| {
                            serde_json::from_str::<String>(raw)
                                .ok()
                                .and_then(|s| serde_json::from_str::<Value>(&s).ok())
                        })
                        .unwrap_or(Value::Null);
                    let status = if r.is_error {
                        IpcToolCallStatus::Failed
                    } else {
                        IpcToolCallStatus::Completed
                    };
                    let error = if r.is_error {
                        Some(serde_json::json!({ "message": r.content }))
                    } else {
                        None
                    };
                    emit(SessionEventPayload::TimelineItem {
                        item: IpcTimelineItem::ToolCall {
                            id: r.call_id.clone(),
                            revert_token: None,
                            call_id: r.call_id.clone(),
                            name: r.tool_name.clone(),
                            mcp: None,
                            detail: IpcToolCallDetail::Unknown {
                                input: input_val,
                                output: serde_json::json!({ "content": r.content }),
                            },
                            metadata: None,
                            status,
                            error,
                        },
                    });
                }
            }
        }
    }

    for turn_id in replayed_turns {
        let (elapsed_ms, metrics) = match meta_by_turn.get(&turn_id) {
            Some((ms, m)) => (Some(*ms), if m.is_empty() { None } else { Some(m.clone()) }),
            None => (None, None),
        };
        emit(SessionEventPayload::TurnState {
            turn_id,
            state: "completed".to_string(),
            error: None,
            elapsed_ms,
            metrics,
        });
    }
}
