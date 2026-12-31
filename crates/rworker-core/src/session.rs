//! SessionActor state machine, TurnLoop, timer-driven streaming throttle,
//! native steer, skill command dispatch, and warm/cold persistence helpers.

use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use futures::StreamExt;
use rworker_llm::{
    AnthropicMessagesClientConfig, AnthropicMessagesDriver, ChatCompletionsDriver, LlmDriver,
    LlmError, LlmRequest, LlmStreamEvent, ResponsesClientConfig, ResponsesDriver,
};
use rworker_mcp::McpManager;
use rworker_tools::{resolve_skill_command, BuiltInToolRegistry, SkillMeta};
use rworker_wire::{
    ApiProtocol, ApprovalDecision, AssistantItem, IpcConfigChanges, IpcContentBlock, IpcError,
    IpcMetric, IpcModel, IpcPersistence, IpcPersistenceData, IpcPromptInput, IpcPromptResult,
    IpcTimelineItem, IpcToolCallDetail, IpcToolCallStatus, NormalizedUsage, RworkerError,
    SessionEventPayload, SpillConfig, ToolCall, TranscriptRecord, TurnEntry, UserContentPart,
};
use serde_json::value::RawValue;
use serde_json::Value;
use tokio::sync::{watch, Mutex as AsyncMutex};
use tokio::task::JoinHandle;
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

/// Default factory constructing the selected protocol driver over shared HTTP pools.
#[derive(Debug, Default)]
pub struct ResponsesDriverFactory;

/// Protocol-neutral name for the default driver factory.
pub type OpenAiDriverFactory = ResponsesDriverFactory;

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
        match endpoint.api_protocol {
            ApiProtocol::Responses => Arc::new(ResponsesDriver::new(lo.clone(), ext.clone(), cfg)),
            ApiProtocol::ChatCompletions => {
                Arc::new(ChatCompletionsDriver::new(lo.clone(), ext.clone(), cfg))
            }
            ApiProtocol::AnthropicMessages => {
                let anthropic_cfg = AnthropicMessagesClientConfig {
                    upstream_base_url: endpoint.upstream_base_url.clone(),
                    bili_proxy_url: endpoint.bili_proxy_url.clone(),
                    api_key: endpoint.api_key.clone(),
                    max_retries: overrides.max_retries.unwrap_or(3),
                    connect_timeout_ms: overrides.connect_timeout_ms.unwrap_or(15_000),
                    max_tokens: endpoint.max_tokens,
                };
                Arc::new(AnthropicMessagesDriver::new(
                    lo.clone(),
                    ext.clone(),
                    anthropic_cfg,
                ))
            }
        }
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
///
/// Tracks `turn_index` (number of user turns / `TurnMeta` records) separately
/// from `llm_step_index` (number of LLM calls, used for warm-turn cache warnings
/// `>= 2`).
#[derive(Debug, Clone, Default)]
pub struct SessionMetricsState {
    pub turn_index: u64,
    pub llm_step_index: u64,
    pub last_context_tokens: u64,
    pub total_input_tokens: u64,
    pub total_cached_tokens: u64,
    pub total_output_tokens: u64,
}

impl SessionMetricsState {
    /// Restores cumulative metrics from persisted `TurnMeta` records only.
    pub fn from_metas(metas: &[TranscriptRecord]) -> Self {
        let mut st = Self::default();
        for meta in metas {
            if let TranscriptRecord::TurnMeta {
                usage: Some(u), ..
            } = meta
            {
                st.turn_index = st.turn_index.saturating_add(1);
                st.record_llm_step(u);
            }
        }
        st
    }

    /// Reconciles cumulative metrics accurately from both `TurnEntry::Assistant`
    /// steps and `TurnMeta` records so multi-step tool turns match live accounting.
    pub fn from_history_and_metas(history: &[TurnEntry], metas: &[TranscriptRecord]) -> Self {
        let mut st = Self::default();
        let mut saw_assistant_usage = false;
        for entry in history {
            if let TurnEntry::Assistant {
                usage: Some(u), ..
            } = entry
            {
                saw_assistant_usage = true;
                st.record_llm_step(u);
            }
        }
        let mut meta_turns = 0u64;
        for meta in metas {
            if let TranscriptRecord::TurnMeta { usage, .. } = meta {
                meta_turns = meta_turns.saturating_add(1);
                if !saw_assistant_usage {
                    if let Some(u) = usage {
                        st.record_llm_step(u);
                    }
                }
            }
        }
        st.turn_index = meta_turns;
        st
    }

    /// Records usage for one LLM call/step inside a turn (does not increment `turn_index`).
    pub fn record_llm_step(&mut self, usage: &NormalizedUsage) {
        self.llm_step_index = self.llm_step_index.saturating_add(1);
        self.last_context_tokens = usage.total_context_tokens;
        self.total_input_tokens = self.total_input_tokens.saturating_add(usage.input_tokens);
        self.total_cached_tokens = self
            .total_cached_tokens
            .saturating_add(usage.cached_input_tokens);
        self.total_output_tokens = self.total_output_tokens.saturating_add(usage.output_tokens);
    }

    /// Backward-compatible helper recording one completed single-step turn.
    pub fn record_turn(&mut self, usage: &NormalizedUsage) {
        self.turn_index = self.turn_index.saturating_add(1);
        self.record_llm_step(usage);
    }

    /// Marks the completion of one logical user turn.
    pub fn finish_turn(&mut self) {
        self.turn_index = self.turn_index.saturating_add(1);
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

/// Three-state turn phase guarded by a short `std::sync::Mutex` so steer,
/// cancel, and `can_stop_runtime` never block behind LLM streams or tools.
enum TurnPhase {
    Idle,
    Running {
        turn_id: String,
        cancel: CancellationToken,
    },
    Finishing {
        turn_id: String,
    },
}

struct TurnSyncState {
    phase: TurnPhase,
    queued_steers: VecDeque<PendingSteer>,
    closed: bool,
    phase_gen: u64,
}

impl Default for TurnSyncState {
    fn default() -> Self {
        Self {
            phase: TurnPhase::Idle,
            queued_steers: VecDeque::new(),
            closed: false,
            phase_gen: 0,
        }
    }
}

impl TurnSyncState {
    fn active_turn_id(&self) -> Option<String> {
        match &self.phase {
            TurnPhase::Idle => None,
            TurnPhase::Running { turn_id, .. } | TurnPhase::Finishing { turn_id } => {
                Some(turn_id.clone())
            }
        }
    }
}

/// State persisted in the in-memory warm cache across `session.close` / `session.open`.
pub struct WarmSessionState {
    pub session_id: String,
    pub persistence_session_id: String,
    pub transcript_path: Option<PathBuf>,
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
    mcp: Option<Arc<McpManager>>,
    circuit_breaker: CircuitBreaker,
    writer: TranscriptWriterHandle,
    persistence_session_id: String,
    transcript_path: Option<PathBuf>,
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
    phase_tx: watch::Sender<u64>,
    active_turn_task: Arc<AsyncMutex<Option<JoinHandle<()>>>>,
    approval_gate: Arc<Mutex<ApprovalGate>>,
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
            mcp: Some(state.mcp),
            circuit_breaker: state.circuit_breaker,
            writer,
            persistence_session_id: state.persistence_session_id,
            transcript_path: state.transcript_path,
            emit_metrics,
        };
        let (phase_tx, _) = watch::channel(0u64);
        Self {
            session_id,
            lo,
            ext,
            overrides,
            driver_factory,
            emit,
            core: Arc::new(AsyncMutex::new(core)),
            turn_sync: Arc::new(Mutex::new(TurnSyncState::default())),
            phase_tx,
            active_turn_task: Arc::new(AsyncMutex::new(None)),
            approval_gate: Arc::new(Mutex::new(ApprovalGate::new())),
            active_bg_count: Arc::new(AtomicUsize::new(0)),
            turn_counter,
        }
    }

    /// Returns a handle to the active background process/task counter so external
    /// callers or tests can mark background work in flight for `can_stop_runtime`.
    pub fn background_counter(&self) -> Arc<AtomicUsize> {
        self.active_bg_count.clone()
    }

    /// Returns `true` only when the turn phase is `Idle` (neither `Running` nor
    /// `Finishing`), no approvals are pending, no steers are queued, and no
    /// background process is active.
    pub fn can_stop_runtime(&self) -> bool {
        let (is_idle, steers_empty) = {
            let sync = self.turn_sync.lock().expect("turn sync lock");
            (
                matches!(sync.phase, TurnPhase::Idle),
                sync.queued_steers.is_empty(),
            )
        };
        let approvals_pending = !self
            .approval_gate
            .lock()
            .expect("approval gate lock")
            .is_empty();
        let bg_active = self.active_bg_count.load(Ordering::SeqCst) > 0;
        is_idle && steers_empty && !approvals_pending && !bg_active
    }

    /// Returns the session's current `IpcPersistence` descriptor (`None` when `persist == false`).
    pub async fn persistence(&self) -> Option<IpcPersistence> {
        let st = self.core.lock().await;
        if !st.settings.persist {
            return None;
        }
        Some(IpcPersistence {
            version: 1,
            data: IpcPersistenceData {
                session_id: st.persistence_session_id.clone(),
                transcript_path: st
                    .transcript_path
                    .as_ref()
                    .map(|p| p.display().to_string()),
            },
        })
    }

    /// Returns the stable `persistence_session_id` for this session.
    pub async fn persistence_session_id(&self) -> String {
        self.core.lock().await.persistence_session_id.clone()
    }

    /// Validates all HTTP MCP server header maps before mutating any live client,
    /// then hot-updates headers and mutable settings on a warm reopen without
    /// touching `frozen_system_prompt`, `frozen_tools_raw`, or `history`.
    pub async fn warm_reopen_update(
        &self,
        mcp_servers: &BTreeMap<String, rworker_wire::IpcMcpServerConfig>,
        new_settings: SessionSettings,
        emit_metrics: bool,
    ) -> Result<(), RworkerError> {
        let mut st = self.core.lock().await;
        let mcp = st
            .mcp
            .as_ref()
            .ok_or_else(|| RworkerError::Runtime("session MCP pool already closed".to_string()))?;

        // Phase 1: validate every HTTP server's header map before mutating anything.
        let mut validated: Vec<(&str, &BTreeMap<String, String>)> = Vec::new();
        for (server_name, cfg) in mcp_servers {
            if let rworker_wire::IpcMcpServerConfig::Http { headers, .. } = cfg {
                if mcp.http_header_names(server_name).is_some() {
                    rworker_mcp::parse_header_map(headers).map_err(|err| {
                        RworkerError::Config(format!(
                            "invalid MCP HTTP headers for '{server_name}': {}",
                            err.message
                        ))
                    })?;
                    validated.push((server_name.as_str(), headers));
                }
            }
        }

        // Phase 2: apply validated headers atomically per server.
        for (server_name, headers) in validated {
            mcp.update_http_headers(server_name, headers)
                .map_err(|err| {
                    RworkerError::Config(format!(
                        "failed to hot-update MCP HTTP headers for '{server_name}': {}",
                        err.message
                    ))
                })?;
        }
        st.settings = new_settings;
        st.emit_metrics = emit_metrics;
        Ok(())
    }

    /// Emits `session.opened`, `session.config`, `session.commands`, optional history replay, and `session.ready`.
    pub async fn emit_open_sequence(
        &self,
        request_id: &str,
        capabilities: &[String],
        replay: bool,
    ) {
        let (
            persistence,
            title,
            cwd,
            config_state,
            commands,
            history_snapshot,
            metas_snapshot,
            emit_metrics,
            ctx_max,
        ) = {
            let st = self.core.lock().await;
            let persistence = if st.settings.persist {
                Some(IpcPersistence {
                    version: 1,
                    data: IpcPersistenceData {
                        session_id: st.persistence_session_id.clone(),
                        transcript_path: st
                            .transcript_path
                            .as_ref()
                            .map(|p| p.display().to_string()),
                    },
                })
            } else {
                None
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
                st.emit_metrics,
                st.settings.context_window_max_tokens(),
            )
        };
        let active_turn_id = self
            .turn_sync
            .lock()
            .expect("turn sync lock")
            .active_turn_id();

        (self.emit)(SessionEventPayload::SessionOpened {
            request_id: Some(request_id.to_string()),
            capabilities: capabilities.to_vec(),
            restoration: "core".to_string(),
            persistence,
            title,
            description: None,
            cwd,
        });
        (self.emit)(SessionEventPayload::SessionConfig {
            config: config_state,
        });
        (self.emit)(SessionEventPayload::SessionCommands { commands });

        if replay {
            replay_history(
                &self.emit,
                &history_snapshot,
                &metas_snapshot,
                active_turn_id.as_deref(),
                emit_metrics,
            );
            if let Some((turn_id, mut usage)) =
                latest_recorded_usage(&history_snapshot, &metas_snapshot)
            {
                if let Some(configured_max) = ctx_max {
                    usage.context_window_max_tokens = Some(configured_max);
                }
                (self.emit)(SessionEventPayload::Usage { turn_id, usage });
            }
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
        let (config_state, updated_usage) = {
            let mut st = self.core.lock().await;
            let prev_model = st.settings.model.clone();
            let prev_ctx_max = st.settings.context_window_max_tokens();
            st.settings
                .apply_changes(changes, &self.overrides, extra_defaults)?;
            let next_ctx_max = st.settings.context_window_max_tokens();
            let usage_update = if next_ctx_max != prev_ctx_max || st.settings.model != prev_model {
                latest_recorded_usage(&st.history, &st.metas).map(|(turn_id, mut usage)| {
                    if let Some(configured_max) = next_ctx_max {
                        usage.context_window_max_tokens = Some(configured_max);
                    }
                    (turn_id, usage)
                })
            } else {
                None
            };
            (st.settings.to_ipc_state(), usage_update)
        };
        (self.emit)(SessionEventPayload::SessionConfig {
            config: config_state,
        });
        if let Some((turn_id, usage)) = updated_usage {
            (self.emit)(SessionEventPayload::Usage { turn_id, usage });
        }
        Ok(())
    }

    /// Handles `session.prompt` (`Message` or skill `Command`).
    pub async fn submit_prompt(
        self: &Arc<Self>,
        client_message_id: String,
        input: IpcPromptInput,
        clear_pending_permissions: bool,
    ) {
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
                                    message: format!(
                                        "Unknown command '/{}'",
                                        name.trim_start_matches('/')
                                    ),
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

        // Check closed/Idle and transition to Running BEFORE clearing any leftover
        // pending permissions so an overlapping prompt never denies a live turn's
        // permission request and closed handles never start ghost turns.
        let turn_id = self.next_turn_id();
        let cancel = CancellationToken::new();
        {
            let mut sync = self.turn_sync.lock().expect("turn sync lock");
            if sync.closed {
                drop(sync);
                (self.emit)(SessionEventPayload::PromptResult {
                    client_message_id,
                    result: IpcPromptResult::Failed {
                        error: IpcError {
                            message: "Session is closed".to_string(),
                            code: Some("session_closed".to_string()),
                            diagnostic: None,
                        },
                    },
                });
                return;
            }
            if !matches!(sync.phase, TurnPhase::Idle) {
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
            sync.phase = TurnPhase::Running {
                turn_id: turn_id.clone(),
                cancel: cancel.clone(),
            };
            self.bump_phase_gen(&mut sync);
        }

        // If close_and_extract raced in right after phase=Running and set closed=true,
        // abort cleanly BEFORE appending to history, emitting timeline/turn events,
        // or spawning a turn task.
        {
            let mut sync = self.turn_sync.lock().expect("turn sync lock");
            if sync.closed || cancel.is_cancelled() {
                sync.phase = TurnPhase::Idle;
                sync.queued_steers.clear();
                self.bump_phase_gen(&mut sync);
                drop(sync);
                (self.emit)(SessionEventPayload::PromptResult {
                    client_message_id,
                    result: IpcPromptResult::Failed {
                        error: IpcError {
                            message: "Session is closed".to_string(),
                            code: Some("session_closed".to_string()),
                            diagnostic: None,
                        },
                    },
                });
                return;
            }
        }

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
            // Re-check closed/cancel right under core lock before any append or event emit.
            {
                let mut sync = self.turn_sync.lock().expect("turn sync lock");
                if sync.closed || cancel.is_cancelled() || st.mcp.is_none() {
                    sync.phase = TurnPhase::Idle;
                    sync.queued_steers.clear();
                    self.bump_phase_gen(&mut sync);
                    drop(sync);
                    drop(st);
                    (self.emit)(SessionEventPayload::PromptResult {
                        client_message_id,
                        result: IpcPromptResult::Failed {
                            error: IpcError {
                                message: "Session is closed".to_string(),
                                code: Some("session_closed".to_string()),
                                diagnostic: None,
                            },
                        },
                    });
                    return;
                }
            }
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
        let handle = tokio::spawn(async move {
            this.run_turn_loop(turn_id, cancel).await;
        });
        *self.active_turn_task.lock().await = Some(handle);
    }

    /// Handles `session.steer`. Never cancels or interrupts in-flight tools.
    ///
    /// Uses a `watch` generation counter so `Finishing -> Idle` transitions
    /// can never lose wakeups, and rejects steers once the session is closed.
    pub async fn submit_steer(
        self: &Arc<Self>,
        client_message_id: String,
        blocks: Vec<IpcContentBlock>,
    ) {
        let content = ipc_blocks_to_user_parts(&blocks);
        let text = user_parts_to_display_text(&content);

        loop {
            let outcome = {
                let mut sync = self.turn_sync.lock().expect("turn sync lock");
                if sync.closed {
                    Err(None)
                } else {
                    match &sync.phase {
                        TurnPhase::Running { turn_id, .. } => {
                            let tid = turn_id.clone();
                            sync.queued_steers.push_back(PendingSteer {
                                client_message_id: client_message_id.clone(),
                                content: content.clone(),
                                text: text.clone(),
                            });
                            Ok(Some(tid))
                        }
                        TurnPhase::Idle => Ok(None),
                        TurnPhase::Finishing { .. } => {
                            // Subscribe and snapshot generation under the lock so no
                            // Finishing -> Idle transition can ever be missed.
                            let rx = self.phase_tx.subscribe();
                            let seen_gen = sync.phase_gen;
                            Err(Some((rx, seen_gen)))
                        }
                    }
                }
            };
            match outcome {
                Ok(Some(turn_id)) => {
                    (self.emit)(SessionEventPayload::PromptResult {
                        client_message_id,
                        result: IpcPromptResult::Steer { turn_id },
                    });
                    return;
                }
                Ok(None) => {
                    // No active turn: start a normal turn so no steer message is lost.
                    self.submit_prompt(
                        client_message_id,
                        IpcPromptInput::Message { content: blocks },
                        false,
                    )
                    .await;
                    return;
                }
                Err(None) => {
                    (self.emit)(SessionEventPayload::PromptResult {
                        client_message_id,
                        result: IpcPromptResult::Failed {
                            error: IpcError {
                                message: "Session is closed".to_string(),
                                code: Some("session_closed".to_string()),
                                diagnostic: None,
                            },
                        },
                    });
                    return;
                }
                Err(Some((mut rx, seen_gen))) => {
                    // Wait until phase_gen advances past seen_gen (guaranteed no lost wakeup).
                    if rx.wait_for(|&gen| gen != seen_gen).await.is_err() {
                        (self.emit)(SessionEventPayload::PromptResult {
                            client_message_id,
                            result: IpcPromptResult::Failed {
                                error: IpcError {
                                    message: "Session is closed".to_string(),
                                    code: Some("session_closed".to_string()),
                                    diagnostic: None,
                                },
                            },
                        });
                        return;
                    }
                }
            }
        }
    }

    /// Resolves a pending permission prompt and emits `approval.resolved`.
    pub fn resolve_approval(
        &self,
        permission_id: &str,
        decision: ApprovalDecision,
        selected_action_id: Option<String>,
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
                    selected_action_id,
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

    /// Cancels the active turn (if any) and clears pending approvals once.
    pub fn cancel_active_turn(&self) {
        let cancel = {
            let sync = self.turn_sync.lock().expect("turn sync lock");
            match &sync.phase {
                TurnPhase::Running { cancel, .. } => Some(cancel.clone()),
                TurnPhase::Idle | TurnPhase::Finishing { .. } => None,
            }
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

    /// Marks the session closed, cancels any active turn, **awaits** both the
    /// `TurnPhase::Idle` condition (covering any in-flight `submit_prompt` between
    /// setting `Running` and storing its `JoinHandle`) and the turn task handle so
    /// `ToolBatchResult`, `TurnMeta`, and terminal `TurnState` are committed and
    /// emitted strictly before closing the writer or emitting `SessionClosed`.
    /// On writer shutdown error, explicitly shuts down the MCP pool before returning.
    pub async fn close_and_extract(self: &Arc<Self>) -> Result<WarmSessionState, RworkerError> {
        let mut rx = {
            let mut sync = self.turn_sync.lock().expect("turn sync lock");
            sync.closed = true;
            self.bump_phase_gen(&mut sync);
            self.phase_tx.subscribe()
        };
        self.cancel_active_turn();

        // Wait until TurnPhase is Idle so even a concurrent submit_prompt that set
        // Running before registering active_turn_task finishes or aborts cleanly.
        loop {
            let (is_idle, seen_gen) = {
                let sync = self.turn_sync.lock().expect("turn sync lock");
                (matches!(sync.phase, TurnPhase::Idle), sync.phase_gen)
            };
            if is_idle {
                break;
            }
            if rx.wait_for(|&gen| gen != seen_gen).await.is_err() {
                break;
            }
        }

        let pending_task = self.active_turn_task.lock().await.take();
        if let Some(handle) = pending_task {
            let _ = handle.await;
        }
        // Clear any stray steers if the session was closed while idle/canceled.
        {
            let mut sync = self.turn_sync.lock().expect("turn sync lock");
            sync.queued_steers.clear();
        }
        let (writer_res, mcp_opt, snapshot) = {
            let mut st = self.core.lock().await;
            let writer_res = st.writer.shutdown().await;
            let mcp_opt = st.mcp.take();
            let snapshot = (
                st.persistence_session_id.clone(),
                st.transcript_path.clone(),
                st.cwd.clone(),
                st.frozen_system_prompt.clone(),
                st.frozen_tools_raw.clone(),
                st.skills.clone(),
                st.history.clone(),
                st.metas.clone(),
                st.metrics.clone(),
                st.settings.clone(),
                st.builtin.clone(),
                st.circuit_breaker.clone(),
            );
            (writer_res, mcp_opt, snapshot)
        };
        if let Err(err) = writer_res {
            if let Some(mcp) = mcp_opt {
                crate::manager::shutdown_mcp_arc(mcp, &self.session_id).await;
            }
            return Err(err);
        }
        let mcp = mcp_opt.ok_or_else(|| {
            RworkerError::Runtime("session MCP pool already extracted".to_string())
        })?;
        Ok(WarmSessionState {
            session_id: self.session_id.clone(),
            persistence_session_id: snapshot.0,
            transcript_path: snapshot.1,
            cwd: snapshot.2,
            frozen_system_prompt: snapshot.3,
            frozen_tools_raw: snapshot.4,
            skills: snapshot.5,
            history: snapshot.6,
            metas: snapshot.7,
            metrics: snapshot.8,
            settings: snapshot.9,
            builtin: snapshot.10,
            mcp,
            circuit_breaker: snapshot.11,
        })
    }

    fn bump_phase_gen(&self, sync: &mut TurnSyncState) {
        sync.phase_gen = sync.phase_gen.wrapping_add(1);
        let _ = self.phase_tx.send(sync.phase_gen);
    }

    fn next_turn_id(&self) -> String {
        let idx = self.turn_counter.fetch_add(1, Ordering::SeqCst) + 1;
        format!("turn_{idx}_{}", uuid::Uuid::new_v4().simple())
    }

    async fn drain_steers_into_history(&self) -> Vec<PendingSteer> {
        let drained: Vec<PendingSteer> = {
            let mut sync = self.turn_sync.lock().expect("turn sync lock");
            sync.queued_steers.drain(..).collect()
        };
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

    fn clear_queued_steers(&self) -> usize {
        let mut sync = self.turn_sync.lock().expect("turn sync lock");
        let n = sync.queued_steers.len();
        sync.queued_steers.clear();
        n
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

            let (
                req,
                driver,
                cwd,
                env,
                mode,
                tool_policy,
                builtin,
                mcp,
                spill,
                emit_metrics,
                ctx_max,
                refreshed_config,
            ) = {
                let mut st = self.core.lock().await;
                let refreshed_config = if st.settings.refresh_from_config(&self.overrides) {
                    Some(st.settings.to_ipc_state())
                } else {
                    None
                };
                let Some(mcp) = st.mcp.clone() else {
                    was_canceled = true;
                    break;
                };
                last_model = st.settings.model.clone();
                let req = LlmRequest {
                    // Use persistence_session_id so <!-- session_id -->, x-session-id,
                    // and prompt_cache_key stay identical across warm/cold reopens.
                    session_id: st.persistence_session_id.clone(),
                    model: st.settings.model.clone(),
                    instructions: st.frozen_system_prompt.clone(),
                    history: st.history.clone(),
                    tools_raw: st.frozen_tools_raw.clone(),
                    reasoning_effort: st.settings.effective_reasoning_effort(),
                    thinking_budget: st.settings.effective_thinking_budget(),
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
                    mcp,
                    spill,
                    st.emit_metrics,
                    st.settings.context_window_max_tokens(),
                    refreshed_config,
                )
            };

            if let Some(config_state) = refreshed_config {
                (self.emit)(SessionEventPayload::SessionConfig {
                    config: config_state,
                });
            }

            let mut stream = tokio::select! {
                biased;
                _ = cancel.cancelled() => {
                    was_canceled = true;
                    break;
                }
                res = driver.stream_response(req, cancel.clone()) => match res {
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
                }
            };

            let mut text_buffers: BTreeMap<String, String> = BTreeMap::new();
            let mut reasoning_buffers: BTreeMap<String, String> = BTreeMap::new();
            let mut throttler = StreamThrottler::new(throttle_ms);
            let mut items: Vec<AssistantItem> = Vec::new();
            let mut usage_this_step: Option<NormalizedUsage> = None;
            let mut stream_err: Option<LlmError> = None;

            loop {
                let next_deadline = throttler.next_deadline().map(tokio::time::Instant::from_std);
                let maybe_ev = tokio::select! {
                    biased;
                    _ = cancel.cancelled() => {
                        stream_err = Some(LlmError::Canceled);
                        break;
                    }
                    _ = async {
                        if let Some(deadline) = next_deadline {
                            tokio::time::sleep_until(deadline).await;
                        } else {
                            std::future::pending::<()>().await;
                        }
                    }, if next_deadline.is_some() => {
                        for (id, text) in throttler.take_due() {
                            emit_buffered_snapshot(&self.emit, &text_buffers, &reasoning_buffers, id, text);
                        }
                        continue;
                    }
                    ev = stream.next() => ev,
                };

                let Some(ev) = maybe_ev else {
                    break;
                };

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
                    Ok(LlmStreamEvent::FunctionCallAdded { .. }) => {
                        // Flush any pending text/reasoning snapshots before transitioning to tool calls.
                        for (id, text) in throttler.flush_all() {
                            emit_buffered_snapshot(&self.emit, &text_buffers, &reasoning_buffers, id, text);
                        }
                    }
                    Ok(LlmStreamEvent::FunctionCallArgsDelta { .. }) => {}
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
                        if let Some(configured_max) = ctx_max {
                            usage.context_window_max_tokens = Some(configured_max);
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
                emit_buffered_snapshot(&self.emit, &text_buffers, &reasoning_buffers, id, text);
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
                st.metrics.record_llm_step(u);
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
                let batch_outcome = execute_tool_batch(tool_calls, &batch_ctx, &mut cb).await;
                let results = batch_outcome.outputs;
                let interrupted_by_user = batch_outcome.interrupted_by_user;
                let updated_config = if let Some(next_mode) = batch_outcome.mode_transition {
                    let mut st = self.core.lock().await;
                    if st.settings.mode != next_mode {
                        st.settings.mode = next_mode;
                        Some(st.settings.to_ipc_state())
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(config_state) = updated_config {
                    (self.emit)(SessionEventPayload::SessionConfig {
                        config: config_state,
                    });
                }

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

            // No tool calls: check cancel before draining late steers, and atomically
            // transition Running -> Finishing when the queue is empty.
            if cancel.is_cancelled() {
                was_canceled = true;
                break;
            }

            let pending_steers = {
                let mut sync = self.turn_sync.lock().expect("turn sync lock");
                if !sync.queued_steers.is_empty() {
                    sync.queued_steers.drain(..).collect::<Vec<_>>()
                } else {
                    sync.phase = TurnPhase::Finishing {
                        turn_id: turn_id.clone(),
                    };
                    Vec::new()
                }
            };
            if !pending_steers.is_empty() {
                let mut st = self.core.lock().await;
                for steer in &pending_steers {
                    let entry_id = format!("usr_{}", uuid::Uuid::new_v4());
                    let entry = TurnEntry::User {
                        id: entry_id.clone(),
                        client_message_id: Some(steer.client_message_id.clone()),
                        content: steer.content.clone(),
                        is_steer: true,
                        timestamp_ms: now_millis(),
                    };
                    st.history.push(entry.clone());
                    let _ = st.writer.append(&TranscriptRecord::TurnEntry { entry });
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
                continue;
            }
            break;
        }

        // Transition Running -> Finishing and discard unconsumed queued steers on
        // error/cancel exit paths so can_stop_runtime never wedges false and stale
        // steers never leak into the next turn.
        {
            let mut sync = self.turn_sync.lock().expect("turn sync lock");
            if was_canceled || final_error.is_some() {
                sync.queued_steers.clear();
            }
            if matches!(&sync.phase, TurnPhase::Running { turn_id: tid, .. } if tid == &turn_id) {
                sync.phase = TurnPhase::Finishing {
                    turn_id: turn_id.clone(),
                };
            }
        }
        if was_canceled || final_error.is_some() {
            let _ = self.clear_queued_steers();
        }

        let elapsed_ms = started_at.elapsed().as_millis() as u64;
        let (turn_metrics, emit_metrics_flag) = {
            let mut st = self.core.lock().await;
            st.metrics.finish_turn();
            let metrics = last_usage.as_ref().map(|u| {
                format_turn_metrics(&last_model, elapsed_ms, u, st.metrics.llm_step_index)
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
            let sm = st.metrics.to_ipc_metrics();
            let emit_m = st.emit_metrics;
            drop(st);
            if emit_m {
                (self.emit)(SessionEventPayload::Metrics { metrics: sm });
            }
            (metrics, emit_m)
        };

        if let Some(err) = final_error {
            (self.emit)(SessionEventPayload::TurnState {
                turn_id: turn_id.clone(),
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
                turn_id: turn_id.clone(),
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
                turn_id: turn_id.clone(),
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

        // Only transition Finishing -> Idle AFTER TurnMeta is flushed and terminal
        // TurnState is emitted.
        {
            let mut sync = self.turn_sync.lock().expect("turn sync lock");
            if matches!(&sync.phase, TurnPhase::Finishing { turn_id: tid } if tid == &turn_id) {
                sync.phase = TurnPhase::Idle;
                self.bump_phase_gen(&mut sync);
            }
        }
    }
}

fn emit_buffered_snapshot(
    emit: &EventEmitter,
    text_buffers: &BTreeMap<String, String>,
    reasoning_buffers: &BTreeMap<String, String>,
    id: String,
    text: String,
) {
    if text_buffers.contains_key(&id) {
        emit(SessionEventPayload::TimelineItem {
            item: IpcTimelineItem::AssistantMessage {
                id: id.clone(),
                revert_token: None,
                text,
                message_id: Some(id),
            },
        });
    } else if reasoning_buffers.contains_key(&id) {
        emit(SessionEventPayload::TimelineItem {
            item: IpcTimelineItem::Reasoning {
                id,
                revert_token: None,
                text,
            },
        });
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

fn latest_recorded_usage(
    history: &[TurnEntry],
    metas: &[TranscriptRecord],
) -> Option<(Option<String>, NormalizedUsage)> {
    for meta in metas.iter().rev() {
        if let TranscriptRecord::TurnMeta {
            turn_id,
            usage: Some(usage),
            ..
        } = meta
        {
            return Some((Some(turn_id.clone()), usage.clone()));
        }
    }
    for entry in history.iter().rev() {
        if let TurnEntry::Assistant {
            turn_id,
            usage: Some(usage),
            ..
        } = entry
        {
            return Some((Some(turn_id.clone()), usage.clone()));
        }
    }
    None
}

/// Replays persisted conversation history and completed turn metadata as IPC events.
///
/// Skips emitting `TurnState("completed")` for `active_turn_id` when replaying a
/// live session with an in-flight turn, and gates `TurnState.metrics` on
/// `emit_metrics`.
fn replay_history(
    emit: &EventEmitter,
    history: &[TurnEntry],
    metas: &[TranscriptRecord],
    active_turn_id: Option<&str>,
    emit_metrics: bool,
) {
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
        if active_turn_id == Some(turn_id.as_str()) {
            continue;
        }
        let (elapsed_ms, metrics) = match meta_by_turn.get(&turn_id) {
            Some((ms, m)) => (
                Some(*ms),
                if emit_metrics && !m.is_empty() {
                    Some(m.clone())
                } else {
                    None
                },
            ),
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
