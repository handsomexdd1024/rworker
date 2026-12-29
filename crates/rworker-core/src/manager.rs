//! Process-wide `RuntimeManager` (`RuntimeHub`) multiplexing sessions over shared
//! loopback (`.no_proxy()`) and external `reqwest::Client` pools.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use rworker_mcp::McpManager;
use rworker_tools::{build_frozen_system_prompt, discover_skills, BuiltInToolRegistry};
use rworker_wire::{
    freeze_responses_tools, HistoryReplayMode, IpcError, IpcModel, IpcOutbound, IpcRequest,
    IpcSessionConfig, PromptFreezeInput, RworkerError, SessionEventPayload, SessionHeader,
    ToolDefinition, TranscriptRecord, IPC_PROTOCOL_VERSION,
};
use tokio::sync::{mpsc, RwLock};
use tokio_util::sync::CancellationToken;

use crate::batch::EventEmitter;
use crate::circuit_breaker::CircuitBreaker;
use crate::config::{
    build_catalog, extract_default_extra_models, RuntimeOverrides, SessionSettings,
};
use crate::metrics::{now_millis, timestamp_iso8601};
use crate::session::{
    LlmDriverFactory, ResponsesDriverFactory, SessionHandle, SessionMetricsState, WarmSessionState,
};
use crate::transcript::{
    list_transcript_summaries, load_and_recover_transcript, resolve_session_transcript_path,
    spawn_transcript_writer,
};

/// Shared runtime manager multiplexing all active `SessionActor` instances.
pub struct RuntimeManager {
    lo: reqwest::Client,
    ext: reqwest::Client,
    transcripts_dir: PathBuf,
    overrides: RuntimeOverrides,
    driver_factory: Arc<dyn LlmDriverFactory>,
    tx: mpsc::UnboundedSender<IpcOutbound>,
    sessions: RwLock<HashMap<String, Arc<SessionHandle>>>,
    warm_cache: Mutex<HashMap<String, WarmSessionState>>,
    capabilities: Mutex<Vec<String>>,
    extra_default_models: Mutex<Vec<IpcModel>>,
    in_flight_requests: Mutex<HashMap<String, CancellationToken>>,
    seq: Arc<AtomicU64>,
}

/// Alias matching the prompt's `RuntimeHub` naming.
pub type RuntimeHub = RuntimeManager;

impl RuntimeManager {
    /// Creates a `RuntimeManager` backed by the default `ResponsesDriverFactory`
    /// and isolated loopback (`.no_proxy()`) / external `reqwest::Client` pools.
    pub fn new(
        transcripts_dir: PathBuf,
        tx: mpsc::UnboundedSender<IpcOutbound>,
    ) -> Result<Self, RworkerError> {
        Self::with_options(
            transcripts_dir,
            tx,
            RuntimeOverrides::default(),
            Arc::new(ResponsesDriverFactory),
        )
    }

    /// Creates a `RuntimeManager` with explicit overrides and custom `LlmDriverFactory`.
    pub fn with_options(
        transcripts_dir: PathBuf,
        tx: mpsc::UnboundedSender<IpcOutbound>,
        overrides: RuntimeOverrides,
        driver_factory: Arc<dyn LlmDriverFactory>,
    ) -> Result<Self, RworkerError> {
        let connect_timeout = Duration::from_millis(overrides.connect_timeout_ms.unwrap_or(15_000));
        let lo = reqwest::Client::builder()
            .no_proxy()
            .connect_timeout(connect_timeout)
            .build()
            .map_err(|e| RworkerError::Runtime(format!("failed to build loopback client: {e}")))?;
        let ext = reqwest::Client::builder()
            .connect_timeout(connect_timeout)
            .build()
            .map_err(|e| RworkerError::Runtime(format!("failed to build external client: {e}")))?;

        Ok(Self {
            lo,
            ext,
            transcripts_dir,
            overrides,
            driver_factory,
            tx,
            sessions: RwLock::new(HashMap::new()),
            warm_cache: Mutex::new(HashMap::new()),
            capabilities: Mutex::new(Vec::new()),
            extra_default_models: Mutex::new(extract_default_extra_models(None)),
            in_flight_requests: Mutex::new(HashMap::new()),
            seq: Arc::new(AtomicU64::new(0)),
        })
    }

    /// Shared `.no_proxy()` HTTP client for loopback endpoints (`127.0.0.1`, `localhost`, `::1`).
    pub fn loopback_client(&self) -> &reqwest::Client {
        &self.lo
    }

    /// Shared HTTP client for non-loopback endpoints.
    pub fn external_client(&self) -> &reqwest::Client {
        &self.ext
    }

    /// Returns a live session handle by ID, if open.
    pub async fn session(&self, session_id: &str) -> Option<Arc<SessionHandle>> {
        self.sessions.read().await.get(session_id).cloned()
    }

    /// Dispatches a single inbound IPC request.
    pub async fn handle_request(&self, req: IpcRequest) {
        match req {
            IpcRequest::Initialize {
                request_id,
                protocol_version,
                capabilities,
                defaults,
            } => {
                if protocol_version != IPC_PROTOCOL_VERSION {
                    self.send_failed(
                        request_id,
                        "protocol_mismatch",
                        format!(
                            "unsupported protocol version {protocol_version} (expected {IPC_PROTOCOL_VERSION})"
                        ),
                    );
                    return;
                }
                let extras = extract_default_extra_models(defaults.as_ref());
                *self.capabilities.lock().expect("caps lock") = capabilities.clone();
                *self.extra_default_models.lock().expect("models lock") = extras;
                let _ = self.tx.send(IpcOutbound::Initialized {
                    request_id,
                    protocol_version: IPC_PROTOCOL_VERSION,
                    rworker_version: env!("CARGO_PKG_VERSION").to_string(),
                    capabilities,
                });
            }
            IpcRequest::Catalog { request_id, .. } => {
                let extras = self.extra_default_models.lock().expect("models lock").clone();
                let catalog = build_catalog(&self.overrides, &extras);
                let _ = self.tx.send(IpcOutbound::Catalog { request_id, catalog });
            }
            IpcRequest::SessionsList {
                request_id,
                query,
                cwd,
                limit,
            } => {
                match list_transcript_summaries(
                    &self.transcripts_dir,
                    query.as_deref(),
                    cwd.as_deref(),
                    limit,
                )
                .await
                {
                    Ok(sessions) => {
                        let _ = self.tx.send(IpcOutbound::Sessions {
                            request_id,
                            sessions,
                        });
                    }
                    Err(err) => {
                        self.send_failed(request_id, "sessions_list_failed", err.to_string());
                    }
                }
            }
            IpcRequest::SessionOpen {
                request_id,
                session_id,
                config,
                persistence,
                history,
            } => {
                let cancel = self.register_request(&request_id);
                let res = tokio::select! {
                    biased;
                    _ = cancel.cancelled() => Err(RworkerError::Runtime("request canceled".to_string())),
                    r = self.open_session(&request_id, &session_id, config, persistence, history) => r,
                };
                self.finish_request(&request_id);
                if let Err(err) = res {
                    self.send_failed(request_id, "session_open_failed", err.to_string());
                }
            }
            IpcRequest::SessionClose {
                request_id,
                session_id,
            } => {
                let removed = self.sessions.write().await.remove(&session_id);
                if let Some(handle) = removed {
                    match handle.close_and_extract().await {
                        Ok(warm) => {
                            if warm.settings.persist {
                                self.warm_cache
                                    .lock()
                                    .expect("warm cache lock")
                                    .insert(session_id.clone(), warm);
                            } else if let Ok(mcp) = Arc::try_unwrap(warm.mcp) {
                                mcp.shutdown().await;
                            }
                        }
                        Err(err) => {
                            self.send_failed(request_id, "session_close_failed", err.to_string());
                            return;
                        }
                    }
                    self.emit_event(
                        &session_id,
                        SessionEventPayload::SessionClosed { error: None },
                    );
                }
                let _ = self.tx.send(IpcOutbound::RequestCompleted { request_id });
            }
            IpcRequest::SessionPrompt {
                session_id,
                client_message_id,
                input,
                clear_pending_permissions,
            } => {
                let Some(handle) = self.session(&session_id).await else {
                    self.emit_event(
                        &session_id,
                        SessionEventPayload::PromptResult {
                            client_message_id,
                            result: rworker_wire::IpcPromptResult::Failed {
                                error: IpcError {
                                    message: format!("session not found: {session_id}"),
                                    code: Some("session_not_found".to_string()),
                                    diagnostic: None,
                                },
                            },
                        },
                    );
                    return;
                };
                handle
                    .submit_prompt(client_message_id, input, clear_pending_permissions)
                    .await;
            }
            IpcRequest::SessionSteer {
                session_id,
                client_message_id,
                content,
            } => {
                let Some(handle) = self.session(&session_id).await else {
                    self.emit_event(
                        &session_id,
                        SessionEventPayload::PromptResult {
                            client_message_id,
                            result: rworker_wire::IpcPromptResult::Failed {
                                error: IpcError {
                                    message: format!("session not found: {session_id}"),
                                    code: Some("session_not_found".to_string()),
                                    diagnostic: None,
                                },
                            },
                        },
                    );
                    return;
                };
                handle.submit_steer(client_message_id, content).await;
            }
            IpcRequest::SessionCancel {
                request_id,
                session_id,
            } => {
                if let Some(handle) = self.session(&session_id).await {
                    handle.cancel_active_turn();
                }
                let _ = self.tx.send(IpcOutbound::RequestCompleted { request_id });
            }
            IpcRequest::SessionCanStopRuntime {
                request_id,
                session_id,
            } => {
                // Strictly reply ONLY `session.can_stop_runtime` (never `request.completed`).
                let can_stop = match self.session(&session_id).await {
                    Some(handle) => handle.can_stop_runtime(),
                    None => true,
                };
                let _ = self.tx.send(IpcOutbound::CanStopRuntime {
                    request_id,
                    session_id,
                    can_stop,
                });
            }
            IpcRequest::SessionConfigure {
                request_id,
                session_id,
                changes,
            } => {
                let Some(handle) = self.session(&session_id).await else {
                    self.send_failed(
                        request_id,
                        "session_not_found",
                        format!("session not found: {session_id}"),
                    );
                    return;
                };
                let extras = self.extra_default_models.lock().expect("models lock").clone();
                match handle.configure(&changes, &extras).await {
                    Ok(()) => {
                        let _ = self.tx.send(IpcOutbound::RequestCompleted { request_id });
                    }
                    Err(err) => {
                        self.send_failed(request_id, "invalid_config", err.to_string());
                    }
                }
            }
            IpcRequest::ApprovalResolve {
                session_id,
                permission_id,
                decision,
                updated_input,
                message,
                interrupt,
                ..
            } => {
                if let Some(handle) = self.session(&session_id).await {
                    handle.resolve_approval(&permission_id, decision, updated_input, message, interrupt);
                }
            }
            IpcRequest::RequestCancel { request_id } => {
                if let Some(token) = self
                    .in_flight_requests
                    .lock()
                    .expect("in_flight lock")
                    .remove(&request_id)
                {
                    token.cancel();
                }
            }
            IpcRequest::Shutdown { request_id } => {
                self.shutdown().await;
                if let Some(rid) = request_id {
                    let _ = self.tx.send(IpcOutbound::RequestCompleted { request_id: rid });
                }
            }
        }
    }

    /// Gracefully cancels active turns, flushes all JSONL writers, and shuts down MCP pools.
    pub async fn shutdown(&self) {
        let open_sessions: Vec<(String, Arc<SessionHandle>)> = {
            let mut map = self.sessions.write().await;
            map.drain().collect()
        };
        for (_, handle) in open_sessions {
            if let Ok(warm) = handle.close_and_extract().await {
                if let Ok(mcp) = Arc::try_unwrap(warm.mcp) {
                    mcp.shutdown().await;
                }
            }
        }
        let warm_entries: Vec<WarmSessionState> = {
            let mut cache = self.warm_cache.lock().expect("warm cache lock");
            cache.drain().map(|(_, v)| v).collect()
        };
        for warm in warm_entries {
            if let Ok(mcp) = Arc::try_unwrap(warm.mcp) {
                mcp.shutdown().await;
            }
        }
    }

    async fn open_session(
        &self,
        request_id: &str,
        session_id: &str,
        config: IpcSessionConfig,
        persistence: Option<rworker_wire::IpcPersistence>,
        history_mode: HistoryReplayMode,
    ) -> Result<(), RworkerError> {
        let extras = self.extra_default_models.lock().expect("models lock").clone();
        let caps = self.capabilities.lock().expect("caps lock").clone();
        let emit_metrics = caps.iter().any(|c| c == "session.metrics");
        let new_settings = SessionSettings::from_ipc(&config, &self.overrides, &extras)?;
        let replay = history_mode == HistoryReplayMode::Replay;

        // 1. Live session already open: hot-swap MCP HTTP headers only.
        if let Some(existing) = self.session(session_id).await {
            existing
                .warm_reopen_update(&config.mcp_servers, new_settings, emit_metrics)
                .await?;
            existing.emit_open_sequence(request_id, &caps, replay).await;
            return Ok(());
        }

        // 2. Warm in-memory cache hit: hot-swap MCP HTTP headers, never reorder schema.
        let cached = self
            .warm_cache
            .lock()
            .expect("warm cache lock")
            .remove(session_id);
        if let Some(mut warm) = cached {
            for (server_name, cfg) in &config.mcp_servers {
                if let rworker_wire::IpcMcpServerConfig::Http { headers, .. } = cfg {
                    if warm.mcp.http_header_names(server_name).is_some() {
                        warm.mcp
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
            warm.settings = new_settings;
            let writer = spawn_transcript_writer(warm.transcript_path.clone()).await?;
            let handle = self.make_session_handle(warm, writer, emit_metrics);
            self.sessions
                .write()
                .await
                .insert(session_id.to_string(), handle.clone());
            handle.emit_open_sequence(request_id, &caps, replay).await;
            return Ok(());
        }

        // 3. Cold open: resolve confined transcript path.
        let (persistence_session_id, transcript_path) =
            resolve_session_transcript_path(&self.transcripts_dir, session_id, persistence.as_ref())?;

        // 3a. Cold recovery from existing append-only JSONL transcript.
        if transcript_path.exists() {
            let recovered = load_and_recover_transcript(&transcript_path, &self.transcripts_dir).await?;
            let cwd = PathBuf::from(&recovered.header.cwd);
            let skills = discover_skills(&cwd);
            let mcp = Arc::new(
                McpManager::connect_all(
                    &config.mcp_servers,
                    self.lo.clone(),
                    self.ext.clone(),
                    &cwd,
                )
                .await
                .map_err(|e| RworkerError::Runtime(format!("MCP connection failed: {}", e.message)))?,
            );
            let writer = spawn_transcript_writer(transcript_path.clone()).await?;
            if recovered.healed_unclosed_batch {
                if let Some(last) = recovered.entries.last() {
                    let _ = writer.append(&TranscriptRecord::TurnEntry {
                        entry: last.clone(),
                    });
                    let _ = writer.flush().await;
                }
            }
            let metrics = SessionMetricsState::from_metas(&recovered.metas);
            let warm = WarmSessionState {
                session_id: session_id.to_string(),
                persistence_session_id,
                transcript_path,
                cwd,
                frozen_system_prompt: recovered.header.frozen_system_prompt,
                frozen_tools_raw: recovered.header.frozen_tools_raw,
                skills,
                history: recovered.entries,
                metas: recovered.metas,
                metrics,
                settings: new_settings,
                builtin: Arc::new(BuiltInToolRegistry::new()),
                mcp,
                circuit_breaker: CircuitBreaker::new(),
            };
            let handle = self.make_session_handle(warm, writer, emit_metrics);
            self.sessions
                .write()
                .await
                .insert(session_id.to_string(), handle.clone());
            handle.emit_open_sequence(request_id, &caps, replay).await;
            return Ok(());
        }

        // 3b. Fresh session: assemble frozen system prompt and byte-frozen tool list once.
        let cwd = PathBuf::from(&config.cwd);
        let skills = discover_skills(&cwd);
        let builtin = Arc::new(BuiltInToolRegistry::new());
        let mcp = Arc::new(
            McpManager::connect_all(
                &config.mcp_servers,
                self.lo.clone(),
                self.ext.clone(),
                &cwd,
            )
            .await
            .map_err(|e| RworkerError::Runtime(format!("MCP connection failed: {}", e.message)))?,
        );
        let mut all_defs: Vec<ToolDefinition> = builtin.definitions();
        for entry in mcp.tools() {
            all_defs.push(entry.definition.clone());
        }
        let frozen_tools_raw =
            freeze_responses_tools(&all_defs).map_err(rworker_wire::WireError::from)?;
        let frozen_system_prompt = build_frozen_system_prompt(&PromptFreezeInput {
            session_id: session_id.to_string(),
            cwd: cwd.clone(),
            system_prompt: config.system_prompt.clone(),
            append_system_prompt: config.append_system_prompt.clone(),
        });

        let header = SessionHeader {
            schema_version: 1,
            session_id: persistence_session_id.clone(),
            cwd: cwd.display().to_string(),
            model: new_settings.model.clone(),
            created_at_ms: now_millis(),
            frozen_system_prompt: frozen_system_prompt.clone(),
            frozen_tools_raw: frozen_tools_raw.clone(),
            title: new_settings.title.clone(),
        };
        let writer = spawn_transcript_writer(transcript_path.clone()).await?;
        writer.append(&TranscriptRecord::SessionHeader(header))?;
        let _ = writer.flush().await;

        let warm = WarmSessionState {
            session_id: session_id.to_string(),
            persistence_session_id,
            transcript_path,
            cwd,
            frozen_system_prompt,
            frozen_tools_raw,
            skills,
            history: Vec::new(),
            metas: Vec::new(),
            metrics: SessionMetricsState::default(),
            settings: new_settings,
            builtin,
            mcp,
            circuit_breaker: CircuitBreaker::new(),
        };
        let handle = self.make_session_handle(warm, writer, emit_metrics);
        self.sessions
            .write()
            .await
            .insert(session_id.to_string(), handle.clone());
        handle.emit_open_sequence(request_id, &caps, replay).await;
        Ok(())
    }

    fn make_session_handle(
        &self,
        warm: WarmSessionState,
        writer: crate::transcript::TranscriptWriterHandle,
        emit_metrics: bool,
    ) -> Arc<SessionHandle> {
        let tx = self.tx.clone();
        let sid = warm.session_id.clone();
        let seq_counter = Arc::clone(&self.seq);
        let emit: EventEmitter = Arc::new(move |payload| {
            let seq = seq_counter.fetch_add(1, Ordering::SeqCst) + 1;
            let _ = tx.send(IpcOutbound::Event {
                session_id: sid.clone(),
                seq,
                timestamp: timestamp_iso8601(),
                payload,
            });
        });
        Arc::new(SessionHandle::new(
            warm,
            writer,
            self.lo.clone(),
            self.ext.clone(),
            self.overrides.clone(),
            self.driver_factory.clone(),
            emit,
            emit_metrics,
        ))
    }

    fn emit_event(&self, session_id: &str, payload: SessionEventPayload) {
        let seq = self.seq.fetch_add(1, Ordering::SeqCst) + 1;
        let _ = self.tx.send(IpcOutbound::Event {
            session_id: session_id.to_string(),
            seq,
            timestamp: timestamp_iso8601(),
            payload,
        });
    }

    fn send_failed(&self, request_id: String, code: &str, message: String) {
        let _ = self.tx.send(IpcOutbound::RequestFailed {
            request_id,
            error: IpcError {
                message,
                code: Some(code.to_string()),
                diagnostic: None,
            },
        });
    }

    fn register_request(&self, request_id: &str) -> CancellationToken {
        let token = CancellationToken::new();
        self.in_flight_requests
            .lock()
            .expect("in_flight lock")
            .insert(request_id.to_string(), token.clone());
        token
    }

    fn finish_request(&self, request_id: &str) {
        self.in_flight_requests
            .lock()
            .expect("in_flight lock")
            .remove(request_id);
    }
}
