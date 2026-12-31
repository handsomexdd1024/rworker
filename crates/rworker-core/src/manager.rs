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
    freeze_responses_tools, is_safe_session_id, HistoryReplayMode, IpcError, IpcModel, IpcOutbound,
    IpcPersistence, IpcRequest, IpcSessionConfig, PromptFreezeInput, RworkerError,
    SessionEventPayload, SessionHeader, ToolDefinition, TranscriptRecord, WireError,
    IPC_PROTOCOL_VERSION,
};
use tokio::sync::{mpsc, Mutex as AsyncMutex, OwnedMutexGuard, RwLock};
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
    spawn_transcript_writer, TranscriptWriterHandle,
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
    /// Maps active `persistence_session_id` -> owning live IPC `session_id` so
    /// two live sessions can never share one transcript writer and `SessionClose`
    /// can lock the exact same sorted `[session_id, persistence_session_id]` keys
    /// as `SessionOpen`.
    live_persistence_owners: Mutex<HashMap<String, String>>,
    /// Keyed by stable `persistence_session_id` (not transient IPC `session_id`).
    warm_cache: Mutex<HashMap<String, WarmSessionState>>,
    /// Per-session async mutexes serializing concurrent open/close operations.
    session_locks: Mutex<HashMap<String, Arc<AsyncMutex<()>>>>,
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
            live_persistence_owners: Mutex::new(HashMap::new()),
            warm_cache: Mutex::new(HashMap::new()),
            session_locks: Mutex::new(HashMap::new()),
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
                let extras = self
                    .extra_default_models
                    .lock()
                    .expect("models lock")
                    .clone();
                match build_catalog(&self.overrides, &extras) {
                    Ok(catalog) => {
                        let _ = self.tx.send(IpcOutbound::Catalog { request_id, catalog });
                    }
                    Err(err) => {
                        self.send_failed(request_id, "catalog_failed", err.to_string());
                    }
                }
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
                // Pass `cancel` into `open_session` instead of dropping the future in
                // `tokio::select!` so MCP pools and warm cache entries are always cleaned up.
                let res = self
                    .open_session(&request_id, &session_id, config, persistence, history, cancel)
                    .await;
                self.finish_request(&request_id);
                if let Err(err) = res {
                    self.send_failed(request_id, "session_open_failed", err.to_string());
                }
            }
            IpcRequest::SessionClose {
                request_id,
                session_id,
            } => {
                // Resolve persistence_session_id BEFORE acquiring locks so SessionClose
                // locks the exact same sorted [session_id, persistence_session_id] key
                // set as SessionOpen, preventing dual-writer/warm-cache races.
                let persist_hint = {
                    let map = self
                        .live_persistence_owners
                        .lock()
                        .expect("live owners lock");
                    map.iter()
                        .find_map(|(pk, owner)| (owner == &session_id).then(|| pk.clone()))
                };
                let lock_keys = match persist_hint {
                    Some(pk) => vec![session_id.clone(), pk],
                    None => vec![session_id.clone()],
                };
                let _guard = self.lock_session_keys(&lock_keys).await;
                let removed = self.sessions.write().await.remove(&session_id);
                if let Some(handle) = removed {
                    let persist_key = handle.persistence_session_id().await;
                    {
                        let mut owners = self
                            .live_persistence_owners
                            .lock()
                            .expect("live owners lock");
                        if owners.get(&persist_key).map(String::as_str) == Some(session_id.as_str())
                        {
                            owners.remove(&persist_key);
                        }
                    }
                    let extract_res = handle.close_and_extract().await;
                    // Drop the Arc<SessionHandle> BEFORE calling Arc::try_unwrap(warm.mcp).
                    drop(handle);
                    match extract_res {
                        Ok(warm) => {
                            if warm.settings.persist {
                                self.warm_cache
                                    .lock()
                                    .expect("warm cache lock")
                                    .insert(persist_key, warm);
                            } else {
                                shutdown_mcp_arc(warm.mcp, &session_id).await;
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
                let extras = self
                    .extra_default_models
                    .lock()
                    .expect("models lock")
                    .clone();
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
                selected_action_id,
                updated_input,
                message,
                interrupt,
            } => {
                if let Some(handle) = self.session(&session_id).await {
                    handle.resolve_approval(
                        &permission_id,
                        decision,
                        selected_action_id,
                        updated_input,
                        message,
                        interrupt,
                    );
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

    /// Gracefully cancels active turns, awaits turn exit, flushes all JSONL writers,
    /// and shuts down every live and warm-cached MCP pool.
    pub async fn shutdown(&self) {
        let open_sessions: Vec<(String, Arc<SessionHandle>)> = {
            let mut map = self.sessions.write().await;
            map.drain().collect()
        };
        self.live_persistence_owners
            .lock()
            .expect("live owners lock")
            .clear();
        for (sid, handle) in open_sessions {
            let extract_res = handle.close_and_extract().await;
            // Drop handle BEFORE Arc::try_unwrap(warm.mcp).
            drop(handle);
            if let Ok(warm) = extract_res {
                shutdown_mcp_arc(warm.mcp, &sid).await;
            }
        }
        let warm_entries: Vec<(String, WarmSessionState)> = {
            let mut cache = self.warm_cache.lock().expect("warm cache lock");
            cache.drain().collect()
        };
        for (key, warm) in warm_entries {
            shutdown_mcp_arc(warm.mcp, &key).await;
        }
    }

    async fn lock_session_keys(&self, keys: &[String]) -> Vec<OwnedMutexGuard<()>> {
        let mut unique: Vec<String> = keys.to_vec();
        unique.sort();
        unique.dedup();
        let locks: Vec<Arc<AsyncMutex<()>>> = {
            let mut map = self.session_locks.lock().expect("session_locks lock");
            unique
                .into_iter()
                .map(|k| {
                    map.entry(k)
                        .or_insert_with(|| Arc::new(AsyncMutex::new(())))
                        .clone()
                })
                .collect()
        };
        let mut guards = Vec::with_capacity(locks.len());
        for lock in locks {
            guards.push(lock.lock_owned().await);
        }
        guards
    }

    async fn open_session(
        &self,
        request_id: &str,
        session_id: &str,
        config: IpcSessionConfig,
        persistence: Option<IpcPersistence>,
        history_mode: HistoryReplayMode,
        cancel: CancellationToken,
    ) -> Result<(), RworkerError> {
        if cancel.is_cancelled() {
            return Err(RworkerError::Runtime("request canceled".to_string()));
        }

        // Resolve and validate (persistence_session_id, transcript_path) up front
        // for ALL open paths (live, warm, cold, fresh).
        let (persistence_session_id, transcript_path) = if config.persist {
            let (pid, path) = resolve_session_transcript_path(
                &self.transcripts_dir,
                session_id,
                persistence.as_ref(),
            )?;
            (pid, Some(path))
        } else {
            let pid = persistence
                .as_ref()
                .map(|p| p.data.session_id.as_str())
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(session_id)
                .to_string();
            if !is_safe_session_id(&pid) {
                return Err(RworkerError::Wire(WireError::PathTraversal(format!(
                    "unsafe session id '{pid}'"
                ))));
            }
            (pid, None)
        };

        // Serialize concurrent open/close operations for both runtime and persistence keys.
        let _guards = self
            .lock_session_keys(&[session_id.to_string(), persistence_session_id.clone()])
            .await;

        if cancel.is_cancelled() {
            return Err(RworkerError::Runtime("request canceled".to_string()));
        }

        let extras = self
            .extra_default_models
            .lock()
            .expect("models lock")
            .clone();
        let caps = self.capabilities.lock().expect("caps lock").clone();
        let emit_metrics = caps.iter().any(|c| c == "session.metrics");
        let replay = history_mode == HistoryReplayMode::Replay;

        // 1. Live session already open under this IPC session_id: hot-swap MCP HTTP headers only.
        if let Some(existing) = self.session(session_id).await {
            let new_settings = SessionSettings::from_ipc(&config, &self.overrides, &extras)?;
            existing
                .warm_reopen_update(&config.mcp_servers, new_settings, emit_metrics)
                .await?;
            if cancel.is_cancelled() {
                return Err(RworkerError::Runtime("request canceled".to_string()));
            }
            existing.emit_open_sequence(request_id, &caps, replay).await;
            return Ok(());
        }

        // Prevent two distinct live IPC session_ids from sharing one persistence_session_id
        // and opening duplicate writers against the same JSONL transcript.
        if let Some(other_ipc) = self
            .live_persistence_owners
            .lock()
            .expect("live owners lock")
            .get(&persistence_session_id)
            .cloned()
        {
            if other_ipc != session_id {
                return Err(RworkerError::Runtime(format!(
                    "persistence session '{persistence_session_id}' is already open under session '{other_ipc}'"
                )));
            }
        }

        // 2. Warm in-memory cache hit keyed by persistence_session_id.
        let cached = self
            .warm_cache
            .lock()
            .expect("warm cache lock")
            .remove(&persistence_session_id);
        if let Some(mut warm) = cached {
            let new_settings = match SessionSettings::from_ipc_with_fallback(
                &config,
                &self.overrides,
                &extras,
                Some(warm.settings.model.as_str()),
                warm.settings.title.as_deref(),
            ) {
                Ok(s) => s,
                Err(err) => {
                    self.warm_cache
                        .lock()
                        .expect("warm cache lock")
                        .insert(persistence_session_id, warm);
                    return Err(err);
                }
            };

            // Validate ALL MCP HTTP headers before mutating any live client.
            let mut validated_headers: Vec<(String, rworker_wire::IpcMcpServerConfig)> = Vec::new();
            for (server_name, cfg) in &config.mcp_servers {
                if let rworker_wire::IpcMcpServerConfig::Http { headers, .. } = cfg {
                    if warm.mcp.http_header_names(server_name).is_some() {
                        if let Err(err) = rworker_mcp::parse_header_map(headers) {
                            self.warm_cache
                                .lock()
                                .expect("warm cache lock")
                                .insert(persistence_session_id, warm);
                            return Err(RworkerError::Config(format!(
                                "invalid MCP HTTP headers for '{server_name}': {}",
                                err.message
                            )));
                        }
                        validated_headers.push((server_name.clone(), cfg.clone()));
                    }
                }
            }

            // Spawn writer BEFORE committing header mutations or removing from cache.
            let writer = if new_settings.persist {
                match warm.transcript_path.clone().or(transcript_path) {
                    Some(path) => match spawn_transcript_writer(path.clone()).await {
                        Ok(w) => {
                            warm.transcript_path = Some(path);
                            w
                        }
                        Err(err) => {
                            self.warm_cache
                                .lock()
                                .expect("warm cache lock")
                                .insert(persistence_session_id, warm);
                            return Err(err);
                        }
                    },
                    None => TranscriptWriterHandle::noop(),
                }
            } else {
                TranscriptWriterHandle::noop()
            };

            if cancel.is_cancelled() {
                let _ = writer.shutdown().await;
                self.warm_cache
                    .lock()
                    .expect("warm cache lock")
                    .insert(persistence_session_id, warm);
                return Err(RworkerError::Runtime("request canceled".to_string()));
            }

            for (server_name, cfg) in validated_headers {
                if let rworker_wire::IpcMcpServerConfig::Http { headers, .. } = cfg {
                    if let Err(err) = warm.mcp.update_http_headers(&server_name, &headers) {
                        let _ = writer.shutdown().await;
                        self.warm_cache
                            .lock()
                            .expect("warm cache lock")
                            .insert(persistence_session_id, warm);
                        return Err(RworkerError::Config(format!(
                            "failed to hot-update MCP HTTP headers for '{server_name}': {}",
                            err.message
                        )));
                    }
                }
            }

            warm.session_id = session_id.to_string();
            warm.settings = new_settings;
            let handle = self.make_session_handle(warm, writer, emit_metrics);
            self.sessions
                .write()
                .await
                .insert(session_id.to_string(), handle.clone());
            self.live_persistence_owners
                .lock()
                .expect("live owners lock")
                .insert(persistence_session_id, session_id.to_string());
            handle.emit_open_sequence(request_id, &caps, replay).await;
            return Ok(());
        }

        // 3a. Cold recovery from existing append-only JSONL transcript (when persist == true).
        if let Some(ref path) = transcript_path {
            if path.exists() {
                let recovered = load_and_recover_transcript(path, &self.transcripts_dir).await?;
                if cancel.is_cancelled() {
                    return Err(RworkerError::Runtime("request canceled".to_string()));
                }
                let new_settings = SessionSettings::from_ipc_with_fallback(
                    &config,
                    &self.overrides,
                    &extras,
                    Some(recovered.header.model.as_str()),
                    recovered.header.title.as_deref(),
                )?;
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
                    .map_err(|e| {
                        RworkerError::Runtime(format!("MCP connection failed: {}", e.message))
                    })?,
                );
                if cancel.is_cancelled() {
                    shutdown_mcp_arc(mcp, session_id).await;
                    return Err(RworkerError::Runtime("request canceled".to_string()));
                }
                let writer = match spawn_transcript_writer(path.clone()).await {
                    Ok(w) => w,
                    Err(err) => {
                        shutdown_mcp_arc(mcp, session_id).await;
                        return Err(err);
                    }
                };
                if recovered.healed_unclosed_batch {
                    if let Some(last) = recovered.entries.last() {
                        if let Err(err) = writer.append(&TranscriptRecord::TurnEntry {
                            entry: last.clone(),
                        }) {
                            let _ = writer.shutdown().await;
                            shutdown_mcp_arc(mcp, session_id).await;
                            return Err(err);
                        }
                        if let Err(err) = writer.flush().await {
                            let _ = writer.shutdown().await;
                            shutdown_mcp_arc(mcp, session_id).await;
                            return Err(err);
                        }
                    }
                }
                let metrics =
                    SessionMetricsState::from_history_and_metas(&recovered.entries, &recovered.metas);
                let warm = WarmSessionState {
                    session_id: session_id.to_string(),
                    persistence_session_id: persistence_session_id.clone(),
                    transcript_path: Some(path.clone()),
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
                self.live_persistence_owners
                    .lock()
                    .expect("live owners lock")
                    .insert(persistence_session_id, session_id.to_string());
                handle.emit_open_sequence(request_id, &caps, replay).await;
                return Ok(());
            }
        }

        // 3b. Fresh session: assemble frozen system prompt and byte-frozen tool list once.
        let new_settings = SessionSettings::from_ipc(&config, &self.overrides, &extras)?;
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
        if cancel.is_cancelled() {
            shutdown_mcp_arc(mcp, session_id).await;
            return Err(RworkerError::Runtime("request canceled".to_string()));
        }

        let mut all_defs: Vec<ToolDefinition> = builtin.definitions();
        for entry in mcp.tools() {
            all_defs.push(entry.definition.clone());
        }
        let frozen_tools_raw = match freeze_responses_tools(&all_defs) {
            Ok(raw) => raw,
            Err(err) => {
                shutdown_mcp_arc(mcp, session_id).await;
                return Err(RworkerError::Wire(WireError::from(err)));
            }
        };
        // Embed persistence_session_id so frozen prompt matches LlmRequest x-session-id /
        // prompt_cache_key across warm and cold reopens under any IPC session_id.
        let frozen_system_prompt = build_frozen_system_prompt(&PromptFreezeInput {
            session_id: persistence_session_id.clone(),
            cwd: cwd.clone(),
            system_prompt: config.system_prompt.clone(),
            append_system_prompt: config.append_system_prompt.clone(),
        });

        let writer = if let Some(ref path) = transcript_path {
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
            let w = match spawn_transcript_writer(path.clone()).await {
                Ok(w) => w,
                Err(err) => {
                    shutdown_mcp_arc(mcp, session_id).await;
                    return Err(err);
                }
            };
            if let Err(err) = w.append(&TranscriptRecord::SessionHeader(header)) {
                let _ = w.shutdown().await;
                shutdown_mcp_arc(mcp, session_id).await;
                return Err(err);
            }
            if let Err(err) = w.flush().await {
                let _ = w.shutdown().await;
                shutdown_mcp_arc(mcp, session_id).await;
                return Err(err);
            }
            w
        } else {
            TranscriptWriterHandle::noop()
        };

        let warm = WarmSessionState {
            session_id: session_id.to_string(),
            persistence_session_id: persistence_session_id.clone(),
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
        self.live_persistence_owners
            .lock()
            .expect("live owners lock")
            .insert(persistence_session_id, session_id.to_string());
        handle.emit_open_sequence(request_id, &caps, replay).await;
        Ok(())
    }

    fn make_session_handle(
        &self,
        warm: WarmSessionState,
        writer: TranscriptWriterHandle,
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

pub(crate) async fn shutdown_mcp_arc(mcp: Arc<McpManager>, label: &str) {
    match Arc::try_unwrap(mcp) {
        Ok(owned) => owned.shutdown().await,
        Err(shared) => {
            tracing::warn!(
                session = %label,
                strong_count = Arc::strong_count(&shared),
                "cannot shut down McpManager cleanly: extra Arc references still held"
            );
        }
    }
}
