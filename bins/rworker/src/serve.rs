//! `rworker serve --stdio` multiplexed NDJSON daemon.
//!
//! Hard invariant: `stdout` carries strictly single-line valid UTF-8 JSON
//! `IpcOutbound` frames written by one dedicated writer thread. All logs and
//! diagnostics write exclusively to `stderr`.

use std::collections::HashMap;
use std::io::{self, BufRead, BufWriter, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result};
use rworker_core::{timestamp_iso8601, ResponsesDriverFactory, RuntimeManager, RuntimeOverrides};
use rworker_wire::{
    ApiProtocol, IpcError, IpcOutbound, IpcPromptResult, IpcRequest, SessionEventPayload,
};
use tokio::sync::mpsc;
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;

#[derive(Debug, Clone)]
pub struct ServeOptions {
    pub upstream: Option<String>,
    pub bili: Option<String>,
    pub api_protocol: Option<ApiProtocol>,
    pub model: Option<String>,
    pub config_file: PathBuf,
    pub transcripts_dir: PathBuf,
}

enum ExitReason {
    StdinEof,
    ShutdownRequest(Option<String>),
    Signal(&'static str),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OpenPhase {
    Queued,
    Starting,
    Canceled,
}

struct SessionQueue {
    tx: mpsc::UnboundedSender<SessionWork>,
    enqueued_seq: Arc<AtomicU64>,
    cancel_through_seq: Arc<AtomicU64>,
}

enum SessionWork {
    Lifecycle(IpcRequest),
    PromptOrSteer {
        seq: u64,
        session_id: String,
        client_message_id: String,
        req: IpcRequest,
    },
}

/// Runs the multiplexed NDJSON IPC loop until `shutdown`, stdin EOF, SIGINT, or SIGTERM.
pub async fn run_serve_stdio(opts: ServeOptions) -> Result<()> {
    let (tx, mut rx) = mpsc::unbounded_channel::<IpcOutbound>();

    // Dedicated single-writer thread locking stdout. Each outbound frame is
    // serialized to an in-memory Vec<u8> first so partial JSON bytes can never
    // be written into BufWriter on error, and BrokenPipe exits cleanly.
    let writer_handle = std::thread::Builder::new()
        .name("rworker-stdout-writer".to_string())
        .spawn(move || -> io::Result<()> {
            let stdout = io::stdout();
            let lock = stdout.lock();
            let mut writer = BufWriter::new(lock);
            while let Some(msg) = rx.blocking_recv() {
                let bytes = match serde_json::to_vec(&msg) {
                    Ok(b) => b,
                    Err(err) => {
                        tracing::error!(error = %err, "failed to serialize outbound IPC frame");
                        continue;
                    }
                };
                writer.write_all(&bytes)?;
                writer.write_all(b"\n")?;
                writer.flush()?;
            }
            writer.flush()
        })
        .context("failed to spawn stdout writer thread")?;

    let overrides = RuntimeOverrides {
        upstream_base_url: opts.upstream,
        bili_proxy_url: opts.bili,
        api_protocol: opts.api_protocol,
        default_model: opts.model,
        config_file: Some(opts.config_file),
        ..RuntimeOverrides::default()
    };

    let manager = Arc::new(
        RuntimeManager::with_options(
            opts.transcripts_dir,
            tx.clone(),
            overrides,
            Arc::new(ResponsesDriverFactory),
        )
        .context("failed to initialize RuntimeManager")?,
    );

    let signal_cancel = CancellationToken::new();
    let signal_name = Arc::new(tokio::sync::OnceCell::<&'static str>::new());
    spawn_signal_watcher(signal_cancel.clone(), signal_name.clone());

    // Dedicated OS thread for stdin so SIGINT/SIGTERM never blocks Tokio runtime
    // teardown on a stuck `spawn_blocking` `read(0)` from `tokio::io::stdin()`.
    let (in_tx, mut in_rx) = mpsc::unbounded_channel::<io::Result<String>>();
    std::thread::Builder::new()
        .name("rworker-stdin-reader".to_string())
        .spawn(move || {
            let stdin = io::stdin();
            let mut reader = io::BufReader::new(stdin.lock());
            let mut line = String::new();
            loop {
                line.clear();
                match reader.read_line(&mut line) {
                    Ok(0) => break,
                    Ok(_) => {
                        if in_tx.send(Ok(std::mem::take(&mut line))).is_err() {
                            break;
                        }
                    }
                    Err(err) => {
                        let _ = in_tx.send(Err(err));
                        break;
                    }
                }
            }
        })
        .context("failed to spawn stdin reader thread")?;

    let mut tasks: JoinSet<()> = JoinSet::new();
    let mut session_queues: HashMap<String, SessionQueue> = HashMap::new();
    let open_states: Arc<Mutex<HashMap<String, OpenPhase>>> =
        Arc::new(Mutex::new(HashMap::new()));
    let synthetic_seq = Arc::new(AtomicU64::new(1_000_000_000));

    let exit_reason = loop {
        tokio::select! {
            biased;
            _ = signal_cancel.cancelled() => {
                let sig = signal_name.get().copied().unwrap_or("signal");
                break ExitReason::Signal(sig);
            }
            Some(joined) = tasks.join_next(), if !tasks.is_empty() => {
                if let Err(err) = joined {
                    tracing::warn!(error = %err, "dispatched IPC request task failed");
                }
            }
            next_line = in_rx.recv() => {
                let line = match next_line {
                    Some(Ok(line)) => line,
                    None => break ExitReason::StdinEof,
                    Some(Err(err)) => {
                        tracing::error!(error = %err, "failed to read line from stdin");
                        break ExitReason::StdinEof;
                    }
                };
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }

                let req: IpcRequest = match serde_json::from_str(trimmed) {
                    Ok(req) => req,
                    Err(err) => {
                        tracing::warn!(error = %err, "ignoring malformed inbound IPC frame");
                        if let Some(request_id) = extract_request_id(trimmed) {
                            let _ = tx.send(IpcOutbound::RequestFailed {
                                request_id,
                                error: IpcError {
                                    message: format!("invalid IPC request JSON: {err}"),
                                    code: Some("invalid_request".to_string()),
                                    diagnostic: None,
                                },
                            });
                        }
                        continue;
                    }
                };

                match req {
                    // Handle Initialize inline so negotiated capabilities and extra default
                    // models are guaranteed visible to every subsequent request.
                    IpcRequest::Initialize { .. } => {
                        manager.handle_request(req).await;
                    }
                    IpcRequest::Shutdown { request_id } => {
                        break ExitReason::ShutdownRequest(request_id);
                    }
                    // Non-blocking fast lane: never stall cancellations, approvals, or
                    // runtime-stop probes behind a slow session.open or session.close.
                    IpcRequest::RequestCancel { request_id } => {
                        let was_starting = {
                            let mut map = open_states.lock().expect("open_states lock");
                            match map.get_mut(&request_id) {
                                Some(phase @ OpenPhase::Queued) => {
                                    *phase = OpenPhase::Canceled;
                                    false
                                }
                                Some(OpenPhase::Starting) => true,
                                _ => false,
                            }
                        };
                        let mgr = Arc::clone(&manager);
                        let states = Arc::clone(&open_states);
                        tasks.spawn(async move {
                            cancel_open_request(mgr, states, request_id, was_starting).await;
                        });
                    }
                    IpcRequest::SessionCancel {
                        ref session_id, ..
                    } => {
                        // Advance cancel_through_seq synchronously on the reader loop so any
                        // previously queued SessionPrompt/SessionSteer on this session is
                        // skipped even if the fast-lane SessionCancel runs ahead of it.
                        if let Some(q) = session_queues.get(session_id) {
                            let target = q.enqueued_seq.load(Ordering::SeqCst);
                            q.cancel_through_seq.fetch_max(target, Ordering::SeqCst);
                        }
                        let mgr = Arc::clone(&manager);
                        tasks.spawn(async move {
                            mgr.handle_request(req).await;
                        });
                    }
                    IpcRequest::ApprovalResolve { .. }
                    | IpcRequest::SessionCanStopRuntime { .. }
                    | IpcRequest::Catalog { .. }
                    | IpcRequest::SessionsList { .. } => {
                        let mgr = Arc::clone(&manager);
                        tasks.spawn(async move {
                            mgr.handle_request(req).await;
                        });
                    }
                    // Per-session FIFO lane preserves strict stdin causality for
                    // open -> configure -> prompt -> steer -> close on each session while
                    // allowing full concurrency across distinct sessions.
                    IpcRequest::SessionOpen {
                        ref request_id,
                        ref session_id,
                        ..
                    } => {
                        open_states
                            .lock()
                            .expect("open_states lock")
                            .insert(request_id.clone(), OpenPhase::Queued);
                        let q = get_or_spawn_session_queue(
                            &mut session_queues,
                            &mut tasks,
                            session_id,
                            Arc::clone(&manager),
                            Arc::clone(&open_states),
                            tx.clone(),
                            Arc::clone(&synthetic_seq),
                        );
                        let _ = q.tx.send(SessionWork::Lifecycle(req));
                    }
                    IpcRequest::SessionConfigure {
                        ref session_id, ..
                    }
                    | IpcRequest::SessionClose {
                        ref session_id, ..
                    } => {
                        let q = get_or_spawn_session_queue(
                            &mut session_queues,
                            &mut tasks,
                            session_id,
                            Arc::clone(&manager),
                            Arc::clone(&open_states),
                            tx.clone(),
                            Arc::clone(&synthetic_seq),
                        );
                        let _ = q.tx.send(SessionWork::Lifecycle(req));
                    }
                    IpcRequest::SessionPrompt {
                        ref session_id,
                        ref client_message_id,
                        ..
                    }
                    | IpcRequest::SessionSteer {
                        ref session_id,
                        ref client_message_id,
                        ..
                    } => {
                        let sid = session_id.clone();
                        let cmid = client_message_id.clone();
                        let q = get_or_spawn_session_queue(
                            &mut session_queues,
                            &mut tasks,
                            &sid,
                            Arc::clone(&manager),
                            Arc::clone(&open_states),
                            tx.clone(),
                            Arc::clone(&synthetic_seq),
                        );
                        let seq = q.enqueued_seq.fetch_add(1, Ordering::SeqCst) + 1;
                        let _ = q.tx.send(SessionWork::PromptOrSteer {
                            seq,
                            session_id: sid,
                            client_message_id: cmid,
                            req,
                        });
                    }
                }
            }
        }
    };

    // Stop accepting new per-session work immediately.
    session_queues.clear();

    let shutdown_request_id = match exit_reason {
        ExitReason::StdinEof => {
            tracing::debug!("stdin EOF received; shutting down RuntimeManager");
            None
        }
        ExitReason::Signal(sig) => {
            tracing::info!(signal = sig, "shutdown signal received; shutting down RuntimeManager");
            None
        }
        ExitReason::ShutdownRequest(rid) => {
            tracing::debug!("shutdown request received; shutting down RuntimeManager");
            rid
        }
    };

    // 1. Cancel every queued or in-flight SessionOpen so blocked MCP connects wake immediately.
    let active_opens: Vec<String> = {
        let mut map = open_states.lock().expect("open_states lock");
        let mut starting = Vec::new();
        for (req_id, phase) in map.iter_mut() {
            match *phase {
                OpenPhase::Queued => *phase = OpenPhase::Canceled,
                OpenPhase::Starting => starting.push(req_id.clone()),
                OpenPhase::Canceled => {}
            }
        }
        starting
    };
    for req_id in active_opens {
        manager
            .handle_request(IpcRequest::RequestCancel { request_id: req_id })
            .await;
    }

    // 2. Shut down RuntimeManager promptly (well within bridge.ts's 1500ms budget).
    //    Active turns are canceled immediately, which also unblocks any waiting SessionClose.
    manager.shutdown().await;

    // 3. Give fast completing tasks a brief grace window, then abort & join all remaining tasks
    //    so zero background workers can insert orphan sessions after shutdown.
    drain_tasks(&mut tasks, Duration::from_millis(250)).await;
    tasks.abort_all();
    while tasks.join_next().await.is_some() {}

    // 4. Final idempotent shutdown after all tasks have exited guarantees zero orphan
    //    SessionHandles, MCP child processes, or transcript writers survive.
    manager.shutdown().await;

    if let Some(request_id) = shutdown_request_id {
        let _ = tx.send(IpcOutbound::RequestCompleted { request_id });
    }

    // Drop RuntimeManager and our local `tx` so the writer thread sees channel close and flushes.
    drop(manager);
    drop(tx);

    match tokio::task::spawn_blocking(move || writer_handle.join()).await {
        Ok(Ok(Ok(()))) => Ok(()),
        Ok(Ok(Err(err))) if err.kind() == io::ErrorKind::BrokenPipe => {
            tracing::debug!("stdout pipe closed before final flush");
            Ok(())
        }
        Ok(Ok(Err(err))) => Err(err).context("stdout writer failed"),
        Ok(Err(_)) => anyhow::bail!("stdout writer thread panicked"),
        Err(err) => Err(err).context("failed to join stdout writer thread"),
    }
}

#[allow(clippy::too_many_arguments)]
fn get_or_spawn_session_queue<'a>(
    queues: &'a mut HashMap<String, SessionQueue>,
    tasks: &mut JoinSet<()>,
    session_id: &str,
    manager: Arc<RuntimeManager>,
    open_states: Arc<Mutex<HashMap<String, OpenPhase>>>,
    tx: mpsc::UnboundedSender<IpcOutbound>,
    synthetic_seq: Arc<AtomicU64>,
) -> &'a SessionQueue {
    queues.entry(session_id.to_string()).or_insert_with(|| {
        let (work_tx, mut work_rx) = mpsc::unbounded_channel::<SessionWork>();
        let enqueued_seq = Arc::new(AtomicU64::new(0));
        let cancel_through_seq = Arc::new(AtomicU64::new(0));
        let cancel_seq_worker = Arc::clone(&cancel_through_seq);

        tasks.spawn(async move {
            while let Some(work) = work_rx.recv().await {
                match work {
                    SessionWork::Lifecycle(req) => {
                        if let IpcRequest::SessionOpen { ref request_id, .. } = req {
                            let canceled_before_start = {
                                let mut map = open_states.lock().expect("open_states lock");
                                match map.get_mut(request_id) {
                                    Some(OpenPhase::Canceled) => {
                                        map.remove(request_id);
                                        true
                                    }
                                    Some(phase @ OpenPhase::Queued) => {
                                        *phase = OpenPhase::Starting;
                                        false
                                    }
                                    _ => false,
                                }
                            };
                            if canceled_before_start {
                                let _ = tx.send(IpcOutbound::RequestFailed {
                                    request_id: request_id.clone(),
                                    error: IpcError {
                                        message: "request canceled".to_string(),
                                        code: Some("session_open_failed".to_string()),
                                        diagnostic: None,
                                    },
                                });
                                continue;
                            }
                            let rid = request_id.clone();
                            manager.handle_request(req).await;
                            open_states.lock().expect("open_states lock").remove(&rid);
                        } else {
                            manager.handle_request(req).await;
                        }
                    }
                    SessionWork::PromptOrSteer {
                        seq,
                        session_id,
                        client_message_id,
                        req,
                    } => {
                        if seq <= cancel_seq_worker.load(Ordering::SeqCst) {
                            let ev_seq = synthetic_seq.fetch_add(1, Ordering::SeqCst);
                            let _ = tx.send(IpcOutbound::Event {
                                session_id,
                                seq: ev_seq,
                                timestamp: timestamp_iso8601(),
                                payload: SessionEventPayload::PromptResult {
                                    client_message_id,
                                    result: IpcPromptResult::Failed {
                                        error: IpcError {
                                            message: "canceled before start".to_string(),
                                            code: Some("canceled".to_string()),
                                            diagnostic: None,
                                        },
                                    },
                                },
                            });
                            continue;
                        }
                        manager.handle_request(req).await;
                    }
                }
            }
        });

        SessionQueue {
            tx: work_tx,
            enqueued_seq,
            cancel_through_seq,
        }
    })
}

async fn cancel_open_request(
    manager: Arc<RuntimeManager>,
    open_states: Arc<Mutex<HashMap<String, OpenPhase>>>,
    request_id: String,
    retry_if_starting: bool,
) {
    manager
        .handle_request(IpcRequest::RequestCancel {
            request_id: request_id.clone(),
        })
        .await;
    if !retry_if_starting {
        return;
    }
    // Bridge the narrow gap between OpenPhase::Starting and RuntimeManager::register_request.
    for _ in 0..10 {
        let still_starting = open_states
            .lock()
            .expect("open_states lock")
            .get(&request_id)
            .copied()
            == Some(OpenPhase::Starting);
        if !still_starting {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
        manager
            .handle_request(IpcRequest::RequestCancel {
                request_id: request_id.clone(),
            })
            .await;
    }
}

async fn drain_tasks(tasks: &mut JoinSet<()>, timeout: Duration) {
    if tasks.is_empty() {
        return;
    }
    let _ = tokio::time::timeout(timeout, async {
        while let Some(res) = tasks.join_next().await {
            if let Err(err) = res {
                tracing::warn!(error = %err, "IPC task panicked during shutdown drain");
            }
        }
    })
    .await;
}

fn extract_request_id(raw_json: &str) -> Option<String> {
    let val: serde_json::Value = serde_json::from_str(raw_json).ok()?;
    val.get("requestId")
        .and_then(serde_json::Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn spawn_signal_watcher(
    cancel: CancellationToken,
    signal_name: Arc<tokio::sync::OnceCell<&'static str>>,
) {
    tokio::spawn(async move {
        #[cfg(unix)]
        {
            use tokio::signal::unix::{signal, SignalKind};
            let mut sigterm = match signal(SignalKind::terminate()) {
                Ok(s) => s,
                Err(err) => {
                    tracing::warn!(error = %err, "failed to install SIGTERM handler");
                    if tokio::signal::ctrl_c().await.is_ok() {
                        let _ = signal_name.set("SIGINT");
                        cancel.cancel();
                    }
                    return;
                }
            };
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {
                    let _ = signal_name.set("SIGINT");
                }
                _ = sigterm.recv() => {
                    let _ = signal_name.set("SIGTERM");
                }
            }
            cancel.cancel();
        }
        #[cfg(not(unix))]
        {
            if tokio::signal::ctrl_c().await.is_ok() {
                let _ = signal_name.set("SIGINT");
                cancel.cancel();
            }
        }
    });
}
