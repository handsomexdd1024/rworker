//! `rworker serve --stdio` multiplexed NDJSON daemon.
//!
//! Hard invariant: `stdout` carries strictly single-line valid UTF-8 JSON
//! `IpcOutbound` frames written by one dedicated writer thread. All logs and
//! diagnostics write exclusively to `stderr`.

use std::io::{self, BufRead, BufWriter, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use rworker_core::{ResponsesDriverFactory, RuntimeManager, RuntimeOverrides};
use rworker_wire::{IpcError, IpcOutbound, IpcRequest};
use tokio::sync::mpsc;
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;

#[derive(Debug, Clone)]
pub struct ServeOptions {
    pub upstream: Option<String>,
    pub bili: Option<String>,
    pub model: Option<String>,
    pub transcripts_dir: PathBuf,
}

enum ExitReason {
    StdinEof,
    ShutdownRequest(IpcRequest),
    Signal(&'static str),
}

/// Runs the multiplexed NDJSON IPC loop until `shutdown`, stdin EOF, SIGINT, or SIGTERM.
pub async fn run_serve_stdio(opts: ServeOptions) -> Result<()> {
    let (tx, mut rx) = mpsc::unbounded_channel::<IpcOutbound>();

    // Dedicated single-writer thread locking stdout so every outbound NDJSON frame
    // is emitted atomically as one complete `\n`-terminated line and flushed.
    let writer_handle = std::thread::Builder::new()
        .name("rworker-stdout-writer".to_string())
        .spawn(move || -> io::Result<()> {
            let stdout = io::stdout();
            let lock = stdout.lock();
            let mut writer = BufWriter::new(lock);
            while let Some(msg) = rx.blocking_recv() {
                if let Err(err) = serde_json::to_writer(&mut writer, &msg) {
                    tracing::error!(error = %err, "failed to serialize outbound IPC frame");
                    continue;
                }
                writer.write_all(b"\n")?;
                writer.flush()?;
            }
            writer.flush()
        })
        .context("failed to spawn stdout writer thread")?;

    let overrides = RuntimeOverrides {
        upstream_base_url: opts.upstream,
        bili_proxy_url: opts.bili,
        default_model: opts.model,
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
                    IpcRequest::Shutdown { .. } => {
                        break ExitReason::ShutdownRequest(req);
                    }
                    other => {
                        let mgr = Arc::clone(&manager);
                        tasks.spawn(async move {
                            mgr.handle_request(other).await;
                        });
                    }
                }
            }
        }
    };

    match exit_reason {
        ExitReason::StdinEof => {
            tracing::debug!("stdin EOF received; shutting down RuntimeManager");
            drain_tasks(&mut tasks, Duration::from_secs(2)).await;
            manager.shutdown().await;
        }
        ExitReason::Signal(sig) => {
            tracing::info!(signal = sig, "shutdown signal received; shutting down RuntimeManager");
            manager.shutdown().await;
            drain_tasks(&mut tasks, Duration::from_secs(1)).await;
        }
        ExitReason::ShutdownRequest(shutdown_req) => {
            tracing::debug!("shutdown request received; shutting down RuntimeManager");
            drain_tasks(&mut tasks, Duration::from_secs(2)).await;
            manager.handle_request(shutdown_req).await;
        }
    }

    // Abort any still-wedged control request task after shutdown so all `tx` clones drop.
    tasks.abort_all();
    while tasks.join_next().await.is_some() {}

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
