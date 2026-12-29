//! Append-only JSONL transcript writer, crash-only recovery, and session listing.

use std::path::{Path, PathBuf};

use rworker_wire::{
    confine_transcript_path, is_safe_session_id, AssistantItem, IpcPersistence,
    IpcPersistenceData, IpcSessionSummary, RworkerError, SessionHeader, ToolCallOutput,
    TranscriptRecord, TurnEntry,
};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{mpsc, oneshot};

use crate::metrics::{format_timestamp_iso8601, now_millis};

/// Message sent to the background transcript writer task.
enum WriterCommand {
    Append { line: String },
    Flush { done: oneshot::Sender<Result<(), RworkerError>> },
    Shutdown { done: oneshot::Sender<Result<(), RworkerError>> },
}

/// Non-blocking handle to an independent append-only JSONL writer task.
#[derive(Debug, Clone)]
pub struct TranscriptWriterHandle {
    tx: mpsc::UnboundedSender<WriterCommand>,
    path: PathBuf,
}

impl TranscriptWriterHandle {
    /// Queues a `TranscriptRecord` for asynchronous append without blocking the caller.
    pub fn append(&self, record: &TranscriptRecord) -> Result<(), RworkerError> {
        let mut line = serde_json::to_string(record).map_err(rworker_wire::WireError::from)?;
        line.push('\n');
        self.tx
            .send(WriterCommand::Append { line })
            .map_err(|_| RworkerError::Runtime("transcript writer task stopped".to_string()))
    }

    /// Flushes all previously queued records to disk.
    pub async fn flush(&self) -> Result<(), RworkerError> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(WriterCommand::Flush { done: tx })
            .map_err(|_| RworkerError::Runtime("transcript writer task stopped".to_string()))?;
        rx.await
            .map_err(|_| RworkerError::Runtime("transcript writer dropped flush ack".to_string()))?
    }

    /// Flushes queued records and shuts down the background writer task cleanly.
    pub async fn shutdown(&self) -> Result<(), RworkerError> {
        let (tx, rx) = oneshot::channel();
        if self.tx.send(WriterCommand::Shutdown { done: tx }).is_err() {
            return Ok(());
        }
        rx.await.unwrap_or(Ok(()))
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// Spawns an independent background tokio task that appends UTF-8 JSONL lines to `path`.
pub async fn spawn_transcript_writer(path: PathBuf) -> Result<TranscriptWriterHandle, RworkerError> {
    if let Some(parent) = path.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }
    let mut file = tokio::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .await?;

    let (tx, mut rx) = mpsc::unbounded_channel::<WriterCommand>();
    let task_path = path.clone();
    tokio::spawn(async move {
        let mut last_err: Option<String> = None;
        while let Some(cmd) = rx.recv().await {
            match cmd {
                WriterCommand::Append { line } => {
                    if let Err(err) = file.write_all(line.as_bytes()).await {
                        tracing::error!(
                            path = %task_path.display(),
                            error = %err,
                            "failed to append transcript JSONL record"
                        );
                        last_err = Some(err.to_string());
                    }
                }
                WriterCommand::Flush { done } => {
                    let res = match file.flush().await {
                        Ok(()) => match last_err.take() {
                            None => Ok(()),
                            Some(msg) => Err(RworkerError::Runtime(format!(
                                "transcript append failed earlier: {msg}"
                            ))),
                        },
                        Err(err) => Err(RworkerError::Io(err)),
                    };
                    let _ = done.send(res);
                }
                WriterCommand::Shutdown { done } => {
                    let res = match file.flush().await {
                        Ok(()) => match last_err.take() {
                            None => Ok(()),
                            Some(msg) => Err(RworkerError::Runtime(format!(
                                "transcript append failed earlier: {msg}"
                            ))),
                        },
                        Err(err) => Err(RworkerError::Io(err)),
                    };
                    let _ = done.send(res);
                    break;
                }
            }
        }
        let _ = file.flush().await;
    });

    Ok(TranscriptWriterHandle { tx, path })
}

/// Resolves and confines the JSONL transcript path for a session inside `transcripts_dir`.
pub fn resolve_session_transcript_path(
    transcripts_dir: &Path,
    session_id: &str,
    persistence: Option<&IpcPersistence>,
) -> Result<(String, PathBuf), RworkerError> {
    let persistence_session_id = persistence
        .map(|p| p.data.session_id.as_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(session_id)
        .to_string();
    if !is_safe_session_id(&persistence_session_id) {
        return Err(RworkerError::Wire(rworker_wire::WireError::PathTraversal(
            format!("unsafe session id '{persistence_session_id}'"),
        )));
    }
    let candidate = match persistence.and_then(|p| p.data.transcript_path.as_deref()) {
        Some(raw) if !raw.trim().is_empty() => PathBuf::from(raw.trim()),
        _ => transcripts_dir.join(format!("{persistence_session_id}.jsonl")),
    };
    let confined = confine_transcript_path(&candidate, transcripts_dir)?;
    Ok((persistence_session_id, confined))
}

/// Result of reading and crash-healing an append-only JSONL transcript.
#[derive(Debug, Clone)]
pub struct RecoveredTranscript {
    pub header: SessionHeader,
    pub entries: Vec<TurnEntry>,
    pub metas: Vec<TranscriptRecord>,
    pub healed_unclosed_batch: bool,
}

/// Reads `path` (confined inside `transcripts_dir`), drops any partial/truncated
/// trailing JSONL line, and heals an unclosed trailing `Assistant.tool_calls` entry
/// with a synthetic `TurnEntry::ToolBatchResult` containing `is_error: true` and
/// `"Interrupted by process termination"`.
pub async fn load_and_recover_transcript(
    path: &Path,
    transcripts_dir: &Path,
) -> Result<RecoveredTranscript, RworkerError> {
    let confined = confine_transcript_path(path, transcripts_dir)?;
    let content = tokio::fs::read_to_string(&confined).await?;

    let mut header: Option<SessionHeader> = None;
    let mut entries: Vec<TurnEntry> = Vec::new();
    let mut metas: Vec<TranscriptRecord> = Vec::new();

    let non_empty_lines: Vec<(usize, &str)> = content
        .lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
        .collect();
    let total = non_empty_lines.len();

    for (idx, (line_no, line)) in non_empty_lines.iter().enumerate() {
        let record: TranscriptRecord = match serde_json::from_str(line) {
            Ok(rec) => rec,
            Err(err) => {
                if idx + 1 == total {
                    tracing::warn!(
                        path = %confined.display(),
                        line = line_no + 1,
                        error = %err,
                        "dropping truncated trailing JSONL line during recovery"
                    );
                    break;
                }
                return Err(RworkerError::Runtime(format!(
                    "corrupt JSONL line {} in {}: {err}",
                    line_no + 1,
                    confined.display()
                )));
            }
        };
        match record {
            TranscriptRecord::SessionHeader(h) => {
                if header.is_none() {
                    header = Some(h);
                }
            }
            TranscriptRecord::TurnEntry { entry } => entries.push(entry),
            meta @ TranscriptRecord::TurnMeta { .. } => metas.push(meta),
        }
    }

    let header = header.ok_or_else(|| {
        RworkerError::Runtime(format!(
            "transcript {} is missing a session_header record",
            confined.display()
        ))
    })?;

    let mut healed_unclosed_batch = false;
    if let Some(TurnEntry::Assistant { turn_id, items, .. }) = entries.last() {
        let pending_calls: Vec<(String, String)> = items
            .iter()
            .filter_map(|item| match item {
                AssistantItem::FunctionCall { call_id, name, .. } => {
                    Some((call_id.clone(), name.clone()))
                }
                _ => None,
            })
            .collect();
        if !pending_calls.is_empty() {
            let results = pending_calls
                .into_iter()
                .map(|(call_id, tool_name)| ToolCallOutput {
                    call_id,
                    tool_name,
                    content: "Interrupted by process termination".to_string(),
                    is_error: true,
                    truncated: false,
                    spill_path: None,
                })
                .collect();
            let healed = TurnEntry::ToolBatchResult {
                id: format!("healed_{}", uuid::Uuid::new_v4()),
                turn_id: turn_id.clone(),
                results,
                timestamp_ms: now_millis(),
            };
            entries.push(healed);
            healed_unclosed_batch = true;
        }
    }

    Ok(RecoveredTranscript {
        header,
        entries,
        metas,
        healed_unclosed_batch,
    })
}

/// Scans `transcripts_dir` headers to fulfill `sessions.list`.
pub async fn list_transcript_summaries(
    transcripts_dir: &Path,
    query: Option<&str>,
    cwd: Option<&str>,
    limit: Option<usize>,
) -> Result<Vec<IpcSessionSummary>, RworkerError> {
    if !transcripts_dir.exists() {
        return Ok(Vec::new());
    }
    let query_lower = query
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);
    let cwd_filter = cwd.map(str::trim).filter(|s| !s.is_empty());

    let mut read_dir = tokio::fs::read_dir(transcripts_dir).await?;
    let mut rows: Vec<(u64, IpcSessionSummary)> = Vec::new();
    while let Some(entry) = read_dir.next_entry().await? {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("jsonl") {
            continue;
        }
        let Ok(file) = tokio::fs::File::open(&path).await else {
            continue;
        };
        let mut reader = BufReader::new(file);
        let mut first_line = String::new();
        if reader.read_line(&mut first_line).await.unwrap_or(0) == 0 {
            continue;
        }
        let Ok(TranscriptRecord::SessionHeader(header)) =
            serde_json::from_str::<TranscriptRecord>(&first_line)
        else {
            continue;
        };
        if let Some(filter) = cwd_filter {
            if header.cwd != filter {
                continue;
            }
        }
        if let Some(ref q) = query_lower {
            let matches_id = header.session_id.to_ascii_lowercase().contains(q);
            let matches_title = header
                .title
                .as_deref()
                .map(|t| t.to_ascii_lowercase().contains(q))
                .unwrap_or(false);
            let matches_cwd = header.cwd.to_ascii_lowercase().contains(q);
            if !matches_id && !matches_title && !matches_cwd {
                continue;
            }
        }
        let updated_ms = entry
            .metadata()
            .await
            .ok()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_millis() as u64)
            .unwrap_or(header.created_at_ms);

        let persistence = IpcPersistence {
            version: 1,
            data: IpcPersistenceData {
                session_id: header.session_id.clone(),
                transcript_path: Some(path.display().to_string()),
            },
        };
        rows.push((
            updated_ms,
            IpcSessionSummary {
                persistence,
                cwd: header.cwd,
                title: header.title,
                description: None,
                updated_at: Some(format_timestamp_iso8601(updated_ms)),
            },
        ));
    }

    rows.sort_by(|a, b| b.0.cmp(&a.0));
    let cap = limit.unwrap_or(rows.len());
    Ok(rows.into_iter().take(cap).map(|(_, s)| s).collect())
}
