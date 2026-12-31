//! UTF-8 safe output truncation and asynchronous spill to disk.

use std::path::PathBuf;

use rworker_wire::SpillConfig;

/// Result of applying the inline-output cap.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TruncatedOutput {
    pub content: String,
    pub truncated: bool,
    pub spill_path: Option<PathBuf>,
    pub total_lines: usize,
}

/// Number of lines in `raw` (empty input has zero lines).
pub fn count_lines(raw: &str) -> usize {
    raw.lines().count()
}

fn sanitize_component(component: &str) -> String {
    let cleaned: String = component
        .chars()
        .map(|c| match c {
            '/' | '\\' | '\0' => '_',
            _ => c,
        })
        .collect();
    let trimmed = cleaned.trim_matches('.').trim();
    if trimmed.is_empty() {
        "_".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Truncate tool output to `cfg.max_tool_output_chars` characters, keeping the
/// first 50% and last 50% on UTF-8 character boundaries. Outputs longer than
/// the cap are asynchronously spilled in full to
/// `<spill_root_dir>/<session_id>/<call_id>.log`.
pub async fn truncate_and_spill(
    raw: &str,
    sid: &str,
    cid: &str,
    cfg: &SpillConfig,
) -> TruncatedOutput {
    let total_lines = count_lines(raw);
    let total_chars = raw.chars().count();
    let max_chars = cfg.max_tool_output_chars;

    if max_chars == 0 || total_chars <= max_chars {
        return TruncatedOutput {
            content: raw.to_string(),
            truncated: false,
            spill_path: None,
            total_lines,
        };
    }

    let head_budget = max_chars / 2;
    let tail_budget = max_chars - head_budget;
    let head_end = raw
        .char_indices()
        .nth(head_budget)
        .map(|(idx, _)| idx)
        .unwrap_or(raw.len());
    let tail_start = if tail_budget == 0 {
        raw.len()
    } else {
        raw.char_indices()
            .rev()
            .nth(tail_budget - 1)
            .map(|(idx, _)| idx)
            .unwrap_or(0)
    };
    let head = &raw[..head_end];
    let tail = &raw[tail_start..];

    let spill_path = cfg
        .spill_root_dir
        .join(sanitize_component(sid))
        .join(format!("{}.log", sanitize_component(cid)));

    let spill_display = spill_path.display().to_string();
    let omitted_chars = total_chars.saturating_sub(head_budget + tail_budget);

    let spill_ok = async {
        if let Some(parent) = spill_path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        tokio::fs::write(&spill_path, raw.as_bytes()).await?;
        Ok::<(), std::io::Error>(())
    }
    .await;

    match spill_ok {
        Ok(()) => {
            let marker = format!(
                "\n... [output truncated: {omitted_chars} chars omitted; full output saved to {spill_display} ({total_lines} lines total)] ...\n"
            );
            TruncatedOutput {
                content: format!("{head}{marker}{tail}"),
                truncated: true,
                spill_path: Some(spill_path),
                total_lines,
            }
        }
        Err(err) => {
            tracing::warn!(error = %err, path = %spill_path.display(), "failed to spill truncated tool output");
            let marker = format!(
                "\n... [output truncated: {omitted_chars} chars omitted; failed to save full output to {spill_display}: {err} ({total_lines} lines total)] ...\n"
            );
            TruncatedOutput {
                content: format!("{head}{marker}{tail}"),
                truncated: true,
                spill_path: None,
                total_lines,
            }
        }
    }
}

/// Convenience helper to render a truncated-output notice line.
pub fn spill_notice(total_lines: usize, path: &std::path::Path) -> String {
    format!(
        "[output truncated: {} lines total; full output saved to {}]",
        total_lines,
        path.display()
    )
}
