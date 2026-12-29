//! Built-in ACI tool implementations and registry dispatch.

use std::collections::BTreeSet;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use globset::{GlobBuilder, GlobSet, GlobSetBuilder};
use grep_regex::RegexMatcherBuilder;
use grep_searcher::{sinks::Lossy, SearcherBuilder};
use ignore::WalkBuilder;
use rworker_wire::{
    IpcToolCallDetail, ToolCall, ToolCategory, ToolDefinition, ToolExecutionContext,
    ToolExecutionResult,
};
use serde_json::{json, Value};

use crate::shell::{run_shell_command, DEFAULT_BASH_TIMEOUT_MS, MAX_BASH_TIMEOUT_MS};
use crate::spill::{count_lines, truncate_and_spill};
use crate::tracker::{fingerprint_from_path, FileFingerprint, FileReadTracker};

const GREP_DEFAULT_LIMIT: usize = 500;
const GLOB_DEFAULT_LIMIT: usize = 1000;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Registry holding the six built-in ACI tools and their read tracker.
#[derive(Debug, Clone)]
pub struct BuiltInToolRegistry {
    pub tracker: Arc<FileReadTracker>,
}

impl Default for BuiltInToolRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl BuiltInToolRegistry {
    pub fn new() -> Self {
        Self {
            tracker: Arc::new(FileReadTracker::new()),
        }
    }

    /// Names of the built-in tools in canonical order.
    pub fn tool_names(&self) -> [&'static str; 6] {
        ["read", "write", "edit", "grep", "glob", "bash"]
    }

    pub fn definitions(&self) -> Vec<ToolDefinition> {
        vec![
            read_definition(),
            write_definition(),
            edit_definition(),
            grep_definition(),
            glob_definition(),
            bash_definition(),
        ]
    }

    pub fn category(&self, name: &str) -> Option<ToolCategory> {
        match name {
            "read" | "grep" | "glob" => Some(ToolCategory::ReadOnly),
            "write" | "edit" | "bash" => Some(ToolCategory::Mutating),
            _ => None,
        }
    }

    pub async fn execute(
        &self,
        call: &ToolCall,
        ctx: &ToolExecutionContext,
    ) -> ToolExecutionResult {
        let args = match parse_arguments(call) {
            Ok(args) => args,
            Err(message) => {
                return ToolExecutionResult {
                    output: message.clone(),
                    is_error: true,
                    detail: IpcToolCallDetail::Unknown {
                        input: Value::Null,
                        output: json!(message),
                    },
                };
            }
        };

        let mut result = match call.name.as_str() {
            "read" => self.execute_read(&args, ctx, call).await,
            "write" => self.execute_write(&args, ctx, call).await,
            "edit" => self.execute_edit(&args, ctx, call).await,
            "grep" => self.execute_grep(&args, ctx, call).await,
            "glob" => self.execute_glob(&args, ctx, call).await,
            "bash" => self.execute_bash(&args, ctx, call).await,
            other => {
                let message = format!("Unknown tool `{other}`");
                ToolExecutionResult {
                    output: message.clone(),
                    is_error: true,
                    detail: IpcToolCallDetail::Unknown {
                        input: args,
                        output: json!(message),
                    },
                }
            }
        };

        let truncated =
            truncate_and_spill(&result.output, &ctx.session_id, &call.call_id, &ctx.spill).await;
        if truncated.truncated {
            result.output = truncated.content.clone();
        }
        bound_detail_content(
            &mut result.detail,
            if truncated.truncated {
                Some(truncated.content.as_str())
            } else {
                None
            },
            ctx.spill.max_tool_output_chars,
        );
        result
    }

    async fn execute_read(
        &self,
        args: &Value,
        ctx: &ToolExecutionContext,
        call: &ToolCall,
    ) -> ToolExecutionResult {
        let file_path = match require_str(args, "file_path") {
            Ok(value) => value,
            Err(message) => {
                return read_error(String::new(), message, args, call);
            }
        };
        let offset = match opt_u64(args, "offset", 1) {
            Ok(value) => value.max(1),
            Err(message) => return read_error(file_path, message, args, call),
        };
        let limit = match opt_u64(args, "limit", 2000) {
            Ok(value) => value,
            Err(message) => return read_error(file_path, message, args, call),
        };

        let cwd = normalize_path(&ctx.cwd);
        let abs = resolve_path(&cwd, &file_path);

        let metadata = match tokio::fs::metadata(&abs).await {
            Ok(meta) => meta,
            Err(err) => {
                let message = format!("Unable to read `{file_path}`: {err}");
                return ToolExecutionResult {
                    output: message,
                    is_error: true,
                    detail: IpcToolCallDetail::Read {
                        file_path,
                        content: None,
                        offset: Some(offset),
                        limit: Some(limit),
                    },
                };
            }
        };
        let bytes = match tokio::fs::read(&abs).await {
            Ok(bytes) => bytes,
            Err(err) => {
                let message = format!("Unable to read `{file_path}`: {err}");
                return ToolExecutionResult {
                    output: message,
                    is_error: true,
                    detail: IpcToolCallDetail::Read {
                        file_path,
                        content: None,
                        offset: Some(offset),
                        limit: Some(limit),
                    },
                };
            }
        };
        if bytes.contains(&0) {
            let message = format!(
                "Refusing to read binary file `{file_path}`: contains NUL byte; use bash for binary inspection"
            );
            return ToolExecutionResult {
                output: message,
                is_error: true,
                detail: IpcToolCallDetail::Read {
                    file_path,
                    content: None,
                    offset: Some(offset),
                    limit: Some(limit),
                },
            };
        }

        let meta_after = tokio::fs::metadata(&abs).await.unwrap_or(metadata);
        let fingerprint = FileFingerprint::from_bytes_metadata(&bytes, &meta_after);
        self.tracker.record(abs.clone(), fingerprint);

        let text = String::from_utf8_lossy(&bytes);
        let lines: Vec<&str> = text.lines().collect();
        let total_lines = lines.len();
        let start = (offset as usize).saturating_sub(1);
        let end = if limit == 0 {
            start.min(total_lines)
        } else {
            start.saturating_add(limit as usize).min(total_lines)
        };
        let output = if total_lines == 0 {
            String::new()
        } else if start >= total_lines {
            format!("(no lines: file has {total_lines} lines; offset {offset} is past end)")
        } else {
            let mut out = String::new();
            for (idx, line) in lines[start..end].iter().enumerate() {
                out.push_str(&format!("{}\t{}\n", start + idx + 1, line));
            }
            out
        };

        ToolExecutionResult {
            output: output.clone(),
            is_error: false,
            detail: IpcToolCallDetail::Read {
                file_path,
                content: Some(output),
                offset: Some(offset),
                limit: Some(limit),
            },
        }
    }

    async fn execute_write(
        &self,
        args: &Value,
        ctx: &ToolExecutionContext,
        call: &ToolCall,
    ) -> ToolExecutionResult {
        let file_path = match require_str(args, "file_path") {
            Ok(value) => value,
            Err(message) => return write_error(String::new(), message, args, call),
        };
        let content = match require_str(args, "content") {
            Ok(value) => value,
            Err(message) => return write_error(file_path, message, args, call),
        };

        let cwd = normalize_path(&ctx.cwd);
        let abs = resolve_path(&cwd, &file_path);

        let exists = tokio::fs::metadata(&abs).await.is_ok();
        if exists || self.tracker.has_read(&abs) {
            if let Err(err) = self.tracker.verify_unchanged(&abs) {
                let message = format!("Dirty write blocked for `{file_path}`: {err}");
                return ToolExecutionResult {
                    output: message,
                    is_error: true,
                    detail: IpcToolCallDetail::Write {
                        file_path,
                        content: None,
                    },
                };
            }
        }

        if let Some(parent) = abs.parent() {
            if let Err(err) = tokio::fs::create_dir_all(parent).await {
                let message = format!("Unable to create parent directory for `{file_path}`: {err}");
                return ToolExecutionResult {
                    output: message,
                    is_error: true,
                    detail: IpcToolCallDetail::Write {
                        file_path,
                        content: None,
                    },
                };
            }
        }

        if let Err(err) = tokio::fs::write(&abs, content.as_bytes()).await {
            let message = format!("Unable to write `{file_path}`: {err}");
            return ToolExecutionResult {
                output: message,
                is_error: true,
                detail: IpcToolCallDetail::Write {
                    file_path,
                    content: None,
                },
            };
        }

        match std::fs::metadata(&abs) {
            Ok(meta) => {
                let fingerprint = FileFingerprint::from_bytes_metadata(content.as_bytes(), &meta);
                self.tracker.record(abs.clone(), fingerprint);
            }
            Err(err) => {
                let message =
                    format!("Wrote `{file_path}` but could not record its fingerprint: {err}");
                return ToolExecutionResult {
                    output: message,
                    is_error: true,
                    detail: IpcToolCallDetail::Write {
                        file_path,
                        content: None,
                    },
                };
            }
        }

        let bytes = content.len();
        let lines = count_lines(&content);
        let message = format!("Wrote {bytes} bytes ({lines} lines) to `{file_path}`");
        ToolExecutionResult {
            output: message,
            is_error: false,
            detail: IpcToolCallDetail::Write {
                file_path,
                content: Some(content),
            },
        }
    }

    async fn execute_edit(
        &self,
        args: &Value,
        ctx: &ToolExecutionContext,
        call: &ToolCall,
    ) -> ToolExecutionResult {
        let file_path = match require_str(args, "file_path") {
            Ok(value) => value,
            Err(message) => return edit_error(String::new(), message, args, call),
        };
        let old_string = match require_str(args, "old_string") {
            Ok(value) => value,
            Err(message) => return edit_error(file_path, message, args, call),
        };
        let new_string = match require_str(args, "new_string") {
            Ok(value) => value,
            Err(message) => return edit_error(file_path, message, args, call),
        };
        let replace_all = match opt_bool(args, "replace_all", false) {
            Ok(value) => value,
            Err(message) => return edit_error(file_path, message, args, call),
        };

        if old_string.is_empty() {
            return ToolExecutionResult {
                output: "edit failed: `old_string` must not be empty".to_string(),
                is_error: true,
                detail: IpcToolCallDetail::Edit {
                    file_path,
                    old_string: Some(old_string),
                    new_string: Some(new_string),
                    unified_diff: None,
                },
            };
        }

        let cwd = normalize_path(&ctx.cwd);
        let abs = resolve_path(&cwd, &file_path);

        if tokio::fs::metadata(&abs).await.is_err() {
            let message = format!("Unable to edit `{file_path}`: file does not exist");
            return ToolExecutionResult {
                output: message,
                is_error: true,
                detail: IpcToolCallDetail::Edit {
                    file_path,
                    old_string: Some(old_string),
                    new_string: Some(new_string),
                    unified_diff: None,
                },
            };
        }

        if let Err(err) = self.tracker.verify_unchanged(&abs) {
            let message = format!("Dirty write blocked for `{file_path}`: {err}");
            return ToolExecutionResult {
                output: message,
                is_error: true,
                detail: IpcToolCallDetail::Edit {
                    file_path,
                    old_string: Some(old_string),
                    new_string: Some(new_string),
                    unified_diff: None,
                },
            };
        }

        let bytes = match tokio::fs::read(&abs).await {
            Ok(bytes) => bytes,
            Err(err) => {
                let message = format!("Unable to read `{file_path}` for edit: {err}");
                return ToolExecutionResult {
                    output: message,
                    is_error: true,
                    detail: IpcToolCallDetail::Edit {
                        file_path,
                        old_string: Some(old_string),
                        new_string: Some(new_string),
                        unified_diff: None,
                    },
                };
            }
        };
        let text = match String::from_utf8(bytes) {
            Ok(text) => text,
            Err(_) => {
                let message = format!("Unable to edit `{file_path}`: file is not valid UTF-8");
                return ToolExecutionResult {
                    output: message,
                    is_error: true,
                    detail: IpcToolCallDetail::Edit {
                        file_path,
                        old_string: Some(old_string),
                        new_string: Some(new_string),
                        unified_diff: None,
                    },
                };
            }
        };

        let positions: Vec<usize> = text
            .match_indices(&old_string)
            .map(|(index, _)| index)
            .collect();
        let file_lines: Vec<&str> = text.lines().collect();

        if positions.is_empty() {
            let mut diagnostic =
                format!("edit failed: `old_string` was not found in `{file_path}`\n");
            let first_hint_line = old_string.lines().next().unwrap_or("");
            if !first_hint_line.is_empty() {
                let trimmed = first_hint_line.trim();
                if let Some(index) = file_lines
                    .iter()
                    .position(|line| *line == first_hint_line || line.trim() == trimmed)
                {
                    diagnostic.push_str(&format!(
                        "Hint: first line `{first_hint_line}` appears at line {}.\nContext (±3 lines):\n",
                        index + 1
                    ));
                    diagnostic.push_str(&numbered_range(
                        &file_lines,
                        index.saturating_sub(3),
                        (index + 4).min(file_lines.len()),
                        Some(index),
                    ));
                } else {
                    diagnostic.push_str(&format!(
                        "Hint: first line `{first_hint_line}` does not appear in the file.\n"
                    ));
                    if !file_lines.is_empty() {
                        diagnostic.push_str("First lines of the file:\n");
                        diagnostic.push_str(&numbered_range(
                            &file_lines,
                            0,
                            3.min(file_lines.len()),
                            None,
                        ));
                    }
                }
            }
            return ToolExecutionResult {
                output: diagnostic,
                is_error: true,
                detail: IpcToolCallDetail::Edit {
                    file_path,
                    old_string: Some(old_string),
                    new_string: Some(new_string),
                    unified_diff: None,
                },
            };
        }

        if positions.len() > 1 && !replace_all {
            let mut diagnostic = format!(
                "edit failed: `old_string` matched {} times in `{file_path}`; it must be unique unless `replace_all=true`.\n",
                positions.len()
            );
            for (idx, position) in positions.iter().take(20).enumerate() {
                let line_no = line_number_at(&text, *position);
                let idx0 = line_no.saturating_sub(1);
                diagnostic.push_str(&format!("Match {} at line {}:\n", idx + 1, line_no));
                diagnostic.push_str(&numbered_range(
                    &file_lines,
                    idx0.saturating_sub(2),
                    (idx0 + 3).min(file_lines.len()),
                    Some(idx0),
                ));
            }
            if positions.len() > 20 {
                diagnostic.push_str(&format!(
                    "... and {} more matches (only first 20 shown)\n",
                    positions.len() - 20
                ));
            }
            return ToolExecutionResult {
                output: diagnostic,
                is_error: true,
                detail: IpcToolCallDetail::Edit {
                    file_path,
                    old_string: Some(old_string),
                    new_string: Some(new_string),
                    unified_diff: None,
                },
            };
        }

        let new_text = if replace_all {
            text.replace(&old_string, &new_string)
        } else {
            text.replacen(&old_string, &new_string, 1)
        };

        let permissions = tokio::fs::metadata(&abs)
            .await
            .ok()
            .map(|meta| meta.permissions());
        if let Err(err) = atomic_replace(&abs, new_text.as_bytes(), permissions).await {
            let message = format!("Unable to atomically write `{file_path}`: {err}");
            return ToolExecutionResult {
                output: message,
                is_error: true,
                detail: IpcToolCallDetail::Edit {
                    file_path,
                    old_string: Some(old_string),
                    new_string: Some(new_string),
                    unified_diff: None,
                },
            };
        }

        match std::fs::metadata(&abs) {
            Ok(meta) => {
                let fingerprint = FileFingerprint::from_bytes_metadata(new_text.as_bytes(), &meta);
                self.tracker.record(abs.clone(), fingerprint);
            }
            Err(err) => {
                let message =
                    format!("Edited `{file_path}` but could not record its fingerprint: {err}");
                return ToolExecutionResult {
                    output: message,
                    is_error: true,
                    detail: IpcToolCallDetail::Edit {
                        file_path,
                        old_string: Some(old_string),
                        new_string: Some(new_string),
                        unified_diff: None,
                    },
                };
            }
        }

        let diff = unified_diff(&text, &new_text, &file_path);
        let replaced = if replace_all { positions.len() } else { 1 };
        let output = format!("Edited `{file_path}`: replaced {replaced} occurrence(s)\n{diff}");
        ToolExecutionResult {
            output,
            is_error: false,
            detail: IpcToolCallDetail::Edit {
                file_path,
                old_string: Some(old_string),
                new_string: Some(new_string),
                unified_diff: Some(diff),
            },
        }
    }

    async fn execute_grep(
        &self,
        args: &Value,
        ctx: &ToolExecutionContext,
        _call: &ToolCall,
    ) -> ToolExecutionResult {
        let pattern = match require_str(args, "pattern") {
            Ok(value) => value,
            Err(message) => return search_error("grep", Value::Null, String::new(), message),
        };
        let path_arg = match opt_str(args, "path") {
            Ok(value) => value.unwrap_or_else(|| ".".to_string()),
            Err(message) => return search_error("grep", json!(pattern), pattern, message),
        };
        let glob_filter = match opt_str(args, "glob").or_else(|_| opt_str(args, "include")) {
            Ok(value) => value,
            Err(message) => return search_error("grep", json!(pattern), pattern, message),
        };
        let case_insensitive = match opt_bool(args, "case_insensitive", false) {
            Ok(value) => value,
            Err(message) => return search_error("grep", json!(pattern), pattern, message),
        };
        let max_results = match opt_u64(args, "max_results", GREP_DEFAULT_LIMIT as u64) {
            Ok(value) => value.max(1).min(GREP_DEFAULT_LIMIT as u64) as usize,
            Err(message) => return search_error("grep", json!(pattern), pattern, message),
        };

        let cwd = normalize_path(&ctx.cwd);
        let root = resolve_path(&cwd, &path_arg);
        let started = Instant::now();
        let pattern_for_task = pattern.clone();
        let cwd_for_task = cwd.clone();
        let root_for_task = root.clone();
        let result = tokio::task::spawn_blocking(move || {
            grep_sync(
                &root_for_task,
                &cwd_for_task,
                &pattern_for_task,
                glob_filter.as_deref(),
                case_insensitive,
                max_results,
            )
        })
        .await;
        let duration_ms = started.elapsed().as_millis() as u64;

        let (matches, files, truncated) = match result {
            Ok(Ok(outcome)) => outcome,
            Ok(Err(message)) => {
                return ToolExecutionResult {
                    output: message.clone(),
                    is_error: true,
                    detail: IpcToolCallDetail::Search {
                        query: pattern,
                        tool_name: Some("grep".to_string()),
                        content: None,
                        file_paths: None,
                        num_files: None,
                        num_matches: None,
                        duration_ms: Some(duration_ms),
                        duration_seconds: Some(duration_ms as f64 / 1000.0),
                        truncated: None,
                        mode: Some("content".to_string()),
                    },
                };
            }
            Err(join_err) => {
                let message = format!("grep task failed: {join_err}");
                return ToolExecutionResult {
                    output: message.clone(),
                    is_error: true,
                    detail: IpcToolCallDetail::Search {
                        query: pattern,
                        tool_name: Some("grep".to_string()),
                        content: None,
                        file_paths: None,
                        num_files: None,
                        num_matches: None,
                        duration_ms: Some(duration_ms),
                        duration_seconds: Some(duration_ms as f64 / 1000.0),
                        truncated: None,
                        mode: Some("content".to_string()),
                    },
                };
            }
        };

        let output = if matches.is_empty() {
            format!("No matches found for `{pattern}` in `{path_arg}`")
        } else {
            let mut out = String::new();
            for item in &matches {
                out.push_str(&format!("{}:{}:{}\n", item.file, item.line, item.text));
            }
            if truncated {
                out.push_str(&format!("[results truncated at {max_results} matches]\n"));
            }
            out
        };
        let file_paths: Vec<String> = files;
        let num_files = file_paths.len();
        let num_matches = matches.len();

        ToolExecutionResult {
            output: output.clone(),
            is_error: false,
            detail: IpcToolCallDetail::Search {
                query: pattern,
                tool_name: Some("grep".to_string()),
                content: Some(output),
                file_paths: Some(file_paths),
                num_files: Some(num_files),
                num_matches: Some(num_matches),
                duration_ms: Some(duration_ms),
                duration_seconds: Some(duration_ms as f64 / 1000.0),
                truncated: Some(truncated),
                mode: Some("content".to_string()),
            },
        }
    }

    async fn execute_glob(
        &self,
        args: &Value,
        ctx: &ToolExecutionContext,
        _call: &ToolCall,
    ) -> ToolExecutionResult {
        let pattern = match require_str(args, "pattern") {
            Ok(value) => value,
            Err(message) => return search_error("glob", Value::Null, String::new(), message),
        };
        let path_arg = match opt_str(args, "path") {
            Ok(value) => value.unwrap_or_else(|| ".".to_string()),
            Err(message) => return search_error("glob", json!(pattern), pattern, message),
        };
        let max_results = match opt_u64(args, "max_results", GLOB_DEFAULT_LIMIT as u64) {
            Ok(value) => value.max(1).min(GLOB_DEFAULT_LIMIT as u64) as usize,
            Err(message) => return search_error("glob", json!(pattern), pattern, message),
        };

        let cwd = normalize_path(&ctx.cwd);
        let root = resolve_path(&cwd, &path_arg);
        let started = Instant::now();
        let pattern_for_task = pattern.clone();
        let cwd_for_task = cwd.clone();
        let result = tokio::task::spawn_blocking(move || {
            glob_sync(&root, &cwd_for_task, &pattern_for_task, max_results)
        })
        .await;
        let duration_ms = started.elapsed().as_millis() as u64;

        let (paths, truncated) = match result {
            Ok(Ok(outcome)) => outcome,
            Ok(Err(message)) => {
                return ToolExecutionResult {
                    output: message.clone(),
                    is_error: true,
                    detail: IpcToolCallDetail::Search {
                        query: pattern,
                        tool_name: Some("glob".to_string()),
                        content: None,
                        file_paths: None,
                        num_files: None,
                        num_matches: None,
                        duration_ms: Some(duration_ms),
                        duration_seconds: Some(duration_ms as f64 / 1000.0),
                        truncated: None,
                        mode: Some("files".to_string()),
                    },
                };
            }
            Err(join_err) => {
                let message = format!("glob task failed: {join_err}");
                return ToolExecutionResult {
                    output: message.clone(),
                    is_error: true,
                    detail: IpcToolCallDetail::Search {
                        query: pattern,
                        tool_name: Some("glob".to_string()),
                        content: None,
                        file_paths: None,
                        num_files: None,
                        num_matches: None,
                        duration_ms: Some(duration_ms),
                        duration_seconds: Some(duration_ms as f64 / 1000.0),
                        truncated: None,
                        mode: Some("files".to_string()),
                    },
                };
            }
        };

        let output = if paths.is_empty() {
            format!("No files matching `{pattern}` in `{path_arg}`")
        } else {
            let mut out = String::new();
            for path in &paths {
                out.push_str(path);
                out.push('\n');
            }
            if truncated {
                out.push_str(&format!("[results truncated at {max_results} files]\n"));
            }
            out
        };
        let num_files = paths.len();
        ToolExecutionResult {
            output: output.clone(),
            is_error: false,
            detail: IpcToolCallDetail::Search {
                query: pattern,
                tool_name: Some("glob".to_string()),
                content: Some(output),
                file_paths: Some(paths),
                num_files: Some(num_files),
                num_matches: None,
                duration_ms: Some(duration_ms),
                duration_seconds: Some(duration_ms as f64 / 1000.0),
                truncated: Some(truncated),
                mode: Some("files".to_string()),
            },
        }
    }

    async fn execute_bash(
        &self,
        args: &Value,
        ctx: &ToolExecutionContext,
        call: &ToolCall,
    ) -> ToolExecutionResult {
        let command = match require_str(args, "command") {
            Ok(value) => value,
            Err(message) => {
                return ToolExecutionResult {
                    output: message.clone(),
                    is_error: true,
                    detail: IpcToolCallDetail::Shell {
                        command: String::new(),
                        cwd: Some(ctx.cwd.display().to_string()),
                        output: Some(message),
                        exit_code: None,
                    },
                };
            }
        };
        let timeout_value = if args.get("timeout_ms").is_some() {
            opt_u64(args, "timeout_ms", DEFAULT_BASH_TIMEOUT_MS)
        } else {
            opt_u64(args, "timeout", DEFAULT_BASH_TIMEOUT_MS)
        };
        let timeout_ms = match timeout_value {
            Ok(value) => value.min(MAX_BASH_TIMEOUT_MS),
            Err(message) => {
                return ToolExecutionResult {
                    output: message.clone(),
                    is_error: true,
                    detail: IpcToolCallDetail::Shell {
                        command,
                        cwd: Some(ctx.cwd.display().to_string()),
                        output: Some(message),
                        exit_code: None,
                    },
                };
            }
        };

        let shell_result = match run_shell_command(
            &command,
            &ctx.cwd,
            &ctx.env,
            timeout_ms,
            ctx.cancel.clone(),
            &call.call_id,
            ctx.progress.clone(),
        )
        .await
        {
            Ok(result) => result,
            Err(err) => {
                let message = format!("Failed to execute command: {err}");
                return ToolExecutionResult {
                    output: message.clone(),
                    is_error: true,
                    detail: IpcToolCallDetail::Shell {
                        command,
                        cwd: Some(ctx.cwd.display().to_string()),
                        output: Some(message),
                        exit_code: None,
                    },
                };
            }
        };

        let mut output = shell_result.stdout.clone();
        if !shell_result.stderr.is_empty() {
            if !output.is_empty() && !output.ends_with('\n') {
                output.push('\n');
            }
            output.push_str(&shell_result.stderr);
        }
        let mut push_status = |line: &str| {
            if !output.is_empty() && !output.ends_with('\n') {
                output.push('\n');
            }
            output.push_str(line);
            output.push('\n');
        };
        if shell_result.timed_out {
            push_status(&format!("[command timed out after {timeout_ms} ms]"));
        }
        if shell_result.canceled {
            push_status("[command canceled]");
        }
        if let Some(code) = shell_result.exit_code {
            if code != 0 {
                push_status(&format!("[exit code: {code}]"));
            }
        } else if !shell_result.timed_out && !shell_result.canceled {
            push_status("[terminated by signal]");
        }

        let is_error =
            shell_result.timed_out || shell_result.canceled || shell_result.exit_code != Some(0);

        ToolExecutionResult {
            output: output.clone(),
            is_error,
            detail: IpcToolCallDetail::Shell {
                command,
                cwd: Some(ctx.cwd.display().to_string()),
                output: Some(output),
                exit_code: shell_result.exit_code,
            },
        }
    }
}

fn require_str(args: &Value, key: &str) -> Result<String, String> {
    match args.get(key) {
        Some(Value::String(value)) => Ok(value.clone()),
        Some(_) => Err(format!("argument `{key}` must be a string")),
        None => Err(format!("missing required argument `{key}`")),
    }
}

fn opt_str(args: &Value, key: &str) -> Result<Option<String>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) => Ok(Some(value.clone())),
        Some(_) => Err(format!("argument `{key}` must be a string")),
    }
}

fn opt_bool(args: &Value, key: &str, default: bool) -> Result<bool, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(value)) => Ok(*value),
        Some(_) => Err(format!("argument `{key}` must be a boolean")),
    }
}

fn opt_u64(args: &Value, key: &str, default: u64) -> Result<u64, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Number(number)) => number
            .as_u64()
            .ok_or_else(|| format!("argument `{key}` must be a non-negative integer")),
        Some(_) => Err(format!("argument `{key}` must be a non-negative integer")),
    }
}

fn parse_arguments(call: &ToolCall) -> Result<Value, String> {
    if let Some(value) = &call.override_input {
        return Ok(value.clone());
    }
    let raw = call.arguments_raw.get().trim();
    if raw.is_empty() {
        return Ok(json!({}));
    }
    match serde_json::from_str::<Value>(raw) {
        Ok(Value::String(inner)) => {
            let inner = inner.trim();
            if inner.is_empty() {
                Ok(json!({}))
            } else {
                serde_json::from_str::<Value>(inner)
                    .map_err(|err| format!("Invalid JSON arguments string: {err}"))
            }
        }
        Ok(value) => Ok(value),
        Err(err) => Err(format!("Invalid JSON arguments: {err}")),
    }
}

/// Keeps IPC timeline detail payloads bounded by the same inline cap as tool
/// output. For fields that mirror the tool output (`Read.content`,
/// `Shell.output`, `Search.content`), the already-truncated/spilled output is
/// copied in verbatim when truncation occurred. Other potentially large
/// fields (write/edit text) are bounded independently.
fn bound_detail_content(
    detail: &mut IpcToolCallDetail,
    truncated_output: Option<&str>,
    max_chars: usize,
) {
    if max_chars == 0 {
        return;
    }
    match detail {
        IpcToolCallDetail::Read { content, .. }
        | IpcToolCallDetail::Shell {
            output: content, ..
        }
        | IpcToolCallDetail::Search { content, .. } => match truncated_output {
            Some(replacement) => {
                if content.is_some() {
                    *content = Some(replacement.to_string());
                }
            }
            None => bound_opt_text(content, max_chars),
        },
        IpcToolCallDetail::Write { content, .. } => bound_opt_text(content, max_chars),
        IpcToolCallDetail::Edit {
            old_string,
            new_string,
            unified_diff,
            ..
        } => {
            bound_opt_text(old_string, max_chars);
            bound_opt_text(new_string, max_chars);
            bound_opt_text(unified_diff, max_chars);
        }
        IpcToolCallDetail::PlainText { text, .. } => bound_opt_text(text, max_chars),
        IpcToolCallDetail::Plan { text } => {
            let too_long = text.chars().count() > max_chars;
            if too_long {
                *text = truncate_detail_text(text, max_chars);
            }
        }
        IpcToolCallDetail::Unknown { output, .. } => {
            let replacement = match output {
                Value::String(text) if text.chars().count() > max_chars => {
                    Some(Value::String(truncate_detail_text(text, max_chars)))
                }
                _ => None,
            };
            if let Some(value) = replacement {
                *output = value;
            }
        }
    }
}

fn bound_opt_text(slot: &mut Option<String>, max_chars: usize) {
    if max_chars == 0 {
        return;
    }
    let too_long = slot
        .as_deref()
        .map(|text| text.chars().count() > max_chars)
        .unwrap_or(false);
    if too_long {
        if let Some(text) = slot.take() {
            *slot = Some(truncate_detail_text(&text, max_chars));
        }
    }
}

/// Bounds auxiliary detail text strictly within `max_chars` (including marker)
/// on UTF-8 char boundaries, keeping balanced head/tail halves.
fn truncate_detail_text(text: &str, max_chars: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    let total = chars.len();
    if max_chars == 0 || total <= max_chars {
        return text.to_string();
    }
    let marker = "\n... [content truncated] ...\n";
    let marker_len = marker.chars().count();
    if max_chars <= marker_len + 2 {
        return chars.into_iter().take(max_chars).collect();
    }
    let keep = max_chars - marker_len;
    let head_len = keep / 2;
    let tail_len = keep - head_len;
    let mut out = String::with_capacity(max_chars * 4);
    out.extend(chars.iter().take(head_len));
    out.push_str(marker);
    out.extend(chars.iter().skip(total - tail_len));
    out
}

fn read_error(
    file_path: String,
    message: String,
    args: &Value,
    _call: &ToolCall,
) -> ToolExecutionResult {
    let offset = args.get("offset").and_then(Value::as_u64);
    let limit = args.get("limit").and_then(Value::as_u64);
    ToolExecutionResult {
        output: message,
        is_error: true,
        detail: IpcToolCallDetail::Read {
            file_path,
            content: None,
            offset,
            limit,
        },
    }
}

fn write_error(
    file_path: String,
    message: String,
    _args: &Value,
    _call: &ToolCall,
) -> ToolExecutionResult {
    ToolExecutionResult {
        output: message,
        is_error: true,
        detail: IpcToolCallDetail::Write {
            file_path,
            content: None,
        },
    }
}

fn edit_error(
    file_path: String,
    message: String,
    args: &Value,
    _call: &ToolCall,
) -> ToolExecutionResult {
    let old_string = args
        .get("old_string")
        .and_then(Value::as_str)
        .map(str::to_string);
    let new_string = args
        .get("new_string")
        .and_then(Value::as_str)
        .map(str::to_string);
    ToolExecutionResult {
        output: message,
        is_error: true,
        detail: IpcToolCallDetail::Edit {
            file_path,
            old_string,
            new_string,
            unified_diff: None,
        },
    }
}

fn search_error(tool: &str, _input: Value, query: String, message: String) -> ToolExecutionResult {
    ToolExecutionResult {
        output: message,
        is_error: true,
        detail: IpcToolCallDetail::Search {
            query,
            tool_name: Some(tool.to_string()),
            content: None,
            file_paths: None,
            num_files: None,
            num_matches: None,
            duration_ms: None,
            duration_seconds: None,
            truncated: None,
            mode: Some(if tool == "glob" { "files" } else { "content" }.to_string()),
        },
    }
}

/// Resolves a tool path relative to the session cwd and lexically normalizes it.
pub fn resolve_path(cwd: &Path, raw: &str) -> PathBuf {
    let path = Path::new(raw);
    let joined = if path.is_absolute() {
        path.to_path_buf()
    } else {
        cwd.join(path)
    };
    normalize_path(&joined)
}

/// Lexically normalizes `.`/`..` components without touching the filesystem.
pub fn normalize_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            Component::RootDir | Component::Prefix(_) => {
                out.push(component.as_os_str());
            }
            Component::Normal(part) => out.push(part),
        }
    }
    if out.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        out
    }
}

fn display_relative(cwd: &Path, path: &Path) -> String {
    path.strip_prefix(cwd)
        .map(|relative| relative.to_string_lossy().replace('\\', "/"))
        .unwrap_or_else(|_| path.to_string_lossy().replace('\\', "/"))
}

fn line_number_at(text: &str, byte_index: usize) -> usize {
    let end = byte_index.min(text.len());
    text.as_bytes()[..end]
        .iter()
        .filter(|&&byte| byte == b'\n')
        .count()
        + 1
}

fn numbered_range(lines: &[&str], start: usize, end: usize, highlight: Option<usize>) -> String {
    let start = start.min(lines.len());
    let end = end.min(lines.len()).max(start);
    let mut out = String::new();
    for (index, line) in lines[start..end].iter().enumerate() {
        let absolute = start + index;
        let marker = if highlight == Some(absolute) {
            '>'
        } else {
            ' '
        };
        out.push_str(&format!("{marker}{:>5}\t{}\n", absolute + 1, line));
    }
    out
}

fn unified_diff(old: &str, new: &str, label: &str) -> String {
    let old_lines: Vec<&str> = old.lines().collect();
    let new_lines: Vec<&str> = new.lines().collect();
    if old == new {
        return format!("--- a/{label}\n+++ b/{label}\n(no changes)\n");
    }
    let mut prefix = 0;
    while prefix < old_lines.len()
        && prefix < new_lines.len()
        && old_lines[prefix] == new_lines[prefix]
    {
        prefix += 1;
    }
    let mut suffix = 0;
    while suffix < old_lines.len().saturating_sub(prefix)
        && suffix < new_lines.len().saturating_sub(prefix)
        && old_lines[old_lines.len() - 1 - suffix] == new_lines[new_lines.len() - 1 - suffix]
    {
        suffix += 1;
    }
    let context = 3;
    let start = prefix.saturating_sub(context);
    let old_changed_end = old_lines.len().saturating_sub(suffix);
    let new_changed_end = new_lines.len().saturating_sub(suffix);
    let old_end = (old_changed_end + context).min(old_lines.len());
    let new_end = (new_changed_end + context).min(new_lines.len());
    let old_count = old_end.saturating_sub(start);
    let new_count = new_end.saturating_sub(start);

    let mut out = format!(
        "--- a/{label}\n+++ b/{label}\n@@ -{},{} +{},{} @@\n",
        start + 1,
        old_count,
        start + 1,
        new_count
    );
    for line in &old_lines[start..prefix] {
        out.push_str(&format!(" {line}\n"));
    }
    for line in &old_lines[prefix..old_changed_end] {
        out.push_str(&format!("-{line}\n"));
    }
    for line in &new_lines[prefix..new_changed_end] {
        out.push_str(&format!("+{line}\n"));
    }
    for line in &old_lines[old_changed_end..old_end] {
        out.push_str(&format!(" {line}\n"));
    }
    out
}

async fn atomic_replace(
    path: &Path,
    bytes: &[u8],
    permissions: Option<std::fs::Permissions>,
) -> io::Result<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let counter = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(
        ".rworker-edit-{}-{}.tmp",
        std::process::id(),
        counter
    ));
    if let Err(err) = tokio::fs::write(&tmp_path, bytes).await {
        let _ = tokio::fs::remove_file(&tmp_path).await;
        return Err(err);
    }
    if let Some(perms) = permissions {
        if let Err(err) = tokio::fs::set_permissions(&tmp_path, perms).await {
            let _ = tokio::fs::remove_file(&tmp_path).await;
            return Err(err);
        }
    }
    match tokio::fs::rename(&tmp_path, path).await {
        Ok(()) => Ok(()),
        Err(err) => {
            #[cfg(windows)]
            {
                if tokio::fs::remove_file(path).await.is_ok() {
                    if tokio::fs::rename(&tmp_path, path).await.is_ok() {
                        return Ok(());
                    }
                }
            }
            let _ = tokio::fs::remove_file(&tmp_path).await;
            Err(err)
        }
    }
}

fn build_walker(root: &Path) -> WalkBuilder {
    let mut builder = WalkBuilder::new(root);
    builder
        .standard_filters(true)
        .hidden(true)
        .parents(true)
        .ignore(true)
        .git_global(false)
        .git_ignore(true)
        .git_exclude(true)
        .require_git(false);
    builder
}

fn build_glob_set(pattern: &str) -> Result<GlobSet, String> {
    let mut glob_builder = GlobBuilder::new(pattern);
    glob_builder.literal_separator(false);
    let glob = glob_builder
        .build()
        .map_err(|err| format!("invalid glob pattern `{pattern}`: {err}"))?;
    let mut set_builder = GlobSetBuilder::new();
    set_builder.add(glob);
    set_builder
        .build()
        .map_err(|err| format!("invalid glob pattern `{pattern}`: {err}"))
}

#[derive(Debug)]
struct GrepMatch {
    file: String,
    line: u64,
    text: String,
}

type GrepOutcome = (Vec<GrepMatch>, Vec<String>, bool);

fn grep_sync(
    root: &Path,
    cwd: &Path,
    pattern: &str,
    glob_filter: Option<&str>,
    case_insensitive: bool,
    cap: usize,
) -> Result<GrepOutcome, String> {
    if !root.exists() {
        return Err(format!("Search path does not exist: `{}`", root.display()));
    }
    let matcher = RegexMatcherBuilder::new()
        .case_insensitive(case_insensitive)
        .build(pattern)
        .map_err(|err| format!("invalid regex `{pattern}`: {err}"))?;
    let glob_set = match glob_filter {
        Some(filter) => Some(build_glob_set(filter)?),
        None => None,
    };

    let mut files: Vec<PathBuf> = Vec::new();
    for entry in build_walker(root).build() {
        let entry = match entry {
            Ok(entry) => entry,
            Err(_) => continue,
        };
        let Some(file_type) = entry.file_type() else {
            continue;
        };
        if !file_type.is_file() {
            continue;
        }
        let path = entry.path().to_path_buf();
        if let Some(set) = &glob_set {
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            let file_name = path
                .file_name()
                .map(|name| name.to_string_lossy().replace('\\', "/"))
                .unwrap_or_default();
            if !set.is_match(&rel) && !set.is_match(&file_name) {
                continue;
            }
        }
        files.push(path);
    }
    files.sort();

    let mut searcher = SearcherBuilder::new().line_number(true).build();
    let mut matches: Vec<GrepMatch> = Vec::new();
    let mut matched_files: BTreeSet<String> = BTreeSet::new();
    let mut truncated = false;

    for path in &files {
        if truncated {
            break;
        }
        let display = display_relative(cwd, path);
        let on_match = |line_no: u64, line: &str| -> Result<bool, io::Error> {
            if matches.len() >= cap {
                truncated = true;
                return Ok(false);
            }
            let text = line.trim_end_matches(['\n', '\r']).to_string();
            matched_files.insert(display.clone());
            matches.push(GrepMatch {
                file: display.clone(),
                line: line_no,
                text,
            });
            Ok(true)
        };
        let _ = searcher.search_path(&matcher, path, Lossy(on_match));
    }

    Ok((matches, matched_files.into_iter().collect(), truncated))
}

fn glob_sync(
    root: &Path,
    cwd: &Path,
    pattern: &str,
    cap: usize,
) -> Result<(Vec<String>, bool), String> {
    if !root.exists() {
        return Err(format!("Search path does not exist: `{}`", root.display()));
    }
    let glob_set = build_glob_set(pattern)?;
    let mut matched: Vec<String> = Vec::new();
    for entry in build_walker(root).build() {
        let entry = match entry {
            Ok(entry) => entry,
            Err(_) => continue,
        };
        let Some(file_type) = entry.file_type() else {
            continue;
        };
        if !file_type.is_file() {
            continue;
        }
        let path = entry.path();
        let rel = path
            .strip_prefix(root)
            .unwrap_or(path)
            .to_string_lossy()
            .replace('\\', "/");
        if glob_set.is_match(&rel) {
            matched.push(display_relative(cwd, path));
        }
    }
    matched.sort();
    let truncated = matched.len() > cap;
    if truncated {
        matched.truncate(cap);
    }
    Ok((matched, truncated))
}

fn read_definition() -> ToolDefinition {
    ToolDefinition {
        name: "read".to_string(),
        description: "Read a UTF-8 text file relative to the session cwd, with 1-based line numbers and a configurable offset/limit (default 1/2000). Rejects binary files containing NUL bytes and records mtime/size/sha256 for dirty-write protection.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "file_path": { "type": "string", "description": "Path relative to the session cwd (or absolute)." },
                "offset": { "type": "integer", "minimum": 1, "default": 1, "description": "1-based first line to return." },
                "limit": { "type": "integer", "minimum": 0, "default": 2000, "description": "Maximum number of lines to return." }
            },
            "required": ["file_path"],
            "additionalProperties": false
        }),
        category: ToolCategory::ReadOnly,
        mcp: None,
    }
}

fn write_definition() -> ToolDefinition {
    ToolDefinition {
        name: "write".to_string(),
        description: "Create or overwrite a file relative to the session cwd, creating parent directories as needed. Overwriting requires a prior read and is blocked if the file changed externally.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "file_path": { "type": "string", "description": "Path relative to the session cwd (or absolute)." },
                "content": { "type": "string", "description": "Complete file content to write." }
            },
            "required": ["file_path", "content"],
            "additionalProperties": false
        }),
        category: ToolCategory::Mutating,
        mcp: None,
    }
}

fn edit_definition() -> ToolDefinition {
    ToolDefinition {
        name: "edit".to_string(),
        description: "Replace old_string with new_string in a previously-read file after the dirty-write check. Zero or multiple matches fail with real line-number context. Writes atomically and refreshes the read fingerprint.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "file_path": { "type": "string", "description": "Path relative to the session cwd (or absolute)." },
                "old_string": { "type": "string", "description": "Exact text to replace; must be unique unless replace_all is true." },
                "new_string": { "type": "string", "description": "Replacement text." },
                "replace_all": { "type": "boolean", "default": false, "description": "Replace every occurrence instead of requiring a unique match." }
            },
            "required": ["file_path", "old_string", "new_string"],
            "additionalProperties": false
        }),
        category: ToolCategory::Mutating,
        mcp: None,
    }
}

fn grep_definition() -> ToolDefinition {
    ToolDefinition {
        name: "grep".to_string(),
        description: "Regex search files under path respecting .gitignore. Results are capped at 500 and sorted by path and line, formatted path:line:text.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "pattern": { "type": "string", "description": "Regular expression to search for." },
                "path": { "type": "string", "default": ".", "description": "Directory or file to search, relative to the session cwd." },
                "glob": { "type": "string", "description": "Optional glob filter for file paths." },
                "case_insensitive": { "type": "boolean", "default": false, "description": "Case-insensitive regex matching." },
                "max_results": { "type": "integer", "minimum": 1, "maximum": 500, "default": 500, "description": "Result cap (clamped to 500)." }
            },
            "required": ["pattern"],
            "additionalProperties": false
        }),
        category: ToolCategory::ReadOnly,
        mcp: None,
    }
}

fn glob_definition() -> ToolDefinition {
    ToolDefinition {
        name: "glob".to_string(),
        description: "Find files matching a glob pattern under path respecting .gitignore. Results are capped at 1000 and lexicographically sorted.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "pattern": { "type": "string", "description": "Glob pattern matched against paths relative to path." },
                "path": { "type": "string", "default": ".", "description": "Directory to search, relative to the session cwd." },
                "max_results": { "type": "integer", "minimum": 1, "maximum": 1000, "default": 1000, "description": "Result cap (clamped to 1000)." }
            },
            "required": ["pattern"],
            "additionalProperties": false
        }),
        category: ToolCategory::ReadOnly,
        mcp: None,
    }
}

fn bash_definition() -> ToolDefinition {
    ToolDefinition {
        name: "bash".to_string(),
        description: "Run a shell command relative to the session cwd with no stdin and piped stdout/stderr, isolated in its own process group. Timeout defaults to 120000 ms (max 600000 ms) and cancels the entire process group.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "command": { "type": "string", "description": "Shell command to execute." },
                "timeout_ms": { "type": "integer", "minimum": 0, "maximum": 600000, "default": 120000, "description": "Timeout in milliseconds (capped at 600000)." }
            },
            "required": ["command"],
            "additionalProperties": false
        }),
        category: ToolCategory::Mutating,
        mcp: None,
    }
}

/// Re-exported so callers can append fingerprint helpers without reading internals.
pub fn fingerprint_for_path(path: &Path) -> io::Result<FileFingerprint> {
    fingerprint_from_path(path)
}
