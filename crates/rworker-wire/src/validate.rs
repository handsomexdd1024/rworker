use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

use serde_json::Value;

use crate::error::WireError;

/// Returns true if `id` is a safe single path segment identifier (no separators, `..`, or NUL).
pub fn is_safe_session_id(id: &str) -> bool {
    !id.is_empty()
        && id != "."
        && id != ".."
        && !id.contains('/')
        && !id.contains('\\')
        && !id.contains('\0')
        && !id.contains("..")
}

/// Validates that `raw` is an `http://` or `https://` URL with a non-empty host and no whitespace.
pub fn validate_http_url(raw: &str) -> Result<(), WireError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(WireError::InvalidUrl("url must not be empty".to_string()));
    }
    if trimmed.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err(WireError::InvalidUrl(format!(
            "url contains whitespace or control character: {trimmed}"
        )));
    }
    let rest = trimmed
        .strip_prefix("https://")
        .or_else(|| trimmed.strip_prefix("http://"))
        .ok_or_else(|| {
            WireError::InvalidUrl(format!("url must use http:// or https:// scheme: {trimmed}"))
        })?;
    let authority = rest.split(&['/', '?', '#'][..]).next().unwrap_or_default();
    let host_part = authority
        .rsplit_once('@')
        .map(|(_, h)| h)
        .unwrap_or(authority);
    if host_part.is_empty() {
        return Err(WireError::InvalidUrl(format!(
            "url is missing host: {trimmed}"
        )));
    }
    if let Some(bracketed) = host_part.strip_prefix('[') {
        if !bracketed.contains(']') {
            return Err(WireError::InvalidUrl(format!(
                "url has unclosed IPv6 literal: {trimmed}"
            )));
        }
    } else if host_part.starts_with(':') {
        return Err(WireError::InvalidUrl(format!(
            "url is missing host before port: {trimmed}"
        )));
    }
    Ok(())
}

/// Lexically normalizes a path by resolving `.` and `..` without touching the filesystem.
fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push(Component::ParentDir);
                }
            }
            other => out.push(other),
        }
    }
    out
}

/// Ensures `candidate` stays strictly confined inside `transcripts_dir`.
///
/// Relative candidates are resolved under `transcripts_dir`. When paths exist on disk,
/// canonicalization is used to reject symlink escapes.
pub fn confine_transcript_path(
    candidate: &Path,
    transcripts_dir: &Path,
) -> Result<PathBuf, WireError> {
    if candidate.as_os_str().is_empty() {
        return Err(WireError::PathTraversal(
            "transcript path must not be empty".to_string(),
        ));
    }

    let base_abs = if transcripts_dir.exists() {
        transcripts_dir.canonicalize().map_err(|e| {
            WireError::PathTraversal(format!("failed to canonicalize transcripts_dir: {e}"))
        })?
    } else {
        normalize_lexical(transcripts_dir)
    };

    let joined = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        base_abs.join(candidate)
    };

    // Reject explicit parent traversal components on the raw candidate.
    if candidate
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        return Err(WireError::PathTraversal(format!(
            "transcript path contains parent traversal: {}",
            candidate.display()
        )));
    }

    let resolved = if joined.exists() {
        joined.canonicalize().map_err(|e| {
            WireError::PathTraversal(format!("failed to canonicalize transcript path: {e}"))
        })?
    } else if let (Some(parent), Some(file_name)) = (joined.parent(), joined.file_name()) {
        if parent.exists() {
            parent
                .canonicalize()
                .map_err(|e| {
                    WireError::PathTraversal(format!(
                        "failed to canonicalize transcript parent dir: {e}"
                    ))
                })?
                .join(file_name)
        } else {
            normalize_lexical(&joined)
        }
    } else {
        normalize_lexical(&joined)
    };

    if !resolved.starts_with(&base_abs) || resolved == base_abs {
        return Err(WireError::PathTraversal(format!(
            "transcript path escapes transcripts_dir: {}",
            candidate.display()
        )));
    }

    Ok(resolved)
}

/// Returns a copy of `opts` with sensitive API key entries stripped.
pub fn redact_provider_options(opts: &BTreeMap<String, Value>) -> BTreeMap<String, Value> {
    opts.iter()
        .filter(|(k, _)| {
            let lower = k.to_ascii_lowercase();
            lower != "apikey" && lower != "api_key"
        })
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

/// Returns true if an HTTP header name must never be logged or persisted.
pub fn is_secret_header_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "authorization" | "proxy-authorization" | "x-api-key"
    ) || lower.starts_with("x-orch-")
}
