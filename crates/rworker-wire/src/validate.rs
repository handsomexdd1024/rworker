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

/// Walks `rel` component by component beneath `base_abs`, rejecting any symlink
/// (including dangling leaf symlinks and intermediate symlink directories).
fn check_relative_no_symlinks(base_abs: &Path, rel: &Path, display: &Path) -> Result<PathBuf, WireError> {
    let mut cur = base_abs.to_path_buf();
    let mut saw_missing = false;
    for component in rel.components() {
        match component {
            Component::CurDir => {}
            Component::Normal(seg) => {
                cur.push(seg);
                if saw_missing {
                    continue;
                }
                match std::fs::symlink_metadata(&cur) {
                    Ok(meta) => {
                        if meta.file_type().is_symlink() {
                            return Err(WireError::PathTraversal(format!(
                                "transcript path contains symlink: {}",
                                display.display()
                            )));
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        saw_missing = true;
                    }
                    Err(e) => {
                        return Err(WireError::PathTraversal(format!(
                            "failed to inspect transcript path {}: {e}",
                            display.display()
                        )));
                    }
                }
            }
            Component::ParentDir => {
                return Err(WireError::PathTraversal(format!(
                    "transcript path contains parent traversal: {}",
                    display.display()
                )));
            }
            _ => {
                return Err(WireError::PathTraversal(format!(
                    "invalid component in transcript path: {}",
                    display.display()
                )));
            }
        }
    }
    if cur == base_abs {
        return Err(WireError::PathTraversal(format!(
            "transcript path escapes transcripts_dir: {}",
            display.display()
        )));
    }
    Ok(cur)
}

/// Ensures `candidate` stays strictly confined inside `transcripts_dir`.
///
/// Relative candidates are resolved under `transcripts_dir`. Inspects path components
/// and ancestors with `symlink_metadata()` to reject symlinks (including dangling leaf
/// symlinks and nonexistent subdirectories beneath symlinks) and canonicalizes the
/// deepest existing ancestor before verifying confinement.
pub fn confine_transcript_path(
    candidate: &Path,
    transcripts_dir: &Path,
) -> Result<PathBuf, WireError> {
    if candidate.as_os_str().is_empty() {
        return Err(WireError::PathTraversal(
            "transcript path must not be empty".to_string(),
        ));
    }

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

    let base_abs = if transcripts_dir.exists() {
        transcripts_dir.canonicalize().map_err(|e| {
            WireError::PathTraversal(format!("failed to canonicalize transcripts_dir: {e}"))
        })?
    } else {
        normalize_lexical(transcripts_dir)
    };

    if !candidate.is_absolute() {
        let resolved = check_relative_no_symlinks(&base_abs, candidate, candidate)?;
        if !resolved.starts_with(&base_abs) || resolved == base_abs {
            return Err(WireError::PathTraversal(format!(
                "transcript path escapes transcripts_dir: {}",
                candidate.display()
            )));
        }
        return Ok(resolved);
    }

    // Fast path for absolute paths directly under `base_abs` or uncanonicalized `transcripts_dir`.
    if let Ok(rel) = candidate
        .strip_prefix(&base_abs)
        .or_else(|_| candidate.strip_prefix(transcripts_dir))
    {
        let resolved = check_relative_no_symlinks(&base_abs, rel, candidate)?;
        if !resolved.starts_with(&base_abs) || resolved == base_abs {
            return Err(WireError::PathTraversal(format!(
                "transcript path escapes transcripts_dir: {}",
                candidate.display()
            )));
        }
        return Ok(resolved);
    }

    // General absolute path: walk up to the deepest existing ancestor via symlink_metadata(),
    // reject any symlink encountered, canonicalize that ancestor, and re-check confinement.
    let mut missing_tail: Vec<&std::ffi::OsStr> = Vec::new();
    let mut probe = candidate;
    let resolved = loop {
        match std::fs::symlink_metadata(probe) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(WireError::PathTraversal(format!(
                        "transcript path contains symlink: {}",
                        candidate.display()
                    )));
                }
                let mut canon = probe.canonicalize().map_err(|e| {
                    WireError::PathTraversal(format!(
                        "failed to canonicalize transcript path ancestor: {e}"
                    ))
                })?;
                for seg in missing_tail.iter().rev() {
                    canon.push(seg);
                }
                break canon;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                if let (Some(parent), Some(name)) = (probe.parent(), probe.file_name()) {
                    missing_tail.push(name);
                    probe = parent;
                } else {
                    break normalize_lexical(candidate);
                }
            }
            Err(e) => {
                return Err(WireError::PathTraversal(format!(
                    "failed to inspect transcript path {}: {e}",
                    candidate.display()
                )));
            }
        }
    };

    if !resolved.starts_with(&base_abs) || resolved == base_abs {
        return Err(WireError::PathTraversal(format!(
            "transcript path escapes transcripts_dir: {}",
            candidate.display()
        )));
    }

    // Ensure no existing segment inside `base_abs` below the resolved path is a symlink.
    let rel = resolved.strip_prefix(&base_abs).map_err(|_| {
        WireError::PathTraversal(format!(
            "transcript path escapes transcripts_dir: {}",
            candidate.display()
        ))
    })?;
    check_relative_no_symlinks(&base_abs, rel, candidate)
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
