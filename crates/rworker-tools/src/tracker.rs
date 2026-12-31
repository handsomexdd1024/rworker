//! File read tracking and dirty-write protection.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::RwLock;
use std::time::UNIX_EPOCH;

use sha2::{Digest, Sha256};
use thiserror::Error;

/// Fingerprint of a file as observed by the read tracker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileFingerprint {
    pub mtime_ns: i128,
    pub size_bytes: u64,
    pub sha256: [u8; 32],
}

impl FileFingerprint {
    /// Computes a fingerprint from in-memory bytes and the file's metadata.
    pub fn from_bytes_metadata(bytes: &[u8], metadata: &std::fs::Metadata) -> Self {
        let mtime_ns = metadata
            .modified()
            .ok()
            .map(|t| match t.duration_since(UNIX_EPOCH) {
                Ok(d) => d.as_nanos() as i128,
                Err(e) => -(e.duration().as_nanos() as i128),
            })
            .unwrap_or(0);
        let digest = Sha256::digest(bytes);
        let mut sha256 = [0u8; 32];
        sha256.copy_from_slice(digest.as_slice());
        Self {
            mtime_ns,
            size_bytes: bytes.len() as u64,
            sha256,
        }
    }
}

/// Computes the current fingerprint of a path.
pub fn fingerprint_from_path(path: &Path) -> std::io::Result<FileFingerprint> {
    let metadata = std::fs::metadata(path)?;
    let bytes = std::fs::read(path)?;
    Ok(FileFingerprint::from_bytes_metadata(&bytes, &metadata))
}

/// Computes a fingerprint from bytes already known plus metadata for the path.
pub fn fingerprint_bytes(bytes: &[u8], metadata: &std::fs::Metadata) -> FileFingerprint {
    FileFingerprint::from_bytes_metadata(bytes, metadata)
}

/// Errors returned when an overwrite/edit is blocked by the dirty-write guard.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum DirtyWriteError {
    #[error("file has not been read in this session: {}", .0.display())]
    Unread(PathBuf),
    #[error("file was modified externally since it was last read: {}", path.display())]
    ModifiedExternally {
        path: PathBuf,
        expected: FileFingerprint,
        actual: Option<FileFingerprint>,
    },
}

/// Tracks fingerprints of files read in the current session.
#[derive(Debug, Default)]
pub struct FileReadTracker {
    entries: RwLock<HashMap<PathBuf, FileFingerprint>>,
}

/// Convenience alias for the session-scoped read tracker.
pub type ReadTracker = FileReadTracker;

impl FileReadTracker {
    pub fn new() -> Self {
        Self {
            entries: RwLock::new(HashMap::new()),
        }
    }

    /// Records/refreshes the fingerprint for a path read or written by a tool.
    pub fn record(&self, p: PathBuf, fp: FileFingerprint) {
        let mut map = self.entries.write().unwrap_or_else(|e| e.into_inner());
        map.insert(p, fp);
    }

    /// Verifies that a path was read and has not changed on disk since then.
    pub fn verify_unchanged(&self, p: &Path) -> Result<(), DirtyWriteError> {
        let actual = fingerprint_from_path(p).ok();
        self.verify_unchanged_with_fingerprint(p, actual)
    }

    /// Verifies that a path was read and matches the already-computed fingerprint
    /// (or `None` when the file no longer exists on disk).
    pub fn verify_unchanged_with_fingerprint(
        &self,
        p: &Path,
        actual: Option<FileFingerprint>,
    ) -> Result<(), DirtyWriteError> {
        let expected = {
            let map = self.entries.read().unwrap_or_else(|e| e.into_inner());
            map.get(p).copied()
        };
        let Some(expected) = expected else {
            return Err(DirtyWriteError::Unread(p.to_path_buf()));
        };
        if actual != Some(expected) {
            return Err(DirtyWriteError::ModifiedExternally {
                path: p.to_path_buf(),
                expected,
                actual,
            });
        }
        Ok(())
    }

    /// Verifies that a path was read and matches `bytes` + `metadata` without
    /// performing any blocking disk I/O.
    pub fn verify_unchanged_from_bytes(
        &self,
        p: &Path,
        bytes: &[u8],
        metadata: &std::fs::Metadata,
    ) -> Result<FileFingerprint, DirtyWriteError> {
        let actual = FileFingerprint::from_bytes_metadata(bytes, metadata);
        self.verify_unchanged_with_fingerprint(p, Some(actual))?;
        Ok(actual)
    }

    /// Returns whether a path has a recorded fingerprint.
    pub fn has_read(&self, p: &Path) -> bool {
        let map = self.entries.read().unwrap_or_else(|e| e.into_inner());
        map.contains_key(p)
    }

    /// Returns the recorded fingerprint for a path, if any.
    pub fn recorded(&self, p: &Path) -> Option<FileFingerprint> {
        let map = self.entries.read().unwrap_or_else(|e| e.into_inner());
        map.get(p).copied()
    }

    /// Removes a recorded fingerprint (used when a file is intentionally forgotten).
    pub fn forget(&self, p: &Path) {
        let mut map = self.entries.write().unwrap_or_else(|e| e.into_inner());
        map.remove(p);
    }

    /// Number of tracked paths.
    pub fn len(&self) -> usize {
        let map = self.entries.read().unwrap_or_else(|e| e.into_inner());
        map.len()
    }

    /// Whether the tracker contains no entries.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
