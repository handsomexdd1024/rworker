use thiserror::Error;

#[derive(Debug, Error)]
pub enum WireError {
    #[error("invalid url: {0}")]
    InvalidUrl(String),
    #[error("invalid persistence: {0}")]
    InvalidPersistence(String),
    #[error("serialization error: {0}")]
    Serialization(#[from] serde_json::Error),
    #[error("path traversal rejected: {0}")]
    PathTraversal(String),
}

#[derive(Debug, Error)]
pub enum RworkerError {
    #[error(transparent)]
    Wire(#[from] WireError),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("config error: {0}")]
    Config(String),
    #[error("session not found: {0}")]
    SessionNotFound(String),
    #[error("runtime error: {0}")]
    Runtime(String),
}
