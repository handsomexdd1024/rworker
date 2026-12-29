//! Hot-swappable HTTP header client for the `rmcp` Streamable HTTP transport.
//!
//! `HeaderInjectClient` wraps a `reqwest::Client` and implements rmcp's
//! [`StreamableHttpClient`] trait. Every outgoing request merges the current
//! dynamic header map (stored behind an `Arc<RwLock<...>>`) with the headers
//! provided by the transport worker. Rotating the dynamic map therefore takes
//! effect on the next request without reconnecting or re-initializing the MCP
//! session.
//!
//! Transport-owned and framing headers are protected: they can neither be
//! supplied through the dynamic map nor through `hot_update_headers`.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::future::Future;
use std::sync::{Arc, RwLock};

use http::{HeaderName, HeaderValue};
use rmcp::model::ClientJsonRpcMessage;
use rmcp::transport::common::client_side_sse::BoxedSseResponse;
use rmcp::transport::streamable_http_client::{
    StreamableHttpClient, StreamableHttpError, StreamableHttpPostResponse,
    StreamableHttpResponseLimits,
};
use rmcp::ErrorData as McpError;

/// Headers that the transport, HTTP client or framing layer owns. Allowing a
/// caller to set these could break framing, session continuity, SSE parsing or
/// hop-by-hop semantics (and supersede rmcp's own validation, which only knows
/// about `accept`, `mcp-session-id` and `last-event-id`).
const RESERVED_HEADERS: &[&str] = &[
    "accept",
    "mcp-session-id",
    "last-event-id",
    "host",
    "content-length",
    "transfer-encoding",
    "connection",
    "keep-alive",
    "proxy-connection",
    "upgrade",
    "te",
    "trailer",
    "content-type",
];

/// Returns true when `name` is owned by the transport / HTTP framing layer and
/// must not be overridden by dynamic or caller-supplied headers.
pub fn is_reserved_header_name(name: &HeaderName) -> bool {
    RESERVED_HEADERS
        .iter()
        .any(|reserved| name.as_str().eq_ignore_ascii_case(reserved))
}

/// Validates a parsed header map, rejecting any protected header.
pub fn validate_header_map(headers: &HashMap<HeaderName, HeaderValue>) -> Result<(), McpError> {
    for name in headers.keys() {
        if is_reserved_header_name(name) {
            return Err(McpError::invalid_params(
                format!(
                    "HTTP header '{}' is reserved by the MCP transport and cannot be overridden",
                    name.as_str()
                ),
                None,
            ));
        }
    }
    Ok(())
}

/// Parses string header pairs into typed HTTP headers and validates that none
/// of them is a protected header. Header values are never included in error
/// messages.
pub fn parse_header_map(
    headers: &BTreeMap<String, String>,
) -> Result<HashMap<HeaderName, HeaderValue>, McpError> {
    let mut parsed = HashMap::with_capacity(headers.len());
    for (name, value) in headers {
        let header_name = HeaderName::from_bytes(name.as_bytes()).map_err(|_| {
            McpError::invalid_params(format!("invalid HTTP header name: {name:?}"), None)
        })?;
        if is_reserved_header_name(&header_name) {
            return Err(McpError::invalid_params(
                format!(
                    "HTTP header '{}' is reserved by the MCP transport and cannot be overridden",
                    header_name.as_str()
                ),
                None,
            ));
        }
        let header_value = HeaderValue::from_str(value).map_err(|_| {
            McpError::invalid_params(
                format!("invalid value for HTTP header '{}'", header_name.as_str()),
                None,
            )
        })?;
        parsed.insert(header_name, header_value);
    }
    Ok(parsed)
}

/// A [`StreamableHttpClient`] that delegates to a `reqwest::Client` while
/// injecting an atomically replaceable header map on every request.
#[derive(Clone)]
pub struct HeaderInjectClient {
    inner: reqwest::Client,
    headers: Arc<RwLock<HashMap<HeaderName, HeaderValue>>>,
}

impl fmt::Debug for HeaderInjectClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names: Vec<String> = {
            let guard = self
                .headers
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let mut names: Vec<String> = guard.keys().map(|name| name.as_str().to_owned()).collect();
            names.sort();
            names
        };
        f.debug_struct("HeaderInjectClient")
            .field("dynamic_header_names", &names)
            .finish_non_exhaustive()
    }
}

impl HeaderInjectClient {
    /// Wraps an already-configured `reqwest::Client` (loopback clients must have
    /// been built with `.no_proxy()`) with an initial dynamic header map.
    pub fn new(
        inner: reqwest::Client,
        initial_headers: HashMap<HeaderName, HeaderValue>,
    ) -> Self {
        Self {
            inner,
            headers: Arc::new(RwLock::new(initial_headers)),
        }
    }

    /// Returns the current dynamic header map.
    pub fn headers(&self) -> HashMap<HeaderName, HeaderValue> {
        self.headers
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Returns the sorted names (never values) of the dynamic headers.
    pub fn header_names(&self) -> Vec<String> {
        let guard = self
            .headers
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut names: Vec<String> = guard.keys().map(|name| name.as_str().to_owned()).collect();
        names.sort();
        names
    }

    /// Replaces the dynamic header map atomically. Request-level headers such as
    /// the session id, `mcp-protocol-version`, `last-event-id` or `accept` are
    /// injected by the rmcp worker and are not stored here.
    pub fn update_headers(
        &self,
        headers: HashMap<HeaderName, HeaderValue>,
    ) -> Result<(), McpError> {
        validate_header_map(&headers)?;
        let mut guard = self
            .headers
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = headers;
        Ok(())
    }

    /// Hot-swaps the dynamic headers from string pairs in a single locked write.
    pub fn hot_update_headers(
        &self,
        headers: &BTreeMap<String, String>,
    ) -> Result<(), McpError> {
        let parsed = parse_header_map(headers)?;
        self.update_headers(parsed)
    }

    /// Merges the dynamic headers with per-request headers from the transport
    /// worker. Worker-supplied headers win on conflicts (for example the worker
    /// supplies the negotiated `mcp-protocol-version`), and the result is
    /// re-validated so a protected header can never reach the HTTP layer.
    fn merge_headers(
        &self,
        custom_headers: HashMap<HeaderName, HeaderValue>,
    ) -> Result<HashMap<HeaderName, HeaderValue>, StreamableHttpError<reqwest::Error>> {
        let mut merged = {
            let guard = self
                .headers
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.clone()
        };
        merged.extend(custom_headers);
        for name in merged.keys() {
            if is_reserved_header_name(name) {
                return Err(StreamableHttpError::ReservedHeaderConflict(
                    name.as_str().to_owned(),
                ));
            }
        }
        Ok(merged)
    }
}

impl StreamableHttpClient for HeaderInjectClient {
    type Error = reqwest::Error;

    fn post_message(
        &self,
        uri: Arc<str>,
        message: ClientJsonRpcMessage,
        session_id: Option<Arc<str>>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
    ) -> impl Future<
        Output = Result<StreamableHttpPostResponse, StreamableHttpError<Self::Error>>,
    > + Send
           + '_ {
        async move {
            let headers = self.merge_headers(custom_headers)?;
            self.inner
                .post_message(uri, message, session_id, auth_header, headers)
                .await
        }
    }

    fn post_message_with_max_sse_event_size(
        &self,
        uri: Arc<str>,
        message: ClientJsonRpcMessage,
        session_id: Option<Arc<str>>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
        max_sse_event_size: usize,
    ) -> impl Future<
        Output = Result<StreamableHttpPostResponse, StreamableHttpError<Self::Error>>,
    > + Send
           + '_ {
        async move {
            let headers = self.merge_headers(custom_headers)?;
            self.inner
                .post_message_with_max_sse_event_size(
                    uri,
                    message,
                    session_id,
                    auth_header,
                    headers,
                    max_sse_event_size,
                )
                .await
        }
    }

    fn post_message_with_response_limits(
        &self,
        uri: Arc<str>,
        message: ClientJsonRpcMessage,
        session_id: Option<Arc<str>>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
        limits: StreamableHttpResponseLimits,
    ) -> impl Future<
        Output = Result<StreamableHttpPostResponse, StreamableHttpError<Self::Error>>,
    > + Send
           + '_ {
        async move {
            let headers = self.merge_headers(custom_headers)?;
            self.inner
                .post_message_with_response_limits(
                    uri,
                    message,
                    session_id,
                    auth_header,
                    headers,
                    limits,
                )
                .await
        }
    }

    fn delete_session(
        &self,
        uri: Arc<str>,
        session_id: Arc<str>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
    ) -> impl Future<Output = Result<(), StreamableHttpError<Self::Error>>> + Send + '_ {
        async move {
            let headers = self.merge_headers(custom_headers)?;
            self.inner
                .delete_session(uri, session_id, auth_header, headers)
                .await
        }
    }

    fn get_stream(
        &self,
        uri: Arc<str>,
        session_id: Option<Arc<str>>,
        last_event_id: Option<String>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
    ) -> impl Future<
        Output = Result<BoxedSseResponse, StreamableHttpError<Self::Error>>,
    > + Send
           + '_ {
        async move {
            let headers = self.merge_headers(custom_headers)?;
            self.inner
                .get_stream(uri, session_id, last_event_id, auth_header, headers)
                .await
        }
    }

    fn get_stream_with_max_sse_event_size(
        &self,
        uri: Arc<str>,
        session_id: Option<Arc<str>>,
        last_event_id: Option<String>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
        max_sse_event_size: usize,
    ) -> impl Future<
        Output = Result<BoxedSseResponse, StreamableHttpError<Self::Error>>,
    > + Send
           + '_ {
        async move {
            let headers = self.merge_headers(custom_headers)?;
            self.inner
                .get_stream_with_max_sse_event_size(
                    uri,
                    session_id,
                    last_event_id,
                    auth_header,
                    headers,
                    max_sse_event_size,
                )
                .await
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reserved_headers_are_rejected() {
        for name in [
            "Host",
            "Content-Length",
            "Transfer-Encoding",
            "Accept",
            "Mcp-Session-Id",
            "Last-Event-ID",
            "Connection",
            "Content-Type",
        ] {
            let header = HeaderName::from_bytes(name.as_bytes()).unwrap();
            assert!(is_reserved_header_name(&header), "{name} should be reserved");
        }
        let allowed = HeaderName::from_static("x-orch-request-id");
        assert!(!is_reserved_header_name(&allowed));
        let allowed = HeaderName::from_static("mcp-protocol-version");
        assert!(!is_reserved_header_name(&allowed));
    }

    #[test]
    fn parse_header_map_rejects_reserved() {
        let mut headers = BTreeMap::new();
        headers.insert("host".to_owned(), "evil.example".to_owned());
        assert!(parse_header_map(&headers).is_err());
        let mut headers = BTreeMap::new();
        headers.insert("x-custom".to_owned(), "value".to_owned());
        let parsed = parse_header_map(&headers).unwrap();
        assert_eq!(parsed.len(), 1);
    }

    #[test]
    fn debug_output_never_contains_header_values() {
        let mut headers = HashMap::new();
        headers.insert(
            HeaderName::from_static("x-api-key"),
            HeaderValue::from_static("super-secret-value"),
        );
        let client = HeaderInjectClient::new(reqwest::Client::new(), headers);
        let debug = format!("{client:?}");
        assert!(debug.contains("x-api-key"));
        assert!(!debug.contains("super-secret-value"));
    }
}
