//! OpenAI Responses and Chat Completions HTTP + SSE drivers.
//!
//! Request bodies are assembled without `serde_json::Map`/`Value` intermediate
//! structures so key order, `frozen_tools_raw`, `FunctionCall.arguments_raw`,
//! and insertion-ordered `Reasoning.extra` bytes survive byte-for-byte across
//! replays. The driver never emits `previous_response_id`: every turn replays
//! the full append-only history.
//!
//! Endpoint resolution reuses `rworker-wire`'s bili rewrite and routes loopback
//! endpoints through the caller-supplied `.no_proxy()` client.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fmt;
use std::io;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use eventsource_stream::{Event as SseEvent, EventStreamError, Eventsource};
use futures::future::BoxFuture;
use futures::stream::{BoxStream, StreamExt};
use futures::FutureExt;
use indexmap::IndexMap;
use reqwest::header::{HeaderValue, ACCEPT, AUTHORIZATION, CONTENT_TYPE};
use rworker_wire::{
    is_loopback_url, resolve_responses_endpoint, AssistantItem, NormalizedUsage,
    ReasoningSummaryPart, ToolCallOutput, TurnEntry, UserContentPart,
};
use serde::de::DeserializeOwned;
use serde::ser::{SerializeMap, SerializeSeq, Serializer};
use serde::Serialize;
use serde_json::value::RawValue;
use serde_json::{Error as JsonError, Value};
use tokio_util::sync::CancellationToken;

mod anthropic_messages;
mod chat_completions;

pub use anthropic_messages::{
    AnthropicMessagesClientConfig, AnthropicMessagesDriver, ANTHROPIC_API_VERSION,
    DEFAULT_ANTHROPIC_MAX_TOKENS,
};
pub use chat_completions::{ChatCompletionsClientConfig, ChatCompletionsDriver};

const SSE_INCLUDE: &str = "reasoning.encrypted_content";
const DEFAULT_BACKOFF_BASE_MS: u64 = 200;
const MAX_BACKOFF_MS: u64 = 5_000;
const MAX_RETRY_AFTER_MS: u64 = 60_000;
/// Backoff schedule (`3s -> 8s -> 12s`) for gateway/circuit-open (502/503) and
/// retryable transport reset errors (`ECONNRESET`, premature close, etc.).
/// Cumulative delay across retries 1 and 2 is at least 11s, reliably crossing
/// bili's `+10s` circuit-breaker probe window.
const GATEWAY_BACKOFF_SCHEDULE_MS: [u64; 3] = [3_000, 8_000, 12_000];
/// Upper bound of positive jitter (`+0%..+15%`) applied to gateway/transport
/// backoff so retries spread out without undercutting the `+10s` probe window.
const GATEWAY_JITTER_PERCENT: u64 = 15;

static JITTER_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Configuration for the Responses driver.
#[derive(Clone)]
pub struct ResponsesClientConfig {
    pub upstream_base_url: String,
    pub bili_proxy_url: Option<String>,
    pub api_key: Option<String>,
    pub max_retries: u32,
    pub connect_timeout_ms: u64,
}

impl fmt::Debug for ResponsesClientConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResponsesClientConfig")
            .field("upstream_base_url", &self.upstream_base_url)
            .field("bili_proxy_url", &self.bili_proxy_url)
            .field(
                "api_key",
                &self.api_key.as_ref().map(|_| "[REDACTED]".to_string()),
            )
            .field("max_retries", &self.max_retries)
            .field("connect_timeout_ms", &self.connect_timeout_ms)
            .finish()
    }
}

/// One logical model turn to stream from `/v1/responses`.
#[derive(Debug, Clone)]
pub struct LlmRequest {
    pub session_id: String,
    pub model: String,
    pub instructions: String,
    pub history: Vec<TurnEntry>,
    pub tools_raw: Box<RawValue>,
    pub reasoning_effort: Option<String>,
    /// Explicit Anthropic thinking budget (used only by the Messages driver).
    pub thinking_budget: Option<u32>,
}

/// Incremental events emitted while consuming a Responses SSE stream.
#[derive(Debug, Clone)]
pub enum LlmStreamEvent {
    ResponseCreated { response_id: String },
    TextDelta { item_id: String, delta: String },
    ReasoningDelta { item_id: String, delta: String },
    FunctionCallAdded { item_id: String, call_id: String, name: String },
    FunctionCallArgsDelta { item_id: String, call_id: String, delta: String },
    ItemDone(AssistantItem),
    Completed { response_id: String, usage: NormalizedUsage },
}

/// Driver error surface.
#[derive(Debug, thiserror::Error)]
pub enum LlmError {
    #[error("HTTP status {status}: {message}")]
    HttpStatus {
        status: u16,
        code: Option<String>,
        message: String,
        retryable: bool,
        retry_after_ms: Option<u64>,
    },
    #[error("stream error: {0}")]
    Stream(String),
    #[error("API error: {message}")]
    ApiError {
        code: Option<String>,
        message: String,
        retryable: bool,
    },
    #[error("transport error: {0}")]
    Transport(#[from] reqwest::Error),
    #[error("request canceled")]
    Canceled,
    #[error("configuration error: {0}")]
    Config(String),
}

/// Transport-agnostic driver interface consumed by session actors.
pub trait LlmDriver: Send + Sync {
    fn stream_response(
        &self,
        req: LlmRequest,
        c: CancellationToken,
    ) -> BoxFuture<'_, Result<BoxStream<'static, Result<LlmStreamEvent, LlmError>>, LlmError>>;
}

/// OpenAI Responses driver holding a loopback (`.no_proxy()`) client and an
/// external client plus its endpoint configuration.
pub struct ResponsesDriver {
    lo: reqwest::Client,
    ext: reqwest::Client,
    cfg: ResponsesClientConfig,
}

impl ResponsesDriver {
    pub fn new(lo: reqwest::Client, ext: reqwest::Client, cfg: ResponsesClientConfig) -> Self {
        Self { lo, ext, cfg }
    }

    /// Serializes the `/v1/responses` request body with zero key reordering.
    ///
    /// Top-level order: `model, instructions, input, tools, store, stream,
    /// include, prompt_cache_key[, reasoning]`. `previous_response_id` is never
    /// present; all history is replayed inline.
    pub fn build_request_body(req: &LlmRequest) -> Result<Vec<u8>, JsonError> {
        serde_json::to_vec(&RequestBody { req })
    }

    fn resolve_endpoint(&self) -> Result<String, LlmError> {
        let bili = self
            .cfg
            .bili_proxy_url
            .as_deref()
            .map(str::trim)
            .filter(|raw| {
                !raw.is_empty()
                    && !raw.eq_ignore_ascii_case("off")
                    && !raw.eq_ignore_ascii_case("false")
            });
        resolve_responses_endpoint(&self.cfg.upstream_base_url, bili)
            .map_err(|e| LlmError::Config(e.to_string()))
    }
}

impl LlmDriver for ResponsesDriver {
    fn stream_response(
        &self,
        req: LlmRequest,
        c: CancellationToken,
    ) -> BoxFuture<'_, Result<BoxStream<'static, Result<LlmStreamEvent, LlmError>>, LlmError>>
    {
        async move {
            if c.is_cancelled() {
                return Err(LlmError::Canceled);
            }

            let endpoint = self.resolve_endpoint()?;
            let body = Self::build_request_body(&req).map_err(|e| {
                LlmError::Stream(format!("failed to serialize Responses request body: {e}"))
            })?;

            let session_header = HeaderValue::from_str(&req.session_id).map_err(|e| {
                LlmError::Config(format!("invalid x-session-id header value: {e}"))
            })?;
            let auth_header = match self.cfg.api_key.as_deref().map(str::trim) {
                Some(key) if !key.is_empty() => {
                    let value = HeaderValue::from_str(&format!("Bearer {key}")).map_err(|e| {
                        LlmError::Config(format!("invalid Authorization header value: {e}"))
                    })?;
                    Some(value)
                }
                _ => None,
            };
            let client = if is_loopback_url(&endpoint) {
                &self.lo
            } else {
                &self.ext
            };

            let response = send_with_retries(
                "responses",
                self.cfg.max_retries,
                &c,
                |_| false,
                || {
                    let mut builder = client
                        .post(&endpoint)
                        .header(CONTENT_TYPE, "application/json")
                        .header(ACCEPT, "text/event-stream")
                        .header("x-session-id", session_header.clone())
                        .body(body.clone());
                    if let Some(auth) = &auth_header {
                        builder = builder.header(AUTHORIZATION, auth.clone());
                    }
                    builder
                },
            )
            .await?;

            let events = sse_event_stream(response, c.clone());
            let state = SseStreamState {
                events,
                cancel: c.clone(),
                response_id: None,
                call_ids: HashMap::new(),
                pending_events: VecDeque::new(),
                finalized_item_ids: HashSet::new(),
                fallback_items: IndexMap::new(),
                completed: false,
                terminated: false,
                cancel_reported: false,
            };
            Ok(build_event_stream(state))
        }
        .boxed()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RetryBackoffKind {
    Default,
    GatewayOrTransport,
}

fn gateway_base_delay_ms(attempt: u32) -> u64 {
    let idx = attempt.saturating_sub(1) as usize;
    GATEWAY_BACKOFF_SCHEDULE_MS
        .get(idx)
        .copied()
        .unwrap_or(GATEWAY_BACKOFF_SCHEDULE_MS[GATEWAY_BACKOFF_SCHEDULE_MS.len() - 1])
}

fn next_jitter_u64() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let seq = JITTER_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut z = nanos
        ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (std::process::id() as u64).rotate_left(17);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn apply_positive_jitter(base_ms: u64, jitter_percent: u64, sample: u64) -> u64 {
    let max_jitter = base_ms.saturating_mul(jitter_percent) / 100;
    if max_jitter == 0 {
        return base_ms;
    }
    base_ms.saturating_add(sample % (max_jitter.saturating_add(1)))
}

fn is_retryable_io_error_kind(kind: io::ErrorKind) -> bool {
    matches!(
        kind,
        io::ErrorKind::ConnectionReset
            | io::ErrorKind::ConnectionAborted
            | io::ErrorKind::ConnectionRefused
            | io::ErrorKind::BrokenPipe
            | io::ErrorKind::UnexpectedEof
            | io::ErrorKind::TimedOut
            | io::ErrorKind::NotConnected
    )
}

pub(crate) fn is_retryable_transport_error(err: &reqwest::Error) -> bool {
    if err.is_builder() || err.is_redirect() {
        return false;
    }
    if err.is_connect() || err.is_timeout() {
        return true;
    }
    let mut source: Option<&(dyn std::error::Error + 'static)> = Some(err);
    while let Some(current) = source {
        if let Some(io_err) = current.downcast_ref::<io::Error>() {
            if is_retryable_io_error_kind(io_err.kind()) {
                return true;
            }
        }
        let lower = current.to_string().to_ascii_lowercase();
        if lower.contains("connection reset")
            || lower.contains("connection closed before message completed")
            || lower.contains("connection closed")
            || lower.contains("broken pipe")
            || lower.contains("unexpected eof")
            || lower.contains("early eof")
            || lower.contains("econnreset")
            || lower.contains("channel closed")
            || lower.contains("incomplete message")
            || lower.contains("http2 error")
        {
            return true;
        }
        source = current.source();
    }
    false
}

pub(crate) async fn send_with_retries<F>(
    protocol: &'static str,
    max_retries: u32,
    cancel: &CancellationToken,
    is_extra_retryable_status: fn(u16) -> bool,
    mut build_request: F,
) -> Result<reqwest::Response, LlmError>
where
    F: FnMut() -> reqwest::RequestBuilder,
{
    let total_attempts = max_retries.saturating_add(1).max(1);
    let mut attempt: u32 = 1;
    loop {
        if cancel.is_cancelled() {
            return Err(LlmError::Canceled);
        }

        let response = match tokio::select! {
            _ = cancel.cancelled() => return Err(LlmError::Canceled),
            res = build_request().send() => res,
        } {
            Ok(resp) => resp,
            Err(err) => {
                if is_retryable_transport_error(&err) && attempt < total_attempts {
                    let delay_ms =
                        backoff_delay_ms_for(attempt, RetryBackoffKind::GatewayOrTransport, None);
                    tracing::warn!(
                        target: "rworker_llm",
                        protocol,
                        attempt,
                        total_attempts,
                        delay_ms,
                        error = %err,
                        "retrying LLM request after retryable transport error"
                    );
                    let sleep = tokio::time::sleep(Duration::from_millis(delay_ms));
                    tokio::select! {
                        _ = cancel.cancelled() => return Err(LlmError::Canceled),
                        _ = sleep => {}
                    }
                    attempt += 1;
                    continue;
                }
                return Err(LlmError::Transport(err));
            }
        };

        let status = response.status();
        if status.is_success() {
            return Ok(response);
        }

        let retry_after_ms = parse_retry_after_ms(response.headers());
        let body_bytes = match tokio::select! {
            _ = cancel.cancelled() => return Err(LlmError::Canceled),
            res = response.bytes() => res,
        } {
            Ok(bytes) => bytes,
            Err(err) => {
                if is_retryable_transport_error(&err) && attempt < total_attempts {
                    let delay_ms = backoff_delay_ms_for(
                        attempt,
                        RetryBackoffKind::GatewayOrTransport,
                        retry_after_ms,
                    );
                    tracing::warn!(
                        target: "rworker_llm",
                        protocol,
                        status = status.as_u16(),
                        attempt,
                        total_attempts,
                        delay_ms,
                        error = %err,
                        "retrying LLM request after transport error while reading error body"
                    );
                    let sleep = tokio::time::sleep(Duration::from_millis(delay_ms));
                    tokio::select! {
                        _ = cancel.cancelled() => return Err(LlmError::Canceled),
                        _ = sleep => {}
                    }
                    attempt += 1;
                    continue;
                }
                return Err(LlmError::Transport(err));
            }
        };

        let code_u16 = status.as_u16();
        let body_text = String::from_utf8_lossy(&body_bytes);
        let (code, message) = parse_error_body(&body_text, code_u16);
        let retryable =
            code_u16 == 429 || status.is_server_error() || is_extra_retryable_status(code_u16);

        if retryable && attempt < total_attempts {
            let backoff_kind = if matches!(code_u16, 502 | 503) {
                RetryBackoffKind::GatewayOrTransport
            } else {
                RetryBackoffKind::Default
            };
            let delay_ms = backoff_delay_ms_for(attempt, backoff_kind, retry_after_ms);
            tracing::warn!(
                target: "rworker_llm",
                protocol,
                status = code_u16,
                attempt,
                total_attempts,
                delay_ms,
                "retrying LLM request after retryable HTTP status"
            );
            let sleep = tokio::time::sleep(Duration::from_millis(delay_ms));
            tokio::select! {
                _ = cancel.cancelled() => return Err(LlmError::Canceled),
                _ = sleep => {}
            }
            attempt += 1;
            continue;
        }

        return Err(LlmError::HttpStatus {
            status: code_u16,
            code,
            message,
            retryable,
            retry_after_ms,
        });
    }
}

fn parse_retry_after_ms(headers: &reqwest::header::HeaderMap) -> Option<u64> {
    if let Some(value) = headers.get("retry-after-ms") {
        if let Ok(text) = value.to_str() {
            let trimmed = text.trim();
            if let Ok(ms) = trimmed.parse::<u64>() {
                return Some(ms);
            }
            if let Ok(secs) = trimmed.parse::<f64>() {
                if secs.is_finite() && secs >= 0.0 {
                    return Some(secs.ceil() as u64);
                }
            }
        }
    }
    if let Some(value) = headers.get("retry-after") {
        if let Ok(text) = value.to_str() {
            let trimmed = text.trim();
            if let Ok(secs) = trimmed.parse::<u64>() {
                return Some(secs.saturating_mul(1000));
            }
            if let Ok(secs) = trimmed.parse::<f64>() {
                if secs.is_finite() && secs >= 0.0 {
                    return Some((secs * 1000.0).ceil() as u64);
                }
            }
        }
    }
    None
}

pub(crate) fn backoff_delay_ms_for(
    attempt: u32,
    kind: RetryBackoffKind,
    retry_after_ms: Option<u64>,
) -> u64 {
    if let Some(hint) = retry_after_ms {
        return hint.min(MAX_RETRY_AFTER_MS);
    }
    match kind {
        RetryBackoffKind::Default => {
            let exponent = attempt.saturating_sub(1).min(10);
            DEFAULT_BACKOFF_BASE_MS
                .saturating_mul(1u64 << exponent)
                .min(MAX_BACKOFF_MS)
        }
        RetryBackoffKind::GatewayOrTransport => {
            let base = gateway_base_delay_ms(attempt);
            apply_positive_jitter(base, GATEWAY_JITTER_PERCENT, next_jitter_u64())
        }
    }
}

#[cfg(test)]
fn backoff_delay_ms(attempt: u32, retry_after_ms: Option<u64>) -> u64 {
    backoff_delay_ms_for(attempt, RetryBackoffKind::Default, retry_after_ms)
}

fn parse_error_body(body: &str, status: u16) -> (Option<String>, String) {
    let trimmed = body.trim();
    let fallback_message = || {
        if trimmed.is_empty() {
            format!("HTTP {status}")
        } else {
            let mut msg = trimmed.chars().take(2048).collect::<String>();
            if trimmed.chars().count() > 2048 {
                msg.push_str("...");
            }
            msg
        }
    };

    if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
        let err_obj = value
            .get("error")
            .filter(|v| v.is_object())
            .unwrap_or(&value);
        let code = err_obj
            .get("code")
            .and_then(Value::as_str)
            .map(str::to_string)
            .or_else(|| err_obj.get("code").and_then(Value::as_u64).map(|n| n.to_string()))
            .or_else(|| value.get("code").and_then(Value::as_str).map(str::to_string))
            .or_else(|| err_obj.get("type").and_then(Value::as_str).map(str::to_string));
        let message = err_obj
            .get("message")
            .and_then(Value::as_str)
            .or_else(|| value.get("message").and_then(Value::as_str))
            .map(str::to_string)
            .unwrap_or_else(fallback_message);
        return (code, message);
    }
    (None, fallback_message())
}

fn sse_event_stream(
    response: reqwest::Response,
    _cancel: CancellationToken,
) -> BoxStream<'static, Result<SseEvent, LlmError>> {
    let raw = response.bytes_stream().eventsource();
    raw.map(|item| match item {
        Ok(event) => Ok(event),
        Err(EventStreamError::Transport(err)) => Err(LlmError::Transport(err)),
        Err(EventStreamError::Utf8(err)) => {
            Err(LlmError::Stream(format!("SSE UTF-8 decoding failed: {err}")))
        }
        Err(EventStreamError::Parser(err)) => {
            Err(LlmError::Stream(format!("SSE framing parser failed: {err}")))
        }
    })
    .boxed()
}

struct SseStreamState {
    events: BoxStream<'static, Result<SseEvent, LlmError>>,
    cancel: CancellationToken,
    response_id: Option<String>,
    call_ids: HashMap<String, String>,
    pending_events: VecDeque<LlmStreamEvent>,
    finalized_item_ids: HashSet<String>,
    fallback_items: IndexMap<String, FallbackItem>,
    completed: bool,
    terminated: bool,
    cancel_reported: bool,
}

/// Accumulates streamed item content so `response.completed` can synthesize
/// authoritative `ItemDone` events when `response.output` is absent.
enum FallbackItem {
    Message {
        text: String,
    },
    Reasoning {
        summary_parts: BTreeMap<u64, String>,
        reasoning_text: String,
    },
    FunctionCall {
        call_id: String,
        name: String,
        arguments: String,
    },
}

impl FallbackItem {
    fn into_assistant_item(self, id: String) -> Option<AssistantItem> {
        match self {
            FallbackItem::Message { text } => Some(AssistantItem::Message {
                id,
                text,
                status: None,
            }),
            FallbackItem::Reasoning {
                summary_parts,
                reasoning_text,
            } => {
                let mut summary: Vec<ReasoningSummaryPart> = summary_parts
                    .into_iter()
                    .map(|(_, text)| ReasoningSummaryPart {
                        kind: "summary_text".to_string(),
                        text,
                    })
                    .collect();
                if summary.is_empty() && !reasoning_text.is_empty() {
                    summary.push(ReasoningSummaryPart {
                        kind: "summary_text".to_string(),
                        text: reasoning_text,
                    });
                }
                Some(AssistantItem::Reasoning {
                    id,
                    encrypted_content: None,
                    summary,
                    status: None,
                    extra: IndexMap::new(),
                })
            }
            FallbackItem::FunctionCall {
                call_id,
                name,
                arguments,
            } => {
                let encoded = serde_json::to_string(&arguments).unwrap_or_else(|_| "\"\"".to_string());
                let arguments_raw = RawValue::from_string(encoded).ok()?;
                Some(AssistantItem::FunctionCall {
                    id,
                    call_id,
                    name,
                    arguments_raw,
                })
            }
        }
    }
}

fn build_event_stream(
    state: SseStreamState,
) -> BoxStream<'static, Result<LlmStreamEvent, LlmError>> {
    futures::stream::unfold(state, |mut state| async move {
        loop {
            if !state.cancel_reported && state.cancel.is_cancelled() {
                state.cancel_reported = true;
                state.terminated = true;
                state.pending_events.clear();
                return Some((Err(LlmError::Canceled), state));
            }
            if let Some(event) = state.pending_events.pop_front() {
                return Some((Ok(event), state));
            }
            if state.terminated {
                return None;
            }
            let cancel = state.cancel.clone();
            let next = tokio::select! {
                biased;
                _ = cancel.cancelled() => {
                    state.cancel_reported = true;
                    state.terminated = true;
                    state.pending_events.clear();
                    return Some((Err(LlmError::Canceled), state));
                }
                ev = state.events.next() => ev,
            };
            match next {
                None => {
                    state.terminated = true;
                    if !state.completed {
                        return Some((
                            Err(LlmError::Stream(
                                "SSE stream ended before response.completed".to_string(),
                            )),
                            state,
                        ));
                    }
                    return None;
                }
                Some(Err(err)) => {
                    state.terminated = true;
                    return Some((Err(err), state));
                }
                Some(Ok(sse)) => match handle_sse_event(&mut state, sse) {
                    Ok(Some(event)) => return Some((Ok(event), state)),
                    Ok(None) => continue,
                    Err(err) => {
                        state.terminated = true;
                        return Some((Err(err), state));
                    }
                },
            }
        }
    })
    .boxed()
}

fn handle_sse_event(
    state: &mut SseStreamState,
    sse: SseEvent,
) -> Result<Option<LlmStreamEvent>, LlmError> {
    let data = sse.data.trim();
    if data.is_empty() || data == "[DONE]" {
        return Ok(None);
    }
    let value: Value = match serde_json::from_str(data) {
        Ok(v) => v,
        Err(err) => {
            if sse.event == "ping" {
                tracing::trace!(target: "rworker_llm", "ignoring ping SSE event");
                return Ok(None);
            }
            return Err(LlmError::Stream(format!(
                "invalid Responses SSE JSON payload: {err}"
            )));
        }
    };
    let event_type = value
        .get("type")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| {
            if !sse.event.is_empty() && sse.event != "message" {
                Some(sse.event.clone())
            } else {
                None
            }
        });
    let Some(event_type) = event_type else {
        tracing::trace!(target: "rworker_llm", event = %sse.event, "ignoring untyped SSE event");
        return Ok(None);
    };

    match event_type.as_str() {
        "response.created" => {
            let response_id = response_id_from(&value).unwrap_or_default();
            state.response_id = Some(response_id.clone());
            Ok(Some(LlmStreamEvent::ResponseCreated { response_id }))
        }
        "response.output_item.added" => {
            let Some(item) = value.get("item") else {
                return Err(LlmError::Stream(
                    "response.output_item.added missing item".to_string(),
                ));
            };
            let item_type = item
                .get("type")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    LlmError::Stream("response.output_item.added item missing type".to_string())
                })?;
            if item_type != "function_call" {
                tracing::trace!(
                    target: "rworker_llm",
                    item_type,
                    "ignoring non-function_call item added"
                );
                return Ok(None);
            }
            let item_id = item_id_from(&value, item, "response.output_item.added")?;
            let call_id = required_str(item, "call_id", "response.output_item.added item")?;
            let name = required_str(item, "name", "response.output_item.added item")?;
            state.call_ids.insert(item_id.clone(), call_id.clone());
            match state.fallback_items.get_mut(&item_id) {
                Some(FallbackItem::FunctionCall {
                    call_id: stored_call_id,
                    name: stored_name,
                    ..
                }) => {
                    *stored_call_id = call_id.clone();
                    *stored_name = name.clone();
                }
                _ => {
                    state.fallback_items.insert(
                        item_id.clone(),
                        FallbackItem::FunctionCall {
                            call_id: call_id.clone(),
                            name: name.clone(),
                            arguments: String::new(),
                        },
                    );
                }
            }
            Ok(Some(LlmStreamEvent::FunctionCallAdded {
                item_id,
                call_id,
                name,
            }))
        }
        "response.output_text.delta" => {
            let item_id = item_id_from_top(&value, "response.output_text.delta")?;
            let delta = required_str(&value, "delta", "response.output_text.delta")?;
            let slot = state
                .fallback_items
                .entry(item_id.clone())
                .or_insert_with(|| FallbackItem::Message {
                    text: String::new(),
                });
            if let FallbackItem::Message { text } = slot {
                text.push_str(&delta);
            }
            Ok(Some(LlmStreamEvent::TextDelta { item_id, delta }))
        }
        "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => {
            let item_id = item_id_from_top(&value, &event_type)?;
            let delta = required_str(&value, "delta", &event_type)?;
            let is_summary = event_type == "response.reasoning_summary_text.delta";
            let summary_index = value
                .get("summary_index")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let slot = state
                .fallback_items
                .entry(item_id.clone())
                .or_insert_with(|| FallbackItem::Reasoning {
                    summary_parts: BTreeMap::new(),
                    reasoning_text: String::new(),
                });
            if let FallbackItem::Reasoning {
                summary_parts,
                reasoning_text,
            } = slot
            {
                if is_summary {
                    summary_parts
                        .entry(summary_index)
                        .or_default()
                        .push_str(&delta);
                } else {
                    reasoning_text.push_str(&delta);
                }
            }
            Ok(Some(LlmStreamEvent::ReasoningDelta { item_id, delta }))
        }
        "response.function_call_arguments.delta" => {
            let item_id = item_id_from_top(&value, &event_type)?;
            let delta = required_str(&value, "delta", &event_type)?;
            let call_id = value
                .get("call_id")
                .and_then(Value::as_str)
                .map(str::to_string)
                .or_else(|| state.call_ids.get(&item_id).cloned())
                .unwrap_or_default();
            let slot = state
                .fallback_items
                .entry(item_id.clone())
                .or_insert_with(|| FallbackItem::FunctionCall {
                    call_id: call_id.clone(),
                    name: String::new(),
                    arguments: String::new(),
                });
            if let FallbackItem::FunctionCall {
                call_id: stored_call_id,
                arguments,
                ..
            } = slot
            {
                if stored_call_id.is_empty() && !call_id.is_empty() {
                    *stored_call_id = call_id.clone();
                }
                arguments.push_str(&delta);
            }
            Ok(Some(LlmStreamEvent::FunctionCallArgsDelta {
                item_id,
                call_id,
                delta,
            }))
        }
        "response.output_text.done" => {
            if let (Some(item_id), Some(text)) = (
                optional_item_id_from_top(&value),
                value.get("text").and_then(Value::as_str),
            ) {
                match state.fallback_items.get_mut(&item_id) {
                    Some(FallbackItem::Message { text: stored }) => {
                        *stored = text.to_string();
                    }
                    _ => {
                        state.fallback_items.insert(
                            item_id,
                            FallbackItem::Message {
                                text: text.to_string(),
                            },
                        );
                    }
                }
            }
            tracing::trace!(target: "rworker_llm", event = event_type, "consuming SSE done event");
            Ok(None)
        }
        "response.reasoning_summary_text.done" => {
            if let (Some(item_id), Some(text)) = (
                optional_item_id_from_top(&value),
                value.get("text").and_then(Value::as_str),
            ) {
                let summary_index = value
                    .get("summary_index")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                set_reasoning_summary_part(state, item_id, summary_index, text);
            }
            tracing::trace!(target: "rworker_llm", event = event_type, "consuming SSE done event");
            Ok(None)
        }
        "response.reasoning_summary_part.done" => {
            if let Some(item_id) = optional_item_id_from_top(&value) {
                let part = value.get("part");
                let text = part
                    .and_then(|p| p.get("text"))
                    .and_then(Value::as_str)
                    .or_else(|| value.get("text").and_then(Value::as_str));
                if let Some(text) = text {
                    let summary_index = value
                        .get("summary_index")
                        .and_then(Value::as_u64)
                        .or_else(|| {
                            part.and_then(|p| p.get("index"))
                                .and_then(Value::as_u64)
                        })
                        .unwrap_or(0);
                    set_reasoning_summary_part(state, item_id, summary_index, text);
                }
            }
            tracing::trace!(target: "rworker_llm", event = event_type, "consuming SSE done event");
            Ok(None)
        }
        "response.function_call_arguments.done" => {
            if let Some(item_id) = optional_item_id_from_top(&value) {
                let arguments = value
                    .get("arguments")
                    .and_then(Value::as_str)
                    .map(str::to_string);
                let event_call_id = value
                    .get("call_id")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .or_else(|| state.call_ids.get(&item_id).cloned());
                match state.fallback_items.get_mut(&item_id) {
                    Some(FallbackItem::FunctionCall {
                        call_id: stored_call_id,
                        arguments: stored_arguments,
                        ..
                    }) => {
                        if let Some(arguments) = arguments {
                            *stored_arguments = arguments;
                        }
                        if stored_call_id.is_empty() {
                            if let Some(call_id) = event_call_id {
                                *stored_call_id = call_id;
                            }
                        }
                    }
                    _ => {
                        if let Some(arguments) = arguments {
                            state.fallback_items.insert(
                                item_id,
                                FallbackItem::FunctionCall {
                                    call_id: event_call_id.unwrap_or_default(),
                                    name: value
                                        .get("name")
                                        .and_then(Value::as_str)
                                        .unwrap_or_default()
                                        .to_string(),
                                    arguments,
                                },
                            );
                        }
                    }
                }
            }
            tracing::trace!(target: "rworker_llm", event = event_type, "consuming SSE done event");
            Ok(None)
        }
        "response.output_item.done" => {
            let event_map: IndexMap<String, Box<RawValue>> = serde_json::from_str(data)
                .map_err(|e| LlmError::Stream(format!("invalid output_item.done event: {e}")))?;
            let fallback_id = event_map
                .get("item_id")
                .and_then(|raw| serde_json::from_str::<String>(raw.get()).ok());
            let Some(item_raw) = event_map.get("item") else {
                return Err(LlmError::Stream(
                    "response.output_item.done missing item".to_string(),
                ));
            };
            match parse_output_item(item_raw.as_ref(), fallback_id.as_deref())? {
                Some(item) => {
                    let item_id = assistant_item_id(&item).to_string();
                    state.finalized_item_ids.insert(item_id.clone());
                    state.fallback_items.shift_remove(&item_id);
                    Ok(Some(LlmStreamEvent::ItemDone(item)))
                }
                None => {
                    if let Some(item_id) = fallback_id
                        .or_else(|| output_item_id_from_raw(item_raw.as_ref()))
                    {
                        state.finalized_item_ids.insert(item_id.clone());
                        state.fallback_items.shift_remove(&item_id);
                    }
                    tracing::trace!(
                        target: "rworker_llm",
                        "ignoring unsupported output_item.done item type"
                    );
                    Ok(None)
                }
            }
        }
        "response.completed" => {
            let response_id = response_id_from(&value)
                .filter(|id| !id.is_empty())
                .or_else(|| state.response_id.clone())
                .unwrap_or_default();
            if !response_id.is_empty() {
                state.response_id = Some(response_id.clone());
            }
            let usage = parse_usage(&value);
            finalize_completed_items(state, data)?;
            state.pending_events.push_back(LlmStreamEvent::Completed {
                response_id,
                usage,
            });
            state.completed = true;
            state.terminated = true;
            Ok(None)
        }
        "response.failed" => {
            let (code, message, retryable) = extract_api_error(&value);
            state.terminated = true;
            Err(LlmError::ApiError {
                code,
                message,
                retryable,
            })
        }
        "response.incomplete" => {
            let reason = value
                .pointer("/response/incomplete_details/reason")
                .and_then(Value::as_str)
                .or_else(|| {
                    value
                        .pointer("/incomplete_details/reason")
                        .and_then(Value::as_str)
                })
                .map(str::to_string);
            state.terminated = true;
            Err(LlmError::ApiError {
                code: Some("incomplete".to_string()),
                message: match reason {
                    Some(reason) => format!("response incomplete: {reason}"),
                    None => "response incomplete".to_string(),
                },
                retryable: false,
            })
        }
        "error" => {
            let (code, message, retryable) = extract_api_error(&value);
            state.terminated = true;
            Err(LlmError::ApiError {
                code,
                message,
                retryable,
            })
        }
        other => {
            tracing::trace!(target: "rworker_llm", event = other, "ignoring unknown Responses SSE event");
            Ok(None)
        }
    }
}

fn optional_item_id_from_top(value: &Value) -> Option<String> {
    value
        .get("item_id")
        .and_then(Value::as_str)
        .or_else(|| {
            value
                .get("item")
                .and_then(|item| item.get("id"))
                .and_then(Value::as_str)
        })
        .map(str::to_string)
}

fn set_reasoning_summary_part(
    state: &mut SseStreamState,
    item_id: String,
    summary_index: u64,
    text: &str,
) {
    let slot = state
        .fallback_items
        .entry(item_id)
        .or_insert_with(|| FallbackItem::Reasoning {
            summary_parts: BTreeMap::new(),
            reasoning_text: String::new(),
        });
    if let FallbackItem::Reasoning { summary_parts, .. } = slot {
        summary_parts.insert(summary_index, text.to_string());
    }
}

fn assistant_item_id(item: &AssistantItem) -> &str {
    match item {
        AssistantItem::Reasoning { id, .. }
        | AssistantItem::Message { id, .. }
        | AssistantItem::FunctionCall { id, .. } => id,
    }
}

fn output_item_id_from_raw(item_raw: &RawValue) -> Option<String> {
    serde_json::from_str::<Value>(item_raw.get())
        .ok()
        .and_then(|value| value.get("id").and_then(Value::as_str).map(str::to_string))
}

fn finalize_completed_items(state: &mut SseStreamState, data: &str) -> Result<(), LlmError> {
    let Some(raw_items) = raw_response_output_items(data)? else {
        append_fallback_items(state);
        return Ok(());
    };
    for item_raw in raw_items {
        let Some(item) = parse_output_item(item_raw.as_ref(), None)? else {
            continue;
        };
        let item_id = assistant_item_id(&item).to_string();
        if state.finalized_item_ids.insert(item_id.clone()) {
            state.fallback_items.shift_remove(&item_id);
            state.pending_events.push_back(LlmStreamEvent::ItemDone(item));
        }
    }
    Ok(())
}

fn raw_response_output_items(data: &str) -> Result<Option<Vec<Box<RawValue>>>, LlmError> {
    let event_map: IndexMap<String, Box<RawValue>> = serde_json::from_str(data).map_err(|e| {
        LlmError::Stream(format!(
            "response.completed event is not a raw JSON object map: {e}"
        ))
    })?;
    let Some(response_raw) = event_map.get("response") else {
        return Ok(None);
    };
    if response_raw.get().trim() == "null" {
        return Ok(None);
    }
    let response_map: IndexMap<String, Box<RawValue>> =
        serde_json::from_str(response_raw.get()).map_err(|e| {
            LlmError::Stream(format!(
                "response.completed response is not a raw JSON object map: {e}"
            ))
        })?;
    let Some(output_raw) = response_map.get("output") else {
        return Ok(None);
    };
    if output_raw.get().trim() == "null" {
        return Ok(None);
    }
    let items: Vec<Box<RawValue>> = serde_json::from_str(output_raw.get()).map_err(|e| {
        LlmError::Stream(format!(
            "response.completed response.output is not a raw JSON array: {e}"
        ))
    })?;
    Ok(Some(items))
}

fn append_fallback_items(state: &mut SseStreamState) {
    let entries: Vec<(String, FallbackItem)> = state.fallback_items.drain(..).collect();
    for (item_id, fallback) in entries {
        if state.finalized_item_ids.contains(&item_id) {
            continue;
        }
        let Some(item) = fallback.into_assistant_item(item_id.clone()) else {
            continue;
        };
        state.finalized_item_ids.insert(item_id);
        state.pending_events.push_back(LlmStreamEvent::ItemDone(item));
    }
}

fn response_id_from(value: &Value) -> Option<String> {
    value
        .get("response")
        .and_then(|response| response.get("id"))
        .and_then(Value::as_str)
        .or_else(|| value.get("response_id").and_then(Value::as_str))
        .map(str::to_string)
}

fn item_id_from_top(value: &Value, event: &str) -> Result<String, LlmError> {
    value
        .get("item_id")
        .and_then(Value::as_str)
        .or_else(|| {
            value
                .get("item")
                .and_then(|item| item.get("id"))
                .and_then(Value::as_str)
        })
        .map(str::to_string)
        .ok_or_else(|| LlmError::Stream(format!("{event} missing item_id")))
}

fn item_id_from(value: &Value, item: &Value, event: &str) -> Result<String, LlmError> {
    item.get("id")
        .and_then(Value::as_str)
        .or_else(|| value.get("item_id").and_then(Value::as_str))
        .map(str::to_string)
        .ok_or_else(|| LlmError::Stream(format!("{event} missing item id")))
}

fn required_str(value: &Value, key: &str, context: &str) -> Result<String, LlmError> {
    value
        .get(key)
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| LlmError::Stream(format!("{context} missing string field {key}")))
}

fn parse_usage(value: &Value) -> NormalizedUsage {
    let usage = value
        .get("response")
        .and_then(|response| response.get("usage"))
        .or_else(|| value.get("usage"));
    let Some(usage) = usage else {
        return NormalizedUsage::default();
    };
    let input_tokens = u64_field(usage, "input_tokens");
    let cached_input_tokens = usage
        .get("input_tokens_details")
        .and_then(|d| d.get("cached_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let output_tokens = u64_field(usage, "output_tokens");
    let reasoning_tokens = usage
        .get("output_tokens_details")
        .and_then(|d| d.get("reasoning_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let context_window_max_tokens = usage
        .get("context_window_max_tokens")
        .and_then(Value::as_u64);
    NormalizedUsage {
        input_tokens,
        cached_input_tokens,
        output_tokens,
        reasoning_tokens,
        total_context_tokens: input_tokens,
        context_window_max_tokens,
    }
}

fn u64_field(value: &Value, key: &str) -> u64 {
    value.get(key).and_then(Value::as_u64).unwrap_or(0)
}

fn extract_api_error(value: &Value) -> (Option<String>, String, bool) {
    let error_obj = value
        .pointer("/response/error")
        .filter(|v| v.is_object())
        .or_else(|| value.get("error").filter(|v| v.is_object()))
        .unwrap_or(value);

    let code = error_obj
        .get("code")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| error_obj.get("code").and_then(Value::as_u64).map(|n| n.to_string()))
        .or_else(|| value.get("code").and_then(Value::as_str).map(str::to_string))
        .or_else(|| error_obj.get("type").and_then(Value::as_str).map(str::to_string));

    let message = error_obj
        .get("message")
        .and_then(Value::as_str)
        .or_else(|| value.get("message").and_then(Value::as_str))
        .map(str::to_string)
        .unwrap_or_else(|| match code.as_deref() {
            Some(code) => format!("Responses API error ({code})"),
            None => "Responses API error".to_string(),
        });

    let retryable = error_obj
        .get("retryable")
        .and_then(Value::as_bool)
        .or_else(|| value.get("retryable").and_then(Value::as_bool))
        .unwrap_or(false);

    (code, message, retryable)
}

fn parse_output_item(
    item_raw: &RawValue,
    fallback_id: Option<&str>,
) -> Result<Option<AssistantItem>, LlmError> {
    let mut map: IndexMap<String, Box<RawValue>> = serde_json::from_str(item_raw.get())
        .map_err(|e| LlmError::Stream(format!("invalid output item JSON map: {e}")))?;
    let type_raw = map
        .shift_remove("type")
        .ok_or_else(|| LlmError::Stream("output item missing type".to_string()))?;
    let item_type: String = serde_json::from_str(type_raw.get())
        .map_err(|e| LlmError::Stream(format!("output item type is not a string: {e}")))?;
    let id_raw = map.shift_remove("id");
    let id = match id_raw {
        Some(raw) => Some(
            serde_json::from_str::<String>(raw.get())
                .map_err(|e| LlmError::Stream(format!("output item id is not a string: {e}")))?,
        ),
        None => fallback_id.map(str::to_string),
    };

    match item_type.as_str() {
        "reasoning" => {
            let id = id.ok_or_else(|| LlmError::Stream("reasoning item missing id".to_string()))?;
            let encrypted_content = take_optional(&mut map, "encrypted_content")?;
            let summary: Vec<ReasoningSummaryPart> = take_default(&mut map, "summary")?;
            let status = take_optional(&mut map, "status")?;
            // Remaining unknown keys keep insertion order and exact JSON bytes.
            Ok(Some(AssistantItem::Reasoning {
                id,
                encrypted_content,
                summary,
                status,
                extra: map,
            }))
        }
        "message" => {
            let id = id.ok_or_else(|| LlmError::Stream("message item missing id".to_string()))?;
            let status = take_optional(&mut map, "status")?;
            let mut text = None;
            if let Some(raw) = map.shift_remove("text") {
                text = Some(serde_json::from_str::<String>(raw.get()).map_err(|e| {
                    LlmError::Stream(format!("message item text is not a string: {e}"))
                })?);
            }
            if text.is_none() {
                if let Some(content_raw) = map.shift_remove("content") {
                    text = Some(extract_message_content_text(&content_raw)?);
                }
            }
            Ok(Some(AssistantItem::Message {
                id,
                text: text.unwrap_or_default(),
                status,
            }))
        }
        "function_call" => {
            let id =
                id.ok_or_else(|| LlmError::Stream("function_call item missing id".to_string()))?;
            let call_id: String = take_required(&mut map, "call_id")?;
            let name: String = take_required(&mut map, "name")?;
            // Move the raw JSON string literal untouched; never decode/re-encode.
            let arguments_raw = match map.shift_remove("arguments") {
                Some(raw) => raw,
                None => RawValue::from_string("\"\"".to_string())
                    .map_err(|e| LlmError::Stream(format!("cannot build empty arguments: {e}")))?,
            };
            Ok(Some(AssistantItem::FunctionCall {
                id,
                call_id,
                name,
                arguments_raw,
            }))
        }
        _ => Ok(None),
    }
}

fn take_required<T: DeserializeOwned>(
    map: &mut IndexMap<String, Box<RawValue>>,
    field: &'static str,
) -> Result<T, LlmError> {
    let raw = map
        .shift_remove(field)
        .ok_or_else(|| LlmError::Stream(format!("output item missing field {field}")))?;
    serde_json::from_str::<T>(raw.get())
        .map_err(|e| LlmError::Stream(format!("output item field {field} invalid: {e}")))
}

fn take_optional<T: DeserializeOwned>(
    map: &mut IndexMap<String, Box<RawValue>>,
    field: &'static str,
) -> Result<Option<T>, LlmError> {
    match map.shift_remove(field) {
        None => Ok(None),
        Some(raw) => serde_json::from_str::<Option<T>>(raw.get())
            .map_err(|e| LlmError::Stream(format!("output item field {field} invalid: {e}"))),
    }
}

fn take_default<T: DeserializeOwned + Default>(
    map: &mut IndexMap<String, Box<RawValue>>,
    field: &'static str,
) -> Result<T, LlmError> {
    match map.shift_remove(field) {
        None => Ok(T::default()),
        Some(raw) => serde_json::from_str::<Option<T>>(raw.get())
            .map(Option::unwrap_or_default)
            .map_err(|e| LlmError::Stream(format!("output item field {field} invalid: {e}"))),
    }
}

fn extract_message_content_text(content_raw: &RawValue) -> Result<String, LlmError> {
    let value: Value = serde_json::from_str(content_raw.get())
        .map_err(|e| LlmError::Stream(format!("message content invalid JSON: {e}")))?;
    match value {
        Value::String(text) => Ok(text),
        Value::Array(parts) => {
            let mut out = String::new();
            for part in parts {
                if let Some(text) = part.get("text").and_then(Value::as_str) {
                    out.push_str(text);
                }
            }
            Ok(out)
        }
        Value::Object(object) => Ok(object
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string()),
        _ => Ok(String::new()),
    }
}

// ---------------------------------------------------------------------------
// Request body serialization (manual SerializeMap, zero key reordering)
// ---------------------------------------------------------------------------

struct RequestBody<'a> {
    req: &'a LlmRequest,
}

fn effective_reasoning_effort(req: &LlmRequest) -> Option<&str> {
    req.reasoning_effort
        .as_deref()
        .map(str::trim)
        .filter(|effort| !effort.is_empty() && !effort.eq_ignore_ascii_case("none"))
}

impl Serialize for RequestBody<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let effort = effective_reasoning_effort(self.req);
        let entries = if effort.is_some() { 9 } else { 8 };
        let mut map = serializer.serialize_map(Some(entries))?;
        map.serialize_entry("model", &self.req.model)?;
        map.serialize_entry("instructions", &self.req.instructions)?;
        map.serialize_entry("input", &ReplayInput(&self.req.history))?;
        map.serialize_entry("tools", self.req.tools_raw.as_ref())?;
        map.serialize_entry("store", &false)?;
        map.serialize_entry("stream", &true)?;
        map.serialize_entry("include", &[SSE_INCLUDE][..])?;
        map.serialize_entry("prompt_cache_key", &self.req.session_id)?;
        if let Some(effort) = effort {
            map.serialize_entry(
                "reasoning",
                &ReasoningParam {
                    effort,
                    summary: "auto",
                },
            )?;
        }
        map.end()
    }
}

#[derive(Serialize)]
struct ReasoningParam<'a> {
    effort: &'a str,
    summary: &'static str,
}

struct ReplayInput<'a>(&'a [TurnEntry]);

impl Serialize for ReplayInput<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(None)?;
        for entry in self.0 {
            match entry {
                TurnEntry::User { content, .. } => {
                    seq.serialize_element(&ReplayUser { content })?;
                }
                TurnEntry::Assistant { items, .. } => {
                    for item in items {
                        seq.serialize_element(&ReplayAssistantItem(item))?;
                    }
                }
                TurnEntry::ToolBatchResult { results, .. } => {
                    for result in results {
                        seq.serialize_element(&ReplayToolOutput(result))?;
                    }
                }
            }
        }
        seq.end()
    }
}

struct ReplayUser<'a> {
    content: &'a [UserContentPart],
}

impl Serialize for ReplayUser<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(3))?;
        map.serialize_entry("type", "message")?;
        map.serialize_entry("role", "user")?;
        map.serialize_entry("content", &ReplayUserContent(self.content))?;
        map.end()
    }
}

struct ReplayUserContent<'a>(&'a [UserContentPart]);

impl Serialize for ReplayUserContent<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
        for part in self.0 {
            seq.serialize_element(&ReplayUserPart(part))?;
        }
        seq.end()
    }
}

struct ReplayUserPart<'a>(&'a UserContentPart);

impl Serialize for ReplayUserPart<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.0 {
            UserContentPart::Text { text } => {
                let mut map = serializer.serialize_map(Some(2))?;
                map.serialize_entry("type", "input_text")?;
                map.serialize_entry("text", text)?;
                map.end()
            }
            UserContentPart::Image {
                mime_type,
                data_base64,
            } => {
                let url = format!("data:{mime_type};base64,{data_base64}");
                let mut map = serializer.serialize_map(Some(2))?;
                map.serialize_entry("type", "input_image")?;
                map.serialize_entry("image_url", &url)?;
                map.end()
            }
        }
    }
}

struct ReplayAssistantItem<'a>(&'a AssistantItem);

impl Serialize for ReplayAssistantItem<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.0 {
            AssistantItem::Reasoning {
                id,
                encrypted_content,
                summary,
                status: _,
                extra,
            } => {
                let mut map = serializer.serialize_map(None)?;
                map.serialize_entry("type", "reasoning")?;
                map.serialize_entry("id", id)?;
                map.serialize_entry("summary", summary)?;
                if let Some(encrypted) = encrypted_content {
                    map.serialize_entry("encrypted_content", encrypted)?;
                }
                for (key, raw) in extra {
                    if matches!(
                        key.as_str(),
                        "type" | "id" | "summary" | "encrypted_content" | "status"
                    ) {
                        continue;
                    }
                    map.serialize_entry(key, raw.as_ref())?;
                }
                map.end()
            }
            AssistantItem::Message { text, .. } => {
                let mut map = serializer.serialize_map(Some(3))?;
                map.serialize_entry("type", "message")?;
                map.serialize_entry("role", "assistant")?;
                map.serialize_entry("content", &ReplayOutputContent(text))?;
                map.end()
            }
            AssistantItem::FunctionCall {
                id,
                call_id,
                name,
                arguments_raw,
            } => {
                let mut map = serializer.serialize_map(Some(5))?;
                map.serialize_entry("type", "function_call")?;
                map.serialize_entry("id", id)?;
                map.serialize_entry("call_id", call_id)?;
                map.serialize_entry("name", name)?;
                map.serialize_entry("arguments", arguments_raw.as_ref())?;
                map.end()
            }
        }
    }
}

struct ReplayOutputContent<'a>(&'a str);

impl Serialize for ReplayOutputContent<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(1))?;
        seq.serialize_element(&ReplayOutputText(self.0))?;
        seq.end()
    }
}

struct ReplayOutputText<'a>(&'a str);

impl Serialize for ReplayOutputText<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(2))?;
        map.serialize_entry("type", "output_text")?;
        map.serialize_entry("text", self.0)?;
        map.end()
    }
}

struct ReplayToolOutput<'a>(&'a ToolCallOutput);

impl Serialize for ReplayToolOutput<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(3))?;
        map.serialize_entry("type", "function_call_output")?;
        map.serialize_entry("call_id", &self.0.call_id)?;
        map.serialize_entry("output", &self.0.content)?;
        map.end()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_request(history: Vec<TurnEntry>, effort: Option<&str>) -> LlmRequest {
        LlmRequest {
            session_id: "6f9d3e8a-3a8a-4d2e-9bba-37f5e5e8c1a2".to_string(),
            model: "byr/deepseek-v4.1-flash-coder".to_string(),
            instructions: "system\n<!-- session_id: 6f9d3e8a-3a8a-4d2e-9bba-37f5e5e8c1a2 -->"
                .to_string(),
            history,
            tools_raw: RawValue::from_string(
                r#"[ {"type":"function","name":"read","parameters":{"a":1,"z":2},"strict":false} ]"#
                    .to_string(),
            )
            .unwrap(),
            reasoning_effort: effort.map(str::to_string),
            thinking_budget: None,
        }
    }

    #[test]
    fn request_body_order_flags_and_reasoning_omission() {
        let req = sample_request(vec![TurnEntry::User {
            id: "u1".to_string(),
            client_message_id: None,
            content: vec![UserContentPart::Text {
                text: "hi".to_string(),
            }],
            is_steer: false,
            timestamp_ms: 1,
        }], None);
        let bytes = ResponsesDriver::build_request_body(&req).unwrap();
        let line = String::from_utf8(bytes).unwrap();
        assert_eq!(
            line,
            r#"{"model":"byr/deepseek-v4.1-flash-coder","instructions":"system\n<!-- session_id: 6f9d3e8a-3a8a-4d2e-9bba-37f5e5e8c1a2 -->","input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"hi"}]}],"tools":[ {"type":"function","name":"read","parameters":{"a":1,"z":2},"strict":false} ],"store":false,"stream":true,"include":["reasoning.encrypted_content"],"prompt_cache_key":"6f9d3e8a-3a8a-4d2e-9bba-37f5e5e8c1a2"}"#
        );
        assert!(!line.contains("previous_response_id"));
        assert!(!line.contains("\"reasoning\""));

        for effort in ["none", " NONE ", ""] {
            let req = sample_request(vec![], Some(effort));
            let line = String::from_utf8(ResponsesDriver::build_request_body(&req).unwrap()).unwrap();
            assert!(!line.contains("\"reasoning\""), "effort {effort:?} must omit reasoning");
        }
        let req = sample_request(vec![], Some("xhigh"));
        let line = String::from_utf8(ResponsesDriver::build_request_body(&req).unwrap()).unwrap();
        assert!(line.ends_with(r#","prompt_cache_key":"6f9d3e8a-3a8a-4d2e-9bba-37f5e5e8c1a2","reasoning":{"effort":"xhigh","summary":"auto"}}"#));
    }

    #[test]
    fn retry_after_parsing_and_backoff_are_monotonic() {
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert("retry-after-ms", HeaderValue::from_static("250"));
        assert_eq!(parse_retry_after_ms(&headers), Some(250));
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert("retry-after", HeaderValue::from_static("3"));
        assert_eq!(parse_retry_after_ms(&headers), Some(3000));
        assert_eq!(backoff_delay_ms(1, None), 200);
        assert_eq!(backoff_delay_ms(2, None), 400);
        assert_eq!(backoff_delay_ms(3, None), 800);
        assert_eq!(backoff_delay_ms(4, Some(25)), 25);
        assert!(backoff_delay_ms(10, None) <= MAX_BACKOFF_MS);
    }

    #[test]
    fn extreme_retry_after_hints_are_preserved_but_sleep_delay_is_capped() {
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert(
            "retry-after",
            HeaderValue::from_static("18446744073709551615"),
        );
        let parsed = parse_retry_after_ms(&headers);
        assert_eq!(parsed, Some(u64::MAX));
        assert_eq!(backoff_delay_ms(1, parsed), MAX_RETRY_AFTER_MS);

        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert(
            "retry-after-ms",
            HeaderValue::from_static("999999999999999999999999999999"),
        );
        let parsed = parse_retry_after_ms(&headers);
        assert_eq!(parsed, Some(u64::MAX));
        assert_eq!(backoff_delay_ms(2, parsed), MAX_RETRY_AFTER_MS);

        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert("retry-after", HeaderValue::from_static("3600"));
        assert_eq!(parse_retry_after_ms(&headers), Some(3_600_000));
        assert_eq!(backoff_delay_ms(1, Some(3_600_000)), MAX_RETRY_AFTER_MS);
    }

    #[test]
    fn gateway_backoff_schedule_crosses_10s_with_jitter() {
        assert_eq!(gateway_base_delay_ms(1), 3_000);
        assert_eq!(gateway_base_delay_ms(2), 8_000);
        assert_eq!(gateway_base_delay_ms(3), 12_000);
        assert_eq!(gateway_base_delay_ms(4), 12_000);

        // Deterministic jitter bounds check (+0%..+15%)
        assert_eq!(apply_positive_jitter(3_000, 15, 0), 3_000);
        assert_eq!(apply_positive_jitter(3_000, 15, 450), 3_450);
        assert_eq!(apply_positive_jitter(8_000, 15, 1_200), 9_200);
        assert_eq!(apply_positive_jitter(12_000, 15, 1_800), 13_800);

        let mut seen_attempt1 = HashSet::new();
        for _ in 0..64 {
            let d1 = backoff_delay_ms_for(1, RetryBackoffKind::GatewayOrTransport, None);
            let d2 = backoff_delay_ms_for(2, RetryBackoffKind::GatewayOrTransport, None);
            let d3 = backoff_delay_ms_for(3, RetryBackoffKind::GatewayOrTransport, None);
            assert!((3_000..=3_450).contains(&d1), "d1 out of range: {d1}");
            assert!((8_000..=9_200).contains(&d2), "d2 out of range: {d2}");
            assert!((12_000..=13_800).contains(&d3), "d3 out of range: {d3}");
            // Cumulative wait across retry 1 + retry 2 always clears bili's +10s probe window.
            assert!(d1 + d2 >= 11_000, "d1+d2 must exceed 10s: {}", d1 + d2);
            seen_attempt1.insert(d1);
        }
        assert!(
            seen_attempt1.len() > 1,
            "jitter should spread retry delays across distinct values"
        );

        // Explicit Retry-After still takes precedence (capped at MAX_RETRY_AFTER_MS).
        assert_eq!(
            backoff_delay_ms_for(1, RetryBackoffKind::GatewayOrTransport, Some(50)),
            50
        );
        assert_eq!(
            backoff_delay_ms_for(1, RetryBackoffKind::GatewayOrTransport, Some(999_999)),
            MAX_RETRY_AFTER_MS
        );
    }

    #[test]
    fn retryable_io_error_kinds_cover_econnreset_and_transient_drops() {
        for kind in [
            io::ErrorKind::ConnectionReset,
            io::ErrorKind::ConnectionAborted,
            io::ErrorKind::ConnectionRefused,
            io::ErrorKind::BrokenPipe,
            io::ErrorKind::UnexpectedEof,
            io::ErrorKind::TimedOut,
            io::ErrorKind::NotConnected,
        ] {
            assert!(
                is_retryable_io_error_kind(kind),
                "{kind:?} should be retryable"
            );
        }
        for kind in [io::ErrorKind::InvalidInput, io::ErrorKind::PermissionDenied] {
            assert!(
                !is_retryable_io_error_kind(kind),
                "{kind:?} should not be retryable"
            );
        }
    }

    #[test]
    fn client_config_debug_redacts_api_key() {
        let cfg = ResponsesClientConfig {
            upstream_base_url: "https://llmgw.byr.ink".to_string(),
            bili_proxy_url: Some("http://127.0.0.1:8787".to_string()),
            api_key: Some("sk-super-secret-key".to_string()),
            max_retries: 3,
            connect_timeout_ms: 15_000,
        };
        let rendered = format!("{cfg:?}");
        assert!(!rendered.contains("sk-super-secret-key"));
        assert!(rendered.contains("[REDACTED]"));

        let mut cfg_none = cfg.clone();
        cfg_none.api_key = None;
        assert!(format!("{cfg_none:?}").contains("api_key: None"));
    }
}
