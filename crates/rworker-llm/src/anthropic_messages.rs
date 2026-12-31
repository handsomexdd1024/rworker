//! Anthropic Messages HTTP + SSE driver.
//!
//! Request bodies are assembled with manual `SerializeMap`/`SerializeSeq`
//! implementations so top-level key order, frozen tool `input_schema` bytes,
//! and `FunctionCall.arguments_raw` bytes survive byte-for-byte over replays.
//! Every turn replays the full append-only history with strict
//! user/assistant alternation.

use std::collections::VecDeque;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use eventsource_stream::Event as SseEvent;
use futures::future::BoxFuture;
use futures::stream::{BoxStream, StreamExt};
use futures::FutureExt;
use indexmap::IndexMap;
use reqwest::header::{HeaderValue, ACCEPT, CONTENT_TYPE};
use rworker_wire::{
    is_loopback_url, resolve_anthropic_messages_endpoint, AssistantItem, NormalizedUsage,
    ReasoningSummaryPart, TurnEntry, UserContentPart,
};
use serde::ser::{SerializeMap, SerializeSeq, Serializer};
use serde::Serialize;
use serde_json::value::RawValue;
use serde_json::{Error as JsonError, Value};
use tokio_util::sync::CancellationToken;

use super::{
    backoff_delay_ms, parse_error_body, parse_retry_after_ms, sse_event_stream, LlmDriver,
    LlmError, LlmRequest, LlmStreamEvent,
};

pub const DEFAULT_ANTHROPIC_MAX_TOKENS: u32 = 16_384;
pub const ANTHROPIC_API_VERSION: &str = "2023-06-01";

const THINKING_MAX_TOKENS_PAD: u32 = 4_096;

/// Configuration for the Anthropic Messages driver.
#[derive(Clone)]
pub struct AnthropicMessagesClientConfig {
    pub upstream_base_url: String,
    pub bili_proxy_url: Option<String>,
    pub api_key: Option<String>,
    pub max_retries: u32,
    pub connect_timeout_ms: u64,
    pub max_tokens: Option<u32>,
}

impl fmt::Debug for AnthropicMessagesClientConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AnthropicMessagesClientConfig")
            .field("upstream_base_url", &self.upstream_base_url)
            .field("bili_proxy_url", &self.bili_proxy_url)
            .field(
                "api_key",
                &self.api_key.as_ref().map(|_| "[REDACTED]".to_string()),
            )
            .field("max_retries", &self.max_retries)
            .field("connect_timeout_ms", &self.connect_timeout_ms)
            .field("max_tokens", &self.max_tokens)
            .finish()
    }
}

/// Anthropic Messages driver holding a loopback (`.no_proxy()`) client and an
/// external client plus its endpoint configuration.
pub struct AnthropicMessagesDriver {
    lo: reqwest::Client,
    ext: reqwest::Client,
    cfg: AnthropicMessagesClientConfig,
}

impl AnthropicMessagesDriver {
    pub fn new(lo: reqwest::Client, ext: reqwest::Client, cfg: AnthropicMessagesClientConfig) -> Self {
        Self { lo, ext, cfg }
    }

    pub fn build_request_body(
        req: &LlmRequest,
        max_tokens_override: Option<u32>,
    ) -> Result<Vec<u8>, JsonError> {
        serde_json::to_vec(&AnthropicRequestBody {
            req,
            max_tokens_override,
        })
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
        resolve_anthropic_messages_endpoint(&self.cfg.upstream_base_url, bili)
            .map_err(|e| LlmError::Config(e.to_string()))
    }
}

impl LlmDriver for AnthropicMessagesDriver {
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
            let body = Self::build_request_body(&req, self.cfg.max_tokens).map_err(|e| {
                LlmError::Stream(format!(
                    "failed to serialize Anthropic Messages request body: {e}"
                ))
            })?;

            let session_header = HeaderValue::from_str(&req.session_id).map_err(|e| {
                LlmError::Config(format!("failed to build x-session-id header: {e}"))
            })?;
            let api_key_header = match self.cfg.api_key.as_deref().map(str::trim) {
                Some(key) if !key.is_empty() => {
                    let value = HeaderValue::from_str(key).map_err(|e| {
                        LlmError::Config(format!("failed to build x-api-key header: {e}"))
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

            let total_attempts = self.cfg.max_retries.saturating_add(1).max(1);
            let mut attempt: u32 = 1;
            loop {
                if c.is_cancelled() {
                    return Err(LlmError::Canceled);
                }

                let mut builder = client
                    .post(&endpoint)
                    .header(CONTENT_TYPE, "application/json")
                    .header(ACCEPT, "text/event-stream")
                    .header("anthropic-version", ANTHROPIC_API_VERSION)
                    .header("x-session-id", session_header.clone())
                    .body(body.clone());
                if let Some(api_key) = &api_key_header {
                    builder = builder.header("x-api-key", api_key.clone());
                }

                let response = tokio::select! {
                    _ = c.cancelled() => return Err(LlmError::Canceled),
                    res = builder.send() => res,
                }
                .map_err(LlmError::Transport)?;

                let status = response.status();
                if status.is_success() {
                    let events = sse_event_stream(response, c.clone());
                    let state = AnthropicSseStreamState {
                        events,
                        cancel: c.clone(),
                        response_id: None,
                        created_response_id: None,
                        pending_events: VecDeque::new(),
                        blocks: Vec::new(),
                        usage: AnthropicUsage::default(),
                        stop_reason: None,
                        completed: false,
                        terminated: false,
                        cancel_reported: false,
                    };
                    let stream = build_anthropic_event_stream(state);
                    return Ok(stream);
                }

                let retry_after_ms = parse_retry_after_ms(response.headers());
                let body_bytes = tokio::select! {
                    _ = c.cancelled() => return Err(LlmError::Canceled),
                    res = response.bytes() => res,
                }
                .map_err(LlmError::Transport)?;
                let body_text = String::from_utf8_lossy(&body_bytes);
                let (code, message) = parse_error_body(&body_text, status.as_u16());
                let retryable = status.as_u16() == 429
                    || status.as_u16() == 529
                    || status.is_server_error();

                if retryable && attempt < total_attempts {
                    let delay_ms = backoff_delay_ms(attempt, retry_after_ms);
                    tracing::debug!(
                        target: "rworker_llm",
                        status = status.as_u16(),
                        attempt,
                        delay_ms,
                        "retrying Anthropic Messages request after retryable HTTP status"
                    );
                    let sleep = tokio::time::sleep(Duration::from_millis(delay_ms));
                    tokio::select! {
                        _ = c.cancelled() => return Err(LlmError::Canceled),
                        _ = sleep => {}
                    }
                    attempt += 1;
                    continue;
                }

                return Err(LlmError::HttpStatus {
                    status: status.as_u16(),
                    code,
                    message,
                    retryable,
                    retry_after_ms,
                });
            }
        }
        .boxed()
    }
}

// ---------------------------------------------------------------------------
// Request body serialization (manual SerializeMap, zero key reordering)
// ---------------------------------------------------------------------------

struct AnthropicRequestBody<'a> {
    req: &'a LlmRequest,
    max_tokens_override: Option<u32>,
}

fn anthropic_adaptive_effort(effort: Option<&str>) -> Option<&'static str> {
    let normalized = effort.map(|raw| raw.trim().to_ascii_lowercase())?;
    match normalized.as_str() {
        "low" => Some("low"),
        "medium" => Some("medium"),
        "high" => Some("high"),
        "xhigh" => Some("xhigh"),
        "max" => Some("max"),
        _ => None,
    }
}

impl Serialize for AnthropicRequestBody<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let budget = self.req.thinking_budget.filter(|value| *value > 0);
        let adaptive_effort = if budget.is_some() {
            None
        } else {
            anthropic_adaptive_effort(self.req.reasoning_effort.as_deref())
        };
        let base_max_tokens = self
            .max_tokens_override
            .filter(|value| *value > 0)
            .unwrap_or(DEFAULT_ANTHROPIC_MAX_TOKENS);
        let max_tokens = match budget {
            Some(budget) => {
                base_max_tokens.max(budget.saturating_add(THINKING_MAX_TOKENS_PAD))
            }
            None => base_max_tokens,
        };

        let has_system = !self.req.instructions.trim().is_empty();
        let tools: Vec<Box<RawValue>> = serde_json::from_str(self.req.tools_raw.get())
            .map_err(serde::ser::Error::custom)?;
        let has_tools = !tools.is_empty();

        let entries = 4
            + usize::from(has_system)
            + usize::from(has_tools)
            + usize::from(budget.is_some() || adaptive_effort.is_some())
            + usize::from(adaptive_effort.is_some());
        let mut map = serializer.serialize_map(Some(entries))?;
        map.serialize_entry("model", &self.req.model)?;
        map.serialize_entry("max_tokens", &max_tokens)?;
        if has_system {
            map.serialize_entry("system", &AnthropicSystem(&self.req.instructions))?;
        }
        if has_tools {
            map.serialize_entry("tools", &AnthropicTools(&tools))?;
        }
        if let Some(budget) = budget {
            map.serialize_entry(
                "thinking",
                &AnthropicEnabledThinking {
                    kind: "enabled",
                    budget_tokens: budget,
                },
            )?;
        } else if let Some(effort) = adaptive_effort {
            map.serialize_entry("thinking", &AnthropicAdaptiveThinking { kind: "adaptive" })?;
            map.serialize_entry("output_config", &AnthropicOutputConfig { effort })?;
        }
        map.serialize_entry("messages", &AnthropicMessages(&self.req.history))?;
        map.serialize_entry("stream", &true)?;
        map.end()
    }
}

#[derive(Serialize)]
struct CacheControl {
    #[serde(rename = "type")]
    kind: &'static str,
}

#[derive(Serialize)]
struct AnthropicEnabledThinking {
    #[serde(rename = "type")]
    kind: &'static str,
    budget_tokens: u32,
}

#[derive(Serialize)]
struct AnthropicAdaptiveThinking {
    #[serde(rename = "type")]
    kind: &'static str,
}

#[derive(Serialize)]
struct AnthropicOutputConfig<'a> {
    effort: &'a str,
}

struct AnthropicSystem<'a>(&'a str);

impl Serialize for AnthropicSystem<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(1))?;
        seq.serialize_element(&AnthropicSystemPart(self.0))?;
        seq.end()
    }
}

struct AnthropicSystemPart<'a>(&'a str);

impl Serialize for AnthropicSystemPart<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(3))?;
        map.serialize_entry("type", "text")?;
        map.serialize_entry("text", self.0)?;
        map.serialize_entry(
            "cache_control",
            &CacheControl {
                kind: "ephemeral",
            },
        )?;
        map.end()
    }
}

struct AnthropicTools<'a>(&'a [Box<RawValue>]);

impl Serialize for AnthropicTools<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
        let last = self.0.len().saturating_sub(1);
        for (index, tool) in self.0.iter().enumerate() {
            seq.serialize_element(&AnthropicTool {
                raw: tool.as_ref(),
                cache_control: index == last,
            })?;
        }
        seq.end()
    }
}

struct AnthropicTool<'a> {
    raw: &'a RawValue,
    cache_control: bool,
}

impl Serialize for AnthropicTool<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut fields: IndexMap<String, Box<RawValue>> =
            serde_json::from_str(self.raw.get()).map_err(serde::ser::Error::custom)?;
        if let Some(function_raw) = fields.shift_remove("function") {
            let inner: IndexMap<String, Box<RawValue>> =
                serde_json::from_str(function_raw.get()).map_err(serde::ser::Error::custom)?;
            return serialize_anthropic_tool_fields(&inner, self.cache_control, serializer);
        }
        serialize_anthropic_tool_fields(&fields, self.cache_control, serializer)
    }
}

fn serialize_anthropic_tool_fields<S: Serializer>(
    fields: &IndexMap<String, Box<RawValue>>,
    cache_control: bool,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    let name_raw = fields.get("name").ok_or_else(|| {
        serde::ser::Error::custom("frozen Anthropic tool must contain name")
    })?;
    let name: String = serde_json::from_str(name_raw.get()).map_err(serde::ser::Error::custom)?;
    let parameters_raw = fields.get("parameters").ok_or_else(|| {
        serde::ser::Error::custom("frozen Anthropic tool must contain parameters")
    })?;
    let description = match fields.get("description") {
        None => None,
        Some(raw) => {
            let description: Option<String> =
                serde_json::from_str(raw.get()).map_err(serde::ser::Error::custom)?;
            description.filter(|text| !text.is_empty())
        }
    };

    let entries = 2 + usize::from(description.is_some()) + usize::from(cache_control);
    let mut map = serializer.serialize_map(Some(entries))?;
    map.serialize_entry("name", &name)?;
    if let Some(description) = description {
        map.serialize_entry("description", &description)?;
    }
    map.serialize_entry("input_schema", parameters_raw.as_ref())?;
    if cache_control {
        map.serialize_entry(
            "cache_control",
            &CacheControl {
                kind: "ephemeral",
            },
        )?;
    }
    map.end()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AnthropicRole {
    User,
    Assistant,
}

struct AnthropicMessageOut {
    role: AnthropicRole,
    tool_results: Vec<AnthropicBlockOut>,
    blocks: Vec<AnthropicBlockOut>,
}

enum AnthropicBlockOut {
    UserText(String),
    UserImage {
        mime_type: String,
        data_base64: String,
    },
    ToolResult {
        call_id: String,
        content: String,
        is_error: bool,
    },
    AssistantThinking {
        thinking: String,
        signature: String,
    },
    AssistantRedactedThinking {
        data: String,
    },
    AssistantText(String),
    AssistantToolUse {
        id: String,
        name: String,
        input_raw: Box<RawValue>,
    },
}

struct AnthropicMessages<'a>(&'a [TurnEntry]);

impl Serialize for AnthropicMessages<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let messages = build_anthropic_messages(self.0).map_err(serde::ser::Error::custom)?;
        let mut seq = serializer.serialize_seq(Some(messages.len()))?;
        for message in &messages {
            seq.serialize_element(&AnthropicMessageSerialize(message))?;
        }
        seq.end()
    }
}

struct AnthropicMessageSerialize<'a>(&'a AnthropicMessageOut);

impl Serialize for AnthropicMessageSerialize<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(2))?;
        map.serialize_entry(
            "role",
            match self.0.role {
                AnthropicRole::User => "user",
                AnthropicRole::Assistant => "assistant",
            },
        )?;
        map.serialize_entry("content", &AnthropicContentSerialize(self.0))?;
        map.end()
    }
}

struct AnthropicContentSerialize<'a>(&'a AnthropicMessageOut);

impl Serialize for AnthropicContentSerialize<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let total = self.0.tool_results.len() + self.0.blocks.len();
        let mut seq = serializer.serialize_seq(Some(total))?;
        for block in &self.0.tool_results {
            seq.serialize_element(&AnthropicBlockSerialize(block))?;
        }
        for block in &self.0.blocks {
            seq.serialize_element(&AnthropicBlockSerialize(block))?;
        }
        seq.end()
    }
}

struct AnthropicBlockSerialize<'a>(&'a AnthropicBlockOut);

impl Serialize for AnthropicBlockSerialize<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.0 {
            AnthropicBlockOut::UserText(text) => {
                let mut map = serializer.serialize_map(Some(2))?;
                map.serialize_entry("type", "text")?;
                map.serialize_entry("text", text)?;
                map.end()
            }
            AnthropicBlockOut::UserImage {
                mime_type,
                data_base64,
            } => {
                let mut map = serializer.serialize_map(Some(2))?;
                map.serialize_entry("type", "image")?;
                map.serialize_entry(
                    "source",
                    &AnthropicImageSource {
                        kind: "base64",
                        media_type: mime_type,
                        data: data_base64,
                    },
                )?;
                map.end()
            }
            AnthropicBlockOut::ToolResult {
                call_id,
                content,
                is_error,
            } => {
                let entries = 3 + usize::from(*is_error);
                let mut map = serializer.serialize_map(Some(entries))?;
                map.serialize_entry("type", "tool_result")?;
                map.serialize_entry("tool_use_id", call_id)?;
                map.serialize_entry("content", content)?;
                if *is_error {
                    map.serialize_entry("is_error", &true)?;
                }
                map.end()
            }
            AnthropicBlockOut::AssistantThinking {
                thinking,
                signature,
            } => {
                let mut map = serializer.serialize_map(Some(3))?;
                map.serialize_entry("type", "thinking")?;
                map.serialize_entry("thinking", thinking)?;
                map.serialize_entry("signature", signature)?;
                map.end()
            }
            AnthropicBlockOut::AssistantRedactedThinking { data } => {
                let mut map = serializer.serialize_map(Some(2))?;
                map.serialize_entry("type", "redacted_thinking")?;
                map.serialize_entry("data", data)?;
                map.end()
            }
            AnthropicBlockOut::AssistantText(text) => {
                let mut map = serializer.serialize_map(Some(2))?;
                map.serialize_entry("type", "text")?;
                map.serialize_entry("text", text)?;
                map.end()
            }
            AnthropicBlockOut::AssistantToolUse {
                id,
                name,
                input_raw,
            } => {
                let mut map = serializer.serialize_map(Some(4))?;
                map.serialize_entry("type", "tool_use")?;
                map.serialize_entry("id", id)?;
                map.serialize_entry("name", name)?;
                map.serialize_entry("input", input_raw.as_ref())?;
                map.end()
            }
        }
    }
}

#[derive(Serialize)]
struct AnthropicImageSource<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    media_type: &'a str,
    data: &'a str,
}

fn extra_json_string(extra: &IndexMap<String, Box<RawValue>>, key: &str) -> Option<String> {
    let raw = extra.get(key)?;
    serde_json::from_str::<String>(raw.get()).ok()
}

fn replay_tool_input(arguments_raw: &RawValue) -> Result<Box<RawValue>, String> {
    let raw_text = match AssistantItem::decode_arguments_json_str(arguments_raw) {
        Ok(decoded) => decoded,
        Err(_) => {
            if matches!(
                serde_json::from_str::<Value>(arguments_raw.get()),
                Ok(Value::Object(_))
            ) {
                arguments_raw.get().to_string()
            } else {
                "{}".to_string()
            }
        }
    };
    let candidate = if raw_text.trim().is_empty() {
        "{}".to_string()
    } else {
        raw_text
    };
    let chosen = if matches!(
        serde_json::from_str::<Value>(&candidate),
        Ok(Value::Object(_))
    ) {
        candidate
    } else {
        "{}".to_string()
    };
    RawValue::from_string(chosen).map_err(|e| format!("invalid tool arguments JSON: {e}"))
}

fn build_anthropic_messages(history: &[TurnEntry]) -> Result<Vec<AnthropicMessageOut>, String> {
    let mut messages: Vec<AnthropicMessageOut> = Vec::new();
    for entry in history {
        match entry {
            TurnEntry::User { content, .. } => {
                let mut blocks = Vec::new();
                for part in content {
                    match part {
                        UserContentPart::Text { text } => {
                            blocks.push(AnthropicBlockOut::UserText(text.clone()));
                        }
                        UserContentPart::Image {
                            mime_type,
                            data_base64,
                        } => {
                            blocks.push(AnthropicBlockOut::UserImage {
                                mime_type: mime_type.clone(),
                                data_base64: data_base64.clone(),
                            });
                        }
                    }
                }
                push_user_message(&mut messages, Vec::new(), blocks);
            }
            TurnEntry::Assistant { items, .. } => {
                let mut blocks = Vec::new();
                for item in items {
                    match item {
                        AssistantItem::Reasoning {
                            encrypted_content,
                            summary,
                            extra,
                            ..
                        } => {
                            let anthropic_type = extra_json_string(extra, "anthropic_type");
                            match anthropic_type.as_deref() {
                                Some("thinking") => {
                                    if let Some(signature) =
                                        extra_json_string(extra, "signature")
                                            .filter(|value| !value.is_empty())
                                    {
                                        let thinking = summary
                                            .iter()
                                            .map(|part| part.text.as_str())
                                            .collect::<String>();
                                        blocks.push(AnthropicBlockOut::AssistantThinking {
                                            thinking,
                                            signature,
                                        });
                                    }
                                }
                                Some("redacted_thinking") => {
                                    if let Some(data) = encrypted_content
                                        .as_deref()
                                        .filter(|value| !value.is_empty())
                                    {
                                        blocks.push(AnthropicBlockOut::AssistantRedactedThinking {
                                            data: data.to_string(),
                                        });
                                    }
                                }
                                _ => {}
                            }
                        }
                        AssistantItem::Message { text, .. } => {
                            if !text.is_empty() {
                                blocks.push(AnthropicBlockOut::AssistantText(text.clone()));
                            }
                        }
                        AssistantItem::FunctionCall {
                            call_id,
                            name,
                            arguments_raw,
                            ..
                        } => {
                            let input_raw = replay_tool_input(arguments_raw)?;
                            blocks.push(AnthropicBlockOut::AssistantToolUse {
                                id: call_id.clone(),
                                name: name.clone(),
                                input_raw,
                            });
                        }
                    }
                }
                if !blocks.is_empty() {
                    push_assistant_message(&mut messages, blocks);
                }
            }
            TurnEntry::ToolBatchResult { results, .. } => {
                let mut tool_results = Vec::with_capacity(results.len());
                for result in results {
                    tool_results.push(AnthropicBlockOut::ToolResult {
                        call_id: result.call_id.clone(),
                        content: result.content.clone(),
                        is_error: result.is_error,
                    });
                }
                push_user_message(&mut messages, tool_results, Vec::new());
            }
        }
    }
    Ok(messages)
}

fn push_user_message(
    messages: &mut Vec<AnthropicMessageOut>,
    tool_results: Vec<AnthropicBlockOut>,
    blocks: Vec<AnthropicBlockOut>,
) {
    if let Some(last) = messages.last_mut() {
        if last.role == AnthropicRole::User {
            last.tool_results.extend(tool_results);
            last.blocks.extend(blocks);
            return;
        }
    }
    messages.push(AnthropicMessageOut {
        role: AnthropicRole::User,
        tool_results,
        blocks,
    });
}

fn push_assistant_message(messages: &mut Vec<AnthropicMessageOut>, blocks: Vec<AnthropicBlockOut>) {
    if let Some(last) = messages.last_mut() {
        if last.role == AnthropicRole::Assistant {
            last.blocks.extend(blocks);
            return;
        }
    }
    messages.push(AnthropicMessageOut {
        role: AnthropicRole::Assistant,
        tool_results: Vec::new(),
        blocks,
    });
}

// ---------------------------------------------------------------------------
// SSE stream state machine
// ---------------------------------------------------------------------------

static NEXT_ANTHROPIC_STREAM_ID: AtomicU64 = AtomicU64::new(1);

fn next_anthropic_stream_id() -> String {
    let seq = NEXT_ANTHROPIC_STREAM_ID.fetch_add(1, Ordering::Relaxed);
    format!("anthropic_stream_{seq}")
}

#[derive(Debug, Default, Clone, Copy)]
struct AnthropicUsage {
    input_tokens: u64,
    cache_creation_input_tokens: u64,
    cache_read_input_tokens: u64,
    output_tokens: u64,
}

enum AnthropicBlockState {
    Text {
        item_id: String,
        text: String,
    },
    Thinking {
        item_id: String,
        thinking: String,
        signature: String,
    },
    RedactedThinking {
        item_id: String,
        data: String,
    },
    ToolUse {
        item_id: String,
        call_id: String,
        name: String,
        initial_input: Option<Value>,
        input_json: String,
    },
}

struct AnthropicSseStreamState {
    events: BoxStream<'static, Result<SseEvent, LlmError>>,
    cancel: CancellationToken,
    response_id: Option<String>,
    created_response_id: Option<String>,
    pending_events: VecDeque<LlmStreamEvent>,
    blocks: Vec<(usize, AnthropicBlockState)>,
    usage: AnthropicUsage,
    stop_reason: Option<String>,
    completed: bool,
    terminated: bool,
    cancel_reported: bool,
}

impl AnthropicSseStreamState {
    fn block_mut(&mut self, index: usize) -> Option<&mut AnthropicBlockState> {
        self.blocks
            .iter_mut()
            .find(|(block_index, _)| *block_index == index)
            .map(|(_, block)| block)
    }

    fn take_block(&mut self, index: usize) -> Option<AnthropicBlockState> {
        let position = self
            .blocks
            .iter()
            .position(|(block_index, _)| *block_index == index)?;
        Some(self.blocks.remove(position).1)
    }

    fn insert_block(&mut self, index: usize, block: AnthropicBlockState) {
        if let Some((_, existing)) = self
            .blocks
            .iter_mut()
            .find(|(block_index, _)| *block_index == index)
        {
            *existing = block;
        } else {
            self.blocks.push((index, block));
        }
    }
}

fn ensure_response_id(state: &mut AnthropicSseStreamState) -> String {
    if state.response_id.is_none() {
        state.response_id = Some(next_anthropic_stream_id());
    }
    let response_id = state
        .response_id
        .clone()
        .unwrap_or_else(next_anthropic_stream_id);
    if state.created_response_id.is_none() {
        state.created_response_id = Some(response_id.clone());
        state.pending_events.push_back(LlmStreamEvent::ResponseCreated {
            response_id: response_id.clone(),
        });
    }
    response_id
}

fn build_anthropic_event_stream(
    state: AnthropicSseStreamState,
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
                    state.pending_events.clear();
                    if !state.completed {
                        return Some((
                            Err(LlmError::Stream(
                                "Anthropic Messages SSE stream ended before message_stop"
                                    .to_string(),
                            )),
                            state,
                        ));
                    }
                    return None;
                }
                Some(Err(err)) => {
                    state.terminated = true;
                    state.pending_events.clear();
                    return Some((Err(err), state));
                }
                Some(Ok(sse)) => match handle_anthropic_sse_event(&mut state, sse) {
                    Ok(()) => continue,
                    Err(err) => {
                        state.terminated = true;
                        state.pending_events.clear();
                        return Some((Err(err), state));
                    }
                },
            }
        }
    })
    .boxed()
}

fn handle_anthropic_sse_event(
    state: &mut AnthropicSseStreamState,
    sse: SseEvent,
) -> Result<(), LlmError> {
    let data = sse.data.trim();
    if data.is_empty() {
        return Ok(());
    }
    let value: Value = match serde_json::from_str(data) {
        Ok(value) => value,
        Err(err) => {
            if sse.event == "ping" {
                tracing::trace!(target: "rworker_llm", "ignoring Anthropic ping SSE event");
                return Ok(());
            }
            return Err(LlmError::Stream(format!(
                "invalid Anthropic Messages SSE JSON payload: {err}"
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
        tracing::trace!(target: "rworker_llm", event = %sse.event, "ignoring untyped Anthropic SSE event");
        return Ok(());
    };

    match event_type.as_str() {
        "message_start" => {
            if let Some(message) = value.get("message") {
                if state.response_id.is_none() {
                    if let Some(id) = message
                        .get("id")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|id| !id.is_empty())
                    {
                        state.response_id = Some(id.to_string());
                    }
                }
                if let Some(usage) = message.get("usage") {
                    if let Some(v) = usage.get("input_tokens").and_then(Value::as_u64) {
                        state.usage.input_tokens = v;
                    }
                    if let Some(v) = usage
                        .get("cache_creation_input_tokens")
                        .and_then(Value::as_u64)
                    {
                        state.usage.cache_creation_input_tokens = v;
                    }
                    if let Some(v) = usage.get("cache_read_input_tokens").and_then(Value::as_u64) {
                        state.usage.cache_read_input_tokens = v;
                    }
                    if let Some(v) = usage.get("output_tokens").and_then(Value::as_u64) {
                        state.usage.output_tokens = v;
                    }
                }
            }
            ensure_response_id(state);
            Ok(())
        }
        "content_block_start" => {
            let index = value.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
            let block = value.get("content_block").cloned().unwrap_or(Value::Null);
            let block_type = block.get("type").and_then(Value::as_str).unwrap_or("");
            let response_id = ensure_response_id(state);
            match block_type {
                "text" => {
                    let item_id = format!("msg_{response_id}_{index}");
                    let initial = block
                        .get("text")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    if !initial.is_empty() {
                        state.pending_events.push_back(LlmStreamEvent::TextDelta {
                            item_id: item_id.clone(),
                            delta: initial.clone(),
                        });
                    }
                    state.insert_block(
                        index,
                        AnthropicBlockState::Text {
                            item_id,
                            text: initial,
                        },
                    );
                }
                "thinking" => {
                    let item_id = format!("rs_{response_id}_{index}");
                    let initial = block
                        .get("thinking")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let signature = block
                        .get("signature")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    if !initial.is_empty() {
                        state.pending_events.push_back(LlmStreamEvent::ReasoningDelta {
                            item_id: item_id.clone(),
                            delta: initial.clone(),
                        });
                    }
                    state.insert_block(
                        index,
                        AnthropicBlockState::Thinking {
                            item_id,
                            thinking: initial,
                            signature,
                        },
                    );
                }
                "redacted_thinking" => {
                    let item_id = format!("rs_{response_id}_{index}");
                    let data = block
                        .get("data")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    state.insert_block(
                        index,
                        AnthropicBlockState::RedactedThinking { item_id, data },
                    );
                }
                "tool_use" => {
                    let item_id = format!("fc_{response_id}_{index}");
                    let call_id = block
                        .get("id")
                        .and_then(Value::as_str)
                        .filter(|id| !id.is_empty())
                        .map(str::to_string)
                        .unwrap_or_else(|| format!("call_{response_id}_{index}"));
                    let name = block
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let initial_input = block.get("input").cloned().filter(|input| !input.is_null());
                    state.pending_events.push_back(LlmStreamEvent::FunctionCallAdded {
                        item_id: item_id.clone(),
                        call_id: call_id.clone(),
                        name: name.clone(),
                    });
                    state.insert_block(
                        index,
                        AnthropicBlockState::ToolUse {
                            item_id,
                            call_id,
                            name,
                            initial_input,
                            input_json: String::new(),
                        },
                    );
                }
                _ => {
                    tracing::trace!(
                        target: "rworker_llm",
                        block_type,
                        "ignoring unknown Anthropic content block type"
                    );
                }
            }
            Ok(())
        }
        "content_block_delta" => {
            let index = value.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
            let delta = value.get("delta");
            let delta_type = delta
                .and_then(|d| d.get("type"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let Some(block) = state.block_mut(index) else {
                return Err(LlmError::Stream(format!(
                    "Anthropic content_block_delta references unknown content block index {index}"
                )));
            };
            let mut pending_event: Option<LlmStreamEvent> = None;
            match (delta_type, block) {
                ("text_delta", AnthropicBlockState::Text { item_id, text }) => {
                    if let Some(chunk) = delta.and_then(|d| d.get("text")).and_then(Value::as_str) {
                        text.push_str(chunk);
                        if !chunk.is_empty() {
                            pending_event = Some(LlmStreamEvent::TextDelta {
                                item_id: item_id.clone(),
                                delta: chunk.to_string(),
                            });
                        }
                    }
                }
                ("thinking_delta", AnthropicBlockState::Thinking { item_id, thinking, .. }) => {
                    if let Some(chunk) = delta
                        .and_then(|d| d.get("thinking"))
                        .and_then(Value::as_str)
                    {
                        thinking.push_str(chunk);
                        if !chunk.is_empty() {
                            pending_event = Some(LlmStreamEvent::ReasoningDelta {
                                item_id: item_id.clone(),
                                delta: chunk.to_string(),
                            });
                        }
                    }
                }
                ("signature_delta", AnthropicBlockState::Thinking { signature, .. }) => {
                    if let Some(chunk) = delta
                        .and_then(|d| d.get("signature"))
                        .and_then(Value::as_str)
                    {
                        signature.push_str(chunk);
                    }
                }
                (
                    "input_json_delta",
                    AnthropicBlockState::ToolUse {
                        item_id,
                        call_id,
                        input_json,
                        ..
                    },
                ) => {
                    if let Some(partial) = delta
                        .and_then(|d| d.get("partial_json"))
                        .and_then(Value::as_str)
                    {
                        input_json.push_str(partial);
                        if !partial.is_empty() {
                            pending_event = Some(LlmStreamEvent::FunctionCallArgsDelta {
                                item_id: item_id.clone(),
                                call_id: call_id.clone(),
                                delta: partial.to_string(),
                            });
                        }
                    }
                }
                _ => {
                    tracing::trace!(
                        target: "rworker_llm",
                        delta_type,
                        "ignoring unhandled Anthropic content block delta"
                    );
                }
            }
            if let Some(event) = pending_event {
                state.pending_events.push_back(event);
            }
            Ok(())
        }
        "content_block_stop" => {
            let index = value.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
            let Some(block) = state.take_block(index) else {
                return Err(LlmError::Stream(format!(
                    "Anthropic content_block_stop references unknown content block index {index}"
                )));
            };
            match block {
                AnthropicBlockState::Text { item_id, text } => {
                    state.pending_events.push_back(LlmStreamEvent::ItemDone(
                        AssistantItem::Message {
                            id: item_id,
                            text,
                            status: Some("completed".to_string()),
                        },
                    ));
                }
                AnthropicBlockState::Thinking {
                    item_id,
                    thinking,
                    signature,
                } => {
                    let mut extra: IndexMap<String, Box<RawValue>> = IndexMap::new();
                    let anthropic_type = RawValue::from_string("\"thinking\"".to_string())
                        .map_err(|e| {
                            LlmError::Stream(format!("cannot build anthropic_type extra: {e}"))
                        })?;
                    extra.insert("anthropic_type".to_string(), anthropic_type);
                    if !signature.is_empty() {
                        let encoded = serde_json::to_string(&signature).map_err(|e| {
                            LlmError::Stream(format!("invalid thinking signature JSON: {e}"))
                        })?;
                        let signature_raw = RawValue::from_string(encoded).map_err(|e| {
                            LlmError::Stream(format!("cannot build signature extra: {e}"))
                        })?;
                        extra.insert("signature".to_string(), signature_raw);
                    }
                    state.pending_events.push_back(LlmStreamEvent::ItemDone(
                        AssistantItem::Reasoning {
                            id: item_id,
                            encrypted_content: None,
                            summary: vec![ReasoningSummaryPart {
                                kind: "summary_text".to_string(),
                                text: thinking,
                            }],
                            status: Some("completed".to_string()),
                            extra,
                        },
                    ));
                }
                AnthropicBlockState::RedactedThinking { item_id, data } => {
                    let mut extra: IndexMap<String, Box<RawValue>> = IndexMap::new();
                    let anthropic_type = RawValue::from_string("\"redacted_thinking\"".to_string())
                        .map_err(|e| {
                            LlmError::Stream(format!("cannot build anthropic_type extra: {e}"))
                        })?;
                    extra.insert("anthropic_type".to_string(), anthropic_type);
                    state.pending_events.push_back(LlmStreamEvent::ItemDone(
                        AssistantItem::Reasoning {
                            id: item_id,
                            encrypted_content: Some(data),
                            summary: Vec::new(),
                            status: Some("completed".to_string()),
                            extra,
                        },
                    ));
                }
                AnthropicBlockState::ToolUse {
                    item_id,
                    call_id,
                    name,
                    initial_input,
                    input_json,
                } => {
                    let input_text = if !input_json.is_empty() {
                        input_json
                    } else {
                        match initial_input {
                            Some(Value::Object(map)) if !map.is_empty() => {
                                serde_json::to_string(&Value::Object(map)).map_err(|e| {
                                    LlmError::Stream(format!(
                                        "failed to serialize fallback tool input: {e}"
                                    ))
                                })?
                            }
                            _ => "{}".to_string(),
                        }
                    };
                    let encoded = serde_json::to_string(&input_text).map_err(|e| {
                        LlmError::Stream(format!("failed to encode tool arguments: {e}"))
                    })?;
                    let arguments_raw = RawValue::from_string(encoded).map_err(|e| {
                        LlmError::Stream(format!("failed to build tool arguments JSON: {e}"))
                    })?;
                    state.pending_events.push_back(LlmStreamEvent::ItemDone(
                        AssistantItem::FunctionCall {
                            id: item_id,
                            name,
                            call_id,
                            arguments_raw,
                        },
                    ));
                }
            }
            Ok(())
        }
        "message_delta" => {
            if let Some(reason) = value
                .pointer("/delta/stop_reason")
                .and_then(Value::as_str)
                .or_else(|| value.get("stop_reason").and_then(Value::as_str))
                .filter(|reason| !reason.is_empty())
            {
                state.stop_reason = Some(reason.to_string());
            }
            if let Some(usage) = value.get("usage") {
                if let Some(v) = usage.get("output_tokens").and_then(Value::as_u64) {
                    state.usage.output_tokens = v;
                }
                if let Some(v) = usage.get("input_tokens").and_then(Value::as_u64) {
                    state.usage.input_tokens = v;
                }
                if let Some(v) = usage
                    .get("cache_creation_input_tokens")
                    .and_then(Value::as_u64)
                {
                    state.usage.cache_creation_input_tokens = v;
                }
                if let Some(v) = usage.get("cache_read_input_tokens").and_then(Value::as_u64) {
                    state.usage.cache_read_input_tokens = v;
                }
            }
            Ok(())
        }
        "message_stop" => match state.stop_reason.as_deref() {
            Some("max_tokens") => {
                state.terminated = true;
                Err(LlmError::ApiError {
                    code: Some("incomplete".to_string()),
                    message: "Anthropic Messages response incomplete: max_tokens".to_string(),
                    retryable: false,
                })
            }
            Some("refusal") => {
                state.terminated = true;
                Err(LlmError::ApiError {
                    code: Some("refusal".to_string()),
                    message: "Anthropic Messages response refused: refusal".to_string(),
                    retryable: false,
                })
            }
            _ => {
                let response_id = ensure_response_id(state);
                let total_input = state
                    .usage
                    .input_tokens
                    .saturating_add(state.usage.cache_creation_input_tokens)
                    .saturating_add(state.usage.cache_read_input_tokens);
                let usage = NormalizedUsage {
                    input_tokens: total_input,
                    cached_input_tokens: state.usage.cache_read_input_tokens,
                    output_tokens: state.usage.output_tokens,
                    reasoning_tokens: 0,
                    total_context_tokens: total_input,
                    context_window_max_tokens: None,
                };
                state.pending_events.push_back(LlmStreamEvent::Completed {
                    response_id,
                    usage,
                });
                state.completed = true;
                state.terminated = true;
                Ok(())
            }
        },
        "ping" => Ok(()),
        "error" => {
            let (code, message, retryable) = extract_anthropic_error(&value);
            state.terminated = true;
            Err(LlmError::ApiError {
                code,
                message,
                retryable,
            })
        }
        other => {
            tracing::trace!(target: "rworker_llm", event = other, "ignoring unknown Anthropic SSE event");
            Ok(())
        }
    }
}

fn extract_anthropic_error(value: &Value) -> (Option<String>, String, bool) {
    let error_obj = value
        .get("error")
        .filter(|candidate| candidate.is_object())
        .unwrap_or(value);
    let code = error_obj
        .get("type")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| {
            error_obj
                .get("code")
                .and_then(Value::as_str)
                .map(str::to_string)
        });
    let message = error_obj
        .get("message")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| match code.as_deref() {
            Some(code) => format!("Anthropic Messages API error ({code})"),
            None => "Anthropic Messages API error".to_string(),
        });
    let retryable = matches!(
        code.as_deref(),
        Some("overloaded_error" | "rate_limit_error" | "api_error")
    );
    (code, message, retryable)
}
