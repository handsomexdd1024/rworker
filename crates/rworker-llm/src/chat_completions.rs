//! OpenAI Chat Completions (`/v1/chat/completions`) streaming driver.
//!
//! The session-facing IR stays protocol-neutral: this module converts Responses-style
//! frozen tools into nested Chat function tools, groups each assistant turn into a
//! Chat message with `tool_calls`, and normalizes streamed deltas back into
//! [`LlmStreamEvent`] values.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use eventsource_stream::Event as SseEvent;
use futures::future::BoxFuture;
use futures::stream::{BoxStream, StreamExt};
use futures::FutureExt;
use indexmap::IndexMap;
use reqwest::header::{HeaderValue, ACCEPT, AUTHORIZATION, CONTENT_TYPE};
use rworker_wire::{
    is_loopback_url, resolve_chat_completions_endpoint, AssistantItem, NormalizedUsage,
    ReasoningSummaryPart, TurnEntry, UserContentPart,
};
use serde::ser::{SerializeMap, SerializeSeq, Serializer};
use serde::Serialize;
use serde_json::value::RawValue;
use serde_json::{Error as JsonError, Value};
use tokio_util::sync::CancellationToken;

use super::{
    backoff_delay_ms, effective_reasoning_effort, parse_error_body, parse_retry_after_ms,
    sse_event_stream, LlmDriver, LlmError, LlmRequest, LlmStreamEvent, ResponsesClientConfig,
};

static NEXT_CHAT_STREAM_ID: AtomicU64 = AtomicU64::new(1);

fn next_chat_stream_id() -> String {
    format!(
        "chat_stream_{}",
        NEXT_CHAT_STREAM_ID.fetch_add(1, Ordering::Relaxed)
    )
}

/// Chat Completions and Responses deliberately share transport/retry settings.
pub type ChatCompletionsClientConfig = ResponsesClientConfig;

/// Streaming OpenAI Chat Completions driver over the shared loopback/external pools.
pub struct ChatCompletionsDriver {
    lo: reqwest::Client,
    ext: reqwest::Client,
    cfg: ChatCompletionsClientConfig,
}

impl ChatCompletionsDriver {
    pub fn new(
        lo: reqwest::Client,
        ext: reqwest::Client,
        cfg: ChatCompletionsClientConfig,
    ) -> Self {
        Self { lo, ext, cfg }
    }

    pub fn build_request_body(req: &LlmRequest) -> Result<Vec<u8>, JsonError> {
        serde_json::to_vec(&ChatRequestBody { req })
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
        resolve_chat_completions_endpoint(&self.cfg.upstream_base_url, bili)
            .map_err(|err| LlmError::Config(err.to_string()))
    }
}

impl LlmDriver for ChatCompletionsDriver {
    fn stream_response(
        &self,
        req: LlmRequest,
        cancel: CancellationToken,
    ) -> BoxFuture<'_, Result<BoxStream<'static, Result<LlmStreamEvent, LlmError>>, LlmError>> {
        async move {
            if cancel.is_cancelled() {
                return Err(LlmError::Canceled);
            }

            let endpoint = self.resolve_endpoint()?;
            let body = Self::build_request_body(&req).map_err(|err| {
                LlmError::Stream(format!(
                    "failed to serialize Chat Completions request body: {err}"
                ))
            })?;
            let session_header = HeaderValue::from_str(&req.session_id).map_err(|err| {
                LlmError::Config(format!("invalid x-session-id header value: {err}"))
            })?;
            let auth_header = match self.cfg.api_key.as_deref().map(str::trim) {
                Some(key) if !key.is_empty() => {
                    let value = HeaderValue::from_str(&format!("Bearer {key}")).map_err(|err| {
                        LlmError::Config(format!("invalid Authorization header value: {err}"))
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
            let mut attempt = 1u32;
            loop {
                if cancel.is_cancelled() {
                    return Err(LlmError::Canceled);
                }
                let mut builder = client
                    .post(&endpoint)
                    .header(CONTENT_TYPE, "application/json")
                    .header(ACCEPT, "text/event-stream")
                    .header("x-session-id", session_header.clone())
                    .body(body.clone());
                if let Some(auth) = &auth_header {
                    builder = builder.header(AUTHORIZATION, auth.clone());
                }

                let response = tokio::select! {
                    _ = cancel.cancelled() => return Err(LlmError::Canceled),
                    result = builder.send() => result,
                }
                .map_err(LlmError::Transport)?;
                let status = response.status();
                if status.is_success() {
                    let state = ChatSseStreamState {
                        events: sse_event_stream(response, cancel.clone()),
                        cancel: cancel.clone(),
                        response_id: None,
                        created_response_id: None,
                        local_prefix: next_chat_stream_id(),
                        pending_events: VecDeque::new(),
                        item_order: Vec::new(),
                        text: String::new(),
                        reasoning: String::new(),
                        tool_calls: BTreeMap::new(),
                        usage: NormalizedUsage::default(),
                        saw_finish: false,
                        completed: false,
                        terminated: false,
                        cancel_reported: false,
                    };
                    return Ok(build_chat_event_stream(state));
                }

                let retry_after_ms = parse_retry_after_ms(response.headers());
                let body_bytes = tokio::select! {
                    _ = cancel.cancelled() => return Err(LlmError::Canceled),
                    result = response.bytes() => result,
                }
                .map_err(LlmError::Transport)?;
                let body_text = String::from_utf8_lossy(&body_bytes);
                let (code, message) = parse_error_body(&body_text, status.as_u16());
                let retryable = status.as_u16() == 429 || status.is_server_error();
                if retryable && attempt < total_attempts {
                    let delay_ms = backoff_delay_ms(attempt, retry_after_ms);
                    tracing::debug!(
                        target: "rworker_llm",
                        status = status.as_u16(),
                        attempt,
                        delay_ms,
                        "retrying Chat Completions request after retryable HTTP status"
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChatItemKey {
    Reasoning,
    Message,
    ToolCall(u64),
}

#[derive(Debug)]
struct ChatToolCallState {
    item_id: String,
    call_id: String,
    name: String,
    arguments: String,
    announced: bool,
}

struct ChatSseStreamState {
    events: BoxStream<'static, Result<SseEvent, LlmError>>,
    cancel: CancellationToken,
    response_id: Option<String>,
    /// The response ID already emitted to core (or a local fallback) must remain stable.
    created_response_id: Option<String>,
    /// Item IDs must not change if a provider sends its response ID in a later chunk.
    local_prefix: String,
    pending_events: VecDeque<LlmStreamEvent>,
    item_order: Vec<ChatItemKey>,
    text: String,
    reasoning: String,
    tool_calls: BTreeMap<u64, ChatToolCallState>,
    usage: NormalizedUsage,
    saw_finish: bool,
    completed: bool,
    terminated: bool,
    cancel_reported: bool,
}

fn build_chat_event_stream(
    state: ChatSseStreamState,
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
                event = state.events.next() => event,
            };
            match next {
                None => {
                    if state.saw_finish && !state.completed {
                        if let Err(err) = complete_chat_stream(&mut state) {
                            state.terminated = true;
                            state.pending_events.clear();
                            return Some((Err(err), state));
                        }
                        if let Some(event) = state.pending_events.pop_front() {
                            return Some((Ok(event), state));
                        }
                        continue;
                    }
                    state.terminated = true;
                    if !state.completed {
                        return Some((
                            Err(LlmError::Stream(
                                "Chat Completions SSE stream ended before [DONE] or a terminal finish_reason"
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
                Some(Ok(event)) => match handle_chat_sse_event(&mut state, event) {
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

fn handle_chat_sse_event(state: &mut ChatSseStreamState, event: SseEvent) -> Result<(), LlmError> {
    let data = event.data.trim();
    if data.is_empty() {
        return Ok(());
    }
    if data == "[DONE]" {
        complete_chat_stream(state)?;
        return Ok(());
    }

    let value: Value = match serde_json::from_str(data) {
        Ok(value) => value,
        Err(err) => {
            if event.event == "ping" {
                tracing::trace!(target: "rworker_llm", "ignoring Chat Completions ping SSE event");
                return Ok(());
            }
            return Err(LlmError::Stream(format!(
                "invalid Chat Completions SSE JSON payload: {err}"
            )));
        }
    };
    if value.get("error").is_some() || value.get("type").and_then(Value::as_str) == Some("error") {
        let (code, message, retryable) = chat_api_error(&value);
        state.terminated = true;
        return Err(LlmError::ApiError {
            code,
            message,
            retryable,
        });
    }

    note_response_id(state, &value);
    if let Some(usage) = value.get("usage").filter(|usage| !usage.is_null()) {
        state.usage = parse_chat_usage(usage);
    }
    let Some(choices) = value.get("choices").and_then(Value::as_array) else {
        return Ok(());
    };
    for choice in choices {
        let choice_index = choice.get("index").and_then(Value::as_u64).unwrap_or(0);
        if choice_index != 0 {
            tracing::debug!(
                target: "rworker_llm",
                choice_index,
                "ignoring additional Chat Completions choice (n > 1 is not requested)"
            );
            continue;
        }
        let delta = choice.get("delta").or_else(|| choice.get("message"));
        if let Some(delta) = delta {
            consume_chat_delta(state, delta)?;
        }
        if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
            match reason {
                "length" | "content_filter" => {
                    state.terminated = true;
                    return Err(LlmError::ApiError {
                        code: Some("incomplete".to_string()),
                        message: format!("Chat Completions response incomplete: {reason}"),
                        retryable: false,
                    });
                }
                _ => state.saw_finish = true,
            }
        }
    }
    Ok(())
}

fn note_response_id(state: &mut ChatSseStreamState, value: &Value) {
    if state.response_id.is_none() {
        if let Some(id) = value
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
        {
            state.response_id = Some(id.to_string());
        }
    }
    ensure_chat_response_created(state);
}

fn ensure_chat_response_created(state: &mut ChatSseStreamState) {
    if state.created_response_id.is_none() {
        let id = state
            .response_id
            .clone()
            .unwrap_or_else(|| state.local_prefix.clone());
        state.created_response_id = Some(id.clone());
        state
            .pending_events
            .push_back(LlmStreamEvent::ResponseCreated { response_id: id });
    }
}

fn consume_chat_delta(state: &mut ChatSseStreamState, delta: &Value) -> Result<(), LlmError> {
    if let Some(content) = delta.get("content") {
        let text = chat_text_content(content)?;
        append_chat_text(state, &text);
    }
    if let Some(refusal) = delta.get("refusal").and_then(Value::as_str) {
        append_chat_text(state, refusal);
    }

    let reasoning = delta
        .get("reasoning_content")
        .or_else(|| delta.get("reasoning"))
        .map(chat_text_content)
        .transpose()?
        .unwrap_or_default();
    if !reasoning.is_empty() {
        mark_chat_item(state, ChatItemKey::Reasoning);
        state.reasoning.push_str(&reasoning);
        state
            .pending_events
            .push_back(LlmStreamEvent::ReasoningDelta {
                item_id: chat_item_id(state, "rs"),
                delta: reasoning,
            });
    }

    if let Some(tool_calls) = delta.get("tool_calls").and_then(Value::as_array) {
        for tool_call in tool_calls {
            consume_tool_call_delta(state, tool_call)?;
        }
    }
    Ok(())
}

fn append_chat_text(state: &mut ChatSseStreamState, text: &str) {
    if text.is_empty() {
        return;
    }
    mark_chat_item(state, ChatItemKey::Message);
    state.text.push_str(text);
    state.pending_events.push_back(LlmStreamEvent::TextDelta {
        item_id: chat_item_id(state, "msg"),
        delta: text.to_string(),
    });
}

fn chat_text_content(value: &Value) -> Result<String, LlmError> {
    match value {
        Value::Null => Ok(String::new()),
        Value::String(text) => Ok(text.clone()),
        Value::Array(parts) => {
            let mut output = String::new();
            for part in parts {
                if let Some(text) = part.get("text").and_then(Value::as_str) {
                    output.push_str(text);
                }
            }
            Ok(output)
        }
        Value::Object(object) => Ok(object
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string()),
        _ => Err(LlmError::Stream(
            "Chat Completions delta text field must be a string, array, object, or null"
                .to_string(),
        )),
    }
}

fn consume_tool_call_delta(
    state: &mut ChatSseStreamState,
    tool_call: &Value,
) -> Result<(), LlmError> {
    let index = tool_call
        .get("index")
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            LlmError::Stream("Chat Completions tool_call delta missing index".to_string())
        })?;
    let provider_id = tool_call
        .get("id")
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty());
    let function = tool_call.get("function");
    let name = function
        .and_then(|function| function.get("name"))
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty());
    let arguments = function
        .and_then(|function| function.get("arguments"))
        .and_then(Value::as_str)
        .unwrap_or_default();
    let key = ChatItemKey::ToolCall(index);
    mark_chat_item(state, key);

    if !state.tool_calls.contains_key(&index) {
        let call_id = provider_id
            .map(str::to_string)
            .unwrap_or_else(|| format!("{}_call_{index}", chat_item_id(state, "chat")));
        state.tool_calls.insert(
            index,
            ChatToolCallState {
                item_id: format!("{}_{index}", chat_item_id(state, "fc")),
                call_id,
                name: String::new(),
                arguments: String::new(),
                announced: false,
            },
        );
    }
    let call = state
        .tool_calls
        .get_mut(&index)
        .expect("inserted tool call");
    if !call.announced {
        if let Some(id) = provider_id {
            call.call_id = id.to_string();
        }
        if let Some(name) = name {
            call.name = name.to_string();
        }
    }
    call.arguments.push_str(arguments);

    if !call.announced && !call.name.is_empty() {
        call.announced = true;
        state
            .pending_events
            .push_back(LlmStreamEvent::FunctionCallAdded {
                item_id: call.item_id.clone(),
                call_id: call.call_id.clone(),
                name: call.name.clone(),
            });
        if !call.arguments.is_empty() {
            state
                .pending_events
                .push_back(LlmStreamEvent::FunctionCallArgsDelta {
                    item_id: call.item_id.clone(),
                    call_id: call.call_id.clone(),
                    delta: call.arguments.clone(),
                });
        }
    } else if call.announced && !arguments.is_empty() {
        state
            .pending_events
            .push_back(LlmStreamEvent::FunctionCallArgsDelta {
                item_id: call.item_id.clone(),
                call_id: call.call_id.clone(),
                delta: arguments.to_string(),
            });
    }
    Ok(())
}

fn mark_chat_item(state: &mut ChatSseStreamState, key: ChatItemKey) {
    if !state.item_order.contains(&key) {
        state.item_order.push(key);
    }
}

fn chat_item_id(state: &ChatSseStreamState, prefix: &str) -> String {
    format!("{prefix}_{}_0", state.local_prefix)
}

fn complete_chat_stream(state: &mut ChatSseStreamState) -> Result<(), LlmError> {
    if state.completed {
        return Ok(());
    }
    ensure_chat_response_created(state);
    for key in std::mem::take(&mut state.item_order) {
        match key {
            ChatItemKey::Reasoning => {
                if !state.reasoning.is_empty() {
                    let id = chat_item_id(state, "rs");
                    state.pending_events.push_back(LlmStreamEvent::ItemDone(
                        AssistantItem::Reasoning {
                            id,
                            encrypted_content: None,
                            summary: vec![ReasoningSummaryPart {
                                kind: "summary_text".to_string(),
                                text: std::mem::take(&mut state.reasoning),
                            }],
                            status: Some("completed".to_string()),
                            extra: IndexMap::new(),
                        },
                    ));
                }
            }
            ChatItemKey::Message => {
                if !state.text.is_empty() {
                    let id = chat_item_id(state, "msg");
                    state.pending_events.push_back(LlmStreamEvent::ItemDone(
                        AssistantItem::Message {
                            id,
                            text: std::mem::take(&mut state.text),
                            status: Some("completed".to_string()),
                        },
                    ));
                }
            }
            ChatItemKey::ToolCall(index) => {
                let call = state.tool_calls.get(&index).ok_or_else(|| {
                    LlmError::Stream(format!("missing accumulated tool call {index}"))
                })?;
                if call.name.is_empty() {
                    return Err(LlmError::Stream(format!(
                        "Chat Completions tool_call {index} finished without function.name"
                    )));
                }
                let encoded = serde_json::to_string(&call.arguments).map_err(|err| {
                    LlmError::Stream(format!(
                        "failed to preserve Chat Completions tool arguments: {err}"
                    ))
                })?;
                let arguments_raw = RawValue::from_string(encoded).map_err(|err| {
                    LlmError::Stream(format!("invalid accumulated tool arguments: {err}"))
                })?;
                state.pending_events.push_back(LlmStreamEvent::ItemDone(
                    AssistantItem::FunctionCall {
                        id: call.item_id.clone(),
                        call_id: call.call_id.clone(),
                        name: call.name.clone(),
                        arguments_raw,
                    },
                ));
            }
        }
    }
    state.completed = true;
    state.terminated = true;
    state.pending_events.push_back(LlmStreamEvent::Completed {
        response_id: state
            .created_response_id
            .clone()
            .unwrap_or_else(|| state.local_prefix.clone()),
        usage: state.usage.clone(),
    });
    Ok(())
}

fn parse_chat_usage(usage: &Value) -> NormalizedUsage {
    let input_tokens = usage
        .get("prompt_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cached_input_tokens = usage
        .pointer("/prompt_tokens_details/cached_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let output_tokens = usage
        .get("completion_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let reasoning_tokens = usage
        .pointer("/completion_tokens_details/reasoning_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    NormalizedUsage {
        input_tokens,
        cached_input_tokens,
        output_tokens,
        reasoning_tokens,
        total_context_tokens: input_tokens,
        context_window_max_tokens: usage
            .get("context_window_max_tokens")
            .and_then(Value::as_u64),
    }
}

fn chat_api_error(value: &Value) -> (Option<String>, String, bool) {
    let error = value
        .get("error")
        .filter(|error| error.is_object())
        .unwrap_or(value);
    let code = error
        .get("code")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| {
            error
                .get("code")
                .and_then(Value::as_u64)
                .map(|n| n.to_string())
        })
        .or_else(|| {
            error
                .get("type")
                .and_then(Value::as_str)
                .map(str::to_string)
        });
    let message = error
        .get("message")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| match code.as_deref() {
            Some(code) => format!("Chat Completions API error ({code})"),
            None => "Chat Completions API error".to_string(),
        });
    let retryable = error
        .get("retryable")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    (code, message, retryable)
}

// ---------------------------------------------------------------------------
// Request serialization: Chat message/tool shapes without re-encoding raw args
// ---------------------------------------------------------------------------

struct ChatRequestBody<'a> {
    req: &'a LlmRequest,
}

impl Serialize for ChatRequestBody<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let effort = effective_reasoning_effort(self.req);
        let entries = if effort.is_some() { 8 } else { 7 };
        let mut map = serializer.serialize_map(Some(entries))?;
        map.serialize_entry("model", &self.req.model)?;
        map.serialize_entry("messages", &ChatMessages(self.req))?;
        map.serialize_entry("tools", &ChatFunctionTools(self.req.tools_raw.as_ref()))?;
        map.serialize_entry("stream", &true)?;
        map.serialize_entry(
            "stream_options",
            &ChatStreamOptions {
                include_usage: true,
            },
        )?;
        map.serialize_entry("store", &false)?;
        map.serialize_entry("prompt_cache_key", &self.req.session_id)?;
        if let Some(effort) = effort {
            map.serialize_entry("reasoning_effort", effort)?;
        }
        map.end()
    }
}

#[derive(Serialize)]
struct ChatStreamOptions {
    include_usage: bool,
}

struct ChatMessages<'a>(&'a LlmRequest);

impl Serialize for ChatMessages<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(None)?;
        seq.serialize_element(&ChatSystemMessage(&self.0.instructions))?;
        for entry in &self.0.history {
            match entry {
                TurnEntry::User { content, .. } => {
                    seq.serialize_element(&ChatUserMessage(content))?;
                }
                TurnEntry::Assistant { items, .. } => {
                    // Responses reasoning items (including encrypted content) have no
                    // portable Chat message representation and are intentionally omitted.
                    let has_visible_output = items.iter().any(|item| {
                        matches!(
                            item,
                            AssistantItem::Message { .. } | AssistantItem::FunctionCall { .. }
                        )
                    });
                    if has_visible_output {
                        seq.serialize_element(&ChatAssistantMessage(items))?;
                    }
                }
                TurnEntry::ToolBatchResult { results, .. } => {
                    for result in results {
                        seq.serialize_element(&ChatToolResultMessage(result))?;
                    }
                }
            }
        }
        seq.end()
    }
}

struct ChatSystemMessage<'a>(&'a str);

impl Serialize for ChatSystemMessage<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(2))?;
        map.serialize_entry("role", "system")?;
        map.serialize_entry("content", self.0)?;
        map.end()
    }
}

struct ChatUserMessage<'a>(&'a [UserContentPart]);

impl Serialize for ChatUserMessage<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(2))?;
        map.serialize_entry("role", "user")?;
        map.serialize_entry("content", &ChatUserContent(self.0))?;
        map.end()
    }
}

struct ChatUserContent<'a>(&'a [UserContentPart]);

impl Serialize for ChatUserContent<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
        for part in self.0 {
            seq.serialize_element(&ChatUserPart(part))?;
        }
        seq.end()
    }
}

struct ChatUserPart<'a>(&'a UserContentPart);

impl Serialize for ChatUserPart<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.0 {
            UserContentPart::Text { text } => {
                let mut map = serializer.serialize_map(Some(2))?;
                map.serialize_entry("type", "text")?;
                map.serialize_entry("text", text)?;
                map.end()
            }
            UserContentPart::Image {
                mime_type,
                data_base64,
            } => {
                let url = format!("data:{mime_type};base64,{data_base64}");
                let mut map = serializer.serialize_map(Some(2))?;
                map.serialize_entry("type", "image_url")?;
                map.serialize_entry("image_url", &ChatImageUrl { url: &url })?;
                map.end()
            }
        }
    }
}

#[derive(Serialize)]
struct ChatImageUrl<'a> {
    url: &'a str,
}

struct ChatAssistantMessage<'a>(&'a [AssistantItem]);

impl Serialize for ChatAssistantMessage<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let text = self
            .0
            .iter()
            .filter_map(|item| match item {
                AssistantItem::Message { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n");
        let tool_count = self
            .0
            .iter()
            .filter(|item| matches!(item, AssistantItem::FunctionCall { .. }))
            .count();
        let entries = 2 + usize::from(tool_count > 0);
        let mut map = serializer.serialize_map(Some(entries))?;
        map.serialize_entry("role", "assistant")?;
        if text.is_empty() {
            map.serialize_entry("content", &Value::Null)?;
        } else {
            map.serialize_entry("content", &text)?;
        }
        if tool_count > 0 {
            map.serialize_entry("tool_calls", &ChatReplayToolCalls(self.0))?;
        }
        map.end()
    }
}

struct ChatReplayToolCalls<'a>(&'a [AssistantItem]);

impl Serialize for ChatReplayToolCalls<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(None)?;
        for item in self.0 {
            if let AssistantItem::FunctionCall {
                call_id,
                name,
                arguments_raw,
                ..
            } = item
            {
                seq.serialize_element(&ChatReplayToolCall {
                    call_id,
                    name,
                    arguments_raw: arguments_raw.as_ref(),
                })?;
            }
        }
        seq.end()
    }
}

struct ChatReplayToolCall<'a> {
    call_id: &'a str,
    name: &'a str,
    arguments_raw: &'a RawValue,
}

impl Serialize for ChatReplayToolCall<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(3))?;
        map.serialize_entry("id", self.call_id)?;
        map.serialize_entry("type", "function")?;
        map.serialize_entry(
            "function",
            &ChatReplayFunction {
                name: self.name,
                arguments_raw: self.arguments_raw,
            },
        )?;
        map.end()
    }
}

struct ChatReplayFunction<'a> {
    name: &'a str,
    arguments_raw: &'a RawValue,
}

impl Serialize for ChatReplayFunction<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(2))?;
        map.serialize_entry("name", self.name)?;
        map.serialize_entry("arguments", self.arguments_raw)?;
        map.end()
    }
}

struct ChatToolResultMessage<'a>(&'a rworker_wire::ToolCallOutput);

impl Serialize for ChatToolResultMessage<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(3))?;
        map.serialize_entry("role", "tool")?;
        map.serialize_entry("tool_call_id", &self.0.call_id)?;
        map.serialize_entry("content", &self.0.content)?;
        map.end()
    }
}

struct ChatFunctionTools<'a>(&'a RawValue);

impl Serialize for ChatFunctionTools<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let tools: Vec<Box<RawValue>> = serde_json::from_str(self.0.get()).map_err(|err| {
            serde::ser::Error::custom(format!("invalid frozen tools array: {err}"))
        })?;
        let mut seq = serializer.serialize_seq(Some(tools.len()))?;
        for tool in tools {
            seq.serialize_element(&ChatFunctionTool(tool))?;
        }
        seq.end()
    }
}

struct ChatFunctionTool(Box<RawValue>);

impl Serialize for ChatFunctionTool {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut fields: IndexMap<String, Box<RawValue>> =
            serde_json::from_str(self.0.get()).map_err(serde::ser::Error::custom)?;
        if fields.contains_key("function") {
            return self.0.serialize(serializer);
        }
        let kind = fields.shift_remove("type");
        if let Some(kind) = kind {
            let kind: String =
                serde_json::from_str(kind.get()).map_err(serde::ser::Error::custom)?;
            if kind != "function" {
                return Err(serde::ser::Error::custom(format!(
                    "unsupported frozen tool type: {kind}"
                )));
            }
        }
        if !fields.contains_key("name") || !fields.contains_key("parameters") {
            return Err(serde::ser::Error::custom(
                "frozen Chat function tool must contain name and parameters",
            ));
        }
        let mut map = serializer.serialize_map(Some(2))?;
        map.serialize_entry("type", "function")?;
        map.serialize_entry("function", &RawObject(fields))?;
        map.end()
    }
}

struct RawObject(IndexMap<String, Box<RawValue>>);

impl Serialize for RawObject {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (key, value) in &self.0 {
            map.serialize_entry(key, value.as_ref())?;
        }
        map.end()
    }
}
