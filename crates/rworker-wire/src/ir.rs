use std::fmt;

use indexmap::IndexMap;
use serde::de::{self, Deserializer};
use serde::ser::{SerializeMap, Serializer};
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;

/// User message content part.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum UserContentPart {
    Text {
        text: String,
    },
    Image {
        mime_type: String,
        data_base64: String,
    },
}

/// Reasoning summary entry returned by OpenAI Responses API.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReasoningSummaryPart {
    #[serde(rename = "type")]
    pub kind: String,
    pub text: String,
}

/// Closed tool call output recorded in `TurnEntry::ToolBatchResult`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ToolCallOutput {
    pub call_id: String,
    pub tool_name: String,
    pub content: String,
    #[serde(default)]
    pub is_error: bool,
    #[serde(default)]
    pub truncated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spill_path: Option<String>,
}

/// Normalized token usage (camelCase on the wire per IPC/IR contract).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct NormalizedUsage {
    pub input_tokens: u64,
    pub cached_input_tokens: u64,
    pub output_tokens: u64,
    #[serde(default)]
    pub reasoning_tokens: u64,
    pub total_context_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_window_max_tokens: Option<u64>,
}

impl NormalizedUsage {
    /// Returns cached input percentage (`0.0..=100.0`) when prompt tokens are non-zero.
    pub fn cache_hit_pct(&self) -> Option<f64> {
        let denom = if self.input_tokens > 0 {
            self.input_tokens
        } else {
            self.total_context_tokens
        };
        if denom == 0 {
            None
        } else {
            Some((self.cached_input_tokens as f64 / denom as f64) * 100.0)
        }
    }
}

/// Single item emitted by an assistant turn.
///
/// Implements manual `Serialize`/`Deserialize` over `IndexMap<String, Box<RawValue>>`
/// so `arguments_raw` and insertion-ordered `Reasoning.extra` remain byte-faithful
/// with zero `serde::__private::de::Content` buffering.
#[derive(Debug, Clone)]
pub enum AssistantItem {
    Reasoning {
        id: String,
        encrypted_content: Option<String>,
        summary: Vec<ReasoningSummaryPart>,
        status: Option<String>,
        extra: IndexMap<String, Box<RawValue>>,
    },
    Message {
        id: String,
        text: String,
        status: Option<String>,
    },
    FunctionCall {
        id: String,
        call_id: String,
        name: String,
        arguments_raw: Box<RawValue>,
    },
}

impl AssistantItem {
    /// Decodes a raw JSON string literal (as sent in OpenAI Responses `arguments`) into a `String`.
    pub fn decode_arguments_json_str(raw: &RawValue) -> Result<String, serde_json::Error> {
        serde_json::from_str::<String>(raw.get())
    }
}

fn take_required<T: for<'de> Deserialize<'de>, E: de::Error>(
    map: &mut IndexMap<String, Box<RawValue>>,
    field: &'static str,
) -> Result<T, E> {
    let raw = map
        .shift_remove(field)
        .ok_or_else(|| E::missing_field(field))?;
    serde_json::from_str::<T>(raw.get()).map_err(E::custom)
}

fn take_required_raw<E: de::Error>(
    map: &mut IndexMap<String, Box<RawValue>>,
    field: &'static str,
) -> Result<Box<RawValue>, E> {
    map.shift_remove(field)
        .ok_or_else(|| E::missing_field(field))
}

fn take_optional<T: for<'de> Deserialize<'de>, E: de::Error>(
    map: &mut IndexMap<String, Box<RawValue>>,
    field: &'static str,
) -> Result<Option<T>, E> {
    match map.shift_remove(field) {
        None => Ok(None),
        Some(raw) => serde_json::from_str::<Option<T>>(raw.get()).map_err(E::custom),
    }
}

fn take_default<T: for<'de> Deserialize<'de> + Default, E: de::Error>(
    map: &mut IndexMap<String, Box<RawValue>>,
    field: &'static str,
) -> Result<T, E> {
    match map.shift_remove(field) {
        None => Ok(T::default()),
        Some(raw) => serde_json::from_str::<Option<T>>(raw.get())
            .map(Option::unwrap_or_default)
            .map_err(E::custom),
    }
}

impl Serialize for AssistantItem {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            AssistantItem::Reasoning {
                id,
                encrypted_content,
                summary,
                status,
                extra,
            } => {
                let mut map = serializer.serialize_map(None)?;
                map.serialize_entry("type", "reasoning")?;
                map.serialize_entry("id", id)?;
                if let Some(enc) = encrypted_content {
                    map.serialize_entry("encrypted_content", enc)?;
                }
                map.serialize_entry("summary", summary)?;
                if let Some(st) = status {
                    map.serialize_entry("status", st)?;
                }
                for (k, v) in extra {
                    if matches!(
                        k.as_str(),
                        "type" | "id" | "encrypted_content" | "summary" | "status"
                    ) {
                        continue;
                    }
                    map.serialize_entry(k, v.as_ref())?;
                }
                map.end()
            }
            AssistantItem::Message { id, text, status } => {
                let mut map = serializer.serialize_map(None)?;
                map.serialize_entry("type", "message")?;
                map.serialize_entry("id", id)?;
                map.serialize_entry("text", text)?;
                if let Some(st) = status {
                    map.serialize_entry("status", st)?;
                }
                map.end()
            }
            AssistantItem::FunctionCall {
                id,
                call_id,
                name,
                arguments_raw,
            } => {
                let mut map = serializer.serialize_map(None)?;
                map.serialize_entry("type", "function_call")?;
                map.serialize_entry("id", id)?;
                map.serialize_entry("call_id", call_id)?;
                map.serialize_entry("name", name)?;
                map.serialize_entry("arguments_raw", arguments_raw.as_ref())?;
                map.end()
            }
        }
    }
}

impl<'de> Deserialize<'de> for AssistantItem {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut map = IndexMap::<String, Box<RawValue>>::deserialize(deserializer)?;
        let tag: String = take_required(&mut map, "type")?;
        match tag.as_str() {
            "reasoning" => {
                let id: String = take_required(&mut map, "id")?;
                let encrypted_content: Option<String> =
                    take_optional(&mut map, "encrypted_content")?;
                let summary: Vec<ReasoningSummaryPart> = take_default(&mut map, "summary")?;
                let status: Option<String> = take_optional(&mut map, "status")?;
                // Remaining entries retain insertion order and exact JSON bytes.
                Ok(AssistantItem::Reasoning {
                    id,
                    encrypted_content,
                    summary,
                    status,
                    extra: map,
                })
            }
            "message" => {
                let id: String = take_required(&mut map, "id")?;
                let text: String = take_required(&mut map, "text")?;
                let status: Option<String> = take_optional(&mut map, "status")?;
                Ok(AssistantItem::Message { id, text, status })
            }
            "function_call" => {
                let id: String = take_required(&mut map, "id")?;
                let call_id: String = take_required(&mut map, "call_id")?;
                let name: String = take_required(&mut map, "name")?;
                let arguments_raw: Box<RawValue> = take_required_raw(&mut map, "arguments_raw")?;
                Ok(AssistantItem::FunctionCall {
                    id,
                    call_id,
                    name,
                    arguments_raw,
                })
            }
            other => Err(de::Error::custom(format!(
                "unknown AssistantItem type: {other}"
            ))),
        }
    }
}

/// Top-level conversation entry persisted in JSONL and replayed to `/v1/responses`.
///
/// Implements manual `Serialize`/`Deserialize` over `IndexMap<String, Box<RawValue>>`
/// so nested `AssistantItem` raw values never pass through `serde::__private::de::Content`.
#[derive(Debug, Clone)]
pub enum TurnEntry {
    User {
        id: String,
        client_message_id: Option<String>,
        content: Vec<UserContentPart>,
        is_steer: bool,
        timestamp_ms: u64,
    },
    Assistant {
        id: String,
        turn_id: String,
        items: Vec<AssistantItem>,
        usage: Option<NormalizedUsage>,
        timestamp_ms: u64,
    },
    ToolBatchResult {
        id: String,
        turn_id: String,
        results: Vec<ToolCallOutput>,
        timestamp_ms: u64,
    },
}

impl Serialize for TurnEntry {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(None)?;
        match self {
            TurnEntry::User {
                id,
                client_message_id,
                content,
                is_steer,
                timestamp_ms,
            } => {
                map.serialize_entry("role", "user")?;
                map.serialize_entry("id", id)?;
                if let Some(cid) = client_message_id {
                    map.serialize_entry("client_message_id", cid)?;
                }
                map.serialize_entry("content", content)?;
                map.serialize_entry("is_steer", is_steer)?;
                map.serialize_entry("timestamp_ms", timestamp_ms)?;
            }
            TurnEntry::Assistant {
                id,
                turn_id,
                items,
                usage,
                timestamp_ms,
            } => {
                map.serialize_entry("role", "assistant")?;
                map.serialize_entry("id", id)?;
                map.serialize_entry("turn_id", turn_id)?;
                map.serialize_entry("items", items)?;
                if let Some(u) = usage {
                    map.serialize_entry("usage", u)?;
                }
                map.serialize_entry("timestamp_ms", timestamp_ms)?;
            }
            TurnEntry::ToolBatchResult {
                id,
                turn_id,
                results,
                timestamp_ms,
            } => {
                map.serialize_entry("role", "tool_batch_result")?;
                map.serialize_entry("id", id)?;
                map.serialize_entry("turn_id", turn_id)?;
                map.serialize_entry("results", results)?;
                map.serialize_entry("timestamp_ms", timestamp_ms)?;
            }
        }
        map.end()
    }
}

impl<'de> Deserialize<'de> for TurnEntry {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut map = IndexMap::<String, Box<RawValue>>::deserialize(deserializer)?;
        let role: String = take_required(&mut map, "role")?;
        match role.as_str() {
            "user" => {
                let id: String = take_required(&mut map, "id")?;
                let client_message_id: Option<String> =
                    take_optional(&mut map, "client_message_id")?;
                let content: Vec<UserContentPart> = take_default(&mut map, "content")?;
                let is_steer: bool = take_default(&mut map, "is_steer")?;
                let timestamp_ms: u64 = take_default(&mut map, "timestamp_ms")?;
                Ok(TurnEntry::User {
                    id,
                    client_message_id,
                    content,
                    is_steer,
                    timestamp_ms,
                })
            }
            "assistant" => {
                let id: String = take_required(&mut map, "id")?;
                let turn_id: String = take_required(&mut map, "turn_id")?;
                let items: Vec<AssistantItem> = take_default(&mut map, "items")?;
                let usage: Option<NormalizedUsage> = take_optional(&mut map, "usage")?;
                let timestamp_ms: u64 = take_default(&mut map, "timestamp_ms")?;
                Ok(TurnEntry::Assistant {
                    id,
                    turn_id,
                    items,
                    usage,
                    timestamp_ms,
                })
            }
            "tool_batch_result" => {
                let id: String = take_required(&mut map, "id")?;
                let turn_id: String = take_required(&mut map, "turn_id")?;
                let results: Vec<ToolCallOutput> = take_default(&mut map, "results")?;
                let timestamp_ms: u64 = take_default(&mut map, "timestamp_ms")?;
                Ok(TurnEntry::ToolBatchResult {
                    id,
                    turn_id,
                    results,
                    timestamp_ms,
                })
            }
            other => Err(de::Error::custom(format!("unknown TurnEntry role: {other}"))),
        }
    }
}

// Keep unused-import-free even if downstream inspects via Display formatting helpers.
impl fmt::Display for UserContentPart {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            UserContentPart::Text { text } => f.write_str(text),
            UserContentPart::Image { mime_type, .. } => write!(f, "[image:{mime_type}]"),
        }
    }
}
