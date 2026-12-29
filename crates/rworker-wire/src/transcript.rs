use indexmap::IndexMap;
use serde::de::{self, Deserializer};
use serde::ser::{SerializeMap, Serializer};
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;

use crate::ipc::IpcMetric;
use crate::ir::{NormalizedUsage, TurnEntry};

fn default_schema_version() -> u32 {
    1
}

/// Immutable session header stored as the first JSONL line of a transcript.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionHeader {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    pub session_id: String,
    pub cwd: String,
    pub model: String,
    pub created_at_ms: u64,
    pub frozen_system_prompt: String,
    pub frozen_tools_raw: Box<RawValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
}

/// Append-only JSONL record.
///
/// Implements manual `Serialize`/`Deserialize` over `IndexMap<String, Box<RawValue>>`
/// with zero `#[serde(tag)]` or `#[serde(flatten)]` so `frozen_tools_raw`,
/// `arguments_raw`, and `Reasoning.extra` stay byte-faithful across disk round-trips.
#[derive(Debug, Clone)]
pub enum TranscriptRecord {
    SessionHeader(SessionHeader),
    TurnEntry {
        entry: TurnEntry,
    },
    TurnMeta {
        turn_id: String,
        elapsed_ms: u64,
        usage: Option<NormalizedUsage>,
        metrics: Vec<IpcMetric>,
        timestamp_ms: u64,
    },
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

impl Serialize for TranscriptRecord {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(None)?;
        match self {
            TranscriptRecord::SessionHeader(header) => {
                map.serialize_entry("record_type", "session_header")?;
                map.serialize_entry("schema_version", &header.schema_version)?;
                map.serialize_entry("session_id", &header.session_id)?;
                map.serialize_entry("cwd", &header.cwd)?;
                map.serialize_entry("model", &header.model)?;
                map.serialize_entry("created_at_ms", &header.created_at_ms)?;
                map.serialize_entry("frozen_system_prompt", &header.frozen_system_prompt)?;
                map.serialize_entry("frozen_tools_raw", header.frozen_tools_raw.as_ref())?;
                if let Some(title) = &header.title {
                    map.serialize_entry("title", title)?;
                }
            }
            TranscriptRecord::TurnEntry { entry } => {
                map.serialize_entry("record_type", "turn_entry")?;
                map.serialize_entry("entry", entry)?;
            }
            TranscriptRecord::TurnMeta {
                turn_id,
                elapsed_ms,
                usage,
                metrics,
                timestamp_ms,
            } => {
                map.serialize_entry("record_type", "turn_meta")?;
                map.serialize_entry("turn_id", turn_id)?;
                map.serialize_entry("elapsed_ms", elapsed_ms)?;
                if let Some(u) = usage {
                    map.serialize_entry("usage", u)?;
                }
                map.serialize_entry("metrics", metrics)?;
                map.serialize_entry("timestamp_ms", timestamp_ms)?;
            }
        }
        map.end()
    }
}

impl<'de> Deserialize<'de> for TranscriptRecord {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut map = IndexMap::<String, Box<RawValue>>::deserialize(deserializer)?;
        let record_type: String = take_required(&mut map, "record_type")?;
        match record_type.as_str() {
            "session_header" => {
                let schema_version: u32 = match map.shift_remove("schema_version") {
                    None => 1,
                    Some(raw) => serde_json::from_str::<u32>(raw.get()).map_err(de::Error::custom)?,
                };
                let session_id: String = take_required(&mut map, "session_id")?;
                let cwd: String = take_required(&mut map, "cwd")?;
                let model: String = take_required(&mut map, "model")?;
                let created_at_ms: u64 = take_required(&mut map, "created_at_ms")?;
                let frozen_system_prompt: String = take_required(&mut map, "frozen_system_prompt")?;
                let frozen_tools_raw: Box<RawValue> =
                    take_required_raw(&mut map, "frozen_tools_raw")?;
                let title: Option<String> = take_optional(&mut map, "title")?;
                Ok(TranscriptRecord::SessionHeader(SessionHeader {
                    schema_version,
                    session_id,
                    cwd,
                    model,
                    created_at_ms,
                    frozen_system_prompt,
                    frozen_tools_raw,
                    title,
                }))
            }
            "turn_entry" => {
                let entry: TurnEntry = take_required(&mut map, "entry")?;
                Ok(TranscriptRecord::TurnEntry { entry })
            }
            "turn_meta" => {
                let turn_id: String = take_required(&mut map, "turn_id")?;
                let elapsed_ms: u64 = take_required(&mut map, "elapsed_ms")?;
                let usage: Option<NormalizedUsage> = take_optional(&mut map, "usage")?;
                let metrics: Vec<IpcMetric> = take_default(&mut map, "metrics")?;
                let timestamp_ms: u64 = take_required(&mut map, "timestamp_ms")?;
                Ok(TranscriptRecord::TurnMeta {
                    turn_id,
                    elapsed_ms,
                    usage,
                    metrics,
                    timestamp_ms,
                })
            }
            other => Err(de::Error::custom(format!(
                "unknown TranscriptRecord record_type: {other}"
            ))),
        }
    }
}
