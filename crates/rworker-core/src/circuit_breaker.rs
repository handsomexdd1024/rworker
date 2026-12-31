//! Consecutive identical-call failure circuit breaker.

use std::collections::{BTreeMap, HashMap};

use rworker_wire::AssistantItem;
use serde_json::value::RawValue;
use serde_json::Value;
use sha2::{Digest, Sha256};

/// Tracks consecutive failures of identical `(tool_name, canonical_args_hash)` calls.
#[derive(Debug, Default, Clone)]
pub struct CircuitBreaker {
    streaks: HashMap<(String, [u8; 32]), u32>,
}

impl CircuitBreaker {
    pub const THRESHOLD: u32 = 3;
    pub const MESSAGE: &'static str = "[HARNESS CIRCUIT BREAKER] Identical tool call failed 3 times consecutively. Stop repeating it; inspect preconditions or report a blocker.";

    pub fn new() -> Self {
        Self::default()
    }

    /// Computes a canonical SHA-256 hash of a tool call's raw JSON arguments.
    ///
    /// Decodes the outer JSON string literal (Responses API wire format), parses
    /// the inner JSON value, recursively sorts object keys via `BTreeMap`,
    /// compact-serializes, and hashes with SHA-256. Falls back to hashing the
    /// trimmed raw string if parsing fails.
    pub fn canonical_args_hash(raw: &RawValue) -> [u8; 32] {
        let canonical = match AssistantItem::decode_arguments_json_str(raw) {
            Ok(inner) => match serde_json::from_str::<Value>(&inner) {
                Ok(val) => {
                    let sorted = sort_json_value(val);
                    serde_json::to_string(&sorted).unwrap_or_else(|_| inner.trim().to_string())
                }
                Err(_) => inner.trim().to_string(),
            },
            Err(_) => match serde_json::from_str::<Value>(raw.get()) {
                Ok(val) => {
                    let sorted = sort_json_value(val);
                    serde_json::to_string(&sorted).unwrap_or_else(|_| raw.get().trim().to_string())
                }
                Err(_) => raw.get().trim().to_string(),
            },
        };
        let digest = Sha256::digest(canonical.as_bytes());
        let mut out = [0u8; 32];
        out.copy_from_slice(&digest);
        out
    }

    /// Computes a canonical SHA-256 hash of a parsed JSON value.
    pub fn canonical_value_hash(val: &Value) -> [u8; 32] {
        let sorted = sort_json_value(val.clone());
        let canonical = serde_json::to_string(&sorted).unwrap_or_else(|_| val.to_string());
        let digest = Sha256::digest(canonical.as_bytes());
        let mut out = [0u8; 32];
        out.copy_from_slice(&digest);
        out
    }

    /// Records the outcome of a tool call. Resets the streak to 0 on success,
    /// increments on failure, and returns `true` when the failure streak reaches
    /// or exceeds [`Self::THRESHOLD`].
    pub fn record(&mut self, tool: &str, raw: &RawValue, is_err: bool) -> bool {
        self.record_effective(tool, raw, None, is_err)
    }

    /// Records the outcome of a tool call using `override_input` (e.g., from an
    /// approval override) when present, falling back to `raw`.
    pub fn record_effective(
        &mut self,
        tool: &str,
        raw: &RawValue,
        override_input: Option<&Value>,
        is_err: bool,
    ) -> bool {
        let hash = match override_input {
            Some(val) => Self::canonical_value_hash(val),
            None => Self::canonical_args_hash(raw),
        };
        let key = (tool.to_string(), hash);
        if !is_err {
            self.streaks.remove(&key);
            return false;
        }
        let streak = self.streaks.entry(key).or_insert(0);
        *streak = streak.saturating_add(1);
        *streak >= Self::THRESHOLD
    }

    /// Clears all recorded failure streaks.
    pub fn reset(&mut self) {
        self.streaks.clear();
    }
}

fn sort_json_value(val: Value) -> Value {
    match val {
        Value::Object(map) => {
            let sorted: BTreeMap<String, Value> = map
                .into_iter()
                .map(|(k, v)| (k, sort_json_value(v)))
                .collect();
            let mut out = serde_json::Map::with_capacity(sorted.len());
            for (k, v) in sorted {
                out.insert(k, v);
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.into_iter().map(sort_json_value).collect()),
        other => other,
    }
}
