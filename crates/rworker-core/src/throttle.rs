//! Snapshot coalescing throttle (30-50ms window, default 40ms) for streaming
//! `assistant_message`, `reasoning`, and `bash` updates.

use std::collections::HashMap;
use std::time::{Duration, Instant};

/// Default snapshot throttle interval (milliseconds).
pub const DEFAULT_THROTTLE_INTERVAL_MS: u64 = 40;

/// Coalesces high-frequency streaming updates per item ID.
///
/// The first update for an item is emitted immediately so the UI shows live
/// progress right away; subsequent updates within `interval_ms` are coalesced
/// and flushed either when the interval elapses or on an explicit `flush_*`
/// call (start/done/tool/turn boundary).
#[derive(Debug)]
pub struct StreamThrottler {
    pub interval_ms: u64,
    last_emit: HashMap<String, Instant>,
    dirty: HashMap<String, String>,
}

impl Default for StreamThrottler {
    fn default() -> Self {
        Self::new(DEFAULT_THROTTLE_INTERVAL_MS)
    }
}

impl StreamThrottler {
    pub fn new(interval_ms: u64) -> Self {
        Self {
            interval_ms,
            last_emit: HashMap::new(),
            dirty: HashMap::new(),
        }
    }

    /// Records the latest snapshot for `item_id`. Returns `Some(snapshot)` if
    /// it should be emitted immediately, or `None` if coalesced into the buffer.
    pub fn offer(&mut self, item_id: &str, full_text: String) -> Option<String> {
        self.offer_at(item_id, full_text, Instant::now())
    }

    /// Same as [`Self::offer`] with an explicit timestamp (useful for deterministic tests).
    pub fn offer_at(
        &mut self,
        item_id: &str,
        full_text: String,
        now: Instant,
    ) -> Option<String> {
        let interval = Duration::from_millis(self.interval_ms);
        let should_emit = match self.last_emit.get(item_id) {
            None => true,
            Some(prev) => now.saturating_duration_since(*prev) >= interval,
        };
        if should_emit {
            self.last_emit.insert(item_id.to_string(), now);
            self.dirty.remove(item_id);
            Some(full_text)
        } else {
            self.dirty.insert(item_id.to_string(), full_text);
            None
        }
    }

    /// Returns all buffered updates whose throttle interval has elapsed.
    pub fn take_due(&mut self) -> Vec<(String, String)> {
        self.take_due_at(Instant::now())
    }

    /// Same as [`Self::take_due`] with an explicit timestamp.
    pub fn take_due_at(&mut self, now: Instant) -> Vec<(String, String)> {
        let interval = Duration::from_millis(self.interval_ms);
        let due_keys: Vec<String> = self
            .dirty
            .keys()
            .filter(|k| {
                self.last_emit
                    .get(*k)
                    .map(|prev| now.saturating_duration_since(*prev) >= interval)
                    .unwrap_or(true)
            })
            .cloned()
            .collect();
        let mut out = Vec::with_capacity(due_keys.len());
        for key in due_keys {
            if let Some(val) = self.dirty.remove(&key) {
                self.last_emit.insert(key.clone(), now);
                out.push((key, val));
            }
        }
        out
    }

    /// Forces emission of the latest buffered snapshot for `item_id` and clears it.
    pub fn flush_item(&mut self, item_id: &str) -> Option<String> {
        self.last_emit.remove(item_id);
        self.dirty.remove(item_id)
    }

    /// Flushes and clears every buffered snapshot across all items.
    pub fn flush_all(&mut self) -> Vec<(String, String)> {
        let out: Vec<(String, String)> = self.dirty.drain().collect();
        self.last_emit.clear();
        out
    }

    /// Returns the time remaining until the earliest pending dirty item becomes due.
    pub fn next_deadline(&self) -> Option<Instant> {
        let interval = Duration::from_millis(self.interval_ms);
        self.dirty
            .keys()
            .filter_map(|k| self.last_emit.get(k).map(|prev| *prev + interval))
            .min()
    }
}
