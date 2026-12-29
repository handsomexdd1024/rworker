//! Turn and session metric formatting and UTC timestamp helpers.

use std::time::{SystemTime, UNIX_EPOCH};

use rworker_wire::{IpcMetric, NormalizedUsage};

/// Returns current wall-clock time in milliseconds since the Unix epoch.
pub fn now_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Formats a Unix-epoch timestamp (milliseconds) as RFC 3339 UTC (`YYYY-MM-DDTHH:MM:SSZ`).
pub fn format_timestamp_iso8601(ms: u64) -> String {
    let total_secs = ms / 1000;
    let secs_of_day = total_secs % 86_400;
    let days = (total_secs / 86_400) as i64;
    let (year, month, day) = civil_from_days(days);
    let hour = secs_of_day / 3600;
    let minute = (secs_of_day % 3600) / 60;
    let second = secs_of_day % 60;
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

/// Returns current UTC timestamp formatted as RFC 3339.
pub fn timestamp_iso8601() -> String {
    format_timestamp_iso8601(now_millis())
}

// Howard Hinnant's civil_from_days algorithm (exact proleptic Gregorian calendar).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    (year, m as u32, d as u32)
}

/// Formats elapsed milliseconds per contract §5.
pub fn format_elapsed(ms: u64) -> String {
    if ms < 50 {
        "<0.1s".to_string()
    } else if ms < 60_000 {
        format!("{:.1}s", ms as f64 / 1000.0)
    } else {
        let total_secs = ms / 1000;
        let minutes = total_secs / 60;
        let seconds = total_secs % 60;
        format!("{minutes}m {seconds}s")
    }
}

/// Formats token counts compactly per contract §5.
pub fn format_tokens(count: u64) -> String {
    if count < 1_000 {
        count.to_string()
    } else if count < 1_000_000 {
        format!("{:.1}K", count as f64 / 1_000.0)
    } else {
        format!("{:.1}M", count as f64 / 1_000_000.0)
    }
}

/// Formats per-turn metrics (`Model`, `Elapsed`, `Tokens`, `Cache`).
///
/// Marks `Cache` with `tone: "warning"` when cache hit rate is `< 50.0%` on a
/// warm turn (`turn_index >= 2 && total_context_tokens >= 1024`).
pub fn format_turn_metrics(
    model: &str,
    elapsed_ms: u64,
    usage: &NormalizedUsage,
    turn_index: u64,
) -> Vec<IpcMetric> {
    let mut metrics = vec![
        IpcMetric {
            label: "Model".to_string(),
            value: model.to_string(),
            tone: None,
        },
        IpcMetric {
            label: "Elapsed".to_string(),
            value: format_elapsed(elapsed_ms),
            tone: None,
        },
        IpcMetric {
            label: "Tokens".to_string(),
            value: format!(
                "{} ↑ · {} ↓",
                format_tokens(usage.total_context_tokens),
                format_tokens(usage.output_tokens)
            ),
            tone: None,
        },
    ];

    if let Some(pct) = usage.cache_hit_pct() {
        let is_warm_low =
            turn_index >= 2 && usage.total_context_tokens >= 1024 && pct < 50.0;
        let tone = if is_warm_low { "warning" } else { "ok" };
        metrics.push(IpcMetric {
            label: "Cache".to_string(),
            value: format!("{pct:.1}%"),
            tone: Some(tone.to_string()),
        });
    }

    metrics
}

/// Formats cumulative session-level metrics (`Turns`, `Context`, `Tokens`, `Cache`).
pub fn format_session_metrics(
    turns: u64,
    context_tokens: u64,
    input_tokens: u64,
    cached_tokens: u64,
    output_tokens: u64,
) -> Vec<IpcMetric> {
    let mut metrics = vec![
        IpcMetric {
            label: "Turns".to_string(),
            value: turns.to_string(),
            tone: None,
        },
        IpcMetric {
            label: "Context".to_string(),
            value: format_tokens(context_tokens),
            tone: None,
        },
        IpcMetric {
            label: "Tokens".to_string(),
            value: format!(
                "{} ↑ · {} ↓",
                format_tokens(input_tokens),
                format_tokens(output_tokens)
            ),
            tone: None,
        },
    ];

    if input_tokens > 0 {
        let pct = (cached_tokens as f64 / input_tokens as f64) * 100.0;
        let tone = if turns >= 2 && input_tokens >= 1024 && pct < 50.0 {
            "warning"
        } else {
            "ok"
        };
        metrics.push(IpcMetric {
            label: "Cache".to_string(),
            value: format!("{pct:.1}%"),
            tone: Some(tone.to_string()),
        });
    }

    metrics
}
