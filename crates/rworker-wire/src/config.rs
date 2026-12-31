use std::path::PathBuf;
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::error::WireError;
use crate::ipc::{IpcMode, IpcThinkingOption};
use crate::validate::validate_http_url;

pub const DEFAULT_UPSTREAM_BASE_URL: &str = "https://llmgw.byr.ink";
pub const DEFAULT_BILI_PROXY_URL: &str = "http://127.0.0.1:8787";
pub const DEFAULT_MODEL_ID: &str = "byr/deepseek-v4.1-flash-coder";
pub const DEFAULT_MODE_ID: &str = "ask";
pub const DEFAULT_THINKING_OPTION_ID: &str = "medium";
pub const CONFIG_FILE_NAME: &str = "config.json";

/// Wire protocol used for model requests.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum ApiProtocol {
    #[default]
    Responses,
    ChatCompletions,
    AnthropicMessages,
}

impl Serialize for ApiProtocol {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for ApiProtocol {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        raw.parse().map_err(serde::de::Error::custom)
    }
}

impl ApiProtocol {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Responses => "responses",
            Self::ChatCompletions => "chat-completions",
            Self::AnthropicMessages => "anthropic-messages",
        }
    }

    pub const fn endpoint_path(self) -> &'static str {
        match self {
            Self::Responses => "/v1/responses",
            Self::ChatCompletions => "/v1/chat/completions",
            Self::AnthropicMessages => "/v1/messages",
        }
    }
}

impl FromStr for ApiProtocol {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let normalized = raw.trim().to_ascii_lowercase().replace('_', "-");
        match normalized.as_str() {
            "responses" => Ok(Self::Responses),
            "chat" | "chat-completions" | "chatcompletions" => Ok(Self::ChatCompletions),
            "anthropic" | "anthropic-messages" | "messages" => Ok(Self::AnthropicMessages),
            _ => Err(format!(
                "unsupported API protocol '{}': expected responses, chat-completions, or anthropic-messages",
                raw.trim()
            )),
        }
    }
}

/// Canonicalizes a reasoning effort (or legacy thinking option id) to the
/// values accepted by OpenAI reasoning efforts and Anthropic adaptive effort.
///
/// Returns `None` for unknown values. `"off"` and empty strings normalize to
/// `"none"` for backwards compatibility with older option ids.
pub fn canonical_reasoning_effort(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "none" | "off" => Some("none"),
        "minimal" => Some("minimal"),
        "low" => Some("low"),
        "medium" => Some("medium"),
        "high" => Some("high"),
        "xhigh" => Some("xhigh"),
        "max" => Some("max"),
        _ => None,
    }
}

/// Default reasoning effort options advertised by OpenAI Responses models.
pub fn default_thinking_options() -> Vec<IpcThinkingOption> {
    vec![
        IpcThinkingOption {
            id: "none".to_string(),
            label: "Off".to_string(),
            description: None,
            is_default: None,
            metadata: None,
            effort: Some("none".to_string()),
            budget_tokens: None,
        },
        IpcThinkingOption {
            id: "low".to_string(),
            label: "Low".to_string(),
            description: None,
            is_default: None,
            metadata: None,
            effort: Some("low".to_string()),
            budget_tokens: None,
        },
        IpcThinkingOption {
            id: "medium".to_string(),
            label: "Medium".to_string(),
            description: None,
            is_default: Some(true),
            metadata: None,
            effort: Some("medium".to_string()),
            budget_tokens: None,
        },
        IpcThinkingOption {
            id: "high".to_string(),
            label: "High".to_string(),
            description: None,
            is_default: None,
            metadata: None,
            effort: Some("high".to_string()),
            budget_tokens: None,
        },
        IpcThinkingOption {
            id: "xhigh".to_string(),
            label: "Extra High".to_string(),
            description: None,
            is_default: None,
            metadata: None,
            effort: Some("xhigh".to_string()),
            budget_tokens: None,
        },
    ]
}

/// Default permission modes (`ask`, `auto`, `plan`).
pub fn default_modes() -> Vec<IpcMode> {
    vec![
        IpcMode {
            id: "ask".to_string(),
            label: "Ask".to_string(),
            description: None,
            icon: None,
            color_tier: None,
            permission_tier: Some("moderate".to_string()),
            is_unattended: Some(false),
        },
        IpcMode {
            id: "auto".to_string(),
            label: "Auto".to_string(),
            description: None,
            icon: None,
            color_tier: None,
            permission_tier: Some("dangerous".to_string()),
            is_unattended: Some(true),
        },
        IpcMode {
            id: "plan".to_string(),
            label: "Plan".to_string(),
            description: None,
            icon: None,
            color_tier: None,
            permission_tier: Some("planning".to_string()),
            is_unattended: Some(false),
        },
    ]
}

/// Strips trailing `/`, the selected full endpoint, or `/v1` to yield the upstream base URL.
fn normalize_upstream_base(raw: &str, protocol: ApiProtocol) -> Result<String, WireError> {
    validate_http_url(raw)?;
    let mut base = raw.trim().trim_end_matches('/');
    let selected_suffix = protocol.endpoint_path();
    for other in [
        ApiProtocol::Responses,
        ApiProtocol::ChatCompletions,
        ApiProtocol::AnthropicMessages,
    ] {
        let other_suffix = other.endpoint_path();
        if other != protocol && base.ends_with(other_suffix) {
            return Err(WireError::InvalidUrl(format!(
                "upstream ends with {other_suffix}, which is incompatible with apiProtocol '{}'",
                protocol.as_str()
            )));
        }
    }
    if let Some(stripped) = base.strip_suffix(selected_suffix) {
        base = stripped.trim_end_matches('/');
    } else if let Some(stripped) = base.strip_suffix("/v1") {
        base = stripped.trim_end_matches('/');
    }
    validate_http_url(base)?;
    Ok(base.to_string())
}

/// Resolves the selected OpenAI endpoint URL, optionally rewriting through `bili`.
///
/// Prevents double `/bili/` segments when `upstream` is already routed through `bili`
/// or when `bili` already ends with `/bili`.
pub fn resolve_api_endpoint(
    upstream: &str,
    bili: Option<&str>,
    protocol: ApiProtocol,
) -> Result<String, WireError> {
    let base = normalize_upstream_base(upstream, protocol)?;
    let endpoint_path = protocol.endpoint_path();
    match bili.map(str::trim).filter(|s| !s.is_empty()) {
        None => Ok(format!("{base}{endpoint_path}")),
        Some(raw_bili) => {
            validate_http_url(raw_bili)?;
            let bili_trim = raw_bili.trim_end_matches('/');
            let bili_prefix = if let Some(root) = bili_trim.strip_suffix("/bili") {
                format!("{}/bili", root.trim_end_matches('/'))
            } else {
                format!("{bili_trim}/bili")
            };
            let already_wrapped = format!("{bili_prefix}/");
            if base.starts_with(&already_wrapped) {
                Ok(format!("{base}{endpoint_path}"))
            } else {
                Ok(format!("{bili_prefix}/{base}{endpoint_path}"))
            }
        }
    }
}

/// Resolves an OpenAI Responses endpoint. Kept as the backward-compatible default.
pub fn resolve_responses_endpoint(upstream: &str, bili: Option<&str>) -> Result<String, WireError> {
    resolve_api_endpoint(upstream, bili, ApiProtocol::Responses)
}

/// Resolves an OpenAI Chat Completions endpoint.
pub fn resolve_chat_completions_endpoint(
    upstream: &str,
    bili: Option<&str>,
) -> Result<String, WireError> {
    resolve_api_endpoint(upstream, bili, ApiProtocol::ChatCompletions)
}

/// Resolves an Anthropic Messages endpoint.
pub fn resolve_anthropic_messages_endpoint(
    upstream: &str,
    bili: Option<&str>,
) -> Result<String, WireError> {
    resolve_api_endpoint(upstream, bili, ApiProtocol::AnthropicMessages)
}

/// Returns true if `url` targets a loopback host (`localhost`, `127.0.0.0/8`, or `::1`).
pub fn is_loopback_url(url: &str) -> bool {
    let trimmed = url.trim();
    let Some(rest) = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
    else {
        return false;
    };
    let authority = rest.split(&['/', '?', '#'][..]).next().unwrap_or_default();
    let host_port = authority
        .rsplit_once('@')
        .map(|(_, h)| h)
        .unwrap_or(authority);
    let host = if let Some(bracketed) = host_port.strip_prefix('[') {
        bracketed.split(']').next().unwrap_or_default()
    } else {
        host_port.split(':').next().unwrap_or_default()
    };

    if host.eq_ignore_ascii_case("localhost") || host == "::1" {
        return true;
    }

    if let Ok(ip) = host.parse::<std::net::IpAddr>() {
        return ip.is_loopback();
    }
    false
}

fn absolute_env_path(name: &str) -> Option<PathBuf> {
    let raw = std::env::var_os(name)?;
    if raw.is_empty() {
        return None;
    }
    let path = PathBuf::from(raw);
    // XDG Base Directory specification: relative paths in XDG_* variables
    // must be ignored.
    path.is_absolute().then_some(path)
}

/// Returns the default XDG configuration directory for rworker:
/// `$XDG_CONFIG_HOME/rworker` (when absolute), otherwise
/// `$HOME/.config/rworker` (or `%APPDATA%\rworker` on Windows).
pub fn default_config_dir() -> PathBuf {
    if let Some(xdg) = absolute_env_path("XDG_CONFIG_HOME") {
        return xdg.join("rworker");
    }
    if let Some(home) = absolute_env_path("HOME") {
        return home.join(".config").join("rworker");
    }
    #[cfg(windows)]
    if let Some(app_data) = absolute_env_path("APPDATA") {
        return app_data.join("rworker");
    }
    std::env::temp_dir().join("rworker").join("config")
}

/// Returns the default XDG config file path:
/// `$XDG_CONFIG_HOME/rworker/config.json`, falling back to
/// `$HOME/.config/rworker/config.json`.
pub fn default_config_file() -> PathBuf {
    default_config_dir().join(CONFIG_FILE_NAME)
}

/// Returns the default directory for append-only session JSONL transcripts.
pub fn default_transcripts_dir() -> PathBuf {
    if let Some(xdg) = absolute_env_path("XDG_DATA_HOME") {
        return xdg.join("rworker").join("transcripts");
    }
    if let Some(home) = absolute_env_path("HOME") {
        return home
            .join(".local")
            .join("share")
            .join("rworker")
            .join("transcripts");
    }
    #[cfg(windows)]
    if let Some(local_app_data) = absolute_env_path("LOCALAPPDATA") {
        return local_app_data.join("rworker").join("transcripts");
    }
    std::env::temp_dir().join("rworker").join("transcripts")
}
