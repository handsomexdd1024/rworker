use std::path::PathBuf;
use std::str::FromStr;

use crate::error::WireError;
use crate::ipc::{IpcMode, IpcModel, IpcThinkingOption};
use crate::validate::validate_http_url;

pub const DEFAULT_UPSTREAM_BASE_URL: &str = "https://llmgw.byr.ink";
pub const DEFAULT_BILI_PROXY_URL: &str = "http://127.0.0.1:8787";
pub const DEFAULT_MODEL_ID: &str = "byr/deepseek-v4.1-flash-coder";
pub const DEFAULT_MODE_ID: &str = "ask";
pub const DEFAULT_THINKING_OPTION_ID: &str = "medium";

/// OpenAI-compatible wire protocol used for model requests.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum ApiProtocol {
    #[default]
    Responses,
    ChatCompletions,
}

impl ApiProtocol {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Responses => "responses",
            Self::ChatCompletions => "chat-completions",
        }
    }

    const fn endpoint_path(self) -> &'static str {
        match self {
            Self::Responses => "/v1/responses",
            Self::ChatCompletions => "/v1/chat/completions",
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
            _ => Err(format!(
                "unsupported API protocol '{}': expected responses or chat-completions",
                raw.trim()
            )),
        }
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
        },
        IpcThinkingOption {
            id: "low".to_string(),
            label: "Low".to_string(),
            description: None,
            is_default: None,
            metadata: None,
        },
        IpcThinkingOption {
            id: "medium".to_string(),
            label: "Medium".to_string(),
            description: None,
            is_default: Some(true),
            metadata: None,
        },
        IpcThinkingOption {
            id: "high".to_string(),
            label: "High".to_string(),
            description: None,
            is_default: None,
            metadata: None,
        },
        IpcThinkingOption {
            id: "xhigh".to_string(),
            label: "Extra High".to_string(),
            description: None,
            is_default: None,
            metadata: None,
        },
    ]
}

fn build_model(id: &str, label: &str, context_window: u64, is_default: bool) -> IpcModel {
    IpcModel {
        id: id.to_string(),
        aliases: None,
        is_selectable: Some(true),
        label: label.to_string(),
        description: None,
        is_default: if is_default { Some(true) } else { None },
        metadata: None,
        context_window_max_tokens: Some(context_window),
        thinking_options: Some(default_thinking_options()),
        default_thinking_option_id: Some(DEFAULT_THINKING_OPTION_ID.to_string()),
    }
}

/// Default OpenAI Responses API model catalog (no Anthropic models).
pub fn default_responses_models() -> Vec<IpcModel> {
    vec![
        build_model(
            "byr/deepseek-v4.1-flash-coder",
            "DeepSeek v4.1 Flash Coder",
            128_000,
            true,
        ),
        build_model(
            "byr/deepseek-v4.1-flash-fast-coder",
            "DeepSeek v4.1 Flash Fast Coder",
            128_000,
            false,
        ),
        build_model(
            "byr/deepseek-v4.1-flash-research",
            "DeepSeek v4.1 Flash Research",
            128_000,
            false,
        ),
        build_model(
            "byr/deepseek-v4.1-flash-fast-builder",
            "DeepSeek v4.1 Flash Fast Builder",
            128_000,
            false,
        ),
        build_model(
            "byr/deepseek-v4.1-flash-fast-integrator",
            "DeepSeek v4.1 Flash Fast Integrator",
            128_000,
            false,
        ),
        build_model("byr/kimi-k3.1-pro", "Kimi K3.1 Pro", 256_000, false),
        build_model("byr/qwen3.8-flash", "Qwen 3.8 Flash", 128_000, false),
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
    let other_suffix = match protocol {
        ApiProtocol::Responses => ApiProtocol::ChatCompletions.endpoint_path(),
        ApiProtocol::ChatCompletions => ApiProtocol::Responses.endpoint_path(),
    };
    if base.ends_with(other_suffix) {
        return Err(WireError::InvalidUrl(format!(
            "upstream ends with {other_suffix}, which is incompatible with apiProtocol '{}'",
            protocol.as_str()
        )));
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

/// Returns the default directory for append-only session JSONL transcripts.
pub fn default_transcripts_dir() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        if !xdg.trim().is_empty() {
            return PathBuf::from(xdg).join("rworker").join("transcripts");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.trim().is_empty() {
            return PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("rworker")
                .join("transcripts");
        }
    }
    #[cfg(windows)]
    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
        if !local_app_data.trim().is_empty() {
            return PathBuf::from(local_app_data)
                .join("rworker")
                .join("transcripts");
        }
    }
    std::env::temp_dir().join("rworker").join("transcripts")
}
