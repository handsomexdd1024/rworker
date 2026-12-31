//! Configuration precedence, model catalog merging, validation, and redaction.

use std::collections::BTreeMap;

use rworker_wire::{
    default_modes, default_responses_models, default_thinking_options, redact_provider_options,
    validate_http_url, IpcCatalog, IpcConfigChanges, IpcConfigState, IpcMode, IpcModel,
    IpcSessionConfig, IpcThinkingOption, NullablePatch, RworkerError, DEFAULT_BILI_PROXY_URL,
    DEFAULT_MODEL_ID, DEFAULT_MODE_ID, DEFAULT_THINKING_OPTION_ID, DEFAULT_UPSTREAM_BASE_URL,
    ApiProtocol,
};
use serde_json::Value;

/// Process-wide overrides typically supplied by CLI flags or test harnesses.
#[derive(Debug, Clone, Default)]
pub struct RuntimeOverrides {
    pub upstream_base_url: Option<String>,
    pub bili_proxy_url: Option<String>,
    pub api_protocol: Option<ApiProtocol>,
    pub default_model: Option<String>,
    pub throttle_interval_ms: Option<u64>,
    pub spill_root_dir: Option<std::path::PathBuf>,
    pub max_tool_output_chars: Option<usize>,
    pub connect_timeout_ms: Option<u64>,
    pub max_retries: Option<u32>,
}

/// Resolved protocol, endpoint, and credential settings for the OpenAI drivers.
#[derive(Clone)]
pub struct ResolvedEndpointConfig {
    pub upstream_base_url: String,
    pub bili_proxy_url: Option<String>,
    pub api_key: Option<String>,
    pub api_protocol: ApiProtocol,
}

impl std::fmt::Debug for ResolvedEndpointConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResolvedEndpointConfig")
            .field("upstream_base_url", &self.upstream_base_url)
            .field("bili_proxy_url", &self.bili_proxy_url)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("api_protocol", &self.api_protocol)
            .finish()
    }
}

/// Returns true if a model identifier targets the dropped Anthropic provider.
pub fn is_anthropic_model_id(id: &str) -> bool {
    let normalized = id.trim().to_ascii_lowercase();
    normalized == "anthropic"
        || normalized.starts_with("anthropic/")
        || normalized.starts_with("anthropic:")
}

fn non_empty(value: Option<&str>) -> Option<String> {
    value
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn parse_bili_opt(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("off")
        || trimmed.eq_ignore_ascii_case("false")
        || trimmed == "0"
    {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn opt_str_from_map(map: &BTreeMap<String, Value>, key: &str) -> Option<String> {
    map.get(key)
        .and_then(Value::as_str)
        .and_then(|s| non_empty(Some(s)))
}

fn env_var(env: &BTreeMap<String, String>, key: &str) -> Option<String> {
    non_empty(env.get(key).map(String::as_str))
}

fn proc_env_var(key: &str) -> Option<String> {
    std::env::var(key).ok().and_then(|s| non_empty(Some(&s)))
}

fn resolve_api_protocol(
    overrides: &RuntimeOverrides,
    provider_options: &BTreeMap<String, Value>,
    session_env: &BTreeMap<String, String>,
) -> Result<ApiProtocol, RworkerError> {
    if let Some(protocol) = overrides.api_protocol {
        return Ok(protocol);
    }
    if let Some(value) = provider_options.get("apiProtocol") {
        return match value {
            Value::Null => resolve_api_protocol_env(session_env),
            Value::String(raw) => raw.parse().map_err(RworkerError::Config),
            _ => Err(RworkerError::Config(
                "providerOptions.apiProtocol must be a string or null".to_string(),
            )),
        };
    }
    resolve_api_protocol_env(session_env)
}

fn resolve_api_protocol_env(
    session_env: &BTreeMap<String, String>,
) -> Result<ApiProtocol, RworkerError> {
    if let Some(raw) = env_var(session_env, "RWORKER_API_PROTOCOL") {
        return raw.parse().map_err(RworkerError::Config);
    }
    if let Some(raw) = proc_env_var("RWORKER_API_PROTOCOL") {
        return raw.parse().map_err(RworkerError::Config);
    }
    Ok(ApiProtocol::Responses)
}

/// Resolves protocol, upstream URL, `bili` proxy URL, and API key:
/// - `api_protocol`: CLI `--api-protocol` -> `providerOptions.apiProtocol` ->
///   `session.env.RWORKER_API_PROTOCOL` -> process env -> Responses.
/// - `upstream_base_url`: CLI `--upstream` -> `providerOptions.upstreamBaseUrl` ->
///   `session.env.{RWORKER_UPSTREAM_URL,OPENAI_BASE_URL}` -> process env ->
///   `DEFAULT_UPSTREAM_BASE_URL`.
/// - `bili_proxy_url`: CLI `--bili` -> `providerOptions.biliProxyUrl` (or disabled
///   when `biliAttach === false` or value is `""`/`"off"`/`"false"`) ->
///   `session.env.BILLION_CONTEXT_ATTACH` -> process env -> `Some(DEFAULT_BILI_PROXY_URL)`.
/// - `api_key`: `providerOptions.apiKey` ->
///   `session.env.{RWORKER_API_KEY,OPENAI_API_KEY}` -> process env -> `None`.
pub fn resolve_endpoint_config(
    overrides: &RuntimeOverrides,
    provider_options: &BTreeMap<String, Value>,
    session_env: &BTreeMap<String, String>,
) -> Result<ResolvedEndpointConfig, RworkerError> {
    let api_protocol = resolve_api_protocol(overrides, provider_options, session_env)?;
    let upstream_base_url = non_empty(overrides.upstream_base_url.as_deref())
        .or_else(|| opt_str_from_map(provider_options, "upstreamBaseUrl"))
        .or_else(|| env_var(session_env, "RWORKER_UPSTREAM_URL"))
        .or_else(|| env_var(session_env, "OPENAI_BASE_URL"))
        .or_else(|| proc_env_var("RWORKER_UPSTREAM_URL"))
        .or_else(|| proc_env_var("OPENAI_BASE_URL"))
        .unwrap_or_else(|| DEFAULT_UPSTREAM_BASE_URL.to_string());
    validate_http_url(&upstream_base_url)?;

    let bili_proxy_url = if let Some(raw) = overrides.bili_proxy_url.as_deref() {
        parse_bili_opt(raw)
    } else if provider_options
        .get("biliAttach")
        .and_then(Value::as_bool)
        == Some(false)
    {
        None
    } else if let Some(val) = provider_options.get("biliProxyUrl") {
        match val {
            Value::Null => None,
            Value::Bool(false) => None,
            Value::String(s) => parse_bili_opt(s),
            _ => {
                return Err(RworkerError::Config(
                    "providerOptions.biliProxyUrl must be a string, false, or null".to_string(),
                ));
            }
        }
    } else if let Some(val) = session_env.get("BILLION_CONTEXT_ATTACH").map(String::as_str) {
        parse_bili_opt(val)
    } else if let Ok(val) = std::env::var("BILLION_CONTEXT_ATTACH") {
        parse_bili_opt(&val)
    } else {
        Some(DEFAULT_BILI_PROXY_URL.to_string())
    };
    if let Some(ref bili) = bili_proxy_url {
        validate_http_url(bili)?;
    }

    let api_key = opt_str_from_map(provider_options, "apiKey")
        .or_else(|| opt_str_from_map(provider_options, "api_key"))
        .or_else(|| env_var(session_env, "RWORKER_API_KEY"))
        .or_else(|| env_var(session_env, "OPENAI_API_KEY"))
        .or_else(|| proc_env_var("RWORKER_API_KEY"))
        .or_else(|| proc_env_var("OPENAI_API_KEY"));

    Ok(ResolvedEndpointConfig {
        upstream_base_url,
        bili_proxy_url,
        api_key,
        api_protocol,
    })
}

/// Parses a JSON array (or comma-separated list of model IDs) into `IpcModel` entries.
pub fn parse_models_value(value: &Value) -> Result<Vec<IpcModel>, RworkerError> {
    let arr = value
        .as_array()
        .ok_or_else(|| RworkerError::Config("models must be a JSON array".to_string()))?;
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let model: IpcModel = if let Some(id) = item.as_str() {
            IpcModel {
                id: id.to_string(),
                aliases: None,
                is_selectable: Some(true),
                label: id.to_string(),
                description: None,
                is_default: None,
                metadata: None,
                context_window_max_tokens: Some(128_000),
                thinking_options: Some(default_thinking_options()),
                default_thinking_option_id: Some(DEFAULT_THINKING_OPTION_ID.to_string()),
            }
        } else {
            serde_json::from_value(item.clone()).map_err(|e| {
                RworkerError::Config(format!("invalid model entry at index {idx}: {e}"))
            })?
        };
        if model.id.trim().is_empty() {
            return Err(RworkerError::Config(format!(
                "model entry at index {idx} has empty id"
            )));
        }
        if is_anthropic_model_id(&model.id) {
            return Err(RworkerError::Config(format!(
                "unsupported Anthropic model '{}': only OpenAI Responses models are allowed",
                model.id
            )));
        }
        out.push(model);
    }
    Ok(out)
}

/// Parses extra models from `initialize.defaults` and `RWORKER_MODELS` env.
pub fn extract_default_extra_models(defaults: Option<&Value>) -> Vec<IpcModel> {
    let mut extras = Vec::new();
    if let Some(val) = defaults.and_then(|d| d.get("models")) {
        if let Ok(parsed) = parse_models_value(val) {
            extras.extend(parsed);
        } else {
            tracing::warn!("ignoring invalid initialize.defaults.models payload");
        }
    }
    if let Some(raw_env) = proc_env_var("RWORKER_MODELS") {
        if let Ok(val) = serde_json::from_str::<Value>(&raw_env) {
            if let Ok(parsed) = parse_models_value(&val) {
                extras.extend(parsed);
            }
        } else {
            for id in raw_env.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                if !is_anthropic_model_id(id) {
                    extras.push(IpcModel {
                        id: id.to_string(),
                        aliases: None,
                        is_selectable: Some(true),
                        label: id.to_string(),
                        description: None,
                        is_default: None,
                        metadata: None,
                        context_window_max_tokens: Some(128_000),
                        thinking_options: Some(default_thinking_options()),
                        default_thinking_option_id: Some(DEFAULT_THINKING_OPTION_ID.to_string()),
                    });
                }
            }
        }
    }
    extras
}

/// Merges `overlay` models into `base`, overriding matching IDs in place and appending new ones.
pub fn merge_models(base: &[IpcModel], overlay: &[IpcModel]) -> Vec<IpcModel> {
    if overlay.is_empty() {
        return base.to_vec();
    }
    let mut result = Vec::with_capacity(base.len() + overlay.len());
    let mut overlay_map: BTreeMap<&str, &IpcModel> = BTreeMap::new();
    for m in overlay {
        overlay_map.insert(m.id.as_str(), m);
    }
    let mut used = std::collections::HashSet::new();
    for model in base {
        if let Some(replacement) = overlay_map.get(model.id.as_str()) {
            result.push((*replacement).clone());
            used.insert(model.id.as_str());
        } else {
            result.push(model.clone());
        }
    }
    for model in overlay {
        if !used.contains(model.id.as_str()) {
            result.push(model.clone());
        }
    }
    result
}

/// Builds the catalog returned by the `catalog` IPC request.
pub fn build_catalog(
    overrides: &RuntimeOverrides,
    extra_defaults: &[IpcModel],
) -> IpcCatalog {
    let models = merge_models(&default_responses_models(), extra_defaults);
    let default_model = non_empty(overrides.default_model.as_deref())
        .or_else(|| {
            models
                .iter()
                .find(|m| m.is_default == Some(true))
                .map(|m| m.id.clone())
        })
        .unwrap_or_else(|| DEFAULT_MODEL_ID.to_string());
    IpcCatalog {
        models,
        modes: default_modes(),
        thinking_options: Some(default_thinking_options()),
        default_model: Some(default_model),
        default_mode: Some(DEFAULT_MODE_ID.to_string()),
        default_thinking_option: Some(DEFAULT_THINKING_OPTION_ID.to_string()),
    }
}

/// Validates a mode identifier against the default mode set (`ask`, `auto`, `plan`).
pub fn validate_mode(mode: &str) -> Result<String, RworkerError> {
    let trimmed = mode.trim();
    match trimmed {
        "ask" | "auto" | "plan" => Ok(trimmed.to_string()),
        other => Err(RworkerError::Config(format!(
            "unknown mode '{other}' (expected ask, auto, or plan)"
        ))),
    }
}

/// Validates a thinking option identifier.
pub fn validate_thinking_option(opt: &str) -> Result<String, RworkerError> {
    let trimmed = opt.trim();
    match trimmed {
        "none" | "low" | "medium" | "high" | "xhigh" => Ok(trimmed.to_string()),
        other => Err(RworkerError::Config(format!(
            "unknown thinkingOption '{other}' (expected none, low, medium, high, or xhigh)"
        ))),
    }
}

/// Extracts optional model overlay from `provider_options["models"]`.
pub fn extract_provider_models_overlay(
    provider_options: &BTreeMap<String, Value>,
) -> Result<Option<Vec<IpcModel>>, RworkerError> {
    match provider_options.get("models") {
        None | Some(Value::Null) => Ok(None),
        Some(val) => parse_models_value(val).map(Some),
    }
}

/// Resolves mutable session settings from `IpcSessionConfig` on open.
#[derive(Debug, Clone)]
pub struct SessionSettings {
    pub model: String,
    pub mode: String,
    pub thinking_option: String,
    pub models: Vec<IpcModel>,
    pub modes: Vec<IpcMode>,
    pub thinking_options: Vec<IpcThinkingOption>,
    pub provider_options: BTreeMap<String, Value>,
    pub env: BTreeMap<String, String>,
    pub tool_policy: Option<rworker_wire::IpcToolPolicy>,
    pub title: Option<String>,
    pub persist: bool,
    pub endpoint: ResolvedEndpointConfig,
}

impl SessionSettings {
    pub fn from_ipc(
        cfg: &IpcSessionConfig,
        overrides: &RuntimeOverrides,
        extra_defaults: &[IpcModel],
    ) -> Result<Self, RworkerError> {
        Self::from_ipc_with_fallback(cfg, overrides, extra_defaults, None, None)
    }

    pub fn from_ipc_with_fallback(
        cfg: &IpcSessionConfig,
        overrides: &RuntimeOverrides,
        extra_defaults: &[IpcModel],
        fallback_model: Option<&str>,
        fallback_title: Option<&str>,
    ) -> Result<Self, RworkerError> {
        let base_models = merge_models(&default_responses_models(), extra_defaults);
        let overlay = extract_provider_models_overlay(&cfg.provider_options)?;
        let models = match overlay {
            Some(ref ov) => merge_models(&base_models, ov),
            None => base_models,
        };

        let model = non_empty(cfg.model.as_deref())
            .or_else(|| non_empty(fallback_model))
            .or_else(|| non_empty(overrides.default_model.as_deref()))
            .unwrap_or_else(|| DEFAULT_MODEL_ID.to_string());
        if is_anthropic_model_id(&model) {
            return Err(RworkerError::Config(format!(
                "unsupported Anthropic model '{model}': only OpenAI Responses models are allowed"
            )));
        }

        let mode = match non_empty(cfg.mode.as_deref()) {
            Some(m) => validate_mode(&m)?,
            None => DEFAULT_MODE_ID.to_string(),
        };

        let thinking_option = match non_empty(cfg.thinking_option.as_deref()) {
            Some(t) => validate_thinking_option(&t)?,
            None => DEFAULT_THINKING_OPTION_ID.to_string(),
        };

        let endpoint = resolve_endpoint_config(overrides, &cfg.provider_options, &cfg.env)?;
        let title = cfg
            .title
            .clone()
            .or_else(|| fallback_title.map(str::to_string));

        Ok(Self {
            model,
            mode,
            thinking_option,
            models,
            modes: default_modes(),
            thinking_options: default_thinking_options(),
            provider_options: cfg.provider_options.clone(),
            env: cfg.env.clone(),
            tool_policy: cfg.tool_policy.clone(),
            title,
            persist: cfg.persist,
            endpoint,
        })
    }

    /// Applies an atomic `session.configure` patch, validating all fields before mutating.
    pub fn apply_changes(
        &mut self,
        changes: &IpcConfigChanges,
        overrides: &RuntimeOverrides,
        extra_defaults: &[IpcModel],
    ) -> Result<(), RworkerError> {
        let next_model = match &changes.model {
            NullablePatch::Unchanged => self.model.clone(),
            NullablePatch::Reset => non_empty(overrides.default_model.as_deref())
                .unwrap_or_else(|| DEFAULT_MODEL_ID.to_string()),
            NullablePatch::Set(m) => {
                let trimmed = m.trim();
                if trimmed.is_empty() {
                    return Err(RworkerError::Config("model must not be empty".to_string()));
                }
                if is_anthropic_model_id(trimmed) {
                    return Err(RworkerError::Config(format!(
                        "unsupported Anthropic model '{trimmed}': only OpenAI Responses models are allowed"
                    )));
                }
                trimmed.to_string()
            }
        };

        let next_mode = match &changes.mode {
            NullablePatch::Unchanged => self.mode.clone(),
            NullablePatch::Reset => DEFAULT_MODE_ID.to_string(),
            NullablePatch::Set(m) => validate_mode(m)?,
        };

        let next_thinking = match &changes.thinking_option {
            NullablePatch::Unchanged => self.thinking_option.clone(),
            NullablePatch::Reset => DEFAULT_THINKING_OPTION_ID.to_string(),
            NullablePatch::Set(t) => validate_thinking_option(t)?,
        };

        let mut next_opts = self.provider_options.clone();
        if let Some(patch_opts) = &changes.provider_options {
            for (k, v) in patch_opts {
                if matches!(
                    k.as_str(),
                    "cwd" | "env" | "systemPrompt" | "appendSystemPrompt" | "mcpServers"
                        | "toolPolicy" | "persist"
                ) {
                    return Err(RworkerError::Config(format!(
                        "option '{k}' can only be set on session.open"
                    )));
                }
                if v.is_null() {
                    next_opts.remove(k);
                } else {
                    next_opts.insert(k.clone(), v.clone());
                }
            }
        }

        let base_models = merge_models(&default_responses_models(), extra_defaults);
        let overlay = extract_provider_models_overlay(&next_opts)?;
        let next_models = match overlay {
            Some(ref ov) => merge_models(&base_models, ov),
            None => base_models,
        };

        let next_endpoint = resolve_endpoint_config(overrides, &next_opts, &self.env)?;

        self.model = next_model;
        self.mode = next_mode;
        self.thinking_option = next_thinking;
        self.provider_options = next_opts;
        self.models = next_models;
        self.endpoint = next_endpoint;
        Ok(())
    }

    /// Returns a redacted `IpcConfigState` safe to emit over IPC.
    pub fn to_ipc_state(&self) -> IpcConfigState {
        let redacted = redact_provider_options(&self.provider_options);
        IpcConfigState {
            model: Some(self.model.clone()),
            mode: Some(self.mode.clone()),
            thinking_option: Some(self.thinking_option.clone()),
            models: self.models.clone(),
            modes: self.modes.clone(),
            thinking_options: self.thinking_options.clone(),
            controls: None,
            provider_options: if redacted.is_empty() {
                None
            } else {
                Some(redacted)
            },
        }
    }

    /// Context window size advertised for the currently selected model.
    pub fn context_window_max_tokens(&self) -> Option<u64> {
        self.models
            .iter()
            .find(|m| m.id == self.model)
            .and_then(|m| m.context_window_max_tokens)
    }

    /// Returns the reasoning effort passed to `LlmRequest`, omitting `"none"`.
    pub fn effective_reasoning_effort(&self) -> Option<String> {
        if self.thinking_option.eq_ignore_ascii_case("none") {
            None
        } else {
            Some(self.thinking_option.clone())
        }
    }
}
