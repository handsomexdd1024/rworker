//! Configuration precedence, XDG config file loading, model catalog merging,
//! validation, and redaction.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use rworker_wire::{
    canonical_reasoning_effort, default_modes, default_thinking_options, redact_provider_options,
    validate_http_url, ApiProtocol, IpcCatalog, IpcConfigChanges, IpcConfigState, IpcMode,
    IpcModel, IpcSessionConfig, IpcThinkingOption, NullablePatch, RworkerError,
    DEFAULT_BILI_PROXY_URL, DEFAULT_MODEL_ID, DEFAULT_MODE_ID, DEFAULT_THINKING_OPTION_ID,
    DEFAULT_UPSTREAM_BASE_URL,
};
use serde_json::Value;

/// Process-wide overrides typically supplied by CLI flags or test harnesses.
#[derive(Debug, Clone, Default)]
pub struct RuntimeOverrides {
    pub upstream_base_url: Option<String>,
    pub bili_proxy_url: Option<String>,
    pub api_protocol: Option<ApiProtocol>,
    pub default_model: Option<String>,
    /// Explicit rworker config file path. `None` disables config-file loading
    /// for library/test callers; the CLI always resolves an XDG default path.
    pub config_file: Option<PathBuf>,
    pub throttle_interval_ms: Option<u64>,
    pub spill_root_dir: Option<std::path::PathBuf>,
    pub max_tool_output_chars: Option<usize>,
    pub connect_timeout_ms: Option<u64>,
    pub max_retries: Option<u32>,
}

/// Loaded rworker XDG config file.
///
/// The file schema mirrors the old Paseo provider block:
///
/// ```json
/// {
///   "shownModels": ["model-id"],
///   "options": {
///     "models": [ /* IpcModel / ProviderModel objects */ ],
///     "upstreamBaseUrl": "...",
///     "biliProxyUrl": "...",
///     "apiProtocol": "...",
///     "apiKey": "...",
///     "maxTokens": 16384
///   }
/// }
/// ```
#[derive(Debug, Clone)]
pub struct RworkerConfig {
    pub path: PathBuf,
    pub exists: bool,
    pub models: Vec<IpcModel>,
    pub shown_models: Option<Vec<String>>,
    pub options: BTreeMap<String, Value>,
}

impl RworkerConfig {
    /// Default model id advertised by this config file.
    pub fn default_model_id(&self, overrides: &RuntimeOverrides, models: &[IpcModel]) -> String {
        non_empty(overrides.default_model.as_deref())
            .or_else(|| {
                models
                    .iter()
                    .find(|m| m.is_default == Some(true))
                    .map(|m| m.id.clone())
            })
            .or_else(|| {
                models
                    .iter()
                    .find(|m| m.id == DEFAULT_MODEL_ID)
                    .map(|m| m.id.clone())
            })
            .or_else(|| models.first().map(|m| m.id.clone()))
            .or_else(|| self.models.first().map(|m| m.id.clone()))
            .unwrap_or_else(|| DEFAULT_MODEL_ID.to_string())
    }
}

/// Resolved protocol, endpoint, and credential settings for the LLM drivers.
#[derive(Clone)]
pub struct ResolvedEndpointConfig {
    pub upstream_base_url: String,
    pub bili_proxy_url: Option<String>,
    pub api_key: Option<String>,
    pub api_protocol: ApiProtocol,
    pub max_tokens: Option<u32>,
}

impl std::fmt::Debug for ResolvedEndpointConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResolvedEndpointConfig")
            .field("upstream_base_url", &self.upstream_base_url)
            .field("bili_proxy_url", &self.bili_proxy_url)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("api_protocol", &self.api_protocol)
            .field("max_tokens", &self.max_tokens)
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

/// Parses `providerOptions.maxTokens` as `Option<u32>`:
/// absent/`null` -> `None`; positive integer within `1..=u32::MAX` -> `Some`;
/// any other type, zero, negative, fractional, or overflowing value is a config error.
fn parse_max_tokens(provider_options: &BTreeMap<String, Value>) -> Result<Option<u32>, RworkerError> {
    match provider_options.get("maxTokens") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => {
            let raw = number.as_u64().ok_or_else(|| {
                RworkerError::Config(
                    "providerOptions.maxTokens must be a positive integer (1..=4294967295)"
                        .to_string(),
                )
            })?;
            if raw == 0 || raw > u64::from(u32::MAX) {
                return Err(RworkerError::Config(
                    "providerOptions.maxTokens must be a positive integer (1..=4294967295)"
                        .to_string(),
                ));
            }
            Ok(Some(raw as u32))
        }
        Some(_) => Err(RworkerError::Config(
            "providerOptions.maxTokens must be a positive integer (1..=4294967295)".to_string(),
        )),
    }
}

fn resolve_api_protocol(
    overrides: &RuntimeOverrides,
    provider_options: &BTreeMap<String, Value>,
    session_env: &BTreeMap<String, String>,
    model_api_protocol: Option<ApiProtocol>,
) -> Result<ApiProtocol, RworkerError> {
    if let Some(protocol) = overrides.api_protocol {
        return Ok(protocol);
    }
    if let Some(protocol) = model_api_protocol {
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
/// - `api_protocol`: CLI `--api-protocol` -> selected model `apiProtocol` ->
///   `providerOptions.apiProtocol` ->
///   `session.env.RWORKER_API_PROTOCOL` -> process env -> Responses.
/// - `upstream_base_url`: CLI `--upstream` -> `providerOptions.upstreamBaseUrl` ->
///   `session.env.RWORKER_UPSTREAM_URL` -> [anthropic-messages only:
///   `session.env.ANTHROPIC_BASE_URL`] -> `session.env.OPENAI_BASE_URL` ->
///   process `RWORKER_UPSTREAM_URL` -> [anthropic-messages only:
///   process `ANTHROPIC_BASE_URL`] -> process `OPENAI_BASE_URL` ->
///   `DEFAULT_UPSTREAM_BASE_URL`.
/// - `bili_proxy_url`: CLI `--bili` -> `providerOptions.biliProxyUrl` (or disabled
///   when `biliAttach === false` or value is `""`/`"off"`/`"false"`) ->
///   `session.env.BILLION_CONTEXT_ATTACH` -> process env -> `Some(DEFAULT_BILI_PROXY_URL)`.
/// - `api_key`: `providerOptions.apiKey` ->
///   `session.env.RWORKER_API_KEY` -> [anthropic-messages only:
///   `session.env.ANTHROPIC_API_KEY`] -> `session.env.OPENAI_API_KEY` ->
///   process `RWORKER_API_KEY` -> [anthropic-messages only:
///   process `ANTHROPIC_API_KEY`] -> process `OPENAI_API_KEY` -> `None`.
/// - `max_tokens`: `providerOptions.maxTokens` (validated positive `u32` or `null`).
pub fn resolve_endpoint_config(
    overrides: &RuntimeOverrides,
    provider_options: &BTreeMap<String, Value>,
    session_env: &BTreeMap<String, String>,
) -> Result<ResolvedEndpointConfig, RworkerError> {
    resolve_endpoint_config_with_model(overrides, provider_options, session_env, None)
}

/// Same as [`resolve_endpoint_config`] but lets the selected model's
/// `apiProtocol` override `providerOptions.apiProtocol`.
pub fn resolve_endpoint_config_with_model(
    overrides: &RuntimeOverrides,
    provider_options: &BTreeMap<String, Value>,
    session_env: &BTreeMap<String, String>,
    model_api_protocol: Option<ApiProtocol>,
) -> Result<ResolvedEndpointConfig, RworkerError> {
    let config = load_config_for_overrides(overrides)?;
    let effective_options =
        merge_provider_options_with_config(provider_options, config.as_ref());
    resolve_endpoint_config_effective(
        overrides,
        &effective_options,
        session_env,
        model_api_protocol,
    )
}

fn resolve_endpoint_config_effective(
    overrides: &RuntimeOverrides,
    provider_options: &BTreeMap<String, Value>,
    session_env: &BTreeMap<String, String>,
    model_api_protocol: Option<ApiProtocol>,
) -> Result<ResolvedEndpointConfig, RworkerError> {
    let api_protocol =
        resolve_api_protocol(overrides, provider_options, session_env, model_api_protocol)?;
    let is_anthropic = api_protocol == ApiProtocol::AnthropicMessages;
    let upstream_base_url = non_empty(overrides.upstream_base_url.as_deref())
        .or_else(|| opt_str_from_map(provider_options, "upstreamBaseUrl"))
        .or_else(|| env_var(session_env, "RWORKER_UPSTREAM_URL"))
        .or_else(|| {
            if is_anthropic {
                env_var(session_env, "ANTHROPIC_BASE_URL")
            } else {
                None
            }
        })
        .or_else(|| env_var(session_env, "OPENAI_BASE_URL"))
        .or_else(|| proc_env_var("RWORKER_UPSTREAM_URL"))
        .or_else(|| {
            if is_anthropic {
                proc_env_var("ANTHROPIC_BASE_URL")
            } else {
                None
            }
        })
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
        .or_else(|| {
            if is_anthropic {
                env_var(session_env, "ANTHROPIC_API_KEY")
            } else {
                None
            }
        })
        .or_else(|| env_var(session_env, "OPENAI_API_KEY"))
        .or_else(|| proc_env_var("RWORKER_API_KEY"))
        .or_else(|| {
            if is_anthropic {
                proc_env_var("ANTHROPIC_API_KEY")
            } else {
                None
            }
        })
        .or_else(|| proc_env_var("OPENAI_API_KEY"));

    let max_tokens = parse_max_tokens(provider_options)?;

    Ok(ResolvedEndpointConfig {
        upstream_base_url,
        bili_proxy_url,
        api_key,
        api_protocol,
        max_tokens,
    })
}

fn bare_model(id: &str) -> IpcModel {
    IpcModel {
        id: id.to_string(),
        api_protocol: None,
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
}

fn pick_default_thinking_option_id(options: &[IpcThinkingOption]) -> Option<String> {
    options
        .iter()
        .find(|option| option.is_default == Some(true))
        .map(|option| option.id.clone())
        .or_else(|| {
            options
                .iter()
                .find(|option| option.id == DEFAULT_THINKING_OPTION_ID)
                .map(|option| option.id.clone())
        })
        .or_else(|| options.first().map(|option| option.id.clone()))
}

fn check_thinking_option_protocol(
    option: &IpcThinkingOption,
    protocol: ApiProtocol,
) -> Result<(), String> {
    if option.budget_tokens.is_some() {
        if protocol != ApiProtocol::AnthropicMessages {
            return Err(format!(
                "thinkingOption '{}' uses budgetTokens, which requires apiProtocol 'anthropic-messages' (resolved '{}')",
                option.id,
                protocol.as_str()
            ));
        }
        return Ok(());
    }
    if let Some(effort) = option.effort.as_deref() {
        if protocol == ApiProtocol::AnthropicMessages
            && !matches!(effort, "none" | "low" | "medium" | "high" | "xhigh" | "max")
        {
            return Err(format!(
                "thinkingOption '{}' effort '{}' is not supported by apiProtocol 'anthropic-messages' (expected none, low, medium, high, xhigh, or max)",
                option.id, effort
            ));
        }
    }
    Ok(())
}

fn normalize_thinking_option(
    option: IpcThinkingOption,
    model_id: &str,
) -> Result<IpcThinkingOption, String> {
    let id = option.id.trim().to_string();
    if id.is_empty() {
        return Err(format!(
            "model '{model_id}' has a thinking option with empty id"
        ));
    }
    if option.effort.is_some() && option.budget_tokens.is_some() {
        return Err(format!(
            "model '{model_id}' thinking option '{id}' must set either effort or budgetTokens, not both"
        ));
    }
    let (effort, budget_tokens) = match option.budget_tokens {
        Some(budget) => {
            if budget < 1_024 {
                return Err(format!(
                    "model '{model_id}' thinking option '{id}' budgetTokens must be at least 1024"
                ));
            }
            (None, Some(budget))
        }
        None => {
            let raw = option.effort.as_deref().unwrap_or(&id);
            let canonical = canonical_reasoning_effort(raw).ok_or_else(|| {
                format!(
                    "model '{model_id}' thinking option '{id}' has invalid effort '{raw}' (expected none, minimal, low, medium, high, xhigh, or max)"
                )
            })?;
            (Some(canonical.to_string()), None)
        }
    };
    Ok(IpcThinkingOption {
        id,
        label: option.label,
        description: option.description,
        is_default: option.is_default,
        metadata: option.metadata,
        effort,
        budget_tokens,
    })
}

fn normalize_model(mut model: IpcModel) -> Result<IpcModel, String> {
    let model_id = model.id.trim().to_string();
    if model_id.is_empty() {
        return Err("model id must not be empty".to_string());
    }
    let raw_options = model
        .thinking_options
        .take()
        .unwrap_or_else(default_thinking_options);
    if raw_options.is_empty() {
        return Err(format!(
            "model '{model_id}' thinkingOptions must not be empty"
        ));
    }
    let mut options = Vec::with_capacity(raw_options.len());
    let mut seen = std::collections::BTreeSet::new();
    for option in raw_options {
        let option = normalize_thinking_option(option, &model_id)?;
        if !seen.insert(option.id.clone()) {
            return Err(format!(
                "model '{model_id}' has duplicate thinking option id '{}'",
                option.id
            ));
        }
        options.push(option);
    }

    let default_thinking_option_id = match model.default_thinking_option_id {
        Some(raw) => {
            let trimmed = raw.trim();
            if !options.iter().any(|option| option.id == trimmed) {
                let expected = options
                    .iter()
                    .map(|option| option.id.as_str())
                    .collect::<Vec<_>>()
                    .join(", ");
                return Err(format!(
                    "model '{model_id}' defaultThinkingOptionId '{trimmed}' is not one of its thinkingOptions (expected {expected})"
                ));
            }
            trimmed.to_string()
        }
        None => pick_default_thinking_option_id(&options).unwrap_or_default(),
    };

    if let Some(protocol) = model.api_protocol {
        for option in &options {
            check_thinking_option_protocol(option, protocol)
                .map_err(|error| format!("model '{model_id}': {error}"))?;
        }
    }

    model.id = model_id;
    model.thinking_options = Some(options);
    model.default_thinking_option_id = Some(default_thinking_option_id);
    Ok(model)
}

fn validate_thinking_option_against(
    opt: &str,
    options: &[IpcThinkingOption],
    model_id: &str,
) -> Result<String, RworkerError> {
    let trimmed = opt.trim();
    if options.iter().any(|option| option.id == trimmed) {
        return Ok(trimmed.to_string());
    }
    let expected = options
        .iter()
        .map(|option| option.id.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    Err(RworkerError::Config(format!(
        "unknown thinkingOption '{trimmed}' for model '{model_id}' (expected {expected})"
    )))
}

/// Parses a JSON array (or comma-separated list of model IDs) into `IpcModel` entries.
pub fn parse_models_value(value: &Value) -> Result<Vec<IpcModel>, RworkerError> {
    let arr = value
        .as_array()
        .ok_or_else(|| RworkerError::Config("models must be a JSON array".to_string()))?;
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let model: IpcModel = if let Some(id) = item.as_str() {
            bare_model(id)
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
        let model = normalize_model(model).map_err(|error| {
            RworkerError::Config(format!("invalid model entry at index {idx}: {error}"))
        })?;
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
                if let Ok(model) = normalize_model(bare_model(id)) {
                    extras.push(model);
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

/// Merges `primary` and `fallback` model lists, keeping `primary` entries in place
/// whenever IDs collide and appending non-colliding `fallback` entries.
pub fn merge_models_prefer_primary(primary: &[IpcModel], fallback: &[IpcModel]) -> Vec<IpcModel> {
    if primary.is_empty() {
        return fallback.to_vec();
    }
    if fallback.is_empty() {
        return primary.to_vec();
    }
    let mut result = Vec::with_capacity(primary.len() + fallback.len());
    let mut seen = std::collections::HashSet::with_capacity(primary.len());
    for model in primary {
        if seen.insert(model.id.as_str()) {
            result.push(model.clone());
        }
    }
    for model in fallback {
        if seen.insert(model.id.as_str()) {
            result.push(model.clone());
        }
    }
    result
}

fn resolve_session_models(
    config_models: &[IpcModel],
    extra_defaults: &[IpcModel],
    session_open_models: &[IpcModel],
    explicit_override: Option<&[IpcModel]>,
) -> Vec<IpcModel> {
    let with_open = merge_models(extra_defaults, session_open_models);
    let base = merge_models_prefer_primary(config_models, &with_open);
    match explicit_override {
        Some(ov) => merge_models(&base, ov),
        None => base,
    }
}

fn config_path_error(path: &Path, message: impl std::fmt::Display) -> RworkerError {
    RworkerError::Config(format!(
        "rworker config file '{}': {message}",
        path.display()
    ))
}

/// Loads an rworker config JSON file.
///
/// A missing file is not an error; it yields an empty config with
/// `exists == false`. Malformed JSON or invalid field shapes are returned as
/// `RworkerError::Config` with the file path included.
pub fn load_config_file(path: &Path) -> Result<RworkerConfig, RworkerError> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Ok(RworkerConfig {
                path: path.to_path_buf(),
                exists: false,
                models: Vec::new(),
                shown_models: None,
                options: BTreeMap::new(),
            });
        }
        Err(err) => {
            return Err(RworkerError::Config(format!(
                "failed to read rworker config file '{}': {err}",
                path.display()
            )));
        }
    };
    let root: Value =
        serde_json::from_str(&text).map_err(|err| config_path_error(path, format!("invalid JSON: {err}")))?;
    let obj = root
        .as_object()
        .ok_or_else(|| config_path_error(path, "root must be a JSON object"))?;
    let options: BTreeMap<String, Value> = match obj.get("options") {
        None | Some(Value::Null) => BTreeMap::new(),
        Some(Value::Object(map)) => map
            .iter()
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect(),
        Some(_) => return Err(config_path_error(path, "options must be a JSON object")),
    };
    let shown_models = match obj.get("shownModels") {
        None | Some(Value::Null) => None,
        Some(Value::Array(items)) => {
            let mut ids = Vec::with_capacity(items.len());
            for (idx, item) in items.iter().enumerate() {
                let Some(raw) = item.as_str() else {
                    return Err(config_path_error(
                        path,
                        format!("shownModels[{idx}] must be a string"),
                    ));
                };
                let id = raw.trim();
                if id.is_empty() {
                    return Err(config_path_error(
                        path,
                        format!("shownModels[{idx}] must be a non-empty string"),
                    ));
                }
                ids.push(id.to_string());
            }
            Some(ids)
        }
        Some(_) => {
            return Err(config_path_error(
                path,
                "shownModels must be an array of strings",
            ));
        }
    };
    let mut models = match options.get("models").or_else(|| obj.get("models")) {
        None | Some(Value::Null) => Vec::new(),
        Some(value) => {
            parse_models_value(value).map_err(|err| config_path_error(path, err))?
        }
    };
    if models.is_empty() {
        if let Some(shown) = shown_models.as_ref() {
            for id in shown {
                let model = normalize_model(bare_model(id))
                    .map_err(|err| config_path_error(path, err))?;
                if !models.iter().any(|existing| existing.id == model.id) {
                    models.push(model);
                }
            }
        }
    }
    Ok(RworkerConfig {
        path: path.to_path_buf(),
        exists: true,
        models,
        shown_models,
        options,
    })
}

fn load_config_for_overrides(
    overrides: &RuntimeOverrides,
) -> Result<Option<RworkerConfig>, RworkerError> {
    match overrides.config_file.as_deref() {
        Some(path) => load_config_file(path).map(Some),
        None => Ok(None),
    }
}

/// Merges session provider options on top of config-file defaults.
pub fn merge_provider_options_with_config(
    provider_options: &BTreeMap<String, Value>,
    config: Option<&RworkerConfig>,
) -> BTreeMap<String, Value> {
    let mut merged = config
        .map(|config| config.options.clone())
        .unwrap_or_default();
    for (key, value) in provider_options {
        if value.is_null() {
            merged.remove(key);
        } else {
            merged.insert(key.clone(), value.clone());
        }
    }
    merged
}

fn filter_models_by_shown(
    models: &[IpcModel],
    shown: &[String],
    base_ids: &std::collections::HashSet<&str>,
    extra_defaults: &[IpcModel],
) -> Vec<IpcModel> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for id in shown {
        if !seen.insert(id.as_str()) {
            continue;
        }
        if let Some(model) = models.iter().find(|model| model.id == *id) {
            out.push(model.clone());
        }
    }
    for extra in extra_defaults {
        if !base_ids.contains(extra.id.as_str()) && seen.insert(extra.id.as_str()) {
            out.push(extra.clone());
        }
    }
    out
}

/// Builds the catalog returned by the `catalog` IPC request.
pub fn build_catalog(
    overrides: &RuntimeOverrides,
    extra_defaults: &[IpcModel],
) -> Result<IpcCatalog, RworkerError> {
    let config = load_config_for_overrides(overrides)?;
    let base_models = config
        .as_ref()
        .map(|config| config.models.clone())
        .unwrap_or_default();
    let base_ids: std::collections::HashSet<&str> =
        base_models.iter().map(|m| m.id.as_str()).collect();
    let mut models = merge_models(&base_models, extra_defaults);
    if let Some(shown) = config
        .as_ref()
        .and_then(|config| config.shown_models.as_ref())
    {
        models = filter_models_by_shown(&models, shown, &base_ids, extra_defaults);
    }
    let default_model = match &config {
        Some(config) => config.default_model_id(overrides, &models),
        None => non_empty(overrides.default_model.as_deref())
            .or_else(|| {
                models
                    .iter()
                    .find(|m| m.is_default == Some(true))
                    .map(|m| m.id.clone())
            })
            .or_else(|| {
                models
                    .iter()
                    .find(|m| m.id == DEFAULT_MODEL_ID)
                    .map(|m| m.id.clone())
            })
            .or_else(|| models.first().map(|m| m.id.clone()))
            .unwrap_or_else(|| DEFAULT_MODEL_ID.to_string()),
    };
    let default_model_entry = models.iter().find(|model| model.id == default_model);
    let thinking_options = default_model_entry
        .and_then(|model| model.thinking_options.clone())
        .unwrap_or_else(default_thinking_options);
    let default_thinking_option = default_model_entry
        .and_then(|model| model.default_thinking_option_id.clone())
        .unwrap_or_else(|| DEFAULT_THINKING_OPTION_ID.to_string());
    Ok(IpcCatalog {
        models,
        modes: default_modes(),
        thinking_options: Some(thinking_options),
        default_model: Some(default_model),
        default_mode: Some(DEFAULT_MODE_ID.to_string()),
        default_thinking_option: Some(default_thinking_option),
    })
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
    validate_thinking_option_against(opt, &default_thinking_options(), "default")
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
    extra_default_models: Vec<IpcModel>,
    session_open_models: Vec<IpcModel>,
    explicit_models_override: Option<Vec<IpcModel>>,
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
        let config = load_config_for_overrides(overrides)?;
        let effective_options =
            merge_provider_options_with_config(&cfg.provider_options, config.as_ref());
        let config_models = config
            .as_ref()
            .map(|config| config.models.clone())
            .unwrap_or_default();
        let session_open_models =
            extract_provider_models_overlay(&cfg.provider_options)?.unwrap_or_default();
        let models = resolve_session_models(
            &config_models,
            extra_defaults,
            &session_open_models,
            None,
        );

        let model = non_empty(cfg.model.as_deref())
            .or_else(|| non_empty(fallback_model))
            .unwrap_or_else(|| match &config {
                Some(config) => config.default_model_id(overrides, &models),
                None => non_empty(overrides.default_model.as_deref())
                    .unwrap_or_else(|| DEFAULT_MODEL_ID.to_string()),
            });

        let mode = match non_empty(cfg.mode.as_deref()) {
            Some(m) => validate_mode(&m)?,
            None => DEFAULT_MODE_ID.to_string(),
        };

        let selected_model = models.iter().find(|m| m.id == model);
        let thinking_options = selected_model
            .and_then(|m| m.thinking_options.clone())
            .unwrap_or_else(default_thinking_options);
        let default_thinking_option = selected_model
            .and_then(|m| m.default_thinking_option_id.clone())
            .filter(|id| thinking_options.iter().any(|option| option.id == *id))
            .or_else(|| pick_default_thinking_option_id(&thinking_options))
            .unwrap_or_else(|| DEFAULT_THINKING_OPTION_ID.to_string());
        let thinking_option = match non_empty(cfg.thinking_option.as_deref()) {
            Some(t) => validate_thinking_option_against(&t, &thinking_options, &model)?,
            None => default_thinking_option,
        };

        let endpoint = resolve_endpoint_config_effective(
            overrides,
            &effective_options,
            &cfg.env,
            selected_model.and_then(|m| m.api_protocol),
        )?;
        let selected_option = thinking_options
            .iter()
            .find(|option| option.id == thinking_option)
            .ok_or_else(|| {
                RworkerError::Config(format!(
                    "unknown thinkingOption '{thinking_option}' for model '{model}'"
                ))
            })?;
        check_thinking_option_protocol(selected_option, endpoint.api_protocol)
            .map_err(RworkerError::Config)?;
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
            thinking_options,
            provider_options: effective_options,
            env: cfg.env.clone(),
            tool_policy: cfg.tool_policy.clone(),
            title,
            persist: cfg.persist,
            endpoint,
            extra_default_models: extra_defaults.to_vec(),
            session_open_models,
            explicit_models_override: None,
        })
    }

    /// Applies an atomic `session.configure` patch, validating all fields before mutating.
    pub fn apply_changes(
        &mut self,
        changes: &IpcConfigChanges,
        overrides: &RuntimeOverrides,
        extra_defaults: &[IpcModel],
    ) -> Result<(), RworkerError> {
        let config = load_config_for_overrides(overrides)?;
        let config_models = config
            .as_ref()
            .map(|config| config.models.clone())
            .unwrap_or_default();
        let mut next_opts = self.provider_options.clone();
        let mut next_open_models = self.session_open_models.clone();
        let mut next_explicit_override = self.explicit_models_override.clone();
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
                if k == "models" {
                    if v.is_null() {
                        next_opts.remove(k);
                        next_open_models.clear();
                        next_explicit_override = None;
                    } else {
                        let parsed = parse_models_value(v)?;
                        next_opts.insert(k.clone(), v.clone());
                        next_explicit_override = Some(parsed);
                    }
                    continue;
                }
                if v.is_null() {
                    if let Some(default_val) = config
                        .as_ref()
                        .and_then(|c| c.options.get(k))
                        .filter(|val| !val.is_null() && k != "models")
                    {
                        next_opts.insert(k.clone(), default_val.clone());
                    } else {
                        next_opts.remove(k);
                    }
                } else {
                    next_opts.insert(k.clone(), v.clone());
                }
            }
        }
        let next_models = resolve_session_models(
            &config_models,
            extra_defaults,
            &next_open_models,
            next_explicit_override.as_deref(),
        );
        let next_model = match &changes.model {
            NullablePatch::Unchanged => self.model.clone(),
            NullablePatch::Reset => match &config {
                Some(config) => config.default_model_id(overrides, &next_models),
                None => non_empty(overrides.default_model.as_deref())
                    .unwrap_or_else(|| DEFAULT_MODEL_ID.to_string()),
            },
            NullablePatch::Set(m) => {
                let trimmed = m.trim();
                if trimmed.is_empty() {
                    return Err(RworkerError::Config("model must not be empty".to_string()));
                }
                trimmed.to_string()
            }
        };

        let next_mode = match &changes.mode {
            NullablePatch::Unchanged => self.mode.clone(),
            NullablePatch::Reset => DEFAULT_MODE_ID.to_string(),
            NullablePatch::Set(m) => validate_mode(m)?,
        };

        let selected_model = next_models.iter().find(|m| m.id == next_model);
        let next_thinking_options = selected_model
            .and_then(|m| m.thinking_options.clone())
            .unwrap_or_else(default_thinking_options);
        let next_default_thinking = selected_model
            .and_then(|m| m.default_thinking_option_id.clone())
            .filter(|id| next_thinking_options.iter().any(|option| option.id == *id))
            .or_else(|| pick_default_thinking_option_id(&next_thinking_options))
            .unwrap_or_else(|| DEFAULT_THINKING_OPTION_ID.to_string());
        let next_endpoint = resolve_endpoint_config_effective(
            overrides,
            &next_opts,
            &self.env,
            selected_model.and_then(|m| m.api_protocol),
        )?;
        let next_thinking = match &changes.thinking_option {
            NullablePatch::Unchanged => {
                if next_thinking_options
                    .iter()
                    .any(|option| option.id == self.thinking_option)
                {
                    self.thinking_option.clone()
                } else {
                    next_default_thinking
                }
            }
            NullablePatch::Reset => next_default_thinking,
            NullablePatch::Set(t) => {
                validate_thinking_option_against(t, &next_thinking_options, &next_model)?
            }
        };
        let selected_option = next_thinking_options
            .iter()
            .find(|option| option.id == next_thinking)
            .ok_or_else(|| {
                RworkerError::Config(format!(
                    "unknown thinkingOption '{next_thinking}' for model '{next_model}'"
                ))
            })?;
        check_thinking_option_protocol(selected_option, next_endpoint.api_protocol)
            .map_err(RworkerError::Config)?;

        self.model = next_model;
        self.mode = next_mode;
        self.thinking_option = next_thinking;
        self.provider_options = next_opts;
        self.models = next_models;
        self.thinking_options = next_thinking_options;
        self.endpoint = next_endpoint;
        self.extra_default_models = extra_defaults.to_vec();
        self.session_open_models = next_open_models;
        self.explicit_models_override = next_explicit_override;
        Ok(())
    }

    /// Re-reads the local rworker config file (if configured) and refreshes
    /// model metadata such as `contextWindowMaxTokens` on a live session.
    ///
    /// Returns `true` if `self.models` or `self.thinking_options` changed.
    pub fn refresh_from_config(&mut self, overrides: &RuntimeOverrides) -> bool {
        let config = match load_config_for_overrides(overrides) {
            Ok(Some(cfg)) => cfg,
            Ok(None) => return false,
            Err(err) => {
                tracing::warn!(error = %err, "ignoring unreadable rworker config during live refresh");
                return false;
            }
        };
        let next_models = resolve_session_models(
            &config.models,
            &self.extra_default_models,
            &self.session_open_models,
            self.explicit_models_override.as_deref(),
        );
        let selected_default_thinking = next_models
            .iter()
            .find(|m| m.id == self.model)
            .and_then(|m| m.default_thinking_option_id.clone());
        let next_thinking_options = next_models
            .iter()
            .find(|m| m.id == self.model)
            .and_then(|m| m.thinking_options.clone())
            .unwrap_or_else(default_thinking_options);
        if next_models == self.models && next_thinking_options == self.thinking_options {
            return false;
        }
        self.models = next_models;
        self.thinking_options = next_thinking_options;
        if !self
            .thinking_options
            .iter()
            .any(|opt| opt.id == self.thinking_option)
        {
            let fallback = selected_default_thinking
                .filter(|id| self.thinking_options.iter().any(|opt| opt.id == *id))
                .or_else(|| pick_default_thinking_option_id(&self.thinking_options))
                .unwrap_or_else(|| DEFAULT_THINKING_OPTION_ID.to_string());
            self.thinking_option = fallback;
        }
        true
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

    /// Returns the selected thinking option definition, if any.
    pub fn selected_thinking_option(&self) -> Option<&IpcThinkingOption> {
        self.thinking_options
            .iter()
            .find(|option| option.id == self.thinking_option)
    }

    /// Returns the reasoning effort passed to `LlmRequest`, omitting `"none"`
    /// and explicit thinking-budget options.
    pub fn effective_reasoning_effort(&self) -> Option<String> {
        let option = self.selected_thinking_option();
        if option.is_some_and(|option| option.budget_tokens.is_some()) {
            None
        } else {
            let effort = option
                .and_then(|option| option.effort.as_deref())
                .unwrap_or(&self.thinking_option);
            if effort.eq_ignore_ascii_case("none") {
                None
            } else {
                Some(effort.to_string())
            }
        }
    }

    /// Returns the explicit Anthropic thinking budget for the selected option.
    pub fn effective_thinking_budget(&self) -> Option<u32> {
        self.selected_thinking_option()
            .and_then(|option| option.budget_tokens)
    }
}
