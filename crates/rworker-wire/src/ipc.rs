use std::collections::BTreeMap;

use serde::de::Deserializer;
use serde::ser::Serializer;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::ir::NormalizedUsage;

pub const IPC_PROTOCOL_VERSION: u32 = 1;

fn default_true() -> bool {
    true
}

/// Three-state patch for `session.configure`:
/// - omitted field -> `Unchanged` (via `#[serde(default)]`)
/// - explicit `null` -> `Reset`
/// - explicit value -> `Set(T)`
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum NullablePatch<T> {
    #[default]
    Unchanged,
    Reset,
    Set(T),
}

impl<T> NullablePatch<T> {
    pub fn is_unchanged(&self) -> bool {
        matches!(self, NullablePatch::Unchanged)
    }
}

impl<T: Serialize> Serialize for NullablePatch<T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            NullablePatch::Unchanged | NullablePatch::Reset => serializer.serialize_none(),
            NullablePatch::Set(v) => v.serialize(serializer),
        }
    }
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for NullablePatch<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        match Option::<T>::deserialize(deserializer)? {
            None => Ok(NullablePatch::Reset),
            Some(v) => Ok(NullablePatch::Set(v)),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct McpToolIdentity {
    pub server: String,
    pub tool: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "type", rename_all = "snake_case", rename_all_fields = "camelCase")]
pub enum IpcMcpServerConfig {
    Stdio {
        command: String,
        #[serde(default)]
        args: Vec<String>,
        #[serde(default)]
        env: BTreeMap<String, String>,
        #[serde(default)]
        always_load: bool,
    },
    Http {
        url: String,
        #[serde(default)]
        headers: BTreeMap<String, String>,
        #[serde(default)]
        always_load: bool,
    },
    Sse {
        url: String,
        #[serde(default)]
        headers: BTreeMap<String, String>,
        #[serde(default)]
        always_load: bool,
    },
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct IpcToolPolicy {
    #[serde(default)]
    pub preapproved: Vec<IpcPreapprovedMcpTool>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct IpcPreapprovedMcpTool {
    pub kind: String,
    pub server: String,
    pub tool: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct IpcPersistence {
    pub version: u32,
    pub data: IpcPersistenceData,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct IpcPersistenceData {
    pub session_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transcript_path: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct IpcSessionConfig {
    pub cwd: String,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub append_system_prompt: Option<String>,
    #[serde(default)]
    pub mcp_servers: BTreeMap<String, IpcMcpServerConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_policy: Option<IpcToolPolicy>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_option: Option<String>,
    #[serde(default)]
    pub provider_options: BTreeMap<String, Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default = "default_true")]
    pub persist: bool,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum HistoryReplayMode {
    Replay,
    Skip,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalDecision {
    Allow,
    Deny,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum IpcToolCallStatus {
    Running,
    Completed,
    Failed,
    Canceled,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "type", rename_all = "snake_case", rename_all_fields = "camelCase")]
pub enum IpcPromptInput {
    Message {
        #[serde(default)]
        content: Vec<IpcContentBlock>,
    },
    Command {
        name: String,
        #[serde(default)]
        arguments: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "type", rename_all = "snake_case", rename_all_fields = "camelCase")]
pub enum IpcContentBlock {
    Text { text: String },
    Image { data: String, mime_type: String },
}

/// Dynamic configuration patch for `session.configure`.
///
/// `NullablePatch::Unchanged` fields are omitted when serialized; `Reset` emits JSON `null`.
/// `Value::Null` entries inside `provider_options` reset those option keys to defaults.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct IpcConfigChanges {
    #[serde(default, skip_serializing_if = "NullablePatch::is_unchanged")]
    pub model: NullablePatch<String>,
    #[serde(default, skip_serializing_if = "NullablePatch::is_unchanged")]
    pub mode: NullablePatch<String>,
    #[serde(default, skip_serializing_if = "NullablePatch::is_unchanged")]
    pub thinking_option: NullablePatch<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_options: Option<BTreeMap<String, Value>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct IpcError {
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostic: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "type", rename_all = "snake_case", rename_all_fields = "camelCase")]
pub enum IpcPromptResult {
    Turn { turn_id: String },
    Steer { turn_id: String },
    Completed,
    Failed { error: IpcError },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct IpcMetric {
    pub label: String,
    pub value: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tone: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct IpcNotice {
    pub id: String,
    pub severity: String,
    pub title: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dismissed: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct IpcCommand {
    pub name: String,
    pub description: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub argument_hint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct IpcPermissionAction {
    pub id: String,
    pub label: String,
    pub behavior: ApprovalDecision,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intent: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct IpcPermissionRequest {
    pub id: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mcp: Option<McpToolIdentity>,
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input: Option<BTreeMap<String, Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<IpcToolCallDetail>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suggestions: Option<Vec<BTreeMap<String, Value>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actions: Option<Vec<IpcPermissionAction>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<BTreeMap<String, Value>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case", rename_all_fields = "camelCase")]
pub enum IpcToolCallDetail {
    Shell {
        command: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cwd: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        output: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        exit_code: Option<i32>,
    },
    Read {
        file_path: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        content: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        offset: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        limit: Option<u64>,
    },
    Edit {
        file_path: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        old_string: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        new_string: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        unified_diff: Option<String>,
    },
    Write {
        file_path: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        content: Option<String>,
    },
    Search {
        query: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tool_name: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        content: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        file_paths: Option<Vec<String>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        num_files: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        num_matches: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        duration_ms: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        duration_seconds: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        truncated: Option<bool>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mode: Option<String>,
    },
    PlainText {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        label: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        text: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        icon: Option<String>,
    },
    Plan {
        text: String,
    },
    Unknown {
        input: Value,
        output: Value,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct IpcThinkingOption {
    pub id: String,
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_default: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<BTreeMap<String, Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget_tokens: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct IpcModel {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_protocol: Option<crate::config::ApiProtocol>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aliases: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_selectable: Option<bool>,
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_default: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<BTreeMap<String, Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_window_max_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_options: Option<Vec<IpcThinkingOption>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_thinking_option_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct IpcMode {
    pub id: String,
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub icon: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_tier: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub permission_tier: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_unattended: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct IpcOptionChoice {
    pub value: String,
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "type", rename_all = "snake_case", rename_all_fields = "camelCase")]
pub enum IpcOptionControl {
    Toggle {
        key: String,
        label: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        description: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        icon: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        default_value: Option<bool>,
    },
    Select {
        key: String,
        label: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        description: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        icon: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        default_value: Option<String>,
        #[serde(default)]
        choices: Vec<IpcOptionChoice>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct IpcCatalog {
    #[serde(default)]
    pub models: Vec<IpcModel>,
    #[serde(default)]
    pub modes: Vec<IpcMode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_options: Option<Vec<IpcThinkingOption>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_thinking_option: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct IpcConfigState {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_option: Option<String>,
    #[serde(default)]
    pub models: Vec<IpcModel>,
    #[serde(default)]
    pub modes: Vec<IpcMode>,
    #[serde(default)]
    pub thinking_options: Vec<IpcThinkingOption>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub controls: Option<Vec<IpcOptionControl>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_options: Option<BTreeMap<String, Value>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct IpcSessionSummary {
    pub persistence: IpcPersistence,
    pub cwd: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case", rename_all_fields = "camelCase")]
pub enum IpcRequest {
    Initialize {
        request_id: String,
        protocol_version: u32,
        #[serde(default)]
        capabilities: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        defaults: Option<Value>,
    },
    Catalog {
        request_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cwd: Option<String>,
    },
    #[serde(rename = "sessions.list")]
    SessionsList {
        request_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        query: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cwd: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        limit: Option<usize>,
    },
    #[serde(rename = "session.open")]
    SessionOpen {
        request_id: String,
        session_id: String,
        config: IpcSessionConfig,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        persistence: Option<IpcPersistence>,
        history: HistoryReplayMode,
    },
    #[serde(rename = "session.close")]
    SessionClose {
        request_id: String,
        session_id: String,
    },
    #[serde(rename = "session.prompt")]
    SessionPrompt {
        session_id: String,
        client_message_id: String,
        input: IpcPromptInput,
        #[serde(default)]
        clear_pending_permissions: bool,
    },
    #[serde(rename = "session.steer")]
    SessionSteer {
        session_id: String,
        client_message_id: String,
        #[serde(default)]
        content: Vec<IpcContentBlock>,
    },
    #[serde(rename = "session.cancel")]
    SessionCancel {
        request_id: String,
        session_id: String,
    },
    #[serde(rename = "session.can_stop_runtime")]
    SessionCanStopRuntime {
        request_id: String,
        session_id: String,
    },
    #[serde(rename = "session.configure")]
    SessionConfigure {
        request_id: String,
        session_id: String,
        changes: IpcConfigChanges,
    },
    #[serde(rename = "approval.resolve")]
    ApprovalResolve {
        session_id: String,
        permission_id: String,
        decision: ApprovalDecision,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        selected_action_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        updated_input: Option<Value>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        message: Option<String>,
        #[serde(default)]
        interrupt: bool,
    },
    #[serde(rename = "request.cancel")]
    RequestCancel { request_id: String },
    Shutdown {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        request_id: Option<String>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case", rename_all_fields = "camelCase")]
pub enum IpcOutbound {
    Initialized {
        request_id: String,
        protocol_version: u32,
        rworker_version: String,
        #[serde(default)]
        capabilities: Vec<String>,
    },
    Catalog {
        request_id: String,
        catalog: IpcCatalog,
    },
    Sessions {
        request_id: String,
        #[serde(default)]
        sessions: Vec<IpcSessionSummary>,
    },
    #[serde(rename = "session.can_stop_runtime")]
    CanStopRuntime {
        request_id: String,
        session_id: String,
        #[serde(default)]
        can_stop: bool,
    },
    #[serde(rename = "request.completed")]
    RequestCompleted { request_id: String },
    #[serde(rename = "request.failed")]
    RequestFailed { request_id: String, error: IpcError },
    Event {
        session_id: String,
        seq: u64,
        timestamp: String,
        payload: SessionEventPayload,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case", rename_all_fields = "camelCase")]
pub enum SessionEventPayload {
    #[serde(rename = "session.opened")]
    SessionOpened {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        request_id: Option<String>,
        #[serde(default)]
        capabilities: Vec<String>,
        restoration: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        persistence: Option<IpcPersistence>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        title: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        description: Option<String>,
        cwd: String,
    },
    #[serde(rename = "session.config")]
    SessionConfig { config: IpcConfigState },
    #[serde(rename = "session.commands")]
    SessionCommands {
        #[serde(default)]
        commands: Vec<IpcCommand>,
    },
    #[serde(rename = "session.ready")]
    SessionReady {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        request_id: Option<String>,
    },
    #[serde(rename = "session.persistence")]
    SessionPersistence { persistence: IpcPersistence },
    #[serde(rename = "session.closed")]
    SessionClosed {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<IpcError>,
    },
    #[serde(rename = "session.runtime_failed")]
    SessionRuntimeFailed { error: IpcError },
    #[serde(rename = "prompt.result")]
    PromptResult {
        client_message_id: String,
        result: IpcPromptResult,
    },
    #[serde(rename = "turn.state")]
    TurnState {
        turn_id: String,
        state: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<IpcError>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        elapsed_ms: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        metrics: Option<Vec<IpcMetric>>,
    },
    Usage {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        turn_id: Option<String>,
        usage: NormalizedUsage,
    },
    Metrics {
        #[serde(default)]
        metrics: Vec<IpcMetric>,
    },
    Notice {
        notice: IpcNotice,
    },
    #[serde(rename = "approval.request")]
    ApprovalRequest { request: IpcPermissionRequest },
    #[serde(rename = "approval.resolved")]
    ApprovalResolved { permission_id: String },
    #[serde(rename = "timeline.item")]
    TimelineItem { item: IpcTimelineItem },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct IpcTodoItem {
    pub text: String,
    pub completed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_form: Option<String>,
}

/// Timeline item pushed to Paseo.
///
/// EXEMPTION: `ToolCall.error` intentionally omits `skip_serializing_if` so non-failed
/// statuses (`running` | `completed` | `canceled`) always serialize `"error": null`
/// as required by Paseo's `parseProviderEvent` schema (`z.null()`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case", rename_all_fields = "camelCase")]
pub enum IpcTimelineItem {
    UserMessage {
        id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        revert_token: Option<Value>,
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        message_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        client_message_id: Option<String>,
    },
    AssistantMessage {
        id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        revert_token: Option<Value>,
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        message_id: Option<String>,
    },
    Reasoning {
        id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        revert_token: Option<Value>,
        text: String,
    },
    ToolCall {
        id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        revert_token: Option<Value>,
        call_id: String,
        name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mcp: Option<McpToolIdentity>,
        detail: IpcToolCallDetail,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        metadata: Option<BTreeMap<String, Value>>,
        status: IpcToolCallStatus,
        #[serde(default)]
        error: Option<Value>,
    },
    Todo {
        id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        revert_token: Option<Value>,
        items: Vec<IpcTodoItem>,
    },
    Error {
        id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        revert_token: Option<Value>,
        message: String,
    },
    Notification {
        id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        revert_token: Option<Value>,
        level: String,
        message: String,
    },
}
