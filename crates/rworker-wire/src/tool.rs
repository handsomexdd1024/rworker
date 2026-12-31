use std::collections::BTreeMap;
use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::value::{to_raw_value, RawValue};
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use crate::ipc::{IpcToolCallDetail, McpToolIdentity};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ToolCategory {
    ReadOnly,
    Mutating,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolDefinition {
    pub name: String,
    pub description: String,
    pub parameters: Value,
    pub category: ToolCategory,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mcp: Option<McpToolIdentity>,
}

#[derive(Serialize)]
struct ResponsesFunctionTool<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    name: &'a str,
    description: &'a str,
    parameters: &'a Value,
    strict: bool,
}

/// Freezes tool definitions into the flat OpenAI Responses API JSON array (`Box<RawValue>`).
pub fn freeze_responses_tools(tools: &[ToolDefinition]) -> Result<Box<RawValue>, serde_json::Error> {
    let wire_tools: Vec<ResponsesFunctionTool<'_>> = tools
        .iter()
        .map(|tool| ResponsesFunctionTool {
            kind: "function",
            name: &tool.name,
            description: &tool.description,
            parameters: &tool.parameters,
            strict: false,
        })
        .collect();
    to_raw_value(&wire_tools)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub call_id: String,
    pub name: String,
    pub arguments_raw: Box<RawValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub override_input: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SpillConfig {
    pub max_tool_output_chars: usize,
    pub spill_root_dir: PathBuf,
}

impl Default for SpillConfig {
    fn default() -> Self {
        Self {
            max_tool_output_chars: 32_000,
            spill_root_dir: std::env::temp_dir().join("rworker-spill"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum ToolProgressEvent {
    OutputChunk { call_id: String, chunk: String },
}

pub type ProgressSink = Arc<dyn Fn(ToolProgressEvent) + Send + Sync>;

#[derive(Clone)]
pub struct ToolExecutionContext {
    pub session_id: String,
    pub cwd: PathBuf,
    pub env: BTreeMap<String, String>,
    pub spill: SpillConfig,
    pub cancel: CancellationToken,
    pub progress: Option<ProgressSink>,
}

impl fmt::Debug for ToolExecutionContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ToolExecutionContext")
            .field("session_id", &self.session_id)
            .field("cwd", &self.cwd)
            .field("env_keys", &self.env.keys().collect::<Vec<_>>())
            .field("spill", &self.spill)
            .field("is_cancelled", &self.cancel.is_cancelled())
            .field("has_progress", &self.progress.is_some())
            .finish()
    }
}

fn is_false(v: &bool) -> bool {
    !*v
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolExecutionResult {
    pub output: String,
    #[serde(default)]
    pub is_error: bool,
    pub detail: IpcToolCallDetail,
    #[serde(default, skip_serializing_if = "is_false")]
    pub truncated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spill_path: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PromptFreezeInput {
    pub session_id: String,
    pub cwd: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub append_system_prompt: Option<String>,
}
