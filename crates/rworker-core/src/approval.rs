//! Tool approval policy (`ask`, `auto`, `plan`) and pending permission gate.

use std::collections::{BTreeMap, HashMap};

use rworker_tools::AskUserRequest;
use rworker_wire::{
    ApprovalDecision, IpcPermissionAction, IpcPermissionRequest, IpcToolCallDetail, IpcToolPolicy,
    McpToolIdentity, ToolCategory,
};
use serde_json::Value;
use tokio::sync::oneshot;

/// Outcome of evaluating the tool approval policy for a single call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ApprovalOutcome {
    Allow,
    Ask,
    Deny(String),
}

/// Resolution payload delivered when `approval.resolve` answers a pending request.
#[derive(Debug, Clone)]
pub struct ApprovalResolution {
    pub decision: ApprovalDecision,
    pub selected_action_id: Option<String>,
    pub updated_input: Option<Value>,
    pub message: Option<String>,
    pub interrupt: bool,
}

/// Returns true if the tool is always exempt from interactive approval prompts
/// (`mcp__orchestrator__*` or `member_*`).
pub fn is_exempt_mcp_tool(tool_name: &str, mcp: Option<&McpToolIdentity>) -> bool {
    if tool_name.starts_with("mcp__orchestrator__") || tool_name.starts_with("member_") {
        return true;
    }
    if let Some(id) = mcp {
        if id.server == "orchestrator" || id.tool.starts_with("member_") {
            return true;
        }
    }
    false
}

/// Returns true if `mcp` matches an explicit entry in `toolPolicy.preapproved`.
pub fn is_preapproved_mcp_tool(
    policy: Option<&IpcToolPolicy>,
    mcp: Option<&McpToolIdentity>,
) -> bool {
    let (Some(policy), Some(mcp)) = (policy, mcp) else {
        return false;
    };
    policy.preapproved.iter().any(|entry| {
        entry.kind == "mcp" && entry.server == mcp.server && entry.tool == mcp.tool
    })
}

/// Evaluates whether a tool call should proceed immediately, prompt the user,
/// or be denied under the active session mode (`ask` / `auto` / `plan`).
pub fn evaluate_approval(
    mode: &str,
    tool_name: &str,
    category: ToolCategory,
    mcp: Option<&McpToolIdentity>,
    policy: Option<&IpcToolPolicy>,
) -> ApprovalOutcome {
    if mode == "auto" {
        return ApprovalOutcome::Allow;
    }
    if category == ToolCategory::ReadOnly
        || is_exempt_mcp_tool(tool_name, mcp)
        || is_preapproved_mcp_tool(policy, mcp)
    {
        return ApprovalOutcome::Allow;
    }
    if mode == "plan" {
        return ApprovalOutcome::Deny(format!(
            "Tool call '{tool_name}' is denied in plan mode (read-only operations only)."
        ));
    }
    ApprovalOutcome::Ask
}

/// Builds a standard IPC permission request for a gated tool call.
pub fn build_permission_request(
    permission_id: String,
    tool_name: String,
    mcp: Option<McpToolIdentity>,
    input_value: &Value,
    detail: Option<IpcToolCallDetail>,
) -> IpcPermissionRequest {
    let input = input_value.as_object().map(|obj| {
        obj.iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect::<BTreeMap<String, Value>>()
    });
    IpcPermissionRequest {
        id: permission_id,
        name: tool_name.clone(),
        mcp,
        kind: "tool".to_string(),
        title: Some(format!("Approve {tool_name}")),
        description: Some(format!("Allow rworker to execute '{tool_name}'?")),
        input,
        detail,
        suggestions: None,
        actions: Some(vec![
            IpcPermissionAction {
                id: "allow".to_string(),
                label: "Allow".to_string(),
                behavior: ApprovalDecision::Allow,
                variant: Some("primary".to_string()),
                intent: None,
            },
            IpcPermissionAction {
                id: "deny".to_string(),
                label: "Deny".to_string(),
                behavior: ApprovalDecision::Deny,
                variant: Some("danger".to_string()),
                intent: Some("dismiss".to_string()),
            },
        ]),
        metadata: None,
    }
}

/// Builds a Paseo-native `kind: "question"` permission request for `ask_user`.
pub fn build_question_request(
    permission_id: String,
    req: &AskUserRequest,
) -> IpcPermissionRequest {
    IpcPermissionRequest {
        id: permission_id,
        name: "ask_user".to_string(),
        mcp: None,
        kind: "question".to_string(),
        title: Some(req.title.clone()),
        description: req.description.clone(),
        input: Some(req.to_paseo_input()),
        detail: None,
        suggestions: None,
        actions: None,
        metadata: None,
    }
}

/// Builds a Paseo-native `kind: "plan"` approval request for `update_plan(request_approval=true)`.
pub fn build_plan_approval_request(
    permission_id: String,
    plan_markdown: String,
) -> IpcPermissionRequest {
    IpcPermissionRequest {
        id: permission_id,
        name: "update_plan".to_string(),
        mcp: None,
        kind: "plan".to_string(),
        title: Some("Approve plan and start implementation?".to_string()),
        description: Some(
            "Review the proposed steps and choose whether to proceed with implementation."
                .to_string(),
        ),
        input: None,
        detail: Some(IpcToolCallDetail::Plan {
            text: plan_markdown,
        }),
        suggestions: None,
        actions: Some(vec![
            IpcPermissionAction {
                id: "implement_ask".to_string(),
                label: "Implement (Ask)".to_string(),
                behavior: ApprovalDecision::Allow,
                variant: Some("primary".to_string()),
                intent: Some("implement".to_string()),
            },
            IpcPermissionAction {
                id: "implement_auto".to_string(),
                label: "Implement (Auto)".to_string(),
                behavior: ApprovalDecision::Allow,
                variant: Some("secondary".to_string()),
                intent: Some("implement".to_string()),
            },
            IpcPermissionAction {
                id: "revise".to_string(),
                label: "Keep planning".to_string(),
                behavior: ApprovalDecision::Deny,
                variant: Some("danger".to_string()),
                intent: Some("dismiss".to_string()),
            },
        ]),
        metadata: None,
    }
}

/// Coordinates pending interactive approval prompts via oneshot channels.
#[derive(Debug, Default)]
pub struct ApprovalGate {
    pending: HashMap<String, oneshot::Sender<ApprovalResolution>>,
}

impl ApprovalGate {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, permission_id: String) -> oneshot::Receiver<ApprovalResolution> {
        let (tx, rx) = oneshot::channel();
        self.pending.insert(permission_id, tx);
        rx
    }

    pub fn remove(&mut self, permission_id: &str) -> bool {
        self.pending.remove(permission_id).is_some()
    }

    pub fn resolve(&mut self, permission_id: &str, resolution: ApprovalResolution) -> bool {
        if let Some(tx) = self.pending.remove(permission_id) {
            let _ = tx.send(resolution);
            true
        } else {
            false
        }
    }

    pub fn clear_pending(&mut self, reason: &str) -> Vec<String> {
        let drained: Vec<(String, oneshot::Sender<ApprovalResolution>)> =
            self.pending.drain().collect();
        let mut ids = Vec::with_capacity(drained.len());
        for (id, tx) in drained {
            ids.push(id);
            let _ = tx.send(ApprovalResolution {
                decision: ApprovalDecision::Deny,
                selected_action_id: None,
                updated_input: None,
                message: Some(reason.to_string()),
                interrupt: false,
            });
        }
        ids
    }

    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    pub fn len(&self) -> usize {
        self.pending.len()
    }
}
