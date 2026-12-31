//! MCP server pool built on `rmcp` 3.17.1.
//!
//! [`McpManager`] connects Streamable HTTP servers (through
//! [`HeaderInjectClient`] so dynamic headers can be rotated without
//! reconnecting) and stdio child-process servers (with piped stdio so child
//! output never leaks into the host's stdout), then exposes their tools under
//! deterministic `mcp__<server>__<tool>` names sorted by name.
//!
//! Heuristic tool metadata is intentionally not invented here: tool
//! classification and pre-approval are owned by the wire layer / orchestrator.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::process::Stdio;

use rmcp::model::{CallToolRequestParams, ContentBlock, Tool};
use rmcp::service::{RoleClient, RunningService};
use rmcp::transport::child_process::TokioChildProcess;
use rmcp::transport::streamable_http_client::{
    StreamableHttpClientTransport, StreamableHttpClientTransportConfig,
};
use rmcp::{ErrorData as McpError, ServiceExt};
use rworker_wire::{
    is_loopback_url, validate_http_url, IpcMcpServerConfig, IpcToolCallDetail, McpToolIdentity,
    ToolCategory, ToolDefinition, ToolExecutionResult,
};
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use crate::headers::{parse_header_map, HeaderInjectClient};

/// Maximum length of an exposed MCP tool name (Responses API function-name
/// limit). Longer names are truncated deterministically after sanitization.
pub const MCP_TOOL_NAME_MAX_LEN: usize = 64;

/// A discovered MCP tool together with its exposed namespace name and identity.
#[derive(Debug, Clone, PartialEq)]
pub struct McpToolEntry {
    /// Namespaced name exposed to the LLM, e.g. `mcp__orchestrator__member_task`.
    pub exposed_name: String,
    /// Original `(server, tool)` identity used for calls.
    pub identity: McpToolIdentity,
    /// Wire-level tool definition derived from the MCP tool schema.
    pub definition: ToolDefinition,
}

/// Pool of connected MCP servers and their deterministically ordered tools.
pub struct McpManager {
    entries: Vec<McpToolEntry>,
    by_name: HashMap<String, usize>,
    http_clients: BTreeMap<String, HeaderInjectClient>,
    servers: BTreeMap<String, RunningService<RoleClient, ()>>,
}

impl McpManager {
    /// Connects every configured MCP server, discovers all tools and builds the
    /// frozen, sorted tool table.
    ///
    /// `lo` must be a `reqwest::Client` built with `.no_proxy()` for loopback
    /// (`127.0.0.1` / `localhost` / `::1`) traffic; `ext` is used for all other
    /// endpoints. `cwd` is the working directory of stdio child processes.
    ///
    /// A failing server closes all already-connected servers and returns an
    /// error instead of leaving a partially connected pool behind.
    pub async fn connect_all(
        cfgs: &BTreeMap<String, IpcMcpServerConfig>,
        lo: reqwest::Client,
        ext: reqwest::Client,
        cwd: &Path,
    ) -> Result<Self, McpError> {
        let mut servers: BTreeMap<String, RunningService<RoleClient, ()>> = BTreeMap::new();
        let mut http_clients: BTreeMap<String, HeaderInjectClient> = BTreeMap::new();
        let mut collected: Vec<McpToolEntry> = Vec::new();
        let mut seen_names: HashMap<String, McpToolIdentity> = HashMap::new();

        for (server_name, cfg) in cfgs {
            let connected = match connect_one(server_name, cfg, &lo, &ext, cwd).await {
                Ok(connected) => connected,
                Err(error) => {
                    close_all(servers).await;
                    return Err(error);
                }
            };
            let ConnectedServer {
                mut service,
                http_client,
                tools,
            } = connected;

            let mut collision: Option<McpError> = None;
            let mut server_entries: Vec<McpToolEntry> = Vec::with_capacity(tools.len());
            for tool in &tools {
                let entry = tool_to_entry(server_name, tool);
                if let Some(existing) = seen_names.get(&entry.exposed_name) {
                    collision = Some(McpError::invalid_params(
                        format!(
                            "MCP tool name collision for '{}': '{}/{}' conflicts with '{}/{}'",
                            entry.exposed_name,
                            existing.server,
                            existing.tool,
                            entry.identity.server,
                            entry.identity.tool
                        ),
                        None,
                    ));
                    break;
                }
                seen_names.insert(entry.exposed_name.clone(), entry.identity.clone());
                server_entries.push(entry);
            }
            if let Some(error) = collision {
                let _ = service.close().await;
                close_all(servers).await;
                return Err(error);
            }

            collected.extend(server_entries);
            if let Some(client) = http_client {
                http_clients.insert(server_name.clone(), client);
            }
            servers.insert(server_name.clone(), service);
        }

        collected.sort_by(|a, b| {
            a.exposed_name
                .cmp(&b.exposed_name)
                .then_with(|| a.definition.name.cmp(&b.definition.name))
                .then_with(|| a.identity.server.cmp(&b.identity.server))
                .then_with(|| a.identity.tool.cmp(&b.identity.tool))
        });

        let mut by_name = HashMap::with_capacity(collected.len());
        for (index, entry) in collected.iter().enumerate() {
            by_name.insert(entry.exposed_name.clone(), index);
        }

        Ok(Self {
            entries: collected,
            by_name,
            http_clients,
            servers,
        })
    }

    /// Returns the frozen, sorted tool entries exposed by all servers.
    pub fn tools(&self) -> &[McpToolEntry] {
        &self.entries
    }

    /// Looks up the frozen tool entry for an exposed `mcp__<server>__<tool>`
    /// name.
    pub fn lookup(&self, name: &str) -> Option<&McpToolEntry> {
        self.by_name.get(name).map(|&index| &self.entries[index])
    }

    /// Returns the sorted public names of all exposed tools.
    pub fn tool_names(&self) -> Vec<String> {
        self.entries
            .iter()
            .map(|entry| entry.exposed_name.clone())
            .collect()
    }

    /// Invokes a tool by its exposed `mcp__<server>__<tool>` name.
    ///
    /// `args` must be a JSON object (or `null`, treated as an empty object).
    /// Cancelling `cancel` aborts the in-flight request and returns an error.
    pub async fn call_tool(
        &self,
        name: &str,
        args: Value,
        cancel: CancellationToken,
    ) -> Result<ToolExecutionResult, McpError> {
        let index = *self.by_name.get(name).ok_or_else(|| {
            McpError::invalid_params(format!("unknown MCP tool: {name}"), None)
        })?;
        let identity = &self.entries[index].identity;
        let service = self.servers.get(&identity.server).ok_or_else(|| {
            McpError::internal_error(
                format!(
                    "MCP server '{}' for tool '{name}' is not connected",
                    identity.server
                ),
                None,
            )
        })?;

        let arguments = match &args {
            Value::Object(map) => map.clone(),
            Value::Null => serde_json::Map::new(),
            _ => {
                return Err(McpError::invalid_params(
                    format!("arguments for MCP tool '{name}' must be a JSON object"),
                    None,
                ));
            }
        };
        let params = CallToolRequestParams::new(identity.tool.clone()).with_arguments(arguments);

        let response = tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                return Err(McpError::internal_error(
                    format!("MCP tool call '{name}' was cancelled"),
                    None,
                ));
            }
            response = service.call_tool(params) => response,
        };
        let response = response.map_err(|error| {
            service_error_to_mcp(&format!("MCP tool call '{name}' failed"), error)
        })?;

        let is_error = response.is_error.unwrap_or(false);
        let output = extract_output(&response);
        let detail = IpcToolCallDetail::Unknown {
            input: args,
            output: serde_json::to_value(&response).unwrap_or(Value::Null),
        };
        Ok(ToolExecutionResult {
            output,
            is_error,
            detail,
            truncated: false,
            spill_path: None,
        })
    }

    /// Hot-swaps the HTTP headers of a connected HTTP MCP server.
    ///
    /// Only the dynamic header map inside the server's [`HeaderInjectClient`]
    /// is replaced. The live MCP session is kept, and the frozen [`tools`]
    /// table (names, order and serialized schema bytes) is never touched.
    ///
    /// Returns `Ok(true)` when the server exists and supports hot-swappable
    /// headers; returns an error for unknown servers, stdio/SSE servers,
    /// malformed headers or reserved headers.
    ///
    /// [`tools`]: Self::tools
    pub fn update_http_headers(
        &self,
        srv: &str,
        h: &BTreeMap<String, String>,
    ) -> Result<bool, McpError> {
        let client = self.http_clients.get(srv).ok_or_else(|| {
            McpError::invalid_params(
                format!(
                    "cannot hot-update headers for MCP server '{srv}': not a connected HTTP server"
                ),
                None,
            )
        })?;
        client.hot_update_headers(h)?;
        tracing::debug!(
            server = %srv,
            header_names = ?client.header_names(),
            "hot-updated MCP HTTP headers"
        );
        Ok(true)
    }

    /// Alias for [`Self::update_http_headers`].
    pub fn hot_update_headers(
        &self,
        srv: &str,
        h: &BTreeMap<String, String>,
    ) -> Result<bool, McpError> {
        self.update_http_headers(srv, h)
    }

    /// Returns the sorted names (without values) of the dynamic headers
    /// currently applied to the named HTTP server.
    pub fn http_header_names(&self, srv: &str) -> Option<Vec<String>> {
        self.http_clients.get(srv).map(|client| client.header_names())
    }

    /// Gracefully closes every connected MCP server (including DELETE for HTTP
    /// sessions and stdio shutdown for child processes).
    pub async fn shutdown(self) {
        close_all(self.servers).await;
    }
}

/// Alias kept for callers that conceptually treat the manager as a pool.
pub type McpPool = McpManager;

struct ConnectedServer {
    service: RunningService<RoleClient, ()>,
    http_client: Option<HeaderInjectClient>,
    tools: Vec<Tool>,
}

async fn connect_one(
    server_name: &str,
    cfg: &IpcMcpServerConfig,
    lo: &reqwest::Client,
    ext: &reqwest::Client,
    cwd: &Path,
) -> Result<ConnectedServer, McpError> {
    match cfg {
        IpcMcpServerConfig::Http { url, headers, .. } => {
            validate_http_url(url).map_err(|error| {
                McpError::invalid_params(
                    format!("MCP server '{server_name}': {error}"),
                    None,
                )
            })?;
            let parsed_headers = parse_header_map(headers)?;
            let base_client = if is_loopback_url(url) {
                lo.clone()
            } else {
                ext.clone()
            };
            let http_client = HeaderInjectClient::new(base_client, parsed_headers);
            let transport_config = StreamableHttpClientTransportConfig::with_uri(url.clone());
            let transport = StreamableHttpClientTransport::with_client(
                http_client.clone(),
                transport_config,
            );
            let mut service: RunningService<RoleClient, ()> = ()
                .serve(transport)
                .await
                .map_err(|error| {
                    McpError::internal_error(
                        format!("failed to initialize HTTP MCP server '{server_name}': {error}"),
                        None,
                    )
                })?;
            match service.list_all_tools().await {
                Ok(tools) => Ok(ConnectedServer {
                    service,
                    http_client: Some(http_client),
                    tools,
                }),
                Err(error) => {
                    let _ = service.close().await;
                    Err(service_error_to_mcp(
                        &format!("failed to list tools for HTTP MCP server '{server_name}'"),
                        error,
                    ))
                }
            }
        }
        IpcMcpServerConfig::Stdio {
            command,
            args,
            env,
            ..
        } => {
            if command.trim().is_empty() {
                return Err(McpError::invalid_params(
                    format!("MCP server '{server_name}': stdio command must not be empty"),
                    None,
                ));
            }
            let mut command_builder = tokio::process::Command::new(command);
            command_builder.args(args);
            command_builder.current_dir(cwd);
            for (key, value) in env {
                command_builder.env(key, value);
            }
            // Explicitly pipe all three standard streams: the child must never
            // write to the host's stdout (which carries pure NDJSON).
            let builder = TokioChildProcess::builder(command_builder)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            let (transport, stderr) = builder.spawn().map_err(|error| {
                McpError::internal_error(
                    format!("failed to spawn stdio MCP server '{server_name}': {error}"),
                    None,
                )
            })?;
            if let Some(stderr) = stderr {
                tokio::spawn(drain_stderr(stderr));
            }
            let mut service: RunningService<RoleClient, ()> = ()
                .serve(transport)
                .await
                .map_err(|error| {
                    McpError::internal_error(
                        format!(
                            "failed to initialize stdio MCP server '{server_name}': {error}"
                        ),
                        None,
                    )
                })?;
            match service.list_all_tools().await {
                Ok(tools) => Ok(ConnectedServer {
                    service,
                    http_client: None,
                    tools,
                }),
                Err(error) => {
                    let _ = service.close().await;
                    Err(service_error_to_mcp(
                        &format!("failed to list tools for stdio MCP server '{server_name}'"),
                        error,
                    ))
                }
            }
        }
        IpcMcpServerConfig::Sse { .. } => Err(McpError::invalid_params(
            format!(
                "MCP server '{server_name}': SSE transport is not supported; configure a Streamable HTTP endpoint"
            ),
            None,
        )),
    }
}

async fn close_all(mut servers: BTreeMap<String, RunningService<RoleClient, ()>>) {
    for (server_name, mut service) in std::mem::take(&mut servers) {
        if let Err(error) = service.close().await {
            tracing::debug!(server = %server_name, error = %error, "MCP server close failed");
        }
    }
}

/// Drains child stderr so a chatty MCP server can never block on a full pipe.
/// Content is deliberately discarded to avoid leaking secrets into logs.
async fn drain_stderr(mut stderr: tokio::process::ChildStderr) {
    use tokio::io::AsyncReadExt;

    let mut buffer = [0u8; 4096];
    loop {
        match stderr.read(&mut buffer).await {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
    }
}

fn classify_mcp_tool_category(annotations: Option<&rmcp::model::ToolAnnotations>) -> ToolCategory {
    let is_read_only = annotations
        .is_some_and(|a| a.read_only_hint == Some(true) && a.destructive_hint != Some(true));
    if is_read_only {
        ToolCategory::ReadOnly
    } else {
        ToolCategory::Mutating
    }
}

fn tool_to_entry(server_name: &str, tool: &Tool) -> McpToolEntry {
    let tool_name = tool.name.to_string();
    let exposed_name = sanitize_mcp_tool_name(server_name, &tool_name);
    let description = tool
        .description
        .as_deref()
        .map(str::to_owned)
        .unwrap_or_default();
    let parameters = Value::Object((*tool.input_schema).clone());
    let identity = McpToolIdentity {
        server: server_name.to_owned(),
        tool: tool_name,
    };
    let category = classify_mcp_tool_category(tool.annotations.as_ref());
    let definition = ToolDefinition {
        name: exposed_name.clone(),
        description,
        parameters,
        category,
        mcp: Some(identity.clone()),
    };
    McpToolEntry {
        exposed_name,
        identity,
        definition,
    }
}

fn sanitize_component(part: &str) -> String {
    part.chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
                ch
            } else {
                '_'
            }
        })
        .collect()
}

/// Builds the public `mcp__<server>__<tool>` name, replacing characters outside
/// `[A-Za-z0-9_-]` with `_` and capping the result at 64 ASCII bytes.
pub fn sanitize_mcp_tool_name(server: &str, tool: &str) -> String {
    let mut name = format!(
        "mcp__{}__{}",
        sanitize_component(server),
        sanitize_component(tool)
    );
    if name.len() > MCP_TOOL_NAME_MAX_LEN {
        name.truncate(MCP_TOOL_NAME_MAX_LEN);
    }
    name
}

fn service_error_to_mcp(context: &str, error: rmcp::ServiceError) -> McpError {
    match error {
        rmcp::ServiceError::McpError(error) => error,
        other => McpError::internal_error(format!("{context}: {other}"), None),
    }
}

fn extract_output(response: &rmcp::model::CallToolResult) -> String {
    let text: Vec<String> = response
        .content
        .iter()
        .map(|block| content_block_text(block))
        .collect();
    if !text.is_empty() {
        return text.join("\n");
    }
    match &response.structured_content {
        Some(structured) => structured.to_string(),
        None => String::new(),
    }
}

fn content_block_text(block: &ContentBlock) -> String {
    if let Some(text) = block.as_text() {
        return text.text.clone();
    }
    serde_json::to_string(block).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_names_are_namespaced_and_sanitized() {
        assert_eq!(
            sanitize_mcp_tool_name("orchestrator", "member_task"),
            "mcp__orchestrator__member_task"
        );
        assert_eq!(
            sanitize_mcp_tool_name("my server", "tool/with:chars"),
            "mcp__my_server__tool_with_chars"
        );
        let long = sanitize_mcp_tool_name(&"s".repeat(100), &"t".repeat(100));
        assert_eq!(long.len(), MCP_TOOL_NAME_MAX_LEN);
        assert!(long.chars().all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '-'));
    }

    #[test]
    fn mcp_annotations_classify_read_only_vs_mutating() {
        assert_eq!(classify_mcp_tool_category(None), ToolCategory::Mutating);

        let ro = rmcp::model::ToolAnnotations::new().read_only(true);
        assert_eq!(classify_mcp_tool_category(Some(&ro)), ToolCategory::ReadOnly);

        let ro_destructive = rmcp::model::ToolAnnotations::new()
            .read_only(true)
            .destructive(true);
        assert_eq!(
            classify_mcp_tool_category(Some(&ro_destructive)),
            ToolCategory::Mutating
        );

        let explicit_rw = rmcp::model::ToolAnnotations::new().read_only(false);
        assert_eq!(
            classify_mcp_tool_category(Some(&explicit_rw)),
            ToolCategory::Mutating
        );
    }
}
