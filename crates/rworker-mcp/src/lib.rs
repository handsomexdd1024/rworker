//! MCP client pool for rworker.
//!
//! Built on `rmcp` 3.17.1: Streamable HTTP servers use
//! [`HeaderInjectClient`] for zero-reconnect dynamic header rotation, and stdio
//! servers run as child processes with fully piped stdio.

pub mod headers;
pub mod manager;

pub use headers::{
    is_reserved_header_name, parse_header_map, validate_header_map, HeaderInjectClient,
};
pub use manager::{
    sanitize_mcp_tool_name, McpManager, McpPool, McpToolEntry, MCP_TOOL_NAME_MAX_LEN,
};
