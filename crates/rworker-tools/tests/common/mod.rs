#![allow(dead_code)]

use std::collections::BTreeMap;
use std::path::Path;

use rworker_wire::{SpillConfig, ToolCall, ToolExecutionContext, ToolExecutionResult};
use serde_json::value::RawValue;
use serde_json::Value;
use tokio_util::sync::CancellationToken;

pub fn make_ctx(cwd: &Path, spill_root: &Path, session_id: &str) -> ToolExecutionContext {
    ToolExecutionContext {
        session_id: session_id.to_string(),
        cwd: cwd.to_path_buf(),
        env: BTreeMap::new(),
        spill: SpillConfig {
            max_tool_output_chars: 32_000,
            spill_root_dir: spill_root.to_path_buf(),
        },
        cancel: CancellationToken::new(),
        progress: None,
    }
}

pub fn make_call(name: &str, args: Value) -> ToolCall {
    make_call_with_id(name, args, &format!("call-{name}"))
}

pub fn make_call_with_id(name: &str, args: Value, call_id: &str) -> ToolCall {
    let raw = RawValue::from_string(args.to_string()).expect("serialize arguments");
    ToolCall {
        id: format!("toolu-{call_id}"),
        call_id: call_id.to_string(),
        name: name.to_string(),
        arguments_raw: raw,
        override_input: None,
    }
}

pub fn raw_call(name: &str, raw_arguments: &str, call_id: &str) -> ToolCall {
    let raw = RawValue::from_string(raw_arguments.to_string()).expect("raw arguments");
    ToolCall {
        id: format!("toolu-{call_id}"),
        call_id: call_id.to_string(),
        name: name.to_string(),
        arguments_raw: raw,
        override_input: None,
    }
}

pub fn assert_success(result: &ToolExecutionResult, context: &str) {
    assert!(
        !result.is_error,
        "{context}: expected success, got error output: {}",
        result.output
    );
}

pub fn assert_error(result: &ToolExecutionResult, context: &str) {
    assert!(
        result.is_error,
        "{context}: expected error, got success output: {}",
        result.output
    );
}

#[cfg(unix)]
pub fn process_alive(pid: i32) -> bool {
    if pid <= 0 {
        return false;
    }
    let rc = unsafe { libc::kill(pid, 0) };
    if rc == 0 {
        return true;
    }
    std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}
