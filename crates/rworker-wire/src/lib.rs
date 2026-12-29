pub mod config;
pub mod error;
pub mod ipc;
pub mod ir;
pub mod tool;
pub mod transcript;
pub mod validate;

pub use config::{
    default_modes, default_responses_models, default_thinking_options, default_transcripts_dir,
    is_loopback_url, resolve_responses_endpoint, DEFAULT_BILI_PROXY_URL, DEFAULT_MODE_ID,
    DEFAULT_MODEL_ID, DEFAULT_THINKING_OPTION_ID, DEFAULT_UPSTREAM_BASE_URL,
};
pub use error::{RworkerError, WireError};
pub use ipc::*;
pub use ir::{
    AssistantItem, NormalizedUsage, ReasoningSummaryPart, ToolCallOutput, TurnEntry,
    UserContentPart,
};
pub use tool::{
    freeze_responses_tools, ProgressSink, PromptFreezeInput, SpillConfig, ToolCall, ToolCategory,
    ToolDefinition, ToolExecutionContext, ToolExecutionResult, ToolProgressEvent,
};
pub use transcript::{SessionHeader, TranscriptRecord};
pub use validate::{
    confine_transcript_path, is_safe_session_id, is_secret_header_name, redact_provider_options,
    validate_http_url,
};

#[cfg(test)]
mod tests {
    use super::*;
    use indexmap::IndexMap;
    use serde_json::value::RawValue;
    use serde_json::{json, Value};
    use std::collections::BTreeMap;

    #[test]
    fn transcript_record_preserves_raw_bytes_and_extra_order() {
        let raw_tools = r#"[ { "z": 1,  "a": 2 } ]"#;
        let raw_args = r#""{\"b\": 2,   \"a\": 1}""#;
        let line = format!(
            r#"{{"record_type":"turn_entry","entry":{{"role":"assistant","id":"a1","turn_id":"t1","items":[{{"type":"reasoning","id":"r1","encrypted_content":"enc","summary":[{{"type":"summary_text","text":"think"}}],"z_extra":  123,"a_extra":[2, 1],"m_extra":{{"k":"v"}}}},{{"type":"function_call","id":"fc1","call_id":"call_1","name":"read","arguments_raw":{raw_args}}}],"usage":{{"inputTokens":1000,"cachedInputTokens":750,"outputTokens":100,"reasoningTokens":20,"totalContextTokens":1000}},"timestamp_ms":42}}}}"#
        );

        let parsed: TranscriptRecord = serde_json::from_str(&line).expect("deserialize turn_entry");
        let TranscriptRecord::TurnEntry {
            entry: TurnEntry::Assistant { items, usage, .. },
        } = &parsed
        else {
            panic!("expected assistant turn entry");
        };

        assert_eq!(usage.as_ref().and_then(|u| u.cache_hit_pct()), Some(75.0));
        match &items[0] {
            AssistantItem::Reasoning { extra, .. } => {
                let keys: Vec<&str> = extra.keys().map(String::as_str).collect();
                assert_eq!(keys, vec!["z_extra", "a_extra", "m_extra"]);
                assert_eq!(extra["z_extra"].get(), "123");
                assert_eq!(extra["a_extra"].get(), "[2, 1]");
            }
            other => panic!("expected reasoning item, got {other:?}"),
        }
        match &items[1] {
            AssistantItem::FunctionCall { arguments_raw, .. } => {
                assert_eq!(arguments_raw.get(), raw_args);
                assert_eq!(
                    AssistantItem::decode_arguments_json_str(arguments_raw).unwrap(),
                    r#"{"b": 2,   "a": 1}"#
                );
            }
            other => panic!("expected function_call item, got {other:?}"),
        }

        let reencoded = serde_json::to_string(&parsed).expect("serialize turn_entry");
        assert!(reencoded.contains(raw_args));
        let z_pos = reencoded.find("\"z_extra\":123").expect("z_extra present");
        let a_pos = reencoded
            .find("\"a_extra\":[2, 1]")
            .expect("a_extra present");
        let m_pos = reencoded
            .find("\"m_extra\":{\"k\":\"v\"}")
            .expect("m_extra present");
        assert!(z_pos < a_pos && a_pos < m_pos);

        // Colliding key inside Reasoning.extra must not shadow built-in fields.
        let mut extra = IndexMap::new();
        extra.insert(
            "type".to_string(),
            RawValue::from_string("\"bogus\"".to_string()).unwrap(),
        );
        extra.insert(
            "keep".to_string(),
            RawValue::from_string("true".to_string()).unwrap(),
        );
        let item = AssistantItem::Reasoning {
            id: "r2".to_string(),
            encrypted_content: None,
            summary: vec![],
            status: None,
            extra,
        };
        let encoded_item = serde_json::to_string(&item).unwrap();
        assert!(!encoded_item.contains("bogus"));
        assert!(encoded_item.contains("\"keep\":true"));

        // SessionHeader frozen_tools_raw round-trips byte-for-byte.
        let header_line = format!(
            r#"{{"record_type":"session_header","schema_version":1,"session_id":"s1","cwd":"/repo","model":"byr/deepseek-v4.1-flash-coder","created_at_ms":1,"frozen_system_prompt":"sys","frozen_tools_raw":{raw_tools},"title":"demo"}}"#
        );
        let header_rec: TranscriptRecord =
            serde_json::from_str(&header_line).expect("deserialize header");
        let TranscriptRecord::SessionHeader(header) = &header_rec else {
            panic!("expected session header");
        };
        assert_eq!(header.frozen_tools_raw.get(), raw_tools);
        let header_out = serde_json::to_string(&header_rec).expect("serialize header");
        assert!(header_out.contains(raw_tools));
    }

    #[test]
    fn tool_call_always_serializes_null_error_when_not_failed() {
        for status in [
            IpcToolCallStatus::Running,
            IpcToolCallStatus::Completed,
            IpcToolCallStatus::Canceled,
        ] {
            let item = IpcTimelineItem::ToolCall {
                id: "t1".to_string(),
                revert_token: None,
                call_id: "c1".to_string(),
                name: "read".to_string(),
                mcp: None,
                detail: IpcToolCallDetail::Read {
                    file_path: "a.rs".to_string(),
                    content: None,
                    offset: None,
                    limit: None,
                },
                metadata: None,
                status,
                error: None,
            };
            let v: Value = serde_json::to_value(&item).unwrap();
            let obj = v.as_object().unwrap();
            assert!(obj.contains_key("error"), "error key must be present");
            assert!(obj["error"].is_null(), "error must be JSON null");
        }

        let failed = IpcTimelineItem::ToolCall {
            id: "t2".to_string(),
            revert_token: None,
            call_id: "c2".to_string(),
            name: "read".to_string(),
            mcp: None,
            detail: IpcToolCallDetail::Unknown {
                input: json!({"x": 1}),
                output: json!({"y": 2}),
            },
            metadata: None,
            status: IpcToolCallStatus::Failed,
            error: Some(json!({"message": "boom"})),
        };
        let v: Value = serde_json::to_value(&failed).unwrap();
        assert_eq!(v["error"], json!({"message": "boom"}));
    }

    #[test]
    fn nullable_patch_distinguishes_omitted_null_and_value() {
        let omitted: IpcConfigChanges = serde_json::from_str("{}").unwrap();
        assert_eq!(omitted.model, NullablePatch::Unchanged);
        assert_eq!(serde_json::to_string(&omitted).unwrap(), "{}");

        let reset: IpcConfigChanges = serde_json::from_str(r#"{"model":null}"#).unwrap();
        assert_eq!(reset.model, NullablePatch::Reset);
        assert_eq!(serde_json::to_string(&reset).unwrap(), r#"{"model":null}"#);

        let set: IpcConfigChanges = serde_json::from_str(r#"{"model":"byr/kimi-k3.1-pro"}"#).unwrap();
        assert_eq!(set.model, NullablePatch::Set("byr/kimi-k3.1-pro".to_string()));
        assert_eq!(
            serde_json::to_string(&set).unwrap(),
            r#"{"model":"byr/kimi-k3.1-pro"}"#
        );
    }

    #[test]
    fn catalog_endpoints_and_tool_freeze() {
        let models = default_responses_models();
        assert_eq!(models.len(), 7);
        assert!(models.iter().all(|m| !m.id.starts_with("anthropic/")));
        assert_eq!(
            models
                .iter()
                .find(|m| m.is_default == Some(true))
                .map(|m| m.id.as_str()),
            Some(DEFAULT_MODEL_ID)
        );
        assert_eq!(
            models
                .iter()
                .find(|m| m.id == "byr/kimi-k3.1-pro")
                .and_then(|m| m.context_window_max_tokens),
            Some(256_000)
        );

        assert_eq!(
            resolve_responses_endpoint("https://llmgw.byr.ink/v1/responses", None).unwrap(),
            "https://llmgw.byr.ink/v1/responses"
        );
        assert_eq!(
            resolve_responses_endpoint("https://llmgw.byr.ink/v1", Some("http://127.0.0.1:8787"))
                .unwrap(),
            "http://127.0.0.1:8787/bili/https://llmgw.byr.ink/v1/responses"
        );
        assert_eq!(
            resolve_responses_endpoint(
                "http://127.0.0.1:8787/bili/https://llmgw.byr.ink",
                Some("http://127.0.0.1:8787/")
            )
            .unwrap(),
            "http://127.0.0.1:8787/bili/https://llmgw.byr.ink/v1/responses"
        );
        assert!(is_loopback_url("http://127.0.0.1:8787"));
        assert!(is_loopback_url("http://localhost:8080/mcp"));
        assert!(is_loopback_url("http://[::1]:8787"));
        assert!(!is_loopback_url("https://llmgw.byr.ink"));

        let frozen = freeze_responses_tools(&[ToolDefinition {
            name: "read".to_string(),
            description: "Read a file".to_string(),
            parameters: json!({"type": "object", "properties": {}}),
            category: ToolCategory::ReadOnly,
            mcp: None,
        }])
        .unwrap();
        let parsed: Value = serde_json::from_str(frozen.get()).unwrap();
        assert_eq!(parsed[0]["type"], "function");
        assert_eq!(parsed[0]["name"], "read");
        assert_eq!(parsed[0]["strict"], false);

        let mut opts = BTreeMap::new();
        opts.insert("apiKey".to_string(), json!("secret"));
        opts.insert("model".to_string(), json!("ok"));
        let redacted = redact_provider_options(&opts);
        assert!(!redacted.contains_key("apiKey"));
        assert_eq!(redacted.get("model"), Some(&json!("ok")));
    }
}
