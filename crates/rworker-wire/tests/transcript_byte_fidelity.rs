//! Integration tests for JSONL transcript round-trips and raw-byte fidelity.

use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use rworker_wire::{
    AssistantItem, IpcMetric, NormalizedUsage, SessionHeader, ToolCallOutput, TranscriptRecord,
    TurnEntry, UserContentPart,
};
use serde_json::Value;

fn raw_tools() -> &'static str {
    r#"[ {"type":"function",  "name":"read","description":"Read a file","parameters":{"z":1,  "a":[2, 1] },"strict":false} ]"#
}

fn raw_arguments() -> &'static str {
    r#""{\"z\":1,  \"s\":\"\\u00e9\\n\"}""#
}

fn sample_jsonl() -> String {
    let tools = raw_tools();
    let args = raw_arguments();
    let header = format!(
        r#"{{"record_type":"session_header","schema_version":1,"session_id":"sess-1","cwd":"/repo","model":"byr/deepseek-v4.1-flash-coder","created_at_ms":100,"frozen_system_prompt":"You are rworker.","frozen_tools_raw":{tools},"title":"byte fidelity"}}"#
    );
    let user = r#"{"record_type":"turn_entry","entry":{"role":"user","id":"u1","client_message_id":"cm1","content":[{"type":"text","text":"hello"},{"type":"image","mime_type":"image/png","data_base64":"iVBORw0KGgo="}],"is_steer":true,"timestamp_ms":1000}}"#;
    let assistant = format!(
        r#"{{"record_type":"turn_entry","entry":{{"role":"assistant","id":"a1","turn_id":"t1","items":[{{"type":"reasoning","id":"r1","encrypted_content":"enc_abc","summary":[{{"type":"summary_text","text":"step 1"}},{{"type":"summary_text","text":"step 2"}}],"status":"completed","z_extra":  123,"a_extra":{{"b": 2,   "a": 1}},"m_extra":[3,  1]}},{{"type":"message","id":"m1","text":"done","status":"completed"}},{{"type":"function_call","id":"fc1","call_id":"call_1","name":"read","arguments_raw":{args}}}],"usage":{{"inputTokens":1000,"cachedInputTokens":750,"outputTokens":100,"reasoningTokens":20,"totalContextTokens":1000}},"timestamp_ms":2000}}}}"#
    );
    let tool_batch = r#"{"record_type":"turn_entry","entry":{"role":"tool_batch_result","id":"tb1","turn_id":"t2","results":[{"call_id":"call_1","tool_name":"read","content":"file body","is_error":false,"truncated":false},{"call_id":"call_2","tool_name":"grep","content":"boom","is_error":true,"truncated":true,"spill_path":"/tmp/spill"}],"timestamp_ms":3000}}"#;
    let meta = r#"{"record_type":"turn_meta","turn_id":"t1","elapsed_ms":1234,"usage":{"inputTokens":10,"cachedInputTokens":0,"outputTokens":5,"reasoningTokens":0,"totalContextTokens":10},"metrics":[{"label":"turns","value":"1"}],"timestamp_ms":4000}"#;
    [header, user.to_string(), assistant, tool_batch.to_string(), meta.to_string()].join("\n")
}

#[test]
fn jsonl_transcript_record_disk_roundtrip_preserves_raw_bytes_and_extra_order() {
    let input = sample_jsonl();
    let parsed: Vec<TranscriptRecord> = input
        .lines()
        .map(|line| serde_json::from_str::<TranscriptRecord>(line).expect("parse record"))
        .collect();
    assert_eq!(parsed.len(), 5);

    // SessionHeader: frozen_tools_raw bytes are untouched, schema defaults retained.
    let TranscriptRecord::SessionHeader(header) = &parsed[0] else {
        panic!("expected session header");
    };
    assert_eq!(header.schema_version, 1);
    assert_eq!(header.session_id, "sess-1");
    assert_eq!(header.frozen_tools_raw.get(), raw_tools());
    assert_eq!(header.title.as_deref(), Some("byte fidelity"));

    // User entry with text + image and client_message_id.
    let TranscriptRecord::TurnEntry {
        entry: TurnEntry::User {
            id,
            client_message_id,
            content,
            is_steer,
            timestamp_ms,
        },
    } = &parsed[1]
    else {
        panic!("expected user entry");
    };
    assert_eq!(id, "u1");
    assert_eq!(client_message_id.as_deref(), Some("cm1"));
    assert!(is_steer);
    assert_eq!(*timestamp_ms, 1000);
    assert_eq!(
        content,
        &vec![
            UserContentPart::Text {
                text: "hello".to_string()
            },
            UserContentPart::Image {
                mime_type: "image/png".to_string(),
                data_base64: "iVBORw0KGgo=".to_string()
            }
        ]
    );

    // Assistant reasoning: extra key order and raw value bytes preserved.
    let TranscriptRecord::TurnEntry {
        entry: TurnEntry::Assistant {
            items, usage, ..
        },
    } = &parsed[2]
    else {
        panic!("expected assistant entry");
    };
    assert_eq!(usage.as_ref().and_then(|u| u.cache_hit_pct()), Some(75.0));
    match &items[0] {
        AssistantItem::Reasoning {
            id,
            encrypted_content,
            summary,
            status,
            extra,
        } => {
            assert_eq!(id, "r1");
            assert_eq!(encrypted_content.as_deref(), Some("enc_abc"));
            assert_eq!(summary.len(), 2);
            assert_eq!(summary[0].kind, "summary_text");
            assert_eq!(summary[1].text, "step 2");
            assert_eq!(status.as_deref(), Some("completed"));
            let keys: Vec<&str> = extra.keys().map(String::as_str).collect();
            assert_eq!(keys, vec!["z_extra", "a_extra", "m_extra"]);
            assert_eq!(extra["z_extra"].get(), "123");
            assert_eq!(extra["a_extra"].get(), r#"{"b": 2,   "a": 1}"#);
            assert_eq!(extra["m_extra"].get(), "[3,  1]");
        }
        other => panic!("expected reasoning item, got {other:?}"),
    }
    // FunctionCall: non-canonical JSON string literal is preserved exactly.
    match &items[2] {
        AssistantItem::FunctionCall {
            id,
            call_id,
            name,
            arguments_raw,
        } => {
            assert_eq!(id, "fc1");
            assert_eq!(call_id, "call_1");
            assert_eq!(name, "read");
            assert_eq!(arguments_raw.get(), raw_arguments());
            assert_eq!(
                AssistantItem::decode_arguments_json_str(arguments_raw).unwrap(),
                "{\"z\":1,  \"s\":\"\\u00e9\\n\"}"
            );
        }
        other => panic!("expected function_call item, got {other:?}"),
    }

    // ToolBatchResult preserves parallel outputs and spill metadata.
    let TranscriptRecord::TurnEntry {
        entry: TurnEntry::ToolBatchResult { results, .. },
    } = &parsed[3]
    else {
        panic!("expected tool batch result");
    };
    assert_eq!(
        results,
        &vec![
            ToolCallOutput {
                call_id: "call_1".to_string(),
                tool_name: "read".to_string(),
                content: "file body".to_string(),
                is_error: false,
                truncated: false,
                spill_path: None,
            },
            ToolCallOutput {
                call_id: "call_2".to_string(),
                tool_name: "grep".to_string(),
                content: "boom".to_string(),
                is_error: true,
                truncated: true,
                spill_path: Some("/tmp/spill".to_string()),
            },
        ]
    );
    assert_eq!(
        results[1].spill_path.as_deref(),
        Some("/tmp/spill"),
        "failed tool result keeps spill_path"
    );

    // TurnMeta round-trip.
    let TranscriptRecord::TurnMeta {
        turn_id,
        elapsed_ms,
        usage,
        metrics,
        timestamp_ms,
    } = &parsed[4]
    else {
        panic!("expected turn meta");
    };
    assert_eq!(turn_id, "t1");
    assert_eq!(*elapsed_ms, 1234);
    assert_eq!(
        usage,
        &Some(NormalizedUsage {
            input_tokens: 10,
            cached_input_tokens: 0,
            output_tokens: 5,
            reasoning_tokens: 0,
            total_context_tokens: 10,
            context_window_max_tokens: None,
        })
    );
    assert_eq!(
        metrics,
        &vec![IpcMetric {
            label: "turns".to_string(),
            value: "1".to_string(),
            tone: None,
        }]
    );
    assert_eq!(*timestamp_ms, 4000);

    // Serialize back to JSONL, write to disk, read back, and serialize again: byte-identical.
    let encoded: Vec<String> = parsed
        .iter()
        .map(|record| serde_json::to_string(record).expect("encode record"))
        .collect();

    // Header fields and raw values stay byte-faithful in serialized output.
    let header_out = &encoded[0];
    assert!(header_out.starts_with(r#"{"record_type":"session_header","#));
    assert!(header_out.contains(&format!(r#""frozen_tools_raw":{tools}"#, tools = raw_tools())));

    let assistant_out = &encoded[2];
    assert!(assistant_out.contains(&format!(
        r#""arguments_raw":{args}"#,
        args = raw_arguments()
    )));
    assert!(assistant_out.contains(r#""encrypted_content":"enc_abc""#));

    let z_pos = assistant_out
        .find(r#""z_extra":123"#)
        .expect("z_extra present");
    let a_pos = assistant_out
        .find(r#""a_extra":{"b": 2,   "a": 1}"#)
        .expect("a_extra present");
    let m_pos = assistant_out
        .find(r#""m_extra":[3,  1]"#)
        .expect("m_extra present");
    assert!(z_pos < a_pos && a_pos < m_pos, "extra order must be preserved");
    assert!(assistant_out.find(r#""status":"completed""#).unwrap() < z_pos);

    let jsonl = format!("{}\n", encoded.join("\n"));
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "rworker-wire-transcript-{}-{unique}.jsonl",
        std::process::id()
    ));
    fs::write(&path, &jsonl).expect("write jsonl");
    let on_disk = fs::read_to_string(&path).expect("read jsonl");
    let _ = fs::remove_file(&path);
    assert_eq!(on_disk, jsonl);

    let reparsed: Vec<TranscriptRecord> = on_disk
        .lines()
        .map(|line| serde_json::from_str::<TranscriptRecord>(line).expect("reparse record"))
        .collect();
    let reencoded: Vec<String> = reparsed
        .iter()
        .map(|record| serde_json::to_string(record).expect("re-encode record"))
        .collect();
    assert_eq!(reencoded, encoded, "second JSONL round-trip must be byte-identical");
}

#[test]
fn session_header_defaults_and_raw_tools_survive_transcript_roundtrip() {
    let raw_tools = r#"[
  {"type":"function","name":"bash","parameters":{"cmd":{"type":"string"}},"strict":false}
]"#;
    let line = format!(
        r#"{{"record_type":"session_header","session_id":"sess-2","cwd":"/work","model":"m","created_at_ms":7,"frozen_system_prompt":"sys","frozen_tools_raw":{raw_tools}}}"#
    );
    let record: TranscriptRecord = serde_json::from_str(&line).expect("parse header");
    let TranscriptRecord::SessionHeader(header) = &record else {
        panic!("expected session header");
    };
    assert_eq!(header.schema_version, 1, "missing schema_version defaults to 1");
    assert_eq!(header.title, None);
    assert_eq!(header.frozen_tools_raw.get(), raw_tools);

    let out = serde_json::to_string(&record).expect("serialize header");
    assert!(out.contains(r#""schema_version":1"#));
    assert!(!out.contains(r#""title":"#));
    assert!(!out.contains("null"));
    assert!(out.ends_with(&format!(r#""frozen_tools_raw":{raw_tools}}}"#)));

    // Direct SessionHeader serialization preserves raw bytes too.
    let direct = SessionHeader {
        schema_version: 1,
        session_id: "sess-2".to_string(),
        cwd: "/work".to_string(),
        model: "m".to_string(),
        created_at_ms: 7,
        frozen_system_prompt: "sys".to_string(),
        frozen_tools_raw: header.frozen_tools_raw.clone(),
        title: Some("t".to_string()),
    };
    let direct_out = serde_json::to_string(&direct).expect("serialize session header");
    assert!(direct_out.contains(&format!(r#""frozen_tools_raw":{raw_tools}"#)));
    assert!(direct_out.ends_with(r#""title":"t"}"#));

    // Unknown record_type is rejected rather than silently dropped.
    assert!(serde_json::from_str::<TranscriptRecord>(r#"{"record_type":"bogus"}"#).is_err());
}

#[test]
fn assistant_reasoning_roundtrip_preserves_nested_raw_values_and_ignores_colliding_extra() {
    use indexmap::IndexMap;
    use serde_json::value::RawValue;

    let extra_json = r#"{"z":  1,"a":{"k": 2,   "b": 3}}"#;
    let extra_inner = &extra_json[1..extra_json.len() - 1];
    let parsed: AssistantItem = serde_json::from_str(&format!(
        r#"{{"type":"reasoning","id":"r9","summary":[],{extra_inner}}}"#
    ))
    .expect("parse reasoning");

    let AssistantItem::Reasoning { extra, .. } = &parsed else {
        panic!("expected reasoning");
    };
    assert_eq!(extra.keys().map(String::as_str).collect::<Vec<_>>(), vec!["z", "a"]);

    let encoded = serde_json::to_string(&parsed).expect("encode reasoning");
    assert!(encoded.contains(r#""z":1"#));
    assert!(encoded.contains(r#""a":{"k": 2,   "b": 3}"#));
    assert!(encoded.find(r#""z":1"#).unwrap() < encoded.find(r#""a":{"k": 2,   "b": 3}"#).unwrap());

    // Colliding extra keys must not shadow or corrupt the built-in fields.
    let mut colliding_extra: IndexMap<String, Box<RawValue>> = IndexMap::new();
    colliding_extra.insert(
        "type".to_string(),
        RawValue::from_string("\"bogus\"".to_string()).unwrap(),
    );
    colliding_extra.insert(
        "keep".to_string(),
        RawValue::from_string("true".to_string()).unwrap(),
    );
    let colliding_item = AssistantItem::Reasoning {
        id: "r11".to_string(),
        encrypted_content: None,
        summary: Vec::new(),
        status: None,
        extra: colliding_extra,
    };
    let colliding_out = serde_json::to_string(&colliding_item).expect("serialize colliding");
    assert!(!colliding_out.contains("bogus"));
    assert!(colliding_out.contains(r#""keep":true"#));
    assert!(colliding_out.starts_with(r#"{"type":"reasoning","id":"r11","#));

    // Re-inserting raw values from decoded map keeps bytes intact.
    let mut manual_extra: IndexMap<String, Box<RawValue>> = IndexMap::new();
    manual_extra.insert(
        "x".to_string(),
        RawValue::from_string("[ 1,  2 ]".to_string()).unwrap(),
    );
    let item = AssistantItem::Reasoning {
        id: "r10".to_string(),
        encrypted_content: Some("enc".to_string()),
        summary: Vec::new(),
        status: None,
        extra: manual_extra,
    };
    let out = serde_json::to_value(&item).expect("serialize");
    assert_eq!(
        out,
        serde_json::json!({
            "type": "reasoning",
            "id": "r10",
            "encrypted_content": "enc",
            "summary": [],
            "x": Value::Array(vec![Value::from(1), Value::from(2)])
        })
    );
    let out_str = serde_json::to_string(&item).unwrap();
    assert!(out_str.contains(r#""x":[ 1,  2 ]"#));
}
