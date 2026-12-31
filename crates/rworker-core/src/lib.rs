//! Runtime manager, session actor, turn loop, approval gate, circuit breaker,
//! streaming throttle, and crash-only JSONL transcript recovery.

pub mod approval;
pub mod batch;
pub mod circuit_breaker;
pub mod config;
pub mod manager;
pub mod metrics;
pub mod session;
pub mod throttle;
pub mod transcript;

pub use approval::{
    build_permission_request, build_plan_approval_request, build_question_request,
    evaluate_approval, is_exempt_mcp_tool, is_preapproved_mcp_tool, ApprovalGate, ApprovalOutcome,
    ApprovalResolution,
};
pub use batch::{
    execute_tool_batch, partition_contiguous_runs, BatchContext, BatchOutcome, EventEmitter,
};
pub use circuit_breaker::CircuitBreaker;
pub use config::{
    build_catalog, extract_default_extra_models, extract_provider_models_overlay,
    is_anthropic_model_id, load_config_file, merge_models, merge_provider_options_with_config,
    parse_models_value, resolve_endpoint_config, resolve_endpoint_config_with_model, validate_mode,
    validate_thinking_option, ResolvedEndpointConfig, RuntimeOverrides, RworkerConfig,
    SessionSettings,
};
pub use manager::{RuntimeHub, RuntimeManager};
pub use metrics::{
    format_elapsed, format_session_metrics, format_timestamp_iso8601, format_tokens,
    format_turn_metrics, now_millis, timestamp_iso8601,
};
pub use session::{
    LlmDriverFactory, OpenAiDriverFactory, PendingSteer, ResponsesDriverFactory, SessionHandle,
    SessionMetricsState, WarmSessionState,
};
pub use throttle::{StreamThrottler, DEFAULT_THROTTLE_INTERVAL_MS};
pub use transcript::{
    list_transcript_summaries, load_and_recover_transcript, resolve_session_transcript_path,
    spawn_transcript_writer, RecoveredTranscript, TranscriptWriterHandle,
};
