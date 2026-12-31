//! Built-in ACI tools for rworker: file primitives, search, shell execution
//! with process-group isolation, output truncation/spill, and frozen prompts.

pub mod prompt;
pub mod shell;
pub mod spill;
pub mod tools;
pub mod tracker;

pub use prompt::{
    build_frozen_system_prompt, discover_skills, parse_frontmatter_fields, parse_skill_invocation,
    resolve_skill_command, skill_commands, FrontmatterFields, SkillMeta, ACI_SYSTEM_PROMPT,
    SKILL_COMMAND_KIND,
};
pub use shell::{
    run_shell_command, ShellResult, DEFAULT_BASH_TIMEOUT_MS, KILL_GRACE, MAX_BASH_TIMEOUT_MS,
};
pub use spill::{count_lines, spill_notice, truncate_and_spill, TruncatedOutput};
pub use tools::{
    fingerprint_for_path, normalize_path, resolve_path, AskUserOption, AskUserQuestion,
    AskUserRequest, BuiltInToolRegistry, PlanStep, UpdatePlanRequest,
};
pub use tracker::{
    fingerprint_bytes, fingerprint_from_path, DirtyWriteError, FileFingerprint, FileReadTracker,
    ReadTracker,
};
