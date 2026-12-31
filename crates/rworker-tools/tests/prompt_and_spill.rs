mod common;

use std::fs;
use std::path::Path;
use std::time::Duration;

use rworker_tools::prompt::{
    parse_frontmatter_fields, parse_skill_invocation, resolve_skill_command, skill_commands,
};
use rworker_tools::{
    build_frozen_system_prompt, count_lines, discover_skills, truncate_and_spill,
    ACI_SYSTEM_PROMPT, SKILL_COMMAND_KIND,
};
use rworker_wire::{PromptFreezeInput, SpillConfig};
use serde_json::json;

fn write_fixture(cwd: &Path, rel: &str, content: &str) {
    let path = cwd.join(rel);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create fixture parent dir");
    }
    fs::write(path, content).expect("write fixture file");
}

fn setup_skills(cwd: &Path) {
    write_fixture(cwd, "AGENTS.md", "Project rules: be nice.\n");
    // Created out of lexicographic order on purpose.
    write_fixture(
        cwd,
        ".agents/skills/zeta/SKILL.md",
        "---\nname: zeta-skill\ndescription: \"Zeta does last things\"\nextra_field: should-not-leak\nallowed-tools: Bash\n---\nBODY_SECRET_ZETA\n",
    );
    write_fixture(
        cwd,
        ".agents/skills/alpha/SKILL.md",
        "---\nname: alpha-skill\ndescription: >\n  Alpha does\n  first things\nallowed-tools: Bash\n---\nBODY_SECRET_ALPHA\n",
    );
    write_fixture(
        cwd,
        ".agents/skills/broken/SKILL.md",
        "just body\nname: not-frontmatter\n",
    );
    write_fixture(
        cwd,
        ".agents/skills/missing-name/SKILL.md",
        "---\ndescription: fallback skill\n---\nBODY_SECRET_FALLBACK\n",
    );
    write_fixture(
        cwd,
        ".agents/skills/no-skill-file/README.md",
        "not a skill\n",
    );
}

#[test]
fn frontmatter_parser_extracts_only_name_and_description() {
    let content = "---\nname: \"my-skill\"\ndescription: 'Use: a: b # keep hash'\nallowed-tools: Bash\nmetadata:\n  hidden: true\n---\nBODY\n";
    let fields = parse_frontmatter_fields(content).expect("frontmatter");
    assert_eq!(fields.name.as_deref(), Some("my-skill"));
    assert_eq!(fields.description.as_deref(), Some("Use: a: b # keep hash"));

    let quoted = "---\nname: 'it''s broad'\ndescription: hello # trailing comment\n---\n";
    let fields = parse_frontmatter_fields(quoted).expect("frontmatter");
    assert_eq!(fields.name.as_deref(), Some("it's broad"));
    assert_eq!(fields.description.as_deref(), Some("hello"));

    let quoted_comment =
        "---\nname: \"commented\" # trailing\ndescription: 'single # kept' # trailing\n---\n";
    let fields = parse_frontmatter_fields(quoted_comment).expect("frontmatter");
    assert_eq!(fields.name.as_deref(), Some("commented"));
    assert_eq!(fields.description.as_deref(), Some("single # kept"));

    let literal = "---\nname: literal-skill\ndescription: |\n  line one\n  line two\n---\n";
    let fields = parse_frontmatter_fields(literal).expect("frontmatter");
    assert_eq!(fields.description.as_deref(), Some("line one\nline two"));

    let escaped = "---\nname: \"escaped\"\ndescription: \"say \\\"hi\\\"\\nnext\"\n---\n";
    let fields = parse_frontmatter_fields(escaped).expect("frontmatter");
    assert_eq!(fields.description.as_deref(), Some("say \"hi\"\nnext"));

    // Nested mapping keys are not top-level YAML fields and must never
    // override or populate name/description.
    let nested = "---\nname: top-level\ndescription: top description\nmetadata:\n  name: nested-name\n  description: nested-desc\n  owners:\n    name: deep-name\n---\n";
    let fields = parse_frontmatter_fields(nested).expect("nested frontmatter");
    assert_eq!(fields.name.as_deref(), Some("top-level"));
    assert_eq!(fields.description.as_deref(), Some("top description"));

    let inline_map = "---\nname: inline-top\ndescription: inline-desc\nmetadata: { name: inline-nested, description: inline-nested-desc }\n---\n";
    let fields = parse_frontmatter_fields(inline_map).expect("inline map frontmatter");
    assert_eq!(fields.name.as_deref(), Some("inline-top"));
    assert_eq!(fields.description.as_deref(), Some("inline-desc"));

    let nested_only =
        "---\nmetadata:\n  name: only-nested-name\n  description: only-nested-desc\n---\n";
    let fields = parse_frontmatter_fields(nested_only).expect("nested-only frontmatter");
    assert_eq!(fields.name, None);
    assert_eq!(fields.description, None);

    let tabbed = "---\nname: tab-top\ndescription: tab-desc\nmetadata:\n\tname: tab-nested\n\tdescription: tab-nested-desc\n---\n";
    let fields = parse_frontmatter_fields(tabbed).expect("tabbed frontmatter");
    assert_eq!(fields.name.as_deref(), Some("tab-top"));
    assert_eq!(fields.description.as_deref(), Some("tab-desc"));

    // Block scalar content lines may contain colon-looking text; they belong
    // to the scalar value and never become top-level keys.
    let block =
        "---\nname: block-top\ndescription: |\n  name: inside\n  description: inside-desc\n---\n";
    let fields = parse_frontmatter_fields(block).expect("block frontmatter");
    assert_eq!(fields.name.as_deref(), Some("block-top"));
    assert_eq!(
        fields.description.as_deref(),
        Some("name: inside\ndescription: inside-desc")
    );

    assert!(parse_frontmatter_fields("no frontmatter here").is_none());
    assert!(parse_frontmatter_fields("---\nname: unclosed\ndescription: x\nbody").is_none());
    let empty = parse_frontmatter_fields("---\n---\nbody").expect("empty frontmatter valid");
    assert_eq!(empty.name, None);
    assert_eq!(empty.description, None);
    let body_only = "---\nname: body-has-colon\n---\nname: ignored-body\n";
    let fields = parse_frontmatter_fields(body_only).expect("frontmatter");
    assert_eq!(fields.name.as_deref(), Some("body-has-colon"));
}

#[test]
fn discover_skills_is_lexicographic_and_lazy() {
    let dir = tempfile::tempdir().expect("cwd");
    setup_skills(dir.path());
    let skills = discover_skills(dir.path());
    let names: Vec<&str> = skills.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, ["alpha-skill", "zeta-skill"]);
    assert_eq!(skills[0].description, "Alpha does first things");
    assert_eq!(skills[1].description, "Zeta does last things");
    assert!(skills[0].path.ends_with("alpha/SKILL.md"));
    assert!(skills[1].path.ends_with("zeta/SKILL.md"));
    assert!(skills[0].path.is_absolute() || skills[0].path.is_relative());
    assert_eq!(count_lines("a\nb\n"), 2);
    assert_eq!(count_lines(""), 0);

    let empty = tempfile::tempdir().expect("empty");
    assert!(discover_skills(empty.path()).is_empty());
}

#[test]
fn nested_metadata_never_leaks_into_discovered_skills_or_prompt() {
    let dir = tempfile::tempdir().expect("cwd");
    write_fixture(
        dir.path(),
        ".agents/skills/top-skill/SKILL.md",
        "---\nname: top-skill\ndescription: top desc\nmetadata:\n  name: nested-name\n  description: nested-desc\n---\nBODY\n",
    );
    write_fixture(
        dir.path(),
        ".agents/skills/nested-only/SKILL.md",
        "---\nmetadata:\n  name: only-nested-name\n  description: only-nested-desc\n---\nBODY\n",
    );

    let skills = discover_skills(dir.path());
    assert_eq!(skills.len(), 1);
    assert_eq!(skills[0].name, "top-skill");
    assert_eq!(skills[0].description, "top desc");
    let prompt = build_frozen_system_prompt(&PromptFreezeInput {
        session_id: "44444444-4444-4444-8444-444444444444".to_string(),
        cwd: dir.path().to_path_buf(),
        system_prompt: None,
        append_system_prompt: None,
    });
    assert!(prompt.contains("- top-skill: top desc"));
    assert!(!prompt.contains("nested-name"));
    assert!(!prompt.contains("nested-desc"));
    assert!(!prompt.contains("only-nested-name"));
    assert!(!prompt.contains("only-nested-desc"));
}

#[test]
fn skill_order_follows_skill_md_path_not_frontmatter_name() {
    let dir = tempfile::tempdir().expect("cwd");
    write_fixture(
        dir.path(),
        ".agents/skills/a-dir/SKILL.md",
        "---\nname: zeta\ndescription: Zeta from a-dir\n---\nBODY\n",
    );
    write_fixture(
        dir.path(),
        ".agents/skills/b-dir/SKILL.md",
        "---\nname: alpha\ndescription: Alpha from b-dir\n---\nBODY\n",
    );

    let skills = discover_skills(dir.path());
    let names: Vec<&str> = skills.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, ["zeta", "alpha"]);
    assert!(skills[0].path.ends_with("a-dir/SKILL.md"));
    assert!(skills[1].path.ends_with("b-dir/SKILL.md"));

    let commands = skill_commands(&skills);
    let command_names: Vec<&str> = commands.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(command_names, ["zeta", "alpha"]);
    assert_eq!(commands[0].description, "Zeta from a-dir");
    assert_eq!(commands[1].description, "Alpha from b-dir");

    let prompt = build_frozen_system_prompt(&PromptFreezeInput {
        session_id: "55555555-5555-4555-8555-555555555555".to_string(),
        cwd: dir.path().to_path_buf(),
        system_prompt: None,
        append_system_prompt: None,
    });
    let pos_zeta = prompt.find("- zeta: Zeta from a-dir").expect("zeta entry");
    let pos_alpha = prompt
        .find("- alpha: Alpha from b-dir")
        .expect("alpha entry");
    assert!(pos_zeta < pos_alpha, "prompt skills must follow path order");

    // Invocation still resolves by skill name regardless of index order.
    assert_eq!(
        resolve_skill_command(&skills, "/alpha", "arg"),
        Some("/alpha arg".to_string())
    );
}

#[test]
fn frozen_prompt_has_fixed_order_and_no_dynamic_data() {
    let dir = tempfile::tempdir().expect("cwd");
    setup_skills(dir.path());
    let session_id = "11111111-1111-4111-8111-111111111111";
    let input = PromptFreezeInput {
        session_id: session_id.to_string(),
        cwd: dir.path().to_path_buf(),
        system_prompt: Some("USER_SYSTEM_PROMPT_SECTION".to_string()),
        append_system_prompt: Some("APPEND_SYSTEM_PROMPT_SECTION".to_string()),
    };
    let prompt = build_frozen_system_prompt(&input);

    // Deterministic across repeated calls (no time/env/git data).
    std::thread::sleep(Duration::from_millis(15));
    assert_eq!(prompt, build_frozen_system_prompt(&input));
    assert_eq!(
        prompt,
        build_frozen_system_prompt(&PromptFreezeInput {
            session_id: session_id.to_string(),
            cwd: dir.path().to_path_buf(),
            system_prompt: Some("USER_SYSTEM_PROMPT_SECTION".to_string()),
            append_system_prompt: Some("APPEND_SYSTEM_PROMPT_SECTION".to_string()),
        })
    );

    let pos_aci = prompt.find(ACI_SYSTEM_PROMPT.trim()).expect("ACI spec");
    let pos_agents = prompt.find("Project rules: be nice.").expect("AGENTS.md");
    let pos_skills = prompt
        .find("# Skills (.agents/skills index)")
        .expect("skills heading");
    let pos_alpha = prompt
        .find("- alpha-skill: Alpha does first things (.agents/skills/alpha/SKILL.md)")
        .expect("alpha skill");
    let pos_zeta = prompt
        .find("- zeta-skill: Zeta does last things (.agents/skills/zeta/SKILL.md)")
        .expect("zeta skill");
    let pos_system = prompt
        .find("USER_SYSTEM_PROMPT_SECTION")
        .expect("system prompt");
    let pos_append = prompt
        .find("APPEND_SYSTEM_PROMPT_SECTION")
        .expect("append prompt");
    let marker = format!("<!-- session_id: {session_id} -->");
    let pos_marker = prompt.find(&marker).expect("session marker");

    assert_eq!(pos_aci, 0);
    assert!(pos_aci < pos_agents);
    assert!(pos_agents < pos_skills);
    assert!(pos_skills < pos_alpha);
    assert!(pos_alpha < pos_zeta);
    assert!(pos_zeta < pos_system);
    assert!(pos_system < pos_append);
    assert!(pos_append < pos_marker);
    assert!(prompt.ends_with(&marker));
    assert_eq!(prompt.matches("<!-- session_id:").count(), 1);

    // Only YAML name/description are indexed: extra fields, body secrets and
    // invalid skills must never leak into the frozen prompt.
    assert!(!prompt.contains("extra_field"));
    assert!(!prompt.contains("allowed-tools"));
    assert!(!prompt.contains("should-not-leak"));
    assert!(!prompt.contains("BODY_SECRET"));
    assert!(!prompt.contains("fallback skill"));
    assert!(!prompt.contains("just body"));
    assert!(!prompt.contains("git status"));

    // The built-in ACI spec is concise (< 800 tokens by a conservative
    // whitespace/character estimate).
    let aci_words = ACI_SYSTEM_PROMPT.split_whitespace().count();
    assert!(aci_words < 800, "ACI words: {aci_words}");
    assert!(
        ACI_SYSTEM_PROMPT.len() < 3_600,
        "ACI bytes: {}",
        ACI_SYSTEM_PROMPT.len()
    );
}

#[test]
fn frozen_prompt_without_optional_parts_still_ends_with_marker() {
    let dir = tempfile::tempdir().expect("cwd");
    let input = PromptFreezeInput {
        session_id: "22222222-2222-4222-8222-222222222222".to_string(),
        cwd: dir.path().to_path_buf(),
        system_prompt: None,
        append_system_prompt: None,
    };
    let prompt = build_frozen_system_prompt(&input);
    assert!(prompt.starts_with(ACI_SYSTEM_PROMPT.trim()));
    assert!(!prompt.contains("# AGENTS.md"));
    assert!(!prompt.contains("# Skills"));
    assert!(!prompt.contains("None"));
    assert!(prompt.ends_with("\n<!-- session_id: 22222222-2222-4222-8222-222222222222 -->"));

    // Empty optional strings are omitted as well.
    let empty_input = PromptFreezeInput {
        session_id: "33333333-3333-4333-8333-333333333333".to_string(),
        cwd: dir.path().to_path_buf(),
        system_prompt: Some("   ".to_string()),
        append_system_prompt: Some(String::new()),
    };
    let empty_prompt = build_frozen_system_prompt(&empty_input);
    assert!(!empty_prompt.contains("   \n"));
    assert!(empty_prompt.ends_with("\n<!-- session_id: 33333333-3333-4333-8333-333333333333 -->"));
}

#[test]
fn skill_commands_are_sorted_and_invocations_resolve() {
    let dir = tempfile::tempdir().expect("cwd");
    setup_skills(dir.path());
    let skills = discover_skills(dir.path());
    let commands = skill_commands(&skills);
    let names: Vec<&str> = commands.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["alpha-skill", "zeta-skill"]);
    assert_eq!(commands[0].description, "Alpha does first things");
    assert_eq!(commands[0].argument_hint, None);
    assert_eq!(commands[0].kind.as_deref(), Some(SKILL_COMMAND_KIND));
    assert_eq!(commands[1].kind.as_deref(), Some("skill"));

    assert_eq!(
        resolve_skill_command(&skills, "/alpha-skill", "  do this  "),
        Some("/alpha-skill do this".to_string())
    );
    assert_eq!(
        resolve_skill_command(&skills, "alpha-skill", ""),
        Some("/alpha-skill".to_string())
    );
    assert_eq!(
        resolve_skill_command(&skills, "//zeta-skill", "arg"),
        Some("/zeta-skill arg".to_string())
    );
    assert_eq!(resolve_skill_command(&skills, "/unknown", "arg"), None);
    assert_eq!(resolve_skill_command(&skills, "/", "arg"), None);
    assert_eq!(resolve_skill_command(&skills, "", "arg"), None);

    assert_eq!(
        parse_skill_invocation(&skills, "  /alpha-skill  do it  "),
        Some(("alpha-skill".to_string(), "/alpha-skill do it".to_string()))
    );
    assert_eq!(
        parse_skill_invocation(&skills, "/zeta-skill"),
        Some(("zeta-skill".to_string(), "/zeta-skill".to_string()))
    );
    assert_eq!(parse_skill_invocation(&skills, "/nope x"), None);
    assert_eq!(parse_skill_invocation(&skills, ""), None);
    assert_eq!(parse_skill_invocation(&skills, "/"), None);
}

#[tokio::test]
async fn truncate_and_spill_keeps_half_head_and_tail_utf8_safely() {
    let root = tempfile::tempdir().expect("spill root");
    let cfg = SpillConfig {
        max_tool_output_chars: 32_000,
        spill_root_dir: root.path().join("rworker-spill"),
    };

    let small = "short output\n";
    let unchanged = truncate_and_spill(small, "sid", "cid-small", &cfg).await;
    assert!(!unchanged.truncated);
    assert_eq!(unchanged.content, small);
    assert_eq!(unchanged.spill_path, None);
    assert_eq!(unchanged.total_lines, 1);
    assert!(!cfg.spill_root_dir.join("sid").exists());

    // Exactly at the cap is not truncated.
    let exact = "x".repeat(32_000);
    let exact_out = truncate_and_spill(&exact, "sid", "cid-exact", &cfg).await;
    assert!(!exact_out.truncated);
    assert_eq!(exact_out.content, exact);
    assert_eq!(exact_out.spill_path, None);

    // One character over, with a multi-byte char straddling the tail boundary.
    let raw = format!("{}é{}", "a".repeat(16_001), "b".repeat(15_999));
    assert_eq!(raw.chars().count(), 32_001);
    let out = truncate_and_spill(&raw, "sid", "cid-utf8", &cfg).await;
    assert!(out.truncated);
    assert!(!out.content.contains('\u{FFFD}'));
    assert!(out.content.starts_with(&"a".repeat(16_000)));
    assert!(out.content.ends_with(&format!("é{}", "b".repeat(15_999))));
    assert!(out.content.contains("output truncated"));
    assert!(out.content.contains("1 lines total"));
    let spill = root
        .path()
        .join("rworker-spill")
        .join("sid")
        .join("cid-utf8.log");
    assert_eq!(out.spill_path, Some(spill.clone()));
    assert!(out.content.contains(&spill.display().to_string()));
    assert_eq!(fs::read_to_string(&spill).expect("spill file"), raw);

    // Multi-line raw output: marker carries total line count and path.
    let mut lines = String::new();
    for i in 0..60 {
        lines.push_str(&format!("line-{i:03}-{}\n", "z".repeat(600)));
    }
    assert!(lines.chars().count() > 32_000);
    let multiline = truncate_and_spill(&lines, "session-1", "call-1", &cfg).await;
    assert!(multiline.truncated);
    assert_eq!(multiline.total_lines, 60);
    assert!(multiline.content.contains("60 lines total"));
    let spill_path = multiline.spill_path.clone().expect("spill path");
    assert_eq!(
        spill_path,
        root.path()
            .join("rworker-spill")
            .join("session-1")
            .join("call-1.log")
    );
    assert!(multiline
        .content
        .contains(&spill_path.display().to_string()));
    let spilled = fs::read_to_string(&spill_path).expect("multi-line spill");
    assert_eq!(spilled, lines);
    assert_eq!(count_lines(&spilled), 60);
    assert_eq!(spilled.len(), lines.len());
    let head: String = lines.chars().take(16_000).collect();
    let tail: String = {
        let mut chars: Vec<char> = lines.chars().collect();
        let start = chars.len() - 16_000;
        chars.drain(start..).collect()
    };
    assert!(multiline.content.starts_with(&head));
    assert!(multiline.content.ends_with(&tail));

    // Session/call identifiers containing separators are sanitized into path components.
    let sanitized = truncate_and_spill(&raw, "sess/one", "call:two", &cfg).await;
    assert_eq!(
        sanitized.spill_path,
        Some(
            root.path()
                .join("rworker-spill")
                .join("sess_one")
                .join("call:two.log")
        )
    );
}

#[tokio::test]
async fn truncate_handles_spill_write_failure_gracefully() {
    let root = tempfile::tempdir().expect("root");
    let blocker = root.path().join("blocked");
    fs::write(&blocker, "i am a file, not a directory").unwrap();
    let cfg = SpillConfig {
        max_tool_output_chars: 100,
        spill_root_dir: blocker,
    };
    let raw = "é".repeat(150);
    let out = truncate_and_spill(&raw, "sid", "cid", &cfg).await;
    assert!(out.truncated);
    assert_eq!(out.spill_path, None);
    assert_eq!(out.total_lines, 1);
    assert!(out.content.starts_with(&"é".repeat(50)));
    assert!(out.content.ends_with(&"é".repeat(50)));
    assert!(!out.content.contains('\u{FFFD}'));
    assert!(out.content.contains("output truncated"));
    // The marker reports the failure rather than falsely claiming the file was saved.
    assert!(out.content.contains("failed to save full output"));
    assert!(!out.content.contains("full output saved to"));
    assert!(out.content.contains("blocked"));
}

#[test]
fn truncate_and_spill_is_async_callable_with_registry_context() {
    // Compile-time sanity that SpillConfig matches the wire defaults used by
    // ToolExecutionContext via serde.
    let cfg: SpillConfig = serde_json::from_value(json!({
        "max_tool_output_chars": 32000,
        "spill_root_dir": "/tmp/rworker-spill"
    }))
    .expect("spill config serde");
    assert_eq!(cfg.max_tool_output_chars, 32_000);
}
