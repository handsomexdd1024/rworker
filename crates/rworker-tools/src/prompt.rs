//! Frozen system prompt builder, skill discovery (YAML frontmatter index), and
//! skill command parsing.

use std::fs;
use std::path::{Path, PathBuf};

use rworker_wire::{IpcCommand, PromptFreezeInput};

/// Built-in ACI tool specification injected at the head of every frozen prompt.
/// Kept well below 800 tokens and strictly static (no timestamps/env/git data).
pub const ACI_SYSTEM_PROMPT: &str = r#"You are an AI coding agent with access to eight built-in ACI tools. All paths are resolved relative to the session working directory.
- read(file_path, offset=1, limit=2000): read a UTF-8 text file with 1-based line numbers. Rejects directories, files over 16 MiB, and binary files containing NUL bytes. Records mtime/size/sha256 for dirty-write protection.
- write(file_path, content): create or atomically overwrite a file, creating parent directories. Overwriting requires a prior read in this session; if modified externally, re-read first.
- edit(file_path, old_string, new_string, replace_all=false): replace text after the dirty-write check. Zero or multiple matches fail with line context; writes atomically and returns a unified diff.
- grep(pattern, path=".", glob?, case_insensitive=false, fixed_strings=false, files_only=false, context_lines=0, include_hidden=false): search text files respecting .gitignore (skipping binaries); capped at 500 results.
- glob(pattern, path=".", include_hidden=false): find files matching a glob respecting .gitignore; capped at 1000 sorted paths.
- bash(command, timeout_ms=120000, range 1..=600000): run a shell command with no stdin and interleaved piped output in its own process group.
- ask_user(questions, title?, description?): pause and ask the user structured single-select, multi-select, or free-text questions when requirements or decisions need clarification.
- update_plan(steps, summary?, request_approval=false): publish/update the live task checklist; set request_approval=true when ready for user approval to exit plan mode and start implementation.
Outputs over 32,000 characters keep the first and last 50% inline and spill the full text to a log file. Never repeat a failing call unchanged; inspect preconditions first."#;

/// Kind string used for skill-backed commands in `IpcCommand`.
pub const SKILL_COMMAND_KIND: &str = "skill";

/// Metadata extracted from a skill's `SKILL.md` YAML frontmatter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillMeta {
    pub name: String,
    pub description: String,
    pub path: PathBuf,
}

/// Parsed shape of a `SKILL.md` YAML frontmatter.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FrontmatterFields {
    pub name: Option<String>,
    pub description: Option<String>,
}

fn strip_inline_comment(value: &str) -> &str {
    for (idx, ch) in value.char_indices() {
        if ch == '#' && (idx == 0 || value[..idx].ends_with([' ', '\t'])) {
            return value[..idx].trim_end();
        }
    }
    value
}

fn parse_scalar(raw: &str) -> String {
    let value = raw.trim();
    if let Some(rest) = value.strip_prefix('"') {
        let mut out = String::with_capacity(rest.len());
        let mut chars = rest.chars();
        while let Some(c) = chars.next() {
            if c == '"' {
                return out.trim().to_string();
            }
            if c == '\\' {
                match chars.next() {
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    Some(other) => {
                        out.push('\\');
                        out.push(other);
                    }
                    None => out.push('\\'),
                }
            } else {
                out.push(c);
            }
        }
        return out.trim().to_string();
    }
    if let Some(rest) = value.strip_prefix('\'') {
        let mut out = String::with_capacity(rest.len());
        let mut chars = rest.chars();
        while let Some(c) = chars.next() {
            if c == '\'' {
                if chars.clone().next() == Some('\'') {
                    chars.next();
                    out.push('\'');
                    continue;
                }
                return out.trim().to_string();
            }
            out.push(c);
        }
        return out.trim().to_string();
    }
    strip_inline_comment(value).trim().to_string()
}

fn split_key_value(line: &str) -> Option<(String, String)> {
    // Only column-zero keys are top-level YAML frontmatter keys. Indented lines
    // belong to nested mappings/sequences (or block scalar content, which is
    // handled before this function) and must never override top-level fields.
    if line.starts_with(' ') || line.starts_with('\t') {
        return None;
    }
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with('-') {
        return None;
    }
    let colon = trimmed.find(':')?;
    let key = trimmed[..colon].trim().to_string();
    let value = trimmed[colon + 1..].to_string();
    if key.is_empty() {
        return None;
    }
    Some((key, value))
}

fn assign_field(fields: &mut FrontmatterFields, key: &str, value: String) {
    match key.trim().trim_matches('"').trim_matches('\'') {
        "name" => fields.name = Some(value.trim().to_string()),
        "description" => fields.description = Some(value.trim().to_string()),
        _ => {}
    }
}

/// Extracts only `name` and `description` from a `SKILL.md` YAML frontmatter.
/// Returns `None` when the file does not start with a closed `---` frontmatter
/// block. Other frontmatter fields and the markdown body are ignored (lazy
/// index loading).
pub fn parse_frontmatter_fields(content: &str) -> Option<FrontmatterFields> {
    let mut lines = content.lines();
    let first = lines.next()?.trim_start_matches('\u{feff}').trim();
    if first != "---" {
        return None;
    }

    let mut fields = FrontmatterFields::default();
    let mut block_key: Option<(String, bool)> = None;
    let mut block_lines: Vec<String> = Vec::new();
    let mut closed = false;

    fn flush_block(
        fields: &mut FrontmatterFields,
        key: &str,
        literal: bool,
        block_lines: &[String],
    ) {
        let joined = if literal {
            block_lines.join("\n")
        } else {
            block_lines.join(" ")
        };
        assign_field(fields, key, joined);
    }

    for line in lines {
        let trimmed = line.trim();
        let is_delimiter = trimmed == "---" || trimmed == "...";
        if is_delimiter && block_key.is_some() {
            let (key, literal) = block_key.take().expect("block key");
            flush_block(&mut fields, &key, literal, &block_lines);
            block_lines.clear();
            closed = true;
            break;
        }
        if is_delimiter && block_key.is_none() {
            closed = true;
            break;
        }
        if let Some((key, literal)) = block_key.clone() {
            let is_block_line =
                line.starts_with(' ') || line.starts_with('\t') || trimmed.is_empty();
            if is_block_line {
                block_lines.push(line.trim_start().to_string());
                continue;
            }
            flush_block(&mut fields, &key, literal, &block_lines);
            block_key = None;
            block_lines.clear();
        }
        let Some((key, raw_value)) = split_key_value(line) else {
            continue;
        };
        let raw_scalar = raw_value.trim();
        let block_indicator = strip_inline_comment(raw_scalar).trim();
        match block_indicator {
            "|" | "|-" | "|+" => {
                block_key = Some((key, true));
                block_lines.clear();
            }
            ">" | ">-" | ">+" => {
                block_key = Some((key, false));
                block_lines.clear();
            }
            _ => assign_field(&mut fields, &key, parse_scalar(raw_scalar)),
        }
    }

    if let Some((key, literal)) = block_key {
        flush_block(&mut fields, &key, literal, &block_lines);
    }
    if !closed {
        return None;
    }
    Some(fields)
}

/// Discovers `cwd/.agents/skills/*/SKILL.md` in stable lexicographic order,
/// extracting only YAML frontmatter `name`/`description`.
pub fn discover_skills(cwd: &Path) -> Vec<SkillMeta> {
    let skills_dir = cwd.join(".agents").join("skills");
    let entries = match fs::read_dir(&skills_dir) {
        Ok(entries) => entries,
        Err(_) => return Vec::new(),
    };

    let mut dirs: Vec<(String, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if !file_type.is_dir() {
            continue;
        }
        let dir_name = entry.file_name().to_string_lossy().to_string();
        let skill_path = entry.path().join("SKILL.md");
        if !skill_path.is_file() {
            continue;
        }
        dirs.push((dir_name, skill_path));
    }
    dirs.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut skills = Vec::new();
    for (_, path) in dirs {
        let content = match fs::read_to_string(&path) {
            Ok(content) => content,
            Err(_) => continue,
        };
        let Some(fields) = parse_frontmatter_fields(&content) else {
            continue;
        };
        let Some(name) = fields.name.filter(|n| !n.is_empty()) else {
            continue;
        };
        let description = fields
            .description
            .unwrap_or_default()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        skills.push(SkillMeta {
            name,
            description,
            path,
        });
    }
    // Contract order is by `SKILL.md` path (directory name), not by the
    // frontmatter `name` value; keep name as a deterministic same-path fallback.
    skills.sort_by(|a, b| a.path.cmp(&b.path).then_with(|| a.name.cmp(&b.name)));
    skills
}

fn compact_description(description: &str) -> String {
    description.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Builds the frozen system prompt. Section order is fixed:
/// (1) built-in ACI spec, (2) `cwd/AGENTS.md`, (3) lex-sorted skill index,
/// (4) `systemPrompt`, (5) `appendSystemPrompt`, then `<!-- session_id: ... -->`.
/// Never includes timestamps, git status, or dynamic environment data.
pub fn build_frozen_system_prompt(inp: &PromptFreezeInput) -> String {
    let mut sections: Vec<String> = vec![ACI_SYSTEM_PROMPT.trim().to_string()];

    let agents_path = inp.cwd.join("AGENTS.md");
    if let Ok(content) = fs::read_to_string(&agents_path) {
        let trimmed = content.trim();
        if !trimmed.is_empty() {
            sections.push(format!("# AGENTS.md\n{trimmed}"));
        }
    }

    let skills = discover_skills(&inp.cwd);
    if !skills.is_empty() {
        let mut body = String::new();
        for skill in &skills {
            let rel_path = skill
                .path
                .strip_prefix(&inp.cwd)
                .unwrap_or(&skill.path)
                .to_string_lossy()
                .replace('\\', "/");
            body.push_str(&format!(
                "- {}: {} ({rel_path})\n",
                skill.name,
                compact_description(&skill.description)
            ));
        }
        sections.push(format!(
            "# Skills (.agents/skills index)\n{}",
            body.trim_end()
        ));
    }

    if let Some(system_prompt) = inp.system_prompt.as_deref() {
        if !system_prompt.trim().is_empty() {
            sections.push(system_prompt.to_string());
        }
    }
    if let Some(append) = inp.append_system_prompt.as_deref() {
        if !append.trim().is_empty() {
            sections.push(append.to_string());
        }
    }

    let mut out = sections.join("\n\n");
    out.push_str(&format!("\n<!-- session_id: {} -->", inp.session_id));
    out
}

/// Builds `IpcCommand` entries for the skill index (sorted by `SKILL.md` path).
pub fn skill_commands(skills: &[SkillMeta]) -> Vec<IpcCommand> {
    let mut sorted = skills.to_vec();
    sorted.sort_by(|a, b| a.path.cmp(&b.path).then_with(|| a.name.cmp(&b.name)));
    sorted
        .into_iter()
        .map(|skill| IpcCommand {
            name: skill.name,
            description: skill.description,
            argument_hint: None,
            kind: Some(SKILL_COMMAND_KIND.to_string()),
        })
        .collect()
}

/// Resolves a `prompt.command` skill invocation. Strips a leading `/` from the
/// requested name, verifies it against discovered skills, and returns the user
/// turn text (`/<name>` or `/<name> <trimmed arguments>`). Returns `None` for
/// unknown commands.
pub fn resolve_skill_command(skills: &[SkillMeta], name: &str, arguments: &str) -> Option<String> {
    let wanted = name.trim().trim_start_matches('/');
    if wanted.is_empty() {
        return None;
    }
    let skill = skills.iter().find(|s| s.name == wanted)?;
    let args = arguments.trim();
    if args.is_empty() {
        Some(format!("/{}", skill.name))
    } else {
        Some(format!("/{} {}", skill.name, args))
    }
}

/// Parses a raw slash command invocation against the discovered skills.
/// Returns `Some((skill_name, turn_text))` for a known skill.
pub fn parse_skill_invocation(
    skills: &[SkillMeta],
    raw_command_line: &str,
) -> Option<(String, String)> {
    let line = raw_command_line.trim();
    let line = line.trim_start_matches('/');
    let mut parts = line.split_whitespace();
    let name = parts.next()?;
    let arguments = line[name.len()..].trim();
    let skill = skills
        .iter()
        .find(|s| s.name == name)
        .map(|s| s.name.clone())?;
    let turn = resolve_skill_command(skills, &name, arguments)?;
    Some((skill, turn))
}
