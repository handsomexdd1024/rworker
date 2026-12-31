mod common;

use std::fs;
use std::path::Path;
use std::time::{Duration, SystemTime};

use common::{assert_error, assert_success, make_call, make_call_with_id, make_ctx, raw_call};
use rworker_tools::{fingerprint_from_path, resolve_path, BuiltInToolRegistry};
use rworker_wire::{IpcToolCallDetail, ToolCategory};
use serde_json::json;

fn write_fixture(cwd: &Path, rel: &str, content: &str) {
    let path = cwd.join(rel);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create fixture parent dir");
    }
    fs::write(path, content).expect("write fixture file");
}

fn expected_match_order() -> &'static str {
    "a.txt:2:needle alpha\nb.txt:1:needle beta\nb.txt:3:needle beta2\nsub/c.txt:1:needle gamma"
}

fn create_ignored_tree(cwd: &Path) {
    write_fixture(cwd, ".gitignore", "ignored.txt\nignored_dir/\n*.log\n");
    write_fixture(cwd, "a.txt", "first\nneedle alpha\n");
    write_fixture(cwd, "b.txt", "needle beta\nplain\nneedle beta2\n");
    write_fixture(cwd, "sub/c.txt", "needle gamma\n");
    write_fixture(cwd, "ignored.txt", "needle ignored\n");
    write_fixture(cwd, "ignored_dir/x.txt", "needle in ignored dir\n");
    write_fixture(cwd, "debug.log", "needle in ignored log\n");
    write_fixture(cwd, ".hidden.txt", "needle hidden file\n");
}

#[tokio::test]
async fn registry_exposes_eight_tools_and_categories() {
    let registry = BuiltInToolRegistry::new();
    let definitions = registry.definitions();
    let names: Vec<&str> = definitions.iter().map(|d| d.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "read",
            "write",
            "edit",
            "grep",
            "glob",
            "bash",
            "ask_user",
            "update_plan"
        ]
    );

    assert_eq!(registry.category("read"), Some(ToolCategory::ReadOnly));
    assert_eq!(registry.category("grep"), Some(ToolCategory::ReadOnly));
    assert_eq!(registry.category("glob"), Some(ToolCategory::ReadOnly));
    assert_eq!(registry.category("write"), Some(ToolCategory::Mutating));
    assert_eq!(registry.category("edit"), Some(ToolCategory::Mutating));
    assert_eq!(registry.category("bash"), Some(ToolCategory::Mutating));
    assert_eq!(registry.category("ask_user"), Some(ToolCategory::Mutating));
    assert_eq!(
        registry.category("update_plan"),
        Some(ToolCategory::Mutating)
    );
    assert_eq!(registry.category("unknown"), None);

    for definition in &definitions {
        assert_eq!(
            Some(definition.category),
            registry.category(&definition.name),
            "definition category mismatch for {}",
            definition.name
        );
        assert_eq!(definition.parameters["type"], "object");
        assert!(definition.parameters["required"].is_array());
        assert_eq!(definition.mcp, None);
    }

    let by_name = |name: &str| {
        definitions
            .iter()
            .find(|d| d.name == name)
            .expect("definition exists")
    };
    assert_eq!(
        by_name("read").parameters["properties"]["offset"]["default"],
        json!(1)
    );
    assert_eq!(
        by_name("read").parameters["properties"]["limit"]["default"],
        json!(2000)
    );
    assert_eq!(
        by_name("edit").parameters["properties"]["replace_all"]["default"],
        json!(false)
    );
    assert_eq!(
        by_name("bash").parameters["properties"]["timeout_ms"]["default"],
        json!(120_000)
    );
    assert_eq!(
        by_name("bash").parameters["properties"]["timeout_ms"]["maximum"],
        json!(600_000)
    );
}

#[tokio::test]
async fn write_creates_tracks_and_blocks_unread_overwrite() {
    let cwd_dir = tempfile::tempdir().expect("cwd");
    let spill_dir = tempfile::tempdir().expect("spill");
    let cwd = cwd_dir.path();
    let ctx = make_ctx(cwd, spill_dir.path(), "session-write");
    let registry = BuiltInToolRegistry::new();

    // New files may be created without a prior read, including nested parents.
    let created = registry
        .execute(
            &make_call(
                "write",
                json!({"file_path": "nested/dir/notes.txt", "content": "alpha\nbeta\ngamma\n"}),
            ),
            &ctx,
        )
        .await;
    assert_success(&created, "write new file");
    assert!(created.output.contains("Wrote"));
    let abs = resolve_path(cwd, "nested/dir/notes.txt");
    assert_eq!(
        fs::read_to_string(&abs).expect("read created file"),
        "alpha\nbeta\ngamma\n"
    );
    assert!(registry.tracker.has_read(&abs));
    assert_eq!(
        registry.tracker.recorded(&abs),
        Some(fingerprint_from_path(&abs).expect("fingerprint"))
    );
    assert!(matches!(
        created.detail,
        IpcToolCallDetail::Write { ref file_path, .. } if file_path.as_str() == "nested/dir/notes.txt"
    ));

    // A file created by write is tracked, so an immediate overwrite is allowed.
    let rewritten = registry
        .execute(
            &make_call(
                "write",
                json!({"file_path": "nested/dir/notes.txt", "content": "alpha\nbeta\ngamma\n"}),
            ),
            &ctx,
        )
        .await;
    assert_success(&rewritten, "write tracked file again");

    // An existing file that was never read must not be overwritten.
    write_fixture(cwd, "existing.txt", "original\n");
    let blocked = registry
        .execute(
            &make_call(
                "write",
                json!({"file_path": "existing.txt", "content": "destroyed\n"}),
            ),
            &ctx,
        )
        .await;
    assert_error(&blocked, "unread overwrite");
    assert!(blocked.output.contains("Dirty write blocked"));
    assert!(blocked.output.contains("not been read"));
    assert_eq!(
        fs::read_to_string(cwd.join("existing.txt")).expect("existing file"),
        "original\n"
    );
    assert!(!registry
        .tracker
        .has_read(&resolve_path(cwd, "existing.txt")));

    // Reading with offset/limit is 1-based, records the fingerprint, and
    // reports pagination metadata when additional lines remain.
    let partial = registry
        .execute(
            &make_call(
                "read",
                json!({"file_path": "nested/dir/notes.txt", "offset": 2, "limit": 1}),
            ),
            &ctx,
        )
        .await;
    assert_success(&partial, "read with offset");
    let expected_partial =
        "2\tbeta\n... (showing lines 2-2 of 3; 1 line remaining; pass offset=3 to continue)\n";
    assert_eq!(partial.output, expected_partial);
    match &partial.detail {
        IpcToolCallDetail::Read {
            content,
            offset,
            limit,
            ..
        } => {
            assert_eq!(content.as_deref(), Some(expected_partial));
            assert_eq!(*offset, Some(2));
            assert_eq!(*limit, Some(1));
        }
        other => panic!("unexpected detail: {other:?}"),
    }

    let full = registry
        .execute(
            &make_call("read", json!({"file_path": "nested/dir/notes.txt"})),
            &ctx,
        )
        .await;
    assert_success(&full, "read full file");
    assert_eq!(full.output, "1\talpha\n2\tbeta\n3\tgamma\n");

    let missing = registry
        .execute(
            &make_call("read", json!({"file_path": "missing.txt"})),
            &ctx,
        )
        .await;
    assert_error(&missing, "read missing file");
    assert!(missing.output.contains("Unable to read"));

    // Binary content containing NUL is rejected and not recorded as read.
    write_fixture(cwd, "binary.bin", "abc\0def");
    let binary = registry
        .execute(&make_call("read", json!({"file_path": "binary.bin"})), &ctx)
        .await;
    assert_error(&binary, "read binary file");
    assert!(binary.output.contains("NUL"));
    assert!(!registry.tracker.has_read(&resolve_path(cwd, "binary.bin")));

    // Absolute paths resolve correctly too.
    let absolute = registry
        .execute(
            &make_call("read", json!({"file_path": abs.to_string_lossy()})),
            &ctx,
        )
        .await;
    assert_success(&absolute, "read absolute path");
    assert_eq!(absolute.output, "1\talpha\n2\tbeta\n3\tgamma\n");
}

#[tokio::test]
async fn external_modification_blocks_write_and_edit_by_hash_and_mtime() {
    let cwd_dir = tempfile::tempdir().expect("cwd");
    let spill_dir = tempfile::tempdir().expect("spill");
    let cwd = cwd_dir.path();
    let ctx = make_ctx(cwd, spill_dir.path(), "session-dirty");
    let registry = BuiltInToolRegistry::new();

    write_fixture(cwd, "data.txt", "abc\n");
    let abs = resolve_path(cwd, "data.txt");
    let first_read = registry
        .execute(&make_call("read", json!({"file_path": "data.txt"})), &ctx)
        .await;
    assert_success(&first_read, "initial read");
    assert_eq!(first_read.output, "1\tabc\n");
    let recorded = registry
        .tracker
        .recorded(&abs)
        .expect("fingerprint recorded");
    assert_eq!(recorded.size_bytes, 4);
    assert_eq!(
        recorded.mtime_ns,
        fingerprint_from_path(&abs).unwrap().mtime_ns
    );
    assert_eq!(recorded.sha256, fingerprint_from_path(&abs).unwrap().sha256);

    // mtime-only external change with identical bytes is still rejected.
    let file = fs::OpenOptions::new()
        .write(true)
        .open(&abs)
        .expect("open data.txt");
    file.set_modified(SystemTime::UNIX_EPOCH + Duration::from_secs(1_000))
        .expect("set older mtime");
    drop(file);
    let blocked_mtime = registry
        .execute(
            &make_call(
                "write",
                json!({"file_path": "data.txt", "content": "fresh\n"}),
            ),
            &ctx,
        )
        .await;
    assert_error(&blocked_mtime, "write after mtime-only change");
    assert!(blocked_mtime.output.contains("modified externally"));
    assert_eq!(fs::read_to_string(&abs).unwrap(), "abc\n");
    let refreshed_mtime = registry
        .execute(&make_call("read", json!({"file_path": "data.txt"})), &ctx)
        .await;
    assert_success(&refreshed_mtime, "read after mtime change");

    // Same-size external content change: the sha256 hash catches it even if a
    // coarse filesystem timestamp happened to stay unchanged.
    write_fixture(cwd, "data.txt", "abd\n");
    let blocked_write = registry
        .execute(
            &make_call(
                "write",
                json!({"file_path": "data.txt", "content": "fresh\n"}),
            ),
            &ctx,
        )
        .await;
    assert_error(&blocked_write, "write after external edit");
    assert!(blocked_write.output.contains("modified externally"));
    assert_eq!(fs::read_to_string(&abs).unwrap(), "abd\n");

    let blocked_edit = registry
        .execute(
            &make_call(
                "edit",
                json!({"file_path": "data.txt", "old_string": "abd", "new_string": "xyz"}),
            ),
            &ctx,
        )
        .await;
    assert_error(&blocked_edit, "edit after external edit");
    assert!(blocked_edit.output.contains("Dirty write blocked"));
    assert!(blocked_edit.output.contains("modified externally"));
    assert_eq!(fs::read_to_string(&abs).unwrap(), "abd\n");

    // Re-reading refreshes the fingerprint so edits and writes work again.
    let refreshed = registry
        .execute(&make_call("read", json!({"file_path": "data.txt"})), &ctx)
        .await;
    assert_success(&refreshed, "refresh read");
    let allowed_write = registry
        .execute(
            &make_call(
                "write",
                json!({"file_path": "data.txt", "content": "fresh\n"}),
            ),
            &ctx,
        )
        .await;
    assert_success(&allowed_write, "write after refresh read");
    let allowed_edit = registry
        .execute(
            &make_call(
                "edit",
                json!({"file_path": "data.txt", "old_string": "fresh", "new_string": "FRE"}),
            ),
            &ctx,
        )
        .await;
    assert_success(&allowed_edit, "edit after write refreshed tracker");
    assert_eq!(fs::read_to_string(&abs).unwrap(), "FRE\n");
    assert!(registry.tracker.verify_unchanged(&abs).is_ok());

    // Deleting a tracked file externally also counts as a dirty change.
    let deletion_dir = tempfile::tempdir().expect("cwd2");
    let ctx2 = make_ctx(deletion_dir.path(), spill_dir.path(), "session-delete");
    write_fixture(deletion_dir.path(), "gone.txt", "gone\n");
    let read_gone = registry
        .execute(&make_call("read", json!({"file_path": "gone.txt"})), &ctx2)
        .await;
    assert_success(&read_gone, "read before delete");
    fs::remove_file(deletion_dir.path().join("gone.txt")).unwrap();
    let blocked_deleted = registry
        .execute(
            &make_call(
                "write",
                json!({"file_path": "gone.txt", "content": "new\n"}),
            ),
            &ctx2,
        )
        .await;
    assert_error(&blocked_deleted, "write after tracked file deleted");
    assert!(blocked_deleted.output.contains("modified externally"));
    assert!(!deletion_dir.path().join("gone.txt").exists());
}

#[tokio::test]
async fn edit_reports_real_line_context_for_zero_and_multiple_matches() {
    let cwd_dir = tempfile::tempdir().expect("cwd");
    let spill_dir = tempfile::tempdir().expect("spill");
    let cwd = cwd_dir.path();
    let ctx = make_ctx(cwd, spill_dir.path(), "session-edit");
    let registry = BuiltInToolRegistry::new();

    let source = "line1\ntarget x\nline3\nline4\nline5\nline6\nline7\nline8\ntarget y\nline10\n";
    write_fixture(cwd, "editme.txt", source);
    let read = registry
        .execute(&make_call("read", json!({"file_path": "editme.txt"})), &ctx)
        .await;
    assert_success(&read, "read before edit");

    // Multiple matches: report each match's real line number with +/-2 context.
    let multi = registry
        .execute(
            &make_call(
                "edit",
                json!({"file_path": "editme.txt", "old_string": "target", "new_string": "NOPE"}),
            ),
            &ctx,
        )
        .await;
    assert_error(&multi, "multi-match edit");
    assert!(multi.output.contains("matched 2 times"));
    assert!(multi.output.contains("Match 1 at line 2"));
    assert!(multi.output.contains("Match 2 at line 9"));
    assert!(multi.output.contains("1\tline1"));
    assert!(multi.output.contains("4\tline4"));
    assert!(multi.output.contains("7\tline7"));
    assert!(multi.output.contains("10\tline10"));
    assert!(!multi.output.contains("5\tline5"));
    assert!(!multi.output.contains("6\tline6"));
    assert_eq!(fs::read_to_string(cwd.join("editme.txt")).unwrap(), source);

    // Zero match for a composite old_string: hint the first line's real line
    // number and show +/-3 lines of context around it.
    let zero = registry
        .execute(
            &make_call(
                "edit",
                json!({
                    "file_path": "editme.txt",
                    "old_string": "line3\nmissing_middle\nline5",
                    "new_string": "replacement"
                }),
            ),
            &ctx,
        )
        .await;
    assert_error(&zero, "zero-match edit");
    assert!(zero.output.contains("was not found"));
    assert!(zero.output.contains("first line `line3` appears at line 3"));
    assert!(zero.output.contains("1\tline1"));
    assert!(zero.output.contains("2\ttarget x"));
    assert!(zero.output.contains("6\tline6"));
    assert!(!zero.output.contains("7\tline7"));
    assert_eq!(fs::read_to_string(cwd.join("editme.txt")).unwrap(), source);

    // Zero match where even the first line is absent: show first lines.
    let absent = registry
        .execute(
            &make_call(
                "edit",
                json!({"file_path": "editme.txt", "old_string": "zzz_missing", "new_string": "x"}),
            ),
            &ctx,
        )
        .await;
    assert_error(&absent, "absent hint edit");
    assert!(absent.output.contains("does not appear in the file"));
    assert!(absent.output.contains("First lines of the file"));
    assert!(absent.output.contains("1\tline1"));

    // replace_all succeeds, emits a unified diff, and updates the tracker.
    let replaced = registry
        .execute(
            &make_call(
                "edit",
                json!({
                    "file_path": "editme.txt",
                    "old_string": "target",
                    "new_string": "REPLACED",
                    "replace_all": true
                }),
            ),
            &ctx,
        )
        .await;
    assert_success(&replaced, "replace_all edit");
    assert!(replaced.output.contains("replaced 2 occurrence"));
    let diff = match &replaced.detail {
        IpcToolCallDetail::Edit { unified_diff, .. } => unified_diff.clone().expect("diff"),
        other => panic!("unexpected detail: {other:?}"),
    };
    assert!(diff.contains("-target x"));
    assert!(diff.contains("+REPLACED x"));
    assert!(diff.contains("-target y"));
    assert!(diff.contains("+REPLACED y"));
    let after_replace = fs::read_to_string(cwd.join("editme.txt")).unwrap();
    assert!(after_replace.contains("REPLACED x"));
    assert!(after_replace.contains("REPLACED y"));
    assert!(!after_replace.contains("target"));
    let abs = resolve_path(cwd, "editme.txt");
    assert!(registry.tracker.has_read(&abs));
    let allowed_write = registry
        .execute(
            &make_call(
                "write",
                json!({"file_path": "editme.txt", "content": "final\n"}),
            ),
            &ctx,
        )
        .await;
    assert_success(&allowed_write, "write after edit refreshed tracker");

    // Unique match works atomically and leaves no temporary files behind.
    write_fixture(cwd, "unique.txt", "alpha\nbeta\ngamma\n");
    let read_unique = registry
        .execute(&make_call("read", json!({"file_path": "unique.txt"})), &ctx)
        .await;
    assert_success(&read_unique, "read unique");
    let unique = registry
        .execute(
            &make_call(
                "edit",
                json!({"file_path": "unique.txt", "old_string": "beta", "new_string": "BETA"}),
            ),
            &ctx,
        )
        .await;
    assert_success(&unique, "unique edit");
    assert_eq!(
        fs::read_to_string(cwd.join("unique.txt")).unwrap(),
        "alpha\nBETA\ngamma\n"
    );
    let unique_diff = match &unique.detail {
        IpcToolCallDetail::Edit { unified_diff, .. } => unified_diff.clone().expect("diff"),
        other => panic!("unexpected detail: {other:?}"),
    };
    assert!(unique_diff.starts_with("--- a/unique.txt\n+++ b/unique.txt\n"));
    assert!(unique_diff.contains("-beta"));
    assert!(unique_diff.contains("+BETA"));
    assert!(registry
        .tracker
        .verify_unchanged(&resolve_path(cwd, "unique.txt"))
        .is_ok());
    let leftovers: Vec<String> = fs::read_dir(cwd)
        .unwrap()
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| name.starts_with(".rworker-edit-"))
        .collect();
    assert!(leftovers.is_empty(), "leftover temp files: {leftovers:?}");

    // Existing unread files, empty old_string, and missing files are rejected.
    write_fixture(cwd, "unread.txt", "x\n");
    let unread = registry
        .execute(
            &make_call(
                "edit",
                json!({"file_path": "unread.txt", "old_string": "x", "new_string": "y"}),
            ),
            &ctx,
        )
        .await;
    assert_error(&unread, "edit unread file");
    assert!(unread.output.contains("not been read"));

    let empty_old = registry
        .execute(
            &make_call(
                "edit",
                json!({"file_path": "unique.txt", "old_string": "", "new_string": "y"}),
            ),
            &ctx,
        )
        .await;
    assert_error(&empty_old, "empty old_string");
    assert!(empty_old.output.contains("must not be empty"));

    let missing_file = registry
        .execute(
            &make_call(
                "edit",
                json!({"file_path": "nope-missing.txt", "old_string": "a", "new_string": "b"}),
            ),
            &ctx,
        )
        .await;
    assert_error(&missing_file, "edit missing file");
    assert!(missing_file.output.contains("does not exist"));
}

#[tokio::test]
async fn grep_respects_gitignore_sorts_and_supports_filters_and_caps() {
    let cwd_dir = tempfile::tempdir().expect("cwd");
    let spill_dir = tempfile::tempdir().expect("spill");
    let cwd = cwd_dir.path();
    create_ignored_tree(cwd);
    let ctx = make_ctx(cwd, spill_dir.path(), "session-grep");
    let registry = BuiltInToolRegistry::new();

    // No .git directory exists: require_git(false) still honors .gitignore.
    let found = registry
        .execute(&make_call("grep", json!({"pattern": "needle"})), &ctx)
        .await;
    assert_success(&found, "grep default");
    assert_eq!(found.output.trim_end(), expected_match_order());
    match &found.detail {
        IpcToolCallDetail::Search {
            tool_name,
            file_paths,
            num_files,
            num_matches,
            truncated,
            mode,
            ..
        } => {
            assert_eq!(tool_name.as_deref(), Some("grep"));
            assert_eq!(
                file_paths,
                &Some(vec![
                    "a.txt".to_string(),
                    "b.txt".to_string(),
                    "sub/c.txt".to_string()
                ])
            );
            assert_eq!(*num_files, Some(3));
            assert_eq!(*num_matches, Some(4));
            assert_eq!(*truncated, Some(false));
            assert_eq!(mode.as_deref(), Some("content"));
        }
        other => panic!("unexpected detail: {other:?}"),
    }
    assert!(!found.output.contains("ignored"));
    assert!(!found.output.contains("debug.log"));
    assert!(!found.output.contains(".hidden.txt"));

    let case_sensitive = registry
        .execute(&make_call("grep", json!({"pattern": "NEEDLE"})), &ctx)
        .await;
    assert_success(&case_sensitive, "grep case sensitive");
    assert!(case_sensitive.output.contains("No matches found"));

    let insensitive = registry
        .execute(
            &make_call(
                "grep",
                json!({"pattern": "NEEDLE", "case_insensitive": true}),
            ),
            &ctx,
        )
        .await;
    assert_success(&insensitive, "grep case insensitive");
    assert_eq!(insensitive.output.trim_end(), expected_match_order());

    let filtered = registry
        .execute(
            &make_call("grep", json!({"pattern": "needle", "glob": "b.txt"})),
            &ctx,
        )
        .await;
    assert_success(&filtered, "grep glob filter");
    assert_eq!(
        filtered.output.trim_end(),
        "b.txt:1:needle beta\nb.txt:3:needle beta2"
    );
    assert!(matches!(
        filtered.detail,
        IpcToolCallDetail::Search {
            num_files: Some(1),
            num_matches: Some(2),
            ..
        }
    ));

    let sub = registry
        .execute(
            &make_call("grep", json!({"pattern": "needle", "path": "sub"})),
            &ctx,
        )
        .await;
    assert_success(&sub, "grep subdir");
    assert_eq!(sub.output, "sub/c.txt:1:needle gamma\n");

    let limited = registry
        .execute(
            &make_call("grep", json!({"pattern": "needle", "max_results": 2})),
            &ctx,
        )
        .await;
    assert_success(&limited, "grep capped");
    assert!(limited.output.contains("a.txt:2:needle alpha"));
    assert!(limited.output.contains("b.txt:1:needle beta"));
    assert!(!limited.output.contains("sub/c.txt"));
    assert!(limited.output.contains("[results truncated at 2 matches]"));
    assert!(matches!(
        limited.detail,
        IpcToolCallDetail::Search {
            num_matches: Some(2),
            truncated: Some(true),
            ..
        }
    ));

    let invalid = registry
        .execute(&make_call("grep", json!({"pattern": "("})), &ctx)
        .await;
    assert_error(&invalid, "invalid regex");
    assert!(invalid.output.contains("invalid regex"));
    assert!(matches!(
        invalid.detail,
        IpcToolCallDetail::Search {
            content: None,
            num_matches: None,
            ..
        }
    ));

    let missing_path = registry
        .execute(
            &make_call("grep", json!({"pattern": "needle", "path": "missing-dir"})),
            &ctx,
        )
        .await;
    assert_error(&missing_path, "missing grep path");
    assert!(missing_path.output.contains("Search path does not exist"));
}

#[tokio::test]
async fn grep_default_cap_is_500() {
    let cwd_dir = tempfile::tempdir().expect("cwd");
    let spill_dir = tempfile::tempdir().expect("spill");
    let cwd = cwd_dir.path();
    let mut content = String::new();
    for i in 0..505 {
        content.push_str(&format!("needle line {i}\n"));
    }
    write_fixture(cwd, "many.txt", &content);
    let ctx = make_ctx(cwd, spill_dir.path(), "session-grep-cap");
    let registry = BuiltInToolRegistry::new();

    let found = registry
        .execute(&make_call("grep", json!({"pattern": "needle"})), &ctx)
        .await;
    assert_success(&found, "grep default cap");
    assert!(found.output.contains("[results truncated at 500 matches]"));
    assert!(matches!(
        found.detail,
        IpcToolCallDetail::Search {
            num_files: Some(1),
            num_matches: Some(500),
            truncated: Some(true),
            ..
        }
    ));
    let result_lines = found
        .output
        .lines()
        .filter(|line| line.starts_with("many.txt:"))
        .count();
    assert_eq!(result_lines, 500);
}

#[tokio::test]
async fn glob_respects_gitignore_sorts_and_caps() {
    let cwd_dir = tempfile::tempdir().expect("cwd");
    let spill_dir = tempfile::tempdir().expect("spill");
    let cwd = cwd_dir.path();
    create_ignored_tree(cwd);
    let ctx = make_ctx(cwd, spill_dir.path(), "session-glob");
    let registry = BuiltInToolRegistry::new();

    let found = registry
        .execute(&make_call("glob", json!({"pattern": "*.txt"})), &ctx)
        .await;
    assert_success(&found, "glob *.txt");
    assert_eq!(found.output.trim_end(), "a.txt\nb.txt\nsub/c.txt");
    match &found.detail {
        IpcToolCallDetail::Search {
            file_paths,
            num_files,
            num_matches,
            truncated,
            mode,
            ..
        } => {
            assert_eq!(
                file_paths,
                &Some(vec![
                    "a.txt".to_string(),
                    "b.txt".to_string(),
                    "sub/c.txt".to_string()
                ])
            );
            assert_eq!(*num_files, Some(3));
            assert_eq!(*num_matches, None);
            assert_eq!(*truncated, Some(false));
            assert_eq!(mode.as_deref(), Some("files"));
        }
        other => panic!("unexpected detail: {other:?}"),
    }

    let sub = registry
        .execute(&make_call("glob", json!({"pattern": "sub/*.txt"})), &ctx)
        .await;
    assert_success(&sub, "glob sub/*.txt");
    assert_eq!(sub.output, "sub/c.txt\n");

    let ignored_log = registry
        .execute(&make_call("glob", json!({"pattern": "*.log"})), &ctx)
        .await;
    assert_success(&ignored_log, "glob ignored log");
    assert!(ignored_log.output.contains("No files matching"));

    let limited = registry
        .execute(
            &make_call("glob", json!({"pattern": "*.txt", "max_results": 2})),
            &ctx,
        )
        .await;
    assert_success(&limited, "glob capped");
    assert_eq!(
        limited.output.lines().take(3).collect::<Vec<_>>(),
        vec!["a.txt", "b.txt", "[results truncated at 2 files]"]
    );
    assert!(matches!(
        limited.detail,
        IpcToolCallDetail::Search {
            num_files: Some(2),
            truncated: Some(true),
            ..
        }
    ));

    let invalid = registry
        .execute(&make_call("glob", json!({"pattern": "["})), &ctx)
        .await;
    assert_error(&invalid, "invalid glob");
    assert!(invalid.output.contains("invalid glob pattern"));

    let missing_path = registry
        .execute(
            &make_call("glob", json!({"pattern": "*.txt", "path": "missing-dir"})),
            &ctx,
        )
        .await;
    assert_error(&missing_path, "missing glob path");
    assert!(missing_path.output.contains("Search path does not exist"));
}

#[tokio::test]
async fn glob_default_cap_is_1000_with_stable_sorted_order() {
    let cwd_dir = tempfile::tempdir().expect("cwd");
    let spill_dir = tempfile::tempdir().expect("spill");
    let cwd = cwd_dir.path();
    for i in 0..1005 {
        write_fixture(cwd, &format!("f{i:04}.txt"), "x");
    }
    let ctx = make_ctx(cwd, spill_dir.path(), "session-glob-cap");
    let registry = BuiltInToolRegistry::new();

    let found = registry
        .execute(&make_call("glob", json!({"pattern": "*.txt"})), &ctx)
        .await;
    assert_success(&found, "glob default cap");
    assert!(found.output.contains("[results truncated at 1000 files]"));
    let lines: Vec<&str> = found.output.lines().collect();
    assert_eq!(lines.len(), 1001);
    assert_eq!(lines[0], "f0000.txt");
    assert_eq!(lines[999], "f0999.txt");
    assert_eq!(lines[1000], "[results truncated at 1000 files]");
    assert!(matches!(
        found.detail,
        IpcToolCallDetail::Search {
            num_files: Some(1000),
            truncated: Some(true),
            ..
        }
    ));
}

#[tokio::test]
async fn registry_truncates_large_read_and_spills_full_output() {
    let cwd_dir = tempfile::tempdir().expect("cwd");
    let spill_dir = tempfile::tempdir().expect("spill");
    let cwd = cwd_dir.path();
    let ctx = make_ctx(cwd, spill_dir.path(), "sess-big");
    let registry = BuiltInToolRegistry::new();

    let line_body: String = "é".repeat(1000);
    let mut raw_expected = String::new();
    let mut file_content = String::new();
    for i in 0..40u32 {
        file_content.push_str(&line_body);
        file_content.push('\n');
        raw_expected.push_str(&format!("{}\t{}\n", i + 1, line_body));
    }
    write_fixture(cwd, "big.txt", &file_content);
    assert!(raw_expected.chars().count() > 32_000);

    let call = make_call_with_id("read", json!({"file_path": "big.txt"}), "large-read");
    let result = registry.execute(&call, &ctx).await;
    assert_success(&result, "large read");
    assert!(result.output.contains("output truncated"));
    assert!(!result.output.contains('\u{FFFD}'));

    let head: String = raw_expected.chars().take(16_000).collect();
    let tail: String = {
        let mut chars: Vec<char> = raw_expected.chars().collect();
        let start = chars.len() - 16_000;
        chars.drain(start..).collect()
    };
    assert!(result.output.starts_with(&head));
    assert!(result.output.ends_with(&tail));

    let spill_path = spill_dir.path().join("sess-big").join("large-read.log");
    assert!(result.output.contains(&spill_path.display().to_string()));
    assert!(result.output.contains("40 lines total"));
    let spilled = fs::read_to_string(&spill_path).expect("spill log exists");
    assert_eq!(spilled, raw_expected);

    // The timeline detail must carry the same bounded/truncated payload as
    // the tool output rather than the full raw file text.
    match &result.detail {
        IpcToolCallDetail::Read {
            content: Some(content),
            ..
        } => {
            assert_eq!(content, &result.output);
            let detail_chars = content.chars().count();
            assert_eq!(detail_chars, result.output.chars().count());
            assert!(detail_chars < raw_expected.chars().count());
            // Inline cap plus the short spill notice (path + line count).
            assert!(
                detail_chars <= ctx.spill.max_tool_output_chars + 512,
                "detail too large: {detail_chars}"
            );
            assert!(content.contains("output truncated"));
            assert!(!content.contains('\u{FFFD}'));
        }
        other => panic!("unexpected detail: {other:?}"),
    }
}

#[tokio::test]
async fn argument_decoding_json_string_and_override_input() {
    let cwd_dir = tempfile::tempdir().expect("cwd");
    let spill_dir = tempfile::tempdir().expect("spill");
    let cwd = cwd_dir.path();
    write_fixture(cwd, "notes.txt", "hello\nworld\n");
    let ctx = make_ctx(cwd, spill_dir.path(), "session-args");
    let registry = BuiltInToolRegistry::new();

    // Some providers send arguments_raw as a JSON-encoded string.
    let stringified = raw_call("read", r#""{\"file_path\":\"notes.txt\"}""#, "stringified");
    let result = registry.execute(&stringified, &ctx).await;
    assert_success(&result, "json-string arguments");
    assert_eq!(result.output, "1\thello\n2\tworld\n");

    // arguments_raw is always valid JSON (RawValue); a JSON string whose inner
    // text is not valid JSON is the malformed case parse_arguments must catch.
    let invalid = raw_call("read", r#""not valid json""#, "invalid-raw");
    let error = registry.execute(&invalid, &ctx).await;
    assert_error(&error, "invalid raw arguments");
    assert!(error.output.contains("Invalid JSON"));

    let mut overridden = invalid.clone();
    overridden.override_input = Some(json!({"file_path": "notes.txt"}));
    let fixed = registry.execute(&overridden, &ctx).await;
    assert_success(&fixed, "override input");
    assert_eq!(fixed.output, "1\thello\n2\tworld\n");

    let unknown = registry
        .execute(&make_call("not_a_tool", json!({})), &ctx)
        .await;
    assert_error(&unknown, "unknown tool");
    assert!(unknown.output.contains("Unknown tool"));
    assert!(matches!(unknown.detail, IpcToolCallDetail::Unknown { .. }));
}

#[tokio::test]
async fn large_grep_output_truncates_search_detail_and_spills() {
    let cwd_dir = tempfile::tempdir().expect("cwd");
    let spill_dir = tempfile::tempdir().expect("spill");
    let cwd = cwd_dir.path();
    let mut file_content = String::new();
    let mut raw_expected = String::new();
    for i in 1..=60u32 {
        let line = format!("needle-{i:02}-{}", "y".repeat(800));
        file_content.push_str(&line);
        file_content.push('\n');
        raw_expected.push_str(&format!("big-grep.txt:{i}:{line}\n"));
    }
    write_fixture(cwd, "big-grep.txt", &file_content);
    assert!(raw_expected.chars().count() > 32_000);

    let ctx = make_ctx(cwd, spill_dir.path(), "session-big-grep");
    let registry = BuiltInToolRegistry::new();
    let call = make_call_with_id("grep", json!({"pattern": "needle"}), "large-grep");
    let result = registry.execute(&call, &ctx).await;
    assert_success(&result, "large grep");
    assert!(result.output.contains("output truncated"));
    match &result.detail {
        IpcToolCallDetail::Search {
            content: Some(content),
            truncated: Some(truncated),
            ..
        } => {
            assert_eq!(content, &result.output);
            assert_eq!(*truncated, false, "results cap was not hit; only size cap");
            let detail_chars = content.chars().count();
            assert_eq!(detail_chars, result.output.chars().count());
            assert!(detail_chars < raw_expected.chars().count());
            assert!(
                detail_chars <= ctx.spill.max_tool_output_chars + 512,
                "search detail too large: {detail_chars}"
            );
        }
        other => panic!("unexpected detail: {other:?}"),
    }
    let spill_path = spill_dir
        .path()
        .join("session-big-grep")
        .join("large-grep.log");
    assert!(result.output.contains(&spill_path.display().to_string()));
    assert!(result.output.contains("60 lines total"));
    assert_eq!(
        fs::read_to_string(&spill_path).expect("spill log"),
        raw_expected
    );
}

#[tokio::test]
async fn large_write_detail_content_is_bounded() {
    let cwd_dir = tempfile::tempdir().expect("cwd");
    let spill_dir = tempfile::tempdir().expect("spill");
    let cwd = cwd_dir.path();
    let content = format!("start\n{}\nend\n", "w".repeat(70_000));
    let ctx = make_ctx(cwd, spill_dir.path(), "session-big-write");
    let registry = BuiltInToolRegistry::new();

    let result = registry
        .execute(
            &make_call(
                "write",
                json!({"file_path": "large-write.txt", "content": content}),
            ),
            &ctx,
        )
        .await;
    assert_success(&result, "large write");
    assert_eq!(
        fs::read_to_string(cwd.join("large-write.txt")).unwrap(),
        content
    );
    match &result.detail {
        IpcToolCallDetail::Write {
            content: Some(detail),
            ..
        } => {
            assert_eq!(detail.chars().count(), ctx.spill.max_tool_output_chars);
            assert!(detail.contains("content truncated"));
            assert!(detail.starts_with("start\n"));
            assert!(detail.ends_with("end\n"));
        }
        other => panic!("unexpected detail: {other:?}"),
    }
}

#[tokio::test]
async fn read_rejects_directories_and_truncates_very_long_lines() {
    let cwd_dir = tempfile::tempdir().expect("cwd");
    let spill_dir = tempfile::tempdir().expect("spill");
    let cwd = cwd_dir.path();
    fs::create_dir_all(cwd.join("subdir")).unwrap();
    write_fixture(cwd, "minified.js", &format!("var a='{}';\n", "x".repeat(5_000)));
    let ctx = make_ctx(cwd, spill_dir.path(), "session-read-opt");
    let registry = BuiltInToolRegistry::new();

    let dir_err = registry
        .execute(&make_call("read", json!({"file_path": "subdir"})), &ctx)
        .await;
    assert_error(&dir_err, "read directory");
    assert!(dir_err.output.contains("is a directory"));

    let min_res = registry
        .execute(&make_call("read", json!({"file_path": "minified.js"})), &ctx)
        .await;
    assert_success(&min_res, "read minified");
    assert!(min_res.output.contains("[line truncated:"));
    assert!(registry.tracker.has_read(&resolve_path(cwd, "minified.js")));
}

#[tokio::test]
async fn edit_rejects_noop_hints_crlf_emits_multi_hunk_diff_and_preserves_symlinks() {
    let cwd_dir = tempfile::tempdir().expect("cwd");
    let spill_dir = tempfile::tempdir().expect("spill");
    let cwd = cwd_dir.path();
    let ctx = make_ctx(cwd, spill_dir.path(), "session-edit-opt");
    let registry = BuiltInToolRegistry::new();

    // Multi-hunk diff when distant lines change via replace_all.
    let mut lines = Vec::new();
    for i in 1..=30 {
        if i == 2 || i == 28 {
            lines.push(format!("TOKEN line {i}"));
        } else {
            lines.push(format!("plain line {i}"));
        }
    }
    write_fixture(cwd, "multi.txt", &(lines.join("\n") + "\n"));
    assert_success(
        &registry
            .execute(&make_call("read", json!({"file_path": "multi.txt"})), &ctx)
            .await,
        "read multi",
    );

    // No-op edit rejected early.
    let noop = registry
        .execute(
            &make_call(
                "edit",
                json!({"file_path": "multi.txt", "old_string": "TOKEN", "new_string": "TOKEN"}),
            ),
            &ctx,
        )
        .await;
    assert_error(&noop, "noop edit");
    assert!(noop.output.contains("identical"));

    let edited = registry
        .execute(
            &make_call(
                "edit",
                json!({
                    "file_path": "multi.txt",
                    "old_string": "TOKEN",
                    "new_string": "FIXED",
                    "replace_all": true
                }),
            ),
            &ctx,
        )
        .await;
    assert_success(&edited, "multi-hunk edit");
    let diff = match &edited.detail {
        IpcToolCallDetail::Edit {
            unified_diff: Some(diff),
            ..
        } => diff,
        other => panic!("unexpected detail: {other:?}"),
    };
    assert_eq!(
        diff.matches("@@ ").count(),
        2,
        "expected 2 disjoint hunks in diff:\n{diff}"
    );

    // CRLF mismatch hint.
    write_fixture(cwd, "crlf.txt", "alpha\r\nbeta\r\ngamma\r\n");
    assert_success(
        &registry
            .execute(&make_call("read", json!({"file_path": "crlf.txt"})), &ctx)
            .await,
        "read crlf",
    );
    let crlf_err = registry
        .execute(
            &make_call(
                "edit",
                json!({
                    "file_path": "crlf.txt",
                    "old_string": "alpha\nbeta",
                    "new_string": "alpha\nBETA"
                }),
            ),
            &ctx,
        )
        .await;
    assert_error(&crlf_err, "crlf mismatch");
    assert!(crlf_err.output.contains("CRLF"));

    // Symlink preservation on Unix for both edit and write.
    #[cfg(unix)]
    {
        write_fixture(cwd, "real.txt", "before\n");
        std::os::unix::fs::symlink(cwd.join("real.txt"), cwd.join("link.txt")).unwrap();
        assert_success(
            &registry
                .execute(&make_call("read", json!({"file_path": "link.txt"})), &ctx)
                .await,
            "read symlink",
        );
        assert_success(
            &registry
                .execute(
                    &make_call(
                        "edit",
                        json!({"file_path": "link.txt", "old_string": "before", "new_string": "after"}),
                    ),
                    &ctx,
                )
                .await,
            "edit symlink",
        );
        assert!(fs::symlink_metadata(cwd.join("link.txt"))
            .unwrap()
            .file_type()
            .is_symlink());
        assert_eq!(fs::read_to_string(cwd.join("real.txt")).unwrap(), "after\n");

        assert_success(
            &registry
                .execute(
                    &make_call(
                        "write",
                        json!({"file_path": "link.txt", "content": "rewritten\n"}),
                    ),
                    &ctx,
                )
                .await,
            "write symlink",
        );
        assert!(fs::symlink_metadata(cwd.join("link.txt"))
            .unwrap()
            .file_type()
            .is_symlink());
        assert_eq!(
            fs::read_to_string(cwd.join("real.txt")).unwrap(),
            "rewritten\n"
        );
    }
}

#[tokio::test]
async fn grep_and_glob_support_binary_skip_include_alias_fixed_files_only_context_and_hidden() {
    let cwd_dir = tempfile::tempdir().expect("cwd");
    let spill_dir = tempfile::tempdir().expect("spill");
    let cwd = cwd_dir.path();
    create_ignored_tree(cwd);
    write_fixture(cwd, "bin.dat", "needle\0binary\n");
    write_fixture(cwd, ".git/config", "needle inside git\n");
    write_fixture(cwd, "regex.txt", "foo[1]+(bar)\nother\nctx1\nmatch_here\nctx2\n");
    let ctx = make_ctx(cwd, spill_dir.path(), "session-grep-opt");
    let registry = BuiltInToolRegistry::new();

    // Binary files containing NUL bytes are skipped.
    let no_bin = registry
        .execute(&make_call("grep", json!({"pattern": "needle"})), &ctx)
        .await;
    assert_success(&no_bin, "grep skips binary");
    assert!(!no_bin.output.contains("bin.dat"));

    // `include` alias works when `glob` is absent.
    let include_alias = registry
        .execute(
            &make_call("grep", json!({"pattern": "needle", "include": "b.txt"})),
            &ctx,
        )
        .await;
    assert_success(&include_alias, "grep include alias");
    assert_eq!(
        include_alias.output.trim_end(),
        "b.txt:1:needle beta\nb.txt:3:needle beta2"
    );

    // `fixed_strings` searches regex metacharacters literally.
    let fixed = registry
        .execute(
            &make_call(
                "grep",
                json!({"pattern": "foo[1]+(bar)", "fixed_strings": true}),
            ),
            &ctx,
        )
        .await;
    assert_success(&fixed, "grep fixed_strings");
    assert_eq!(fixed.output.trim_end(), "regex.txt:1:foo[1]+(bar)");

    // `files_only` returns unique paths and sets mode=files_with_matches.
    let files_only = registry
        .execute(
            &make_call("grep", json!({"pattern": "needle", "files_only": true})),
            &ctx,
        )
        .await;
    assert_success(&files_only, "grep files_only");
    assert_eq!(files_only.output.trim_end(), "a.txt\nb.txt\nsub/c.txt");
    assert!(matches!(
        files_only.detail,
        IpcToolCallDetail::Search {
            mode: Some(ref m),
            num_files: Some(3),
            num_matches: None,
            ..
        } if m == "files_with_matches"
    ));

    // `context_lines` includes surrounding lines.
    let with_ctx = registry
        .execute(
            &make_call(
                "grep",
                json!({"pattern": "match_here", "context_lines": 1}),
            ),
            &ctx,
        )
        .await;
    assert_success(&with_ctx, "grep context_lines");
    assert!(with_ctx.output.contains("regex.txt-3-ctx1"));
    assert!(with_ctx.output.contains("regex.txt:4:match_here"));
    assert!(with_ctx.output.contains("regex.txt-5-ctx2"));

    // `include_hidden: true` finds dotfiles while still excluding `.git/`.
    let hidden_grep = registry
        .execute(
            &make_call(
                "grep",
                json!({"pattern": "needle", "include_hidden": true}),
            ),
            &ctx,
        )
        .await;
    assert_success(&hidden_grep, "grep include_hidden");
    assert!(hidden_grep.output.contains(".hidden.txt:1:needle hidden file"));
    assert!(!hidden_grep.output.contains(".git/"));

    let hidden_glob = registry
        .execute(
            &make_call("glob", json!({"pattern": "*", "include_hidden": true})),
            &ctx,
        )
        .await;
    assert_success(&hidden_glob, "glob include_hidden");
    assert!(hidden_glob.output.contains(".hidden.txt"));
    assert!(!hidden_glob.output.contains(".git/"));

    // `timeout_ms: 0` on bash is rejected cleanly.
    let zero_timeout = registry
        .execute(
            &make_call("bash", json!({"command": "true", "timeout_ms": 0})),
            &ctx,
        )
        .await;
    assert_error(&zero_timeout, "bash zero timeout");
    assert!(zero_timeout.output.contains("at least 1"));
}

#[tokio::test]
async fn ask_user_and_update_plan_parse_and_format_for_paseo() {
    let req = rworker_tools::AskUserRequest::parse(&json!({
        "questions": [
            {
                "header": "Visibility",
                "question": "Public or private repo?",
                "options": [
                    { "label": "Public", "description": "Visible to everyone" },
                    { "label": "Private" }
                ]
            },
            {
                "header": "Features",
                "question": "Select features",
                "multi_select": true,
                "options": [
                    { "label": "A, B" },
                    { "label": "C" }
                ]
            }
        ]
    }))
    .expect("parse ask_user");
    assert_eq!(req.title, "Questions (2)");
    assert_eq!(req.questions[1].options[0].label, "A,B");
    let paseo_input = req.to_paseo_input();
    let qs = paseo_input["questions"].as_array().unwrap();
    assert_eq!(qs.len(), 2);
    assert_eq!(qs[0]["header"], "Visibility");
    assert_eq!(qs[0]["multiSelect"], false);
    assert_eq!(qs[1]["multiSelect"], true);

    let formatted = req.format_answers(
        Some(&json!({ "answers": { "Visibility": "Public", "Features": "A,B, C" } })),
        None,
        None,
    );
    assert!(formatted.contains("- Visibility: Public"));
    assert!(formatted.contains("- Features: A,B, C"));

    let plan = rworker_tools::UpdatePlanRequest::parse(&json!({
        "summary": "Rollout plan",
        "request_approval": true,
        "steps": [
            { "title": "Inspect protocol", "status": "done" },
            { "title": "Wire ask_user", "status": "in_progress", "active_form": "Wiring ask_user" },
            { "title": "Run tests", "status": "pending" }
        ]
    }))
    .expect("parse update_plan");
    assert!(plan.request_approval);
    let todos = plan.to_ipc_todo_items();
    assert_eq!(todos.len(), 3);
    assert!(todos[0].completed);
    assert_eq!(todos[0].status.as_deref(), Some("completed"));
    assert_eq!(todos[1].active_form.as_deref(), Some("Wiring ask_user"));
    let md = plan.render_markdown();
    assert!(md.contains("Rollout plan"));
    assert!(md.contains("- [x] Inspect protocol"));
    assert!(md.contains("- [-] Wire ask_user"));
    assert!(md.contains("- [ ] Run tests"));
}
