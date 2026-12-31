//! `rworker doctor` subcommand checking `bili` proxy health and redacted config.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::{self, Write};
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result};
use rworker_core::{resolve_endpoint_config, RuntimeOverrides};
use rworker_wire::{default_config_file, default_transcripts_dir, resolve_api_endpoint, ApiProtocol};
use serde_json::json;

use crate::DoctorArgs;

fn env_present(key: &str) -> bool {
    std::env::var(key)
        .ok()
        .map(|s| !s.trim().is_empty())
        .unwrap_or(false)
}

fn env_redacted_value(key: &str, secret: bool) -> String {
    if secret {
        if env_present(key) {
            "[REDACTED]".to_string()
        } else {
            "[UNSET]".to_string()
        }
    } else {
        std::env::var(key)
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "[UNSET]".to_string())
    }
}

fn write_stdout_ignoring_broken_pipe(bytes: &[u8]) -> Result<()> {
    let mut stdout = io::stdout().lock();
    match stdout.write_all(bytes).and_then(|()| stdout.flush()) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == io::ErrorKind::BrokenPipe => Ok(()),
        Err(err) => Err(err).context("failed to write doctor output to stdout"),
    }
}

pub async fn run_doctor(args: DoctorArgs) -> Result<()> {
    let config_file = args.config.unwrap_or_else(default_config_file);
    let overrides = RuntimeOverrides {
        upstream_base_url: args.upstream,
        bili_proxy_url: args.bili,
        api_protocol: args.api_protocol,
        config_file: Some(config_file.clone()),
        ..RuntimeOverrides::default()
    };

    let endpoint = resolve_endpoint_config(&overrides, &BTreeMap::new(), &BTreeMap::new())?;
    let resolved_url = resolve_api_endpoint(
        &endpoint.upstream_base_url,
        endpoint.bili_proxy_url.as_deref(),
        endpoint.api_protocol,
    )?;
    let transcripts_dir = std::env::var("RWORKER_TRANSCRIPTS_DIR")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(default_transcripts_dir);

    let (bili_status, bili_ok, bili_detail) = match endpoint.bili_proxy_url.as_deref() {
        None => ("disabled".to_string(), true, None),
        Some(bili_url) => {
            let stats_url = format!("{}/__bili/stats", bili_url.trim_end_matches('/'));
            let client = reqwest::Client::builder()
                .no_proxy()
                .connect_timeout(Duration::from_secs(3))
                .timeout(Duration::from_secs(5))
                .build()?;
            match client.get(&stats_url).send().await {
                Ok(resp) => {
                    let status = resp.status();
                    let body = resp.text().await.unwrap_or_default();
                    let ok = status.is_success();
                    let snippet: String = body.trim().chars().take(240).collect();
                    (
                        format!("http_{}", status.as_u16()),
                        ok,
                        if snippet.is_empty() {
                            None
                        } else {
                            Some(snippet)
                        },
                    )
                }
                Err(err) => ("unreachable".to_string(), false, Some(err.to_string())),
            }
        }
    };

    let env_report = json!({
        "RWORKER_UPSTREAM_URL": env_redacted_value("RWORKER_UPSTREAM_URL", false),
        "ANTHROPIC_BASE_URL": env_redacted_value("ANTHROPIC_BASE_URL", false),
        "OPENAI_BASE_URL": env_redacted_value("OPENAI_BASE_URL", false),
        "RWORKER_API_PROTOCOL": env_redacted_value("RWORKER_API_PROTOCOL", false),
        "BILLION_CONTEXT_ATTACH": env_redacted_value("BILLION_CONTEXT_ATTACH", false),
        "RWORKER_MODELS": env_redacted_value("RWORKER_MODELS", false),
        "RWORKER_CONFIG": env_redacted_value("RWORKER_CONFIG", false),
        "RWORKER_TRANSCRIPTS_DIR": env_redacted_value("RWORKER_TRANSCRIPTS_DIR", false),
        "RWORKER_API_KEY": env_redacted_value("RWORKER_API_KEY", true),
        "ANTHROPIC_API_KEY": env_redacted_value("ANTHROPIC_API_KEY", true),
        "OPENAI_API_KEY": env_redacted_value("OPENAI_API_KEY", true),
    });

    if args.json {
        let report = json!({
            "ok": bili_ok,
            "apiProtocol": endpoint.api_protocol.as_str(),
            "upstreamBaseUrl": endpoint.upstream_base_url,
            "biliProxyUrl": endpoint.bili_proxy_url,
            "resolvedEndpoint": resolved_url,
            "resolvedResponsesEndpoint": if endpoint.api_protocol == ApiProtocol::Responses {
                Some(resolved_url.clone())
            } else {
                None
            },
            "apiKeyConfigured": endpoint.api_key.is_some(),
            "configFile": config_file.display().to_string(),
            "configFileExists": config_file.exists(),
            "transcriptsDir": transcripts_dir.display().to_string(),
            "transcriptsDirExists": transcripts_dir.exists(),
            "biliStats": {
                "status": bili_status,
                "ok": bili_ok,
                "detail": bili_detail,
            },
            "env": env_report,
        });
        let mut bytes = serde_json::to_vec_pretty(&report)?;
        bytes.push(b'\n');
        write_stdout_ignoring_broken_pipe(&bytes)?;
    } else {
        let mut buf = String::new();
        let _ = writeln!(buf, "rworker doctor");
        let _ = writeln!(buf, "  api_protocol:       {}", endpoint.api_protocol.as_str());
        let _ = writeln!(buf, "  upstream_base_url:  {}", endpoint.upstream_base_url);
        let _ = writeln!(
            buf,
            "  bili_proxy_url:     {}",
            endpoint.bili_proxy_url.as_deref().unwrap_or("disabled")
        );
        let _ = writeln!(buf, "  endpoint:           {}", resolved_url);
        let _ = writeln!(
            buf,
            "  api_key_configured: {}",
            if endpoint.api_key.is_some() {
                "yes"
            } else {
                "no"
            }
        );
        let _ = writeln!(
            buf,
            "  config_file:        {} ({})",
            config_file.display(),
            if config_file.exists() {
                "exists"
            } else {
                "not found"
            }
        );
        let _ = writeln!(
            buf,
            "  transcripts_dir:    {} ({})",
            transcripts_dir.display(),
            if transcripts_dir.exists() {
                "exists"
            } else {
                "will create on first persist"
            }
        );
        let _ = writeln!(buf, "  bili_stats:         {} (ok={})", bili_status, bili_ok);
        if let Some(detail) = &bili_detail {
            let _ = writeln!(buf, "  bili_detail:        {detail}");
        }
        let _ = writeln!(buf, "  env:");
        if let Some(map) = env_report.as_object() {
            for (k, v) in map {
                let _ = writeln!(buf, "    {k}: {}", v.as_str().unwrap_or_default());
            }
        }
        write_stdout_ignoring_broken_pipe(buf.as_bytes())?;
    }

    if !bili_ok {
        anyhow::bail!("bili proxy health check failed ({bili_status})");
    }
    Ok(())
}
