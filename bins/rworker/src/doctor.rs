//! `rworker doctor` subcommand checking `bili` proxy health and redacted config.

use std::collections::BTreeMap;
use std::io::{self, Write};
use std::time::Duration;

use anyhow::Result;
use rworker_core::{resolve_endpoint_config, RuntimeOverrides};
use rworker_wire::{default_transcripts_dir, resolve_responses_endpoint};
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
            "[SET]".to_string()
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

pub async fn run_doctor(args: DoctorArgs) -> Result<()> {
    let overrides = RuntimeOverrides {
        upstream_base_url: args.upstream,
        bili_proxy_url: args.bili,
        ..RuntimeOverrides::default()
    };

    let endpoint = resolve_endpoint_config(&overrides, &BTreeMap::new(), &BTreeMap::new())?;
    let resolved_url =
        resolve_responses_endpoint(&endpoint.upstream_base_url, endpoint.bili_proxy_url.as_deref())?;
    let transcripts_dir = default_transcripts_dir();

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
        "OPENAI_BASE_URL": env_redacted_value("OPENAI_BASE_URL", false),
        "BILLION_CONTEXT_ATTACH": env_redacted_value("BILLION_CONTEXT_ATTACH", false),
        "RWORKER_MODELS": env_redacted_value("RWORKER_MODELS", false),
        "RWORKER_API_KEY": env_redacted_value("RWORKER_API_KEY", true),
        "OPENAI_API_KEY": env_redacted_value("OPENAI_API_KEY", true),
    });

    if args.json {
        let report = json!({
            "ok": bili_ok,
            "upstreamBaseUrl": endpoint.upstream_base_url,
            "biliProxyUrl": endpoint.bili_proxy_url,
            "resolvedResponsesEndpoint": resolved_url,
            "apiKeyConfigured": endpoint.api_key.is_some(),
            "transcriptsDir": transcripts_dir.display().to_string(),
            "transcriptsDirExists": transcripts_dir.exists(),
            "biliStats": {
                "status": bili_status,
                "ok": bili_ok,
                "detail": bili_detail,
            },
            "env": env_report,
        });
        let mut stdout = io::stdout().lock();
        serde_json::to_writer_pretty(&mut stdout, &report)?;
        stdout.write_all(b"\n")?;
        stdout.flush()?;
    } else {
        println!("rworker doctor");
        println!("  upstream_base_url:  {}", endpoint.upstream_base_url);
        println!(
            "  bili_proxy_url:     {}",
            endpoint.bili_proxy_url.as_deref().unwrap_or("disabled")
        );
        println!("  responses_endpoint: {}", resolved_url);
        println!(
            "  api_key_configured: {}",
            if endpoint.api_key.is_some() {
                "yes"
            } else {
                "no"
            }
        );
        println!(
            "  transcripts_dir:    {} ({})",
            transcripts_dir.display(),
            if transcripts_dir.exists() {
                "exists"
            } else {
                "will create on first persist"
            }
        );
        println!("  bili_stats:         {} (ok={})", bili_status, bili_ok);
        if let Some(detail) = &bili_detail {
            println!("  bili_detail:        {detail}");
        }
        println!("  env:");
        if let Some(map) = env_report.as_object() {
            for (k, v) in map {
                println!("    {k}: {}", v.as_str().unwrap_or_default());
            }
        }
    }

    if !bili_ok {
        anyhow::bail!("bili proxy health check failed ({bili_status})");
    }
    Ok(())
}
