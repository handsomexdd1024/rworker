//! `rworker` CLI entrypoint (`serve --stdio`, `exec`, `catalog`, `doctor`).

mod catalog;
mod doctor;
mod exec;
mod serve;

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand};
use rworker_wire::{default_config_file, default_transcripts_dir, ApiProtocol};
use tracing_subscriber::EnvFilter;

#[derive(Debug, Parser)]
#[command(
    name = "rworker",
    version,
    about = "Native OpenAI Responses, Chat Completions, and Anthropic Messages harness and Paseo runtime"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Run the multiplexed NDJSON IPC daemon over stdin/stdout (logs strictly stderr).
    Serve(ServeArgs),
    /// Execute a headless single/multi-step tool turn for debugging and smoke checks.
    Exec(ExecArgs),
    /// Print the available model catalog as JSON.
    Catalog(CatalogArgs),
    /// Check bili proxy reachability, resolved endpoints, and redacted environment.
    Doctor(DoctorArgs),
}

#[derive(Debug, Args)]
struct ServeArgs {
    /// Communicate over stdin/stdout using single-line NDJSON frames.
    #[arg(long)]
    stdio: bool,

    /// Override upstream OpenAI base URL (root, /v1, or full selected endpoint).
    #[arg(long)]
    upstream: Option<String>,

    /// Select wire protocol (responses, chat-completions, or anthropic-messages; aliases: chat, anthropic, messages).
    #[arg(long)]
    api_protocol: Option<ApiProtocol>,

    /// Override bili proxy URL (pass "off" or "false" to disable).
    #[arg(long)]
    bili: Option<String>,

    /// Override default model identifier.
    #[arg(long)]
    model: Option<String>,

    /// Override transcripts storage directory.
    #[arg(long, env = "RWORKER_TRANSCRIPTS_DIR")]
    transcripts_dir: Option<PathBuf>,

    /// Override rworker XDG config file path (defaults to ~/.config/rworker/config.json).
    #[arg(long, env = "RWORKER_CONFIG")]
    config: Option<PathBuf>,
}

#[derive(Debug, Args)]
struct ExecArgs {
    /// Working directory for built-in tools and skill discovery.
    #[arg(long)]
    cwd: Option<PathBuf>,

    /// Model identifier (defaults to byr/deepseek-v4.1-flash-coder).
    #[arg(long)]
    model: Option<String>,

    /// Override upstream OpenAI base URL (root, /v1, or full selected endpoint).
    #[arg(long)]
    upstream: Option<String>,

    /// Select wire protocol (responses, chat-completions, or anthropic-messages; aliases: chat, anthropic, messages).
    #[arg(long)]
    api_protocol: Option<ApiProtocol>,

    /// Override bili proxy URL (pass "off" or "false" to disable).
    #[arg(long)]
    bili: Option<String>,

    /// Permission mode (auto, ask, plan). Defaults to auto for non-interactive exec.
    #[arg(long, default_value = "auto")]
    mode: String,

    /// Thinking / reasoning effort (none, low, medium, high, xhigh).
    #[arg(long)]
    thinking: Option<String>,

    /// Explicit system prompt text.
    #[arg(long)]
    system_prompt: Option<String>,

    /// Additional instructions appended to the frozen system prompt.
    #[arg(long)]
    append_system_prompt: Option<String>,

    /// Emit raw single-line NDJSON outbound IPC events to stdout.
    #[arg(long)]
    json: bool,

    /// Override rworker XDG config file path (defaults to ~/.config/rworker/config.json).
    #[arg(long, env = "RWORKER_CONFIG")]
    config: Option<PathBuf>,

    /// Prompt text passed via flag (alternative to positional PROMPT or stdin).
    #[arg(short = 'p', long = "prompt", conflicts_with = "prompt_arg")]
    prompt_flag: Option<String>,

    /// Prompt text passed positionally (if omitted, reads from stdin).
    #[arg(value_name = "PROMPT")]
    prompt_arg: Option<String>,
}

#[derive(Debug, Args)]
struct CatalogArgs {
    /// Emit JSON catalog output (enabled by default for Paseo status compatibility).
    #[arg(long)]
    json: bool,

    /// Optional workspace path reserved for future catalog context.
    #[arg(long)]
    cwd: Option<PathBuf>,

    /// Override rworker XDG config file path (defaults to ~/.config/rworker/config.json).
    #[arg(long, env = "RWORKER_CONFIG")]
    config: Option<PathBuf>,
}

#[derive(Debug, Args)]
struct DoctorArgs {
    /// Override upstream OpenAI base URL (root, /v1, or full selected endpoint).
    #[arg(long)]
    upstream: Option<String>,

    /// Select wire protocol (responses, chat-completions, or anthropic-messages; aliases: chat, anthropic, messages) for diagnostics.
    #[arg(long)]
    api_protocol: Option<ApiProtocol>,

    /// Override bili proxy URL (pass "off" or "false" to disable).
    #[arg(long)]
    bili: Option<String>,

    /// Override rworker XDG config file path (defaults to ~/.config/rworker/config.json).
    #[arg(long, env = "RWORKER_CONFIG")]
    config: Option<PathBuf>,

    /// Emit structured JSON diagnostics.
    #[arg(long)]
    json: bool,
}

fn init_tracing() {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .try_init();
}

#[tokio::main]
async fn main() -> ExitCode {
    init_tracing();

    let cli = Cli::parse();
    let result = match cli.command {
        Command::Serve(args) => {
            if !args.stdio {
                eprintln!("error: `rworker serve` currently requires `--stdio`");
                return ExitCode::from(2);
            }
            let transcripts_dir = args.transcripts_dir.unwrap_or_else(default_transcripts_dir);
            let config_file = args.config.unwrap_or_else(default_config_file);
            serve::run_serve_stdio(serve::ServeOptions {
                upstream: args.upstream,
                bili: args.bili,
                api_protocol: args.api_protocol,
                model: args.model,
                config_file,
                transcripts_dir,
            })
            .await
        }
        Command::Exec(args) => exec::run_exec(args).await,
        Command::Catalog(args) => catalog::run_catalog(args),
        Command::Doctor(args) => doctor::run_doctor(args).await,
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err:#}");
            ExitCode::FAILURE
        }
    }
}
