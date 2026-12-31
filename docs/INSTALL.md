# Local Install & Smoke Check Guide

This guide installs `rworker` and the `rworker-direct` Paseo plugin locally and verifies the selected OpenAI Responses (default) or OpenAI-compatible Chat Completions path through `bili@dsh.service` on `127.0.0.1:8787`.

> **Safety Boundaries**
> - Supports **OpenAI Responses (`/v1/responses`, default)** and **OpenAI-compatible Chat Completions (`/v1/chat/completions`)**; there is no Anthropic provider or `anthropic/*` model support.
> - Uses `127.0.0.1:8787` (`bili@dsh.service`) only. Do **not** bind or route through `:8788` or `:8789`.
> - Back up `~/.local/share/paseo/config.json` before editing it manually. Automated tools/agents must never edit it or restart the Paseo daemon directly.

## 1. Build & Install `rworker`

```bash
cargo build --release
install -Dm755 target/release/rworker "${HOME}/.local/bin/rworker"
command -v rworker && rworker --version
```

Ensure `~/.local/bin` is on the `PATH` visible to the Paseo daemon.

## 2. Install the Paseo Plugin (`rworker-direct`)

```bash
(cd plugin && npm ci)
PASEO_HOME="${HOME}/.local/share/paseo" /opt/Paseo/resources/bin/paseo plugin install "$(pwd)/plugin"
```

Verify the catalog check command that Paseo's plugin status probe invokes:

```bash
rworker catalog | head -n 40
```

## 3. Configure `~/.local/share/paseo/config.json` (Redacted Template)

Merge the following redacted snippet into `~/.local/share/paseo/config.json` (do **not** commit real API keys). If plugins are currently disabled in your config, also ensure top-level `"pluginsEnabled": true` is set.

Keep `biliProxyUrl` on `http://127.0.0.1:8787` (never `:8788` / `:8789`), and use `byr/*` OpenAI-compatible models. The 7 default `byr/*` models are built into `rworker`'s catalog, so list string IDs under `shownModels` (NOT `options.models`). `apiProtocol` is optional and defaults to `responses` when no CLI, provider, or environment selection exists:

```json
{
  "pluginsEnabled": true,
  "agents": {
    "providers": {
      "rworker": {
        "enabled": true,
        "shownModels": [
          "byr/deepseek-v4.1-flash-coder",
          "byr/deepseek-v4.1-flash-fast-coder",
          "byr/deepseek-v4.1-flash-research",
          "byr/deepseek-v4.1-flash-fast-builder",
          "byr/deepseek-v4.1-flash-fast-integrator",
          "byr/kimi-k3.1-pro",
          "byr/qwen3.8-flash"
        ],
        "options": {
          "upstreamBaseUrl": "https://llmgw.byr.ink",
          "biliProxyUrl": "http://127.0.0.1:8787",
          "apiProtocol": "responses",
          "apiKey": "<YOUR_UPSTREAM_API_KEY>"
        }
      }
    }
  }
}
```

To add or override custom models via `options.models`, each entry **must** be a `ProviderModel` object matching `plugin/server/mapping.ts` (`{ "id": "...", "label": "..." }`), not a bare string:

```json
"models": [
  {
    "id": "byr/custom-model",
    "label": "Custom Model",
    "contextWindowMaxTokens": 128000
  }
]
```

To select Chat Completions, set `"apiProtocol": "chat-completions"` (`chat_completions` is also accepted) or `RWORKER_API_PROTOCOL=chat-completions`. Explicit protocol precedence is **CLI `--api-protocol` → `options.apiProtocol` → session `env.RWORKER_API_PROTOCOL` → process `RWORKER_API_PROTOCOL` → Responses**. Chat uses `<upstream>/v1/chat/completions`, or `http://127.0.0.1:8787/bili/<upstream>/v1/chat/completions` through the default bili proxy. Both protocols replay full history rather than `previous_response_id`; Chat groups visible assistant output/tool calls into `messages`, wraps function definitions under `function`, omits reasoning items from subsequent Chat replay, and normalizes `prompt_tokens`/`completion_tokens` usage instead of Responses `input_tokens`/`output_tokens`. See `docs/ARCHITECTURE.md` for the exact wire mappings.

Alternatively, export credentials via environment variables (`RWORKER_API_KEY` or `OPENAI_API_KEY`, `RWORKER_UPSTREAM_URL`, `BILLION_CONTEXT_ATTACH=http://127.0.0.1:8787`) and omit `apiKey` from `options`.

Restart Paseo manually only when you are ready for it to reload the plugin and configuration.

## 4. Smoke Checks

### Check `bili@dsh.service` (`127.0.0.1:8787`, bypass proxy)

```bash
curl -sS --noproxy '*' http://127.0.0.1:8787/__bili/stats
rworker doctor
```

### Run a Headless `rworker exec` Check

```bash
export RWORKER_API_KEY="<YOUR_UPSTREAM_API_KEY>"
rworker exec \
  --cwd "$(pwd)" \
  --model byr/deepseek-v4.1-flash-coder \
  --upstream https://llmgw.byr.ink \
  --bili http://127.0.0.1:8787 \
  --mode plan \
  "Reply with OK and do not modify any files."
```

Expected output:
- Final assistant text on `stdout`.
- Tool activity (if any) and `[metrics] Elapsed: ... | Tokens: ... | Cache: XX.X%` on `stderr`.
- Exit code `0` (non-zero on error).

For machine-readable NDJSON event tracing, pass `--json`.
