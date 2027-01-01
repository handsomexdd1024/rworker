# Local Install & Smoke Check Guide

This guide installs `rworker` and the `rworker-direct` Paseo plugin locally and verifies the selected OpenAI Responses (default), OpenAI-compatible Chat Completions, or Anthropic Messages path through `bili@dsh.service` on `127.0.0.1:8787`.

> **Safety Boundaries**
> - Supports **OpenAI Responses (`/v1/responses`, default)**, **OpenAI-compatible Chat Completions (`/v1/chat/completions`)**, and **Anthropic Messages (`/v1/messages`)**. Catalog models are loaded dynamically from `~/.config/rworker/config.json` (or `--config` / `RWORKER_CONFIG`); there are no hardcoded default models.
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

## 2.5 Configure `~/.config/rworker/config.json` (Catalog Models & Defaults)

Because Paseo's provider `catalog` request only passes `{ type: "catalog", cwd? }` (never `agents.providers.rworker.options`), define your model catalog in `~/.config/rworker/config.json` (override with `RWORKER_CONFIG` or `--config`). Editing this file invalidates Paseo's provider catalog cache key automatically, so clicking Refresh on Paseo's Providers page picks up updated models immediately without restarting Paseo:

```json
{
  "shownModels": [
    "openai/gpt-5",
    "anthropic/claude-sonnet-4-5",
    "deepseek/deepseek-chat"
  ],
  "options": {
    "upstreamBaseUrl": "https://api.example.com",
    "apiProtocol": "responses",
    "models": [
      {
        "id": "openai/gpt-5",
        "label": "GPT-5",
        "contextWindowMaxTokens": 256000,
        "apiProtocol": "responses",
        "isDefault": true
      },
      {
        "id": "anthropic/claude-sonnet-4-5",
        "label": "Claude Sonnet 4.5",
        "contextWindowMaxTokens": 200000,
        "apiProtocol": "anthropic-messages"
      },
      {
        "id": "deepseek/deepseek-chat",
        "label": "DeepSeek Chat",
        "contextWindowMaxTokens": 128000,
        "apiProtocol": "chat-completions"
      }
    ]
  }
}
```

Verify the catalog command that Paseo's plugin status probe invokes:

```bash
rworker catalog | head -n 40
```

## 3. Configure `~/.local/share/paseo/config.json` (Redacted Template)

Merge the following redacted snippet into `~/.local/share/paseo/config.json` (do **not** commit real API keys). If plugins are currently disabled in your config, also ensure top-level `"pluginsEnabled": true` is set.

Keep `biliProxyUrl` on `http://127.0.0.1:8787` (never `:8788` / `:8789`). `apiProtocol` is optional and defaults to `responses` when no CLI, selected model, provider, or environment selection exists:

```json
{
  "pluginsEnabled": true,
  "agents": {
    "providers": {
      "rworker": {
        "enabled": true,
        "shownModels": [
          "openai/gpt-5",
          "anthropic/claude-sonnet-4-5",
          "deepseek/deepseek-chat"
        ],
        "options": {
          "upstreamBaseUrl": "https://api.example.com",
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
    "id": "custom/my-model",
    "label": "My Custom Model",
    "contextWindowMaxTokens": 128000
  }
]
```

`options.models` and custom catalogs may include `anthropic/*` models; the `rworker-direct` plugin forwards them unchanged and passes `providerOptions.apiProtocol` and `providerOptions.maxTokens` through untouched. Outbound Paseo config events redact `apiKey` and never echo secrets:

```json
"models": [
  {
    "id": "anthropic/claude-sonnet-4",
    "label": "Anthropic Claude Sonnet 4",
    "contextWindowMaxTokens": 200000
  }
]
```

Each model entry can also declare its own outbound protocol and available thinking options:

```json
"models": [
  {
    "id": "anthropic/claude-sonnet-4",
    "label": "Anthropic Claude Sonnet 4",
    "contextWindowMaxTokens": 200000,
    "apiProtocol": "anthropic-messages",
    "thinkingOptions": [
      { "id": "none", "label": "Off", "effort": "none" },
      { "id": "medium", "label": "Medium", "effort": "medium", "isDefault": true },
      { "id": "budget-8k", "label": "8K Budget", "budgetTokens": 8192 }
    ],
    "defaultThinkingOptionId": "medium"
  }
]
```

- Model-level `apiProtocol` (`responses` / `chat-completions` / `anthropic-messages`, aliases accepted) overrides `options.apiProtocol`; the plugin forwards raw `providerOptions.models` fields (`apiProtocol`, `thinkingOptions`, `defaultThinkingOptionId`) to the runtime unchanged.
- Each thinking option sets **either** `effort` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`; case-insensitive, `off` maps to `none`) **or** `budgetTokens` (integer `>= 1024`, only valid when the model resolves to `anthropic-messages`); setting both is rejected. Anthropic rejects `minimal`, and OpenAI protocols reject `budgetTokens`. A legacy option without either field uses its `id` as `effort`.
- Models without `thinkingOptions` inherit `none` / `low` / `medium` / `high` / `xhigh` with default `medium`. If `defaultThinkingOptionId` is omitted, the first `isDefault: true` option wins, else `id == "medium"`, else the first option. Explicitly selecting an unavailable option fails configuration; switching models falls back to the new model's default when the previous option is unavailable.
- Default thinking behavior is unified to thinking effort across protocols: OpenAI drivers send reasoning effort (`none` omits it); Anthropic sends `thinking: {type: "adaptive"}` plus `output_config: {effort: ...}`. An explicit `budgetTokens` option switches Anthropic to `thinking: {type: "enabled", budget_tokens}` and ignores effort. No effort/budget sends no thinking field.

### Select a Protocol (`responses` / `chat-completions` / `anthropic-messages`)

Protocol precedence is **CLI `--api-protocol` → selected model `apiProtocol` → `options.apiProtocol` → session `env.RWORKER_API_PROTOCOL` → process `RWORKER_API_PROTOCOL` → Responses**. Accepted values are case-insensitive with `_` normalized to `-`:

- `responses` (default) -> `<upstream>/v1/responses`
- `chat-completions` (aliases `chat`, `chat_completions`) -> `<upstream>/v1/chat/completions`
- `anthropic-messages` (aliases `anthropic`, `messages`) -> `<upstream>/v1/messages`

An upstream base may be a bare base, end in `/v1`, or be the selected protocol's full endpoint; an upstream ending in another protocol's full endpoint is rejected at configuration time. Through the default bili proxy, endpoints rewrite to `http://127.0.0.1:8787/bili/<upstream>/v1/{responses,chat/completions,messages}`. Invalid protocol strings and non-string/non-null provider values fail configuration. All three protocols replay full inline history (`store: false` + `prompt_cache_key` for OpenAI Responses; Chat Completions sends standard parameters only plus `x-session-id` header for OpenAI-compatible gateway compatibility; OpenAI Responses never uses `previous_response_id`).

To select Chat Completions, set `"apiProtocol": "chat-completions"` or `RWORKER_API_PROTOCOL=chat-completions`. Chat groups visible assistant output/tool calls into `messages`, wraps function definitions under `function`, omits reasoning items from subsequent Chat replay, and normalizes `prompt_tokens`/`completion_tokens` usage instead of Responses `input_tokens`/`output_tokens`.

To select Anthropic Messages, set `"apiProtocol": "anthropic-messages"` (or `anthropic` / `messages`) or `RWORKER_API_PROTOCOL=anthropic-messages`:

```json
"options": {
  "upstreamBaseUrl": "https://api.example.com",
  "biliProxyUrl": "http://127.0.0.1:8787",
  "apiProtocol": "anthropic-messages",
  "maxTokens": 16384,
  "models": [
    { "id": "anthropic/claude-sonnet-4-5", "label": "Anthropic Claude Sonnet 4.5" }
  ],
  "apiKey": "<YOUR_UPSTREAM_API_KEY>"
}
```

Anthropic-specific details:

- **Headers**: `anthropic-version: 2023-06-01`, `x-api-key` (never `Authorization: Bearer`), `x-session-id: <session_id>`, `accept: text/event-stream`.
- **`thinking` and `maxTokens`**: By default, thinking effort `low`/`medium`/`high`/`xhigh`/`max` emits `thinking: {type: "adaptive"}` and `output_config: {effort: ...}`; `none`/`off`/empty/unknown/minimal emits neither. An explicit `budgetTokens` thinking option (integer `>= 1024`; this option's own `effort` is ignored) emits `thinking: {type: "enabled", budget_tokens}` instead. `maxTokens` (positive integer `1..=u32::MAX` or `null`) sets the base `max_tokens`, defaulting to `16384`; in explicit budget mode `max_tokens` is raised to `max(base, budget_tokens + 4096)` so it always exceeds the thinking budget, while adaptive effort leaves base `max_tokens` unchanged. Invalid `maxTokens` values fail configuration.
- **Prompt caching**: non-empty system instructions become a text block with `cache_control: {"type":"ephemeral"}`, and the last frozen tool carries the same `cache_control`; tool `input_schema` bytes stay byte-for-byte unmodified.
- **Replay and usage**: `tool_result`/`tool_use` blocks with `is_error` only on failures; signed `thinking` blocks and `redacted_thinking` replay from persisted `extra`/`encrypted_content`; unsigned reasoning is skipped. Usage sums `input_tokens + cache_creation_input_tokens + cache_read_input_tokens`, reports cache reads as `cachedInputTokens`, and `output_tokens`.
- **Errors/retries**: HTTP `429`, `529`, `500..=599`, and retryable transport resets (`ECONNRESET`, broken pipe, premature close, connect/timeout) retry with `retry-after`/`retry-after-ms` or backoff (`502`, `503`, and transport resets use a `3s → 8s → 12s` schedule with `+0..15%` jitter to cross bili's `+10s` circuit-open probe window); Anthropic `overloaded_error`/`rate_limit_error`/`api_error` are retryable; `max_tokens` / `refusal` stops surface as `incomplete` / `refusal` errors.

### Credentials and Environment Variables

Upstream URL resolves `CLI --upstream -> options.upstreamBaseUrl -> env RWORKER_UPSTREAM_URL -> [final protocol anthropic-messages: session env ANTHROPIC_BASE_URL -> process ANTHROPIC_BASE_URL] -> env OPENAI_BASE_URL -> fallback`. API key resolves `options.apiKey -> env RWORKER_API_KEY -> [final protocol anthropic-messages: session env ANTHROPIC_API_KEY -> process ANTHROPIC_API_KEY] -> env OPENAI_API_KEY`. The Anthropic variables are consulted **only** when the final resolved protocol (including model-level `apiProtocol`) is `anthropic-messages`; OpenAI protocols keep the original fallback order unchanged. Secrets are never logged, echoed, or persisted. Alternatively export `RWORKER_API_KEY`/`OPENAI_API_KEY` (or `ANTHROPIC_API_KEY` for Anthropic) and `RWORKER_UPSTREAM_URL` (or `ANTHROPIC_BASE_URL`), set `BILLION_CONTEXT_ATTACH=http://127.0.0.1:8787`, and omit `apiKey` from `options`.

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
  --model openai/gpt-5 \
  --upstream https://api.example.com \
  --bili http://127.0.0.1:8787 \
  --mode plan \
  "Reply with OK and do not modify any files."
```

Anthropic Messages smoke check (same mock/upstream path, `--api-protocol anthropic-messages`):

```bash
export ANTHROPIC_API_KEY="<YOUR_UPSTREAM_API_KEY>"
rworker exec \
  --cwd "$(pwd)" \
  --api-protocol anthropic-messages \
  --model anthropic/claude-sonnet-4-5 \
  --upstream https://api.example.com \
  --bili http://127.0.0.1:8787 \
  --mode plan \
  "Reply with OK and do not modify any files."
```

Expected output:
- Final assistant text on `stdout`.
- Tool activity (if any) and `[metrics] Elapsed: ... | Tokens: ... | Cache: XX.X%` on `stderr`.
- Exit code `0` (non-zero on error).

For machine-readable NDJSON event tracing, pass `--json`.
