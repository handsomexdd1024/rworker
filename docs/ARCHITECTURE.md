# rworker + paseo-rworker-direct Architecture Contract

> **Scope Freeze**: Supports **OpenAI Responses API (`/v1/responses`, default)** and **OpenAI-compatible Chat Completions API (`/v1/chat/completions`)**. Anthropic Messages API (`/v1/messages`), `AnthropicDriver`, and `anthropic/*` default models remain explicitly **dropped**.

## 1. Two-Layer Multiplexed Architecture
```text
Paseo Daemon ──(ProviderConnection)──▶ plugin/ (id: rworker-direct, provider: rworker)
                                           │ 1 singleton child: `rworker serve --stdio`
                                           │ (NDJSON stdin/stdout; logs strictly stderr)
                                           ▼
                                   RuntimeManager (tokio)
                    ┌──────────────────────┼──────────────────────┐
                    ▼                      ▼                      ▼
            SessionActor #1        SessionActor #N       Shared reqwest Pools
        (TurnLoop/Steer/JSONL)   (isolated per sess)   (loopback .no_proxy() / ext)
             │            │                                       │
             ▼            ▼                                       ▼
        rworker-tools  rworker-mcp (rmcp 3.17.1)          rworker-llm (Responses / Chat)
       (6 ACI tools)  (HeaderInjectClient + stdio)       ──▶ bili :8787 ──▶ upstream
```
- **Layer 1 (`plugin/`)**: Server-only ESM plugin (`@getpaseo/plugin` `0.22.4`, `PROVIDER_PROTOCOL_VERSION = 1`). `connect()` spawns **one** singleton `rworker serve --stdio` via `spawnProcess(..., { stdio: "pipe" })` (explicit `env`) and multiplexes all sessions by `requestId` / `sessionId`.
- **Layer 2 (`rworker serve --stdio`)**: Shares two `reqwest 0.13.6` (`rustls` + `stream` + `json`, **no OpenSSL**) pools (`loopback_client` with `.no_proxy()` for `127.0.0.1`/`localhost`/`::1`, `external_client`), an in-memory warm session cache, and independent `tokio::spawn` `SessionActor` tasks.
- **Process Crash Guard**: On unexpected `rworker` exit/EOF, `plugin/` fails all pending `requestId`s and broadcasts `session.runtime_failed` to every active `sessionId` so Paseo UI never hangs; next `session.open` respawns and cold-recovers via JSONL.

## 2. Workspace Layout & Acyclic Crate DAG
```text
rworker/
├── Cargo.toml                  # Workspace root (edition="2021", rust-version="1.96")
├── docs/ARCHITECTURE.md        # Frozen architecture contract (<=150 lines)
├── crates/
│   ├── rworker-wire/           # L0 (no internal deps): IR (Box<RawValue>), IPC frames, JSONL, config, errors
│   ├── rworker-llm/            # L1 (-> wire): Responses + Chat Completions HTTP/SSE, bili, usage norm
│   ├── rworker-tools/          # L1 (-> wire): 6 ACI tools, dirty-write guard, spill, pgid/JobObject, prompt freeze
│   ├── rworker-mcp/            # L1 (-> wire): rmcp 3.17.1 Streamable HTTP (HeaderInjectClient) + stdio
│   └── rworker-core/           # L2 (-> wire,llm,tools,mcp): SessionActor, TurnLoop, steer, approval, JSONL
├── bins/rworker/               # L3 (-> all crates): CLI (`serve --stdio`, `exec`, `catalog`, `doctor`)
└── plugin/                     # Paseo server-only plugin (`paseo-plugin.json`, `index.server.ts`, `server/*.ts`)
```
- **Locked Core Crates**: `rmcp 3.17.1` (`default-features=false`, `client`, `transport-streamable-http-client-reqwest`, `transport-child-process`, `reqwest`), `reqwest 0.13.6` (`default-features=false`, `rustls`, `stream`, `json`), `serde_json 1.0.157` (`raw_value`), `indexmap 2.15.0` (`serde`), `tokio 1.55.1` (`full`), `tokio-util 0.7.20`, `eventsource-stream 0.2.3`, `ignore 0.4.35`, `grep-regex 0.1.15`, `grep-searcher 0.1.18`, `globset 0.4.22`, `libc 0.2.192` (`#[cfg(unix)]`), `windows-sys 0.101.0` (`#[cfg(windows)]`).

## 3. NDJSON IPC Protocol (`plugin/` <-> `rworker serve --stdio`)
One UTF-8 JSON object per `\n`. `stdout` is **100% pure NDJSON**; all `tracing` logs write to `stderr`. Negotiated Paseo capabilities (`provider.d.ts` 0.22.4): `prompt.message`, `prompt.command`, `prompt.image`, `prompt.steer`, `session.can_stop_runtime`, `session.configure`, `session.list`, `session.metrics`, `session.persistence`, `permission`, `permission.tool_policy`, `request.cancel`.

### Inbound Requests (`stdin`: TS -> Rust, tagged `"type"`)
| `"type"` | Key Fields | Behavior & Paseo `ProviderInput` Mapping |
|---|---|---|
| `initialize` | `requestId, protocolVersion: 1, capabilities, defaults?` | Handshake; replies `initialized`. |
| `catalog` | `requestId, cwd?` | Replies `catalog` (`default_responses_models()` + `initialize.defaults`/env models; `config.providerOptions.models` extends/overrides `session.config.models` on `session.open`/`session.configure`). |
| `sessions.list` | `requestId, query?, cwd?, limit?` | Scans JSONL headers; replies `sessions`. |
| `session.open` | `requestId, sessionId, config, persistence?, history` | Warm hit (hot-swap MCP headers) or cold JSONL recovery; emits `opened -> config -> commands -> [replay] -> ready`. |
| `session.close` | `requestId, sessionId` | Flushes JSONL, detaches actor (retains warm entry if `persist`), replies `request.completed`. |
| `session.prompt` | `sessionId, clientMessageId, input, clearPendingPermissions?` | Maps `delivery: "auto"`; `Command{name,arguments}` resolves discovered skills (`session.commands`) or fails with `prompt.result{failed}`; else emits `user_message`, `prompt.result{turn}`, `turn.state(started)`. |
| `session.steer` | `sessionId, clientMessageId, content` | Maps `delivery: "steer"`; pushes `steer_rx`, captures `turnId` pre-await, replies `prompt.result{steer}`; drained after `ToolBatchResult` closes without aborting active tools. |
| `session.cancel` | `requestId, sessionId` | Maps `session.interrupt`; cancels active turn token, closes partial tool batch atomically, replies `request.completed`. |
| `session.can_stop_runtime` | `requestId, sessionId` | Read-only check; replies **only** `session.can_stop_runtime{canStop}` (`false` if turn/approval/steer active; never `request.completed`). |
| `session.configure` | `requestId, sessionId, changes` | Atomic update of `model`/`mode`/`thinkingOption` (`null` resets to default via `NullablePatch::Reset`)/mutable options; fails open-only keys; emits `session.config` + `request.completed`. |
| `approval.resolve` | `sessionId, permissionId, decision, updatedInput?, message?, interrupt?` | Maps `session.permission`; resolves pending oneshot and emits `approval.resolved`. |
| `request.cancel` | `requestId` | Cancels an in-flight control request. |
| `shutdown` | `requestId?` | Flushes all JSONL writers and exits cleanly before stdin EOF. |

```json
{"type":"session.open","requestId":"r1","sessionId":"s1","history":"replay","persistence":{"version":1,"data":{"sessionId":"<uuid>","transcriptPath":"/path/to/<uuid>.jsonl"}},"config":{"cwd":"/repo","env":{},"mcpServers":{},"persist":true,"model":"byr/deepseek-v4.1-flash-coder","mode":"ask"}}
{"type":"session.steer","sessionId":"s1","clientMessageId":"c2","content":[{"type":"text","text":"Focus on wire tests first."}]}
{"type":"approval.resolve","sessionId":"s1","permissionId":"p1","decision":"allow"}
```

### Outbound Replies, Event Push, Persistence & 30–50ms Streaming Throttle
- **Control Replies (`"type"`)**: `initialized`, `catalog`, `sessions`, `session.can_stop_runtime`, `request.completed`, `request.failed`.
- **Event Push Envelope**:
```json
{"type":"event","sessionId":"s1","seq":12,"timestamp":"2026-12-30T01:30:00Z","payload":{"kind":"session.opened","requestId":"r1","capabilities":["prompt.steer"],"restoration":"core","cwd":"/repo","persistence":{"version":1,"data":{"sessionId":"<uuid>","transcriptPath":"~/.local/share/rworker/transcripts/<uuid>.jsonl"}}}}
{"type":"event","sessionId":"s1","seq":13,"timestamp":"2026-12-30T01:30:01Z","payload":{"kind":"timeline.item","item":{"id":"msg_1","type":"assistant_message","text":"..."}}}
{"type":"event","sessionId":"s1","seq":14,"timestamp":"2026-12-30T01:30:02Z","payload":{"kind":"turn.state","turnId":"t1","state":"completed","elapsedMs":1420,"metrics":[{"label":"Model","value":"byr/deepseek-v4.1-flash-coder"},{"label":"Elapsed","value":"1.4s"},{"label":"Tokens","value":"12.4K ↑ · 450 ↓"},{"label":"Cache","value":"88.2%","tone":"ok"}]}}
```
- **Event `payload.kind` Set**: `session.opened`, `session.config`, `session.commands` (discovered skills as `kind:"skill"`), `session.ready`, `session.persistence`, `session.closed`, `session.runtime_failed`, `prompt.result` (`turn|steer|completed|failed`, exactly one per `clientMessageId`), `turn.state`, `usage` (`ProviderUsage`), `metrics` (`ProviderMetric[]`, emitted only if `session.metrics` negotiated), `approval.request` (`ProviderPermissionRequest` + `mcp?`), `approval.resolved`, `notice`, `timeline.item` (reuse `item.id` for in-place updates; `tool_call` MUST serialize `"error": null` for `running|completed|canceled` and `"error": <JsonValue>` for `failed`, per `parseProviderEvent`).
- **Streaming Throttle**: Rust coalesces streaming `assistant_message`, `reasoning`, and `bash` snapshots at **40ms** (30–50ms window) with immediate flush on start/done/tool/turn boundaries. Warm-turn cache hit `< 50%` sets `Cache` metric `tone: "warning"`.

## 4. Dual OpenAI Protocols, Byte Fidelity & `bili` Synergy
- **Protocol & Config Precedence**: `ApiProtocol::{Responses(default), ChatCompletions}` resolves **`CLI --api-protocol` → `providerOptions.apiProtocol` → `session.env.RWORKER_API_PROTOCOL` → process `RWORKER_API_PROTOCOL` → Responses**. Recommended values are `responses` and `chat-completions`; `chat_completions` is accepted as a compatibility spelling. Invalid strings and non-string/non-null provider values fail configuration; provider `null` falls through to environment selection. Direct URLs are `<upstream>/v1/responses` or `<upstream>/v1/chat/completions` (a base, `/v1`, or the selected full endpoint is accepted; the other protocol's full endpoint is rejected). Upstream URL resolves `CLI --upstream -> providerOptions.upstreamBaseUrl -> env RWORKER_UPSTREAM_URL/OPENAI_BASE_URL -> https://llmgw.byr.ink`; API key resolves `providerOptions.apiKey -> env RWORKER_API_KEY/OPENAI_API_KEY` (never logged/echoed/persisted). `body.model` keeps its alias verbatim (defaults: `byr/deepseek-v4.1-flash-coder` [default], `byr/deepseek-v4.1-flash-fast-coder`, `byr/deepseek-v4.1-flash-research`, `byr/deepseek-v4.1-flash-fast-builder`, `byr/deepseek-v4.1-flash-fast-integrator`, `byr/kimi-k3.1-pro`, `byr/qwen3.8-flash`).
- **Shared Limits & Responses Requests**: Both drivers use `store: false`, `stream: true`, `prompt_cache_key: <session_id>`, full inline append-only history, and **never `previous_response_id`**. Responses additionally fixes `include: ["reasoning.encrypted_content"]`, `instructions: <frozen_system_prompt>`, flat `tools` (`{type:"function",name,description,parameters,strict:false}`), and optional `reasoning: {effort,summary:"auto"}`. It replays Responses-shaped user/assistant items and function-call outputs.
- **Chat `tools`, `messages` & Reasoning Replay**: Chat converts each frozen flat function tool to `{type:"function",function:{name,description,parameters,strict:false}}` (an already nested Chat tool is preserved) and uses top-level `reasoning_effort`, `stream_options: {include_usage:true}`. The frozen prompt becomes a `system` message; history becomes `messages` with user `text`/`image_url` parts, one grouped `assistant` message per assistant turn (visible message texts plus `tool_calls` with raw arguments), and one `role:"tool"` message per result keyed by `tool_call_id`. Responses reasoning items—including encrypted content and unknown extra fields—have no portable Chat representation and are **omitted from Chat replay**. Live Chat `delta.reasoning_content`/`delta.reasoning` is normalized to a summary-only reasoning item (`encrypted_content: None`) for the timeline/JSONL, but likewise is not replayed to Chat.
- **Byte-Fidelity IR, Manual RawValue Serde & SSE**: `FunctionCall.arguments_raw` stays `Box<RawValue>` (exact wire JSON string literal, never re-serialized; only borrowed on tool execution/Chat replay). For Responses replay and all JSONL persistence, `Reasoning` retains `id`, `encrypted_content`, `summary`, and `extra: IndexMap<String, Box<RawValue>>` verbatim. **Derived `Deserialize`/`Serialize` with `#[serde(tag)]` or `#[serde(flatten)]` is forbidden** on `AssistantItem`, `TurnEntry`, and `TranscriptRecord` (prevents `serde::__private::de::Content` buffering from breaking `RawValue`); all three mandate manual `Serialize`/`Deserialize` via `IndexMap<String, Box<RawValue>>` (preserving exact `"type"`/`"role"`/`"record_type"` layout, `arguments_raw`, `frozen_tools_raw`, and insertion-ordered `Reasoning.extra`). Responses SSE dispatches full `response.*` wire events; Chat consumes `choices[0].delta`, indexed `tool_calls`, terminal `finish_reason`, usage chunks, and `[DONE]`, then normalizes both into the same `LlmStreamEvent` IR.
- **Usage Normalization**: Responses `input_tokens` / `output_tokens` map to normalized input/output, with cache detail at `input_tokens_details.cached_tokens` and reasoning detail at `output_tokens_details.reasoning_tokens`. Chat uses `prompt_tokens` / `completion_tokens`, with cache detail at `prompt_tokens_details.cached_tokens` and reasoning detail at `completion_tokens_details.reasoning_tokens`. In both, `total_context_tokens = input_tokens` after normalization.
- **`bili` DCP Boundary**: Client **never** trims or summarizes history (append-only). `biliProxyUrl` / `BILLION_CONTEXT_ATTACH` defaults to `http://127.0.0.1:8787` unless explicitly disabled. Responses rewrites to `http://127.0.0.1:8787/bili/<upstream>/v1/responses`; Chat rewrites to `http://127.0.0.1:8787/bili/<upstream>/v1/chat/completions` (without duplicating `/bili/`). Both send `x-session-id: <session_id>`, use the `.no_proxy()` client for the loopback endpoint, and end the frozen prompt with `<!-- session_id: <session_id> -->`.
- **Inbound Tool Spill**: Tool outputs `> max_tool_output_chars` (default `32_000`) keep UTF-8-safe 50% head + 50% tail inline and asynchronously spill full output to `<temp_dir>/rworker-spill/<session_id>/<call_id>.log` with total lines and path.

## 5. Frozen Prefix, 6 ACI Tools, `rmcp` Hot Headers & Crash-Only JSONL
- **Frozen Prefix**: Assembled once on new session and persisted in JSONL header: `[Built-in ACI <800 tok]` + `[cwd/AGENTS.md]` + `[cwd/.agents/skills/*/SKILL.md YAML name/description index]` + `[config.systemPrompt]` + `[providerOptions.appendSystemPrompt]` (Paseo 0.22.4 has no top-level `appendSystemPrompt`) + `[<!-- session_id: ... -->]` (no timestamps/git status/dynamic env). Tools (6 built-ins + sorted MCP) serialize once into `Box<RawValue>`.
- **6 Built-In Tools**: `read` (1-based, default 2000, records `mtime/size/sha256`), `write` (mkdir -p, dirty-write guard), `edit` (dirty-write guard, 0/multi-match line-context diagnostics), `grep` (`ignore`+`grep-regex`, capped), `glob` (`ignore`+`globset`, capped), `bash` (default 120s; Unix `process_group(0)` + `-pgid` SIGTERM->2s->SIGKILL; Windows Job Object `KILL_ON_JOB_CLOSE`).
- **Execution, MCP & Recovery**: Contiguous `ReadOnly` calls run concurrently; `Mutating` calls run sequentially; all $K$ outputs close atomically into `TurnEntry::ToolBatchResult`. 3x consecutive identical tool failures append `[HARNESS CIRCUIT BREAKER]`. `rmcp 3.17.1` wraps `reqwest::Client` in `HeaderInjectClient(Arc<RwLock<HashMap<HeaderName,HeaderValue>>>)` for zero-reconnect HTTP header rotation on reopen without schema mutation. Append-only JSONL (`~/.local/share/rworker/transcripts/<session_id>.jsonl`) self-heals unclosed trailing `Assistant.tool_calls` with synthetic `is_error: true` (`"Interrupted by process termination"`).

## 6. Hard Security & Operational Redlines
1. **Host Isolation**: Never modify `~/.local/share/paseo/config.json` or start/restart Paseo daemon; never bind ports `8788`/`8789`.
2. **Stdio & Secret Hygiene**: Zero non-NDJSON bytes on `stdout`; all child processes pipe stdio (`stdin(null)` for `bash`); never log/persist API keys or `Authorization`/`x-orch-*` headers; confine `transcriptPath` inside `transcripts_dir`.
3. **Engineering Discipline**: Zero `todo!()` stubs, no TUI, no generic ACP shell; **all git commit messages must be in English**. Detailed Rust/TS signatures and Stage 2 file-level task split live in `note:arch-contract`.
