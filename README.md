# rworker

`rworker` 是用 Rust 编写的 LLM Agent 运行时与无头执行 CLI，同时通过 `plugin/` 提供 Paseo provider 插件 `rworker-direct`（provider id：`rworker`）。

主要能力：

- 支持 OpenAI Responses（默认）、OpenAI 兼容 Chat Completions 与 Anthropic Messages 三种协议，并可按模型指定出站协议与可用思考等级/预算
- 默认统一使用 thinking effort（OpenAI 发送 reasoning effort；Anthropic 发送 adaptive thinking + `output_config.effort`），也支持显式 thinking budget
- 内置 `read`、`write`、`edit`、`grep`、`glob`、`bash`、`ask_user`、`update_plan` 八个工具，并支持 stdio / HTTP MCP（按 `annotations.read_only_hint` 自动区分只读/写操作）
- 通过 NDJSON IPC 与 Paseo 通信，支持会话持久化、流式输出和 `ask` / `auto` / `plan` 权限模式
- 可选经由本地 bili 代理（默认 `http://127.0.0.1:8787`）转发模型请求

## 项目结构

```text
crates/rworker-wire    # 消息 IR、IPC 帧、JSONL、配置与错误类型
crates/rworker-llm     # 三种协议驱动、SSE 解析、bili 路由与用量归一化
crates/rworker-tools   # 内置工具、输出溢出与进程管理
crates/rworker-mcp     # MCP stdio / Streamable HTTP 客户端
crates/rworker-core    # 会话与轮次循环、审批、限流、持久化
bins/rworker           # CLI：serve / exec / catalog / doctor
plugin/                # Paseo 服务端插件 rworker-direct（TypeScript）
docs/                  # 安装与架构文档
```

## 环境要求

- Rust 1.96+ 与 Cargo
- Node.js 与 npm（安装和测试 Paseo 插件）
- Paseo >= 0.23.0
- 可访问的上游 LLM 服务及对应的 API Key
- 可选：本地 bili 服务监听 `127.0.0.1:8787`

## 安装

### 1. 构建并安装 `rworker`

```bash
cargo build --release
install -Dm755 target/release/rworker "${HOME}/.local/bin/rworker"
rworker --version
```

确保 `~/.local/bin` 在 `PATH` 中，并且 Paseo daemon 也能看到该路径。

### 2. 安装 Paseo 插件

```bash
(cd plugin && npm ci)
PASEO_HOME="${HOME}/.local/share/paseo" paseo plugin install "$(pwd)/plugin"
```

如果 `paseo` 不在 `PATH` 中，可将命令中的 `paseo` 替换为 Paseo 自带的 CLI（例如 `/opt/Paseo/resources/bin/paseo`）。

验证安装：

```bash
rworker catalog | head -n 40
```

## 配置

### 1. 模型目录配置（`~/.config/rworker/config.json`）

`rworker` 不硬编码模型列表，动态从 `~/.config/rworker/config.json`（可通过 `--config` 或 `RWORKER_CONFIG` 覆盖）读取目录与默认选项；修改该文件后在 Paseo Providers 页面点击 Refresh 即可生效：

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

### 2. Paseo 配置

手动编辑 `~/.local/share/paseo/config.json` 前请先备份。将以下配置合并到该文件中（不要提交真实 API Key）：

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

`shownModels` 列出的字符串 ID 对应 `~/.config/rworker/config.json` 或 `options.models` 中声明的模型；`options.models` 只接受 `ProviderModel` 对象（至少包含 `id` 和 `label`），用于在会话侧新增或覆盖模型。

### 主要配置项

| 配置项 | 说明 | 默认值 |
| --- | --- | --- |
| `apiProtocol` | 全局协议：`responses`、`chat-completions`、`anthropic-messages`（另接受 `chat`、`anthropic`、`messages` 别名）；模型对象上的 `apiProtocol` 优先于它 | `responses` |
| `upstreamBaseUrl` | 上游地址，可为基础地址、`/v1` 或当前协议的完整端点 | 由配置或环境变量提供 |
| `biliProxyUrl` | bili 代理地址；设为 `false`、`null` 或 `"off"` 可关闭代理（也支持 `biliAttach: false`） | `http://127.0.0.1:8787` |
| `apiKey` | 上游 API Key；推荐改用环境变量提供，避免写入配置文件 | 无 |
| `maxTokens` | 正整数或 `null`；Anthropic 协议的基础 `max_tokens`（显式 budget 模式会确保其大于 `budgetTokens`） | Anthropic 下为 `16384` |
| `models` | `ProviderModel` 对象数组，用于新增或覆盖模型；支持模型级 `apiProtocol` 与 `thinkingOptions` | 无 |

#### 模型级协议与思考选项

`options.models` 中的模型对象除 `id`、`label`、`contextWindowMaxTokens` 外，还支持：

- `apiProtocol`：该模型使用的出站协议（`responses` / `chat-completions` / `anthropic-messages`，支持同样别名）。
- `thinkingOptions`：该模型可选思考选项数组，每项包含 `id`、`label`，以及可选的 `effort` **或** `budgetTokens`（二选一，不能同时设置）：
  - `effort`：`none`、`minimal`、`low`、`medium`、`high`、`xhigh`、`max`（不区分大小写，`off` 归一化为 `none`）；OpenAI 两种协议支持全部值，Anthropic 不支持 `minimal`。
  - `budgetTokens`：整数且至少 `1024`，仅适用于最终解析为 `anthropic-messages` 的模型；发送 `thinking: {type: "enabled", budget_tokens}`，并在 `maxTokens` 基础上确保 `max_tokens > budgetTokens`（至少 `budgetTokens + 4096`）。
  - legacy 选项对象若既无 `effort` 也无 `budgetTokens`，以选项 `id` 作为 effort。
- `defaultThinkingOptionId`：该模型默认思考选项；省略时自动选择带 `isDefault: true` 的选项，其次 `id == "medium"`，最后第一项。
- 未提供 `thinkingOptions` 的模型继承默认选项 `none` / `low` / `medium` / `high` / `xhigh`（默认 `medium`）。
- 选择当前模型不存在的 thinking option 会报配置错误；切换模型时若原选项在新模型不可用，会自动回退到新模型的默认选项。

默认行为在所有协议下都使用 thinking effort：OpenAI Responses/Chat Completions 发送 `reasoning_effort`（`none` 时省略）；Anthropic Messages 发送 `thinking: {type: "adaptive"}` 与 `output_config: {effort: ...}`。选中带 `budgetTokens` 的选项时改用显式 budget 模式并忽略 effort；既无 effort 也无 budget 时不发送 thinking 字段。

示例（仅对 Anthropic 模型声明协议，并同时提供 effort 与 budget 选项）：

```json
{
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
}
```

如需全局使用 Anthropic 协议，可在 `options` 中切换协议并添加模型对象（也可以只在模型对象上设置 `apiProtocol`）：

```json
{
  "apiProtocol": "anthropic-messages",
  "maxTokens": 16384,
  "models": [
    {
      "id": "anthropic/claude-sonnet-4",
      "label": "Anthropic Claude Sonnet 4",
      "contextWindowMaxTokens": 200000,
      "apiProtocol": "anthropic-messages"
    }
  ]
}
```

### 环境变量

| 变量 | 说明 |
| --- | --- |
| `RWORKER_API_PROTOCOL` | 选择全局协议，值不区分大小写，`_` 会归一化为 `-` |
| `RWORKER_UPSTREAM_URL` | 上游 base URL |
| `RWORKER_API_KEY` | 上游 API Key（也可使用 `OPENAI_API_KEY`， Anthropic 协议还支持 `ANTHROPIC_API_KEY`） |
| `OPENAI_BASE_URL` | OpenAI 协议下的上游地址回退项 |
| `ANTHROPIC_BASE_URL` | 仅 Anthropic Messages 协议使用的上游地址回退项 |
| `BILLION_CONTEXT_ATTACH` | bili 代理地址；设为 `off` / `false` 可关闭 |
| `RWORKER_MODELS` | 额外模型，支持 JSON 数组或逗号分隔的模型 ID |
| `RWORKER_TRANSCRIPTS_DIR` | 会话 JSONL 存储目录，默认 `$XDG_DATA_HOME/rworker/transcripts` 或 `~/.local/share/rworker/transcripts` |

`ANTHROPIC_BASE_URL` 与 `ANTHROPIC_API_KEY` 仅在最终解析协议（含模型级 `apiProtocol`）为 `anthropic-messages` 时参与回退。

配置解析优先级（从高到低；会话环境变量优先于进程环境变量）：

- 协议：CLI `--api-protocol` → 选中模型 `apiProtocol` → `options.apiProtocol` → session/进程 `RWORKER_API_PROTOCOL` → `responses`
- 上游：CLI `--upstream` → `options.upstreamBaseUrl` → `RWORKER_UPSTREAM_URL` →（仅 Anthropic）`ANTHROPIC_BASE_URL` → `OPENAI_BASE_URL` → 默认回退地址
- 密钥：`options.apiKey` → `RWORKER_API_KEY` →（仅 Anthropic）`ANTHROPIC_API_KEY` → `OPENAI_API_KEY`
- bili：CLI `--bili` → `options.biliProxyUrl` / `biliAttach` → `BILLION_CONTEXT_ATTACH` → `http://127.0.0.1:8787`

## 使用

```bash
# 查看可用模型目录
rworker catalog | head -n 40

# 检查协议、上游/解析后的端点、bili 连通性和脱敏后的环境变量
rworker doctor

# 无头执行一次工具回合
export RWORKER_API_KEY="<YOUR_UPSTREAM_API_KEY>"
export RWORKER_UPSTREAM_URL="https://api.example.com"
rworker exec \
  --cwd "$(pwd)" \
  --model openai/gpt-5 \
  --mode plan \
  "Reply with OK and do not modify any files."
```

`exec` 的最终回答输出到 `stdout`，工具活动和指标输出到 `stderr`；加 `--json` 可输出原始 NDJSON 事件。`rworker serve --stdio` 由 Paseo 插件自动调用，通常不需要手动运行。

## 测试

```bash
cargo test --workspace
(cd plugin && npm ci && npm run typecheck && npm test)
```

## 排障与注意事项

- Paseo 启动 `rworker` 失败时，先确认 `~/.local/bin` 已在 daemon 的 `PATH` 中，且 `rworker --version` 可执行。
- `rworker doctor` 在 bili 不可达时会返回非零退出码；可检查 `curl -sS --noproxy '*' http://127.0.0.1:8787/__bili/stats`，或将代理关闭。
- 修改插件或配置后，确认就绪后再手动重启 Paseo 以重新加载。
- 不要将真实 API Key 写入版本控制；Paseo 配置事件会隐藏 `apiKey`。
- 不要绑定或路由到 `:8788` / `:8789`，其余安全边界见安装文档。

更完整的本地安装与冒烟检查步骤见 [docs/INSTALL.md](docs/INSTALL.md)，架构与协议细节见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。
