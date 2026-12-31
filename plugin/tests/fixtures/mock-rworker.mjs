import fs from "node:fs";

const logPath = process.env.MOCK_LOG_PATH;
const scenario = process.env.MOCK_SCENARIO ?? "default";

function log(entry) {
  if (!logPath) {
    return;
  }
  try {
    fs.appendFileSync(logPath, `${JSON.stringify({ ...entry, pid: process.pid })}\n`);
  } catch {
    // Logging is best effort for tests.
  }
}

function send(frame) {
  process.stdout.write(`${JSON.stringify(frame)}\n`);
}

let seq = 0;
function emit(sessionId, payload) {
  seq += 1;
  send({
    type: "event",
    sessionId,
    seq,
    timestamp: new Date().toISOString(),
    payload,
  });
}

const BASE_MODELS = [
  {
    id: "byr/deepseek-v4.1-flash-coder",
    label: "DeepSeek V4.1 Flash Coder",
    description: "Default OpenAI Responses model",
    isDefault: true,
    isSelectable: true,
    contextWindowMaxTokens: 1000000,
    thinkingOptions: [
      { id: "low", label: "Low" },
      { id: "high", label: "High", isDefault: true },
    ],
    defaultThinkingOptionId: "high",
  },
  {
    id: "byr/kimi-k3.1-pro",
    label: "Kimi K3.1 Pro",
    description: "OpenAI Responses compatible model",
    contextWindowMaxTokens: 256000,
  },
];

const ANTHROPIC_MODELS = [
  {
    id: "anthropic/claude-sonnet-4",
    label: "Anthropic Claude Sonnet 4",
    description: "Anthropic Messages model",
    contextWindowMaxTokens: 200000,
  },
];

const BASE_MODES = [
  {
    id: "ask",
    label: "Ask",
    description: "Ask before editing",
    permissionTier: "safe",
    colorTier: "blue",
  },
  {
    id: "code",
    label: "Code",
    description: "Edit directly",
    permissionTier: "moderate",
    colorTier: "green",
  },
  {
    id: "plan",
    label: "Plan",
    permissionTier: "planning",
    isUnattended: false,
  },
];

const BASE_THINKING = [
  { id: "low", label: "Low" },
  { id: "high", label: "High", isDefault: true },
];

const ALL_CAPABILITIES = [
  "prompt.message",
  "prompt.command",
  "prompt.image",
  "prompt.steer",
  "session.can_stop_runtime",
  "session.configure",
  "session.list",
  "session.metrics",
  "session.persistence",
  "permission",
  "permission.tool_policy",
  "request.cancel",
];

const sessions = new Map();
let turnCounter = 0;

function persistenceFor(session) {
  if (session.persistence) {
    return session.persistence;
  }
  return {
    version: 1,
    data: {
      sessionId: session.sessionId,
      ...(session.config.persist === true
        ? { transcriptPath: `/tmp/mock-transcripts/${session.sessionId}.jsonl` }
        : {}),
    },
  };
}

function configFor(session) {
  const providerOptions = {};
  for (const [key, value] of Object.entries(session.providerOptions ?? {})) {
    if (value === null || value === undefined) {
      continue;
    }
    providerOptions[key] = value;
  }
  // The mock intentionally echoes an API key to prove the plugin never leaks it back out.
  providerOptions.apiKey = providerOptions.apiKey ?? "sk-mock-secret";
  return {
    models: BASE_MODELS,
    modes: BASE_MODES,
    thinkingOptions: BASE_THINKING,
    model: session.model ?? "byr/deepseek-v4.1-flash-coder",
    mode: session.mode ?? "ask",
    thinkingOption: session.thinkingOption ?? "high",
    providerOptions,
  };
}

function catalogPayload() {
  const models =
    process.env.MOCK_CATALOG_ANTHROPIC === "1"
      ? [...BASE_MODELS, ...ANTHROPIC_MODELS]
      : BASE_MODELS;
  return {
    models,
    modes: BASE_MODES,
    thinkingOptions: BASE_THINKING,
    defaultModel: "byr/deepseek-v4.1-flash-coder",
    defaultMode: "ask",
    defaultThinkingOption: "high",
  };
}

function flattenText(content) {
  return (Array.isArray(content) ? content : [])
    .map((block) => {
      if (block && typeof block === "object") {
        if (typeof block.text === "string") return block.text;
        if (typeof block.data === "string") return `[image ${block.mimeType ?? "unknown"}]`;
      }
      return "";
    })
    .filter((part) => part.length > 0)
    .join("\n");
}

function emitTimeline(sessionId, item) {
  emit(sessionId, { kind: "timeline.item", item });
}

function emitUsageAndMetrics(sessionId, turnId) {
  emit(sessionId, {
    kind: "usage",
    turnId,
    usage: {
      inputTokens: 120,
      cachedInputTokens: 40,
      outputTokens: 30,
      reasoningTokens: 5,
      totalContextTokens: 820,
      contextWindowMaxTokens: 1000000,
    },
  });
  emit(sessionId, {
    kind: "metrics",
    metrics: [
      { label: "Latency", value: "42ms", tone: "ok" },
      { label: "Queue", value: "0" },
    ],
  });
  emit(sessionId, {
    kind: "notice",
    notice: {
      id: "notice-1",
      severity: "warning",
      title: "Mock warning",
      description: "This notice came from the mock rworker",
    },
  });
}

function emitApprovalRequest(sessionId, turnId) {
  emit(sessionId, {
    kind: "approval.request",
    request: {
      id: `permission-${turnId}`,
      name: "shell",
      mcp: { server: "mock-mcp", tool: "shell" },
      kind: "tool",
      title: "Run shell command",
      description: "Allow the mock shell command",
      input: { command: "ls" },
      detail: { type: "shell", command: "ls", cwd: "/repo" },
      suggestions: [{ label: "Allow once" }],
      actions: [
        { id: "allow", label: "Allow", behavior: "allow", variant: "primary" },
        { id: "deny", label: "Deny", behavior: "deny", variant: "danger" },
      ],
      metadata: { mock: true },
    },
  });
}

function sessionFor(frame) {
  const session = sessions.get(frame.sessionId);
  if (!session) {
    return null;
  }
  return session;
}

function handleFrame(frame) {
  log({ kind: "frame", frame });
  switch (frame.type) {
    case "initialize": {
      if (scenario === "bad-protocol") {
        send({
          type: "initialized",
          requestId: frame.requestId,
          protocolVersion: 2,
          rworkerVersion: "mock-2.0.0",
          capabilities: ALL_CAPABILITIES,
        });
        return;
      }
      send({
        type: "initialized",
        requestId: frame.requestId,
        protocolVersion: 1,
        rworkerVersion: "mock-1.0.0",
        capabilities: Array.isArray(frame.capabilities)
          ? frame.capabilities
          : ALL_CAPABILITIES,
      });
      return;
    }
    case "catalog": {
      if (scenario === "crash-on-catalog") {
        setTimeout(() => process.exit(9), 5);
        return;
      }
      send({ type: "catalog", requestId: frame.requestId, catalog: catalogPayload() });
      return;
    }
    case "sessions.list": {
      send({
        type: "sessions",
        requestId: frame.requestId,
        sessions: [
          {
            persistence: {
              version: 1,
              data: {
                sessionId: "persisted-session-1",
                transcriptPath: "/tmp/mock-transcripts/persisted-session-1.jsonl",
              },
            },
            cwd: "/repo",
            title: "Persisted session",
            description: "Loaded from mock JSONL header",
            updatedAt: "2026-12-30T01:30:00.000Z",
          },
        ],
      });
      return;
    }
    case "session.open": {
      const session = {
        sessionId: frame.sessionId,
        config: frame.config,
        providerOptions: { ...(frame.config.providerOptions ?? {}) },
        model: frame.config.model,
        mode: frame.config.mode,
        thinkingOption: frame.config.thinkingOption,
        persistence: frame.persistence,
      };
      sessions.set(frame.sessionId, session);
      emit(frame.sessionId, {
        kind: "session.opened",
        requestId: frame.requestId,
        capabilities: ALL_CAPABILITIES,
        restoration: "core",
        persistence: persistenceFor(session),
        title: frame.config.title ?? "Mock session",
        description: "Mock session opened by fixture",
        cwd: frame.config.cwd,
      });
      emit(frame.sessionId, { kind: "session.config", config: configFor(session) });
      emit(frame.sessionId, {
        kind: "session.commands",
        commands: [
          {
            name: "review",
            description: "Review changes",
            argumentHint: "<paths>",
            kind: "command",
          },
          { name: "deploy", description: "Deploy skill", kind: "skill" },
        ],
      });
      if (frame.history === "replay") {
        emitTimeline(frame.sessionId, {
          type: "user_message",
          id: `replay-user-${frame.sessionId}`,
          text: "Replayed user message",
          clientMessageId: "replay-client-1",
        });
        emitTimeline(frame.sessionId, {
          type: "assistant_message",
          id: `replay-assistant-${frame.sessionId}`,
          text: "Replayed assistant message",
          messageId: "replay-msg-1",
        });
      }
      emit(frame.sessionId, { kind: "session.ready", requestId: frame.requestId });
      return;
    }
    case "session.close": {
      sessions.delete(frame.sessionId);
      emit(frame.sessionId, { kind: "session.closed" });
      send({ type: "request.completed", requestId: frame.requestId });
      return;
    }
    case "session.cancel": {
      emit(frame.sessionId, {
        kind: "turn.state",
        turnId: `turn-${turnCounter}`,
        state: "canceled",
      });
      send({ type: "request.completed", requestId: frame.requestId });
      return;
    }
    case "session.can_stop_runtime": {
      send({
        type: "session.can_stop_runtime",
        requestId: frame.requestId,
        sessionId: frame.sessionId,
        canStop: process.env.MOCK_CAN_STOP !== "false",
      });
      if (process.env.MOCK_SEND_SPURIOUS_COMPLETED === "1") {
        setTimeout(() => {
          send({ type: "request.completed", requestId: frame.requestId });
        }, 10);
      }
      return;
    }
    case "session.prompt": {
      const session = sessionFor(frame);
      if (scenario === "crash-on-prompt" || scenario === "eof-on-prompt") {
        if (scenario === "eof-on-prompt") {
          process.stdout.end();
          setInterval(() => {}, 1000);
          return;
        }
        setTimeout(() => process.exit(7), 5);
        return;
      }
      if (frame.input?.type === "command") {
        const name = frame.input.name;
        if (!session) {
          emit(frame.sessionId, {
            kind: "prompt.result",
            clientMessageId: frame.clientMessageId,
            result: {
              type: "failed",
              error: { message: "Unknown session", code: "unknown_session" },
            },
          });
          return;
        }
        if (name !== "review" && name !== "deploy") {
          emit(frame.sessionId, {
            kind: "prompt.result",
            clientMessageId: frame.clientMessageId,
            result: {
              type: "failed",
              error: {
                message: `Unknown command ${name}`,
                code: "unknown_command",
              },
            },
          });
          return;
        }
        turnCounter += 1;
        const turnId = `turn-${turnCounter}`;
        emitTimeline(frame.sessionId, {
          type: "user_message",
          id: `command-${frame.clientMessageId}`,
          clientMessageId: frame.clientMessageId,
          text: `/${name} ${Array.isArray(frame.input.arguments) ? frame.input.arguments.join(" ") : ""}`,
        });
        emit(frame.sessionId, {
          kind: "prompt.result",
          clientMessageId: frame.clientMessageId,
          result: { type: "turn", turnId },
        });
        emit(frame.sessionId, { kind: "turn.state", turnId, state: "started" });
        emit(frame.sessionId, { kind: "turn.state", turnId, state: "completed" });
        return;
      }
      if (!session) {
        emit(frame.sessionId, {
          kind: "prompt.result",
          clientMessageId: frame.clientMessageId,
          result: {
            type: "failed",
            error: { message: "Unknown session", code: "unknown_session" },
          },
        });
        return;
      }
      turnCounter += 1;
      const turnId = `turn-${turnCounter}`;
      emitTimeline(frame.sessionId, {
        type: "user_message",
        id: `user-${frame.clientMessageId}`,
        clientMessageId: frame.clientMessageId,
        text: flattenText(frame.input?.content ?? []),
      });
      emit(frame.sessionId, {
        kind: "prompt.result",
        clientMessageId: frame.clientMessageId,
        result: { type: "turn", turnId },
      });
      emit(frame.sessionId, { kind: "turn.state", turnId, state: "started" });
      emitTimeline(frame.sessionId, {
        type: "reasoning",
        id: `reason-${turnId}`,
        text: "Thinking about the request",
      });
      // Intentionally omit `error` on the IPC frame for non-failed statuses: the plugin must
      // emit an explicit `"error": null` for Paseo's schema.
      emitTimeline(frame.sessionId, {
        type: "tool_call",
        id: `tool-${turnId}-completed`,
        callId: `call-${turnId}-completed`,
        name: "shell",
        detail: { type: "shell", command: "ls", cwd: "/repo", output: "a\nb", exitCode: 0 },
        status: "completed",
      });
      emitTimeline(frame.sessionId, {
        type: "tool_call",
        id: `tool-${turnId}-failed`,
        callId: `call-${turnId}-failed`,
        name: "read",
        detail: { type: "read", filePath: "/repo/x.ts" },
        status: "failed",
        error: { message: "mock tool failure", code: "mock_failed" },
      });
      emitApprovalRequest(frame.sessionId, turnId);
      emit(frame.sessionId, { kind: "turn.state", turnId, state: "completed" });
      emitUsageAndMetrics(frame.sessionId, turnId);
      return;
    }
    case "session.steer": {
      if (!sessionFor(frame)) {
        emit(frame.sessionId, {
          kind: "prompt.result",
          clientMessageId: frame.clientMessageId,
          result: {
            type: "failed",
            error: { message: "Unknown session", code: "unknown_session" },
          },
        });
        return;
      }
      turnCounter += 1;
      const turnId = `turn-${turnCounter}`;
      emit(frame.sessionId, {
        kind: "prompt.result",
        clientMessageId: frame.clientMessageId,
        result: { type: "steer", turnId },
      });
      emit(frame.sessionId, { kind: "turn.state", turnId, state: "started" });
      return;
    }
    case "session.configure": {
      if (scenario === "crash-on-configure") {
        setTimeout(() => process.exit(11), 5);
        return;
      }
      const changes = frame.changes ?? {};
      if (changes.providerOptions && changes.providerOptions.__hold === true) {
        return;
      }
      if (changes.providerOptions && changes.providerOptions.__deny === true) {
        send({
          type: "request.failed",
          requestId: frame.requestId,
          error: {
            message: "Open-only providerOptions key cannot be configured",
            code: "open_only_option",
          },
        });
        return;
      }
      let session = sessionFor(frame);
      if (!session) {
        session = {
          sessionId: frame.sessionId,
          config: { cwd: "/repo", env: {}, mcpServers: {}, persist: true },
          providerOptions: {},
          model: undefined,
          mode: undefined,
          thinkingOption: undefined,
        };
        sessions.set(frame.sessionId, session);
      }
      if (changes.model !== undefined) {
        session.model = changes.model === null ? undefined : changes.model;
      }
      if (changes.mode !== undefined) {
        session.mode = changes.mode === null ? undefined : changes.mode;
      }
      if (changes.thinkingOption !== undefined) {
        session.thinkingOption =
          changes.thinkingOption === null ? undefined : changes.thinkingOption;
      }
      if (changes.providerOptions && typeof changes.providerOptions === "object") {
        for (const [key, value] of Object.entries(changes.providerOptions)) {
          if (value === null) {
            delete session.providerOptions[key];
          } else {
            session.providerOptions[key] = value;
          }
        }
      }
      emit(frame.sessionId, { kind: "session.config", config: configFor(session) });
      send({ type: "request.completed", requestId: frame.requestId });
      return;
    }
    case "approval.resolve": {
      emit(frame.sessionId, {
        kind: "approval.resolved",
        permissionId: frame.permissionId,
      });
      return;
    }
    case "request.cancel": {
      if (process.env.MOCK_CRASH_ON_REQUEST_CANCEL === "1") {
        setTimeout(() => process.exit(17), 5);
      }
      return;
    }
    case "shutdown": {
      process.exit(0);
      return;
    }
    default: {
      send({
        type: "request.failed",
        requestId: frame.requestId ?? "unknown",
        error: {
          message: `Mock rworker does not implement ${String(frame.type)}`,
          code: "unsupported_request",
        },
      });
    }
  }
}

let buffer = "";
process.stdin.setEncoding("utf8");
process.stdin.on("data", (chunk) => {
  buffer += chunk;
  for (;;) {
    const newline = buffer.indexOf("\n");
    if (newline < 0) break;
    const line = buffer.slice(0, newline).trim();
    buffer = buffer.slice(newline + 1);
    if (!line) continue;
    let parsed;
    try {
      parsed = JSON.parse(line);
    } catch {
      continue;
    }
    if (parsed && typeof parsed === "object" && typeof parsed.type === "string") {
      handleFrame(parsed);
    }
  }
});

log({ kind: "mock_spawn" });
