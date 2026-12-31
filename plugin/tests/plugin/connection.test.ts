import assert from "node:assert/strict";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import type {
  ProviderConfigChanges,
  ProviderContent,
  ProviderEvent,
  ProviderMcpServerConfig,
  ProviderPersistence,
  ProviderPrompt,
  ProviderSessionConfig,
  ProviderToolPolicy,
} from "@getpaseo/plugin/server/provider";
import {
  ALL_PROVIDER_CAPABILITIES,
  asArray,
  asRecord,
  assertValidProviderEvents,
  connectMock,
  loggedFrames,
  openSession,
  sleep,
  waitFor,
} from "../helpers.js";

const FULL_OPEN_CONFIG: ProviderSessionConfig = {
  cwd: "/repo",
  env: { FOO: "bar" },
  systemPrompt: "Base prompt",
  mcpServers: {
    localStdio: {
      type: "stdio",
      command: "node",
      args: ["mcp.js"],
      env: { MCP_TOKEN: "local" },
      alwaysLoad: true,
    },
    remoteHttp: {
      type: "http",
      url: "https://mcp.example/http",
      headers: { Authorization: "Bearer x" },
    },
    remoteSse: { type: "sse", url: "https://mcp.example/sse" },
  },
  toolPolicy: {
    preapproved: [{ kind: "mcp", server: "remoteHttp", tool: "search" }],
  },
  model: "anthropic/claude-sonnet-4",
  mode: "code",
  thinkingOption: "high",
  settings: {
    appendSystemPrompt: "Ignored settings value",
    legacySetting: "legacy",
  },
  providerOptions: {
    appendSystemPrompt: "Follow the repo rules",
    apiProtocol: "anthropic-messages",
    maxTokens: 20480,
    models: [
      {
        id: "byr/deepseek-v4.1-flash-coder",
        label: "Overridden Flash Coder",
        isDefault: true,
      },
      {
        id: "byr/custom-model",
        label: "Custom Model",
        isSelectable: true,
        contextWindowMaxTokens: 512000,
        apiProtocol: "anthropic-messages",
        thinkingOptions: [
          { id: "medium", label: "Medium", effort: "medium", isDefault: true },
          { id: "budget-8k", label: "8K Budget", budgetTokens: 8192 },
        ],
        defaultThinkingOptionId: "medium",
      },
      {
        id: "anthropic/claude-sonnet-4",
        label: "Anthropic Claude Sonnet 4",
        isSelectable: true,
        contextWindowMaxTokens: 200000,
      },
    ],
    upstreamBaseUrl: "https://upstream.example/v1",
    biliProxyUrl: "https://proxy.example/v1",
    biliAttach: true,
    apiKey: "sk-test-secret-987654",
    customOption: "kept-value",
  },
  title: "Full config session",
  persist: true,
};

test("catalog and sessions list map through one shared mock child", async () => {
  const context = await connectMock();
  try {
    await context.connection.send({
      type: "catalog",
      requestId: "cat-1",
      cwd: "/repo",
    });
    const catalogEvent = await context.harness.waitForEvent(
      (event) => event.type === "catalog" && event.requestId === "cat-1",
      "catalog event",
    );
    assert.equal(catalogEvent.type, "catalog");
    if (catalogEvent.type !== "catalog") throw new Error("unreachable");
    const modelIds = catalogEvent.catalog.models.map((model) => model.id);
    assert.ok(modelIds.includes("byr/deepseek-v4.1-flash-coder"));
    assert.ok(modelIds.includes("byr/kimi-k3.1-pro"));
    // The default catalog still excludes default Anthropic models.
    assert.equal(modelIds.some((id) => id.startsWith("anthropic")), false);
    assert.equal(catalogEvent.catalog.defaultModel, "byr/deepseek-v4.1-flash-coder");
    assert.equal(catalogEvent.catalog.defaultMode, "ask");
    assert.equal(catalogEvent.catalog.defaultThinkingOption, "high");
    assert.deepEqual(
      catalogEvent.catalog.modes.map((mode) => mode.permissionTier),
      ["safe", "moderate", "planning"],
    );

    await context.connection.send({
      type: "sessions",
      requestId: "sess-1",
      query: "persist",
      cwd: "/repo",
      limit: 5,
    });
    const sessionsEvent = await context.harness.waitForEvent(
      (event) => event.type === "sessions" && event.requestId === "sess-1",
      "sessions event",
    );
    assert.equal(sessionsEvent.type, "sessions");
    if (sessionsEvent.type !== "sessions") throw new Error("unreachable");
    assert.equal(sessionsEvent.sessions.length, 1);
    const [summary] = sessionsEvent.sessions;
    assert.equal(summary.cwd, "/repo");
    assert.equal(summary.title, "Persisted session");
    assert.equal(summary.description, "Loaded from mock JSONL header");
    assert.equal(summary.updatedAt, "2026-12-30T01:30:00.000Z");
    assert.deepEqual(summary.persistence, {
      version: 1,
      data: {
        sessionId: "persisted-session-1",
        transcriptPath: "/tmp/mock-transcripts/persisted-session-1.jsonl",
      },
    });

    const frames = await loggedFrames(context.logPath);
    const catalogFrame = frames.find((frame) => frame.type === "catalog");
    assert.ok(catalogFrame);
    assert.equal(catalogFrame?.requestId, "cat-1");
    assert.equal(catalogFrame?.cwd, "/repo");
    const sessionsFrame = frames.find((frame) => frame.type === "sessions.list");
    assert.ok(sessionsFrame);
    assert.equal(sessionsFrame?.requestId, "sess-1");
    assert.equal(sessionsFrame?.query, "persist");
    assert.equal(sessionsFrame?.cwd, "/repo");
    assert.equal(sessionsFrame?.limit, 5);

    assertValidProviderEvents(context.harness.events);
  } finally {
    await context.cleanup();
  }
});

test("catalog maps Anthropic models through without filtering when runtime advertises them", async () => {
  const context = await connectMock({ env: { MOCK_CATALOG_ANTHROPIC: "1" } });
  try {
    await context.connection.send({
      type: "catalog",
      requestId: "cat-anthropic",
      cwd: "/repo",
    });
    const catalogEvent = await context.harness.waitForEvent(
      (event) => event.type === "catalog" && event.requestId === "cat-anthropic",
      "catalog event with anthropic model",
    );
    assert.equal(catalogEvent.type, "catalog");
    if (catalogEvent.type !== "catalog") throw new Error("unreachable");
    const anthropic = catalogEvent.catalog.models.find(
      (model) => model.id === "anthropic/claude-sonnet-4",
    );
    assert.ok(anthropic);
    assert.equal(anthropic?.label, "Anthropic Claude Sonnet 4");
    assert.equal(anthropic?.contextWindowMaxTokens, 200000);
    assert.equal(catalogEvent.catalog.defaultModel, "byr/deepseek-v4.1-flash-coder");
    assertValidProviderEvents(context.harness.events);
  } finally {
    await context.cleanup();
  }
});

test("session.open maps full config, persistence, replay, and models overlay without leaking apiKey", async () => {
  const context = await connectMock();
  try {
    const persistence: ProviderPersistence = {
      version: 1,
      data: {
        sessionId: "persisted-session-1",
        transcriptPath: "/tmp/prior.jsonl",
      },
    };
    await context.connection.send({
      type: "session.open",
      requestId: "open-full",
      sessionId: "s1",
      config: FULL_OPEN_CONFIG,
      persistence,
      history: "replay",
    });
    const ready = await context.harness.waitForEvent(
      (event) => event.type === "session.ready" && event.sessionId === "s1",
      "session.ready",
    );
    assert.equal(ready.type, "session.ready");
    if (ready.type !== "session.ready") throw new Error("unreachable");
    assert.equal(ready.requestId, "open-full");
    await context.harness.waitForEvent(
      (event) => event.type === "session.commands" && event.sessionId === "s1",
      "session.commands",
    );
    await context.harness.waitForEvent(
      (event) =>
        event.type === "timeline.item" &&
        event.sessionId === "s1" &&
        event.item.id === "replay-user-s1",
      "replayed user message",
    );
    await context.harness.waitForEvent(
      (event) =>
        event.type === "timeline.item" &&
        event.sessionId === "s1" &&
        event.item.id === "replay-assistant-s1",
      "replayed assistant message",
    );

    const events = context.harness.events;
    const opened = events.find(
      (event): event is Extract<ProviderEvent, { type: "session.opened" }> =>
        event.type === "session.opened" && event.sessionId === "s1",
    );
    assert.ok(opened);
    assert.equal(opened.requestId, "open-full");
    assert.equal(opened.restoration, "core");
    assert.deepEqual(opened.persistence, persistence);
    assert.equal(opened.title, "Full config session");
    assert.equal(opened.cwd, "/repo");
    assert.equal(opened.description, "Mock session opened by fixture");
    assert.deepEqual([...opened.capabilities].sort(), [...ALL_PROVIDER_CAPABILITIES].sort());

    const configEvent = events.find(
      (event): event is Extract<ProviderEvent, { type: "session.config" }> =>
        event.type === "session.config" && event.sessionId === "s1",
    );
    assert.ok(configEvent);
    const state = configEvent.config;
    const modelIds = state.models.map((model) => model.id);
    assert.ok(modelIds.includes("byr/deepseek-v4.1-flash-coder"));
    assert.ok(modelIds.includes("byr/kimi-k3.1-pro"));
    assert.ok(modelIds.includes("byr/custom-model"));
    assert.ok(modelIds.includes("anthropic/claude-sonnet-4"));
    assert.equal(
      state.models.find((model) => model.id === "byr/deepseek-v4.1-flash-coder")?.label,
      "Overridden Flash Coder",
    );
    assert.equal(
      state.models.find((model) => model.id === "byr/custom-model")?.contextWindowMaxTokens,
      512000,
    );
    const customModelState = state.models.find((model) => model.id === "byr/custom-model");
    assert.equal(customModelState?.defaultThinkingOptionId, "medium");
    assert.deepEqual(customModelState?.thinkingOptions, [
      { id: "medium", label: "Medium", isDefault: true },
      { id: "budget-8k", label: "8K Budget" },
    ]);
    assert.equal(state.model, "anthropic/claude-sonnet-4");
    assert.equal(state.mode, "code");
    assert.equal(state.thinkingOption, "high");
    assert.equal(state.providerOptions?.customOption, "kept-value");
    assert.equal(state.providerOptions?.apiProtocol, "anthropic-messages");
    assert.equal(state.providerOptions?.maxTokens, 20480);
    assert.equal(state.providerOptions?.upstreamBaseUrl, "https://upstream.example/v1");
    assert.equal(state.providerOptions?.biliProxyUrl, "https://proxy.example/v1");
    assert.equal(state.providerOptions?.biliAttach, true);
    assert.equal(state.providerOptions?.apiKey, undefined);
    assert.equal("apiKey" in (state.providerOptions ?? {}), false);

    const commandsEvent = events.find(
      (event): event is Extract<ProviderEvent, { type: "session.commands" }> =>
        event.type === "session.commands" && event.sessionId === "s1",
    );
    assert.ok(commandsEvent);
    assert.deepEqual(
      commandsEvent.commands.map((command) => [command.name, command.kind]),
      [
        ["review", "command"],
        ["deploy", "skill"],
      ],
    );

    const replayUser = events.find(
      (
        event,
      ): event is Extract<ProviderEvent, { type: "timeline.item" }> & {
        item: Extract<ProviderEvent, { type: "timeline.item" }>["item"];
      } => event.type === "timeline.item" && event.item.id === "replay-user-s1",
    );
    assert.ok(replayUser);
    if (replayUser.item.type !== "user_message") throw new Error("expected user_message");
    assert.equal(replayUser.item.text, "Replayed user message");
    assert.equal(replayUser.item.clientMessageId, "replay-client-1");
    assert.equal(typeof replayUser.timestamp, "string");
    assert.equal(Number.isNaN(Date.parse(replayUser.timestamp ?? "")), false);

    const replayAssistant = events.find(
      (event) =>
        event.type === "timeline.item" && event.item.id === "replay-assistant-s1",
    );
    assert.ok(replayAssistant);
    if (replayAssistant.type !== "timeline.item") throw new Error("unreachable");
    if (replayAssistant.item.type !== "assistant_message") {
      throw new Error("expected assistant_message");
    }
    assert.equal(replayAssistant.item.text, "Replayed assistant message");

    const frames = await loggedFrames(context.logPath);
    const openFrame = frames.find((frame) => frame.type === "session.open");
    assert.ok(openFrame);
    assert.equal(openFrame?.requestId, "open-full");
    assert.equal(openFrame?.sessionId, "s1");
    assert.equal(openFrame?.history, "replay");
    assert.deepEqual(openFrame?.persistence, persistence);
    const sentConfig = asRecord(openFrame?.config);
    assert.equal(sentConfig.cwd, "/repo");
    assert.deepEqual(sentConfig.env, { FOO: "bar" });
    assert.equal(sentConfig.systemPrompt, "Base prompt");
    assert.equal(sentConfig.appendSystemPrompt, "Follow the repo rules");
    assert.equal(sentConfig.model, "anthropic/claude-sonnet-4");
    assert.equal(sentConfig.mode, "code");
    assert.equal(sentConfig.thinkingOption, "high");
    assert.equal(sentConfig.title, "Full config session");
    assert.equal(sentConfig.persist, true);
    const sentProviderOptions = asRecord(sentConfig.providerOptions);
    assert.equal(sentProviderOptions.appendSystemPrompt, undefined);
    assert.equal("appendSystemPrompt" in sentProviderOptions, false);
    assert.equal(sentProviderOptions.apiKey, "sk-test-secret-987654");
    assert.equal(sentProviderOptions.customOption, "kept-value");
    assert.equal(sentProviderOptions.apiProtocol, "anthropic-messages");
    assert.equal(sentProviderOptions.maxTokens, 20480);
    assert.equal(sentProviderOptions.upstreamBaseUrl, "https://upstream.example/v1");
    assert.equal(sentProviderOptions.biliProxyUrl, "https://proxy.example/v1");
    assert.equal(sentProviderOptions.biliAttach, true);
    const sentModels = asArray(sentProviderOptions.models);
    assert.equal(sentModels.length, 3);
    assert.ok(
      sentModels.some(
        (model) => asRecord(model).id === "anthropic/claude-sonnet-4",
      ),
    );
    const sentCustomModel = asRecord(
      sentModels.find((model) => asRecord(model).id === "byr/custom-model"),
    );
    assert.equal(sentCustomModel.apiProtocol, "anthropic-messages");
    assert.equal(sentCustomModel.defaultThinkingOptionId, "medium");
    assert.deepEqual(sentCustomModel.thinkingOptions, [
      { id: "medium", label: "Medium", effort: "medium", isDefault: true },
      { id: "budget-8k", label: "8K Budget", budgetTokens: 8192 },
    ]);
    assert.deepEqual(sentConfig.toolPolicy, {
      preapproved: [{ kind: "mcp", server: "remoteHttp", tool: "search" }],
    });
    const sentMcp = asRecord(sentConfig.mcpServers);
    assert.deepEqual(sentMcp.localStdio, {
      type: "stdio",
      command: "node",
      args: ["mcp.js"],
      env: { MCP_TOKEN: "local" },
      alwaysLoad: true,
    });
    assert.deepEqual(sentMcp.remoteHttp, {
      type: "http",
      url: "https://mcp.example/http",
      headers: { Authorization: "Bearer x" },
      alwaysLoad: false,
    });
    assert.deepEqual(sentMcp.remoteSse, {
      type: "sse",
      url: "https://mcp.example/sse",
      headers: {},
      alwaysLoad: false,
    });

    const serializedEvents = JSON.stringify(events);
    assert.equal(serializedEvents.includes("sk-test-secret-987654"), false);
    assert.equal(serializedEvents.includes("sk-mock-secret"), false);
    assertValidProviderEvents(context.harness.events);
  } finally {
    await context.cleanup();
  }
});

test("session.open falls back to settings for appendSystemPrompt and models", async () => {
  const context = await connectMock();
  try {
    await openSession(context, "settings-session", "open-settings", {
      config: {
        cwd: "/repo",
        env: {},
        mcpServers: {},
        persist: false,
        systemPrompt: "Base",
        settings: {
          models: [{ id: "byr/settings-model", label: "Settings Model" }],
          appendSystemPrompt: "Settings fallback prompt",
          legacyOption: "settings-value",
        },
      },
      history: "skip",
    });
    await context.harness.waitForEvent(
      (event) => event.type === "session.config" && event.sessionId === "settings-session",
      "session.config",
    );
    const frames = await loggedFrames(context.logPath);
    const openFrame = frames.find(
      (frame) => frame.type === "session.open" && frame.sessionId === "settings-session",
    );
    assert.ok(openFrame);
    const sentConfig = asRecord(openFrame?.config);
    assert.equal(sentConfig.appendSystemPrompt, "Settings fallback prompt");
    const sentOptions = asRecord(sentConfig.providerOptions);
    assert.equal(sentOptions.appendSystemPrompt, undefined);
    assert.equal(sentOptions.legacyOption, "settings-value");
    assert.equal(asArray(sentOptions.models).length, 1);
    assert.equal(sentConfig.persist, false);

    const configEvent = context.harness.events.find(
      (event) => event.type === "session.config" && event.sessionId === "settings-session",
    );
    assert.ok(configEvent);
    if (configEvent.type !== "session.config") throw new Error("unreachable");
    const custom = configEvent.config.models.find((model) => model.id === "byr/settings-model");
    assert.ok(custom);
    assert.equal(custom?.label, "Settings Model");
    const replayEvents = context.harness.events.filter(
      (event) => event.type === "timeline.item" && event.sessionId === "settings-session",
    );
    assert.equal(replayEvents.length, 0);

    assertValidProviderEvents(context.harness.events);
  } finally {
    await context.cleanup();
  }
});

test("configure forwards JSON null resets, overlay updates, rollback on failure, and models clear", async () => {
  const context = await connectMock();
  try {
    await openSession(context, "s1");

    const configEvents = () =>
      context.harness.events.filter(
        (event): event is Extract<ProviderEvent, { type: "session.config" }> =>
          event.type === "session.config" && event.sessionId === "s1",
      );

    const nullChanges: ProviderConfigChanges = {
      model: null,
      mode: "code",
      thinkingOption: null,
      providerOptions: {
        apiKey: null,
        upstreamBaseUrl: null,
        appendSystemPrompt: null,
        extra: "kept",
      },
    };
    await context.connection.send({
      type: "session.configure",
      requestId: "cfg-null",
      sessionId: "s1",
      changes: nullChanges,
    });
    await context.harness.waitForEvent(
      (event) => event.type === "request.completed" && event.requestId === "cfg-null",
      "request.completed for cfg-null",
    );
    const framesAfterNull = await loggedFrames(context.logPath);
    const nullFrame = framesAfterNull.find(
      (frame) => frame.type === "session.configure" && frame.requestId === "cfg-null",
    );
    assert.ok(nullFrame);
    const sentChanges = asRecord(nullFrame?.changes);
    assert.equal(Object.prototype.hasOwnProperty.call(sentChanges, "model"), true);
    assert.equal(sentChanges.model, null);
    assert.equal(Object.prototype.hasOwnProperty.call(sentChanges, "thinkingOption"), true);
    assert.equal(sentChanges.thinkingOption, null);
    assert.equal(sentChanges.mode, "code");
    assert.equal(Object.prototype.hasOwnProperty.call(sentChanges, "model"), true);
    const sentOptions = asRecord(sentChanges.providerOptions);
    for (const key of ["apiKey", "upstreamBaseUrl", "appendSystemPrompt"]) {
      assert.equal(Object.prototype.hasOwnProperty.call(sentOptions, key), true);
      assert.equal(sentOptions[key], null);
    }
    assert.equal(sentOptions.extra, "kept");

    const afterNull = configEvents().at(-1);
    assert.ok(afterNull);
    assert.equal(afterNull.config.model, "byr/deepseek-v4.1-flash-coder");
    assert.equal(afterNull.config.mode, "code");
    assert.equal(afterNull.config.thinkingOption, "high");
    assert.equal(afterNull.config.providerOptions?.extra, "kept");
    assert.equal(afterNull.config.providerOptions?.upstreamBaseUrl, undefined);
    assert.equal(afterNull.config.providerOptions?.apiKey, undefined);
    assert.equal("apiKey" in (afterNull.config.providerOptions ?? {}), false);

    await context.connection.send({
      type: "session.configure",
      requestId: "cfg-overlay-a",
      sessionId: "s1",
      changes: {
        providerOptions: {
          models: [
            { id: "byr/overlay-a", label: "Overlay A" },
            { id: "byr/deepseek-v4.1-flash-coder", label: "Overridden A" },
          ],
        },
      },
    });
    await context.harness.waitForEvent(
      (event) => event.type === "request.completed" && event.requestId === "cfg-overlay-a",
      "request.completed for cfg-overlay-a",
    );
    const afterOverlayA = configEvents().at(-1);
    assert.ok(afterOverlayA);
    const idsA = afterOverlayA.config.models.map((model) => model.id);
    assert.ok(idsA.includes("byr/overlay-a"));
    assert.ok(idsA.includes("byr/kimi-k3.1-pro"));
    assert.equal(
      afterOverlayA.config.models.find((model) => model.id === "byr/deepseek-v4.1-flash-coder")
        ?.label,
      "Overridden A",
    );

    const configCountBeforeDeny = configEvents().length;
    await context.connection.send({
      type: "session.configure",
      requestId: "cfg-overlay-deny",
      sessionId: "s1",
      changes: {
        providerOptions: {
          models: [{ id: "byr/overlay-b", label: "Overlay B" }],
          __deny: true,
        },
      },
    });
    const failed = await context.harness.waitForEvent(
      (event) => event.type === "request.failed" && event.requestId === "cfg-overlay-deny",
      "request.failed for cfg-overlay-deny",
    );
    assert.equal(failed.type, "request.failed");
    if (failed.type !== "request.failed") throw new Error("unreachable");
    assert.equal(failed.error.code, "open_only_option");
    assert.equal(configEvents().length, configCountBeforeDeny);

    await context.connection.send({
      type: "session.configure",
      requestId: "cfg-after-deny",
      sessionId: "s1",
      changes: { model: "byr/kimi-k3.1-pro" },
    });
    await context.harness.waitForEvent(
      (event) => event.type === "request.completed" && event.requestId === "cfg-after-deny",
      "request.completed for cfg-after-deny",
    );
    const afterRollback = configEvents().at(-1);
    assert.ok(afterRollback);
    assert.equal(afterRollback.config.model, "byr/kimi-k3.1-pro");
    const idsAfterRollback = afterRollback.config.models.map((model) => model.id);
    assert.ok(idsAfterRollback.includes("byr/overlay-a"));
    assert.equal(idsAfterRollback.includes("byr/overlay-b"), false);

    await context.connection.send({
      type: "session.configure",
      requestId: "cfg-overlay-clear",
      sessionId: "s1",
      changes: { providerOptions: { models: null } },
    });
    await context.harness.waitForEvent(
      (event) => event.type === "request.completed" && event.requestId === "cfg-overlay-clear",
      "request.completed for cfg-overlay-clear",
    );
    const framesAfterClear = await loggedFrames(context.logPath);
    const clearFrame = framesAfterClear.find(
      (frame) => frame.type === "session.configure" && frame.requestId === "cfg-overlay-clear",
    );
    assert.ok(clearFrame);
    const clearOptions = asRecord(asRecord(clearFrame?.changes).providerOptions);
    assert.equal(Object.prototype.hasOwnProperty.call(clearOptions, "models"), true);
    assert.equal(clearOptions.models, null);
    const afterClear = configEvents().at(-1);
    assert.ok(afterClear);
    const idsAfterClear = afterClear.config.models.map((model) => model.id);
    assert.ok(idsAfterClear.includes("byr/deepseek-v4.1-flash-coder"));
    assert.ok(idsAfterClear.includes("byr/kimi-k3.1-pro"));
    assert.equal(idsAfterClear.includes("byr/overlay-a"), false);
    assert.equal(idsAfterClear.includes("byr/custom-model"), false);

    const configureFrameCount = (
      await loggedFrames(context.logPath)
    ).filter((frame) => frame.type === "session.configure").length;
    await context.connection.send({
      type: "session.configure",
      requestId: "cfg-invalid-models",
      sessionId: "s1",
      changes: {
        providerOptions: {
          models: "not-an-array",
        },
      },
    });
    const invalidModelsFailure = await context.harness.waitForEvent(
      (event) =>
        event.type === "request.failed" && event.requestId === "cfg-invalid-models",
      "request.failed for invalid models",
    );
    assert.equal(invalidModelsFailure.type, "request.failed");
    if (invalidModelsFailure.type !== "request.failed") throw new Error("unreachable");
    assert.equal(invalidModelsFailure.error.code, "invalid_models");

    await context.connection.send({
      type: "session.configure",
      requestId: "cfg-anthropic-model",
      sessionId: "s1",
      changes: {
        providerOptions: {
          models: [{ id: "anthropic/claude-sonnet-4", label: "Anthropic Sonnet" }],
          apiProtocol: "anthropic-messages",
          maxTokens: 16384,
        },
      },
    });
    await context.harness.waitForEvent(
      (event) =>
        event.type === "request.completed" && event.requestId === "cfg-anthropic-model",
      "request.completed for anthropic model",
    );
    const anthropicFrame = (await loggedFrames(context.logPath)).find(
      (frame) =>
        frame.type === "session.configure" && frame.requestId === "cfg-anthropic-model",
    );
    assert.ok(anthropicFrame);
    const anthropicOptions = asRecord(asRecord(anthropicFrame?.changes).providerOptions);
    assert.equal(anthropicOptions.apiProtocol, "anthropic-messages");
    assert.equal(anthropicOptions.maxTokens, 16384);
    assert.equal(
      asArray(anthropicOptions.models).some(
        (model) => asRecord(model).id === "anthropic/claude-sonnet-4",
      ),
      true,
    );
    const afterAnthropic = configEvents().at(-1);
    assert.ok(afterAnthropic);
    assert.ok(
      afterAnthropic.config.models.some(
        (model) => model.id === "anthropic/claude-sonnet-4",
      ),
    );
    assert.equal(afterAnthropic.config.providerOptions?.apiProtocol, "anthropic-messages");
    assert.equal(afterAnthropic.config.providerOptions?.maxTokens, 16384);
    assert.equal(afterAnthropic.config.providerOptions?.apiKey, undefined);
    assert.equal(
      Object.prototype.hasOwnProperty.call(
        afterAnthropic.config.providerOptions ?? {},
        "apiKey",
      ),
      false,
    );
    assert.equal(
      (await loggedFrames(context.logPath)).filter((frame) => frame.type === "session.configure")
        .length,
      configureFrameCount + 1,
    );

    const serializedEvents = JSON.stringify(context.harness.events);
    assert.equal(serializedEvents.includes("sk-mock-secret"), false);
    assert.equal(serializedEvents.includes("sk-test-secret"), false);
    assertValidProviderEvents(context.harness.events);
  } finally {
    await context.cleanup();
  }
});

test("session.open and configure reject invalid appendSystemPrompt, persistence, and models locally", async () => {
  const context = await connectMock();
  try {
    await context.connection.send({
      type: "session.open",
      requestId: "bad-append",
      sessionId: "bad-append",
      config: {
        ...FULL_OPEN_CONFIG,
        providerOptions: { appendSystemPrompt: 42 },
      },
      history: "skip",
    });
    const badAppend = await context.harness.waitForEvent(
      (event) => event.type === "request.failed" && event.requestId === "bad-append",
      "request.failed bad append",
    );
    assert.equal(badAppend.type, "request.failed");
    if (badAppend.type !== "request.failed") throw new Error("unreachable");
    assert.equal(badAppend.error.code, "invalid_append_system_prompt");

    await context.connection.send({
      type: "session.open",
      requestId: "bad-persistence",
      sessionId: "bad-persistence",
      config: FULL_OPEN_CONFIG,
      persistence: { version: 2, data: { sessionId: "wrong" } },
      history: "replay",
    });
    const badPersistence = await context.harness.waitForEvent(
      (event) => event.type === "request.failed" && event.requestId === "bad-persistence",
      "request.failed bad persistence",
    );
    assert.equal(badPersistence.type, "request.failed");
    if (badPersistence.type !== "request.failed") throw new Error("unreachable");
    assert.equal(badPersistence.error.code, "invalid_persistence");

    await context.connection.send({
      type: "session.open",
      requestId: "bad-model",
      sessionId: "bad-model",
      config: {
        ...FULL_OPEN_CONFIG,
        providerOptions: { models: [{ id: "anthropic/claude-sonnet-4" }] },
      },
      history: "skip",
    });
    const badModel = await context.harness.waitForEvent(
      (event) => event.type === "request.failed" && event.requestId === "bad-model",
      "request.failed bad model",
    );
    assert.equal(badModel.type, "request.failed");
    if (badModel.type !== "request.failed") throw new Error("unreachable");
    assert.equal(badModel.error.code, "invalid_models");

    await context.connection.send({
      type: "session.open",
      requestId: "bad-persistence-data",
      sessionId: "bad-persistence-data",
      config: FULL_OPEN_CONFIG,
      persistence: { version: 1, data: { transcriptPath: "/tmp/x.jsonl" } },
      history: "skip",
    });
    const badPersistenceData = await context.harness.waitForEvent(
      (event) =>
        event.type === "request.failed" && event.requestId === "bad-persistence-data",
      "request.failed bad persistence data",
    );
    assert.equal(badPersistenceData.type, "request.failed");
    if (badPersistenceData.type !== "request.failed") throw new Error("unreachable");
    assert.equal(badPersistenceData.error.code, "invalid_persistence");

    const frames = await loggedFrames(context.logPath);
    assert.equal(
      frames.some((frame) => frame.type === "session.open"),
      false,
    );
    assertValidProviderEvents(context.harness.events);
  } finally {
    await context.cleanup();
  }
});

test("prompt maps flattened content, tool_call error null, usage, metrics, notice, and permission resolve", async () => {
  const context = await connectMock();
  try {
    await openSession(context, "s1");

    const content: ProviderContent[] = [
      { type: "text", text: "Please inspect the change" },
      { type: "image", data: "aGVsbG8=", mimeType: "image/png" },
      {
        type: "uploaded_file",
        id: "upload-1",
        fileName: "notes.txt",
        mimeType: "text/plain",
        size: 12,
        path: "/repo/notes.txt",
      },
      {
        type: "text",
        mimeType: "text/plain",
        title: "Extra context",
        text: "Attached text body",
      },
      {
        type: "forge_change_request",
        mimeType: "application/paseo-forge-change-request",
        forge: "github",
        number: 7,
        title: "Forge CR",
        url: "https://forge.example/pr/7",
        body: "CR body",
        projectPath: "/repo",
        baseRefName: "main",
        headRefName: "feature",
      },
      {
        type: "forge_issue",
        mimeType: "application/paseo-forge-issue",
        forge: "github",
        number: 8,
        title: "Forge issue",
        url: "https://forge.example/issues/8",
        body: "Issue body",
        projectPath: "/repo",
      },
      {
        type: "github_pr",
        mimeType: "application/github-pr",
        number: 42,
        title: "Add feature",
        url: "https://github.com/o/r/pull/42",
        body: "PR body",
        baseRefName: "main",
        headRefName: "feature",
      },
      {
        type: "github_issue",
        mimeType: "application/github-issue",
        number: 43,
        title: "GitHub issue",
        url: "https://github.com/o/r/issues/43",
        body: "GitHub issue body",
      },
      {
        type: "review",
        mimeType: "application/paseo-review",
        cwd: "/repo",
        mode: "uncommitted",
        comments: [
          {
            filePath: "/repo/src/a.ts",
            side: "new",
            lineNumber: 3,
            body: "Fix this line",
            context: {
              hunkHeader: "@@ -1,2 +1,3 @@",
              targetLine: {
                oldLineNumber: null,
                newLineNumber: 3,
                type: "add",
                content: "const x = 1;",
              },
              lines: [
                { oldLineNumber: 1, newLineNumber: 1, type: "context", content: "line1" },
              ],
            },
          },
        ],
      },
    ];
    const prompt: ProviderPrompt = {
      clientMessageId: "client-1",
      delivery: "auto",
      input: { type: "message", content },
      clearPendingPermissions: true,
    };
    await context.connection.send({
      type: "session.prompt",
      sessionId: "s1",
      prompt,
    });
    await context.harness.waitForEvent(
      (event) => event.type === "session.prompt_result" && event.clientMessageId === "client-1",
      "prompt result",
    );
    await context.harness.waitForEvent(
      (event) =>
        event.type === "session.turn" &&
        event.turnId === "turn-1" &&
        event.state === "completed",
      "turn completed",
    );
    await context.harness.waitForEvent(
      (event) => event.type === "session.usage" && event.turnId === "turn-1",
      "usage event",
    );
    await context.harness.waitForEvent(
      (event) => event.type === "session.metrics" && event.sessionId === "s1",
      "metrics event",
    );
    await context.harness.waitForEvent(
      (event) => event.type === "session.notice" && event.sessionId === "s1",
      "notice event",
    );
    await context.harness.waitForEvent(
      (event) => event.type === "session.permission" && event.sessionId === "s1",
      "permission event",
    );
    await context.harness.waitForEvent(
      (event) =>
        event.type === "timeline.item" &&
        event.item.id === "tool-turn-1-completed",
      "completed tool call",
    );
    await context.harness.waitForEvent(
      (event) => event.type === "timeline.item" && event.item.id === "tool-turn-1-failed",
      "failed tool call",
    );

    const frames = await loggedFrames(context.logPath);
    const promptFrame = frames.find(
      (frame) => frame.type === "session.prompt" && frame.sessionId === "s1",
    );
    assert.ok(promptFrame);
    assert.equal(promptFrame?.clientMessageId, "client-1");
    assert.equal(promptFrame?.clearPendingPermissions, true);
    const input = asRecord(promptFrame?.input);
    assert.equal(input.type, "message");
    const sentBlocks = asArray(input.content);
    const imageBlocks = sentBlocks.filter((block) => asRecord(block).type === "image");
    assert.equal(imageBlocks.length, 1);
    assert.deepEqual(imageBlocks[0], { type: "image", data: "aGVsbG8=", mimeType: "image/png" });
    const textBlocks = sentBlocks
      .filter((block) => asRecord(block).type === "text")
      .map((block) => asRecord(block).text)
      .map(String);
    const flattened = textBlocks.join("\n");
    for (const expected of [
      "Please inspect the change",
      "Uploaded file: notes.txt",
      "/repo/notes.txt",
      "Extra context",
      "Attached text body",
      "Forge CR",
      "CR body",
      "main -> feature",
      "Forge issue",
      "Issue body",
      "Add feature",
      "PR body",
      "GitHub issue",
      "GitHub issue body",
      "Code review: uncommitted",
      "/repo/src/a.ts:3 (new): Fix this line",
      "hunk: @@ -1,2 +1,3 @@",
      "line -/3: const x = 1;",
    ]) {
      assert.ok(flattened.includes(expected), `flattened prompt should contain ${expected}`);
    }

    const events = context.harness.events;
    const promptResult = events.find(
      (event): event is Extract<ProviderEvent, { type: "session.prompt_result" }> =>
        event.type === "session.prompt_result" && event.clientMessageId === "client-1",
    );
    assert.ok(promptResult);
    assert.equal(promptResult.sessionId, "s1");
    assert.deepEqual(promptResult.result, { type: "turn", turnId: "turn-1" });

    const started = events.find(
      (event): event is Extract<ProviderEvent, { type: "session.turn" }> =>
        event.type === "session.turn" && event.turnId === "turn-1" && event.state === "started",
    );
    assert.ok(started);
    assert.equal(started.error, undefined);

    const completedTool = events.find(
      (event): event is Extract<ProviderEvent, { type: "timeline.item" }> =>
        event.type === "timeline.item" && event.item.id === "tool-turn-1-completed",
    );
    assert.ok(completedTool);
    if (completedTool.item.type !== "tool_call") throw new Error("expected tool_call");
    assert.equal(completedTool.item.status, "completed");
    assert.equal(Object.prototype.hasOwnProperty.call(completedTool.item, "error"), true);
    assert.equal(completedTool.item.error, null);
    assert.equal(completedTool.item.detail.type, "shell");
    assert.equal(completedTool.item.callId, "call-turn-1-completed");

    const failedTool = events.find(
      (event): event is Extract<ProviderEvent, { type: "timeline.item" }> =>
        event.type === "timeline.item" && event.item.id === "tool-turn-1-failed",
    );
    assert.ok(failedTool);
    if (failedTool.item.type !== "tool_call") throw new Error("expected tool_call");
    assert.equal(failedTool.item.status, "failed");
    assert.deepEqual(failedTool.item.error, {
      message: "mock tool failure",
      code: "mock_failed",
    });
    assert.equal(failedTool.item.detail.type, "read");

    const reasoning = events.find(
      (event): event is Extract<ProviderEvent, { type: "timeline.item" }> =>
        event.type === "timeline.item" && event.item.id === "reason-turn-1",
    );
    assert.ok(reasoning);
    assert.equal(reasoning.item.type, "reasoning");

    const usageEvent = events.find(
      (event): event is Extract<ProviderEvent, { type: "session.usage" }> =>
        event.type === "session.usage" && event.turnId === "turn-1",
    );
    assert.ok(usageEvent);
    assert.deepEqual(usageEvent.usage, {
      inputTokens: 120,
      cachedInputTokens: 40,
      outputTokens: 30,
      contextWindowMaxTokens: 1000000,
      contextWindowUsedTokens: 820,
    });
    assert.equal(
      Object.prototype.hasOwnProperty.call(usageEvent.usage, "totalContextTokens"),
      false,
    );

    const metricsEvent = events.find(
      (event): event is Extract<ProviderEvent, { type: "session.metrics" }> =>
        event.type === "session.metrics" && event.sessionId === "s1",
    );
    assert.ok(metricsEvent);
    assert.deepEqual(metricsEvent.metrics, [
      { label: "Latency", value: "42ms", tone: "ok" },
      { label: "Queue", value: "0" },
    ]);

    const noticeEvent = events.find(
      (event): event is Extract<ProviderEvent, { type: "session.notice" }> =>
        event.type === "session.notice" && event.sessionId === "s1",
    );
    assert.ok(noticeEvent);
    assert.deepEqual(noticeEvent.notice, {
      id: "notice-1",
      severity: "warning",
      title: "Mock warning",
      description: "This notice came from the mock rworker",
    });

    const permissionEvent = events.find(
      (event): event is Extract<ProviderEvent, { type: "session.permission" }> =>
        event.type === "session.permission" && event.sessionId === "s1",
    );
    assert.ok(permissionEvent);
    assert.equal(permissionEvent.request.id, "permission-turn-1");
    assert.equal(permissionEvent.request.name, "shell");
    assert.equal(permissionEvent.request.kind, "tool");
    assert.equal(permissionEvent.request.mcp?.server, "mock-mcp");
    assert.equal(permissionEvent.request.mcp?.tool, "shell");
    assert.deepEqual(permissionEvent.request.input, { command: "ls" });
    assert.equal(permissionEvent.request.detail?.type, "shell");
    assert.deepEqual(
      permissionEvent.request.actions?.map((action) => [action.id, action.behavior, action.variant]),
      [
        ["allow", "allow", "primary"],
        ["deny", "deny", "danger"],
      ],
    );
    assert.deepEqual(permissionEvent.request.metadata, { mock: true });

    await context.connection.send({
      type: "session.permission",
      sessionId: "s1",
      permissionId: "permission-turn-1",
      response: {
        behavior: "allow",
        selectedActionId: "allow",
        updatedInput: { command: "ls -la" },
      },
    });
    await context.harness.waitForEvent(
      (event) =>
        event.type === "session.permission_resolved" &&
        event.sessionId === "s1" &&
        event.permissionId === "permission-turn-1",
      "permission resolved allow",
    );
    const afterAllowFrames = await loggedFrames(context.logPath);
    const allowFrame = afterAllowFrames.find(
      (frame) => frame.type === "approval.resolve" && frame.permissionId === "permission-turn-1",
    );
    assert.ok(allowFrame);
    assert.equal(allowFrame?.decision, "allow");
    assert.equal(allowFrame?.selectedActionId, "allow");
    assert.deepEqual(allowFrame?.updatedInput, { command: "ls -la" });
    assert.equal(allowFrame?.message, undefined);
    assert.equal(allowFrame?.interrupt, false);

    await context.connection.send({
      type: "session.permission",
      sessionId: "s1",
      permissionId: "permission-turn-1",
      response: {
        behavior: "deny",
        selectedActionId: "deny",
        message: "Not allowed",
        interrupt: true,
      },
    });
    await waitFor(
      () =>
        context.harness.events.filter(
          (event) => event.type === "session.permission_resolved",
        ).length >= 2,
      "second permission resolved",
    );
    const afterDenyFrames = await loggedFrames(context.logPath);
    const denyFrame = afterDenyFrames.find(
      (frame) => frame.type === "approval.resolve" && frame.interrupt === true,
    );
    assert.ok(denyFrame);
    assert.equal(denyFrame?.decision, "deny");
    assert.equal(denyFrame?.selectedActionId, "deny");
    assert.equal(denyFrame?.message, "Not allowed");
    assert.equal(denyFrame?.interrupt, true);

    assertValidProviderEvents(context.harness.events);
  } finally {
    await context.cleanup();
  }
});

test("steer, commands, interrupt, can_stop_runtime, request.cancel, and unsupported requests", async () => {
  const context = await connectMock({
    env: { MOCK_CAN_STOP: "false", MOCK_SEND_SPURIOUS_COMPLETED: "1" },
  });
  try {
    assert.ok(context.connection.capabilities.includes("prompt.steer"));
    assert.ok(context.connection.capabilities.includes("session.can_stop_runtime"));
    await openSession(context, "s1");

    await context.connection.send({
      type: "session.prompt",
      sessionId: "s1",
      prompt: {
        clientMessageId: "steer-1",
        delivery: "steer",
        input: {
          type: "message",
          content: [
            { type: "text", text: "Change course" },
            { type: "image", data: "aGVsbG8=", mimeType: "image/png" },
          ],
        },
      },
    });
    const steerResult = await context.harness.waitForEvent(
      (event) =>
        event.type === "session.prompt_result" && event.clientMessageId === "steer-1",
      "steer result",
    );
    assert.equal(steerResult.type, "session.prompt_result");
    if (steerResult.type !== "session.prompt_result") throw new Error("unreachable");
    assert.deepEqual(steerResult.result, { type: "steer", turnId: "turn-1" });
    const steerFrames = await loggedFrames(context.logPath);
    const steerFrame = steerFrames.find(
      (frame) => frame.type === "session.steer" && frame.clientMessageId === "steer-1",
    );
    assert.ok(steerFrame);
    assert.equal(steerFrame?.sessionId, "s1");
    assert.deepEqual(steerFrame?.content, [
      { type: "text", text: "Change course" },
      { type: "image", data: "aGVsbG8=", mimeType: "image/png" },
    ]);
    assert.equal(
      steerFrames.some(
        (frame) =>
          frame.type === "session.prompt" && frame.clientMessageId === "steer-1",
      ),
      false,
    );

    await context.connection.send({
      type: "session.prompt",
      sessionId: "s1",
      prompt: {
        clientMessageId: "steer-command",
        delivery: "steer",
        input: { type: "command", name: "review", arguments: "src/" },
      },
    });
    const steerCommandFailure = await context.harness.waitForEvent(
      (event) =>
        event.type === "session.prompt_result" &&
        event.clientMessageId === "steer-command",
      "steer command failure",
    );
    assert.equal(steerCommandFailure.type, "session.prompt_result");
    if (steerCommandFailure.type !== "session.prompt_result") throw new Error("unreachable");
    assert.equal(steerCommandFailure.result.type, "failed");
    if (steerCommandFailure.result.type !== "failed") throw new Error("unreachable");
    assert.match(steerCommandFailure.result.error.message, /Steering only supports message/);

    await context.connection.send({
      type: "session.prompt",
      sessionId: "s1",
      prompt: {
        clientMessageId: "cmd-1",
        delivery: "auto",
        input: { type: "command", name: "review", arguments: "src/" },
      },
    });
    const commandResult = await context.harness.waitForEvent(
      (event) =>
        event.type === "session.prompt_result" && event.clientMessageId === "cmd-1",
      "command result",
    );
    assert.equal(commandResult.type, "session.prompt_result");
    if (commandResult.type !== "session.prompt_result") throw new Error("unreachable");
    assert.equal(commandResult.result.type, "turn");
    const commandFrames = await loggedFrames(context.logPath);
    const commandFrame = commandFrames.find(
      (frame) => frame.type === "session.prompt" && frame.clientMessageId === "cmd-1",
    );
    assert.ok(commandFrame);
    assert.deepEqual(commandFrame?.input, {
      type: "command",
      name: "review",
      arguments: "src/",
    });
    assert.equal(commandFrame?.clearPendingPermissions, false);

    await context.connection.send({
      type: "session.prompt",
      sessionId: "s1",
      prompt: {
        clientMessageId: "cmd-unknown",
        delivery: "auto",
        input: { type: "command", name: "does-not-exist", arguments: "" },
      },
    });
    const unknownCommand = await context.harness.waitForEvent(
      (event) =>
        event.type === "session.prompt_result" &&
        event.clientMessageId === "cmd-unknown",
      "unknown command result",
    );
    assert.equal(unknownCommand.type, "session.prompt_result");
    if (unknownCommand.type !== "session.prompt_result") throw new Error("unreachable");
    assert.equal(unknownCommand.result.type, "failed");
    if (unknownCommand.result.type !== "failed") throw new Error("unreachable");
    assert.equal(unknownCommand.result.error.code, "unknown_command");

    const promptFrameCountBeforeOutputSchema = (
      await loggedFrames(context.logPath)
    ).filter((frame) => frame.type === "session.prompt").length;
    await context.connection.send({
      type: "session.prompt",
      sessionId: "s1",
      prompt: {
        clientMessageId: "schema-1",
        delivery: "auto",
        input: { type: "message", content: [{ type: "text", text: "schema" }] },
        outputSchema: { type: "object" },
      },
    });
    const schemaFailure = await context.harness.waitForEvent(
      (event) =>
        event.type === "session.prompt_result" && event.clientMessageId === "schema-1",
      "outputSchema failure",
    );
    assert.equal(schemaFailure.type, "session.prompt_result");
    if (schemaFailure.type !== "session.prompt_result") throw new Error("unreachable");
    assert.equal(schemaFailure.result.type, "failed");
    if (schemaFailure.result.type !== "failed") throw new Error("unreachable");
    assert.equal(schemaFailure.result.error.code, "unsupported_capability");
    assert.equal(
      (await loggedFrames(context.logPath)).filter((frame) => frame.type === "session.prompt")
        .length,
      promptFrameCountBeforeOutputSchema,
    );

    await context.connection.send({
      type: "session.interrupt",
      requestId: "cancel-1",
      sessionId: "s1",
    });
    await context.harness.waitForEvent(
      (event) => event.type === "request.completed" && event.requestId === "cancel-1",
      "interrupt completed",
    );
    const cancelled = await context.harness.waitForEvent(
      (event) =>
        event.type === "session.turn" &&
        event.sessionId === "s1" &&
        event.state === "canceled",
      "canceled turn",
    );
    assert.equal(cancelled.type, "session.turn");
    if (cancelled.type !== "session.turn") throw new Error("unreachable");
    assert.ok(cancelled.turnId.startsWith("turn-"));
    const cancelFrame = (await loggedFrames(context.logPath)).find(
      (frame) => frame.type === "session.cancel" && frame.requestId === "cancel-1",
    );
    assert.ok(cancelFrame);
    assert.equal(cancelFrame?.sessionId, "s1");

    await context.connection.send({
      type: "session.can_stop_runtime",
      requestId: "canstop-1",
      sessionId: "s1",
    });
    const canStop = await context.harness.waitForEvent(
      (event) =>
        event.type === "session.can_stop_runtime" && event.requestId === "canstop-1",
      "can_stop_runtime event",
    );
    assert.equal(canStop.type, "session.can_stop_runtime");
    if (canStop.type !== "session.can_stop_runtime") throw new Error("unreachable");
    assert.equal(canStop.sessionId, "s1");
    assert.equal(canStop.canStop, false);
    await sleep(60);
    assert.equal(
      context.harness.events.some(
        (event) => event.type === "request.completed" && event.requestId === "canstop-1",
      ),
      false,
    );
    const canStopFrame = (await loggedFrames(context.logPath)).find(
      (frame) =>
        frame.type === "session.can_stop_runtime" && frame.requestId === "canstop-1",
    );
    assert.ok(canStopFrame);

    await context.connection.send({
      type: "session.configure",
      requestId: "cfg-held",
      sessionId: "s1",
      changes: {
        providerOptions: {
          models: [{ id: "byr/cancel-overlay", label: "Cancelled Overlay" }],
          __hold: true,
        },
      },
    });
    await waitFor(
      async () =>
        (await loggedFrames(context.logPath)).some(
          (frame) => frame.type === "session.configure" && frame.requestId === "cfg-held",
        ),
      "held configure frame",
    );
    await context.connection.send({
      type: "request.cancel",
      requestId: "cfg-held",
    });
    await waitFor(
      async () =>
        (await loggedFrames(context.logPath)).some(
          (frame) => frame.type === "request.cancel" && frame.requestId === "cfg-held",
        ),
      "request.cancel frame",
    );
    await sleep(40);
    assert.equal(
      context.harness.events.some(
        (event) =>
          event.type === "request.completed" && event.requestId === "cfg-held",
      ),
      false,
    );
    assert.equal(
      context.harness.events.some(
        (event) => event.type === "request.failed" && event.requestId === "cfg-held",
      ),
      false,
    );
    await context.connection.send({
      type: "session.configure",
      requestId: "cfg-after-cancel",
      sessionId: "s1",
      changes: { model: "byr/kimi-k3.1-pro" },
    });
    await context.harness.waitForEvent(
      (event) =>
        event.type === "request.completed" && event.requestId === "cfg-after-cancel",
      "configure after cancel completed",
    );
    const configAfterCancel = context.harness.events
      .filter(
        (event): event is Extract<ProviderEvent, { type: "session.config" }> =>
          event.type === "session.config" && event.sessionId === "s1",
      )
      .at(-1);
    assert.ok(configAfterCancel);
    const idsAfterCancel = configAfterCancel.config.models.map((model) => model.id);
    assert.ok(idsAfterCancel.includes("byr/kimi-k3.1-pro"));
    assert.equal(idsAfterCancel.includes("byr/cancel-overlay"), false);

    for (const [type, requestId] of [
      ["session.revert", "revert-1"],
      ["session.archive", "archive-1"],
      ["session.unarchive", "unarchive-1"],
    ] as const) {
      await context.connection.send({
        type,
        requestId,
        sessionId: "s1",
        ...(type === "session.revert"
          ? { token: "tok-1", scope: "conversation" as const }
          : { persistence: { version: 1, data: { sessionId: "s1" } } }),
      } as never);
      const failure = await context.harness.waitForEvent(
        (event) => event.type === "request.failed" && event.requestId === requestId,
        `${type} unsupported request.failed`,
      );
      assert.equal(failure.type, "request.failed");
      if (failure.type !== "request.failed") throw new Error("unreachable");
      assert.equal(failure.error.code, "unsupported_capability");
    }
    const framesAtEnd = await loggedFrames(context.logPath);
    assert.equal(framesAtEnd.some((frame) => frame.type === "session.revert"), false);
    assert.equal(framesAtEnd.some((frame) => frame.type === "session.archive"), false);
    assert.equal(framesAtEnd.some((frame) => frame.type === "session.unarchive"), false);
    assertValidProviderEvents(context.harness.events);
  } finally {
    await context.cleanup();
  }
});

test("session.close forwards close and completes the request", async () => {
  const context = await connectMock();
  try {
    await openSession(context, "s1");
    await context.connection.send({
      type: "session.close",
      requestId: "close-1",
      sessionId: "s1",
    });
    await context.harness.waitForEvent(
      (event) => event.type === "session.closed" && event.sessionId === "s1",
      "session.closed",
    );
    await context.harness.waitForEvent(
      (event) => event.type === "request.completed" && event.requestId === "close-1",
      "close request.completed",
    );
    const closeFrame = (await loggedFrames(context.logPath)).find(
      (frame) => frame.type === "session.close" && frame.requestId === "close-1",
    );
    assert.ok(closeFrame);
    assert.equal(closeFrame?.sessionId, "s1");

    // Closing again after a crash should not broadcast runtime_failed for the closed session.
    await context.connection.send({
      type: "session.open",
      requestId: "open-s2",
      sessionId: "s2",
      config: {
        cwd: "/repo",
        env: {},
        mcpServers: {},
        settings: {},
        persist: false,
      },
      history: "skip",
    });
    await context.harness.waitForEvent(
      (event) => event.type === "session.ready" && event.sessionId === "s2",
      "session.ready s2",
    );
    await context.connection.send({ type: "session.close", requestId: "close-2", sessionId: "s2" });
    await context.harness.waitForEvent(
      (event) => event.type === "session.closed" && event.sessionId === "s2",
      "session.closed s2",
    );
    assertValidProviderEvents(context.harness.events);
  } finally {
    await context.cleanup();
  }
});

test("capabilities gate session.metrics events and session.opened capability list", async () => {
  const offered = ["prompt.message", "prompt.steer", "session.persistence"] as const;
  const context = await connectMock({ capabilities: offered });
  try {
    assert.deepEqual(
      [...context.connection.capabilities].sort(),
      [...offered].sort(),
    );
    const initializeFrame = (await loggedFrames(context.logPath)).find(
      (frame) => frame.type === "initialize",
    );
    assert.ok(initializeFrame);
    assert.deepEqual(
      [...asArray(initializeFrame?.capabilities)].sort(),
      [...offered].sort(),
    );

    await openSession(context, "s1");
    const opened = context.harness.events.find(
      (event) => event.type === "session.opened" && event.sessionId === "s1",
    );
    assert.ok(opened);
    if (opened.type !== "session.opened") throw new Error("unreachable");
    assert.deepEqual([...opened.capabilities].sort(), [...offered].sort());

    await context.connection.send({
      type: "session.prompt",
      sessionId: "s1",
      prompt: {
        clientMessageId: "client-gated",
        delivery: "auto",
        input: { type: "message", content: [{ type: "text", text: "hi" }] },
      },
    });
    await context.harness.waitForEvent(
      (event) =>
        event.type === "session.prompt_result" &&
        event.clientMessageId === "client-gated",
      "prompt result gated",
    );
    await context.harness.waitForEvent(
      (event) => event.type === "session.usage" && event.sessionId === "s1",
      "usage gated",
    );
    await sleep(30);
    assert.equal(
      context.harness.events.some((event) => event.type === "session.metrics"),
      false,
    );
    assertValidProviderEvents(context.harness.events);
  } finally {
    await context.cleanup();
  }
});

test("session.open does not overwrite local config models with stale providerOptions.models", async () => {
  const configDir = await fs.mkdtemp(path.join(os.tmpdir(), "rworker-plugin-local-cfg-"));
  const configPath = path.join(configDir, "config.json");
  await fs.writeFile(
    configPath,
    JSON.stringify({
      options: {
        models: [
          {
            id: "byr/deepseek-v4.1-flash-coder",
            label: "DeepSeek V4.1 Flash Coder",
            contextWindowMaxTokens: 1000000,
          },
        ],
      },
    }),
    "utf8",
  );
  const context = await connectMock({
    env: { RWORKER_CONFIG: configPath },
  });
  try {
    await context.connection.send({
      type: "session.open",
      requestId: "open-local-cfg",
      sessionId: "s-local",
      history: "skip",
      config: {
        cwd: "/repo",
        env: {},
        mcpServers: {},
        settings: {},
        persist: false,
        providerOptions: {
          models: [
            {
              id: "byr/deepseek-v4.1-flash-coder",
              label: "Stale Paseo Copy",
              contextWindowMaxTokens: 128000,
            },
            {
              id: "byr/custom-only",
              label: "Custom Only",
              contextWindowMaxTokens: 512000,
            },
          ],
        },
      },
    });
    await context.harness.waitForEvent(
      (event) => event.type === "session.ready" && event.sessionId === "s-local",
      "session.ready local config",
    );
    const configEvent = context.harness.events.find(
      (event): event is Extract<ProviderEvent, { type: "session.config" }> =>
        event.type === "session.config" && event.sessionId === "s-local",
    );
    assert.ok(configEvent);
    const coder = configEvent.config.models.find(
      (model) => model.id === "byr/deepseek-v4.1-flash-coder",
    );
    assert.equal(coder?.contextWindowMaxTokens, 1000000);
    assert.equal(coder?.label, "DeepSeek V4.1 Flash Coder");
    const customOnly = configEvent.config.models.find(
      (model) => model.id === "byr/custom-only",
    );
    assert.equal(customOnly?.contextWindowMaxTokens, 512000);
    assertValidProviderEvents(context.harness.events);
  } finally {
    await context.cleanup();
    await fs.rm(configDir, { recursive: true, force: true });
  }
});
