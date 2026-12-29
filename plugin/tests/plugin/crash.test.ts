import assert from "node:assert/strict";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import type {
  ProviderEvent,
  ProviderPrompt,
} from "@getpaseo/plugin/server/provider";
import { createRworkerProvider } from "../../server/provider.js";
import {
  ALL_PROVIDER_CAPABILITIES,
  assertValidProviderEvents,
  connectMock,
  loggedFrames,
  makeLaunch,
  openSession,
  readLogEntries,
  sleep,
  spawnCount,
  waitFor,
} from "../helpers.js";

const SIMPLE_PROMPT: ProviderPrompt = {
  clientMessageId: "client-crash",
  delivery: "auto",
  input: { type: "message", content: [{ type: "text", text: "Trigger failure" }] },
};

function assertRuntimeFailureError(
  error: { message: string; code?: string; diagnostic?: string },
  snippet: RegExp,
): void {
  assert.equal(error.code, "runtime_failed");
  assert.match(error.message, /^rworker runtime failed:/);
  assert.match(error.diagnostic ?? "", snippet);
}

test("unexpected child exit rejects in-flight requests, broadcasts runtime_failed to all active sessions, and respawns on reopen", async () => {
  const context = await connectMock({ env: { MOCK_SCENARIO: "crash-on-configure" } });
  try {
    await openSession(context, "s1", "open-s1");
    await openSession(context, "s2", "open-s2");
    assert.equal(await spawnCount(context.logPath), 1);
    const initialEntries = await readLogEntries(context.logPath);
    const initialSpawns = initialEntries.filter((entry) => entry.kind === "mock_spawn");
    assert.equal(initialSpawns.length, 1);
    const firstPid = initialSpawns[0].pid;

    await context.connection.send({
      type: "session.configure",
      requestId: "cfg-crash",
      sessionId: "s1",
      changes: { model: "byr/kimi-k3.1-pro" },
    });
    const failed = await context.harness.waitForEvent(
      (event) => event.type === "request.failed" && event.requestId === "cfg-crash",
      "request.failed for in-flight configure",
    );
    assert.equal(failed.type, "request.failed");
    if (failed.type !== "request.failed") throw new Error("unreachable");
    assertRuntimeFailureError(failed.error, /EOF|exited unexpectedly/);

    const runtimeS1 = await context.harness.waitForEvent(
      (event) => event.type === "session.runtime_failed" && event.sessionId === "s1",
      "runtime_failed s1",
    );
    const runtimeS2 = await context.harness.waitForEvent(
      (event) => event.type === "session.runtime_failed" && event.sessionId === "s2",
      "runtime_failed s2",
    );
    assert.equal(runtimeS1.type, "session.runtime_failed");
    assert.equal(runtimeS2.type, "session.runtime_failed");
    if (runtimeS1.type !== "session.runtime_failed") throw new Error("unreachable");
    if (runtimeS2.type !== "session.runtime_failed") throw new Error("unreachable");
    assertRuntimeFailureError(runtimeS1.error, /EOF|exited unexpectedly/);
    assertRuntimeFailureError(runtimeS2.error, /EOF|exited unexpectedly/);

    // The crashed child must only ever fail the pending configure request; no request.completed
    // may be synthesized for it.
    assert.equal(
      context.harness.events.filter(
        (event) =>
          (event.type === "request.completed" || event.type === "request.failed") &&
          event.requestId === "cfg-crash",
      ).length,
      1,
    );
    assert.equal(
      context.harness.events.filter(
        (event) => event.type === "session.runtime_failed" && event.error.code === "runtime_failed",
      ).length,
      2,
    );

    // A new session.open cold-recovers by spawning a fresh child generation, which serves
    // multiple opened sessions multiplexed over the same new process.
    await openSession(context, "s1", "open-s1-reopen", { history: "skip" });
    await openSession(context, "s2", "open-s2-reopen", { history: "skip" });
    assert.equal(await spawnCount(context.logPath), 2);
    const entries = await readLogEntries(context.logPath);
    const spawns = entries.filter((entry) => entry.kind === "mock_spawn");
    assert.equal(spawns.length, 2);
    assert.notEqual(spawns[1].pid, firstPid);
    const frames = await loggedFrames(context.logPath);
    const initializeFrames = frames.filter((frame) => frame.type === "initialize");
    assert.equal(initializeFrames.length, 2);
    assert.equal(initializeFrames[0].protocolVersion, 1);
    assert.equal(initializeFrames[1].protocolVersion, 1);
    assert.equal(
      frames.some(
        (frame) => frame.type === "session.configure" && frame.requestId === "cfg-crash",
      ),
      true,
    );
    assert.equal(
      context.harness.events.filter((event) => event.type === "session.runtime_failed").length,
      2,
    );

    assertValidProviderEvents(context.harness.events);
  } finally {
    await context.cleanup();
  }
});

test("crash during a prompt emits failed prompt_result and runtime_failed without hanging sessions", async () => {
  const context = await connectMock({ env: { MOCK_SCENARIO: "crash-on-prompt" } });
  try {
    await openSession(context, "s1", "open-s1");
    await openSession(context, "s2", "open-s2");
    assert.equal(await spawnCount(context.logPath), 1);

    await context.connection.send({
      type: "session.prompt",
      sessionId: "s1",
      prompt: SIMPLE_PROMPT,
    });
    const failedPrompt = await context.harness.waitForEvent(
      (event) =>
        event.type === "session.prompt_result" &&
        event.clientMessageId === SIMPLE_PROMPT.clientMessageId,
      "prompt_result failed",
    );
    assert.equal(failedPrompt.type, "session.prompt_result");
    if (failedPrompt.type !== "session.prompt_result") throw new Error("unreachable");
    assert.equal(failedPrompt.sessionId, "s1");
    assert.equal(failedPrompt.result.type, "failed");
    if (failedPrompt.result.type !== "failed") throw new Error("unreachable");
    assertRuntimeFailureError(failedPrompt.result.error, /EOF|exited unexpectedly/);

    const runtimeS1 = await context.harness.waitForEvent(
      (event) => event.type === "session.runtime_failed" && event.sessionId === "s1",
      "runtime_failed s1",
    );
    const runtimeS2 = await context.harness.waitForEvent(
      (event) => event.type === "session.runtime_failed" && event.sessionId === "s2",
      "runtime_failed s2",
    );
    assert.equal(runtimeS1.type, "session.runtime_failed");
    assert.equal(runtimeS2.type, "session.runtime_failed");
    if (runtimeS1.type !== "session.runtime_failed") throw new Error("unreachable");
    if (runtimeS2.type !== "session.runtime_failed") throw new Error("unreachable");
    assertRuntimeFailureError(runtimeS1.error, /EOF|exited unexpectedly/);
    assertRuntimeFailureError(runtimeS2.error, /EOF|exited unexpectedly/);

    assert.equal(
      context.harness.events.some(
        (event) => event.type === "request.failed" && event.requestId === "client-crash",
      ),
      false,
    );

    await openSession(context, "s1", "open-s1-reopen", { history: "skip" });
    assert.equal(await spawnCount(context.logPath), 2);
    // The respawned child is multiplexing multiple sessions again.
    await openSession(context, "s2", "open-s2-reopen", { history: "skip" });
    assert.equal(await spawnCount(context.logPath), 2);

    assertValidProviderEvents(context.harness.events);
  } finally {
    await context.cleanup();
  }
});

test("stdio EOF is treated as runtime failure and the next request respawns the single child", async () => {
  const context = await connectMock({ env: { MOCK_SCENARIO: "eof-on-prompt" } });
  try {
    await openSession(context, "s1", "open-s1");
    assert.equal(await spawnCount(context.logPath), 1);

    await context.connection.send({
      type: "session.prompt",
      sessionId: "s1",
      prompt: SIMPLE_PROMPT,
    });
    const failedPrompt = await context.harness.waitForEvent(
      (event) =>
        event.type === "session.prompt_result" &&
        event.clientMessageId === SIMPLE_PROMPT.clientMessageId,
      "prompt_result failed after EOF",
    );
    assert.equal(failedPrompt.type, "session.prompt_result");
    if (failedPrompt.type !== "session.prompt_result") throw new Error("unreachable");
    assert.equal(failedPrompt.result.type, "failed");
    if (failedPrompt.result.type !== "failed") throw new Error("unreachable");
    assertRuntimeFailureError(failedPrompt.result.error, /EOF/);

    const runtimeFailed = await context.harness.waitForEvent(
      (event) => event.type === "session.runtime_failed" && event.sessionId === "s1",
      "runtime_failed after EOF",
    );
    assert.equal(runtimeFailed.type, "session.runtime_failed");
    if (runtimeFailed.type !== "session.runtime_failed") throw new Error("unreachable");
    assertRuntimeFailureError(runtimeFailed.error, /EOF/);
    assert.equal(
      context.harness.events.filter((event) => event.type === "session.runtime_failed").length,
      1,
    );

    await context.connection.send({
      type: "catalog",
      requestId: "cat-after-eof",
      cwd: "/repo",
    });
    const catalog = await context.harness.waitForEvent(
      (event) => event.type === "catalog" && event.requestId === "cat-after-eof",
      "catalog after respawn",
    );
    assert.equal(catalog.type, "catalog");
    if (catalog.type !== "catalog") throw new Error("unreachable");
    assert.ok(catalog.catalog.models.some((model) => model.id === "byr/deepseek-v4.1-flash-coder"));
    assert.equal(await spawnCount(context.logPath), 2);

    // Subsequent requests reuse the respawned resident child.
    await context.connection.send({
      type: "catalog",
      requestId: "cat-after-eof-2",
      cwd: "/repo",
    });
    await context.harness.waitForEvent(
      (event) => event.type === "catalog" && event.requestId === "cat-after-eof-2",
      "second catalog after respawn",
    );
    assert.equal(await spawnCount(context.logPath), 2);

    const initializeFrames = (await loggedFrames(context.logPath)).filter(
      (frame) => frame.type === "initialize",
    );
    assert.equal(initializeFrames.length, 2);

    assertValidProviderEvents(context.harness.events);
  } finally {
    await context.cleanup();
  }
});

test("crash during catalog requests rejects every pending request and broadcasts runtime_failed", async () => {
  const context = await connectMock({ env: { MOCK_SCENARIO: "crash-on-catalog" } });
  try {
    await openSession(context, "s1", "open-s1");
    assert.equal(await spawnCount(context.logPath), 1);

    await Promise.all([
      context.connection.send({ type: "catalog", requestId: "cat-crash-1", cwd: "/repo" }),
      context.connection.send({ type: "catalog", requestId: "cat-crash-2", cwd: "/repo" }),
    ]);
    for (const requestId of ["cat-crash-1", "cat-crash-2"]) {
      const failed = await context.harness.waitForEvent(
        (event) => event.type === "request.failed" && event.requestId === requestId,
        `request.failed ${requestId}`,
      );
      assert.equal(failed.type, "request.failed");
      if (failed.type !== "request.failed") throw new Error("unreachable");
      assertRuntimeFailureError(failed.error, /EOF|exited unexpectedly/);
    }
    const runtimeFailed = await context.harness.waitForEvent(
      (event) => event.type === "session.runtime_failed" && event.sessionId === "s1",
      "runtime_failed after catalog crash",
    );
    assert.equal(runtimeFailed.type, "session.runtime_failed");
    if (runtimeFailed.type !== "session.runtime_failed") throw new Error("unreachable");
    assertRuntimeFailureError(runtimeFailed.error, /EOF|exited unexpectedly/);
    assert.equal(
      context.harness.events.filter(
        (event) => event.type === "request.failed" && event.error.code === "runtime_failed",
      ).length,
      2,
    );

    await openSession(context, "s2", "open-s2-reopen", { history: "skip" });
    assert.equal(await spawnCount(context.logPath), 2);
    await openSession(context, "s3", "open-s3", { history: "skip" });
    assert.equal(await spawnCount(context.logPath), 2);

    assertValidProviderEvents(context.harness.events);
  } finally {
    await context.cleanup();
  }
});

test("connect rejects when rworker cannot be spawned or negotiates the wrong protocol version", async () => {
  const provider = createRworkerProvider();
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), "rworker-plugin-connect-fail-"));
  const logPath = path.join(dir, "mock.log");
  try {
    await assert.rejects(
      provider.connect({
        launch: {
          command: "/definitely/not/a/real/rworker-binary-xyz",
          args: [],
          env: {},
        },
        versions: [1],
        capabilities: [...ALL_PROVIDER_CAPABILITIES],
      }),
      /rworker|ENOENT|spawn/i,
    );

    await assert.rejects(
      provider.connect({
        launch: makeLaunch(logPath, { MOCK_SCENARIO: "bad-protocol" }),
        versions: [1],
        capabilities: [...ALL_PROVIDER_CAPABILITIES],
      }),
      /unsupported protocol version 2/,
    );
    await waitFor(() => spawnCount(logPath).then((count) => count === 1), "bad protocol spawn");
    const frames = await loggedFrames(logPath);
    const initialize = frames.find((frame) => frame.type === "initialize");
    assert.ok(initialize);
    assert.equal(initialize.protocolVersion, 1);
    await sleep(50);
    assert.equal(await spawnCount(logPath), 1);
  } finally {
    await fs.rm(dir, { recursive: true, force: true });
  }
});
