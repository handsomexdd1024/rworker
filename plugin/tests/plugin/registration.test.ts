import assert from "node:assert/strict";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import type { PluginServerContext } from "@getpaseo/plugin/server";
import type {
  ProviderRegistration,
  ProviderStatus,
} from "@getpaseo/plugin/server/provider";
import contribution, { contribute } from "../../index.server.js";
import {
  buildApprovalResolveFrame,
  mapIpcOutbound,
} from "../../server/mapping.js";
import {
  createRworkerProvider,
  type RworkerProviderOptions,
} from "../../server/provider.js";
import {
  ALL_PROVIDER_CAPABILITIES,
  assertValidProviderEvents,
  collectEvents,
  loggedFrames,
  makeLaunch,
  sleep,
  spawnCount,
  waitFor,
} from "../helpers.js";

test("registration exposes rworker metadata and rejects unknown protocol versions", async () => {
  const provider = createRworkerProvider();
  assert.equal(provider.id, "rworker");
  assert.equal(provider.label, "rworker");
  assert.equal(provider.catalogRefresh, "on_demand");
  assert.deepEqual(provider.command, ["rworker", "serve", "--stdio"]);
  assert.ok(provider.description && provider.description.length > 0);
  assert.equal(typeof provider.connect, "function");
  assert.equal(typeof provider.status, "function");
  assert.equal(typeof provider.getCatalogCacheKey, "function");

  const dir = await fs.mkdtemp(path.join(os.tmpdir(), "rworker-plugin-reject-"));
  const logPath = path.join(dir, "mock.log");
  try {
    await assert.rejects(
      provider.connect({
        launch: makeLaunch(logPath),
        versions: [2],
        capabilities: [...ALL_PROVIDER_CAPABILITIES],
      }),
      /protocol version 1/,
    );
    await sleep(30);
    assert.equal(await spawnCount(logPath), 0);
  } finally {
    await fs.rm(dir, { recursive: true, force: true });
  }
});

test("catalog cache key is deterministic, scoped, and never contains raw secrets", async () => {
  const provider = createRworkerProvider();
  const getCatalogCacheKey = provider.getCatalogCacheKey;
  assert.ok(getCatalogCacheKey);
  const secret = "sk-cache-secret-value-123456";
  const launch = {
    command: "/opt/rworker/bin/rworker",
    args: ["serve", "--stdio"],
    env: { PATH: "/usr/bin", BILI_PROXY_API_KEY: secret },
  };
  const globalKey = await getCatalogCacheKey({ scope: "global", launch });
  const workspaceKey = await getCatalogCacheKey({
    scope: "workspace",
    cwd: "/repo/a",
    launch,
  });
  const otherWorkspaceKey = await getCatalogCacheKey({
    scope: "workspace",
    cwd: "/repo/b",
    launch,
  });
  const differentEnvKey = await getCatalogCacheKey({
    scope: "global",
    launch: { ...launch, env: { ...launch.env, EXTRA: "1" } },
  });
  const differentCommandKey = await getCatalogCacheKey({
    scope: "global",
    launch: { ...launch, command: "/usr/local/bin/rworker" },
  });

  for (const key of [
    globalKey,
    workspaceKey,
    otherWorkspaceKey,
    differentEnvKey,
    differentCommandKey,
  ]) {
    assert.ok(key !== undefined);
    assert.match(key, /^rworker-direct:v1:[0-9a-f]{32}$/);
    assert.equal(key.includes(secret), false);
  }
  const repeated = await getCatalogCacheKey({ scope: "global", launch });
  assert.equal(repeated, globalKey);
  assert.notEqual(globalKey, workspaceKey);
  assert.notEqual(workspaceKey, otherWorkspaceKey);
  assert.notEqual(globalKey, differentEnvKey);
  assert.notEqual(globalKey, differentCommandKey);

  // Editing rworker's XDG config file invalidates the catalog cache key.
  const cfgDir = await fs.mkdtemp(path.join(os.tmpdir(), "rworker-plugin-cfg-"));
  try {
    const cfgPath = path.join(cfgDir, "rworker", "config.json");
    const xdgLaunch = {
      ...launch,
      env: { ...launch.env, XDG_CONFIG_HOME: cfgDir },
    };
    const keyMissing = await getCatalogCacheKey({ scope: "global", launch: xdgLaunch });
    await fs.mkdir(path.dirname(cfgPath), { recursive: true });
    await fs.writeFile(
      cfgPath,
      JSON.stringify({ options: { models: [{ id: "m1", label: "M1" }], apiKey: secret } }),
    );
    const keyV1 = await getCatalogCacheKey({ scope: "global", launch: xdgLaunch });
    await fs.writeFile(
      cfgPath,
      JSON.stringify({ options: { models: [{ id: "m2", label: "M2" }] } }),
    );
    const keyV2 = await getCatalogCacheKey({ scope: "global", launch: xdgLaunch });
    assert.ok(keyMissing && keyV1 && keyV2);
    assert.equal(keyV1.includes(secret), false);
    assert.notEqual(keyMissing, keyV1);
    assert.notEqual(keyV1, keyV2);
  } finally {
    await fs.rm(cfgDir, { recursive: true, force: true });
  }
});

test("status probes the catalog CLI with the effective launch and sanitizes failures", async () => {
  interface ExecCall {
    command: string;
    args: readonly string[];
    env: Record<string, string>;
  }
  const calls: ExecCall[] = [];
  let response: () => Promise<{ stdout: string; stderr: string }>;
  const run = (async (
    command: string,
    args: readonly string[],
    options?: { env?: Record<string, string> },
  ) => {
    calls.push({ command, args, env: options?.env ?? {} });
    return response();
  }) as unknown as NonNullable<RworkerProviderOptions["execCommand"]>;
  const provider = createRworkerProvider({ execCommand: run });
  const status = provider.status;
  assert.ok(status);

  response = async () => ({
    stdout: JSON.stringify({
      models: [{ id: "byr/deepseek-v4.1-flash-coder", label: "Default" }],
    }),
    stderr: "",
  });
  assert.deepEqual((await status({})) satisfies ProviderStatus, {
    available: true,
  });
  assert.equal(calls.length, 1);
  assert.equal(calls[0].command, "rworker");
  assert.deepEqual(calls[0].args, ["catalog"]);
  assert.equal(typeof calls[0].env.PATH, "string");

  const launch = {
    command: "/custom/rworker",
    args: ["serve", "--stdio"],
    env: { CUSTOM_FLAG: "1", BILI_PROXY_API_KEY: "sk-status-secret-123" },
  };
  response = async () => ({ stdout: '{"models":[]}', stderr: "" });
  assert.deepEqual(await status({ launch }), { available: true });
  assert.equal(calls[1].command, "/custom/rworker");
  assert.deepEqual(calls[1].args, ["catalog"]);
  assert.deepEqual(calls[1].env, launch.env);

  // `--config` from launch.args is forwarded to `rworker catalog`.
  const launchWithConfig = {
    ...launch,
    args: ["serve", "--stdio", "--config", "/tmp/custom-rworker.json"],
  };
  assert.deepEqual(await status({ launch: launchWithConfig }), { available: true });
  assert.deepEqual(calls[2].args, ["catalog", "--config", "/tmp/custom-rworker.json"]);

  response = async () => ({ stdout: "not json", stderr: "" });
  let result = await status({ launch });
  assert.equal(result.available, false);
  assert.match(result.diagnostic, /invalid JSON/);

  response = async () => ({ stdout: "{}", stderr: "" });
  result = await status({ launch });
  assert.equal(result.available, false);
  assert.match(result.diagnostic, /models array/);

  response = async () => ({ stdout: "   ", stderr: "" });
  result = await status({ launch });
  assert.equal(result.available, false);
  assert.match(result.diagnostic, /empty output/);

  response = async () => {
    throw new Error(
      "exec failed for BILI_PROXY_API_KEY=sk-status-secret-123 (token sk-leaked-abcdef12)",
    );
  };
  result = await status({ launch });
  assert.equal(result.available, false);
  assert.match(result.diagnostic, /rworker catalog check failed/);
  assert.equal(result.diagnostic.includes("sk-status-secret-123"), false);
  assert.equal(result.diagnostic.includes("sk-leaked-abcdef12"), false);
  assert.match(result.diagnostic, /\[redacted\]/);
});

test("contribute registers the provider and cleanup closes tracked connections", async () => {
  const registered: ProviderRegistration[] = [];
  const server = {
    registerProvider(provider: ProviderRegistration) {
      registered.push(provider);
    },
  } as unknown as PluginServerContext;
  const cleanup = contribution(server);
  assert.equal(typeof cleanup, "function");
  assert.equal(registered.length, 1);
  assert.equal(registered[0].id, "rworker");

  const dir = await fs.mkdtemp(path.join(os.tmpdir(), "rworker-plugin-contribute-"));
  const logPath = path.join(dir, "mock.log");
  try {
    const connection = await registered[0].connect({
      launch: makeLaunch(logPath),
      versions: [1],
      capabilities: [...ALL_PROVIDER_CAPABILITIES],
    });
    const harness = collectEvents(connection);
    try {
      await sleep(30);
      assert.equal(await spawnCount(logPath), 1);
      await cleanup();
      const frames = await loggedFrames(logPath);
      await waitFor(
        async () =>
          (await loggedFrames(logPath)).some((frame) => frame.type === "shutdown"),
        "shutdown frame after cleanup",
      );
      assert.ok(frames.length > 0);
      assertValidProviderEvents(harness.events);
      assert.equal(
        harness.events.some((event) => event.type === "session.runtime_failed"),
        false,
      );
    } finally {
      harness.unsubscribe();
      await connection.close().catch(() => {});
    }
  } finally {
    await fs.rm(dir, { recursive: true, force: true });
  }

  // Direct contribute export has the same registration behavior.
  const second: ProviderRegistration[] = [];
  const secondServer = {
    registerProvider(provider: ProviderRegistration) {
      second.push(provider);
    },
  } as unknown as PluginServerContext;
  const secondCleanup = contribute(secondServer);
  assert.equal(second.length, 1);
  await secondCleanup();
});

test("mapping passes Paseo schema validation for todo timeline, question card, and plan approval", () => {
  const ctx = { capabilities: [...ALL_PROVIDER_CAPABILITIES] };

  const todoEvent = mapIpcOutbound(
    {
      type: "event",
      sessionId: "s-plan",
      payload: {
        kind: "timeline.item",
        item: {
          type: "todo",
          id: "rworker-plan",
          items: [
            { id: "step-1", text: "Inspect repo", completed: true, status: "completed" },
            {
              id: "step-2",
              text: "Implement feature",
              completed: false,
              status: "in_progress",
              activeForm: "Implementing feature",
            },
          ],
        },
      },
    },
    ctx,
  );
  assert.ok(todoEvent);
  assertValidProviderEvents([todoEvent]);

  const questionEvent = mapIpcOutbound(
    {
      type: "event",
      sessionId: "s-plan",
      payload: {
        kind: "approval.request",
        request: {
          id: "perm-q1",
          name: "ask_user",
          kind: "question",
          title: "Pick target",
          input: {
            questions: [
              {
                id: "q1",
                header: "Target",
                question: "Which target?",
                options: [{ label: "A", description: "First" }, { label: "B" }],
                multiSelect: false,
                allowOther: true,
                allowEmpty: false,
              },
            ],
          },
        },
      },
    },
    ctx,
  );
  assert.ok(questionEvent);
  assertValidProviderEvents([questionEvent]);

  const planEvent = mapIpcOutbound(
    {
      type: "event",
      sessionId: "s-plan",
      payload: {
        kind: "approval.request",
        request: {
          id: "perm-p1",
          name: "update_plan",
          kind: "plan",
          title: "Approve plan and start implementation?",
          detail: { type: "plan", text: "- [x] Step 1\n- [ ] Step 2" },
          actions: [
            {
              id: "implement_ask",
              label: "Implement (Ask)",
              behavior: "allow",
              variant: "primary",
              intent: "implement",
            },
            {
              id: "implement_auto",
              label: "Implement (Auto)",
              behavior: "allow",
              variant: "secondary",
              intent: "implement",
            },
            {
              id: "revise",
              label: "Keep planning",
              behavior: "deny",
              variant: "danger",
              intent: "dismiss",
            },
          ],
        },
      },
    },
    ctx,
  );
  assert.ok(planEvent);
  assertValidProviderEvents([planEvent]);

  const resolveFrame = buildApprovalResolveFrame({
    type: "session.permission",
    sessionId: "s-plan",
    permissionId: "perm-p1",
    response: {
      behavior: "allow",
      selectedActionId: "implement_auto",
      updatedInput: { answers: { Target: "A" } },
    },
  });
  assert.equal(resolveFrame.selectedActionId, "implement_auto");
  assert.deepEqual(resolveFrame.updatedInput, { answers: { Target: "A" } });
});
