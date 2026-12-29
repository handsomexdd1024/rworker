import assert from "node:assert/strict";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import type { JsonValue } from "@getpaseo/protocol/agent-types";
import {
  parseProviderEvent,
  type ProviderConnection,
  type ProviderEvent,
  type ProviderLaunch,
} from "@getpaseo/plugin/server/provider";
import { createRworkerProvider } from "../server/provider.js";

export const MOCK_SCRIPT_PATH = fileURLToPath(
  new URL("./fixtures/mock-rworker.mjs", import.meta.url),
);

export const ALL_PROVIDER_CAPABILITIES = [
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
] as const;

export function isRecord(value: unknown): value is Record<string, JsonValue> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function asRecord(value: unknown): Record<string, JsonValue> {
  assert.ok(isRecord(value), `expected object, got ${String(value)}`);
  return value;
}

export function asArray(value: unknown): JsonValue[] {
  assert.ok(Array.isArray(value), `expected array, got ${String(value)}`);
  return value as JsonValue[];
}

export function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export function makeLaunch(
  logPath: string,
  extraEnv: Record<string, string> = {},
): ProviderLaunch {
  const env: Record<string, string> = {};
  for (const [key, value] of Object.entries(process.env)) {
    if (value !== undefined) {
      env[key] = value;
    }
  }
  env.MOCK_LOG_PATH = logPath;
  Object.assign(env, extraEnv);
  return {
    command: process.execPath,
    args: [MOCK_SCRIPT_PATH],
    env,
  };
}

export interface LoggedFrame {
  kind: "frame";
  pid: number;
  frame: Record<string, JsonValue>;
}

export interface LoggedSpawn {
  kind: "mock_spawn";
  pid: number;
}

export type LoggedEntry = LoggedFrame | LoggedSpawn;

export async function readLogEntries(logPath: string): Promise<LoggedEntry[]> {
  let text: string;
  try {
    text = await fs.readFile(logPath, "utf8");
  } catch {
    return [];
  }
  const entries: LoggedEntry[] = [];
  for (const line of text.split("\n")) {
    if (!line.trim()) continue;
    entries.push(JSON.parse(line) as LoggedEntry);
  }
  return entries;
}

export async function loggedFrames(logPath: string): Promise<Record<string, JsonValue>[]> {
  const entries = await readLogEntries(logPath);
  return entries.filter((entry): entry is LoggedFrame => entry.kind === "frame").map((entry) => entry.frame);
}

export async function spawnCount(logPath: string): Promise<number> {
  const entries = await readLogEntries(logPath);
  return entries.filter((entry) => entry.kind === "mock_spawn").length;
}

export async function waitFor(
  predicate: () => boolean | Promise<boolean>,
  message: string,
  timeoutMs = 4000,
): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  for (;;) {
    if (await predicate()) {
      return;
    }
    if (Date.now() >= deadline) {
      throw new Error(`Timed out waiting for ${message}`);
    }
    await sleep(10);
  }
}

export interface EventHarness {
  events: ProviderEvent[];
  unsubscribe: () => void;
  waitForEvent: (
    predicate: (event: ProviderEvent) => boolean,
    description: string,
    timeoutMs?: number,
  ) => Promise<ProviderEvent>;
}

export function collectEvents(connection: ProviderConnection): EventHarness {
  const events: ProviderEvent[] = [];
  const waiters = new Set<{
    predicate: (event: ProviderEvent) => boolean;
    resolve: (event: ProviderEvent) => void;
  }>();
  const unsubscribe = connection.onEvent((event) => {
    events.push(event);
    for (const waiter of [...waiters]) {
      if (waiter.predicate(event)) {
        waiters.delete(waiter);
        waiter.resolve(event);
      }
    }
  });
  return {
    events,
    unsubscribe,
    waitForEvent(predicate, description, timeoutMs = 4000) {
      const existing = events.find(predicate);
      if (existing) {
        return Promise.resolve(existing);
      }
      return new Promise<ProviderEvent>((resolve, reject) => {
        const waiter = {
          predicate,
          resolve: (event: ProviderEvent) => {
            clearTimeout(timer);
            resolve(event);
          },
        };
        const timer = setTimeout(() => {
          waiters.delete(waiter);
          reject(new Error(`Timed out waiting for event: ${description}`));
        }, timeoutMs);
        waiters.add(waiter);
      });
    },
  };
}

export function assertValidProviderEvents(events: readonly ProviderEvent[]): void {
  for (const event of events) {
    const validated = parseProviderEvent(event);
    assert.ok(
      validated !== null,
      `outbound event failed parseProviderEvent: ${JSON.stringify(event)}`,
    );
    assert.equal(validated.type, event.type);
  }
}

export interface MockContext {
  dir: string;
  logPath: string;
  connection: ProviderConnection;
  harness: EventHarness;
  cleanup: () => Promise<void>;
}

export async function connectMock(
  options: {
    env?: Record<string, string>;
    capabilities?: readonly string[];
    providerCapabilities?: readonly string[];
  } = {},
): Promise<MockContext> {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), "rworker-plugin-test-"));
  const logPath = path.join(dir, "mock.log");
  const provider = createRworkerProvider();
  const connection = await provider.connect({
    launch: makeLaunch(logPath, options.env ?? {}),
    versions: [1],
    capabilities: options.capabilities ?? [...ALL_PROVIDER_CAPABILITIES],
  });
  const harness = collectEvents(connection);
  return {
    dir,
    logPath,
    connection,
    harness,
    async cleanup() {
      harness.unsubscribe();
      await connection.close().catch(() => {});
      await fs.rm(dir, { recursive: true, force: true });
    },
  };
}

export async function openSession(
  context: MockContext,
  sessionId: string,
  requestId = `open-${sessionId}`,
  overrides: {
    config?: Record<string, JsonValue>;
    persistence?: Record<string, JsonValue>;
    history?: "replay" | "skip";
  } = {},
): Promise<ProviderEvent> {
  const config: Record<string, JsonValue> = {
    cwd: "/repo",
    env: {},
    mcpServers: {},
    persist: true,
    ...(overrides.config ?? {}),
  };
  await context.connection.send({
    type: "session.open",
    requestId,
    sessionId,
    config: config as never,
    ...(overrides.persistence !== undefined
      ? { persistence: overrides.persistence as never }
      : {}),
    history: overrides.history ?? "replay",
  });
  return context.harness.waitForEvent(
    (event) => event.type === "session.ready" && event.sessionId === sessionId,
    `session.ready for ${sessionId}`,
  );
}
