import { createHash } from "node:crypto";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { execCommand } from "@getpaseo/plugin/server";
import {
  PROVIDER_PROTOCOL_VERSION,
  negotiateProviderCapabilities,
  parseProviderEvent,
} from "@getpaseo/plugin/server/provider";
import type {
  ProviderCapability,
  ProviderCatalogOptions,
  ProviderConnection,
  ProviderConnectRequest,
  ProviderError,
  ProviderEvent,
  ProviderInput,
  ProviderLaunch,
  ProviderModel,
  ProviderRegistration,
  ProviderSessionConfig,
  ProviderStatus,
  ProviderStatusRequest,
} from "@getpaseo/plugin/server/provider";
import { RworkerBridge } from "./bridge.js";
import {
  RWROKER_COMMAND,
  RWROKER_PROVIDER_CAPABILITIES,
  RworkerMappingError,
  buildApprovalResolveFrame,
  buildConfigChangesFrame,
  buildPromptFrame,
  buildSessionOpenFrame,
  mapIpcOutbound,
  mapProviderError,
} from "./mapping.js";
import type { IpcFrame } from "./mapping.js";

type PendingKind =
  | "catalog"
  | "sessions"
  | "open"
  | "close"
  | "cancel"
  | "configure"
  | "can_stop";

interface PendingRequest {
  kind: PendingKind;
  sessionId?: string;
}

interface PendingOverlayUpdate {
  sessionId: string;
  previous: ProviderModel[] | undefined;
}

interface OutstandingPrompt {
  sessionId: string;
  clientMessageId: string;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function toError(cause: unknown, fallback: string): Error {
  if (cause instanceof Error) {
    return cause;
  }
  if (typeof cause === "string" && cause.length > 0) {
    return new Error(cause);
  }
  return new Error(fallback);
}

function cloneModels(models: readonly ProviderModel[] | undefined): ProviderModel[] | undefined {
  if (!models) {
    return undefined;
  }
  return models.map((model) => ({ ...model }));
}

function promptKey(sessionId: string, clientMessageId: string): string {
  return `${sessionId}\u0000${clientMessageId}`;
}

function processEnvRecord(): Record<string, string> {
  const env: Record<string, string> = {};
  for (const [key, value] of Object.entries(process.env)) {
    if (value !== undefined) {
      env[key] = value;
    }
  }
  return env;
}

function resolveLaunch(launch: ProviderLaunch | undefined): {
  command: string;
  args: string[];
  env: Record<string, string>;
} {
  if (launch) {
    return {
      command: launch.command,
      args: [...launch.args],
      env: { ...launch.env },
    };
  }
  return {
    command: RWROKER_COMMAND[0],
    args: RWROKER_COMMAND.slice(1),
    env: processEnvRecord(),
  };
}

function mappingError(cause: unknown, fallbackCode = "invalid_request"): ProviderError {
  if (cause instanceof RworkerMappingError) {
    return { message: cause.message, code: cause.code };
  }
  if (cause instanceof Error) {
    return { message: cause.message, code: fallbackCode };
  }
  return { message: String(cause), code: fallbackCode };
}

/**
 * One ProviderConnection over a single shared `rworker serve --stdio` child.
 *
 * All sessions opened through this connection share the same bridge process. Requests are
 * multiplexed by JSON requestId and session events are routed back by frame.sessionId. If the
 * child exits or closes stdout unexpectedly, pending requestIds are failed immediately and every
 * active session receives session.runtime_failed so Paseo never leaves a session stuck working.
 * The next input after a crash transparently spawns and re-initializes a fresh child.
 */
export class RworkerConnection implements ProviderConnection {
  readonly version = PROVIDER_PROTOCOL_VERSION;
  readonly capabilities: readonly ProviderCapability[];
  private readonly bridge: RworkerBridge;
  private readonly configPath: string;
  private readonly listeners = new Set<(event: ProviderEvent) => void>();
  private readonly pending = new Map<string, PendingRequest>();
  private readonly pendingOverlayUpdates = new Map<string, PendingOverlayUpdate>();
  private readonly outstandingPrompts = new Map<string, OutstandingPrompt>();
  private readonly activeSessions = new Set<string>();
  private readonly modelsOverlay = new Map<string, ProviderModel[]>();
  private readonly canStopRequestIds = new Set<string>();
  private closed = false;

  constructor(request: ProviderConnectRequest) {
    this.capabilities = negotiateProviderCapabilities(
      request.capabilities,
      RWROKER_PROVIDER_CAPABILITIES,
    );
    const launch = resolveLaunch(request.launch);
    this.configPath = resolveRworkerConfigPath(launch.args, launch.env);
    this.bridge = new RworkerBridge({
      command: launch.command,
      args: launch.args,
      env: launch.env,
      capabilities: [...this.capabilities],
      onFrame: (frame) => {
        this.handleFrame(frame);
      },
      onRuntimeFailure: (error) => {
        this.handleRuntimeFailure(error);
      },
    });
  }

  async start(): Promise<void> {
    try {
      await this.bridge.start();
    } catch (cause) {
      this.closed = true;
      this.pending.clear();
      this.pendingOverlayUpdates.clear();
      this.outstandingPrompts.clear();
      await this.bridge.close().catch(() => {});
      throw toError(cause, "failed to start rworker serve --stdio");
    }
  }

  onEvent(listener: (event: ProviderEvent) => void): () => void {
    if (this.closed) {
      return () => {};
    }
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  async send(input: ProviderInput): Promise<void> {
    if (this.closed) {
      throw new Error("rworker provider connection is closed");
    }
    switch (input.type) {
      case "catalog": {
        if (
          this.activeSessions.size === 0 &&
          this.pending.size === 0 &&
          (await this.bridge.hasBinaryChanged())
        ) {
          await this.bridge.restart();
        }
        const frame: IpcFrame = {
          type: "catalog",
          requestId: input.requestId,
          ...(input.cwd !== undefined ? { cwd: input.cwd } : {}),
        };
        await this.sendPending(frame, input.requestId, { kind: "catalog" });
        return;
      }
      case "sessions": {
        const frame: IpcFrame = {
          type: "sessions.list",
          requestId: input.requestId,
          ...(input.query !== undefined ? { query: input.query } : {}),
          ...(input.cwd !== undefined ? { cwd: input.cwd } : {}),
          ...(input.limit !== undefined ? { limit: input.limit } : {}),
        };
        await this.sendPending(frame, input.requestId, { kind: "sessions" });
        return;
      }
      case "session.open": {
        let mapping: ReturnType<typeof buildSessionOpenFrame>;
        try {
          mapping = buildSessionOpenFrame(input);
        } catch (cause) {
          this.emit({
            type: "request.failed",
            requestId: input.requestId,
            error: mappingError(cause),
          });
          return;
        }
        this.activeSessions.add(input.sessionId);
        if (mapping.models === null) {
          this.modelsOverlay.delete(input.sessionId);
        } else {
          const localModelIds = await readLocalConfigModelIds(this.configPath);
          const filtered =
            localModelIds.size > 0
              ? mapping.models.filter((model) => !localModelIds.has(model.id))
              : mapping.models;
          if (filtered.length > 0) {
            this.modelsOverlay.set(input.sessionId, filtered);
          } else {
            this.modelsOverlay.delete(input.sessionId);
          }
        }
        await this.sendPending(mapping.frame, input.requestId, {
          kind: "open",
          sessionId: input.sessionId,
        });
        return;
      }
      case "session.close": {
        const frame: IpcFrame = {
          type: "session.close",
          requestId: input.requestId,
          sessionId: input.sessionId,
        };
        await this.sendPending(frame, input.requestId, {
          kind: "close",
          sessionId: input.sessionId,
        });
        return;
      }
      case "session.prompt": {
        let mapping: ReturnType<typeof buildPromptFrame>;
        try {
          mapping = buildPromptFrame(input);
        } catch (cause) {
          this.emit({
            type: "session.prompt_result",
            sessionId: input.sessionId,
            clientMessageId: input.prompt.clientMessageId,
            result: { type: "failed", error: mappingError(cause) },
          });
          return;
        }
        if (mapping.failure || !mapping.frame) {
          const failure = mapping.failure ?? {
            clientMessageId: input.prompt.clientMessageId,
            error: { message: "Invalid prompt", code: "invalid_request" },
          };
          this.emit({
            type: "session.prompt_result",
            sessionId: input.sessionId,
            clientMessageId: failure.clientMessageId,
            result: { type: "failed", error: failure.error },
          });
          return;
        }
        const key = promptKey(input.sessionId, input.prompt.clientMessageId);
        this.outstandingPrompts.set(key, {
          sessionId: input.sessionId,
          clientMessageId: input.prompt.clientMessageId,
        });
        try {
          await this.bridge.send(mapping.frame);
        } catch (cause) {
          if (this.outstandingPrompts.delete(key)) {
            this.emit({
              type: "session.prompt_result",
              sessionId: input.sessionId,
              clientMessageId: input.prompt.clientMessageId,
              result: {
                type: "failed",
                error: {
                  message: `Failed to send prompt to rworker: ${toError(cause, "write failed").message}`,
                  code: "runtime_unavailable",
                },
              },
            });
          }
        }
        return;
      }
      case "session.interrupt": {
        const frame: IpcFrame = {
          type: "session.cancel",
          requestId: input.requestId,
          sessionId: input.sessionId,
        };
        await this.sendPending(frame, input.requestId, {
          kind: "cancel",
          sessionId: input.sessionId,
        });
        return;
      }
      case "session.permission": {
        const frame = buildApprovalResolveFrame(input);
        try {
          await this.bridge.send(frame);
        } catch {
          // A write failure triggers the bridge's runtime failure handler, which broadcasts
          // session.runtime_failed to active sessions.
        }
        return;
      }
      case "session.configure": {
        let mapping: ReturnType<typeof buildConfigChangesFrame>;
        try {
          mapping = buildConfigChangesFrame(input);
        } catch (cause) {
          this.emit({
            type: "request.failed",
            requestId: input.requestId,
            error: mappingError(cause),
          });
          return;
        }
        if (mapping.modelsChange.present) {
          const previous = cloneModels(this.modelsOverlay.get(input.sessionId));
          this.pendingOverlayUpdates.set(input.requestId, {
            sessionId: input.sessionId,
            previous,
          });
          if (mapping.modelsChange.models === null) {
            this.modelsOverlay.delete(input.sessionId);
          } else {
            this.modelsOverlay.set(input.sessionId, mapping.modelsChange.models);
          }
        }
        await this.sendPending(mapping.frame, input.requestId, {
          kind: "configure",
          sessionId: input.sessionId,
        });
        return;
      }
      case "session.can_stop_runtime": {
        this.canStopRequestIds.add(input.requestId);
        const frame: IpcFrame = {
          type: "session.can_stop_runtime",
          requestId: input.requestId,
          sessionId: input.sessionId,
        };
        await this.sendPending(frame, input.requestId, {
          kind: "can_stop",
          sessionId: input.sessionId,
        });
        return;
      }
      case "request.cancel": {
        this.cancelPendingRequest(input.requestId);
        try {
          await this.bridge.send({ type: "request.cancel", requestId: input.requestId });
        } catch {
          // Paseo ignores later events for a cancelled request; runtime failure handling covers
          // any process-level error.
        }
        return;
      }
      case "session.revert":
      case "session.archive":
      case "session.unarchive": {
        this.emit({
          type: "request.failed",
          requestId: input.requestId,
          error: {
            message: `rworker provider does not support ${input.type}`,
            code: "unsupported_capability",
          },
        });
        return;
      }
      default: {
        const exhaustive: never = input;
        throw new Error(`Unsupported provider input: ${String(exhaustive)}`);
      }
    }
  }

  private async sendPending(
    frame: IpcFrame,
    requestId: string,
    pending: PendingRequest,
  ): Promise<void> {
    this.pending.set(requestId, pending);
    try {
      await this.bridge.send(frame);
    } catch (cause) {
      // If the bridge failed the generation, handleRuntimeFailure already failed this requestId
      // and cleared it; only synthesize request.failed when the request is still pending.
      if (!this.pending.has(requestId)) {
        return;
      }
      this.pending.delete(requestId);
      if (pending.kind === "configure") {
        this.restoreOverlay(requestId);
      }
      if (pending.kind === "open" && pending.sessionId !== undefined) {
        this.activeSessions.delete(pending.sessionId);
        this.modelsOverlay.delete(pending.sessionId);
      }
      this.emit({
        type: "request.failed",
        requestId,
        error: {
          message: `Failed to send request to rworker: ${toError(cause, "write failed").message}`,
          code: "runtime_unavailable",
        },
      });
    }
  }

  private cancelPendingRequest(requestId: string): void {
    const pending = this.pending.get(requestId);
    this.pending.delete(requestId);
    if (pending?.kind === "configure") {
      this.restoreOverlay(requestId);
    }
    if (pending?.kind === "can_stop") {
      // Keep canStopRequestIds so a late request.completed remains suppressed.
    }
  }

  private restoreOverlay(requestId: string): void {
    const update = this.pendingOverlayUpdates.get(requestId);
    if (!update) {
      return;
    }
    this.pendingOverlayUpdates.delete(requestId);
    if (update.previous === undefined) {
      this.modelsOverlay.delete(update.sessionId);
    } else {
      this.modelsOverlay.set(update.sessionId, update.previous);
    }
  }

  private cleanupSession(sessionId: string): void {
    this.activeSessions.delete(sessionId);
    this.modelsOverlay.delete(sessionId);
    for (const [key, prompt] of this.outstandingPrompts) {
      if (prompt.sessionId === sessionId) {
        this.outstandingPrompts.delete(key);
      }
    }
    for (const [requestId, update] of this.pendingOverlayUpdates) {
      if (update.sessionId === sessionId) {
        this.pendingOverlayUpdates.delete(requestId);
      }
    }
  }

  private handleFrame(frame: IpcFrame): void {
    if (this.closed) {
      return;
    }
    switch (frame.type) {
      case "request.completed": {
        const requestId = typeof frame.requestId === "string" ? frame.requestId : undefined;
        if (requestId === undefined || requestId.length === 0) {
          return;
        }
        const pending = this.pending.get(requestId);
        this.pending.delete(requestId);
        this.pendingOverlayUpdates.delete(requestId);
        if (pending?.kind === "close" && pending.sessionId !== undefined) {
          this.cleanupSession(pending.sessionId);
        }
        if (this.canStopRequestIds.has(requestId)) {
          // session.can_stop_runtime requests are answered only by session.can_stop_runtime.
          return;
        }
        this.emit({ type: "request.completed", requestId });
        return;
      }
      case "request.failed": {
        const requestId = typeof frame.requestId === "string" ? frame.requestId : undefined;
        if (requestId === undefined || requestId.length === 0) {
          return;
        }
        const pending = this.pending.get(requestId);
        this.pending.delete(requestId);
        if (pending?.kind === "configure") {
          this.restoreOverlay(requestId);
        }
        if (pending?.kind === "open" && pending.sessionId !== undefined) {
          this.activeSessions.delete(pending.sessionId);
          this.modelsOverlay.delete(pending.sessionId);
        }
        const event = mapIpcOutbound(frame, {
          capabilities: this.capabilities,
        });
        if (event !== null) {
          this.emit(event);
        }
        return;
      }
      case "session.can_stop_runtime": {
        const requestId = typeof frame.requestId === "string" ? frame.requestId : undefined;
        if (requestId !== undefined) {
          this.pending.delete(requestId);
        }
        const sessionId = typeof frame.sessionId === "string" ? frame.sessionId : undefined;
        const event = mapIpcOutbound(frame, {
          capabilities: this.capabilities,
          modelsOverlay:
            sessionId !== undefined ? this.modelsOverlay.get(sessionId) : undefined,
        });
        if (event !== null) {
          this.emit(event);
        }
        return;
      }
      case "catalog":
      case "sessions": {
        const requestId = typeof frame.requestId === "string" ? frame.requestId : undefined;
        if (requestId !== undefined) {
          this.pending.delete(requestId);
        }
        const event = mapIpcOutbound(frame, { capabilities: this.capabilities });
        if (event !== null) {
          this.emit(event);
        }
        return;
      }
      case "event": {
        const sessionId = typeof frame.sessionId === "string" ? frame.sessionId : undefined;
        const payload = frame.payload;
        if (isRecord(payload)) {
          if (payload.kind === "prompt.result" && sessionId !== undefined) {
            const clientMessageId =
              typeof payload.clientMessageId === "string" ? payload.clientMessageId : undefined;
            if (clientMessageId !== undefined) {
              this.outstandingPrompts.delete(promptKey(sessionId, clientMessageId));
            }
          }
          if (payload.kind === "session.ready") {
            const requestId =
              typeof payload.requestId === "string" ? payload.requestId : undefined;
            if (requestId !== undefined) {
              this.pending.delete(requestId);
            }
          }
        }
        const event = mapIpcOutbound(frame, {
          capabilities: this.capabilities,
          modelsOverlay: sessionId !== undefined ? this.modelsOverlay.get(sessionId) : undefined,
        });
        if (event === null) {
          return;
        }
        if (event.type === "session.opened") {
          this.activeSessions.add(event.sessionId);
        }
        if (event.type === "session.closed") {
          this.cleanupSession(event.sessionId);
        }
        this.emit(event);
        return;
      }
      default:
        // initialized and other control frames are internal to the bridge or unsupported;
        // forward-compatible unknown frames are ignored.
        return;
    }
  }

  private handleRuntimeFailure(cause: Error): void {
    if (this.closed) {
      return;
    }
    const message = `rworker runtime failed: ${cause.message}`;
    const error: ProviderError = {
      message,
      code: "runtime_failed",
      diagnostic: cause.message,
    };

    const activeSnapshot = [...this.activeSessions];
    const pendingEntries = [...this.pending.entries()];
    this.pending.clear();
    for (const [requestId, pending] of pendingEntries) {
      if (pending.kind === "configure") {
        this.restoreOverlay(requestId);
      }
      if (pending.kind === "open" && pending.sessionId !== undefined) {
        this.activeSessions.delete(pending.sessionId);
        this.modelsOverlay.delete(pending.sessionId);
      }
      this.emit({ type: "request.failed", requestId, error });
    }
    this.pendingOverlayUpdates.clear();

    const prompts = [...this.outstandingPrompts.values()];
    this.outstandingPrompts.clear();
    for (const prompt of prompts) {
      this.emit({
        type: "session.prompt_result",
        sessionId: prompt.sessionId,
        clientMessageId: prompt.clientMessageId,
        result: { type: "failed", error },
      });
    }

    for (const sessionId of activeSnapshot) {
      this.emit({
        type: "session.runtime_failed",
        sessionId,
        error,
      });
    }
  }

  private emit(event: ProviderEvent): void {
    if (this.closed) {
      return;
    }
    let validated: ProviderEvent | null;
    try {
      validated = parseProviderEvent(event);
    } catch (cause) {
      const detail = cause instanceof Error ? cause.message : "validation failed";
      process.stderr.write(`[rworker-direct] dropping invalid outbound ProviderEvent: ${detail}\n`);
      return;
    }
    if (validated === null) {
      process.stderr.write(
        `[rworker-direct] dropping outbound ProviderEvent rejected by parseProviderEvent (${event.type})\n`,
      );
      return;
    }
    for (const listener of [...this.listeners]) {
      try {
        listener(validated);
      } catch (cause) {
        const detail = cause instanceof Error ? cause.message : "listener failed";
        process.stderr.write(`[rworker-direct] provider event listener error: ${detail}\n`);
      }
    }
  }

  async close(): Promise<void> {
    if (this.closed) {
      return;
    }
    this.closed = true;
    this.pending.clear();
    this.pendingOverlayUpdates.clear();
    this.outstandingPrompts.clear();
    this.canStopRequestIds.clear();
    this.listeners.clear();
    await this.bridge.close();
  }
}

export interface RworkerProviderDependencies {
  execCommand?: typeof execCommand;
}

export interface RworkerProviderOptions extends RworkerProviderDependencies {
  onConnection?: (connection: ProviderConnection) => void;
}

function extractConfigArg(args: readonly string[]): string | undefined {
  let found: string | undefined;
  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i];
    if (arg === "--config" && i + 1 < args.length) {
      const next = args[i + 1].trim();
      if (next.length > 0) {
        found = next;
      }
      i += 1;
    } else if (arg.startsWith("--config=")) {
      const value = arg.slice("--config=".length).trim();
      if (value.length > 0) {
        found = value;
      }
    }
  }
  return found;
}

function resolveRworkerConfigPath(
  args: readonly string[],
  env: Readonly<Record<string, string>>,
): string {
  const fromArgs = extractConfigArg(args);
  if (fromArgs !== undefined) {
    return fromArgs;
  }
  const fromEnv = env.RWORKER_CONFIG?.trim();
  if (fromEnv && fromEnv.length > 0) {
    return fromEnv;
  }
  const xdg = env.XDG_CONFIG_HOME?.trim();
  if (xdg && xdg.length > 0) {
    return path.join(xdg, "rworker", "config.json");
  }
  const home = env.HOME?.trim() || os.homedir();
  return path.join(home, ".config", "rworker", "config.json");
}

type ConfigFileFingerprint =
  | { path: string; state: "present"; digest: string }
  | { path: string; state: "missing" }
  | { path: string; state: "error"; code: string };

async function readLocalConfigModelIds(configPath: string): Promise<Set<string>> {
  const ids = new Set<string>();
  try {
    const raw = await fs.readFile(configPath, "utf8");
    const parsed: unknown = JSON.parse(raw);
    if (!isRecord(parsed)) {
      return ids;
    }
    const options = isRecord(parsed.options) ? parsed.options : undefined;
    const modelsRaw = options?.models ?? parsed.models;
    if (Array.isArray(modelsRaw) && modelsRaw.length > 0) {
      for (const entry of modelsRaw) {
        if (typeof entry === "string") {
          const id = entry.trim();
          if (id.length > 0) ids.add(id);
        } else if (isRecord(entry) && typeof entry.id === "string") {
          const id = entry.id.trim();
          if (id.length > 0) ids.add(id);
        }
      }
      return ids;
    }
    if (Array.isArray(parsed.shownModels)) {
      for (const entry of parsed.shownModels) {
        if (typeof entry === "string") {
          const id = entry.trim();
          if (id.length > 0) ids.add(id);
        }
      }
    }
  } catch {
    // Missing or unreadable local config falls back cleanly to session models overlay.
  }
  return ids;
}

async function fingerprintConfigFile(configPath: string): Promise<ConfigFileFingerprint> {
  try {
    const content = await fs.readFile(configPath);
    const digest = createHash("sha256").update(content).digest("hex");
    return { path: configPath, state: "present", digest };
  } catch (cause) {
    const code =
      typeof cause === "object" && cause !== null && "code" in cause
        ? String((cause as { code?: unknown }).code ?? "unknown")
        : "unknown";
    if (code === "ENOENT" || code === "ENOTDIR") {
      return { path: configPath, state: "missing" };
    }
    return { path: configPath, state: "error", code };
  }
}

function defaultCatalogArgv(launchArgs: readonly string[]): string[] {
  const configArg = extractConfigArg(launchArgs);
  return configArg !== undefined ? ["catalog", "--config", configArg] : ["catalog"];
}

function sanitizeDiagnostic(
  text: string,
  env: Readonly<Record<string, string>> = {},
): string {
  let cleaned = text.replace(/\s+/g, " ").trim();
  for (const [key, value] of Object.entries(env)) {
    if (
      value.length >= 4 &&
      /(api[_-]?key|token|secret|password|credential)/i.test(key)
    ) {
      cleaned = cleaned.split(value).join("[redacted]");
    }
  }
  cleaned = cleaned.replace(/\bsk-[A-Za-z0-9_-]{8,}\b/g, "[redacted]");
  return cleaned.trim().slice(0, 500);
}

function catalogCacheKey(
  options: ProviderCatalogOptions,
  effectiveCommand: string,
  effectiveArgs: readonly string[],
  effectiveEnv: Record<string, string>,
  configFingerprint: ConfigFileFingerprint,
): string {
  const envEntries = Object.entries(effectiveEnv)
    .filter((entry): entry is [string, string] => typeof entry[1] === "string")
    .sort((left, right) => left[0].localeCompare(right[0]));
  const payload = JSON.stringify({
    version: PROVIDER_PROTOCOL_VERSION,
    scope: options.scope,
    cwd: options.scope === "workspace" ? options.cwd : undefined,
    command: effectiveCommand,
    args: effectiveArgs,
    env: envEntries,
    config: configFingerprint,
  });
  const digest = createHash("sha256").update(payload).digest("hex").slice(0, 32);
  return `rworker-direct:v1:${digest}`;
}

export function createRworkerProvider(options: RworkerProviderOptions = {}): ProviderRegistration {
  const run = options.execCommand ?? execCommand;
  return {
    id: "rworker",
    label: "rworker",
    description:
      "Native rworker --stdio provider for Paseo (OpenAI Responses, Chat Completions, and Anthropic Messages, single multiplexed child process).",
    catalogRefresh: "on_demand",
    command: RWROKER_COMMAND,
    async getCatalogCacheKey(catalogOptions: ProviderCatalogOptions): Promise<string | undefined> {
      const launch = resolveLaunch(catalogOptions.launch);
      const configPath = resolveRworkerConfigPath(launch.args, launch.env);
      const configFingerprint = await fingerprintConfigFile(configPath);
      return catalogCacheKey(
        catalogOptions,
        launch.command,
        launch.args,
        launch.env,
        configFingerprint,
      );
    },
    async status(request: ProviderStatusRequest): Promise<ProviderStatus> {
      const launch = resolveLaunch(request.launch);
      try {
        const result = await run(launch.command, defaultCatalogArgv(launch.args), {
          env: launch.env,
          timeout: 15_000,
          maxBuffer: 1024 * 1024,
        });
        const stdout = result.stdout.trim();
        if (stdout.length === 0) {
          return {
            available: false,
            diagnostic: "rworker catalog returned empty output",
          };
        }
        let parsed: unknown;
        try {
          parsed = JSON.parse(stdout);
        } catch {
          return {
            available: false,
            diagnostic: "rworker catalog returned invalid JSON",
          };
        }
        if (!isRecord(parsed) || !Array.isArray(parsed.models)) {
          return {
            available: false,
            diagnostic: "rworker catalog JSON is missing a models array",
          };
        }
        return { available: true };
      } catch (cause) {
        return {
          available: false,
          diagnostic: `rworker catalog check failed: ${sanitizeDiagnostic(
            toError(cause, "unknown error").message,
            launch.env,
          )}`,
        };
      }
    },
    async connect(request: ProviderConnectRequest): Promise<ProviderConnection> {
      if (!request.versions.includes(PROVIDER_PROTOCOL_VERSION)) {
        throw new Error(
          `rworker provider requires protocol version ${PROVIDER_PROTOCOL_VERSION}; Paseo offered [${request.versions.join(
            ", ",
          )}]`,
        );
      }
      const connection = new RworkerConnection(request);
      await connection.start();
      options.onConnection?.(connection);
      return connection;
    },
  };
}

export type { ProviderSessionConfig };
export { mapProviderError };
