import type { ChildProcessWithoutNullStreams } from "node:child_process";
import fs from "node:fs/promises";
import path from "node:path";
import { spawnProcess, terminateProcess } from "@getpaseo/plugin/server";
import { PROVIDER_PROTOCOL_VERSION } from "@getpaseo/plugin/server/provider";
import type { IpcFrame } from "./mapping.js";

export interface RworkerBridgeOptions {
  command: string;
  args: string[];
  env: NodeJS.ProcessEnv;
  capabilities: readonly string[];
  onFrame: (frame: IpcFrame) => void;
  onRuntimeFailure: (error: Error) => void;
}

interface InitWaiter {
  generation: number;
  requestId: string;
  resolve: () => void;
  reject: (error: Error) => void;
}

function toError(cause: unknown, fallback: string): Error {
  if (cause instanceof Error) {
    return cause;
  }
  if (typeof cause === "string" && cause.length > 0) {
    return new Error(`${fallback}: ${cause}`);
  }
  return new Error(fallback);
}

function describeExit(code: number | null, signal: NodeJS.Signals | null): string {
  return `rworker serve --stdio exited unexpectedly (code=${code === null ? "null" : String(code)}, signal=${signal ?? "null"})`;
}

async function statExecutable(
  command: string,
  env: NodeJS.ProcessEnv,
): Promise<string | null> {
  const candidates: string[] = [];
  if (command.includes("/") || command.includes(path.sep)) {
    candidates.push(command);
  } else {
    const pathEnv = env.PATH ?? process.env.PATH ?? "";
    for (const dir of pathEnv.split(path.delimiter)) {
      if (dir.length > 0) {
        candidates.push(path.join(dir, command));
      }
    }
  }
  for (const candidate of candidates) {
    try {
      const info = await fs.stat(candidate);
      if (info.isFile()) {
        return `${candidate}:${info.size}:${info.mtimeMs}`;
      }
    } catch {
      // Try next PATH entry.
    }
  }
  return null;
}

/**
 * Owns the single long-lived `rworker serve --stdio` child process for one ProviderConnection.
 *
 * The bridge only speaks NDJSON JSON-RPC style frames over stdin/stdout. Request multiplexing
 * and ProviderEvent mapping live in the connection layer; the bridge's job is to keep the child
 * alive, perform the protocol handshake once per child generation, detect an unexpected exit or
 * stdio EOF, and tell the connection to fail in-flight work and broadcast runtime_failed.
 */
export class RworkerBridge {
  private readonly options: RworkerBridgeOptions;
  private child: ChildProcessWithoutNullStreams | null = null;
  private generationCounter = 0;
  private currentGeneration = 0;
  private initialized = false;
  private closed = false;
  private stdoutBuffer = "";
  private starting: Promise<void> | null = null;
  private restarting: Promise<void> | null = null;
  private initWaiter: InitWaiter | null = null;
  private readonly failedGenerations = new Set<number>();
  private closePromise: Promise<void> | null = null;
  private spawnedBinaryFingerprint: string | null = null;

  constructor(options: RworkerBridgeOptions) {
    this.options = options;
  }

  get isClosed(): boolean {
    return this.closed;
  }

  get isRunning(): boolean {
    return this.child !== null && this.initialized && !this.closed;
  }

  /** Spawn the child (if needed), negotiate protocol version 1, and resolve when initialized. */
  async start(): Promise<void> {
    await this.ensureRunning();
  }

  async ensureRunning(): Promise<void> {
    if (this.closed) {
      throw new Error("rworker bridge is closed");
    }
    if (this.child !== null && this.initialized) {
      return;
    }
    if (this.starting !== null) {
      await this.starting;
      return;
    }
    const pending = this.startOnce();
    this.starting = pending;
    try {
      await pending;
    } finally {
      if (this.starting === pending) {
        this.starting = null;
      }
    }
  }

  /** Returns true if the executable on disk differs from when the active child was spawned. */
  async hasBinaryChanged(): Promise<boolean> {
    if (this.closed || this.child === null || !this.initialized) {
      return false;
    }
    if (this.spawnedBinaryFingerprint === null) {
      return false;
    }
    const current = await statExecutable(this.options.command, this.options.env);
    return current !== null && current !== this.spawnedBinaryFingerprint;
  }

  /** Cleanly recycles the child process without emitting runtime failure events. */
  async restart(): Promise<void> {
    if (this.closed) {
      throw new Error("rworker bridge is closed");
    }
    if (this.restarting !== null) {
      await this.restarting;
      return;
    }
    const pending = this.restartInternal();
    this.restarting = pending;
    try {
      await pending;
    } finally {
      if (this.restarting === pending) {
        this.restarting = null;
      }
    }
  }

  private async restartInternal(): Promise<void> {
    if (this.starting !== null) {
      await this.starting.catch(() => {});
    }
    if (this.closed) {
      return;
    }
    const oldChild = this.child;
    const wasInitialized = this.initialized;
    // Advance generation before stopping so exit/EOF on oldChild is ignored.
    this.currentGeneration = ++this.generationCounter;
    this.child = null;
    this.initialized = false;
    this.stdoutBuffer = "";
    this.spawnedBinaryFingerprint = null;
    const waiter = this.initWaiter;
    this.initWaiter = null;
    if (waiter) {
      waiter.reject(new Error("rworker bridge restarting"));
    }
    if (oldChild !== null) {
      await this.stopChild(oldChild, wasInitialized);
    }
    await this.ensureRunning();
  }

  private async startOnce(): Promise<void> {
    if (this.closed) {
      throw new Error("rworker bridge is closed");
    }
    const generation = ++this.generationCounter;
    this.currentGeneration = generation;
    this.stdoutBuffer = "";
    this.initialized = false;
    this.spawnedBinaryFingerprint = await statExecutable(
      this.options.command,
      this.options.env,
    );

    let child: ChildProcessWithoutNullStreams;
    try {
      child = spawnProcess(this.options.command, this.options.args, {
        stdio: "pipe",
        env: this.options.env,
      });
    } catch (cause) {
      const error = toError(cause, "failed to spawn rworker serve --stdio");
      this.failGeneration(generation, null, error);
      throw error;
    }
    if (this.closed) {
      void terminateProcess(child).catch(() => {});
      throw new Error("rworker bridge was closed while starting");
    }
    this.child = child;
    this.bindChild(child, generation);

    let resolveInit!: () => void;
    let rejectInit!: (error: Error) => void;
    const initialized = new Promise<void>((resolve, reject) => {
      resolveInit = resolve;
      rejectInit = reject;
    });
    const requestId = `initialize-${generation}`;
    this.initWaiter = {
      generation,
      requestId,
      resolve: resolveInit,
      reject: rejectInit,
    };
    const initializeFrame: IpcFrame = {
      type: "initialize",
      requestId,
      protocolVersion: PROVIDER_PROTOCOL_VERSION,
      capabilities: [...this.options.capabilities],
    };
    void this.writeRaw(child, initializeFrame).catch((cause) => {
      const error = toError(cause, "failed to write rworker initialize frame");
      this.failGeneration(generation, child, error);
    });
    await initialized;
  }

  private bindChild(child: ChildProcessWithoutNullStreams, generation: number): void {
    child.on("error", (cause) => {
      const error = toError(cause, "rworker process error");
      this.failGeneration(generation, child, error);
    });
    child.on("exit", (code, signal) => {
      this.failGeneration(generation, child, new Error(describeExit(code, signal)));
    });
    child.stdout.on("data", (chunk: Buffer | string) => {
      if (this.closed || generation !== this.currentGeneration || this.child !== child) {
        return;
      }
      this.consume(chunk.toString(), generation, child);
    });
    child.stdout.on("end", () => {
      this.failGeneration(generation, child, new Error("rworker stdout closed unexpectedly (EOF)"));
    });
    child.stdout.on("error", (cause) => {
      this.failGeneration(
        generation,
        child,
        toError(cause, "rworker stdout error"),
      );
    });
    child.stdin.on("error", () => {
      // A broken stdin pipe is followed by process exit/EOF, which reports the runtime failure.
      // Attaching this listener prevents an unhandled stream error from crashing the plugin.
    });
  }

  private consume(text: string, generation: number, child: ChildProcessWithoutNullStreams): void {
    this.stdoutBuffer += text;
    for (;;) {
      const newline = this.stdoutBuffer.indexOf("\n");
      if (newline < 0) {
        break;
      }
      const line = this.stdoutBuffer.slice(0, newline).replace(/\r$/, "");
      this.stdoutBuffer = this.stdoutBuffer.slice(newline + 1);
      if (line.trim().length === 0) {
        continue;
      }
      this.handleLine(line, generation, child);
      if (this.closed || generation !== this.currentGeneration || this.child !== child) {
        return;
      }
    }
  }

  private handleLine(line: string, generation: number, child: ChildProcessWithoutNullStreams): void {
    let parsed: unknown;
    try {
      parsed = JSON.parse(line);
    } catch {
      // Never echo the raw line: model output or user content may be present. The API key is
      // never sent back by the daemon, but minimal logging is safer regardless.
      process.stderr.write("[rworker-direct] ignoring malformed NDJSON frame from rworker\n");
      return;
    }
    if (
      typeof parsed !== "object" ||
      parsed === null ||
      Array.isArray(parsed) ||
      typeof (parsed as { type?: unknown }).type !== "string"
    ) {
      process.stderr.write("[rworker-direct] ignoring non-frame NDJSON value from rworker\n");
      return;
    }
    const frame = parsed as IpcFrame;
    if (frame.type === "initialized") {
      const waiter = this.initWaiter;
      if (waiter && waiter.generation === generation) {
        const version = frame.protocolVersion;
        if (version !== PROVIDER_PROTOCOL_VERSION) {
          this.failGeneration(
            generation,
            child,
            new Error(
              `rworker negotiated unsupported protocol version ${String(version)}; expected ${PROVIDER_PROTOCOL_VERSION}`,
            ),
          );
          return;
        }
        this.initialized = true;
        this.initWaiter = null;
        waiter.resolve();
      }
      // Initialized is internal to the plugin and is never forwarded to Paseo.
      return;
    }
    if (
      frame.type === "request.failed" &&
      this.initWaiter !== null &&
      this.initWaiter.generation === generation &&
      frame.requestId === this.initWaiter.requestId
    ) {
      const frameError = frame.error;
      let detail = "initialize request failed";
      if (isPlainObject(frameError) && typeof frameError.message === "string") {
        detail = frameError.message;
      }
      this.failGeneration(generation, child, new Error(`rworker initialize failed: ${detail}`));
      return;
    }
    if (!this.initialized || this.initWaiter !== null) {
      return;
    }
    this.options.onFrame(frame);
  }

  /** Send an NDJSON frame, spawning and initializing a fresh child if the previous one died. */
  async send(frame: IpcFrame): Promise<void> {
    await this.ensureRunning();
    if (this.closed) {
      throw new Error("rworker bridge is closed");
    }
    const child = this.child;
    const generation = this.currentGeneration;
    if (child === null) {
      throw new Error("rworker process is not running");
    }
    try {
      await this.writeRaw(child, frame);
    } catch (cause) {
      const error = toError(cause, "failed to write frame to rworker");
      this.failGeneration(generation, child, error);
      throw error;
    }
  }

  private writeRaw(child: ChildProcessWithoutNullStreams, frame: IpcFrame): Promise<void> {
    if (child.stdin.destroyed || child.stdin.writableEnded) {
      return Promise.reject(new Error("rworker stdin is not writable"));
    }
    const line = `${JSON.stringify(frame)}\n`;
    return new Promise<void>((resolve, reject) => {
      try {
        child.stdin.write(line, (error?: Error | null) => {
          if (error) {
            reject(error);
          } else {
            resolve();
          }
        });
      } catch (cause) {
        reject(toError(cause, "failed to write to rworker stdin"));
      }
    });
  }

  private failGeneration(
    generation: number,
    child: ChildProcessWithoutNullStreams | null,
    error: Error,
  ): void {
    if (this.closed) {
      return;
    }
    if (generation !== this.currentGeneration) {
      return;
    }
    if (this.failedGenerations.has(generation)) {
      return;
    }
    this.failedGenerations.add(generation);
    this.child = null;
    this.initialized = false;
    this.stdoutBuffer = "";
    const waiter = this.initWaiter;
    this.initWaiter = null;
    if (waiter && waiter.generation === generation) {
      waiter.reject(error);
    }
    if (child && child.exitCode === null && child.signalCode === null) {
      void terminateProcess(child).catch(() => {});
    }
    this.options.onRuntimeFailure(error);
  }

  /** Intentionally shut down the child: send shutdown, end stdin, and wait for a clean exit. */
  close(): Promise<void> {
    if (this.closePromise !== null) {
      return this.closePromise;
    }
    this.closePromise = this.closeInternal();
    return this.closePromise;
  }

  private async closeInternal(): Promise<void> {
    this.closed = true;
    const waiter = this.initWaiter;
    this.initWaiter = null;
    if (waiter) {
      waiter.reject(new Error("rworker bridge closed"));
    }
    const child = this.child;
    const wasInitialized = this.initialized;
    this.child = null;
    this.initialized = false;
    this.stdoutBuffer = "";
    if (child === null) {
      return;
    }
    await this.stopChild(child, wasInitialized);
  }

  private async stopChild(
    child: ChildProcessWithoutNullStreams,
    wasInitialized: boolean,
  ): Promise<void> {
    try {
      if (wasInitialized && !child.stdin.destroyed && !child.stdin.writableEnded) {
        child.stdin.write(`${JSON.stringify({ type: "shutdown" })}\n`);
      }
      child.stdin.end();
    } catch {
      // Fall through to forced termination below.
    }
    const exited = await this.waitForExit(child, 1500);
    if (!exited) {
      await terminateProcess(child, "SIGTERM").catch(() => {});
      const termExited = await this.waitForExit(child, 250);
      if (!termExited) {
        await terminateProcess(child, "SIGKILL").catch(() => {});
      }
    }
  }

  private waitForExit(child: ChildProcessWithoutNullStreams, timeoutMs: number): Promise<boolean> {
    if (child.exitCode !== null || child.signalCode !== null) {
      return Promise.resolve(true);
    }
    return new Promise<boolean>((resolve) => {
      let settled = false;
      const finish = (exited: boolean): void => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        child.off("exit", onExit);
        resolve(exited);
      };
      const onExit = (): void => finish(true);
      child.once("exit", onExit);
      const timer = setTimeout(() => finish(false), timeoutMs);
      timer.unref?.();
    });
  }
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
