import { z } from "zod";
import type { JsonValue } from "@getpaseo/protocol/agent-types";
import type {
  ProviderInput,
  ProviderCatalog,
  ProviderCommand,
  ProviderConfigChanges,
  ProviderConfigState,
  ProviderContent,
  ProviderError,
  ProviderEvent,
  ProviderMcpServerConfig,
  ProviderMetric,
  ProviderModel,
  ProviderMode,
  ProviderNotice,
  ProviderOptionControl,
  ProviderPermissionAction,
  ProviderPermissionRequest,
  ProviderPersistence,
  ProviderPrompt,
  ProviderSessionConfig,
  ProviderSessionSummary,
  ProviderThinkingOption,
  ProviderTimelineItem,
  ProviderToolCallDetail,
  ProviderUsage,
} from "@getpaseo/plugin/server/provider";

/** Provider capabilities offered by the rworker native --stdio plugin. */
export const RWROKER_PROVIDER_CAPABILITIES = [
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

export const RWROKER_COMMAND = ["rworker", "serve", "--stdio"] as const;

export type IpcFrame = Record<string, unknown> & { type: string };

export class RworkerMappingError extends Error {
  readonly code: string;

  constructor(code: string, message: string) {
    super(message);
    this.name = "RworkerMappingError";
    this.code = code;
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function hasOwn(object: Record<string, unknown>, key: string): boolean {
  return Object.prototype.hasOwnProperty.call(object, key);
}

function stringValue(value: unknown): string | undefined {
  return typeof value === "string" ? value : undefined;
}

function numberOf(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

function nonEmptyString(value: unknown): string | undefined {
  const result = stringValue(value);
  return result !== undefined && result.length > 0 ? result : undefined;
}

function jsonClone<T>(value: T): T {
  return JSON.parse(JSON.stringify(value)) as T;
}

const thinkingOptionSchema = z
  .object({
    id: z.string().min(1),
    label: z.string(),
    description: z.string().optional(),
    isDefault: z.boolean().optional(),
    metadata: z.record(z.string(), z.json()).optional(),
  })
  .strip();

const modelSchema = z
  .object({
    id: z.string().min(1),
    aliases: z.array(z.string()).optional(),
    isSelectable: z.boolean().optional(),
    label: z.string(),
    description: z.string().optional(),
    isDefault: z.boolean().optional(),
    metadata: z.record(z.string(), z.json()).optional(),
    contextWindowMaxTokens: z.number().optional(),
    thinkingOptions: z.array(thinkingOptionSchema).optional(),
    defaultThinkingOptionId: z.string().optional(),
  })
  .strip();

interface ExtractedModels {
  present: boolean;
  models: ProviderModel[] | null;
  raw: unknown;
}

function extractModels(primary: unknown, fallback: unknown): ExtractedModels {
  let raw: unknown;
  let present = false;
  if (isRecord(primary) && hasOwn(primary, "models")) {
    raw = primary.models;
    present = true;
  } else if (isRecord(fallback) && hasOwn(fallback, "models")) {
    raw = fallback.models;
    present = true;
  }
  if (!present) {
    return { present: false, models: null, raw: undefined };
  }
  if (raw === null) {
    return { present: true, models: null, raw: null };
  }
  if (!Array.isArray(raw)) {
    throw new RworkerMappingError(
      "invalid_models",
      "providerOptions.models must be an array of ProviderModel objects or null",
    );
  }
  const models: ProviderModel[] = [];
  for (const [index, entry] of raw.entries()) {
    const parsed = modelSchema.safeParse(entry);
    if (!parsed.success) {
      throw new RworkerMappingError(
        "invalid_models",
        `providerOptions.models[${index}] is not a valid ProviderModel: ${parsed.error.issues
          .map((issue) => `${issue.path.join(".") || "(root)"}: ${issue.message}`)
          .join("; ")}`,
      );
    }
    const model = parsed.data as ProviderModel;
    models.push(model);
  }
  return { present: true, models, raw };
}

function extractAppendSystemPrompt(
  providerOptions: unknown,
  settings: unknown,
): string | undefined {
  if (isRecord(providerOptions) && hasOwn(providerOptions, "appendSystemPrompt")) {
    const value = providerOptions.appendSystemPrompt;
    if (typeof value !== "string") {
      throw new RworkerMappingError(
        "invalid_append_system_prompt",
        "providerOptions.appendSystemPrompt must be a string",
      );
    }
    return value;
  }
  if (isRecord(settings) && hasOwn(settings, "appendSystemPrompt")) {
    const value = settings.appendSystemPrompt;
    if (typeof value !== "string") {
      throw new RworkerMappingError(
        "invalid_append_system_prompt",
        "settings.appendSystemPrompt must be a string",
      );
    }
    return value;
  }
  return undefined;
}

function normalizeProviderOptions(
  value: unknown,
  options: { stripAppendSystemPrompt: boolean },
): Record<string, JsonValue> {
  if (value === undefined) {
    return {};
  }
  if (!isRecord(value)) {
    throw new RworkerMappingError(
      "invalid_provider_options",
      "providerOptions must be a JSON object",
    );
  }
  const result: Record<string, JsonValue> = {};
  for (const [key, entry] of Object.entries(value)) {
    if (entry === undefined) {
      continue;
    }
    if (options.stripAppendSystemPrompt && key === "appendSystemPrompt") {
      continue;
    }
    result[key] = jsonClone(entry as JsonValue);
  }
  return result;
}

function mapMcpServers(
  servers: Readonly<Record<string, ProviderMcpServerConfig>> | undefined,
): Record<string, unknown> {
  const result: Record<string, unknown> = {};
  if (!servers) {
    return result;
  }
  for (const [name, server] of Object.entries(servers)) {
    if (!isRecord(server)) {
      throw new RworkerMappingError(
        "invalid_mcp_server",
        `mcpServers.${name} must be an object`,
      );
    }
    if (server.type === "stdio") {
      const command = stringValue(server.command);
      if (command === undefined) {
        throw new RworkerMappingError(
          "invalid_mcp_server",
          `mcpServers.${name}.command must be a string`,
        );
      }
      const args = Array.isArray(server.args)
        ? server.args.filter((entry): entry is string => typeof entry === "string")
        : [];
      const env: Record<string, string> = {};
      if (isRecord(server.env)) {
        for (const [key, entry] of Object.entries(server.env)) {
          if (typeof entry === "string") {
            env[key] = entry;
          }
        }
      }
      result[name] = {
        type: "stdio",
        command,
        args,
        env,
        alwaysLoad: server.alwaysLoad === true,
      };
    } else if (server.type === "http" || server.type === "sse") {
      const url = stringValue(server.url);
      if (url === undefined) {
        throw new RworkerMappingError(
          "invalid_mcp_server",
          `mcpServers.${name}.url must be a string`,
        );
      }
      const headers: Record<string, string> = {};
      if (isRecord(server.headers)) {
        for (const [key, entry] of Object.entries(server.headers)) {
          if (typeof entry === "string") {
            headers[key] = entry;
          }
        }
      }
      result[name] = {
        type: server.type,
        url,
        headers,
        alwaysLoad: server.alwaysLoad === true,
      };
    } else {
      throw new RworkerMappingError(
        "invalid_mcp_server",
        `mcpServers.${name}.type must be "stdio", "http", or "sse"`,
      );
    }
  }
  return result;
}

function mapToolPolicy(toolPolicy: unknown): Record<string, unknown> | undefined {
  if (toolPolicy === undefined) {
    return undefined;
  }
  if (!isRecord(toolPolicy) || !Array.isArray(toolPolicy.preapproved)) {
    throw new RworkerMappingError(
      "invalid_tool_policy",
      "toolPolicy must contain a preapproved array",
    );
  }
  const preapproved: Array<Record<string, unknown>> = [];
  for (const entry of toolPolicy.preapproved) {
    if (!isRecord(entry)) {
      throw new RworkerMappingError(
        "invalid_tool_policy",
        "toolPolicy.preapproved entries must be objects",
      );
    }
    if (entry.kind !== "mcp") {
      throw new RworkerMappingError(
        "invalid_tool_policy",
        'toolPolicy.preapproved entries must have kind "mcp"',
      );
    }
    const server = stringValue(entry.server);
    const tool = stringValue(entry.tool);
    if (server === undefined || tool === undefined) {
      throw new RworkerMappingError(
        "invalid_tool_policy",
        "toolPolicy.preapproved entries need string server and tool names",
      );
    }
    preapproved.push({ kind: "mcp", server, tool });
  }
  return { preapproved };
}

function validateInboundPersistence(persistence: ProviderPersistence): ProviderPersistence {
  if (!isRecord(persistence) || persistence.version !== 1) {
    throw new RworkerMappingError(
      "invalid_persistence",
      "persistence.version must be 1 for the rworker provider",
    );
  }
  if (!isRecord(persistence.data)) {
    throw new RworkerMappingError(
      "invalid_persistence",
      "persistence.data must be the rworker session handle object",
    );
  }
  const sessionId = nonEmptyString(persistence.data.sessionId);
  if (sessionId === undefined) {
    throw new RworkerMappingError(
      "invalid_persistence",
      "persistence.data.sessionId must be a non-empty string",
    );
  }
  let transcriptPath: string | undefined;
  if (hasOwn(persistence.data, "transcriptPath") && persistence.data.transcriptPath !== undefined) {
    if (typeof persistence.data.transcriptPath !== "string") {
      throw new RworkerMappingError(
        "invalid_persistence",
        "persistence.data.transcriptPath must be a string when present",
      );
    }
    transcriptPath = persistence.data.transcriptPath;
  }
  return {
    version: 1,
    data: {
      sessionId,
      ...(transcriptPath !== undefined ? { transcriptPath } : {}),
    },
  };
}

export interface SessionOpenMappingResult {
  frame: IpcFrame;
  models: ProviderModel[] | null;
}

export function buildSessionOpenFrame(
  input: Extract<ProviderInput, { type: "session.open" }>,
): SessionOpenMappingResult {
  const config: ProviderSessionConfig = input.config;
  const providerOptionsSource =
    config.providerOptions !== undefined ? config.providerOptions : config.settings;
  const models = extractModels(config.providerOptions, config.settings);
  const appendSystemPrompt = extractAppendSystemPrompt(config.providerOptions, config.settings);
  const providerOptions = normalizeProviderOptions(providerOptionsSource, {
    stripAppendSystemPrompt: true,
  });
  if (models.present && !hasOwn(providerOptions, "models")) {
    providerOptions.models = jsonClone(models.raw as JsonValue);
  }
  const toolPolicy = mapToolPolicy(config.toolPolicy);
  const mcpServers = mapMcpServers(config.mcpServers);
  const persistence =
    input.persistence !== undefined ? validateInboundPersistence(input.persistence) : undefined;

  const ipcConfig: Record<string, unknown> = {
    cwd: config.cwd,
    env: { ...config.env },
    mcpServers,
    providerOptions,
    persist: config.persist === true,
  };
  if (config.systemPrompt !== undefined) {
    ipcConfig.systemPrompt = config.systemPrompt;
  }
  if (appendSystemPrompt !== undefined) {
    ipcConfig.appendSystemPrompt = appendSystemPrompt;
  }
  if (toolPolicy !== undefined) {
    ipcConfig.toolPolicy = toolPolicy;
  }
  if (config.model !== undefined) {
    ipcConfig.model = config.model;
  }
  if (config.mode !== undefined) {
    ipcConfig.mode = config.mode;
  }
  if (config.thinkingOption !== undefined) {
    ipcConfig.thinkingOption = config.thinkingOption;
  }
  if (config.title !== undefined) {
    ipcConfig.title = config.title;
  }

  return {
    frame: {
      type: "session.open",
      requestId: input.requestId,
      sessionId: input.sessionId,
      config: ipcConfig,
      history: input.history,
      ...(persistence !== undefined ? { persistence } : {}),
    },
    models: models.present ? models.models : null,
  };
}

export interface ConfigChangesMappingResult {
  frame: IpcFrame;
  modelsChange:
    | { present: false }
    | { present: true; models: ProviderModel[] | null };
}

export function buildConfigChangesFrame(
  input: Extract<ProviderInput, { type: "session.configure" }>,
): ConfigChangesMappingResult {
  const changes: ProviderConfigChanges = input.changes;
  const ipcChanges: Record<string, unknown> = {};
  if (changes.model !== undefined) {
    ipcChanges.model = changes.model;
  }
  if (changes.mode !== undefined) {
    ipcChanges.mode = changes.mode;
  }
  if (changes.thinkingOption !== undefined) {
    ipcChanges.thinkingOption = changes.thinkingOption;
  }

  let modelsChange: ConfigChangesMappingResult["modelsChange"] = { present: false };
  const hasProviderOptions = changes.providerOptions !== undefined;
  const hasSettings = changes.settings !== undefined;
  if (hasProviderOptions || hasSettings) {
    const primary = hasProviderOptions ? changes.providerOptions : changes.settings;
    const fallback = hasProviderOptions ? changes.settings : undefined;
    const models = extractModels(primary, fallback);
    if (models.present) {
      modelsChange = { present: true, models: models.models };
    }
    const providerOptions = normalizeProviderOptions(primary, {
      stripAppendSystemPrompt: false,
    });
    if (models.present && !hasOwn(providerOptions, "models")) {
      providerOptions.models = jsonClone(models.raw as JsonValue);
    }
    ipcChanges.providerOptions = providerOptions;
  }

  return {
    frame: {
      type: "session.configure",
      requestId: input.requestId,
      sessionId: input.sessionId,
      changes: ipcChanges,
    },
    modelsChange,
  };
}

export function buildPromptFrame(
  input: Extract<ProviderInput, { type: "session.prompt" }>,
): { frame?: IpcFrame; failure?: { clientMessageId: string; error: ProviderError } } {
  const prompt: ProviderPrompt = input.prompt;
  const clientMessageId = prompt.clientMessageId;
  if (prompt.outputSchema !== undefined) {
    return {
      failure: {
        clientMessageId,
        error: {
          message: "rworker provider does not support prompt.output_schema",
          code: "unsupported_capability",
        },
      },
    };
  }
  if (prompt.delivery === "steer") {
    if (prompt.input.type !== "message") {
      return {
        failure: {
          clientMessageId,
          error: {
            message: "Steering only supports message prompts; commands cannot be steered",
            code: "unsupported_steer_input",
          },
        },
      };
    }
    return {
      frame: {
        type: "session.steer",
        sessionId: input.sessionId,
        clientMessageId,
        content: flattenContent(prompt.input.content),
      },
    };
  }

  const clearPendingPermissions = prompt.clearPendingPermissions === true;
  if (prompt.input.type === "command") {
    return {
      frame: {
        type: "session.prompt",
        sessionId: input.sessionId,
        clientMessageId,
        input: {
          type: "command",
          name: prompt.input.name,
          arguments: prompt.input.arguments,
        },
        clearPendingPermissions,
      },
    };
  }
  return {
    frame: {
      type: "session.prompt",
      sessionId: input.sessionId,
      clientMessageId,
      input: {
        type: "message",
        content: flattenContent(prompt.input.content),
      },
      clearPendingPermissions,
    },
  };
}

export type IpcContentBlock =
  | { type: "text"; text: string }
  | { type: "image"; data: string; mimeType: string };

function attachmentText(content: ProviderContent): string {
  const record = content as unknown as Record<string, unknown>;
  switch (content.type) {
    case "text": {
      const title = stringValue(record.title);
      const contextKind = stringValue(record.contextKind);
      const text = stringValue(record.text) ?? "";
      if (record.mimeType === undefined) {
        return text;
      }
      const label = contextKind ?? "attachment";
      return `[${label}${title ? `: ${title}` : ""}]\n${text}`;
    }
    case "uploaded_file": {
      const fileName = stringValue(record.fileName) ?? "file";
      const mimeType = stringValue(record.mimeType) ?? "application/octet-stream";
      const size = numberOf(record.size) ?? 0;
      const path = stringValue(record.path) ?? "";
      const id = stringValue(record.id) ?? "";
      return `[Uploaded file: ${fileName} (${mimeType}, ${size} bytes)]\npath: ${path}\nid: ${id}`;
    }
    case "forge_change_request": {
      const forge = stringValue(record.forge);
      const number = numberOf(record.number);
      const title = stringValue(record.title) ?? "Change request";
      const url = stringValue(record.url) ?? "";
      const body = stringValue(record.body);
      const projectPath = stringValue(record.projectPath);
      const baseRefName = stringValue(record.baseRefName);
      const headRefName = stringValue(record.headRefName);
      return [
        `[Change request${forge ? ` (${forge})` : ""} #${number ?? "?"}: ${title}](${url})`,
        ...(projectPath ? [`project: ${projectPath}`] : []),
        ...(baseRefName || headRefName
          ? [`branches: ${baseRefName ?? "?"} -> ${headRefName ?? "?"}`]
          : []),
        ...(body ? [body] : []),
      ].join("\n");
    }
    case "forge_issue": {
      const forge = stringValue(record.forge);
      const number = numberOf(record.number);
      const title = stringValue(record.title) ?? "Issue";
      const url = stringValue(record.url) ?? "";
      const body = stringValue(record.body);
      const projectPath = stringValue(record.projectPath);
      return [
        `[Issue${forge ? ` (${forge})` : ""} #${number ?? "?"}: ${title}](${url})`,
        ...(projectPath ? [`project: ${projectPath}`] : []),
        ...(body ? [body] : []),
      ].join("\n");
    }
    case "github_pr": {
      const number = numberOf(record.number);
      const title = stringValue(record.title) ?? "Pull request";
      const url = stringValue(record.url) ?? "";
      const body = stringValue(record.body);
      const baseRefName = stringValue(record.baseRefName);
      const headRefName = stringValue(record.headRefName);
      return [
        `[Pull request #${number ?? "?"}: ${title}](${url})`,
        ...(baseRefName || headRefName
          ? [`branches: ${baseRefName ?? "?"} -> ${headRefName ?? "?"}`]
          : []),
        ...(body ? [body] : []),
      ].join("\n");
    }
    case "github_issue": {
      const number = numberOf(record.number);
      const title = stringValue(record.title) ?? "Issue";
      const url = stringValue(record.url) ?? "";
      const body = stringValue(record.body);
      return [
        `[Issue #${number ?? "?"}: ${title}](${url})`,
        ...(body ? [body] : []),
      ].join("\n");
    }
    case "review": {
      const cwd = stringValue(record.cwd) ?? "";
      const mode = stringValue(record.mode) ?? "uncommitted";
      const baseRef = stringValue(record.baseRef);
      const comments = Array.isArray(record.comments) ? record.comments : [];
      const lines = [
        `[Code review: ${mode}${baseRef ? ` (base ${baseRef})` : ""}]`,
        `cwd: ${cwd}`,
        `comments: ${comments.length}`,
      ];
      for (const comment of comments) {
        if (!isRecord(comment)) {
          continue;
        }
        const filePath = stringValue(comment.filePath) ?? "";
        const side = stringValue(comment.side) ?? "new";
        const lineNumber = numberOf(comment.lineNumber);
        const body = stringValue(comment.body) ?? "";
        lines.push(`- ${filePath}:${lineNumber ?? "?"} (${side}): ${body}`);
        if (isRecord(comment.context)) {
          const hunkHeader = stringValue(comment.context.hunkHeader);
          if (hunkHeader) {
            lines.push(`  hunk: ${hunkHeader}`);
          }
          if (isRecord(comment.context.targetLine)) {
            const target = comment.context.targetLine;
            const content = stringValue(target.content);
            const newLine = numberOf(target.newLineNumber);
            const oldLine = numberOf(target.oldLineNumber);
            if (content !== undefined) {
              lines.push(
                `  line ${oldLine ?? "-"}/${newLine ?? "-"}: ${content}`,
              );
            }
          }
        }
      }
      return lines.join("\n");
    }
    default:
      return "";
  }
}

export function flattenContent(content: readonly ProviderContent[]): IpcContentBlock[] {
  const blocks: IpcContentBlock[] = [];
  for (const part of content) {
    if (part.type === "image") {
      blocks.push({ type: "image", data: part.data, mimeType: part.mimeType });
      continue;
    }
    const text = attachmentText(part);
    blocks.push({ type: "text", text });
  }
  return blocks;
}

export function buildApprovalResolveFrame(
  input: Extract<ProviderInput, { type: "session.permission" }>,
): IpcFrame {
  const response = input.response;
  const frame: IpcFrame = {
    type: "approval.resolve",
    sessionId: input.sessionId,
    permissionId: input.permissionId,
    decision: response.behavior === "allow" ? "allow" : "deny",
    interrupt: response.behavior === "deny" ? response.interrupt === true : false,
  };
  if (response.selectedActionId !== undefined) {
    frame.selectedActionId = response.selectedActionId;
  }
  if (response.behavior === "allow" && response.updatedInput !== undefined) {
    frame.updatedInput = jsonClone(response.updatedInput);
  }
  if (response.behavior === "deny" && response.message !== undefined) {
    frame.message = response.message;
  }
  return frame;
}

// ---------------------------------------------------------------------------
// Outbound IPC -> ProviderEvent mapping
// ---------------------------------------------------------------------------

export interface OutboundMappingContext {
  capabilities: readonly string[];
  modelsOverlay?: readonly ProviderModel[];
}

function mapError(value: unknown, fallbackMessage = "Unknown rworker error"): ProviderError {
  if (!isRecord(value)) {
    return { message: fallbackMessage };
  }
  const message = nonEmptyString(value.message) ?? fallbackMessage;
  const error: ProviderError = { message };
  const code = stringValue(value.code);
  if (code !== undefined) {
    error.code = code;
  }
  const diagnostic = stringValue(value.diagnostic);
  if (diagnostic !== undefined) {
    error.diagnostic = diagnostic;
  }
  return error;
}

function mapPersistenceOutbound(value: unknown): ProviderPersistence | null {
  if (!isRecord(value)) {
    return null;
  }
  const version = numberOf(value.version);
  if (
    version === undefined ||
    !Number.isInteger(version) ||
    version < 0 ||
    !hasOwn(value, "data")
  ) {
    return null;
  }
  return { version, data: jsonClone(value.data as JsonValue) };
}

function mapThinkingOption(value: unknown): ProviderThinkingOption | null {
  if (!isRecord(value)) {
    return null;
  }
  const id = nonEmptyString(value.id);
  const label = stringValue(value.label);
  if (id === undefined || label === undefined) {
    return null;
  }
  const option: ProviderThinkingOption = { id, label };
  const description = stringValue(value.description);
  if (description !== undefined) option.description = description;
  if (typeof value.isDefault === "boolean") option.isDefault = value.isDefault;
  if (isRecord(value.metadata)) option.metadata = jsonClone(value.metadata as Record<string, JsonValue>);
  return option;
}

function mapModel(value: unknown): ProviderModel | null {
  if (!isRecord(value)) {
    return null;
  }
  const id = nonEmptyString(value.id);
  const label = stringValue(value.label);
  if (id === undefined || label === undefined) {
    return null;
  }
  const model: ProviderModel = { id, label };
  if (Array.isArray(value.aliases)) {
    const aliases = value.aliases.filter((entry): entry is string => typeof entry === "string");
    model.aliases = aliases;
  }
  if (typeof value.isSelectable === "boolean") model.isSelectable = value.isSelectable;
  const description = stringValue(value.description);
  if (description !== undefined) model.description = description;
  if (typeof value.isDefault === "boolean") model.isDefault = value.isDefault;
  if (isRecord(value.metadata)) model.metadata = jsonClone(value.metadata as Record<string, JsonValue>);
  const contextWindowMaxTokens = numberOf(value.contextWindowMaxTokens);
  if (contextWindowMaxTokens !== undefined) model.contextWindowMaxTokens = contextWindowMaxTokens;
  if (Array.isArray(value.thinkingOptions)) {
    model.thinkingOptions = value.thinkingOptions
      .map(mapThinkingOption)
      .filter((entry): entry is ProviderThinkingOption => entry !== null);
  }
  const defaultThinkingOptionId = stringValue(value.defaultThinkingOptionId);
  if (defaultThinkingOptionId !== undefined) model.defaultThinkingOptionId = defaultThinkingOptionId;
  return model;
}

function mapMode(value: unknown): ProviderMode | null {
  if (!isRecord(value)) {
    return null;
  }
  const id = nonEmptyString(value.id);
  const label = stringValue(value.label);
  if (id === undefined || label === undefined) {
    return null;
  }
  const mode: ProviderMode = { id, label };
  const description = stringValue(value.description);
  if (description !== undefined) mode.description = description;
  const icon = stringValue(value.icon);
  if (icon !== undefined) mode.icon = icon;
  const colorTier = stringValue(value.colorTier);
  if (colorTier !== undefined) mode.colorTier = colorTier;
  const permissionTier = stringValue(value.permissionTier);
  if (
    permissionTier === "planning" ||
    permissionTier === "safe" ||
    permissionTier === "moderate" ||
    permissionTier === "dangerous"
  ) {
    mode.permissionTier = permissionTier;
  }
  if (typeof value.isUnattended === "boolean") mode.isUnattended = value.isUnattended;
  return mode;
}

function mapCommand(value: unknown): ProviderCommand | null {
  if (!isRecord(value)) {
    return null;
  }
  const name = nonEmptyString(value.name);
  const description = stringValue(value.description);
  if (name === undefined || description === undefined) {
    return null;
  }
  const command: ProviderCommand = { name, description };
  const argumentHint = stringValue(value.argumentHint);
  if (argumentHint !== undefined) command.argumentHint = argumentHint;
  if (value.kind === "skill" || value.kind === "command") {
    command.kind = value.kind;
  }
  return command;
}

function mapMetric(value: unknown): ProviderMetric | null {
  if (!isRecord(value)) {
    return null;
  }
  const label = stringValue(value.label);
  const displayValue = stringValue(value.value);
  if (label === undefined || displayValue === undefined) {
    return null;
  }
  const metric: ProviderMetric = { label, value: displayValue };
  if (
    value.tone === "default" ||
    value.tone === "ok" ||
    value.tone === "warning" ||
    value.tone === "danger"
  ) {
    metric.tone = value.tone;
  }
  return metric;
}

function mapMetrics(value: unknown): ProviderMetric[] {
  if (!Array.isArray(value)) {
    return [];
  }
  return value.map(mapMetric).filter((entry): entry is ProviderMetric => entry !== null);
}

function mapNotice(value: unknown): ProviderNotice | null {
  if (!isRecord(value)) {
    return null;
  }
  const id = nonEmptyString(value.id);
  const title = stringValue(value.title);
  if (id === undefined || title === undefined) {
    return null;
  }
  const severity =
    value.severity === "warning" || value.severity === "error" || value.severity === "info"
      ? value.severity
      : "info";
  const notice: ProviderNotice = { id, severity, title };
  const description = stringValue(value.description);
  if (description !== undefined) notice.description = description;
  if (typeof value.dismissed === "boolean") notice.dismissed = value.dismissed;
  return notice;
}

function mapUsage(value: unknown): ProviderUsage | null {
  if (!isRecord(value)) {
    return null;
  }
  const usage: ProviderUsage = {};
  const inputTokens = numberOf(value.inputTokens);
  if (inputTokens !== undefined) usage.inputTokens = inputTokens;
  const cachedInputTokens = numberOf(value.cachedInputTokens);
  if (cachedInputTokens !== undefined) usage.cachedInputTokens = cachedInputTokens;
  const outputTokens = numberOf(value.outputTokens);
  if (outputTokens !== undefined) usage.outputTokens = outputTokens;
  const totalCostUsd = numberOf(value.totalCostUsd);
  if (totalCostUsd !== undefined) usage.totalCostUsd = totalCostUsd;
  const contextWindowMaxTokens = numberOf(value.contextWindowMaxTokens);
  if (contextWindowMaxTokens !== undefined) usage.contextWindowMaxTokens = contextWindowMaxTokens;
  const totalContextTokens =
    numberOf(value.totalContextTokens) ?? numberOf(value.contextWindowUsedTokens);
  if (totalContextTokens !== undefined) usage.contextWindowUsedTokens = totalContextTokens;
  return usage;
}

function mapToolCallDetail(value: unknown): ProviderToolCallDetail {
  if (!isRecord(value)) {
    return { type: "plain_text", label: "tool", text: "" };
  }
  const type = stringValue(value.type);
  switch (type) {
    case "shell": {
      const detail: ProviderToolCallDetail = {
        type: "shell",
        command: stringValue(value.command) ?? "",
      };
      const cwd = stringValue(value.cwd);
      if (cwd !== undefined) detail.cwd = cwd;
      const output = stringValue(value.output);
      if (output !== undefined) detail.output = output;
      if (value.exitCode === null || typeof value.exitCode === "number") {
        detail.exitCode = value.exitCode;
      }
      return detail;
    }
    case "read": {
      const detail: ProviderToolCallDetail = {
        type: "read",
        filePath: stringValue(value.filePath) ?? "",
      };
      const content = stringValue(value.content);
      if (content !== undefined) detail.content = content;
      const offset = numberOf(value.offset);
      if (offset !== undefined) detail.offset = offset;
      const limit = numberOf(value.limit);
      if (limit !== undefined) detail.limit = limit;
      return detail;
    }
    case "edit": {
      const detail: ProviderToolCallDetail = {
        type: "edit",
        filePath: stringValue(value.filePath) ?? "",
      };
      const oldString = stringValue(value.oldString);
      if (oldString !== undefined) detail.oldString = oldString;
      const newString = stringValue(value.newString);
      if (newString !== undefined) detail.newString = newString;
      const unifiedDiff = stringValue(value.unifiedDiff);
      if (unifiedDiff !== undefined) detail.unifiedDiff = unifiedDiff;
      return detail;
    }
    case "write": {
      const detail: ProviderToolCallDetail = {
        type: "write",
        filePath: stringValue(value.filePath) ?? "",
      };
      const content = stringValue(value.content);
      if (content !== undefined) detail.content = content;
      return detail;
    }
    case "search": {
      const detail: ProviderToolCallDetail = {
        type: "search",
        query: stringValue(value.query) ?? "",
      };
      if (
        value.toolName === "search" ||
        value.toolName === "grep" ||
        value.toolName === "glob" ||
        value.toolName === "web_search"
      ) {
        detail.toolName = value.toolName;
      }
      const content = stringValue(value.content);
      if (content !== undefined) detail.content = content;
      if (Array.isArray(value.filePaths)) {
        detail.filePaths = value.filePaths.filter(
          (entry): entry is string => typeof entry === "string",
        );
      }
      const numFiles = numberOf(value.numFiles);
      if (numFiles !== undefined) detail.numFiles = numFiles;
      const numMatches = numberOf(value.numMatches);
      if (numMatches !== undefined) detail.numMatches = numMatches;
      const durationMs = numberOf(value.durationMs);
      if (durationMs !== undefined) detail.durationMs = durationMs;
      const durationSeconds = numberOf(value.durationSeconds);
      if (durationSeconds !== undefined) detail.durationSeconds = durationSeconds;
      if (typeof value.truncated === "boolean") detail.truncated = value.truncated;
      if (
        value.mode === "content" ||
        value.mode === "files_with_matches" ||
        value.mode === "count"
      ) {
        detail.mode = value.mode;
      }
      return detail;
    }
    case "plain_text": {
      const detail: ProviderToolCallDetail = { type: "plain_text" };
      const label = stringValue(value.label);
      if (label !== undefined) detail.label = label;
      const text = stringValue(value.text);
      if (text !== undefined) detail.text = text;
      if (
        value.icon === "wrench" ||
        value.icon === "square_terminal" ||
        value.icon === "eye" ||
        value.icon === "pencil" ||
        value.icon === "search" ||
        value.icon === "bot" ||
        value.icon === "sparkles" ||
        value.icon === "brain" ||
        value.icon === "mic_vocal"
      ) {
        detail.icon = value.icon;
      }
      return detail;
    }
    case "plan":
      return { type: "plan", text: stringValue(value.text) ?? "" };
    case "unknown":
      return {
        type: "unknown",
        input: jsonClone((value.input ?? null) as JsonValue),
        output: jsonClone((value.output ?? null) as JsonValue),
      };
    default:
      return { type: "unknown", input: null, output: jsonClone(value as JsonValue) };
  }
}

function mapPermissionAction(value: unknown): ProviderPermissionAction | null {
  if (!isRecord(value)) {
    return null;
  }
  const id = nonEmptyString(value.id);
  const label = stringValue(value.label);
  if (id === undefined || label === undefined) {
    return null;
  }
  if (value.behavior !== "allow" && value.behavior !== "deny") {
    return null;
  }
  const action: ProviderPermissionAction = { id, label, behavior: value.behavior };
  if (
    value.variant === "primary" ||
    value.variant === "secondary" ||
    value.variant === "danger"
  ) {
    action.variant = value.variant;
  }
  if (
    value.intent === "implement" ||
    value.intent === "implement_resume" ||
    value.intent === "dismiss"
  ) {
    action.intent = value.intent;
  }
  return action;
}

function mapPermissionRequest(value: unknown): ProviderPermissionRequest | null {
  if (!isRecord(value)) {
    return null;
  }
  const id = nonEmptyString(value.id);
  const name = stringValue(value.name);
  if (id === undefined || name === undefined) {
    return null;
  }
  const kind =
    value.kind === "tool" ||
    value.kind === "plan" ||
    value.kind === "question" ||
    value.kind === "mode" ||
    value.kind === "other"
      ? value.kind
      : "other";
  const request: ProviderPermissionRequest = { id, name, kind };
  if (isRecord(value.mcp)) {
    const server = stringValue(value.mcp.server);
    const tool = stringValue(value.mcp.tool);
    if (server !== undefined && tool !== undefined) {
      request.mcp = { server, tool };
    }
  }
  const title = stringValue(value.title);
  if (title !== undefined) request.title = title;
  const description = stringValue(value.description);
  if (description !== undefined) request.description = description;
  if (isRecord(value.input)) request.input = jsonClone(value.input as Record<string, JsonValue>);
  if (value.detail !== undefined) request.detail = mapToolCallDetail(value.detail);
  if (Array.isArray(value.suggestions)) {
    request.suggestions = value.suggestions
      .filter((entry): entry is Record<string, unknown> => isRecord(entry))
      .map((entry) => jsonClone(entry as Record<string, JsonValue>));
  }
  if (Array.isArray(value.actions)) {
    request.actions = value.actions
      .map(mapPermissionAction)
      .filter((entry): entry is ProviderPermissionAction => entry !== null);
  }
  if (isRecord(value.metadata)) {
    request.metadata = jsonClone(value.metadata as Record<string, JsonValue>);
  }
  return request;
}

function mapTimelineItem(value: unknown): ProviderTimelineItem | null {
  if (!isRecord(value)) {
    return null;
  }
  const type = stringValue(value.type);
  const id = nonEmptyString(value.id);
  if (type === undefined || id === undefined) {
    return null;
  }
  const base = {
    id,
    ...(value.revertToken !== undefined ? { revertToken: jsonClone(value.revertToken as JsonValue) } : {}),
  };
  switch (type) {
    case "user_message": {
      const text = stringValue(value.text);
      if (text === undefined) return null;
      const messageId = stringValue(value.messageId);
      const clientMessageId = stringValue(value.clientMessageId);
      return {
        ...base,
        type: "user_message",
        text,
        ...(messageId !== undefined ? { messageId } : {}),
        ...(clientMessageId !== undefined ? { clientMessageId } : {}),
      };
    }
    case "assistant_message": {
      const text = stringValue(value.text);
      if (text === undefined) return null;
      const messageId = stringValue(value.messageId);
      return {
        ...base,
        type: "assistant_message",
        text,
        ...(messageId !== undefined ? { messageId } : {}),
      };
    }
    case "reasoning": {
      const text = stringValue(value.text);
      if (text === undefined) return null;
      return { ...base, type: "reasoning", text };
    }
    case "tool_call": {
      const callId = nonEmptyString(value.callId);
      const name = stringValue(value.name);
      const status = value.status;
      if (
        callId === undefined ||
        name === undefined ||
        (status !== "running" &&
          status !== "completed" &&
          status !== "failed" &&
          status !== "canceled")
      ) {
        return null;
      }
      const item: Record<string, unknown> = {
        ...base,
        type: "tool_call",
        callId,
        name,
        detail: mapToolCallDetail(value.detail),
      };
      if (isRecord(value.mcp)) {
        const server = stringValue(value.mcp.server);
        const tool = stringValue(value.mcp.tool);
        if (server !== undefined && tool !== undefined) {
          item.mcp = { server, tool };
        }
      }
      if (isRecord(value.metadata)) {
        item.metadata = jsonClone(value.metadata as Record<string, JsonValue>);
      }
      item.status = status;
      if (status === "failed") {
        // Failed tool calls carry a JSON error value. Never drop the key.
        item.error =
          value.error === undefined || value.error === null
            ? { message: "Tool call failed" }
            : jsonClone(value.error as JsonValue);
      } else {
        // Paseo's ProviderTimelineItem schema requires an explicit `error: null`
        // for running, completed, and canceled tool calls.
        item.error = null;
      }
      return item as unknown as ProviderTimelineItem;
    }
    case "todo": {
      if (!Array.isArray(value.items)) return null;
      const items: Array<{
        text: string;
        completed: boolean;
        id?: string;
        status?: "pending" | "in_progress" | "completed";
        activeForm?: string;
      }> = [];
      for (const entry of value.items) {
        if (!isRecord(entry)) continue;
        const text = stringValue(entry.text);
        if (text === undefined) continue;
        const todoItem: {
          text: string;
          completed: boolean;
          id?: string;
          status?: "pending" | "in_progress" | "completed";
          activeForm?: string;
        } = {
          text,
          completed: entry.completed === true,
        };
        const itemId = stringValue(entry.id);
        if (itemId !== undefined) todoItem.id = itemId;
        if (
          entry.status === "pending" ||
          entry.status === "in_progress" ||
          entry.status === "completed"
        ) {
          todoItem.status = entry.status;
        }
        const activeForm = stringValue(entry.activeForm);
        if (activeForm !== undefined) todoItem.activeForm = activeForm;
        items.push(todoItem);
      }
      return { ...base, type: "todo", items };
    }
    case "error": {
      const message = stringValue(value.message);
      if (message === undefined) return null;
      return { ...base, type: "error", message };
    }
    case "notification": {
      const message = stringValue(value.message);
      if (message === undefined) return null;
      const level =
        value.level === "warning" || value.level === "error" || value.level === "info"
          ? value.level
          : "info";
      return { ...base, type: "notification", level, message };
    }
    default:
      return null;
  }
}

function mergeModelsWithOverlay(
  base: readonly ProviderModel[],
  overlay: readonly ProviderModel[] | undefined,
): ProviderModel[] {
  if (!overlay || overlay.length === 0) {
    return base.map((model) => ({ ...model }));
  }
  const result: ProviderModel[] = [];
  const overlayById = new Map(overlay.map((model) => [model.id, model]));
  const seen = new Set<string>();
  for (const model of base) {
    const replacement = overlayById.get(model.id);
    if (replacement) {
      result.push(replacement);
      seen.add(model.id);
    } else {
      result.push(model);
    }
  }
  for (const model of overlay) {
    if (!seen.has(model.id)) {
      result.push(model);
      seen.add(model.id);
    }
  }
  return result;
}

function sanitizeConfigProviderOptions(value: unknown): Record<string, JsonValue> | undefined {
  if (!isRecord(value)) {
    return undefined;
  }
  const result: Record<string, JsonValue> = {};
  for (const [key, entry] of Object.entries(value)) {
    if (entry === undefined || key === "apiKey") {
      continue;
    }
    result[key] = jsonClone(entry as JsonValue);
  }
  return result;
}

function mapConfigState(value: unknown, modelsOverlay?: readonly ProviderModel[]): ProviderConfigState {
  if (!isRecord(value)) {
    return {
      models: mergeModelsWithOverlay([], modelsOverlay),
      modes: [],
      thinkingOptions: [],
    };
  }
  const baseModels = Array.isArray(value.models)
    ? value.models.map(mapModel).filter((entry): entry is ProviderModel => entry !== null)
    : [];
  const models = mergeModelsWithOverlay(baseModels, modelsOverlay);
  const modes = Array.isArray(value.modes)
    ? value.modes.map(mapMode).filter((entry): entry is ProviderMode => entry !== null)
    : [];
  const thinkingOptions = Array.isArray(value.thinkingOptions)
    ? value.thinkingOptions
        .map(mapThinkingOption)
        .filter((entry): entry is ProviderThinkingOption => entry !== null)
    : [];
  const config: ProviderConfigState = { models, modes, thinkingOptions };
  const model = stringValue(value.model);
  if (model !== undefined) config.model = model;
  const mode = stringValue(value.mode);
  if (mode !== undefined) config.mode = mode;
  const thinkingOption = stringValue(value.thinkingOption);
  if (thinkingOption !== undefined) config.thinkingOption = thinkingOption;
  if (Array.isArray(value.controls)) {
    config.controls = value.controls.filter(isRecord).map((entry) => jsonClone(entry) as ProviderOptionControl);
  }
  const providerOptions = sanitizeConfigProviderOptions(value.providerOptions);
  if (providerOptions !== undefined) config.providerOptions = providerOptions;
  return config;
}

function mapCatalog(value: unknown): ProviderCatalog {
  if (!isRecord(value)) {
    return { models: [], modes: [] };
  }
  const models = Array.isArray(value.models)
    ? value.models.map(mapModel).filter((entry): entry is ProviderModel => entry !== null)
    : [];
  const modes = Array.isArray(value.modes)
    ? value.modes.map(mapMode).filter((entry): entry is ProviderMode => entry !== null)
    : [];
  const catalog: ProviderCatalog = { models, modes };
  if (Array.isArray(value.thinkingOptions)) {
    catalog.thinkingOptions = value.thinkingOptions
      .map(mapThinkingOption)
      .filter((entry): entry is ProviderThinkingOption => entry !== null);
  }
  const defaultModel = stringValue(value.defaultModel);
  if (defaultModel !== undefined) catalog.defaultModel = defaultModel;
  const defaultMode = stringValue(value.defaultMode);
  if (defaultMode !== undefined) catalog.defaultMode = defaultMode;
  const defaultThinkingOption = stringValue(value.defaultThinkingOption);
  if (defaultThinkingOption !== undefined) catalog.defaultThinkingOption = defaultThinkingOption;
  return catalog;
}

function mapSessionSummary(value: unknown): ProviderSessionSummary | null {
  if (!isRecord(value)) {
    return null;
  }
  const persistence = mapPersistenceOutbound(value.persistence);
  const cwd = stringValue(value.cwd);
  if (persistence === null || cwd === undefined) {
    return null;
  }
  const summary: ProviderSessionSummary = { persistence, cwd };
  const title = stringValue(value.title);
  if (title !== undefined) summary.title = title;
  const description = stringValue(value.description);
  if (description !== undefined) summary.description = description;
  const updatedAt = stringValue(value.updatedAt);
  if (updatedAt !== undefined) summary.updatedAt = updatedAt;
  return summary;
}

function mapIpcEvent(
  frame: IpcFrame,
  context: OutboundMappingContext,
): ProviderEvent | null {
  const sessionId = nonEmptyString(frame.sessionId);
  const payload = frame.payload;
  if (sessionId === undefined || !isRecord(payload)) {
    return null;
  }
  const kind = stringValue(payload.kind);
  if (kind === undefined) {
    return null;
  }
  switch (kind) {
    case "session.opened": {
      const negotiationSet = new Set(context.capabilities);
      const rawCapabilities = Array.isArray(payload.capabilities)
        ? payload.capabilities.filter((entry): entry is string => typeof entry === "string")
        : [];
      const capabilities =
        rawCapabilities.length > 0
          ? rawCapabilities.filter((entry) => negotiationSet.has(entry))
          : [...context.capabilities];
      const restoration = payload.restoration === "parent" ? "parent" : "core";
      const cwd = stringValue(payload.cwd) ?? "";
      const event: Extract<ProviderEvent, { type: "session.opened" }> = {
        type: "session.opened",
        sessionId,
        capabilities,
        restoration,
        cwd,
      };
      const requestId = stringValue(payload.requestId);
      if (requestId !== undefined) event.requestId = requestId;
      const persistence = mapPersistenceOutbound(payload.persistence);
      if (persistence !== null) event.persistence = persistence;
      const title = stringValue(payload.title);
      if (title !== undefined) event.title = title;
      const description = stringValue(payload.description);
      if (description !== undefined) event.description = description;
      return event;
    }
    case "session.config": {
      return {
        type: "session.config",
        sessionId,
        config: mapConfigState(payload.config, context.modelsOverlay),
      };
    }
    case "session.commands": {
      const commands = Array.isArray(payload.commands)
        ? payload.commands
            .map(mapCommand)
            .filter((entry): entry is ProviderCommand => entry !== null)
        : [];
      return { type: "session.commands", sessionId, commands };
    }
    case "session.ready": {
      const event: Extract<ProviderEvent, { type: "session.ready" }> = {
        type: "session.ready",
        sessionId,
      };
      const requestId = stringValue(payload.requestId);
      if (requestId !== undefined) event.requestId = requestId;
      return event;
    }
    case "session.persistence": {
      const persistence = mapPersistenceOutbound(payload.persistence);
      if (persistence === null) return null;
      return { type: "session.persistence", sessionId, persistence };
    }
    case "session.closed": {
      const event: Extract<ProviderEvent, { type: "session.closed" }> = {
        type: "session.closed",
        sessionId,
      };
      if (payload.error !== undefined) {
        event.error = mapError(payload.error);
      }
      return event;
    }
    case "session.runtime_failed": {
      return {
        type: "session.runtime_failed",
        sessionId,
        error: mapError(payload.error, "rworker runtime failed"),
      };
    }
    case "prompt.result": {
      const clientMessageId = nonEmptyString(payload.clientMessageId);
      const result = payload.result;
      if (clientMessageId === undefined || !isRecord(result)) {
        return null;
      }
      const resultType = stringValue(result.type);
      let mappedResult: Extract<ProviderEvent, { type: "session.prompt_result" }>["result"];
      if (resultType === "turn") {
        const turnId = nonEmptyString(result.turnId);
        if (turnId === undefined) return null;
        mappedResult = { type: "turn", turnId };
      } else if (resultType === "steer") {
        const turnId = nonEmptyString(result.turnId);
        if (turnId === undefined) return null;
        mappedResult = { type: "steer", turnId };
      } else if (resultType === "completed") {
        mappedResult = { type: "completed" };
      } else if (resultType === "failed") {
        mappedResult = { type: "failed", error: mapError(result.error) };
      } else {
        return null;
      }
      return { type: "session.prompt_result", sessionId, clientMessageId, result: mappedResult };
    }
    case "turn.state": {
      const turnId = nonEmptyString(payload.turnId);
      const state = payload.state;
      if (
        turnId === undefined ||
        (state !== "started" &&
          state !== "completed" &&
          state !== "failed" &&
          state !== "canceled")
      ) {
        return null;
      }
      const event: Extract<ProviderEvent, { type: "session.turn" }> = {
        type: "session.turn",
        sessionId,
        turnId,
        state,
      };
      if (payload.error !== undefined) event.error = mapError(payload.error);
      if (Array.isArray(payload.metrics)) {
        event.metrics = mapMetrics(payload.metrics);
      }
      return event;
    }
    case "usage": {
      const usage = mapUsage(payload.usage);
      if (usage === null) return null;
      const event: Extract<ProviderEvent, { type: "session.usage" }> = {
        type: "session.usage",
        sessionId,
        usage,
      };
      const turnId = stringValue(payload.turnId);
      if (turnId !== undefined) event.turnId = turnId;
      return event;
    }
    case "metrics": {
      if (!context.capabilities.includes("session.metrics")) {
        return null;
      }
      return {
        type: "session.metrics",
        sessionId,
        metrics: mapMetrics(payload.metrics),
      };
    }
    case "approval.request": {
      const request = mapPermissionRequest(payload.request);
      if (request === null) return null;
      return { type: "session.permission", sessionId, request };
    }
    case "approval.resolved": {
      const permissionId = nonEmptyString(payload.permissionId);
      if (permissionId === undefined) return null;
      return { type: "session.permission_resolved", sessionId, permissionId };
    }
    case "notice": {
      const notice = mapNotice(payload.notice);
      if (notice === null) return null;
      return { type: "session.notice", sessionId, notice };
    }
    case "timeline.item": {
      const item = mapTimelineItem(payload.item);
      if (item === null) return null;
      const event: Extract<ProviderEvent, { type: "timeline.item" }> = {
        type: "timeline.item",
        sessionId,
        item,
      };
      const timestamp = stringValue(frame.timestamp);
      if (timestamp !== undefined) event.timestamp = timestamp;
      return event;
    }
    default:
      return null;
  }
}

export function mapIpcOutbound(
  frame: IpcFrame,
  context: OutboundMappingContext,
): ProviderEvent | null {
  switch (frame.type) {
    case "initialized":
      return null;
    case "catalog": {
      const requestId = nonEmptyString(frame.requestId);
      if (requestId === undefined) return null;
      return { type: "catalog", requestId, catalog: mapCatalog(frame.catalog) };
    }
    case "sessions": {
      const requestId = nonEmptyString(frame.requestId);
      if (requestId === undefined) return null;
      const sessions = Array.isArray(frame.sessions)
        ? frame.sessions
            .map(mapSessionSummary)
            .filter((entry): entry is ProviderSessionSummary => entry !== null)
        : [];
      return { type: "sessions", requestId, sessions };
    }
    case "request.completed": {
      const requestId = nonEmptyString(frame.requestId);
      if (requestId === undefined) return null;
      return { type: "request.completed", requestId };
    }
    case "request.failed": {
      const requestId = nonEmptyString(frame.requestId);
      if (requestId === undefined) return null;
      return { type: "request.failed", requestId, error: mapError(frame.error) };
    }
    case "session.can_stop_runtime": {
      const requestId = nonEmptyString(frame.requestId);
      const sessionId = nonEmptyString(frame.sessionId);
      if (requestId === undefined || sessionId === undefined) return null;
      return {
        type: "session.can_stop_runtime",
        requestId,
        sessionId,
        canStop: frame.canStop === true,
      };
    }
    case "event":
      return mapIpcEvent(frame, context);
    default:
      return null;
  }
}

export { mapError as mapProviderError };
