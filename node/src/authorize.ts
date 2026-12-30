/**
 * Phase 2A spending authorization (pilot). Off unless you turn it on.
 *
 * - "shadow": every Anthropic Messages, OpenAI Chat Completions, OpenAI
 *   Responses and Gemini generateContent call is also checked against your
 *   budgets in the background. Nothing waits on it and nothing is blocked;
 *   Lancelot records what would have been refused.
 * - "enforce": each billable attempt asks Lancelot first and runs only when
 *   every applicable budget has room. If Lancelot can't answer in time, a
 *   hard budget refuses (and a cold start, before Lancelot has ever answered,
 *   counts as hard); a best-effort budget lets the call through.
 *
 * Retries are safe: a retried check reuses its key and nonce and gets the
 * original answer; a permission is used for one dispatch only, and one that
 * arrives after the SDK gave up is released (verified non-use).
 */

export type AuthorizationMode = "off" | "shadow" | "enforce";

type AnyRecord = Record<string, unknown>;

/** What the server needs to price a request's ceiling. Never the request's content. */
export type AttemptDescription = {
  provider: string;
  model: string;
  input_bytes: number;
  images: number;
  messages: number;
  tools: boolean;
  max_output_tokens?: number;
  unbounded_reason?: string;
  /** Models a router may serve instead, in order (OpenRouter's "models"): an agent's model rule must allow each. */
  fallback_models?: string[];
};

/** A spend approval request (Phase 2B), as the authorize answer and GET /api/v1/approvals/{id} give it. */
export type ApprovalInfo = {
  id: string;
  status: string;
  scope: "call" | "run";
  thresholdUsd: number | null;
  requestedUsd: number | null;
  runSpentUsd: number | null;
  approvedUpToUsd: number | null;
  expiresAt: string | null;
  url: string | null;
  /** The agent's reason on the request and the step it named: the first given. Null when it has none. */
  requestReason: string | null;
  step: string | null;
};

const num = (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? v : null);

export function approvalInfo(j: unknown): ApprovalInfo | null {
  if (!j || typeof j !== "object") return null;
  const a = j as AnyRecord;
  if (typeof a.id !== "string") return null;
  return {
    id: a.id,
    status: typeof a.status === "string" ? a.status : "pending",
    scope: a.scope === "run" ? "run" : "call",
    thresholdUsd: num(a.threshold_usd),
    requestedUsd: num(a.requested_usd),
    runSpentUsd: num(a.run_spent_usd),
    approvedUpToUsd: num(a.approved_up_to_usd),
    expiresAt: typeof a.expires_at === "string" ? a.expires_at : null,
    url: typeof a.url === "string" ? a.url : null,
    requestReason: typeof a.request_reason === "string" && a.request_reason ? a.request_reason : null,
    step: typeof a.step === "string" && a.step ? a.step : null,
  };
}

/** The longest reason and step a check carries (MAX_REQUEST_REASON and MAX_REQUEST_STEP on the server). */
export const MAX_REQUEST_REASON = 500;
export const MAX_REQUEST_STEP = 120;

/**
 * A reason or step as the server takes it: one line, trimmed, cut to `max` without splitting a
 * character. Undefined when nothing is left. Keep in step with _one_line in the Python SDK.
 */
export function oneLine(value: unknown, max: number): string | undefined {
  if (typeof value !== "string") return undefined;
  let s = value.replace(/[\s\p{Cc}]+/gu, " ").trim().slice(0, max);
  const last = s.charCodeAt(s.length - 1);
  if (last >= 0xd800 && last <= 0xdbff) s = s.slice(0, -1);
  s = s.trim();
  return s || undefined;
}

export type AuthorizationContext = {
  agentId?: string;
  runId?: string;
  workflow?: string;
  customerId?: string;
  /** Why the agent needs the money and at which step, for the person asked to approve a held call. */
  reason?: string;
  step?: string;
};

export type AuthorizationAnswer =
  | {
      kind: "answer";
      /** hold: over the agent's approval threshold. Nothing was reserved; retry once a person approves. */
      decision: "allow" | "refuse" | "hold";
      authorizationId?: string;
      reason?: string | null;
      detail?: string;
      /** For a model rule's refusal: the model refused ("provider/model"), a fallback perhaps. */
      refusedModel?: string;
      limiting?: AnyRecord | null;
      offline?: "allow" | "refuse";
      approval?: ApprovalInfo | null;
      latencyMs: number;
    }
  | { kind: "duplicate" | "conflict"; reason?: string; latencyMs: number }
  /** The call needs a person's approval and was sent with no reason: nothing was reserved, and no one was asked. */
  | { kind: "reason_required"; latencyMs: number }
  | { kind: "unavailable"; latencyMs: number; error: string };

const encoder = typeof TextEncoder === "function" ? new TextEncoder() : null;
export const byteLength = (s: string) => (encoder ? encoder.encode(s).length : s.length * 4);

type Counts = { images: number; documents: number; unknownImages: number };

const IMAGE_SOURCES = new Set(["base64", "url", "file"]);

/**
 * Request parameters that can't push the cost past the ceiling. Anything else
 * (a parameter newer than this SDK, or one that adds tokens or changes the
 * price: compaction, fallbacks, threads, containers) has no ceiling we can prove.
 */
const BOUNDED_PARAMS = new Set([
  "model", "max_tokens", "messages", "system", "tools", "tool_choice", "thinking", "stream", "stop_sequences",
  "temperature", "top_p", "top_k", "metadata", "cache_control", "service_tier", "betas", "diagnostics",
  "output_config", "output_format", "speed", "inference_geo", "mcp_servers", "context_management", "user_profile_id", "workspace_id",
]);

/** Why a request has no provable ceiling, or undefined. */
function unboundedReason(params: AnyRecord, tools: AnyRecord[], counts: Counts): string | undefined {
  if (counts.documents > 0) return "documents";
  if (counts.unknownImages > 0) return "image_source";
  if (tools.some((t) => typeof t?.type === "string" && t.type !== "custom")) return "server_tools";
  if (Array.isArray(params.mcp_servers) && params.mcp_servers.length) return "mcp_servers";
  // Both cost more than the list price: fast mode 2x, US-only inference 1.1x.
  if (params.speed != null && params.speed !== "standard") return "fast_mode";
  if (params.inference_geo != null && params.inference_geo !== "global") return "inference_geo";
  const config = params.output_config as AnyRecord | null | undefined;
  for (const [k, v] of Object.entries(config && typeof config === "object" ? config : {})) {
    if (v != null && k !== "effort" && k !== "format") return `output_config.${k}`.slice(0, 60);
  }
  // Clearing old tool results or thinking only shrinks the prompt; anything else there (compaction) is extra billed work.
  const edits = (params.context_management as AnyRecord | null | undefined)?.edits;
  if (params.context_management != null && !(Array.isArray(edits) && edits.every((e) => String((e as AnyRecord)?.type).startsWith("clear_")))) {
    return "context_management";
  }
  for (const [k, v] of Object.entries(params)) if (v != null && !BOUNDED_PARAMS.has(k)) return k.slice(0, 60);
  return undefined;
}

/** Blocks carrying binary data are counted separately (images) or make the request unbounded (documents). */
function stripBinary(value: unknown, counts: Counts): unknown {
  if (Array.isArray(value)) return value.map((v) => stripBinary(v, counts));
  if (!value || typeof value !== "object") return value;
  const v = value as AnyRecord;
  // A tool call's input is the model's own JSON, whatever its fields are called: always counted as text.
  if (v.type === "tool_use") return v;
  if (v.type === "image") {
    if (IMAGE_SOURCES.has(String((v.source as AnyRecord | undefined)?.type))) counts.images++;
    else counts.unknownImages++;
    return { type: "image" };
  }
  if (v.type === "document" || v.type === "search_result" || v.type === "container_upload") {
    counts.documents++;
    return { type: v.type };
  }
  const out: AnyRecord = {};
  for (const [k, x] of Object.entries(v)) out[k] = stripBinary(x, counts);
  return out;
}

/**
 * Describe an Anthropic Messages request for authorization. Everything but
 * image data is counted in UTF-8 bytes: a token is never shorter than a byte,
 * so the server's bound is a true ceiling. Parts with no ceiling the SDK can
 * prove make the request unbounded (see unboundedReason).
 */
export function describeAnthropic(params: AnyRecord): AttemptDescription {
  const counts: Counts = { images: 0, documents: 0, unknownImages: 0 };
  const messages = Array.isArray(params.messages) ? params.messages : [];
  const tools = Array.isArray(params.tools) ? (params.tools as AnyRecord[]) : [];
  const text = JSON.stringify({ ...params, messages: stripBinary(messages, counts) });
  const config = params.output_config as AnyRecord | null | undefined;
  const unbounded = unboundedReason(params, tools, counts);
  return {
    provider: "anthropic",
    model: String(params.model ?? ""),
    input_bytes: byteLength(text),
    images: counts.images,
    messages: messages.length,
    // Structured outputs add a system prompt too, like tools do.
    tools: tools.length > 0 || config?.format != null || params.output_format != null,
    ...(typeof params.max_tokens === "number" && params.max_tokens > 0 ? { max_output_tokens: Math.floor(params.max_tokens) } : {}),
    ...(unbounded ? { unbounded_reason: unbounded } : {}),
  };
}

type OpenAICounts = { images: number; documents: number; unknownImages: number; audio: number; references: number };

/** Chat Completions parameters that can't push the cost past the ceiling (see BOUNDED_PARAMS). */
const OPENAI_CHAT_PARAMS = new Set([
  "model", "models", "messages", "max_completion_tokens", "max_tokens", "n", "tools", "tool_choice", "parallel_tool_calls",
  "functions", "function_call", "response_format", "reasoning_effort", "verbosity", "temperature", "top_p",
  "frequency_penalty", "presence_penalty", "seed", "stop", "logprobs", "top_logprobs", "logit_bias", "metadata",
  "store", "user", "safety_identifier", "prompt_cache_key", "prompt_cache_retention", "stream", "stream_options",
  "service_tier", "modalities",
]);

/** Responses parameters that can't push the cost past the ceiling. */
const OPENAI_RESPONSES_PARAMS = new Set([
  "model", "models", "input", "instructions", "max_output_tokens", "tools", "tool_choice", "parallel_tool_calls", "reasoning",
  "text", "truncation", "include", "metadata", "store", "stream", "stream_options", "temperature", "top_p",
  "top_logprobs", "user", "safety_identifier", "prompt_cache_key", "prompt_cache_retention", "service_tier", "max_tool_calls",
]);

/** Tiers billed at the list price or less. Priority and scale cost more. */
export const OPENAI_LIST_TIERS = new Set(["auto", "default", "flex"]);

/** OpenAI parts carrying binary data or content stored elsewhere: images are counted, the rest make the request unbounded. */
function stripOpenAI(value: unknown, counts: OpenAICounts): unknown {
  if (Array.isArray(value)) return value.map((v) => stripOpenAI(v, counts));
  if (!value || typeof value !== "object") return value;
  const v = value as AnyRecord;
  switch (v.type) {
    case "image_url": {
      const url = (v.image_url as AnyRecord | undefined)?.url;
      if (typeof url === "string" && url) counts.images++;
      else counts.unknownImages++;
      return { type: v.type };
    }
    case "input_image":
      if ((typeof v.image_url === "string" && v.image_url) || (typeof v.file_id === "string" && v.file_id)) counts.images++;
      else counts.unknownImages++;
      return { type: v.type };
    case "file":
    case "input_file":
      counts.documents++;
      return { type: v.type };
    case "input_audio":
      counts.audio++;
      return { type: v.type };
    case "item_reference":
      counts.references++;
      return { type: v.type };
    case "reasoning":
      // Sent back by ID alone, OpenAI loads the stored reasoning and bills it as input: unseen here.
      if (!(typeof v.encrypted_content === "string" && v.encrypted_content)) counts.references++;
      break;
  }
  const out: AnyRecord = {};
  for (const [k, x] of Object.entries(v)) {
    // A chat message that points back at earlier audio output.
    if (k === "audio" && x && typeof x === "object" && typeof (x as AnyRecord).id === "string") counts.references++;
    out[k] = stripOpenAI(x, counts);
  }
  return out;
}

/** The most fallback models a check carries (MAX_FALLBACK_MODELS on the server). */
export const MAX_FALLBACK_MODELS = 50;

/**
 * OpenRouter's fallback list ("models"), cleaned: the models it may serve instead of `model`, in order,
 * each once. A longer list keeps its first entries and "unknown" in the last place, which an agent's
 * model rule refuses as model_unknown: every model the router may serve is checked, or the call is.
 */
export function fallbackModels(model: string, models: unknown): string[] {
  if (!Array.isArray(models)) return [];
  const out: string[] = [];
  for (const m of models) {
    if (typeof m !== "string") continue;
    const name = m.trim().slice(0, 200);
    if (name && name !== model && !out.includes(name)) out.push(name);
  }
  return out.length > MAX_FALLBACK_MODELS ? [...out.slice(0, MAX_FALLBACK_MODELS - 1), "unknown"] : out;
}

/**
 * Every model a router may serve instead of "model", from the request body: OpenRouter's and Vercel AI
 * Gateway's "models", and Vercel's providerOptions.gateway.models. An OpenRouter preset
 * ("preset", or "@preset/" in the model) can carry its own list, unseen here: it adds "unknown", which an
 * agent's model rule refuses as model_unknown. Keep in step with _router_models in the Python SDK.
 */
export function routerModels(params: AnyRecord): unknown[] {
  const gateway = ((params.providerOptions as AnyRecord | null | undefined)?.gateway ?? null) as AnyRecord | null;
  const out = [...(Array.isArray(params.models) ? params.models : []), ...(Array.isArray(gateway?.models) ? gateway.models : [])];
  if (params.preset != null || (typeof params.model === "string" && params.model.includes("@preset/"))) out.push("unknown");
  return out;
}

export const positiveInt = (v: unknown): number | undefined => (typeof v === "number" && Number.isFinite(v) && v >= 1 ? Math.floor(v) : undefined);

/**
 * Describe an OpenAI Chat Completions or Responses request for authorization,
 * like describeAnthropic. The output limit is the request's own
 * (max_completion_tokens, max_tokens or max_output_tokens, reasoning included),
 * times n for Chat Completions; without one the request has no ceiling.
 * `baseURL` is the client's: anything but OpenAI's own API may price differently.
 */
export function describeOpenAI(path: string[], params: AnyRecord, baseURL?: string): AttemptDescription {
  const responses = path.includes("responses");
  const counts: OpenAICounts = { images: 0, documents: 0, unknownImages: 0, audio: 0, references: 0 };
  const field = responses ? "input" : "messages";
  const items = params[field];
  const list = Array.isArray(items) ? items : items == null ? [] : [items];
  const text = JSON.stringify({ ...params, [field]: stripOpenAI(items, counts) });
  const tools = Array.isArray(params.tools) ? (params.tools as AnyRecord[]) : [];
  const format = responses ? (params.text as AnyRecord | null | undefined)?.format : params.response_format;

  let max: number | undefined;
  if (responses) max = positiveInt(params.max_output_tokens);
  else {
    const limit = positiveInt(params.max_completion_tokens) ?? positiveInt(params.max_tokens);
    max = limit === undefined ? undefined : limit * (positiveInt(params.n) ?? 1);
  }

  const reason = ((): string | undefined => {
    if (counts.documents > 0) return "documents";
    if (counts.audio > 0) return "audio";
    if (counts.references > 0) return "server_state";
    if (counts.unknownImages > 0) return "image_source";
    if (tools.some((t) => t?.type !== "function" && t?.type !== "custom")) return "server_tools";
    if (baseURL && !/^https:\/\/api\.openai\.com(\/|$)/i.test(baseURL)) return "base_url";
    if (params.service_tier != null && !OPENAI_LIST_TIERS.has(String(params.service_tier))) return "service_tier";
    if (responses) {
      if (params.previous_response_id != null || params.conversation != null) return "server_state";
      if (params.prompt != null) return "stored_prompt";
      if (params.background === true) return "background";
    } else {
      if (params.web_search_options != null) return "server_tools";
      if (params.audio != null || (Array.isArray(params.modalities) && params.modalities.includes("audio"))) return "audio";
      if (params.prediction != null) return "prediction";
    }
    const known = responses ? OPENAI_RESPONSES_PARAMS : OPENAI_CHAT_PARAMS;
    for (const [k, v] of Object.entries(params)) if (v != null && !known.has(k)) return k.slice(0, 60);
    return undefined;
  })();

  // A router serves the first of its fallback list when the request names no "model".
  const listed = routerModels(params);
  const model = String(params.model || (typeof listed[0] === "string" ? listed[0] : ""));
  const fallbacks = fallbackModels(model, listed);
  return {
    provider: "openai",
    model,
    input_bytes: byteLength(text),
    images: counts.images,
    ...(fallbacks.length ? { fallback_models: fallbacks } : {}),
    messages: list.length + (responses && params.instructions != null ? 1 : 0),
    tools: tools.length > 0 || (Array.isArray(params.functions) && params.functions.length > 0) || (format != null && (format as AnyRecord).type !== "text"),
    ...(max !== undefined ? { max_output_tokens: max } : {}),
    ...(reason ? { unbounded_reason: reason } : {}),
  };
}

/** "models/gemini-2.5-flash" and Vertex's "publishers/google/models/gemini-2.5-flash" are priced as "gemini-2.5-flash". */
export function geminiModel(model: string): string {
  const i = model.lastIndexOf("models/");
  return i >= 0 ? model.slice(i + "models/".length) : model;
}

/** Generation settings that can't push a Gemini request past its ceiling; the rest are checked below or make it unbounded. */
const GEMINI_CONFIG = new Set([
  "systemInstruction",
  "temperature",
  "topP",
  "topK",
  "candidateCount",
  "maxOutputTokens",
  "stopSequences",
  "responseLogprobs",
  "logprobs",
  "presencePenalty",
  "frequencyPenalty",
  "seed",
  "responseMimeType",
  "responseSchema",
  "responseJsonSchema",
  "tools",
  "toolConfig",
  "safetySettings",
  "labels",
  "thinkingConfig",
  "mediaResolution",
  "serviceTier",
  "responseModalities",
]);
/** The Google SDK's own options: never sent as billed input. */
const GEMINI_CLIENT_OPTIONS = new Set(["httpOptions", "abortSignal", "automaticFunctionCalling", "shouldReturnHttpResponse"]);
/** Standard, or cheaper (flex): the list price is a ceiling. */
export const GEMINI_LIST_TIERS = new Set(["unspecified", "standard", "flex"]);
/**
 * Thinking a request may add to its output when it sets no thinkingBudget: a Gemini model's whole output budget.
 * Google doesn't say whether maxOutputTokens counts thinking on generateContent, so the ceiling adds it.
 */
export const GEMINI_THINKING_ALLOWANCE = 65_536;

type GeminiCounts = { images: number; documents: number; audio: number; video: number; callable: number };

function geminiMedia(v: unknown, counts: GeminiCounts): AnyRecord {
  const media = (v && typeof v === "object" ? v : {}) as AnyRecord;
  const mime = String(media.mimeType ?? media.mime_type ?? "").toLowerCase();
  if (mime.startsWith("image/")) counts.images += 1;
  else if (mime.startsWith("audio/")) counts.audio += 1;
  else if (mime.startsWith("video/")) counts.video += 1;
  else counts.documents += 1; // PDFs, text files, or no type: no ceiling the SDK can prove
  return { mimeType: mime };
}

/** Media is counted (images) or makes the request unbounded; its data is never measured as text. */
function stripGemini(value: unknown, counts: GeminiCounts): unknown {
  if (Array.isArray(value)) return value.map((v) => stripGemini(v, counts));
  if (!value || typeof value !== "object") return value;
  const o = value as AnyRecord;
  // A CallableTool: only seen when the SDK's function-calling loop can't be checked one request at a time.
  if (typeof o.callTool === "function" && typeof o.tool === "function") {
    counts.callable += 1;
    return {};
  }
  const out: AnyRecord = {};
  for (const [k, v] of Object.entries(o)) {
    if (k === "inlineData" || k === "inline_data" || k === "fileData" || k === "file_data") out[k] = geminiMedia(v, counts);
    else {
      if ((k === "videoMetadata" || k === "video_metadata") && v != null) counts.video += 1;
      out[k] = stripGemini(v, counts);
    }
  }
  return out;
}

/**
 * Describe a Google Gemini generateContent request (Gemini API or Vertex AI) for
 * authorization, like describeOpenAI: the contents and every setting are measured in
 * UTF-8 bytes, images counted, other media unbounded. The output limit is the request's
 * maxOutputTokens plus its thinkingBudget, or GEMINI_THINKING_ALLOWANCE when it sets none;
 * without maxOutputTokens the request has no ceiling.
 */
export function describeGemini(params: AnyRecord): AttemptDescription {
  const config = params.config && typeof params.config === "object" ? (params.config as AnyRecord) : {};
  const counts: GeminiCounts = { images: 0, documents: 0, audio: 0, video: 0, callable: 0 };
  const sent: AnyRecord = {};
  for (const [k, v] of Object.entries(config)) if (v != null && !GEMINI_CLIENT_OPTIONS.has(k)) sent[k] = v;
  const contents = params.contents;
  const text = JSON.stringify({ contents: stripGemini(contents, counts), config: stripGemini(sent, counts) }) ?? "";
  const list = Array.isArray(contents) ? contents : contents == null ? [] : [contents];
  const tools = Array.isArray(config.tools) ? (config.tools as unknown[]) : [];

  const thinking = (config.thinkingConfig && typeof config.thinkingConfig === "object" ? config.thinkingConfig : {}) as AnyRecord;
  const budget = thinking.thinkingBudget;
  const allowance = typeof budget === "number" && Number.isFinite(budget) && budget >= 0 ? Math.floor(budget) : GEMINI_THINKING_ALLOWANCE;
  const limit = positiveInt(config.maxOutputTokens);

  const reason = ((): string | undefined => {
    if (counts.callable > 0) return "automatic_function_calling";
    if (counts.documents > 0) return "documents";
    if (counts.audio > 0) return "audio";
    if (counts.video > 0) return "video";
    for (const t of tools) {
      if (!t || typeof t !== "object") continue;
      for (const [k, v] of Object.entries(t as AnyRecord)) {
        if (v == null || k === "functionDeclarations") continue;
        return k === "mcpServers" ? "mcp_servers" : "server_tools";
      }
    }
    if (config.cachedContent != null) return "cached_content";
    if (config.candidateCount != null && config.candidateCount !== 1) return "candidate_count";
    if (config.serviceTier != null && !GEMINI_LIST_TIERS.has(String(config.serviceTier).toLowerCase())) return "service_tier";
    const modalities = config.responseModalities;
    if (Array.isArray(modalities) && modalities.some((m) => String(m).toUpperCase() !== "TEXT")) return "output_modalities";
    for (const [k, v] of Object.entries(config)) if (v != null && !GEMINI_CONFIG.has(k) && !GEMINI_CLIENT_OPTIONS.has(k)) return k.slice(0, 60);
    for (const [k, v] of Object.entries(params)) if (v != null && k !== "model" && k !== "contents" && k !== "config") return k.slice(0, 60);
    return undefined;
  })();

  return {
    provider: "google",
    model: geminiModel(String(params.model ?? "")),
    input_bytes: byteLength(text),
    images: counts.images,
    messages: list.length + (config.systemInstruction != null ? 1 : 0),
    tools: tools.length > 0 || config.responseSchema != null || config.responseJsonSchema != null,
    ...(limit !== undefined ? { max_output_tokens: limit + allowance } : {}),
    ...(reason ? { unbounded_reason: reason } : {}),
  };
}

export function newAttemptId(): string {
  const c = (globalThis as { crypto?: { randomUUID?: () => string } }).crypto;
  if (c?.randomUUID) return c.randomUUID();
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 12)}-${Math.random().toString(36).slice(2, 12)}`;
}

type AskOptions = {
  /** Release the permission if no answer comes in time. Off when the call runs anyway. */
  releaseOnGiveUp?: boolean;
  /** Shadow mode: the call runs whatever the answer, so live budgets are only simulated. */
  observe?: boolean;
};

type Post = (path: string, body: unknown, timeoutMs: number) => Promise<Response>;

/** Talks to /api/v1/authorize, /release and /settle. Never throws into the app. */
export class Authorizer {
  /** What to do for a scope when Lancelot can't answer, from its last answer. Empty on a cold start. */
  private offline = new Map<string, "allow" | "refuse">();

  /** Requests still on their way, so shutdown() can wait for them. */
  private readonly pending = new Set<Promise<unknown>>();

  constructor(
    private readonly post: Post,
    private readonly timeoutMs: number,
    private readonly onError: (e: Error) => void,
  ) {}

  private track<T>(p: Promise<T>): Promise<T> {
    const settled: Promise<unknown> = p.then(
      () => this.pending.delete(settled),
      () => this.pending.delete(settled),
    );
    this.pending.add(settled);
    return p;
  }

  /** Wait for checks, releases and settlements in flight. Each has its own timeout, so this always returns. */
  async drain(): Promise<void> {
    while (this.pending.size) await Promise.all([...this.pending]);
  }

  private scopeKey(ctx: AuthorizationContext) {
    return ctx.agentId ?? "";
  }

  /** On an outage: allow only if Lancelot said so for this scope; a cold start counts as hard. */
  offlineAllows(ctx: AuthorizationContext): boolean {
    return this.offline.get(this.scopeKey(ctx)) === "allow";
  }

  /**
   * Ask for permission for one attempt. One retry with the same key and nonce on a network error, within the timeout.
   * If the answer never arrives in time, the permission is released in case the server granted it anyway.
   */
  authorize(
    key: string,
    nonce: string,
    d: AttemptDescription,
    ctx: AuthorizationContext,
    opts: AskOptions = {},
  ): Promise<AuthorizationAnswer> {
    return this.track(this.ask(key, nonce, d, ctx, opts));
  }

  private async ask(
    key: string,
    nonce: string,
    d: AttemptDescription,
    ctx: AuthorizationContext,
    opts: AskOptions,
  ): Promise<AuthorizationAnswer> {
    const started = Date.now();
    const reason = oneLine(ctx.reason, MAX_REQUEST_REASON);
    const step = oneLine(ctx.step, MAX_REQUEST_STEP);
    const body = {
      key,
      nonce,
      ...d,
      // Cut to the same lengths as the call's event, so both name the same agent, run and customer.
      ...(ctx.agentId ? { agent_id: String(ctx.agentId).slice(0, 100) } : {}),
      ...(ctx.runId ? { run_id: String(ctx.runId).slice(0, 200) } : {}),
      ...(ctx.workflow ? { workflow: String(ctx.workflow).slice(0, 100) } : {}),
      ...(ctx.customerId ? { customer_id: String(ctx.customerId).slice(0, 200) } : {}),
      ...(opts.observe ? { observe: true } : {}),
      ...(reason ? { request_reason: reason } : {}),
      ...(step ? { step } : {}),
      // This SDK gives reasons: a call that needs a person and has none is answered 400, never held without one.
      ...(opts.observe ? {} : { reason_required: true }),
    };
    let lastError = "unavailable";
    for (let attempt = 0; attempt < 2; attempt++) {
      const left = this.timeoutMs - (Date.now() - started);
      if (left <= 50) break;
      try {
        const res = await this.post("/api/v1/authorize", body, left);
        const latencyMs = Date.now() - started;
        const json = (await res.json().catch(() => ({}))) as AnyRecord;
        if (res.status === 409) {
          return { kind: json.decision === "conflict" ? "conflict" : "duplicate", reason: String(json.reason ?? ""), latencyMs };
        }
        // An answer, not an outage: the call is refused whatever the scope does offline.
        if (res.status === 400 && json.error === "reason_required") return { kind: "reason_required", latencyMs };
        if (!res.ok || (json.decision !== "allow" && json.decision !== "refuse" && json.decision !== "hold")) {
          // A key that can send usage but not authorize spending (its scope is ingest). Not an outage, but treated
          // as one, like a rejected key: a hard budget refuses, a best-effort one lets the call run. Say what is wrong.
          lastError =
            res.status === 403 && json.error === "insufficient_scope"
              ? `this API key cannot authorize spending: its scope is ${String(json.scope ?? "too narrow")} and ${String(json.required ?? "runtime")} is needed. Create a runtime key in Lancelot's Settings`
              : `authorize ${res.status}`;
          if (res.status >= 500) continue;
          break;
        }
        if (json.offline === "allow" || json.offline === "refuse") this.offline.set(this.scopeKey(ctx), json.offline);
        return {
          kind: "answer",
          decision: json.decision,
          authorizationId: typeof json.authorization_id === "string" ? json.authorization_id : undefined,
          reason: (json.reason as string | null) ?? null,
          detail: typeof json.detail === "string" ? json.detail : undefined,
          ...(typeof json.refused_model === "string" ? { refusedModel: json.refused_model } : {}),
          limiting: (json.limiting as AnyRecord | null) ?? null,
          offline: json.offline as "allow" | "refuse" | undefined,
          approval: approvalInfo(json.approval),
          latencyMs,
        };
      } catch (e) {
        lastError = e instanceof Error ? e.message : String(e);
      }
    }
    // Gave up: whatever the server may have granted is released (this attempt never dispatches).
    // In shadow, and for a best-effort budget in an outage, the call runs anyway: its event settles the grant instead.
    if (opts.releaseOnGiveUp !== false) this.releaseSoon(key, nonce);
    this.onError(new Error(`authorization unavailable: ${lastError}`));
    return { kind: "unavailable", latencyMs: Date.now() - started, error: lastError };
  }

  /** Verified non-use. Safe to send before the grant lands: Lancelot then never grants it. Retried once if it didn't get through. */
  releaseSoon(key: string, nonce: string): void {
    const once = async () => {
      try {
        const res = await this.post("/api/v1/authorize/release", { key, nonce }, 5_000);
        return res.status;
      } catch {
        return 0;
      }
    };
    void this.track(once()).then((status) => {
      if (status === 200) return;
      const t = setTimeout(() => void once(), 5_000);
      if (typeof t === "object" && t && "unref" in t) (t as { unref(): void }).unref();
    });
  }

  /** Settle explicitly: cost known (a rejected request costs 0), or unknown (settles at the maximum). Retried once. */
  settle(key: string, costUsd: number | undefined, latencyMs?: number): void {
    const s: AnyRecord = { key };
    if (costUsd !== undefined) s.cost_usd = costUsd;
    if (latencyMs !== undefined) s.latency_ms = Math.round(latencyMs);
    const send = async () => {
      for (let attempt = 0; ; attempt++) {
        try {
          const res = await this.post("/api/v1/settle", { settlements: [s] }, 5_000);
          if (res.ok) return;
          throw new Error(`settle ${res.status}`);
        } catch (e) {
          // Not settled: the money stays held and turns unresolved, never free.
          if (attempt >= 1) return this.onError(e instanceof Error ? e : new Error(String(e)));
        }
      }
    };
    void this.track(send());
  }
}

/** Provider statuses that mean the request was rejected before any work: not billed. Anything else after dispatch stays unresolved. */
export function rejectedBeforeWork(error: unknown): boolean {
  const e = error as { status?: unknown; statusCode?: unknown } | null | undefined;
  const status = e?.status ?? e?.statusCode; // the AI SDK's errors call it statusCode
  return typeof status === "number" && [400, 401, 403, 404, 413, 422, 429].includes(status);
}
