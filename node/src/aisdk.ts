/**
 * The Vercel AI SDK (`ai` v5, v6 and v7): its language and embedding models.
 *
 * A model object is what every AI SDK function calls (generateText, streamText,
 * generateObject, agents), once per step and once per retry, so watching the
 * model sees each billable request by itself. Structural: nothing is imported
 * from `ai` or its providers.
 */
import { anthropicAdapter, geminiAdapter, openaiAdapter } from "./adapters.ts";
import {
  type AttemptDescription,
  byteLength,
  fallbackModels,
  GEMINI_LIST_TIERS,
  GEMINI_THINKING_ALLOWANCE,
  geminiModel,
  OPENAI_LIST_TIERS,
  positiveInt,
  routerModels,
} from "./authorize.ts";
import { type Lancelot, LancelotBlockedError } from "./client.ts";
import { cloudOf, knownRoute, type OpenAIRoute } from "./hosts.ts";
import type { Cloud, WrapOptions } from "./types.ts";
import { mergeUsage, type NormalisedUsage, reportedCostUsd, usageFromGemini } from "./usage.ts";
import { type CallAttribution, intercept, type ProviderAdapter, REASONING_MODEL, type StreamWatch } from "./wrap.ts";

type AnyRecord = Record<string, unknown>;
type AnyFn = (...args: unknown[]) => unknown;

const rec = (v: unknown): AnyRecord | undefined => (v && typeof v === "object" ? (v as AnyRecord) : undefined);
const str = (v: unknown): string | undefined => (typeof v === "string" && v ? v : undefined);
const num = (v: unknown): number | undefined => (typeof v === "number" && Number.isFinite(v) ? v : undefined);

/** What a wrapped model stands in for, so wrapping it again replaces the wrapper instead of counting twice. */
const WRAPPED = Symbol("lancelot.model");

// ---------------------------------------------------------------------------
// Who serves and bills a model
// ---------------------------------------------------------------------------

interface Host extends OpenAIRoute {
  /** Whose API the requests follow: their raw stream chunks can be read, and their cost bounded. */
  format: "openai" | "anthropic" | "google" | "other";
  billedBy?: Cloud;
  /** The model maker's own API, at its list prices. */
  direct: boolean;
}

/** AI SDK provider names that differ from Lancelot's. */
const NAMES: Record<string, string> = { gateway: "vercel", togetherai: "together" };
const REPORTS_COST = new Set(["openrouter", "perplexity", "xai", "nous"]);

/** Where a provider's model sends its requests, when it says. */
function baseURL(model: AnyRecord): string | undefined {
  const config = rec(model.config);
  try {
    if (typeof config?.url === "function") return str((config.url as AnyFn)({ path: "", modelId: model.modelId }));
    return str(typeof config?.baseURL === "function" ? (config.baseURL as AnyFn)() : config?.baseURL);
  } catch {
    return undefined;
  }
}

/** Read from the model's provider name ("openai.responses", "amazon-bedrock", "gateway") and its base URL. */
function hostOf(model: AnyRecord): Host {
  const name = (str(model.provider) ?? "").toLowerCase();
  const head = name.split(".")[0] ?? "";
  const url = baseURL(model);
  const claude = name.includes("anthropic");

  if (/^(?:amazon-)?bedrock/.test(head)) {
    // Bedrock names the maker in the model ID: "us.anthropic.claude-sonnet-4-5-20250929-v1:0".
    const maker = claude ? "anthropic" : /(?:^|[./])(anthropic|openai)\./i.exec(String(model.modelId))?.[1]?.toLowerCase();
    return { provider: maker ?? "bedrock", reportsCost: false, format: claude ? "anthropic" : "other", billedBy: "aws", direct: false };
  }
  if (claude) {
    const vertex = name.includes("vertex");
    return {
      provider: "anthropic",
      reportsCost: false,
      format: "anthropic",
      billedBy: vertex ? "gcp" : cloudOf(url),
      direct: !!url && /^https:\/\/api\.anthropic\.com(?:\/|$)/i.test(url),
    };
  }
  if (head === "google") {
    // Provisioned throughput reports its own cost (none): see usageFromGemini.
    return { provider: "google", reportsCost: true, format: "google", billedBy: "gcp", direct: !!url && /^https:\/\/[a-z0-9.-]+\.googleapis\.com(?:\/|$)/i.test(url) };
  }
  // Other makers' models on Vertex AI: the server reads the maker from the model name.
  if (head.includes("vertex")) return { provider: "vertex", reportsCost: false, format: "other", billedBy: "gcp", direct: false };
  if (head === "azure") return { provider: "openai", reportsCost: false, format: "openai", billedBy: "azure", direct: false };

  const known = knownRoute(url);
  const provider = known?.provider ?? NAMES[head] ?? (head || "other");
  return {
    provider,
    reportsCost: known?.reportsCost ?? REPORTS_COST.has(provider),
    format: head === "openai" ? "openai" : "other",
    billedBy: cloudOf(url),
    direct: !!url && /^https:\/\/api\.openai\.com(?:\/|$)/i.test(url),
  };
}

// ---------------------------------------------------------------------------
// Usage
// ---------------------------------------------------------------------------

/**
 * Tokens from a model result's `usage`. v6 and v7 split it by kind and keep the
 * provider's own block in `raw`; v5 is flat, leaves the block in the provider
 * metadata, and for Claude (Bedrock too) counts input without the cache.
 */
export function usageFromAiSdk(usage: unknown, providerMetadata?: unknown): NormalisedUsage | null {
  const u = rec(usage);
  if (!u) return null;
  const metadata = Object.values(rec(providerMetadata) ?? {}).map(rec);
  const find = (key: string) => rec(metadata.find((m) => rec(m?.[key]))?.[key]);
  const raw = rec(u.raw) ?? find("usageMetadata") ?? find("usage") ?? {};
  if ("promptTokenCount" in raw) return usageFromGemini(raw);

  const input = rec(u.inputTokens);
  const output = rec(u.outputTokens);
  let total: number | undefined;
  let out: number | undefined;
  let read: number;
  let write: number;
  if (input || output) {
    total = num(input?.total);
    out = num(output?.total);
    read = num(input?.cacheRead) ?? 0;
    write = num(input?.cacheWrite) ?? 0;
  } else {
    total = num(u.inputTokens);
    out = num(u.outputTokens);
    read = num(u.cachedInputTokens) ?? 0;
    const apart = num(raw.cache_creation_input_tokens) ?? num(raw.cacheWriteInputTokens);
    write = apart ?? num(metadata.find((m) => num(m?.cacheWriteTokens) !== undefined)?.cacheWriteTokens) ?? 0;
    const withoutCache = apart !== undefined || "cache_read_input_tokens" in raw || rec(providerMetadata)?.bedrock !== undefined;
    if (withoutCache && total !== undefined) total += read + write;
  }
  const cost = reportedCostUsd(raw) ?? num(rec(rec(rec(providerMetadata)?.openrouter)?.usage)?.cost);
  if (total === undefined && out === undefined) return null;

  const long = Math.min(write, longCacheWrites(raw, find("usage")));
  return {
    inputTokens: total ?? 0,
    outputTokens: out ?? 0,
    cachedInputTokens: read,
    cacheWriteTokens: write - long,
    cacheWrite1hTokens: long,
    ...(cost !== undefined ? { reportedCostUsd: cost } : {}),
  };
}

/** The part of a call's cache writes kept for longer, which costs more: Anthropic's 1 hour, OpenAI's 12 hours, Bedrock's 1 hour. */
function longCacheWrites(raw: AnyRecord, metadata: AnyRecord | undefined): number {
  const anthropic = num(rec(raw.cache_creation)?.ephemeral_1h_input_tokens);
  const openai = num(rec(rec(raw.input_tokens_details ?? raw.prompt_tokens_details)?.cache_write_tokens_details)?.ttl_12h_tokens);
  const details = raw.cacheDetails ?? metadata?.cacheDetails;
  const bedrock = Array.isArray(details) ? details.reduce((n: number, d) => n + (rec(d)?.ttl === "1h" ? (num(rec(d)?.inputTokens) ?? 0) : 0), 0) : 0;
  return anthropic ?? openai ?? bedrock;
}

/** A stream part that ends a stream its provider never finished: whatever usage it has is partial. */
function cutOff(finishReason: unknown): boolean {
  const reason = rec(finishReason);
  if (reason) return reason.raw === undefined && ["other", "error", "unknown", "interrupted"].includes(String(reason.unified));
  return finishReason === "error" || finishReason === "unknown";
}

// ---------------------------------------------------------------------------
// What a call may cost at most (spending authorization)
// ---------------------------------------------------------------------------

/**
 * Provider options that can't push the cost past the ceiling, as BOUNDED_PARAMS
 * in authorize.ts is for requests. Any other option leaves a call unbounded.
 */
const OPTIONS: Record<"openai" | "anthropic" | "google", ReadonlySet<string>> = {
  openai: new Set([
    "forceReasoning", "include", "instructions", "logitBias", "logprobs", "maxCompletionTokens", "maxToolCalls", "metadata", "parallelToolCalls",
    "promptCacheKey", "promptCacheRetention", "reasoningEffort", "reasoningSummary", "safetyIdentifier", "serviceTier", "store",
    "strictJsonSchema", "structuredOutputs", "systemMessageMode", "textVerbosity", "truncation", "user",
  ]),
  anthropic: new Set([
    "anthropicBeta", "cacheControl", "contextManagement", "disableParallelToolUse", "effort", "includePings", "inferenceGeo", "mcpServers",
    "metadata", "midConversationSystemMessages", "sendReasoning", "serviceTier", "speed", "structuredOutputMode", "thinking", "toolStreaming",
  ]),
  google: new Set(["cacheControl", "labels", "mediaResolution", "responseModalities", "safetySettings", "serviceTier", "structuredOutputs", "thinkingConfig", "threshold"]),
};
const NAMESPACES = { openai: ["openai", "azure"], anthropic: ["anthropic"], google: ["google", "vertex", "googleVertex"] };

/**
 * The most thinking v7's `reasoning` setting adds on top of maxOutputTokens for
 * Claude models with a thinking budget (4.5 and earlier): their whole output limit.
 */
const CLAUDE_REASONING_ALLOWANCE = 64_000;
/** Claude 5 and later think without being asked, inside the output limit. */
const CLAUDE_THINKS = /claude-[a-z]+-(?:[5-9]|\d{2})(?!\d)/i;
/** Past this, Gemini may split one answer over several billed requests. */
const GEMINI_ONE_REQUEST = 65_536;

/** The provider options a model of this format reads, from every namespace it reads them under. */
function ownOptions(host: Host, model: AnyRecord, params: AnyRecord): AnyRecord {
  if (host.format === "other") return {};
  const all = rec(params.providerOptions) ?? {};
  const names = new Set([...NAMESPACES[host.format], (str(model.provider) ?? "").split(".")[0] ?? ""]);
  return Object.assign({}, ...[...names].map((n) => rec(all[n]) ?? {})) as AnyRecord;
}

const reasoningAsked = (params: AnyRecord) => params.reasoning != null && params.reasoning !== "none" && params.reasoning !== "provider-default";

/** The prompt without its media, which is counted (images) or leaves the call unbounded. */
class Prompt {
  images = 0;
  reason: string | undefined;
  constructor(private readonly storedItems: boolean) {}

  strip(messages: unknown): unknown {
    if (!Array.isArray(messages)) return messages;
    return messages.map((m) => {
      const content = rec(m)?.content;
      return Array.isArray(content) ? { ...(m as AnyRecord), content: content.map((p) => this.part(p)) } : m;
    });
  }

  private part(value: unknown): unknown {
    const p = rec(value);
    if (!p) return value;
    // OpenAI loads an item it stored by ID, whatever the prompt here says. Encrypted reasoning is sent, so it is counted.
    if (this.storedItems) {
      for (const o of Object.values(rec(p.providerOptions) ?? {})) {
        if (rec(o)?.itemId != null && !(p.type === "reasoning" && str(rec(o)?.reasoningEncryptedContent))) this.reason ??= "server_state";
      }
    }
    if (p.type === "tool-result") {
      const output = rec(p.output);
      if (output?.type !== "content" || !Array.isArray(output.value)) return p;
      return { ...p, output: { ...output, value: output.value.map((v) => this.part(v)) } };
    }
    switch (p.type) {
      case "text":
      case "reasoning":
      case "tool-call":
      case "tool-approval-request":
      case "tool-approval-response":
        return p;
      case "image-data":
      case "image-url":
      case "image-file-id":
        this.images++;
        return { type: p.type };
      case "file":
      case "reasoning-file":
      case "media": // v5, in tool results
      case "file-data": // v6, in tool results
      case "file-url":
      case "file-id":
        return this.media(p);
      default:
        this.reason ??= String(p.type).slice(0, 60);
        return { type: p.type };
    }
  }

  private media(p: AnyRecord): unknown {
    const type = String(p.mediaType ?? "").toLowerCase();
    if (type.startsWith("image")) this.images++;
    else this.reason ??= type.startsWith("audio") ? "audio" : type.startsWith("video") ? "video" : "documents"; // PDFs, text files, or no type
    return { type: p.type, mediaType: type };
  }
}

/** Why the provider options have no provable ceiling, or undefined. The same reasons as the describe functions in authorize.ts. */
function optionsReason(format: "openai" | "anthropic" | "google", o: AnyRecord): string | undefined {
  if (format === "openai") {
    if (o.previousResponseId != null || o.conversation != null) return "server_state";
    if (o.prediction != null) return "prediction";
    if (o.serviceTier != null && !OPENAI_LIST_TIERS.has(String(o.serviceTier))) return "service_tier";
  } else if (format === "anthropic") {
    if (Array.isArray(o.mcpServers) && o.mcpServers.length) return "mcp_servers";
    if (o.speed != null && o.speed !== "standard") return "fast_mode";
    if (o.inferenceGeo != null && o.inferenceGeo !== "global") return "inference_geo";
    const edits = rec(o.contextManagement)?.edits;
    if (o.contextManagement != null && !(Array.isArray(edits) && edits.every((e) => String(rec(e)?.type).startsWith("clear_")))) return "context_management";
  } else {
    if (o.cachedContent != null) return "cached_content";
    if (o.serviceTier != null && !GEMINI_LIST_TIERS.has(String(o.serviceTier).toLowerCase())) return "service_tier";
    if (Array.isArray(o.responseModalities) && o.responseModalities.some((m) => String(m).toUpperCase() !== "TEXT")) return "output_modalities";
  }
  for (const [k, v] of Object.entries(o)) if (v != null && !OPTIONS[format].has(k)) return k.slice(0, 60);
  return undefined;
}

/** The most output a call can be billed for, thinking included, or undefined without a limit. */
function outputLimit(host: Host, model: AnyRecord, params: AnyRecord, o: AnyRecord): number | undefined {
  const asked = positiveInt(params.maxOutputTokens);
  if (host.format === "openai") {
    const chat = positiveInt(o.maxCompletionTokens);
    return chat === undefined ? asked : Math.max(chat, asked ?? 0);
  }
  if (asked === undefined) return undefined;
  if (host.format === "anthropic") {
    // The provider package adds a thinking budget to max_tokens.
    const thinking = rec(o.thinking);
    if (thinking) return thinking.type === "enabled" ? asked + (positiveInt(thinking.budgetTokens) ?? 1_024) : asked;
    return reasoningAsked(params) && !CLAUDE_THINKS.test(String(model.modelId)) ? asked + CLAUDE_REASONING_ALLOWANCE : asked;
  }
  if (host.format === "google") {
    const budget = num(rec(o.thinkingConfig)?.thinkingBudget);
    return asked + (budget !== undefined && budget >= 0 ? Math.floor(budget) : GEMINI_THINKING_ALLOWANCE);
  }
  return asked;
}

/**
 * Describe one model call for authorization, from the AI SDK's own call options:
 * everything but media is measured in UTF-8 bytes, so the server's bound is a
 * true ceiling, and what has no provable ceiling makes the call unbounded.
 */
export function describeAiSdkCall(model: object, params: AnyRecord): AttemptDescription {
  const m = model as AnyRecord;
  const host = hostOf(m);
  const o = ownOptions(host, m, params);
  const stored = host.format === "openai" && String(m.provider).includes("responses") && o.store !== false;
  const prompt = new Prompt(stored);
  const { abortSignal: _signal, headers: _headers, includeRawChunks: _raw, ...sent } = params;
  const text = JSON.stringify({ ...sent, prompt: prompt.strip(params.prompt) });
  const tools = Array.isArray(params.tools) ? (params.tools as AnyRecord[]) : [];
  const max = outputLimit(host, m, params, o);

  const reason = ((): string | undefined => {
    if (prompt.reason) return prompt.reason;
    if (tools.some((t) => t?.type !== "function" && t?.id !== "openai.custom")) return "server_tools";
    if (host.format === "other") return undefined;
    // A proxy or a cloud may price differently. So may a model that doesn't say where it goes.
    if (!host.direct) return "base_url";
    if (host.format === "google" && (positiveInt(params.maxOutputTokens) ?? 0) > GEMINI_ONE_REQUEST) return "continuation";
    return optionsReason(host.format, o);
  })();

  const id = host.format === "google" ? geminiModel(String(m.modelId)) : String(m.modelId);
  const fallbacks = fallbackModels(id, servedModels(m, params));
  return {
    provider: host.provider,
    model: id,
    input_bytes: byteLength(text),
    images: prompt.images,
    messages: Array.isArray(params.prompt) ? params.prompt.length : 1,
    tools: tools.length > 0 || rec(params.responseFormat)?.type === "json",
    ...(max !== undefined ? { max_output_tokens: max } : {}),
    ...(fallbacks.length ? { fallback_models: fallbacks } : {}),
    ...(reason ? { unbounded_reason: reason } : {}),
  };
}

/** The models a router (Vercel AI Gateway, OpenRouter) may serve instead of the one asked for. */
function servedModels(model: AnyRecord, params: AnyRecord): unknown[] {
  const settings = rec(model.settings);
  const openrouter = rec(rec(params.providerOptions)?.openrouter);
  const list = (v: unknown): unknown[] => (Array.isArray(v) ? v : []);
  return [
    ...routerModels({ model: model.modelId, providerOptions: params.providerOptions, preset: openrouter?.preset }),
    ...list(openrouter?.models),
    ...list(settings?.models),
    ...list(rec(settings?.extraBody)?.models),
  ];
}

// ---------------------------------------------------------------------------
// The wrapper
// ---------------------------------------------------------------------------

/** The same stream, read through `watch`. Raw provider chunks are dropped when only Lancelot asked for them. */
function tap(stream: ReadableStream<unknown>, watch: StreamWatch, keepRaw: boolean): ReadableStream<unknown> {
  const reader = stream.getReader();
  return new ReadableStream<unknown>(
    {
      async pull(controller) {
        try {
          for (;;) {
            const r = await reader.read();
            if (r.done) {
              watch.finish();
              return controller.close();
            }
            watch.chunk(r.value);
            if (!keepRaw && rec(r.value)?.type === "raw") continue;
            return controller.enqueue(r.value);
          }
        } catch (e) {
          watch.finish();
          controller.error(e);
        }
      },
      cancel(reason) {
        watch.finish();
        return reader.cancel(reason);
      },
    },
    { highWaterMark: 0 },
  );
}

/** A copy of a provider's own model with some fields changed. undefined for a model that wouldn't read them (one built by middleware). */
function variant(model: object, fields: { modelId?: string; config?: AnyRecord }): object | undefined {
  const m = model as AnyRecord;
  const config = rec(m.config);
  if (!config || Object.getPrototypeOf(model) === Object.prototype) return undefined;
  if (fields.modelId !== undefined && config.requestModelId != null) return undefined; // sends another ID than its own
  const props: PropertyDescriptorMap = {};
  for (const [k, value] of Object.entries(fields)) props[k] = { value, enumerable: true, configurable: true, writable: true };
  return Object.create(model, props) as object;
}

const RAW: Partial<Record<Host["format"], ProviderAdapter>> = { openai: openaiAdapter, anthropic: anthropicAdapter, google: geminiAdapter };

function adapterFor(host: Host): ProviderAdapter {
  const raw = RAW[host.format];
  const name = (id: string) => (host.format === "google" ? geminiModel(id) : id);
  return {
    provider: host.provider,
    methods: [["doGenerate"], ["doStream"], ["doEmbed"]],
    authorizes: [["doGenerate"], ["doStream"]],
    route: () => ({ provider: host.provider, reportsCost: host.reportsCost }),
    billedBy: () => host.billedBy,
    modelOf: (model) => String((model as AnyRecord).modelId ?? ""),
    withModel: (model, modelId) => variant(model, { modelId }),
    normalizeModel: name,
    describe: (_path, params, model) => describeAiSdkCall(model, params),

    attributionFromParams(params): CallAttribution {
      const own = rec(rec(params.providerOptions)?.lancelot);
      return { customerId: str(own?.customerId), feature: str(own?.feature), workflow: str(own?.workflow), agentId: str(own?.agentId) };
    },
    customerFromParams(params) {
      const all = rec(params.providerOptions);
      return host.format === "openai" ? str(rec(all?.openai)?.user) : host.format === "anthropic" ? str(rec(rec(all?.anthropic)?.metadata)?.userId) : undefined;
    },

    prepareParams(path, params) {
      let out = params;
      const options = rec(params.providerOptions);
      if (options && "lancelot" in options) {
        // Ours, not the provider's: the customer ID goes no further.
        const { lancelot: _own, ...rest } = options;
        out = { ...out, providerOptions: rest };
      }
      // The provider's own chunks carry usage before the end, for a stream that is stopped early.
      if (path[0] === "doStream" && raw && out.includeRawChunks !== true) out = { ...out, includeRawChunks: true };
      return out;
    },

    capOutput(params, cap, model) {
      const m = model as AnyRecord;
      const o = ownOptions(host, m, params);
      const asked = num(params.maxOutputTokens);
      const capped = { ...params, maxOutputTokens: Math.min(asked ?? cap, cap) };
      if (host.format === "anthropic") {
        // Thinking counts toward the limit, so a cap could cut the thinking instead of the answer.
        const thinking = rec(o.thinking);
        const thinks = thinking ? thinking.type !== "disabled" : reasoningAsked(params) || CLAUDE_THINKS.test(String(m.modelId));
        return thinks ? params : capped;
      }
      if (host.format === "google") return rec(o.thinkingConfig)?.thinkingBudget === 0 ? capped : params;
      if (asked !== undefined) return capped;
      if (host.format !== "openai" || positiveInt(o.maxCompletionTokens) !== undefined) return params;
      return REASONING_MODEL.test(String(m.modelId)) || o.reasoningEffort != null || reasoningAsked(params) ? params : capped;
    },

    singleRequest(model) {
      const config = rec((model as AnyRecord).config);
      if (!config) return undefined;
      let sent = 0;
      const fetch = (...args: Parameters<typeof globalThis.fetch>) => {
        if (sent++ > 0) throw new LancelotBlockedError("", "authorization_unsupported", { detail: "continuation" });
        return ((config.fetch as typeof globalThis.fetch | undefined) ?? globalThis.fetch)(...args);
      };
      return variant(model, { config: { ...config, fetch } });
    },

    watchResponse(response, params, watch) {
      const stream = response.stream as ReadableStream<unknown> | undefined;
      if (typeof stream?.getReader !== "function") return undefined;
      return { ...response, stream: tap(stream, watch, params.includeRawChunks === true) };
    },
    usageFromResponse(path, response) {
      const r = rec(response);
      if (path[0] !== "doEmbed") {
        const usage = usageFromAiSdk(r?.usage, r?.providerMetadata);
        if (!raw || rec(rec(r?.usage)?.inputTokens)) return usage;
        // v5 leaves out OpenAI's cache writes and the tokens Google's tools add: only the body has them.
        // For Google it is the last body of a continued answer, so the larger figure counts.
        const body = raw.usageFromResponse(path, rec(r?.response)?.body);
        return host.format === "google" ? mergeUsage(usage, body) : (body ?? usage);
      }
      const tokens = num(rec(r?.usage)?.tokens);
      return tokens === undefined ? null : { inputTokens: tokens, outputTokens: 0, cachedInputTokens: 0 };
    },
    usageFromChunk(path, chunk) {
      const c = rec(chunk);
      if (c?.type === "raw") return raw?.usageFromChunk(path, c.rawValue) ?? null;
      if (c?.type !== "finish") return null;
      const usage = usageFromAiSdk(c.usage, c.providerMetadata);
      // v5 gives OpenAI's cache writes as one number, at most. The raw chunk before this one had them by lifetime.
      return usage && host.format === "openai" && !rec(rec(c.usage)?.inputTokens) ? { ...usage, cacheWriteTokens: 0 } : usage;
    },
    isFinalUsage(chunk) {
      const c = rec(chunk);
      return c?.type === "finish" && !cutOff(c.finishReason) && !!usageFromAiSdk(c.usage, c.providerMetadata);
    },
    modelFrom(value) {
      const v = rec(value);
      const id = str(v?.type === "response-metadata" ? v.modelId : rec(v?.response)?.modelId);
      // Vercel AI Gateway may answer without the vendor ("gpt-5-mini"); the model asked for names it.
      return id && !(host.provider === "vercel" && !id.includes("/")) ? name(id) : undefined;
    },
    idFrom(value) {
      if (host.format === "google") return undefined; // continued answers can share one response ID
      const v = rec(value);
      return str(v?.type === "response-metadata" ? v.id : rec(v?.response)?.id);
    },
  };
}

/** What a model of each kind is called with, by its shape. Image, speech and transcription models have a doGenerate too, but not these. */
function callsOf(model: AnyRecord): string[] | null {
  if (typeof model.doGenerate === "function" && typeof model.doStream === "function" && "supportedUrls" in model) return ["doGenerate", "doStream"];
  return typeof model.doEmbed === "function" ? ["doEmbed"] : null;
}

/** See wrapModel in index.ts. */
export function wrapAiSdkModel<T extends object>(lc: Lancelot, model: T, options: WrapOptions<AnyRecord>): T {
  if (typeof model === "string") {
    throw new TypeError(`Lancelot: wrapModel() takes a model object, not "${model as string}". Use gateway("${model as string}") from the AI SDK, or your provider's model.`);
  }
  const m = model as unknown as AnyRecord & { [WRAPPED]?: { model: T; options: WrapOptions<AnyRecord> } };
  const inner = m?.[WRAPPED];
  if (inner) return wrapAiSdkModel(lc, inner.model, { ...inner.options, ...options });
  const names = m && callsOf(m);
  if (!names) throw new TypeError("Lancelot: wrapModel() takes an AI SDK language or embedding model. Report images, speech and video with lc.trackCost().");

  const adapter = adapterFor(hostOf(m));
  const enforce = options.enforceFlags ?? lc.flagsEnabled;
  const calls = new Map<PropertyKey, AnyFn>(
    names.map((name) => [
      name,
      async (...args: unknown[]) => {
        if (name === "doEmbed" && lc.authorizationMode === "enforce") throw new LancelotBlockedError("", "authorization_unsupported", { detail: name });
        return intercept(lc, adapter, options, enforce, [name], model, m[name] as AnyFn, args);
      },
    ]),
  );
  return new Proxy(model, {
    get(target, prop) {
      if (prop === WRAPPED) return { model, options };
      // Vercel Workflow rebuilds a model it recognizes by its class, without the wrapper: it gets a plain object to refuse instead.
      if (prop === "constructor") return Object;
      const value: unknown = calls.get(prop) ?? Reflect.get(target, prop);
      return typeof value === "function" && !calls.has(prop) ? value.bind(target) : value;
    },
  });
}
