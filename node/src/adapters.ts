import { describeAnthropic, describeGemini, describeOpenAI, geminiModel } from "./authorize.ts";
import { cloudOf, openAIRoute } from "./hosts.ts";
import type { ProviderAdapter } from "./wrap.ts";
import { usageFromAnthropic, usageFromGemini, usageFromOpenAI } from "./usage.ts";

type AnyRecord = Record<string, unknown>;
const rec = (v: unknown): AnyRecord | undefined => (v && typeof v === "object" ? (v as AnyRecord) : undefined);
/** The base URL of the client a resource belongs to (OpenAI's and Anthropic's, and their Bedrock, Azure and Vertex versions). */
const cloudOfClient = (resource: object) => cloudOf(rec(rec(resource)?._client)?.baseURL);
const str = (v: unknown): string | undefined => (typeof v === "string" && v ? v : undefined);

export const openaiAdapter: ProviderAdapter = {
  provider: "openai",
  methods: [
    ["chat", "completions", "create"],
    ["chat", "completions", "stream"],
    ["responses", "create"],
    ["responses", "stream"],
    ["embeddings", "create"],
    ["completions", "create"],
    ["responses", "compact"],
    ["beta", "responses", "create"],
    ["beta", "responses", "compact"],
    ["beta", "chat", "completions", "stream"], // openai v4 and v5
  ],
  helpers: [
    ["chat", "completions", "parse"],
    ["chat", "completions", "runTools"],
    ["responses", "parse"],
    ["beta", "chat", "completions", "parse"],
    ["beta", "chat", "completions", "runTools"],
  ],
  authorizes: [
    ["chat", "completions", "create"],
    ["chat", "completions", "stream"],
    ["beta", "chat", "completions", "stream"],
    ["responses", "create"],
    ["responses", "stream"],
    ["beta", "responses", "create"],
  ],
  // Billable calls that can't be authorized one attempt at a time yet. Refused under "enforce", never let past a budget.
  // Calls that only store data (threads, conversations and their items) cost nothing and pass.
  unauthorizable: [
    ["completions", "create"],
    ["embeddings", "create"],
    ["responses", "compact"],
    ["beta", "responses", "compact"],
    ["batches", "create"],
    ["images", "generate"],
    ["images", "edit"],
    ["images", "createVariation"],
    ["audio", "speech", "create"],
    ["audio", "transcriptions", "create"],
    ["audio", "translations", "create"],
    ["videos", "create"],
    ["beta", "threads", "createAndRun"],
    ["beta", "threads", "createAndRunPoll"],
    ["beta", "threads", "createAndRunStream"],
    ["beta", "threads", "runs", "create"],
    ["beta", "threads", "runs", "createAndPoll"],
    ["beta", "threads", "runs", "stream"],
    ["beta", "threads", "runs", "submitToolOutputs"],
    ["beta", "threads", "runs", "submitToolOutputsAndPoll"],
    ["beta", "threads", "runs", "submitToolOutputsStream"],
    ["beta", "realtime", "sessions", "create"],
    ["realtime", "clientSecrets", "create"],
    ["realtime", "calls", "accept"],
  ],
  route(thisArg) {
    const baseURL = rec(rec(thisArg)?._client)?.baseURL;
    return openAIRoute(typeof baseURL === "string" ? baseURL : undefined);
  },
  billedBy: cloudOfClient,
  describe(path, params, thisArg) {
    const baseURL = rec(rec(thisArg)?._client)?.baseURL;
    return describeOpenAI(path, params, typeof baseURL === "string" ? baseURL : undefined);
  },
  prepareParams(path, params) {
    // Chat completion streams only include usage when asked.
    if (path.includes("chat") && (params.stream === true || path[path.length - 1] === "stream")) {
      const so = rec(params.stream_options) ?? {};
      if (so.include_usage !== true) return { ...params, stream_options: { ...so, include_usage: true } };
    }
    return params;
  },
  usageFromResponse(_path, response) {
    return usageFromOpenAI(rec(response)?.usage);
  },
  usageFromChunk(_path, chunk) {
    const c = rec(chunk);
    if (!c) return null;
    // Chat completions: final chunk carries usage.
    if (c.usage) return usageFromOpenAI(c.usage);
    // Responses API streaming: response.completed event carries response.usage.
    if (c.type === "response.completed" || c.type === "response.incomplete") {
      return usageFromOpenAI(rec(c.response)?.usage);
    }
    return null;
  },
  isFinalUsage(chunk) {
    const c = rec(chunk);
    // Chat Completions: usage comes once, in the last chunk. Responses: with the finished response.
    return !!c && (!!c.usage || ((c.type === "response.completed" || c.type === "response.incomplete") && !!rec(c.response)?.usage));
  },
  modelFrom(value) {
    const v = rec(value);
    return str(v?.model) ?? str(rec(v?.response)?.model);
  },
  customerFromParams(params) {
    return str(params.user);
  },
  idFrom(value) {
    const v = rec(value);
    return str(v?.id) ?? str(rec(v?.response)?.id);
  },
};

export const anthropicAdapter: ProviderAdapter = {
  provider: "anthropic",
  methods: [
    ["messages", "create"],
    ["messages", "stream"],
    ["beta", "messages", "create"],
    ["beta", "messages", "stream"],
  ],
  helpers: [
    ["messages", "parse"],
    ["beta", "messages", "parse"],
    ["beta", "messages", "toolRunner"],
    ["beta", "messages", "thread"],
    ["beta", "messages", "_toolRunnerThread"], // how toolRunner() opens its conversation
  ],
  // Billable calls that can't be authorized one attempt at a time yet. Refused under "enforce", never let past a budget.
  unauthorizable: [
    ["messages", "batches", "create"],
    ["completions", "create"],
    ["beta", "messages", "toolRunner"],
    ["beta", "messages", "thread"],
    ["beta", "messages", "batches", "create"],
    ["beta", "sessions", "create"],
  ],
  authorizes: [
    ["messages", "create"],
    ["messages", "stream"],
    ["beta", "messages", "create"],
    ["beta", "messages", "stream"],
  ],
  billedBy: cloudOfClient,
  describe(_path, params) {
    return describeAnthropic(params);
  },
  usageFromResponse(_path, response) {
    return usageFromAnthropic(rec(response)?.usage);
  },
  usageFromChunk(_path, chunk) {
    const c = rec(chunk);
    if (!c) return null;
    // message_start carries input tokens; message_delta carries cumulative output tokens.
    if (c.type === "message_start") return usageFromAnthropic(rec(c.message)?.usage);
    if (c.type === "message_delta") return usageFromAnthropic(c.usage);
    return null;
  },
  isFinalUsage(chunk) {
    const c = rec(chunk);
    return c?.type === "message_delta" && !!c.usage;
  },
  modelFrom(value) {
    const v = rec(value);
    return str(v?.model) ?? str(rec(v?.message)?.model);
  },
  customerFromParams(params) {
    return str(rec(params.metadata)?.user_id);
  },
  idFrom(value) {
    const v = rec(value);
    return str(v?.id) ?? str(rec(v?.message)?.id);
  },
};

type AnyFn = (...args: unknown[]) => unknown;
const GEMINI_SEND = ["models", "generateContent"];
const GEMINI_STREAM = ["models", "generateContentStream"];

/**
 * Google's Gen AI SDK (@google/genai), for the Gemini API and Vertex AI.
 *
 * One generateContent() can send several billable requests: automatic function
 * calling loops until the model stops calling tools, and automatic continuation
 * follows the server's continuation tokens. So the wrapper stands in its own
 * Models (built from the SDK's own class, sharing the client's connection)
 * whose per-request methods are the ones observed, and gives chats that Models.
 * On an SDK without those methods, the public ones are observed instead.
 */
export const geminiAdapter: ProviderAdapter = {
  provider: "google",
  methods: [GEMINI_SEND, GEMINI_STREAM],
  authorizes: [GEMINI_SEND, GEMINI_STREAM],
  // Billable calls that can't be authorized one attempt at a time yet. Refused under "enforce", never let past a budget.
  unauthorizable: [
    ["models", "embedContent"],
    ["models", "generateImages"],
    ["models", "editImage"],
    ["models", "upscaleImage"],
    ["models", "recontextImage"],
    ["models", "segmentImage"],
    ["models", "generateVideos"],
    ["batches", "create"],
    ["batches", "createEmbeddings"],
    ["caches", "create"],
    ["live", "connect"],
    ["live", "music", "connect"],
    ["interactions", "create"],
  ],
  substitute(path, target, s) {
    const t = target as AnyRecord;
    if (path.length === 1 && path[0] === "models") {
      const proto = rec(Object.getPrototypeOf(target));
      const send = proto?.generateContentInternal;
      const stream = proto?.generateContentStreamInternal;
      if (typeof send !== "function" || typeof stream !== "function" || !t.apiClient) return undefined;
      const Models = target.constructor as new (apiClient: unknown) => AnyRecord;
      const models = new Models(t.apiClient);
      models.generateContentInternal = (...args: unknown[]) => s.intercept(GEMINI_SEND, models, send as AnyFn, args);
      models.generateContentStreamInternal = (...args: unknown[]) => s.intercept(GEMINI_STREAM, models, stream as AnyFn, args);
      return models;
    }
    if (path.length === 1 && path[0] === "chats") {
      // Chats send through the Models they were built with: give them the wrapped one.
      const Chats = target.constructor as new (models: unknown, apiClient: unknown) => object;
      return new Chats(rec(s.root())?.models, t.apiClient);
    }
    return undefined;
  },
  // Cost comes from the token counts, except Vertex provisioned throughput, which reports none (usageFromGemini).
  route: () => ({ provider: "google", reportsCost: true }),
  // The Gemini API and Vertex AI are both on the Google Cloud bill.
  billedBy: () => "gcp",
  describe(_path, params) {
    return describeGemini(params);
  },
  normalizeModel: geminiModel,
  usageFromResponse(_path, response) {
    return usageFromGemini(rec(response)?.usageMetadata);
  },
  usageFromChunk(_path, chunk) {
    return usageFromGemini(rec(chunk)?.usageMetadata);
  },
  isFinalUsage(chunk) {
    const c = rec(chunk);
    const candidates = c?.candidates;
    return !!c?.usageMetadata && Array.isArray(candidates) && candidates.some((x) => !!rec(x)?.finishReason);
  },
  modelFrom(value) {
    const m = str(rec(value)?.modelVersion);
    return m ? geminiModel(m) : undefined;
  },
  // Continuation hops can share one response ID, so it can't tell their events apart.
  idFrom: () => undefined,
};
