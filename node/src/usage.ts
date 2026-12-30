/**
 * Normalise provider response usage blocks into token counts.
 * Structural: no dependency on the openai or @anthropic-ai/sdk packages.
 */
export interface NormalisedUsage {
  /** All prompt tokens, including cache reads and writes. */
  inputTokens: number;
  outputTokens: number;
  /** Cache reads. */
  cachedInputTokens: number;
  /** Short cache writes: Anthropic's 5-minute and OpenAI's 30-minute. Google doesn't charge for writes. */
  cacheWriteTokens?: number;
  /** Long cache writes: Anthropic's 1-hour and OpenAI's 12-hour. */
  cacheWrite1hTokens?: number;
  /** The call's cost in US dollars, as the host reported it. Used only for hosts that report it (see hosts.ts). */
  reportedCostUsd?: number;
}

type AnyRecord = Record<string, unknown>;

function num(v: unknown): number {
  return typeof v === "number" && Number.isFinite(v) ? v : 0;
}

function rec(v: unknown): AnyRecord | undefined {
  return v && typeof v === "object" ? (v as AnyRecord) : undefined;
}

/**
 * OpenAI cache writes (GPT-5.6 and newer): cache_write_tokens, split into
 * 30-minute and 12-hour writes when the response says so. Without the split
 * every write is a 30-minute one, the default lifetime. Writes are already
 * inside the input total, like cache reads.
 */
function openAIWrites(details: AnyRecord | undefined): { cacheWriteTokens: number; cacheWrite1hTokens: number } {
  const total = num(details?.cache_write_tokens);
  const split = rec(details?.cache_write_tokens_details);
  const long = Math.min(total, num(split?.ttl_12h_tokens));
  return { cacheWriteTokens: total - long, cacheWrite1hTokens: long };
}

/**
 * The call's cost in US dollars, when the host puts it in the usage block. Read
 * from any response, used only for hosts known to report it (hosts.ts).
 */
export function reportedCostUsd(u: AnyRecord): number | undefined {
  const usd = (v: unknown, scale = 1) => (typeof v === "number" && Number.isFinite(v) && v >= 0 ? v / scale : undefined);
  // OpenRouter (and Nous): what was charged, in USD credits. With your own key (BYOK) the
  // provider also bills that key what the call cost upstream.
  const charged = usd(u.cost);
  if (charged !== undefined) return u.is_byok === true ? charged + (usd(rec(u.cost_details)?.upstream_inference_cost) ?? 0) : charged;
  // Perplexity: { currency: "USD", total_cost }.
  const perplexity = rec(u.cost);
  if (perplexity && (perplexity.currency === undefined || perplexity.currency === "USD")) {
    const total = usd(perplexity.total_cost);
    if (total !== undefined) return total;
  }
  // xAI: 1 USD = 10,000,000,000 ticks; the Responses API may give nano-dollars instead.
  return usd(u.cost_in_usd_ticks, 1e10) ?? usd(u.cost_in_nano_usd, 1e9);
}

const withCost = (n: NormalisedUsage, u: AnyRecord): NormalisedUsage => {
  const c = reportedCostUsd(u);
  return c === undefined ? n : { ...n, reportedCostUsd: c };
};

/** OpenAI: chat.completions, responses, embeddings, audio. */
export function usageFromOpenAI(usage: unknown): NormalisedUsage | null {
  const u = rec(usage);
  if (!u) return null;
  // Responses API
  if ("input_tokens" in u || "output_tokens" in u) {
    const details = rec(u.input_tokens_details);
    return withCost(
      {
        inputTokens: num(u.input_tokens),
        outputTokens: num(u.output_tokens),
        cachedInputTokens: num(details?.cached_tokens),
        ...openAIWrites(details),
      },
      u,
    );
  }
  // Chat Completions / Embeddings
  if ("prompt_tokens" in u || "completion_tokens" in u) {
    const details = rec(u.prompt_tokens_details);
    return withCost(
      {
        inputTokens: num(u.prompt_tokens),
        outputTokens: num(u.completion_tokens),
        cachedInputTokens: num(details?.cached_tokens),
        ...openAIWrites(details),
      },
      u,
    );
  }
  return null;
}

/**
 * Anthropic: messages. input_tokens excludes cache reads and writes, so we
 * add them back to get total prompt tokens (which is also what decides
 * long-context pricing). Cache writes are reported separately because they
 * cost more than plain input: 1.25x for 5-minute writes, 2x for 1-hour.
 */
export function usageFromAnthropic(usage: unknown): NormalisedUsage | null {
  const u = rec(usage);
  if (!u || !("input_tokens" in u || "output_tokens" in u)) return null;
  const cacheRead = num(u.cache_read_input_tokens);
  const cacheWrite = num(u.cache_creation_input_tokens);
  // Newer responses split writes by duration; older ones only give the total (5-minute).
  const write1h = Math.min(cacheWrite, num(rec(u.cache_creation)?.ephemeral_1h_input_tokens));
  return {
    inputTokens: num(u.input_tokens) + cacheRead + cacheWrite,
    outputTokens: num(u.output_tokens),
    cachedInputTokens: cacheRead,
    cacheWriteTokens: cacheWrite - write1h,
    cacheWrite1hTokens: write1h,
  };
}

/**
 * Google Gemini (generateContent, Gemini API and Vertex AI). promptTokenCount
 * already includes cached tokens. Thinking is billed as output, and the
 * prompts of Google's own tools (search results, code execution) as input, so
 * both are added in. Vertex provisioned throughput is paid for up front, not
 * per token: those calls are reported as costing nothing.
 */
export function usageFromGemini(usage: unknown): NormalisedUsage | null {
  const u = rec(usage);
  if (!u || !("promptTokenCount" in u || "candidatesTokenCount" in u || "totalTokenCount" in u)) return null;
  const n: NormalisedUsage = {
    inputTokens: num(u.promptTokenCount) + num(u.toolUsePromptTokenCount),
    outputTokens: num(u.candidatesTokenCount) + num(u.thoughtsTokenCount),
    cachedInputTokens: num(u.cachedContentTokenCount),
  };
  return u.trafficType === "PROVISIONED_THROUGHPUT" ? { ...n, reportedCostUsd: 0 } : n;
}

/** Merge a running total with a delta (streaming). */
export function mergeUsage(a: NormalisedUsage | null, b: NormalisedUsage | null): NormalisedUsage | null {
  if (!a) return b;
  if (!b) return a;
  return {
    inputTokens: Math.max(a.inputTokens, b.inputTokens),
    outputTokens: Math.max(a.outputTokens, b.outputTokens),
    cachedInputTokens: Math.max(a.cachedInputTokens, b.cachedInputTokens),
    cacheWriteTokens: Math.max(a.cacheWriteTokens ?? 0, b.cacheWriteTokens ?? 0),
    cacheWrite1hTokens: Math.max(a.cacheWrite1hTokens ?? 0, b.cacheWrite1hTokens ?? 0),
    ...(a.reportedCostUsd !== undefined || b.reportedCostUsd !== undefined
      ? { reportedCostUsd: Math.max(a.reportedCostUsd ?? 0, b.reportedCostUsd ?? 0) }
      : {}),
  };
}
