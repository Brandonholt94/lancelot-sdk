import { anthropicAdapter, geminiAdapter, openaiAdapter } from "./adapters.ts";
import { wrapAiSdkModel } from "./aisdk.ts";
import { Lancelot, LancelotBlockedError, LancelotHeldError } from "./client.ts";
import type { LancelotOptions, WrapOptions } from "./types.ts";
import { wrapClient } from "./wrap.ts";

export { Lancelot, LancelotBlockedError, LancelotHeldError };
export type { ApprovalStatus, BlockedReason } from "./client.ts";
export { DEFAULT_BREAKER } from "./guard.ts";
export { describeAnthropic, describeGemini, describeOpenAI } from "./authorize.ts";
export type { ApprovalInfo, AuthorizationMode, AttemptDescription } from "./authorize.ts";
export type {
  Cloud,
  Attribution,
  ConfirmedBy,
  CostEvent,
  CustomerFlags,
  LancelotOptions,
  Outcome,
  OutcomeDetails,
  Owner,
  OwnerType,
  Provider,
  RunHandle,
  RunOptions,
  UsageEvent,
  WrapOptions,
} from "./types.ts";
export { usageFromAnthropic, usageFromGemini, usageFromOpenAI } from "./usage.ts";
export { LancelotTracingProcessor } from "./openai-agents.ts";
export type { AgentsSpan, AgentsTrace, OpenAIAgentsProcessorOptions } from "./openai-agents.ts";

type AnyRecord = Record<string, unknown>;

/**
 * Wrap an OpenAI client. Pass a customer ID (or a function that derives one
 * from the call params). Falls back to the `user` param if you already set it.
 *
 *   const openai = lc.wrapOpenAI(new OpenAI(), { customerId: user.id, feature: "chat" })
 */
export function wrapOpenAI<T extends object>(lc: Lancelot, client: T, options: WrapOptions<AnyRecord> = {}): T {
  return wrapClient(lc, client, openaiAdapter, options);
}

/**
 * Wrap an Anthropic client. Falls back to `metadata.user_id` if you already set it.
 *
 *   const anthropic = lc.wrapAnthropic(new Anthropic(), { customerId: user.id })
 */
export function wrapAnthropic<T extends object>(lc: Lancelot, client: T, options: WrapOptions<AnyRecord> = {}): T {
  return wrapClient(lc, client, anthropicAdapter, options);
}

/**
 * Wrap a Google Gen AI client (@google/genai), for the Gemini API or Vertex AI.
 * Every request is recorded, including each one that function calling or
 * continuation sends inside a single generateContent(), and chats.
 *
 *   const ai = lc.wrapGemini(new GoogleGenAI({}), { customerId: user.id })
 */
export function wrapGemini<T extends object>(lc: Lancelot, client: T, options: WrapOptions<AnyRecord> = {}): T {
  return wrapClient(lc, client, geminiAdapter, options);
}

/**
 * Wrap a Vercel AI SDK model (`ai` v5, v6 or v7), for generateText, streamText,
 * generateObject, agents and embeddings. Every step and retry is one call.
 *
 *   const model = lc.wrapModel(openai("gpt-5-mini"), { customerId: user.id })
 *   await generateText({ model, prompt })
 *
 * A model shared by every customer takes the customer from lc.run(), or from
 * the call: `providerOptions: { lancelot: { customerId: user.id } }`.
 */
export function wrapModel<T extends object>(lc: Lancelot, model: T, options: WrapOptions<AnyRecord> = {}): T {
  return wrapAiSdkModel(lc, model, options);
}

Lancelot.prototype.wrapOpenAI = function <T extends object>(this: Lancelot, client: T, options?: WrapOptions<AnyRecord>) {
  return wrapOpenAI(this, client, options);
};
Lancelot.prototype.wrapAnthropic = function <T extends object>(this: Lancelot, client: T, options?: WrapOptions<AnyRecord>) {
  return wrapAnthropic(this, client, options);
};
Lancelot.prototype.wrapGemini = function <T extends object>(this: Lancelot, client: T, options?: WrapOptions<AnyRecord>) {
  return wrapGemini(this, client, options);
};

Lancelot.prototype.wrapModel = function <T extends object>(this: Lancelot, model: T, options?: WrapOptions<AnyRecord>) {
  return wrapModel(this, model, options);
};

let singleton: Lancelot | undefined;

/** Shared instance configured from LANCELOT_API_KEY. */
export function lancelot(options?: LancelotOptions): Lancelot {
  if (!singleton) singleton = new Lancelot(options);
  return singleton;
}
