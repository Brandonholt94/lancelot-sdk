/**
 * OpenAI Agents SDK (@openai/agents): a tracing processor that reports every
 * agent run to Lancelot, with its cost, its customer and its outcome.
 *
 *   import { addTraceProcessor, run, withTrace } from "@openai/agents";
 *   import { lancelot, LancelotTracingProcessor } from "@lancelotwatch/node";
 *
 *   addTraceProcessor(new LancelotTracingProcessor(lancelot()));
 *
 *   await withTrace("support_reply", () => run(triageAgent, question), { metadata: { customerId: user.id } });
 *
 * How a trace maps to Lancelot:
 *   - The trace is one run. Its run ID is the trace ID and its workflow the trace name.
 *   - Each model call (a generation or response span) is one usage event, with
 *     its tokens, model, the agent that made it and the attempt.
 *   - A model call that errors makes the calls after it count as the next attempt.
 *   - Each call to a tool with a price in toolCosts is recorded as a cost of the run.
 *   - When the trace ends, the run is completed, or failure if an agent or the
 *     runner recorded an error (a tripped guardrail, too many turns, a model error).
 *     Confirm a result later with lc.outcome(traceId, "success", { confirmedBy: "code" }).
 *   - Inside lc.run(), the trace joins that run instead, and lc.run() records the outcome.
 *
 * Reads only model names, token counts, agent and tool names and whether a span
 * errored. Never reads prompts, completions or tool inputs and outputs. Never
 * throws into the agent run. Imports nothing from @openai/agents: it matches
 * the SDK's TracingProcessor interface by shape.
 */
import type { Lancelot } from "./client.ts";
import { currentRun } from "./run.ts";
import type { Outcome, OutcomeDetails, Owner } from "./types.ts";

/** The parts of an Agents SDK trace the processor reads. */
export interface AgentsTrace {
  traceId: string;
  name?: string;
  groupId?: string | null;
  metadata?: Record<string, unknown>;
}

/** The parts of an Agents SDK span the processor reads. */
export interface AgentsSpan {
  traceId: string;
  spanId: string;
  parentId?: string | null;
  spanData: { type: string; [key: string]: unknown };
  error?: { message?: string; data?: Record<string, unknown> } | null;
  traceMetadata?: Record<string, unknown>;
}

export interface OpenAIAgentsProcessorOptions {
  /** Your customer ID from the trace. Default: the trace metadata's customerId (or customer_id), then the enclosing lc.run(). */
  customerId?: (trace: AgentsTrace) => string | undefined | null;
  /** Use the trace's groupId as the customer when nothing else names one. Off by default: a groupId is often a chat thread. */
  customerFromGroupId?: boolean;
  /** A feature tag for every call. The trace metadata's feature wins. */
  feature?: string;
  /**
   * The model to report when a span doesn't name one: a name, or a name per agent,
   * e.g. { triage: "gpt-5-mini", "*": "gpt-5" }. Response spans name the model only
   * while traceIncludeSensitiveData is on.
   */
  defaultModel?: string | Record<string, string>;
  /** Force the provider name, e.g. "azure". Default: from the model name. */
  provider?: string;
  /** Price per call in US dollars by tool name, e.g. { web_search: 0.01 }. */
  toolCosts?: Record<string, number>;
  /** Record each run's outcome when its trace ends. Default true. */
  recordOutcomes?: boolean;
}

/** Trace metadata keys read for the customer, in order. */
const CUSTOMER_KEYS = ["customerId", "customer_id", "lancelot_customer_id"];
const KNOWN_PROVIDERS = new Set(["openai", "anthropic", "google", "gemini", "azure", "bedrock", "mistral", "groq", "xai", "deepseek", "cohere"]);

interface TraceRun {
  runId: string;
  workflow?: string;
  customerId?: string;
  feature?: string;
  owner?: Owner;
  tags?: Record<string, string>;
  /** The first agent that ran. */
  agentId?: string;
  attempt: number;
  recordOutcome: boolean;
  failed: boolean;
  failureLabel?: string;
  guardrailTripped: boolean;
  /** Model calls that reported tokens. */
  usageCalls: number;
  agents: Map<string, string>;
  parents: Map<string, string | null>;
  turns: Map<string, number>;
  /** Model names from model spans that carried no tokens, by parent span: the turn's usage is reported under it. */
  turnModels: Map<string, string>;
}

type AnyRecord = Record<string, unknown>;

function rec(v: unknown): AnyRecord | undefined {
  return v && typeof v === "object" ? (v as AnyRecord) : undefined;
}

function str(v: unknown): string | undefined {
  if (v === null || v === undefined || typeof v === "boolean" || typeof v === "object") return undefined;
  const s = String(v).trim();
  return s || undefined;
}

function int(v: unknown): number {
  const n = Number(v);
  return Number.isFinite(n) && n > 0 ? Math.floor(n) : 0;
}

/** [input, output, cached input, cache write] from a span's usage, in any of the SDK's shapes. */
function tokensOf(usage: unknown): [number, number, number, number] | undefined {
  const u = rec(usage);
  if (!u) return undefined;
  const details = rec(u.input_tokens_details) ?? rec(u.inputTokensDetails) ?? rec(u.prompt_tokens_details);
  const input = int(u.input_tokens ?? u.inputTokens ?? u.prompt_tokens);
  const output = int(u.output_tokens ?? u.outputTokens ?? u.completion_tokens);
  const cached = int(details?.cached_tokens ?? details?.cachedTokens ?? u.cached_input_tokens);
  const write = int(details?.cache_write_tokens ?? u.cache_write_input_tokens);
  if (input === 0 && output === 0) return undefined;
  return [input, output, cached, write];
}

/** ["anthropic", "claude-sonnet-4-5"] from "litellm/anthropic/claude-sonnet-4-5"; "openai" when nothing says otherwise. */
export function splitModel(model: string, provider?: string): [string, string] {
  let name = model.trim();
  for (const prefix of ["litellm/", "any-llm/", "openai/", "aisdk/"]) {
    if (name.startsWith(prefix) && name.slice(prefix.length).includes("/")) name = name.slice(prefix.length);
  }
  const slash = name.indexOf("/");
  if (slash > 0) {
    const head = name.slice(0, slash).toLowerCase();
    const rest = name.slice(slash + 1);
    if (KNOWN_PROVIDERS.has(head) && rest) return [provider ?? (head === "gemini" ? "google" : head), rest];
  }
  if (provider) return [provider, name];
  const low = name.toLowerCase();
  if (low.startsWith("claude")) return ["anthropic", name];
  if (low.startsWith("gemini")) return ["google", name];
  return ["openai", name];
}

function failureLabel(error: AgentsSpan["error"]): string {
  const data = error?.data ?? {};
  if ("guardrail" in data) return "guardrail";
  if ("max_turns" in data) return "max_turns";
  const message = `${error?.message ?? ""} ${typeof data.error === "string" ? data.error : ""}`.toLowerCase();
  if (message.includes("guardrail") || message.includes("tripwire")) return "guardrail";
  if (message.includes("max turns") || message.includes("max_turns")) return "max_turns";
  return "agent_error";
}

/**
 * A TracingProcessor for the OpenAI Agents SDK. Register it once at startup:
 *
 *   addTraceProcessor(new LancelotTracingProcessor(lc))
 */
export class LancelotTracingProcessor {
  private readonly lc: Lancelot;
  private readonly options: OpenAIAgentsProcessorOptions;
  private readonly runs = new Map<string, TraceRun>();

  constructor(lc: Lancelot, options: OpenAIAgentsProcessorOptions = {}) {
    this.lc = lc;
    this.options = options;
  }

  async onTraceStart(trace: AgentsTrace): Promise<void> {
    try {
      const traceId = str(trace?.traceId);
      if (traceId) this.runs.set(traceId, this.newRun(traceId, trace?.name, trace?.metadata, trace));
    } catch (e) {
      this.report(e);
    }
  }

  async onTraceEnd(trace: AgentsTrace): Promise<void> {
    try {
      const traceId = str(trace?.traceId);
      const state = traceId ? this.runs.get(traceId) : undefined;
      if (traceId) this.runs.delete(traceId);
      if (!state || !state.recordOutcome || this.options.recordOutcomes === false) return;
      const outcome: Outcome = state.failed ? "failure" : "completed";
      const details: OutcomeDetails = state.failed ? { label: state.guardrailTripped ? "guardrail" : state.failureLabel } : {};
      // The same private path lc.run() uses, so the outcome keeps the run's customer, workflow and agent.
      this.lc["recordOutcome"](
        { runId: state.runId, customerId: state.customerId, workflow: state.workflow, agentId: state.agentId, owner: state.owner },
        outcome,
        details,
      );
    } catch (e) {
      this.report(e);
    }
  }

  async onSpanStart(span: AgentsSpan): Promise<void> {
    try {
      const state = this.runFor(span);
      if (!state) return;
      const spanId = str(span.spanId) ?? "";
      const data = span.spanData;
      state.parents.set(spanId, str(span.parentId) ?? null);
      if (data?.type === "agent") {
        const name = str(data.name);
        if (name) {
          state.agents.set(spanId, name);
          state.agentId ??= name;
        }
      } else if (data?.type === "turn") {
        state.turns.set(spanId, state.usageCalls);
      }
    } catch (e) {
      this.report(e);
    }
  }

  async onSpanEnd(span: AgentsSpan): Promise<void> {
    try {
      const state = this.runFor(span);
      if (!state) return;
      const data = span.spanData;
      const kind = data?.type;
      const error = span.error ?? null;
      if (kind === "generation" || kind === "response") this.modelCall(state, span, error);
      else if (kind === "turn") this.turn(state, span);
      else if (kind === "function") this.toolCall(state, span);
      else if (kind === "guardrail" && data.triggered === true) state.guardrailTripped = true;
      // The runner puts the error that stopped a run on its agent, turn or task span.
      if (error && (kind === "agent" || kind === "turn" || kind === "task")) {
        state.failed = true;
        state.failureLabel ??= failureLabel(error);
      }
    } catch (e) {
      this.report(e);
    }
  }

  async shutdown(): Promise<void> {
    await this.lc.flush();
  }

  async forceFlush(): Promise<void> {
    await this.lc.flush();
  }

  // ----------------------------------------------------------------- helpers

  private report(e: unknown): void {
    try {
      this.lc["onError"](e instanceof Error ? e : new Error(String(e)));
    } catch {
      // never into the agent run
    }
  }

  private newRun(traceId: string, name: unknown, metadata: unknown, trace: AgentsTrace | undefined): TraceRun {
    const meta = rec(metadata) ?? {};
    let customerId: string | undefined;
    if (this.options.customerId && trace) {
      try {
        customerId = str(this.options.customerId(trace));
      } catch (e) {
        this.report(e);
      }
    }
    customerId ??= CUSTOMER_KEYS.map((k) => str(meta[k])).find(Boolean);
    const feature = str(meta.feature) ?? this.options.feature;
    const base = { feature, failed: false, guardrailTripped: false, usageCalls: 0, agents: new Map(), parents: new Map(), turns: new Map(), turnModels: new Map() };
    const outer = currentRun();
    if (outer) {
      // Inside lc.run(): the agents' calls belong to that run, and lc.run() records the outcome.
      return {
        ...base,
        runId: outer.runId,
        workflow: outer.workflow ?? str(name),
        customerId: customerId ?? outer.customerId,
        owner: outer.owner,
        tags: outer.tags,
        agentId: outer.agentId,
        attempt: outer.attempt,
        recordOutcome: false,
      };
    }
    if (!customerId && this.options.customerFromGroupId && trace) customerId = str(trace.groupId);
    return { ...base, runId: traceId.slice(0, 200), workflow: str(name), customerId, attempt: 1, recordOutcome: true };
  }

  private runFor(span: AgentsSpan): TraceRun | undefined {
    const traceId = str(span?.traceId);
    if (!traceId) return undefined;
    let state = this.runs.get(traceId);
    if (!state) {
      // A span from a trace that started before this processor was added: still count its cost.
      state = this.newRun(traceId, undefined, span.traceMetadata, undefined);
      this.runs.set(traceId, state);
    }
    return state;
  }

  private agentFor(state: TraceRun, spanId: string | undefined): string | undefined {
    let node = spanId;
    for (let i = 0; node && i < 100; i++) {
      const agent = state.agents.get(node);
      if (agent) return agent;
      node = state.parents.get(node) ?? undefined;
    }
    return state.agentId;
  }

  private fallbackModel(agent: string | undefined): string {
    const d = this.options.defaultModel;
    if (d && typeof d === "object") return str(d[agent ?? ""]) ?? str(d["*"]) ?? "unknown";
    return str(d) ?? "unknown";
  }

  private modelCall(state: TraceRun, span: AgentsSpan, error: AgentsSpan["error"]): void {
    const data = span.spanData;
    const response = rec(data._response) ?? rec(data.response);
    const tokens = tokensOf(data.usage) ?? tokensOf(response?.usage);
    const attempt = state.attempt;
    if (tokens) state.usageCalls++;
    if (error) state.attempt = Math.min(1000, state.attempt + 1); // what follows is a retry
    const named = str(data.model) ?? str(response?.model);
    const parentId = str(span.parentId);
    if (!tokens) {
      if (named && parentId) state.turnModels.set(parentId, named);
      return;
    }
    const agentId = this.agentFor(state, parentId);
    const model = named ?? this.fallbackModel(agentId);
    const [provider, name] = splitModel(model, this.options.provider);
    // The provider's response ID dedupes this call against a wrapped client reporting it too.
    const responseId = str(response?.id) ?? str(data.response_id);
    const spanId = str(span.spanId);
    this.send(state, provider, name, tokens, agentId, attempt, responseId ?? (spanId ? `oa_${spanId}` : undefined));
  }

  /** A turn's usage, for turns whose model calls carried none (response spans without sensitive data, Chat Completions in JS). */
  private turn(state: TraceRun, span: AgentsSpan): void {
    const spanId = str(span.spanId) ?? "";
    const before = state.turns.get(spanId);
    state.turns.delete(spanId);
    const named = state.turnModels.get(spanId);
    state.turnModels.delete(spanId);
    if (before === undefined || state.usageCalls !== before) return;
    const tokens = tokensOf(span.spanData.usage);
    if (!tokens) return;
    const agentId = str(span.spanData.agent_name) ?? state.agentId;
    const [provider, name] = splitModel(named ?? this.fallbackModel(agentId), this.options.provider);
    this.send(state, provider, name, tokens, agentId, state.attempt, spanId ? `oa_${spanId}` : undefined);
  }

  private send(
    state: TraceRun,
    provider: string,
    model: string,
    [inputTokens, outputTokens, cachedInputTokens, cacheWriteTokens]: [number, number, number, number],
    agentId: string | undefined,
    attempt: number,
    idempotencyKey: string | undefined,
  ): void {
    this.lc.trackResolved({
      customerId: state.customerId,
      provider,
      model,
      inputTokens,
      outputTokens,
      cachedInputTokens,
      cacheWriteTokens,
      feature: state.feature,
      idempotencyKey,
      workflow: state.workflow,
      runId: state.runId,
      attempt,
      agentId,
      owner: state.owner,
      tags: state.tags,
    });
  }

  private toolCall(state: TraceRun, span: AgentsSpan): void {
    const tool = str(span.spanData.name);
    const price = tool ? this.options.toolCosts?.[tool] : undefined;
    if (!tool || price === undefined) return;
    const spanId = str(span.spanId);
    this.lc.trackCost({
      provider: "tool",
      model: tool.slice(0, 200),
      unit: "calls",
      quantity: 1,
      costUsd: price,
      customerId: state.customerId,
      feature: state.feature,
      workflow: state.workflow,
      runId: state.runId,
      attempt: state.attempt,
      step: tool.replace(/\s+/g, "_").slice(0, 100),
      agentId: this.agentFor(state, str(span.parentId)),
      owner: state.owner,
      tags: state.tags,
      idempotencyKey: spanId ? `oa_${spanId}` : undefined,
    });
  }
}
