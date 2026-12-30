import assert from "node:assert/strict";
import { test } from "node:test";
import { Lancelot, LancelotTracingProcessor } from "../src/index.ts";
import type { AgentsSpan, AgentsTrace } from "../src/index.ts";
import { splitModel } from "../src/openai-agents.ts";

type Sent = { url: string; body: Record<string, unknown> };
type Ev = Record<string, unknown>;

function fakeFetch(sent: Sent[]) {
  return (async (input: string | URL | Request, init?: RequestInit) => {
    const url = String(input);
    if (url.endsWith("/api/v1/flags")) return new Response(JSON.stringify({ flags: [] }), { status: 200 });
    sent.push({ url, body: JSON.parse(String(init?.body)) });
    return new Response(JSON.stringify({ accepted: 1 }), { status: 202 });
  }) as typeof fetch;
}

const newLc = (sent: Sent[], onError?: (e: Error) => void) =>
  new Lancelot({ apiKey: "lc_test_" + "x".repeat(32), baseUrl: "https://lc.test", fetch: fakeFetch(sent), onError });
const events = (sent: Sent[]) => sent.filter((s) => s.url.endsWith("/api/v1/events")).flatMap((s) => s.body.events as Ev[]);
const outcomes = (sent: Sent[]) => sent.filter((s) => s.url.endsWith("/api/v1/outcomes")).flatMap((s) => s.body.outcomes as Ev[]);
const pick = (rows: Ev[], ...keys: string[]) => rows.map((r) => keys.map((k) => r[k]));

/** Calls the processor the way @openai/agents does: start, spans, end. */
class FakeTrace implements AgentsTrace {
  n = 0;
  constructor(
    readonly proc: LancelotTracingProcessor,
    readonly traceId = "trace_1",
    readonly name = "support_reply",
    readonly metadata?: Record<string, unknown>,
    readonly groupId: string | null = null,
  ) {}
  async start() {
    await this.proc.onTraceStart(this);
    return this;
  }
  async finish() {
    await this.proc.onTraceEnd(this);
  }
  async span(spanData: AgentsSpan["spanData"], parent?: AgentsSpan, opts: { error?: AgentsSpan["error"]; open?: boolean } = {}) {
    const s: AgentsSpan = { traceId: this.traceId, spanId: `span_${++this.n}`, parentId: parent?.spanId ?? null, spanData, error: null, traceMetadata: this.metadata };
    await this.proc.onSpanStart(s);
    if (!opts.open) await this.end(s, opts.error);
    return s;
  }
  async end(s: AgentsSpan, error?: AgentsSpan["error"]) {
    s.error = error ?? null;
    await this.proc.onSpanEnd(s);
  }
}

const agent = (name: string) => ({ type: "agent", name, handoffs: [], tools: [] });
const usage = (input: number, output: number, cached = 0) => ({ input_tokens: input, output_tokens: output, total_tokens: input + output, input_tokens_details: { cached_tokens: cached } });
/** A response span as the Responses model leaves it: _response only with sensitive data on. */
const response = (input: number, output: number, opts: { model?: string | null; id?: string; cached?: number } = {}) =>
  opts.model === null
    ? { type: "response", response_id: opts.id ?? "resp_1" }
    : { type: "response", response_id: opts.id ?? "resp_1", _response: { id: opts.id ?? "resp_1", model: opts.model ?? "gpt-5-mini-2026-01-01", usage: usage(input, output, opts.cached) } };
const generation = (input: number, output: number, model = "gpt-5-mini") => ({ type: "generation", model, usage: usage(input, output) });
const turn = (n: number, agentName: string, input = 0, output = 0) => ({
  type: "turn",
  turn: n,
  agent_name: agentName,
  ...(input || output ? { usage: { input_tokens: input, output_tokens: output, cached_input_tokens: 0, cache_write_input_tokens: 0 } } : {}),
});
const fn = (name: string) => ({ type: "function", name, input: "", output: "" });

test("a two-agent trace is one run with a cost per model call and the agent that made it", async () => {
  const sent: Sent[] = [];
  const lc = newLc(sent);
  const t = await new FakeTrace(new LancelotTracingProcessor(lc), "trace_1", "support_reply", { customerId: "cus_42" }).start();
  const task = await t.span({ type: "task", name: "Agent workflow" }, undefined, { open: true });
  const triage = await t.span(agent("triage"), task, { open: true });
  const t1 = await t.span(turn(1, "triage"), triage, { open: true });
  await t.span(response(100, 10, { id: "resp_a", cached: 40 }), t1);
  await t.span({ type: "handoff", from_agent: "triage", to_agent: "billing" }, t1);
  await t.end(t1);
  await t.end(triage);
  const billing = await t.span(agent("billing"), task, { open: true });
  const t2 = await t.span(turn(1, "billing"), billing, { open: true });
  await t.span(response(200, 20, { id: "resp_b" }), t2);
  await t.span(fn("lookup_invoice"), t2);
  await t.end(t2);
  await t.end(billing);
  await t.end(task);
  await t.finish();
  await lc.flush();
  const ev = events(sent);
  assert.deepEqual(pick(ev, "provider", "model", "input_tokens", "output_tokens", "cached_input_tokens", "agent_id"), [
    ["openai", "gpt-5-mini-2026-01-01", 100, 10, 40, "triage"],
    ["openai", "gpt-5-mini-2026-01-01", 200, 20, 0, "billing"],
  ]);
  assert.deepEqual(pick(ev, "run_id", "workflow", "customer_id", "attempt"), [
    ["trace_1", "support_reply", "cus_42", 1],
    ["trace_1", "support_reply", "cus_42", 1],
  ]);
  // The provider's response ID dedupes against a wrapped client reporting the same call.
  assert.deepEqual(pick(ev, "idempotency_key"), [["resp_a"], ["resp_b"]]);
  const [o] = outcomes(sent);
  assert.deepEqual(pick([o!], "run_id", "outcome", "customer_id", "workflow", "agent_id", "confirmed_by"), [
    ["trace_1", "completed", "cus_42", "support_reply", "triage", undefined],
  ]);
});

test("customer comes from the function, then metadata, then groupId when asked", async () => {
  const sent: Sent[] = [];
  const lc = newLc(sent);
  const one = async (proc: LancelotTracingProcessor, id: string, metadata?: Record<string, unknown>, groupId: string | null = null) => {
    const t = await new FakeTrace(proc, id, "w", metadata, groupId).start();
    await t.span(generation(10, 1));
    await t.finish();
  };
  await one(new LancelotTracingProcessor(lc, { customerId: (tr) => String(tr.metadata?.org) }), "trace_a", { org: "org_1", customerId: "cus_x" });
  const plain = new LancelotTracingProcessor(lc);
  await one(plain, "trace_b", { customer_id: "cus_2" }, "thread_9");
  await one(plain, "trace_c", undefined, "thread_9");
  await one(new LancelotTracingProcessor(lc, { customerFromGroupId: true }), "trace_d", undefined, "cus_3");
  await lc.flush();
  assert.deepEqual(pick(events(sent), "run_id", "customer_id"), [
    ["trace_a", "org_1"],
    ["trace_b", "cus_2"],
    ["trace_c", undefined],
    ["trace_d", "cus_3"],
  ]);
});

test("an errored model call makes later calls the next attempt", async () => {
  const sent: Sent[] = [];
  const lc = newLc(sent);
  const t = await new FakeTrace(new LancelotTracingProcessor(lc)).start();
  const a = await t.span(agent("extractor"), undefined, { open: true });
  await t.span(generation(50, 0), a, { error: { message: "Error getting response" } });
  await t.span(generation(60, 6), a);
  await t.end(a);
  await t.finish();
  await lc.flush();
  assert.deepEqual(pick(events(sent), "input_tokens", "attempt"), [
    [50, 1],
    [60, 2],
  ]);
  assert.equal(outcomes(sent)[0]?.outcome, "completed");
});

test("runs that stop on an error are failures with a reason; a failed tool alone is not", async () => {
  const sent: Sent[] = [];
  const lc = newLc(sent);
  const proc = new LancelotTracingProcessor(lc);
  let t = await new FakeTrace(proc, "trace_g").start();
  let a = await t.span(agent("a"), undefined, { open: true });
  await t.span({ type: "guardrail", name: "g", triggered: true }, a);
  await t.span(turn(1, "a"), a, { error: { message: "Guardrail tripwire triggered", data: { guardrail: "g" } } });
  await t.end(a);
  await t.finish();
  t = await new FakeTrace(proc, "trace_m").start();
  a = await t.span(agent("a"), undefined, { open: true });
  await t.end(a, { message: "Max turns exceeded", data: { max_turns: 1 } });
  await t.finish();
  t = await new FakeTrace(proc, "trace_e").start();
  a = await t.span({ type: "task", name: "Agent workflow" }, undefined, { open: true });
  await t.end(a, { message: "Error in agent run" });
  await t.finish();
  t = await new FakeTrace(proc, "trace_t").start();
  a = await t.span(agent("a"), undefined, { open: true });
  await t.span(fn("search"), a, { error: { message: "Error running tool" } });
  await t.end(a);
  await t.finish();
  await lc.flush();
  assert.deepEqual(pick(outcomes(sent), "run_id", "outcome", "label"), [
    ["trace_g", "failure", "guardrail"],
    ["trace_m", "failure", "max_turns"],
    ["trace_e", "failure", "agent_error"],
    ["trace_t", "completed", undefined],
  ]);
});

test("priced tools are recorded as costs of the run", async () => {
  const sent: Sent[] = [];
  const lc = newLc(sent);
  const t = await new FakeTrace(new LancelotTracingProcessor(lc, { toolCosts: { web_search: 0.01 } }), "trace_1", "research", { customerId: "cus_1" }).start();
  const a = await t.span(agent("researcher"), undefined, { open: true });
  await t.span(fn("web_search"), a);
  await t.span(fn("free_tool"), a);
  await t.end(a);
  await t.finish();
  await lc.flush();
  assert.deepEqual(pick(events(sent), "provider", "model", "unit", "quantity", "cost_usd", "customer_id", "run_id", "agent_id", "step"), [
    ["tool", "web_search", "calls", 1, 0.01, "cus_1", "trace_1", "researcher", "web_search"],
  ]);
});

test("without sensitive data, tokens come from the turn and the model from defaultModel", async () => {
  const sent: Sent[] = [];
  const lc = newLc(sent);
  const t = await new FakeTrace(new LancelotTracingProcessor(lc, { defaultModel: { triage: "gpt-5-nano", "*": "gpt-5" } })).start();
  for (const [name, input] of [["triage", 70], ["writer", 80]] as const) {
    const a = await t.span(agent(name), undefined, { open: true });
    const tr = await t.span(turn(1, name, input, 7), a, { open: true });
    await t.span(response(0, 0, { model: null }), tr); // redacted: no usage
    await t.end(tr);
    await t.end(a);
  }
  // A turn whose model call carried tokens is not counted twice.
  const a = await t.span(agent("triage"), undefined, { open: true });
  const tr = await t.span(turn(2, "triage", 100, 10), a, { open: true });
  await t.span(generation(100, 10), tr);
  await t.end(tr);
  // A Chat Completions span names its model but carries no tokens: the turn's tokens go under that model.
  const t3 = await t.span(turn(3, "triage", 40, 4), a, { open: true });
  await t.span({ type: "generation", model: "gpt-5-nano-2026" }, t3);
  await t.end(t3);
  await t.end(a);
  await t.finish();
  await lc.flush();
  assert.deepEqual(pick(events(sent), "model", "input_tokens", "agent_id"), [
    ["gpt-5-nano", 70, "triage"],
    ["gpt-5", 80, "writer"],
    ["gpt-5-mini", 100, "triage"],
    ["gpt-5-nano-2026", 40, "triage"],
  ]);
});

test("inside lc.run() the trace joins that run, and lc.run() records the outcome", async () => {
  const sent: Sent[] = [];
  const lc = newLc(sent);
  const proc = new LancelotTracingProcessor(lc);
  await lc.run({ customerId: "cus_7", workflow: "onboarding", runId: "r_outer" }, async (run) => {
    run.retry();
    const t = await new FakeTrace(proc, "trace_1", "Agent workflow").start();
    await t.span(generation(10, 1));
    await t.finish();
  });
  await lc.flush();
  assert.deepEqual(pick(events(sent), "run_id", "customer_id", "workflow", "attempt"), [["r_outer", "cus_7", "onboarding", 2]]);
  assert.deepEqual(pick(outcomes(sent), "run_id", "outcome"), [["r_outer", "completed"]]);
});

test("feature from metadata wins; recordOutcomes false sends none; late spans still count", async () => {
  const sent: Sent[] = [];
  const lc = newLc(sent);
  const proc = new LancelotTracingProcessor(lc, { feature: "agents", recordOutcomes: false });
  let t = await new FakeTrace(proc, "trace_1", "w", { feature: "refunds" }).start();
  await t.span(generation(10, 1));
  await t.finish();
  t = await new FakeTrace(proc, "trace_2").start();
  await t.span(generation(10, 1));
  await t.finish();
  const late: AgentsSpan = { traceId: "trace_late", spanId: "s1", parentId: null, spanData: generation(5, 1), traceMetadata: { customerId: "cus_9" } };
  await proc.onSpanStart(late);
  await proc.onSpanEnd(late);
  await lc.flush();
  assert.deepEqual(pick(events(sent), "run_id", "feature", "customer_id"), [
    ["trace_1", "refunds", undefined],
    ["trace_2", "agents", undefined],
    ["trace_late", "agents", "cus_9"],
  ]);
  assert.deepEqual(outcomes(sent), []);
});

test("never throws into the agent run", async () => {
  const sent: Sent[] = [];
  const errors: Error[] = [];
  const lc = newLc(sent, (e) => errors.push(e));
  const proc = new LancelotTracingProcessor(lc, {
    customerId: () => {
      throw new Error("bad customer function");
    },
  });
  await proc.onTraceStart({ traceId: "trace_x", name: "w" });
  await proc.onSpanStart(null as unknown as AgentsSpan);
  await proc.onSpanEnd({ traceId: "trace_x", spanId: "s", spanData: { type: "generation", usage: "??" } });
  await proc.onTraceEnd(undefined as unknown as AgentsTrace);
  await proc.forceFlush();
  await proc.shutdown();
  assert.ok(errors.some((e) => e.message === "bad customer function"));
});

test("splitModel reads provider prefixes", () => {
  assert.deepEqual(splitModel("gpt-5-mini"), ["openai", "gpt-5-mini"]);
  assert.deepEqual(splitModel("aisdk/anthropic/claude-sonnet-4-5"), ["anthropic", "claude-sonnet-4-5"]);
  assert.deepEqual(splitModel("gemini/gemini-2.5-flash"), ["google", "gemini-2.5-flash"]);
  assert.deepEqual(splitModel("claude-haiku-4-5"), ["anthropic", "claude-haiku-4-5"]);
  assert.deepEqual(splitModel("gpt-5", "azure"), ["azure", "gpt-5"]);
  assert.deepEqual(splitModel("meta-llama/llama-4"), ["openai", "meta-llama/llama-4"]);
});
