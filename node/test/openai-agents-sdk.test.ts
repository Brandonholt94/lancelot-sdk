// The tracing processor inside the real OpenAI Agents SDK (@openai/agents), with the
// real Responses and Chat Completions models talking to a fake HTTP backend: no
// OpenAI key, no network.
import assert from "node:assert/strict";
import { afterEach, beforeEach, test } from "node:test";
import {
  Agent,
  InputGuardrailTripwireTriggered,
  MaxTurnsExceededError,
  OpenAIChatCompletionsModel,
  OpenAIResponsesModel,
  Runner,
  setTraceProcessors,
  setTracingDisabled,
  tool,
  withTrace,
} from "@openai/agents";
import OpenAI from "openai";
import { z } from "zod";
import { Lancelot, LancelotTracingProcessor } from "../src/index.ts";

type Sent = { url: string; body: Record<string, unknown> };
type Ev = Record<string, unknown>;

const events = (sent: Sent[]) => sent.filter((s) => s.url.endsWith("/api/v1/events")).flatMap((s) => s.body.events as Ev[]);
const outcomes = (sent: Sent[]) => sent.filter((s) => s.url.endsWith("/api/v1/outcomes")).flatMap((s) => s.body.outcomes as Ev[]);
const pick = (rows: Ev[], ...keys: string[]) => rows.map((r) => keys.map((k) => r[k]));

let sent: Sent[];
let lc: Lancelot;

beforeEach(() => {
  sent = [];
  lc = new Lancelot({
    apiKey: "lc_test_" + "x".repeat(32),
    baseUrl: "https://lc.test",
    fetch: (async (input: string | URL | Request, init?: RequestInit) => {
      sent.push({ url: String(input), body: JSON.parse(String(init?.body)) });
      return new Response(JSON.stringify({ accepted: 1 }), { status: 202 });
    }) as typeof fetch,
  });
  setTracingDisabled(false);
  // Only ours: the default exporter would send traces to OpenAI.
  setTraceProcessors([new LancelotTracingProcessor(lc, { defaultModel: "gpt-5-mini" })]);
});

afterEach(() => setTraceProcessors([]));

const usage = (n: number) => ({ input_tokens: 100 * n, output_tokens: 10 * n, total_tokens: 110 * n, input_tokens_details: { cached_tokens: n }, output_tokens_details: { reasoning_tokens: 0 } });
const call = (n: number, name: string, args = "{}") => ({ type: "function_call", id: `fc_${n}`, call_id: `call_${n}`, name, arguments: args, status: "completed" });
const message = (text: string) => ({ type: "message", id: "msg_1", role: "assistant", status: "completed", content: [{ type: "output_text", text, annotations: [] }] });

/** An OpenAI client whose HTTP goes to a script: hand off, call a tool, answer. */
function fakeOpenAI(status = 200) {
  let n = 0;
  const fetch = (async (_input: string | URL | Request, init?: RequestInit) => {
    n++;
    if (status !== 200) return new Response(JSON.stringify({ error: { message: "boom" } }), { status, headers: { "content-type": "application/json" } });
    const body = JSON.parse(String(init?.body ?? "{}")) as { messages?: unknown };
    if (body.messages) {
      const chat = { id: "chatcmpl_1", object: "chat.completion", created: 0, model: "gpt-5-nano-2026-01-01", choices: [{ index: 0, finish_reason: "stop", message: { role: "assistant", content: "Hi." } }], usage: { prompt_tokens: 40, completion_tokens: 4, total_tokens: 44 } };
      return new Response(JSON.stringify(chat), { status: 200, headers: { "content-type": "application/json" } });
    }
    const output = n === 1 ? [call(1, "transfer_to_billing")] : n === 2 ? [call(2, "lookup_invoice", '{"invoice_id":"inv_1"}')] : [message("Invoice inv_1 is paid.")];
    const resp = { id: `resp_${n}`, object: "response", created_at: 0, model: "gpt-5-mini-2026-01-01", status: "completed", output, parallel_tool_calls: true, tool_choice: "auto", tools: [], usage: usage(n) };
    return new Response(JSON.stringify(resp), { status: 200, headers: { "content-type": "application/json" } });
  }) as typeof globalThis.fetch;
  return new OpenAI({ apiKey: "sk-test", baseURL: "https://openai.test/v1", maxRetries: 0, fetch });
}

function agents(client: OpenAI) {
  // The SDK pins its own openai version; the client only needs the same shape.
  const model = new OpenAIResponsesModel(client as never, "gpt-5-mini");
  const lookupInvoice = tool({
    name: "lookup_invoice",
    description: "Look up an invoice.",
    parameters: z.object({ invoice_id: z.string() }),
    execute: async () => "paid",
  });
  const billing = new Agent({ name: "billing", instructions: "Answer billing questions.", model, tools: [lookupInvoice] });
  return new Agent({ name: "triage", instructions: "Hand billing questions to billing.", model, handoffs: [billing] });
}

function runIn(agent: Agent<any, any>, opts: { sensitive?: boolean; maxTurns?: number } = {}) {
  const runner = new Runner({ traceIncludeSensitiveData: opts.sensitive ?? true });
  return withTrace("support_reply", () => runner.run(agent, "Is invoice inv_1 paid?", { maxTurns: opts.maxTurns }), { metadata: { customerId: "cus_42" } });
}

test("real SDK: a handoff run is one run with each model call, its agent and its tokens", async () => {
  const result = await runIn(agents(fakeOpenAI()));
  assert.equal(result.finalOutput, "Invoice inv_1 is paid.");
  await lc.flush();
  const ev = events(sent);
  assert.deepEqual(pick(ev, "model", "input_tokens", "output_tokens", "cached_input_tokens", "agent_id", "idempotency_key"), [
    ["gpt-5-mini-2026-01-01", 100, 10, 1, "triage", "resp_1"],
    ["gpt-5-mini-2026-01-01", 200, 20, 2, "billing", "resp_2"],
    ["gpt-5-mini-2026-01-01", 300, 30, 3, "billing", "resp_3"],
  ]);
  const runIds = new Set(ev.map((e) => e.run_id));
  assert.equal(runIds.size, 1);
  assert.match(String([...runIds][0]), /^trace_/);
  assert.deepEqual(new Set(ev.map((e) => `${e.workflow}|${e.customer_id}|${e.attempt}`)), new Set(["support_reply|cus_42|1"]));
  assert.deepEqual(pick(outcomes(sent), "run_id", "outcome", "agent_id", "customer_id"), [[[...runIds][0], "completed", "triage", "cus_42"]]);
});

test("real SDK: without sensitive data, tokens still count under the default model", async () => {
  await runIn(agents(fakeOpenAI()), { sensitive: false });
  await lc.flush();
  assert.deepEqual(pick(events(sent), "model", "input_tokens", "agent_id"), [
    ["gpt-5-mini", 100, "triage"],
    ["gpt-5-mini", 200, "billing"],
    ["gpt-5-mini", 300, "billing"],
  ]);
});

test("real SDK: the Chat Completions model reports through generation spans", async () => {
  const greeter = new Agent({ name: "greeter", instructions: "Say hi.", model: new OpenAIChatCompletionsModel(fakeOpenAI() as never, "gpt-5-nano") });
  await runIn(greeter, { sensitive: false });
  await lc.flush();
  assert.deepEqual(pick(events(sent), "model", "input_tokens", "output_tokens", "agent_id"), [["gpt-5-nano", 40, 4, "greeter"]]);
  assert.equal(outcomes(sent)[0]?.outcome, "completed");
});

test("real SDK: a model error fails the run", async () => {
  await assert.rejects(runIn(agents(fakeOpenAI(500))));
  await lc.flush();
  assert.deepEqual(events(sent), []);
  assert.deepEqual(pick(outcomes(sent), "outcome", "label"), [["failure", "agent_error"]]);
});

test("real SDK: max turns fails the run after counting its cost", async () => {
  await assert.rejects(runIn(agents(fakeOpenAI()), { maxTurns: 1 }), MaxTurnsExceededError);
  await lc.flush();
  assert.equal(events(sent).length, 1);
  assert.deepEqual(pick(outcomes(sent), "outcome", "label"), [["failure", "max_turns"]]);
});

test("real SDK: a tripped input guardrail fails the run", async () => {
  const guarded = new Agent({
    name: "guarded",
    instructions: "x",
    model: new OpenAIResponsesModel(fakeOpenAI() as never, "gpt-5-mini"),
    inputGuardrails: [{ name: "block", execute: async () => ({ outputInfo: null, tripwireTriggered: true }) }],
  });
  await assert.rejects(runIn(guarded), InputGuardrailTripwireTriggered);
  await lc.flush();
  assert.deepEqual(pick(outcomes(sent), "outcome", "label"), [["failure", "guardrail"]]);
});
