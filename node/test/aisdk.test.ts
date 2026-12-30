// The real Vercel AI SDK, v5, v6 and v7, with the real OpenAI, Anthropic and
// Google providers, on fake provider APIs: what each version sends and returns
// differs, so every behavior is checked on all three.
import assert from "node:assert/strict";
import { test } from "node:test";
import * as anthropic7 from "@ai-sdk/anthropic";
import * as anthropic5 from "@ai-sdk/anthropic-v5";
import * as anthropic6 from "@ai-sdk/anthropic-v6";
import * as google7 from "@ai-sdk/google";
import * as google5 from "@ai-sdk/google-v5";
import * as google6 from "@ai-sdk/google-v6";
import * as openai7 from "@ai-sdk/openai";
import * as openai5 from "@ai-sdk/openai-v5";
import * as openai6 from "@ai-sdk/openai-v6";
import * as ai7 from "ai";
import * as ai5 from "ai-v5";
import * as ai6 from "ai-v6";
import { z } from "zod";
import { describeAiSdkCall, usageFromAiSdk } from "../src/aisdk.ts";
import { Lancelot, LancelotBlockedError, LancelotHeldError, wrapModel } from "../src/index.ts";
import type { LancelotOptions, WrapOptions } from "../src/types.ts";

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type Any = any;

const VERSIONS: [string, { ai: Any; openai: Any; anthropic: Any; google: Any }][] = [
  ["v5", { ai: ai5, openai: openai5, anthropic: anthropic5, google: google5 }],
  ["v6", { ai: ai6, openai: openai6, anthropic: anthropic6, google: google6 }],
  ["v7", { ai: ai7, openai: openai7, anthropic: anthropic7, google: google7 }],
];

const json = (o: unknown, status = 200) => new Response(JSON.stringify(o), { status, headers: { "content-type": "application/json", "retry-after-ms": "1" } });
const sse = (chunks: Any[], named = false) =>
  new Response(
    new ReadableStream({
      async start(c) {
        for (const x of chunks) {
          c.enqueue(new TextEncoder().encode(`${named ? `event: ${x.type}\n` : ""}data: ${JSON.stringify(x)}\n\n`));
          await new Promise((r) => setTimeout(r, 1));
        }
        c.close();
      },
    }),
    { headers: { "content-type": "text/event-stream" } },
  );

const RESPONSES_USAGE = { input_tokens: 100, output_tokens: 20, input_tokens_details: { cached_tokens: 40, cache_write_tokens: 10 }, output_tokens_details: { reasoning_tokens: 5 } };
const CHAT_USAGE = { prompt_tokens: 100, completion_tokens: 20, total_tokens: 120, prompt_tokens_details: { cached_tokens: 40 } };
const CLAUDE_USAGE = { input_tokens: 50, output_tokens: 20, cache_read_input_tokens: 40, cache_creation_input_tokens: 10, cache_creation: { ephemeral_5m_input_tokens: 4, ephemeral_1h_input_tokens: 6 } };
const GEMINI_USAGE = { promptTokenCount: 100, candidatesTokenCount: 20, thoughtsTokenCount: 30, cachedContentTokenCount: 40, toolUsePromptTokenCount: 7, totalTokenCount: 157 };

/** Fake OpenAI, Anthropic and Gemini APIs. `toolTurns` answers that many requests with a tool call; `fail` with that status. */
class Providers {
  sent: { path: string; body: Any }[] = [];
  toolTurns = 0;
  fail: number[] = [];
  continuations = 0;

  fetch = async (url: unknown, init: Any): Promise<Response> => {
    const path = new URL(String(url)).pathname;
    const body = JSON.parse(init.body);
    this.sent.push({ path, body });
    const n = this.sent.length;
    const status = this.fail.shift();
    if (status) return json({ error: { type: "rate_limit_error", message: "slow down", code: null, param: null } }, status);
    const tool = this.toolTurns-- > 0;
    if (path.endsWith("/embeddings")) return json({ object: "list", model: body.model, data: [body.input].flat().map((_: unknown, index: number) => ({ object: "embedding", index, embedding: [1, 2] })), usage: { prompt_tokens: 12, total_tokens: 12 } });
    if (path.endsWith("/responses")) return this.responses(n, body, tool);
    if (path.endsWith("/chat/completions")) return this.chat(n, body);
    if (path.endsWith("/messages")) return this.messages(n, body, tool);
    return this.gemini(n, path, tool);
  };

  private responses(n: number, body: Any, tool: boolean) {
    const item = tool
      ? { type: "function_call", id: `fc_${n}`, call_id: `call_${n}`, name: "add", arguments: '{"a":1}', status: "completed" }
      : { type: "message", id: `msg_${n}`, role: "assistant", status: "completed", content: [{ type: "output_text", text: "hi", annotations: [], logprobs: [] }] };
    const response = { id: `resp_${n}`, object: "response", created_at: 1, model: `${body.model}-2025-08-07`, status: "completed", error: null, incomplete_details: null, output: [item], usage: RESPONSES_USAGE };
    if (!body.stream) return json(response);
    return sse([
      { type: "response.created", sequence_number: 0, response: { ...response, status: "in_progress", output: [], usage: null } },
      { type: "response.output_item.added", sequence_number: 1, output_index: 0, item: tool ? { ...item, arguments: "", status: "in_progress" } : { ...item, content: [], status: "in_progress" } },
      ...(tool
        ? [{ type: "response.function_call_arguments.delta", sequence_number: 2, item_id: item.id, output_index: 0, delta: '{"a":1}' }]
        : [{ type: "response.output_text.delta", sequence_number: 2, item_id: item.id, output_index: 0, content_index: 0, delta: "hi", logprobs: [] }]),
      { type: "response.output_item.done", sequence_number: 3, output_index: 0, item },
      { type: "response.completed", sequence_number: 4, response },
    ]);
  }

  private chat(n: number, body: Any) {
    const head = { id: `chat_${n}`, created: 1, model: body.model };
    if (!body.stream) return json({ ...head, object: "chat.completion", choices: [{ index: 0, message: { role: "assistant", content: "hi" }, finish_reason: "stop" }], usage: CHAT_USAGE });
    return sse([
      { ...head, object: "chat.completion.chunk", choices: [{ index: 0, delta: { role: "assistant", content: "hi" }, finish_reason: null }] },
      { ...head, object: "chat.completion.chunk", choices: [{ index: 0, delta: {}, finish_reason: "stop" }] },
      { ...head, object: "chat.completion.chunk", choices: [], usage: CHAT_USAGE },
    ]);
  }

  private messages(n: number, body: Any, tool: boolean) {
    const block = tool ? { type: "tool_use", id: `tu_${n}`, name: "add", input: { a: 1 } } : { type: "text", text: "hi" };
    const head = { id: `msg_${n}`, type: "message", role: "assistant", model: body.model, stop_sequence: null };
    const stop_reason = tool ? "tool_use" : "end_turn";
    if (!body.stream) return json({ ...head, content: [block], stop_reason, usage: CLAUDE_USAGE });
    return sse(
      [
        { type: "message_start", message: { ...head, content: [], stop_reason: null, usage: { ...CLAUDE_USAGE, output_tokens: 1 } } },
        { type: "content_block_start", index: 0, content_block: tool ? { ...block, input: {} } : { type: "text", text: "" } },
        { type: "content_block_delta", index: 0, delta: tool ? { type: "input_json_delta", partial_json: '{"a":1}' } : { type: "text_delta", text: "hi" } },
        { type: "content_block_stop", index: 0 },
        { type: "message_delta", delta: { stop_reason, stop_sequence: null }, usage: { output_tokens: 20 } },
        { type: "message_stop" },
      ],
      true,
    );
  }

  private gemini(n: number, path: string, tool: boolean) {
    const parts = tool ? [{ functionCall: { name: "add", args: { a: 1 } } }] : [{ text: "hi" }];
    const more = this.continuations-- > 0;
    const end = more ? { finishReason: "CONTINUATION", continuationToken: "t" } : { finishReason: "STOP" };
    const answer = (x: Any, usageMetadata: Any, first = true) => ({ candidates: [{ content: { role: "model", parts: first ? parts : [{ text: "" }] }, index: 0, ...x }], modelVersion: "gemini-2.5-flash", responseId: `r${n}`, usageMetadata });
    if (!path.endsWith(":streamGenerateContent")) return json(answer(end, GEMINI_USAGE));
    return sse([answer({}, { promptTokenCount: 100, candidatesTokenCount: 5, totalTokenCount: 105 }), answer(end, GEMINI_USAGE, false)]);
  }
}

type Answer = Any | ((n: number) => Any);

function lancelot(options: LancelotOptions = {}, answer: Answer = { decision: "allow", offline: "refuse" }, flags: Any[] = []) {
  const seen = { events: [] as Any[], outcomes: [] as Any[], checks: [] as Any[], settled: [] as Any[] };
  const fetch = (async (url: unknown, init: Any) => {
    const path = new URL(String(url)).pathname;
    const body = init?.body ? JSON.parse(init.body) : null;
    if (path.endsWith("/flags")) return json({ flags, customers: flags });
    if (path.endsWith("/events")) seen.events.push(...(body.events ?? []));
    if (path.endsWith("/outcomes")) seen.outcomes.push(...(body.outcomes ?? []));
    if (path.endsWith("/settle")) seen.settled.push(...body.settlements);
    if (path.endsWith("/authorize")) {
      seen.checks.push(body);
      return json(typeof answer === "function" ? answer(seen.checks.length) : answer);
    }
    return json({ ok: true });
  }) as typeof globalThis.fetch;
  const lc = new Lancelot({ apiKey: "lc_test", baseUrl: "https://lancelot.test", fetch, ...options });
  return {
    lc,
    ...seen,
    async done() {
      await new Promise((r) => setTimeout(r, 15));
      await lc.flush();
      await lc.authorizer.drain();
    },
  };
}

function models(v: { openai: Any; anthropic: Any; google: Any }) {
  const net = new Providers();
  const o = v.openai.createOpenAI({ apiKey: "x", fetch: net.fetch });
  const a = v.anthropic.createAnthropic({ apiKey: "x", fetch: net.fetch });
  const g = v.google.createGoogleGenerativeAI({ apiKey: "x", fetch: net.fetch });
  return { net, responses: o("gpt-5-mini") as Any, chat: o.chat("gpt-4.1-mini") as Any, claude: a("claude-haiku-4-5") as Any, gemini: g("gemini-2.5-flash") as Any, embedding: (o.embeddingModel ?? o.textEmbeddingModel)("text-embedding-3-small") as Any, image: o.image("gpt-image-1") as Any, o, a, g };
}

const pick = (e: Any) => ({
  p: e.provider,
  m: e.model,
  in: e.input_tokens,
  out: e.output_tokens,
  read: e.cached_input_tokens,
  w5: e.cache_write_input_tokens ?? 0,
  w1h: e.cache_write_1h_input_tokens ?? 0,
});
const EXPECTED: Record<string, Any> = {
  responses: { p: "openai", m: "gpt-5-mini-2025-08-07", in: 100, out: 20, read: 40, w5: 10, w1h: 0 },
  chat: { p: "openai", m: "gpt-4.1-mini", in: 100, out: 20, read: 40, w5: 0, w1h: 0 },
  claude: { p: "anthropic", m: "claude-haiku-4-5", in: 100, out: 20, read: 40, w5: 4, w1h: 6 },
  gemini: { p: "google", m: "gemini-2.5-flash", in: 107, out: 50, read: 40, w5: 0, w1h: 0 },
};
const KINDS = Object.keys(EXPECTED) as ("responses" | "chat" | "claude" | "gemini")[];
const tools = (ai: Any) => ({ add: ai.tool({ description: "adds", inputSchema: z.object({ a: z.number() }), execute: async () => ({ sum: 2 }) }) });

for (const [name, v] of VERSIONS) {
  test(`${name}: generateText and streamText record what each provider billed`, async () => {
    for (const kind of KINDS) {
      const m = models(v);
      const l = lancelot();
      const model = wrapModel(l.lc, m[kind], { customerId: "c1", feature: "chat" });
      const res = await v.ai.generateText({ model, prompt: "hello" });
      assert.equal(res.text, "hi");
      const stream = v.ai.streamText({ model, prompt: "hello" });
      let text = "";
      for await (const t of stream.textStream) text += t;
      assert.equal(text, "hi");
      await l.done();
      assert.equal(l.events.length, 2, kind);
      for (const e of l.events) {
        assert.deepEqual(pick(e), EXPECTED[kind], kind);
        assert.equal(e.customer_id, "c1");
        assert.equal(e.feature, "chat");
        assert.equal(e.billed_by, kind === "gemini" ? "gcp" : undefined);
      }
    }
  });

  test(`${name}: a call's own customer wins, and never reaches the provider`, async () => {
    const m = models(v);
    const l = lancelot();
    const model = l.lc.wrapModel(m.responses, { customerId: "fixed", feature: "chat" });
    await v.ai.generateText({ model, prompt: "x", providerOptions: { lancelot: { customerId: "c9", workflow: "triage", agentId: "bot" }, openai: { store: false } } });
    await v.ai.generateText({ model, prompt: "x" });
    const shared = l.lc.wrapModel(m.chat);
    await l.lc.run({ customerId: "c2", workflow: "w" }, () => v.ai.generateText({ model: shared, prompt: "x" }));
    await v.ai.generateText({ model: shared, prompt: "x", providerOptions: { openai: { user: "c3" } } });
    await v.ai.generateText({ model: shared, prompt: "x" });
    await l.done();
    assert.deepEqual(l.events.map((e: Any) => [e.customer_id, e.feature, e.workflow, e.agent_id]), [
      ["c9", "chat", "triage", "bot"],
      ["fixed", "chat", undefined, undefined],
      ["c2", undefined, "w", undefined],
      ["c3", undefined, undefined, undefined],
      [undefined, undefined, undefined, undefined],
    ]);
    assert.equal(m.net.sent[0]!.body.store, false);
    assert.ok(!JSON.stringify(m.net.sent).includes("c9"));
    assert.ok(!JSON.stringify(m.net.sent).includes("lancelot"));
  });

  test(`${name}: every step of a tool loop is recorded inside its run, streamed or not`, async () => {
    for (const kind of ["responses", "claude", "gemini"] as const) {
      const m = models(v);
      const l = lancelot();
      const model = l.lc.wrapModel(m[kind]);
      const stopWhen = (v.ai.stepCountIs ?? v.ai.isStepCount)(3);
      m.net.toolTurns = 1;
      const res = await l.lc.run({ customerId: "c1", workflow: "sum", runId: "r1" }, () => v.ai.generateText({ model, prompt: "x", tools: tools(v.ai), stopWhen }));
      assert.equal(res.steps.length, 2, kind);
      m.net.toolTurns = 1;
      // The usual route handler: the stream is returned from the run and read afterwards.
      const stream = await l.lc.run({ customerId: "c2", workflow: "sum", runId: "r2" }, async () => ({ s: v.ai.streamText({ model, prompt: "x", tools: tools(v.ai), stopWhen }) }));
      let text = "";
      for await (const t of stream.s.textStream) text += t;
      assert.equal(text, "hi");
      await l.done();
      assert.deepEqual(l.events.map((e: Any) => [e.customer_id, e.run_id, e.workflow]), [
        ["c1", "r1", "sum"],
        ["c1", "r1", "sum"],
        ["c2", "r2", "sum"],
        ["c2", "r2", "sum"],
      ], kind);
    }
  });

  test(`${name}: a stream stopped early reports what arrived, and settles its permission at the maximum`, async () => {
    for (const kind of ["claude", "gemini", "chat"] as const) {
      const m = models(v);
      const l = lancelot({ authorization: "enforce" });
      const model = wrapModel(l.lc, m[kind], { customerId: "c1" });
      const { stream } = await model.doStream({ prompt: [{ role: "user", content: [{ type: "text", text: "x" }] }], maxOutputTokens: 500 });
      const reader = stream.getReader();
      for (;;) {
        const r = await reader.read();
        assert.equal(r.done, false);
        assert.notEqual(r.value.type, "raw");
        if (r.value.type === "text-delta") break;
      }
      await reader.cancel();
      await l.done();
      assert.equal(l.settled.length, 1, kind);
      assert.equal(l.settled[0].cost_usd, undefined);
      if (kind === "chat") assert.equal(l.events.length, 0); // OpenAI sends usage only at the end
      else {
        assert.equal(l.events[0].input_tokens, 100);
        assert.equal(l.events[0].authorization_key, undefined);
      }
    }
  });

  test(`${name}: raw chunks stay out of the stream unless the app asked for them`, async () => {
    const m = models(v);
    const l = lancelot();
    const read = async (model: Any, extra: Any = {}) => {
      const { stream } = await model.doStream({ prompt: [{ role: "user", content: [{ type: "text", text: "x" }] }], maxOutputTokens: 500, ...extra });
      const types: string[] = [];
      for await (const part of stream) types.push(part.type);
      return types;
    };
    for (const kind of KINDS) {
      const wrapped = wrapModel(l.lc, m[kind]);
      assert.deepEqual(await read(wrapped), await read(m[kind]), kind);
      assert.deepEqual(await read(wrapped, { includeRawChunks: true }), await read(m[kind], { includeRawChunks: true }), kind);
    }
  });

  test(`${name}: under enforce each retry asks again, and a rejected request costs nothing`, async () => {
    const m = models(v);
    const l = lancelot({ authorization: "enforce" });
    m.net.fail = [429];
    const model = l.lc.wrapModel(m.claude, { customerId: "c1", agentId: "bot" });
    const res = await v.ai.generateText({ model, prompt: "hello", maxOutputTokens: 100 });
    assert.equal(res.text, "hi");
    await l.done();
    assert.equal(m.net.sent.length, 2);
    assert.equal(l.checks.length, 2);
    assert.notEqual(l.checks[0].key, l.checks[1].key);
    assert.deepEqual(l.settled.map((s: Any) => [s.key, s.cost_usd]), [[l.checks[0].key, 0]]);
    assert.equal(l.events.length, 1);
    assert.equal(l.events[0].authorization_key, l.checks[1].key);
    const c = l.checks[0];
    assert.deepEqual([c.provider, c.model, c.agent_id, c.customer_id, c.max_output_tokens, c.unbounded_reason], ["anthropic", "claude-haiku-4-5", "bot", "c1", 100, undefined]);
  });

  test(`${name}: a refused or held call sends nothing and the app gets Lancelot's error`, async () => {
    const m = models(v);
    const refused = lancelot({ authorization: "enforce" }, { decision: "refuse", reason: "budget", detail: "budget" });
    const model = refused.lc.wrapModel(m.responses, { customerId: "c1" });
    const run = refused.lc.run({ runId: "r1" }, () => v.ai.generateText({ model, prompt: "x", maxOutputTokens: 100 }));
    await assert.rejects(run, (e) => e instanceof LancelotBlockedError && e.reason === "authorization_refused" && e.detail === "budget");
    const errors: unknown[] = [];
    await v.ai.streamText({ model, prompt: "x", maxOutputTokens: 100, onError: ({ error }: Any) => void errors.push(error) }).consumeStream();
    assert.ok(errors[0] instanceof LancelotBlockedError);
    await assert.rejects(v.ai.embed({ model: refused.lc.wrapModel(m.embedding), value: "x" }), (e) => e instanceof LancelotBlockedError && e.reason === "authorization_unsupported");
    await refused.done();
    assert.deepEqual(refused.outcomes.map((o: Any) => [o.outcome, o.label]), [["abandoned", "refused_authorization_refused"]]);

    const held = lancelot({ authorization: "enforce" }, { decision: "hold", approval: { id: "ap1", status: "pending", scope: "call", url: "https://lancelot.test/a" } });
    await assert.rejects(v.ai.generateText({ model: held.lc.wrapModel(m.claude), prompt: "x", maxOutputTokens: 100 }), (e) => e instanceof LancelotHeldError && e.approvalId === "ap1");
    assert.equal(m.net.sent.length, 0);
    assert.equal(refused.events.length + held.events.length, 0);
  });

  test(`${name}: a refusal after a retry still ends the run as refused`, async () => {
    const m = models(v);
    m.net.fail = [429];
    const l = lancelot({ authorization: "enforce" }, (n: number) => (n === 1 ? { decision: "allow" } : { decision: "refuse", detail: "budget" }));
    const model = l.lc.wrapModel(m.claude, { customerId: "c1" });
    await assert.rejects(l.lc.run({ runId: "r1" }, () => v.ai.generateText({ model, prompt: "x", maxOutputTokens: 100 })), (e: Any) => (e.lastError ?? e) instanceof LancelotBlockedError);
    await l.done();
    assert.equal(m.net.sent.length, 1);
    assert.deepEqual(l.outcomes.map((o: Any) => o.outcome), ["abandoned"]);
  });

  test(`${name}: shadow checks in the background and settles with the event`, async () => {
    const m = models(v);
    const l = lancelot({ authorization: "shadow" }, { decision: "refuse", detail: "budget" });
    for (const kind of KINDS) await v.ai.generateText({ model: l.lc.wrapModel(m[kind]), prompt: "x", maxOutputTokens: 100 });
    await l.done();
    assert.equal(l.events.length, 4);
    assert.deepEqual(l.events.map((e: Any) => e.authorization_key), l.checks.map((c: Any) => c.key));
    assert.ok(l.checks.every((c: Any) => c.observe === true && c.unbounded_reason === undefined));
  });

  test(`${name}: a permission covers one Gemini request, not the ones that continue it`, async () => {
    const m = models(v);
    const l = lancelot({ authorization: "enforce" });
    m.net.continuations = 1;
    const model = l.lc.wrapModel(m.gemini);
    await assert.rejects(v.ai.generateText({ model, prompt: "x", maxOutputTokens: 100, maxRetries: 0 }), (e: Any) => (e.cause ?? e) instanceof LancelotBlockedError);
    assert.equal(m.net.sent.length, 1);
    // Without a permission to stay inside, the provider's own continuation runs, and both requests are counted.
    const off = lancelot();
    m.net.continuations = 1;
    await v.ai.generateText({ model: off.lc.wrapModel(m.gemini), prompt: "x" });
    await off.done();
    assert.equal(off.events.length, 1);
    assert.equal(off.events[0].output_tokens, 100);
  });

  test(`${name}: flags pause a customer, swap the model and cap the answer`, async () => {
    const flags = [
      { customer_id: "paused", paused: true },
      { customer_id: "swap", downgrade: { from_model: "gpt-4.1-mini", to_model: "gpt-4.1-nano" }, max_output_tokens: 300 },
      { customer_id: "claude", downgrade: { from_model: "claude-haiku-4-5", to_model: "claude-haiku-3-5" }, max_output_tokens: 300 },
      { customer_id: "gemini", downgrade: { from_model: "gemini-2.5-flash", to_model: "gemini-2.5-flash-lite" }, max_output_tokens: 300 },
    ];
    const m = models(v);
    const l = lancelot({ enableFlags: true }, undefined, flags);
    try {
      await new Promise((r) => setTimeout(r, 10));
      const call = (model: Any, customerId: string, extra: Any = {}) => v.ai.generateText({ model: l.lc.wrapModel(model, { customerId }), prompt: "x", ...extra });
      await assert.rejects(call(m.chat, "paused"), (e) => e instanceof LancelotBlockedError && e.reason === "paused");
      assert.equal(m.net.sent.length, 0);

      await call(m.chat, "swap", { maxOutputTokens: 400 });
      await call(m.chat, "swap");
      await call(m.chat, "swap", { maxOutputTokens: 20 });
      const limits = m.net.sent.map((s) => [s.body.model, s.body.max_tokens ?? s.body.max_completion_tokens]);
      assert.deepEqual(limits, [["gpt-4.1-nano", 300], ["gpt-4.1-nano", 300], ["gpt-4.1-nano", 20]]);

      await call(m.claude, "claude", { maxOutputTokens: 400 });
      await call(m.claude, "claude", { maxOutputTokens: 4000, providerOptions: { anthropic: { thinking: { type: "enabled", budgetTokens: 1024 } } } });
      assert.deepEqual(m.net.sent.slice(3).map((s) => [s.body.model, s.body.max_tokens]), [["claude-haiku-3-5", 300], ["claude-haiku-3-5", 5024]]);

      await call(m.gemini, "gemini", { maxOutputTokens: 400, providerOptions: { google: { thinkingConfig: { thinkingBudget: 0 } } } });
      await call(m.gemini, "gemini", { maxOutputTokens: 400 });
      assert.deepEqual(m.net.sent.slice(5).map((s) => [s.path.split("/").pop(), s.body.generationConfig.maxOutputTokens]), [["gemini-2.5-flash-lite:generateContent", 300], ["gemini-2.5-flash-lite:generateContent", 400]]);

      // Built by middleware: its model can't be swapped, so the call runs, and is recorded, as it is.
      const inner = v.ai.wrapLanguageModel({ model: m.chat, middleware: {} });
      await call(inner, "swap");
      assert.equal(m.net.sent.at(-1)!.body.model, "gpt-4.1-mini");
      await l.done();
      assert.equal(l.events.at(-1).model, "gpt-4.1-mini");
    } finally {
      await l.lc.shutdown();
    }
  });

  test(`${name}: embeddings, structured output, and wrapping twice`, async () => {
    const m = models(v);
    const l = lancelot();
    await v.ai.embed({ model: l.lc.wrapModel(m.embedding, { customerId: "c1" }), value: "x" });
    await v.ai.embedMany({ model: l.lc.wrapModel(m.embedding, { customerId: "c1" }), values: ["x", "y"], maxParallelCalls: 1 });
    const base = l.lc.wrapModel(m.responses, { feature: "chat" });
    await v.ai.generateText({ model: l.lc.wrapModel(base, { customerId: "c2" }), prompt: "x" });
    await assert.rejects(v.ai.generateObject({ model: l.lc.wrapModel(m.chat, { customerId: "c3" }), schema: z.object({ a: z.number() }), prompt: "x" })); // "hi" isn't that object: billed all the same
    await l.done();
    assert.deepEqual(l.events.map((e: Any) => [e.customer_id, e.feature, e.provider, e.input_tokens]), [
      ["c1", undefined, "openai", 12],
      ["c1", undefined, "openai", 12],
      ["c2", "chat", "openai", 100],
      ["c3", undefined, "openai", 100],
    ]);
  });

  test(`${name}: what a call may cost covers the limit the provider is sent`, async () => {
    const m = models(v);
    const l = lancelot({ authorization: "shadow" });
    const limit = (b: Any) => b.max_output_tokens ?? b.max_completion_tokens ?? b.max_tokens ?? b.generationConfig?.maxOutputTokens;
    const cases: [Any, Any][] = [
      [m.responses, {}],
      [m.chat, { providerOptions: { openai: { maxCompletionTokens: 900 } } }],
      [m.claude, {}],
      [m.claude, { providerOptions: { anthropic: { thinking: { type: "enabled", budgetTokens: 2000 } } } }],
      [m.claude, { providerOptions: { anthropic: { thinking: { type: "enabled" } } } }],
      [m.gemini, {}],
      ...(name === "v7" ? ([[m.claude, { reasoning: "high" }], [m.claude, { reasoning: "max" }]] as [Any, Any][]) : []),
    ];
    for (const [model, extra] of cases) await v.ai.generateText({ model: l.lc.wrapModel(model), prompt: "x".repeat(300), maxOutputTokens: 100, ...extra });
    await l.done();
    assert.equal(l.checks.length, cases.length);
    l.checks.forEach((c: Any, i: number) => {
      const sent = m.net.sent[i]!.body;
      assert.ok(limit(sent) > 0);
      assert.ok(c.max_output_tokens >= limit(sent), `${i}: ${c.max_output_tokens} < ${limit(sent)}`);
      assert.ok(c.input_bytes >= 300);
      assert.equal(c.unbounded_reason, undefined, String(i));
    });
  });

  test(`${name}: OpenAI's Responses tool loop is bounded once store is false`, async () => {
    for (const store of [true, false]) {
      const m = models(v);
      m.net.toolTurns = 1;
      const l = lancelot({ authorization: "shadow" });
      await v.ai.generateText({
        model: l.lc.wrapModel(m.responses),
        prompt: "x",
        maxOutputTokens: 100,
        tools: tools(v.ai),
        stopWhen: (v.ai.stepCountIs ?? v.ai.isStepCount)(3),
        ...(store ? {} : { providerOptions: { openai: { store: false } } }),
      });
      await l.done();
      assert.deepEqual(l.checks.map((c: Any) => c.unbounded_reason), [undefined, store ? "server_state" : undefined]);
    }
  });

  test(`${name}: middleware works on either side of the wrapper`, async () => {
    const m = models(v);
    const l = lancelot({ authorization: "shadow" });
    const middleware = {};
    const outside = v.ai.wrapLanguageModel({ model: l.lc.wrapModel(m.claude, { customerId: "c1" }), middleware });
    const inside = l.lc.wrapModel(v.ai.wrapLanguageModel({ model: m.claude, middleware }), { customerId: "c2" });
    for (const model of [outside, inside]) await v.ai.generateText({ model, prompt: "x", maxOutputTokens: 100 });
    await l.done();
    assert.deepEqual(l.events.map((e: Any) => [e.customer_id, e.provider, e.input_tokens]), [["c1", "anthropic", 100], ["c2", "anthropic", 100]]);
    assert.deepEqual(l.checks.map((c: Any) => c.unbounded_reason), [undefined, "base_url"]);
  });

  test(`${name}: Vercel AI Gateway is recorded under the model asked for`, async () => {
    const usage = name === "v5" ? { inputTokens: 10, outputTokens: 5, totalTokens: 15 } : { inputTokens: { total: 10, cacheRead: 4 }, outputTokens: { total: 5 } };
    let sent: Any;
    const fetch = async (_url: unknown, init: Any) => {
      sent = JSON.parse(init.body);
      return json({ content: [{ type: "text", text: "hi" }], finishReason: name === "v5" ? "stop" : { unified: "stop", raw: "stop" }, usage, warnings: [], response: { id: "g1", modelId: "gpt-5-mini" } });
    };
    const l = lancelot();
    const model = l.lc.wrapModel(v.ai.createGateway({ apiKey: "x", fetch })("openai/gpt-5-mini"));
    await v.ai.generateText({ model, prompt: "x", providerOptions: { lancelot: { customerId: "c1" }, gateway: { models: ["anthropic/claude-haiku-4-5"] } } });
    await l.done();
    assert.deepEqual(l.events.map((e: Any) => [e.provider, e.model, e.customer_id, e.input_tokens, e.output_tokens]), [["vercel", "openai/gpt-5-mini", "c1", 10, 5]]);
    assert.ok(!JSON.stringify(sent).includes("lancelot"));
  });

  test(`${name}: a route handler's stream is recorded once it is read, and flushes`, async () => {
    const m = models(v);
    const l = lancelot();
    const res: Response = v.ai.streamText({ model: l.lc.wrapModel(m.chat, { customerId: "c1" }), prompt: "x" }).toTextStreamResponse();
    assert.equal(await res.text(), "hi");
    await l.lc.flush();
    assert.equal(l.events.length, 1);
  });

  test(`${name}: a refusal after a retry is the AI SDK's RetryError with ours in lastError`, async () => {
    const m = models(v);
    m.net.fail = [429];
    const l = lancelot({ authorization: "enforce" }, (n: number) => (n === 1 ? { decision: "allow" } : { decision: "refuse", detail: "budget" }));
    const call = v.ai.generateText({ model: l.lc.wrapModel(m.claude), prompt: "x", maxOutputTokens: 100 });
    await assert.rejects(call, (e: Any) => v.ai.RetryError.isInstance(e) && e.lastError instanceof LancelotBlockedError);
  });
}

// ---------------------------------------------------------------------------

const USER = [{ role: "user", content: [{ type: "text", text: "x" }] }];
const openaiModel = { provider: "openai.responses", modelId: "gpt-5-mini", config: { url: () => "https://api.openai.com/v1" } };
const claudeModel = { provider: "anthropic.messages", modelId: "claude-haiku-4-5", config: { baseURL: "https://api.anthropic.com/v1" } };
const geminiModel = { provider: "google.generative-ai", modelId: "models/gemini-2.5-flash", config: { baseURL: "https://generativelanguage.googleapis.com/v1beta" } };
const reason = (model: object, params: Any) => describeAiSdkCall(model, { prompt: USER, maxOutputTokens: 10, ...params }).unbounded_reason;

test("describe: what has no provable ceiling says why", () => {
  const file = (part: Any) => ({ prompt: [{ role: "user", content: [part] }] });
  const cases: [object, Any, string | undefined][] = [
    [openaiModel, {}, undefined],
    [openaiModel, file({ type: "file", mediaType: "application/pdf", data: "x" }), "documents"],
    [openaiModel, file({ type: "file", mediaType: "audio/wav", data: "x" }), "audio"],
    [openaiModel, file({ type: "file", mediaType: "video/mp4", data: "x" }), "video"],
    [openaiModel, file({ type: "hologram" }), "hologram"],
    [openaiModel, { tools: [{ type: "provider-defined", id: "openai.web_search", name: "web_search", args: {} }] }, "server_tools"],
    [openaiModel, { tools: [{ type: "provider", id: "openai.web_search", name: "web_search", args: {} }] }, "server_tools"],
    [openaiModel, { tools: [{ type: "function", name: "add", inputSchema: {} }] }, undefined],
    [openaiModel, { providerOptions: { openai: { previousResponseId: "r" } } }, "server_state"],
    [openaiModel, { providerOptions: { openai: { serviceTier: "priority" } } }, "service_tier"],
    [openaiModel, { providerOptions: { openai: { somethingNew: 1 } } }, "somethingNew"],
    [openaiModel, { providerOptions: { anthropic: { speed: "fast" } } }, undefined], // another provider's options aren't sent
    [openaiModel, { prompt: [{ role: "assistant", content: [{ type: "text", text: "x", providerOptions: { openai: { itemId: "msg_1" } } }] }] }, "server_state"],
    [openaiModel, { prompt: [{ role: "assistant", content: [{ type: "text", text: "x", providerOptions: { openai: { itemId: "msg_1" } } }] }], providerOptions: { openai: { store: false } } }, undefined],
    [openaiModel, { prompt: [{ role: "assistant", content: [{ type: "reasoning", text: "", providerOptions: { openai: { itemId: "rs_1", reasoningEncryptedContent: "abc" } } }] }] }, undefined],
    [{ ...openaiModel, config: { url: () => "https://proxy.example/v1" } }, {}, "base_url"],
    [{ provider: "openai.responses", modelId: "gpt-5-mini" }, {}, "base_url"],
    [claudeModel, { providerOptions: { anthropic: { speed: "fast" } } }, "fast_mode"],
    [claudeModel, { providerOptions: { anthropic: { inferenceGeo: "us" } } }, "inference_geo"],
    [claudeModel, { providerOptions: { anthropic: { mcpServers: [{ url: "x" }] } } }, "mcp_servers"],
    [claudeModel, { providerOptions: { anthropic: { contextManagement: { edits: [{ type: "compact_20260112" }] } } } }, "context_management"],
    [claudeModel, { providerOptions: { anthropic: { contextManagement: { edits: [{ type: "clear_tool_uses_20250919" }] }, cacheControl: { type: "ephemeral" } } } }, undefined],
    [claudeModel, { providerOptions: { anthropic: { fallbacks: "default" } } }, "fallbacks"],
    [geminiModel, { providerOptions: { google: { cachedContent: "c" } } }, "cached_content"],
    [geminiModel, { providerOptions: { google: { responseModalities: ["TEXT", "IMAGE"] } } }, "output_modalities"],
    [geminiModel, { providerOptions: { vertex: { serviceTier: "priority" } } }, "service_tier"],
    [geminiModel, { maxOutputTokens: 70_000 }, "continuation"],
  ];
  for (const [model, params, expected] of cases) assert.equal(reason(model, params), expected, JSON.stringify(params));
});

test("describe: images are counted, and their data isn't measured", () => {
  const big = "a".repeat(5000);
  const d = describeAiSdkCall(openaiModel, {
    maxOutputTokens: 10,
    prompt: [
      { role: "system", content: "be nice" },
      { role: "user", content: [{ type: "file", mediaType: "image/png", data: new Uint8Array(5000) }, { type: "file", mediaType: "image/*", data: { type: "data", data: big } }] },
      {
        role: "tool",
        content: [
          { type: "tool-result", toolCallId: "1", toolName: "shot", output: { type: "content", value: [{ type: "media", mediaType: "image/png", data: big }, { type: "image-data", mediaType: "image/png", data: big }, { type: "text", text: "ok" }] } },
          { type: "tool-result", toolCallId: "2", toolName: "json", output: { type: "json", value: { type: "file", text: "b".repeat(400) } } },
        ],
      },
    ],
    responseFormat: { type: "json", schema: {} },
  });
  assert.equal(d.images, 4);
  assert.equal(d.messages, 3);
  assert.equal(d.tools, true);
  assert.equal(d.unbounded_reason, undefined);
  assert.ok(d.input_bytes > 400 && d.input_bytes < 2000);
});

test("describe: a router's fallbacks are named", () => {
  const gateway = { provider: "gateway", modelId: "openai/gpt-5-mini", config: { baseURL: "https://ai-gateway.vercel.sh/v4/ai" } };
  const g = describeAiSdkCall(gateway, { prompt: USER, providerOptions: { gateway: { models: ["anthropic/claude-haiku-4-5"] } } });
  assert.deepEqual([g.provider, g.model, g.fallback_models], ["vercel", "openai/gpt-5-mini", ["anthropic/claude-haiku-4-5"]]);
  const router = { provider: "openrouter", modelId: "openai/gpt-5-mini", settings: { models: ["a/b"], extraBody: { models: ["c/d"] } }, config: {} };
  assert.deepEqual(describeAiSdkCall(router, { prompt: USER, providerOptions: { openrouter: { models: ["e/f"] } } }).fallback_models, ["e/f", "a/b", "c/d"]);
});

test("a call is recorded under whoever billed it", async () => {
  const usage = { inputTokens: { total: 10, noCache: 10, cacheRead: 0, cacheWrite: 0 }, outputTokens: { total: 5, text: 5, reasoning: 0 }, raw: { cost: 0.5 } };
  const cases: [string, string, string | undefined, WrapOptions, [string, string, string | undefined, number | undefined]][] = [
    ["amazon-bedrock", "us.anthropic.claude-haiku-4-5-20251001-v1:0", undefined, {}, ["anthropic", "us.anthropic.claude-haiku-4-5-20251001-v1:0", "aws", undefined]],
    ["amazon-bedrock", "amazon.nova-pro-v1:0", undefined, {}, ["bedrock", "amazon.nova-pro-v1:0", "aws", undefined]],
    ["bedrock.anthropic.messages", "anthropic.claude-haiku-4-5", undefined, {}, ["anthropic", "anthropic.claude-haiku-4-5", "aws", undefined]],
    ["googleVertex.anthropic.messages", "claude-haiku-4-5", undefined, {}, ["anthropic", "claude-haiku-4-5", "gcp", undefined]],
    ["google.vertex.chat", "gemini-2.5-flash", undefined, {}, ["google", "gemini-2.5-flash", "gcp", undefined]],
    ["vertex.maas.chat", "deepseek-ai/deepseek-v3.2-maas", undefined, {}, ["vertex", "deepseek-ai/deepseek-v3.2-maas", "gcp", undefined]],
    ["azure.responses", "my-deployment", "https://r.openai.azure.com/openai/v1", {}, ["openai", "my-deployment", "azure", undefined]],
    ["gateway", "openai/gpt-5-mini", "https://ai-gateway.vercel.sh/v4/ai", {}, ["vercel", "openai/gpt-5-mini", undefined, undefined]],
    ["openrouter", "openai/gpt-5-mini", "https://openrouter.ai/api/v1", {}, ["openrouter", "openai/gpt-5-mini", undefined, 0.5]],
    ["openai.chat", "llama", "https://api.groq.com/openai/v1", {}, ["groq", "llama", undefined, undefined]],
    ["togetherai.chat", "llama", undefined, {}, ["together", "llama", undefined, undefined]],
    ["lmstudio.chat", "llama", "http://localhost:1234/v1", {}, ["lmstudio", "llama", undefined, undefined]],
    ["lmstudio.chat", "llama", "http://localhost:1234/v1", { provider: "vllm", billedBy: "aws" }, ["vllm", "llama", "aws", undefined]],
  ];
  for (const [provider, modelId, url, options, expected] of cases) {
    const l = lancelot();
    const used = provider.startsWith("google.") ? { ...usage, raw: { promptTokenCount: 10, candidatesTokenCount: 5 } } : usage;
    const model = { specificationVersion: "v3", provider, modelId, supportedUrls: {}, config: { baseURL: url }, doGenerate: async () => ({ content: [], finishReason: { unified: "stop", raw: "stop" }, usage: used, warnings: [] }), doStream: async () => ({}) };
    await wrapModel(l.lc, model, options as WrapOptions<Any>).doGenerate();
    await l.done();
    const e = l.events[0];
    assert.deepEqual([e.provider, e.model, e.billed_by, e.cost_usd], expected, provider);
  }
});

test("usage: v5 counts Claude's cache apart from its input, on Bedrock too", () => {
  const flat = { inputTokens: 50, outputTokens: 20, totalTokens: 70, cachedInputTokens: 40 };
  const expected = { inputTokens: 100, outputTokens: 20, cachedInputTokens: 40, cacheWriteTokens: 10, cacheWrite1hTokens: 0 };
  assert.deepEqual(usageFromAiSdk(flat, { anthropic: { usage: { input_tokens: 50, cache_read_input_tokens: 40, cache_creation_input_tokens: 10 } } }), expected);
  assert.deepEqual(usageFromAiSdk(flat, { bedrock: { usage: { cacheWriteInputTokens: 10 } } }), expected);
  assert.deepEqual(usageFromAiSdk(flat, { openai: {} }), { ...expected, inputTokens: 50, cacheWriteTokens: 0 });
  assert.equal(usageFromAiSdk({ inputTokens: undefined, outputTokens: undefined }), null);
  assert.equal(usageFromAiSdk({ inputTokens: { total: undefined }, outputTokens: { total: undefined } }), null);
  const bedrock = { inputTokens: { total: 100, cacheRead: 0, cacheWrite: 30 }, outputTokens: { total: 1 } };
  assert.equal(usageFromAiSdk(bedrock, { bedrock: { usage: { cacheDetails: [{ ttl: "1h", inputTokens: 30 }] } } })?.cacheWrite1hTokens, 30);
});

test("wrapModel refuses what it can't watch", () => {
  const { lc } = lancelot();
  assert.throws(() => lc.wrapModel("openai/gpt-5-mini" as Any), /gateway\("openai\/gpt-5-mini"\)/);
  assert.throws(() => lc.wrapModel(models(VERSIONS[2]![1]).image), /trackCost/);
  assert.throws(() => lc.wrapModel(undefined as Any), TypeError);
});

test("a wrapped model isn't rebuilt without its wrapper by Vercel Workflow", () => {
  const { lc } = lancelot();
  const m = models(VERSIONS[2]![1]);
  const model = lc.wrapModel(m.responses);
  assert.equal(model.constructor, Object);
  assert.equal(model.modelId, "gpt-5-mini");
  assert.equal(model.provider, "openai.responses");
});
