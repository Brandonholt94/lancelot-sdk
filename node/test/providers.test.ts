// Every way of calling a model, through the real provider SDKs on a fake
// network: what the provider was asked for is what Lancelot records. The other
// tests use stand-ins shaped like the SDKs, which can't notice a helper that
// sends its own requests.
import assert from "node:assert/strict";
import { test } from "node:test";
import Anthropic from "@anthropic-ai/sdk";
import { betaZodTool } from "@anthropic-ai/sdk/helpers/beta/zod";
import { zodOutputFormat } from "@anthropic-ai/sdk/helpers/zod";
import OpenAI from "openai";
import { zodResponseFormat, zodTextFormat } from "openai/helpers/zod";
import { z } from "zod";
import { Lancelot, LancelotBlockedError, wrapAnthropic, wrapOpenAI } from "../src/index.ts";

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type Any = any;
type Mode = "off" | "shadow" | "enforce";

const json = (o: unknown, status = 200) =>
  new Response(JSON.stringify(o), { status, headers: { "content-type": "application/json", "request-id": "req_1", "x-request-id": "req_1" } });
const sse = (events: Any[], done = false) =>
  new Response(events.map((e) => `${e.type ? `event: ${e.type}\n` : ""}data: ${JSON.stringify(e)}\n\n`).join("") + (done ? "data: [DONE]\n\n" : ""), {
    headers: { "content-type": "text/event-stream" },
  });

/** A fake provider. `toolTurns` answers that many requests with a tool call first. */
class Network {
  sent = 0;
  text = '{"a":1}';
  toolTurns = 0;
  status = 200;
  /** Added to every OpenAI usage block: a host's own fields, such as OpenRouter's cost. */
  usageExtra: Any = {};

  private body(init: Any) {
    this.sent++;
    return { b: JSON.parse(init.body), id: `call_${this.sent}`, tool: this.toolTurns-- > 0 };
  }

  anthropic = async (_url: unknown, init: unknown): Promise<Response> => {
    const { b, id, tool } = this.body(init);
    if (this.status !== 200) return json({ type: "error", error: { type: "invalid_request_error", message: "no" } }, this.status);
    const block = tool ? { type: "tool_use", id: `tu_${id}`, name: "add", input: { a: 1 } } : { type: "text", text: this.text };
    const message = { id, type: "message", role: "assistant", model: b.model, content: [block], stop_reason: tool ? "tool_use" : "end_turn", stop_sequence: null, usage: { input_tokens: 100, output_tokens: 20 } };
    if (!b.stream) return json(message);
    return sse([
      { type: "message_start", message: { ...message, content: [], stop_reason: null, usage: { input_tokens: 100, output_tokens: 1 } } },
      { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } },
      { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: this.text } },
      { type: "content_block_stop", index: 0 },
      { type: "message_delta", delta: { stop_reason: "end_turn", stop_sequence: null }, usage: { output_tokens: 20 } },
      { type: "message_stop" },
    ]);
  };

  openai = async (url: unknown, init: unknown): Promise<Response> => {
    const { b, id, tool } = this.body(init);
    if (this.status !== 200) return json({ error: { message: "no", type: "invalid_request_error", code: null, param: null } }, this.status);
    if (new URL(String(url)).pathname.includes("/responses")) {
      const response = {
        id, object: "response", model: b.model, status: "completed",
        output: [{ type: "message", id: "m", role: "assistant", status: "completed", content: [{ type: "output_text", text: this.text, annotations: [] }] }],
        usage: { input_tokens: 100, output_tokens: 20, total_tokens: 120, ...this.usageExtra },
      };
      if (!b.stream) return json(response);
      return sse([
        { type: "response.created", sequence_number: 0, response: { ...response, status: "in_progress", output: [], usage: null } },
        { type: "response.completed", sequence_number: 1, response },
      ]);
    }
    const usage = { prompt_tokens: 100, completion_tokens: 20, total_tokens: 120, ...this.usageExtra };
    const call = { id: "c1", type: "function", function: { name: "add", arguments: '{"a":1}' } };
    const message = tool ? { role: "assistant", content: null, tool_calls: [call] } : { role: "assistant", content: this.text, refusal: null };
    const finish_reason = tool ? "tool_calls" : "stop";
    if (!b.stream) return json({ id, object: "chat.completion", created: 1, model: b.model, choices: [{ index: 0, message, finish_reason, logprobs: null }], usage });
    const chunk = (x: object) => ({ id, object: "chat.completion.chunk", created: 1, model: b.model, ...x });
    const delta = tool ? { role: "assistant", tool_calls: [{ index: 0, ...call }] } : message;
    return sse(
      [
        chunk({ choices: [{ index: 0, delta, finish_reason: null }] }),
        chunk({ choices: [{ index: 0, delta: {}, finish_reason }] }),
        ...(b.stream_options?.include_usage ? [chunk({ choices: [], usage })] : []),
      ],
      true,
    );
  };
}

function setup(mode: Mode, decision: "allow" | "refuse" = "allow") {
  const net = new Network();
  const events: Any[] = [];
  const checks: Any[] = [];
  const settles: Any[] = [];
  const fetch = (async (url: unknown, init: Any) => {
    const path = new URL(String(url)).pathname;
    const body = init?.body ? JSON.parse(init.body) : null;
    if (path.endsWith("/events")) events.push(...body.events);
    if (path.endsWith("/settle")) settles.push(body);
    if (path.endsWith("/authorize")) {
      checks.push(body);
      return json({ decision, id: "a1", observe: mode === "shadow" });
    }
    return json({ ok: true });
  }) as typeof globalThis.fetch;
  const lc = new Lancelot({ apiKey: "lc_test", baseUrl: "https://lancelot.test", authorization: mode, fetch });
  const anthropic = new Anthropic({ apiKey: "x", maxRetries: 0, fetch: net.anthropic as Any });
  const openai = new OpenAI({ apiKey: "x", maxRetries: 0, fetch: net.openai as Any });
  return {
    net, events, checks, settles, lc,
    a: wrapAnthropic(lc, anthropic, { customerId: "c1" }) as Any,
    o: wrapOpenAI(lc, openai, { customerId: "c1" }) as Any,
    async done() {
      await new Promise((r) => setTimeout(r, 10)); // stream helpers report just after their last event
      await lc.flush();
    },
  };
}

const schema = z.object({ a: z.number() });
const A = { model: "claude-haiku-4-5", max_tokens: 100, messages: [{ role: "user", content: "hi" }] };
const AP = { ...A, output_config: { format: zodOutputFormat(schema) } };
const O = { model: "gpt-5-mini", messages: [{ role: "user", content: "hi" }] };
const OP = { ...O, response_format: zodResponseFormat(schema, "z") };
const R = { model: "gpt-5-mini", input: "hi" };
const aTool = () => betaZodTool({ name: "add", description: "d", inputSchema: schema, run: () => "2" });
const oTool = { type: "function", function: { name: "add", parameters: { type: "object", properties: {} }, function: () => "2" } };
const drain = async (s: AsyncIterable<unknown>) => {
  for await (const _ of s);
};
const badAnswer = async (net: Network, f: () => Promise<unknown>) => {
  net.text = '{"a":'; // cut off part way: billed, then rejected by the provider SDK's own parser
  await assert.rejects(f());
};

const CALLS: Record<string, (x: { a: Any; o: Any; net: Network }) => Promise<unknown>> = {
  "anthropic create": ({ a }) => a.messages.create(A),
  "anthropic create, streamed": async ({ a }) => drain(await a.messages.create({ ...A, stream: true })),
  "anthropic stream()": ({ a }) => a.messages.stream(A).finalMessage(),
  "anthropic parse()": async ({ a }) => assert.equal((await a.messages.parse(AP)).parsed_output.a, 1),
  "anthropic parse(), answer doesn't fit": ({ a, net }) => badAnswer(net, () => a.messages.parse(AP)),
  "anthropic beta parse()": async ({ a }) => assert.equal((await a.beta.messages.parse(AP)).parsed_output.a, 1),
  "anthropic tool runner, two requests": async ({ a, net }) => {
    net.toolTurns = 1;
    await a.beta.messages.toolRunner({ ...A, tools: [aTool()] });
    assert.equal(net.sent, 2);
  },
  "anthropic thread": ({ a }) => a.beta.messages.thread({ model: A.model, max_tokens: 100 }).send(A.messages),
  "anthropic withResponse()": async ({ a }) => {
    const r = await a.messages.create(A).withResponse();
    assert.equal(r.data.type, "message");
    assert.equal(r.request_id, "req_1");
  },
  "anthropic streamed withResponse()": async ({ a }) => drain((await a.messages.create({ ...A, stream: true }).withResponse()).data),
  "anthropic withOptions()": ({ a }) => a.withOptions({ timeout: 5000 }).messages.create(A),
  "anthropic withOptions() parse()": ({ a }) => a.withOptions({ timeout: 5000 }).messages.parse(AP),
  "openai chat create": ({ o }) => o.chat.completions.create(O),
  "openai chat create, streamed": async ({ o }) => drain(await o.chat.completions.create({ ...O, stream: true })),
  "openai chat stream()": ({ o }) => o.chat.completions.stream(O).finalChatCompletion(),
  "openai chat parse()": async ({ o }) => assert.equal((await o.chat.completions.parse(OP)).choices[0].message.parsed.a, 1),
  "openai chat parse(), answer doesn't fit": ({ o, net }) => badAnswer(net, () => Promise.resolve(o.chat.completions.parse(OP))),
  "openai runTools, two requests": async ({ o, net }) => {
    net.toolTurns = 1;
    await o.chat.completions.runTools({ ...O, tools: [oTool] }).finalContent();
    assert.equal(net.sent, 2);
  },
  "openai runTools streamed, two requests": async ({ o, net }) => {
    net.toolTurns = 1;
    await o.chat.completions.runTools({ ...O, tools: [oTool], stream: true }).finalContent();
    assert.equal(net.sent, 2);
  },
  "openai withResponse()": async ({ o }) => assert.ok((await o.chat.completions.create(O).withResponse()).data.id),
  "openai withOptions()": ({ o }) => o.withOptions({ timeout: 5000 }).chat.completions.create(O),
  "openai responses create": ({ o }) => o.responses.create(R),
  "openai responses stream()": ({ o }) => o.responses.stream(R).finalResponse(),
  "openai responses parse()": async ({ o }) => assert.equal((await o.responses.parse({ ...R, text: { format: zodTextFormat(schema, "z") } })).output_parsed.a, 1),
  "openai responses compact": ({ o }) => o.responses.compact(R),
  "openai beta responses create": ({ o }) => o.beta.responses.create(R),
};

for (const [name, call] of Object.entries(CALLS)) {
  for (const mode of ["off", "shadow"] as const) {
    test(`real SDKs, ${mode}: ${name}`, async () => {
      const x = setup(mode);
      await call(x);
      await x.done();
      assert.ok(x.net.sent > 0);
      assert.equal(x.events.length, x.net.sent, "every request the provider saw is recorded, once");
      for (const e of x.events) {
        assert.equal(e.customer_id, "c1");
        assert.equal(e.input_tokens, 100);
        assert.equal(e.output_tokens, 20);
      }
      // Shadow checks every Messages, Chat Completions and Responses request; compaction isn't one.
      assert.equal(x.checks.length, mode === "shadow" && !name.includes("compact") ? x.net.sent : 0);
    });
  }
}

test("real SDKs: a stream() stopped early is recorded, and its permission settles at the maximum", async () => {
  const x = setup("shadow");
  const stream = x.a.messages.stream(A);
  await assert.rejects(async () => {
    for await (const e of stream) if (e.type === "content_block_delta") stream.abort();
    await stream.finalMessage();
  });
  await x.done();
  assert.equal(x.events.length, 1);
  assert.equal(x.events[0].input_tokens, 100);
  assert.equal(x.events[0].authorization_key, undefined, "the partial amount must not settle it");
  assert.equal(x.settles.length, 1);
});

test("real SDKs: asResponse() hands over the untouched response", async () => {
  for (const mode of ["off", "shadow", "enforce"] as const) {
    const x = setup(mode);
    const r: Response = await x.a.messages.create(A).asResponse();
    assert.equal(((await r.json()) as Any).type, "message");
  }
});

test("real SDKs, shadow: the provider's own handling of the call is unchanged", async () => {
  // asResponse() inside the wrapper would switch off the provider's retry of a dropped response.
  const x = setup("shadow");
  const raw = new Anthropic({ apiKey: "x", fetch: x.net.anthropic as Any });
  const create = raw.messages.create.bind(raw.messages);
  let read = 0;
  raw.messages.create = ((...args: Any[]) => {
    const p = (create as Any)(...args);
    const asResponse = p.asResponse.bind(p);
    p.asResponse = () => (read++, asResponse());
    return p;
  }) as Any;
  await (wrapAnthropic(x.lc, raw) as Any).messages.create(A);
  assert.equal(read, 0);
});

test("real SDKs, enforce: parse() asks first, runs when allowed and sends nothing when refused", async () => {
  for (const path of ["messages", "beta"] as const) {
    const of = (a: Any) => (path === "beta" ? a.beta.messages : a.messages);
    const ok = setup("enforce");
    assert.equal((await of(ok.a).parse(AP)).parsed_output.a, 1);
    await ok.done();
    assert.deepEqual([ok.checks.length, ok.net.sent, ok.events.length], [1, 1, 1]);
    assert.ok(ok.events[0].authorization_key);

    const no = setup("enforce", "refuse");
    await assert.rejects(of(no.a).parse(AP), (e: unknown) => e instanceof LancelotBlockedError && e.reason === "authorization_refused");
    assert.equal(no.net.sent, 0);
  }
});

test("real SDKs, enforce: withResponse() works, and a refusal rejects once", async () => {
  const ok = setup("enforce");
  assert.equal((await ok.a.messages.create(A).withResponse()).data.type, "message");
  await ok.done();
  assert.equal(ok.events.length, 1);

  const unhandled: unknown[] = [];
  const on = (e: unknown) => unhandled.push(e);
  process.on("unhandledRejection", on);
  const no = setup("enforce", "refuse");
  await assert.rejects(no.a.messages.create(A).withResponse(), LancelotBlockedError);
  await new Promise((r) => setTimeout(r, 10));
  process.off("unhandledRejection", on);
  assert.deepEqual(unhandled, []);
  assert.equal(no.net.sent, 0);
});

test("real SDKs: a request the provider rejects isn't recorded, and its permission settles at zero", async () => {
  const x = setup("shadow");
  x.net.status = 400;
  await assert.rejects(x.a.messages.parse(AP), (e: Any) => e.status === 400);
  await x.done();
  assert.equal(x.events.length, 0);
  assert.equal(x.settles.length, 1);
});

const OM = { ...O, max_completion_tokens: 100 };
const RM = { ...R, max_output_tokens: 100 };
const ENFORCED: Record<string, (o: Any) => Promise<unknown>> = {
  "chat create": (o) => o.chat.completions.create(OM),
  "chat create, streamed": async (o) => drain(await o.chat.completions.create({ ...OM, stream: true })),
  "chat parse()": async (o) => assert.equal((await o.chat.completions.parse({ ...OP, max_completion_tokens: 100 })).choices[0].message.parsed.a, 1),
  "responses create": (o) => o.responses.create(RM),
  "responses create, streamed": async (o) => drain(await o.responses.create({ ...RM, stream: true })),
  "responses parse()": async (o) =>
    assert.equal((await o.responses.parse({ ...RM, text: { format: zodTextFormat(schema, "z") } })).output_parsed.a, 1),
  "withResponse()": async (o) => assert.ok((await o.chat.completions.create(OM).withResponse()).data.id),
  "withOptions()": (o) => o.withOptions({ timeout: 5000 }).chat.completions.create(OM),
};

for (const [name, call] of Object.entries(ENFORCED)) {
  test(`real SDKs, enforce: openai ${name} asks first, sends once, and its event settles it`, async () => {
    const ok = setup("enforce");
    await call(ok.o);
    await ok.done();
    assert.deepEqual([ok.checks.length, ok.net.sent, ok.events.length], [1, 1, 1]);
    assert.equal(ok.checks[0].provider, "openai");
    assert.equal(ok.checks[0].max_output_tokens, 100);
    assert.equal(ok.checks[0].unbounded_reason, undefined, JSON.stringify(ok.checks[0]));
    assert.equal(ok.events[0].authorization_key, ok.checks[0].key);

    const no = setup("enforce", "refuse");
    await assert.rejects(call(no.o), (e: unknown) => e instanceof LancelotBlockedError && e.reason === "authorization_refused");
    assert.equal(no.net.sent, 0);
  });
}

test("real SDKs, enforce: runTools checks each request it sends", async () => {
  for (const stream of [false, true]) {
    const x = setup("enforce");
    x.net.toolTurns = 1;
    await x.o.chat.completions.runTools({ ...OM, tools: [oTool], ...(stream ? { stream: true } : {}) }).finalContent();
    await x.done();
    assert.deepEqual([x.checks.length, x.net.sent, x.events.length], [2, 2, 2], `stream: ${stream}`);
    assert.deepEqual(new Set(x.events.map((e: Any) => e.authorization_key)), new Set(x.checks.map((c: Any) => c.key)));
  }
});

test("real SDKs, enforce: openai stream() helpers and calls it can't check are refused; nothing is sent", async () => {
  const x = setup("enforce");
  const refused = (e: unknown) => e instanceof LancelotBlockedError && e.reason === "authorization_unsupported";
  assert.throws(() => x.o.chat.completions.stream(OM), refused);
  assert.throws(() => x.o.responses.stream(RM), refused);
  assert.throws(() => x.o.embeddings.create({ model: "text-embedding-3-small", input: "hi" }), refused);
  assert.throws(() => x.o.responses.compact(R), refused);
  assert.throws(() => x.o.completions.create({ model: "gpt-3.5-turbo-instruct", prompt: "hi" }), refused);
  assert.equal(x.net.sent, 0);
  // Calls that only store data cost nothing: they pass, unchecked.
  for (const free of [() => x.o.beta.threads.create({}), () => x.o.conversations.items.create("conv_1", { items: [] })]) {
    await free().catch(() => {}); // the fake network doesn't answer these properly; only what was sent matters
  }
  assert.equal(x.net.sent, 2);
  assert.equal(x.checks.length, 0);
});

test("real SDKs, enforce: an openai request without an output limit is checked as unbounded", async () => {
  const x = setup("enforce");
  await x.o.chat.completions.create(O);
  assert.equal(x.checks[0].max_output_tokens, undefined);
});

test("real SDKs, enforce: the openai client's own retries are off; a provider rejection settles at zero", async () => {
  const x = setup("enforce");
  const retrying = wrapOpenAI(x.lc, new OpenAI({ apiKey: "x", maxRetries: 3, fetch: x.net.openai as Any }), { customerId: "c1" }) as Any;
  x.net.status = 500;
  await assert.rejects(retrying.chat.completions.create(OM), (e: Any) => e.status === 500);
  assert.equal(x.net.sent, 1, "one billable attempt, not four");
  x.net.status = 400;
  await assert.rejects(retrying.responses.create(RM), (e: Any) => e.status === 400);
  await x.done();
  assert.equal(x.events.length, 0);
  assert.deepEqual(x.settles.flatMap((s: Any) => s.settlements).map((s: Any) => s.cost_usd), [0]);
});

test("real SDKs, shadow: an openai client on another base URL is checked as unbounded", async () => {
  const x = setup("shadow");
  const other = wrapOpenAI(x.lc, new OpenAI({ apiKey: "x", baseURL: "https://openrouter.example/api/v1", fetch: x.net.openai as Any })) as Any;
  await other.chat.completions.create(OM);
  await x.done();
  assert.equal(x.checks[0].unbounded_reason, "base_url");
  await x.o.chat.completions.create(OM);
  assert.equal(x.checks[1].unbounded_reason, undefined);
});

const on = (x: ReturnType<typeof setup>, baseURL: string, options: Any = {}) =>
  wrapOpenAI(x.lc, new OpenAI({ apiKey: "x", baseURL, maxRetries: 0, fetch: x.net.openai as Any }), options) as Any;

test("real SDKs: an openai client on another host records that host, and its reported cost", async () => {
  const x = setup("off");
  x.net.usageExtra = { cost: 0.0042, is_byok: false };
  const router = on(x, "https://openrouter.ai/api/v1");
  await router.chat.completions.create({ ...O, model: "anthropic/claude-sonnet-4.5" });
  for await (const _ of await router.chat.completions.create({ ...O, model: "anthropic/claude-sonnet-4.5", stream: true }));
  await router.responses.create({ model: "nousresearch/hermes-4-405b", input: "hi" });
  // A host that doesn't report its cost: priced from its table, any cost-like field ignored.
  await on(x, "https://api.together.ai/v1").chat.completions.create({ ...O, model: "moonshotai/Kimi-K3" });
  // OpenAI itself, unchanged.
  await x.o.chat.completions.create(O);
  // A host Lancelot doesn't know, named by the wrapper.
  await on(x, "http://localhost:8000/v1", { provider: "vLLM" }).chat.completions.create({ ...O, model: "Hermes-4-70B" });
  await x.done();
  assert.deepEqual(
    x.events.map((e: Any) => [e.provider, e.model, e.cost_usd]),
    [
      ["openrouter", "anthropic/claude-sonnet-4.5", 0.0042],
      ["openrouter", "anthropic/claude-sonnet-4.5", 0.0042],
      ["openrouter", "nousresearch/hermes-4-405b", 0.0042],
      ["together", "moonshotai/Kimi-K3", undefined],
      ["openai", "gpt-5-mini", undefined],
      ["vllm", "Hermes-4-70B", undefined],
    ],
  );
  assert.equal(x.events[3].input_tokens, 100);
});

test("real SDKs, shadow: a call on another host is checked as that provider", async () => {
  const x = setup("shadow");
  await on(x, "https://api.groq.com/openai/v1").chat.completions.create({ ...OM, model: "openai/gpt-oss-120b" });
  await on(x, "https://api.groq.com/openai/v1").withOptions({ timeout: 5000 }).chat.completions.create({ ...OM, model: "openai/gpt-oss-120b" });
  await x.done();
  assert.deepEqual(x.checks.map((c: Any) => c.provider), ["groq", "groq"]);
  assert.deepEqual(x.events.map((e: Any) => e.provider), ["groq", "groq"]);
});

test("real SDKs, enforce: OpenRouter's fallback list is checked, and a refused fallback is named", async () => {
  const net = new Network();
  const checks: Any[] = [];
  let reply: Any = { decision: "allow", authorization_id: "a1", offline: "refuse" };
  const fetch = (async (url: unknown, init: Any) => {
    if (new URL(String(url)).pathname.endsWith("/authorize")) {
      checks.push(JSON.parse(init.body));
      return json(reply);
    }
    return json({ ok: true });
  }) as typeof globalThis.fetch;
  const lc = new Lancelot({ apiKey: "lc_test", baseUrl: "https://lancelot.test", authorization: "enforce", fetch });
  const router = wrapOpenAI(lc, new OpenAI({ apiKey: "x", baseURL: "https://openrouter.ai/api/v1", maxRetries: 0, fetch: net.openai as Any }), { agentId: "a" }) as Any;
  const models = ["anthropic/claude-haiku-4.5", "openai/gpt-5", "anthropic/claude-haiku-4.5", 7];
  await router.chat.completions.create({ ...OM, model: "anthropic/claude-haiku-4.5", models });
  assert.equal(checks[0].provider, "openrouter");
  assert.equal(checks[0].model, "anthropic/claude-haiku-4.5");
  assert.deepEqual(checks[0].fallback_models, ["openai/gpt-5"], "the model asked for, repeats and non-names are dropped");
  // No "model": OpenRouter serves the first of "models".
  await router.chat.completions.create({ ...OM, model: undefined, models: ["openai/gpt-5", "x-ai/grok-5"] });
  assert.equal(checks[1].model, "openai/gpt-5");
  assert.deepEqual(checks[1].fallback_models, ["x-ai/grok-5"]);
  // Without a list, nothing new is sent.
  await router.chat.completions.create({ ...OM, model: "openai/gpt-5" });
  assert.equal("fallback_models" in checks[2], false);
  assert.equal(net.sent, 3);

  reply = { decision: "refuse", reason: "model_not_allowed", refused_model: "openrouter/openai/gpt-5", offline: "refuse" };
  await assert.rejects(router.chat.completions.create({ ...OM, model: "anthropic/claude-haiku-4.5", models }), (e: Any) => {
    assert.ok(e instanceof LancelotBlockedError);
    assert.equal(e.detail, "model_not_allowed");
    assert.equal(e.refusedModel, "openrouter/openai/gpt-5");
    assert.match(e.message, /model_not_allowed: openrouter\/openai\/gpt-5/);
    return true;
  });
  assert.equal(net.sent, 3, "nothing goes out");
});

test("real SDKs, enforce: a request option body replaces the body, so the check describes it", async () => {
  const x = setup("enforce");
  await x.o.chat.completions.create(OM, { body: { ...OM, model: "gpt-5" } });
  assert.equal(x.checks[0].model, "gpt-5", "the model actually sent");
  await x.a.messages.create(A, { body: { ...A, model: "claude-opus-5" } });
  assert.equal(x.checks[1].model, "claude-opus-5");
  await x.o.chat.completions.create(OM);
  assert.equal(x.checks[2].model, "gpt-5-mini");
});

test("the cloud that bills a call, through the real clients", async () => {
  const { net, events, lc, done } = setup("off");
  const openai = (baseURL?: string) => new OpenAI({ apiKey: "x", maxRetries: 0, baseURL, fetch: net.openai as Any });
  const anthropic = (baseURL?: string) => new Anthropic({ apiKey: "x", maxRetries: 0, baseURL, fetch: net.anthropic as Any });
  const azure = "https://acme.openai.azure.com/openai/v1";
  const calls: [() => Promise<unknown>, string | undefined][] = [
    [() => wrapOpenAI(lc, openai()).chat.completions.create(O as Any), undefined],
    [() => wrapOpenAI(lc, openai(azure)).chat.completions.create(O as Any), "azure"],
    [() => wrapOpenAI(lc, openai(azure)).responses.create(R), "azure"],
    // Naming the provider doesn't lose the cloud, and a copy keeps it.
    [() => wrapOpenAI(lc, openai(azure), { provider: "xai" }).withOptions({ timeout: 5000 }).chat.completions.create(O as Any), "azure"],
    [() => wrapAnthropic(lc, anthropic()).messages.create(A as Any), undefined],
    [() => wrapAnthropic(lc, anthropic("https://bedrock-runtime.us-east-1.amazonaws.com")).messages.create(A as Any), "aws"],
    [() => wrapAnthropic(lc, anthropic("https://acme.services.ai.azure.com/anthropic/")).messages.stream(A as Any).finalMessage(), "azure"],
    [() => wrapAnthropic(lc, anthropic("https://us-east5-aiplatform.googleapis.com/v1")).beta.messages.create(A as Any), "gcp"],
    // A proxy hides the cloud, so the wrapper names it. A wrong name is left out rather than failing the batch.
    [() => wrapAnthropic(lc, anthropic("http://localhost:4000"), { billedBy: "aws" }).messages.create(A as Any), "aws"],
    [() => wrapAnthropic(lc, anthropic("http://localhost:4000"), { billedBy: "Amazon" as Any }).messages.create(A as Any), undefined],
    [async () => lc.track({ provider: "anthropic", model: "claude-haiku-4-5", inputTokens: 1, outputTokens: 1, billedBy: "aws" }), "aws"],
    [async () => lc.trackCost({ provider: "aws", model: "polly", unit: "characters", quantity: 5, costUsd: 0.01, billedBy: "aws" }), "aws"],
  ];
  for (const [call] of calls) {
    await call();
    await done();
  }
  assert.deepEqual(events.map((e) => e.billed_by), calls.map(([, cloud]) => cloud));
  assert.equal(events[3].provider, "xai");
  assert.equal("billed_by" in events[0], false);
});
