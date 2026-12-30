import assert from "node:assert/strict";
import { test } from "node:test";
import { Lancelot, LancelotBlockedError, describeAnthropic, describeOpenAI, wrapAnthropic } from "../src/index.ts";

type Sent = { url: string; body: Record<string, unknown> };
type Reply = { status: number; body?: unknown } | "hang" | "network";

/** A Lancelot API that answers /authorize from a queue; everything else is accepted. */
function fakeApi(sent: Sent[], authorizeReplies: Reply[], delayMs = 0) {
  return (async (input: string | URL | Request, init?: RequestInit) => {
    const url = String(input);
    const body = JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>;
    sent.push({ url, body });
    if (url.endsWith("/api/v1/authorize")) {
      const reply = (authorizeReplies.length > 1 ? authorizeReplies.shift() : authorizeReplies[0]!)!;
      if (delayMs) await new Promise((r) => setTimeout(r, delayMs));
      if (reply === "network") throw new TypeError("fetch failed");
      if (reply === "hang") {
        return new Promise<Response>((_, reject) => init?.signal?.addEventListener("abort", () => reject(init.signal!.reason)));
      }
      return new Response(JSON.stringify(reply.body ?? {}), { status: reply.status });
    }
    return new Response(JSON.stringify({ accepted: 1 }), { status: 200 });
  }) as typeof fetch;
}

const allow = (extra: Record<string, unknown> = {}): Reply => ({ status: 200, body: { decision: "allow", authorization_id: "a1", offline: "refuse", ...extra } });
const refuse: Reply = {
  status: 200,
  body: { decision: "refuse", reason: "budget", detail: "agent day budget has $0.40 left", limiting: { scope_type: "agent", period: "day" }, offline: "refuse" },
};

function newLc(sent: Sent[], replies: Reply[], mode: "shadow" | "enforce", opts: { delayMs?: number; timeoutMs?: number } = {}) {
  return new Lancelot({
    apiKey: "lc_test_" + "x".repeat(32),
    baseUrl: "https://lc.test",
    fetch: fakeApi(sent, replies, opts.delayMs),
    authorization: mode,
    authorizationTimeoutMs: opts.timeoutMs ?? 1_500,
    onError: () => {},
  });
}

function fakeAnthropic(behavior: "ok" | "no_usage" | { status: number } = "ok") {
  const calls: { params: unknown; options: unknown }[] = [];
  return {
    calls,
    messages: {
      async create(params: unknown, options?: unknown) {
        calls.push({ params, options });
        if (typeof behavior === "object") throw Object.assign(new Error(`provider ${behavior.status}`), { status: behavior.status });
        if (behavior === "no_usage") return { id: "msg_x", model: "claude-haiku-4-5" };
        return { id: "msg_1", model: "claude-haiku-4-5", usage: { input_tokens: 12, output_tokens: 3 } };
      },
      stream(params: unknown) {
        calls.push({ params, options: undefined });
        return { finalMessage: async () => ({ id: "msg_s", model: "claude-haiku-4-5", usage: { input_tokens: 1, output_tokens: 1 } }) };
      },
    },
  };
}

const req = { model: "claude-haiku-4-5", max_tokens: 200, messages: [{ role: "user", content: "héllo" }] };
const posts = (sent: Sent[], path: string) => sent.filter((s) => s.url.endsWith(path));
const events = (sent: Sent[]) => posts(sent, "/api/v1/events").flatMap((s) => s.body.events as Record<string, unknown>[]);
const settlements = (sent: Sent[]) => posts(sent, "/api/v1/settle").flatMap((s) => s.body.settlements as Record<string, unknown>[]);
const tick = (ms = 20) => new Promise((r) => setTimeout(r, ms));

test("describeAnthropic counts UTF-8 bytes and images, never sends content, and flags what it can't bound", () => {
  const d = describeAnthropic({
    model: "claude-haiku-4-5",
    max_tokens: 100,
    system: "sys",
    messages: [{ role: "user", content: [{ type: "text", text: "é" }, { type: "image", source: { type: "base64", data: "A".repeat(50_000) } }] }],
  });
  assert.equal(d.images, 1);
  assert.equal(d.max_output_tokens, 100);
  assert.equal(d.unbounded_reason, undefined);
  assert.ok(d.input_bytes < 1_000, "image bytes are not counted as text");
  assert.ok(!JSON.stringify(d).includes("sys"), "no request content in the description");
  assert.equal(describeAnthropic({ model: "m", max_tokens: 1, messages: [{ role: "user", content: [{ type: "document", source: {} }] }] }).unbounded_reason, "documents");
  assert.equal(describeAnthropic({ model: "m", max_tokens: 1, messages: [], tools: [{ type: "web_search_20260209", name: "web_search" }] }).unbounded_reason, "server_tools");
  assert.equal(describeAnthropic({ model: "m", max_tokens: 1, messages: [], tools: [{ name: "lookup", input_schema: {} }] }).unbounded_reason, undefined);
  assert.equal(describeAnthropic({ model: "m", messages: [] }).max_output_tokens, undefined);
});

test("shadow: the call never waits for or is blocked by the check, and its event carries the key", async () => {
  const sent: Sent[] = [];
  const lc = newLc(sent, [refuse], "shadow", { delayMs: 150 });
  const client = fakeAnthropic();
  const anthropic = wrapAnthropic(lc, client, { agentId: "researcher" });
  const started = Date.now();
  const res = (await anthropic.messages.create(req as never)) as { id: string };
  assert.equal(res.id, "msg_1");
  assert.ok(Date.now() - started < 100, "did not wait for the 150ms check");
  assert.equal(client.calls.length, 1);
  assert.equal(client.calls[0]!.options, undefined, "shadow leaves the provider's retries alone");
  await tick(200);
  await lc.shutdown();
  const auth = posts(sent, "/api/v1/authorize")[0]!;
  assert.equal(auth.body.agent_id, "researcher");
  assert.equal(events(sent)[0]!.authorization_key, auth.body.key);
});

test("enforce allow: dispatches once with provider retries off; the event settles it", async () => {
  const sent: Sent[] = [];
  const lc = newLc(sent, [allow()], "enforce");
  const client = fakeAnthropic();
  const anthropic = wrapAnthropic(lc, client, { agentId: "researcher" });
  await anthropic.messages.create(req as never, { timeout: 5_000 } as never);
  assert.deepEqual(client.calls[0]!.options, { timeout: 5_000, maxRetries: 0 });
  await lc.shutdown();
  const ev = events(sent)[0]!;
  assert.equal(ev.authorization_key, posts(sent, "/api/v1/authorize")[0]!.body.key);
  assert.equal(typeof ev.authorization_latency_ms, "number");
  assert.equal(settlements(sent).length, 0, "the event is the settlement");
});

test("enforce refuse: nothing is sent to the provider; a run records it as a refusal, not a failure", async () => {
  const sent: Sent[] = [];
  const lc = newLc(sent, [refuse], "enforce");
  const client = fakeAnthropic();
  const anthropic = wrapAnthropic(lc, client);
  await assert.rejects(
    lc.run({ agentId: "researcher", runId: "r1" }, async () => anthropic.messages.create(req as never)),
    (e: unknown) =>
      e instanceof LancelotBlockedError &&
      e.reason === "authorization_refused" &&
      e.detail === "agent day budget has $0.40 left" &&
      (e.limiting as Record<string, unknown>).scope_type === "agent",
  );
  assert.equal(client.calls.length, 0);
  assert.equal(posts(sent, "/api/v1/authorize")[0]!.body.run_id, "r1");
  await lc.shutdown();
  const outcome = posts(sent, "/api/v1/outcomes").flatMap((s) => s.body.outcomes as Record<string, unknown>[])[0]!;
  assert.equal(outcome.outcome, "abandoned");
  assert.equal(outcome.label, "refused_authorization_refused");
});

test("enforce: a retried check reuses its key and nonce; a 5xx then an answer is one permission", async () => {
  const sent: Sent[] = [];
  const lc = newLc(sent, [{ status: 503, body: { error: "unavailable" } }, allow()], "enforce");
  const client = fakeAnthropic();
  await wrapAnthropic(lc, client).messages.create(req as never);
  const [a, b] = posts(sent, "/api/v1/authorize") as [Sent, Sent];
  assert.equal(a.body.key, b.body.key);
  assert.equal(a.body.nonce, b.body.nonce);
  assert.equal(client.calls.length, 1);
  await lc.shutdown();
});

test("enforce: a key whose scope cannot authorize is reported by name and treated as no answer", async () => {
  const sent: Sent[] = [];
  const errors: string[] = [];
  const lc = new Lancelot({
    apiKey: "lc_test_" + "x".repeat(32),
    baseUrl: "https://lc.test",
    fetch: fakeApi(sent, [{ status: 403, body: { error: "insufficient_scope", required: "runtime", scope: "ingest" } }]),
    authorization: "enforce",
    authorizationTimeoutMs: 1_500,
    onError: (e) => errors.push(String((e as Error).message ?? e)),
  });
  const client = fakeAnthropic();
  // Nothing has answered for this scope yet, so the call is refused rather than run unchecked.
  await assert.rejects(wrapAnthropic(lc, client).messages.create(req as never), (e: unknown) => e instanceof LancelotBlockedError && e.reason === "authorization_unavailable");
  assert.equal(client.calls.length, 0);
  // Asked once: a 403 is an answer about the key, not something to retry.
  assert.equal(posts(sent, "/api/v1/authorize").length, 1);
  assert.ok(errors.some((m) => /its scope is ingest and runtime is needed/.test(m)), errors.join(" | "));
  await lc.shutdown();
});

test("enforce: no answer in time on a cold start refuses, and releases whatever may have been granted", async () => {
  const sent: Sent[] = [];
  const lc = newLc(sent, ["hang"], "enforce", { timeoutMs: 200 });
  const client = fakeAnthropic();
  const started = Date.now();
  await assert.rejects(wrapAnthropic(lc, client).messages.create(req as never), (e: unknown) => e instanceof LancelotBlockedError && e.reason === "authorization_unavailable");
  assert.ok(Date.now() - started < 1_000);
  assert.equal(client.calls.length, 0);
  await tick();
  const release = posts(sent, "/api/v1/authorize/release")[0]!;
  assert.equal(release.body.key, posts(sent, "/api/v1/authorize")[0]!.body.key);
  await lc.shutdown();
});

test("enforce: a best-effort scope runs through an outage once Lancelot has said so", async () => {
  const sent: Sent[] = [];
  const lc = newLc(sent, [allow({ offline: "allow" }), "network"], "enforce", { timeoutMs: 300 });
  const client = fakeAnthropic();
  const anthropic = wrapAnthropic(lc, client, { agentId: "a" });
  await anthropic.messages.create(req as never);
  await anthropic.messages.create(req as never);
  assert.equal(client.calls.length, 2);
  // A different scope has had no answer yet: a cold start, so it refuses.
  await assert.rejects(wrapAnthropic(lc, client, { agentId: "b" }).messages.create(req as never), (e: unknown) => e instanceof LancelotBlockedError && e.reason === "authorization_unavailable");
  await lc.shutdown();
  const evs = events(sent);
  assert.equal(evs.length, 2);
  assert.ok(evs[0]!.authorization_key);
  const second = posts(sent, "/api/v1/authorize")[1]!.body.key;
  assert.equal(evs[1]!.authorization_key, second, "if only the answer was lost, the grant still settles");
  assert.ok(!posts(sent, "/api/v1/authorize/release").some((r) => r.body.key === second), "a call that runs is never released");
});

test("enforce: a duplicate or changed request under a key is refused before dispatch", async () => {
  const sent: Sent[] = [];
  const lc = newLc(sent, [{ status: 409, body: { decision: "duplicate", reason: "already_dispatched" } }], "enforce");
  const client = fakeAnthropic();
  await assert.rejects(wrapAnthropic(lc, client).messages.create(req as never), (e: unknown) => e instanceof LancelotBlockedError && e.reason === "authorization_duplicate");
  assert.equal(client.calls.length, 0);
  await lc.shutdown();
});

test("enforce: a request the provider rejects settles at zero; a failure after work stays open", async () => {
  const sent: Sent[] = [];
  const lc = newLc(sent, [allow()], "enforce");
  await assert.rejects(wrapAnthropic(lc, fakeAnthropic({ status: 400 })).messages.create(req as never));
  await assert.rejects(wrapAnthropic(lc, fakeAnthropic({ status: 529 })).messages.create(req as never));
  await tick();
  await lc.shutdown();
  const keys = posts(sent, "/api/v1/authorize").map((s) => s.body.key);
  const settled = settlements(sent);
  assert.equal(settled.length, 1);
  assert.equal(settled[0]!.key, keys[0]!);
  assert.equal(settled[0]!.cost_usd, 0);
});

test("enforce: a response with no usage settles at the maximum (no amount sent)", async () => {
  const sent: Sent[] = [];
  const lc = newLc(sent, [allow()], "enforce");
  await wrapAnthropic(lc, fakeAnthropic("no_usage")).messages.create(req as never);
  await tick();
  await lc.shutdown();
  const s = settlements(sent)[0]!;
  assert.equal(s.key, posts(sent, "/api/v1/authorize")[0]!.body.key);
  assert.equal("cost_usd" in s, false);
});

test("enforce: messages.stream() can't wait for permission and is refused; shadow lets it through", async () => {
  const sent: Sent[] = [];
  const enforced = newLc(sent, [allow()], "enforce");
  const client = fakeAnthropic();
  assert.throws(() => wrapAnthropic(enforced, client).messages.stream(req as never), (e: unknown) => e instanceof LancelotBlockedError && e.reason === "authorization_unsupported");
  assert.equal(client.calls.length, 0);
  await enforced.shutdown();

  const shadow = newLc(sent, [allow()], "shadow");
  wrapAnthropic(shadow, client).messages.stream(req as never);
  assert.equal(client.calls.length, 1);
  await tick();
  await shadow.shutdown();
});

test("authorization is off by default and without an API key", async () => {
  const sent: Sent[] = [];
  const lc = new Lancelot({ apiKey: "lc_test_" + "x".repeat(32), baseUrl: "https://lc.test", fetch: fakeApi(sent, [refuse]) });
  await wrapAnthropic(lc, fakeAnthropic()).messages.create(req as never);
  await lc.shutdown();
  assert.equal(posts(sent, "/api/v1/authorize").length, 0);
  assert.equal(new Lancelot({ authorization: "enforce", disabled: true }).authorizationMode, "off");
});

// ---------------------------------------------------------------------------
// Streams: only a final usage figure settles a call exactly
// ---------------------------------------------------------------------------

const START = { type: "message_start", message: { id: "msg_st", model: "claude-haiku-4-5", usage: { input_tokens: 12, output_tokens: 1 } } };
const TEXT = { type: "content_block_delta", delta: { type: "text_delta", text: "lots of generated text" } };
const DELTA = { type: "message_delta", delta: { stop_reason: "end_turn" }, usage: { output_tokens: 900 } };
const STOP = { type: "message_stop" };

function streamingClient(chunks: unknown[], failAfter = false) {
  return {
    messages: {
      async create(_params: unknown, _options?: unknown) {
        return {
          async *[Symbol.asyncIterator]() {
            yield* chunks;
            if (failAfter) throw new Error("connection reset");
          },
          toReadableStream() {
            const it = (this as AsyncIterable<unknown>)[Symbol.asyncIterator]();
            return new ReadableStream({
              async pull(c) {
                const r = await it.next();
                if (r.done) c.close();
                else c.enqueue(r.value);
              },
            });
          },
        };
      },
    },
  };
}

async function runStream(chunks: unknown[], consume: (s: AsyncIterable<unknown> & { toReadableStream(): ReadableStream }) => Promise<void>, opts: { failAfter?: boolean; params?: object } = {}) {
  const sent: Sent[] = [];
  const lc = newLc(sent, [allow()], "enforce");
  const s = await wrapAnthropic(lc, streamingClient(chunks, opts.failAfter)).messages.create({ ...req, stream: true, ...opts.params } as never);
  await consume(s as never);
  await lc.shutdown();
  return { event: events(sent)[0]!, settled: settlements(sent), key: posts(sent, "/api/v1/authorize")[0]!.body.key };
}

test("a stream read to the end settles at its real usage", async () => {
  const r = await runStream([START, TEXT, DELTA, STOP], async (s) => {
    for await (const _ of s);
  });
  assert.equal(r.event.authorization_key, r.key);
  assert.equal(r.event.output_tokens, 900);
  assert.equal(r.settled.length, 0);
});

test("a stream stopped early settles at the maximum, never at the few tokens it had reported", async () => {
  const r = await runStream([START, TEXT, TEXT, DELTA, STOP], async (s) => {
    for await (const c of s) if (c === TEXT) break;
  });
  assert.equal(r.event.output_tokens, 1, "the cost record keeps what was reported");
  assert.equal(r.event.authorization_key, undefined, "and doesn't settle the permission with it");
  assert.equal(r.settled.length, 1);
  assert.equal(r.settled[0]!.key, r.key);
  assert.equal("cost_usd" in r.settled[0]!, false);
});

test("a stream stopped after its final usage settles exactly", async () => {
  const r = await runStream([START, TEXT, DELTA, STOP], async (s) => {
    for await (const c of s) if (c === DELTA) break;
  });
  assert.equal(r.event.authorization_key, r.key);
  assert.equal(r.settled.length, 0);
});

test("an aborted stream that ends quietly, and one that breaks, both settle at the maximum", async () => {
  const quiet = await runStream([START, TEXT], async (s) => {
    for await (const _ of s);
  });
  assert.equal(quiet.event.authorization_key, undefined);
  assert.equal(quiet.settled[0]!.key, quiet.key);
  const broken = await runStream(
    [START, TEXT],
    async (s) => {
      await assert.rejects(async () => {
        for await (const _ of s);
      }, /connection reset/);
    },
    { failAfter: true },
  );
  assert.equal(broken.event.output_tokens, 1);
  assert.equal(broken.settled[0]!.key, broken.key);
});

test("toReadableStream() is measured like any other stream", async () => {
  const r = await runStream([START, TEXT, DELTA, STOP], async (s) => {
    const reader = s.toReadableStream().getReader();
    while (!(await reader.read()).done);
  });
  assert.equal(r.event.output_tokens, 900);
  assert.equal(r.event.authorization_key, r.key);
});

// ---------------------------------------------------------------------------
// The ceiling
// ---------------------------------------------------------------------------

test("anything that could cost more than the ceiling makes the request unbounded", () => {
  const why = (extra: Record<string, unknown>) => describeAnthropic({ ...req, ...extra }).unbounded_reason;
  assert.equal(why({ speed: "fast" }), "fast_mode");
  assert.equal(why({ inference_geo: "us" }), "inference_geo");
  assert.equal(why({ fallbacks: "default" }), "fallbacks");
  assert.equal(why({ thread: { id: "t" } }), "thread");
  assert.equal(why({ container: "c" }), "container");
  assert.equal(why({ compaction: {} }), "compaction");
  assert.equal(why({ context_management: { edits: [{ type: "compact_20260112" }] } }), "context_management");
  assert.equal(why({ output_config: { task_budget: { type: "tokens", total: 1 } } }), "output_config.task_budget");
  assert.equal(why({ something_new: 1 }), "something_new", "a parameter newer than the SDK is never assumed safe");
  assert.equal(why({ messages: [{ role: "user", content: [{ type: "image", source: { type: "new_kind", id: "x" } }] }] }), "image_source");
  // Ordinary requests stay bounded.
  assert.equal(
    why({
      speed: "standard", inference_geo: "global", temperature: 1, system: "s", stream: true, thinking: { type: "adaptive" }, tool_choice: { type: "auto" },
      output_config: { effort: "high", format: { type: "json_schema", schema: {} } }, service_tier: "auto", metadata: { user_id: "u" }, container: null,
      context_management: { edits: [{ type: "clear_tool_uses_20250919" }] },
    }),
    undefined,
  );
});

test("output schemas and tool inputs are counted in full", () => {
  const big = "x".repeat(100_000);
  const schema = describeAnthropic({ ...req, output_config: { format: { type: "json_schema", schema: { description: big } } } });
  assert.ok(schema.input_bytes > 100_000);
  assert.equal(schema.tools, true, "structured output adds a system prompt");
  const input = describeAnthropic({ ...req, messages: [{ role: "assistant", content: [{ type: "tool_use", id: "t", name: "draw", input: { type: "image", source: { type: "base64", data: big } } }] }] });
  assert.ok(input.input_bytes > 100_000);
  assert.equal(input.images, 0);
  const result = describeAnthropic({ ...req, messages: [{ role: "user", content: [{ type: "tool_result", tool_use_id: "t", content: [{ type: "image", source: { type: "base64", data: big } }] }] }] });
  assert.equal(result.images, 1);
  assert.ok(result.input_bytes < 1_000);
});

// ---------------------------------------------------------------------------
// No way around a budget
// ---------------------------------------------------------------------------

test("enforce: calls that can't be authorized are refused, and a copied client keeps its budgets", async () => {
  const sent: Sent[] = [];
  const reached: string[] = [];
  const hit = (name: string) => async () => {
    reached.push(name);
    return { id: "m", model: "claude-haiku-4-5", usage: { input_tokens: 1, output_tokens: 1 } };
  };
  const make = (): Record<string, unknown> => ({
    messages: { create: hit("create"), parse: hit("parse"), countTokens: hit("countTokens"), batches: { create: hit("batch"), list: hit("list") } },
    completions: { create: hit("completions") },
    beta: { messages: { create: hit("beta"), parse: hit("beta.parse"), toolRunner: hit("runner"), thread: hit("thread"), batches: { create: hit("beta.batch") } } },
    models: { list: hit("models") },
    withOptions: () => make(),
  });
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  type Any = any;
  const lc = newLc(sent, [refuse], "enforce");
  const c = wrapAnthropic(lc, make() as never) as Any;
  const unsupported = (f: () => unknown, what: string) =>
    assert.throws(f, (e: unknown) => e instanceof LancelotBlockedError && e.reason === "authorization_unsupported" && e.detail === what);
  unsupported(() => c.messages.batches.create({}), "messages.batches.create");
  unsupported(() => c.completions.create({}), "completions.create");
  unsupported(() => c.beta.messages.toolRunner(req), "beta.messages.toolRunner");
  unsupported(() => c.beta.messages.thread(req), "beta.messages.thread");
  unsupported(() => c.beta.messages.batches.create({}), "beta.messages.batches.create");
  await assert.rejects(c.withOptions({ timeout: 1 }).messages.create(req), LancelotBlockedError);
  await assert.rejects(c.beta.messages.create(req), LancelotBlockedError);
  assert.deepEqual(reached, []);
  // Calls that cost nothing pass through.
  await c.messages.countTokens(req);
  await c.messages.batches.list();
  await c.models.list();
  assert.deepEqual(reached, ["countTokens", "list", "models"]);
  await lc.shutdown();

  // Shadow and off leave every method alone.
  const shadow = newLc([], [allow()], "shadow");
  await (wrapAnthropic(shadow, make() as never) as Any).messages.parse(req);
  assert.equal(reached.at(-1), "parse");
  await shadow.shutdown();
});

test("enforce: a parse() that posts directly instead of through create() is refused, not let past the budget", async () => {
  let posted = 0;
  const raw = {
    post: async () => {
      posted++;
      return { id: "m" };
    },
    messages: {
      _client: null as unknown,
      create: async () => ({ id: "m" }),
      parse(this: { _client: { post(): unknown } }) {
        return this._client.post();
      },
    },
  };
  raw.messages._client = raw;
  const c = wrapAnthropic(newLc([], [], "enforce"), raw as never) as unknown as { messages: { parse(b: unknown): unknown } };
  assert.throws(() => c.messages.parse(req), (e: unknown) => e instanceof LancelotBlockedError && e.reason === "authorization_unsupported" && e.detail === "messages.parse");
  assert.equal(posted, 0);
});

// ---------------------------------------------------------------------------
// Shadow and shutdown
// ---------------------------------------------------------------------------

test("shadow: says it only observes, settles rejected calls at zero, and shutdown waits for the check", async () => {
  const sent: Sent[] = [];
  const lc = newLc(sent, [allow()], "shadow", { delayMs: 80 });
  await assert.rejects(wrapAnthropic(lc, fakeAnthropic({ status: 400 }), { agentId: "a".repeat(150) }).messages.create(req as never), /provider 400/);
  const started = Date.now();
  await lc.shutdown();
  assert.ok(Date.now() - started >= 50, "the check was still on its way");
  const check = posts(sent, "/api/v1/authorize")[0]!.body;
  assert.equal(check.observe, true);
  assert.equal((check.agent_id as string).length, 100, "cut like the event's agent_id");
  assert.deepEqual(settlements(sent).map((s) => [s.key, s.cost_usd]), [[check.key, 0]]);
});

test("enforce never says it only observes; a failed settlement is sent again", async () => {
  const sent: Sent[] = [];
  let failures = 1;
  const base = fakeApi(sent, [allow()]);
  const lc = new Lancelot({
    apiKey: "lc_test_" + "x".repeat(32),
    baseUrl: "https://lc.test",
    authorization: "enforce",
    onError: () => {},
    fetch: (async (u: string, i: RequestInit) => {
      const res = await base(u, i);
      return String(u).endsWith("/settle") && failures-- > 0 ? new Response("{}", { status: 503 }) : res;
    }) as typeof fetch,
  });
  await assert.rejects(wrapAnthropic(lc, fakeAnthropic({ status: 400 })).messages.create(req as never));
  await lc.shutdown();
  assert.equal("observe" in posts(sent, "/api/v1/authorize")[0]!.body, false);
  assert.equal(settlements(sent).length, 2);
});

test("lc.run(): only spending refusals are recorded apart; an existing stop is still a failure", async () => {
  const sent: Sent[] = [];
  const lc = newLc(sent, [allow()], "shadow");
  await assert.rejects(lc.run({ workflow: "w" }, () => Promise.reject(new LancelotBlockedError("c1", "paused"))));
  await lc.shutdown();
  const outcome = posts(sent, "/api/v1/outcomes").flatMap((s) => s.body.outcomes as Record<string, unknown>[])[0]!;
  assert.equal(outcome.outcome, "failure");
});

const CHAT = ["chat", "completions", "create"];
const RESP = ["responses", "create"];
const API = "https://api.openai.com/v1";

test("describeOpenAI: chat counts UTF-8 bytes and images, never sends content, and multiplies the limit by n", () => {
  const params = {
    model: "gpt-5.6-sol",
    max_completion_tokens: 300,
    n: 3,
    messages: [
      { role: "system", content: "héllo" },
      { role: "user", content: [{ type: "text", text: "look" }, { type: "image_url", image_url: { url: "data:image/png;base64," + "A".repeat(50_000), detail: "high" } }] },
    ],
  };
  const d = describeOpenAI(CHAT, params, API);
  assert.equal(d.provider, "openai");
  assert.equal(d.images, 1);
  assert.equal(d.messages, 2);
  assert.equal(d.max_output_tokens, 900);
  assert.equal(d.unbounded_reason, undefined);
  assert.ok(d.input_bytes < 1_000, "image data isn't counted as text");
  assert.ok(!JSON.stringify(d).includes("héllo"));
  assert.equal(describeOpenAI(CHAT, { ...params, max_completion_tokens: undefined, max_tokens: 50, n: undefined }).max_output_tokens, 50);
  assert.equal(describeOpenAI(CHAT, { ...params, max_completion_tokens: undefined }).max_output_tokens, undefined);
});

test("describeOpenAI: responses count input items, instructions and images; structured output counts as tools", () => {
  const d = describeOpenAI(RESP, {
    model: "gpt-5.6-sol",
    instructions: "be brief",
    max_output_tokens: 200,
    text: { format: { type: "json_schema", name: "z", schema: { type: "object" } } },
    input: [
      { role: "user", content: [{ type: "input_text", text: "hi" }, { type: "input_image", file_id: "file_1" }] },
      { type: "function_call_output", call_id: "c1", output: "2" },
    ],
  }, API);
  assert.deepEqual([d.images, d.messages, d.max_output_tokens, d.tools, d.unbounded_reason], [1, 3, 200, true, undefined]);
  assert.equal(describeOpenAI(RESP, { model: "gpt-5-mini", input: "hi", max_output_tokens: 10 }).messages, 1);
});

test("describeOpenAI: anything that could cost more than the ceiling makes the request unbounded", () => {
  const chat = { model: "gpt-5-mini", max_completion_tokens: 10, messages: [{ role: "user", content: "hi" }] };
  const resp = { model: "gpt-5-mini", max_output_tokens: 10, input: "hi" };
  const part = (p: object) => ({ ...chat, messages: [{ role: "user", content: [p] }] });
  const cases: [string[], object, string | undefined][] = [
    [CHAT, chat, undefined],
    [CHAT, { ...chat, service_tier: "flex" }, undefined],
    [CHAT, { ...chat, service_tier: "priority" }, "service_tier"],
    [CHAT, part({ type: "file", file: { file_id: "f" } }), "documents"],
    [CHAT, part({ type: "input_audio", input_audio: { data: "x", format: "wav" } }), "audio"],
    [CHAT, part({ type: "image_url", image_url: {} }), "image_source"],
    [CHAT, { ...chat, modalities: ["text", "audio"] }, "audio"],
    [CHAT, { ...chat, prediction: { type: "content", content: "x" } }, "prediction"],
    [CHAT, { ...chat, web_search_options: {} }, "server_tools"],
    [CHAT, { ...chat, tools: [{ type: "function", function: { name: "f" } }] }, undefined],
    [CHAT, { ...chat, messages: [{ role: "assistant", audio: { id: "audio_1" } }] }, "server_state"],
    [CHAT, { ...chat, some_new_param: 1 }, "some_new_param"],
    [RESP, resp, undefined],
    [RESP, { ...resp, tools: [{ type: "web_search" }] }, "server_tools"],
    [RESP, { ...resp, tools: [{ type: "custom", name: "f" }] }, undefined],
    [RESP, { ...resp, previous_response_id: "resp_1" }, "server_state"],
    [RESP, { ...resp, conversation: "conv_1" }, "server_state"],
    [RESP, { ...resp, prompt: { id: "pmpt_1" } }, "stored_prompt"],
    [RESP, { ...resp, background: true }, "background"],
    [RESP, { ...resp, input: [{ type: "item_reference", id: "msg_1" }] }, "server_state"],
    [RESP, { ...resp, input: [{ type: "reasoning", id: "rs_1", summary: [] }] }, "server_state"],
    [RESP, { ...resp, input: [{ type: "reasoning", id: "rs_1", summary: [], encrypted_content: "gAAAA" }] }, undefined],
    [RESP, { ...resp, input: [{ role: "user", content: [{ type: "input_file", file_id: "f" }] }] }, "documents"],
    [RESP, { ...resp, context_management: [{ type: "compaction" }] }, "context_management"],
  ];
  for (const [path, params, reason] of cases) {
    assert.equal(describeOpenAI(path, params as Record<string, unknown>, API).unbounded_reason, reason, JSON.stringify(params));
  }
  assert.equal(describeOpenAI(CHAT, chat, "https://eu.api.openai.com/v1").unbounded_reason, "base_url");
  assert.equal(describeOpenAI(CHAT, chat, "https://api.openai.com.evil.example/v1").unbounded_reason, "base_url");
});

test("describeOpenAI: OpenRouter's fallback list is sent, capped with an unknown in the last place", () => {
  const params = { model: "openai/gpt-5", models: ["openai/gpt-5", " x-ai/grok-5 ", "", null, "x-ai/grok-5"], max_completion_tokens: 10, messages: [] };
  const d = describeOpenAI(CHAT, params, "https://openrouter.ai/api/v1");
  assert.deepEqual(d.fallback_models, ["x-ai/grok-5"]);
  assert.equal(d.unbounded_reason, "base_url", "models is a known parameter: the host decides");
  assert.equal(describeOpenAI(CHAT, { ...params, models: undefined }).fallback_models, undefined);
  const many = Array.from({ length: 60 }, (_, i) => `v/m${i}`);
  const long = describeOpenAI(CHAT, { ...params, models: many }).fallback_models!;
  assert.equal(long.length, 50);
  assert.equal(long[49], "unknown");
  assert.equal(long[48], "v/m48");
  // On OpenAI's own API, "models" no longer makes the request unbounded by itself.
  assert.equal(describeOpenAI(CHAT, { model: "gpt-5-mini", models: ["gpt-5"], max_completion_tokens: 10, messages: [] }, API).unbounded_reason, undefined);
});

test("describeOpenAI: Vercel's providerOptions fallbacks are read, and an OpenRouter preset adds unknown", () => {
  const base = { model: "openai/gpt-5", max_completion_tokens: 10, messages: [] };
  assert.deepEqual(describeOpenAI(CHAT, { ...base, providerOptions: { gateway: { models: ["anthropic/claude-opus-5"] } } }).fallback_models, ["anthropic/claude-opus-5"]);
  assert.deepEqual(describeOpenAI(CHAT, { ...base, models: ["x-ai/grok-5"], providerOptions: { gateway: { models: ["anthropic/claude-opus-5"] } } }).fallback_models, ["x-ai/grok-5", "anthropic/claude-opus-5"]);
  assert.deepEqual(describeOpenAI(CHAT, { ...base, preset: "@preset/email" }).fallback_models, ["unknown"]);
  assert.deepEqual(describeOpenAI(CHAT, { ...base, model: "openai/gpt-5@preset/email" }).fallback_models, ["unknown"]);
  assert.equal(describeOpenAI(CHAT, { ...base, model: "", models: ["x-ai/grok-5"] }).model, "x-ai/grok-5", "an empty model is no model");
});
