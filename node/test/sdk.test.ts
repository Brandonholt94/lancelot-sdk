import assert from "node:assert/strict";
import { test } from "node:test";
import { Lancelot, LancelotBlockedError, usageFromAnthropic, usageFromOpenAI, wrapAnthropic, wrapOpenAI } from "../src/index.ts";
import { capOutput } from "../src/wrap.ts";

type Sent = { url: string; body: unknown };

function fakeFetch(sent: Sent[], flags: unknown[] = []) {
  return (async (input: string | URL | Request, init?: RequestInit) => {
    const url = String(input);
    if (url.endsWith("/api/v1/flags")) {
      return new Response(JSON.stringify({ flags }), { status: 200 });
    }
    sent.push({ url, body: JSON.parse(String(init?.body)) });
    return new Response(JSON.stringify({ accepted: 1 }), { status: 202 });
  }) as typeof fetch;
}

test("usage normalisation", () => {
  assert.deepEqual(usageFromOpenAI({ prompt_tokens: 10, completion_tokens: 5, prompt_tokens_details: { cached_tokens: 4 } }), {
    inputTokens: 10,
    outputTokens: 5,
    cachedInputTokens: 4,
    cacheWriteTokens: 0,
    cacheWrite1hTokens: 0,
  });
  assert.deepEqual(usageFromOpenAI({ input_tokens: 7, output_tokens: 3 }), {
    inputTokens: 7,
    outputTokens: 3,
    cachedInputTokens: 0,
    cacheWriteTokens: 0,
    cacheWrite1hTokens: 0,
  });
  assert.deepEqual(
    usageFromAnthropic({ input_tokens: 10, output_tokens: 2, cache_read_input_tokens: 100, cache_creation_input_tokens: 20 }),
    { inputTokens: 130, outputTokens: 2, cachedInputTokens: 100, cacheWriteTokens: 20, cacheWrite1hTokens: 0 },
  );
  // Writes split by duration when the response says so.
  assert.deepEqual(
    usageFromAnthropic({
      input_tokens: 10, output_tokens: 2, cache_read_input_tokens: 0, cache_creation_input_tokens: 30,
      cache_creation: { ephemeral_5m_input_tokens: 10, ephemeral_1h_input_tokens: 20 },
    }),
    { inputTokens: 40, outputTokens: 2, cachedInputTokens: 0, cacheWriteTokens: 10, cacheWrite1hTokens: 20 },
  );
  assert.equal(usageFromOpenAI(null), null);
});

test("OpenAI cache writes: 30-minute and 12-hour, already inside input_tokens", () => {
  // OpenAI's own example: 12,000 input = 1,000 plain + 4,000 read + 3,000 (30m) + 4,000 (12h) written.
  assert.deepEqual(
    usageFromOpenAI({
      input_tokens: 12000,
      output_tokens: 50,
      input_tokens_details: { cached_tokens: 4000, cache_write_tokens: 7000, cache_write_tokens_details: { ttl_30m_tokens: 3000, ttl_12h_tokens: 4000 } },
    }),
    { inputTokens: 12000, outputTokens: 50, cachedInputTokens: 4000, cacheWriteTokens: 3000, cacheWrite1hTokens: 4000 },
  );
  // No split: every write is a 30-minute one (the default lifetime).
  assert.deepEqual(usageFromOpenAI({ input_tokens: 15000, output_tokens: 1, input_tokens_details: { cached_tokens: 12000, cache_write_tokens: 3000 } }), {
    inputTokens: 15000,
    outputTokens: 1,
    cachedInputTokens: 12000,
    cacheWriteTokens: 3000,
    cacheWrite1hTokens: 0,
  });
  // Chat Completions reports writes in prompt_tokens_details when it reports them at all.
  assert.deepEqual(usageFromOpenAI({ prompt_tokens: 2000, completion_tokens: 5, prompt_tokens_details: { cached_tokens: 0, cache_write_tokens: 1500 } }), {
    inputTokens: 2000,
    outputTokens: 5,
    cachedInputTokens: 0,
    cacheWriteTokens: 1500,
    cacheWrite1hTokens: 0,
  });
  // A 12-hour count larger than the total can't make the 30-minute count negative.
  assert.equal(
    usageFromOpenAI({ input_tokens: 10, output_tokens: 0, input_tokens_details: { cache_write_tokens: 5, cache_write_tokens_details: { ttl_12h_tokens: 9 } } })?.cacheWriteTokens,
    0,
  );
});

test("track batches and sends wire format", async () => {
  const sent: Sent[] = [];
  const lc = new Lancelot({ apiKey: "lc_test_" + "x".repeat(32), baseUrl: "https://lc.test", fetch: fakeFetch(sent) });
  lc.track({ customerId: "cus_1", provider: "openai", model: "gpt-5-mini", inputTokens: 100, outputTokens: 20, feature: "chat" });
  lc.track({ customerId: "cus_2", provider: "anthropic", model: "claude-haiku-4-5", inputTokens: 50, outputTokens: 5, cachedInputTokens: 999 });
  await lc.flush();
  assert.equal(sent.length, 1);
  const body = sent[0]!.body as { events: Array<Record<string, unknown>> };
  assert.equal(body.events.length, 2);
  assert.equal(body.events[0]!.customer_id, "cus_1");
  assert.equal(body.events[0]!.feature, "chat");
  // cached tokens are clamped to input tokens
  assert.equal(body.events[1]!.cached_input_tokens, 50);
  assert.equal(body.events[0]!.cache_write_input_tokens, undefined, "no cache fields when there are no writes");
});

test("cache writes are sent, and never add up to more than the prompt", async () => {
  const sent: Sent[] = [];
  const lc = new Lancelot({ apiKey: "lc_test_" + "x".repeat(32), baseUrl: "https://lc.test", fetch: fakeFetch(sent) });
  lc.track({ customerId: "c", provider: "anthropic", model: "claude-opus-5-5", inputTokens: 100, outputTokens: 1, cachedInputTokens: 40, cacheWriteTokens: 50, cacheWrite1hTokens: 50 });
  await lc.flush();
  const e = (sent[0]!.body as { events: Array<Record<string, unknown>> }).events[0]!;
  assert.equal(e.cached_input_tokens, 40);
  assert.equal(e.cache_write_input_tokens, 50);
  assert.equal(e.cache_write_1h_input_tokens, 10);
});

test("wrapOpenAI reports chat completion usage and resolved model", async () => {
  const sent: Sent[] = [];
  const lc = new Lancelot({ apiKey: "lc_test_" + "x".repeat(32), baseUrl: "https://lc.test", fetch: fakeFetch(sent) });
  const fakeClient = {
    chat: {
      completions: {
        async create(params: Record<string, unknown>) {
          return { id: "chatcmpl_1", model: "gpt-5-mini-2025-08-07", usage: { prompt_tokens: 12, completion_tokens: 3 }, params };
        },
      },
    },
    models: { list: async () => ["a"] },
  };
  const openai = wrapOpenAI(lc, fakeClient, { customerId: (p) => String(p.user), feature: "summarize" });
  const res = await openai.chat.completions.create({ model: "gpt-5-mini", user: "cus_42", messages: [] });
  assert.equal(res.id, "chatcmpl_1");
  assert.deepEqual(await openai.models.list(), ["a"]); // untouched path still works
  await lc.flush();
  const ev = (sent[0]!.body as { events: Array<Record<string, unknown>> }).events[0]!;
  assert.equal(ev.customer_id, "cus_42");
  assert.equal(ev.model, "gpt-5-mini-2025-08-07");
  assert.equal(ev.input_tokens, 12);
  assert.equal(ev.feature, "summarize");
  assert.equal(ev.idempotency_key, "chatcmpl_1");
});

test("wrapOpenAI forces include_usage on chat streams and reports after iteration", async () => {
  const sent: Sent[] = [];
  const lc = new Lancelot({ apiKey: "lc_test_" + "x".repeat(32), baseUrl: "https://lc.test", fetch: fakeFetch(sent) });
  let seenParams: Record<string, unknown> = {};
  const fakeClient = {
    chat: {
      completions: {
        async create(params: Record<string, unknown>) {
          seenParams = params;
          async function* gen() {
            yield { id: "c1", model: "gpt-5-mini", choices: [{ delta: { content: "hi" } }] };
            yield { id: "c1", model: "gpt-5-mini", choices: [], usage: { prompt_tokens: 8, completion_tokens: 1 } };
          }
          return gen();
        },
      },
    },
  };
  const openai = wrapOpenAI(lc, fakeClient, { customerId: "cus_7" });
  const stream = await openai.chat.completions.create({ model: "gpt-5-mini", stream: true, messages: [] });
  let chunks = 0;
  for await (const _ of stream) chunks++;
  assert.equal(chunks, 2);
  assert.deepEqual(seenParams.stream_options, { include_usage: true });
  await lc.flush();
  const ev = (sent[0]!.body as { events: Array<Record<string, unknown>> }).events[0]!;
  assert.equal(ev.input_tokens, 8);
  assert.equal(ev.output_tokens, 1);
});

test("wrapAnthropic accumulates stream usage across message_start and message_delta", async () => {
  const sent: Sent[] = [];
  const lc = new Lancelot({ apiKey: "lc_test_" + "x".repeat(32), baseUrl: "https://lc.test", fetch: fakeFetch(sent) });
  const fakeClient = {
    messages: {
      async create() {
        async function* gen() {
          yield { type: "message_start", message: { id: "msg_1", model: "claude-haiku-4-5", usage: { input_tokens: 30, output_tokens: 0 } } };
          yield { type: "content_block_delta", delta: { text: "x" } };
          yield { type: "message_delta", usage: { output_tokens: 11 } };
        }
        return gen();
      },
    },
  };
  const anthropic = wrapAnthropic(lc, fakeClient, { customerId: "cus_9", feature: "draft" });
  for await (const _ of await anthropic.messages.create()) {
    /* consume */
  }
  await lc.flush();
  const ev = (sent[0]!.body as { events: Array<Record<string, unknown>> }).events[0]!;
  assert.equal(ev.provider, "anthropic");
  assert.equal(ev.model, "claude-haiku-4-5");
  assert.equal(ev.input_tokens, 30);
  assert.equal(ev.output_tokens, 11);
  assert.equal(ev.idempotency_key, "msg_1");
});

test("flags block paused customers when enforced, allow unknown ones", async () => {
  const sent: Sent[] = [];
  const lc = new Lancelot({
    apiKey: "lc_test_" + "x".repeat(32),
    baseUrl: "https://lc.test",
    fetch: fakeFetch(sent, [{ customer_id: "cus_bad", throttled: false, paused: true }]),
    enableFlags: true,
  });
  await lc.refreshFlags();
  const fakeClient = {
    messages: {
      async create(_params?: unknown) {
        return { id: "m", model: "claude-haiku-4-5", usage: { input_tokens: 1, output_tokens: 1 } };
      },
    },
  };
  const anthropic = wrapAnthropic(lc, fakeClient, { customerId: (p) => String(p.customer) });
  await anthropic.messages.create({ customer: "cus_ok" } as never);
  await assert.rejects(
    async () => anthropic.messages.create({ customer: "cus_bad" } as never),
    (e: unknown) => e instanceof LancelotBlockedError && e.reason === "paused",
  );
  await lc.shutdown();
});

test("disabled client never calls fetch", async () => {
  let called = false;
  const lc = new Lancelot({ apiKey: "lc_test_x", disabled: true, fetch: (async () => { called = true; return new Response(); }) as typeof fetch });
  lc.track({ customerId: "a", provider: "openai", model: "m", inputTokens: 1, outputTokens: 1 });
  await lc.flush();
  assert.equal(called, false);
});

test("throttle is a calls-per-minute limit, not a block", async () => {
  const lc = new Lancelot({
    apiKey: "lc_test_" + "x".repeat(32),
    baseUrl: "https://lc.test",
    fetch: fakeFetch([], [
      { customer_id: "cus_slow", throttled: true, paused: false, throttle_cpm: 3 },
      { customer_id: "cus_legacy", throttled: true, paused: false },
    ]),
    enableFlags: true,
  });
  await lc.refreshFlags();
  // Three calls fit in the minute, the fourth is refused.
  for (let i = 0; i < 3; i++) lc.assertAllowed("cus_slow");
  assert.throws(
    () => lc.assertAllowed("cus_slow"),
    (e: unknown) => e instanceof LancelotBlockedError && e.reason === "throttled",
  );
  // An older server sending only throttled: true gets a default limit, not a block.
  lc.assertAllowed("cus_legacy");
  // Customers without flags are never limited.
  for (let i = 0; i < 100; i++) lc.assertAllowed("cus_free");
  await lc.shutdown();
});

test("model swap replaces only the approved model, only for that customer", async () => {
  const lc = new Lancelot({
    apiKey: "lc_test_" + "x".repeat(32),
    baseUrl: "https://lc.test",
    fetch: fakeFetch([], [
      {
        customer_id: "cus_heavy",
        throttled: false,
        paused: false,
        downgrade: { from_model: "claude-sonnet-4-5", to_model: "claude-haiku-4-5" },
      },
    ]),
    enableFlags: true,
  });
  await lc.refreshFlags();
  const seen: string[] = [];
  const fakeClient = {
    messages: {
      async create(params: { model: string }) {
        seen.push(params.model);
        return { id: "m", model: params.model, usage: { input_tokens: 1, output_tokens: 1 } };
      },
    },
  };
  const anthropic = wrapAnthropic(lc, fakeClient, { customerId: (p) => String(p.customer) });
  await anthropic.messages.create({ customer: "cus_heavy", model: "claude-sonnet-4-5" } as never);
  await anthropic.messages.create({ customer: "cus_heavy", model: "claude-opus-4-5" } as never);
  await anthropic.messages.create({ customer: "cus_other", model: "claude-sonnet-4-5" } as never);
  assert.deepEqual(seen, ["claude-haiku-4-5", "claude-opus-4-5", "claude-sonnet-4-5"]);
  await lc.shutdown();
});

test("answer cap lowers max_tokens for that customer only, and never raises it", async () => {
  const lc = new Lancelot({
    apiKey: "lc_test_" + "x".repeat(32),
    baseUrl: "https://lc.test",
    fetch: fakeFetch([], [{ customer_id: "cus_long", throttled: false, paused: false, max_output_tokens: 2048 }]),
    enableFlags: true,
  });
  await lc.refreshFlags();
  const seen: Record<string, unknown>[] = [];
  const fakeClient = {
    messages: {
      async create(params: Record<string, unknown>) {
        seen.push(params);
        return { id: "m", model: "claude-sonnet-4-5", usage: { input_tokens: 1, output_tokens: 1 } };
      },
    },
  };
  const anthropic = wrapAnthropic(lc, fakeClient, { customerId: (p) => String(p.customer) });
  await anthropic.messages.create({ customer: "cus_long", model: "claude-sonnet-4-5", max_tokens: 8000 } as never);
  await anthropic.messages.create({ customer: "cus_long", model: "claude-sonnet-4-5", max_tokens: 500 } as never);
  await anthropic.messages.create({ customer: "cus_long", model: "claude-sonnet-4-5", max_tokens: 8000, thinking: { type: "adaptive" } } as never);
  await anthropic.messages.create({ customer: "cus_other", model: "claude-sonnet-4-5", max_tokens: 8000 } as never);
  assert.deepEqual(seen.map((p) => p.max_tokens), [2048, 500, 8000, 8000]);
  await lc.shutdown();
});

test("answer cap on OpenAI: lowers or sets the limit, skips reasoning models and embeddings", () => {
  const cap = 1024;
  assert.equal(capOutput("openai", ["chat", "completions", "create"], { model: "gpt-4.1", max_tokens: 4000 }, cap).max_tokens, 1024);
  assert.equal(capOutput("openai", ["chat", "completions", "create"], { model: "gpt-4.1" }, cap).max_completion_tokens, 1024);
  assert.equal(capOutput("openai", ["chat", "completions", "create"], { model: "gpt-4.1", max_completion_tokens: 300 }, cap).max_completion_tokens, 300);
  assert.equal(capOutput("openai", ["chat", "completions", "create"], { model: "o4-mini" }, cap).max_completion_tokens, undefined);
  assert.equal(capOutput("openai", ["responses", "create"], { model: "gpt-4.1" }, cap).max_output_tokens, 1024);
  assert.equal(capOutput("openai", ["responses", "create"], { model: "gpt-5", reasoning: { effort: "low" } }, cap).max_output_tokens, undefined);
  assert.deepEqual(capOutput("openai", ["embeddings", "create"], { model: "text-embedding-3-small" }, cap), { model: "text-embedding-3-small" });
});

test("flags poll says which SDK version is applying the flags", async () => {
  let ua: string | null = null;
  const fetchImpl = (async (_input: string | URL | Request, init?: RequestInit) => {
    ua = new Headers(init?.headers).get("user-agent");
    return new Response(JSON.stringify({ flags: [] }), { status: 200 });
  }) as typeof fetch;
  const lc = new Lancelot({ apiKey: "lc_test_" + "x".repeat(32), baseUrl: "https://lc.test", fetch: fetchImpl, enableFlags: true });
  await lc.refreshFlags();
  assert.match(String(ua), /^lancelot-node\/\d+\.\d+\.\d+/);
  await lc.shutdown();
});

test("a 429 keeps events and waits for Retry-After instead of retrying at once", async () => {
  const calls: number[] = [];
  const errors: string[] = [];
  let reply = 429;
  const fetchImpl = (async (input: string | URL | Request) => {
    if (String(input).endsWith("/api/v1/flags")) return new Response(JSON.stringify({ flags: [] }), { status: 200 });
    calls.push(Date.now());
    return reply === 429
      ? new Response("{}", { status: 429, headers: { "retry-after": "1" } })
      : new Response(JSON.stringify({ accepted: 1 }), { status: 202 });
  }) as typeof fetch;
  const lc = new Lancelot({ apiKey: "lc_test_" + "x".repeat(32), baseUrl: "https://lc.test", fetch: fetchImpl, onError: (e) => errors.push(e.message) });
  lc.track({ customerId: "cus_1", provider: "openai", model: "gpt-5-mini", inputTokens: 1, outputTokens: 1 });
  await lc.flush();
  assert.equal(calls.length, 1, "no immediate retries after a 429");
  assert.match(errors[0] ?? "", /rate limited/);
  await lc.flush();
  assert.equal(calls.length, 1, "still waiting during the back-off");
  reply = 202;
  await new Promise((r) => setTimeout(r, 1100));
  await lc.flush();
  assert.equal(calls.length, 2, "sent once the back-off passed");
  await lc.shutdown?.();
});

test("shutdown waits out a 429 instead of dropping what's queued", async () => {
  let posts = 0;
  let delivered = 0;
  const fetchImpl = (async (input: string | URL | Request, init?: RequestInit) => {
    if (String(input).endsWith("/api/v1/flags")) return new Response(JSON.stringify({ flags: [] }), { status: 200 });
    posts++;
    if (posts === 1) return new Response("{}", { status: 429, headers: { "retry-after": "1" } });
    delivered += (JSON.parse(String(init?.body)) as { events: unknown[] }).events.length;
    return new Response(JSON.stringify({ accepted: 1 }), { status: 202 });
  }) as typeof fetch;
  const errors: string[] = [];
  const lc = new Lancelot({ apiKey: "lc_test_" + "x".repeat(32), baseUrl: "https://lc.test", fetch: fetchImpl, onError: (e) => errors.push(e.message) });
  for (let i = 0; i < 3; i++) lc.track({ customerId: "cus_1", provider: "openai", model: "gpt-5-mini", inputTokens: 1, outputTokens: 1 });
  await lc.shutdown();
  assert.equal(delivered, 3, "every event delivered after the back-off");
  assert.ok(!errors.some((m) => m.startsWith("shutdown")), "nothing reported as dropped");
});

test("shutdown reports what it couldn't deliver before its deadline", async () => {
  const fetchImpl = (async (input: string | URL | Request) =>
    String(input).endsWith("/api/v1/flags")
      ? new Response(JSON.stringify({ flags: [] }), { status: 200 })
      : new Response("{}", { status: 429, headers: { "retry-after": "60" } })) as typeof fetch;
  const errors: string[] = [];
  const lc = new Lancelot({ apiKey: "lc_test_" + "x".repeat(32), baseUrl: "https://lc.test", fetch: fetchImpl, onError: (e) => errors.push(e.message) });
  lc.track({ customerId: "cus_1", provider: "openai", model: "gpt-5-mini", inputTokens: 1, outputTokens: 1 });
  await lc.shutdown(500);
  assert.ok(errors.some((m) => /shutdown: 1 events/.test(m)));
});

test("backfilled usage doesn't trip the emergency stop", async () => {
  const signals: unknown[] = [];
  const fetchImpl = (async (input: string | URL | Request, init?: RequestInit) => {
    const url = String(input);
    if (url.endsWith("/api/v1/flags"))
      return new Response(
        JSON.stringify({
          flags: [],
          policy: { breaker: { enabled: true, max_calls_per_minute: 600, max_spend_usd_5m: 50, cooldown_seconds: 300 }, prices: { "anthropic/claude-opus-5-5": [4, 20, 0.2] } },
        }),
        { status: 200 },
      );
    if (url.endsWith("/api/v1/signals")) signals.push(JSON.parse(String(init?.body)));
    return new Response(JSON.stringify({ accepted: 1 }), { status: 202 });
  }) as typeof fetch;
  const lc = new Lancelot({ apiKey: "lc_test_" + "x".repeat(32), baseUrl: "https://lc.test", fetch: fetchImpl, enableFlags: true });
  await lc.refreshFlags();
  const weekAgo = new Date(Date.now() - 6 * 86_400_000);
  // $90 of week-old usage, well over the $50-in-5-minutes stop.
  for (let i = 0; i < 30; i++) lc.track({ customerId: "cus_1", provider: "anthropic", model: "claude-opus-5-5", inputTokens: 500_000, outputTokens: 50_000, occurredAt: weekAgo });
  assert.doesNotThrow(() => lc.assertAllowed("cus_1"), "history doesn't stop a customer");
  // The same spend happening now does.
  for (let i = 0; i < 30; i++) lc.track({ customerId: "cus_1", provider: "anthropic", model: "claude-opus-5-5", inputTokens: 500_000, outputTokens: 50_000 });
  assert.throws(() => lc.assertAllowed("cus_1"), LancelotBlockedError);
  await lc.shutdown();
});

test("the emergency stop lets exactly the limit through", async () => {
  const fetchImpl = (async (input: string | URL | Request) =>
    String(input).endsWith("/api/v1/flags")
      ? new Response(JSON.stringify({ flags: [] }), { status: 200 })
      : new Response(JSON.stringify({ accepted: 1 }), { status: 202 })) as typeof fetch;
  const lc = new Lancelot({ apiKey: "lc_test_" + "x".repeat(32), baseUrl: "https://lc.test", fetch: fetchImpl, enableFlags: true, breaker: { maxCallsPerMinute: 80 } });
  await lc.refreshFlags();
  let ok = 0;
  let reason: string | null = null;
  for (let i = 0; i < 100 && !reason; i++) {
    try {
      lc.assertAllowed("cus_loop");
      ok++;
    } catch (e) {
      if (e instanceof LancelotBlockedError) reason = e.reason;
      else throw e;
    }
  }
  assert.equal(ok, 80);
  assert.equal(reason, "runaway");
  await lc.shutdown();
});

test("SDK_VERSION matches package.json", async () => {
  const { SDK_VERSION } = await import("../src/version.ts");
  const { readFileSync } = await import("node:fs");
  const pkg = JSON.parse(readFileSync(new URL("../package.json", import.meta.url), "utf8")) as { version: string };
  assert.equal(SDK_VERSION, pkg.version);
});
