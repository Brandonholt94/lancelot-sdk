import assert from "node:assert/strict";
import { test } from "node:test";
import { readdirSync, readFileSync } from "node:fs";
import { Lancelot, wrapOpenAI } from "../src/index.ts";

type Sent = { url: string; body: Record<string, unknown> };

function fakeFetch(sent: Sent[]) {
  return (async (input: string | URL | Request, init?: RequestInit) => {
    const url = String(input);
    if (url.endsWith("/api/v1/flags")) return new Response(JSON.stringify({ flags: [] }), { status: 200 });
    sent.push({ url, body: JSON.parse(String(init?.body)) });
    return new Response(JSON.stringify({ accepted: 1 }), { status: 202 });
  }) as typeof fetch;
}

const newLc = (sent: Sent[]) => new Lancelot({ apiKey: "lc_test_" + "x".repeat(32), baseUrl: "https://lc.test", fetch: fakeFetch(sent) });

function fakeOpenAI() {
  let n = 0;
  return {
    chat: {
      completions: {
        async create(params: Record<string, unknown>) {
          n++;
          return { id: `c${n}`, model: String(params.model), usage: { prompt_tokens: 10, completion_tokens: 2 } };
        },
      },
    },
  };
}

const events = (sent: Sent[]) => sent.filter((s) => s.url.endsWith("/api/v1/events")).flatMap((s) => s.body.events as Record<string, unknown>[]);
const outcomes = (sent: Sent[]) => sent.filter((s) => s.url.endsWith("/api/v1/outcomes")).flatMap((s) => s.body.outcomes as Record<string, unknown>[]);

test("run() tags every call with the run, its attempt and its attribution, then records completed (not success)", async () => {
  const sent: Sent[] = [];
  const lc = newLc(sent);
  const openai = wrapOpenAI(lc, fakeOpenAI());
  const value = await lc.run({ customerId: "cus_1", workflow: "invoice_extraction", agentId: "extractor", runId: "r1" }, async (run) => {
    await openai.chat.completions.create({ model: "gpt-x", messages: [] });
    run.retry();
    await new Promise((r) => setTimeout(r, 5)); // context survives awaits and timers
    await openai.chat.completions.create({ model: "gpt-x", messages: [] });
    return 42;
  });
  assert.equal(value, 42);
  await lc.flush();
  const ev = events(sent);
  assert.equal(ev.length, 2);
  assert.deepEqual(
    ev.map((e) => [e.customer_id, e.workflow, e.agent_id, e.run_id, e.attempt]),
    [
      ["cus_1", "invoice_extraction", "extractor", "r1", 1],
      ["cus_1", "invoice_extraction", "extractor", "r1", 2],
    ],
  );
  const o = outcomes(sent)[0]!;
  assert.equal(o.run_id, "r1");
  assert.equal(o.outcome, "completed", "returning only means it ran; nobody confirmed the result");
  assert.equal(o.confirmed_by, undefined);
  assert.equal(o.workflow, "invoice_extraction");
});

test("a confirmed run records success and who confirmed it; lc.outcome() confirms one later", async () => {
  const sent: Sent[] = [];
  const lc = newLc(sent);
  await lc.run({ workflow: "support_reply", runId: "r10" }, async (run) => {
    run.outcome("success", { confirmedBy: "code" });
  });
  await lc.run({ workflow: "support_reply", runId: "r11" }, async () => "answered");
  lc.outcome("r11", "success", { confirmedBy: "customer" });
  lc.outcome("r12", "completed", { confirmedBy: "human" }); // completed is never confirmed by anyone
  await lc.flush();
  const os = outcomes(sent);
  assert.deepEqual(
    os.map((o) => [o.run_id, o.outcome, o.confirmed_by]),
    [
      ["r10", "success", "code"],
      ["r11", "completed", undefined],
      ["r11", "success", "customer"],
      ["r12", "completed", undefined],
    ],
  );
  assert.equal(os[2]!.workflow, undefined, "a later confirmation keeps the run's attribution on the server");
});

test("a run that throws records failure and rethrows the same error", async () => {
  const sent: Sent[] = [];
  const lc = newLc(sent);
  const boom = new Error("bad extraction");
  await assert.rejects(
    lc.run({ workflow: "w", runId: "r2" }, async () => {
      throw boom;
    }),
    (e) => e === boom,
  );
  await lc.flush();
  assert.equal(outcomes(sent)[0]!.outcome, "failure");
});

test("an explicit outcome wins, with review time and units", async () => {
  const sent: Sent[] = [];
  const lc = newLc(sent);
  await lc.run({ workflow: "w", runId: "r3" }, async (run) => {
    run.outcome("corrected", { humanReviewSeconds: 45.4, unitsDelivered: 3, label: "fixed totals" });
  });
  await lc.flush();
  assert.deepEqual(
    { ...outcomes(sent)[0]!, completed_at: undefined },
    { run_id: "r3", workflow: "w", outcome: "corrected", label: "fixed totals", units_delivered: 3, human_review_seconds: 45, completed_at: undefined },
  );
});

test("two runs at the same time never share tags", async () => {
  const sent: Sent[] = [];
  const lc = newLc(sent);
  const openai = wrapOpenAI(lc, fakeOpenAI());
  const slow = (ms: number) => new Promise((r) => setTimeout(r, ms));
  await Promise.all([
    lc.run({ customerId: "a", runId: "ra" }, async () => {
      await slow(10);
      await openai.chat.completions.create({ model: "gpt-x", messages: [] });
    }),
    lc.run({ customerId: "b", runId: "rb" }, async () => {
      await openai.chat.completions.create({ model: "gpt-x", messages: [] });
      await slow(15);
      await openai.chat.completions.create({ model: "gpt-x", messages: [] });
    }),
  ]);
  await lc.flush();
  for (const e of events(sent)) assert.equal(e.run_id, e.customer_id === "a" ? "ra" : "rb");
  assert.equal(events(sent).length, 3);
});

test("calls outside a run carry no run fields, and calls with no customer are still reported", async () => {
  const sent: Sent[] = [];
  const lc = newLc(sent);
  const openai = wrapOpenAI(lc, fakeOpenAI(), { owner: { type: "department", id: "legal" }, agentId: "contract-reviewer" });
  await openai.chat.completions.create({ model: "gpt-x", messages: [] });
  await lc.flush();
  const e = events(sent)[0]!;
  assert.equal(e.customer_id, undefined);
  assert.equal(e.run_id, undefined);
  assert.equal(e.attempt, undefined);
  assert.deepEqual(e.owner, { type: "department", id: "legal" });
  assert.equal(e.agent_id, "contract-reviewer");
});

test("trackCost sends units, quantity and cost, and picks up the run", async () => {
  const sent: Sent[] = [];
  const lc = newLc(sent);
  await lc.run({ customerId: "cus_9", workflow: "voice_reply", runId: "rv" }, async () => {
    lc.trackCost({ provider: "ElevenLabs", model: "eleven_v3", unit: "characters", quantity: 1840, costUsd: 0.0552 });
  });
  await lc.flush();
  const e = events(sent)[0]!;
  assert.equal(e.provider, "elevenlabs");
  assert.equal(e.unit, "characters");
  assert.equal(e.quantity, 1840);
  assert.equal(e.cost_usd, 0.0552);
  assert.equal(e.input_tokens, 0);
  assert.equal(e.customer_id, "cus_9");
  assert.equal(e.run_id, "rv");
  assert.equal(e.attempt, 1);
});

test("trackCost refuses a bad unit without throwing", () => {
  const errors: Error[] = [];
  const lc = new Lancelot({ apiKey: "lc_test_" + "x".repeat(32), baseUrl: "https://lc.test", fetch: fakeFetch([]), onError: (e) => errors.push(e) });
  lc.trackCost({ provider: "x", model: "y", unit: "Tokens!", quantity: 1 });
  lc.trackCost({ provider: "x", model: "y", unit: "tokens", quantity: 1 });
  assert.equal(errors.length, 2);
});

test("tags are cleaned: bad keys dropped, at most 10, values cut to 100 characters", async () => {
  const sent: Sent[] = [];
  const lc = newLc(sent);
  const tags: Record<string, string> = { "Bad Key": "x", env: "prod", long: "y".repeat(150) };
  for (let i = 0; i < 12; i++) tags[`k${i}`] = "v";
  lc.track({ provider: "openai", model: "gpt-x", inputTokens: 1, outputTokens: 1, tags });
  await lc.flush();
  const t = events(sent)[0]!.tags as Record<string, string>;
  assert.equal("Bad Key" in t, false);
  assert.equal(Object.keys(t).length, 10);
  assert.equal(t.long!.length, 100);
});

test("old-style track() calls send exactly what 0.4.0 sent", async () => {
  const sent: Sent[] = [];
  const lc = newLc(sent);
  lc.track({ customerId: "c", provider: "openai", model: "gpt-x", inputTokens: 5, outputTokens: 1, feature: "chat" });
  await lc.flush();
  const e = { ...events(sent)[0]!, occurred_at: undefined };
  assert.deepEqual(e, { customer_id: "c", provider: "openai", model: "gpt-x", input_tokens: 5, output_tokens: 1, cached_input_tokens: 0, feature: "chat", occurred_at: undefined });
});

test("the SDK imports nothing from node:, so it loads in edge runtimes", () => {
  const dir = new URL("../src/", import.meta.url);
  for (const f of readdirSync(dir)) {
    const src = readFileSync(new URL(f, dir), "utf8");
    assert.doesNotMatch(src, /from ["']node:/, f);
  }
});

test("flush() returns while the API is unreachable, and keeps the events for later", async () => {
  let calls = 0;
  const errors: Error[] = [];
  const lc = new Lancelot({
    apiKey: "lc_test_" + "x".repeat(32),
    baseUrl: "https://lc.test",
    onError: (e) => errors.push(e),
    fetch: (async () => {
      calls++;
      throw new Error("offline");
    }) as typeof fetch,
  });
  lc.track({ customerId: "c", provider: "openai", model: "m", inputTokens: 1, outputTokens: 1 });
  const done = await Promise.race([lc.flush().then(() => "returned"), new Promise((r) => setTimeout(() => r("hung"), 3000))]);
  assert.equal(done, "returned");
  assert.equal(calls, 3); // one send, two retries, then it waits for the timer
  assert.ok(errors.some((e) => e.message === "offline"));
  const shut = await Promise.race([lc.shutdown(1000).then(() => "returned"), new Promise((r) => setTimeout(() => r("hung"), 5000))]);
  assert.equal(shut, "returned");
  assert.ok(errors.some((e) => /could not be delivered/.test(e.message)));
});
