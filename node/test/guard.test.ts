import assert from "node:assert/strict";
import { test } from "node:test";
import { Lancelot, LancelotBlockedError } from "../src/index.ts";
import { Guard, type GuardSignal, SlidingCounter } from "../src/guard.ts";

const T0 = 1_800_000_000_000; // a fixed clock

test("sliding counter decays as the window moves on", () => {
  const c = new SlidingCounter(60_000);
  c.add(100, T0);
  assert.equal(Math.round(c.value(T0)), 100);
  // Half a window later the old window counts for about half (two-window approximation).
  const later = Math.ceil(T0 / 60_000) * 60_000 + 30_000;
  assert.ok(c.value(later) > 0 && c.value(later) <= 100);
  assert.equal(c.value(T0 + 5 * 60_000), 0);
});

test("emergency stop trips on a burst of calls, reports once, and lifts after the cooldown", () => {
  const signals: GuardSignal[] = [];
  const g = new Guard({ maxCallsPerMinute: 5, cooldownSeconds: 60 }, (s) => signals.push(s));
  for (let i = 0; i < 5; i++) {
    assert.equal(g.check("cus_loop", T0 + i), null);
    g.noteCall("cus_loop", T0 + i);
  }
  assert.equal(g.check("cus_loop", T0 + 10), null, "at the limit is still fine");
  g.noteCall("cus_loop", T0 + 10); // the 6th call in a minute trips it
  assert.equal(g.check("cus_loop", T0 + 11), "runaway");
  g.noteCall("cus_loop", T0 + 12);
  assert.equal(signals.length, 1, "one report per stop");
  assert.equal(signals[0]!.kind, "runaway");
  assert.equal(signals[0]!.detail.trigger, "calls");
  assert.equal(g.check("cus_other", T0 + 12), null, "other customers are untouched");
  assert.equal(g.check("cus_loop", T0 + 10 + 61_000), null, "the stop lifts after the cooldown");
});

test("emergency stop trips on spend, priced from the server's table", () => {
  const signals: GuardSignal[] = [];
  const g = new Guard({}, (s) => signals.push(s));
  g.setPolicy({ breaker: { max_spend_usd_5m: 1 }, prices: { "openai/gpt-5": [10, 40, 1] } });
  const cost = g.costUsd("openai", "gpt-5", { input: 100_000, output: 10_000, cached: 0 })!; // $1 + $0.40
  assert.equal(Math.round(cost * 100) / 100, 1.4);
  g.noteSpend("cus_big", cost, T0);
  assert.equal(g.check("cus_big", T0 + 1), "runaway");
  assert.equal(signals[0]!.detail.trigger, "spend");
});

test("prices match exact names first, then the longest prefix; unknown models cost nothing", () => {
  const g = new Guard({}, () => {});
  g.setPolicy({ prices: { "anthropic/claude-x": [3, 15, 0.3] }, prefix_prices: { "anthropic/claude": [1, 1, null], "anthropic/claude-haiku": [0.8, 4, null] } });
  assert.equal(g.costUsd("anthropic", "claude-x", { input: 1_000_000, output: 0, cached: 0 }), 3);
  assert.equal(g.costUsd("anthropic", "claude-haiku-9", { input: 1_000_000, output: 0, cached: 0 }), 0.8);
  assert.equal(g.costUsd("anthropic", "claude-y", { input: 0, output: 1_000_000, cached: 0 }), 1);
  assert.equal(g.costUsd("openai", "mystery", { input: 1, output: 1, cached: 0 }), null);
  // Cached input uses the cached price; without one, the input price.
  assert.equal(g.costUsd("anthropic", "claude-x", { input: 1_000_000, output: 0, cached: 1_000_000 }), 0.3);
});

test("snapshot prices match the model and its dated releases, never a newer model", () => {
  const g = new Guard({}, () => {});
  g.setPolicy({
    prefix_prices: { "openai/gpt-5": [1.25, 10, 0.125], "openai/gpt-5.4": [2.5, 15, 0.25], "openai/legacy": [1, 1, null] },
    snapshot_keys: ["openai/gpt-5", "openai/gpt-5.4"],
  });
  assert.equal(g.costUsd("openai", "gpt-5", { input: 1_000_000, output: 0 }), 1.25);
  assert.equal(g.costUsd("openai", "gpt-5-2025-08-07", { input: 1_000_000, output: 0 }), 1.25);
  assert.equal(g.costUsd("openai", "gpt-5.4-2026-03-05", { input: 1_000_000, output: 0 }), 2.5);
  assert.equal(g.costUsd("openai", "gpt-5.7", { input: 1, output: 1 }), null, "a newer model is unpriced, not priced as gpt-5");
  assert.equal(g.costUsd("openai", "gpt-5-pro", { input: 1, output: 1 }), null);
  // Keys not in snapshot_keys keep plain prefix matching (what SDK 0.2.0 does for all).
  assert.equal(g.costUsd("openai", "legacy-anything", { input: 1_000_000, output: 0 }), 1);
});

test("cache writes and long-context tiers are priced like the provider bills them", () => {
  const g = new Guard({}, () => {});
  g.setPolicy({
    prices: {
      // Claude Haiku 5.5: $0.10 in, $0.50 out, $0.01 read, $0.125 5m write, $0.20 1h write; over 100K prompt tokens, 5x.
      "anthropic/claude-haiku-5-5": [0.1, 0.5, 0.01, 0.125, 0.2, 100_000, 0.5, 2.5],
    },
  });
  const t = { input: 1_000_000, output: 0, cached: 0, cacheWrite: 1_000_000 };
  // Over the threshold: the 5m write rate scales by 5 too ($0.625).
  assert.equal(g.costUsd("anthropic", "claude-haiku-5-5", t), 0.625);
  // Under it: 50K prompt = 10K fresh + 20K read + 10K 5m write + 10K 1h write, plus 10K out.
  const small = g.costUsd("anthropic", "claude-haiku-5-5", { input: 50_000, output: 10_000, cached: 20_000, cacheWrite: 10_000, cacheWrite1h: 10_000 })!;
  const want = (10_000 * 0.1 + 20_000 * 0.01 + 10_000 * 0.125 + 10_000 * 0.2 + 10_000 * 0.5) / 1e6;
  assert.ok(Math.abs(small - want) < 1e-12, `${small} vs ${want}`);
  // Exactly at the threshold is still the short rate ("over 100,000").
  assert.equal(g.costUsd("anthropic", "claude-haiku-5-5", { input: 100_000, output: 0 }), 0.01);
  assert.equal(g.costUsd("anthropic", "claude-haiku-5-5", { input: 100_001, output: 0 }), 0.050_000_5);
});

test("budgets block after the limit and report once per period", () => {
  const signals: GuardSignal[] = [];
  const g = new Guard({ enabled: false }, (s) => signals.push(s));
  g.setPolicy({ budgets: [{ customer_id: "cus_free", usd_per_day: 2 }] });
  g.noteSpend("cus_free", 1.5, T0);
  assert.equal(g.check("cus_free", T0 + 1), null);
  g.noteSpend("cus_free", 0.6, T0 + 2);
  assert.equal(g.check("cus_free", T0 + 3), "budget");
  g.noteSpend("cus_free", 0.1, T0 + 4);
  assert.equal(signals.filter((s) => s.kind === "budget").length, 1);
  assert.equal(signals[0]!.detail.period, "day");
});

test("breaker: false turns the emergency stop off whatever the server says", () => {
  const g = new Guard(false, () => {});
  g.setPolicy({ breaker: { enabled: true, max_calls_per_minute: 1 } });
  for (let i = 0; i < 50; i++) g.noteCall("c", T0 + i);
  assert.equal(g.check("c", T0 + 60), null);
});

test("client: a runaway customer is blocked with reason runaway and Lancelot is told", async () => {
  const posts: { url: string; body: unknown }[] = [];
  const fetchImpl = (async (input: string | URL | Request, init?: RequestInit) => {
    const url = String(input);
    if (url.endsWith("/api/v1/flags")) return new Response(JSON.stringify({ flags: [], policy: { breaker: { max_calls_per_minute: 3 } } }), { status: 200 });
    posts.push({ url, body: JSON.parse(String(init?.body)) });
    return new Response("{}", { status: 202 });
  }) as typeof fetch;
  const lc = new Lancelot({ apiKey: "lc_test_" + "x".repeat(32), baseUrl: "https://lc.test", fetch: fetchImpl, enableFlags: true, onError: () => {} });
  await lc.refreshFlags();
  for (let i = 0; i < 3; i++) lc.assertAllowed("cus_loop"); // 3 a minute is allowed
  assert.throws( // the 4th crosses the limit and is the first refused
    () => lc.assertAllowed("cus_loop"),
    (e: unknown) => e instanceof LancelotBlockedError && e.reason === "runaway",
  );
  await new Promise((r) => setTimeout(r, 10));
  const sig = posts.find((p) => p.url.endsWith("/api/v1/signals"));
  assert.ok(sig, "a signal was posted");
  assert.equal((sig!.body as { signals: GuardSignal[] }).signals[0]!.customer_id, "cus_loop");
  await lc.shutdown();
});

test("speed: the guard adds well under 1ms per call", () => {
  const lc = new Lancelot({ apiKey: "lc_test_" + "x".repeat(32), enableFlags: false, disabled: true });
  const g = new Guard({}, () => {});
  g.setPolicy({ budgets: [{ customer_id: "c-5", usd_per_day: 1e9 }], prices: { "openai/gpt-5-mini": [0.25, 2, 0.025] } });
  const n = 100_000;
  const start = performance.now();
  for (let i = 0; i < n; i++) {
    const id = `c-${i % 1000}`;
    g.check(id);
    g.noteCall(id);
    const usd = g.costUsd("openai", "gpt-5-mini", { input: 1200, output: 300, cached: 200 });
    if (usd !== null) g.noteSpend(id, usd);
    lc.getFlags(id);
  }
  const perCallMs = (performance.now() - start) / n;
  assert.ok(perCallMs < 0.05, `guard took ${perCallMs.toFixed(4)}ms per call`);
});
