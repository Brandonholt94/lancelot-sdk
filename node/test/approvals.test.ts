import assert from "node:assert/strict";
import { test } from "node:test";
import { Lancelot, LancelotBlockedError, LancelotHeldError, wrapAnthropic } from "../src/index.ts";

const ID = "6f1c1a52-1d3e-4c55-9b39-3f2a7d1c9e01";
type Sent = { url: string; method: string; body: Record<string, unknown> };

const held = {
  decision: "hold",
  reason: "approval_required",
  authorization_id: "a3",
  offline: "refuse",
  approval: {
    id: ID,
    status: "pending",
    scope: "run",
    threshold_usd: 2,
    requested_usd: 0.8,
    run_spent_usd: 1.6,
    approved_up_to_usd: 2.4,
    expires_at: "2026-12-21T11:00:00Z",
    url: `https://app.lancelot.watch/n/approvals/${ID}`,
  },
};

function api(sent: Sent[], authorize: unknown[], approvalStatuses: string[] = []) {
  return (async (input: string | URL | Request, init?: RequestInit) => {
    const url = String(input);
    sent.push({ url, method: init?.method ?? "GET", body: init?.body ? JSON.parse(String(init.body)) : {} });
    if (url.endsWith("/api/v1/authorize")) return new Response(JSON.stringify(authorize.length > 1 ? authorize.shift() : authorize[0]), { status: 200 });
    if (url.includes("/api/v1/approvals/")) {
      const status = approvalStatuses.length > 1 ? approvalStatuses.shift()! : (approvalStatuses[0] ?? "pending");
      if (status === "404") return new Response(JSON.stringify({ error: "not_found" }), { status: 404 });
      return new Response(JSON.stringify({ approval: { ...held.approval, status } }), { status: 200 });
    }
    return new Response(JSON.stringify({ accepted: 1 }), { status: 200 });
  }) as typeof fetch;
}

const lcWith = (fetch: typeof globalThis.fetch) =>
  new Lancelot({ apiKey: "lc_test_" + "x".repeat(32), baseUrl: "https://lc.test", fetch, authorization: "enforce", onError: () => {} });

function fakeAnthropic() {
  const calls: unknown[] = [];
  return {
    calls,
    messages: {
      async create(params: unknown) {
        calls.push(params);
        return { id: "msg_1", model: "claude-haiku-4-5", usage: { input_tokens: 12, output_tokens: 3 } };
      },
    },
  };
}
const req = { model: "claude-haiku-4-5", max_tokens: 200, messages: [{ role: "user", content: "hi" }] };

test("hold: nothing is sent, the error carries the request, and a run records it as held", async () => {
  const sent: Sent[] = [];
  const lc = lcWith(api(sent, [held]));
  const client = fakeAnthropic();
  const anthropic = wrapAnthropic(lc, client);
  let caught: unknown;
  await lc.run({ agentId: "research", runId: "r-42" }, async () => anthropic.messages.create(req as never)).catch((e) => (caught = e));
  assert.ok(caught instanceof LancelotHeldError);
  assert.ok(caught instanceof LancelotBlockedError, "held is a kind of blocked, so existing catches still work");
  assert.equal(caught.reason, "authorization_held");
  assert.equal(caught.approvalId, ID);
  assert.equal(caught.approvalUrl, held.approval.url);
  assert.equal(caught.approval.approvedUpToUsd, 2.4);
  assert.equal(caught.approval.scope, "run");
  assert.equal(client.calls.length, 0);
  await lc.shutdown();
  const outcome = sent.filter((s) => s.url.endsWith("/api/v1/outcomes")).flatMap((s) => s.body.outcomes as Record<string, unknown>[])[0]!;
  assert.equal(outcome.outcome, "abandoned");
  assert.equal(outcome.label, "held");
});

test("waitForApproval: polls until a person answers, then the retry runs", async () => {
  const sent: Sent[] = [];
  const lc = lcWith(api(sent, [held, { decision: "allow", authorization_id: "a4", offline: "refuse", approval: { ...held.approval, status: "approved" } }], ["pending", "approved"]));
  const client = fakeAnthropic();
  const anthropic = wrapAnthropic(lc, client, { agentId: "research" });
  const e = await anthropic.messages.create(req as never).catch((x) => x);
  assert.ok(e instanceof LancelotHeldError);
  assert.equal(await lc.waitForApproval(e, { intervalMs: 1_000, timeoutMs: 5_000 }), "approved");
  assert.equal(sent.filter((s) => s.url.endsWith(`/api/v1/approvals/${ID}`)).length, 2);
  await anthropic.messages.create(req as never);
  assert.equal(client.calls.length, 1);
  await lc.shutdown();
});

test("waitForApproval: denied and expired come back as they are; no answer in time is pending", async () => {
  const sent: Sent[] = [];
  assert.equal(await lcWith(api(sent, [held], ["denied"])).waitForApproval(ID), "denied");
  assert.equal(await lcWith(api(sent, [held], ["404"])).waitForApproval(ID), "expired");
  assert.equal(await lcWith(api(sent, [held], ["pending"])).waitForApproval(ID, { timeoutMs: 0 }), "pending");
  await assert.rejects(lcWith(api(sent, [held])).waitForApproval("nope"), /approval id/);
});

test("hold without an approval in the answer is refused, never sent", async () => {
  const sent: Sent[] = [];
  const lc = lcWith(api(sent, [{ decision: "hold", reason: "approval_required", offline: "refuse" }]));
  const client = fakeAnthropic();
  await assert.rejects(wrapAnthropic(lc, client).messages.create(req as never), (e: unknown) => e instanceof LancelotBlockedError && e.reason === "authorization_refused");
  assert.equal(client.calls.length, 0);
  await lc.shutdown();
});

// ---------------------------------------------------------------------------
// Approval reasons (0.12.0): a request that needs a person says why.
// ---------------------------------------------------------------------------

const reasonRequired = { error: "reason_required", detail: "This call needs a person's approval.", reason: "approval_required", authorization_id: "a9" };

/** Like api(), with a status for each authorize answer. */
function apiWith(sent: Sent[], authorize: { status: number; body: unknown }[]) {
  return (async (input: string | URL | Request, init?: RequestInit) => {
    const url = String(input);
    sent.push({ url, method: init?.method ?? "GET", body: init?.body ? JSON.parse(String(init.body)) : {} });
    if (url.endsWith("/api/v1/authorize")) {
      const a = authorize.length > 1 ? authorize.shift()! : authorize[0]!;
      return new Response(JSON.stringify(a.body), { status: a.status });
    }
    return new Response(JSON.stringify({ accepted: 1 }), { status: 200 });
  }) as typeof fetch;
}
const checks = (sent: Sent[]) => sent.filter((s) => s.url.endsWith("/api/v1/authorize")).map((s) => s.body);
const allow = { decision: "allow", authorization_id: "a1", offline: "allow" };

test("reasons: an enforced check says this SDK gives reasons, and carries the run's reason and step", async () => {
  const sent: Sent[] = [];
  const lc = lcWith(apiWith(sent, [{ status: 200, body: allow }]));
  const anthropic = wrapAnthropic(lc, fakeAnthropic());
  await lc.run({ agentId: "research", runId: "r-1", reason: "  Need 40 more filings\n to finish the audit ", step: "read_filings" }, async (run) => {
    await anthropic.messages.create(req as never);
    run.reason("Writing the summary", "summarize");
    await anthropic.messages.create(req as never);
    run.reason("Checking totals");
    await anthropic.messages.create(req as never);
  });
  await anthropic.messages.create(req as never);
  await lc.shutdown();
  const [first, second, third, outside] = checks(sent);
  assert.deepEqual([first!.request_reason, first!.step, first!.reason_required], ["Need 40 more filings to finish the audit", "read_filings", true]);
  assert.deepEqual([second!.request_reason, second!.step], ["Writing the summary", "summarize"]);
  // A new reason with no step keeps the step.
  assert.deepEqual([third!.request_reason, third!.step], ["Checking totals", "summarize"]);
  // No reason given: the fields are left out, and the server decides whether one was needed.
  assert.equal(outside!.reason_required, true);
  assert.ok(!("request_reason" in outside!) && !("step" in outside!));
  // Reasons go with the check, never with the call's event.
  const events = sent.filter((s) => s.url.endsWith("/api/v1/events")).flatMap((s) => s.body.events as Record<string, unknown>[]);
  assert.ok(events.length > 0 && events.every((e) => !("request_reason" in e) && !("reason" in e) && !("step" in e)));
});

test("reasons: the wrapper's reason wins over the run's, and long ones are cut to the server's limits", async () => {
  const sent: Sent[] = [];
  const lc = lcWith(apiWith(sent, [{ status: 200, body: allow }]));
  const anthropic = wrapAnthropic(lc, fakeAnthropic(), {
    reason: (p: Record<string, unknown>) => `Answering with ${String(p.model)}`,
    step: "s".repeat(200),
  });
  await lc.run({ reason: "The run's reason", step: "run_step" }, async () => anthropic.messages.create(req as never));
  const long = wrapAnthropic(lc, fakeAnthropic(), { reason: `${"r".repeat(499)}\u{1F600}tail`, step: "   " });
  await long.messages.create(req as never);
  await lc.shutdown();
  const [first, second] = checks(sent);
  assert.equal(first!.request_reason, "Answering with claude-haiku-4-5");
  assert.equal((first!.step as string).length, 120);
  // Cut at 500 without splitting the emoji; a blank step is left out.
  assert.equal(second!.request_reason, "r".repeat(499));
  assert.ok(!("step" in second!));
});

test("reasons: a call that needs a person, with no reason, is refused and never sent", async () => {
  const sent: Sent[] = [];
  const lc = lcWith(apiWith(sent, [{ status: 200, body: allow }, { status: 400, body: reasonRequired }]));
  const client = fakeAnthropic();
  const anthropic = wrapAnthropic(lc, client, { agentId: "research" });
  // The first answer says this scope may run through an outage. A missing reason is not an outage.
  await anthropic.messages.create(req as never);
  let caught: unknown;
  await lc.run({ agentId: "research", runId: "r-7" }, async () => anthropic.messages.create(req as never)).catch((e) => (caught = e));
  assert.ok(caught instanceof LancelotBlockedError && !(caught instanceof LancelotHeldError));
  assert.equal(caught.reason, "authorization_reason_required");
  assert.match(caught.message, /needs a person's approval and gave no reason/);
  assert.equal(client.calls.length, 1, "only the allowed call went out");
  await lc.shutdown();
  // Nothing was granted, so nothing is released; the run is recorded as refused, not failed.
  assert.equal(sent.filter((s) => s.url.endsWith("/api/v1/authorize/release")).length, 0);
  const outcome = sent.filter((s) => s.url.endsWith("/api/v1/outcomes")).flatMap((s) => s.body.outcomes as Record<string, unknown>[])[0]!;
  assert.deepEqual([outcome.outcome, outcome.label], ["abandoned", "refused_authorization_reason_required"]);
});

test("reasons: a held call's error carries the reason on its request", async () => {
  const sent: Sent[] = [];
  const answer = { ...held, approval: { ...held.approval, request_reason: "Need 40 more filings", step: "read_filings", reason_recorded: true } };
  const lc = lcWith(apiWith(sent, [{ status: 200, body: answer }]));
  const anthropic = wrapAnthropic(lc, fakeAnthropic(), { agentId: "research", reason: "Need 40 more filings", step: "read_filings" });
  const e = await anthropic.messages.create(req as never).catch((x) => x);
  assert.ok(e instanceof LancelotHeldError);
  assert.deepEqual([e.approval.requestReason, e.approval.step], ["Need 40 more filings", "read_filings"]);
  // An older server's answer has neither.
  const old = lcWith(apiWith(sent, [{ status: 200, body: held }]));
  const e2 = await wrapAnthropic(old, fakeAnthropic()).messages.create(req as never).catch((x) => x);
  assert.ok(e2 instanceof LancelotHeldError);
  assert.deepEqual([e2.approval.requestReason, e2.approval.step], [null, null]);
  await lc.shutdown();
  await old.shutdown();
});

test("reasons: shadow mode sends the reason but never requires one", async () => {
  const sent: Sent[] = [];
  const lc = new Lancelot({ apiKey: "lc_test_" + "x".repeat(32), baseUrl: "https://lc.test", fetch: apiWith(sent, [{ status: 200, body: allow }]), authorization: "shadow", onError: () => {} });
  const client = fakeAnthropic();
  await wrapAnthropic(lc, client, { reason: "Nightly digest" }).messages.create(req as never);
  await lc.shutdown();
  const [check] = checks(sent);
  assert.equal(check!.observe, true);
  assert.equal(check!.request_reason, "Nightly digest");
  assert.ok(!("reason_required" in check!));
  assert.equal(client.calls.length, 1);
});
