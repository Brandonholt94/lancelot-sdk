# @lancelotwatch/node

Report per-customer AI usage to [Lancelot](https://lancelot.watch) so you can see which customers make you money and which lose it. Wraps the official OpenAI, Anthropic and Google Gen AI clients, and Vercel AI SDK models. Zero dependencies. Never throws into your app. Never sees prompt or completion content, only token counts.

```bash
npm i @lancelotwatch/node
```

## Wrap your client

```ts
import OpenAI from "openai";
import Anthropic from "@anthropic-ai/sdk";
import { lancelot } from "@lancelotwatch/node";

const lc = lancelot(); // reads LANCELOT_API_KEY

// Per request: bind the client to the customer you are serving.
const openai = lc.wrapOpenAI(new OpenAI(), { customerId: user.id, feature: "chat" });
const res = await openai.chat.completions.create({ model: "gpt-5-mini", messages });

const anthropic = lc.wrapAnthropic(new Anthropic(), { customerId: user.id, feature: "summarize" });
const msg = await anthropic.messages.create({ model: "claude-haiku-4-5", max_tokens: 500, messages });
```

Streams work. For OpenAI chat streams we set `stream_options.include_usage: true` for you so the final chunk carries token counts. Anthropic `messages.stream()` and OpenAI `responses.stream()` report when the stream finishes.

If you already pass `user` (OpenAI) or `metadata.user_id` (Anthropic), you can skip `customerId` and we use that.

Other hosts that take OpenAI's client work too: OpenRouter, Together, Groq, Fireworks, Mistral, Cerebras, xAI, Nous and more. Each call is recorded under the host that billed it, read from the client's `baseURL`, and uses the cost the host reports when it reports one. For a host we don't recognize, pass `{ provider: "vllm" }`. Calls on Bedrock, Azure and Vertex AI also say which cloud bills them; behind a proxy, pass `{ billedBy: "aws" }`. Details: https://docs.lancelot.watch/node#other-hosts

Gemini, through Google's `@google/genai` client (Gemini API or Vertex AI):

```ts
const ai = lc.wrapGemini(new GoogleGenAI({}), { customerId: user.id });
```

Each request counts once, including every one that function calling sends inside a single `generateContent()`, and chats work. Thinking is priced as output. Details: https://docs.lancelot.watch/node#gemini

## Vercel AI SDK

```ts
import { openai } from "@ai-sdk/openai";
import { generateText } from "ai";

const model = lc.wrapModel(openai("gpt-5-mini"), { customerId: user.id, feature: "chat" });
await generateText({ model, prompt: "Hello" });
```

Works with `ai` v5, v6 and v7: text, streams, objects, agents and embeddings. Each tool step and retry is its own call. For a model shared by every customer, name the customer on the call with `providerOptions: { lancelot: { customerId: user.id } }`; it is removed before the request is sent. Details: https://docs.lancelot.watch/vercel-ai-sdk

## Or report usage yourself

```ts
lc.track({
  customerId: "cus_123",
  provider: "openai",
  model: "gpt-5-mini",
  inputTokens: 1200,
  outputTokens: 300,
  cachedInputTokens: 800,     // optional: cache reads
  cacheWriteTokens: 0,        // optional: Anthropic 5-minute or OpenAI 30-minute cache writes
  cacheWrite1hTokens: 0,      // optional: Anthropic 1-hour or OpenAI 12-hour cache writes
  feature: "search",          // optional
  idempotencyKey: response.id // optional, dedupes retries
});
```

`inputTokens` is the whole prompt, cache reads and writes included. Lancelot prices each call with the rates for the model that actually ran: cache reads, cache writes and long-context tiers each at their own price.

Events are batched and sent every two seconds or every 100 events. In serverless, call `await lc.flush()` before returning (on Vercel, `after(() => lc.flush())`).

## Workflows, runs and outcomes

Group the calls that make up one piece of work, so Lancelot can show cost per successful outcome, retries included:

```ts
const invoice = await lc.run({ customerId: user.id, workflow: "invoice_extraction", agentId: "extractor" }, async (run) => {
  let draft = await openai.chat.completions.create({ model: "gpt-5-mini", messages });
  if (!valid(draft)) {
    run.retry(); // later calls count as attempt 2
    draft = await openai.chat.completions.create({ model: "gpt-5", messages });
  }
  return draft;
});
```

Every wrapped call and `trackCost()` inside the function is tagged with the run, across awaits. The run ends as `completed` when the function returns (it ran; nobody has confirmed the result) and `failure` when it throws (the error is rethrown unchanged). Only confirmed results count toward cost per successful outcome. Confirm one with `run.outcome("success", { confirmedBy: "code" })`, or later with `lc.outcome(runId, "success", { confirmedBy: "customer" })`. Outcomes are `completed`, `success`, `failure`, `corrected` or `abandoned`; `confirmedBy` is `code`, `human`, `customer` or `evaluator`.

## Costs that aren't LLM tokens

Voice minutes, characters, images, video, search, paid APIs:

```ts
lc.trackCost({ customerId: user.id, provider: "elevenlabs", model: "eleven_v3",
               unit: "characters", quantity: 1840, costUsd: 0.0552 });
```

Send `costUsd` when you know it. Without it, Lancelot prices the unit with your workspace's rate (Settings → Prices, or `PUT /api/v1/prices`); a unit with no price shows as unknown, never as free.

## Internal tools and agents

A customer is optional. Attribute internal spend to whoever carries it, and agents to their own identity:

```ts
const openai = lc.wrapOpenAI(new OpenAI(), {
  owner: { type: "department", id: "legal" }, // employee, team, department, project, cost_center, application, organization
  agentId: "contract-reviewer",
});
```

Since 0.5.0 every wrapped call is reported, even with no customer, agent or owner: those count as your organization's own spend, so the total matches your provider bill. That includes the requests inside `parse()`, tool runners and copies from `withOptions()`. [What isn't recorded](https://docs.lancelot.watch/node#what-isnt-recorded) lists the exceptions.

## Letting Lancelot act

When Lancelot (or you, from the dashboard) throttles, pauses or switches a customer to a cheaper model, the SDK applies it before each wrapped call:

```ts
const lc = lancelot({ enableFlags: true }); // polls every 60s, fails open
```

- **Throttle:** the customer gets a set number of AI calls a minute. Calls beyond that throw `LancelotBlockedError` with `reason: "throttled"`, so you can show your own message.
- **Pause:** every call for that customer throws `LancelotBlockedError` with `reason: "paused"`.
- **Cheaper model:** if you approved a swap (for example `claude-sonnet-4-5` to `claude-haiku-4-5`), requests for that customer on the expensive model are sent with the cheaper one instead. Nothing else changes.
- **Answer length:** the customer's calls ask for at most a set number of output tokens. The SDK only lowers `max_tokens` (or `max_completion_tokens`, `max_output_tokens`), never raises it, and leaves calls with extended thinking and OpenAI reasoning models alone.

If Lancelot is unreachable, everything is allowed: an outage on our side never blocks your product. Without `enableFlags`, Lancelot can only suggest these fixes.

Or check yourself: `lc.getFlags(customerId)` returns `{ throttled, paused, throttleCpm, downgrade, maxOutputTokens }`, and `lc.modelFor(customerId, model)` returns the model to call.

## Emergency stop and budgets

With `enableFlags`, the SDK also guards your AI bill locally, inside your app, in under a microsecond per call and with no network request:

- **Emergency stop:** a customer who suddenly makes too many calls (default 600 a minute) or spends too fast (default $50 in 5 minutes) is stopped for a cooldown (default 5 minutes). Calls throw `LancelotBlockedError` with `reason: "runaway"`. Lancelot is told at once, so you hear about it within a minute and can make the limit lasting.
- **Budgets:** a customer with an hourly or daily budget (set per customer, or for every free-plan customer in Agent settings) is held once they reach it, with `reason: "budget"`, until the period resets.

Set the limits in Lancelot under **Agent → Settings → Emergency stop**. To override them in one process, or turn the stop off:

```ts
const lc = lancelot({ enableFlags: true, breaker: { maxCallsPerMinute: 2000 } });
const quiet = lancelot({ enableFlags: true, breaker: false });
```

Counts are kept per process, so with many server instances the limits are approximate. Lancelot's own detectors catch what one instance can't see.

## Customer IDs

Use the same ID you store in Stripe customer `metadata.customer_id` (or `metadata.user_id`), or the customer's email. That is how we join your model cost to their revenue.

## Plain HTTP

```
POST https://api.lancelot.watch/api/v1/events
Authorization: Bearer lc_live_...
{ "events": [{ "customer_id": "cus_123", "provider": "openai", "model": "gpt-5-mini",
               "input_tokens": 1200, "output_tokens": 300, "feature": "search",
               "workflow": "invoice_extraction", "run_id": "run_1", "attempt": 1 }] }

POST https://api.lancelot.watch/api/v1/outcomes
{ "outcomes": [{ "run_id": "run_1", "outcome": "success", "confirmed_by": "code" }] }
```

Up to 500 events or outcomes per request. Non-token costs send `unit`, `quantity` and optionally `cost_usd`; internal spend sends `owner: { "type": "department", "id": "legal" }` and/or `agent_id`.
