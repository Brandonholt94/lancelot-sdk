# Changelog

## 0.12.1

- `LancelotTracingProcessor` for the OpenAI Agents SDK (`@openai/agents`, optional peer dependency): each trace is a run, each model call a usage event with its agent and customer, and the run ends as completed or failure. See docs.lancelot.watch/openai-agents.
- README links point at docs.lancelot.watch. The old lancelot.watch/docs links returned 404.
- 0.12.0 was not published on its own: this release includes everything listed under it.

## 0.12.0

Approval reasons (spending authorization pilot):

- A spending request that needs a person now carries a reason. Give one with `lc.run({ reason, step })`, change it inside the run with `run.reason("why", "step")`, or set `reason` and `step` in a wrapper's options (a string, or a function of the call's params). The person asked to approve sees the reason, in the agent's words, and the step.
- Under `"enforce"`, a call over its agent's approval threshold with no reason is refused: it throws `LancelotBlockedError` with reason `authorization_reason_required`. Nothing is sent or reserved and no one is asked. Calls under the threshold need no reason.
- A reason is cut to 500 characters and a step to 120, on one line. The first reason given for a request stands; `LancelotHeldError.approval` has it as `requestReason`, with `step`.
- Every enforced check sends `reason_required: true`. An older Lancelot server ignores the new fields and holds the call as before.
- Under `"shadow"` nothing changes: nothing is held, so no reason is needed.

API key scopes:

- A key whose scope cannot authorize spending (an `ingest` key) is now reported by name: "this API key cannot authorize spending: its scope is ingest and runtime is needed". It is still treated like a rejected key: a hard budget refuses the call, a best-effort one lets it run.

## 0.11.0

Vercel AI SDK:

- `lc.wrapModel(model, { customerId, feature })` records every call an AI SDK model makes, for `ai` v5, v6 and v7: `generateText`, `streamText`, `generateObject`, agents and embeddings. Each tool step and retry is its own call. Cache reads and writes, thinking and the cloud that bills the call are recorded as with the other wrappers.
- Name the customer per call with `providerOptions: { lancelot: { customerId, feature, workflow, agentId } }`. It is removed before the request is sent.
- Flags, the emergency stop and spending authorization apply before each call, retries included. Embeddings can't be authorized yet, so `"enforce"` refuses them.
- `lc.run()` records a refusal the AI SDK wrapped in its retry error as `abandoned`, not `failure`.
- Nothing changes for the OpenAI, Anthropic and Gemini wrappers.

## 0.10.0

Cloud AI bills:

- Each call says which cloud bills it, so Lancelot can compare it with your AWS, Azure or Google Cloud bill. It is read from the client's base URL: Amazon Bedrock and Claude Platform on AWS, Azure OpenAI and Microsoft Foundry, Vertex AI and the Gemini API. This works for `wrapOpenAI`, `wrapAnthropic` (`AnthropicBedrock`, `AnthropicVertex` and `AnthropicFoundry` included) and `wrapGemini`.
- When calls reach a cloud through a proxy or gateway, pass `{ billedBy: "aws" }`, `"azure"` or `"gcp"` to the wrapper. `lc.track()` and `lc.trackCost()` take `billedBy` too.
- An older Lancelot server ignores the new field.

## 0.9.0

Router fallbacks (spending authorization pilot):

- OpenRouter fallbacks: a request's fallback list (`models: [...]`) is sent with its spending check, so an agent's model rule checks every model OpenRouter may serve, not just the first. A refusal names the model refused in `refusedModel`. The list no longer makes a request unbounded by itself. Vercel AI Gateway's `providerOptions.gateway.models` is read too, and an OpenRouter preset is checked as `unknown`. A request option `body`, which replaces the body the client sends, is the one checked. Needs a Lancelot server with this check; an older one ignores the list.
- A refusal's message says "refused by a Lancelot spending check", since an agent's model rule can refuse a call too (`detail` `model_not_allowed`, `vendor_not_allowed` or `model_unknown`). No API change: `detail` was already a plain string.

## 0.8.0

Spend approvals (spending authorization pilot):

- An agent with an approval threshold has each call that would take it past the threshold held under `"enforce"`. Nothing is sent or reserved, and the call throws `LancelotHeldError` (a `LancelotBlockedError` with reason `authorization_held`), carrying `approvalId`, `approvalUrl`, `expiresAt` and the amounts.
- Inside `lc.run()` with a run ID, the threshold covers the run's spend so far plus the call; an approval lets the run go up to the amount approved. Without a run ID it covers the one call, once.
- A person approves or denies in Lancelot or Slack. `lc.waitForApproval(error)` waits for the answer; then retry the call, which is checked from scratch, so budgets still apply. A denied call's retries are refused until the request expires (24 hours).
- `lc.run()` records a held run as `abandoned` with label `held`.
- Under `"shadow"`, nothing is held: Lancelot records what would have waited for approval.

## 0.7.0

Gemini:

- `lc.wrapGemini(new GoogleGenAI())` wraps Google's Gen AI client (`@google/genai`), for the Gemini API and Vertex AI. `generateContent`, `generateContentStream` and chats are recorded under `google`. Each request counts once, including every one that automatic function calling or continuation sends inside a single `generateContent()`.
- Thinking tokens are priced as output, cache reads at the cached rate, Google's own tool prompts as input, and long prompts at the long-context rate. Vertex calls on provisioned throughput are recorded at no cost.
- Spending authorization covers Gemini: each request, including every one function calling sends, is checked with a ceiling. Its output limit is `maxOutputTokens` plus `thinkingConfig.thinkingBudget`, or plus 65,536 thinking tokens when the request sets none. Images count on Gemini 3 and later. Documents, audio, video, Google-run tools (Search, Maps, code execution, URL context, file search, computer use), MCP servers, `cachedContent`, `candidateCount` above 1, the priority tier, image or audio output, model routing and settings this version doesn't know leave a request unbounded.
- Embeddings, images, video, batches, context caches, the Live API and the Interactions API are refused under `"enforce"` and not recorded yet.
- `usageFromGemini()` and `describeGemini()` are exported.

## 0.6.0

Hosts that take OpenAI's client:

- `wrapOpenAI` records each call under the host that billed it, read from the client's `baseURL`: Together, Groq, Fireworks, Mistral, Cerebras, DeepSeek, xAI, Nous, Perplexity, Gemini's OpenAI endpoint, and routers (OpenRouter, Vercel AI Gateway, Cloudflare AI Gateway), whose calls are recorded under the model's vendor. Any other host is recorded as `openai`, as before; pass `provider` to name it.
- Where the host reports each call's cost (OpenRouter, including your own-key upstream cost; xAI; Perplexity; Nous), that cost is used as is.
- Spending checks send the billing host as the provider, so a call on another host is checked as unbounded instead of priced as OpenAI.

Spending authorization (pilot) now covers OpenAI:

- `authorization: "shadow"` and `"enforce"` check OpenAI Chat Completions and Responses calls, as well as Anthropic Messages. A call needs its own output limit (`max_completion_tokens`, `max_tokens` or `max_output_tokens`) to have a ceiling; with `n`, the limit counts once per choice.
- Under `"enforce"`, the OpenAI client's own retries are off for each authorized call. `chat.completions.parse()`, `responses.parse()` and `withResponse()` ask first; `runTools()` checks each request it sends. Methods that can't ask for permission are refused: `chat.completions.stream()`, `responses.stream()`, embeddings, compaction, batches, images, audio, video, Assistants threads and runs, Realtime and legacy completions. Use `create()`, with `stream: true` to stream.
- An OpenAI request is checked as unbounded when it uses provider-run tools, files or audio, stored server state (`previous_response_id`, `conversation`, stored prompts), background mode, predicted outputs, the Priority or Scale tier, or a client base URL other than `https://api.openai.com`.

## 0.5.0

- `lc.run()` groups the calls behind one piece of work. Calls inside it are tagged with the run across awaits; the run ends as `completed` (it ran, not confirmed) or `failure`, or as the outcome you set with `run.outcome()`. Only confirmed results (`success`, `corrected`) count as delivered; `confirmedBy` records who confirmed one, and `lc.outcome()` confirms a run after it ended. `run.retry()` counts later calls as the next attempt.
- `lc.trackCost()` reports costs that aren't LLM tokens (minutes, characters, images and so on), with or without `costUsd`.
- `customerId` is optional. `owner` and `agentId` attribute internal spend to a team, department, project or agent, on the wrappers, `track()`, `trackCost()` and `run()`.
- Every wrapped call is reported, including calls with no customer, so the total matches your provider bill.
- Works on runtimes without `node:async_hooks` (edge and browser-like runtimes) with no `node:` imports.
- `flush()` no longer spins while the API is unreachable.

Spending authorization (pilot), off by default:

- `authorization: "shadow"` checks each Anthropic Messages call against your Lancelot budgets in the background and never blocks; `"enforce"` asks first and runs a call only when every budget has room. Refusals throw `LancelotBlockedError` with a new reason (`authorization_refused`, `authorization_unavailable`, `authorization_duplicate`, `authorization_unsupported`) and, for refusals, `detail` and `limiting`. Inside `lc.run()` a spending refusal is recorded as `abandoned`, not `failure`.
- Under `"enforce"`, the Anthropic client's own retries are off for each authorized call (each retry is a new billable attempt), and methods that can't ask for permission are refused (`messages.stream()`, tool runner, threads, batches): use `messages.create()`, with `stream: true` to stream, or `messages.parse()`. Clients from `withOptions()` keep their budgets.
- A stream stopped before its final usage settles its permission at the maximum, not at the few tokens reported so far.
- `flush()` and `shutdown()` also wait for spending checks and settlements in flight.

Fixed, all of it in earlier versions too:

- Calls that were billed but never recorded: Anthropic `parse()`, tool runner and threads; OpenAI `parse()`, `runTools()`, `chat.completions.stream()`, `responses.compact()` and `beta.responses.create()`; and every call on a copy from `withOptions()`. Recorded spend can go up after upgrading: that spend was already on your provider bill.
- An answer that fails its schema in `parse()` is recorded. It was billed.
- A `stream()` stopped early is recorded with the usage seen so far.
- Streams that break off part way, and streams read through `toReadableStream()`, are recorded.
- `withResponse()` and `asResponse()` work on wrapped clients. They threw a `TypeError`.
- TypeScript knows `lc.wrapOpenAI()` and `lc.wrapAnthropic()`. They worked, but failed the type check with "Property 'wrapOpenAI' does not exist on type 'Lancelot'".

Events from 0.4.x keep working unchanged. Needs a Lancelot server that accepts events without a customer: update the server before upgrading.
