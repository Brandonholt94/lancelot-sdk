# Changelog

## 0.10.1

- `LancelotTracingProcessor` for the OpenAI Agents SDK, installed with `pip install 'lancelotwatch[openai-agents]'` and registered with `add_trace_processor()`. Each trace is a run, each model call a usage event with its agent and customer. See docs.lancelot.watch/openai-agents.
- README links point at docs.lancelot.watch. The old lancelot.watch/docs links returned 404.
- 0.10.0 was not published on its own: this release includes everything listed under it.

## 0.10.0

Approval reasons (spending authorization pilot), matching the Node SDK:

- A spending request that needs a person now carries a reason. Give one with `lc.run(reason=..., step=...)`, change it inside the run with `run.reason("why", "step")`, or pass `reason` and `step` to a wrapper (a string, or a function of the call's keyword arguments). The person asked to approve sees the reason, in the agent's words, and the step.
- Under `"enforce"`, a call over its agent's approval threshold with no reason is refused: it raises `LancelotBlockedError` with reason `authorization_reason_required`. Nothing is sent or reserved and no one is asked. Calls under the threshold need no reason.
- A reason is cut to 500 characters and a step to 120, on one line. The first reason given for a request stands; `LancelotHeldError` has it as `request_reason`, with `step`.
- Every enforced check sends `reason_required: true`. An older Lancelot server ignores the new fields and holds the call as before.
- Under `"shadow"` nothing changes: nothing is held, so no reason is needed.

API key scopes:

- A key whose scope cannot authorize spending (an `ingest` key) is now reported by name: "this API key cannot authorize spending: its scope is ingest and runtime is needed". It is still treated like a rejected key: a hard budget refuses the call, a best-effort one lets it run.

## 0.9.0

Cloud AI bills, matching the Node SDK:

- Each call says which cloud bills it, so Lancelot can compare it with your AWS, Azure or Google Cloud bill. It is read from the client's base URL: Amazon Bedrock and Claude Platform on AWS, Azure OpenAI and Microsoft Foundry, Vertex AI and the Gemini API. This works for `wrap_openai`, `wrap_anthropic` (`AnthropicBedrock`, `AnthropicVertex` and `AnthropicFoundry` included) and `wrap_gemini`.
- When calls reach a cloud through a proxy or gateway, or through `boto3` with `lc.track()`, pass `billed_by="aws"`, `"azure"` or `"gcp"`. `lc.track_cost()` takes it too.
- An older Lancelot server ignores the new field.

## 0.8.0

Router fallbacks (spending authorization pilot), matching the Node SDK:

- OpenRouter fallbacks: a request's fallback list (`extra_body={"models": [...]}`) is sent with its spending check, so an agent's model rule checks every model OpenRouter may serve, not just the first. A refusal names the model refused in `refused_model`. The list no longer makes a request unbounded by itself. Vercel AI Gateway's `providerOptions.gateway.models` is read too, and an OpenRouter preset is checked as `unknown`. A model set in `extra_body` is the one checked, since it is the one sent. Needs a Lancelot server with this check; an older one ignores the list.
- A refusal's message says "refused by a Lancelot spending check", since an agent's model rule can refuse a call too (`detail` `model_not_allowed`, `vendor_not_allowed` or `model_unknown`). No API change: `detail` was already a plain string.

## 0.7.0

Spend approvals (spending authorization pilot), matching the Node SDK:

- An agent with an approval threshold has each call that would take it past the threshold held under `"enforce"`. Nothing is sent or reserved, and the call raises `LancelotHeldError` (a `LancelotBlockedError` with reason `authorization_held`), carrying `approval_id`, `approval_url`, `expires_at` and the amounts.
- Inside `lc.run()` with a run ID, the threshold covers the run's spend so far plus the call; an approval lets the run go up to the amount approved. Without a run ID it covers the one call, once.
- A person approves or denies in Lancelot or Slack. `lc.wait_for_approval(e)` (or `await lc.wait_for_approval_async(e)`) waits for the answer; then retry the call, which is checked from scratch, so budgets still apply. A denied call's retries are refused until the request expires (24 hours).
- `lc.run()` records a held run as `abandoned` with label `held`.
- Under `"shadow"`, nothing is held: Lancelot records what would have waited for approval.

## 0.6.0

Gemini, matching the Node SDK:

- `lc.wrap_gemini(genai.Client())` wraps Google's Gen AI client (`google-genai`), for the Gemini API and Vertex AI, sync and through `client.aio`. `generate_content`, `generate_content_stream` and chats are recorded under `google`. Each request counts once, including every one that automatic function calling or continuation sends inside a single `generate_content()`.
- Thinking tokens are priced as output, cache reads at the cached rate, Google's own tool prompts as input, and long prompts at the long-context rate. Vertex calls on provisioned throughput are recorded at no cost.
- Spending authorization covers Gemini: each request, including every one function calling sends, is checked with a ceiling. Its output limit is `max_output_tokens` plus `thinking_config.thinking_budget`, or plus 65,536 thinking tokens when the request sets none. Python functions passed as tools are measured as the declarations Google receives. Images, PIL images included, count on Gemini 3 and later. Documents, audio, video, Google-run tools (Search, Maps, code execution, URL context, file search, computer use), MCP servers, `cached_content`, `candidate_count` above 1, the priority tier, image or audio output, model routing and settings this version doesn't know leave a request unbounded.
- Embeddings, images, video, batches, context caches, the Live API and the Interactions API are refused under `"enforce"` and not recorded yet.
- `usage_from_gemini()` is exported.

## 0.5.0

Hosts that take OpenAI's client:

- `wrap_openai` records each call under the host that billed it, read from the client's `base_url`: Together, Groq, Fireworks, Mistral, Cerebras, DeepSeek, xAI, Nous, Perplexity, Gemini's OpenAI endpoint, and routers (OpenRouter, Vercel AI Gateway, Cloudflare AI Gateway), whose calls are recorded under the model's vendor. Any other host is recorded as `openai`, as before; pass `provider` to name it.
- Where the host reports each call's cost (OpenRouter, including your own-key upstream cost; xAI; Perplexity; Nous), that cost is used as is.
- Spending checks send the billing host as the provider, so a call on another host is checked as unbounded instead of priced as OpenAI.

Spending authorization (pilot) now covers OpenAI, matching the Node SDK:

- `authorization="shadow"` and `"enforce"` check OpenAI Chat Completions and Responses calls, sync and async, as well as Anthropic Messages. A call needs its own output limit (`max_completion_tokens`, `max_tokens` or `max_output_tokens`) to have a ceiling; with `n`, the limit counts once per choice.
- Under `"enforce"`, the OpenAI client's own retries are off for each authorized call. `create()`, `parse()` and `with_raw_response` ask first. Methods that can't ask for permission are refused: `chat.completions.stream()`, `responses.stream()`, `run_tools()`, embeddings, compaction, batches, images, audio, video, Assistants threads and runs, Realtime, legacy completions and `with_streaming_response`. Use `create()`, with `stream=True` to stream.
- An OpenAI request is checked as unbounded when it uses provider-run tools, files or audio, stored server state (`previous_response_id`, `conversation`, stored prompts), background mode, predicted outputs, the Priority or Scale tier, or a client base URL other than `https://api.openai.com`.

## 0.4.0

Spending authorization (pilot), off by default, matching the Node SDK:

- `authorization="shadow"` checks each Anthropic Messages call against your Lancelot budgets in the background and never blocks; `"enforce"` asks first and runs a call only when every budget has room. Sync and async clients; with `AsyncAnthropic` the wait doesn't block the event loop. `authorization_timeout` sets the wait (default 1.5 seconds).
- Refusals raise `LancelotBlockedError` with a new reason (`authorization_refused`, `authorization_unavailable`, `authorization_duplicate`, `authorization_unsupported`) and, for refusals, `detail` and `limiting`. Inside `lc.run()` a spending refusal is recorded as `abandoned`, not `failure`.
- Under `"enforce"`, the Anthropic client's own retries are off for each authorized call (each retry is a new billable attempt), and methods that can't ask for permission are refused: `messages.stream()`, the tool runner, threads, batches, sessions, legacy completions and `with_streaming_response`. Use `messages.create()`, with `stream=True` to stream, or `messages.parse()`. Copies from `with_options()` keep their budgets.
- `flush()` and `shutdown()` also wait for checks and settlements still on their way.

## 0.3.0

- `lc.run()` groups the calls behind one piece of work, as a context manager (`with` or `async with`). Calls inside it are tagged with the run; it ends as `completed` (it ran, not confirmed) or `failure`, or as the outcome you set with `run.outcome()`. Only confirmed results (`success`, `corrected`) count as delivered; `confirmed_by` records who confirmed one, and `lc.outcome()` confirms a run after it ended. `run.retry()` counts later calls as the next attempt. Concurrent runs never share tags.
- `lc.track_cost()` reports costs that aren't LLM tokens (minutes, characters, images and so on), with or without `cost_usd`.
- The customer is optional. `owner` and `agent_id` attribute internal spend to a team, department, project or agent, on the wrappers, `track()`, `track_cost()` and `run()`.
- Every wrapped call is reported, including calls with no customer, so the total matches your provider bill.

Fixed, all of it in earlier versions too:

- Calls that were billed but never recorded: Anthropic `parse()`, tool runner and threads; OpenAI `responses.compact()` and `beta.responses.create()`; every call through `with_raw_response`; and every call on a copy from `with_options()` or `copy()`. Recorded spend can go up after upgrading: that spend was already on your provider bill.
- An answer that fails its schema in `parse()` is recorded. It was billed.

Events from 0.2.x keep working unchanged. Needs a Lancelot server that accepts events without a customer: update the server before upgrading.
