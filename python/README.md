# lancelotwatch

Report per-customer AI usage to [Lancelot](https://lancelot.watch) so you can see which customers make you money and which lose it. Wraps the official OpenAI, Anthropic and Google Gen AI Python clients, sync and async. No dependencies. Never raises into your app. Never sees prompt or completion content, only token counts.

```bash
pip install lancelotwatch
```

Python 3.9 or newer.

## Wrap your client

```python
from openai import OpenAI
from anthropic import Anthropic
from lancelotwatch import lancelot

lc = lancelot()  # reads LANCELOT_API_KEY

# Per request: bind the client to the customer you are serving.
openai = lc.wrap_openai(OpenAI(), customer_id=user.id, feature="chat")
res = openai.chat.completions.create(model="gpt-5-mini", messages=messages)

anthropic = lc.wrap_anthropic(Anthropic(), customer_id=user.id, feature="summarize")
msg = anthropic.messages.create(model="claude-haiku-5-5", max_tokens=500, messages=messages)
```

`AsyncOpenAI` and `AsyncAnthropic` work the same way. Wrapping is cheap: wrap once per request with that request's customer, or once at startup with `customer_id=lambda params: ...` to read it from the call.

Streams work: `stream=True`, and the `.stream()` helpers (`with client.messages.stream(...) as stream:`). For OpenAI chat streams we set `stream_options={"include_usage": True}` for you so the last chunk carries token counts.

If you already pass `user` (OpenAI) or `metadata={"user_id": ...}` (Anthropic), you can skip `customer_id` and we use that.

Other hosts that take OpenAI's client work too: OpenRouter, Together, Groq, Fireworks, Mistral, Cerebras, xAI, Nous and more. Each call is recorded under the host that billed it, read from the client's `base_url`, and uses the cost the host reports when it reports one. For a host we don't recognize, pass `provider="vllm"`. Calls on Bedrock, Azure and Vertex AI also say which cloud bills them; behind a proxy, pass `billed_by="aws"`. Details: https://docs.lancelot.watch/python#other-hosts

Gemini, through Google's `google-genai` client (Gemini API or Vertex AI), sync and through `client.aio`:

```python
client = lc.wrap_gemini(genai.Client(), customer_id=user.id)
```

Each request counts once, including every one that function calling sends inside a single `generate_content()`, and chats work. Thinking is priced as output. Details: https://docs.lancelot.watch/python#gemini

The wrapped client is a thin stand-in for yours: every method works as before, but `isinstance(wrapped, OpenAI)` is false.

## Or report usage yourself

```python
lc.track(
    "cus_123",               # customer
    "openai",                # provider
    "gpt-5-mini",            # model
    1200,                    # input tokens: the whole prompt, cache reads and writes included
    300,                     # output tokens
    cached_input_tokens=800,         # optional: cache reads
    cache_write_tokens=0,            # optional: Anthropic 5-minute or OpenAI 30-minute cache writes
    cache_write_1h_tokens=0,         # optional: Anthropic 1-hour or OpenAI 12-hour cache writes
    feature="search",                # optional
    idempotency_key=response.id,     # optional, dedupes retries
)
```

Events are batched on a background thread and sent every two seconds or every 100 events. In serverless functions, call `lc.flush()` (or `await lc.aflush()`) before returning. Pending events are also flushed when the process exits.

## Workflows, runs and outcomes

Group the calls that make up one piece of work, so Lancelot can show cost per successful outcome, retries included:

```python
with lc.run(customer_id=user.id, workflow="invoice_extraction", agent_id="extractor") as run:
    draft = openai.chat.completions.create(model="gpt-5-mini", messages=messages)
    if not valid(draft):
        run.retry()  # later calls count as attempt 2
        draft = openai.chat.completions.create(model="gpt-5", messages=messages)
```

`async with lc.run(...)` works the same in async code, and concurrent runs never share tags. The run ends as `completed` when the block finishes (it ran; nobody has confirmed the result) and `failure` when it raises (the exception propagates unchanged). Only confirmed results count toward cost per successful outcome. Confirm one with `run.outcome("success", confirmed_by="code")`, or later with `lc.outcome(run_id, "success", confirmed_by="customer")`. Outcomes are `completed`, `success`, `failure`, `corrected` or `abandoned`; `confirmed_by` is `code`, `human`, `customer` or `evaluator`.

## Costs that aren't LLM tokens

Voice minutes, characters, images, video, search, paid APIs:

```python
lc.track_cost("elevenlabs", "eleven_v3", "characters", 1840, cost_usd=0.0552, customer_id=user.id)
```

Send `cost_usd` when you know it. Without it, Lancelot prices the unit with your workspace's rate (Settings → Prices, or `PUT /api/v1/prices`); a unit with no price shows as unknown, never as free.

## Internal tools and agents

A customer is optional. Attribute internal spend to whoever carries it, and agents to their own identity:

```python
openai = lc.wrap_openai(
    OpenAI(),
    owner={"type": "department", "id": "legal"},  # employee, team, department, project, cost_center, application, organization
    agent_id="contract-reviewer",
)
```

Since 0.3.0 every wrapped call is reported, even with no customer, agent or owner: those count as your organization's own spend, so the total matches your provider bill. That includes the requests inside `parse()`, tool runners, `with_raw_response` and copies from `with_options()`. [What isn't recorded](https://docs.lancelot.watch/python#what-isnt-recorded) lists the exceptions.

## Letting Lancelot act

When Lancelot (or you, from the dashboard) throttles, pauses or switches a customer to a cheaper model, the SDK applies it before each wrapped call:

```python
lc = lancelot(enable_flags=True)  # polls every 60s, fails open
```

- **Throttle:** the customer gets a set number of AI calls a minute. Calls beyond that raise `LancelotBlockedError` with `reason == "throttled"`, so you can show your own message.
- **Pause:** every call for that customer raises `LancelotBlockedError` with `reason == "paused"`.
- **Cheaper model:** if you approved a swap (for example `claude-sonnet-5-5` to `claude-haiku-5-5`), requests for that customer on the expensive model are sent with the cheaper one instead. Nothing else changes.

```python
from lancelotwatch import LancelotBlockedError

try:
    reply = openai.chat.completions.create(model="gpt-5", messages=messages)
except LancelotBlockedError as e:
    return "You've hit your plan's limit for now."  # e.customer_id, e.reason
```

If Lancelot is unreachable, everything is allowed: an outage on our side never blocks your product. Without `enable_flags`, Lancelot can only suggest these fixes.

Or check yourself: `lc.get_flags(customer_id)` returns `CustomerFlags(throttled, paused, throttle_cpm, downgrade, max_output_tokens)`, and `lc.model_for(customer_id, model)` returns the model to call.

## Emergency stop and budgets

With `enable_flags`, the SDK also guards your AI bill locally, inside your app, with no network request on the hot path:

- **Emergency stop:** a customer who suddenly makes too many calls (default 600 a minute) or spends too fast (default $50 in 5 minutes) is stopped for a cooldown (default 5 minutes). Calls raise `LancelotBlockedError` with `reason == "runaway"`. Lancelot is told at once.
- **Budgets:** a customer with an hourly or daily budget is held once they reach it, with `reason == "budget"`, until the period resets.

Set the limits in Lancelot under **Agent → Settings → Emergency stop**. To override them in one process, or turn the stop off:

```python
lc = lancelot(enable_flags=True, breaker={"max_calls_per_minute": 2000})
quiet = Lancelot(enable_flags=True, breaker=False)
```

Counts are kept per process, so with many workers the limits are approximate. Lancelot's own detectors catch what one process can't see. Forked workers (gunicorn, multiprocessing) start fresh.

## Spending authorization (pilot)

`Lancelot(authorization="shadow")` checks each Anthropic Messages, OpenAI Chat Completions, OpenAI Responses and Gemini call against your Lancelot budgets in the background and blocks nothing. `"enforce"` asks first and runs a call only when every budget has room; a refusal raises `LancelotBlockedError` with `reason` starting with `authorization_`. Details: https://docs.lancelot.watch/spending-authorization

## Customer IDs

Use the same ID you store in Stripe customer `metadata.customer_id` (or `metadata.user_id`), or the customer's email. That is how we join your model cost to their revenue.

## Options

`Lancelot(api_key=None, *, base_url=None, flush_interval=2.0, max_batch_size=100, max_queue_size=10_000, enable_flags=False, flags_interval=60.0, on_error=None, disabled=False, breaker=None, authorization="off", authorization_timeout=1.5)`

Delivery problems go to `on_error` (default: a `logging` warning at most once a minute, logger `lancelotwatch`). `disabled=True` turns off all network activity, for tests.
