# Lancelot SDKs

Open-source SDKs and integrations for [Lancelot](https://lancelot.watch). Lancelot shows what each customer, agent and workflow costs you in AI, next to what they pay. Then it acts: it can throttle, cap or switch models within limits you set, with Undo.

The SDKs never read prompt or completion content. They send model, tokens, cost and the tags you add.

| Folder | Package | Install |
|---|---|---|
| [`node`](node) | [`@lancelotwatch/node`](https://www.npmjs.com/package/@lancelotwatch/node) | `npm i @lancelotwatch/node` |
| [`python`](python) | [`lancelotwatch`](https://pypi.org/project/lancelotwatch/) | `pip install lancelotwatch` |
| [`n8n`](n8n) | `n8n-nodes-lancelot` | Install from n8n's community nodes |

## Works with

- **OpenAI, Anthropic and Google Gen AI clients:** wrap the client. See [Node](https://docs.lancelot.watch/node) and [Python](https://docs.lancelot.watch/python).
- **Vercel AI SDK:** `lc.wrapModel(model, { customerId })`. See the [guide](https://docs.lancelot.watch/vercel-ai-sdk) and [example](examples/vercel-ai-sdk).
- **OpenAI Agents SDK:** `LancelotTracingProcessor` turns each trace into a run with its cost and outcome. See the [guide](https://docs.lancelot.watch/openai-agents) and [example](examples/openai-agents).
- **LiteLLM:** its built-in OpenTelemetry callback, no code change. See the [guide](https://docs.lancelot.watch/litellm) and [example](examples/litellm).
- **OpenRouter:** Broadcast to Lancelot's OpenTelemetry endpoint. See the [guide](https://docs.lancelot.watch/openrouter).
- **n8n:** record AI calls, costs and runs from any workflow. See the [guide](https://docs.lancelot.watch/n8n).

## Quick start (Node)

```ts
import OpenAI from "openai";
import { lancelot } from "@lancelotwatch/node";

const lc = lancelot(); // reads LANCELOT_API_KEY

// Bind the client to the customer you are serving.
const openai = lc.wrapOpenAI(new OpenAI(), { customerId: user.id, feature: "chat" });
await openai.chat.completions.create({ model: "gpt-5-mini", messages });
```

Get a key in Lancelot under **Settings → Integrations → API keys**.

## Issues and security

Open an [issue](https://github.com/Brandonholt94/lancelot-sdk/issues) for bugs and requests. Report security problems to support@lancelot.watch, not in an issue.

## License

MIT
