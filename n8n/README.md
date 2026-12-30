# n8n-nodes-lancelot

An n8n community node for [Lancelot](https://lancelot.watch). Send AI cost, customer and outcome data from your n8n workflows, and see what each customer costs you in AI next to what they pay.

[Installation](#installation) · [Credentials](#credentials) · [Operations](#operations) · [Usage](#usage) · [Compatibility](#compatibility) · [Resources](#resources)

## Installation

In n8n, go to **Settings → Community Nodes → Install**, enter `n8n-nodes-lancelot`, and confirm. See n8n's [community nodes installation guide](https://docs.n8n.io/integrations/community-nodes/installation/).

## Credentials

1. In Lancelot, go to **Settings → Integrations → API keys** and create a key.
   - An `ingest` key can record AI calls, costs and run outcomes, and read flags.
   - **Set Plan** needs a `management` key.
2. In n8n, add a **Lancelot API** credential and paste the key. n8n checks it against `GET /api/v1/check`.
3. For **Verify Webhook**, also paste the `whsec_` signing secret of a signed webhook (Lancelot: **Settings → Notifications**).

Leave **Base URL** as `https://api.lancelot.watch`.

## Operations

| Resource | Operation | What it does |
|---|---|---|
| AI Call | Record | Records one model call: provider, model, input and output tokens (or a known cost), customer, feature, agent, run. Lancelot prices the tokens. |
| Cost | Record | Records a cost that isn't tokens: voice minutes, characters, images, searches, a paid API. Send the cost, or let your Lancelot rate price it. |
| Run | Start | Makes a run ID to put on every call in one piece of work. Sends nothing. |
| Run | Finish | Records the run's outcome (`success`, `corrected`, `failure`, `abandoned` or `completed`), who confirmed it and any review time. |
| Customer | Get Flags | The fixes in force for one customer: paused, throttled, a cheaper model or an answer cap. |
| Customer | Get Many | Every customer with a fix in force. |
| Customer | Set Plan | What a customer pays, for revenue that isn't in Stripe or RevenueCat. |
| Webhook | Verify | Checks that a request to an n8n Webhook node came from Lancelot, then outputs its finding or fix. |

Record and Finish send up to 500 items per request. Each item gets an idempotency key built from the execution, node and item, so a retried node never counts a call twice. Set your own in **Additional Fields**.

The node can also be used as a tool by n8n's AI Agent.

## Usage

**Track an OpenAI call.** Turn off **Simplify Output** in the OpenAI node, then add **Lancelot → AI Call → Record** after it:

| Field | Value |
|---|---|
| Provider | `openai` |
| Model | `{{ $json.model }}` |
| Customer ID | your customer's ID, the same one your billing system stores |
| Input Tokens | `{{ $json.usage.input_tokens }}` |
| Output Tokens | `{{ $json.usage.output_tokens }}` |

**Cost per outcome.** Put **Run → Start** first, pass `{{ $('Start run').item.json.run_id }}` as **Run ID** on each call, and end with **Run → Finish**.

**Alerts.** Point a Lancelot signed webhook at an n8n Webhook node, then add **Webhook → Verify**. Its defaults read the `lancelot-signature` header and the body the Webhook node received.

Two ready-made workflows are in [`templates/`](templates/).

## Compatibility

Built with `@n8n/node-cli` 1.7 and tested on n8n 2.50. Needs no runtime dependencies.

## Resources

- [Lancelot n8n guide](https://docs.lancelot.watch/n8n)
- [Lancelot HTTP API](https://docs.lancelot.watch/http)
- [Workflows and outcomes](https://docs.lancelot.watch/workflows)
- [n8n community nodes](https://docs.n8n.io/integrations/#community-nodes)

## License

[MIT](LICENSE)
