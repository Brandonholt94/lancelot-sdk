# Templates

Two workflows for n8n's template library. Each JSON is an n8n export: import it with **Workflows → Import from File**. They hold no credentials, IDs or pinned data. `build.mjs` writes them: edit it, then run `node templates/build.mjs`.

Both need the `n8n-nodes-lancelot` community node (tested with 0.1.0 on n8n 2.50).

## Track AI cost per customer for OpenAI calls with Lancelot

File: `track-ai-cost-per-customer-openai.json`

**Description**

See what each customer costs you in OpenAI calls, next to what they pay.

A webhook takes a request with a `customer_id` and a `message`. The Lancelot node starts a run, OpenAI drafts a reply, and the Lancelot node records the call with its model, tokens and customer. Lancelot prices the tokens and adds the cost to that customer. The run finishes as `completed`, or as `failure` if OpenAI errors, so Lancelot can show cost per successful outcome. The webhook answers with the reply.

**Who it's for:** teams that sell an AI feature and want AI cost per customer, per feature and per outcome.

**Setup**
1. Install the `n8n-nodes-lancelot` community node.
2. Create a Lancelot API key (Settings → Integrations → API keys). An ingest key is enough.
3. Add a Lancelot credential and an OpenAI credential.
4. Send `{"customer_id": "cus_123", "message": "Where is my order?"}` to the webhook.

**Nodes:** Webhook, Lancelot (Start run, Record AI call, Finish run), OpenAI, Respond to Webhook.

**Categories:** AI, Finance, Engineering.

## Alert in Slack when a customer's AI cost passes their plan

File: `alert-when-customer-ai-cost-passes-plan.json`

**Description**

Get a Slack message when a customer's AI cost this month goes over what they pay for the month, with the fix Lancelot has in force.

Lancelot sends a signed webhook for every finding. The Lancelot node verifies the signature, so forged requests get a 401 and go no further. An IF keeps `underwater` findings where cost is over the monthly price. The Lancelot node reads that customer's flags (paused, throttled, moved to a cheaper model, answers capped), and Slack gets the customer, cost so far, plan price, loss so far and a link to the finding.

**Who it's for:** founders and finance teams who want to hear about unprofitable AI customers the day it happens.

**Setup**
1. Install the `n8n-nodes-lancelot` community node.
2. In Lancelot, add a Signed webhook with this workflow's production URL (Settings → Notifications; Scale plan and up).
3. Add a Lancelot credential with your API key and the webhook's `whsec_` signing secret.
4. Add a Slack credential and pick a channel in **Post alert**.

**Nodes:** Webhook, Lancelot (Verify webhook, Get flags), IF, Slack, Respond to Webhook.

**Categories:** AI, Finance, Communication.

## How they were tested

On n8n 2.50 with the node installed from its packed tarball, against a local stand-in for the Lancelot API that validates each request with Lancelot's own schemas:

- Template 1 over real HTTP: a reply came back with 200, the call and a `completed` outcome were recorded. When the model call failed, the webhook answered 502 and the run was recorded as `failure`. The OpenAI credential pointed at the stand-in, so no request reached OpenAI.
- Template 2 over real HTTP: a correctly signed webhook got 200 and built the Slack message. A forged signature and a missing signature got 401. Slack itself was not called.
