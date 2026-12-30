// Builds the template workflows as n8n exports them. Run: node templates/build.mjs
// No credentials, IDs of anyone's account or pinned data go in these files.
import { writeFileSync } from 'node:fs';

const L = 'n8n-nodes-lancelot.lancelot';
const sticky = (id, content, [x, y], [width, height], color) => ({
	id, name: id, type: 'n8n-nodes-base.stickyNote', typeVersion: 1, position: [x, y],
	parameters: { content, width, height, ...(color ? { color } : {}) },
});
const node = (id, name, type, typeVersion, position, parameters, extra = {}) => ({ id, name, type, typeVersion, position, parameters, ...extra });
const link = (to, index = 0) => ({ node: to, type: 'main', index });

// 1. Track AI cost per customer for an OpenAI call
{
	const overview = `## Track AI cost per customer for OpenAI calls

Every OpenAI call in this workflow is recorded in Lancelot with the customer it served, so you can see what each customer costs you in AI, next to what they pay.

### How it works
1. A webhook receives a request with a \`customer_id\` and a \`message\`.
2. **Start run** makes a run ID that ties the work together.
3. OpenAI drafts a reply. Simplify Output is off, so the token counts come through.
4. **Record AI call** sends the model, tokens and customer to Lancelot. Lancelot prices the tokens.
5. **Finish run** records the outcome: \`completed\` when the reply was drafted, \`failure\` when OpenAI errored. Lancelot shows cost per successful outcome per workflow.
6. The webhook answers with the reply.

### Setup
1. Install the **n8n-nodes-lancelot** community node (tested with 0.1.0).
2. Create a Lancelot API key (Settings → Integrations → API keys). An ingest key is enough.
3. Add a Lancelot credential and an OpenAI credential.
4. Send a test request: \`{"customer_id": "cus_123", "message": "Where is my order?"}\`.

### Customization
Use the same customer ID your billing system stores (Stripe \`metadata.customer_id\` or the customer ID). Put **Record AI call** after any other model node the same way.`;
	const nodes = [
		sticky('Overview', overview, [-520, -200], [460, 760]),
		sticky('Section: start', '## 1. Receive the request\nThe customer ID comes in with each request. Start run makes the run ID.', [0, -100], [440, 300], 7),
		sticky('Section: model', '## 2. Call the model and record it\nThe OpenAI node keeps its raw output, so tokens and the model name can be sent to Lancelot.', [480, -100], [440, 300], 7),
		sticky('Section: outcome', '## 3. Record the outcome and answer\nA failed OpenAI call still finishes the run, as a failure, so retries and errors count in cost per outcome.', [960, -100], [660, 540], 7),
		node('a1b2c3d4-0001-4000-8000-000000000001', 'Incoming request', 'n8n-nodes-base.webhook', 2.1, [60, 40], {
			httpMethod: 'POST', path: 'support-reply', responseMode: 'responseNode', options: {},
		}, { webhookId: 'a1b2c3d4-1111-4000-8000-000000000001' }),
		node('a1b2c3d4-0002-4000-8000-000000000002', 'Start run', L, 1, [280, 40], {
			resource: 'run', operation: 'start', workflow: 'support_reply', customerId: '={{ $json.body.customer_id }}', options: {},
		}),
		node('a1b2c3d4-0003-4000-8000-000000000003', 'Draft reply', '@n8n/n8n-nodes-langchain.openAi', 2.3, [540, 40], {
			resource: 'text', operation: 'response',
			modelId: { __rl: true, value: 'gpt-5-mini', mode: 'list', cachedResultName: 'GPT-5-MINI' },
			responses: { values: [
				{ role: 'system', content: 'You are a helpful support agent. Answer in three sentences or fewer.' },
				{ content: "={{ $('Incoming request').item.json.body.message }}" },
			] },
			simplify: false, options: {},
		}, { onError: 'continueErrorOutput' }),
		node('a1b2c3d4-0004-4000-8000-000000000004', 'Record AI call', L, 1, [760, 20], {
			resource: 'aiCall', operation: 'record', provider: 'openai', model: '={{ $json.model }}',
			customerId: "={{ $('Start run').item.json.customer_id }}",
			inputTokens: '={{ $json.usage.input_tokens }}', outputTokens: '={{ $json.usage.output_tokens }}',
			additionalFields: {
				cachedInputTokens: '={{ $json.usage.input_tokens_details?.cached_tokens ?? 0 }}',
				feature: 'support_reply', runId: "={{ $('Start run').item.json.run_id }}", workflow: 'support_reply',
			},
		}),
		node('a1b2c3d4-0005-4000-8000-000000000005', 'Finish run', L, 1, [1020, 20], {
			resource: 'run', operation: 'finish', runId: "={{ $('Start run').item.json.run_id }}", outcome: 'completed',
			additionalFields: { customerId: "={{ $('Start run').item.json.customer_id }}", workflow: 'support_reply' },
		}),
		node('a1b2c3d4-0006-4000-8000-000000000006', 'Send reply', 'n8n-nodes-base.respondToWebhook', 1.4, [1260, 20], {
			respondWith: 'json',
			responseBody: "={{ { reply: $('Draft reply').item.json.output.filter(o => o.type === 'message').flatMap(o => o.content).map(c => c.text).join('\\n'), run_id: $('Start run').item.json.run_id } }}",
			options: {},
		}),
		node('a1b2c3d4-0007-4000-8000-000000000007', 'Finish run as failure', L, 1, [1020, 240], {
			resource: 'run', operation: 'finish', runId: "={{ $('Start run').item.json.run_id }}", outcome: 'failure', confirmedBy: 'code',
			additionalFields: { label: 'openai_error', customerId: "={{ $('Start run').item.json.customer_id }}", workflow: 'support_reply' },
		}),
		node('a1b2c3d4-0008-4000-8000-000000000008', 'Send error', 'n8n-nodes-base.respondToWebhook', 1.4, [1260, 240], {
			respondWith: 'json', responseBody: '={{ { error: "The reply could not be drafted. Try again." } }}', options: { responseCode: 502 },
		}),
	];
	const connections = {
		'Incoming request': { main: [[link('Start run')]] },
		'Start run': { main: [[link('Draft reply')]] },
		'Draft reply': { main: [[link('Record AI call')], [link('Finish run as failure')]] },
		'Record AI call': { main: [[link('Finish run')]] },
		'Finish run': { main: [[link('Send reply')]] },
		'Finish run as failure': { main: [[link('Send error')]] },
	};
	write('track-ai-cost-per-customer-openai.json', 'Track AI cost per customer for OpenAI calls with Lancelot', nodes, connections);
}

// 2. Alert in Slack when a customer's AI cost passes what they pay
{
	const overview = `## Alert in Slack when a customer's AI cost passes their plan

Lancelot compares each customer's AI cost with what they pay. When a customer's AI cost this month goes over their whole monthly price, this workflow posts it in Slack, with any fix Lancelot has in force for them.

### How it works
1. Lancelot sends a signed webhook for every finding and fix.
2. **Verify webhook** checks the signature with your signing secret, so a forged request goes no further.
3. The IF keeps \`underwater\` findings where cost is over the month's price.
4. **Get flags** reads the fixes in force for that customer: paused, throttled, a cheaper model or an answer cap.
5. Slack gets the customer, the cost so far, the plan price and a link to the finding.

### Setup
1. Install the **n8n-nodes-lancelot** community node (tested with 0.1.0).
2. Copy this workflow's production webhook URL. In Lancelot, add a **Signed webhook** with it (Settings → Notifications; Scale plan and up).
3. Add a Lancelot credential with your API key and the webhook's \`whsec_\` signing secret.
4. Add a Slack credential and pick the channel in **Post alert**.

### Customization
Remove the \`over_month_price\` condition to hear about every loss so far, or send \`action.proposed\` events to a channel for approvals.`;
	const nodes = [
		sticky('Overview', overview, [-560, -200], [500, 780]),
		sticky('Section: verify', '## 1. Receive and verify\nOnly requests signed with your Lancelot secret pass. Anything else gets a 401.', [0, -100], [460, 520], 7),
		sticky('Section: filter', '## 2. Keep the customers over their plan\nUnderwater findings carry cost so far, revenue so far and the whole month\'s price.', [500, -100], [260, 520], 7),
		sticky('Section: alert', '## 3. Look up the fix and post\nGet flags shows what Lancelot already did for this customer.', [800, -100], [480, 520], 7),
		node('b1b2c3d4-0001-4000-8000-000000000001', 'Lancelot webhook', 'n8n-nodes-base.webhook', 2.1, [60, 40], {
			httpMethod: 'POST', path: 'lancelot-alerts', responseMode: 'responseNode', options: {},
		}, { webhookId: 'b1b2c3d4-1111-4000-8000-000000000001' }),
		node('b1b2c3d4-0002-4000-8000-000000000002', 'Verify webhook', L, 1, [280, 40], {
			resource: 'webhook', operation: 'verify',
			signature: '={{ $json.headers["lancelot-signature"] }}', body: '={{ JSON.stringify($json.body) }}',
		}, { onError: 'continueErrorOutput' }),
		node('b1b2c3d4-0003-4000-8000-000000000003', 'Accept', 'n8n-nodes-base.respondToWebhook', 1.4, [280, 260], {
			respondWith: 'noData', options: {},
		}),
		node('b1b2c3d4-0004-4000-8000-000000000004', 'Reject', 'n8n-nodes-base.respondToWebhook', 1.4, [500, 260], {
			respondWith: 'noData', options: { responseCode: 401 },
		}),
		node('b1b2c3d4-0005-4000-8000-000000000005', 'Cost over plan?', 'n8n-nodes-base.if', 2.2, [560, 40], {
			conditions: {
				options: { caseSensitive: true, leftValue: '', typeValidation: 'loose', version: 2 },
				conditions: [
					{ id: 'c1', leftValue: '={{ $json.finding?.kind }}', rightValue: 'underwater', operator: { type: 'string', operation: 'equals' } },
					{ id: 'c2', leftValue: '={{ $json.finding?.numbers?.over_month_price }}', rightValue: '', operator: { type: 'boolean', operation: 'true', singleValue: true } },
				],
				combinator: 'and',
			},
			looseTypeValidation: true, options: {},
		}),
		node('b1b2c3d4-0006-4000-8000-000000000006', 'Get flags', L, 1, [860, 20], {
			resource: 'customer', operation: 'getFlags', customerId: '={{ $json.finding.customer_external_id }}',
		}),
		node('b1b2c3d4-0007-4000-8000-000000000007', 'Post alert', 'n8n-nodes-base.slack', 2.3, [1080, 20], {
			select: 'channel', channelId: { __rl: true, value: '', mode: 'list' },
			text: `={{ (() => {
  const f = $('Cost over plan?').item.json;
  const n = f.finding.numbers;
  const usd = (micros) => '$' + (micros / 1e6).toFixed(2);
  const flags = $json;
  const fixes = [flags.paused && 'paused', flags.throttle_cpm && ('throttled to ' + flags.throttle_cpm + ' calls a minute'), flags.downgrade && ('moved from ' + flags.downgrade.from_model + ' to ' + flags.downgrade.to_model), flags.max_output_tokens && ('answers capped at ' + flags.max_output_tokens + ' tokens')].filter(Boolean);
  return ':rotating_light: *' + f.finding.customer_external_id + '* has cost ' + usd(n.cost_micros) + ' in AI this month, over their ' + usd(n.revenue_micros) + ' plan.\\n'
    + 'Loss so far: ' + usd(n.loss_so_far_micros) + '\\n'
    + 'Fixes in force: ' + (fixes.length ? fixes.join(', ') : 'none yet') + '\\n'
    + (f.message?.url ? '<' + f.message.url + '|Open in Lancelot>' : '');
})() }}`,
			otherOptions: { includeLinkToWorkflow: false },
		}),
	];
	const connections = {
		'Lancelot webhook': { main: [[link('Verify webhook')]] },
		'Verify webhook': { main: [[link('Accept'), link('Cost over plan?')], [link('Reject')]] },
		'Cost over plan?': { main: [[link('Get flags')], []] },
		'Get flags': { main: [[link('Post alert')]] },
	};
	write('alert-when-customer-ai-cost-passes-plan.json', "Alert in Slack when a customer's AI cost passes their plan", nodes, connections);
}

function write(file, name, nodes, connections) {
	const workflow = { name, nodes, connections, pinData: {}, settings: { executionOrder: 'v1' }, meta: { templateCredsSetupCompleted: false } };
	writeFileSync(new URL(file, import.meta.url), JSON.stringify(workflow, null, 2) + '\n');
	console.log('wrote', file);
}
