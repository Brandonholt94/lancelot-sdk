import { randomUUID } from 'crypto';
import type {
	IDataObject,
	IExecuteFunctions,
	INodeExecutionData,
	INodeType,
	INodeTypeDescription,
} from 'n8n-workflow';
import { NodeApiError, NodeConnectionTypes, NodeOperationError } from 'n8n-workflow';

import { aiCallFields, aiCallOperations } from './descriptions/AiCallDescription';
import { costFields, costOperations } from './descriptions/CostDescription';
import { customerFields, customerOperations } from './descriptions/CustomerDescription';
import { runFields, runOperations } from './descriptions/RunDescription';
import { webhookFields, webhookOperations } from './descriptions/WebhookDescription';
import {
	attributionFrom,
	compact,
	lancelotApiRequest,
	MAX_BATCH,
	toIso,
	toMinorUnits,
	verifyLancelotSignature,
} from './GenericFunctions';

/** One row for a batched endpoint, or the error that stopped its item from being built. */
type Pending = { index: number; row?: IDataObject; error?: Error };

export class Lancelot implements INodeType {
	description: INodeTypeDescription = {
		displayName: 'Lancelot',
		name: 'lancelot',
		icon: { light: 'file:../../icons/lancelot.svg', dark: 'file:../../icons/lancelot.dark.svg' },
		group: ['output'],
		version: 1,
		subtitle: '={{$parameter["operation"] + ": " + $parameter["resource"]}}',
		description: 'Track AI cost, customer revenue and outcomes in Lancelot',
		defaults: {
			name: 'Lancelot',
		},
		usableAsTool: true,
		inputs: [NodeConnectionTypes.Main],
		outputs: [NodeConnectionTypes.Main],
		credentials: [
			{
				name: 'lancelotApi',
				required: true,
			},
		],
		properties: [
			{
				displayName: 'Resource',
				name: 'resource',
				type: 'options',
				noDataExpression: true,
				options: [
					{ name: 'AI Call', value: 'aiCall' },
					{ name: 'Cost', value: 'cost' },
					{ name: 'Customer', value: 'customer' },
					{ name: 'Run', value: 'run' },
					{ name: 'Webhook', value: 'webhook' },
				],
				default: 'aiCall',
			},
			...aiCallOperations,
			...aiCallFields,
			...costOperations,
			...costFields,
			...runOperations,
			...runFields,
			...customerOperations,
			...customerFields,
			...webhookOperations,
			...webhookFields,
		],
	};

	async execute(this: IExecuteFunctions): Promise<INodeExecutionData[][]> {
		const items = this.getInputData();
		const resource = this.getNodeParameter('resource', 0) as string;
		const operation = this.getNodeParameter('operation', 0) as string;

		// Usage and outcomes go in batches of up to 500, the way Lancelot takes them.
		if ((resource === 'aiCall' || resource === 'cost') && operation === 'record') {
			return [
				await sendBatched.call(this, items.length, '/api/v1/events', 'events', (i) =>
					buildEvent.call(this, resource, i),
				),
			];
		}
		if (resource === 'run' && operation === 'finish') {
			return [
				await sendBatched.call(this, items.length, '/api/v1/outcomes', 'outcomes', (i) =>
					buildOutcome.call(this, i),
				),
			];
		}

		const returnData: INodeExecutionData[] = [];
		for (let i = 0; i < items.length; i++) {
			try {
				if (resource === 'run' && operation === 'start') {
					const options = this.getNodeParameter('options', i, {}) as IDataObject;
					returnData.push({
						json: compact({
							run_id: (options.runId as string) || `run_${randomUUID()}`,
							workflow: this.getNodeParameter('workflow', i) as string,
							customer_id: this.getNodeParameter('customerId', i, '') as string,
							agent_id: options.agentId,
							started_at: new Date().toISOString(),
						}),
						pairedItem: { item: i },
					});
				} else if (resource === 'customer' && operation === 'getFlags') {
					const customerId = this.getNodeParameter('customerId', i) as string;
					const flags = await lancelotApiRequest.call(this, 'GET', '/api/v1/flags', undefined, {
						customer_id: customerId,
					});
					returnData.push({ json: flags, pairedItem: { item: i } });
				} else if (resource === 'customer' && operation === 'getAll') {
					const returnAll = this.getNodeParameter('returnAll', i) as boolean;
					const response = await lancelotApiRequest.call(this, 'GET', '/api/v1/flags');
					let flags = (response.flags ?? []) as IDataObject[];
					if (!returnAll) flags = flags.slice(0, this.getNodeParameter('limit', i) as number);
					for (const flag of flags) returnData.push({ json: flag, pairedItem: { item: i } });
				} else if (resource === 'customer' && operation === 'setPlan') {
					returnData.push({ json: await setPlan.call(this, i), pairedItem: { item: i } });
				} else if (resource === 'webhook' && operation === 'verify') {
					returnData.push({ json: await verifyWebhook.call(this, i), pairedItem: { item: i } });
				} else {
					throw new NodeOperationError(
						this.getNode(),
						`Unknown operation: ${resource} ${operation}`,
						{
							itemIndex: i,
						},
					);
				}
			} catch (error) {
				if (this.continueOnFail()) {
					returnData.push({ json: { error: (error as Error).message }, pairedItem: { item: i } });
					continue;
				}
				throw asNodeError.call(this, error, i);
			}
		}
		return [returnData];
	}
}

/**
 * Builds a row per item, sends the rows in chunks, and returns one output item per input item,
 * in order. An item that could not be built, or whose chunk failed, becomes an error item
 * when Continue On Fail is on, and stops the node otherwise.
 */
async function sendBatched(
	this: IExecuteFunctions,
	count: number,
	path: string,
	key: 'events' | 'outcomes',
	build: (index: number) => IDataObject,
): Promise<INodeExecutionData[]> {
	const pending: Pending[] = [];
	for (let i = 0; i < count; i++) {
		try {
			pending.push({ index: i, row: build(i) });
		} catch (error) {
			const failure = asNodeError.call(this, error, i);
			if (!this.continueOnFail()) throw failure;
			pending.push({ index: i, error: failure });
		}
	}

	const results = new Map<number, IDataObject>();
	const ready = pending.filter((p) => p.row);
	for (let start = 0; start < ready.length; start += MAX_BATCH) {
		const chunk = ready.slice(start, start + MAX_BATCH);
		try {
			const response = await lancelotApiRequest.call(this, 'POST', path, {
				[key]: chunk.map((p) => p.row as IDataObject),
			});
			const extra: IDataObject = {
				unpriced_models: response.unpriced_models ?? [],
				unknown_cost: response.unknown_cost ?? [],
			};
			for (const p of chunk) {
				results.set(p.index, {
					accepted: true,
					...(p.row as IDataObject),
					...(key === 'events' ? extra : {}),
				});
			}
		} catch (error) {
			const failure = asNodeError.call(this, error, chunk[0].index);
			if (!this.continueOnFail()) throw failure;
			for (const p of chunk) p.error = failure;
		}
	}

	return pending.map((p) => ({
		json: p.error ? { error: p.error.message } : (results.get(p.index) as IDataObject),
		pairedItem: { item: p.index },
	}));
}

/** Keeps n8n's own errors as they are, with the item index, and wraps anything else. */
function asNodeError(
	this: IExecuteFunctions,
	error: unknown,
	itemIndex: number,
): NodeApiError | NodeOperationError {
	if (error instanceof NodeApiError || error instanceof NodeOperationError) {
		error.context = { ...(error.context ?? {}), itemIndex };
		return error;
	}
	return new NodeOperationError(this.getNode(), error as Error, { itemIndex });
}

function idempotencyDefault(this: IExecuteFunctions, index: number): string | undefined {
	const executionId = this.getExecutionId();
	if (!executionId) return undefined;
	return `n8n:${executionId}:${this.getNode().id}:${index}`;
}

function buildEvent(this: IExecuteFunctions, resource: string, index: number): IDataObject {
	const fields = this.getNodeParameter('additionalFields', index, {}) as IDataObject;
	const provider = (this.getNodeParameter('provider', index) as string).trim().toLowerCase();
	const model = (this.getNodeParameter('model', index) as string).trim();
	if (!provider)
		throw new NodeOperationError(this.getNode(), 'Provider is empty', { itemIndex: index });
	if (!model) throw new NodeOperationError(this.getNode(), 'Model is empty', { itemIndex: index });
	if (fields.ownerType !== undefined && !fields.ownerId) {
		throw new NodeOperationError(this.getNode(), 'Owner Type needs an Owner ID', {
			itemIndex: index,
		});
	}

	const event: IDataObject = {
		customer_id: (this.getNodeParameter('customerId', index, '') as string).trim(),
		provider,
		model,
		...attributionFrom(fields),
	};
	if (!event.idempotency_key) event.idempotency_key = idempotencyDefault.call(this, index);

	if (resource === 'aiCall') {
		event.input_tokens = Math.round(Number(this.getNodeParameter('inputTokens', index, 0)) || 0);
		event.output_tokens = Math.round(Number(this.getNodeParameter('outputTokens', index, 0)) || 0);
		for (const [param, wire] of [
			['cachedInputTokens', 'cached_input_tokens'],
			['cacheWriteInputTokens', 'cache_write_input_tokens'],
			['cacheWrite1hInputTokens', 'cache_write_1h_input_tokens'],
		]) {
			if (fields[param] !== undefined) event[wire] = Math.round(Number(fields[param]) || 0);
		}
	} else {
		const unit = (this.getNodeParameter('unit', index) as string).trim().toLowerCase();
		if (!/^[a-z][a-z0-9_]{1,31}$/.test(unit)) {
			throw new NodeOperationError(
				this.getNode(),
				'Unit must be a short lowercase name such as minutes, characters or images',
				{ itemIndex: index },
			);
		}
		event.unit = unit;
		event.quantity = Number(this.getNodeParameter('quantity', index));
	}
	if (fields.costUsd !== undefined) event.cost_usd = Number(fields.costUsd);
	return compact(event);
}

function buildOutcome(this: IExecuteFunctions, index: number): IDataObject {
	const fields = this.getNodeParameter('additionalFields', index, {}) as IDataObject;
	const outcome = this.getNodeParameter('outcome', index) as string;
	const runId = (this.getNodeParameter('runId', index) as string).trim();
	if (!runId) throw new NodeOperationError(this.getNode(), 'Run ID is empty', { itemIndex: index });
	return compact({
		run_id: runId,
		outcome,
		confirmed_by:
			outcome === 'completed' ? undefined : this.getNodeParameter('confirmedBy', index, undefined),
		customer_id: fields.customerId,
		workflow: fields.workflow,
		agent_id: fields.agentId,
		label: fields.label,
		units_delivered: fields.unitsDelivered,
		human_review_seconds:
			fields.humanReviewSeconds === undefined
				? undefined
				: Math.round(Number(fields.humanReviewSeconds)),
		human_review_cost_usd: fields.humanReviewCostUsd,
		completed_at: toIso(fields.completedAt),
	});
}

async function setPlan(this: IExecuteFunctions, index: number): Promise<IDataObject> {
	const fields = this.getNodeParameter('additionalFields', index, {}) as IDataObject;
	const currency = (this.getNodeParameter('currency', index) as string).trim().toLowerCase();
	if (!/^[a-z]{3}$/.test(currency)) {
		throw new NodeOperationError(this.getNode(), 'Currency must be a 3-letter code such as usd', {
			itemIndex: index,
		});
	}
	const plan = compact({
		customer_id: (this.getNodeParameter('customerId', index) as string).trim(),
		plan_id: fields.planId,
		plan_name: this.getNodeParameter('planName', index) as string,
		status: this.getNodeParameter('status', index) as string,
		currency,
		amount_minor: toMinorUnits(Number(this.getNodeParameter('amount', index)), currency),
		interval: this.getNodeParameter('interval', index) as string,
		interval_count: fields.intervalCount,
	});
	const response = await lancelotApiRequest.call(this, 'PUT', '/api/v1/revenue/plans', {
		source: (fields.source as string) || 'n8n',
		plans: [plan],
	});
	const result = ((response.results ?? []) as IDataObject[])[0] ?? {};
	if (result.status === 'rejected') {
		throw new NodeOperationError(
			this.getNode(),
			`Lancelot rejected the plan: ${((result.errors ?? []) as string[]).join('; ')}`,
			{ itemIndex: index },
		);
	}
	return { ...plan, result: result.status ?? 'unchanged' };
}

async function verifyWebhook(this: IExecuteFunctions, index: number): Promise<IDataObject> {
	const credentials = await this.getCredentials('lancelotApi');
	const secret = String(credentials.webhookSecret ?? '');
	if (!secret) {
		throw new NodeOperationError(
			this.getNode(),
			'Add the webhook signing secret to the Lancelot credential first',
			{ itemIndex: index },
		);
	}
	const signature = String(this.getNodeParameter('signature', index, '') ?? '');
	const body = String(this.getNodeParameter('body', index, '') ?? '');
	if (!signature) {
		throw new NodeOperationError(this.getNode(), 'The request has no Lancelot-Signature header', {
			itemIndex: index,
		});
	}
	const check = verifyLancelotSignature(secret, body, signature, Math.floor(Date.now() / 1000));
	if (!check.ok) throw new NodeOperationError(this.getNode(), check.reason, { itemIndex: index });
	try {
		return JSON.parse(body) as IDataObject;
	} catch {
		throw new NodeOperationError(this.getNode(), 'The body is not JSON', { itemIndex: index });
	}
}
