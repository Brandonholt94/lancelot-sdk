import { createHmac, timingSafeEqual } from 'crypto';
import type {
	IDataObject,
	IExecuteFunctions,
	IHttpRequestMethods,
	IHttpRequestOptions,
	JsonObject,
} from 'n8n-workflow';
import { NodeApiError } from 'n8n-workflow';

/** How many events or outcomes Lancelot takes in one request. */
export const MAX_BATCH = 500;

/** Webhook timestamps older or newer than this are refused, as Lancelot's own verifier does. */
export const WEBHOOK_TOLERANCE_SECONDS = 300;

export async function lancelotApiRequest(
	this: IExecuteFunctions,
	method: IHttpRequestMethods,
	path: string,
	body?: IDataObject,
	qs?: IDataObject,
): Promise<IDataObject> {
	const credentials = await this.getCredentials('lancelotApi');
	const baseUrl = String(credentials.baseUrl || 'https://api.lancelot.watch').replace(/\/+$/, '');
	const options: IHttpRequestOptions = {
		method,
		url: `${baseUrl}${path}`,
		json: true,
		headers: { 'User-Agent': 'n8n-nodes-lancelot' },
	};
	if (body) options.body = body;
	if (qs) options.qs = qs;
	try {
		return (await this.helpers.httpRequestWithAuthentication.call(
			this,
			'lancelotApi',
			options,
		)) as IDataObject;
	} catch (error) {
		const failure = error as JsonObject & { context?: JsonObject; httpCode?: string };
		const responseBody = lancelotErrorBody(failure);
		const message = describeApiError(responseBody);
		if (!message) throw new NodeApiError(this.getNode(), failure);
		// A fresh error from Lancelot's body: re-wrapping n8n's own error would keep its generic message.
		throw new NodeApiError(this.getNode(), responseBody, {
			message,
			description:
				typeof responseBody.error === 'string'
					? `Lancelot error: ${responseBody.error}`
					: undefined,
			httpCode: failure.httpCode ? String(failure.httpCode) : undefined,
		});
	}
}

/** Lancelot's JSON error body, wherever n8n's request helper left it. */
function lancelotErrorBody(error: JsonObject & { context?: JsonObject }): JsonObject {
	const response = (error.response ?? {}) as JsonObject;
	const candidates = [
		error.context?.data,
		response.body,
		response.data,
		(error.cause as JsonObject)?.body,
	];
	for (const candidate of candidates) {
		if (candidate && typeof candidate === 'object' && 'error' in candidate)
			return candidate as JsonObject;
	}
	return {};
}

/** Turns Lancelot's error codes into a sentence a workflow builder can act on. */
function describeApiError(body: JsonObject): string | undefined {
	const code = typeof body.error === 'string' ? body.error : undefined;
	switch (code) {
		case 'invalid_api_key':
			return 'Lancelot did not accept the API key. Check it in the credential.';
		case 'insufficient_scope':
			return `This API key can't do that. It needs a ${String(body.required)} key, and this one is ${String(body.scope)}.`;
		case 'rate_limited':
			return 'Lancelot rate limited the request. Turn on Retry On Fail in the node settings.';
		case 'invalid_events':
		case 'invalid_outcomes':
			return `Lancelot rejected the data: ${issuesText(body.issues)}`;
		case 'invalid_plans':
			return `Lancelot rejected the plan: ${String(body.message ?? issuesText((body.results as JsonObject[] | undefined)?.flatMap((r) => (r.errors as string[]) ?? [])))}`;
		case 'payload_too_large':
			return 'The request is over 1 MB. Send fewer items at a time.';
		case 'plan_limit':
			return 'This needs a paid Lancelot plan.';
		default:
			return undefined;
	}
}

function issuesText(issues: unknown): string {
	if (!Array.isArray(issues) || issues.length === 0) return 'no details';
	return issues
		.slice(0, 3)
		.map((issue) => {
			if (typeof issue === 'string') return issue;
			const i = issue as { path?: unknown[]; message?: string };
			const field = Array.isArray(i.path)
				? i.path.filter((p) => typeof p === 'string').pop()
				: undefined;
			return field ? `${field}: ${i.message}` : String(i.message);
		})
		.join('; ');
}

/** Drops empty strings, unset numbers and empty objects so optional fields are left out of the request. */
export function compact(object: IDataObject): IDataObject {
	const out: IDataObject = {};
	for (const [key, value] of Object.entries(object)) {
		if (value === undefined || value === null || value === '') continue;
		if (typeof value === 'object' && !Array.isArray(value) && Object.keys(value).length === 0)
			continue;
		out[key] = value;
	}
	return out;
}

/** ISO 8601 with an offset, as Lancelot asks for, from n8n's dateTime value. */
export function toIso(value: unknown): string | undefined {
	if (value === undefined || value === null || value === '') return undefined;
	const date = new Date(String(value));
	return Number.isNaN(date.getTime()) ? undefined : date.toISOString();
}

export function tagsFrom(value: unknown): IDataObject | undefined {
	const rows = ((value as IDataObject | undefined)?.tag ?? []) as Array<{
		key?: string;
		value?: string;
	}>;
	const tags: IDataObject = {};
	for (const row of rows) {
		const key = (row.key ?? '').trim().toLowerCase();
		if (key) tags[key] = String(row.value ?? '');
	}
	return Object.keys(tags).length ? tags : undefined;
}

/** The fields an AI call and a non-token cost share, mapped to Lancelot's wire names. */
export function attributionFrom(fields: IDataObject): IDataObject {
	const owner =
		fields.ownerType && fields.ownerId ? { type: fields.ownerType, id: fields.ownerId } : undefined;
	return compact({
		feature: fields.feature,
		agent_id: fields.agentId,
		workflow: fields.workflow,
		run_id: fields.runId,
		step: fields.step,
		attempt: fields.attempt,
		owner,
		tags: tagsFrom(fields.tags),
		billed_by: fields.billedBy,
		occurred_at: toIso(fields.occurredAt),
		idempotency_key: fields.idempotencyKey,
	});
}

/** Smallest currency unit per major unit, from the currency's standard decimals. */
export function toMinorUnits(amount: number, currency: string): number {
	let digits = 2;
	try {
		digits =
			new Intl.NumberFormat('en', {
				style: 'currency',
				currency: currency.toUpperCase(),
			}).resolvedOptions().maximumFractionDigits ?? 2;
	} catch {
		digits = 2;
	}
	return Math.round(amount * 10 ** digits);
}

/** Same check as Lancelot's own verifier: HMAC-SHA256 of "{t}.{body}" with the whole whsec_ secret, hex. */
export function verifyLancelotSignature(
	secret: string,
	body: string,
	header: string,
	nowSeconds: number,
): { ok: true } | { ok: false; reason: string } {
	const parts: Record<string, string> = {};
	for (const piece of header.split(',')) {
		const at = piece.indexOf('=');
		if (at > 0) parts[piece.slice(0, at).trim()] = piece.slice(at + 1).trim();
	}
	const t = Number(parts.t);
	if (!Number.isInteger(t) || !parts.v1)
		return { ok: false, reason: 'The signature header is malformed' };
	if (Math.abs(nowSeconds - t) > WEBHOOK_TOLERANCE_SECONDS) {
		return { ok: false, reason: 'The signature is more than 5 minutes old' };
	}
	const expected = createHmac('sha256', secret).update(`${t}.${body}`).digest('hex');
	const a = Buffer.from(expected);
	const b = Buffer.from(parts.v1);
	if (a.length !== b.length || !timingSafeEqual(a, b)) {
		return {
			ok: false,
			reason: 'The signature does not match. Check the signing secret in the credential.',
		};
	}
	return { ok: true };
}
