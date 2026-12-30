import type { INodeProperties } from 'n8n-workflow';

/** Fields every recorded call or cost can carry, after the required ones. */
export const attributionOptions: INodeProperties[] = [
	{
		displayName: 'Agent ID',
		name: 'agentId',
		type: 'string',
		default: '',
		description: 'The AI agent that made the call, up to 100 characters',
	},
	{
		displayName: 'Attempt',
		name: 'attempt',
		type: 'number',
		typeOptions: { minValue: 1, maxValue: 1000 },
		default: 1,
		description: 'Attempt number within the run. 2 and up count as retries.',
	},
	{
		displayName: 'Billed By Cloud',
		name: 'billedBy',
		type: 'options',
		options: [
			{ name: 'AWS', value: 'aws' },
			{ name: 'Azure', value: 'azure' },
			{ name: 'Google Cloud', value: 'gcp' },
		],
		default: 'aws',
		description:
			"The cloud whose bill has this call. Leave it out when the model's maker bills you.",
	},
	{
		displayName: 'Feature',
		name: 'feature',
		type: 'string',
		default: '',
		description:
			'The product feature this served, up to 100 characters. Shows up as cost by feature.',
	},
	{
		displayName: 'Idempotency Key',
		name: 'idempotencyKey',
		type: 'string',
		default: '',
		description:
			'A repeated key is skipped, so retries never double count. Defaults to one built from the execution, node and item.',
	},
	{
		displayName: 'Occurred At',
		name: 'occurredAt',
		type: 'dateTime',
		default: '',
		description: 'When the call happened, up to 7 days back. Defaults to now.',
	},
	{
		displayName: 'Owner ID',
		name: 'ownerId',
		type: 'string',
		default: '',
		description: 'Who carries the cost when it is internal spend. Needs Owner Type.',
	},
	{
		displayName: 'Owner Type',
		name: 'ownerType',
		type: 'options',
		options: [
			{ name: 'Application', value: 'application' },
			{ name: 'Cost Center', value: 'cost_center' },
			{ name: 'Department', value: 'department' },
			{ name: 'Employee', value: 'employee' },
			{ name: 'Organization', value: 'organization' },
			{ name: 'Project', value: 'project' },
			{ name: 'Team', value: 'team' },
		],
		default: 'team',
		description: 'What kind of owner carries the cost. Needs Owner ID.',
	},
	{
		displayName: 'Run ID',
		name: 'runId',
		type: 'string',
		default: '',
		description: 'Ties this call to a run. Use the run ID from a Start Run step.',
	},
	{
		displayName: 'Step',
		name: 'step',
		type: 'string',
		default: '',
		description: 'A step within the run, up to 100 characters',
	},
	{
		displayName: 'Tags',
		name: 'tags',
		type: 'fixedCollection',
		typeOptions: { multipleValues: true },
		default: {},
		description: 'Up to 10 short values. Keys are lowercase letters, digits and underscores.',
		options: [
			{
				displayName: 'Tag',
				name: 'tag',
				values: [
					{ displayName: 'Key', name: 'key', type: 'string', default: '' },
					{ displayName: 'Value', name: 'value', type: 'string', default: '' },
				],
			},
		],
	},
	{
		displayName: 'Workflow',
		name: 'workflow',
		type: 'string',
		default: '',
		description: 'The workflow this call belongs to, up to 100 characters',
	},
];

export const customerIdField = (resource: string, operation: string): INodeProperties => ({
	displayName: 'Customer ID',
	name: 'customerId',
	type: 'string',
	default: '',
	placeholder: 'cus_123',
	description:
		'The ID your billing system stores for this customer. Leave empty for internal spend.',
	displayOptions: { show: { resource: [resource], operation: [operation] } },
});

/** The operation's own extra fields plus the shared ones, in alphabetical order as n8n lists them. */
export function withAttribution(extra: INodeProperties[]): INodeProperties[] {
	return [...attributionOptions, ...extra].sort((a, b) =>
		a.displayName.localeCompare(b.displayName),
	);
}
