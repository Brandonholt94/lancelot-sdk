import type { INodeProperties } from 'n8n-workflow';

const start = { resource: ['run'], operation: ['start'] };
const finish = { resource: ['run'], operation: ['finish'] };

export const runOperations: INodeProperties[] = [
	{
		displayName: 'Operation',
		name: 'operation',
		type: 'options',
		noDataExpression: true,
		displayOptions: { show: { resource: ['run'] } },
		options: [
			{
				name: 'Finish',
				value: 'finish',
				description:
					'Record how a run turned out, so Lancelot can work out cost per successful outcome',
				action: 'Finish a run',
			},
			{
				name: 'Start',
				value: 'start',
				description:
					"Make a run ID to put on each of the run's AI calls and costs. Sends nothing to Lancelot.",
				action: 'Start a run',
			},
		],
		default: 'start',
	},
];

export const runFields: INodeProperties[] = [
	// Start
	{
		displayName: 'Workflow',
		name: 'workflow',
		type: 'string',
		required: true,
		default: '',
		placeholder: 'support_reply',
		description: 'A short name for this kind of work, up to 100 characters',
		displayOptions: { show: start },
	},
	{
		displayName: 'Customer ID',
		name: 'customerId',
		type: 'string',
		default: '',
		placeholder: 'cus_123',
		description: 'The customer the run serves. Leave empty for internal work.',
		displayOptions: { show: start },
	},
	{
		displayName: 'Options',
		name: 'options',
		type: 'collection',
		placeholder: 'Add Option',
		default: {},
		displayOptions: { show: start },
		options: [
			{
				displayName: 'Agent ID',
				name: 'agentId',
				type: 'string',
				default: '',
				description: 'The AI agent doing the work',
			},
			{
				displayName: 'Run ID',
				name: 'runId',
				type: 'string',
				default: '',
				description: 'Use your own ID, such as a ticket ID. Defaults to a new random one.',
			},
		],
	},

	// Finish
	{
		displayName: 'Run ID',
		name: 'runId',
		type: 'string',
		required: true,
		default: '',
		description: 'The run ID from the Start Run step, or your own',
		displayOptions: { show: finish },
	},
	{
		displayName: 'Outcome',
		name: 'outcome',
		type: 'options',
		required: true,
		options: [
			{ name: 'Abandoned', value: 'abandoned', description: 'Stopped before the end' },
			{ name: 'Completed', value: 'completed', description: 'It ran; nobody confirmed the result' },
			{ name: 'Corrected', value: 'corrected', description: 'Confirmed after a person fixed it' },
			{ name: 'Failure', value: 'failure', description: 'Did not produce a usable result' },
			{ name: 'Success', value: 'success', description: 'The result was confirmed' },
		],
		default: 'completed',
		displayOptions: { show: finish },
	},
	{
		displayName: 'Confirmed By',
		name: 'confirmedBy',
		type: 'options',
		options: [
			{ name: 'Code', value: 'code', description: 'Your own check' },
			{
				name: 'Customer',
				value: 'customer',
				description: 'A customer signal, such as a ticket closed',
			},
			{ name: 'Evaluator', value: 'evaluator', description: 'An automated grader' },
			{ name: 'Human', value: 'human', description: 'A person checked it' },
		],
		default: 'code',
		description: 'Who confirmed the result. Ignored for Completed.',
		displayOptions: {
			show: { ...finish, outcome: ['success', 'corrected', 'failure', 'abandoned'] },
		},
	},
	{
		displayName: 'Additional Fields',
		name: 'additionalFields',
		type: 'collection',
		placeholder: 'Add Field',
		default: {},
		displayOptions: { show: finish },
		options: [
			{
				displayName: 'Agent ID',
				name: 'agentId',
				type: 'string',
				default: '',
			},
			{
				displayName: 'Completed At',
				name: 'completedAt',
				type: 'dateTime',
				default: '',
				description: 'Defaults to now',
			},
			{
				displayName: 'Customer ID',
				name: 'customerId',
				type: 'string',
				default: '',
			},
			{
				displayName: 'Human Review Cost (USD)',
				name: 'humanReviewCostUsd',
				type: 'number',
				typeOptions: { minValue: 0, numberPrecision: 2 },
				default: 0,
				description:
					"The review time's cost, if you know it. Otherwise Lancelot uses your review rate.",
			},
			{
				displayName: 'Human Review Seconds',
				name: 'humanReviewSeconds',
				type: 'number',
				typeOptions: { minValue: 0 },
				default: 0,
				description: 'Time a person spent checking or fixing the result',
			},
			{
				displayName: 'Label',
				name: 'label',
				type: 'string',
				default: '',
				placeholder: 'wrong_total',
				description: 'Your own reason, up to 60 characters',
			},
			{
				displayName: 'Units Delivered',
				name: 'unitsDelivered',
				type: 'number',
				typeOptions: { minValue: 0 },
				default: 1,
				description:
					'How many results the run produced. Defaults to 1 for Success and Corrected, 0 otherwise.',
			},
			{
				displayName: 'Workflow',
				name: 'workflow',
				type: 'string',
				default: '',
			},
		],
	},
];
