import type { INodeProperties } from 'n8n-workflow';

const getAll = { resource: ['customer'], operation: ['getAll'] };
const setPlan = { resource: ['customer'], operation: ['setPlan'] };

export const customerOperations: INodeProperties[] = [
	{
		displayName: 'Operation',
		name: 'operation',
		type: 'options',
		noDataExpression: true,
		displayOptions: { show: { resource: ['customer'] } },
		options: [
			{
				name: 'Get Flags',
				value: 'getFlags',
				description:
					'Get the fixes in force for one customer: paused, throttled, a cheaper model or an answer cap',
				action: 'Get flags for a customer',
			},
			{
				name: 'Get Many',
				value: 'getAll',
				description: 'Get every customer with a fix in force',
				action: 'Get many customers with fixes',
			},
			{
				name: 'Set Plan',
				value: 'setPlan',
				description:
					'Send what a customer pays, for revenue that is not in Stripe or RevenueCat. Needs a management key.',
				action: 'Set a customer plan',
			},
		],
		default: 'getFlags',
	},
];

export const customerFields: INodeProperties[] = [
	{
		displayName: 'Customer ID',
		name: 'customerId',
		type: 'string',
		required: true,
		default: '',
		placeholder: 'cus_123',
		description: 'The same ID you send with AI calls',
		displayOptions: { show: { resource: ['customer'], operation: ['getFlags', 'setPlan'] } },
	},

	// Get Many
	{
		displayName: 'Return All',
		name: 'returnAll',
		type: 'boolean',
		default: false,
		description: 'Whether to return all results or only up to a given limit',
		displayOptions: { show: getAll },
	},
	{
		displayName: 'Limit',
		name: 'limit',
		type: 'number',
		typeOptions: { minValue: 1 },
		default: 50,
		description: 'Max number of results to return',
		displayOptions: { show: { ...getAll, returnAll: [false] } },
	},

	// Set Plan
	{
		displayName: 'Plan Name',
		name: 'planName',
		type: 'string',
		required: true,
		default: '',
		placeholder: 'Growth',
		displayOptions: { show: setPlan },
	},
	{
		displayName: 'Price',
		name: 'amount',
		type: 'number',
		required: true,
		typeOptions: { minValue: 0, numberPrecision: 2 },
		default: 0,
		description: 'The price of one billing period, after discounts and before tax, such as 49.99',
		displayOptions: { show: setPlan },
	},
	{
		displayName: 'Currency',
		name: 'currency',
		type: 'string',
		required: true,
		default: 'usd',
		description: 'A 3-letter code. Converted to USD at the latest ECB rate.',
		displayOptions: { show: setPlan },
	},
	{
		displayName: 'Billing Interval',
		name: 'interval',
		type: 'options',
		required: true,
		options: [
			{ name: 'Day', value: 'day' },
			{ name: 'Week', value: 'week' },
			{ name: 'Month', value: 'month' },
			{ name: 'Year', value: 'year' },
		],
		default: 'month',
		displayOptions: { show: setPlan },
	},
	{
		displayName: 'Status',
		name: 'status',
		type: 'options',
		required: true,
		options: [
			{ name: 'Active', value: 'active' },
			{ name: 'Canceled', value: 'canceled' },
			{ name: 'Past Due', value: 'past_due' },
			{ name: 'Paused', value: 'paused' },
			{ name: 'Trialing', value: 'trialing' },
		],
		default: 'active',
		displayOptions: { show: setPlan },
	},
	{
		displayName: 'Additional Fields',
		name: 'additionalFields',
		type: 'collection',
		placeholder: 'Add Field',
		default: {},
		displayOptions: { show: setPlan },
		options: [
			{
				displayName: 'Intervals Per Period',
				name: 'intervalCount',
				type: 'number',
				typeOptions: { minValue: 1, maxValue: 36 },
				default: 1,
				description: 'Every 3 months is Month and 3',
			},
			{
				displayName: 'Plan ID',
				name: 'planId',
				type: 'string',
				default: '',
				description: 'The plan ID in your system. Renaming a plan keeps its history.',
			},
			{
				displayName: 'Source',
				name: 'source',
				type: 'string',
				default: 'n8n',
				description: "Your billing system's name, to keep two feeds apart",
			},
		],
	},
];
