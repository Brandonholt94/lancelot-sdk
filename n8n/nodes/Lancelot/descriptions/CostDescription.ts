import type { INodeProperties } from 'n8n-workflow';
import { customerIdField, withAttribution } from './shared';

const show = { resource: ['cost'], operation: ['record'] };

export const costOperations: INodeProperties[] = [
	{
		displayName: 'Operation',
		name: 'operation',
		type: 'options',
		noDataExpression: true,
		displayOptions: { show: { resource: ['cost'] } },
		options: [
			{
				name: 'Record',
				value: 'record',
				description:
					'Record a cost that is not LLM tokens: voice minutes, characters, images, searches or a paid API',
				action: 'Record a cost',
			},
		],
		default: 'record',
	},
];

export const costFields: INodeProperties[] = [
	{
		displayName: 'Vendor',
		name: 'provider',
		type: 'string',
		required: true,
		default: '',
		placeholder: 'elevenlabs',
		description: 'Who charged for it, such as elevenlabs, deepgram or serpapi',
		displayOptions: { show },
	},
	{
		displayName: 'Product',
		name: 'model',
		type: 'string',
		required: true,
		default: '',
		placeholder: 'eleven_v3',
		description: 'The product, model or plan you used from that vendor',
		displayOptions: { show },
	},
	{
		displayName: 'Unit',
		name: 'unit',
		type: 'string',
		required: true,
		default: 'requests',
		placeholder: 'minutes',
		description:
			'What was consumed, as a short lowercase name: minutes, characters, images, seconds or requests',
		displayOptions: { show },
	},
	{
		displayName: 'Quantity',
		name: 'quantity',
		type: 'number',
		required: true,
		typeOptions: { minValue: 0 },
		default: 1,
		description: 'How much of the unit was used',
		displayOptions: { show },
	},
	customerIdField('cost', 'record'),
	{
		displayName: 'Additional Fields',
		name: 'additionalFields',
		type: 'collection',
		placeholder: 'Add Field',
		default: {},
		displayOptions: { show },
		options: withAttribution([
			{
				displayName: 'Cost (USD)',
				name: 'costUsd',
				type: 'number',
				typeOptions: { minValue: 0, numberPrecision: 6 },
				default: 0,
				description:
					'The cost you know. Leave out to use the rate set in Lancelot under Settings → Integrations → Prices.',
			},
		]),
	},
];
