import type { INodeProperties } from 'n8n-workflow';
import { customerIdField, withAttribution } from './shared';

const show = { resource: ['aiCall'], operation: ['record'] };

export const aiCallOperations: INodeProperties[] = [
	{
		displayName: 'Operation',
		name: 'operation',
		type: 'options',
		noDataExpression: true,
		displayOptions: { show: { resource: ['aiCall'] } },
		options: [
			{
				name: 'Record',
				value: 'record',
				description: 'Record one model call with its tokens or its cost',
				action: 'Record an AI call',
			},
		],
		default: 'record',
	},
];

export const aiCallFields: INodeProperties[] = [
	{
		displayName: 'Provider',
		name: 'provider',
		type: 'string',
		required: true,
		default: 'openai',
		placeholder: 'openai',
		description: 'Who made the model, such as openai, anthropic, google or mistral',
		displayOptions: { show },
	},
	{
		displayName: 'Model',
		name: 'model',
		type: 'string',
		required: true,
		default: '',
		placeholder: 'gpt-5-mini',
		description: 'The model that ran, as the provider names it',
		displayOptions: { show },
	},
	customerIdField('aiCall', 'record'),
	{
		displayName: 'Input Tokens',
		name: 'inputTokens',
		type: 'number',
		typeOptions: { minValue: 0 },
		default: 0,
		description: 'The whole prompt, cache reads and writes included',
		displayOptions: { show },
	},
	{
		displayName: 'Output Tokens',
		name: 'outputTokens',
		type: 'number',
		typeOptions: { minValue: 0 },
		default: 0,
		displayOptions: { show },
	},
	{
		displayName: 'Additional Fields',
		name: 'additionalFields',
		type: 'collection',
		placeholder: 'Add Field',
		default: {},
		displayOptions: { show },
		options: withAttribution([
			{
				displayName: 'Cache Write Tokens (Long)',
				name: 'cacheWrite1hInputTokens',
				type: 'number',
				typeOptions: { minValue: 0 },
				default: 0,
				description: 'Long cache writes: Anthropic 1-hour, OpenAI 12-hour',
			},
			{
				displayName: 'Cache Write Tokens (Short)',
				name: 'cacheWriteInputTokens',
				type: 'number',
				typeOptions: { minValue: 0 },
				default: 0,
				description: 'Short cache writes: Anthropic 5-minute, OpenAI 30-minute',
			},
			{
				displayName: 'Cached Input Tokens',
				name: 'cachedInputTokens',
				type: 'number',
				typeOptions: { minValue: 0 },
				default: 0,
				description: 'Cache reads, part of input tokens',
			},
			{
				displayName: 'Cost (USD)',
				name: 'costUsd',
				type: 'number',
				typeOptions: { minValue: 0, numberPrecision: 6 },
				default: 0,
				description:
					'The cost you already know. Used as is and never repriced. Leave out to let Lancelot price the tokens.',
			},
		]),
	},
];
