import type { INodeProperties } from 'n8n-workflow';

const show = { resource: ['webhook'], operation: ['verify'] };

export const webhookOperations: INodeProperties[] = [
	{
		displayName: 'Operation',
		name: 'operation',
		type: 'options',
		noDataExpression: true,
		displayOptions: { show: { resource: ['webhook'] } },
		options: [
			{
				name: 'Verify',
				value: 'verify',
				description:
					'Check that a webhook from an n8n Webhook node came from Lancelot, then output its finding or fix',
				action: 'Verify a webhook',
			},
		],
		default: 'verify',
	},
];

export const webhookFields: INodeProperties[] = [
	{
		displayName:
			'Add a signed webhook in Lancelot under Settings → Notifications, point it at an n8n Webhook node (POST), and put its signing secret in the credential',
		name: 'webhookNotice',
		type: 'notice',
		default: '',
		displayOptions: { show },
	},
	{
		displayName: 'Signature',
		name: 'signature',
		type: 'string',
		required: true,
		default: '={{ $json.headers["lancelot-signature"] }}',
		description: 'The Lancelot-Signature header of the request',
		displayOptions: { show },
	},
	{
		displayName: 'Body',
		name: 'body',
		type: 'string',
		required: true,
		default: '={{ JSON.stringify($json.body) }}',
		description: 'The request body as a JSON string',
		displayOptions: { show },
	},
];
