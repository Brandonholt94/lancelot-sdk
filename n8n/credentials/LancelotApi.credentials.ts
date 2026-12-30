import type {
	IAuthenticateGeneric,
	Icon,
	ICredentialTestRequest,
	ICredentialType,
	INodeProperties,
} from 'n8n-workflow';

export class LancelotApi implements ICredentialType {
	name = 'lancelotApi';

	displayName = 'Lancelot API';

	icon: Icon = { light: 'file:../icons/lancelot.svg', dark: 'file:../icons/lancelot.dark.svg' };

	documentationUrl = 'https://docs.lancelot.watch/n8n';

	properties: INodeProperties[] = [
		{
			displayName: 'API Key',
			name: 'apiKey',
			type: 'string',
			typeOptions: { password: true },
			required: true,
			default: '',
			placeholder: 'lc_live_...',
			description:
				'Create one in Lancelot under Settings → Integrations → API keys. An ingest key can send usage and outcomes. Setting customer plans needs a management key.',
		},
		{
			displayName: 'Base URL',
			name: 'baseUrl',
			type: 'string',
			default: 'https://api.lancelot.watch',
			description: 'Change only if Lancelot gave you a different address',
		},
		{
			displayName: 'Webhook Signing Secret',
			name: 'webhookSecret',
			type: 'string',
			typeOptions: { password: true },
			default: '',
			placeholder: 'whsec_...',
			description:
				'Only needed for the Verify Webhook operation. Copy it from the signed webhook in Lancelot under Settings → Notifications.',
		},
	];

	authenticate: IAuthenticateGeneric = {
		type: 'generic',
		properties: {
			headers: {
				Authorization: '=Bearer {{$credentials.apiKey}}',
			},
		},
	};

	test: ICredentialTestRequest = {
		request: {
			baseURL: '={{$credentials.baseUrl.replace(/\\/+$/, "")}}',
			url: '/api/v1/check',
			method: 'GET',
		},
	};
}
