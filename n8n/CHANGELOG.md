# Changelog

## 0.1.0 (unreleased)

First release.

- Lancelot API credential: API key, base URL, optional webhook signing secret. Tested with `GET /api/v1/check`.
- AI Call → Record and Cost → Record, sent in batches of up to 500 with an idempotency key per item.
- Run → Start and Run → Finish for cost per outcome.
- Customer → Get Flags, Get Many and Set Plan.
- Webhook → Verify for Lancelot's signed webhooks.
