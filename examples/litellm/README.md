# LiteLLM to Lancelot: cost per customer in 5 minutes

A LiteLLM proxy that sends every call's model, tokens, cost and customer to Lancelot over OpenTelemetry. The demo models use a mock response, so no provider is called and nothing is spent. LiteLLM still prices each call, so the cost shows up in Lancelot.

Docs: https://docs.lancelot.watch/docs/litellm

## 1. Get a key

In Lancelot, open **Settings → Integrations → API keys** and create a key with the `ingest` scope.

## 2. Configure

```bash
cp .env.example .env
```

Put your key in `OTEL_HEADERS` in `.env`.

## 3. Run the proxy

```bash
pip install 'litellm[proxy]'
set -a && source .env && set +a
litellm --config config.yaml --port 4000
```

## 4. Send calls

In a second terminal, from this folder:

```bash
./send.sh
```

It sends four calls for two customers, `cus_acme` and `cus_globex`: one streamed, one tagged with the `search` feature.

## 5. See the cost

Open **Customers** in Lancelot. Both customers are there with their AI cost.

## Next

- Send your real customer ID as `user` on each request. Through the proxy, `metadata.lancelot_customer_id` works too.
- Add `metadata.lancelot_feature` to see cost by feature.
- Replace the demo models with real ones (see the commented model in `config.yaml`).
- Connect Stripe or another billing system in Lancelot to see margin per customer.

## Files

| File | What it does |
|---|---|
| `config.yaml` | Two mock models and the `otel` callback |
| `.env.example` | Where to send traces, your Lancelot key, and no prompt content |
| `send.sh` | Four test calls |
