# Lancelot with the Vercel AI SDK

A Next.js App Router app that calls `generateText` and `streamText`, with a tool, through a model wrapped by Lancelot. Every call is recorded under the customer who made it, so you can see what each customer costs you.

- `lib/ai.ts` wraps the model once with `lc.wrapModel`.
- `app/api/generate/route.ts` calls `generateText`.
- `app/api/stream/route.ts` calls `streamText`.
- Both routes name the customer with `providerOptions: { lancelot: { customerId } }` and flush with `after()`.

Works with `ai` v5, v6 and v7 and `@lancelotwatch/node` 0.11.0 or later.

## See cost per customer in 5 minutes

You need Node 20 or later, an OpenAI API key and a Lancelot workspace. [Sign up free](https://app.lancelot.watch/login?mode=signup): the Developer plan needs no card.

1. Install:

   ```bash
   npm install
   ```

2. In Lancelot, open **Settings → Integrations → API keys** and click **Create API key**. Then copy the env file and fill in both keys:

   ```bash
   cp .env.example .env.local
   ```

3. Start the app:

   ```bash
   npm run dev
   ```

4. Open http://localhost:3000, pick a customer and click **generateText** or **streamText**. Switch customers and send a few more. Or from a terminal:

   ```bash
   curl -X POST localhost:3000/api/generate -d '{"customerId":"acme","prompt":"Where is my order A-1001?"}'
   ```

   ```bash
   curl -N -X POST localhost:3000/api/stream -d '{"customerId":"globex","prompt":"Where is my order A-1001?"}'
   ```

5. Open **Customers** in Lancelot. `acme`, `globex` and `initech` are listed with their cost. Each question takes two calls (one asks for the `lookupOrder` tool, one answers), and both count toward that customer.

## How it works

```ts
// lib/ai.ts
import { openai } from "@ai-sdk/openai";
import { lancelot } from "@lancelotwatch/node";

export const lc = lancelot(); // reads LANCELOT_API_KEY
export const model = lc.wrapModel(openai("gpt-5-mini"), { feature: "support_chat" });
```

```ts
// app/api/generate/route.ts
after(() => lc.flush());

const result = await generateText({
  model,
  prompt,
  tools,
  stopWhen: isStepCount(3),
  providerOptions: { lancelot: { customerId } },
});
```

- **Tokens and cost.** Each step of a tool loop and each retry is its own call, with its input, cached input and output tokens. Lancelot prices them at the model's list price.
- **Streams.** Usage is recorded when the stream ends.
- **Prompts stay with you.** The SDK sends token counts, the model and the customer ID. Never prompt or completion text. The `lancelot` provider option is removed before the request goes to OpenAI.
- **Never in your way.** If Lancelot can't be reached, your calls run as normal and events are retried.

If you create the model per request, you can name the customer there instead: `lc.wrapModel(openai("gpt-5-mini"), { customerId })`.

On Vercel AI Gateway, wrap a model object, not a plain string: `lc.wrapModel(gateway("openai/gpt-5-mini"))`, with `gateway` from `ai`.

## Deploy to Vercel

Add `LANCELOT_API_KEY` and `OPENAI_API_KEY` to the project's environment variables and deploy. `after(() => lc.flush())` sends each request's usage once the response is out, before the function stops.

## Let Lancelot act

Seeing cost per customer is the start. With `lancelot({ enableFlags: true })`, the fixes you approve in Lancelot apply inside this app: a cheaper model for one customer, a throttle, or the emergency stop for a customer who is costing more than they pay. With `authorization: "enforce"`, each call checks your budgets before it is sent.

## Docs

- [Vercel AI SDK guide](https://docs.lancelot.watch/vercel-ai-sdk)
- [Node.js SDK](https://docs.lancelot.watch/node)
- [Customer IDs](https://docs.lancelot.watch/customer-ids): use the ID your billing system knows, so Lancelot can show margin per customer
