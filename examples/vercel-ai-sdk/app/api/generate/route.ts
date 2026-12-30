import { generateText, isStepCount } from "ai";
import { after } from "next/server";
import { lc, model, tools } from "@/lib/ai";

export async function POST(req: Request) {
  const { customerId, prompt } = (await req.json()) as { customerId: string; prompt: string };

  // Send this request's usage after the response, so it isn't lost when the function stops.
  after(() => lc.flush());

  const result = await generateText({
    model,
    prompt,
    tools,
    stopWhen: isStepCount(3),
    maxOutputTokens: 1000,
    providerOptions: { lancelot: { customerId } },
  });

  return Response.json({ text: result.text, steps: result.steps.length, usage: result.usage });
}
