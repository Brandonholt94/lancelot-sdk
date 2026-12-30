import { isStepCount, streamText } from "ai";
import { after } from "next/server";
import { lc, model, tools } from "@/lib/ai";

export async function POST(req: Request) {
  const { customerId, prompt } = (await req.json()) as { customerId: string; prompt: string };

  // Usage is reported when the stream ends; flush after the response is sent.
  after(() => lc.flush());

  const result = streamText({
    model,
    prompt,
    tools,
    stopWhen: isStepCount(3),
    maxOutputTokens: 1000,
    providerOptions: { lancelot: { customerId } },
    onError: ({ error }) => console.error(error),
  });

  return result.toTextStreamResponse();
}
