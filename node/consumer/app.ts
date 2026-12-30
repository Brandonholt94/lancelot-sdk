// What a customer's TypeScript sees: the code from the docs, against the built
// package. `pnpm build` type checks this, so a type that's lost in the bundle
// fails here and not in their build.
import Anthropic from "@anthropic-ai/sdk";
import { openai as openaiProvider } from "@ai-sdk/openai";
import { GoogleGenAI } from "@google/genai";
import { Lancelot, LancelotBlockedError, lancelot } from "@lancelotwatch/node";
import { type LanguageModel, embed, generateText, streamText } from "ai";
import OpenAI from "openai";

const lc = lancelot({ enableFlags: true });
const messages = [{ role: "user" as const, content: "hi" }];

export async function chat(user: { id: string }): Promise<string | null> {
  const openai: OpenAI = lc.wrapOpenAI(new OpenAI(), { customerId: user.id, feature: "chat" });
  const res = await openai.chat.completions.create({ model: "gpt-5-mini", messages });
  return res.choices[0]?.message.content ?? null;
}

export async function gemini(user: { id: string }): Promise<string | undefined> {
  const ai: GoogleGenAI = lc.wrapGemini(new GoogleGenAI({}), { customerId: user.id, feature: "chat" });
  const res = await ai.models.generateContent({ model: "gemini-2.5-flash", contents: "hi" });
  return res.text;
}

export async function aiSdk(user: { id: string }): Promise<string> {
  const model = lc.wrapModel(openaiProvider("gpt-5-mini"), { customerId: user.id, feature: "chat" });
  const same: LanguageModel = model;
  const { text } = await generateText({ model: same, prompt: "hi", providerOptions: { lancelot: { customerId: user.id } } });
  await embed({ model: lc.wrapModel(openaiProvider.embeddingModel("text-embedding-3-small")), value: "hi" });
  return text + (await streamText({ model, prompt: "hi" }).text);
}

export async function research(): Promise<string | undefined> {
  const shadow = new Lancelot({ authorization: "shadow" });
  const anthropic: Anthropic = shadow.wrapAnthropic(new Anthropic(), { owner: { type: "department", id: "legal" }, agentId: "contract-reviewer" });
  try {
    const message = await shadow.run({ agentId: "researcher" }, async () => anthropic.messages.create({ model: "claude-haiku-4-5", max_tokens: 1024, messages }));
    return message.id;
  } catch (e) {
    if (e instanceof LancelotBlockedError) return e.reason;
    throw e;
  } finally {
    shadow.trackCost({ customerId: "u1", provider: "vapi", model: "vapi", unit: "minutes", quantity: 3.5 });
    await shadow.flush();
  }
}
