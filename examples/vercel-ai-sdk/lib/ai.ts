import { openai } from "@ai-sdk/openai";
import { lancelot } from "@lancelotwatch/node";
import { tool } from "ai";
import { z } from "zod";

// Reads LANCELOT_API_KEY. Never throws into your app and never sees prompt or
// completion content, only token counts.
export const lc = lancelot();

// Wrap the model once. Every step of a tool loop, every retry and every stream
// it makes is recorded with its tokens and cost. The customer is named on each
// call with providerOptions.lancelot (see the routes).
export const model = lc.wrapModel(openai("gpt-5-mini"), { feature: "support_chat" });

// A tool, so a call takes two steps: one that asks for the tool, one that answers.
export const tools = {
  lookupOrder: tool({
    description: "Look up the status of one of the customer's orders",
    inputSchema: z.object({ orderId: z.string().describe("The order number, like A-1001") }),
    execute: async ({ orderId }) => ({ orderId, status: "shipped", eta: "2 days" }),
  }),
};
