// Two agents, one run each: triage hands billing questions to a billing agent
// that has a tool. Every run shows in Lancelot with its cost per agent, its
// customer and its outcome.
//
//   npm install
//   OPENAI_API_KEY=sk-... LANCELOT_API_KEY=lc_test_... npm start
import { Agent, addTraceProcessor, run, tool, withTrace } from "@openai/agents";
import { lancelot, LancelotTracingProcessor } from "@lancelotwatch/node";
import { z } from "zod";

const lc = lancelot();
addTraceProcessor(new LancelotTracingProcessor(lc));

const invoiceStatus = tool({
  name: "invoice_status",
  description: "Look up whether an invoice is paid.",
  parameters: z.object({ invoice_id: z.string() }),
  execute: async ({ invoice_id }) => (invoice_id.endsWith("1") ? "paid" : "open"),
});

const billing = new Agent({
  name: "billing",
  instructions: "Answer billing questions. Check invoices with invoice_status and say whether they are paid or open.",
  model: "gpt-5-mini",
  tools: [invoiceStatus],
});
const triage = new Agent({
  name: "triage",
  instructions: "Hand billing questions to the billing agent. Answer anything else in one sentence.",
  model: "gpt-5-mini",
  handoffs: [billing],
});

async function answer(customerId: string, question: string): Promise<string> {
  // One trace = one Lancelot run: the trace name is the workflow, the metadata names the customer.
  let runId = "";
  const result = await withTrace(
    "support_reply",
    (trace) => {
      runId = trace.traceId;
      return run(triage, question);
    },
    { metadata: { customerId } },
  );
  const text = String(result.finalOutput ?? "");
  // The run ended as "completed". Confirm it once something checks the answer.
  if (/paid|open/.test(text)) lc.outcome(runId, "success", { confirmedBy: "code" });
  return text;
}

console.log(await answer("acme", "Is invoice inv_1 paid?"));
console.log(await answer("globex", "What's the status of invoice inv_2?"));
await lc.flush();
