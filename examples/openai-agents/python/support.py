"""Two agents, one run each: triage hands billing questions to a billing agent
that has a tool. Every run shows in Lancelot with its cost per agent, its
customer and its outcome.

    pip install "lancelotwatch[openai-agents]"
    export OPENAI_API_KEY=sk-...  LANCELOT_API_KEY=lc_test_...
    python support.py
"""

from __future__ import annotations

import asyncio

from agents import Agent, Runner, add_trace_processor, function_tool, trace

from lancelotwatch import lancelot
from lancelotwatch.integrations.openai_agents import LancelotTracingProcessor

lc = lancelot()
add_trace_processor(LancelotTracingProcessor(lc))


@function_tool
def invoice_status(invoice_id: str) -> str:
    """Look up whether an invoice is paid."""
    return "paid" if invoice_id.endswith("1") else "open"


billing = Agent(
    name="billing",
    instructions="Answer billing questions. Check invoices with invoice_status and say whether they are paid or open.",
    model="gpt-5-mini",
    tools=[invoice_status],
)
triage = Agent(
    name="triage",
    instructions="Hand billing questions to the billing agent. Answer anything else in one sentence.",
    model="gpt-5-mini",
    handoffs=[billing],
)


async def answer(customer_id: str, question: str) -> str:
    # One trace = one Lancelot run: the trace name is the workflow, the metadata names the customer.
    with trace("support_reply", metadata={"customer_id": customer_id}) as t:
        result = await Runner.run(triage, question)
    text = str(result.final_output)
    # The run ended as "completed". Confirm it once something checks the answer.
    if "paid" in text or "open" in text:
        lc.outcome(t.trace_id, "success", confirmed_by="code")
    return text


async def main() -> None:
    print(await answer("acme", "Is invoice inv_1 paid?"))
    print(await answer("globex", "What's the status of invoice inv_2?"))
    lc.flush()


if __name__ == "__main__":
    asyncio.run(main())
