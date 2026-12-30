"""The tracing processor inside the real OpenAI Agents SDK (openai-agents), with the
real Responses model talking to a fake HTTP backend: no OpenAI key, no network.
Skipped when openai-agents isn't installed:

    uv run --no-project --python 3.12 --with openai-agents python -m unittest tests/test_openai_agents_sdk.py
"""

from __future__ import annotations

import asyncio
import importlib
import unittest
from typing import Any, Dict, List

from helpers import Recorder, client, outcomes

try:
    agents: Any = importlib.import_module("agents")
    openai: Any = importlib.import_module("openai")
    try:
        httpx: Any = importlib.import_module("httpx2")
    except ImportError:
        httpx = importlib.import_module("httpx")
    HAVE_SDK = hasattr(agents, "add_trace_processor")
except Exception:
    HAVE_SDK = False

from lancelotwatch.integrations.openai_agents import LancelotTracingProcessor


def _response(n: int, output: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "id": f"resp_{n}", "object": "response", "created_at": 0, "model": "gpt-5-mini-2026-01-01", "status": "completed",
        "output": output, "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
        "usage": {"input_tokens": 100 * n, "output_tokens": 10 * n, "total_tokens": 110 * n,
                  "input_tokens_details": {"cached_tokens": n}, "output_tokens_details": {"reasoning_tokens": 0}},
    }


def _call(n: int, name: str, arguments: str = "{}") -> Dict[str, Any]:
    return {"type": "function_call", "id": f"fc_{n}", "call_id": f"call_{n}", "name": name, "arguments": arguments, "status": "completed"}


def _message(text: str) -> Dict[str, Any]:
    return {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}]}


@unittest.skipUnless(HAVE_SDK, "openai-agents is not installed")
class RealAgentsSDKTest(unittest.TestCase):
    def setUp(self) -> None:
        self.rec = Recorder()
        self.lc = client(self.rec)
        self.proc = LancelotTracingProcessor(self.lc, default_model="gpt-5-mini")
        # Only ours: the default exporter would try to send traces to OpenAI.
        agents.set_trace_processors([self.proc])
        self.http_calls = 0

    def tearDown(self) -> None:
        agents.set_trace_processors([])

    def _model(self, status: int = 200) -> Any:
        def handler(request: Any) -> Any:
            self.http_calls += 1
            n = self.http_calls
            if status != 200:
                return httpx.Response(status, json={"error": {"message": "boom"}})
            if n == 1:
                out = [_call(1, "transfer_to_billing")]
            elif n == 2:
                out = [_call(2, "lookup_invoice", '{"invoice_id": "inv_1"}')]
            else:
                out = [_message("Invoice inv_1 is paid.")]
            return httpx.Response(200, json=_response(n, out))

        http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        oa = openai.AsyncOpenAI(api_key="sk-test", base_url="https://openai.test/v1", max_retries=0, http_client=http)
        return agents.OpenAIResponsesModel(model="gpt-5-mini", openai_client=oa)

    def _agents(self, model: Any) -> Any:
        @agents.function_tool
        def lookup_invoice(invoice_id: str) -> str:
            """Look up an invoice."""
            return "paid"

        billing = agents.Agent(name="billing", instructions="Answer billing questions.", model=model, tools=[lookup_invoice])
        return agents.Agent(name="triage", instructions="Hand billing questions to billing.", model=model, handoffs=[billing])

    def _run(self, triage: Any, sensitive: bool = True, **kw: Any) -> Any:
        async def go() -> Any:
            with agents.trace("support_reply", metadata={"customer_id": "cus_42"}):
                return await agents.Runner.run(
                    triage, "Is invoice inv_1 paid?", run_config=agents.RunConfig(trace_include_sensitive_data=sensitive), **kw
                )

        return asyncio.run(go())

    def test_a_handoff_run_is_one_run_with_each_model_call_its_agent_and_tokens(self):
        result = self._run(self._agents(self._model()))
        self.assertEqual(result.final_output, "Invoice inv_1 is paid.")
        self.lc.flush()
        events = self.rec.events()
        self.assertEqual(
            [(e["model"], e["input_tokens"], e["output_tokens"], e["cached_input_tokens"], e["agent_id"], e["idempotency_key"]) for e in events],
            [("gpt-5-mini-2026-01-01", 100, 10, 1, "triage", "resp_1"),
             ("gpt-5-mini-2026-01-01", 200, 20, 2, "billing", "resp_2"),
             ("gpt-5-mini-2026-01-01", 300, 30, 3, "billing", "resp_3")],
        )
        run_ids = {e["run_id"] for e in events}
        self.assertEqual(len(run_ids), 1)
        self.assertTrue(next(iter(run_ids)).startswith("trace_"))
        self.assertEqual({(e["workflow"], e["customer_id"], e["attempt"]) for e in events}, {("support_reply", "cus_42", 1)})
        (o,) = outcomes(self.rec)
        self.assertEqual((o["run_id"], o["outcome"], o["agent_id"], o["customer_id"]), (events[0]["run_id"], "completed", "triage", "cus_42"))

    def test_the_chat_completions_model_reports_through_generation_spans(self):
        def handler(request: Any) -> Any:
            return httpx.Response(200, json={
                "id": "chatcmpl_1", "object": "chat.completion", "created": 0, "model": "gpt-5-nano-2026-01-01",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Hi."}}],
                "usage": {"prompt_tokens": 40, "completion_tokens": 4, "total_tokens": 44},
            })

        http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        oa = openai.AsyncOpenAI(api_key="sk-test", base_url="https://openai.test/v1", max_retries=0, http_client=http)
        greeter = agents.Agent(name="greeter", instructions="Say hi.", model=agents.OpenAIChatCompletionsModel(model="gpt-5-nano", openai_client=oa))
        self._run(greeter, sensitive=False)
        self.lc.flush()
        self.assertEqual(
            [(e["model"], e["input_tokens"], e["output_tokens"], e["agent_id"]) for e in self.rec.events()],
            [("gpt-5-nano", 40, 4, "greeter")],
        )
        self.assertEqual(outcomes(self.rec)[0]["outcome"], "completed")

    def test_without_sensitive_data_tokens_still_count_under_the_default_model(self):
        self._run(self._agents(self._model()), sensitive=False)
        self.lc.flush()
        self.assertEqual([(e["model"], e["input_tokens"]) for e in self.rec.events()], [("gpt-5-mini", 100), ("gpt-5-mini", 200), ("gpt-5-mini", 300)])

    def test_a_model_error_fails_the_run(self):
        with self.assertRaises(Exception):
            self._run(self._agents(self._model(status=500)))
        self.lc.flush()
        self.assertEqual(self.rec.events(), [])
        self.assertEqual([(o["outcome"], o.get("label")) for o in outcomes(self.rec)], [("failure", "agent_error")])

    def test_max_turns_fails_the_run_after_counting_its_cost(self):
        with self.assertRaises(agents.MaxTurnsExceeded):
            self._run(self._agents(self._model()), max_turns=1)
        self.lc.flush()
        self.assertEqual(len(self.rec.events()), 1)
        self.assertEqual([(o["outcome"], o.get("label")) for o in outcomes(self.rec)], [("failure", "max_turns")])

    def test_a_tripped_input_guardrail_fails_the_run(self):
        @agents.input_guardrail
        async def block(ctx: Any, agent: Any, input: Any) -> Any:
            return agents.GuardrailFunctionOutput(output_info=None, tripwire_triggered=True)

        guarded = agents.Agent(name="guarded", instructions="x", model=self._model(), input_guardrails=[block])
        with self.assertRaises(agents.InputGuardrailTripwireTriggered):
            self._run(guarded)
        self.lc.flush()
        self.assertEqual([(o["outcome"], o.get("label")) for o in outcomes(self.rec)], [("failure", "guardrail")])


if __name__ == "__main__":
    unittest.main()
