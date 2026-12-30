"""OpenAI Agents SDK tracing processor, driven by fake traces and spans shaped like the SDK's."""

from __future__ import annotations

import unittest
from types import SimpleNamespace as NS
from typing import Any, Dict, List, Optional

from helpers import Recorder, client, outcomes

from lancelotwatch.integrations.openai_agents import LancelotTracingProcessor, split_model


class FakeTrace:
    """Calls the processor the way agents.tracing does: start, spans, end."""

    def __init__(self, proc: LancelotTracingProcessor, name: str = "support_reply", trace_id: str = "trace_1",
                 group_id: Optional[str] = None, metadata: Optional[Dict[str, Any]] = None) -> None:
        self.proc = proc
        self.trace_id = trace_id
        self.name = name
        self.group_id = group_id
        self.metadata = metadata
        self.n = 0

    def __enter__(self) -> "FakeTrace":
        self.proc.on_trace_start(self)
        return self

    def __exit__(self, *exc: Any) -> None:
        self.proc.on_trace_end(self)

    def span(self, data: Any, parent: Optional[NS] = None, error: Optional[dict] = None, end: bool = True) -> NS:
        self.n += 1
        s = NS(trace_id=self.trace_id, span_id=f"span_{self.n}", parent_id=parent.span_id if parent else None,
               span_data=data, error=None, trace_metadata=self.metadata)
        self.proc.on_span_start(s)
        if end:
            self.end(s, error)
        return s

    def end(self, s: NS, error: Optional[dict] = None) -> None:
        s.error = error
        self.proc.on_span_end(s)


def agent(name: str) -> NS:
    return NS(type="agent", name=name, handoffs=[], tools=[], output_type="str")


def usage(inp: int, out: int, cached: int = 0) -> Dict[str, Any]:
    return {"requests": 1, "input_tokens": inp, "output_tokens": out, "total_tokens": inp + out,
            "input_tokens_details": {"cached_tokens": cached, "cache_write_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0}}


def response(inp: int, out: int, model: Optional[str] = "gpt-5-mini-2026-01-01", rid: str = "resp_1", cached: int = 0) -> NS:
    """A response span as the Responses model leaves it (the response object only with sensitive data on)."""
    resp = NS(id=rid, model=model, usage=NS(input_tokens=inp, output_tokens=out)) if model else None
    return NS(type="response", response=resp, input=None, usage=usage(inp, out, cached), _response_id=None if model else rid)


def generation(inp: int, out: int, model: str = "gpt-5-mini") -> NS:
    return NS(type="generation", model=model, usage=usage(inp, out), input=None, output=None, model_config={})


def turn(n: int, agent_name: str, inp: int = 0, out: int = 0) -> NS:
    u = {"input_tokens": inp, "output_tokens": out, "cached_input_tokens": 0, "cache_write_input_tokens": 0} if inp or out else None
    return NS(type="turn", turn=n, agent_name=agent_name, usage=u)


def fields(events: List[Dict[str, Any]], *keys: str) -> List[tuple]:
    return [tuple(e.get(k) for k in keys) for e in events]


class OpenAIAgentsProcessorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.rec = Recorder()
        self.lc = client(self.rec)

    def test_a_two_agent_trace_is_one_run_with_a_cost_per_model_call_and_the_agent_that_made_it(self):
        proc = LancelotTracingProcessor(self.lc)
        with FakeTrace(proc, metadata={"customer_id": "cus_42"}) as t:
            task = t.span(NS(type="task", name="Agent workflow", usage=None), end=False)
            triage = t.span(agent("triage"), task, end=False)
            t1 = t.span(turn(1, "triage"), triage, end=False)
            t.span(response(100, 10, rid="resp_a", cached=40), t1)
            t.span(NS(type="handoff", from_agent="triage", to_agent="billing"), t1)
            t.end(t1)
            t.end(triage)
            billing = t.span(agent("billing"), task, end=False)
            t2 = t.span(turn(1, "billing"), billing, end=False)
            t.span(response(200, 20, rid="resp_b"), t2)
            t.span(NS(type="function", name="lookup_invoice", input="{}", output="paid", mcp_data=None), t2)
            t.end(t2)
            t.end(billing)
            t.end(task)
        self.lc.flush()
        events = self.rec.events()
        self.assertEqual(
            fields(events, "provider", "model", "input_tokens", "output_tokens", "cached_input_tokens", "agent_id"),
            [("openai", "gpt-5-mini-2026-01-01", 100, 10, 40, "triage"), ("openai", "gpt-5-mini-2026-01-01", 200, 20, 0, "billing")],
        )
        self.assertEqual(fields(events, "run_id", "workflow", "customer_id", "attempt"), [("trace_1", "support_reply", "cus_42", 1)] * 2)
        # The provider's response ID dedupes against a wrapped client reporting the same call.
        self.assertEqual([e["idempotency_key"] for e in events], ["resp_a", "resp_b"])
        (o,) = outcomes(self.rec)
        self.assertEqual(
            (o["run_id"], o["outcome"], o["customer_id"], o["workflow"], o["agent_id"]),
            ("trace_1", "completed", "cus_42", "support_reply", "triage"),
        )
        self.assertNotIn("confirmed_by", o)

    def test_customer_comes_from_the_function_then_metadata_then_group_id_when_asked(self):
        proc = LancelotTracingProcessor(self.lc, customer_id=lambda tr: tr.metadata.get("org"))
        with FakeTrace(proc, trace_id="trace_a", metadata={"org": "org_1", "customer_id": "cus_x"}) as t:
            t.span(generation(10, 1))
        proc = LancelotTracingProcessor(self.lc)
        with FakeTrace(proc, trace_id="trace_b", group_id="thread_9", metadata={"customerId": "cus_2"}) as t:
            t.span(generation(10, 1))
        with FakeTrace(proc, trace_id="trace_c", group_id="thread_9") as t:
            t.span(generation(10, 1))
        proc = LancelotTracingProcessor(self.lc, customer_from_group_id=True)
        with FakeTrace(proc, trace_id="trace_d", group_id="cus_3") as t:
            t.span(generation(10, 1))
        self.lc.flush()
        self.assertEqual(
            fields(self.rec.events(), "run_id", "customer_id"),
            [("trace_a", "org_1"), ("trace_b", "cus_2"), ("trace_c", None), ("trace_d", "cus_3")],
        )

    def test_an_errored_model_call_makes_later_calls_the_next_attempt(self):
        proc = LancelotTracingProcessor(self.lc)
        with FakeTrace(proc) as t:
            a = t.span(agent("extractor"), end=False)
            t.span(generation(50, 0), a, error={"message": "Error getting response", "data": {}})
            t.span(generation(60, 6), a)
            t.end(a)
        self.lc.flush()
        self.assertEqual(fields(self.rec.events(), "input_tokens", "attempt"), [(50, 1), (60, 2)])
        self.assertEqual(outcomes(self.rec)[0]["outcome"], "completed")

    def test_runs_that_stop_on_an_error_are_failures_with_a_reason(self):
        proc = LancelotTracingProcessor(self.lc)
        cases = [
            ("trace_g", "turn", {"message": "Guardrail tripwire triggered", "data": {"guardrail": "g"}}, "guardrail"),
            ("trace_m", "agent", {"message": "Max turns exceeded", "data": {"max_turns": 1}}, "max_turns"),
            ("trace_e", "agent", {"message": "Error in agent run", "data": {}}, "agent_error"),
        ]
        for trace_id, where, error, _ in cases:
            with FakeTrace(proc, trace_id=trace_id) as t:
                a = t.span(agent("a"), end=False)
                if where == "turn":
                    t.span(NS(type="guardrail", name="g", triggered=True), a)
                    t.span(turn(1, "a"), a, error=error)
                    t.end(a)
                else:
                    t.end(a, error)
        self.lc.flush()
        self.assertEqual(
            [(o["run_id"], o["outcome"], o.get("label")) for o in outcomes(self.rec)],
            [(c[0], "failure", c[3]) for c in cases],
        )

    def test_a_failed_tool_call_alone_does_not_fail_the_run(self):
        proc = LancelotTracingProcessor(self.lc)
        with FakeTrace(proc) as t:
            a = t.span(agent("a"), end=False)
            t.span(NS(type="function", name="search", input="", output="", mcp_data=None), a, error={"message": "Error running tool"})
            t.end(a)
        self.lc.flush()
        self.assertEqual(outcomes(self.rec)[0]["outcome"], "completed")

    def test_priced_tools_are_recorded_as_costs_of_the_run(self):
        proc = LancelotTracingProcessor(self.lc, tool_costs={"web_search": 0.01})
        with FakeTrace(proc, metadata={"customer_id": "cus_1"}) as t:
            a = t.span(agent("researcher"), end=False)
            t.span(NS(type="function", name="web_search", input="", output="", mcp_data=None), a)
            t.span(NS(type="function", name="free_tool", input="", output="", mcp_data=None), a)
            t.end(a)
        self.lc.flush()
        (e,) = self.rec.events()
        self.assertEqual(
            (e["provider"], e["model"], e["unit"], e["quantity"], e["cost_usd"], e["customer_id"], e["run_id"], e["agent_id"], e["step"]),
            ("tool", "web_search", "calls", 1, 0.01, "cus_1", "trace_1", "researcher", "web_search"),
        )

    def test_without_sensitive_data_the_model_comes_from_default_model(self):
        proc = LancelotTracingProcessor(self.lc, default_model={"triage": "gpt-5-nano", "*": "gpt-5"})
        with FakeTrace(proc) as t:
            a = t.span(agent("triage"), end=False)
            t.span(response(10, 1, model=None, rid="resp_r"), a)
            t.end(a)
            b = t.span(agent("writer"), end=False)
            t.span(response(10, 1, model=None, rid="resp_s"), b)
            t.end(b)
        with FakeTrace(LancelotTracingProcessor(self.lc), trace_id="trace_2") as t:
            t.span(response(10, 1, model=None))
        self.lc.flush()
        self.assertEqual(
            fields(self.rec.events(), "model", "agent_id", "idempotency_key"),
            [("gpt-5-nano", "triage", "resp_r"), ("gpt-5", "writer", "resp_s"), ("unknown", None, "resp_1")],
        )

    def test_turn_usage_is_used_only_when_the_turns_model_calls_carried_none(self):
        proc = LancelotTracingProcessor(self.lc, default_model="gpt-5-mini")
        with FakeTrace(proc) as t:
            a = t.span(agent("a"), end=False)
            t1 = t.span(turn(1, "a", 100, 10), a, end=False)
            t.span(generation(100, 10), t1)
            t.end(t1)
            t2 = t.span(turn(2, "a", 70, 7), a, end=False)
            t.span(NS(type="response", response=None, usage=None, input=None), t2)  # redacted, no usage
            t.end(t2)
            t3 = t.span(turn(3, "a", 40, 4), a, end=False)
            t.span(NS(type="generation", model="gpt-5-nano-2026", usage=None), t3)  # names the model, no tokens
            t.end(t3)
            t.end(a)
        self.lc.flush()
        self.assertEqual(
            fields(self.rec.events(), "model", "input_tokens", "agent_id"),
            [("gpt-5-mini", 100, "a"), ("gpt-5-mini", 70, "a"), ("gpt-5-nano-2026", 40, "a")],
        )

    def test_inside_lc_run_the_trace_joins_that_run_and_lc_run_records_the_outcome(self):
        proc = LancelotTracingProcessor(self.lc)
        with self.lc.run(customer_id="cus_7", workflow="onboarding", run_id="r_outer") as run:
            run.retry()
            with FakeTrace(proc, name="Agent workflow") as t:
                t.span(generation(10, 1))
        self.lc.flush()
        self.assertEqual(fields(self.rec.events(), "run_id", "customer_id", "workflow", "attempt"), [("r_outer", "cus_7", "onboarding", 2)])
        self.assertEqual([(o["run_id"], o["outcome"]) for o in outcomes(self.rec)], [("r_outer", "completed")])

    def test_feature_from_metadata_wins_and_record_outcomes_off_sends_none(self):
        proc = LancelotTracingProcessor(self.lc, feature="agents", record_outcomes=False)
        with FakeTrace(proc, metadata={"feature": "refunds"}) as t:
            t.span(generation(10, 1))
        with FakeTrace(proc, trace_id="trace_2") as t:
            t.span(generation(10, 1))
        self.lc.flush()
        self.assertEqual([e.get("feature") for e in self.rec.events()], ["refunds", "agents"])
        self.assertEqual(outcomes(self.rec), [])

    def test_spans_of_a_trace_it_never_saw_start_still_count(self):
        proc = LancelotTracingProcessor(self.lc)
        span = NS(trace_id="trace_late", span_id="span_1", parent_id=None, span_data=generation(5, 1), error=None,
                  trace_metadata={"customer_id": "cus_9"})
        proc.on_span_start(span)
        proc.on_span_end(span)
        self.lc.flush()
        self.assertEqual(fields(self.rec.events(), "run_id", "customer_id"), [("trace_late", "cus_9")])

    def test_never_raises_into_the_agent_run(self):
        errors: List[Exception] = []
        lc = client(self.rec, on_error=errors.append)
        proc = LancelotTracingProcessor(lc, customer_id=lambda tr: 1 / 0)
        proc.on_trace_start(NS(trace_id="trace_x", name="w", metadata=None, group_id=None))
        proc.on_span_start(object())
        proc.on_span_end(NS(trace_id="trace_x", span_id="s", parent_id=None, span_data=NS(type="generation", usage="??"), error=None))
        proc.on_trace_end(None)
        proc.force_flush()
        proc.shutdown()
        self.assertTrue(any(isinstance(e, ZeroDivisionError) for e in errors))

    def test_split_model_reads_provider_prefixes(self):
        self.assertEqual(split_model("gpt-5-mini"), ("openai", "gpt-5-mini"))
        self.assertEqual(split_model("litellm/anthropic/claude-sonnet-4-5"), ("anthropic", "claude-sonnet-4-5"))
        self.assertEqual(split_model("gemini/gemini-2.5-flash"), ("google", "gemini-2.5-flash"))
        self.assertEqual(split_model("claude-haiku-4-5"), ("anthropic", "claude-haiku-4-5"))
        self.assertEqual(split_model("gpt-5", "azure"), ("azure", "gpt-5"))
        self.assertEqual(split_model("meta-llama/llama-4"), ("openai", "meta-llama/llama-4"))


if __name__ == "__main__":
    unittest.main()
