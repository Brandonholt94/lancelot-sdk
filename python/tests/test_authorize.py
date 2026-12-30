"""Spending authorization (pilot): shadow and enforce, against a fake Lancelot API.
Mirrors the Node SDK's authorize.test.ts, plus the async clients."""

from __future__ import annotations

import asyncio
import json
import threading
import time
import unittest
from types import SimpleNamespace as NS
from typing import Any, Dict, List, Optional, Tuple, Union

import lancelotwatch
from lancelotwatch import LancelotBlockedError
from lancelotwatch._authorize import describe_anthropic

try:
    import anthropic

    try:
        import httpx2 as httpx  # the provider clients' HTTP library since 2026
    except ImportError:
        import httpx  # type: ignore[no-redef]
    INSTALLED = True
except ImportError:
    INSTALLED = False

Reply = Union[Tuple[int, Dict[str, Any]], str]  # (status, body), "hang" or "network"


class Api:
    """A Lancelot API that answers /authorize from a queue (the last answer repeats); everything else is accepted."""

    def __init__(self, replies: List[Reply], delay: float = 0.0, settle_failures: int = 0) -> None:
        self.replies = list(replies)
        self.delay = delay
        self.settle_failures = settle_failures
        self.sent: List[Dict[str, Any]] = []
        self.lock = threading.Lock()

    def __call__(self, method: str, url: str, headers: Dict[str, str], body: Optional[bytes], timeout: float):
        with self.lock:
            self.sent.append({"url": url, "json": json.loads(body) if body else None})
            if url.endswith("/api/v1/authorize"):
                reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
            elif url.endswith("/api/v1/settle") and self.settle_failures > 0:
                self.settle_failures -= 1
                return 503, {}, b"{}"
            else:
                return 202, {}, b'{"accepted":1}'
        if self.delay:
            time.sleep(self.delay)
        if reply == "network":
            raise OSError("connection refused")
        if reply == "hang":
            time.sleep(timeout)
            raise TimeoutError("timed out")
        status, j = reply  # type: ignore[misc]
        return status, {}, json.dumps(j).encode()

    def posts(self, path: str) -> List[Dict[str, Any]]:
        return [s["json"] for s in self.sent if s["url"].endswith(path)]

    def events(self) -> List[Dict[str, Any]]:
        return [e for b in self.posts("/api/v1/events") for e in b["events"]]

    def settlements(self) -> List[Dict[str, Any]]:
        return [s for b in self.posts("/api/v1/settle") for s in b["settlements"]]

    def outcomes(self) -> List[Dict[str, Any]]:
        return [o for b in self.posts("/api/v1/outcomes") for o in b["outcomes"]]


def allow(**extra: Any) -> Reply:
    return 200, {"decision": "allow", "authorization_id": "a1", "offline": "refuse", **extra}


REFUSE: Reply = (200, {
    "decision": "refuse", "reason": "budget", "detail": "agent day budget has $0.40 left",
    "limiting": {"scope_type": "agent", "period": "day"}, "offline": "refuse",
})  # fmt: skip


def new_lc(api: Api, mode: str, timeout: float = 1.5) -> lancelotwatch.Lancelot:
    return lancelotwatch.Lancelot(
        "lc_test_" + "x" * 32, base_url="https://lc.test", transport=api, authorization=mode,
        authorization_timeout=timeout, flush_interval=60, on_error=lambda e: None,
    )  # fmt: skip


class ProviderError(Exception):
    def __init__(self, status: int) -> None:
        super().__init__(f"provider {status}")
        self.status_code = status


def msg(**usage: int) -> NS:
    return NS(id="msg_1", model="claude-haiku-5-5", usage=NS(input_tokens=12, output_tokens=3, **usage))


class FakeMessages:
    def __init__(self, owner: "FakeAnthropic") -> None:
        self.owner = owner

    def create(self, **kw: Any) -> Any:
        self.owner.calls.append({"kw": kw, "max_retries": self.owner.max_retries})
        b = self.owner.behavior
        if isinstance(b, int):
            raise ProviderError(b)
        if b == "no_usage":
            return NS(id="msg_x", model="claude-haiku-5-5", usage=None)
        if kw.get("stream"):
            return Events(self.owner.events, fail_after=self.owner.fail_after)
        return msg()

    def stream(self, **kw: Any) -> Any:
        self.owner.calls.append({"kw": kw, "max_retries": self.owner.max_retries})
        return NS(__enter__=None)

    def count_tokens(self, **kw: Any) -> Any:
        self.owner.reached.append("count_tokens")
        return NS(input_tokens=5)


class FakeAnthropic:
    """Shaped like anthropic.Anthropic: resources, with_options() returning a copy."""

    def __init__(self, behavior: Any = "ok", events: Optional[List[Any]] = None, fail_after: bool = False, max_retries: int = 2, calls: Optional[list] = None) -> None:
        self.behavior = behavior
        self.events = events or []
        self.fail_after = fail_after
        self.max_retries = max_retries
        self.calls: List[Dict[str, Any]] = calls if calls is not None else []
        self.reached: List[str] = []
        self.messages = FakeMessages(self)
        hit = lambda name: (lambda *a, **k: self.reached.append(name) or msg())  # noqa: E731
        self.messages.batches = NS(create=hit("batch"), list=hit("list"))  # type: ignore[attr-defined]
        self.completions = NS(create=hit("completions"))
        self.beta = NS(
            messages=NS(create=hit("beta"), parse=hit("beta.parse"), tool_runner=hit("runner"), thread=hit("thread"), batches=NS(create=hit("beta.batch"))),
            sessions=NS(create=hit("session")),
        )
        self.models = NS(list=hit("models"))

    def with_options(self, **kw: Any) -> "FakeAnthropic":
        return FakeAnthropic(self.behavior, self.events, self.fail_after, kw.get("max_retries", self.max_retries), self.calls)


class AsyncFakeMessages:
    def __init__(self, owner: "AsyncFakeAnthropic") -> None:
        self.owner = owner

    async def create(self, **kw: Any) -> Any:
        self.owner.calls.append({"kw": kw, "max_retries": self.owner.max_retries})
        return msg()


class AsyncFakeAnthropic:
    def __init__(self, max_retries: int = 2, calls: Optional[list] = None) -> None:
        self.max_retries = max_retries
        self.calls: List[Dict[str, Any]] = calls if calls is not None else []
        self.messages = AsyncFakeMessages(self)

    def with_options(self, **kw: Any) -> "AsyncFakeAnthropic":
        return AsyncFakeAnthropic(kw.get("max_retries", self.max_retries), self.calls)


class Events:
    def __init__(self, events: List[Any], fail_after: bool = False) -> None:
        self._events = events
        self._fail = fail_after

    def __iter__(self):
        yield from self._events
        if self._fail:
            raise ConnectionError("connection reset")

    def close(self) -> None:
        pass


REQ = {"model": "claude-haiku-5-5", "max_tokens": 200, "messages": [{"role": "user", "content": "héllo"}]}
START = NS(type="message_start", message=NS(id="msg_st", model="claude-haiku-5-5", usage=NS(input_tokens=12, output_tokens=1)))
TEXT = NS(type="content_block_delta", delta=NS(type="text_delta", text="lots of generated text"))
DELTA = NS(type="message_delta", delta=NS(stop_reason="end_turn"), usage=NS(output_tokens=900))
STOP = NS(type="message_stop")


def blocked(reason: str):
    def check(e: BaseException) -> bool:
        return isinstance(e, LancelotBlockedError) and e.reason == reason

    return check


class DescribeTest(unittest.TestCase):
    def test_counts_bytes_and_images_never_content_and_flags_what_it_cant_bound(self):
        d = describe_anthropic({
            "model": "claude-haiku-5-5", "max_tokens": 100, "system": "sys",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "é"}, {"type": "image", "source": {"type": "base64", "data": "A" * 50_000}}]}],
        })  # fmt: skip
        self.assertEqual(d["images"], 1)
        self.assertEqual(d["max_output_tokens"], 100)
        self.assertNotIn("unbounded_reason", d)
        self.assertLess(d["input_bytes"], 1_000, "image bytes are not counted as text")
        self.assertNotIn("sys", json.dumps(d), "no request content in the description")
        why = lambda **extra: describe_anthropic({**REQ, **extra}).get("unbounded_reason")  # noqa: E731
        self.assertEqual(why(messages=[{"role": "user", "content": [{"type": "document", "source": {}}]}]), "documents")
        self.assertEqual(why(tools=[{"type": "web_search_20260209", "name": "web_search"}]), "server_tools")
        self.assertIsNone(why(tools=[{"name": "lookup", "input_schema": {}}]))
        self.assertNotIn("max_output_tokens", describe_anthropic({"model": "m", "messages": []}))
        # extra_body's model is the one the client sends: it is the one checked.
        self.assertEqual(describe_anthropic({"model": "m", "messages": [], "extra_body": {"model": "claude-opus-5"}})["model"], "claude-opus-5")
        # UTF-8 bytes, not escaped ASCII: "é" is 2 bytes.
        self.assertEqual(describe_anthropic({"model": "m", "messages": [{"content": "é"}]})["input_bytes"], len(json.dumps({"model": "m", "messages": [{"content": "é"}]}, ensure_ascii=False).encode()))

    def test_anything_that_could_cost_more_than_the_ceiling_is_unbounded(self):
        why = lambda **extra: describe_anthropic({**REQ, **extra}).get("unbounded_reason")  # noqa: E731
        self.assertEqual(why(speed="fast"), "fast_mode")
        self.assertEqual(why(inference_geo="us"), "inference_geo")
        self.assertEqual(why(fallbacks="default"), "fallbacks")
        self.assertEqual(why(thread={"id": "t"}), "thread")
        self.assertEqual(why(container="c"), "container")
        self.assertEqual(why(context_management={"edits": [{"type": "compact_20260112"}]}), "context_management")
        self.assertEqual(why(output_config={"task_budget": {"type": "tokens", "total": 1}}), "output_config.task_budget")
        self.assertEqual(why(something_new=1), "something_new", "a parameter newer than the SDK is never assumed safe")
        self.assertEqual(why(extra_body={"fallbacks": "default"}), "extra_body", "nor anything sent past the SDK's own parameters")
        self.assertEqual(why(messages=[{"role": "user", "content": [{"type": "image", "source": {"type": "new_kind", "id": "x"}}]}]), "image_source")
        # Ordinary requests stay bounded, and the client's own options don't count.
        self.assertIsNone(why(
            speed="standard", inference_geo="global", temperature=1, system="s", stream=True, thinking={"type": "adaptive"},
            tool_choice={"type": "auto"}, output_config={"effort": "high", "format": {"type": "json_schema", "schema": {}}},
            service_tier="auto", metadata={"user_id": "u"}, container=None, context_management={"edits": [{"type": "clear_tool_uses_20250919"}]},
            extra_headers={"x": "1"}, extra_query={"q": "1"}, timeout=5, extra_body={},
        ))  # fmt: skip

    def test_output_schemas_and_tool_inputs_are_counted_in_full(self):
        big = "x" * 100_000
        schema = describe_anthropic({**REQ, "output_config": {"format": {"type": "json_schema", "schema": {"description": big}}}})
        self.assertGreater(schema["input_bytes"], 100_000)
        self.assertTrue(schema["tools"], "structured output adds a system prompt")

        class Model:  # like a pydantic model passed to parse(output_format=...)
            @classmethod
            def model_json_schema(cls) -> Dict[str, Any]:
                return {"description": big}

        typed = describe_anthropic({**REQ, "output_format": Model})
        self.assertGreater(typed["input_bytes"], 100_000)
        self.assertTrue(typed["tools"])
        tool_use = {"type": "tool_use", "id": "t", "name": "draw", "input": {"type": "image", "source": {"type": "base64", "data": big}}}
        inp = describe_anthropic({**REQ, "messages": [{"role": "assistant", "content": [tool_use]}]})
        self.assertGreater(inp["input_bytes"], 100_000)
        self.assertEqual(inp["images"], 0)
        result = {"type": "tool_result", "tool_use_id": "t", "content": [{"type": "image", "source": {"type": "base64", "data": big}}]}
        r = describe_anthropic({**REQ, "messages": [{"role": "user", "content": [result]}]})
        self.assertEqual(r["images"], 1)
        self.assertLess(r["input_bytes"], 1_000)


class ShadowTest(unittest.TestCase):
    def test_the_call_never_waits_for_or_is_blocked_by_the_check_and_its_event_carries_the_key(self):
        api = Api([REFUSE], delay=0.15)
        lc = new_lc(api, "shadow")
        client = FakeAnthropic()
        wrapped = lc.wrap_anthropic(client, agent_id="researcher")
        started = time.monotonic()
        self.assertEqual(wrapped.messages.create(**REQ).id, "msg_1")
        self.assertLess(time.monotonic() - started, 0.1, "did not wait for the 150 ms check")
        self.assertEqual(client.calls[0]["max_retries"], 2, "shadow leaves the provider's retries alone")
        lc.shutdown()
        check = api.posts("/api/v1/authorize")[0]
        self.assertEqual(check["agent_id"], "researcher")
        self.assertIs(check["observe"], True)
        self.assertEqual(api.events()[0]["authorization_key"], check["key"])

    def test_settles_rejected_calls_at_zero_cuts_like_the_event_and_flush_waits_for_the_check(self):
        api = Api([allow()], delay=0.08)
        lc = new_lc(api, "shadow")
        with self.assertRaises(ProviderError):
            lc.wrap_anthropic(FakeAnthropic(400), agent_id="a" * 150).messages.create(**REQ)
        started = time.monotonic()
        lc.shutdown()
        self.assertGreaterEqual(time.monotonic() - started, 0.05, "the check was still on its way")
        check = api.posts("/api/v1/authorize")[0]
        self.assertEqual(len(check["agent_id"]), 100)
        self.assertEqual([(s["key"], s["cost_usd"]) for s in api.settlements()], [(check["key"], 0)])

    def test_stream_helper_goes_through(self):
        api = Api([allow()])
        lc = new_lc(api, "shadow")
        client = FakeAnthropic()
        lc.wrap_anthropic(client).messages.stream(**REQ)
        self.assertEqual(len(client.calls), 1)
        lc.shutdown()


class EnforceTest(unittest.TestCase):
    def test_allow_dispatches_once_with_provider_retries_off_and_the_event_settles_it(self):
        api = Api([allow()])
        lc = new_lc(api, "enforce")
        client = FakeAnthropic()
        lc.wrap_anthropic(client, agent_id="researcher").messages.create(**REQ)
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(client.calls[0]["max_retries"], 0)
        lc.shutdown()
        ev = api.events()[0]
        check = api.posts("/api/v1/authorize")[0]
        self.assertEqual(ev["authorization_key"], check["key"])
        self.assertIsInstance(ev["authorization_latency_ms"], int)
        self.assertNotIn("observe", check)
        self.assertEqual(api.settlements(), [], "the event is the settlement")

    def test_refuse_sends_nothing_and_a_run_records_a_refusal_not_a_failure(self):
        api = Api([REFUSE])
        lc = new_lc(api, "enforce")
        client = FakeAnthropic()
        wrapped = lc.wrap_anthropic(client)
        with self.assertRaises(LancelotBlockedError) as cm:
            with lc.run(agent_id="researcher", run_id="r1"):
                wrapped.messages.create(**REQ)
        e = cm.exception
        self.assertEqual(e.reason, "authorization_refused")
        self.assertEqual(e.detail, "agent day budget has $0.40 left")
        self.assertEqual(e.limiting["scope_type"], "agent")
        self.assertIn("this call was refused by a Lancelot spending check", str(e))
        self.assertEqual(client.calls, [])
        self.assertEqual(api.posts("/api/v1/authorize")[0]["run_id"], "r1")
        lc.shutdown()
        o = api.outcomes()[0]
        self.assertEqual((o["outcome"], o["label"]), ("abandoned", "refused_authorization_refused"))

    def test_a_retried_check_reuses_its_key_and_nonce(self):
        api = Api([(503, {"error": "unavailable"}), allow()])
        lc = new_lc(api, "enforce")
        client = FakeAnthropic()
        lc.wrap_anthropic(client).messages.create(**REQ)
        a, b = api.posts("/api/v1/authorize")
        self.assertEqual((a["key"], a["nonce"]), (b["key"], b["nonce"]))
        self.assertEqual(len(client.calls), 1)
        lc.shutdown()

    def test_a_key_whose_scope_cannot_authorize_is_reported_by_name(self):
        api = Api([(403, {"error": "insufficient_scope", "required": "runtime", "scope": "ingest"})])
        errors: List[str] = []
        lc = lancelotwatch.Lancelot(
            "lc_test_" + "x" * 32, base_url="https://lc.test", transport=api, authorization="enforce",
            authorization_timeout=1.5, flush_interval=60, on_error=lambda e: errors.append(str(e)),
        )  # fmt: skip
        client = FakeAnthropic()
        # Nothing has answered for this scope yet, so the call is refused rather than run unchecked.
        with self.assertRaises(LancelotBlockedError) as cm:
            lc.wrap_anthropic(client).messages.create(**REQ)
        self.assertEqual(cm.exception.reason, "authorization_unavailable")
        self.assertEqual(client.calls, [])
        # Asked once: a 403 is an answer about the key, not something to retry.
        self.assertEqual(len(api.posts("/api/v1/authorize")), 1)
        self.assertTrue(any("its scope is ingest and runtime is needed" in m for m in errors), errors)
        lc.shutdown()

    def test_no_answer_in_time_on_a_cold_start_refuses_and_releases(self):
        api = Api(["hang"])
        lc = new_lc(api, "enforce", timeout=0.2)
        client = FakeAnthropic()
        started = time.monotonic()
        with self.assertRaises(LancelotBlockedError) as cm:
            lc.wrap_anthropic(client).messages.create(**REQ)
        self.assertEqual(cm.exception.reason, "authorization_unavailable")
        self.assertLess(time.monotonic() - started, 1.0)
        self.assertEqual(client.calls, [])
        lc.shutdown()
        self.assertEqual(api.posts("/api/v1/authorize/release")[0]["key"], api.posts("/api/v1/authorize")[0]["key"])

    def test_a_best_effort_scope_runs_through_an_outage_once_lancelot_has_said_so(self):
        api = Api([allow(offline="allow"), "network"])
        lc = new_lc(api, "enforce", timeout=0.3)
        client = FakeAnthropic()
        wrapped = lc.wrap_anthropic(client, agent_id="a")
        wrapped.messages.create(**REQ)
        wrapped.messages.create(**REQ)
        self.assertEqual(len(client.calls), 2)
        # A different scope has had no answer yet: a cold start, so it refuses.
        with self.assertRaises(LancelotBlockedError) as cm:
            lc.wrap_anthropic(client, agent_id="b").messages.create(**REQ)
        self.assertEqual(cm.exception.reason, "authorization_unavailable")
        lc.shutdown()
        evs = api.events()
        self.assertEqual(len(evs), 2)
        second = api.posts("/api/v1/authorize")[1]["key"]
        self.assertEqual(evs[1]["authorization_key"], second, "if only the answer was lost, the grant still settles")
        self.assertNotIn(second, [r["key"] for r in api.posts("/api/v1/authorize/release")], "a call that runs is never released")

    def test_a_duplicate_or_changed_request_is_refused_before_dispatch(self):
        for decision in ("duplicate", "conflict"):
            api = Api([(409, {"decision": decision, "reason": "already_dispatched"})])
            lc = new_lc(api, "enforce")
            client = FakeAnthropic()
            with self.assertRaises(LancelotBlockedError) as cm:
                lc.wrap_anthropic(client).messages.create(**REQ)
            self.assertEqual((cm.exception.reason, cm.exception.detail), ("authorization_duplicate", decision))
            self.assertEqual(client.calls, [])
            lc.shutdown()

    def test_a_provider_rejection_settles_at_zero_and_a_failure_after_work_stays_open(self):
        api = Api([allow()])
        lc = new_lc(api, "enforce")
        with self.assertRaises(ProviderError):
            lc.wrap_anthropic(FakeAnthropic(400)).messages.create(**REQ)
        with self.assertRaises(ProviderError):
            lc.wrap_anthropic(FakeAnthropic(529)).messages.create(**REQ)
        lc.shutdown()
        keys = [c["key"] for c in api.posts("/api/v1/authorize")]
        self.assertEqual([(s["key"], s["cost_usd"]) for s in api.settlements()], [(keys[0], 0)])

    def test_a_response_with_no_usage_settles_at_the_maximum(self):
        api = Api([allow()])
        lc = new_lc(api, "enforce")
        lc.wrap_anthropic(FakeAnthropic("no_usage")).messages.create(**REQ)
        lc.shutdown()
        s = api.settlements()[0]
        self.assertEqual(s["key"], api.posts("/api/v1/authorize")[0]["key"])
        self.assertNotIn("cost_usd", s)

    def test_stream_helper_cant_wait_for_permission_and_is_refused(self):
        api = Api([allow()])
        lc = new_lc(api, "enforce")
        client = FakeAnthropic()
        with self.assertRaises(LancelotBlockedError) as cm:
            lc.wrap_anthropic(client).messages.stream(**REQ)
        self.assertEqual(cm.exception.reason, "authorization_unsupported")
        self.assertEqual(client.calls, [])
        self.assertEqual(api.posts("/api/v1/authorize"), [])
        lc.shutdown()

    def test_calls_that_cant_be_authorized_are_refused_and_a_copied_client_keeps_its_budgets(self):
        api = Api([REFUSE])
        lc = new_lc(api, "enforce")
        client = FakeAnthropic()
        c = lc.wrap_anthropic(client)
        for what, call in {
            "messages.batches.create": lambda: c.messages.batches.create(requests=[]),
            "completions.create": lambda: c.completions.create(prompt="x"),
            "beta.messages.tool_runner": lambda: c.beta.messages.tool_runner(**REQ),
            "beta.messages.thread": lambda: c.beta.messages.thread(**REQ),
            "beta.messages.batches.create": lambda: c.beta.messages.batches.create(requests=[]),
            "beta.sessions.create": lambda: c.beta.sessions.create(agent="a"),
        }.items():
            with self.subTest(what):
                with self.assertRaises(LancelotBlockedError) as cm:
                    call()
                self.assertEqual((cm.exception.reason, cm.exception.detail), ("authorization_unsupported", what))
        with self.assertRaises(LancelotBlockedError):
            c.with_options(timeout=1).messages.create(**REQ)
        with self.assertRaises(LancelotBlockedError):
            c.beta.messages.create(**REQ)
        self.assertEqual(client.reached, [])
        self.assertEqual(client.calls, [])
        # Calls that cost nothing pass through.
        c.messages.count_tokens(**REQ)
        c.messages.batches.list()
        c.models.list()
        self.assertEqual(client.reached, ["count_tokens", "list", "models"])
        lc.shutdown()
        # Shadow and off leave every method alone.
        shadow = new_lc(Api([allow()]), "shadow")
        other = FakeAnthropic()
        shadow.wrap_anthropic(other).beta.messages.tool_runner(**REQ)
        self.assertEqual(other.reached, ["runner"])
        shadow.shutdown()

    def test_a_failed_settlement_is_sent_again(self):
        api = Api([allow()], settle_failures=1)
        lc = new_lc(api, "enforce")
        with self.assertRaises(ProviderError):
            lc.wrap_anthropic(FakeAnthropic(400)).messages.create(**REQ)
        lc.shutdown()
        self.assertEqual(len(api.settlements()), 2)

    def test_a_request_with_something_it_cant_measure_is_refused(self):
        api = Api([allow()])
        lc = new_lc(api, "enforce")
        client = FakeAnthropic()
        with self.assertRaises(LancelotBlockedError) as cm:
            lc.wrap_anthropic(client).messages.create(**{**REQ, "system": object()})
        self.assertEqual(cm.exception.reason, "authorization_refused")
        self.assertEqual(client.calls, [])
        lc.shutdown()

    def test_a_generator_of_messages_is_measured_and_still_sent(self):
        api = Api([allow()])
        lc = new_lc(api, "enforce")
        client = FakeAnthropic()
        lc.wrap_anthropic(client).messages.create(**{**REQ, "messages": (m for m in REQ["messages"])})
        self.assertEqual(client.calls[0]["kw"]["messages"], REQ["messages"])
        self.assertEqual(api.posts("/api/v1/authorize")[0]["messages"], 1)
        lc.shutdown()


class StreamTest(unittest.TestCase):
    """Only a final usage figure settles a call exactly."""

    def run_stream(self, events: List[Any], stop_at: Any = None, fail_after: bool = False) -> Tuple[Dict[str, Any], List[Dict[str, Any]], str]:
        api = Api([allow()])
        lc = new_lc(api, "enforce")
        s = lc.wrap_anthropic(FakeAnthropic(events=events, fail_after=fail_after)).messages.create(**REQ, stream=True)
        try:
            for e in s:
                if e is stop_at:
                    s.close()
                    break
        except ConnectionError:
            pass
        lc.shutdown()
        return api.events()[0], api.settlements(), api.posts("/api/v1/authorize")[0]["key"]

    def test_read_to_the_end_settles_at_its_real_usage(self):
        ev, settled, key = self.run_stream([START, TEXT, DELTA, STOP])
        self.assertEqual(ev["authorization_key"], key)
        self.assertEqual(ev["output_tokens"], 900)
        self.assertEqual(settled, [])

    def test_stopped_early_settles_at_the_maximum_never_at_the_few_tokens_reported(self):
        ev, settled, key = self.run_stream([START, TEXT, TEXT, DELTA, STOP], stop_at=TEXT)
        self.assertEqual(ev["output_tokens"], 1, "the cost record keeps what was reported")
        self.assertNotIn("authorization_key", ev, "and doesn't settle the permission with it")
        self.assertEqual(len(settled), 1)
        self.assertEqual(settled[0]["key"], key)
        self.assertNotIn("cost_usd", settled[0])

    def test_stopped_after_its_final_usage_settles_exactly(self):
        ev, settled, key = self.run_stream([START, TEXT, DELTA, STOP], stop_at=DELTA)
        self.assertEqual(ev["authorization_key"], key)
        self.assertEqual(settled, [])

    def test_one_that_ends_quietly_or_breaks_settles_at_the_maximum(self):
        ev, settled, key = self.run_stream([START, TEXT])
        self.assertNotIn("authorization_key", ev)
        self.assertEqual(settled[0]["key"], key)
        ev, settled, key = self.run_stream([START, TEXT], fail_after=True)
        self.assertEqual(ev["output_tokens"], 1)
        self.assertEqual(settled[0]["key"], key)


class AsyncTest(unittest.TestCase):
    def test_enforce_waits_without_blocking_the_event_loop(self):
        api = Api([allow()], delay=0.1)
        lc = new_lc(api, "enforce")
        client = AsyncFakeAnthropic()
        wrapped = lc.wrap_anthropic(client, agent_id="a")

        async def main() -> float:
            ticks = 0

            async def ticker() -> None:
                nonlocal ticks
                while True:
                    await asyncio.sleep(0.01)
                    ticks += 1

            t = asyncio.ensure_future(ticker())
            res = await wrapped.messages.create(**REQ)
            t.cancel()
            self.assertEqual(res.id, "msg_1")
            return ticks

        self.assertGreater(asyncio.run(main()), 3, "the loop kept running while the check was out")
        self.assertEqual(client.calls[0]["max_retries"], 0)
        lc.shutdown()
        self.assertEqual(api.events()[0]["authorization_key"], api.posts("/api/v1/authorize")[0]["key"])

    def test_enforce_refuse_raises_when_awaited(self):
        api = Api([REFUSE])
        lc = new_lc(api, "enforce")
        client = AsyncFakeAnthropic()
        with self.assertRaises(LancelotBlockedError):
            asyncio.run(lc.wrap_anthropic(client).messages.create(**REQ))
        self.assertEqual(client.calls, [])
        lc.shutdown()


class ModeTest(unittest.TestCase):
    def test_off_by_default_without_an_api_key_and_for_an_unknown_mode(self):
        api = Api([REFUSE])
        lc = lancelotwatch.Lancelot("lc_test_" + "x" * 32, base_url="https://lc.test", transport=api, flush_interval=60)
        lc.wrap_anthropic(FakeAnthropic()).messages.create(**REQ)
        lc.shutdown()
        self.assertEqual(api.posts("/api/v1/authorize"), [])
        self.assertEqual(lancelotwatch.Lancelot(authorization="enforce", disabled=True).authorization_mode, "off")
        errors: List[Exception] = []
        bad = lancelotwatch.Lancelot("lc_test_x", authorization="strict", transport=api, on_error=errors.append)
        self.assertEqual(bad.authorization_mode, "off")
        self.assertTrue(errors)

    def test_an_existing_stop_inside_a_run_is_still_a_failure(self):
        api = Api([allow()])
        lc = new_lc(api, "shadow")
        with self.assertRaises(LancelotBlockedError):
            with lc.run(workflow="w"):
                raise LancelotBlockedError("c1", "paused")
        lc.shutdown()
        self.assertEqual(api.outcomes()[0]["outcome"], "failure")


@unittest.skipUnless(INSTALLED, "needs the anthropic package")
class RealClientTest(unittest.TestCase):
    """Through the real Anthropic client on a fake network: retries really are off, and every way in is checked."""

    def provider(self, statuses: List[int], is_async: bool = False) -> Tuple[Any, List[Any]]:
        seen: List[Any] = []

        def handle(request: Any) -> Any:
            seen.append(request)
            body = json.loads(request.content)
            status = statuses.pop(0) if statuses else 200
            if status != 200:
                return httpx.Response(status, json={"type": "error", "error": {"type": "overloaded_error", "message": "busy"}})
            message = {
                "id": f"msg_{len(seen)}", "type": "message", "role": "assistant", "model": body["model"],
                "content": [{"type": "text", "text": '{"a":1}'}], "stop_reason": "end_turn", "stop_sequence": None,
                "usage": {"input_tokens": 100, "output_tokens": 20},
            }  # fmt: skip
            return httpx.Response(200, json=message)

        http = (httpx.AsyncClient if is_async else httpx.Client)(transport=httpx.MockTransport(handle))
        cls = anthropic.AsyncAnthropic if is_async else anthropic.Anthropic
        return cls(api_key="x", http_client=http, max_retries=3), seen

    def test_an_enforced_call_is_sent_once_even_when_the_provider_is_overloaded(self):
        api = Api([allow()])
        lc = new_lc(api, "enforce")
        real, seen = self.provider([529, 529, 529])
        with self.assertRaises(anthropic.APIStatusError):
            lc.wrap_anthropic(real).messages.create(**REQ)
        self.assertEqual(len(seen), 1, "the client's own retries would each be a new billable attempt")
        lc.shutdown()

    def test_create_parse_and_raw_response_are_each_checked_and_settled_by_their_event(self):
        for is_async in (False, True):
            with self.subTest(is_async=is_async):
                api = Api([allow()])
                lc = new_lc(api, "enforce")
                real, seen = self.provider([], is_async)
                c = lc.wrap_anthropic(real, agent_id="a")

                async def go() -> None:
                    async def w(v: Any) -> Any:
                        return await v if asyncio.iscoroutine(v) or hasattr(v, "__await__") else v

                    await w(c.messages.create(**REQ))
                    await w(c.messages.parse(**REQ))
                    raw = await w(c.messages.with_raw_response.create(**REQ))
                    await w(raw.parse())

                asyncio.run(go())
                lc.shutdown()
                keys = [k["key"] for k in api.posts("/api/v1/authorize")]
                self.assertEqual(len(seen), 3)
                self.assertEqual(sorted(e["authorization_key"] for e in api.events()), sorted(keys))
                self.assertEqual(api.settlements(), [])

    def test_streaming_response_is_refused_under_enforce(self):
        lc = new_lc(Api([allow()]), "enforce")
        real, seen = self.provider([])
        with self.assertRaises(LancelotBlockedError) as cm:
            lc.wrap_anthropic(real).messages.with_streaming_response.create(**REQ)
        self.assertEqual(cm.exception.reason, "authorization_unsupported")
        self.assertEqual(seen, [])
        lc.shutdown()


if __name__ == "__main__":
    unittest.main()
