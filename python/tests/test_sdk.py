from __future__ import annotations

import asyncio
import re
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import lancelotwatch
from lancelotwatch import Lancelot, LancelotBlockedError, Usage, usage_from_anthropic, usage_from_openai

from helpers import (
    Recorder,
    anthropic_client,
    async_anthropic_client,
    async_openai_client,
    client,
    openai_client,
)


class UsageTest(unittest.TestCase):
    def test_openai_shapes(self):
        self.assertEqual(
            usage_from_openai(NS(prompt_tokens=100, completion_tokens=20, prompt_tokens_details=NS(cached_tokens=60))),
            Usage(100, 20, 60),
        )
        self.assertEqual(usage_from_openai({"input_tokens": 10, "output_tokens": 2, "input_tokens_details": {"cached_tokens": 4}}), Usage(10, 2, 4))
        self.assertEqual(usage_from_openai({"prompt_tokens": 7, "total_tokens": 7}), Usage(7, 0, 0))  # embeddings
        self.assertIsNone(usage_from_openai(None))
        self.assertIsNone(usage_from_openai({"foo": 1}))

    def test_openai_cache_writes(self):
        # OpenAI's own example: 12,000 input = 1,000 plain + 4,000 read + 3,000 (30m) + 4,000 (12h) written.
        u = usage_from_openai({
            "input_tokens": 12000, "output_tokens": 50,
            "input_tokens_details": {"cached_tokens": 4000, "cache_write_tokens": 7000,
                                     "cache_write_tokens_details": {"ttl_30m_tokens": 3000, "ttl_12h_tokens": 4000}},
        })
        self.assertEqual(u, Usage(12000, 50, 4000, 3000, 4000))
        # No split: every write is a 30-minute one.
        u = usage_from_openai(NS(input_tokens=15000, output_tokens=1, input_tokens_details=NS(cached_tokens=12000, cache_write_tokens=3000)))
        self.assertEqual(u, Usage(15000, 1, 12000, 3000, 0))
        # Chat Completions, when it reports writes.
        u = usage_from_openai({"prompt_tokens": 2000, "completion_tokens": 5, "prompt_tokens_details": {"cache_write_tokens": 1500}})
        self.assertEqual(u, Usage(2000, 5, 0, 1500, 0))

    def test_anthropic_adds_cache_reads_and_writes_back_into_the_prompt(self):
        u = usage_from_anthropic(
            {
                "input_tokens": 100,
                "output_tokens": 50,
                "cache_read_input_tokens": 2000,
                "cache_creation_input_tokens": 300,
                "cache_creation": {"ephemeral_5m_input_tokens": 200, "ephemeral_1h_input_tokens": 100},
            }
        )
        self.assertEqual(u, Usage(2400, 50, 2000, 200, 100))
        # Older responses: one total, counted as 5-minute writes.
        self.assertEqual(usage_from_anthropic(NS(input_tokens=10, output_tokens=5, cache_creation_input_tokens=40)), Usage(50, 5, 0, 40, 0))

    def test_bad_numbers_count_as_zero(self):
        self.assertEqual(usage_from_openai({"prompt_tokens": "lots", "completion_tokens": float("nan")}), Usage(0, 0, 0))


class TrackTest(unittest.TestCase):
    def test_batches_and_sends_the_wire_format(self):
        rec = Recorder()
        lc = client(rec)
        lc.track("cus_1", "OpenAI", "gpt-5-mini", 1200, 300, cached_input_tokens=800, feature="search", idempotency_key="chatcmpl_9")
        lc.track("cus_2", "anthropic", "claude-haiku-5-5", 10, 5)
        self.assertEqual(rec.requests, [], "nothing is sent until the flush")
        lc.flush()
        posts = [r for r in rec.requests if r["url"].endswith("/api/v1/events")]
        self.assertEqual(len(posts), 1)
        self.assertEqual(posts[0]["headers"]["Authorization"], "Bearer lc_test_abc")
        self.assertTrue(posts[0]["headers"]["User-Agent"].startswith("lancelot-python/"))
        first, second = posts[0]["json"]["events"]
        self.assertEqual(first["provider"], "openai")
        self.assertEqual(first["cached_input_tokens"], 800)
        self.assertEqual(first["feature"], "search")
        self.assertEqual(first["idempotency_key"], "chatcmpl_9")
        self.assertRegex(first["occurred_at"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$")
        self.assertNotIn("feature", second)
        lc.shutdown()

    def test_cache_writes_never_add_up_to_more_than_the_prompt(self):
        rec = Recorder()
        lc = client(rec)
        lc.track("c", "anthropic", "claude-haiku-5-5", 100, 1, cached_input_tokens=70, cache_write_tokens=50, cache_write_1h_tokens=50)
        lc.flush()
        e = rec.events()[0]
        self.assertEqual((e["cached_input_tokens"], e["cache_write_input_tokens"]), (70, 30))
        self.assertNotIn("cache_write_1h_input_tokens", e)

    def test_background_worker_sends_on_its_own(self):
        rec = Recorder()
        lc = client(rec, flush_interval=0.05)
        lc.track("c", "openai", "gpt-5", 1, 1)
        deadline = time.time() + 3
        while not rec.events() and time.time() < deadline:
            time.sleep(0.02)
        self.assertEqual(len(rec.events()), 1)
        lc.shutdown()

    def test_full_batches_are_sent_without_waiting(self):
        rec = Recorder()
        lc = client(rec, max_batch_size=3)
        for i in range(3):
            lc.track(f"c{i}", "openai", "gpt-5", 1, 1)
        deadline = time.time() + 3
        while len(rec.events()) < 3 and time.time() < deadline:
            time.sleep(0.02)
        self.assertEqual(len(rec.events()), 3)
        lc.shutdown()

    def test_a_429_keeps_events_and_waits_for_retry_after(self):
        rec = Recorder(statuses=[(429, {"retry-after": "1"})])
        errors = []
        lc = client(rec, on_error=errors.append)
        lc.track("c", "openai", "gpt-5", 1, 1)
        lc.flush()
        self.assertEqual(len(rec.requests), 1)
        lc.flush()
        self.assertEqual(len(rec.requests), 1, "no retry before Retry-After")
        time.sleep(1.05)
        lc.flush()
        self.assertEqual(len(rec.requests), 2)
        self.assertEqual(len(rec.events()), 2, "the same event, sent again")
        self.assertTrue(any("429" in str(e) for e in errors))

    def test_network_failures_never_raise_and_keep_events(self):
        calls = []

        def broken(*args):
            calls.append(1)
            raise OSError("connection refused")

        errors = []
        lc = Lancelot("lc_test_x", transport=broken, on_error=errors.append, flush_interval=60)
        lc.track("c", "openai", "gpt-5", 1, 1)
        lc.flush()  # must not raise
        self.assertEqual(len(calls), 3, "two retries")
        self.assertEqual(len(errors), 1)
        self.assertEqual(len(lc._queue), 1, "kept for the next flush")

    def test_disabled_or_keyless_clients_send_nothing(self):
        rec = Recorder()
        for lc in (Lancelot("lc_test_x", disabled=True, transport=rec), Lancelot(None, transport=rec, on_error=lambda e: None)):
            lc.track("c", "openai", "gpt-5", 1, 1)
            lc.flush()
        self.assertEqual(rec.requests, [])

    def test_track_with_junk_never_raises(self):
        lc = client(Recorder())
        lc.track("c", "openai", "gpt-5", "x", None)  # type: ignore[arg-type]
        lc.track("", "openai", "gpt-5", 1, 1)
        lc.track("c", None, "gpt-5", 1, 1)  # type: ignore[arg-type]


class WrapOpenAITest(unittest.TestCase):
    def test_reports_chat_completion_usage_with_the_resolved_model(self):
        rec = Recorder()
        lc = client(rec)
        oa = openai_client()
        wrapped = lc.wrap_openai(oa, customer_id="cus_1", feature="chat")
        res = wrapped.chat.completions.create(model="gpt-5-mini", messages=[])
        self.assertEqual(res.id, "chatcmpl_1", "the response is returned untouched")
        lc.flush()
        (e,) = rec.events()
        self.assertEqual((e["customer_id"], e["model"], e["input_tokens"], e["output_tokens"], e["feature"]), ("cus_1", "gpt-5-mini", 120, 30, "chat"))
        self.assertEqual(e["idempotency_key"], "chatcmpl_1")

    def test_everything_else_passes_through(self):
        oa = openai_client()
        wrapped = lancelotwatch.wrap_openai(client(Recorder()), oa)
        self.assertEqual(wrapped.models.list(), ["gpt-5"])
        self.assertEqual(wrapped.api_key, "sk-test")
        wrapped.api_key = "sk-new"
        self.assertEqual(oa.api_key, "sk-new")

    def test_streams_ask_for_usage_and_report_after_iteration(self):
        rec = Recorder()
        lc = client(rec)
        oa = openai_client()
        wrapped = lc.wrap_openai(oa, customer_id=lambda p: p["metadata"]["uid"])
        stream = wrapped.chat.completions.create(model="gpt-5-mini", messages=[], stream=True, metadata={"uid": "cus_s"})
        self.assertEqual(oa.chat.completions.calls[0]["stream_options"], {"include_usage": True})
        text = "".join(c.choices[0].delta.content for c in stream if c.choices)
        self.assertEqual(text, "Hi!")
        lc.flush()
        (e,) = rec.events()
        self.assertEqual((e["customer_id"], e["input_tokens"], e["output_tokens"], e["idempotency_key"]), ("cus_s", 50, 7, "chatcmpl_s"))

    def test_user_param_is_the_fallback_customer(self):
        rec = Recorder()
        lc = client(rec)
        lc.wrap_openai(openai_client()).chat.completions.create(model="gpt-5", messages=[], user="u_42")
        # Nobody named: since 0.3.0 it's still reported, as the organization's own spend.
        lc.wrap_openai(openai_client()).chat.completions.create(model="gpt-5", messages=[])
        lc.flush()
        self.assertEqual([e.get("customer_id") for e in rec.events()], ["u_42", None])

    def test_responses_create_and_stream_helper(self):
        rec = Recorder()
        lc = client(rec)
        wrapped = lc.wrap_openai(openai_client(), customer_id="cus_r")
        wrapped.responses.create(model="gpt-5", input="hi")
        with wrapped.responses.stream(model="gpt-5", input="hi") as stream:
            for _ in stream:
                pass
        lc.flush()
        a, b = rec.events()
        self.assertEqual((a["input_tokens"], a["cached_input_tokens"]), (900, 400))
        self.assertEqual((b["input_tokens"], b["output_tokens"], b["idempotency_key"]), (10, 5, "resp_2"))

    def test_async_client_create_and_stream(self):
        rec = Recorder()
        lc = client(rec)
        wrapped = lc.wrap_openai(async_openai_client(), customer_id="cus_a")

        async def run():
            await wrapped.chat.completions.create(model="gpt-5-mini", messages=[])
            stream = await wrapped.chat.completions.create(model="gpt-5-mini", messages=[], stream=True)
            async for _ in stream:
                pass
            await lc.aflush()

        asyncio.run(run())
        a, b = rec.events()
        self.assertEqual((a["input_tokens"], b["input_tokens"], b["output_tokens"]), (120, 50, 7))


class WrapAnthropicTest(unittest.TestCase):
    def test_messages_create_counts_cache_reads_and_writes(self):
        rec = Recorder()
        lc = client(rec)
        lc.wrap_anthropic(anthropic_client(), customer_id="cus_1").messages.create(model="claude-haiku-5-5", max_tokens=10, messages=[])
        lc.flush()
        (e,) = rec.events()
        self.assertEqual((e["input_tokens"], e["cached_input_tokens"], e["cache_write_input_tokens"]), (800, 500, 100))

    def test_raw_stream_accumulates_message_start_and_message_delta(self):
        rec = Recorder()
        lc = client(rec)
        stream = lc.wrap_anthropic(anthropic_client(), customer_id="cus_s").messages.create(model="x", max_tokens=10, messages=[], stream=True)
        for _ in stream:
            pass
        lc.flush()
        (e,) = rec.events()
        self.assertEqual((e["model"], e["input_tokens"], e["cached_input_tokens"], e["output_tokens"]), ("claude-sonnet-5-5", 1300, 1000, 60))

    def test_stream_helper_reports_even_when_read_through_text_stream(self):
        rec = Recorder()
        lc = client(rec)
        with lc.wrap_anthropic(anthropic_client(), customer_id="cus_t").messages.stream(model="x", max_tokens=10, messages=[]) as stream:
            self.assertEqual("".join(stream.text_stream), "Hello")
        lc.flush()
        (e,) = rec.events()
        self.assertEqual((e["input_tokens"], e["output_tokens"]), (1300, 60))

    def test_get_final_message_reports_once(self):
        rec = Recorder()
        lc = client(rec)
        with lc.wrap_anthropic(anthropic_client(), customer_id="cus_f").messages.stream(model="x", max_tokens=10, messages=[]) as stream:
            stream.get_final_message()
        lc.flush()
        self.assertEqual(len(rec.events()), 1)

    def test_metadata_user_id_is_the_fallback_customer_and_beta_is_wrapped(self):
        rec = Recorder()
        lc = client(rec)
        lc.wrap_anthropic(anthropic_client()).beta.messages.create(model="x", max_tokens=1, messages=[], metadata={"user_id": "u_7"})
        lc.flush()
        self.assertEqual(rec.events()[0]["customer_id"], "u_7")

    def test_async_client_and_async_stream_helper(self):
        rec = Recorder()
        lc = client(rec)
        wrapped = lc.wrap_anthropic(async_anthropic_client(), customer_id="cus_a")

        async def run():
            await wrapped.messages.create(model="claude-haiku-5-5", max_tokens=1, messages=[])
            async with wrapped.messages.stream(model="x", max_tokens=1, messages=[]) as stream:
                async for _ in stream:
                    pass
            await lc.aflush()

        asyncio.run(run())
        a, b = rec.events()
        self.assertEqual((a["input_tokens"], b["input_tokens"], b["output_tokens"]), (200, 1300, 60))


class FlagsTest(unittest.TestCase):
    def flagged(self, flags, **kw):
        rec = Recorder(flags={"flags": flags})
        lc = client(rec, enable_flags=True, flags_interval=3600, **kw)
        lc.refresh_flags()
        return rec, lc

    def test_paused_customers_are_blocked_when_enforced_and_unknown_ones_allowed(self):
        rec, lc = self.flagged([{"customer_id": "cus_bad", "paused": True}])
        oa = openai_client()
        wrapped = lc.wrap_openai(oa, customer_id=lambda p: p.get("user"))
        with self.assertRaises(LancelotBlockedError) as cm:
            wrapped.chat.completions.create(model="gpt-5", messages=[], user="cus_bad")
        self.assertEqual((cm.exception.customer_id, cm.exception.reason), ("cus_bad", "paused"))
        self.assertEqual(oa.chat.completions.calls, [], "the model was never called")
        wrapped.chat.completions.create(model="gpt-5", messages=[], user="cus_new")
        # Not enforced: flags are only read.
        lc.wrap_openai(openai_client(), customer_id="cus_bad", enforce_flags=False).chat.completions.create(model="gpt-5", messages=[])
        lc.shutdown()

    def test_throttle_is_a_calls_per_minute_limit_not_a_block(self):
        _, lc = self.flagged([{"customer_id": "cus_t", "throttled": True, "throttle_cpm": 3}])
        wrapped = lc.wrap_openai(openai_client(), customer_id="cus_t")
        for _ in range(3):
            wrapped.chat.completions.create(model="gpt-5", messages=[])
        with self.assertRaises(LancelotBlockedError) as cm:
            wrapped.chat.completions.create(model="gpt-5", messages=[])
        self.assertEqual(cm.exception.reason, "throttled")
        self.assertEqual(lc.get_flags("cus_t").throttle_cpm, 3)
        lc.shutdown()

    def test_model_swap_replaces_only_the_approved_model_only_for_that_customer(self):
        _, lc = self.flagged([{"customer_id": "cus_w", "downgrade": {"from_model": "claude-opus-5-5", "to_model": "claude-haiku-5-5"}}])
        a = anthropic_client()
        lc.wrap_anthropic(a, customer_id="cus_w").messages.create(model="claude-opus-5-5", max_tokens=1, messages=[])
        lc.wrap_anthropic(a, customer_id="cus_w").messages.create(model="claude-sonnet-5-5", max_tokens=1, messages=[])
        lc.wrap_anthropic(a, customer_id="cus_other").messages.create(model="claude-opus-5-5", max_tokens=1, messages=[])
        self.assertEqual([c["model"] for c in a.messages.calls], ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"])
        self.assertEqual(lc.model_for("cus_w", "claude-opus-5-5"), "claude-haiku-5-5")
        lc.shutdown()

    def test_answer_cap_lowers_max_tokens_for_that_customer_only(self):
        _, lc = self.flagged([{"customer_id": "cus_long", "max_output_tokens": 2048}])
        a = anthropic_client()
        w = lc.wrap_anthropic(a, customer_id=lambda p: p.get("metadata", {}).get("user_id"))
        w.messages.create(model="claude-sonnet-5-5", max_tokens=8000, messages=[], metadata={"user_id": "cus_long"})
        w.messages.create(model="claude-sonnet-5-5", max_tokens=500, messages=[], metadata={"user_id": "cus_long"})
        w.messages.create(model="claude-sonnet-5-5", max_tokens=8000, messages=[], thinking={"type": "adaptive"}, metadata={"user_id": "cus_long"})
        w.messages.create(model="claude-sonnet-5-5", max_tokens=8000, messages=[], metadata={"user_id": "cus_other"})
        self.assertEqual([c["max_tokens"] for c in a.messages.calls], [2048, 500, 8000, 8000])
        self.assertEqual(lc.output_cap_for("cus_long"), 2048)
        lc.shutdown()

    def test_answer_cap_on_openai_skips_reasoning_models_and_embeddings(self):
        from lancelotwatch._wrap import cap_output

        chat = ("chat", "completions", "create")
        self.assertEqual(cap_output("openai", chat, {"model": "gpt-4.1", "max_tokens": 4000}, 1024)["max_tokens"], 1024)
        self.assertEqual(cap_output("openai", chat, {"model": "gpt-4.1"}, 1024)["max_completion_tokens"], 1024)
        self.assertNotIn("max_completion_tokens", cap_output("openai", chat, {"model": "o4-mini"}, 1024))
        self.assertEqual(cap_output("openai", ("responses", "create"), {"model": "gpt-4.1"}, 1024)["max_output_tokens"], 1024)
        self.assertNotIn("max_output_tokens", cap_output("openai", ("responses", "create"), {"model": "gpt-5", "reasoning": {"effort": "low"}}, 1024))
        self.assertEqual(cap_output("openai", ("embeddings", "create"), {"model": "e"}, 1024), {"model": "e"})

    def test_flag_errors_fail_open(self):
        def down(*args):
            raise OSError("down")

        lc = Lancelot("lc_test_x", transport=down, on_error=lambda e: None, enable_flags=True, flags_interval=3600, flush_interval=60)
        lc.refresh_flags()
        lc.assert_allowed("anyone")
        lc.shutdown()

    def test_a_runaway_customer_is_stopped_and_lancelot_is_told(self):
        rec, lc = self.flagged([], breaker={"max_calls_per_minute": 3, "cooldown_seconds": 60})
        wrapped = lc.wrap_openai(openai_client(), customer_id="cus_loop")
        for _ in range(4):  # the 4th call in a minute trips the stop
            wrapped.chat.completions.create(model="gpt-5", messages=[])
        with self.assertRaises(LancelotBlockedError) as cm:
            wrapped.chat.completions.create(model="gpt-5", messages=[])
        self.assertEqual(cm.exception.reason, "runaway")
        deadline = time.time() + 3
        while not any(r["url"].endswith("/api/v1/signals") for r in rec.requests) and time.time() < deadline:
            time.sleep(0.02)
        sig = next(r for r in rec.requests if r["url"].endswith("/api/v1/signals"))["json"]["signals"][0]
        self.assertEqual((sig["kind"], sig["customer_id"], sig["detail"]["trigger"]), ("runaway", "cus_loop", "calls"))
        lc.shutdown()


class PackageTest(unittest.TestCase):
    def test_version_matches_pyproject(self):
        text = (Path(__file__).resolve().parent.parent / "pyproject.toml").read_text()
        self.assertEqual(re.search(r'^version = "([^"]+)"', text, re.M).group(1), lancelotwatch.__version__)

    def test_shared_instance(self):
        self.assertIs(lancelotwatch.lancelot(disabled=True), lancelotwatch.lancelot())


if __name__ == "__main__":
    unittest.main()
