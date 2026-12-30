"""Google's Gen AI SDK on a fake Gemini API: every request it sends is recorded once,
including the ones its function-calling loop sends inside a single generate_content(),
and the ones chats send. Mirrors the Node SDK's tests."""

from __future__ import annotations

import asyncio
import json
import unittest
from typing import Any, Dict, List

from lancelotwatch import LancelotBlockedError
from lancelotwatch._authorize import GEMINI_THINKING_ALLOWANCE, describe_gemini
from lancelotwatch._usage import usage_from_gemini
from lancelotwatch._wrap import cap_output

from test_authorize import REFUSE, Api, allow, new_lc

try:
    from google import genai
    from google.genai import types

    try:
        import httpx2 as httpx  # type: ignore[import-not-found]
    except ImportError:
        import httpx  # type: ignore[no-redef]
    INSTALLED = True
except ImportError:
    INSTALLED = False

USAGE = {"promptTokenCount": 100, "candidatesTokenCount": 20, "thoughtsTokenCount": 30, "cachedContentTokenCount": 40, "totalTokenCount": 150}


class Gemini:
    """A fake Gemini API. `tool_turns` answers that many requests with a function call first."""

    def __init__(self) -> None:
        self.sent = 0
        self.tool_turns = 0

    def answer(self, request: Any) -> Any:
        self.sent += 1
        tool = self.tool_turns > 0
        self.tool_turns -= 1
        parts = [{"functionCall": {"name": "add", "args": {"a": 1}}}] if tool else [{"text": "hi"}]

        def reply(**x: Any) -> Dict[str, Any]:
            return {"candidates": [{"content": {"role": "model", "parts": parts}, "index": 0, **x}], "modelVersion": "gemini-2.5-flash", "responseId": f"r{self.sent}"}

        if not request.url.path.endswith(":streamGenerateContent"):
            return httpx.Response(200, json={**reply(finishReason="STOP"), "usageMetadata": USAGE})
        chunks = [
            {**reply(), "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 5, "totalTokenCount": 105}},
            {**reply(finishReason="STOP"), "usageMetadata": USAGE},
        ]
        return httpx.Response(200, text="".join(f"data: {json.dumps(c)}\n\n" for c in chunks), headers={"content-type": "text/event-stream"})

    def client(self) -> Any:
        async def handle_async(request: Any) -> Any:
            return self.answer(request)

        options = types.HttpOptions(
            httpx_client=httpx.Client(transport=httpx.MockTransport(self.answer)),
            httpx_async_client=httpx.AsyncClient(transport=httpx.MockTransport(handle_async)),
            retry_options=types.HttpRetryOptions(attempts=1),
        )
        return genai.Client(api_key="x", http_options=options)


def add(a: int) -> int:
    """Adds one."""
    return a + 1


def events(api: Api) -> List[Dict[str, Any]]:
    return [e for s in api.sent if s["url"].endswith("/api/v1/events") for e in s["json"]["events"]]


def checks(api: Api) -> List[Dict[str, Any]]:
    return [s["json"] for s in api.sent if s["url"].endswith("/api/v1/authorize")]


@unittest.skipUnless(INSTALLED, "google-genai not installed")
class GeminiTest(unittest.TestCase):
    def setUp(self) -> None:
        self.net = Gemini()

    def wrapped(self, mode: str = "off", reply: Any = None) -> Any:
        self.api = Api([reply or allow()])
        self.lc = new_lc(self.api, mode)
        return self.lc.wrap_gemini(self.net.client(), customer_id="c1")

    def test_generate_content_is_recorded_with_thinking_as_output_and_cached_reads(self):
        client = self.wrapped()
        r = client.models.generate_content(model="gemini-2.5-flash", contents="hello")
        self.assertEqual(r.text, "hi")
        target = lambda: object.__getattribute__(client.models, "_lc_target")  # noqa: E731
        self.assertIs(target(), target(), "one stand-in Models")
        self.lc.shutdown()
        [e] = events(self.api)
        self.assertEqual((e["provider"], e["model"], e["customer_id"]), ("google", "gemini-2.5-flash", "c1"))
        self.assertEqual((e["input_tokens"], e["output_tokens"], e["cached_input_tokens"]), (100, 50, 40))
        self.assertNotIn("cost_usd", e)  # priced by Lancelot from the tokens

    def test_a_stream_is_recorded_once_with_the_final_usage(self):
        client = self.wrapped()
        text = "".join(c.text or "" for c in client.models.generate_content_stream(model="models/gemini-2.5-flash", contents="hello"))
        self.assertEqual(text, "hihi")
        self.lc.shutdown()
        [e] = events(self.api)
        self.assertEqual((e["model"], e["output_tokens"]), ("gemini-2.5-flash", 50))

    def test_each_request_automatic_function_calling_sends_is_recorded(self):
        client = self.wrapped()
        self.net.tool_turns = 2
        r = client.models.generate_content(model="gemini-2.5-flash", contents="add", config=types.GenerateContentConfig(tools=[add]))
        self.assertEqual(r.text, "hi")
        self.lc.shutdown()
        self.assertEqual(self.net.sent, 3)
        self.assertEqual(len(events(self.api)), 3, "one event per request, not one per generate_content()")

    def test_chats_send_through_the_wrapped_client(self):
        client = self.wrapped()
        chat = client.chats.create(model="gemini-2.5-flash")
        chat.send_message("one")
        for _ in chat.send_message_stream("two"):
            pass
        self.lc.shutdown()
        self.assertEqual(self.net.sent, 2)
        self.assertEqual([e["customer_id"] for e in events(self.api)], ["c1", "c1"])

    def test_the_async_client_and_its_chats(self):
        client = self.wrapped()

        async def go() -> None:
            await client.aio.models.generate_content(model="gemini-2.5-flash", contents="hello")
            async for _ in await client.aio.models.generate_content_stream(model="gemini-2.5-flash", contents="hello"):
                pass
            self.net.tool_turns = 1
            await client.aio.models.generate_content(model="gemini-2.5-flash", contents="add", config=types.GenerateContentConfig(tools=[add]))
            chat = client.aio.chats.create(model="gemini-2.5-flash")
            await chat.send_message("one")

        asyncio.run(go())
        self.lc.shutdown()
        self.assertEqual(self.net.sent, 5)
        self.assertEqual(len(events(self.api)), 5)
        self.assertTrue(all(e["output_tokens"] == 50 for e in events(self.api)))

    def test_shadow_checks_each_request_with_its_ceiling_and_the_event_carries_its_key(self):
        client = self.wrapped("shadow")
        config = {"max_output_tokens": 300, "thinking_config": {"thinking_budget": 200}}
        client.models.generate_content(model="gemini-2.5-flash", contents="hello", config=config)
        self.lc.shutdown()
        [c] = checks(self.api)
        self.assertEqual((c["provider"], c["model"], c.get("unbounded_reason"), c["max_output_tokens"]), ("google", "gemini-2.5-flash", None, 500))
        [e] = events(self.api)
        self.assertEqual(e["authorization_key"], c["key"])

    def test_each_request_of_the_function_calling_loop_is_checked_with_its_declarations(self):
        client = self.wrapped("shadow")
        self.net.tool_turns = 1
        config = types.GenerateContentConfig(tools=[add], max_output_tokens=300)
        client.models.generate_content(model="gemini-3.1-pro-preview", contents="add", config=config)
        self.lc.shutdown()
        first, second = checks(self.api)
        for c in (first, second):
            self.assertEqual((c.get("unbounded_reason"), c["tools"], c["max_output_tokens"]), (None, True, 300 + GEMINI_THINKING_ALLOWANCE))
        self.assertGreater(first["input_bytes"], len("Adds one."), "the function's declaration is measured")
        self.assertGreater(second["input_bytes"], first["input_bytes"], "the second request carries the call and its result")

    def test_enforce_sends_nothing_that_was_refused_and_refuses_what_it_cant_check(self):
        client = self.wrapped("enforce", REFUSE)
        with self.assertRaises(LancelotBlockedError) as refused:
            client.models.generate_content(model="gemini-2.5-flash", contents="hello")
        self.assertEqual(refused.exception.reason, "authorization_refused")
        self.assertEqual(self.net.sent, 0)
        with self.assertRaises(LancelotBlockedError) as unsupported:
            client.models.embed_content(model="gemini-embedding-001", contents="hi")
        self.assertEqual(unsupported.exception.reason, "authorization_unsupported")
        self.lc.shutdown()

        allowed = self.wrapped("enforce")
        allowed.models.generate_content(model="gemini-2.5-flash", contents="hello")
        self.lc.shutdown()
        self.assertEqual(self.net.sent, 1)
        self.assertEqual(len(events(self.api)), 1)


class GeminiUnitTest(unittest.TestCase):
    def test_usage_and_vertex_provisioned_throughput(self):
        u = usage_from_gemini({"promptTokenCount": 10, "toolUsePromptTokenCount": 5, "candidatesTokenCount": 2, "thoughtsTokenCount": 3})
        self.assertEqual((u.input_tokens, u.output_tokens, u.cached_input_tokens, u.reported_cost_usd), (15, 5, 0, None))
        self.assertEqual(usage_from_gemini({"prompt_token_count": 10, "candidates_token_count": 2, "traffic_type": "PROVISIONED_THROUGHPUT"}).reported_cost_usd, 0.0)
        self.assertIsNone(usage_from_gemini({}))
        self.assertIsNone(usage_from_gemini(None))

    def test_a_requests_ceiling_and_what_leaves_it_unbounded(self):
        def d(config: Any, contents: Any = "hello", **extra: Any) -> Dict[str, Any]:
            return describe_gemini({"model": "models/gemini-3-flash-preview", "contents": contents, "config": config, **extra})

        plain = d({"max_output_tokens": 100, "system_instruction": "be brief", "temperature": 0.2, "labels": {"team": "a"}, "http_options": {"timeout": 5}})
        self.assertEqual({**plain, "input_bytes": 0}, {
            "provider": "google", "model": "gemini-3-flash-preview", "input_bytes": 0, "images": 0, "messages": 2, "tools": False,
            "max_output_tokens": 100 + GEMINI_THINKING_ALLOWANCE,
        })  # fmt: skip
        self.assertGreaterEqual(plain["input_bytes"], len("hello") + len("be brief"))
        self.assertEqual(d({"maxOutputTokens": 100, "thinkingConfig": {"thinkingBudget": 0}})["max_output_tokens"], 100)
        self.assertEqual(d({"max_output_tokens": 100, "thinking_config": {"thinking_budget": -1}})["max_output_tokens"], 100 + GEMINI_THINKING_ALLOWANCE)
        self.assertNotIn("max_output_tokens", d({}))
        self.assertNotIn("unbounded_reason", d({"max_output_tokens": 100, "service_tier": "flex"}))

        image = {"inline_data": {"mime_type": "image/png", "data": "A" * 100_000}}
        with_image = d({"max_output_tokens": 10}, [{"role": "user", "parts": [{"text": "what is this"}, image, {"file_data": {"mime_type": "image/jpeg", "file_uri": "gs://b/x.jpg"}}]}])
        self.assertEqual((with_image["images"], with_image.get("unbounded_reason")), (2, None))
        self.assertLess(with_image["input_bytes"], 1_000)
        for part, reason in (
            ({"inline_data": {"mime_type": "application/pdf", "data": "x"}}, "documents"),
            ({"file_data": {"file_uri": "https://x/y"}}, "documents"),
            ({"inlineData": {"mimeType": "audio/mp3", "data": "x"}}, "audio"),
            ({"file_data": {"mime_type": "video/mp4", "file_uri": "gs://b/v.mp4"}}, "video"),
        ):
            self.assertEqual(d({"max_output_tokens": 10}, [part]).get("unbounded_reason"), reason, part)
        for config, reason in (
            ({"tools": [{"google_search": {}}]}, "server_tools"),
            ({"tools": [{"codeExecution": {}}]}, "server_tools"),
            ({"tools": [{"function_declarations": [{"name": "f"}], "google_maps": {}}]}, "server_tools"),
            ({"tools": [{"mcp_servers": [{"name": "m"}]}]}, "mcp_servers"),
            ({"cached_content": "cachedContents/abc"}, "cached_content"),
            ({"candidate_count": 2}, "candidate_count"),
            ({"service_tier": "priority"}, "service_tier"),
            ({"response_modalities": ["TEXT", "AUDIO"]}, "output_modalities"),
            ({"speech_config": {"voice_config": {}}}, "speech_config"),
            ({"continuation_token": "t"}, "continuation_token"),
            ({"somethingNew": 1}, "something_new"),
        ):
            self.assertEqual(d({"max_output_tokens": 10, **config}).get("unbounded_reason"), reason, config)
        self.assertNotIn("unbounded_reason", d({"max_output_tokens": 10, "tools": [{"function_declarations": [{"name": "f"}]}]}))
        self.assertEqual(d({"max_output_tokens": 10, "tools": [add]})["unbounded_reason"], "automatic_function_calling")
        self.assertEqual(d({"max_output_tokens": 10}, other=1)["unbounded_reason"], "other")
        if INSTALLED:
            typed = types.GenerateContentConfig(max_output_tokens=10, tools=[types.Tool(google_search=types.GoogleSearch())])
            self.assertEqual(d(typed)["unbounded_reason"], "server_tools")
            if "service_tier" in types.GenerateContentConfig.model_fields:  # newer than google-genai 1.x
                self.assertEqual(d(types.GenerateContentConfig(max_output_tokens=10, service_tier="priority"))["unbounded_reason"], "service_tier")
                self.assertEqual(d(types.GenerateContentConfig(max_output_tokens=10, service_tier="flex")).get("unbounded_reason"), None)

    def test_an_sdk_without_per_request_methods_is_observed_at_its_public_ones(self):
        class Models:
            def generate_content(self, **kw: Any) -> Any:
                return {"usage_metadata": {"prompt_token_count": 7, "candidates_token_count": 3}, "model_version": "gemini-3-flash-preview"}

        class Client:
            models = Models()

        api = Api([allow()])
        lc = new_lc(api, "off")
        lc.wrap_gemini(Client()).models.generate_content(model="gemini-3-flash-preview", contents="x")
        lc.shutdown()
        [e] = events(api)
        self.assertEqual((e["input_tokens"], e["model"]), (7, "gemini-3-flash-preview"))

    def test_the_answer_length_cap_leaves_calls_that_think_alone(self):
        path = ("models", "generate_content")

        def p(config: Any = None) -> Dict[str, Any]:
            return {"model": "gemini-2.5-flash", "contents": "x", **({"config": config} if config is not None else {})}

        off = {"thinking_config": {"thinking_budget": 0}}
        self.assertEqual(cap_output("google", path, p(), 100), p())
        self.assertEqual(cap_output("google", path, p({"max_output_tokens": 500}), 100), p({"max_output_tokens": 500}))
        self.assertEqual(cap_output("google", path, p({**off, "max_output_tokens": 500}), 100), p({**off, "max_output_tokens": 100}))
        self.assertEqual(cap_output("google", path, p({**off, "max_output_tokens": 50}), 100), p({**off, "max_output_tokens": 50}))
        self.assertEqual(cap_output("google", path, p({"thinkingConfig": {"thinkingBudget": 0}, "maxOutputTokens": 500}), 100)["config"]["maxOutputTokens"], 100)
        if INSTALLED:
            config = types.GenerateContentConfig(thinking_config=types.ThinkingConfig(thinking_budget=0), max_output_tokens=500)
            self.assertEqual(cap_output("google", path, p(config), 100)["config"].max_output_tokens, 100)
            self.assertEqual(config.max_output_tokens, 500, "the caller's config is left as it was")


if __name__ == "__main__":
    unittest.main()
