"""Spending authorization for OpenAI Chat Completions and Responses. Mirrors the Node SDK's tests."""

from __future__ import annotations

import asyncio
import json
import unittest
from typing import Any, List, Tuple

from lancelotwatch import LancelotBlockedError
from lancelotwatch._authorize import describe_openai

from test_authorize import REFUSE, Api, allow, new_lc

try:
    import openai
    import pydantic

    try:
        import httpx2 as httpx  # the provider clients' HTTP library since 2026
    except ImportError:
        import httpx  # type: ignore[no-redef]
    INSTALLED = True
except ImportError:
    INSTALLED = False

CHAT = ("chat", "completions", "create")
RESP = ("responses", "create")
API = "https://api.openai.com/v1/"
OM = {"model": "gpt-5-mini", "max_completion_tokens": 100, "messages": [{"role": "user", "content": "hi"}]}
RM = {"model": "gpt-5-mini", "max_output_tokens": 100, "input": "hi"}


class DescribeOpenAITest(unittest.TestCase):
    def test_chat_counts_bytes_and_images_never_content_and_multiplies_the_limit_by_n(self):
        params = {
            "model": "gpt-5.6-sol", "max_completion_tokens": 300, "n": 3,
            "messages": [
                {"role": "system", "content": "héllo"},
                {"role": "user", "content": [
                    {"type": "text", "text": "look"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 50_000, "detail": "high"}},
                ]},
            ],
        }  # fmt: skip
        d = describe_openai(CHAT, params, API)
        self.assertEqual((d["provider"], d["images"], d["messages"], d["max_output_tokens"]), ("openai", 1, 2, 900))
        self.assertNotIn("unbounded_reason", d)
        self.assertLess(d["input_bytes"], 1_000, "image data isn't counted as text")
        self.assertNotIn("héllo", json.dumps(d))
        self.assertEqual(describe_openai(CHAT, {**params, "max_completion_tokens": None, "max_tokens": 50, "n": None})["max_output_tokens"], 50)
        self.assertNotIn("max_output_tokens", describe_openai(CHAT, {**params, "max_completion_tokens": None}))

    def test_responses_count_items_instructions_and_images_and_structured_output_counts_as_tools(self):
        d = describe_openai(RESP, {
            "model": "gpt-5.6-sol", "instructions": "be brief", "max_output_tokens": 200,
            "text": {"format": {"type": "json_schema", "name": "z", "schema": {"type": "object"}}},
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": "hi"}, {"type": "input_image", "file_id": "file_1"}]},
                {"type": "function_call_output", "call_id": "c1", "output": "2"},
            ],
        }, API)  # fmt: skip
        self.assertEqual((d["images"], d["messages"], d["max_output_tokens"], d["tools"]), (1, 3, 200, True))
        self.assertNotIn("unbounded_reason", d)
        self.assertEqual(describe_openai(RESP, RM)["messages"], 1)

    def test_anything_that_could_cost_more_than_the_ceiling_is_unbounded(self):
        def part(p: Any) -> Any:
            return {**OM, "messages": [{"role": "user", "content": [p]}]}

        cases = [
            (CHAT, OM, None),
            (CHAT, {**OM, "service_tier": "flex"}, None),
            (CHAT, {**OM, "service_tier": "priority"}, "service_tier"),
            (CHAT, part({"type": "file", "file": {"file_id": "f"}}), "documents"),
            (CHAT, part({"type": "input_audio", "input_audio": {"data": "x", "format": "wav"}}), "audio"),
            (CHAT, part({"type": "image_url", "image_url": {}}), "image_source"),
            (CHAT, {**OM, "modalities": ["text", "audio"]}, "audio"),
            (CHAT, {**OM, "prediction": {"type": "content", "content": "x"}}, "prediction"),
            (CHAT, {**OM, "web_search_options": {}}, "server_tools"),
            (CHAT, {**OM, "tools": [{"type": "function", "function": {"name": "f"}}]}, None),
            (CHAT, {**OM, "messages": [{"role": "assistant", "audio": {"id": "audio_1"}}]}, "server_state"),
            (CHAT, {**OM, "extra_body": {"x": 1}}, "extra_body"),
            (CHAT, {**OM, "some_new_param": 1}, "some_new_param"),
            (RESP, RM, None),
            (RESP, {**RM, "tools": [{"type": "web_search"}]}, "server_tools"),
            (RESP, {**RM, "previous_response_id": "resp_1"}, "server_state"),
            (RESP, {**RM, "conversation": "conv_1"}, "server_state"),
            (RESP, {**RM, "prompt": {"id": "pmpt_1"}}, "stored_prompt"),
            (RESP, {**RM, "background": True}, "background"),
            (RESP, {**RM, "input": [{"type": "item_reference", "id": "msg_1"}]}, "server_state"),
            (RESP, {**RM, "input": [{"type": "reasoning", "id": "rs_1", "summary": []}]}, "server_state"),
            (RESP, {**RM, "input": [{"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "gAAAA"}]}, None),
            (RESP, {**RM, "input": [{"role": "user", "content": [{"type": "input_file", "file_id": "f"}]}]}, "documents"),
        ]
        for path, params, reason in cases:
            with self.subTest(params=params):
                self.assertEqual(describe_openai(path, params, API).get("unbounded_reason"), reason)
        self.assertEqual(describe_openai(CHAT, OM, "https://eu.api.openai.com/v1/").get("unbounded_reason"), "base_url")
        self.assertEqual(describe_openai(CHAT, OM, "https://api.openai.com.evil.example/v1").get("unbounded_reason"), "base_url")


    def test_openrouters_fallback_list_is_sent_and_capped_with_an_unknown_last(self):
        params = {**OM, "model": "openai/gpt-5", "extra_body": {"models": ["openai/gpt-5", " x-ai/grok-5 ", "", None, "x-ai/grok-5"]}}
        d = describe_openai(CHAT, params, "https://openrouter.ai/api/v1")
        self.assertEqual(d["fallback_models"], ["x-ai/grok-5"])
        self.assertEqual(d["unbounded_reason"], "base_url", "extra_body holding only models is read, not unbounded: the host decides")
        self.assertNotIn("fallback_models", describe_openai(CHAT, OM, API))
        many = [f"v/m{i}" for i in range(60)]
        long = describe_openai(CHAT, {**OM, "extra_body": {"models": many}}, API)
        self.assertEqual(len(long["fallback_models"]), 50)
        self.assertEqual(long["fallback_models"][-1], "unknown")
        self.assertNotIn("unbounded_reason", long)
        # With no model, OpenRouter serves the first of models.
        first = describe_openai(CHAT, {**OM, "model": None, "extra_body": {"models": ["openai/gpt-5", "x-ai/grok-5"]}}, API)
        self.assertEqual((first["model"], first["fallback_models"]), ("openai/gpt-5", ["x-ai/grok-5"]))
        # Vercel's providerOptions fallbacks, and an OpenRouter preset, which may carry its own list.
        gw = describe_openai(CHAT, {**OM, "extra_body": {"providerOptions": {"gateway": {"models": ["anthropic/claude-opus-5"]}}}}, API)
        self.assertEqual(gw["fallback_models"], ["anthropic/claude-opus-5"])
        self.assertEqual(describe_openai(CHAT, {**OM, "extra_body": {"preset": "@preset/email"}}, API)["fallback_models"], ["unknown"])
        self.assertEqual(describe_openai(CHAT, {**OM, "model": "openai/gpt-5@preset/email"}, API)["fallback_models"], ["unknown"])
        # extra_body's model is the one sent: it is the one checked.
        self.assertEqual(describe_openai(CHAT, {**OM, "extra_body": {"model": "gpt-5"}}, API)["model"], "gpt-5")
        # Anything else in extra_body is still unmeasurable.
        self.assertEqual(describe_openai(CHAT, {**OM, "extra_body": {"models": ["a/b"], "x": 1}}, API)["unbounded_reason"], "extra_body")

@unittest.skipUnless(INSTALLED, "needs the openai package")
class RealOpenAITest(unittest.TestCase):
    """Through the real OpenAI client on a fake network."""

    def provider(self, statuses: List[int], is_async: bool = False, base_url: Any = None) -> Tuple[Any, List[Any]]:
        seen: List[Any] = []

        def handle(request: Any) -> Any:
            seen.append(request)
            body = json.loads(request.content)
            status = statuses.pop(0) if statuses else 200
            if status != 200:
                return httpx.Response(status, json={"error": {"message": "no", "type": "server_error", "param": None, "code": None}})
            if request.url.path.endswith("/responses"):
                response = {
                    "id": f"resp_{len(seen)}", "object": "response", "created_at": 1, "model": body["model"], "status": "completed",
                    "output": [{"type": "message", "id": "m", "role": "assistant", "status": "completed",
                                "content": [{"type": "output_text", "text": '{"a":1}', "annotations": []}]}],
                    "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
                    "usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120,
                              "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}},
                }  # fmt: skip
                return httpx.Response(200, json=response)
            usage = {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}
            cid = f"chatcmpl_{len(seen)}"
            if body.get("stream"):
                chunk = lambda **x: {"id": cid, "object": "chat.completion.chunk", "created": 1, "model": body["model"], **x}  # noqa: E731
                lines = [
                    chunk(choices=[{"index": 0, "delta": {"role": "assistant", "content": '{"a":1}'}, "finish_reason": None}]),
                    chunk(choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}]),
                    chunk(choices=[], usage=usage),
                ]
                text = "".join(f"data: {json.dumps(x)}\n\n" for x in lines) + "data: [DONE]\n\n"
                return httpx.Response(200, text=text, headers={"content-type": "text/event-stream"})
            completion = {
                "id": cid, "object": "chat.completion", "created": 1, "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "stop", "logprobs": None,
                             "message": {"role": "assistant", "content": '{"a":1}', "refusal": None}}],
                "usage": usage,
            }  # fmt: skip
            return httpx.Response(200, json=completion)

        http = (httpx.AsyncClient if is_async else httpx.Client)(transport=httpx.MockTransport(handle))
        cls = openai.AsyncOpenAI if is_async else openai.OpenAI
        kwargs = {"base_url": base_url} if base_url else {}
        return cls(api_key="x", http_client=http, max_retries=3, **kwargs), seen

    def test_create_parse_stream_and_raw_response_are_each_checked_and_settled_by_their_event(self):
        class A(pydantic.BaseModel):
            a: int

        for is_async in (False, True):
            with self.subTest(is_async=is_async):
                api = Api([allow()])
                lc = new_lc(api, "enforce")
                real, seen = self.provider([], is_async)
                c = lc.wrap_openai(real, agent_id="a")

                async def go() -> None:
                    async def w(v: Any) -> Any:
                        return await v if asyncio.iscoroutine(v) or hasattr(v, "__await__") else v

                    await w(c.chat.completions.create(**OM))
                    parsed = await w(c.chat.completions.parse(**OM, response_format=A))
                    self.assertEqual(parsed.choices[0].message.parsed.a, 1)
                    await w(c.responses.create(**RM))
                    r = await w(c.responses.parse(**RM, text_format=A))
                    self.assertEqual(r.output_parsed.a, 1)
                    stream = await w(c.chat.completions.create(**OM, stream=True))
                    if is_async:
                        async for _ in stream:
                            pass
                    else:
                        for _ in stream:
                            pass
                    raw = await w(c.chat.completions.with_raw_response.create(**OM))
                    await w(raw.parse())

                asyncio.run(go())
                lc.shutdown()
                checks = api.posts("/api/v1/authorize")
                self.assertEqual(len(seen), 6)
                self.assertEqual(len(checks), 6)
                self.assertTrue(all(k["provider"] == "openai" and k["max_output_tokens"] == 100 and "unbounded_reason" not in k for k in checks), checks)
                self.assertEqual(sorted(e["authorization_key"] for e in api.events()), sorted(k["key"] for k in checks))
                self.assertEqual(api.settlements(), [])

    def test_a_refusal_sends_nothing(self):
        lc = new_lc(Api([REFUSE]), "enforce")
        real, seen = self.provider([])
        c = lc.wrap_openai(real)
        for call in (lambda: c.chat.completions.create(**OM), lambda: c.responses.create(**RM)):
            with self.assertRaises(LancelotBlockedError) as cm:
                call()
            self.assertEqual(cm.exception.reason, "authorization_refused")
        self.assertEqual(seen, [])
        lc.shutdown()

    def test_an_enforced_call_is_sent_once_even_when_the_provider_fails(self):
        api = Api([allow()])
        lc = new_lc(api, "enforce")
        real, seen = self.provider([500] * 8)
        c = lc.wrap_openai(real)
        with self.assertRaises(openai.APIStatusError):
            c.chat.completions.create(**OM)
        self.assertEqual(len(seen), 1, "the client's own retries would each be a new billable attempt")
        with self.assertRaises(openai.APIStatusError):
            c.responses.create(**RM)
        lc.shutdown()
        self.assertEqual(len(seen), 2)
        self.assertEqual(api.events(), [])

    def test_a_provider_rejection_settles_at_zero(self):
        api = Api([allow()])
        lc = new_lc(api, "enforce")
        real, seen = self.provider([400])
        with self.assertRaises(openai.BadRequestError):
            lc.wrap_openai(real).responses.create(**RM)
        lc.shutdown()
        self.assertEqual(len(seen), 1)
        self.assertEqual([s.get("cost_usd") for s in api.settlements()], [0])

    def test_stream_helpers_and_calls_it_cant_check_are_refused(self):
        lc = new_lc(Api([allow()]), "enforce")
        real, seen = self.provider([])
        c = lc.wrap_openai(real)
        for call in (
            lambda: c.chat.completions.stream(**OM),
            lambda: c.responses.stream(**RM),
            lambda: c.embeddings.create(model="text-embedding-3-small", input="hi"),
            lambda: c.chat.completions.with_streaming_response.create(**OM),
            lambda: c.completions.create(model="gpt-3.5-turbo-instruct", prompt="hi"),
        ):
            with self.assertRaises(LancelotBlockedError) as cm:
                call()
            self.assertEqual(cm.exception.reason, "authorization_unsupported")
        self.assertEqual(seen, [])
        # Calls that only store data cost nothing: they pass, unchecked.
        once = c.with_options(max_retries=0)  # the fake network can't answer these, so the client would retry
        for free in (lambda: once.beta.threads.create(), lambda: once.conversations.items.create("conv_1", items=[])):
            try:
                free()
            except Exception:
                pass  # the fake network doesn't answer these properly; only what was sent matters
        self.assertEqual(len(seen), 2)
        lc.shutdown()

    def test_shadow_a_streamed_answer_read_to_the_end_is_settled_by_its_event(self):
        api = Api([allow()])
        lc = new_lc(api, "shadow")
        real, _ = self.provider([])
        for _ in lc.wrap_openai(real).chat.completions.create(**OM, stream=True):
            pass
        lc.shutdown()
        [check] = api.posts("/api/v1/authorize")
        self.assertTrue(check["observe"])
        self.assertEqual([e["authorization_key"] for e in api.events()], [check["key"]])
        self.assertEqual(api.settlements(), [])

    def test_shadow_another_base_url_is_checked_as_unbounded(self):
        api = Api([allow()])
        lc = new_lc(api, "shadow")
        real, _ = self.provider([], base_url="https://openrouter.example/api/v1")
        lc.wrap_openai(real).chat.completions.create(**OM)
        lc.shutdown()
        self.assertEqual(api.posts("/api/v1/authorize")[0]["unbounded_reason"], "base_url")


    def test_openrouters_fallback_list_is_checked_and_a_refused_fallback_is_named(self):
        api = Api([allow()])
        lc = new_lc(api, "enforce")
        real, seen = self.provider([], base_url="https://openrouter.ai/api/v1")
        c = lc.wrap_openai(real, agent_id="a")
        c.chat.completions.create(**{**OM, "model": "anthropic/claude-haiku-4.5"}, extra_body={"models": ["anthropic/claude-haiku-4.5", "openai/gpt-5"]})
        [check] = api.posts("/api/v1/authorize")
        self.assertEqual((check["provider"], check["model"], check["fallback_models"]), ("openrouter", "anthropic/claude-haiku-4.5", ["openai/gpt-5"]))
        self.assertEqual(json.loads(seen[0].content)["models"], ["anthropic/claude-haiku-4.5", "openai/gpt-5"], "the list still reaches OpenRouter")
        api.replies = [(200, {"decision": "refuse", "reason": "model_not_allowed", "refused_model": "openrouter/openai/gpt-5", "offline": "refuse"})]
        with self.assertRaises(LancelotBlockedError) as cm:
            c.chat.completions.create(**{**OM, "model": "anthropic/claude-haiku-4.5"}, extra_body={"models": ["openai/gpt-5"]})
        self.assertEqual((cm.exception.detail, cm.exception.refused_model), ("model_not_allowed", "openrouter/openai/gpt-5"))
        self.assertIn("model_not_allowed: openrouter/openai/gpt-5", str(cm.exception))
        self.assertEqual(len(seen), 1, "nothing goes out")
        lc.shutdown()

if __name__ == "__main__":
    unittest.main()
