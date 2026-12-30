"""Every way of calling a model, through the real provider clients on a fake
network: what the provider was asked for is what Lancelot records. The other
tests use stand-ins shaped like the clients, which can't notice a helper that
sends its own requests. Skipped where the provider packages aren't installed."""

from __future__ import annotations

import asyncio
import inspect
import json
import unittest
import warnings
from typing import Any, Callable, Dict, List, Tuple

from helpers import Recorder, client

try:
    import anthropic
    import openai
    import pydantic

    try:
        import httpx2 as httpx  # the provider clients' HTTP library since 2026
    except ImportError:
        import httpx  # type: ignore[no-redef]
    INSTALLED = True
except ImportError:
    INSTALLED = False


def _json(o: Any) -> Any:
    return httpx.Response(200, json=o, headers={"request-id": "req_1", "x-request-id": "req_1"})


def _sse(events: List[Dict[str, Any]], done: bool = False) -> Any:
    text = "".join((f"event: {e['type']}\n" if "type" in e else "") + f"data: {json.dumps(e)}\n\n" for e in events)
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=text + ("data: [DONE]\n\n" if done else ""))


class Network:
    """A fake provider. tool_turns answers that many requests with a tool call first."""

    def __init__(self) -> None:
        self.sent = 0
        self.text = '{"a":1}'
        self.tool_turns = 0
        self.tool = "add"

    def anthropic(self, request: Any) -> Any:
        self.sent += 1
        body = json.loads(request.content)
        tool, self.tool_turns = self.tool_turns > 0, self.tool_turns - 1
        block = {"type": "tool_use", "id": f"tu_{self.sent}", "name": self.tool, "input": {"a": 1}} if tool else {"type": "text", "text": self.text}
        message = {
            "id": f"msg_{self.sent}", "type": "message", "role": "assistant", "model": body["model"], "content": [block],
            "stop_reason": "tool_use" if tool else "end_turn", "stop_sequence": None, "usage": {"input_tokens": 100, "output_tokens": 20},
        }  # fmt: skip
        if not body.get("stream"):
            return _json(message)
        start = {**block, "input": {}} if tool else {"type": "text", "text": ""}
        delta = {"type": "input_json_delta", "partial_json": '{"a":1}'} if tool else {"type": "text_delta", "text": self.text}
        return _sse([
            {"type": "message_start", "message": {**message, "content": [], "stop_reason": None, "usage": {"input_tokens": 100, "output_tokens": 1}}},
            {"type": "content_block_start", "index": 0, "content_block": start},
            {"type": "content_block_delta", "index": 0, "delta": delta},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": message["stop_reason"], "stop_sequence": None}, "usage": {"output_tokens": 20}},
            {"type": "message_stop"},
        ])  # fmt: skip

    def openai(self, request: Any) -> Any:
        self.sent += 1
        body = json.loads(request.content)
        if "/responses" in request.url.path:
            content = [{"type": "output_text", "text": self.text, "annotations": []}]
            response = {
                "id": f"resp_{self.sent}", "object": "response", "created_at": 1, "model": body["model"], "status": "completed",
                "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
                "output": [{"type": "message", "id": "m", "role": "assistant", "status": "completed", "content": content}],
                "usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120, "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}},
            }  # fmt: skip
            if not body.get("stream"):
                return _json(response)
            created = {**response, "status": "in_progress", "output": [], "usage": None}
            return _sse([
                {"type": "response.created", "sequence_number": 0, "response": created},
                {"type": "response.completed", "sequence_number": 1, "response": response},
            ])  # fmt: skip
        usage = {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}
        message = {"role": "assistant", "content": self.text, "refusal": None}
        head = {"id": f"chat_{self.sent}", "created": 1, "model": body["model"]}
        if not body.get("stream"):
            return _json({**head, "object": "chat.completion", "choices": [{"index": 0, "message": message, "finish_reason": "stop", "logprobs": None}], "usage": usage})
        chunk = {**head, "object": "chat.completion.chunk"}
        events = [
            {**chunk, "choices": [{"index": 0, "delta": message, "finish_reason": None}]},
            {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ]
        if (body.get("stream_options") or {}).get("include_usage"):
            events.append({**chunk, "choices": [], "usage": usage})
        return _sse(events, done=True)


async def _wait(v: Any) -> Any:
    return await v if inspect.isawaitable(v) else v


async def _drain(v: Any) -> None:
    stream = await _wait(v)
    if hasattr(stream, "__aiter__"):
        async for _ in stream:
            pass
    else:
        for _ in stream:
            pass


async def _managed(manager: Any, final: str) -> None:
    if hasattr(manager, "__aenter__"):
        async with manager as stream:
            await _wait(getattr(stream, final)())
    else:
        with manager as stream:
            getattr(stream, final)()


async def _raw(v: Any) -> Any:
    return await _wait((await _wait(v)).parse())


async def _cut_off(net: Network, call: Callable[[], Any]) -> None:
    """An answer cut off part way: billed, then rejected by the provider client's own parser."""
    net.text = '{"a":'
    try:
        await _wait(call())
    except Exception:
        return
    raise AssertionError("parse() should have raised")


async def _tools(c: Any, net: Network, is_async: bool) -> None:
    if is_async:

        @anthropic.beta_async_tool
        async def add_async(a: int) -> str:
            """Add."""
            return "2"

        net.tool, tool = "add_async", add_async
    else:

        @anthropic.beta_tool
        def add(a: int) -> str:
            """Add."""
            return "2"

        tool = add
    net.tool_turns = 1
    await _wait(c.beta.messages.tool_runner(**A, tools=[tool]).until_done())
    assert net.sent == 2


A: Dict[str, Any] = {"model": "claude-haiku-4-5", "max_tokens": 100, "messages": [{"role": "user", "content": "hi"}]}
O: Dict[str, Any] = {"model": "gpt-5-mini", "messages": [{"role": "user", "content": "hi"}]}
R: Dict[str, Any] = {"model": "gpt-5-mini", "input": "hi"}


def _calls() -> Dict[str, Tuple[str, str, Callable[[Any, Network, bool], Any]]]:
    """name: (provider, the method it needs, the call)."""

    class Z(pydantic.BaseModel):
        a: int

    async def parsed(v: Any, read: Callable[[Any], Any]) -> None:
        assert read(await _wait(v)).a == 1

    return {
        "create": ("anthropic", "messages.create", lambda c, n, x: _wait(c.messages.create(**A))),
        "create streamed": ("anthropic", "messages.create", lambda c, n, x: _drain(c.messages.create(**A, stream=True))),
        "stream()": ("anthropic", "messages.stream", lambda c, n, x: _managed(c.messages.stream(**A), "get_final_message")),
        "parse()": ("anthropic", "messages.parse", lambda c, n, x: parsed(c.messages.parse(**A, output_format=Z), lambda m: m.parsed_output)),
        "parse() cut off": ("anthropic", "messages.parse", lambda c, n, x: _cut_off(n, lambda: c.messages.parse(**A, output_format=Z))),
        "beta parse()": ("anthropic", "beta.messages.parse", lambda c, n, x: parsed(c.beta.messages.parse(**A, output_format=Z), lambda m: m.parsed_output)),
        "tool runner": ("anthropic", "beta.messages.tool_runner", _tools),
        "thread": ("anthropic", "beta.messages.thread", lambda c, n, x: _wait(c.beta.messages.thread(model=A["model"], max_tokens=100).send(A["messages"]))),
        "with_options()": ("anthropic", "messages.create", lambda c, n, x: _wait(c.with_options(timeout=5).messages.create(**A))),
        "copy()": ("anthropic", "messages.create", lambda c, n, x: _wait(c.copy().messages.create(**A))),
        "with_raw_response": ("anthropic", "messages.create", lambda c, n, x: _raw(c.messages.with_raw_response.create(**A))),
        "with_raw_response streamed": ("anthropic", "messages.create", lambda c, n, x: _drain(_raw(c.messages.with_raw_response.create(**A, stream=True)))),
        "chat create": ("openai", "chat.completions.create", lambda c, n, x: _wait(c.chat.completions.create(**O))),
        "chat create streamed": ("openai", "chat.completions.create", lambda c, n, x: _drain(c.chat.completions.create(**O, stream=True))),
        "chat stream()": ("openai", "chat.completions.stream", lambda c, n, x: _managed(c.chat.completions.stream(**O), "get_final_completion")),
        "chat parse()": ("openai", "chat.completions.parse", lambda c, n, x: parsed(c.chat.completions.parse(**O, response_format=Z), lambda m: m.choices[0].message.parsed)),
        "chat parse() cut off": ("openai", "chat.completions.parse", lambda c, n, x: _cut_off(n, lambda: c.chat.completions.parse(**O, response_format=Z))),
        "chat with_raw_response": ("openai", "chat.completions.create", lambda c, n, x: _raw(c.chat.completions.with_raw_response.create(**O))),
        "chat with_raw_response streamed": ("openai", "chat.completions.create", lambda c, n, x: _drain(_raw(c.chat.completions.with_raw_response.create(**O, stream=True)))),
        "client.with_raw_response": ("openai", "chat.completions.create", lambda c, n, x: _raw(c.with_raw_response.chat.completions.create(**O))),
        "responses create": ("openai", "responses.create", lambda c, n, x: _wait(c.responses.create(**R))),
        "responses stream()": ("openai", "responses.stream", lambda c, n, x: _managed(c.responses.stream(**R), "get_final_response")),
        "responses parse()": ("openai", "responses.parse", lambda c, n, x: parsed(c.responses.parse(**R, text_format=Z), lambda m: m.output_parsed)),
        "responses parse() cut off": ("openai", "responses.parse", lambda c, n, x: _cut_off(n, lambda: c.responses.parse(**R, text_format=Z))),
        "responses compact": ("openai", "responses.compact", lambda c, n, x: _wait(c.responses.compact(**R))),
        "beta responses create": ("openai", "beta.responses.create", lambda c, n, x: _wait(c.beta.responses.create(**R))),
    }


def _has(c: Any, method: str) -> bool:
    for part in method.split("."):
        c = getattr(c, part, None)
    return c is not None


@unittest.skipUnless(INSTALLED, "needs the anthropic and openai packages")
class ProvidersTest(unittest.TestCase):
    def _provider(self, provider: str, net: Network, is_async: bool) -> Any:
        transport = httpx.MockTransport(getattr(net, provider))
        http = (httpx.AsyncClient if is_async else httpx.Client)(transport=transport)
        module, name = (anthropic, "Anthropic") if provider == "anthropic" else (openai, "OpenAI")
        return getattr(module, ("Async" if is_async else "") + name)(api_key="x", http_client=http, max_retries=0)

    def test_every_request_is_recorded_once(self):
        for is_async in (False, True):
            for name, (provider, method, call) in _calls().items():
                with self.subTest(name, is_async=is_async):
                    net, rec = Network(), Recorder()
                    lc = client(rec)
                    real = self._provider(provider, net, is_async)
                    if not _has(real, method):
                        continue  # this provider version doesn't have it
                    wrapped = (lc.wrap_anthropic if provider == "anthropic" else lc.wrap_openai)(real, customer_id="c1")
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        asyncio.run(_wait(call(wrapped, net, is_async)))
                    lc.flush()
                    self.assertGreater(net.sent, 0)
                    self.assertEqual([(e["customer_id"], e["input_tokens"], e["output_tokens"]) for e in rec.events()], [("c1", 100, 20)] * net.sent)

    def test_parse_returns_what_the_provider_client_returns(self):
        class Z(pydantic.BaseModel):
            a: int

        net = Network()
        real = self._provider("openai", net, False)
        plain = real.chat.completions.parse(**O, response_format=Z)
        wrapped = client(Recorder()).wrap_openai(real, customer_id="c1").chat.completions.parse(**O, response_format=Z)
        self.assertIs(type(wrapped), type(plain))
        self.assertEqual(wrapped._request_id, plain._request_id)


class StandInTest(unittest.TestCase):
    def test_parse_on_a_stand_in_client_gets_no_extra_arguments(self):
        seen: List[Dict[str, Any]] = []

        class Messages:
            def parse(self, **kwargs: Any) -> Dict[str, Any]:
                seen.append(kwargs)
                return {"id": "m", "model": "claude-haiku-4-5", "usage": {"input_tokens": 3, "output_tokens": 1}}

        class Fake:
            messages = Messages()

        rec = Recorder()
        lc = client(rec)
        lc.wrap_anthropic(Fake(), customer_id="c1").messages.parse(**A)
        lc.flush()
        self.assertEqual(seen, [A])
        self.assertEqual(len(rec.events()), 1)


if __name__ == "__main__":
    unittest.main()
