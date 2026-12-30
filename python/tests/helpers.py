"""Fakes shaped like the OpenAI and Anthropic Python clients, and an HTTP recorder."""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace as NS
from typing import Any, Dict, List, Optional, Tuple

import lancelotwatch


class Recorder:
    """A transport that records requests and answers from a script (default 202 / flags {})."""

    def __init__(self, flags: Optional[dict] = None, statuses: Optional[List[Tuple[int, Dict[str, str]]]] = None) -> None:
        self.requests: List[Dict[str, Any]] = []
        self.flags = flags or {"flags": []}
        self.statuses = list(statuses or [])
        self.lock = threading.Lock()

    def __call__(self, method: str, url: str, headers: Dict[str, str], body: Optional[bytes], timeout: float):
        with self.lock:
            self.requests.append({"method": method, "url": url, "headers": headers, "json": json.loads(body) if body else None})
        if url.endswith("/api/v1/flags"):
            return 200, {}, json.dumps(self.flags).encode()
        if self.statuses:
            status, hdrs = self.statuses.pop(0)
            return status, hdrs, b""
        return 202, {}, b'{"accepted":1}'

    def events(self) -> List[Dict[str, Any]]:
        return [e for r in self.requests if r["url"].endswith("/api/v1/events") for e in r["json"]["events"]]


def client(rec: Recorder, **kw: Any) -> lancelotwatch.Lancelot:
    kw.setdefault("flush_interval", 60)
    return lancelotwatch.Lancelot("lc_test_abc", base_url="https://lancelot.test", transport=rec, **kw)


# --------------------------------------------------------------------- OpenAI


def chat_response(model: str = "gpt-5-mini-2026-01-01", prompt: int = 120, completion: int = 30, cached: int = 0) -> NS:
    return NS(
        id="chatcmpl_1",
        model=model,
        usage=NS(prompt_tokens=prompt, completion_tokens=completion, prompt_tokens_details=NS(cached_tokens=cached)),
        choices=[],
    )


def chat_chunks() -> List[NS]:
    return [
        NS(id="chatcmpl_s", model="gpt-5-mini", usage=None, choices=[NS(delta=NS(content="Hi"))]),
        NS(id="chatcmpl_s", model="gpt-5-mini", usage=None, choices=[NS(delta=NS(content="!"))]),
        NS(id="chatcmpl_s", model="gpt-5-mini", usage=NS(prompt_tokens=50, completion_tokens=7, prompt_tokens_details=None), choices=[]),
    ]


class FakeStream:
    """Like openai.Stream / anthropic.Stream: iterable, context manager, close()."""

    def __init__(self, events: List[Any]) -> None:
        self._events = events
        self.closed = False

    def __iter__(self):
        yield from self._events

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True

    def close(self):
        self.closed = True


class FakeAsyncStream:
    def __init__(self, events: List[Any]) -> None:
        self._events = events

    def __aiter__(self):
        async def gen():
            for e in self._events:
                yield e

        return gen()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None

    async def close(self):
        return None


class Completions:
    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []

    def create(self, **kw: Any):
        self.calls.append(kw)
        if kw.get("stream"):
            return FakeStream(chat_chunks())
        return chat_response(model=kw.get("model", "gpt-5-mini"))


class AsyncCompletions:
    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []

    async def create(self, **kw: Any):
        self.calls.append(kw)
        if kw.get("stream"):
            return FakeAsyncStream(chat_chunks())
        return chat_response(model=kw.get("model", "gpt-5-mini"))


class Responses:
    def create(self, **kw: Any):
        return NS(id="resp_1", model="gpt-5", usage=NS(input_tokens=900, output_tokens=100, input_tokens_details=NS(cached_tokens=400)))

    def stream(self, **kw: Any):
        events = [
            NS(type="response.created", response=NS(id="resp_2", model="gpt-5", usage=None)),
            NS(type="response.output_text.delta", delta="hello"),
            NS(type="response.completed", response=NS(id="resp_2", model="gpt-5", usage=NS(input_tokens=10, output_tokens=5, input_tokens_details=None))),
        ]
        return FakeManager(FakeStream(events))


class FakeManager:
    """Like the SDKs' *StreamManager: a context manager that opens a stream."""

    def __init__(self, stream: Any) -> None:
        self.stream = stream

    def __enter__(self):
        return self.stream

    def __exit__(self, *exc):
        self.stream.close()


class FakeAsyncManager:
    def __init__(self, stream: Any) -> None:
        self.stream = stream

    async def __aenter__(self):
        return self.stream

    async def __aexit__(self, *exc):
        return None


def openai_client() -> NS:
    return NS(chat=NS(completions=Completions()), responses=Responses(), models=NS(list=lambda: ["gpt-5"]), api_key="sk-test")


def async_openai_client() -> NS:
    return NS(chat=NS(completions=AsyncCompletions()))


# ------------------------------------------------------------------ Anthropic


def message(model: str = "claude-haiku-5-5", **usage: int) -> NS:
    u = dict(input_tokens=200, output_tokens=40, cache_read_input_tokens=0, cache_creation_input_tokens=0)
    u.update(usage)
    return NS(id="msg_1", model=model, usage=NS(**u, cache_creation=None))


def anthropic_events() -> List[NS]:
    return [
        NS(type="message_start", message=NS(id="msg_s", model="claude-sonnet-5-5", usage=NS(input_tokens=300, output_tokens=1, cache_read_input_tokens=1000, cache_creation_input_tokens=0))),
        NS(type="content_block_delta", delta=NS(text="Hello")),
        NS(type="message_delta", usage=NS(output_tokens=25)),
        NS(type="message_delta", usage=NS(output_tokens=60)),
        NS(type="message_stop"),
    ]


class MessageStream(FakeStream):
    """Like anthropic.MessageStream: iterable events, text_stream, a snapshot, get_final_message()."""

    def __init__(self) -> None:
        super().__init__(anthropic_events())
        self._final = message("claude-sonnet-5-5", input_tokens=300, output_tokens=60, cache_read_input_tokens=1000)

    @property
    def text_stream(self):
        # The real SDK iterates its own internal iterator here, not __iter__.
        for e in self._events:
            if e.type == "content_block_delta":
                yield e.delta.text

    @property
    def current_message_snapshot(self):
        return self._final

    def get_final_message(self):
        return self._final


class AsyncMessageStream(FakeAsyncStream):
    def __init__(self) -> None:
        super().__init__(anthropic_events())
        self._final = message("claude-sonnet-5-5", input_tokens=300, output_tokens=60, cache_read_input_tokens=1000)

    @property
    def current_message_snapshot(self):
        return self._final

    async def get_final_message(self):
        return self._final


class Messages:
    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []

    def create(self, **kw: Any):
        self.calls.append(kw)
        if kw.get("stream"):
            return FakeStream(anthropic_events())
        return message(kw.get("model", "claude-haiku-5-5"), cache_read_input_tokens=500, cache_creation_input_tokens=100)

    def stream(self, **kw: Any):
        self.calls.append(kw)
        return FakeManager(MessageStream())


class AsyncMessages:
    async def create(self, **kw: Any):
        return message(kw.get("model", "claude-haiku-5-5"))

    def stream(self, **kw: Any):
        return FakeAsyncManager(AsyncMessageStream())


def anthropic_client() -> NS:
    return NS(messages=Messages(), beta=NS(messages=Messages()))


def async_anthropic_client() -> NS:
    return NS(messages=AsyncMessages())


def outcomes(rec: Recorder) -> List[Dict[str, Any]]:
    return [o for r in rec.requests if r["url"].endswith("/api/v1/outcomes") for o in r["json"]["outcomes"]]
