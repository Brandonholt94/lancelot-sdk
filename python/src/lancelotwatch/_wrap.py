"""Wrap OpenAI and Anthropic clients (sync and async) so every call reports its
token counts to Lancelot, attributed to your customer.

The wrapper is a thin proxy: the client itself is untouched, only the listed
methods are intercepted, and everything else passes through as-is. It never
reads prompt or completion content, only the usage block.

With spending authorization on (Lancelot(authorization="shadow" or "enforce")),
each Anthropic Messages attempt is also checked against your budgets; see
_authorize.py. The check sees sizes and settings, never content.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import threading
import types
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Tuple, Union

from ._authorize import Answer, describe_anthropic, describe_gemini, describe_openai, gemini_model, new_attempt_id, rejected_before_work
from ._client import LancelotBlockedError, LancelotHeldError
from ._run import current_run
from ._hosts import Route, cloud_of, openai_route
from ._usage import Usage, get, merge_usage, usage_from_anthropic, usage_from_gemini, usage_from_openai

if TYPE_CHECKING:
    from ._client import Lancelot

Params = Dict[str, Any]
Path = Tuple[str, ...]
Attribution = Union[str, Callable[[Params], Optional[str]], None]
#: {"type": "department", "id": "legal"}, or a function of the call's keyword arguments.
OwnerOption = Union[Dict[str, str], Callable[[Params], Optional[Dict[str, str]]], None]

_FINALS = frozenset({"get_final_message", "get_final_completion", "get_final_response"})
#: The provider clients' own switch for returning the raw response (what with_raw_response sets).
_RAW_HEADER = "X-Stainless-Raw-Response"
_SNAPSHOTS = ("current_message_snapshot", "current_completion_snapshot")


def _str(v: Any) -> Optional[str]:
    return v if isinstance(v, str) and v else None


class _Adapter:
    provider = ""
    methods: Tuple[Path, ...] = ()
    #: Provider helpers that send their own requests (tool runners, threads). They run against
    #: the wrapped client, so each request inside is reported on its own.
    helpers: Tuple[Path, ...] = ()
    #: Billable method paths that spending authorization can't cover: refused under "enforce".
    unauthorizable: Tuple[Path, ...] = ()
    #: Method paths spending authorization checks. A stream() among them opens its request later: refused under "enforce".
    authorizes: Tuple[Path, ...] = ()

    def describe(self, path: Path, params: Params, client: Any) -> Dict[str, Any]:
        """What the server needs to price one attempt's ceiling. `client` is the provider client the call goes to."""
        raise NotImplementedError

    def route(self, client: Any) -> Route:
        """Who bills calls through this client, when that depends on its host."""
        return Route(self.provider)

    def billed_by(self, client: Any) -> Optional[str]:
        """The cloud whose bill has this client's calls, if one does."""
        return cloud_of(getattr(client, "base_url", None))

    def prepare(self, path: Path, params: Params) -> Params:
        return params

    def is_final_event(self, event: Any) -> bool:
        """Whether this stream event carries the call's final usage. A stream stopped before it has only partial usage."""
        return False

    def snapshot_is_final(self, snapshot: Any) -> bool:
        return False

    def usage_from_response(self, value: Any) -> Optional[Usage]:
        raise NotImplementedError

    def usage_from_event(self, event: Any) -> Optional[Usage]:
        raise NotImplementedError

    def model_from(self, value: Any) -> Optional[str]:
        raise NotImplementedError

    def id_from(self, value: Any) -> Optional[str]:
        raise NotImplementedError

    def customer_from_params(self, params: Params) -> Optional[str]:
        return None

    def normalize_model(self, model: str) -> str:
        """The model name as priced, from the one a request names."""
        return model

    def substitute(self, path: Path, target: Any, binding: "_Binding") -> Any:
        """A stand-in for the provider resource at `path`, for an SDK whose public methods send
        several requests each: built from the provider's own classes, with the per-request
        methods going through binding.intercept. Its subtree is then not matched against
        `methods` (each request is already seen), only against the paths refused under
        "enforce". None: proxy as usual."""
        return None


class _OpenAI(_Adapter):
    provider = "openai"
    methods = (
        ("chat", "completions", "create"),
        ("chat", "completions", "stream"),
        ("chat", "completions", "parse"),
        ("beta", "chat", "completions", "stream"),
        ("beta", "chat", "completions", "parse"),
        ("responses", "create"),
        ("responses", "stream"),
        ("responses", "parse"),
        ("responses", "compact"),
        ("beta", "responses", "create"),
        ("beta", "responses", "compact"),
        ("embeddings", "create"),
        ("completions", "create"),
    )
    authorizes = (
        ("chat", "completions", "create"),
        ("chat", "completions", "parse"),
        ("chat", "completions", "stream"),
        ("beta", "chat", "completions", "parse"),
        ("beta", "chat", "completions", "stream"),
        ("responses", "create"),
        ("responses", "parse"),
        ("responses", "stream"),
        ("beta", "responses", "create"),
    )
    # Billable calls that can't be authorized one attempt at a time yet. Refused under "enforce", never let past a budget.
    # Calls that only store data (threads, conversations and their items) cost nothing and pass.
    unauthorizable = (
        ("completions", "create"),
        ("embeddings", "create"),
        ("responses", "compact"),
        ("beta", "responses", "compact"),
        ("batches", "create"),
        ("images", "generate"),
        ("images", "edit"),
        ("images", "create_variation"),
        ("audio", "speech", "create"),
        ("audio", "transcriptions", "create"),
        ("audio", "translations", "create"),
        ("videos", "create"),
        ("chat", "completions", "run_tools"),
        ("beta", "chat", "completions", "run_tools"),
        ("beta", "threads", "create_and_run"),
        ("beta", "threads", "create_and_run_poll"),
        ("beta", "threads", "create_and_run_stream"),
        ("beta", "threads", "runs", "create"),
        ("beta", "threads", "runs", "create_and_poll"),
        ("beta", "threads", "runs", "stream"),
        ("beta", "threads", "runs", "submit_tool_outputs"),
        ("beta", "threads", "runs", "submit_tool_outputs_and_poll"),
        ("beta", "threads", "runs", "submit_tool_outputs_stream"),
        ("beta", "realtime", "sessions", "create"),
        ("realtime", "client_secrets", "create"),
        ("realtime", "calls", "accept"),
    )

    def route(self, client: Any) -> Route:
        try:
            base = getattr(client, "base_url", None)
            return openai_route(str(base) if base is not None else None)
        except Exception:
            return Route(self.provider)

    def describe(self, path: Path, params: Params, client: Any) -> Dict[str, Any]:
        try:
            base = getattr(client, "base_url", None)
            base_url = str(base) if base is not None else None
        except Exception:
            base_url = None
        return describe_openai(path, params, base_url)

    def is_final_event(self, event: Any) -> bool:
        # Chat Completions: usage comes once, in the last chunk. Responses: with the finished response.
        if get(event, "usage") is not None:
            return True
        t = get(event, "type")
        if t in ("response.completed", "response.incomplete"):
            return get(get(event, "response"), "usage") is not None
        return t == "chunk" and get(get(event, "chunk"), "usage") is not None

    def snapshot_is_final(self, snapshot: Any) -> bool:
        # OpenAI reports usage only once the answer is finished.
        return get(snapshot, "usage") is not None

    def prepare(self, path: Path, params: Params) -> Params:
        # Chat completion streams only include usage when asked.
        if "chat" in path and (params.get("stream") is True or path[-1] == "stream"):
            so = params.get("stream_options")
            so = dict(so) if isinstance(so, dict) else {}
            if so.get("include_usage") is not True:
                return {**params, "stream_options": {**so, "include_usage": True}}
        return params

    def usage_from_response(self, value: Any) -> Optional[Usage]:
        return usage_from_openai(get(value, "usage"))

    def usage_from_event(self, event: Any) -> Optional[Usage]:
        u = get(event, "usage")
        if u is not None:  # chat completion chunk (the last one carries usage)
            return usage_from_openai(u)
        t = get(event, "type")
        if t in ("response.completed", "response.incomplete"):  # Responses API stream
            return usage_from_openai(get(get(event, "response"), "usage"))
        if t == "chunk":  # chat.completions.stream() helper events wrap the raw chunk
            return usage_from_openai(get(get(event, "chunk"), "usage"))
        return None

    def model_from(self, value: Any) -> Optional[str]:
        return _str(get(value, "model")) or _str(get(get(value, "response"), "model")) or _str(get(get(value, "chunk"), "model"))

    def id_from(self, value: Any) -> Optional[str]:
        return _str(get(value, "id")) or _str(get(get(value, "response"), "id")) or _str(get(get(value, "chunk"), "id"))

    def customer_from_params(self, params: Params) -> Optional[str]:
        return _str(params.get("user")) or _str(params.get("safety_identifier"))


class _Anthropic(_Adapter):
    provider = "anthropic"
    methods = (
        ("messages", "create"),
        ("messages", "stream"),
        ("messages", "parse"),
        ("beta", "messages", "create"),
        ("beta", "messages", "stream"),
        ("beta", "messages", "parse"),
    )
    helpers = (
        ("beta", "messages", "tool_runner"),
        ("beta", "messages", "thread"),
    )
    # Billable calls that can't be authorized one attempt at a time yet. Refused under "enforce", never let past a budget.
    unauthorizable = (
        ("messages", "batches", "create"),
        ("completions", "create"),
        ("beta", "messages", "tool_runner"),
        ("beta", "messages", "thread"),
        ("beta", "messages", "batches", "create"),
        ("beta", "sessions", "create"),
    )
    authorizes = (
        ("messages", "create"),
        ("messages", "parse"),
        ("messages", "stream"),
        ("beta", "messages", "create"),
        ("beta", "messages", "parse"),
        ("beta", "messages", "stream"),
    )

    def describe(self, path: Path, params: Params, client: Any) -> Dict[str, Any]:
        return describe_anthropic(params)

    def usage_from_response(self, value: Any) -> Optional[Usage]:
        return usage_from_anthropic(get(value, "usage"))

    def is_final_event(self, event: Any) -> bool:
        t = get(event, "type")
        if t == "message_delta":
            return get(event, "usage") is not None
        return t == "message_stop" and get(get(event, "message"), "usage") is not None

    def snapshot_is_final(self, snapshot: Any) -> bool:
        return get(snapshot, "stop_reason") is not None

    def usage_from_event(self, event: Any) -> Optional[Usage]:
        t = get(event, "type")
        # message_start carries input tokens; message_delta carries cumulative output tokens.
        if t == "message_start":
            return usage_from_anthropic(get(get(event, "message"), "usage"))
        if t == "message_delta":
            return usage_from_anthropic(get(event, "usage"))
        if t == "message_stop":  # the stream() helper attaches the final message here
            return usage_from_anthropic(get(get(event, "message"), "usage"))
        return None

    def model_from(self, value: Any) -> Optional[str]:
        return _str(get(value, "model")) or _str(get(get(value, "message"), "model"))

    def id_from(self, value: Any) -> Optional[str]:
        return _str(get(value, "id")) or _str(get(get(value, "message"), "id"))

    def customer_from_params(self, params: Params) -> Optional[str]:
        return _str(get(params.get("metadata"), "user_id"))


def _google_shapes(params: Params, client: Any) -> Params:
    """The request as Google's SDK sends it, so it can be measured: PIL images and other content
    shapes as parts, and Python functions as their declarations. The functions are only converted
    where each request of the SDK's function-calling loop is checked on its own; otherwise they stay,
    and the request is unbounded. Anything that fails to convert is measured as given."""
    try:
        from google.genai import _transformers as t
        from google.genai import models as google_models
    except Exception:
        return params
    out = dict(params)
    try:
        if params.get("contents") is not None:
            out["contents"] = t.t_contents(params["contents"])
    except Exception:
        pass
    config = params.get("config")
    tools = config.get("tools") if isinstance(config, dict) else getattr(config, "tools", None)
    per_request = all(callable(getattr(google_models.Models, name, None)) for name in _GEMINI_REQUESTS.values())
    if per_request and isinstance(tools, (list, tuple)) and any(callable(x) and not isinstance(x, type) for x in tools):
        try:
            converted = t.t_tools(getattr(client, "_api_client", None), list(tools))
            if isinstance(config, dict):
                out["config"] = {**config, "tools": converted}
            else:
                out["config"] = config.model_copy(update={"tools": converted})
        except Exception:
            pass
    return out


_GEMINI_REQUESTS = {"generate_content": "_generate_content", "generate_content_stream": "_generate_content_stream"}


class _Gemini(_Adapter):
    """Google's Gen AI SDK (google-genai), for the Gemini API and Vertex AI, sync and async (client.aio).

    One generate_content() can send several billable requests: automatic function calling
    loops until the model stops calling tools, and automatic continuation follows the
    server's continuation tokens. So the wrapper stands in its own Models (a copy of the
    client's, from the SDK's own class, sharing its connection) whose per-request methods
    are the ones observed, and gives chats that Models. On an SDK without those methods,
    the public ones are observed instead.
    """

    provider = "google"
    methods = (
        ("models", "generate_content"),
        ("models", "generate_content_stream"),
        ("aio", "models", "generate_content"),
        ("aio", "models", "generate_content_stream"),
    )
    authorizes = methods
    # Billable calls that can't be authorized one attempt at a time yet. Refused under "enforce", never let past a budget.
    unauthorizable = tuple(
        prefix + call
        for prefix in ((), ("aio",))
        for call in (
            ("models", "embed_content"),
            ("models", "generate_images"),
            ("models", "edit_image"),
            ("models", "upscale_image"),
            ("models", "recontext_image"),
            ("models", "segment_image"),
            ("models", "generate_videos"),
            ("batches", "create"),
            ("batches", "create_embeddings"),
            ("caches", "create"),
            ("live", "connect"),
            ("live", "music", "connect"),
            ("interactions", "create"),
        )
    )

    def substitute(self, path: Path, target: Any, binding: "_Binding") -> Any:
        if path in (("models",), ("aio", "models")):
            return binding.substitute_models(path, target)
        if path in (("chats",), ("aio", "chats")):
            # Chats send through the Models they were built with: give them the stand-in.
            models = binding.substitute_models(path[:-1] + ("models",), target._modules)
            return None if models is None else type(target)(modules=models)
        return None

    def route(self, client: Any) -> Route:
        # Cost comes from the token counts, except Vertex provisioned throughput, which reports none (usage_from_gemini).
        return Route("google", True)

    def billed_by(self, client: Any) -> Optional[str]:
        # The Gemini API and Vertex AI are both on the Google Cloud bill.
        return "gcp"

    def describe(self, path: Path, params: Params, client: Any) -> Dict[str, Any]:
        return describe_gemini(_google_shapes(params, client))

    def normalize_model(self, model: str) -> str:
        return gemini_model(model)

    def usage_from_response(self, value: Any) -> Optional[Usage]:
        return usage_from_gemini(get(value, "usage_metadata"))

    def usage_from_event(self, event: Any) -> Optional[Usage]:
        return usage_from_gemini(get(event, "usage_metadata"))

    def is_final_event(self, event: Any) -> bool:
        candidates = get(event, "candidates")
        return get(event, "usage_metadata") is not None and bool(candidates) and any(get(c, "finish_reason") for c in candidates)

    def model_from(self, value: Any) -> Optional[str]:
        m = _str(get(value, "model_version"))
        return gemini_model(m) if m else None

    def id_from(self, value: Any) -> Optional[str]:
        # Continuation hops can share one response ID, so it can't tell their events apart.
        return None


OPENAI = _OpenAI()
ANTHROPIC = _Anthropic()
GEMINI = _Gemini()


def _resolve(opt: Attribution, params: Params) -> Optional[str]:
    if callable(opt):
        try:
            v = opt(params)
        except Exception:
            return None
    else:
        v = opt
    return str(v) if v is not None and v != "" else None


def _resolve_owner(opt: OwnerOption, params: Params) -> Optional[Dict[str, str]]:
    if callable(opt):
        try:
            return opt(params)
        except Exception:
            return None
    return opt


class _Authz:
    """The spending permission one call used (shadow or enforce), and how long the check took."""

    __slots__ = ("key", "latency_ms", "unbounded", "done")

    def __init__(self, key: str, latency_ms: Optional[float] = None, unbounded: bool = False) -> None:
        self.key = key
        self.latency_ms = latency_ms
        self.unbounded = unbounded
        #: Settled, by an event carrying the key or explicitly. Once only.
        self.done = False


class _Call:
    """One intercepted call: everything it's attributed to (settled when the
    call starts, since a stream may finish much later) and whether it has been
    reported yet."""

    __slots__ = ("lc", "adapter", "customer_id", "feature", "requested_model", "reported", "attribution", "authz", "route", "billed_by")

    def __init__(
        self,
        lc: "Lancelot",
        adapter: _Adapter,
        customer_id: Optional[str],
        feature: Optional[str],
        requested_model: str,
        attribution: Optional[Dict[str, Any]] = None,
        route: Optional[Route] = None,
        billed_by: Optional[str] = None,
    ) -> None:
        self.lc = lc
        self.adapter = adapter
        #: The cloud whose bill has the call: the wrapper's `billed_by` option, or the client's host.
        self.billed_by = billed_by
        #: Who billed the call: the adapter's provider, the client's host, or the wrapper's `provider` option.
        self.route = route or Route(adapter.provider)
        self.customer_id = customer_id
        self.feature = feature
        self.requested_model = requested_model
        self.reported = False
        self.attribution = attribution or {}
        self.authz: Optional[_Authz] = None

    def settle(self, cost_usd: Optional[float]) -> None:
        """Settle the permission explicitly: 0 for a request rejected before any work, None for the maximum."""
        a = self.authz
        if a is None or a.done:
            return
        a.done = True
        self.lc.authorizer.settle(a.key, cost_usd, a.latency_ms)

    def settle_unreported(self) -> None:
        """A permission was used but no usage came back: settle it at its maximum rather than leave it open."""
        if not self.reported:
            self.settle(None)

    def report(self, usage: Optional[Usage], model_source: Any, id_source: Any, final: bool = True) -> None:
        """final: the usage is the call's whole bill. A stream stopped part way reports what had
        arrived, which is less than what is billed, so its permission settles at the maximum instead
        (with no maximum, what arrived is the best figure there is)."""
        if self.reported or usage is None:
            return
        self.reported = True
        try:
            model = self.adapter.model_from(model_source) or self.requested_model
            if not model:
                self.settle(None)
                return
            key: Optional[str] = None
            latency: Optional[float] = None
            a = self.authz
            if a is not None and not a.done:
                if final or a.unbounded:
                    a.done = True
                    key, latency = a.key, a.latency_ms
                else:
                    self.settle(None)
            self.lc.track(
                self.customer_id,
                self.route.provider,
                model,
                usage.input_tokens,
                usage.output_tokens,
                cached_input_tokens=usage.cached_input_tokens,
                cache_write_tokens=usage.cache_write_tokens,
                cache_write_1h_tokens=usage.cache_write_1h_tokens,
                cost_usd=usage.reported_cost_usd if self.route.reports_cost else None,
                feature=self.feature,
                idempotency_key=self.adapter.id_from(id_source),
                billed_by=self.billed_by,
                _inherit_run=False,
                _authorization_key=key,
                _authorization_latency_ms=latency,
                **self.attribution,
            )
        except Exception:
            pass


class _Binding:
    __slots__ = ("lc", "adapter", "customer_id", "feature", "enforce", "workflow", "agent_id", "owner", "root", "_no_retry", "_lock", "provider", "route", "billed_by", "_billed_by", "_models", "reason", "step")

    def __init__(
        self,
        lc: "Lancelot",
        adapter: _Adapter,
        customer_id: Attribution,
        feature: Attribution,
        enforce: bool,
        workflow: Attribution = None,
        agent_id: Attribution = None,
        owner: OwnerOption = None,
        provider: Optional[str] = None,
        billed_by: Optional[str] = None,
        reason: Attribution = None,
        step: Attribution = None,
    ) -> None:
        self.lc = lc
        self.adapter = adapter
        self.provider = provider
        #: The option as passed, and what this client's calls carry.
        self._billed_by = billed_by
        self.billed_by = billed_by
        self.route = Route(provider.lower()) if provider else Route(adapter.provider)
        self.customer_id = customer_id
        self.feature = feature
        self.enforce = enforce
        self.workflow = workflow
        self.agent_id = agent_id
        self.owner = owner
        #: Why these calls need to spend and at which step: sent with each spending check only.
        self.reason = reason
        self.step = step
        self.root: Any = None
        self._no_retry: Any = None
        self._lock = threading.Lock()
        #: Stand-in Models (adapter.substitute), one per real one, so a resource keeps its identity.
        self._models: Dict[int, Tuple[Any, Any]] = {}

    def wrap(self, client: Any) -> "_Proxy":
        """The wrapped client. A copy of it (with_options) gets its own binding, so helpers use the copy's settings."""
        b = _Binding(
            self.lc, self.adapter, self.customer_id, self.feature, self.enforce, self.workflow, self.agent_id, self.owner, self.provider, self._billed_by,
            self.reason, self.step,
        )  # fmt: skip
        if not self.provider:
            try:
                b.route = self.adapter.route(client)
            except Exception:
                pass
        if not self._billed_by:
            try:
                b.billed_by = self.adapter.billed_by(client)
            except Exception:
                pass
        b.root = _Proxy(client, (), b)
        return b.root

    @property
    def guarded(self) -> Tuple[Path, ...]:
        """Paths refused outright: only under "enforce"."""
        return self.adapter.unauthorizable if self.lc.authorization_mode == "enforce" else ()

    def is_prefix(self, path: Path) -> bool:
        return any(len(m) > len(path) and m[: len(path)] == path for m in self.adapter.methods + self.adapter.helpers + self.guarded)

    def authorizing(self, path: Path) -> bool:
        return self.lc.authorization_mode != "off" and path in self.adapter.authorizes

    def no_retry(self, path: Path, raw: bool) -> Optional[Callable[..., Any]]:
        """The same method on a copy of the client with its own retries off: each retry would be a new
        billable attempt under one permission. None for a stand-in client that can't be copied."""
        try:
            with self._lock:
                if self._no_retry is None:
                    target = object.__getattribute__(self.root, "_lc_target")
                    with_options = getattr(target, "with_options", None)
                    if not callable(with_options):
                        return None
                    self._no_retry = with_options(max_retries=0)
                obj = self._no_retry
            names = list(path)
            if raw:
                names.insert(len(names) - 1, "with_raw_response")
            for name in names:
                obj = getattr(obj, name)
            return obj if callable(obj) else None
        except Exception:
            return None

    def substitute(self, path: Path, target: Any) -> Any:
        try:
            return self.adapter.substitute(path, target, self)
        except Exception:
            return None  # an SDK shaped differently: its public methods are observed instead

    def substitute_models(self, path: Path, real: Any) -> Any:
        """A copy of a Google Models (or AsyncModels) whose per-request methods are observed.
        None when the SDK has no such methods."""
        with self._lock:
            seen = self._models.get(id(real))
            if seen is not None and seen[0] is real:
                return seen[1]
            cls = type(real)
            if not all(callable(getattr(cls, name, None)) for name in _GEMINI_REQUESTS.values()):
                return None
            copy = cls.__new__(cls)
            copy.__dict__.update(real.__dict__)
            for public, name in _GEMINI_REQUESTS.items():
                setattr(copy, name, self.intercept(path + (public,), types.MethodType(getattr(cls, name), copy)))
            self._models[id(real)] = (real, copy)
            return copy

    def helper(self, resource: "_Proxy", fn: Callable[..., Any]) -> Callable[..., Any]:
        unbound = getattr(fn, "__func__", None)
        if unbound is None:
            return fn
        this = _HelperSelf(resource, self.root)
        return lambda *args, **kwargs: unbound(this, *args, **kwargs)

    def intercept(self, path: Path, fn: Callable[..., Any], raw: bool = False) -> Callable[..., Any]:
        """raw: reached through with_raw_response, so the result is the provider's raw response object."""
        # parse() raises when the answer doesn't fit its schema, after the call was billed. Asking for
        # the raw response first lets the usage be reported before the answer is checked.
        parsing = path[-1] == "parse" and not raw and _is_provider_method(fn)

        def call(*args: Any, **kwargs: Any) -> Any:
            run = current_run()
            customer = (
                _resolve(self.customer_id, kwargs)
                or (run.customer_id if run else None)
                or self.adapter.customer_from_params(kwargs)
            )
            feature = _resolve(self.feature, kwargs)
            if customer and self.enforce:
                self.lc.assert_allowed(customer)  # raises LancelotBlockedError: on purpose
            params = kwargs
            try:
                params = self.adapter.prepare(path, kwargs)
                # Lancelot's model swap: only ever from the founder-approved model to its cheaper pair.
                if customer and self.enforce and isinstance(params.get("model"), str):
                    model = self.lc.model_for(customer, params["model"])
                    if model != params["model"]:
                        params = {**params, "model": model}
                # Lancelot's answer-length cap: only ever lowers the limit the request asks for.
                if customer and self.enforce:
                    cap = self.lc.output_cap_for(customer)
                    if cap:
                        params = cap_output(self.adapter.provider, path, params, cap)
            except Exception:
                params = kwargs
            if parsing:
                params = {**params, "extra_headers": {**(params.get("extra_headers") or {}), _RAW_HEADER: "true"}}
            # Every call is reported. One with no customer, agent or owner counts
            # as the organization's own spend, so the total matches the bill.
            attribution: Dict[str, Any] = {
                "workflow": _resolve(self.workflow, kwargs) or (run.workflow if run else None),
                "agent_id": _resolve(self.agent_id, kwargs) or (run.agent_id if run else None),
                "owner": _resolve_owner(self.owner, kwargs) or (run.owner if run else None),
                "run_id": run.run_id if run else None,
                "attempt": run.attempt if run else None,
                "tags": run.tags if run else None,
            }
            ctx = _Call(self.lc, self.adapter, customer, feature, self.adapter.normalize_model(str(params.get("model") or "")), attribution, self.route, self.billed_by)
            if self.authorizing(path):
                why = (
                    _resolve(self.reason, kwargs) or (run.reason if run else None),
                    _resolve(self.step, kwargs) or (run.step if run else None),
                )
                return self.authorized(path, fn, raw, parsing, args, params, ctx, why)
            return _dispatch(fn, args, params, ctx, raw, parsing)

        try:
            call.__name__ = getattr(fn, "__name__", "call")
            call.__doc__ = getattr(fn, "__doc__", None)
        except Exception:
            pass
        return call

    def authorized(
        self,
        path: Path,
        fn: Callable[..., Any],
        raw: bool,
        parsing: bool,
        args: Any,
        params: Params,
        ctx: _Call,
        why: Tuple[Optional[str], Optional[str]] = (None, None),
    ) -> Any:
        """Spending authorization for one attempt (pilot): Anthropic Messages, OpenAI Chat Completions and Responses, Gemini.

        shadow: the check runs in the background; the call goes out at once and is
        never blocked. Its event carries the authorization key, which settles it.

        enforce: create() and parse() wait for permission, then dispatch exactly once
        (the client's own retries are off for this call: each retry would be a new
        billable attempt). A refusal raises LancelotBlockedError and nothing is sent.
        A request the provider rejects before any work settles at zero; any other
        failure after dispatch stays reserved until Lancelot can reconcile it.
        The stream() helpers open their request later, inside `with`, so they can't be
        checked first and are refused under enforce: use create(stream=True).
        """
        lc = self.lc
        customer = ctx.customer_id or ""
        for field in ("messages", "input"):
            items = params.get(field)
            if items is not None and not isinstance(items, (list, tuple, str, bytes, dict)) and hasattr(items, "__iter__") and not hasattr(items, "model_dump"):
                params = {**params, field: list(items)}  # measured, then sent: a generator can be read only once
        actx = {
            "agent_id": ctx.attribution.get("agent_id"),
            "run_id": ctx.attribution.get("run_id"),
            "workflow": ctx.attribution.get("workflow"),
            "customer_id": ctx.customer_id,
            # Why the call needs to spend and at which step, for the person asked to approve it if it is held.
            "reason": why[0],
            "step": why[1],
        }
        key, nonce = new_attempt_id(), new_attempt_id()
        try:
            d: Optional[Dict[str, Any]] = self.adapter.describe(path, params, object.__getattribute__(self.root, "_lc_target"))
            # Priced as the provider that bills it: a host Lancelot can't bound yet is checked as unbounded.
            if d is not None and d.get("provider") != ctx.route.provider:
                d = {**d, "provider": ctx.route.provider}
        except Exception:
            d = None

        if lc.authorization_mode == "shadow":
            if d is not None:
                authz = _Authz(key, unbounded="unbounded_reason" in d)
                ctx.authz = authz

                def seen(a: Answer) -> None:
                    authz.latency_ms = a.latency_ms

                lc.authorizer.authorize_in_background(key, nonce, d, actx, seen)
            return _dispatch(fn, args, params, ctx, raw, parsing)

        # enforce
        if path[-1] == "stream":
            raise LancelotBlockedError(customer, "authorization_unsupported", detail=".".join(path))
        if d is None:
            raise LancelotBlockedError(customer, "authorization_refused", detail="the request couldn't be described")
        description = d
        # A best-effort scope runs through an outage, so a permission that lands late is settled by the call, not released.
        best_effort = lc.authorizer.offline_allows(actx)
        unbounded = "unbounded_reason" in description

        def permit(a: Answer) -> Callable[..., Any]:
            if a.kind == "reason_required":
                # Needs a person's approval, and the caller gave no reason to show them. Nothing reserved, nothing sent.
                raise LancelotBlockedError(customer, "authorization_reason_required")
            if a.kind in ("duplicate", "conflict"):
                raise LancelotBlockedError(customer, "authorization_duplicate", detail=a.kind)
            if a.kind == "unavailable" and not best_effort:
                raise LancelotBlockedError(customer, "authorization_unavailable")
            if a.kind == "answer" and a.decision == "hold":
                # Over the agent's approval threshold: nothing reserved, nothing sent. A person decides; the app retries.
                if a.approval:
                    raise LancelotHeldError(customer, a.approval)
                raise LancelotBlockedError(customer, "authorization_refused", detail="approval_required")
            if a.kind == "answer" and a.decision == "refuse":
                raise LancelotBlockedError(
                    customer, "authorization_refused", detail=a.detail or a.reason or None, limiting=a.limiting, refused_model=a.refused_model
                )
            if a.kind not in ("answer", "unavailable"):
                raise LancelotBlockedError(customer, "authorization_unavailable")
            # Allowed, or best effort through an outage: the event still carries the key, in case only the answer was lost.
            ctx.authz = _Authz(key, a.latency_ms, unbounded)
            return self.no_retry(path, raw) or fn

        def ask() -> Answer:
            return lc.authorizer.authorize(key, nonce, description, actx, release_on_give_up=not best_effort)

        if _is_async(fn, self.root):

            async def go() -> Any:
                a = await asyncio.get_running_loop().run_in_executor(None, ask)
                result = _dispatch(permit(a), args, params, ctx, raw, parsing)
                return await result if inspect.isawaitable(result) else result

            return go()
        return _dispatch(permit(ask()), args, params, ctx, raw, parsing)


def _is_async(fn: Any, root: Any) -> bool:
    if inspect.iscoroutinefunction(fn) or inspect.iscoroutinefunction(getattr(fn, "__wrapped__", None)):
        return True
    try:
        return type(object.__getattribute__(root, "_lc_target")).__name__.startswith("Async")
    except Exception:
        return False


def _dispatch(fn: Callable[..., Any], args: Any, params: Params, ctx: _Call, raw: bool, parsing: bool) -> Any:
    """Send the call and observe what comes back. A request the provider rejected before any work
    cost nothing, so its permission settles at zero; any other failure leaves it to Lancelot."""
    try:
        result = fn(*args, **params)
    except BaseException as e:
        if rejected_before_work(e):
            ctx.settle(0)
        raise
    if inspect.isawaitable(result):

        async def finish() -> Any:
            try:
                value = await result
            except BaseException as e:
                if rejected_before_work(e):
                    ctx.settle(0)
                raise
            if not parsing:
                return _observe_raw(ctx, value, params) if raw else _observe(ctx, value)
            parsed = _observe_parse(ctx, value)
            return await parsed if inspect.isawaitable(parsed) else parsed

        return finish()
    if parsing:
        return _observe_parse(ctx, result)
    return _observe_raw(ctx, result, params) if raw else _observe(ctx, result)


def _is_provider_method(fn: Any) -> bool:
    """Only the real clients understand the raw-response header: never send it to a stand-in."""
    module = getattr(type(getattr(fn, "__self__", None)), "__module__", "") or ""
    return module.split(".")[0] in ("openai", "anthropic")


class _HelperSelf:
    """`self` for a provider helper: its client and methods are the wrapped ones, so the requests it sends are seen."""

    def __init__(self, resource: "_Proxy", client: Any) -> None:
        self._client = client
        self._lc_resource = resource

    def __getattr__(self, name: str) -> Any:
        return getattr(self.__dict__["_lc_resource"], name)


class _Proxy:
    """Stands in for the client and its resources along the intercepted paths."""

    def __init__(self, target: Any, path: Path, binding: _Binding, substituted: bool = False) -> None:
        object.__setattr__(self, "_lc_target", target)
        object.__setattr__(self, "_lc_path", path)
        object.__setattr__(self, "_lc_binding", binding)
        #: Inside a stand-in (adapter.substitute): its requests are already observed.
        object.__setattr__(self, "_lc_sub", substituted)

    def __getattr__(self, name: str) -> Any:
        target = object.__getattribute__(self, "_lc_target")
        value = getattr(target, name)
        if name.startswith("__"):
            return value
        path = object.__getattribute__(self, "_lc_path") + (name,)
        b: _Binding = object.__getattribute__(self, "_lc_binding")
        # client.messages.with_raw_response.create is messages.create, returning the raw response.
        raw = "with_raw_response" in path
        if raw:
            path = tuple(p for p in path if p != "with_raw_response")
        # with_streaming_response hands back the HTTP response unread: no usage to check a permission against.
        streaming = "with_streaming_response" in path and bool(b.guarded)
        if streaming:
            path = tuple(p for p in path if p != "with_streaming_response")
        substituted: bool = object.__getattribute__(self, "_lc_sub")
        if callable(value):
            if path in b.guarded or (streaming and (path in b.adapter.methods or path in b.adapter.helpers)):
                return _refuser(path)
            if path in b.adapter.methods and not substituted:
                return b.intercept(path, value, raw)
            if path in b.adapter.helpers:
                return b.helper(self, value)
            if path in (("with_options",), ("copy",)):
                # A copy of the client stays wrapped: its calls would go unreported.
                return lambda *args, **kwargs: b.wrap(value(*args, **kwargs))
        if not substituted and not callable(value) and value is not None:
            sub = b.substitute(path, value)
            if sub is not None:
                return _Proxy(sub, path, b, True)
        if b.is_prefix(path):
            return _Proxy(value, path + (("with_raw_response",) if raw else ()) + (("with_streaming_response",) if streaming else ()), b, substituted)
        return value

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(object.__getattribute__(self, "_lc_target"), name, value)

    def __dir__(self) -> Any:
        return dir(object.__getattribute__(self, "_lc_target"))

    def __repr__(self) -> str:
        return f"<lancelot {object.__getattribute__(self, '_lc_target')!r}>"

    # The client's own context manager (with OpenAI() as client: ...).
    def __enter__(self) -> "_Proxy":
        object.__getattribute__(self, "_lc_target").__enter__()
        return self

    def __exit__(self, *exc: Any) -> Any:
        return object.__getattribute__(self, "_lc_target").__exit__(*exc)

    async def __aenter__(self) -> "_Proxy":
        await object.__getattribute__(self, "_lc_target").__aenter__()
        return self

    async def __aexit__(self, *exc: Any) -> Any:
        return await object.__getattribute__(self, "_lc_target").__aexit__(*exc)


def _refuser(path: Path) -> Callable[..., Any]:
    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise LancelotBlockedError("", "authorization_unsupported", detail=".".join(path))

    return refuse


def _report_raw(ctx: _Call, raw: Any) -> None:
    """Report the usage in a raw response, which the provider client has already read."""
    try:
        body = json.loads(raw.http_response.content)
        ctx.report(ctx.adapter.usage_from_response(body), body, body)
    except Exception:
        pass
    ctx.settle_unreported()


def _observe_raw(ctx: _Call, raw: Any, params: Params) -> Any:
    """with_raw_response: a finished answer is reported now, a stream once its parsed form ends."""
    if params.get("stream") is True:
        return _RawStream(raw, ctx)
    _report_raw(ctx, raw)
    return raw


def _observe_parse(ctx: _Call, value: Any) -> Any:
    """Report first, then hand back what parse() would have returned or raised."""
    if not hasattr(value, "http_response"):
        return _observe(ctx, value)
    _report_raw(ctx, value)
    return value.parse()


def _observe(ctx: _Call, value: Any) -> Any:
    """A finished response is reported now; a stream or stream manager is wrapped to report when it ends."""
    try:
        if value is None or isinstance(value, (dict, list, str, bytes)):
            if isinstance(value, dict):
                ctx.report(ctx.adapter.usage_from_response(value), value, value)
            ctx.settle_unreported()
            return value
        usage = ctx.adapter.usage_from_response(value)
        if usage is not None:
            ctx.report(usage, value, value)
            return value
        if hasattr(value, "model_dump"):  # a pydantic response without usage: leave it alone
            ctx.settle_unreported()
            return value
        if hasattr(value, "__aiter__"):
            return _AsyncStream(value, ctx)
        if hasattr(value, "__iter__") or hasattr(value, "__next__"):
            return _SyncStream(value, ctx)
        if hasattr(value, "__aenter__"):
            return _AsyncManager(value, ctx)
        if hasattr(value, "__enter__"):
            return _SyncManager(value, ctx)
    except Exception:
        pass
    ctx.settle_unreported()
    return value


class _RawStream:
    """A raw response to a streamed call: the stream from parse() reports when it ends."""

    def __init__(self, inner: Any, ctx: _Call) -> None:
        self._lc_inner = inner
        self._lc_ctx = ctx

    def parse(self, *args: Any, **kwargs: Any) -> Any:
        result = self._lc_inner.parse(*args, **kwargs)
        if inspect.isawaitable(result):

            async def finish() -> Any:
                return _observe(self._lc_ctx, await result)

            return finish()
        return _observe(self._lc_ctx, result)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.__dict__["_lc_inner"], name)


class _StreamBase:
    def __init__(self, inner: Any, ctx: _Call) -> None:
        self._lc_inner = inner
        self._lc_ctx = ctx
        self._lc_it: Any = None
        self._lc_usage: Optional[Usage] = None
        self._lc_model_src: Any = None
        self._lc_id_src: Any = None
        self._lc_final = False

    def _lc_see(self, event: Any) -> None:
        try:
            a = self._lc_ctx.adapter
            self._lc_usage = merge_usage(self._lc_usage, a.usage_from_event(event))
            if a.is_final_event(event):
                self._lc_final = True
            if self._lc_model_src is None and a.model_from(event):
                self._lc_model_src = event
            if self._lc_id_src is None and a.id_from(event):
                self._lc_id_src = event
        except Exception:
            pass

    def _lc_finish(self, final: Any = None) -> None:
        ctx = self._lc_ctx
        if ctx.reported:
            return
        try:
            a = ctx.adapter
            if final is not None:
                u = a.usage_from_response(final)
                if u is not None:
                    return ctx.report(u, final, final)
            if self._lc_usage is not None:
                return ctx.report(self._lc_usage, self._lc_model_src, self._lc_id_src or self._lc_model_src, final=self._lc_final)
            # Consumed through a helper (text_stream, until_done): read the SDK's own snapshot.
            for attr in _SNAPSHOTS:
                try:
                    snap = getattr(self._lc_inner, attr, None)
                except Exception:
                    snap = None
                u = a.usage_from_response(snap) if snap is not None else None
                if u is not None:
                    return ctx.report(u, snap, snap, final=a.snapshot_is_final(snap))
        except Exception:
            pass
        finally:
            ctx.settle_unreported()


class _SyncStream(_StreamBase):
    """A sync stream (or the stream() helper's stream) that reports when it ends."""

    def __iter__(self) -> "_SyncStream":
        return self

    def __next__(self) -> Any:
        if self._lc_it is None:
            self._lc_it = iter(self._lc_inner)
        try:
            event = next(self._lc_it)
        except BaseException:
            self._lc_finish()
            raise
        self._lc_see(event)
        return event

    def __enter__(self) -> "_SyncStream":
        enter = getattr(self._lc_inner, "__enter__", None)
        if enter is not None:
            enter()
        return self

    def __exit__(self, *exc: Any) -> Any:
        self._lc_finish()
        exit_ = getattr(self._lc_inner, "__exit__", None)
        return exit_(*exc) if exit_ is not None else None

    def close(self) -> Any:
        self._lc_finish()
        close = getattr(self._lc_inner, "close", None)
        return close() if close is not None else None

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._lc_inner, name)
        if name in _FINALS and callable(attr):

            def final(*args: Any, **kwargs: Any) -> Any:
                result = attr(*args, **kwargs)
                self._lc_finish(result)
                return result

            return final
        return attr


class _AsyncStream(_StreamBase):
    """An async stream (or the async stream() helper's stream) that reports when it ends."""

    def __aiter__(self) -> "_AsyncStream":
        return self

    async def __anext__(self) -> Any:
        if self._lc_it is None:
            self._lc_it = self._lc_inner.__aiter__()
        try:
            event = await self._lc_it.__anext__()
        except BaseException:
            self._lc_finish()
            raise
        self._lc_see(event)
        return event

    async def __aenter__(self) -> "_AsyncStream":
        enter = getattr(self._lc_inner, "__aenter__", None)
        if enter is not None:
            await enter()
        return self

    async def __aexit__(self, *exc: Any) -> Any:
        self._lc_finish()
        exit_ = getattr(self._lc_inner, "__aexit__", None)
        return await exit_(*exc) if exit_ is not None else None

    async def close(self) -> Any:
        self._lc_finish()
        close = getattr(self._lc_inner, "close", None)
        if close is None:
            return None
        r = close()
        return await r if inspect.isawaitable(r) else r

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._lc_inner, name)
        if name in _FINALS and callable(attr):

            async def final(*args: Any, **kwargs: Any) -> Any:
                result = attr(*args, **kwargs)
                if inspect.isawaitable(result):
                    result = await result
                self._lc_finish(result)
                return result

            return final
        return attr


class _SyncManager:
    """`with client.messages.stream(...) as stream:` — wraps the stream it opens."""

    def __init__(self, inner: Any, ctx: _Call) -> None:
        self._lc_inner = inner
        self._lc_ctx = ctx
        self._lc_stream: Optional[_SyncStream] = None

    def __enter__(self) -> _SyncStream:
        self._lc_stream = _SyncStream(self._lc_inner.__enter__(), self._lc_ctx)
        return self._lc_stream

    def __exit__(self, *exc: Any) -> Any:
        if self._lc_stream is not None:
            self._lc_stream._lc_finish()
        return self._lc_inner.__exit__(*exc)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._lc_inner, name)


class _AsyncManager:
    """`async with client.messages.stream(...) as stream:` — wraps the stream it opens."""

    def __init__(self, inner: Any, ctx: _Call) -> None:
        self._lc_inner = inner
        self._lc_ctx = ctx
        self._lc_stream: Optional[_AsyncStream] = None

    async def __aenter__(self) -> _AsyncStream:
        self._lc_stream = _AsyncStream(await self._lc_inner.__aenter__(), self._lc_ctx)
        return self._lc_stream

    async def __aexit__(self, *exc: Any) -> Any:
        if self._lc_stream is not None:
            self._lc_stream._lc_finish()
        return await self._lc_inner.__aexit__(*exc)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._lc_inner, name)


def _wrap(
    lc: "Lancelot",
    client: Any,
    adapter: _Adapter,
    customer_id: Attribution,
    feature: Attribution,
    enforce_flags: Optional[bool],
    workflow: Attribution = None,
    agent_id: Attribution = None,
    owner: OwnerOption = None,
    provider: Optional[str] = None,
    billed_by: Optional[str] = None,
    reason: Attribution = None,
    step: Attribution = None,
) -> Any:
    enforce = lc.flags_enabled if enforce_flags is None else bool(enforce_flags)
    return _Binding(lc, adapter, customer_id, feature, enforce, workflow, agent_id, owner, provider, billed_by, reason, step).wrap(client)


def wrap_openai(
    lc: "Lancelot",
    client: Any,
    *,
    customer_id: Attribution = None,
    feature: Attribution = None,
    enforce_flags: Optional[bool] = None,
    workflow: Attribution = None,
    agent_id: Attribution = None,
    owner: OwnerOption = None,
    provider: Optional[str] = None,
    billed_by: Optional[str] = None,
    reason: Attribution = None,
    step: Attribution = None,
) -> Any:
    """Wrap an OpenAI or AsyncOpenAI client, on OpenAI or any host that takes OpenAI's client.

    customer_id and feature are fixed strings or functions of the call's
    keyword arguments. Without customer_id, the call's `user` (or
    `safety_identifier`) is used. enforce_flags applies Lancelot's throttle,
    pause and model swap before each call (default: on when flags are enabled).

    Calls are priced as the host the client's base_url points at (Together,
    Groq, OpenRouter...). For a host Lancelot doesn't recognize, pass
    provider, such as "vllm"; otherwise they are priced as OpenAI.

    billed_by is the cloud whose bill has these calls: "aws", "azure" or "gcp".
    It is read from the client's base_url; pass it when calls go through a proxy
    or gateway on the way to Bedrock, Azure or Vertex AI.

    reason says why these calls need to spend (up to 500 characters) and step
    names the step of the work (up to 120): fixed strings or functions of the
    call's keyword arguments. Both go with each spending check, for the person
    asked to approve a call over the agent's approval threshold; under
    "enforce" such a call is refused without a reason. Inside lc.run() the
    run's reason and step are the default.

        openai = lc.wrap_openai(OpenAI(), customer_id=user.id, feature="chat")
    """
    return _wrap(lc, client, OPENAI, customer_id, feature, enforce_flags, workflow, agent_id, owner, provider, billed_by, reason, step)


def wrap_anthropic(
    lc: "Lancelot",
    client: Any,
    *,
    customer_id: Attribution = None,
    feature: Attribution = None,
    enforce_flags: Optional[bool] = None,
    workflow: Attribution = None,
    agent_id: Attribution = None,
    owner: OwnerOption = None,
    billed_by: Optional[str] = None,
    reason: Attribution = None,
    step: Attribution = None,
) -> Any:
    """Wrap an Anthropic or AsyncAnthropic client. Without customer_id, the
    call's `metadata={"user_id": ...}` is used. The Bedrock, Vertex and Foundry
    clients work too. billed_by, reason and step: see wrap_openai.

        anthropic = lc.wrap_anthropic(Anthropic(), customer_id=user.id)
    """
    return _wrap(lc, client, ANTHROPIC, customer_id, feature, enforce_flags, workflow, agent_id, owner, billed_by=billed_by, reason=reason, step=step)


def wrap_gemini(
    lc: "Lancelot",
    client: Any,
    *,
    customer_id: Attribution = None,
    feature: Attribution = None,
    enforce_flags: Optional[bool] = None,
    workflow: Attribution = None,
    agent_id: Attribution = None,
    owner: OwnerOption = None,
    billed_by: Optional[str] = None,
    reason: Attribution = None,
    step: Attribution = None,
) -> Any:
    """Wrap a Google Gen AI client (google-genai's genai.Client), for the Gemini API or
    Vertex AI, sync and through client.aio. Every request is recorded, including each
    one that function calling or continuation sends inside a single generate_content(),
    and chats. reason and step: see wrap_openai.

        client = lc.wrap_gemini(genai.Client(), customer_id=user.id)
    """
    return _wrap(lc, client, GEMINI, customer_id, feature, enforce_flags, workflow, agent_id, owner, billed_by=billed_by, reason=reason, step=step)


#: Reasoning models count thinking in the output limit, so a cap there could cut the thinking itself.
_REASONING_MODEL = re.compile(r"^(o\d|gpt-5|codex)", re.IGNORECASE)


def cap_output(provider: str, path: Path, params: Params, cap: int) -> Params:
    """Lower a request's output limit to ``cap``. Never raises a limit, and leaves
    requests alone where a cap would cut thinking rather than the answer:
    Anthropic calls with thinking on, OpenAI reasoning models. Embeddings have
    no output. On anything unexpected the params pass through unchanged."""
    try:

        def num(key: str) -> bool:
            v = params.get(key)
            return isinstance(v, int) and not isinstance(v, bool)

        def lower(key: str) -> Params:
            return {**params, key: cap} if num(key) and params[key] > cap else params

        kind = path[1] if path and path[0] == "beta" and len(path) > 1 else (path[0] if path else "")
        if provider == "anthropic":
            thinking = params.get("thinking")
            if isinstance(thinking, dict) and thinking.get("type") != "disabled":
                return params
            return lower("max_tokens")
        if provider == "openai":
            if kind == "embeddings" or path[-1] == "compact":  # no output limit to lower
                return params
            model = params.get("model") if isinstance(params.get("model"), str) else ""
            reasoning = bool(_REASONING_MODEL.match(model)) or "reasoning_effort" in params or "reasoning" in params
            if kind == "responses":
                if num("max_output_tokens"):
                    return lower("max_output_tokens")
                return params if reasoning else {**params, "max_output_tokens": cap}
            if kind == "chat":
                if num("max_completion_tokens"):
                    return lower("max_completion_tokens")
                if num("max_tokens"):
                    return lower("max_tokens")
                return params if reasoning else {**params, "max_completion_tokens": cap}
            return lower("max_tokens")  # legacy completions
        if provider == "google":
            # Gemini's output limit counts its thinking too, so only calls with thinking turned off are capped.
            config = params.get("config")
            dict_config = isinstance(config, dict)

            def field(obj: Any, snake: str, camel: str) -> Any:
                if isinstance(obj, dict):
                    return obj.get(snake, obj.get(camel))
                return getattr(obj, snake, None)

            if field(field(config, "thinking_config", "thinkingConfig"), "thinking_budget", "thinkingBudget") != 0:
                return params
            current = field(config, "max_output_tokens", "maxOutputTokens")
            if isinstance(current, int) and not isinstance(current, bool) and current <= cap:
                return params
            if dict_config:
                key = "maxOutputTokens" if "maxOutputTokens" in config and "max_output_tokens" not in config else "max_output_tokens"
                return {**params, "config": {**config, key: cap}}
            copy = getattr(config, "model_copy", None)
            return {**params, "config": copy(update={"max_output_tokens": cap})} if callable(copy) else params
        return params
    except Exception:
        return params
