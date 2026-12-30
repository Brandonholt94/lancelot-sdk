"""OpenAI Agents SDK (openai-agents): a tracing processor that reports every
agent run to Lancelot, with its cost, its customer and its outcome.

    from agents import Runner, add_trace_processor, trace
    from lancelotwatch import lancelot
    from lancelotwatch.integrations.openai_agents import LancelotTracingProcessor

    add_trace_processor(LancelotTracingProcessor(lancelot()))

    with trace("support_reply", metadata={"customer_id": user.id}):
        result = await Runner.run(triage_agent, question)

How a trace maps to Lancelot:
  - The trace is one run. Its run ID is the trace ID and its workflow the trace name.
  - Each model call (a generation or response span) is one usage event, with
    its tokens, model, the agent that made it and the attempt.
  - A model call that errors makes the calls after it count as the next attempt.
  - Each call to a tool with a price in tool_costs is recorded as a cost of the run.
  - When the trace ends, the run is completed, or failure if an agent or the
    runner recorded an error (a tripped guardrail, too many turns, a model error).
    Confirm a result later with lc.outcome(trace_id, "success", confirmed_by="code").
  - Inside lc.run(), the trace joins that run instead, and lc.run() records the outcome.

Reads only model names, token counts, agent and tool names and whether a span
errored. Never reads prompts, completions or tool inputs and outputs. Never
raises into the agent run.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, Mapping, Optional, Tuple, Union

from .._run import current_run

if TYPE_CHECKING:
    from .._client import Lancelot

try:  # Subclass the real interface when openai-agents is installed.
    from agents.tracing import TracingProcessor as _Base  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - the module still imports without it

    class _Base:  # type: ignore[no-redef]
        pass


__all__ = ["LancelotTracingProcessor"]

#: Trace metadata keys read for the customer, in order.
CUSTOMER_KEYS = ("customer_id", "customerId", "lancelot_customer_id")
_LLM_SPANS = ("generation", "response")
_KNOWN_PROVIDERS = {"openai", "anthropic", "google", "gemini", "azure", "bedrock", "mistral", "groq", "xai", "deepseek", "cohere"}


@dataclass
class _TraceRun:
    run_id: str
    workflow: Optional[str] = None
    customer_id: Optional[str] = None
    feature: Optional[str] = None
    owner: Optional[Dict[str, str]] = None
    tags: Optional[Dict[str, str]] = None
    agent_id: Optional[str] = None  # the first agent that ran
    attempt: int = 1
    record_outcome: bool = True
    failed: bool = False
    failure_label: Optional[str] = None
    guardrail_tripped: bool = False
    usage_calls: int = 0  # model calls that reported tokens
    agents: Dict[str, str] = field(default_factory=dict)  # agent span id -> agent name
    parents: Dict[str, Optional[str]] = field(default_factory=dict)  # span id -> parent span id
    turns: Dict[str, int] = field(default_factory=dict)  # turn span id -> usage_calls when it started
    # Model names from model spans that carried no tokens, by parent span: the turn's usage is reported under it.
    turn_models: Dict[str, str] = field(default_factory=dict)


def _get(obj: Any, key: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        return obj.get(key)
    return getattr(obj, key, None)


def _int(v: Any) -> int:
    try:
        n = int(v or 0)
    except (TypeError, ValueError):
        return 0
    return max(0, n)


def _str(v: Any) -> Optional[str]:
    if v is None or isinstance(v, bool):
        return None
    s = str(v).strip()
    return s or None


def _tokens(usage: Any) -> Optional[Tuple[int, int, int, int]]:
    """(input, output, cached input, cache write) from a span's usage, in any of the SDK's shapes."""
    if usage is None:
        return None
    inp = _int(_get(usage, "input_tokens") or _get(usage, "prompt_tokens"))
    out = _int(_get(usage, "output_tokens") or _get(usage, "completion_tokens"))
    details = _get(usage, "input_tokens_details") or _get(usage, "prompt_tokens_details")
    cached = _int(_get(details, "cached_tokens") or _get(usage, "cached_input_tokens"))
    write = _int(_get(details, "cache_write_tokens") or _get(usage, "cache_write_input_tokens"))
    if inp == 0 and out == 0:
        return None
    return inp, out, cached, write


def split_model(model: str, provider: Optional[str] = None) -> Tuple[str, str]:
    """("anthropic", "claude-sonnet-4-5") from "litellm/anthropic/claude-sonnet-4-5"; "openai" when nothing says otherwise."""
    name = model.strip()
    for prefix in ("litellm/", "any-llm/", "openai/", "aisdk/"):
        if name.startswith(prefix) and "/" in name[len(prefix):]:
            name = name[len(prefix):]
    if "/" in name:
        head, rest = name.split("/", 1)
        if head.lower() in _KNOWN_PROVIDERS and rest:
            head = "google" if head.lower() == "gemini" else head.lower()
            return provider or head, rest
    if provider:
        return provider, name
    low = name.lower()
    if low.startswith("claude"):
        return "anthropic", name
    if low.startswith("gemini"):
        return "google", name
    return "openai", name


def _failure_label(error: Any) -> str:
    data = _get(error, "data")
    data = data if isinstance(data, Mapping) else {}
    if "guardrail" in data:
        return "guardrail"
    if "max_turns" in data:
        return "max_turns"
    detail = data.get("error")
    message = f"{_get(error, 'message') or ''} {detail if isinstance(detail, str) else ''}".lower()
    if "guardrail" in message or "tripwire" in message:
        return "guardrail"
    if "max turns" in message or "max_turns" in message:
        return "max_turns"
    return "agent_error"


class LancelotTracingProcessor(_Base):  # type: ignore[misc,valid-type]
    """A TracingProcessor for the OpenAI Agents SDK. Register it once at startup:

        add_trace_processor(LancelotTracingProcessor(lc))

    Args:
        lc: The Lancelot client. Default: lancelotwatch.lancelot().
        customer_id: A function that takes the trace and returns your customer ID.
            Default: the trace metadata's "customer_id", then the enclosing lc.run().
        customer_from_group_id: Use the trace's group_id as the customer when
            nothing else names one. Off by default: a group_id is often a chat thread.
        feature: A feature tag for every call. The trace metadata's "feature" wins.
        default_model: The model to report when a span doesn't name one: a name, or
            a name per agent, e.g. {"triage": "gpt-5-mini", "*": "gpt-5"}. Responses
            spans name the model only while trace_include_sensitive_data is on.
        provider: Force the provider name, e.g. "azure". Default: from the model name.
        tool_costs: Price per call in US dollars by tool name, e.g. {"web_search": 0.01}.
            Each call to a priced tool is recorded as a cost of the run.
        record_outcomes: Record each run's outcome when its trace ends. Default True.
    """

    def __init__(
        self,
        lc: Optional["Lancelot"] = None,
        *,
        customer_id: Optional[Callable[[Any], Optional[str]]] = None,
        customer_from_group_id: bool = False,
        feature: Optional[str] = None,
        default_model: Union[str, Mapping[str, str], None] = None,
        provider: Optional[str] = None,
        tool_costs: Optional[Mapping[str, float]] = None,
        record_outcomes: bool = True,
    ) -> None:
        if lc is None:
            from .. import lancelot

            lc = lancelot()
        self._lc = lc
        self._customer_fn = customer_id
        self._customer_from_group = bool(customer_from_group_id)
        self._feature = feature
        self._default_model: Union[str, Mapping[str, str], None] = default_model
        self._provider = provider
        self._tool_costs = dict(tool_costs or {})
        self._record_outcomes = bool(record_outcomes)
        self._runs: Dict[str, _TraceRun] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------- traces

    def on_trace_start(self, trace: Any) -> None:
        try:
            trace_id = _str(_get(trace, "trace_id"))
            if not trace_id:
                return
            state = self._new_run(trace_id, _get(trace, "name"), _get(trace, "metadata"), trace)
            with self._lock:
                self._runs[trace_id] = state
        except Exception as e:
            self._lc._report(e)

    def on_trace_end(self, trace: Any) -> None:
        try:
            trace_id = _str(_get(trace, "trace_id"))
            with self._lock:
                state = self._runs.pop(trace_id, None) if trace_id else None
            if state is None or not state.record_outcome or not self._record_outcomes:
                return
            from .._run import RunState

            if state.failed:
                outcome = "failure"
                label = "guardrail" if state.guardrail_tripped else state.failure_label
            else:
                outcome, label = "completed", None
            self._lc._record_outcome(
                RunState(
                    run_id=state.run_id,
                    customer_id=state.customer_id,
                    workflow=state.workflow,
                    agent_id=state.agent_id,
                    owner=state.owner,
                ),
                outcome,
                {"label": label},
            )
        except Exception as e:
            self._lc._report(e)

    # -------------------------------------------------------------- spans

    def on_span_start(self, span: Any) -> None:
        try:
            state = self._run_for(span)
            if state is None:
                return
            span_id = _str(_get(span, "span_id")) or ""
            data = _get(span, "span_data")
            kind = _get(data, "type")
            with self._lock:
                state.parents[span_id] = _str(_get(span, "parent_id"))
                if kind == "agent":
                    name = _str(_get(data, "name"))
                    if name:
                        state.agents[span_id] = name
                        state.agent_id = state.agent_id or name
                elif kind == "turn":
                    state.turns[span_id] = state.usage_calls
        except Exception as e:
            self._lc._report(e)

    def on_span_end(self, span: Any) -> None:
        try:
            state = self._run_for(span)
            if state is None:
                return
            data = _get(span, "span_data")
            kind = _get(data, "type")
            error = _get(span, "error")
            if kind in _LLM_SPANS:
                self._model_call(state, span, data, error)
            elif kind == "turn":
                self._turn(state, span, data)
            elif kind == "function":
                self._tool_call(state, span, data)
            elif kind == "guardrail" and _get(data, "triggered"):
                with self._lock:
                    state.guardrail_tripped = True
            # The runner puts the error that stopped a run on its agent, turn or task span.
            if error and kind in ("agent", "turn", "task"):
                with self._lock:
                    state.failed = True
                    state.failure_label = state.failure_label or _failure_label(error)
        except Exception as e:
            self._lc._report(e)

    def shutdown(self) -> None:
        self._lc.flush()

    def force_flush(self) -> None:
        self._lc.flush()

    # ------------------------------------------------------------ helpers

    def _new_run(self, trace_id: str, name: Any, metadata: Any, trace: Any) -> _TraceRun:
        meta = metadata if isinstance(metadata, Mapping) else {}
        customer = None
        if self._customer_fn is not None and trace is not None:
            try:
                customer = _str(self._customer_fn(trace))
            except Exception as e:
                self._lc._report(e)
        if not customer:
            customer = next((_str(meta.get(k)) for k in CUSTOMER_KEYS if _str(meta.get(k))), None)
        feature = _str(meta.get("feature")) or self._feature
        outer = current_run()
        if outer is not None:
            # Inside lc.run(): the agents' calls belong to that run, and lc.run() records the outcome.
            return _TraceRun(
                run_id=outer.run_id,
                workflow=outer.workflow or _str(name),
                customer_id=customer or outer.customer_id,
                feature=feature,
                owner=outer.owner,
                tags=outer.tags,
                agent_id=outer.agent_id,
                attempt=outer.attempt,
                record_outcome=False,
            )
        if not customer and self._customer_from_group and trace is not None:
            customer = _str(_get(trace, "group_id"))
        return _TraceRun(run_id=trace_id[:200], workflow=_str(name), customer_id=customer, feature=feature)

    def _run_for(self, span: Any) -> Optional[_TraceRun]:
        trace_id = _str(_get(span, "trace_id"))
        if not trace_id:
            return None
        with self._lock:
            state = self._runs.get(trace_id)
            if state is None:
                # A span from a trace that started before this processor was added: still count its cost.
                state = self._new_run(trace_id, None, _get(span, "trace_metadata"), None)
                self._runs[trace_id] = state
            return state

    def _fallback_model(self, agent: Optional[str]) -> str:
        d = self._default_model
        if isinstance(d, Mapping):
            return _str(d.get(agent or "")) or _str(d.get("*")) or "unknown"
        return _str(d) or "unknown"

    def _agent_for(self, state: _TraceRun, span_id: Optional[str]) -> Optional[str]:
        seen = 0
        node = span_id
        while node and seen < 100:
            if node in state.agents:
                return state.agents[node]
            node = state.parents.get(node)
            seen += 1
        return state.agent_id

    def _model_call(self, state: _TraceRun, span: Any, data: Any, error: Any) -> None:
        response = _get(data, "response") or _get(data, "_response")
        tokens = _tokens(_get(data, "usage")) or _tokens(_get(response, "usage"))
        span_id = _str(_get(span, "span_id"))
        with self._lock:
            attempt = state.attempt
            if tokens:
                state.usage_calls += 1
            if error:
                state.attempt = min(1000, state.attempt + 1)  # what follows is a retry
            agent = self._agent_for(state, _str(_get(span, "parent_id")))
        named = _str(_get(data, "model")) or _str(_get(response, "model"))
        if not tokens:
            parent_id = _str(_get(span, "parent_id"))
            if named and parent_id:
                with self._lock:
                    state.turn_models[parent_id] = named
            return
        model = named or self._fallback_model(agent)
        # The provider's response ID dedupes this call against a wrapped client reporting it too.
        response_id = _str(_get(response, "id")) or _str(_get(data, "response_id")) or _str(_get(data, "_response_id"))
        provider, name = split_model(model, self._provider)
        inp, out, cached, write = tokens
        self._lc.track(
            state.customer_id,
            provider,
            name,
            inp,
            out,
            cached_input_tokens=cached,
            cache_write_tokens=write,
            feature=state.feature,
            idempotency_key=response_id or (f"oa_{span_id}" if span_id else None),
            workflow=state.workflow,
            run_id=state.run_id,
            attempt=attempt,
            agent_id=agent,
            owner=state.owner,
            tags=state.tags,
            _inherit_run=False,
        )

    def _turn(self, state: _TraceRun, span: Any, data: Any) -> None:
        """A turn's usage, for turns whose model calls carried none."""
        span_id = _str(_get(span, "span_id")) or ""
        with self._lock:
            before = state.turns.pop(span_id, None)
            named = state.turn_models.pop(span_id, None)
            if before is None or state.usage_calls != before:
                return
        tokens = _tokens(_get(data, "usage"))
        if not tokens:
            return
        agent = _str(_get(data, "agent_name")) or state.agent_id
        provider, name = split_model(named or self._fallback_model(agent), self._provider)
        inp, out, cached, write = tokens
        self._lc.track(
            state.customer_id,
            provider,
            name,
            inp,
            out,
            cached_input_tokens=cached,
            cache_write_tokens=write,
            feature=state.feature,
            idempotency_key=f"oa_{span_id}" if span_id else None,
            workflow=state.workflow,
            run_id=state.run_id,
            attempt=state.attempt,
            agent_id=agent,
            owner=state.owner,
            tags=state.tags,
            _inherit_run=False,
        )

    def _tool_call(self, state: _TraceRun, span: Any, data: Any) -> None:
        tool = _str(_get(data, "name"))
        price = self._tool_costs.get(tool or "")
        if tool and price is not None:
            with self._lock:
                agent = self._agent_for(state, _str(_get(span, "parent_id")))
            span_id = _str(_get(span, "span_id"))
            self._lc.track_cost(
                "tool",
                tool[:200],
                "calls",
                1,
                cost_usd=price,
                customer_id=state.customer_id,
                feature=state.feature,
                workflow=state.workflow,
                run_id=state.run_id,
                step=re.sub(r"\s+", "_", tool)[:100],
                agent_id=agent,
                owner=state.owner,
                tags=state.tags,
                idempotency_key=f"oa_{span_id}" if span_id else None,
            )
