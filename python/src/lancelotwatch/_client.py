"""The Lancelot client: buffers usage events and ships them in batches from a
background thread. Fire-and-forget by design: nothing here ever raises into
the host application (except LancelotBlockedError, on purpose), and an outage
on our side costs at most some dropped events.

A port of the Node SDK's client.ts, speaking the same HTTP API.
"""

from __future__ import annotations

import asyncio
import atexit
import json
import logging
import math
import os
import re
import threading
import time
import urllib.error
import urllib.request
import weakref
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Deque, Dict, List, Mapping, Optional, Tuple, Union

from ._authorize import MODES, Authorizer
from ._guard import Guard, Signal
from ._run import CONFIRMERS, OUTCOMES, OWNER_TYPES, Run, RunState, current_run
from ._version import __version__

log = logging.getLogger("lancelotwatch")

#: SDK traffic has its own host, separate from the dashboard (app.lancelot.watch).
DEFAULT_BASE_URL = "https://api.lancelot.watch"
#: Older servers send only throttled: true. Treat that as this many calls per minute.
DEFAULT_THROTTLE_CPM = 10
USER_AGENT = f"lancelot-python/{__version__}"

#: (method, url, headers, body, timeout seconds) -> (status, headers, body)
Transport = Callable[[str, str, Dict[str, str], Optional[bytes], float], Tuple[int, Dict[str, str], bytes]]

_REASON_TEXT = {
    "paused": "is paused",
    "throttled": "is over their calls-per-minute limit",
    "runaway": "was stopped by Lancelot's emergency stop (runaway usage)",
    "budget": "has reached their AI budget",
    "authorization_refused": "was refused by a Lancelot spending check",
    "authorization_unavailable": "couldn't be authorized: Lancelot didn't answer and a hard budget applies",
    "authorization_duplicate": "reused a permission another attempt holds",
    "authorization_unsupported": "can't be authorized before it starts; use messages.create(stream=True)",
    "authorization_held": "is waiting for a person to approve it",
    "authorization_reason_required": "needs a person's approval and gave no reason: pass reason to lc.run(), run.reason() or the wrapper",
}


class LancelotBlockedError(Exception):
    """Raised before a model call when the customer is paused, over their
    calls-per-minute limit ("throttled"), stopped by the emergency stop
    ("runaway"), or over their hourly or daily budget ("budget"). Catch it to
    show your own message.

    With spending authorization on, also: "authorization_refused" (a budget had
    no room, the request had no provable ceiling, or its agent may not use that
    model: detail "model_not_allowed", "vendor_not_allowed" or "model_unknown"),
    "authorization_unavailable" (Lancelot didn't answer in time and a hard
    budget applies),
    "authorization_duplicate" (the attempt's permission was already used),
    "authorization_unsupported" (a kind of call that can't be checked before it
    starts), and "authorization_reason_required" (the call is over its agent's
    approval threshold and gave no reason to show the person asked). For
    refusals, detail says why and limiting names the budget.
    """

    def __init__(
        self,
        customer_id: str,
        reason: str,
        detail: Optional[str] = None,
        limiting: Optional[Dict[str, Any]] = None,
        refused_model: Optional[str] = None,
    ) -> None:
        who = f"customer {customer_id}" if customer_id else "this call"
        why = ": ".join(x for x in (detail, refused_model) if x)
        super().__init__(f"Lancelot: {who} {_REASON_TEXT.get(reason, 'is blocked')}" + (f" ({why})" if why else ""))
        self.customer_id = customer_id
        self.reason = reason
        self.detail = detail
        self.limiting = limiting
        #: A model rule's refusal: the model refused ("provider/model"). It may be a fallback in OpenRouter's "models" list.
        self.refused_model = refused_model


def _num(v: Any) -> Optional[float]:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


class LancelotHeldError(LancelotBlockedError):
    """Raised before a call that would take an agent past its approval
    threshold (reason "authorization_held"). Nothing was sent or spent. A
    person approves or denies at approval_url (or in Slack); then retry the
    same call, e.g. after lc.wait_for_approval(e). The retry is checked from
    scratch: budgets still apply.
    """

    def __init__(self, customer_id: str, approval: Dict[str, Any]) -> None:
        url = approval.get("url") if isinstance(approval.get("url"), str) else None
        super().__init__(customer_id, "authorization_held", detail=url)
        self.approval_id: str = str(approval.get("id"))
        self.approval_url: Optional[str] = url
        self.expires_at: Optional[str] = approval.get("expires_at") if isinstance(approval.get("expires_at"), str) else None
        self.scope: str = "run" if approval.get("scope") == "run" else "call"
        self.threshold_usd = _num(approval.get("threshold_usd"))
        self.requested_usd = _num(approval.get("requested_usd"))
        self.run_spent_usd = _num(approval.get("run_spent_usd"))
        self.approved_up_to_usd = _num(approval.get("approved_up_to_usd"))
        #: The agent's reason on the request and the step it named: the first given. None when it has none.
        self.request_reason: Optional[str] = approval.get("request_reason") if isinstance(approval.get("request_reason"), str) and approval.get("request_reason") else None
        self.step: Optional[str] = approval.get("step") if isinstance(approval.get("step"), str) and approval.get("step") else None


_APPROVAL_ID = re.compile(r"^[0-9a-fA-F-]{36}$")


@dataclass(frozen=True)
class CustomerFlags:
    """Lancelot's current decisions for one customer."""

    throttled: bool = False
    paused: bool = False
    #: Calls per minute allowed for this customer, or None for no limit.
    throttle_cpm: Optional[int] = None
    #: (from_model, to_model): the cheaper model to use instead, or None.
    downgrade: Optional[Tuple[str, str]] = None
    #: Most output tokens a call may ask for. Lancelot only lowers max_tokens, never raises it.
    max_output_tokens: Optional[int] = None


_NO_FLAGS = CustomerFlags()

_CLOUDS = ("aws", "azure", "gcp")
_UNIT = re.compile(r"^[a-z][a-z0-9_]{1,31}$")
_TAG_KEY = re.compile(r"^[a-z][a-z0-9_]{0,39}$")


def _non_neg(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0


def _clean_owner(owner: Any) -> Optional[Dict[str, str]]:
    """{"type": "department", "id": "legal"} (or a (type, id) pair); anything else is dropped."""
    if isinstance(owner, (tuple, list)) and len(owner) == 2:
        owner = {"type": owner[0], "id": owner[1]}
    if isinstance(owner, dict) and owner.get("type") in OWNER_TYPES and owner.get("id"):
        return {"type": str(owner["type"]), "id": str(owner["id"])[:200]}
    return None


def _clean_tags(tags: Any) -> Optional[Dict[str, str]]:
    """At most 10 tags with lowercase keys and short values; anything else is dropped."""
    if not isinstance(tags, dict):
        return None
    out: Dict[str, str] = {}
    for k, v in tags.items():
        if len(out) >= 10:
            break
        if isinstance(k, str) and _TAG_KEY.match(k) and isinstance(v, (str, int, float, bool)):
            out[k] = str(v)[:100]
    return out or None


def _urllib_transport(method: str, url: str, headers: Dict[str, str], body: Optional[bytes], timeout: float) -> Tuple[int, Dict[str, str], bytes]:
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res:
            return res.status, {k.lower(): v for k, v in res.headers.items()}, res.read()
    except urllib.error.HTTPError as e:
        return e.code, {k.lower(): v for k, v in (e.headers or {}).items()}, e.read() if e.fp else b""


def _clamp_int(v: Any) -> int:
    try:
        n = float(v)
    except (TypeError, ValueError):
        return 0
    if not math.isfinite(n) or n < 0:
        return 0
    return min(100_000_000, int(n))


def _iso(dt: Optional[datetime]) -> str:
    dt = dt or datetime.now(timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


# Flush every live client at interpreter exit (best effort, bounded).
_clients: "weakref.WeakSet[Lancelot]" = weakref.WeakSet()


@atexit.register
def _flush_all_at_exit() -> None:
    for c in list(_clients):
        try:
            c.shutdown(timeout=2.0)
        except Exception:
            pass


def _after_fork_in_child() -> None:
    # Threads don't survive fork, and a lock held at fork time would never be
    # released in the child: give every client fresh ones.
    for c in list(_clients):
        try:
            c._reset_after_fork()
        except Exception:
            pass


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


class Lancelot:
    """Reports usage to Lancelot and applies its decisions.

    Args:
        api_key: lc_live_… or lc_test_… from your dashboard. Defaults to LANCELOT_API_KEY.
        base_url: Defaults to https://api.lancelot.watch (or LANCELOT_BASE_URL).
        flush_interval: Seconds to buffer events before sending. Default 2.
        max_batch_size: Max events per request. Default 100, hard max 500.
        max_queue_size: Events held while the API is unreachable; oldest dropped first. Default 10,000.
        enable_flags: Poll for throttle, pause and model-swap decisions and enforce them. Default False.
        flags_interval: Flag poll interval in seconds. Default 60.
        on_error: Called on delivery problems. Default: a warning at most once a minute.
        disabled: No network at all (tests). Events are dropped.
        breaker: Emergency-stop overrides for this process, e.g. {"max_calls_per_minute": 2000};
            False turns the stop off. Defaults come from your Lancelot settings.
        authorization: Spending authorization (pilot). "shadow" checks every Anthropic Messages
            call against your budgets in the background and blocks nothing; "enforce" asks first
            and runs a call only when every budget has room. Default "off".
        authorization_timeout: Seconds an enforced call waits for Lancelot's answer. Default 1.5.
        transport: Custom HTTP function (testing).
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        base_url: Optional[str] = None,
        flush_interval: float = 2.0,
        max_batch_size: int = 100,
        max_queue_size: int = 10_000,
        enable_flags: bool = False,
        flags_interval: float = 60.0,
        on_error: Optional[Callable[[Exception], None]] = None,
        disabled: bool = False,
        breaker: Union[Mapping[str, Any], bool, None] = None,
        authorization: str = "off",
        authorization_timeout: float = 1.5,
        transport: Optional[Transport] = None,
    ) -> None:
        self._api_key = api_key or os.environ.get("LANCELOT_API_KEY") or None
        self._base_url = (base_url or os.environ.get("LANCELOT_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self._flush_interval = max(0.05, float(flush_interval))
        self._max_batch = min(500, max(1, int(max_batch_size)))
        self._max_queue = max(1, int(max_queue_size))
        self._disabled = bool(disabled)
        self._transport: Transport = transport or _urllib_transport
        self._on_error = on_error or self._warn
        self._last_warn = 0.0

        self._lock = threading.Lock()  # queue, flags, buckets
        self._send_lock = threading.Lock()  # one sender at a time
        self._queue: Deque[Dict[str, Any]] = deque()
        self._outcomes: Deque[Dict[str, Any]] = deque()
        self._wake = threading.Event()
        self._stopping = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._pid = os.getpid()
        self._backoff_until = 0.0

        self._flags: Dict[str, CustomerFlags] = {}
        self._buckets: Dict[str, List[float]] = {}  # customer -> [tokens, at, cpm]
        self._flags_thread: Optional[threading.Thread] = None
        self._flags_interval = max(5.0, float(flags_interval))
        self.flags_enabled = bool(enable_flags)
        #: Emergency stop and budgets, enforced locally.
        self.guard = Guard(breaker, self._send_signal_async)
        if authorization not in MODES:
            self._on_error(ValueError(f'authorization must be "off", "shadow" or "enforce", not {authorization!r}. Leaving it off.'))
            authorization = "off"
        #: Spending authorization (pilot): off, shadow or enforce. See _authorize.py.
        self.authorization_mode = authorization if self._active else "off"
        self.authorizer = Authorizer(self._authorization_post, authorization_timeout, self._report)

        if not self._api_key and not self._disabled:
            self._on_error(RuntimeError("no API key: set LANCELOT_API_KEY or pass api_key. Events will be dropped."))
        if self.flags_enabled and self._active:
            self._flags_thread = threading.Thread(target=self._flags_loop, name="lancelot-flags", daemon=True)
            self._flags_thread.start()
        _clients.add(self)

    # ------------------------------------------------------------------ usage

    @property
    def _active(self) -> bool:
        return not self._disabled and bool(self._api_key)

    def track(
        self,
        customer_id: Optional[str],
        provider: str,
        model: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        *,
        cached_input_tokens: int = 0,
        cache_write_tokens: int = 0,
        cache_write_1h_tokens: int = 0,
        feature: Optional[str] = None,
        occurred_at: Optional[datetime] = None,
        idempotency_key: Optional[str] = None,
        unit: Optional[str] = None,
        quantity: Optional[float] = None,
        cost_usd: Optional[float] = None,
        workflow: Optional[str] = None,
        run_id: Optional[str] = None,
        step: Optional[str] = None,
        attempt: Optional[int] = None,
        agent_id: Optional[str] = None,
        owner: Any = None,
        tags: Optional[Dict[str, str]] = None,
        billed_by: Optional[str] = None,
        _inherit_run: bool = True,
        _authorization_key: Optional[str] = None,
        _authorization_latency_ms: Optional[float] = None,
    ) -> None:
        """Record one model call. Returns immediately; never raises.

        input_tokens is the whole prompt: cache reads and writes are parts of it.
        customer_id may be None since 0.3.0: attribute internal tools and agents
        with owner={"type": "department", "id": "legal"} or agent_id instead.
        billed_by is the cloud whose bill has the call: "aws", "azure" or "gcp".
        Inside lc.run(), the run fills in whatever this call leaves out.
        """
        try:
            if not self._active or not model or not provider:
                return
            run = current_run() if _inherit_run else None
            if run is not None:
                same_run = run_id is None or run_id == run.run_id
                customer_id = customer_id or run.customer_id
                workflow = workflow or run.workflow
                agent_id = agent_id or run.agent_id
                owner = owner or run.owner
                tags = tags or run.tags
                if attempt is None and same_run:
                    attempt = run.attempt
                run_id = run_id or run.run_id
            unit_name = str(unit).lower() if unit else "tokens"
            tokens = unit_name == "tokens"
            inp = _clamp_int(input_tokens) if tokens else 0
            cached = min(inp, _clamp_int(cached_input_tokens))
            wire: Dict[str, Any] = {
                "provider": str(provider).lower()[:50],
                "model": str(model)[:200],
                "input_tokens": inp,
                "output_tokens": _clamp_int(output_tokens) if tokens else 0,
                "cached_input_tokens": cached,
                "occurred_at": _iso(occurred_at),
            }
            if customer_id:
                wire["customer_id"] = str(customer_id)[:200]
            if not tokens:
                wire["unit"] = unit_name
                wire["quantity"] = min(1e12, float(quantity)) if _non_neg(quantity) else 0
            if _non_neg(cost_usd):
                wire["cost_usd"] = min(100_000.0, float(cost_usd))  # type: ignore[arg-type]
            if workflow:
                wire["workflow"] = str(workflow)[:100]
            if run_id:
                wire["run_id"] = str(run_id)[:200]
            if step:
                wire["step"] = str(step)[:100]
            if isinstance(attempt, int) and not isinstance(attempt, bool) and attempt >= 1:
                wire["attempt"] = min(1000, attempt)
            if agent_id:
                wire["agent_id"] = str(agent_id)[:100]
            own = _clean_owner(owner)
            if own:
                wire["owner"] = own
            tg = _clean_tags(tags)
            if tg:
                wire["tags"] = tg
            # Cache writes are parts of the prompt too; sent only when there are some.
            w5 = min(inp - cached, _clamp_int(cache_write_tokens)) if tokens else 0
            w1 = min(inp - cached - w5, _clamp_int(cache_write_1h_tokens)) if tokens else 0
            if w5 > 0:
                wire["cache_write_input_tokens"] = w5
            if w1 > 0:
                wire["cache_write_1h_input_tokens"] = w1
            # An unknown name would have the server refuse the whole batch, so it's left out.
            if billed_by in _CLOUDS:
                wire["billed_by"] = billed_by
            if feature:
                wire["feature"] = str(feature)[:100]
            if idempotency_key:
                wire["idempotency_key"] = str(idempotency_key)[:200]
            # Set by the wrapper: the spending permission this call used. The event settles it.
            if _authorization_key:
                wire["authorization_key"] = str(_authorization_key)[:200]
            if _non_neg(_authorization_latency_ms):
                wire["authorization_latency_ms"] = min(600_000, int(round(_authorization_latency_ms)))  # type: ignore[arg-type]

            # Feed the local guard (only when enforcing; it needs the server's prices).
            # A reported cost counts as is; other units count only when their cost is reported.
            if self.flags_enabled and "customer_id" in wire:
                if "cost_usd" in wire:
                    usd: Optional[float] = wire["cost_usd"]
                elif tokens:
                    usd = self.guard.cost_usd(wire["provider"], wire["model"], inp, wire["output_tokens"], cached, w5, w1)
                else:
                    usd = None
                if usd is not None:
                    self.guard.note_spend(wire["customer_id"], usd)

            with self._lock:
                if len(self._queue) >= self._max_queue:
                    self._queue.popleft()
                self._queue.append(wire)
                full = len(self._queue) >= self._max_batch
            self._ensure_worker()
            if full:
                self._wake.set()
        except Exception as e:  # never into the host app
            self._report(e)

    def track_cost(
        self,
        provider: str,
        model: str,
        unit: str,
        quantity: float,
        *,
        cost_usd: Optional[float] = None,
        customer_id: Optional[str] = None,
        feature: Optional[str] = None,
        workflow: Optional[str] = None,
        run_id: Optional[str] = None,
        step: Optional[str] = None,
        agent_id: Optional[str] = None,
        owner: Any = None,
        tags: Optional[Dict[str, str]] = None,
        occurred_at: Optional[datetime] = None,
        idempotency_key: Optional[str] = None,
        billed_by: Optional[str] = None,
    ) -> None:
        """Record a cost that isn't a wrapped LLM call: voice minutes, characters,
        images, video, search, a paid API. Pass cost_usd when you know it;
        otherwise Lancelot prices it with your workspace's rate for the unit.

            lc.track_cost("elevenlabs", "eleven_v3", "characters", 1840, cost_usd=0.0552, customer_id=user.id)
        """
        unit_name = str(unit or "").lower()
        if not _UNIT.match(unit_name) or unit_name == "tokens":
            self._report(ValueError(f'track_cost: unit "{unit}" is not valid (lowercase letters, digits, underscores; not "tokens")'))
            return
        self.track(
            customer_id,
            provider,
            model,
            feature=feature,
            occurred_at=occurred_at,
            idempotency_key=idempotency_key,
            unit=unit_name,
            quantity=quantity,
            cost_usd=cost_usd,
            workflow=workflow,
            run_id=run_id,
            step=step,
            agent_id=agent_id,
            owner=owner,
            tags=tags,
            billed_by=billed_by,
        )

    def run(
        self,
        *,
        customer_id: Optional[str] = None,
        workflow: Optional[str] = None,
        agent_id: Optional[str] = None,
        owner: Any = None,
        run_id: Optional[str] = None,
        tags: Optional[Dict[str, str]] = None,
        reason: Optional[str] = None,
        step: Optional[str] = None,
    ) -> Run:
        """One unit of work, e.g. one invoice extracted or one ticket answered.

            with lc.run(customer_id=user.id, workflow="invoice_extraction") as run:
                draft = openai.chat.completions.create(...)
                if not valid(draft):
                    run.retry()
                    ...

        Works with `async with` too. Ends as completed (it ran; nobody has
        confirmed the result), or failure if the block raises (the exception
        propagates), unless you call run.outcome(). Confirm a result with
        run.outcome("success", confirmed_by="code"), or later with lc.outcome().

        reason says why the run needs to spend (up to 500 characters) and step
        names the step of the work (up to 120). Both go with each spending
        check, for the person asked to approve a call over the agent's approval
        threshold; under "enforce" such a call is refused without a reason.
        Change them as the run goes with run.reason().
        """
        return Run(self, customer_id=customer_id, workflow=workflow, agent_id=agent_id,
                   owner=_clean_owner(owner), run_id=run_id, tags=tags, reason=reason, step=step)

    def outcome(
        self,
        run_id: str,
        outcome: str,
        *,
        confirmed_by: Optional[str] = None,
        label: Optional[str] = None,
        units_delivered: Optional[float] = None,
        human_review_seconds: Optional[float] = None,
        human_review_cost_usd: Optional[float] = None,
    ) -> None:
        """Record or replace a run's outcome after it ended, e.g. once the customer accepts
        the answer:

            lc.outcome(run_id, "success", confirmed_by="customer")

        The run keeps the customer, workflow and agent it was recorded with.
        """
        try:
            if not run_id or outcome not in OUTCOMES:
                self._report(ValueError(f'lc.outcome: "{outcome}" is not one of {", ".join(OUTCOMES)}'))
                return
            self._record_outcome(RunState(run_id=str(run_id)[:200]), outcome, {
                "confirmed_by": confirmed_by,
                "label": label,
                "units_delivered": units_delivered,
                "human_review_seconds": human_review_seconds,
                "human_review_cost_usd": human_review_cost_usd,
            })
        except Exception as e:
            self._report(e)

    def _record_outcome(self, state: RunState, outcome: str, details: Dict[str, Any]) -> None:
        try:
            if not self._active:
                return
            o: Dict[str, Any] = {"run_id": state.run_id, "outcome": outcome, "completed_at": _iso(None)}
            if state.customer_id:
                o["customer_id"] = str(state.customer_id)[:200]
            if state.workflow:
                o["workflow"] = str(state.workflow)[:100]
            if state.agent_id:
                o["agent_id"] = str(state.agent_id)[:100]
            if state.owner:
                o["owner"] = state.owner
            if outcome != "completed" and details.get("confirmed_by") in CONFIRMERS:
                o["confirmed_by"] = details["confirmed_by"]
            if details.get("label"):
                o["label"] = str(details["label"])[:60]
            if _non_neg(details.get("units_delivered")):
                o["units_delivered"] = details["units_delivered"]
            if _non_neg(details.get("human_review_seconds")):
                o["human_review_seconds"] = int(round(details["human_review_seconds"]))
            if _non_neg(details.get("human_review_cost_usd")):
                o["human_review_cost_usd"] = details["human_review_cost_usd"]
            with self._lock:
                if len(self._outcomes) >= self._max_queue:
                    self._outcomes.popleft()
                self._outcomes.append(o)
            self._ensure_worker()
        except Exception as e:
            self._report(e)

    def flush(self, timeout: float = 15.0) -> None:
        """Send everything buffered now, from this thread. Call before a
        serverless function returns. Never raises."""
        if not self._active:
            return
        deadline = time.monotonic() + timeout
        try:
            # Spending checks, releases and settlements still on their way.
            self.authorizer.drain(timeout)
            if not self._send_lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
                return
            try:
                self._drain(deadline)
            finally:
                self._send_lock.release()
        except Exception as e:
            self._report(e)

    async def aflush(self, timeout: float = 15.0) -> None:
        """flush() for async code: runs the send in a worker thread."""
        await asyncio.get_running_loop().run_in_executor(None, self.flush, timeout)

    def shutdown(self, timeout: float = 15.0) -> None:
        """Stop background threads and flush. Safe to call more than once."""
        self._stopping.set()
        self._wake.set()
        self.flush(timeout)

    def _ensure_worker(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._stopping.clear()
            self._worker = threading.Thread(target=self._worker_loop, name="lancelot-events", daemon=True)
            self._worker.start()

    def _reset_after_fork(self) -> None:
        """In a forked child (gunicorn, multiprocessing): new locks, no threads yet.
        Queued events stay with the parent, which sends them."""
        self._lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._wake = threading.Event()
        self._stopping = threading.Event()
        self._worker = None
        self._queue = deque()
        self._outcomes = deque()
        self._backoff_until = 0.0
        self._pid = os.getpid()
        self.guard._lock = threading.Lock()
        self.authorizer.reset_after_fork()
        if self.flags_enabled and self._active:
            self._flags_thread = threading.Thread(target=self._flags_loop, name="lancelot-flags", daemon=True)
            self._flags_thread.start()

    def _worker_loop(self) -> None:
        while not self._stopping.is_set():
            self._wake.wait(self._flush_interval)
            self._wake.clear()
            if self._stopping.is_set():
                return
            with self._send_lock:
                self._drain(time.monotonic() + 30)

    def _drain(self, deadline: float) -> None:
        """Send batches until the queue is empty, the server says wait, or time runs out. Caller holds _send_lock."""
        while time.monotonic() < deadline:
            if time.monotonic() < self._backoff_until:
                return  # rate limited: the worker retries after Retry-After
            # Events first, so a run's calls land before its outcome.
            with self._lock:
                if self._queue:
                    batch = [self._queue.popleft() for _ in range(min(self._max_batch, len(self._queue)))]
                    kind = "events"
                elif self._outcomes:
                    batch = [self._outcomes.popleft() for _ in range(min(500, len(self._outcomes)))]
                    kind = "outcomes"
                else:
                    return
            if not self._send(batch, kind):
                return

    def _requeue(self, batch: List[Dict[str, Any]], kind: str = "events") -> None:
        with self._lock:
            q = self._queue if kind == "events" else self._outcomes
            q.extendleft(reversed(batch))
            while len(q) > self._max_queue:
                q.pop()

    def _send(self, batch: List[Dict[str, Any]], kind: str = "events") -> bool:
        """POST one batch of events or outcomes. True to keep draining, False to stop for now."""
        body = json.dumps({kind: batch}, separators=(",", ":")).encode()
        for attempt in range(3):
            try:
                status, headers, text = self._transport("POST", f"{self._base_url}/api/v1/{kind}", self._headers(json_body=True), body, 10.0)
            except Exception as e:
                if attempt < 2:
                    time.sleep(0.25 * 2**attempt)
                    continue
                self._requeue(batch, kind)
                self._report(e)
                return False
            if status == 401:
                self._report(RuntimeError("API key rejected (401). Events are being dropped."))
                return True
            if status == 429:
                # Over the workspace's rate limit. Keep the events and wait as told (1–60s).
                try:
                    after = float(headers.get("retry-after", ""))
                except ValueError:
                    after = 0.0
                seconds = min(60.0, after) if math.isfinite(after) and after > 0 else 5.0
                self._backoff_until = time.monotonic() + seconds
                self._requeue(batch, kind)
                self._report(RuntimeError(f"rate limited (429); retrying in {seconds:g}s"))
                return False
            if status == 400:
                self._report(RuntimeError(f"{kind} rejected (400): {text[:300].decode('utf-8', 'replace')}"))
                return True
            if 200 <= status < 300:
                return True
            if attempt < 2:
                time.sleep(0.25 * 2**attempt)
                continue
            self._requeue(batch, kind)
            self._report(RuntimeError(f"{kind} request failed: {status}"))
            return False
        return False

    # ------------------------------------------------------------------ flags

    def get_flags(self, customer_id: str) -> CustomerFlags:
        """Current throttle, pause and swap state for a customer. Unknown customers are allowed."""
        return self._flags.get(customer_id, _NO_FLAGS)

    def assert_allowed(self, customer_id: str) -> None:
        """Raise LancelotBlockedError if the customer is paused, stopped, over budget,
        or throttled and out of this minute's calls. Each allowed call under a throttle uses one."""
        f = self.get_flags(customer_id)
        if f.paused:
            raise LancelotBlockedError(customer_id, "paused")
        stop = self.guard.check(customer_id)
        if stop:
            raise LancelotBlockedError(customer_id, stop)
        cpm = f.throttle_cpm or (DEFAULT_THROTTLE_CPM if f.throttled else None)
        if cpm and not self._take_token(customer_id, cpm):
            raise LancelotBlockedError(customer_id, "throttled")
        self.guard.note_call(customer_id)

    def model_for(self, customer_id: str, requested_model: str) -> str:
        """The model to actually call for this customer: the cheaper one if Lancelot set a swap."""
        d = self.get_flags(customer_id).downgrade
        return d[1] if d and d[0] == requested_model else requested_model

    def output_cap_for(self, customer_id: str) -> Optional[int]:
        """The answer-length cap for this customer in output tokens per call, or None."""
        return self.get_flags(customer_id).max_output_tokens

    def _take_token(self, customer_id: str, cpm: int) -> bool:
        now = time.monotonic()
        with self._lock:
            b = self._buckets.get(customer_id)
            if b is None or b[2] != cpm:
                b = [float(cpm), now, float(cpm)]
                self._buckets[customer_id] = b
            b[0] = min(float(cpm), b[0] + (now - b[1]) / 60.0 * cpm)
            b[1] = now
            if b[0] < 1:
                return False
            b[0] -= 1
            return True

    def _approval_status(self, approval_id: str) -> Optional[str]:
        try:
            status, _, text = self._transport("GET", f"{self._base_url}/api/v1/approvals/{approval_id}", self._headers(), None, 5.0)
        except Exception as e:  # no answer yet
            self._report(e)
            return None
        if status == 404:
            return "expired"
        if status != 200:
            return None
        try:
            a = (json.loads(text.decode("utf-8") or "{}") or {}).get("approval") or {}
        except ValueError:
            return None
        s = a.get("status") if isinstance(a, dict) else None
        return s if isinstance(s, str) and s != "pending" else None

    def wait_for_approval(self, approval: Any, timeout: float = 600.0, interval: float = 5.0) -> str:
        """Wait for a person to approve or deny a held call, then retry it yourself:

            try:
                client.messages.create(**req)
            except LancelotHeldError as e:
                if lc.wait_for_approval(e) == "approved":
                    client.messages.create(**req)

        Returns "approved", "denied", "expired" or "used", or "pending" if no
        one answered within timeout seconds (0 checks once). Network errors
        count as no answer yet. For asyncio, use await lc.wait_for_approval_async(e).
        """
        approval_id = approval.approval_id if isinstance(approval, LancelotHeldError) else str(approval)
        if not _APPROVAL_ID.match(approval_id):
            raise ValueError("Lancelot: wait_for_approval needs an approval id")
        if not self._active:
            return "pending"
        deadline = time.monotonic() + max(0.0, float(timeout))
        step = max(1.0, float(interval))
        while True:
            s = self._approval_status(approval_id)
            if s:
                return s
            left = deadline - time.monotonic()
            if left <= 0:
                return "pending"
            time.sleep(min(step, left))

    async def wait_for_approval_async(self, approval: Any, timeout: float = 600.0, interval: float = 5.0) -> str:
        """wait_for_approval for asyncio: the same answers, without blocking the event loop."""
        approval_id = approval.approval_id if isinstance(approval, LancelotHeldError) else str(approval)
        if not _APPROVAL_ID.match(approval_id):
            raise ValueError("Lancelot: wait_for_approval needs an approval id")
        if not self._active:
            return "pending"
        loop = asyncio.get_running_loop()
        deadline = time.monotonic() + max(0.0, float(timeout))
        step = max(1.0, float(interval))
        while True:
            s = await loop.run_in_executor(None, self._approval_status, approval_id)
            if s:
                return s
            left = deadline - time.monotonic()
            if left <= 0:
                return "pending"
            await asyncio.sleep(min(step, left))

    def refresh_flags(self) -> None:
        """Re-fetch flags now. Fails open: on any error the previous flags are kept."""
        if not self._active:
            return
        try:
            status, _, text = self._transport("GET", f"{self._base_url}/api/v1/flags", self._headers(), None, 5.0)
            if status != 200:
                raise RuntimeError(f"flags request failed: {status}")
            body = json.loads(text.decode("utf-8") or "{}")
            self.guard.set_policy(body.get("policy"))
            self.guard.prune()
            nxt: Dict[str, CustomerFlags] = {}
            for f in body.get("flags") or []:
                if not isinstance(f, dict) or not isinstance(f.get("customer_id"), str):
                    continue
                raw = f.get("throttle_cpm")
                cpm = int(raw) if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw > 0 else None
                d = f.get("downgrade")
                swap = (
                    (d["from_model"], d["to_model"])
                    if isinstance(d, dict) and isinstance(d.get("from_model"), str) and isinstance(d.get("to_model"), str)
                    else None
                )
                mo = f.get("max_output_tokens")
                nxt[f["customer_id"]] = CustomerFlags(
                    throttled=bool(f.get("throttled")) or cpm is not None,
                    paused=bool(f.get("paused")),
                    throttle_cpm=cpm,
                    downgrade=swap,
                    max_output_tokens=mo if isinstance(mo, int) and not isinstance(mo, bool) and mo >= 256 else None,
                )
            with self._lock:
                self._flags = nxt
        except Exception as e:
            self._report(e)

    def _flags_loop(self) -> None:
        while not self._stopping.is_set():
            self.refresh_flags()
            self._stopping.wait(self._flags_interval)

    # ---------------------------------------------------------------- signals

    def _send_signal_async(self, signal: Signal) -> None:
        """Tell Lancelot at once that the emergency stop tripped or a budget was hit. Off the hot path."""
        if self._active:
            threading.Thread(target=self._send_signal, args=(signal,), name="lancelot-signal", daemon=True).start()

    def _send_signal(self, signal: Signal) -> None:
        try:
            body = json.dumps({"signals": [signal]}).encode()
            status, _, _ = self._transport("POST", f"{self._base_url}/api/v1/signals", self._headers(json_body=True), body, 5.0)
            if not 200 <= status < 300:
                raise RuntimeError(f"signal request failed: {status}")
        except Exception as e:
            self._report(e)

    # ------------------------------------------------------------------ misc

    def _authorization_post(self, path: str, body: Dict[str, Any], timeout: float) -> Tuple[int, bytes]:
        data = json.dumps(body, separators=(",", ":")).encode()
        status, _, text = self._transport("POST", f"{self._base_url}{path}", self._headers(json_body=True), data, timeout)
        return status, text

    def _headers(self, json_body: bool = False) -> Dict[str, str]:
        h = {"Authorization": f"Bearer {self._api_key}", "User-Agent": USER_AGENT}
        if json_body:
            h["Content-Type"] = "application/json"
        return h

    def _report(self, e: Exception) -> None:
        try:
            self._on_error(e)
        except Exception:
            pass

    def _warn(self, e: Exception) -> None:
        now = time.monotonic()
        if now - self._last_warn > 60 or self._last_warn == 0:
            self._last_warn = now
            log.warning("[lancelot] %s", e)

    # Wrapping lives in _wrap.py; these keep `lc.wrap_openai(client)` working.
    def wrap_openai(self, client: Any, **options: Any) -> Any:
        """Wrap an OpenAI or AsyncOpenAI client. See lancelotwatch.wrap_openai."""
        from ._wrap import wrap_openai

        return wrap_openai(self, client, **options)

    def wrap_anthropic(self, client: Any, **options: Any) -> Any:
        """Wrap an Anthropic or AsyncAnthropic client. See lancelotwatch.wrap_anthropic."""
        from ._wrap import wrap_anthropic

        return wrap_anthropic(self, client, **options)

    def wrap_gemini(self, client: Any, **options: Any) -> Any:
        """Wrap a Google Gen AI client (genai.Client). See lancelotwatch.wrap_gemini."""
        from ._wrap import wrap_gemini

        return wrap_gemini(self, client, **options)
