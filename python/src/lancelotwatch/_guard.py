"""Runtime guard: stops runaway AI spend inside the founder's app, in
microseconds, with no network call on the hot path. A port of the Node SDK's
guard.ts; both follow the server's pricing rules (apps/web/src/lib/pricing.ts).

- Emergency stop ("runaway"): a customer making too many calls, or spending
  too fast, is stopped for a cooldown and Lancelot is told at once.
- Budgets ("budget"): an hourly or daily dollar limit per customer.

Counts are per process, so across many instances a limit is approximate;
Lancelot's server-side detectors catch the rest. Memory is fixed per active
customer: four sliding-window counters. Times are in seconds.
"""

from __future__ import annotations

import math
import re
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union

#: Same rule as the server: a date, "-latest" or a 3-digit version.
_SNAPSHOT_SUFFIX = re.compile(r"^(?:[-@](?:\d{4}-\d{2}-\d{2}|\d{8}|latest)|-\d{3})$")

HOUR = 3600.0
DAY = 24 * HOUR

#: Generous defaults: they catch loops and scripts, not busy customers.
DEFAULT_BREAKER: Dict[str, Any] = {
    "enabled": True,
    "max_calls_per_minute": 600,
    "max_spend_usd_5m": 50.0,
    "cooldown_seconds": 300,
}

Signal = Dict[str, Any]
#: [input, output, cache read, 5-minute write, 1-hour write, long-context threshold, long input, long output], USD per million.
Price = List[Optional[float]]


def _iso(t: float) -> str:
    return datetime.fromtimestamp(t, tz=timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


class SlidingCounter:
    """A sliding window approximated with two fixed windows (current and previous, weighted by overlap)."""

    __slots__ = ("size", "start", "cur", "prev")

    def __init__(self, size: float) -> None:
        self.size = size
        self.start = -1.0
        self.cur = 0.0
        self.prev = 0.0

    def _roll(self, now: float) -> None:
        if self.start < 0:
            self.start = math.floor(now / self.size) * self.size
            return
        steps = math.floor((now - self.start) / self.size)
        if steps <= 0:
            return
        self.prev = self.cur if steps == 1 else 0.0
        self.cur = 0.0
        self.start += steps * self.size

    def add(self, v: float, now: float) -> None:
        self._roll(now)
        self.cur += v

    def value(self, now: float) -> float:
        self._roll(now)
        into = (now - self.start) / self.size
        return self.prev * max(0.0, 1 - into) + self.cur


class _Customer:
    __slots__ = ("calls_1m", "spend_5m", "spend_1h", "spend_1d", "stopped_until", "last_seen", "last_signal")

    def __init__(self, now: float) -> None:
        self.calls_1m = SlidingCounter(60)
        self.spend_5m = SlidingCounter(300)
        self.spend_1h = SlidingCounter(HOUR)
        self.spend_1d = SlidingCounter(DAY)
        self.stopped_until = 0.0
        self.last_seen = now
        self.last_signal = {"runaway": 0.0, "budget": 0.0}


class Guard:
    """Emergency stop, budgets and local pricing for one process. Thread-safe."""

    def __init__(self, local: Union[Mapping[str, Any], bool, None], emit: Callable[[Signal], None]) -> None:
        """local: the developer's override (the `breaker` option). False turns the stop off; values win over the server's."""
        self._local: Union[Dict[str, Any], bool] = False if local is False else dict(local or {})
        self._emit = emit
        self._lock = threading.Lock()
        self._budgets: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
        self._prices: Dict[str, Price] = {}
        self._prefix_prices: List[Tuple[str, Price, bool]] = []
        self._state: Dict[str, _Customer] = {}
        self.config = self._merge(None)

    def _merge(self, server: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
        s = server or {}

        def pick(v: Any, d: float, lo: float) -> float:
            return v if _is_num(v) and v >= lo else d

        cfg = {
            "enabled": s.get("enabled") is not False,
            "max_calls_per_minute": pick(s.get("max_calls_per_minute"), DEFAULT_BREAKER["max_calls_per_minute"], 1),
            "max_spend_usd_5m": pick(s.get("max_spend_usd_5m"), DEFAULT_BREAKER["max_spend_usd_5m"], 0.01),
            "cooldown_seconds": pick(s.get("cooldown_seconds"), DEFAULT_BREAKER["cooldown_seconds"], 1),
        }
        if self._local is False:
            cfg["enabled"] = False
            return cfg
        cfg.update({k: v for k, v in self._local.items() if k in cfg})  # type: ignore[union-attr]
        return cfg

    def set_policy(self, p: Any) -> None:
        """Apply the policy from the latest flags poll. Unknown or bad fields are ignored."""
        if not isinstance(p, dict):
            return
        breaker = p.get("breaker")
        budgets: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
        for b in p.get("budgets") if isinstance(p.get("budgets"), list) else []:
            if not isinstance(b, dict) or not isinstance(b.get("customer_id"), str):
                continue
            hour = b.get("usd_per_hour") if _is_num(b.get("usd_per_hour")) and b["usd_per_hour"] > 0 else None
            day = b.get("usd_per_day") if _is_num(b.get("usd_per_day")) and b["usd_per_day"] > 0 else None
            if hour is not None or day is not None:
                budgets[b["customer_id"]] = (hour, day)

        def valid(v: Any) -> bool:
            return (
                isinstance(v, list)
                and len(v) >= 3
                and _is_num(v[0])
                and _is_num(v[1])
                and (v[2] is None or _is_num(v[2]))
                and all(x is None or _is_num(x) for x in v[3:])
            )

        with self._lock:
            self.config = self._merge(breaker if isinstance(breaker, dict) else None)
            self._budgets = budgets
            if isinstance(p.get("prices"), dict):
                self._prices = {k: v for k, v in p["prices"].items() if valid(v)}
            if isinstance(p.get("prefix_prices"), dict):
                snapshot = set(p.get("snapshot_keys") or []) if isinstance(p.get("snapshot_keys"), list) else set()
                entries = [(k, v, k in snapshot) for k, v in p["prefix_prices"].items() if valid(v)]
                # Snapshot keys before plain prefixes, then longer keys first: the server's order.
                entries.sort(key=lambda e: (not e[2], -len(e[0])))
                self._prefix_prices = entries

    def _customer(self, cid: str, now: float) -> _Customer:
        s = self._state.get(cid)
        if s is None:
            s = _Customer(now)
            self._state[cid] = s
        s.last_seen = now
        return s

    def check(self, customer_id: str, now: Optional[float] = None) -> Optional[str]:
        """Why this customer must not call the model right now ("runaway" or "budget"), or None."""
        now = time.time() if now is None else now
        with self._lock:
            s = self._state.get(customer_id)
            if s is not None and s.stopped_until > now:
                return "runaway"
            b = self._budgets.get(customer_id)
            if b is not None and s is not None:
                hour, day = b
                if hour is not None and s.spend_1h.value(now) >= hour:
                    return "budget"
                if day is not None and s.spend_1d.value(now) >= day:
                    return "budget"
        return None

    def note_call(self, customer_id: str, now: Optional[float] = None) -> None:
        """Count a call that is about to go out; may trip the emergency stop."""
        now = time.time() if now is None else now
        signal = None
        with self._lock:
            if not self.config["enabled"]:
                return
            s = self._customer(customer_id, now)
            s.calls_1m.add(1, now)
            calls = s.calls_1m.value(now)
            limit = self.config["max_calls_per_minute"]
            if calls > limit:
                signal = self._trip(customer_id, s, now, {"trigger": "calls", "calls": round(calls), "limit": limit, "window_seconds": 60})
        if signal:
            self._emit(signal)

    def cost_usd(
        self,
        provider: str,
        model: str,
        input: int,
        output: int,
        cached: int = 0,
        cache_write: int = 0,
        cache_write_1h: int = 0,
    ) -> Optional[float]:
        """Estimated cost in USD of one call, or None when the model has no price."""
        key = f"{provider}/{model}".lower()  # prices are keyed in lower case, as the server matches
        p = self._prices.get(key)
        if p is None:
            for k, v, snap in self._prefix_prices:
                if key.startswith(k) and (not snap or len(key) == len(k) or _SNAPSHOT_SUFFIX.match(key[len(k):])):
                    p = v
                    break
        if p is None:
            return None
        rates = list(p) + [None] * (8 - len(p))
        in_m, out_m, cached_m, w5_m, w1_m, long_above, long_in, long_out = rates[:8]
        total_in = max(0, input)
        left = total_in

        def take(n: int) -> int:
            nonlocal left
            v = min(max(0, n), left)
            left -= v
            return v

        c = take(cached)
        w5 = take(cache_write)
        w1 = take(cache_write_1h)
        w5_rate = in_m if w5_m is None else w5_m
        input_side = left * in_m + c * (in_m if cached_m is None else cached_m) + w5 * w5_rate + w1 * (w5_rate if w1_m is None else w1_m)
        out_rate = out_m
        if _is_num(long_above) and _is_num(long_in) and _is_num(long_out) and total_in > long_above:
            input_side = input_side * long_in / in_m if in_m > 0 else left * long_in
            out_rate = long_out
        return (input_side + max(0, output) * out_rate) / 1_000_000

    def note_spend(self, customer_id: str, usd: float, now: Optional[float] = None) -> None:
        """Add a finished call's cost; may trip the stop or hit a budget."""
        if not usd > 0:
            return
        now = time.time() if now is None else now
        signals: List[Signal] = []
        with self._lock:
            s = self._customer(customer_id, now)
            s.spend_5m.add(usd, now)
            s.spend_1h.add(usd, now)
            s.spend_1d.add(usd, now)
            recent = s.spend_5m.value(now)
            if self.config["enabled"] and recent > self.config["max_spend_usd_5m"]:
                sig = self._trip(
                    customer_id,
                    s,
                    now,
                    {"trigger": "spend", "spend_usd": round(recent, 2), "limit_usd": self.config["max_spend_usd_5m"], "window_seconds": 300},
                )
                if sig:
                    signals.append(sig)
            b = self._budgets.get(customer_id)
            if b is not None:
                hour_b, day_b = b
                hour = s.spend_1h.value(now)
                day = s.spend_1d.value(now)
                over = None
                if hour_b is not None and hour >= hour_b:
                    over = {"period": "hour", "spend_usd": round(hour, 2), "budget_usd": hour_b}
                elif day_b is not None and day >= day_b:
                    over = {"period": "day", "spend_usd": round(day, 2), "budget_usd": day_b}
                if over and now - s.last_signal["budget"] > (HOUR if over["period"] == "hour" else DAY):
                    s.last_signal["budget"] = now
                    signals.append({"kind": "budget", "customer_id": customer_id, "at": _iso(now), "detail": over})
        for sig in signals:
            self._emit(sig)

    def _trip(self, customer_id: str, s: _Customer, now: float, detail: Dict[str, Any]) -> Optional[Signal]:
        cooldown = float(self.config["cooldown_seconds"])
        was_stopped = s.stopped_until > now
        s.stopped_until = now + cooldown
        if was_stopped or now - s.last_signal["runaway"] < cooldown:
            return None
        s.last_signal["runaway"] = now
        return {
            "kind": "runaway",
            "customer_id": customer_id,
            "at": _iso(now),
            "detail": {**detail, "cooldown_seconds": self.config["cooldown_seconds"]},
        }

    def prune(self, now: Optional[float] = None) -> None:
        """Forget customers idle for over a day, so memory follows active customers only."""
        now = time.time() if now is None else now
        with self._lock:
            for cid in [c for c, s in self._state.items() if now - s.last_seen > DAY + HOUR and s.stopped_until < now]:
                del self._state[cid]

    @property
    def tracked_customers(self) -> int:
        return len(self._state)
