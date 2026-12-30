"""Workflow runs: `with lc.run(...) as run:` (or `async with`). Every wrapped
call and track_cost() inside it, across awaits and threads started with
contextvars, is tagged with the run and its attempt. The outcome is recorded
when the block ends: success if it finishes, failure if it raises (the
exception propagates unchanged), or whatever you set with run.outcome().

Uses contextvars, so concurrent runs in asyncio tasks never share tags.
"""

from __future__ import annotations

import contextvars
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, Optional

if TYPE_CHECKING:
    from ._client import Lancelot

# completed: it ran, but nobody confirmed the result (the default when the block
# finishes). success: confirmed. corrected: confirmed after a person fixed it.
OUTCOMES = ("completed", "success", "failure", "corrected", "abandoned")
# Who confirmed a result: your own check, a person, a customer signal, or an automated grader.
CONFIRMERS = ("code", "human", "customer", "evaluator")
OWNER_TYPES = ("employee", "team", "department", "project", "cost_center", "application", "organization")


@dataclass
class RunState:
    run_id: str
    customer_id: Optional[str] = None
    workflow: Optional[str] = None
    agent_id: Optional[str] = None
    owner: Optional[Dict[str, str]] = None
    tags: Optional[Dict[str, str]] = None
    attempt: int = 1
    outcome: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)
    #: Why the run needs to spend and at which step: sent with its spending checks, never with its events.
    reason: Optional[str] = None
    step: Optional[str] = None


_current: "contextvars.ContextVar[Optional[RunState]]" = contextvars.ContextVar("lancelot_run", default=None)


def current_run() -> Optional[RunState]:
    """The run the current code is inside, if any."""
    return _current.get()


class Run:
    """Returned by lc.run(). Use as a context manager, sync or async."""

    def __init__(
        self,
        lc: "Lancelot",
        *,
        customer_id: Optional[str] = None,
        workflow: Optional[str] = None,
        agent_id: Optional[str] = None,
        owner: Optional[Dict[str, str]] = None,
        run_id: Optional[str] = None,
        tags: Optional[Dict[str, str]] = None,
        reason: Optional[str] = None,
        step: Optional[str] = None,
    ) -> None:
        self._lc = lc
        self._state = RunState(
            run_id=str(run_id or f"run_{uuid.uuid4()}")[:200],
            customer_id=customer_id,
            workflow=workflow,
            agent_id=agent_id,
            owner=owner,
            tags=tags,
            reason=reason,
            step=step,
        )
        self._token: Optional[contextvars.Token] = None

    @property
    def run_id(self) -> str:
        return self._state.run_id

    @property
    def attempt(self) -> int:
        """The current try, starting at 1."""
        return self._state.attempt

    def retry(self) -> None:
        """Start the next try: later calls count as attempt 2, 3, ..."""
        self._state.attempt = min(1000, self._state.attempt + 1)

    def reason(self, reason: str, step: Optional[str] = None) -> None:
        """Say why the run's next calls need to spend, and at which step. Sent with each spending
        check from here on; the person asked to approve a held call sees the first reason given for it."""
        self._state.reason = reason
        if step is not None:
            self._state.step = step

    def outcome(
        self,
        outcome: str,
        *,
        confirmed_by: Optional[str] = None,
        label: Optional[str] = None,
        units_delivered: Optional[float] = None,
        human_review_seconds: Optional[float] = None,
        human_review_cost_usd: Optional[float] = None,
    ) -> None:
        """Record the outcome yourself: "completed", "success", "failure", "corrected" or "abandoned".

        Confirm a result with run.outcome("success", confirmed_by="code"); confirmed_by is
        "code", "human", "customer" or "evaluator".
        """
        if outcome not in OUTCOMES:
            self._lc._report(ValueError(f'run.outcome: "{outcome}" is not one of {", ".join(OUTCOMES)}'))
            return
        self._state.outcome = outcome
        self._state.details = {
            "confirmed_by": confirmed_by,
            "label": label,
            "units_delivered": units_delivered,
            "human_review_seconds": human_review_seconds,
            "human_review_cost_usd": human_review_cost_usd,
        }

    # -- context manager -----------------------------------------------------

    def _enter(self) -> "Run":
        self._token = _current.set(self._state)
        return self

    def _exit(self, failed: bool, exc: Any = None) -> None:
        if self._token is not None:
            try:
                _current.reset(self._token)
            except ValueError:  # exited in another context: leave it
                pass
            self._token = None
        # A spending refusal is a policy decision, not a failed run: recorded apart, never in cost per success.
        reason = getattr(exc, "reason", None)
        blocked = any(c.__name__ == "LancelotBlockedError" for c in type(exc).__mro__)
        if failed and not self._state.outcome and blocked and str(reason).startswith("authorization_"):
            label = "held" if reason == "authorization_held" else f"refused_{reason}"
            self._lc._record_outcome(self._state, "abandoned", {"label": label})
            return
        # Finishing only means it ran; a result counts once something confirms it.
        outcome = self._state.outcome or ("failure" if failed else "completed")
        self._lc._record_outcome(self._state, outcome, self._state.details)

    def __enter__(self) -> "Run":
        return self._enter()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self._exit(exc_type is not None, exc)
        return False  # never swallow the exception

    async def __aenter__(self) -> "Run":
        return self._enter()

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self._exit(exc_type is not None, exc)
        return False
