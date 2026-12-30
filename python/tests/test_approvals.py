"""Spend approvals (Phase 2B): a held call, waiting for the answer, the retry. Mirrors the Node SDK's approvals.test.ts."""

from __future__ import annotations

import asyncio
import json
import unittest
from typing import Any, Dict, List, Optional

from lancelotwatch import LancelotBlockedError, LancelotHeldError

from test_authorize import REQ, Api, AsyncFakeAnthropic, FakeAnthropic, allow, new_lc

ID = "6f1c1a52-1d3e-4c55-9b39-3f2a7d1c9e01"
APPROVAL = {
    "id": ID,
    "status": "pending",
    "scope": "run",
    "threshold_usd": 2,
    "requested_usd": 0.8,
    "run_spent_usd": 1.6,
    "approved_up_to_usd": 2.4,
    "expires_at": "2026-12-21T11:00:00Z",
    "url": f"https://app.lancelot.watch/n/approvals/{ID}",
}
HOLD = (200, {"decision": "hold", "reason": "approval_required", "authorization_id": "a3", "offline": "refuse", "approval": APPROVAL})


class ApprovalApi(Api):
    """Api, plus GET /api/v1/approvals/{id} answering from a list of statuses (the last repeats)."""

    def __init__(self, replies: List[Any], statuses: Optional[List[str]] = None) -> None:
        super().__init__(replies)
        self.statuses = list(statuses or ["pending"])
        self.polls = 0

    def __call__(self, method: str, url: str, headers: Dict[str, str], body: Optional[bytes], timeout: float):
        if "/api/v1/approvals/" in url:
            self.polls += 1
            s = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
            if s == "404":
                return 404, {}, b'{"error":"not_found"}'
            return 200, {}, json.dumps({"approval": {**APPROVAL, "status": s}}).encode()
        return super().__call__(method, url, headers, body, timeout)


class HoldTest(unittest.TestCase):
    def test_held_call_is_never_sent_and_a_run_records_it_as_held(self):
        api = ApprovalApi([HOLD])
        lc = new_lc(api, "enforce")
        client = FakeAnthropic()
        wrapped = lc.wrap_anthropic(client)
        with self.assertRaises(LancelotHeldError) as cm:
            with lc.run(agent_id="research", run_id="r-42"):
                wrapped.messages.create(**REQ)
        e = cm.exception
        self.assertIsInstance(e, LancelotBlockedError)
        self.assertEqual(e.reason, "authorization_held")
        self.assertEqual(e.approval_id, ID)
        self.assertEqual(e.approval_url, APPROVAL["url"])
        self.assertEqual(e.scope, "run")
        self.assertEqual(e.approved_up_to_usd, 2.4)
        self.assertEqual(client.calls, [])
        lc.shutdown()
        self.assertEqual(api.outcomes()[0]["outcome"], "abandoned")
        self.assertEqual(api.outcomes()[0]["label"], "held")

    def test_wait_then_retry(self):
        api = ApprovalApi([HOLD, allow(approval={**APPROVAL, "status": "approved"})], ["pending", "approved"])
        lc = new_lc(api, "enforce")
        client = FakeAnthropic()
        wrapped = lc.wrap_anthropic(client, agent_id="research")
        try:
            wrapped.messages.create(**REQ)
            self.fail("expected a hold")
        except LancelotHeldError as e:
            self.assertEqual(lc.wait_for_approval(e, timeout=5, interval=1), "approved")
        self.assertEqual(api.polls, 2)
        wrapped.messages.create(**REQ)
        self.assertEqual(len(client.calls), 1)
        lc.shutdown()

    def test_answers_and_timeouts(self):
        self.assertEqual(new_lc(ApprovalApi([HOLD], ["denied"]), "enforce").wait_for_approval(ID), "denied")
        self.assertEqual(new_lc(ApprovalApi([HOLD], ["404"]), "enforce").wait_for_approval(ID), "expired")
        self.assertEqual(new_lc(ApprovalApi([HOLD], ["pending"]), "enforce").wait_for_approval(ID, timeout=0), "pending")
        with self.assertRaises(ValueError):
            new_lc(ApprovalApi([HOLD]), "enforce").wait_for_approval("nope")

    def test_async_hold_and_wait(self):
        api = ApprovalApi([HOLD], ["used"])
        lc = new_lc(api, "enforce")
        client = AsyncFakeAnthropic()

        async def go() -> str:
            try:
                await lc.wrap_anthropic(client).messages.create(**REQ)
            except LancelotHeldError as e:
                return await lc.wait_for_approval_async(e, timeout=0)
            return "not held"

        self.assertEqual(asyncio.run(go()), "used")
        self.assertEqual(client.calls, [])
        lc.shutdown()

    def test_hold_without_a_request_is_refused(self):
        api = ApprovalApi([(200, {"decision": "hold", "reason": "approval_required", "offline": "refuse"})])
        lc = new_lc(api, "enforce")
        client = FakeAnthropic()
        with self.assertRaises(LancelotBlockedError) as cm:
            lc.wrap_anthropic(client).messages.create(**REQ)
        self.assertEqual(cm.exception.reason, "authorization_refused")
        self.assertEqual(client.calls, [])
        lc.shutdown()


REASON_REQUIRED = (400, {"error": "reason_required", "detail": "This call needs a person's approval.", "reason": "approval_required", "authorization_id": "a9"})


class ReasonTest(unittest.TestCase):
    """Approval reasons (0.10.0): a request that needs a person says why. Mirrors the Node SDK's tests."""

    def test_enforced_checks_carry_the_runs_reason_and_step(self):
        api = Api([allow()])
        lc = new_lc(api, "enforce")
        wrapped = lc.wrap_anthropic(FakeAnthropic())
        with lc.run(agent_id="research", run_id="r-1", reason="  Need 40 more filings\n to finish the audit ", step="read_filings") as run:
            wrapped.messages.create(**REQ)
            run.reason("Writing the summary", "summarize")
            wrapped.messages.create(**REQ)
            run.reason("Checking totals")
            wrapped.messages.create(**REQ)
        wrapped.messages.create(**REQ)
        lc.shutdown()
        first, second, third, outside = api.posts("/api/v1/authorize")
        self.assertEqual([first["request_reason"], first["step"], first["reason_required"]], ["Need 40 more filings to finish the audit", "read_filings", True])
        self.assertEqual([second["request_reason"], second["step"]], ["Writing the summary", "summarize"])
        # A new reason with no step keeps the step.
        self.assertEqual([third["request_reason"], third["step"]], ["Checking totals", "summarize"])
        # No reason given: the fields are left out, and the server decides whether one was needed.
        self.assertIs(outside["reason_required"], True)
        self.assertNotIn("request_reason", outside)
        self.assertNotIn("step", outside)
        # Reasons go with the check, never with the call's event.
        self.assertTrue(api.events())
        for e in api.events():
            self.assertFalse({"request_reason", "reason", "step"} & set(e))

    def test_the_wrappers_reason_wins_and_long_ones_are_cut(self):
        api = Api([allow()])
        lc = new_lc(api, "enforce")
        wrapped = lc.wrap_anthropic(FakeAnthropic(), reason=lambda p: f"Answering with {p['model']}", step="s" * 200)
        with lc.run(reason="The run's reason", step="run_step"):
            wrapped.messages.create(**REQ)
        long = lc.wrap_anthropic(FakeAnthropic(), reason="r" * 499 + "\U0001F600tail", step="   ")
        long.messages.create(**REQ)
        lc.shutdown()
        first, second = api.posts("/api/v1/authorize")
        self.assertEqual(first["request_reason"], "Answering with claude-haiku-5-5")
        self.assertEqual(len(first["step"]), 120)
        # Cut at 500 UTF-16 units without splitting the emoji; a blank step is left out.
        self.assertEqual(second["request_reason"], "r" * 499)
        self.assertNotIn("step", second)

    def test_a_call_that_needs_a_person_with_no_reason_is_refused(self):
        # The first answer says this scope may run through an outage. A missing reason is not an outage.
        api = Api([(200, {"decision": "allow", "authorization_id": "a1", "offline": "allow"}), REASON_REQUIRED])
        lc = new_lc(api, "enforce")
        client = FakeAnthropic()
        wrapped = lc.wrap_anthropic(client, agent_id="research")
        wrapped.messages.create(**REQ)
        with self.assertRaises(LancelotBlockedError) as cm:
            with lc.run(agent_id="research", run_id="r-7"):
                wrapped.messages.create(**REQ)
        e = cm.exception
        self.assertNotIsInstance(e, LancelotHeldError)
        self.assertEqual(e.reason, "authorization_reason_required")
        self.assertIn("needs a person's approval and gave no reason", str(e))
        self.assertEqual(len(client.calls), 1, "only the allowed call went out")
        lc.shutdown()
        # Nothing was granted, so nothing is released; the run is recorded as refused, not failed.
        self.assertEqual(api.posts("/api/v1/authorize/release"), [])
        self.assertEqual([api.outcomes()[0]["outcome"], api.outcomes()[0]["label"]], ["abandoned", "refused_authorization_reason_required"])

    def test_async_refusal_without_a_reason(self):
        api = Api([REASON_REQUIRED])
        lc = new_lc(api, "enforce")
        client = AsyncFakeAnthropic()

        async def go() -> str:
            try:
                await lc.wrap_anthropic(client).messages.create(**REQ)
            except LancelotBlockedError as e:
                return e.reason
            return "ran"

        self.assertEqual(asyncio.run(go()), "authorization_reason_required")
        self.assertEqual(client.calls, [])
        lc.shutdown()

    def test_a_held_calls_error_carries_the_reason_on_its_request(self):
        answer = (200, {**HOLD[1], "approval": {**APPROVAL, "request_reason": "Need 40 more filings", "step": "read_filings", "reason_recorded": True}})
        lc = new_lc(Api([answer]), "enforce")
        with self.assertRaises(LancelotHeldError) as cm:
            lc.wrap_anthropic(FakeAnthropic(), agent_id="research", reason="Need 40 more filings", step="read_filings").messages.create(**REQ)
        self.assertEqual([cm.exception.request_reason, cm.exception.step], ["Need 40 more filings", "read_filings"])
        lc.shutdown()
        # An older server's answer has neither.
        old = new_lc(Api([HOLD]), "enforce")
        with self.assertRaises(LancelotHeldError) as cm:
            old.wrap_anthropic(FakeAnthropic()).messages.create(**REQ)
        self.assertEqual([cm.exception.request_reason, cm.exception.step], [None, None])
        old.shutdown()

    def test_shadow_sends_the_reason_but_never_requires_one(self):
        api = Api([allow()])
        lc = new_lc(api, "shadow")
        client = FakeAnthropic()
        lc.wrap_anthropic(client, reason="Nightly digest").messages.create(**REQ)
        lc.shutdown()
        (check,) = api.posts("/api/v1/authorize")
        self.assertIs(check["observe"], True)
        self.assertEqual(check["request_reason"], "Nightly digest")
        self.assertNotIn("reason_required", check)
        self.assertEqual(len(client.calls), 1)


if __name__ == "__main__":
    unittest.main()
