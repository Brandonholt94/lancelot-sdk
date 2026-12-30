"""Runs, outcomes, track_cost and owners (0.3.0)."""

from __future__ import annotations

import asyncio
import unittest

from helpers import Recorder, async_openai_client, client, openai_client, outcomes


class RunTest(unittest.TestCase):
    def test_run_tags_calls_with_run_attempt_and_attribution_then_records_completed(self):
        rec = Recorder()
        lc = client(rec)
        oa = lc.wrap_openai(openai_client())
        with lc.run(customer_id="cus_1", workflow="invoice_extraction", agent_id="extractor", run_id="r1") as run:
            oa.chat.completions.create(model="gpt-5-mini", messages=[])
            run.retry()
            oa.chat.completions.create(model="gpt-5-mini", messages=[])
        lc.flush()
        self.assertEqual(
            [(e.get("customer_id"), e.get("workflow"), e.get("agent_id"), e.get("run_id"), e.get("attempt")) for e in rec.events()],
            [("cus_1", "invoice_extraction", "extractor", "r1", 1), ("cus_1", "invoice_extraction", "extractor", "r1", 2)],
        )
        (o,) = outcomes(rec)
        # Finishing only means it ran: nobody confirmed the result.
        self.assertEqual((o["run_id"], o["outcome"], o["workflow"]), ("r1", "completed", "invoice_extraction"))
        self.assertNotIn("confirmed_by", o)

    def test_confirmed_runs_record_success_and_who_confirmed_and_lc_outcome_confirms_later(self):
        rec = Recorder()
        lc = client(rec)
        with lc.run(workflow="support_reply", run_id="r10") as run:
            run.outcome("success", confirmed_by="code")
        with lc.run(workflow="support_reply", run_id="r11"):
            pass
        lc.outcome("r11", "success", confirmed_by="customer")
        lc.outcome("r12", "completed", confirmed_by="human")  # completed is never confirmed by anyone
        lc.flush()
        self.assertEqual(
            [(o["run_id"], o["outcome"], o.get("confirmed_by")) for o in outcomes(rec)],
            [("r10", "success", "code"), ("r11", "completed", None), ("r11", "success", "customer"), ("r12", "completed", None)],
        )

    def test_a_run_that_raises_records_failure_and_reraises(self):
        rec = Recorder()
        lc = client(rec)
        with self.assertRaises(ValueError):
            with lc.run(workflow="w", run_id="r2"):
                raise ValueError("bad extraction")
        lc.flush()
        self.assertEqual(outcomes(rec)[0]["outcome"], "failure")

    def test_explicit_outcome_wins_with_review_time(self):
        rec = Recorder()
        lc = client(rec)
        with lc.run(workflow="w", run_id="r3") as run:
            run.outcome("corrected", human_review_seconds=45.4, units_delivered=3, label="fixed totals")
        lc.flush()
        o = outcomes(rec)[0]
        self.assertEqual(
            (o["outcome"], o["human_review_seconds"], o["units_delivered"], o["label"]), ("corrected", 45, 3, "fixed totals")
        )

    def test_unknown_outcome_is_reported_not_raised(self):
        errors = []
        rec = Recorder()
        lc = client(rec, on_error=errors.append)
        with lc.run(run_id="r4") as run:
            run.outcome("great")
        self.assertEqual(len(errors), 1)
        lc.flush()
        self.assertEqual(outcomes(rec)[0]["outcome"], "completed")

    def test_concurrent_async_runs_never_share_tags(self):
        rec = Recorder()
        lc = client(rec)
        oa = lc.wrap_openai(async_openai_client())

        async def one(cid: str, rid: str, delay: float) -> None:
            async with lc.run(customer_id=cid, run_id=rid):
                await asyncio.sleep(delay)
                await oa.chat.completions.create(model="gpt-5-mini", messages=[])
                await asyncio.sleep(delay)
                await oa.chat.completions.create(model="gpt-5-mini", messages=[])

        async def both() -> None:
            await asyncio.gather(one("a", "ra", 0.01), one("b", "rb", 0.005))

        asyncio.run(both())
        lc.flush()
        evs = rec.events()
        self.assertEqual(len(evs), 4)
        for e in evs:
            self.assertEqual(e["run_id"], "ra" if e["customer_id"] == "a" else "rb")

    def test_calls_outside_a_run_carry_no_run_fields_and_owner_works_without_customer(self):
        rec = Recorder()
        lc = client(rec)
        oa = lc.wrap_openai(openai_client(), owner={"type": "department", "id": "legal"}, agent_id="contract-reviewer")
        oa.chat.completions.create(model="gpt-5-mini", messages=[])
        lc.flush()
        (e,) = rec.events()
        self.assertNotIn("customer_id", e)
        self.assertNotIn("run_id", e)
        self.assertEqual(e["owner"], {"type": "department", "id": "legal"})
        self.assertEqual(e["agent_id"], "contract-reviewer")


class TrackCostTest(unittest.TestCase):
    def test_track_cost_sends_unit_quantity_cost_and_picks_up_the_run(self):
        rec = Recorder()
        lc = client(rec)
        with lc.run(customer_id="cus_9", workflow="voice_reply", run_id="rv"):
            lc.track_cost("ElevenLabs", "eleven_v3", "characters", 1840, cost_usd=0.0552)
        lc.flush()
        (e,) = rec.events()
        self.assertEqual(
            (e["provider"], e["unit"], e["quantity"], e["cost_usd"], e["input_tokens"], e["customer_id"], e["run_id"], e["attempt"]),
            ("elevenlabs", "characters", 1840, 0.0552, 0, "cus_9", "rv", 1),
        )

    def test_bad_units_are_reported_not_raised(self):
        errors = []
        lc = client(Recorder(), on_error=errors.append)
        lc.track_cost("x", "y", "Tokens!", 1)
        lc.track_cost("x", "y", "tokens", 1)
        self.assertEqual(len(errors), 2)

    def test_tags_and_owners_are_cleaned(self):
        rec = Recorder()
        lc = client(rec)
        tags = {"Bad Key": "x", "env": "prod", "long": "y" * 150, **{f"k{i}": "v" for i in range(12)}}
        lc.track(None, "openai", "gpt-5", 1, 1, tags=tags, owner=("planet", "mars"))
        lc.flush()
        (e,) = rec.events()
        self.assertNotIn("Bad Key", e["tags"])
        self.assertEqual(len(e["tags"]), 10)
        self.assertEqual(len(e["tags"]["long"]), 100)
        self.assertNotIn("owner", e)

    def test_old_style_track_sends_what_0_2_0_sent(self):
        rec = Recorder()
        lc = client(rec)
        lc.track("c", "openai", "gpt-5", 5, 1, feature="chat")
        lc.flush()
        (e,) = rec.events()
        e.pop("occurred_at")
        self.assertEqual(e, {"customer_id": "c", "provider": "openai", "model": "gpt-5", "input_tokens": 5, "output_tokens": 1, "cached_input_tokens": 0, "feature": "chat"})


if __name__ == "__main__":
    unittest.main()
