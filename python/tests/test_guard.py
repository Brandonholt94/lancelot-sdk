"""Ported from the Node SDK's guard tests: both SDKs must price and stop the same way."""

from __future__ import annotations

import math
import time
import unittest

from lancelotwatch._guard import Guard, SlidingCounter

T0 = 1_800_000_000.0  # a fixed clock, in seconds


class GuardTest(unittest.TestCase):
    def test_sliding_counter_decays_as_the_window_moves_on(self):
        c = SlidingCounter(60)
        c.add(100, T0)
        self.assertEqual(round(c.value(T0)), 100)
        later = math.ceil(T0 / 60) * 60 + 30
        self.assertTrue(0 < c.value(later) <= 100)
        self.assertEqual(c.value(T0 + 5 * 60), 0)

    def test_emergency_stop_trips_on_a_burst_reports_once_and_lifts(self):
        signals = []
        g = Guard({"max_calls_per_minute": 5, "cooldown_seconds": 60}, signals.append)
        for i in range(5):
            self.assertIsNone(g.check("cus_loop", T0 + i / 1000))
            g.note_call("cus_loop", T0 + i / 1000)
        self.assertIsNone(g.check("cus_loop", T0 + 0.010), "at the limit is still fine")
        g.note_call("cus_loop", T0 + 0.010)
        self.assertEqual(g.check("cus_loop", T0 + 0.011), "runaway")
        g.note_call("cus_loop", T0 + 0.012)
        self.assertEqual(len(signals), 1, "one report per stop")
        self.assertEqual((signals[0]["kind"], signals[0]["detail"]["trigger"]), ("runaway", "calls"))
        self.assertIsNone(g.check("cus_other", T0 + 0.012))
        self.assertIsNone(g.check("cus_loop", T0 + 0.010 + 61), "the stop lifts after the cooldown")

    def test_emergency_stop_trips_on_spend_priced_from_the_servers_table(self):
        signals = []
        g = Guard({}, signals.append)
        g.set_policy({"breaker": {"max_spend_usd_5m": 1}, "prices": {"openai/gpt-5": [10, 40, 1]}})
        cost = g.cost_usd("openai", "gpt-5", 100_000, 10_000)
        self.assertAlmostEqual(cost, 1.4)
        g.note_spend("cus_big", cost, T0)
        self.assertEqual(g.check("cus_big", T0 + 1), "runaway")
        self.assertEqual(signals[0]["detail"]["trigger"], "spend")

    def test_exact_names_first_then_longest_prefix_unknown_models_unpriced(self):
        g = Guard({}, lambda s: None)
        g.set_policy({"prices": {"anthropic/claude-x": [3, 15, 0.3]}, "prefix_prices": {"anthropic/claude": [1, 1, None], "anthropic/claude-haiku": [0.8, 4, None]}})
        self.assertEqual(g.cost_usd("anthropic", "claude-x", 1_000_000, 0), 3)
        self.assertEqual(g.cost_usd("anthropic", "claude-haiku-9", 1_000_000, 0), 0.8)
        self.assertEqual(g.cost_usd("anthropic", "claude-y", 0, 1_000_000), 1)
        self.assertIsNone(g.cost_usd("openai", "mystery", 1, 1))
        self.assertEqual(g.cost_usd("anthropic", "claude-x", 1_000_000, 0, cached=1_000_000), 0.3)

    def test_snapshot_prices_match_the_model_and_its_dated_releases_never_a_newer_model(self):
        g = Guard({}, lambda s: None)
        g.set_policy(
            {
                "prefix_prices": {"openai/gpt-5": [1.25, 10, 0.125], "openai/gpt-5.4": [2.5, 15, 0.25], "openai/legacy": [1, 1, None]},
                "snapshot_keys": ["openai/gpt-5", "openai/gpt-5.4"],
            }
        )
        self.assertEqual(g.cost_usd("openai", "gpt-5", 1_000_000, 0), 1.25)
        self.assertEqual(g.cost_usd("openai", "gpt-5-2025-08-07", 1_000_000, 0), 1.25)
        self.assertEqual(g.cost_usd("openai", "gpt-5.4-2026-03-05", 1_000_000, 0), 2.5)
        self.assertIsNone(g.cost_usd("openai", "gpt-5.7", 1, 1))
        self.assertIsNone(g.cost_usd("openai", "gpt-5-pro", 1, 1))
        self.assertEqual(g.cost_usd("openai", "legacy-anything", 1_000_000, 0), 1)

    def test_cache_writes_and_long_context_tiers(self):
        g = Guard({}, lambda s: None)
        g.set_policy({"prices": {"anthropic/claude-haiku-5-5": [0.1, 0.5, 0.01, 0.125, 0.2, 100_000, 0.5, 2.5]}})
        self.assertAlmostEqual(g.cost_usd("anthropic", "claude-haiku-5-5", 1_000_000, 0, cache_write=1_000_000), 0.625)
        small = g.cost_usd("anthropic", "claude-haiku-5-5", 50_000, 10_000, cached=20_000, cache_write=10_000, cache_write_1h=10_000)
        want = (10_000 * 0.1 + 20_000 * 0.01 + 10_000 * 0.125 + 10_000 * 0.2 + 10_000 * 0.5) / 1e6
        self.assertAlmostEqual(small, want, places=12)
        self.assertAlmostEqual(g.cost_usd("anthropic", "claude-haiku-5-5", 100_000, 0), 0.01)
        self.assertAlmostEqual(g.cost_usd("anthropic", "claude-haiku-5-5", 100_001, 0), 0.0500005)

    def test_budgets_block_after_the_limit_and_report_once_per_period(self):
        signals = []
        g = Guard({"enabled": False}, signals.append)
        g.set_policy({"budgets": [{"customer_id": "cus_free", "usd_per_day": 2}]})
        g.note_spend("cus_free", 1.5, T0)
        self.assertIsNone(g.check("cus_free", T0 + 1))
        g.note_spend("cus_free", 0.6, T0 + 2)
        self.assertEqual(g.check("cus_free", T0 + 3), "budget")
        g.note_spend("cus_free", 0.1, T0 + 4)
        self.assertEqual(len([s for s in signals if s["kind"] == "budget"]), 1)
        self.assertEqual(signals[0]["detail"]["period"], "day")

    def test_breaker_false_turns_the_stop_off_whatever_the_server_says(self):
        g = Guard(False, lambda s: None)
        g.set_policy({"breaker": {"enabled": True, "max_calls_per_minute": 1}})
        for i in range(50):
            g.note_call("c", T0 + i / 1000)
        self.assertIsNone(g.check("c", T0 + 0.06))

    def test_the_guard_is_fast(self):
        g = Guard({}, lambda s: None)
        g.set_policy({"prices": {"openai/gpt-5": [1.25, 10, 0.125]}})
        n = 20_000
        start = time.perf_counter()
        for i in range(n):
            cid = f"cus_{i % 500}"
            g.check(cid)
            g.note_call(cid)
            g.note_spend(cid, g.cost_usd("openai", "gpt-5", 1000, 200) or 0)
        per_call_us = (time.perf_counter() - start) / n * 1e6
        self.assertLess(per_call_us, 200, f"{per_call_us:.1f}µs per call")


if __name__ == "__main__":
    unittest.main()
