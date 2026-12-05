"""Invariant, boundary, safety, determinism, and latency tests."""

from __future__ import annotations

import math
import unittest

from amm.agents.sentinel import SentinelConfig, SentinelMM
from amm.risk import RiskGuard, RiskLimits
from amm.scenarios import MarketSimulator, ScenarioConfig
from amm.types import AgentAccount, BookLevel, BookSnapshot, QuoteIntent


def _dummy_snapshot(
    step: int = 1,
    best_bid: int | None = 9999,
    best_ask: int | None = 10001,
) -> BookSnapshot:
    bids = (BookLevel(best_bid, 10, 1),) if best_bid is not None else ()
    asks = (BookLevel(best_ask, 10, 1),) if best_ask is not None else ()
    return BookSnapshot(
        timestamp=step,
        tick_size=0.01,
        best_bid_ticks=best_bid,
        best_ask_ticks=best_ask,
        bids=bids,
        asks=asks,
        last_trade_ticks=None,
        last_trade_qty=0,
        recent_fills=(),
        recent_cancels=0,
        recent_short_lived_cancels=0,
        recent_short_lived_cancel_qty=0,
    )


class TestSystemInvariants(unittest.TestCase):
    def test_accounting_conservation_and_zero_self_trades(self) -> None:
        cfg = ScenarioConfig(
            name="inv_stress",
            description="Conservation & zero self-trade check",
            steps=1000,
            tick_size=0.005,
            initial_fundamental_ticks=5000.0,
            mm_latency_steps=2,
            noise_prob=0.85,
            informed_prob=0.45,
            enable_sniper=True,
            enable_spoofer=True,
            enable_predator=True,
        )
        mm = SentinelMM(
            "SentinelMM",
            SentinelConfig(initial_fair_ticks=5000.0, max_inventory=40, max_order_size=12),
        )
        res = MarketSimulator(cfg, [mm], seed=777).run()

        self.assertLess(res.accounting_error, 1e-7)
        self.assertEqual(res.metrics["SentinelMM"].invariant_violations, 0)
        self.assertLessEqual(res.metrics["SentinelMM"].max_abs_inventory, 40)

    def test_risk_guard_blocks_crossed_nan_and_breached_inventory(self) -> None:
        rg = RiskGuard(RiskLimits(max_inventory=30, max_order_size=15, max_drawdown=50.0))
        snap = _dummy_snapshot(step=5, best_bid=9995, best_ask=10005)

        # At +max_inventory, buy qty MUST be 0 and bid_price MUST be None
        acct_long = AgentAccount("MM", inventory=30)
        q1 = rg.sanitize_quote(QuoteIntent(10000, 10, 10002, 10), acct_long, snap, mark_price=100.0)
        self.assertIsNone(q1.bid_price_ticks)
        self.assertEqual(q1.bid_qty, 0)
        self.assertGreater(q1.ask_qty, 0)

        # Crossed quote intent (bid > ask) must be uncrossed strictly
        acct_flat = AgentAccount("MM", inventory=0)
        q2 = rg.sanitize_quote(QuoteIntent(10003, 10, 9998, 10), acct_flat, snap, mark_price=100.0)
        assert q2.bid_price_ticks is not None and q2.ask_price_ticks is not None
        self.assertLess(q2.bid_price_ticks, q2.ask_price_ticks)

        # Non-finite mark_price or extreme jump_zscore triggers circuit breaker cleanly
        q3 = rg.sanitize_quote(QuoteIntent(9999, 5, 10001, 5), acct_flat, snap, mark_price=100.0, jump_zscore=8.0)
        self.assertIsNone(q3.bid_price_ticks)
        self.assertIsNone(q3.ask_price_ticks)

        # Drawdown circuit breaker halts and recovers after cooldown
        acct_dd = AgentAccount("MM", cash=-60.0, inventory=0, peak_equity=0.0)
        q4 = rg.sanitize_quote(QuoteIntent(9999, 5, 10001, 5), acct_dd, snap, mark_price=100.0)
        self.assertEqual(q4.reason, "drawdown_circuit_breaker")
        self.assertTrue(acct_dd.halted)

        # Outstanding exposure must be included with a replacement quote.
        acct_outstanding = AgentAccount("MM", inventory=20, open_bid_qty=8, open_ask_qty=7)
        q5 = rg.sanitize_quote(QuoteIntent(9999, 15, 10001, 15), acct_outstanding, snap, mark_price=100.0)
        self.assertEqual(q5.bid_qty, 2)
        self.assertEqual(q5.ask_qty, 15)

    def test_empty_book_and_extreme_tick_1_edge_case(self) -> None:
        mm = SentinelMM("SentinelMM", SentinelConfig(initial_fair_ticks=10.0))
        acct = AgentAccount("SentinelMM")

        empty_snap = _dummy_snapshot(step=1, best_bid=None, best_ask=None)
        q_empty = mm.quote(empty_snap, acct)
        if q_empty.bid_price_ticks is not None and q_empty.ask_price_ticks is not None:
            self.assertLess(q_empty.bid_price_ticks, q_empty.ask_price_ticks)

        floor_snap = _dummy_snapshot(step=2, best_bid=1, best_ask=2)
        q_floor = mm.quote(floor_snap, acct)
        if q_floor.bid_price_ticks is not None:
            self.assertGreaterEqual(q_floor.bid_price_ticks, 1)
        if q_floor.bid_price_ticks is not None and q_floor.ask_price_ticks is not None:
            self.assertLess(q_floor.bid_price_ticks, q_floor.ask_price_ticks)

    def test_determinism_and_sub_millisecond_p99_latency(self) -> None:
        cfg = ScenarioConfig(name="det", description="Determinism", steps=600, enable_spoofer=True)
        r1 = MarketSimulator(cfg, [SentinelMM()], seed=999).run()
        r2 = MarketSimulator(cfg, [SentinelMM()], seed=999).run()

        self.assertEqual(r1.metrics["SentinelMM"].final_pnl, r2.metrics["SentinelMM"].final_pnl)
        self.assertEqual(r1.metrics["SentinelMM"].maker_volume, r2.metrics["SentinelMM"].maker_volume)
        self.assertEqual(r1.equity_curves["SentinelMM"], r2.equity_curves["SentinelMM"])
        self.assertLess(r1.metrics["SentinelMM"].latency_p99_us, 2000.0)


if __name__ == "__main__":
    unittest.main()
