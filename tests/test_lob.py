"""Unit and edge-case tests for the deterministic FIFO LimitOrderBook."""

from __future__ import annotations

import unittest

from amm.lob import FeeSchedule, LimitOrderBook
from amm.types import OrderType, Side


class TestLimitOrderBook(unittest.TestCase):
    def test_fifo_price_time_priority(self) -> None:
        lob = LimitOrderBook(tick_size=0.01)
        lob.begin_step(1)
        o1, _ = lob.submit_order("MM1", Side.SELL, 5, 1000, OrderType.LIMIT)
        o2, _ = lob.submit_order("MM2", Side.SELL, 5, 1000, OrderType.LIMIT)
        assert o1 is not None and o2 is not None

        _, fills = lob.submit_order("Taker", Side.BUY, 7, 1000, OrderType.IOC)
        self.assertEqual(len(fills), 2)
        self.assertEqual(fills[0].maker_id, "MM1")
        self.assertEqual(fills[0].qty, 5)
        self.assertEqual(fills[1].maker_id, "MM2")
        self.assertEqual(fills[1].qty, 2)
        self.assertEqual(lob.accounts["MM2"].open_ask_qty, 3)

    def test_self_trade_prevention_cancels_resting(self) -> None:
        lob = LimitOrderBook(tick_size=0.01)
        lob.begin_step(1)
        lob.submit_order("MM1", Side.SELL, 10, 1005, OrderType.LIMIT)
        _, fills = lob.submit_order("MM1", Side.BUY, 10, 1005, OrderType.LIMIT)
        self.assertEqual(len(fills), 0)
        self.assertEqual(lob.stp_count, 1)
        self.assertEqual(lob.accounts["MM1"].open_ask_qty, 0)
        self.assertEqual(lob.accounts["MM1"].open_bid_qty, 10)

    def test_ioc_and_market_do_not_rest(self) -> None:
        lob = LimitOrderBook(tick_size=0.01)
        lob.begin_step(1)
        lob.submit_order("MM1", Side.SELL, 4, 500, OrderType.LIMIT)

        resting_ioc, fills_ioc = lob.submit_order("T1", Side.BUY, 10, 500, OrderType.IOC)
        self.assertIsNone(resting_ioc)
        self.assertEqual(sum(f.qty for f in fills_ioc), 4)
        self.assertIsNone(lob.best_bid_ticks)
        self.assertIsNone(lob.best_ask_ticks)

        resting_mkt, fills_mkt = lob.submit_order("T2", Side.BUY, 5, order_type=OrderType.MARKET)
        self.assertIsNone(resting_mkt)
        self.assertEqual(len(fills_mkt), 0)

    def test_cancel_and_short_lived_telemetry(self) -> None:
        lob = LimitOrderBook(tick_size=0.01, short_lived_cancel_window=2)
        lob.begin_step(1)
        o1, _ = lob.submit_order("Spoof", Side.BUY, 50, 999, OrderType.LIMIT)
        assert o1 is not None

        lob.begin_step(2)
        self.assertTrue(lob.cancel_order(o1.order_id))
        self.assertFalse(lob.cancel_order(o1.order_id))
        snap = lob.snapshot()
        self.assertEqual(snap.recent_cancels, 1)
        self.assertEqual(snap.recent_short_lived_cancels, 1)
        self.assertEqual(snap.recent_short_lived_cancel_qty, 50)
        self.assertEqual(lob.accounts["Spoof"].open_bid_qty, 0)

    def test_validation_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            LimitOrderBook(tick_size=0.0)
        lob = LimitOrderBook(tick_size=0.01, fee_schedule=FeeSchedule(-0.0001, 0.0003))
        with self.assertRaises(ValueError):
            lob.submit_order("A", Side.BUY, 0, 100)
        with self.assertRaises(ValueError):
            lob.submit_order("A", Side.BUY, 5, 0)


if __name__ == "__main__":
    unittest.main()
