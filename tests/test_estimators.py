"""Unit tests for spoof-resistant FairValueEngine and VPIN/markout ToxicityEstimator."""

from __future__ import annotations

import unittest

from amm.estimators import FairValueEngine, ToxicityEstimator
from amm.types import BookLevel, BookSnapshot, Fill, Side


class TestEstimators(unittest.TestCase):
    def test_spoof_wall_attenuates_imbalance_and_raises_spoof_score(self) -> None:
        fv_eng = FairValueEngine(initial_ticks=10_000.0)
        # Warmup normal symmetric book
        for step in range(1, 10):
            snap = BookSnapshot(
                timestamp=step,
                tick_size=0.01,
                best_bid_ticks=9999,
                best_ask_ticks=10001,
                bids=(BookLevel(9999, 10, 1),),
                asks=(BookLevel(10001, 10, 1),),
                last_trade_ticks=10000,
                last_trade_qty=5,
                recent_fills=(),
                recent_cancels=0,
                recent_short_lived_cancels=0,
                recent_short_lived_cancel_qty=0,
            )
            fv = fv_eng.update(snap)
        self.assertLess(fv.spoof_score, 0.1)

        # Inject massive 120-lot bid spoof wall + short-lived cancel spike
        spoof_snap = BookSnapshot(
            timestamp=10,
            tick_size=0.01,
            best_bid_ticks=9999,
            best_ask_ticks=10001,
            bids=(BookLevel(9999, 120, 2),),
            asks=(BookLevel(10001, 10, 1),),
            last_trade_ticks=10000,
            last_trade_qty=5,
            recent_fills=(),
            recent_cancels=1,
            recent_short_lived_cancels=1,
            recent_short_lived_cancel_qty=100,
        )
        fv_spoof = fv_eng.update(spoof_snap)
        self.assertGreater(fv_spoof.spoof_score, 0.5)
        # Damped Kalman estimate resists moving all the way to 10001 ask
        self.assertLess(abs(fv_spoof.fair_ticks - 10_000.0), 0.35)

    def test_out_of_sample_price_scale_initialization_has_no_jump(self) -> None:
        fv_eng = FairValueEngine(initial_ticks=10_000.0)
        snap = BookSnapshot(
            timestamp=1,
            tick_size=0.01,
            best_bid_ticks=2499,
            best_ask_ticks=2501,
            bids=(BookLevel(2499, 10, 1),),
            asks=(BookLevel(2501, 10, 1),),
            last_trade_ticks=None,
            last_trade_qty=0,
            recent_fills=(),
            recent_cancels=0,
            recent_short_lived_cancels=0,
            recent_short_lived_cancel_qty=0,
        )
        fv = fv_eng.update(snap)
        self.assertAlmostEqual(fv.fair_ticks, 2500.0, places=2)
        self.assertAlmostEqual(fv.jump_zscore, 0.0, places=5)

    def test_vpin_and_adverse_markout_detection(self) -> None:
        tox_est = ToxicityEstimator("SentinelMM", bucket_volume=20, n_buckets=4, markout_horizon=3)
        # Maker gets picked off on ASK at 10001 by aggressive BUY fills, then price runs to 10006
        for step in range(1, 6):
            fills = (
                Fill(
                    fill_id=step,
                    timestamp=step,
                    maker_order_id=step,
                    taker_order_id=100 + step,
                    maker_id="SentinelMM",
                    taker_id="ToxicBuyer",
                    taker_side=Side.BUY,
                    price_ticks=10001,
                    qty=20,
                    maker_fee=-0.01,
                    taker_fee=0.03,
                ),
            )
            snap = BookSnapshot(
                timestamp=step,
                tick_size=0.01,
                best_bid_ticks=10004,
                best_ask_ticks=10007,
                bids=(BookLevel(10004, 10, 1),),
                asks=(BookLevel(10007, 10, 1),),
                last_trade_ticks=10001,
                last_trade_qty=20,
                recent_fills=fills,
                recent_cancels=0,
                recent_short_lived_cancels=0,
                recent_short_lived_cancel_qty=0,
            )
            metrics = tox_est.update(snap, fair_ticks=10006.0)

        self.assertGreater(metrics.vpin, 0.85)
        self.assertGreater(metrics.ofi_ewma, 0.5)
        self.assertGreater(metrics.ask_adverse_ticks, 0.5)
        self.assertGreater(metrics.toxicity_score, 0.5)


if __name__ == "__main__":
    unittest.main()
