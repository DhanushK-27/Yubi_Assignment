"""Ambient, informed, latency-sniping, spoofing, and predatory flow agents."""

from __future__ import annotations

import math

import numpy as np

from amm.agents.base import FlowTraderAgent
from amm.lob import LimitOrderBook
from amm.types import OrderType, Side


class AmbientLiquidityProvider(FlowTraderAgent):
    """Maintains deep background L2-L4 resting liquidity so the book never empties."""

    def __init__(self, agent_id: str = "AmbientLP", half_spread_ticks: int = 6, lot_size: int = 20) -> None:
        super().__init__(agent_id)
        self.half_spread_ticks = half_spread_ticks
        self.lot_size = lot_size

    def act(self, step: int, lob: LimitOrderBook, fundamental_ticks: float, rng: np.random.Generator) -> None:
        lob.cancel_all(self.agent_id)
        center = max(10, round(fundamental_ticks))
        for offset in (self.half_spread_ticks, self.half_spread_ticks + 4):
            bid_px = max(1, center - offset)
            ask_px = center + offset
            lob.submit_order(self.agent_id, Side.BUY, self.lot_size, bid_px, OrderType.LIMIT)
            lob.submit_order(self.agent_id, Side.SELL, self.lot_size, ask_px, OrderType.LIMIT)


class NoiseFlowTrader(FlowTraderAgent):
    """Uninformed Poisson retail/institutional order flow (primary spread-capture source)."""

    def __init__(
        self,
        agent_id: str = "NoiseFlow",
        arrival_prob: float = 0.75,
        mean_qty: float = 5.0,
    ) -> None:
        super().__init__(agent_id)
        self.arrival_prob = arrival_prob
        self.mean_qty = mean_qty

    def act(self, step: int, lob: LimitOrderBook, fundamental_ticks: float, rng: np.random.Generator) -> None:
        if rng.random() > self.arrival_prob:
            return
        n_orders = 1 + int(rng.poisson(0.4))
        for _ in range(n_orders):
            side = Side.BUY if rng.random() < 0.5 else Side.SELL
            qty = max(1, int(rng.integers(1, max(2, round(2 * self.mean_qty)))))
            if rng.random() < 0.82:
                lob.submit_order(self.agent_id, side, qty, order_type=OrderType.MARKET)
            else:
                # Passive noise limit around fundamental
                center = max(1, round(fundamental_ticks))
                offset = int(rng.integers(1, 5))
                px = max(1, center - offset) if side is Side.BUY else center + offset
                lob.submit_order(self.agent_id, side, qty, px, OrderType.IOC)


class InformedToxicTrader(FlowTraderAgent):
    """
    Informed trader observing true latent fundamental value (with minor noise).
    Aggressively sweeps mispriced resting quotes when fundamental diverges from book.
    """

    def __init__(
        self,
        agent_id: str = "InformedToxic",
        edge_threshold_ticks: float = 1.5,
        aggression_prob: float = 0.75,
        max_sweep_qty: int = 18,
    ) -> None:
        super().__init__(agent_id)
        self.edge_threshold_ticks = edge_threshold_ticks
        self.aggression_prob = aggression_prob
        self.max_sweep_qty = max_sweep_qty

    def act(self, step: int, lob: LimitOrderBook, fundamental_ticks: float, rng: np.random.Generator) -> None:
        if rng.random() > self.aggression_prob:
            return
        signal = fundamental_ticks + float(rng.normal(0.0, 0.35))
        best_ask = lob.best_ask_ticks
        best_bid = lob.best_bid_ticks

        if best_ask is not None and (signal - best_ask) >= self.edge_threshold_ticks:
            qty = int(rng.integers(4, self.max_sweep_qty + 1))
            limit_px = max(1, math.floor(signal))
            lob.submit_order(self.agent_id, Side.BUY, qty, limit_px, OrderType.IOC)
        elif best_bid is not None and (best_bid - signal) >= self.edge_threshold_ticks:
            qty = int(rng.integers(4, self.max_sweep_qty + 1))
            limit_px = max(1, math.ceil(signal))
            lob.submit_order(self.agent_id, Side.SELL, qty, limit_px, OrderType.IOC)


class LatencyArbSniper(FlowTraderAgent):
    """Zero-latency sniper picking off stale resting MM quotes whenever fundamental shifts."""

    def __init__(
        self,
        agent_id: str = "LatencySniper",
        min_edge_ticks: float = 0.8,
        sweep_qty: int = 12,
    ) -> None:
        super().__init__(agent_id)
        self.min_edge_ticks = min_edge_ticks
        self.sweep_qty = sweep_qty

    def act(self, step: int, lob: LimitOrderBook, fundamental_ticks: float, rng: np.random.Generator) -> None:
        best_ask = lob.best_ask_ticks
        best_bid = lob.best_bid_ticks
        if best_ask is not None and (fundamental_ticks - best_ask) >= self.min_edge_ticks:
            lob.submit_order(
                self.agent_id,
                Side.BUY,
                self.sweep_qty,
                max(1, math.floor(fundamental_ticks)),
                OrderType.IOC,
            )
        if best_bid is not None and (best_bid - fundamental_ticks) >= self.min_edge_ticks:
            lob.submit_order(
                self.agent_id,
                Side.SELL,
                self.sweep_qty,
                max(1, math.ceil(fundamental_ticks)),
                OrderType.IOC,
            )


class SpooferStufferTrader(FlowTraderAgent):
    """
    Adversarial market manipulator posting large ephemeral L1/L2 spoof walls,
    cancelling them within 1 step to distort naive OBI/mid-price, and trading opposite.
    """

    def __init__(
        self,
        agent_id: str = "Spoofer",
        spoof_qty: int = 65,
        spoof_prob: float = 0.45,
    ) -> None:
        super().__init__(agent_id)
        self.spoof_qty = spoof_qty
        self.spoof_prob = spoof_prob
        self._active_spoof_side: Side | None = None

    def act(self, step: int, lob: LimitOrderBook, fundamental_ticks: float, rng: np.random.Generator) -> None:
        # Cancel previous step's spoof wall immediately (short-lived cancel signature)
        if self._active_spoof_side is not None:
            lob.cancel_all(self.agent_id)
            # Occasionally execute small trade opposite the spoof wall
            if rng.random() < 0.40:
                opp_side = self._active_spoof_side.opposite
                lob.submit_order(self.agent_id, opp_side, int(rng.integers(2, 6)), order_type=OrderType.MARKET)
            self._active_spoof_side = None

        if rng.random() > self.spoof_prob:
            return

        # Place oversized passive wall just behind/at top-of-book to skew L1 imbalance
        spoof_side = Side.BUY if rng.random() < 0.5 else Side.SELL
        best_bid = lob.best_bid_ticks
        best_ask = lob.best_ask_ticks

        if spoof_side is Side.BUY and best_bid is not None and best_ask is not None:
            px = max(1, min(best_ask - 1, best_bid))
            lob.submit_order(self.agent_id, Side.BUY, self.spoof_qty, px, OrderType.LIMIT)
            self._active_spoof_side = Side.BUY
        elif spoof_side is Side.SELL and best_bid is not None and best_ask is not None:
            px = max(best_bid + 1, best_ask)
            lob.submit_order(self.agent_id, Side.SELL, self.spoof_qty, px, OrderType.LIMIT)
            self._active_spoof_side = Side.SELL


class CorrelatedPredatorTrader(FlowTraderAgent):
    """Regime-burst predator generating sustained one-sided order-flow waves."""

    def __init__(
        self,
        agent_id: str = "Predator",
        burst_prob: float = 0.04,
        burst_len: int = 12,
        qty_per_step: int = 8,
    ) -> None:
        super().__init__(agent_id)
        self.burst_prob = burst_prob
        self.burst_len = burst_len
        self.qty_per_step = qty_per_step
        self._remaining_burst = 0
        self._burst_side = Side.BUY

    def act(self, step: int, lob: LimitOrderBook, fundamental_ticks: float, rng: np.random.Generator) -> None:
        if self._remaining_burst == 0 and rng.random() < self.burst_prob:
            self._remaining_burst = self.burst_len
            self._burst_side = Side.BUY if rng.random() < 0.5 else Side.SELL

        if self._remaining_burst > 0:
            self._remaining_burst -= 1
            lob.submit_order(self.agent_id, self._burst_side, self.qty_per_step, order_type=OrderType.MARKET)
