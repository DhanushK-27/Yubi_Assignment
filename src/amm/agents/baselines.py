"""Baseline and competing market-making agents for rigorous head-to-head benchmarking."""

from __future__ import annotations

import math

from amm.agents.base import MarketMakerAgent
from amm.risk import RiskGuard, RiskLimits
from amm.types import AgentAccount, BookSnapshot, QuoteIntent


class NaiveSymmetricMM(MarketMakerAgent):
    """Fixed-spread symmetric market maker around raw L1 mid-price (benchmark baseline)."""

    def __init__(
        self,
        agent_id: str = "NaiveMM",
        half_spread_ticks: int = 2,
        order_size: int = 8,
        max_inventory: int = 100,
    ) -> None:
        super().__init__(agent_id)
        self.half_spread_ticks = half_spread_ticks
        self.order_size = order_size
        self.last_mid_ticks = 10_000.0
        self.risk_guard = RiskGuard(
            RiskLimits(max_inventory=max_inventory, max_order_size=order_size * 2, max_drawdown=10_000.0)
        )

    def quote(self, snapshot: BookSnapshot, account: AgentAccount) -> QuoteIntent:
        mid = snapshot.mid_ticks
        if mid is not None and math.isfinite(mid) and mid > 0:
            self.last_mid_ticks = mid
        bid = math.floor(self.last_mid_ticks - self.half_spread_ticks)
        ask = math.ceil(self.last_mid_ticks + self.half_spread_ticks)
        raw = QuoteIntent(bid, self.order_size, ask, self.order_size, reason="naive")
        return self.risk_guard.sanitize_quote(raw, account, snapshot, self.last_mid_ticks * snapshot.tick_size)


class VanillaAvellanedaStoikovMM(MarketMakerAgent):
    """Textbook Avellaneda-Stoikov MM without spoof filtering, VPIN, or markout defense."""

    def __init__(
        self,
        agent_id: str = "VanillaAS",
        gamma: float = 0.08,
        kappa: float = 1.5,
        order_size: int = 8,
        max_inventory: int = 100,
    ) -> None:
        super().__init__(agent_id)
        self.gamma = gamma
        self.kappa = kappa
        self.order_size = order_size
        self.last_mid_ticks = 10_000.0
        self.ewma_var = 1.5
        self._initialized = False
        self.risk_guard = RiskGuard(
            RiskLimits(max_inventory=max_inventory, max_order_size=order_size * 2, max_drawdown=10_000.0)
        )

    def quote(self, snapshot: BookSnapshot, account: AgentAccount) -> QuoteIntent:
        mid = snapshot.mid_ticks
        if mid is not None and math.isfinite(mid) and mid > 0:
            if not self._initialized:
                self._initialized = True
            else:
                ret = mid - self.last_mid_ticks
                self.ewma_var = 0.94 * self.ewma_var + 0.06 * (ret * ret)
            self.last_mid_ticks = mid

        sigma2 = max(0.25, self.ewma_var)
        r = self.last_mid_ticks - account.inventory * self.gamma * sigma2
        delta = 0.5 * self.gamma * sigma2 + (1.0 / self.gamma) * math.log(1.0 + self.gamma / self.kappa)
        bid = math.floor(r - delta)
        ask = math.ceil(r + delta)
        raw = QuoteIntent(bid, self.order_size, ask, self.order_size, reason="vanilla_as")
        return self.risk_guard.sanitize_quote(raw, account, snapshot, self.last_mid_ticks * snapshot.tick_size)


class AggressiveTightenerMM(MarketMakerAgent):
    """Aggressive competitor undercutting top-of-book to capture flow (vulnerable to toxicity)."""

    def __init__(
        self,
        agent_id: str = "TightenerMM",
        order_size: int = 8,
        max_inventory: int = 100,
    ) -> None:
        super().__init__(agent_id)
        self.order_size = order_size
        self.last_mid_ticks = 10_000.0
        self.risk_guard = RiskGuard(
            RiskLimits(max_inventory=max_inventory, max_order_size=order_size * 2, max_drawdown=10_000.0)
        )

    def quote(self, snapshot: BookSnapshot, account: AgentAccount) -> QuoteIntent:
        mid = snapshot.mid_ticks
        if mid is not None and math.isfinite(mid) and mid > 0:
            self.last_mid_ticks = mid

        if snapshot.best_bid_ticks is not None and snapshot.best_ask_ticks is not None:
            spread = snapshot.best_ask_ticks - snapshot.best_bid_ticks
            if spread >= 3:
                bid = snapshot.best_bid_ticks + 1
                ask = snapshot.best_ask_ticks - 1
            else:
                bid = snapshot.best_bid_ticks
                ask = snapshot.best_ask_ticks
        else:
            bid = math.floor(self.last_mid_ticks - 1)
            ask = math.ceil(self.last_mid_ticks + 1)

        # Mild linear skew
        skew = round(0.05 * account.inventory)
        raw = QuoteIntent(bid - skew, self.order_size, ask - skew, self.order_size, reason="tightener")
        return self.risk_guard.sanitize_quote(raw, account, snapshot, self.last_mid_ticks * snapshot.tick_size)
