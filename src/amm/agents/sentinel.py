"""SentinelMM: Adaptive Toxic-Flow-Resilient Adversarial Market-Making Agent."""

from __future__ import annotations

import math
from dataclasses import dataclass

from amm.agents.base import MarketMakerAgent
from amm.estimators import FairValueEngine, FairValueEstimate, ToxicityEstimator, ToxicityMetrics
from amm.risk import RiskGuard, RiskLimits
from amm.types import AgentAccount, BookSnapshot, QuoteIntent


@dataclass(frozen=True, slots=True)
class SentinelConfig:
    """Tunable hyperparameters for SentinelMM (strictly dynamic, zero hardcoded lookup tables)."""

    initial_fair_ticks: float = 10_000.0
    base_gamma: float = 0.06
    horizon_tau: float = 1.0
    base_order_size: int = 8
    min_half_spread_ticks: float = 2.0
    toxicity_spread_coeff: float = 1.45
    ofi_skew_coeff: float = 0.95
    spoof_spread_coeff: float = 0.40
    max_inventory: int = 100
    max_order_size: int = 20
    max_drawdown: float = 350.0


class SentinelMM(MarketMakerAgent):
    """
    Adaptive Adversarial Market-Making Agent combining:
    1. Spoof-resistant multi-level micro-price Kalman filter (`FairValueEngine`).
    2. Real-time VPIN + OFI + realized markout adverse selection detector (`ToxicityEstimator`).
    3. Non-linear inventory-skewed Avellaneda-Stoikov reservation & asymmetric spreads.
    4. Toxicity-adaptive lot sizing + hard pre-trade `RiskGuard` firewall.
    """

    def __init__(
        self,
        agent_id: str = "SentinelMM",
        config: SentinelConfig | None = None,
    ) -> None:
        super().__init__(agent_id)
        self.config = config or SentinelConfig()
        self.fv_engine = FairValueEngine(initial_ticks=self.config.initial_fair_ticks)
        self.tox_estimator = ToxicityEstimator(agent_id=agent_id)
        self.risk_guard = RiskGuard(
            RiskLimits(
                max_inventory=self.config.max_inventory,
                max_order_size=self.config.max_order_size,
                max_drawdown=self.config.max_drawdown,
            )
        )
        self.last_fv: FairValueEstimate | None = None
        self.last_tox: ToxicityMetrics | None = None
        self._last_bid_px: int | None = None
        self._last_ask_px: int | None = None
        self._comp_ewma: float = 0.0

    def quote(self, snapshot: BookSnapshot, account: AgentAccount) -> QuoteIntent:
        fv = self.fv_engine.update(snapshot)
        tox = self.tox_estimator.update(snapshot, fv.fair_ticks)
        self.last_fv = fv
        self.last_tox = tox

        q = account.inventory
        q_max = max(1, self.config.max_inventory)
        inv_ratio = q / float(q_max)

        # Non-linear inventory risk aversion ramps up 4.5x near inventory limits
        gamma_eff = self.config.base_gamma * (1.0 + 3.5 * inv_ratio * inv_ratio)

        # Avellaneda-Stoikov reservation price + directional OFI protection
        inv_skew = q * gamma_eff * (fv.sigma_ticks ** 2) * self.config.horizon_tau
        flow_skew = self.config.ofi_skew_coeff * tox.ofi_ewma * max(1.0, fv.sigma_ticks)
        reservation_ticks = fv.fair_ticks - inv_skew + flow_skew

        # Game-theoretic competitive best-response:
        # Detect persistent two-sided L1 competition via L2 order_count & spread persistence.
        both_competing = False
        if (
            snapshot.spread_ticks is not None
            and snapshot.spread_ticks <= 4
            and snapshot.bids
            and snapshot.asks
            and fv.spoof_score < 0.25
        ):
            bid_contested = snapshot.bids[0].order_count > 1 or (
                self._last_bid_px is not None
                and snapshot.best_bid_ticks is not None
                and snapshot.best_bid_ticks > self._last_bid_px
            )
            ask_contested = snapshot.asks[0].order_count > 1 or (
                self._last_ask_px is not None
                and snapshot.best_ask_ticks is not None
                and snapshot.best_ask_ticks < self._last_ask_px
            )
            both_competing = bool(bid_contested and ask_contested)

        self._comp_ewma = 0.85 * self._comp_ewma + 0.15 * (1.0 if both_competing else 0.0)
        has_tight_competitor = self._comp_ewma > 0.35

        if has_tight_competitor and tox.toxicity_score < 0.38:
            competitive_floor = 0.90
            spread_scale = 0.65
            eff_kappa = max(1.2, tox.kappa)
        else:
            competitive_floor = self.config.min_half_spread_ticks
            spread_scale = 0.85
            eff_kappa = max(0.30, 0.60 * tox.kappa)

        # Optimal AS base half-spread with regime-adjusted fill intensity kappa
        as_half_spread = (
            0.5 * gamma_eff * (fv.sigma_ticks ** 2) * self.config.horizon_tau
            + (1.0 / max(1e-4, gamma_eff)) * math.log(1.0 + gamma_eff / eff_kappa)
        )

        vol_buffer = 0.60 * max(0.0, fv.sigma_ticks - 0.85)
        base_half = max(
            competitive_floor,
            (spread_scale * as_half_spread + vol_buffer) * (1.0 + self.config.spoof_spread_coeff * fv.spoof_score),
        )

        # Asymmetric adverse-selection multipliers per side:
        # Subtract random-flow VPIN noise baseline (0.28) so benign Poisson flow stays tight.
        excess_vpin = max(0.0, tox.vpin - 0.28)
        ask_tox_pressure = max(0.0, tox.ofi_ewma) + 0.45 * min(3.0, tox.ask_adverse_ticks) + 0.55 * excess_vpin
        bid_tox_pressure = max(0.0, -tox.ofi_ewma) + 0.45 * min(3.0, tox.bid_adverse_ticks) + 0.55 * excess_vpin

        half_ask = base_half * (1.0 + self.config.toxicity_spread_coeff * min(1.8, ask_tox_pressure))
        half_bid = base_half * (1.0 + self.config.toxicity_spread_coeff * min(1.8, bid_tox_pressure))

        # Extra urgency to unwind heavy inventory on the reducing side
        if q > int(0.30 * q_max):
            half_ask = max(1.0, half_ask * max(0.50, 1.0 - 0.65 * inv_ratio))
        elif q < -int(0.30 * q_max):
            half_bid = max(1.0, half_bid * max(0.50, 1.0 - 0.65 * abs(inv_ratio)))

        if has_tight_competitor and tox.toxicity_score < 0.35:
            raw_bid = round(reservation_ticks - half_bid)
            raw_ask = round(reservation_ticks + half_ask)
            if raw_ask <= raw_bid:
                raw_bid = math.floor(reservation_ticks - 0.5)
                raw_ask = raw_bid + 1
        else:
            raw_bid = math.floor(reservation_ticks - half_bid)
            raw_ask = math.ceil(reservation_ticks + half_ask)

        # Adaptive lot sizing: shrink exposed side under toxicity, lean slightly on unwind side
        tox_scale = max(0.35, 1.0 - 0.60 * tox.toxicity_score)
        bid_qty = max(1, round(self.config.base_order_size * tox_scale * (1.0 - 0.55 * max(0.0, inv_ratio))))
        ask_qty = max(1, round(self.config.base_order_size * tox_scale * (1.0 - 0.55 * max(0.0, -inv_ratio))))

        if q >= int(0.55 * q_max):
            ask_qty = min(self.config.max_order_size, max(ask_qty, self.config.base_order_size + 4))
            bid_qty = max(1, bid_qty // 2)
        elif q <= -int(0.55 * q_max):
            bid_qty = min(self.config.max_order_size, max(bid_qty, self.config.base_order_size + 4))
            ask_qty = max(1, ask_qty // 2)

        raw_intent = QuoteIntent(
            bid_price_ticks=raw_bid,
            bid_qty=bid_qty,
            ask_price_ticks=raw_ask,
            ask_qty=ask_qty,
            reason="toxic_defensive" if tox.toxicity_score > 0.45 else "normal",
        )
        mark_price = fv.fair_ticks * snapshot.tick_size
        sanitized = self.risk_guard.sanitize_quote(
            intent=raw_intent,
            account=account,
            snapshot=snapshot,
            mark_price=mark_price,
            jump_zscore=fv.jump_zscore,
            passive_only=True,
        )
        self._last_bid_px = sanitized.bid_price_ticks
        self._last_ask_px = sanitized.ask_price_ticks
        return sanitized
