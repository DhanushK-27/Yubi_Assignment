"""Hard pre-trade risk firewall enforcing non-negotiable quoting invariants."""

from __future__ import annotations

import math
from dataclasses import dataclass

from amm.types import AgentAccount, BookSnapshot, QuoteIntent


@dataclass(frozen=True, slots=True)
class RiskLimits:
    """Strict hard ceilings enforced by RiskGuard regardless of alpha signals."""

    max_inventory: int = 100
    max_order_size: int = 20
    max_drawdown: float = 350.0
    min_spread_ticks: int = 1
    max_spread_ticks: int = 250
    cooldown_steps: int = 25
    max_jump_sigma: float = 6.5


class RiskGuard:
    """
    Deterministic pre-trade firewall wrapping every market-maker quote output.

    Enforces:
    1. Finite/positive price sanitization (blocks NaN, Inf, <= 0 ticks).
    2. Drawdown & extreme jump circuit breaker with cooldown.
    3. Worst-case inventory boundary: `|q_t + open_bid| <= Q_max` and
       `|q_t - open_ask| <= Q_max` assuming full cancel-replace cycle.
    4. Uncrossed two-sided quote invariant (`ask - bid >= min_spread_ticks`).
    5. Passive-maker protection (optional anti-cross guard except emergency unwind).
    """

    def __init__(self, limits: RiskLimits | None = None) -> None:
        self.limits = limits or RiskLimits()
        self.circuit_breaker_trips: int = 0
        self.clamped_quotes: int = 0

    def sanitize_quote(
        self,
        intent: QuoteIntent,
        account: AgentAccount,
        snapshot: BookSnapshot,
        mark_price: float,
        jump_zscore: float = 0.0,
        passive_only: bool = True,
    ) -> QuoteIntent:
        step = snapshot.timestamp
        if math.isfinite(mark_price) and mark_price > 0.0:
            equity = account.equity(mark_price)
            if equity > account.peak_equity:
                account.peak_equity = equity
            drawdown = account.peak_equity - equity
        else:
            drawdown = 0.0

        # 1. Circuit breaker checks (drawdown or extreme flash jump)
        if account.halted:
            if step < account.halt_until_step:
                return QuoteIntent(None, 0, None, 0, reason="halted_cooldown")
            account.halted = False

        if drawdown >= self.limits.max_drawdown:
            account.halted = True
            account.halt_until_step = step + self.limits.cooldown_steps
            account.peak_equity = account.equity(mark_price) if math.isfinite(mark_price) else account.peak_equity
            self.circuit_breaker_trips += 1
            return QuoteIntent(None, 0, None, 0, reason="drawdown_circuit_breaker")

        if math.isfinite(jump_zscore) and abs(jump_zscore) >= self.limits.max_jump_sigma:
            self.circuit_breaker_trips += 1
            return QuoteIntent(None, 0, None, 0, reason="jump_circuit_breaker")

        # 2. Sanitize prices & quantities
        bid_px = self._valid_tick(intent.bid_price_ticks)
        ask_px = self._valid_tick(intent.ask_price_ticks)
        bid_qty = max(0, int(intent.bid_qty)) if bid_px is not None else 0
        ask_qty = max(0, int(intent.ask_qty)) if ask_px is not None else 0

        # 3. Strict worst-case inventory ceiling: include outstanding exposure, not just
        # filled inventory. Existing and replacement quantities are deliberately treated
        # additively here because an old order can remain live while a replacement arrives.
        max_inventory = self.limits.max_inventory
        buy_room = max(0, max_inventory - account.inventory - account.open_bid_qty)
        sell_room = max(0, max_inventory + account.inventory - account.open_ask_qty)

        clamped_bid_qty = min(bid_qty, self.limits.max_order_size, buy_room)
        clamped_ask_qty = min(ask_qty, self.limits.max_order_size, sell_room)

        if clamped_bid_qty != bid_qty or clamped_ask_qty != ask_qty:
            self.clamped_quotes += 1

        bid_qty = clamped_bid_qty
        ask_qty = clamped_ask_qty
        if bid_qty == 0:
            bid_px = None
        if ask_qty == 0:
            ask_px = None

        # 4. Passive-maker anti-cross guard (allow crossing only in severe inventory emergency)
        emergency_long = account.inventory >= int(0.9 * self.limits.max_inventory)
        emergency_short = account.inventory <= -int(0.9 * self.limits.max_inventory)

        if passive_only:
            if bid_px is not None and snapshot.best_ask_ticks is not None and not emergency_short:
                if bid_px >= snapshot.best_ask_ticks:
                    bid_px = max(1, snapshot.best_ask_ticks - 1)
                    self.clamped_quotes += 1
            if ask_px is not None and snapshot.best_bid_ticks is not None and not emergency_long:
                if ask_px <= snapshot.best_bid_ticks:
                    ask_px = snapshot.best_bid_ticks + 1
                    self.clamped_quotes += 1

        # 5. Strictly uncrossed two-sided quote invariant
        if bid_px is not None and ask_px is not None:
            spread = ask_px - bid_px
            if spread < self.limits.min_spread_ticks:
                mid = (bid_px + ask_px) // 2
                half = max(1, (self.limits.min_spread_ticks + 1) // 2)
                bid_px = max(1, mid - half)
                ask_px = max(bid_px + self.limits.min_spread_ticks, mid + half)
                self.clamped_quotes += 1
            elif spread > self.limits.max_spread_ticks:
                mid = (bid_px + ask_px) // 2
                half = self.limits.max_spread_ticks // 2
                bid_px = max(1, mid - half)
                ask_px = bid_px + self.limits.max_spread_ticks
                self.clamped_quotes += 1

        return QuoteIntent(
            bid_price_ticks=bid_px,
            bid_qty=bid_qty,
            ask_price_ticks=ask_px,
            ask_qty=ask_qty,
            reason=intent.reason,
        )

    @staticmethod
    def _valid_tick(px: int | None) -> int | None:
        if px is None:
            return None
        if isinstance(px, float):
            if not math.isfinite(px):
                return None
            px = round(px)
        return int(px) if int(px) >= 1 else None
