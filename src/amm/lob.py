"""Deterministic FIFO price-time priority Limit Order Book with STP & accounting."""

from __future__ import annotations

from bisect import bisect_left, insort
from collections import deque
from dataclasses import dataclass

from amm.types import (
    AgentAccount,
    BookLevel,
    BookSnapshot,
    Fill,
    Order,
    OrderType,
    Side,
)


@dataclass(frozen=True, slots=True)
class FeeSchedule:
    """Maker/taker fee rates in fractional notional (negative = maker rebate)."""

    maker_rate: float = -0.0001
    taker_rate: float = 0.0003


class LimitOrderBook:
    """
    Deterministic continuous double-auction Limit Order Book.

    Invariants maintained at all times:
    1. All prices are strictly positive integer ticks (`price_ticks >= 1`).
    2. Never crossed after matching (`best_bid < best_ask` whenever both exist).
    3. Self-Trade Prevention (STP): `maker_id != taker_id` for every Fill.
    4. Exact cash & inventory conservation across all AgentAccounts.
    5. FIFO price-time priority within each price level.
    """

    def __init__(
        self,
        tick_size: float = 0.01,
        fee_schedule: FeeSchedule | None = None,
        short_lived_cancel_window: int = 2,
    ) -> None:
        if tick_size <= 0.0:
            raise ValueError(f"tick_size must be positive, got {tick_size}")
        self.tick_size = float(tick_size)
        self.fee_schedule = fee_schedule or FeeSchedule()
        self.short_lived_cancel_window = short_lived_cancel_window

        self._bids: dict[int, deque[Order]] = {}
        self._asks: dict[int, deque[Order]] = {}
        self._bid_prices: list[int] = []  # ascending; best bid is [-1]
        self._ask_prices: list[int] = []  # ascending; best ask is [0]

        self._orders: dict[int, Order] = {}
        self._agent_orders: dict[str, set[int]] = {}
        self.accounts: dict[str, AgentAccount] = {}

        self._next_order_id: int = 1
        self._next_fill_id: int = 1
        self._step_fills: list[Fill] = []
        self._step_cancels: int = 0
        self._step_short_lived_cancels: int = 0
        self._step_short_lived_cancel_qty: int = 0
        self._last_trade_ticks: int | None = None
        self._last_trade_qty: int = 0
        self.current_step: int = 0
        self.stp_count: int = 0
        self.all_fills: list[Fill] = []

    def ensure_account(self, agent_id: str) -> AgentAccount:
        acct = self.accounts.get(agent_id)
        if acct is None:
            acct = AgentAccount(agent_id=agent_id)
            self.accounts[agent_id] = acct
            self._agent_orders[agent_id] = set()
        return acct

    @property
    def best_bid_ticks(self) -> int | None:
        return self._bid_prices[-1] if self._bid_prices else None

    @property
    def best_ask_ticks(self) -> int | None:
        return self._ask_prices[0] if self._ask_prices else None

    def begin_step(self, step: int) -> None:
        """Advance exchange clock and clear per-step telemetry counters."""
        self.current_step = step
        self._step_fills.clear()
        self._step_cancels = 0
        self._step_short_lived_cancels = 0
        self._step_short_lived_cancel_qty = 0

    def submit_order(
        self,
        agent_id: str,
        side: Side,
        qty: int,
        price_ticks: int | None = None,
        order_type: OrderType = OrderType.LIMIT,
    ) -> tuple[Order | None, list[Fill]]:
        """
        Submit an order to the matching engine.

        Returns `(resting_order_or_none, fills)`.
        """
        if qty <= 0:
            raise ValueError(f"Order quantity must be positive, got {qty}")
        if order_type is not OrderType.MARKET:
            if price_ticks is None or price_ticks <= 0:
                raise ValueError(f"Limit/IOC price_ticks must be >= 1, got {price_ticks}")
            px = int(price_ticks)
        else:
            px = 0

        self.ensure_account(agent_id)
        order = Order(
            order_id=self._next_order_id,
            agent_id=agent_id,
            side=side,
            price_ticks=px,
            qty=int(qty),
            remaining_qty=int(qty),
            timestamp=self.current_step,
            order_type=order_type,
        )
        self._next_order_id += 1

        fills = self._match(order)

        if order.remaining_qty > 0 and order_type is OrderType.LIMIT:
            self._add_resting(order)
            return order, fills

        return None, fills

    def cancel_order(self, order_id: int) -> bool:
        """Cancel a resting order in O(1) lookup + deque removal."""
        order = self._orders.pop(order_id, None)
        if order is None:
            return False

        self._agent_orders[order.agent_id].discard(order_id)
        acct = self.accounts[order.agent_id]
        if order.side is Side.BUY:
            acct.open_bid_qty -= order.remaining_qty
            book = self._bids
            prices = self._bid_prices
        else:
            acct.open_ask_qty -= order.remaining_qty
            book = self._asks
            prices = self._ask_prices

        level = book.get(order.price_ticks)
        if level is not None:
            try:
                level.remove(order)
            except ValueError:
                pass
            if not level:
                del book[order.price_ticks]
                idx = bisect_left(prices, order.price_ticks)
                if idx < len(prices) and prices[idx] == order.price_ticks:
                    prices.pop(idx)

        self._step_cancels += 1
        if self.current_step - order.timestamp <= self.short_lived_cancel_window:
            self._step_short_lived_cancels += 1
            self._step_short_lived_cancel_qty += order.remaining_qty
        return True

    def cancel_all(self, agent_id: str, side: Side | None = None) -> int:
        """Cancel all resting orders belonging to `agent_id` (optionally filtered by side)."""
        order_ids = list(self._agent_orders.get(agent_id, ()))
        cancelled = 0
        for oid in order_ids:
            order = self._orders.get(oid)
            if order is not None and (side is None or order.side is side):
                if self.cancel_order(oid):
                    cancelled += 1
        return cancelled

    def get_agent_orders(self, agent_id: str) -> list[Order]:
        return [
            self._orders[oid]
            for oid in self._agent_orders.get(agent_id, ())
            if oid in self._orders
        ]

    def snapshot(self, depth: int = 5) -> BookSnapshot:
        """Create an immutable L2 market snapshot up to `depth` levels per side."""
        bids: list[BookLevel] = []
        for px in reversed(self._bid_prices[-depth:]):
            q = self._bids[px]
            bids.append(
                BookLevel(
                    price_ticks=px,
                    total_qty=sum(o.remaining_qty for o in q),
                    order_count=len(q),
                )
            )

        asks: list[BookLevel] = []
        for px in self._ask_prices[:depth]:
            q = self._asks[px]
            asks.append(
                BookLevel(
                    price_ticks=px,
                    total_qty=sum(o.remaining_qty for o in q),
                    order_count=len(q),
                )
            )

        return BookSnapshot(
            timestamp=self.current_step,
            tick_size=self.tick_size,
            best_bid_ticks=self.best_bid_ticks,
            best_ask_ticks=self.best_ask_ticks,
            bids=tuple(bids),
            asks=tuple(asks),
            last_trade_ticks=self._last_trade_ticks,
            last_trade_qty=self._last_trade_qty,
            recent_fills=tuple(self._step_fills),
            recent_cancels=self._step_cancels,
            recent_short_lived_cancels=self._step_short_lived_cancels,
            recent_short_lived_cancel_qty=self._step_short_lived_cancel_qty,
        )

    def _add_resting(self, order: Order) -> None:
        if order.side is Side.BUY:
            book = self._bids
            prices = self._bid_prices
            self.accounts[order.agent_id].open_bid_qty += order.remaining_qty
        else:
            book = self._asks
            prices = self._ask_prices
            self.accounts[order.agent_id].open_ask_qty += order.remaining_qty

        level = book.get(order.price_ticks)
        if level is None:
            level = deque()
            book[order.price_ticks] = level
            insort(prices, order.price_ticks)
        level.append(order)
        self._orders[order.order_id] = order
        self._agent_orders[order.agent_id].add(order.order_id)

    def _match(self, taker: Order) -> list[Fill]:
        fills: list[Fill] = []
        is_buy = taker.side is Side.BUY
        opp_book = self._asks if is_buy else self._bids
        opp_prices = self._ask_prices if is_buy else self._bid_prices

        while taker.remaining_qty > 0 and opp_prices:
            best_px = opp_prices[0] if is_buy else opp_prices[-1]
            if taker.order_type is not OrderType.MARKET:
                if is_buy and taker.price_ticks < best_px:
                    break
                if not is_buy and taker.price_ticks > best_px:
                    break

            level = opp_book[best_px]
            while taker.remaining_qty > 0 and level:
                maker = level[0]
                if maker.agent_id == taker.agent_id:
                    # Cancel-Resting Self-Trade Prevention (STP)
                    level.popleft()
                    self._orders.pop(maker.order_id, None)
                    self._agent_orders[maker.agent_id].discard(maker.order_id)
                    maker_acct = self.accounts[maker.agent_id]
                    if maker.side is Side.BUY:
                        maker_acct.open_bid_qty -= maker.remaining_qty
                    else:
                        maker_acct.open_ask_qty -= maker.remaining_qty
                    self.stp_count += 1
                    continue

                exec_qty = min(taker.remaining_qty, maker.remaining_qty)
                exec_price = best_px * self.tick_size
                notional = exec_qty * exec_price
                maker_fee = notional * self.fee_schedule.maker_rate
                taker_fee = notional * self.fee_schedule.taker_rate

                taker.remaining_qty -= exec_qty
                maker.remaining_qty -= exec_qty

                maker_acct = self.accounts[maker.agent_id]
                taker_acct = self.accounts[taker.agent_id]
                if maker.side is Side.BUY:
                    maker_acct.open_bid_qty -= exec_qty
                else:
                    maker_acct.open_ask_qty -= exec_qty

                maker_acct.apply_fill(maker.side, exec_qty, exec_price, maker_fee, is_maker=True)
                taker_acct.apply_fill(taker.side, exec_qty, exec_price, taker_fee, is_maker=False)

                fill = Fill(
                    fill_id=self._next_fill_id,
                    timestamp=self.current_step,
                    maker_order_id=maker.order_id,
                    taker_order_id=taker.order_id,
                    maker_id=maker.agent_id,
                    taker_id=taker.agent_id,
                    taker_side=taker.side,
                    price_ticks=best_px,
                    qty=exec_qty,
                    maker_fee=maker_fee,
                    taker_fee=taker_fee,
                )
                self._next_fill_id += 1
                self._last_trade_ticks = best_px
                self._last_trade_qty = exec_qty
                fills.append(fill)
                self._step_fills.append(fill)
                self.all_fills.append(fill)

                if maker.remaining_qty == 0:
                    level.popleft()
                    self._orders.pop(maker.order_id, None)
                    self._agent_orders[maker.agent_id].discard(maker.order_id)

            if not level:
                del opp_book[best_px]
                if is_buy:
                    opp_prices.pop(0)
                else:
                    opp_prices.pop()

        return fills
