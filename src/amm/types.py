"""Core domain types using integer-tick price representation for exact matching."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum


class Side(IntEnum):
    """Order side encoded as +1 (BUY) or -1 (SELL) for signed arithmetic."""

    BUY = 1
    SELL = -1

    @property
    def opposite(self) -> Side:
        return Side.SELL if self is Side.BUY else Side.BUY


class OrderType(str, Enum):
    """Supported order execution semantics."""

    LIMIT = "LIMIT"
    IOC = "IOC"
    MARKET = "MARKET"


@dataclass(slots=True)
class Order:
    """Single limit or aggressive order tracked by the matching engine."""

    order_id: int
    agent_id: str
    side: Side
    price_ticks: int
    qty: int
    remaining_qty: int
    timestamp: int
    order_type: OrderType = OrderType.LIMIT


@dataclass(frozen=True, slots=True)
class Fill:
    """Immutable trade execution record emitted by the LimitOrderBook."""

    fill_id: int
    timestamp: int
    maker_order_id: int
    taker_order_id: int
    maker_id: str
    taker_id: str
    taker_side: Side
    price_ticks: int
    qty: int
    maker_fee: float
    taker_fee: float


@dataclass(frozen=True, slots=True)
class BookLevel:
    """Aggregated L2 price level snapshot."""

    price_ticks: int
    total_qty: int
    order_count: int


@dataclass(frozen=True, slots=True)
class BookSnapshot:
    """Immutable market data snapshot exposed to trading agents at each step."""

    timestamp: int
    tick_size: float
    best_bid_ticks: int | None
    best_ask_ticks: int | None
    bids: tuple[BookLevel, ...]
    asks: tuple[BookLevel, ...]
    last_trade_ticks: int | None
    last_trade_qty: int
    recent_fills: tuple[Fill, ...]
    recent_cancels: int
    recent_short_lived_cancels: int
    recent_short_lived_cancel_qty: int = 0

    @property
    def mid_ticks(self) -> float | None:
        if self.best_bid_ticks is not None and self.best_ask_ticks is not None:
            return 0.5 * (self.best_bid_ticks + self.best_ask_ticks)
        return float(self.last_trade_ticks) if self.last_trade_ticks is not None else None

    @property
    def mid_price(self) -> float | None:
        mt = self.mid_ticks
        return mt * self.tick_size if mt is not None else None

    @property
    def spread_ticks(self) -> int | None:
        if self.best_bid_ticks is not None and self.best_ask_ticks is not None:
            return self.best_ask_ticks - self.best_bid_ticks
        return None


@dataclass(frozen=True, slots=True)
class QuoteIntent:
    """Two-sided quoting intention produced by a market maker before risk checks."""

    bid_price_ticks: int | None
    bid_qty: int
    ask_price_ticks: int | None
    ask_qty: int
    reason: str = "normal"


@dataclass(slots=True)
class AgentAccount:
    """Exact cash, inventory, fee, and mark-to-market equity ledger for an agent."""

    agent_id: str
    cash: float = 0.0
    inventory: int = 0
    open_bid_qty: int = 0
    open_ask_qty: int = 0
    maker_volume: int = 0
    taker_volume: int = 0
    total_fees: float = 0.0
    fill_count: int = 0
    peak_equity: float = 0.0
    halted: bool = False
    halt_until_step: int = -1

    def equity(self, mark_price: float) -> float:
        """Exact mark-to-market liquidation value at mark_price."""
        return self.cash + self.inventory * mark_price

    def apply_fill(self, side: Side, qty: int, price: float, fee: float, is_maker: bool) -> None:
        """Update cash, inventory, fees, and volume conservation counters on execution."""
        notional = qty * price
        if side is Side.BUY:
            self.cash -= notional + fee
            self.inventory += qty
        else:
            self.cash += notional - fee
            self.inventory -= qty
        self.total_fees += fee
        self.fill_count += 1
        if is_maker:
            self.maker_volume += qty
        else:
            self.taker_volume += qty
