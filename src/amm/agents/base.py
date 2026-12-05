"""Abstract interfaces for market-making agents and opposing flow traders."""

from __future__ import annotations

from abc import ABC, abstractmethod

from amm.lob import LimitOrderBook
from amm.types import AgentAccount, BookSnapshot, QuoteIntent


class MarketMakerAgent(ABC):
    """Base interface for quoting market-making agents evaluated in the arena."""

    def __init__(self, agent_id: str) -> None:
        self.agent_id = agent_id

    @abstractmethod
    def quote(self, snapshot: BookSnapshot, account: AgentAccount) -> QuoteIntent:
        """Compute desired two-sided quote intent for the current market step."""


class FlowTraderAgent(ABC):
    """Base interface for ambient, informed, or adversarial order-flow agents."""

    def __init__(self, agent_id: str) -> None:
        self.agent_id = agent_id

    @abstractmethod
    def act(
        self,
        step: int,
        lob: LimitOrderBook,
        fundamental_ticks: float,
        rng,
    ) -> None:
        """Interact directly with the LimitOrderBook during the current step."""
