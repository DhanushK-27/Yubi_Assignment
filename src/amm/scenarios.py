"""Dynamic regime generators, adversarial stress scenarios, and H2H tournament runner."""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from amm.agents.adversaries import (
    AmbientLiquidityProvider,
    CorrelatedPredatorTrader,
    InformedToxicTrader,
    LatencyArbSniper,
    NoiseFlowTrader,
    SpooferStufferTrader,
)
from amm.agents.base import FlowTraderAgent, MarketMakerAgent
from amm.agents.baselines import (
    AggressiveTightenerMM,
    NaiveSymmetricMM,
    VanillaAvellanedaStoikovMM,
)
from amm.agents.sentinel import SentinelConfig, SentinelMM
from amm.lob import FeeSchedule, LimitOrderBook
from amm.metrics import AgentMetrics, compute_agent_metrics
from amm.types import OrderType, QuoteIntent, Side


@dataclass(frozen=True, slots=True)
class ScenarioConfig:
    """Out-of-sample simulation configuration."""

    name: str
    description: str
    steps: int = 3000
    tick_size: float = 0.01
    initial_fundamental_ticks: float = 10_000.0
    sigma_ticks_per_step: float = 0.85
    jump_prob: float = 0.004
    jump_std_ticks: float = 7.0
    flash_crash_step: int | None = None
    flash_crash_ticks: float = -450.0
    mm_latency_steps: int = 0
    noise_prob: float = 0.78
    noise_mean_qty: float = 5.0
    informed_prob: float = 0.25
    sniper_sweep_qty: int = 10
    enable_sniper: bool = False
    enable_spoofer: bool = False
    enable_predator: bool = False


@dataclass(slots=True)
class SimulationResult:
    """Complete simulation telemetry, per-agent metrics, and invariants summary."""

    scenario: str
    seed: int
    metrics: dict[str, AgentMetrics]
    equity_curves: dict[str, list[float]]
    inventory_curves: dict[str, list[int]]
    fundamental_series: list[float]
    total_fills: int
    stp_prevented: int
    accounting_error: float


class MarketSimulator:
    """
    Deterministic multi-agent LOB simulator supporting single-MM stress tests
    and multi-MM head-to-head competitive tournaments.
    """

    def __init__(
        self,
        scenario: ScenarioConfig,
        market_makers: list[MarketMakerAgent],
        seed: int = 42,
        fee_schedule: FeeSchedule | None = None,
    ) -> None:
        self.scenario = scenario
        self.market_makers = market_makers
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.lob = LimitOrderBook(tick_size=scenario.tick_size, fee_schedule=fee_schedule)
        self.adversaries = self._build_adversaries()

        for mm in self.market_makers:
            self.lob.ensure_account(mm.agent_id)
        for adv in self.adversaries:
            self.lob.ensure_account(adv.agent_id)

    def _build_adversaries(self) -> list[FlowTraderAgent]:
        agents: list[FlowTraderAgent] = [
            AmbientLiquidityProvider(),
            NoiseFlowTrader(arrival_prob=self.scenario.noise_prob, mean_qty=self.scenario.noise_mean_qty),
        ]
        if self.scenario.informed_prob > 0.0:
            agents.append(InformedToxicTrader(aggression_prob=self.scenario.informed_prob))
        if self.scenario.enable_sniper:
            agents.append(LatencyArbSniper(sweep_qty=self.scenario.sniper_sweep_qty))
        if self.scenario.enable_spoofer:
            agents.append(SpooferStufferTrader())
        if self.scenario.enable_predator:
            agents.append(CorrelatedPredatorTrader())
        return agents

    def run(self) -> SimulationResult:
        cfg = self.scenario
        fundamental = float(cfg.initial_fundamental_ticks)
        fundamental_series: list[float] = []

        equity_curves: dict[str, list[float]] = {mm.agent_id: [] for mm in self.market_makers}
        inventory_curves: dict[str, list[int]] = {mm.agent_id: [] for mm in self.market_makers}
        latencies_ns: dict[str, list[int]] = {mm.agent_id: [] for mm in self.market_makers}
        violations: dict[str, int] = {mm.agent_id: 0 for mm in self.market_makers}
        quote_queues: dict[str, deque[tuple[int, QuoteIntent]]] = {
            mm.agent_id: deque() for mm in self.market_makers
        }

        # Seed initial ambient book at step 0
        self.lob.begin_step(0)
        self.adversaries[0].act(0, self.lob, fundamental, self.rng)

        for step in range(1, cfg.steps + 1):
            self.lob.begin_step(step)

            # 1. Latent fundamental evolution (diffusion + jumps + optional flash crash)
            shock = float(self.rng.normal(0.0, cfg.sigma_ticks_per_step))
            if self.rng.random() < cfg.jump_prob:
                shock += float(self.rng.normal(0.0, cfg.jump_std_ticks))
            if cfg.flash_crash_step is not None:
                if step == cfg.flash_crash_step:
                    shock += cfg.flash_crash_ticks
                elif cfg.flash_crash_step < step <= cfg.flash_crash_step + 40:
                    # Partial post-shock recovery drift
                    shock += (-0.35 * cfg.flash_crash_ticks) / 40.0

            fundamental = max(50.0, fundamental + shock)
            fundamental_series.append(fundamental)

            # 2. Deliver matured quotes from latency pipeline to the LOB
            for mm in self.market_makers:
                max_inv = self._get_max_inv(mm)
                q_pipe = quote_queues[mm.agent_id]
                while q_pipe and q_pipe[0][0] <= step:
                    _, intent = q_pipe.popleft()
                    self._apply_quote_with_hysteresis(mm.agent_id, intent, max_inv)

            # 3. MMs observe current book snapshot & generate new quote intents
            snap = self.lob.snapshot(depth=5)
            for mm in self.market_makers:
                max_inv = self._get_max_inv(mm)
                acct = self.lob.accounts[mm.agent_id]
                t0 = time.perf_counter_ns()
                intent = mm.quote(snap, acct)
                t1 = time.perf_counter_ns()
                latencies_ns[mm.agent_id].append(t1 - t0)

                # Verify hard quoting invariants at runtime
                if self._check_quote_violation(intent, acct, max_inv):
                    violations[mm.agent_id] += 1

                if cfg.mm_latency_steps == 0:
                    self._apply_quote_with_hysteresis(mm.agent_id, intent, max_inv)
                else:
                    quote_queues[mm.agent_id].append((step + cfg.mm_latency_steps, intent))

            # 4. Adversarial & ambient traders interact with resting quotes
            for adv in self.adversaries:
                adv.act(step, self.lob, fundamental, self.rng)

            # 5. Record mark-to-market equity, inventory, and accounting invariants
            mark_price = fundamental * cfg.tick_size
            for mm in self.market_makers:
                acct = self.lob.accounts[mm.agent_id]
                equity_curves[mm.agent_id].append(acct.equity(mark_price))
                inventory_curves[mm.agent_id].append(acct.inventory)
                if self.lob.best_bid_ticks is not None and self.lob.best_ask_ticks is not None:
                    if self.lob.best_bid_ticks >= self.lob.best_ask_ticks:
                        violations[mm.agent_id] += 1

        # Verify global zero-sum cash & inventory conservation across all agents (excluding fees)
        total_inv = sum(acct.inventory for acct in self.lob.accounts.values())
        total_cash_plus_fees = sum(acct.cash + acct.total_fees for acct in self.lob.accounts.values())
        accounting_error = abs(float(total_inv)) + abs(float(total_cash_plus_fees))

        # Check zero self-trades
        stp_breach = sum(1 for f in self.lob.all_fills if f.maker_id == f.taker_id)
        if stp_breach > 0:
            for k in violations:
                violations[k] += stp_breach

        metrics: dict[str, AgentMetrics] = {}
        for mm in self.market_makers:
            acct = self.lob.accounts[mm.agent_id]
            metrics[mm.agent_id] = compute_agent_metrics(
                agent_id=mm.agent_id,
                scenario=cfg.name,
                equity_curve=equity_curves[mm.agent_id],
                inventory_curve=inventory_curves[mm.agent_id],
                latencies_ns=latencies_ns[mm.agent_id],
                all_fills=self.lob.all_fills,
                fundamental_series=fundamental_series,
                maker_volume=acct.maker_volume,
                taker_volume=acct.taker_volume,
                fill_count=acct.fill_count,
                invariant_violations=violations[mm.agent_id],
            )

        return SimulationResult(
            scenario=cfg.name,
            seed=self.seed,
            metrics=metrics,
            equity_curves=equity_curves,
            inventory_curves=inventory_curves,
            fundamental_series=fundamental_series,
            total_fills=len(self.lob.all_fills),
            stp_prevented=self.lob.stp_count,
            accounting_error=accounting_error,
        )

    @staticmethod
    def _get_max_inv(mm: MarketMakerAgent) -> int:
        rg = getattr(mm, "risk_guard", None)
        if rg is not None and hasattr(rg, "limits"):
            return int(rg.limits.max_inventory)
        return 100

    def _apply_quote_with_hysteresis(self, agent_id: str, intent: QuoteIntent, max_inv: int) -> None:
        """Update resting quotes per side with churn hysteresis to preserve FIFO queue priority."""
        existing = self.lob.get_agent_orders(agent_id)
        cur_bids = [o for o in existing if o.side is Side.BUY]
        cur_asks = [o for o in existing if o.side is Side.SELL]

        # Reconcile BID side
        self._reconcile_side(agent_id, Side.BUY, cur_bids, intent.bid_price_ticks, intent.bid_qty, max_inv)
        # Reconcile ASK side
        self._reconcile_side(agent_id, Side.SELL, cur_asks, intent.ask_price_ticks, intent.ask_qty, max_inv)

    def _reconcile_side(
        self,
        agent_id: str,
        side: Side,
        resting: list,
        target_px: int | None,
        target_qty: int,
        max_inv: int,
    ) -> None:
        acct = self.lob.accounts[agent_id]
        room = max(0, max_inv - acct.inventory) if side is Side.BUY else max(0, max_inv + acct.inventory)
        safe_qty = min(target_qty, room)

        if target_px is None or safe_qty <= 0:
            if resting:
                self.lob.cancel_all(agent_id, side=side)
            return

        if len(resting) == 1:
            cur = resting[0]
            px_diff = abs(cur.price_ticks - target_px)
            qty_ratio = abs(cur.remaining_qty - safe_qty) / max(1, safe_qty)
            if px_diff == 0 and qty_ratio <= 0.25:
                return  # Keep resting order to preserve FIFO queue priority

        if resting:
            self.lob.cancel_all(agent_id, side=side)

        self.lob.submit_order(agent_id, side, safe_qty, target_px, OrderType.LIMIT)

    @staticmethod
    def _check_quote_violation(intent: QuoteIntent, acct, max_inv: int) -> bool:
        if intent.bid_price_ticks is not None and intent.bid_price_ticks <= 0:
            return True
        if intent.ask_price_ticks is not None and intent.ask_price_ticks <= 0:
            return True
        if intent.bid_price_ticks is not None and intent.ask_price_ticks is not None:
            if intent.bid_price_ticks >= intent.ask_price_ticks:
                return True
        if acct.inventory + acct.open_bid_qty + intent.bid_qty > max_inv:
            return True
        if acct.inventory - acct.open_ask_qty - intent.ask_qty < -max_inv:
            return True
        return False


def default_scenarios(steps: int = 3000) -> list[ScenarioConfig]:
    """Return the canonical suite of 5 isolated stress regimes + 1 H2H tournament."""
    return [
        ScenarioConfig(
            name="normal_regime",
            description="Balanced retail noise flow with moderate informed traders",
            steps=steps,
            noise_prob=0.80,
            informed_prob=0.18,
            enable_sniper=False,
            enable_spoofer=False,
        ),
        ScenarioConfig(
            name="toxic_informed_surge",
            description="High informed toxic flow (adverse selection) + correlated alpha bursts",
            steps=steps,
            sigma_ticks_per_step=1.15,
            jump_prob=0.012,
            jump_std_ticks=9.0,
            noise_prob=0.65,
            informed_prob=0.72,
            enable_sniper=True,
            enable_predator=True,
        ),
        ScenarioConfig(
            name="spoofing_manipulation",
            description="Heavy L1 spoofing walls + short-lived cancel stuffing + informed flow",
            steps=steps,
            noise_prob=0.75,
            informed_prob=0.35,
            enable_spoofer=True,
        ),
        ScenarioConfig(
            name="flash_crash_shock",
            description="Sudden -450 tick flash crash with elevated vol & partial recovery",
            steps=steps,
            sigma_ticks_per_step=1.05,
            flash_crash_step=max(100, steps // 2),
            flash_crash_ticks=-450.0,
            noise_prob=0.70,
            informed_prob=0.55,
            enable_sniper=True,
        ),
        ScenarioConfig(
            name="latency_sniping",
            description="MMs suffer 2-step wire delay against zero-latency arbitrage snipers",
            steps=steps,
            sigma_ticks_per_step=1.1,
            jump_prob=0.01,
            mm_latency_steps=2,
            noise_prob=0.72,
            informed_prob=0.50,
            enable_sniper=True,
        ),
    ]


def build_agent_roster(initial_ticks: float = 10_000.0) -> list[MarketMakerAgent]:
    """Instantiate SentinelMM alongside all baseline & competing MM agents."""
    return [
        SentinelMM(agent_id="SentinelMM", config=SentinelConfig(initial_fair_ticks=initial_ticks)),
        VanillaAvellanedaStoikovMM(agent_id="VanillaAS"),
        AggressiveTightenerMM(agent_id="TightenerMM"),
        NaiveSymmetricMM(agent_id="NaiveMM"),
    ]


def run_benchmark_suite(steps: int = 3000, seeds: list[int] | None = None) -> list[SimulationResult]:
    """Run all isolated stress regimes (comparing each MM individually) + H2H tournament."""
    seed_list = seeds or [101, 202, 303, 404, 505]
    results: list[SimulationResult] = []

    for cfg in default_scenarios(steps=steps):
        for s in seed_list:
            # Run each MM in identical isolated conditions for clean attribution
            merged_metrics: dict[str, AgentMetrics] = {}
            merged_eq: dict[str, list[float]] = {}
            merged_inv: dict[str, list[int]] = {}
            last_res: SimulationResult | None = None

            factories: list[Callable[[], MarketMakerAgent]] = [
                lambda: SentinelMM("SentinelMM", SentinelConfig(initial_fair_ticks=cfg.initial_fundamental_ticks)),
                lambda: VanillaAvellanedaStoikovMM("VanillaAS"),
                lambda: AggressiveTightenerMM("TightenerMM"),
                lambda: NaiveSymmetricMM("NaiveMM"),
            ]
            for make_mm in factories:
                mm = make_mm()
                res = MarketSimulator(cfg, [mm], seed=s).run()
                merged_metrics[mm.agent_id] = res.metrics[mm.agent_id]
                merged_eq[mm.agent_id] = res.equity_curves[mm.agent_id]
                merged_inv[mm.agent_id] = res.inventory_curves[mm.agent_id]
                last_res = res

            assert last_res is not None
            results.append(
                SimulationResult(
                    scenario=cfg.name,
                    seed=s,
                    metrics=merged_metrics,
                    equity_curves=merged_eq,
                    inventory_curves=merged_inv,
                    fundamental_series=last_res.fundamental_series,
                    total_fills=last_res.total_fills,
                    stp_prevented=last_res.stp_prevented,
                    accounting_error=last_res.accounting_error,
                )
            )

    # Head-to-head multi-MM live tournament (Bonus Track simulation)
    h2h_cfg = ScenarioConfig(
        name="h2h_tournament",
        description="Live head-to-head multi-MM tournament under mixed toxic/spoof/sniper flow",
        steps=steps,
        sigma_ticks_per_step=1.05,
        jump_prob=0.008,
        jump_std_ticks=7.5,
        mm_latency_steps=1,
        noise_prob=0.92,
        noise_mean_qty=9.0,
        informed_prob=0.38,
        sniper_sweep_qty=8,
        enable_sniper=True,
        enable_spoofer=True,
        enable_predator=True,
    )
    for s in seed_list:
        roster = build_agent_roster(initial_ticks=h2h_cfg.initial_fundamental_ticks)
        results.append(MarketSimulator(h2h_cfg, roster, seed=s).run())

    return results
