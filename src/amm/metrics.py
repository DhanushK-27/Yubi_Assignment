"""Quantitative evaluation metrics for market-making performance, adverse selection, and latency."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from amm.types import Fill, Side


@dataclass(frozen=True, slots=True)
class AgentMetrics:
    """Comprehensive performance, risk, markout, and latency scorecard for one MM."""

    agent_id: str
    scenario: str
    final_pnl: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    calmar_ratio: float
    maker_volume: int
    taker_volume: int
    fill_count: int
    final_inventory: int
    max_abs_inventory: int
    avg_markout_ticks: float
    pnl_per_1k_vol: float
    latency_p50_us: float
    latency_p95_us: float
    latency_p99_us: float
    invariant_violations: int


def compute_agent_metrics(
    agent_id: str,
    scenario: str,
    equity_curve: list[float],
    inventory_curve: list[int],
    latencies_ns: list[int],
    all_fills: list[Fill],
    fundamental_series: list[float],
    maker_volume: int,
    taker_volume: int,
    fill_count: int,
    invariant_violations: int,
    markout_horizon: int = 5,
) -> AgentMetrics:
    eq = np.asarray(equity_curve, dtype=np.float64)
    inv = np.asarray(inventory_curve, dtype=np.int64)
    final_pnl = float(eq[-1]) if eq.size > 0 else 0.0

    if eq.size > 1:
        diffs = np.diff(eq)
        mean_d = float(np.mean(diffs))
        std_d = float(np.std(diffs, ddof=1))
        downside = diffs[diffs < 0.0]
        down_std = float(np.sqrt(np.mean(downside ** 2))) if downside.size > 0 else 0.0

        scale = math.sqrt(len(diffs))
        sharpe = (mean_d / std_d) * scale if std_d > 1e-12 else 0.0
        sortino = (mean_d / down_std) * scale if down_std > 1e-12 else (sharpe if mean_d >= 0 else 0.0)

        running_peak = np.maximum.accumulate(eq)
        drawdowns = running_peak - eq
        max_dd = float(np.max(drawdowns)) if drawdowns.size > 0 else 0.0
    else:
        sharpe = 0.0
        sortino = 0.0
        max_dd = 0.0

    calmar = final_pnl / max(1e-6, max_dd) if max_dd > 1e-6 else (final_pnl if final_pnl > 0 else 0.0)
    final_inv = int(inv[-1]) if inv.size > 0 else 0
    max_abs_inv = int(np.max(np.abs(inv))) if inv.size > 0 else 0

    # Realized post-trade markout against true fundamental at t + markout_horizon
    markout_num = 0.0
    markout_den = 0
    n_steps = len(fundamental_series)
    for fill in all_fills:
        if fill.maker_id == agent_id:
            target_t = min(n_steps - 1, fill.timestamp + markout_horizon)
            maker_side = fill.taker_side.opposite
            signed = float(maker_side.value) * (fundamental_series[target_t] - float(fill.price_ticks))
            markout_num += signed * fill.qty
            markout_den += fill.qty
    avg_markout = markout_num / markout_den if markout_den > 0 else 0.0

    total_vol = maker_volume + taker_volume
    pnl_per_1k = (final_pnl / (total_vol / 1000.0)) if total_vol > 0 else 0.0

    if latencies_ns:
        lat_us = np.asarray(latencies_ns, dtype=np.float64) / 1000.0
        p50 = float(np.percentile(lat_us, 50))
        p95 = float(np.percentile(lat_us, 95))
        p99 = float(np.percentile(lat_us, 99))
    else:
        p50 = p95 = p99 = 0.0

    return AgentMetrics(
        agent_id=agent_id,
        scenario=scenario,
        final_pnl=final_pnl,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        max_drawdown=max_dd,
        calmar_ratio=calmar,
        maker_volume=maker_volume,
        taker_volume=taker_volume,
        fill_count=fill_count,
        final_inventory=final_inv,
        max_abs_inventory=max_abs_inv,
        avg_markout_ticks=avg_markout,
        pnl_per_1k_vol=pnl_per_1k,
        latency_p50_us=p50,
        latency_p95_us=p95,
        latency_p99_us=p99,
        invariant_violations=invariant_violations,
    )
