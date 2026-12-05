"""Online statistical estimators for spoof-resistant fair value, volatility, and toxicity."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from amm.types import BookSnapshot, Fill, Side


@dataclass(frozen=True, slots=True)
class FairValueEstimate:
    """Filtered fair value and microstructure uncertainty metrics in ticks."""

    fair_ticks: float
    raw_mid_ticks: float
    sigma_ticks: float
    jump_zscore: float
    spoof_score: float
    obi: float


@dataclass(frozen=True, slots=True)
class ToxicityMetrics:
    """Real-time adverse selection, order-flow toxicity, and fill-intensity state."""

    vpin: float
    ofi_ewma: float
    bid_adverse_ticks: float
    ask_adverse_ticks: float
    toxicity_score: float
    kappa: float


class FairValueEngine:
    """
    Spoof-resistant Kalman-like fair value & bipower-like volatility estimator.

    Resists L1 book manipulation by:
    1. Damping per-level depth (`sqrt` weighting across top K levels) so oversized
       spoof orders cannot linearly hijack the micro-price.
    2. Computing a short-lived cancel stuffing score (`spoof_score`); when spoof
       activity spikes, measurement trust shifts from L1 imbalance toward filtered
       state and verified trade prints.
    3. Estimating both continuous EWMA volatility and jump z-scores.
    """

    def __init__(
        self,
        initial_ticks: float = 10_000.0,
        vol_alpha: float = 0.08,
        base_kf_alpha: float = 0.92,
        depth_levels: int = 3,
    ) -> None:
        self.filtered_ticks: float = float(initial_ticks)
        self.prev_filtered_ticks: float = float(initial_ticks)
        self.ewma_var: float = 1.5
        self.ewma_abs_ret: float = 0.8
        self.ewma_l1_depth: float = 20.0
        self.vol_alpha = vol_alpha
        self.base_kf_alpha = base_kf_alpha
        self.depth_levels = depth_levels
        self._initialized = False

    def update(self, snapshot: BookSnapshot) -> FairValueEstimate:
        raw_mid_opt = snapshot.mid_ticks
        has_market_obs = raw_mid_opt is not None and math.isfinite(raw_mid_opt) and raw_mid_opt > 0.0
        raw_mid = float(raw_mid_opt) if has_market_obs else self.filtered_ticks

        # Compute spoof score from oversized short-lived cancel volume & L1 depth spikes
        l1_bid_qty = snapshot.bids[0].total_qty if snapshot.bids else 0
        l1_ask_qty = snapshot.asks[0].total_qty if snapshot.asks else 0
        l1_total = max(1.0, float(l1_bid_qty + l1_ask_qty))
        self.ewma_l1_depth = 0.92 * self.ewma_l1_depth + 0.08 * min(l1_total, 2.5 * self.ewma_l1_depth)

        cancel_qty_ratio = snapshot.recent_short_lived_cancel_qty / max(20.0, 1.5 * self.ewma_l1_depth)
        cancel_pressure = max(0.0, cancel_qty_ratio - 0.65)
        depth_anomaly = max(0.0, (l1_total / max(15.0, self.ewma_l1_depth)) - 2.2)
        spoof_score = min(1.0, 0.55 * min(1.0, cancel_pressure) + 0.45 * min(1.0, 0.4 * depth_anomaly))

        # Multi-level square-root damped OBI micro-price
        obi, micro_ticks = self._compute_damped_microprice(snapshot, raw_mid, spoof_score)

        # Blend verified trade prints gently if book is wide or spoofed
        obs_ticks = micro_ticks
        if snapshot.last_trade_ticks is not None and snapshot.last_trade_qty > 0:
            trade_weight = 0.10 + 0.25 * spoof_score
            obs_ticks = (1.0 - trade_weight) * micro_ticks + trade_weight * float(snapshot.last_trade_ticks)

        if not has_market_obs:
            return FairValueEstimate(
                fair_ticks=self.filtered_ticks,
                raw_mid_ticks=self.filtered_ticks,
                sigma_ticks=max(0.35, math.sqrt(self.ewma_var)),
                jump_zscore=0.0,
                spoof_score=spoof_score,
                obi=obi,
            )

        if not self._initialized:
            self.filtered_ticks = obs_ticks
            self.prev_filtered_ticks = obs_ticks
            self._initialized = True
        else:
            self.prev_filtered_ticks = self.filtered_ticks
            # High tracking speed (0.92) in normal markets to avoid stale-quote lag;
            # drop gain sharply only when spoof_score indicates book manipulation.
            kf_alpha = max(0.20, self.base_kf_alpha * (1.0 - 0.72 * spoof_score))
            self.filtered_ticks = kf_alpha * obs_ticks + (1.0 - kf_alpha) * self.filtered_ticks

        ret = self.filtered_ticks - self.prev_filtered_ticks
        prev_sigma = max(0.35, math.sqrt(self.ewma_var))
        jump_zscore = ret / prev_sigma

        # Robust volatility update (winsorize extreme single-tick outliers in slow var, track jump separately)
        capped_ret = max(-4.0 * prev_sigma, min(4.0 * prev_sigma, ret))
        self.ewma_var = (1.0 - self.vol_alpha) * self.ewma_var + self.vol_alpha * (capped_ret * capped_ret)
        self.ewma_abs_ret = (1.0 - self.vol_alpha) * self.ewma_abs_ret + self.vol_alpha * abs(ret)

        sigma_ticks = max(0.35, math.sqrt(self.ewma_var))
        return FairValueEstimate(
            fair_ticks=self.filtered_ticks,
            raw_mid_ticks=raw_mid,
            sigma_ticks=sigma_ticks,
            jump_zscore=jump_zscore,
            spoof_score=spoof_score,
            obi=obi,
        )

    def _compute_damped_microprice(
        self,
        snapshot: BookSnapshot,
        raw_mid: float,
        spoof_score: float,
    ) -> tuple[float, float]:
        if not snapshot.bids or not snapshot.asks:
            return 0.0, raw_mid

        bid_weight_sum = 0.0
        ask_weight_sum = 0.0
        for lvl_idx in range(min(self.depth_levels, len(snapshot.bids))):
            decay = math.exp(-0.75 * lvl_idx)
            bid_weight_sum += decay * math.sqrt(max(0, snapshot.bids[lvl_idx].total_qty))
        for lvl_idx in range(min(self.depth_levels, len(snapshot.asks))):
            decay = math.exp(-0.75 * lvl_idx)
            ask_weight_sum += decay * math.sqrt(max(0, snapshot.asks[lvl_idx].total_qty))

        total_w = bid_weight_sum + ask_weight_sum
        if total_w <= 1e-9:
            return 0.0, raw_mid

        obi = (bid_weight_sum - ask_weight_sum) / total_w
        spread = float(snapshot.spread_ticks or 1)
        # Attenuate imbalance shift when spoof_score is elevated
        imbalance_trust = max(0.0, 1.0 - spoof_score)
        micro_ticks = raw_mid + 0.5 * spread * obi * imbalance_trust
        return obi, micro_ticks


class ToxicityEstimator:
    """
    Combines Volume-Synchronized VPIN, signed OFI, online fill-intensity (kappa),
    and post-trade realized markout tracking for adverse selection detection.
    """

    def __init__(
        self,
        agent_id: str,
        bucket_volume: int = 35,
        n_buckets: int = 12,
        markout_horizon: int = 5,
        ofi_alpha: float = 0.25,
    ) -> None:
        self.agent_id = agent_id
        self.bucket_volume = max(5, bucket_volume)
        self.n_buckets = max(3, n_buckets)
        self.markout_horizon = max(1, markout_horizon)
        self.ofi_alpha = ofi_alpha

        self._cur_buy_vol: int = 0
        self._cur_sell_vol: int = 0
        self._buckets: deque[tuple[int, int]] = deque(maxlen=self.n_buckets)

        self.ofi_ewma: float = 0.0
        self.bid_adverse_ewma: float = 0.0
        self.ask_adverse_ewma: float = 0.0
        self.kappa_ewma: float = 1.5
        self._step_vol_ewma: float = 4.0

        # Pending maker fills awaiting markout evaluation: (eval_step, maker_side, fill_ticks, qty)
        self._pending_markouts: deque[tuple[int, Side, int, int]] = deque()
        self.total_markout_ticks: float = 0.0
        self.evaluated_markouts: int = 0

    def update(self, snapshot: BookSnapshot, fair_ticks: float) -> ToxicityMetrics:
        step = snapshot.timestamp
        buy_vol = 0
        sell_vol = 0

        for fill in snapshot.recent_fills:
            if fill.taker_side is Side.BUY:
                buy_vol += fill.qty
            else:
                sell_vol += fill.qty

            self._accumulate_vpin_bucket(fill.taker_side, fill.qty)

            if fill.maker_id == self.agent_id:
                maker_side = fill.taker_side.opposite
                self._pending_markouts.append(
                    (step + self.markout_horizon, maker_side, fill.price_ticks, fill.qty)
                )

        # Evaluate matured markouts
        while self._pending_markouts and self._pending_markouts[0][0] <= step:
            _, maker_side, fill_px, qty = self._pending_markouts.popleft()
            signed_markout = float(maker_side.value) * (fair_ticks - float(fill_px))
            self.total_markout_ticks += signed_markout * qty
            self.evaluated_markouts += qty

            adverse_loss = max(0.0, -signed_markout)
            if maker_side is Side.BUY:
                self.bid_adverse_ewma = 0.80 * self.bid_adverse_ewma + 0.20 * adverse_loss
            else:
                self.ask_adverse_ewma = 0.80 * self.ask_adverse_ewma + 0.20 * adverse_loss

        # Decay adverse ewma gently on quiet steps so agent recovers post-regime
        if not snapshot.recent_fills:
            self.bid_adverse_ewma *= 0.96
            self.ask_adverse_ewma *= 0.96

        total_vol = buy_vol + sell_vol
        step_ofi = (buy_vol - sell_vol) / float(total_vol) if total_vol > 0 else 0.0
        self.ofi_ewma = (1.0 - self.ofi_alpha) * self.ofi_ewma + self.ofi_alpha * step_ofi

        # Online arrival intensity proxy kappa (slow smoothing so quiet ticks don't collapse kappa)
        self._step_vol_ewma = 0.95 * self._step_vol_ewma + 0.05 * float(total_vol)
        self.kappa_ewma = max(0.30, min(6.0, 0.35 * self._step_vol_ewma))

        vpin = self._compute_vpin()
        adverse_component = min(1.0, 0.25 * (self.bid_adverse_ewma + self.ask_adverse_ewma))
        ofi_component = min(1.0, abs(self.ofi_ewma))
        toxicity_score = min(1.0, 0.45 * vpin + 0.35 * adverse_component + 0.20 * ofi_component)

        return ToxicityMetrics(
            vpin=vpin,
            ofi_ewma=self.ofi_ewma,
            bid_adverse_ticks=self.bid_adverse_ewma,
            ask_adverse_ticks=self.ask_adverse_ewma,
            toxicity_score=toxicity_score,
            kappa=self.kappa_ewma,
        )

    def _accumulate_vpin_bucket(self, taker_side: Side, qty: int) -> None:
        remaining = qty
        while remaining > 0:
            cur_total = self._cur_buy_vol + self._cur_sell_vol
            space = self.bucket_volume - cur_total
            take = min(remaining, space)
            if taker_side is Side.BUY:
                self._cur_buy_vol += take
            else:
                self._cur_sell_vol += take
            remaining -= take
            if self._cur_buy_vol + self._cur_sell_vol >= self.bucket_volume:
                self._buckets.append((self._cur_buy_vol, self._cur_sell_vol))
                self._cur_buy_vol = 0
                self._cur_sell_vol = 0

    def _compute_vpin(self) -> float:
        if not self._buckets:
            cur_tot = self._cur_buy_vol + self._cur_sell_vol
            if cur_tot == 0:
                return 0.0
            return abs(self._cur_buy_vol - self._cur_sell_vol) / float(cur_tot)
        imb_sum = sum(abs(b - s) for b, s in self._buckets)
        vol_sum = sum(b + s for b, s in self._buckets)
        return imb_sum / float(vol_sum) if vol_sum > 0 else 0.0
