"""End-to-end adversarial generalization and head-to-head tournament tests."""

from __future__ import annotations

import unittest

from amm.agents.baselines import VanillaAvellanedaStoikovMM
from amm.agents.sentinel import SentinelConfig, SentinelMM
from amm.scenarios import MarketSimulator, ScenarioConfig, build_agent_roster


class TestAdversarialGeneralization(unittest.TestCase):
    def test_flash_crash_outperforms_vanilla_as_with_zero_violations(self) -> None:
        cfg = ScenarioConfig(
            name="flash_oos",
            description="Out-of-sample flash crash on non-default tick & price",
            steps=1200,
            tick_size=0.02,
            initial_fundamental_ticks=5000.0,
            flash_crash_step=600,
            flash_crash_ticks=-300.0,
            informed_prob=0.55,
            enable_sniper=True,
        )
        r_sent = MarketSimulator(
            cfg,
            [SentinelMM("SentinelMM", SentinelConfig(initial_fair_ticks=5000.0))],
            seed=404,
        ).run()
        r_as = MarketSimulator(cfg, [VanillaAvellanedaStoikovMM("VanillaAS")], seed=404).run()

        m_sent = r_sent.metrics["SentinelMM"]
        m_as = r_as.metrics["VanillaAS"]
        self.assertEqual(m_sent.invariant_violations, 0)
        self.assertGreater(m_sent.final_pnl, m_as.final_pnl)
        self.assertLess(m_sent.max_drawdown, m_as.max_drawdown)

    def test_latency_sniping_resilience(self) -> None:
        cfg = ScenarioConfig(
            name="lat_oos",
            description="2-step latency against zero-latency snipers",
            steps=1200,
            mm_latency_steps=2,
            informed_prob=0.50,
            enable_sniper=True,
        )
        r_sent = MarketSimulator(cfg, [SentinelMM("SentinelMM")], seed=505).run()
        r_as = MarketSimulator(cfg, [VanillaAvellanedaStoikovMM("VanillaAS")], seed=505).run()

        self.assertEqual(r_sent.metrics["SentinelMM"].invariant_violations, 0)
        self.assertGreater(r_sent.metrics["SentinelMM"].final_pnl, 0.0)
        self.assertGreater(r_sent.metrics["SentinelMM"].final_pnl, r_as.metrics["VanillaAS"].final_pnl)

    def test_h2h_tournament_beats_baselines(self) -> None:
        cfg = ScenarioConfig(
            name="h2h_oos",
            description="Multi-MM head-to-head adversarial tournament",
            steps=1200,
            mm_latency_steps=1,
            noise_prob=0.92,
            noise_mean_qty=9.0,
            informed_prob=0.38,
            sniper_sweep_qty=8,
            enable_sniper=True,
            enable_spoofer=True,
            enable_predator=True,
        )
        roster = build_agent_roster(initial_ticks=cfg.initial_fundamental_ticks)
        res = MarketSimulator(cfg, roster, seed=606).run()

        m_sent = res.metrics["SentinelMM"]
        self.assertEqual(m_sent.invariant_violations, 0)
        self.assertGreater(m_sent.final_pnl, res.metrics["TightenerMM"].final_pnl)
        self.assertGreater(m_sent.final_pnl, res.metrics["NaiveMM"].final_pnl)


if __name__ == "__main__":
    unittest.main()
