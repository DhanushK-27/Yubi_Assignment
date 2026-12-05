"""One-command CLI entrypoint for running benchmarks, H2H tournament, and telemetry export."""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console

from amm.report import export_reports, print_terminal_report
from amm.scenarios import (
    MarketSimulator,
    ScenarioConfig,
    build_agent_roster,
    run_benchmark_suite,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="sentinel-amm",
        description="SentinelMM: Adversarial Market-Making Engine & Tournament CLI",
    )
    sub = parser.add_subparsers(dest="command", required=False)

    run_p = sub.add_parser("run", help="Run full benchmark suite + H2H tournament and export reports")
    run_p.add_argument("--steps", type=int, default=3000, help="Steps per simulation run")
    run_p.add_argument("--seeds", type=int, default=5, help="Number of out-of-sample random seeds")
    run_p.add_argument("--output-dir", type=Path, default=Path("reports"), help="Output directory for reports")

    bench_p = sub.add_parser("benchmark", help="Run isolated adversarial stress benchmarks")
    bench_p.add_argument("--steps", type=int, default=3000)
    bench_p.add_argument("--seeds", type=int, default=5)

    tourn_p = sub.add_parser("tournament", help="Run head-to-head multi-MM tournament")
    tourn_p.add_argument("--steps", type=int, default=3000)
    tourn_p.add_argument("--rounds", type=int, default=3)

    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cmd = args.command or "run"
    console = Console()

    if cmd in ("run", "benchmark"):
        seeds = [101 + 101 * i for i in range(max(1, args.seeds))]
        results = run_benchmark_suite(steps=args.steps, seeds=seeds)
        print_terminal_report(results, console=console)
        if cmd == "run":
            json_path, html_path = export_reports(results, args.output_dir)
            console.print(f"\n[bold green]Reports exported:[/bold green] {json_path} | {html_path}")
        return 0

    if cmd == "tournament":
        rounds = max(1, args.rounds)
        cfg = ScenarioConfig(
            name="h2h_tournament",
            description="Head-to-head live tournament",
            steps=args.steps,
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
        results = [
            MarketSimulator(cfg, build_agent_roster(cfg.initial_fundamental_ticks), seed=1000 + i).run()
            for i in range(rounds)
        ]
        print_terminal_report(results, console=console)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
