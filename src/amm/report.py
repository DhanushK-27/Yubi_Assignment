"""Terminal Rich tables, JSON export, and self-contained HTML tournament report."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from amm.metrics import AgentMetrics
from amm.scenarios import SimulationResult


def aggregate_metrics(results: list[SimulationResult]) -> dict[str, dict[str, dict[str, float]]]:
    """Aggregate mean metrics per (scenario, agent_id) across seeds."""
    grouped: dict[str, dict[str, list[AgentMetrics]]] = defaultdict(lambda: defaultdict(list))
    for res in results:
        for agent_id, m in res.metrics.items():
            grouped[res.scenario][agent_id].append(m)

    summary: dict[str, dict[str, dict[str, float]]] = {}
    for scenario, agents in grouped.items():
        summary[scenario] = {}
        for agent_id, items in agents.items():
            n = float(len(items))
            summary[scenario][agent_id] = {
                "mean_pnl": sum(x.final_pnl for x in items) / n,
                "mean_sharpe": sum(x.sharpe_ratio for x in items) / n,
                "mean_max_dd": sum(x.max_drawdown for x in items) / n,
                "mean_markout_ticks": sum(x.avg_markout_ticks for x in items) / n,
                "mean_maker_vol": sum(x.maker_volume for x in items) / n,
                "max_abs_inv": float(max(x.max_abs_inventory for x in items)),
                "p50_us": sum(x.latency_p50_us for x in items) / n,
                "p99_us": sum(x.latency_p99_us for x in items) / n,
                "violations": float(sum(x.invariant_violations for x in items)),
            }
    return summary


def print_terminal_report(results: list[SimulationResult], console: Console | None = None) -> None:
    """Render structured benchmark and tournament leaderboard tables to terminal."""
    con = console or Console()
    summary = aggregate_metrics(results)

    con.print(
        Panel.fit(
            "[bold cyan]SentinelMM — Adversarial Market-Making Evaluation & Tournament[/bold cyan]\n"
            "Metrics averaged across out-of-sample seeds | Zero-allocation integer-tick LOB",
            border_style="cyan",
        )
    )

    for scenario, agents in summary.items():
        table = Table(title=f"Scenario: {scenario}", show_header=True, header_style="bold magenta")
        table.add_column("Agent", style="bold")
        table.add_column("Mean PnL ($)", justify="right")
        table.add_column("Sharpe", justify="right")
        table.add_column("Max DD ($)", justify="right")
        table.add_column("Markout (ticks)", justify="right")
        table.add_column("Maker Vol", justify="right")
        table.add_column("Max |Inv|", justify="right")
        table.add_column("p99 Lat (µs)", justify="right")
        table.add_column("Violations", justify="right")

        ranked = sorted(agents.items(), key=lambda kv: kv[1]["mean_pnl"], reverse=True)
        for agent_id, stats in ranked:
            style = "green" if agent_id == "SentinelMM" else ""
            viol = int(stats["violations"])
            viol_str = f"[green]0[/green]" if viol == 0 else f"[red]{viol}[/red]"
            table.add_row(
                f"[{style}]{agent_id}[/{style}]" if style else agent_id,
                f"{stats['mean_pnl']:+.2f}",
                f"{stats['mean_sharpe']:+.2f}",
                f"{stats['mean_max_dd']:.2f}",
                f"{stats['mean_markout_ticks']:+.3f}",
                f"{stats['mean_maker_vol']:.0f}",
                f"{stats['max_abs_inv']:.0f}",
                f"{stats['p99_us']:.1f}",
                viol_str,
            )
        con.print(table)


def export_reports(results: list[SimulationResult], output_dir: Path) -> tuple[Path, Path]:
    """Write JSON telemetry summary and self-contained interactive HTML report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = aggregate_metrics(results)

    json_path = output_dir / "metrics_summary.json"
    steps = sorted({len(r.fundamental_series) for r in results})
    seeds = sorted({r.seed for r in results})
    payload = {
        "benchmark": {
            "steps_per_run": steps[0] if len(steps) == 1 else steps,
            "seeds": seeds,
            "scenarios": sorted({r.scenario for r in results}),
            "agents": sorted({aid for r in results for aid in r.metrics}),
        },
        "aggregated": summary,
        "runs": [
            {
                "scenario": r.scenario,
                "seed": r.seed,
                "total_fills": r.total_fills,
                "stp_prevented": r.stp_prevented,
                "accounting_error": r.accounting_error,
                "metrics": {aid: asdict(m) for aid, m in r.metrics.items()},
            }
            for r in results
        ],
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    html_path = output_dir / "tournament_report.html"
    html_path.write_text(_build_html_report(results, summary), encoding="utf-8")
    return json_path, html_path


def _svg_equity_chart(equity_curves: dict[str, list[float]], title: str) -> str:
    """Render lightweight inline SVG equity curves with zero external JS dependencies."""
    w, h, pad = 760, 240, 36
    palette = {
        "SentinelMM": "#22c55e",
        "VanillaAS": "#3b82f6",
        "TightenerMM": "#f59e0b",
        "NaiveMM": "#ef4444",
    }
    all_vals = [v for curve in equity_curves.values() for v in curve] or [0.0]
    y_min = min(all_vals)
    y_max = max(all_vals)
    if abs(y_max - y_min) < 1e-6:
        y_max = y_min + 1.0

    lines = [
        f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="{title}">',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#0f172a" rx="8"/>',
    ]
    # Zero line if within bounds
    if y_min <= 0.0 <= y_max:
        zy = pad + (y_max - 0.0) / (y_max - y_min) * (h - 2 * pad)
        lines.append(f'<line x1="{pad}" y1="{zy:.1f}" x2="{w-pad}" y2="{zy:.1f}" stroke="#334155" stroke-dasharray="4 4"/>')

    for aid, curve in equity_curves.items():
        if not curve:
            continue
        step_stride = max(1, len(curve) // 180)
        pts = []
        n = len(curve)
        for idx in range(0, n, step_stride):
            x = pad + (idx / max(1, n - 1)) * (w - 2 * pad)
            y = pad + (y_max - curve[idx]) / (y_max - y_min) * (h - 2 * pad)
            pts.append(f"{x:.1f},{y:.1f}")
        color = palette.get(aid, "#94a3b8")
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{" ".join(pts)}"/>')

    lines.append(f'<text x="{pad}" y="20" fill="#e2e8f0" font-size="13" font-family="sans-serif">{title} (min={y_min:.1f}, max={y_max:.1f})</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def _build_html_report(results: list[SimulationResult], summary: dict) -> str:
    h2h_runs = [r for r in results if r.scenario == "h2h_tournament"]
    steps = sorted({len(r.fundamental_series) for r in results})
    seeds = sorted({r.seed for r in results})
    benchmark_line = (
        f"Canonical benchmark: {steps[0]} steps/run; seeds {', '.join(map(str, seeds))}"
        if len(steps) == 1
        else f"Benchmark: steps {steps}; seeds {', '.join(map(str, seeds))}"
    )
    chart_html = ""
    if h2h_runs:
        chart_html = _svg_equity_chart(h2h_runs[0].equity_curves, f"H2H Tournament Equity Curve (Seed {h2h_runs[0].seed})")

    sections = []
    for scenario, agents in summary.items():
        rows = []
        for aid, st in sorted(agents.items(), key=lambda kv: kv[1]["mean_pnl"], reverse=True):
            cls = ' class="highlight"' if aid == "SentinelMM" else ""
            rows.append(
                f"<tr{cls}><td>{aid}</td><td>{st['mean_pnl']:+.2f}</td><td>{st['mean_sharpe']:+.2f}</td>"
                f"<td>{st['mean_max_dd']:.2f}</td><td>{st['mean_markout_ticks']:+.3f}</td>"
                f"<td>{st['mean_maker_vol']:.0f}</td><td>{st['max_abs_inv']:.0f}</td>"
                f"<td>{st['p99_us']:.1f} µs</td><td>{int(st['violations'])}</td></tr>"
            )
        sections.append(
            f"<h3>Scenario: {scenario}</h3>"
            "<table><thead><tr><th>Agent</th><th>Mean PnL</th><th>Sharpe</th><th>Max DD</th>"
            "<th>Markout (ticks)</th><th>Maker Vol</th><th>Max |Inv|</th><th>p99 Latency</th><th>Violations</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>SentinelMM — Yubi Adversarial Market-Making Report</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #020617; color: #e2e8f0; margin: 2rem auto; max-width: 960px; padding: 0 1rem; }}
  h1, h2, h3 {{ color: #38bdf8; }}
  .chart {{ width: 100%; height: auto; margin: 1rem 0 2rem; border: 1px solid #1e293b; border-radius: 8px; }}
  table {{ width: 100%; border-collapse: collapse; margin-bottom: 1.8rem; font-size: 0.92rem; }}
  th, td {{ padding: 0.55rem 0.7rem; border-bottom: 1px solid #1e293b; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; font-weight: 600; }}
  th {{ background: #0f172a; color: #94a3b8; }}
  tr.highlight {{ background: rgba(34, 197, 94, 0.12); color: #86efac; }}
  .legend {{ display: flex; gap: 1.2rem; font-size: 0.85rem; margin-bottom: 0.5rem; }}
</style>
</head>
<body>
<h1>SentinelMM — Adversarial Market-Making Evaluation</h1>
<p>Deterministic FIFO Limit Order Book | Integer-tick pricing | Hard RiskGuard Invariants</p>
<p>{benchmark_line}</p>
<div class="legend">
  <span style="color:#22c55e">● SentinelMM</span>
  <span style="color:#3b82f6">● VanillaAS</span>
  <span style="color:#f59e0b">● TightenerMM</span>
  <span style="color:#ef4444">● NaiveMM</span>
</div>
{chart_html}
{''.join(sections)}
</body>
</html>"""
