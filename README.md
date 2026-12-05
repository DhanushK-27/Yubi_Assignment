# SentinelMM — Adversarial Market-Making Agent

Yubi Engineering Campus Challenge — Problem Statement 3: Adversarial Market-Making Agent.

SentinelMM is a deterministic market-making engine for a continuous double-auction limit order book. It combines spoof-resistant fair-value estimation, toxicity estimation, inventory-skewed Avellaneda-Stoikov quoting, and a hard pre-trade risk firewall.

## Architecture

```text
L2 book + fills + cancels
  -> FairValueEngine: multi-level OBI, EWMA volatility, Kalman filter, spoof gating
  -> ToxicityEstimator: VPIN, OFI, kappa, adverse markout
  -> SentinelMM: reservation price, asymmetric spread, lot sizing, competition response
  -> RiskGuard: finite quotes, inventory, spread, drawdown and jump limits
  -> Integer-tick FIFO LimitOrderBook: price-time priority, partial fills, STP
  -> Metrics and JSON/HTML reports
```

### Agents

- **SentinelMM**: adaptive Avellaneda-Stoikov reservation price with spoof, toxicity, inventory and competition controls.
- **VanillaAS**: symmetric Avellaneda-Stoikov baseline.
- **TightenerMM**: aggressive spread-tightening baseline.
- **NaiveMM**: symmetric naive market-making baseline.
- Adversaries: informed toxic flow, latency snipers, spoof/stuff traders, predators and ambient/noise flow.

## Limit Order Book and Risk

All prices are positive integer ticks. Matching uses crossed-price checks and FIFO queues within each price level. Partial fills update cash, inventory, fees and maker/taker volume. Resting orders from the same agent are canceled through self-trade prevention.

`RiskGuard` rejects or clamps invalid, uncrossed or non-finite quotes. It limits each order and the filled inventory plus outstanding bid/ask exposure. Signed exposure is checked as `|q + Q_bid| <= Q_max` and `|q - Q_ask| <= Q_max`, with replacement quotes counted conservatively. Drawdown and extreme jump circuit breakers halt quoting temporarily.

## Benchmark Methodology

The canonical benchmark runs 3,000 steps per run with seeds `101, 202, 303, 404, 505`. It covers normal flow, informed toxic surge, spoofing manipulation, flash crash, latency sniping and the head-to-head tournament. Isolated agents share identical seed and scenario conditions.

Mean PnL and mean metrics are averaged across seeds. Sharpe and Sortino use per-step equity differences and are not externally annualized; drawdown is running peak minus equity; markout is the maker-side signed 5-step move after each fill, volume-weighted by fill quantity. Maker volume is filled maker quantity, max inventory is the maximum absolute recorded inventory, and latency percentiles use NumPy percentiles of per-quote measured microseconds. Latency is local measurement overhead and is not a production exchange-wire estimate.

## Installation

Requires Python 3.12. No network access is needed during benchmark execution.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
```

Dependencies are pinned in `requirements.lock` and `pyproject.toml`.

## Run

```bash
make run
```

This writes:

- `reports/metrics_summary.json`: benchmark metadata, per-run telemetry and seed aggregates.
- `reports/tournament_report.html`: self-contained HTML tables and H2H equity chart.

Direct equivalent:

```bash
PYTHONPATH=src python -m amm.cli run --steps 3000 --seeds 5 --output-dir reports
```

Individual commands:

```bash
make test
PYTHONPATH=src python -m amm.cli benchmark --steps 3000 --seeds 5
PYTHONPATH=src python -m amm.cli tournament --steps 3000 --rounds 5
```

Docker:

```bash
docker build -t sentinel-amm:latest .
docker run --rm -v "$(pwd)/reports:/app/reports" sentinel-amm:latest
```

## Tests

```bash
make test
```

The suite covers FIFO and price priority, partial fills, cancels, IOC/market orders, STP, integer-tick validation, accounting, extreme inventory, RiskGuard, estimator behavior, determinism, out-of-sample stress and head-to-head fairness.

## Repository Layout

`src/amm/` contains types, LOB, estimators, risk controls, strategy agents, scenarios, metrics and reporting. `tests/` contains unit and adversarial tests. `SUBMISSION.md` contains the competition summary.
