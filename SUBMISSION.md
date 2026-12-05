

**Problem:** Problem 3 – Adversarial Market-Making Agent  
**Candidate Name:** Dhanush K.  
**Institution:** Anna University – College of Engineering, Guindy  
**Roll Number:** 2022239016  
**GitHub Repository Link:** https://github.com/DhanushK-27/Yubi_Assignment  
**Target Commit Hash:** `da17d32ab10d2e72c5d49674e336f4c7cc4cd223`

## 1. Problem Definition
A market maker must earn spread while adverse selection, spoofing, latency arbitrage and flash crashes can exhaust inventory or distort fair value. The system must remain deterministic and preserve explicit inventory, accounting and matching invariants.

## 2. Solution Approach with Use Case
SentinelMM filters L2 depth and cancel telemetry, estimates VPIN/OFI/adverse markout, calculates an inventory-skewed reservation and asymmetric spreads, then passes every quote through RiskGuard. This suits exchange or desk market-making simulations where auditable limits matter more than opaque learned policy. The same engine supports all four agents and six stress configurations.

**UI:** The Rich CLI renders scenario leaderboards; JSON and self-contained HTML exports preserve reproducible evidence.

## 3. System Architecture
Integer ticks prevent matching drift. FairValueEngine combines damped multi-level OBI and spoof-gated Kalman updates. ToxicityEstimator tracks VPIN, OFI, kappa and realized markouts. SentinelMM uses nonlinear inventory aversion and competitive best-response logic. RiskGuard validates finite/un-crossed quotes and inventory exposure. The LimitOrderBook maintains price-time FIFO deques, partial fills, STP and exact cash/inventory ledgers.

## 4. Invariants, Concurrency and Edge Conditions
The engine enforces positive integer ticks, `bid < ask`, no crossed book, no self-trades and exact accounting. Quote risk checks consider filled inventory plus outstanding bid/ask quantities and replacement orders. Cancellations remove outstanding quantity; partial fills decrement remaining and open quantity; wire-latency queues deliver mature quotes. Extreme jumps and drawdown trip cooldown circuits. Tests cover tick floors, IOC/market orders, 2-step delay, 120-lot spoof walls, unseen tick sizes and flash crashes.

## 5. Empirical Benchmarks and Metrics
Canonical run: Python 3.12.6, macOS environment, 3,000 steps/run, seeds 101, 202, 303, 404, 505. PnL is mean final equity. Sharpe/Sortino use per-step equity differences without external annualization. Max drawdown is running peak minus equity. Markout is 5-step volume-weighted maker-side signed move. Maker volume counts filled maker quantity. p99 latency is the percentile of measured quote-generation time in microseconds, not exchange network latency.

| Scenario      | Sentinel PnL | Sharpe | MaxDD | Markout | Maker Vol | Max \|Inv\| | p99 (µs) |
|---------------|-------------:|-------:|------:|--------:|----------:|-----------:|---------:|
| Normal        | +322.74      | +32.68 | 1.36  | +2.054  | 10529     | 34         | 49.13    |
| Toxic surge   | +420.66      | +32.94 | 2.23  | +1.892  | 14427     | 31         | 43.94    |
| Spoofing      | +325.62      | +32.91 | 1.42  | +1.934  | 11056     | 26         | 48.56    |
| Flash crash   | +317.93      | +9.25  | 32.04 | +1.690  | 11451     | 28         | 41.46    |
| Latency       | +191.38      | +12.99 | 10.03 | +1.263  | 10225     | 66         | 64.63    |
| H2H           | -56.12       | -3.06  | 65.69 | -1.027  | 15157     | 63         | 55.36    |


All 30 seed/scenario results reported zero RiskGuard violations.

## 6. Trade-Off Analysis and Scalability
SentinelMM spends additional processing time on fair-value estimation, spoof detection, toxicity analysis, and risk management, resulting in p99 quote-generation latency ranging from 41.46 µs to 64.63 µs across the evaluated scenarios. Despite this additional processing overhead, latency remains well below one millisecond while providing improved inventory and exposure control. Throughput scaling beyond 10× is primarily constrained by Python object overhead and deque-based cancellation rather than matching logic. The smallest practical optimization would involve batched snapshot updates and indexed intrusive LOB nodes. Moving matching operations to Rust, C++, or Cython would require preserving the same deterministic accounting invariants.

## 7. AI Assistance Audit Log
8. AI Assistance Audit Log

Tool Used: Antigravity (Gemini 4 Hydrogen High) for project scaffolding, test generation, and profiling.

Flawed AI-Generated Logic and Technical Correction:

The initial AI-generated FairValueEngine used a static, low Kalman gain (α = 0.45) and treated raw short_lived_cancels as spoofing activity.

Profiling identified two issues:

1. Normal market-making quote updates triggered false spoof detection, resulting in unnecessary quote widening.
2. The low Kalman gain (α = 0.45) caused fair-value estimates to lag genuine price movements by approximately two ticks, making SentinelMM vulnerable to stale-quote sniping in the h2h_tournament.

Engineering Fixes:

* Replaced raw cancellation counting with recent_short_lived_cancel_qty to measure cancelled order quantity.
* Increased the baseline Kalman gain to α = 0.92 for faster fair-value adaptation.
* Added gateway-level inventory checks to prevent delayed quotes from violating inventory constraints.

These corrections improved spoof-detection accuracy, fair-value responsiveness, and execution safety.

## 8. Reproducibility and Handoff
Run `make run`; run `make test`; Docker uses `sentinel-amm:latest` with the same 3000-step/5-seed command. Candidate roll number and GitHub URL were not available and are not invented. Insert them in this header and add the final commit SHA before submission.
