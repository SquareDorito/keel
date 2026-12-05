# `keel` — Portfolio Risk & Optimization Engine

`keel` is a standalone, pure-Rust quantitative portfolio risk analytics and optimization engine with WebAssembly (`wasm-bindgen`) bindings and an optional market-data fetcher/cache crate.

Standard investment trackers show dollar allocations, which mask true risk—a 10% volatile position can drive 40%+ of total portfolio swings. `keel` surfaces hidden concentration, regime shifts, tail losses, macro factor tilts, and tax-aware rebalancing trade plans.

## Workspace Layout

- [`crates/keel`](crates/keel): Pure-Rust, WASM-compatible quantitative core covering all 9 modules.
- [`crates/keel-wasm`](crates/keel-wasm): `wasm-bindgen` bindings exposing every module to browser / JS / TS apps.
- [`crates/keel-data`](crates/keel-data): Market data fetcher (Yahoo Finance & Stooq) + TTL local JSON disk cache + curated factor/hedge proxy lists.

## Modules Implemented

### Core Pipeline (`keel::data`)
- **Calendar Alignment:** Equity (252d) vs. crypto (365d) alignment via `Intersection` or `ReferenceCalendar` carry-forward.
- **Dual Portfolio Modes:** Static current holdings backtest (`static_portfolio_returns`) **and** cash-flow-adjusted Time-Weighted Returns (`compute_twr`).
- **Ledoit-Wolf Shrinkage:** Analytical shrinkage (`ledoit_wolf_covariance`) ensuring well-conditioned positive-definite covariance matrices even when $N > T$.

### Pillar A: Correlation & Hidden Concentration (`keel::correlation`)
1. **Rolling Correlation & Regime Shifts** (`rolling_correlation_regime`) — 252d baseline vs. 30–60d rolling correlation, top correlation drift pairs, and benchmark downside correlation.
2. **Effective Number of Bets (PCA)** (`effective_number_of_bets`) — Symmetric eigendecomposition via `faer` with Meucci portfolio-weighted ENB and eigenvalue-entropy ENB.
3. **Correlation Minimum Spanning Tree (MST)** (`correlation_mst`) — Mantegna metric distance + Kruskal's MST via `petgraph`, exported as JSON nodes/edges for force-directed graphs.

### Pillar B: Risk Attribution & Tail Risk (`keel::risk`)
4. **Dollar Weight vs. Risk Contribution** (`risk_contribution`) — MCTR, Component Volatility, Percentage Risk Share ($\sum = 1$), and Diversification Ratio.
5. **Tail Risk via CVaR (Expected Shortfall)** (`historical_cvar`, `student_t_cvar`) — Historical Simulation VaR/CVaR + Max Drawdown, and parallel Multivariate Student-t Monte Carlo CVaR.
6. **Factor Exposure Regression** (`factor_exposure_regression`) — Full-sample and rolling OLS via `faer` QR decomposition returning alpha, factor betas, $R^2$, adjusted $R^2$, and idiosyncratic volatility.

### Pillar C: Optimization & Hedging Engines (`keel::optimize`)
7. **Hierarchical Risk Parity (HRP)** (`hierarchical_risk_parity`) — Mantegna distance, Single/Ward agglomerative clustering, quasi-diagonalization, and recursive bisection.
8. **Marginal Hedge Scanner** (`marginal_hedge_scanner`) — Ranks candidate diversifiers by variance reduction per dollar added and Sharpe ratio delta.
9. **Tax-Aware Rebalancing Solver** (`tax_aware_rebalance`) — Pure-Rust `clarabel` interior-point QP minimizing tracking error subject to ST/LT capital gains caps, total tax caps, incoming cash priority, per-lot or average-cost basis, and minimum trade size suppression.

### Pillar D: Quantized Market Sentiment & Advisory Reasoning (`keel::regime`, `keel::advisor`)
10. **Quantized Market Sentiment & Regime Engine** (`analyze_market_regime`) — Combines realized volatility term ratio (+ optional VIX percentile), multi-horizon trend/momentum vs. 200d SMA, credit/risk-appetite spread (`HYG/LQD` or `IWM/TLT`), cross-asset correlation stress z-score, and internal breadth/drawdown into a `-100..+100` quant sentiment score (`0–100` Fear & Greed gauge) and `RiskOn`/`Neutral`/`Cautious`/`RiskOff` regime.
11. **Portfolio Consolidation & Reasoning Engine** (`generate_portfolio_advice`) — Automatically separates cash/T-bill reserves (`SGOV`/`SHV`) from the risky sleeve, identifies fee-vs-tax fund consolidation opportunities across taxable and 401k/IRA wrappers, estimates contribution-only ("no-sell") rebalance horizons, flags tax-location mismatches, and outputs a compact, grounded Markdown brief ready for downstream LLM Q&A.

## Development & Verification

```bash
# Run all native unit & integration tests
cargo test --workspace

# Lint & format checks
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings

# Verify WebAssembly build
cargo check -p keel-wasm --target wasm32-unknown-unknown
```

## License

MIT — see [LICENSE](LICENSE).
