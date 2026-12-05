use keel::{
    AdvisorRequest, CalendarMode, CashFlowTiming, CorrelationMst, CovarianceEstimate, HrpResult,
    LinkageMethod, MarketSentimentInput, PriceSeries, RebalanceRequest, ReturnMatrix, ReturnType,
    RollingCorrelationConfig, StudentTCvarConfig, ValuationPoint,
};
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

fn to_js<T: Serialize>(value: &T) -> Result<JsValue, JsValue> {
    serde_wasm_bindgen::to_value(value).map_err(|e| JsValue::from_str(&e.to_string()))
}

fn from_js<T: serde::de::DeserializeOwned>(val: JsValue) -> Result<T, JsValue> {
    serde_wasm_bindgen::from_value(val).map_err(|e| JsValue::from_str(&e.to_string()))
}

fn map_err(e: keel::KeelError) -> JsValue {
    JsValue::from_str(&e.to_string())
}

/// Align multi-asset price histories to a common calendar and compute periodic returns.
#[wasm_bindgen]
pub fn align_prices_to_returns(
    series: JsValue,
    calendar: JsValue,
    return_type: JsValue,
) -> Result<JsValue, JsValue> {
    let series: Vec<PriceSeries> = from_js(series)?;
    let calendar: CalendarMode = from_js(calendar)?;
    let return_type: ReturnType = if return_type.is_undefined() || return_type.is_null() {
        ReturnType::Simple
    } else {
        from_js(return_type)?
    };
    let out = keel::align_prices_to_returns(&series, &calendar, return_type).map_err(map_err)?;
    to_js(&out)
}

/// Compute cash-flow-adjusted Time-Weighted Returns (TWR) from account valuation snapshots.
#[wasm_bindgen]
pub fn compute_twr(points: JsValue, timing: JsValue) -> Result<JsValue, JsValue> {
    let points: Vec<ValuationPoint> = from_js(points)?;
    let timing: CashFlowTiming = if timing.is_undefined() || timing.is_null() {
        CashFlowTiming::StartOfPeriod
    } else {
        from_js(timing)?
    };
    let out = keel::compute_twr(&points, timing).map_err(map_err)?;
    to_js(&out)
}

/// Compute Ledoit-Wolf analytically shrunk covariance matrix.
#[wasm_bindgen]
pub fn ledoit_wolf_covariance(
    returns: JsValue,
    annualization_factor: f64,
) -> Result<JsValue, JsValue> {
    let returns: ReturnMatrix = from_js(returns)?;
    let out = keel::ledoit_wolf_covariance(&returns, annualization_factor).map_err(map_err)?;
    to_js(&out)
}

/// Estimate full-horizon factor-backfilled covariance (Stambaugh adjustment) when some
/// holdings have shorter price histories than established core holdings.
#[wasm_bindgen]
pub fn factor_backfilled_covariance(
    series: JsValue,
    factor_series: JsValue,
    return_type: JsValue,
    annualization_factor: f64,
) -> Result<JsValue, JsValue> {
    let series: Vec<PriceSeries> = from_js(series)?;
    let factor_series: Vec<PriceSeries> = from_js(factor_series)?;
    let return_type: ReturnType = if return_type.is_undefined() || return_type.is_null() {
        ReturnType::Simple
    } else {
        from_js(return_type)?
    };
    let out = keel::factor_backfilled_covariance(
        &series,
        &factor_series,
        return_type,
        annualization_factor,
    )
    .map_err(map_err)?;
    to_js(&out)
}

/// Module 1: Rolling correlation, drift ranking, and benchmark downside correlation.
#[wasm_bindgen]
pub fn rolling_correlation_regime(
    returns: JsValue,
    benchmark_returns: JsValue,
    config: JsValue,
) -> Result<JsValue, JsValue> {
    let returns: ReturnMatrix = from_js(returns)?;
    let bench: Option<Vec<f64>> = if benchmark_returns.is_undefined() || benchmark_returns.is_null()
    {
        None
    } else {
        Some(from_js(benchmark_returns)?)
    };
    let config: RollingCorrelationConfig = if config.is_undefined() || config.is_null() {
        RollingCorrelationConfig::default()
    } else {
        from_js(config)?
    };
    let out =
        keel::rolling_correlation_regime(&returns, bench.as_deref(), &config).map_err(map_err)?;
    to_js(&out)
}

/// Module 2: Effective Number of Bets (PCA).
#[wasm_bindgen]
pub fn effective_number_of_bets(cov: JsValue, weights: JsValue) -> Result<JsValue, JsValue> {
    let cov: CovarianceEstimate = from_js(cov)?;
    let weights: Option<Vec<f64>> = if weights.is_undefined() || weights.is_null() {
        None
    } else {
        Some(from_js(weights)?)
    };
    let out = keel::effective_number_of_bets(&cov, weights.as_deref()).map_err(map_err)?;
    to_js(&out)
}

/// Module 3: Correlation Minimum Spanning Tree (Mantegna distance + Kruskal's algorithm).
#[wasm_bindgen]
pub fn correlation_mst(tickers: JsValue, corr: JsValue) -> Result<JsValue, JsValue> {
    let tickers: Vec<String> = from_js(tickers)?;
    let corr: Vec<Vec<f64>> = from_js(corr)?;
    let out = keel::correlation_mst(&tickers, &corr).map_err(map_err)?;
    to_js(&out)
}

/// Module 4: Dollar Weight vs. Risk Contribution (MCTR & Percentage Risk Share).
#[wasm_bindgen]
pub fn risk_contribution(cov: JsValue, weights: JsValue) -> Result<JsValue, JsValue> {
    let cov: CovarianceEstimate = from_js(cov)?;
    let weights: Vec<f64> = from_js(weights)?;
    let out = keel::risk_contribution(&cov, &weights).map_err(map_err)?;
    to_js(&out)
}

/// Module 5A: Historical Simulation VaR & CVaR (Expected Shortfall).
#[wasm_bindgen]
pub fn historical_cvar(portfolio_returns: JsValue, confidence: f64) -> Result<JsValue, JsValue> {
    let returns: Vec<f64> = from_js(portfolio_returns)?;
    let out = keel::historical_cvar(&returns, confidence).map_err(map_err)?;
    to_js(&out)
}

/// Module 5B: Multivariate Student-t Monte Carlo VaR & CVaR.
#[wasm_bindgen]
pub fn student_t_cvar(
    mean_returns: JsValue,
    cov: JsValue,
    weights: JsValue,
    config: JsValue,
) -> Result<JsValue, JsValue> {
    let mean_returns: Vec<f64> = from_js(mean_returns)?;
    let cov: CovarianceEstimate = from_js(cov)?;
    let weights: Vec<f64> = from_js(weights)?;
    let config: StudentTCvarConfig = if config.is_undefined() || config.is_null() {
        StudentTCvarConfig::default()
    } else {
        from_js(config)?
    };
    let out = keel::student_t_cvar(&mean_returns, &cov, &weights, &config).map_err(map_err)?;
    to_js(&out)
}

/// Module 6: Factor Exposure Regression (full-sample + rolling OLS).
#[wasm_bindgen]
pub fn factor_exposure_regression(
    portfolio_returns: JsValue,
    factors: JsValue,
    rolling_window: usize,
    annualization_factor: f64,
) -> Result<JsValue, JsValue> {
    let portfolio_returns: Vec<f64> = from_js(portfolio_returns)?;
    let factors: ReturnMatrix = from_js(factors)?;
    let out = keel::factor_exposure_regression(
        &portfolio_returns,
        &factors,
        rolling_window,
        annualization_factor,
    )
    .map_err(map_err)?;
    to_js(&out)
}

/// Module 7: Hierarchical Risk Parity (HRP).
#[wasm_bindgen]
pub fn hierarchical_risk_parity(cov: JsValue, linkage: JsValue) -> Result<JsValue, JsValue> {
    let cov: CovarianceEstimate = from_js(cov)?;
    let linkage: LinkageMethod = if linkage.is_undefined() || linkage.is_null() {
        LinkageMethod::Single
    } else {
        from_js(linkage)?
    };
    let out = keel::hierarchical_risk_parity(&cov, linkage).map_err(map_err)?;
    to_js(&out)
}

/// Module 8: Marginal Hedge Scanner.
#[wasm_bindgen]
pub fn marginal_hedge_scanner(
    portfolio_returns: JsValue,
    current_weights: JsValue,
    candidates: JsValue,
    slice_weight: f64,
    risk_free_rate_annual: f64,
    annualization_factor: f64,
) -> Result<JsValue, JsValue> {
    let portfolio_returns: ReturnMatrix = from_js(portfolio_returns)?;
    let current_weights: Vec<f64> = from_js(current_weights)?;
    let candidates: ReturnMatrix = from_js(candidates)?;
    let out = keel::marginal_hedge_scanner(
        &portfolio_returns,
        &current_weights,
        &candidates,
        slice_weight,
        risk_free_rate_annual,
        annualization_factor,
    )
    .map_err(map_err)?;
    to_js(&out)
}

/// Module 9: Tax-Aware Rebalancing Solver (`clarabel` QP).
#[wasm_bindgen]
pub fn tax_aware_rebalance(cov: JsValue, request: JsValue) -> Result<JsValue, JsValue> {
    let cov: CovarianceEstimate = from_js(cov)?;
    let request: RebalanceRequest = from_js(request)?;
    let out = keel::tax_aware_rebalance(&cov, &request).map_err(map_err)?;
    to_js(&out)
}

/// Module 10: Quantized Market Sentiment & Regime Engine (vol ratio, trend, credit spreads,
/// correlation stress, and breadth).
#[wasm_bindgen]
pub fn analyze_market_regime(input: JsValue) -> Result<JsValue, JsValue> {
    let input: MarketSentimentInput = from_js(input)?;
    let out = keel::analyze_market_regime(&input).map_err(map_err)?;
    to_js(&out)
}

/// Module 11: Deterministic Portfolio Advisory, Fee-vs-Tax Consolidation, Risky-Sleeve
/// Diagnostics, and LLM-ready Reasoning Brief.
#[wasm_bindgen]
pub fn generate_portfolio_advice(request: JsValue) -> Result<JsValue, JsValue> {
    let request: AdvisorRequest = from_js(request)?;
    let out = keel::generate_portfolio_advice(&request).map_err(map_err)?;
    to_js(&out)
}

/// Serializable snapshot of a `WasmPortfolioSession` suitable for persisting in
/// browser `IndexedDB` / `localStorage` or a backend database across page reloads.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct SessionSnapshot {
    returns: ReturnMatrix,
    cov: CovarianceEstimate,
    corr: Vec<Vec<f64>>,
    mean_returns: Vec<f64>,
    mst_cache: Option<CorrelationMst>,
    hrp_single_cache: Option<HrpResult>,
    hrp_ward_cache: Option<HrpResult>,
}

/// Stateful WASM handle keeping aligned returns, Ledoit-Wolf covariance, correlation,
/// and lazily memoized MST/HRP outputs in WASM linear memory so interactive "what-if"
/// weight sliders only pass a `Float64Array` across the JS<->WASM boundary.
#[wasm_bindgen]
pub struct WasmPortfolioSession {
    returns: ReturnMatrix,
    cov: CovarianceEstimate,
    corr: Vec<Vec<f64>>,
    mean_returns: Vec<f64>,
    mst_cache: Option<CorrelationMst>,
    hrp_single_cache: Option<HrpResult>,
    hrp_ward_cache: Option<HrpResult>,
}

#[wasm_bindgen]
impl WasmPortfolioSession {
    /// Construct a session from a `ReturnMatrix` JS object and annualization factor (e.g., `252.0`).
    #[wasm_bindgen(constructor)]
    pub fn new(
        returns: JsValue,
        annualization_factor: f64,
    ) -> Result<WasmPortfolioSession, JsValue> {
        let returns: ReturnMatrix = from_js(returns)?;
        let cov = keel::ledoit_wolf_covariance(&returns, annualization_factor).map_err(map_err)?;
        let corr = keel::covariance_to_correlation(&cov.matrix).map_err(map_err)?;
        let n = returns.n_assets();
        let t = returns.n_obs() as f64;
        let mut mean_returns = vec![0.0; n];
        for row in &returns.returns {
            for (m, &v) in mean_returns.iter_mut().zip(row.iter()) {
                *m += v;
            }
        }
        for m in &mut mean_returns {
            *m /= t;
        }
        Ok(Self {
            returns,
            cov,
            corr,
            mean_returns,
            mst_cache: None,
            hrp_single_cache: None,
            hrp_ward_cache: None,
        })
    }

    /// Rehydrate a previously exported session snapshot (e.g., from `IndexedDB` / `localStorage`)
    /// without recomputing Ledoit-Wolf covariance, correlation, MST, or HRP.
    pub fn from_snapshot_json(json: &str) -> Result<WasmPortfolioSession, JsValue> {
        let snap: SessionSnapshot =
            serde_json::from_str(json).map_err(|e| JsValue::from_str(&e.to_string()))?;
        Ok(Self {
            returns: snap.returns,
            cov: snap.cov,
            corr: snap.corr,
            mean_returns: snap.mean_returns,
            mst_cache: snap.mst_cache,
            hrp_single_cache: snap.hrp_single_cache,
            hrp_ward_cache: snap.hrp_ward_cache,
        })
    }

    /// Export the current session + memoized analytics as JSON for client-side cache persistence.
    pub fn export_snapshot_json(&self) -> Result<String, JsValue> {
        let snap = SessionSnapshot {
            returns: self.returns.clone(),
            cov: self.cov.clone(),
            corr: self.corr.clone(),
            mean_returns: self.mean_returns.clone(),
            mst_cache: self.mst_cache.clone(),
            hrp_single_cache: self.hrp_single_cache.clone(),
            hrp_ward_cache: self.hrp_ward_cache.clone(),
        };
        serde_json::to_string(&snap).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// Instant what-if risk contribution accepting a JS `Float64Array` of weights.
    pub fn risk_contribution(&self, weights: &[f64]) -> Result<JsValue, JsValue> {
        let out = keel::risk_contribution(&self.cov, weights).map_err(map_err)?;
        to_js(&out)
    }

    /// Instant what-if Effective Number of Bets accepting a JS `Float64Array` of weights.
    pub fn effective_number_of_bets(&self, weights: &[f64]) -> Result<JsValue, JsValue> {
        let out = keel::effective_number_of_bets(&self.cov, Some(weights)).map_err(map_err)?;
        to_js(&out)
    }

    /// Correlation MST lazily memoized inside WASM memory.
    pub fn correlation_mst(&mut self) -> Result<JsValue, JsValue> {
        if self.mst_cache.is_none() {
            let mst = keel::correlation_mst(&self.returns.tickers, &self.corr).map_err(map_err)?;
            self.mst_cache = Some(mst);
        }
        to_js(self.mst_cache.as_ref().unwrap())
    }

    /// Instant what-if Historical Simulation CVaR accepting a JS `Float64Array` of weights.
    pub fn historical_cvar(&self, weights: &[f64], confidence: f64) -> Result<JsValue, JsValue> {
        let port_rets = keel::static_portfolio_returns(&self.returns, weights).map_err(map_err)?;
        let out = keel::historical_cvar(&port_rets, confidence).map_err(map_err)?;
        to_js(&out)
    }

    /// Instant what-if Student-t Monte Carlo CVaR accepting a JS `Float64Array` of weights.
    pub fn student_t_cvar(&self, weights: &[f64], config: JsValue) -> Result<JsValue, JsValue> {
        let config: StudentTCvarConfig = if config.is_undefined() || config.is_null() {
            StudentTCvarConfig::default()
        } else {
            from_js(config)?
        };
        let out = keel::student_t_cvar(&self.mean_returns, &self.cov, weights, &config)
            .map_err(map_err)?;
        to_js(&out)
    }

    /// HRP target allocation lazily memoized per linkage method inside WASM memory.
    pub fn hierarchical_risk_parity(&mut self, linkage: JsValue) -> Result<JsValue, JsValue> {
        let linkage: LinkageMethod = if linkage.is_undefined() || linkage.is_null() {
            LinkageMethod::Single
        } else {
            from_js(linkage)?
        };
        let slot = match linkage {
            LinkageMethod::Single => &mut self.hrp_single_cache,
            LinkageMethod::Ward => &mut self.hrp_ward_cache,
        };
        if slot.is_none() {
            *slot = Some(keel::hierarchical_risk_parity(&self.cov, linkage).map_err(map_err)?);
        }
        to_js(slot.as_ref().unwrap())
    }

    /// Tax-aware rebalancing solved directly against cached Ledoit-Wolf covariance.
    pub fn tax_aware_rebalance(&self, request: JsValue) -> Result<JsValue, JsValue> {
        let request: RebalanceRequest = from_js(request)?;
        let out = keel::tax_aware_rebalance(&self.cov, &request).map_err(map_err)?;
        to_js(&out)
    }
}
