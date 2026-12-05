use keel::{
    CalendarMode, CashFlowTiming, CovarianceEstimate, LinkageMethod, PriceSeries, RebalanceRequest,
    ReturnMatrix, ReturnType, RollingCorrelationConfig, StudentTCvarConfig, ValuationPoint,
};
use serde::Serialize;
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
