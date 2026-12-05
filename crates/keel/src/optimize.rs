use clarabel::algebra::CscMatrix;
use clarabel::solver::{
    DefaultSettingsBuilder, DefaultSolver, IPSolver, SolverStatus, SupportedConeT,
};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::correlation::mantegna_distance;
use crate::data::{
    covariance_to_correlation, ledoit_wolf_covariance, CovarianceEstimate, ReturnMatrix,
};
use crate::error::{KeelError, Result};

/// Agglomerative clustering linkage rule for Hierarchical Risk Parity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum LinkageMethod {
    /// Single-linkage (nearest-neighbor) clustering (López de Prado 2016 default).
    #[default]
    Single,
    /// Ward minimum-variance linkage clustering.
    Ward,
}

/// Output of Module 7: Hierarchical Risk Parity (HRP).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HrpResult {
    pub tickers: Vec<String>,
    /// Target HRP weights aligned with `tickers` (long-only, sums to 1.0).
    pub weights: Vec<f64>,
    /// Quasi-diagonalized leaf ordering of asset indices.
    pub leaf_order: Vec<usize>,
    /// Expected annualized volatility of the HRP portfolio under `cov`.
    pub portfolio_vol_annualized: f64,
}

/// Ranked hedge candidate output from Module 8: Marginal Hedge Scanner.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HedgeCandidateResult {
    pub ticker: String,
    /// Correlation between candidate returns and the current portfolio's returns.
    pub correlation_to_portfolio: f64,
    /// Annualized volatility before adding candidate.
    pub base_vol_annualized: f64,
    /// Annualized volatility after allocating `slice_weight` to candidate.
    pub new_vol_annualized: f64,
    /// Absolute annualized volatility reduction (`base_vol - new_vol`, positive = risk reduced).
    pub vol_reduction: f64,
    /// Annualized variance reduction per unit of weight added (`(var_0 - var_1) / slice_weight`).
    pub variance_reduction_per_dollar: f64,
    /// Change in annualized Sharpe ratio (`new_sharpe - base_sharpe`).
    pub sharpe_delta: f64,
    pub base_sharpe: f64,
    pub new_sharpe: f64,
}

/// Individual tax lot for Module 9: Tax-Aware Rebalancing Solver.
///
/// For average-cost portfolios, pass one `TaxLot` per holding with its total `market_value`
/// and total `cost_basis`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaxLot {
    /// Optional lot identifier (e.g., broker lot ID or acquisition date).
    pub lot_id: Option<String>,
    /// Index into `cov.tickers` / `target_weights`.
    pub asset_index: usize,
    /// Current market value of this lot in dollars (`>= 0`).
    pub market_value: f64,
    /// Total cost basis of this lot in dollars (`>= 0`).
    pub cost_basis: f64,
    /// `true` if held > 1 year (long-term capital gains), `false` if short-term.
    pub is_long_term: bool,
}

/// Input specification for Module 9: Tax-Aware Rebalancing Solver.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RebalanceRequest {
    /// Target portfolio weights (length `N`, sums to 1.0).
    pub target_weights: Vec<f64>,
    /// Current tax lots across holdings (empty lots allowed for cash-only initial investment).
    pub tax_lots: Vec<TaxLot>,
    /// New cash contribution (`>= 0`) to deploy before selling appreciated lots.
    pub incoming_cash: f64,
    /// Optional hard dollar cap on net realized short-term capital gains.
    pub max_short_term_gain: Option<f64>,
    /// Optional hard dollar cap on net realized long-term capital gains.
    pub max_long_term_gain: Option<f64>,
    /// Optional hard dollar cap on total estimated tax bill (`st_rate * st_gain + lt_rate * lt_gain`).
    pub max_total_tax: Option<f64>,
    /// Short-term marginal capital gains tax rate (default `0.35`).
    pub short_term_tax_rate: f64,
    /// Long-term capital gains tax rate (default `0.15`).
    pub long_term_tax_rate: f64,
    /// Optional per-asset lower weight bounds (default `0.0` — no shorting).
    pub min_weights: Option<Vec<f64>>,
    /// Optional per-asset upper weight bounds (default `1.0`).
    pub max_weights: Option<Vec<f64>>,
    /// Minimum dollar trade size; proposed trades smaller than this are suppressed via a polish pass.
    pub min_trade_dollars: f64,
}

/// Lot-level sell instruction emitted by the rebalancer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LotSale {
    pub lot_id: Option<String>,
    pub asset_index: usize,
    pub ticker: String,
    pub sell_dollars: f64,
    pub realized_gain: f64,
    pub is_long_term: bool,
}

/// Per-asset trade instruction emitted by the rebalancer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssetTrade {
    pub ticker: String,
    pub current_weight: f64,
    pub target_weight: f64,
    pub optimal_weight: f64,
    /// Signed dollar trade (`> 0` = buy, `< 0` = sell).
    pub trade_dollars: f64,
}

/// Output of Module 9: Tax-Aware Rebalancing Solver.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RebalancePlan {
    pub total_portfolio_value: f64,
    pub optimal_weights: Vec<f64>,
    pub trades: Vec<AssetTrade>,
    pub lot_sales: Vec<LotSale>,
    pub realized_short_term_gain: f64,
    pub realized_long_term_gain: f64,
    pub estimated_tax: f64,
    /// Annualized ex-ante tracking error `sqrt((w - w_target)^T Sigma (w - w_target) * ann)`.
    pub tracking_error_annualized: f64,
    pub solver_status: String,
}

// ============================================================================
// Module 7: Hierarchical Risk Parity (HRP)
// ============================================================================

#[derive(Debug, Clone)]
struct DendroNode {
    left: Option<usize>,
    right: Option<usize>,
    size: usize,
}

/// Module 7: Hierarchical Risk Parity (HRP) target portfolio allocation.
pub fn hierarchical_risk_parity(
    cov: &CovarianceEstimate,
    linkage: LinkageMethod,
) -> Result<HrpResult> {
    cov.validate()?;
    let n = cov.n_assets();
    if n == 1 {
        let vol = cov.matrix[0][0].max(0.0).sqrt() * cov.annualization_factor.sqrt();
        return Ok(HrpResult {
            tickers: cov.tickers.clone(),
            weights: vec![1.0],
            leaf_order: vec![0],
            portfolio_vol_annualized: vol,
        });
    }

    let corr = covariance_to_correlation(&cov.matrix)?;
    let mut dist = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in (i + 1)..n {
            let d = mantegna_distance(corr[i][j]);
            dist[i][j] = d;
            dist[j][i] = d;
        }
    }

    // Step 2: Agglomerative clustering with Lance-Williams distance updates.
    let mut nodes: Vec<DendroNode> = (0..n)
        .map(|_| DendroNode {
            left: None,
            right: None,
            size: 1,
        })
        .collect();
    let mut active: Vec<usize> = (0..n).collect();
    // Dynamic distance matrix indexed by cluster ID (up to 2N - 1).
    let max_nodes = 2 * n - 1;
    let mut cdist = vec![vec![0.0; max_nodes]; max_nodes];
    for i in 0..n {
        for j in 0..n {
            cdist[i][j] = dist[i][j];
        }
    }

    while active.len() > 1 {
        let mut best_a = 0usize;
        let mut best_b = 1usize;
        let mut best_d = f64::INFINITY;
        for ia in 0..active.len() {
            for ib in (ia + 1)..active.len() {
                let d = cdist[active[ia]][active[ib]];
                if d < best_d {
                    best_d = d;
                    best_a = ia;
                    best_b = ib;
                }
            }
        }

        let ca = active[best_a];
        let cb = active[best_b];
        let na = nodes[ca].size as f64;
        let nb = nodes[cb].size as f64;
        let new_id = nodes.len();
        nodes.push(DendroNode {
            left: Some(ca),
            right: Some(cb),
            size: nodes[ca].size + nodes[cb].size,
        });

        // Update distances between `new_id` and every remaining active cluster `ck`.
        for &ck in &active {
            if ck == ca || ck == cb {
                continue;
            }
            let d_ak = cdist[ca][ck];
            let d_bk = cdist[cb][ck];
            let d_new = match linkage {
                LinkageMethod::Single => d_ak.min(d_bk),
                LinkageMethod::Ward => {
                    let nk = nodes[ck].size as f64;
                    let d_ab = cdist[ca][cb];
                    let num = (na + nk) * d_ak * d_ak + (nb + nk) * d_bk * d_bk - nk * d_ab * d_ab;
                    (num / (na + nb + nk)).max(0.0).sqrt()
                }
            };
            cdist[new_id][ck] = d_new;
            cdist[ck][new_id] = d_new;
        }

        // Remove `best_b` first (since `best_b > best_a`), then `best_a`, and push `new_id`.
        active.remove(best_b);
        active.remove(best_a);
        active.push(new_id);
    }

    // Step 3: Quasi-diagonalization (DFS leaf order).
    let root = active[0];
    let mut leaf_order = Vec::with_capacity(n);
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        let node = &nodes[id];
        match (node.left, node.right) {
            (Some(l), Some(r)) => {
                stack.push(r);
                stack.push(l);
            }
            _ => leaf_order.push(id),
        }
    }

    // Step 4: Recursive bisection with inverse-variance cluster weighting.
    let mut weights = vec![1.0; n];
    let mut clusters: Vec<Vec<usize>> = vec![leaf_order.clone()];
    while !clusters.is_empty() {
        let mut next_clusters = Vec::new();
        for cluster in clusters {
            if cluster.len() <= 1 {
                continue;
            }
            let mid = cluster.len() / 2;
            let left = cluster[..mid].to_vec();
            let right = cluster[mid..].to_vec();

            let var_l = cluster_variance(&cov.matrix, &left);
            let var_r = cluster_variance(&cov.matrix, &right);
            let alpha = if var_l + var_r <= 1e-18 {
                0.5
            } else {
                1.0 - var_l / (var_l + var_r)
            };

            for &idx in &left {
                weights[idx] *= alpha;
            }
            for &idx in &right {
                weights[idx] *= 1.0 - alpha;
            }

            if left.len() > 1 {
                next_clusters.push(left);
            }
            if right.len() > 1 {
                next_clusters.push(right);
            }
        }
        clusters = next_clusters;
    }

    let w_sum: f64 = weights.iter().sum();
    if w_sum > 0.0 {
        for w in &mut weights {
            *w /= w_sum;
        }
    }

    let port_var = quadratic_form(&cov.matrix, &weights);
    let portfolio_vol_annualized = port_var.max(0.0).sqrt() * cov.annualization_factor.sqrt();

    Ok(HrpResult {
        tickers: cov.tickers.clone(),
        weights,
        leaf_order,
        portfolio_vol_annualized,
    })
}

fn cluster_variance(cov: &[Vec<f64>], indices: &[usize]) -> f64 {
    let mut ivp: Vec<f64> = indices
        .iter()
        .map(|&i| {
            let v = cov[i][i];
            if v > 1e-18 {
                1.0 / v
            } else {
                1e18
            }
        })
        .collect();
    let sum: f64 = ivp.iter().sum();
    for w in &mut ivp {
        *w /= sum;
    }
    let mut var = 0.0;
    for (a, &ia) in indices.iter().enumerate() {
        for (b, &ib) in indices.iter().enumerate() {
            var += ivp[a] * cov[ia][ib] * ivp[b];
        }
    }
    var.max(0.0)
}

fn quadratic_form(mat: &[Vec<f64>], v: &[f64]) -> f64 {
    let mut acc = 0.0;
    for (i, row) in mat.iter().enumerate() {
        let mut dot = 0.0;
        for (j, &m_ij) in row.iter().enumerate() {
            dot += m_ij * v[j];
        }
        acc += v[i] * dot;
    }
    acc
}

// ============================================================================
// Module 8: Marginal Hedge Scanner
// ============================================================================

/// Module 8: Rank candidate diversifiers by how much portfolio risk they strip out when
/// added as a `slice_weight` (e.g., `0.05` or `0.10`) allocation.
pub fn marginal_hedge_scanner(
    portfolio_returns: &ReturnMatrix,
    current_weights: &[f64],
    candidates: &ReturnMatrix,
    slice_weight: f64,
    risk_free_rate_annual: f64,
    annualization_factor: f64,
) -> Result<Vec<HedgeCandidateResult>> {
    portfolio_returns.validate()?;
    candidates.validate()?;
    let t = portfolio_returns.n_obs();
    let n = portfolio_returns.n_assets();
    if candidates.n_obs() != t {
        return Err(KeelError::DimensionMismatch {
            expected: t,
            actual: candidates.n_obs(),
            context: "marginal_hedge_scanner candidate observations",
        });
    }
    if current_weights.len() != n {
        return Err(KeelError::DimensionMismatch {
            expected: n,
            actual: current_weights.len(),
            context: "marginal_hedge_scanner current_weights",
        });
    }
    if !(0.0..1.0).contains(&slice_weight) {
        return Err(KeelError::InvalidParameter(
            "slice_weight must be strictly between 0 and 1".into(),
        ));
    }

    // Current portfolio daily return series.
    let base_port_rets: Vec<f64> = portfolio_returns
        .returns
        .iter()
        .map(|row| {
            row.iter()
                .zip(current_weights.iter())
                .map(|(r, w)| r * w)
                .sum()
        })
        .collect();

    let base_mean_daily: f64 = base_port_rets.iter().sum::<f64>() / (t as f64);
    let base_cov = ledoit_wolf_covariance(portfolio_returns, annualization_factor)?;
    let base_var_daily = quadratic_form(&base_cov.matrix, current_weights).max(1e-18);
    let base_var_ann = base_var_daily * annualization_factor;
    let base_vol_ann = base_var_ann.sqrt();
    let base_sharpe =
        (base_mean_daily * annualization_factor - risk_free_rate_annual) / base_vol_ann;

    let cand_indices: Vec<usize> = (0..candidates.n_assets()).collect();

    let eval_candidate = |c_idx: usize| -> Result<HedgeCandidateResult> {
        // Build combined (N + 1)-asset ReturnMatrix so covariance is consistently Ledoit-Wolf shrunk.
        let mut tickers = portfolio_returns.tickers.clone();
        tickers.push(candidates.tickers[c_idx].clone());
        let mut combined_rows = Vec::with_capacity(t);
        let mut cand_col = Vec::with_capacity(t);
        for row_idx in 0..t {
            let mut row = Vec::with_capacity(n + 1);
            row.extend_from_slice(&portfolio_returns.returns[row_idx]);
            let cr = candidates.returns[row_idx][c_idx];
            row.push(cr);
            cand_col.push(cr);
            combined_rows.push(row);
        }
        let combined = ReturnMatrix {
            tickers,
            dates: portfolio_returns.dates.clone(),
            returns: combined_rows,
        };
        let cov_aug = ledoit_wolf_covariance(&combined, annualization_factor)?;

        let mut new_w = Vec::with_capacity(n + 1);
        for &w in current_weights {
            new_w.push(w * (1.0 - slice_weight));
        }
        new_w.push(slice_weight);

        let new_var_daily = quadratic_form(&cov_aug.matrix, &new_w).max(1e-18);
        let new_var_ann = new_var_daily * annualization_factor;
        let new_vol_ann = new_var_ann.sqrt();

        let cand_mean_daily: f64 = cand_col.iter().sum::<f64>() / (t as f64);
        let new_mean_daily =
            (1.0 - slice_weight) * base_mean_daily + slice_weight * cand_mean_daily;
        let new_sharpe =
            (new_mean_daily * annualization_factor - risk_free_rate_annual) / new_vol_ann;

        let corr_to_port = pearson_corr(&base_port_rets, &cand_col);

        Ok(HedgeCandidateResult {
            ticker: candidates.tickers[c_idx].clone(),
            correlation_to_portfolio: corr_to_port,
            base_vol_annualized: base_vol_ann,
            new_vol_annualized: new_vol_ann,
            vol_reduction: base_vol_ann - new_vol_ann,
            variance_reduction_per_dollar: (base_var_ann - new_var_ann) / slice_weight,
            sharpe_delta: new_sharpe - base_sharpe,
            base_sharpe,
            new_sharpe,
        })
    };

    #[cfg(feature = "parallel")]
    let mut results: Vec<HedgeCandidateResult> = cand_indices
        .par_iter()
        .map(|&idx| eval_candidate(idx))
        .collect::<Result<Vec<_>>>()?;

    #[cfg(not(feature = "parallel"))]
    let mut results: Vec<HedgeCandidateResult> = cand_indices
        .iter()
        .map(|&idx| eval_candidate(idx))
        .collect::<Result<Vec<_>>>()?;

    // Rank best hedges first (highest variance reduction per dollar added).
    results.sort_by(|a, b| {
        b.variance_reduction_per_dollar
            .partial_cmp(&a.variance_reduction_per_dollar)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    Ok(results)
}

fn pearson_corr(a: &[f64], b: &[f64]) -> f64 {
    let t = a.len() as f64;
    let ma = a.iter().sum::<f64>() / t;
    let mb = b.iter().sum::<f64>() / t;
    let mut num = 0.0;
    let mut va = 0.0;
    let mut vb = 0.0;
    for (&xa, &xb) in a.iter().zip(b.iter()) {
        let da = xa - ma;
        let db = xb - mb;
        num += da * db;
        va += da * da;
        vb += db * db;
    }
    let denom = (va * vb).sqrt();
    if denom <= 1e-18 {
        0.0
    } else {
        (num / denom).clamp(-1.0, 1.0)
    }
}

// ============================================================================
// Module 9: Tax-Aware Rebalancing Solver (Pure-Rust Clarabel QP)
// ============================================================================

/// Module 9: Tax-Aware Rebalancing Solver using `clarabel` interior-point QP.
///
/// Minimizes tracking error `(w - w_target)^T Sigma (w - w_target)` subject to:
/// - full investment (`sum(w) = 1`) and asset-level buy/lot-sell flow conservation,
/// - incoming cash deployment prior to selling appreciated lots,
/// - per-asset weight bounds (defaults to no-shorting `[0, 1]`),
/// - optional hard caps on realized short-term gains, long-term gains, and total tax bill,
/// - optional minimum trade threshold suppression (`min_trade_dollars`).
pub fn tax_aware_rebalance(
    cov: &CovarianceEstimate,
    req: &RebalanceRequest,
) -> Result<RebalancePlan> {
    cov.validate()?;
    let n = cov.n_assets();
    if req.target_weights.len() != n {
        return Err(KeelError::DimensionMismatch {
            expected: n,
            actual: req.target_weights.len(),
            context: "RebalanceRequest.target_weights",
        });
    }
    if req.incoming_cash < 0.0 || !req.incoming_cash.is_finite() {
        return Err(KeelError::InvalidParameter(
            "incoming_cash must be non-negative and finite".into(),
        ));
    }

    let min_w = match &req.min_weights {
        Some(v) => {
            if v.len() != n {
                return Err(KeelError::DimensionMismatch {
                    expected: n,
                    actual: v.len(),
                    context: "RebalanceRequest.min_weights",
                });
            }
            v.clone()
        }
        None => vec![0.0; n],
    };
    let max_w = match &req.max_weights {
        Some(v) => {
            if v.len() != n {
                return Err(KeelError::DimensionMismatch {
                    expected: n,
                    actual: v.len(),
                    context: "RebalanceRequest.max_weights",
                });
            }
            v.clone()
        }
        None => vec![1.0; n],
    };

    // Aggregate current holdings per asset and validate lots.
    let mut current_values = vec![0.0; n];
    for (idx, lot) in req.tax_lots.iter().enumerate() {
        if lot.asset_index >= n {
            return Err(KeelError::InvalidParameter(format!(
                "tax_lots[{idx}].asset_index {} out of bounds (n={n})",
                lot.asset_index
            )));
        }
        if lot.market_value < 0.0 || !lot.market_value.is_finite() {
            return Err(KeelError::InvalidParameter(format!(
                "tax_lots[{idx}].market_value must be non-negative"
            )));
        }
        if lot.cost_basis < 0.0 || !lot.cost_basis.is_finite() {
            return Err(KeelError::InvalidParameter(format!(
                "tax_lots[{idx}].cost_basis must be non-negative"
            )));
        }
        current_values[lot.asset_index] += lot.market_value;
    }

    let total_existing: f64 = current_values.iter().sum();
    let total_value = total_existing + req.incoming_cash;
    if total_value <= 1e-9 {
        return Err(KeelError::InvalidParameter(
            "total portfolio value (holdings + incoming_cash) must be positive".into(),
        ));
    }

    // Pass 1: Solve full continuous QP.
    let frozen = vec![false; n];
    let mut plan = solve_rebalance_qp(
        cov,
        req,
        &current_values,
        total_value,
        &min_w,
        &max_w,
        &frozen,
    )?;

    // Pass 2 (optional): Suppress sub-threshold trades and re-solve so remaining weights re-balance cleanly.
    if req.min_trade_dollars > 0.0 {
        let mut to_freeze = vec![false; n];
        let mut any_frozen = false;
        let mut unfrozen_count = 0usize;
        for (i, tr) in plan.trades.iter().enumerate() {
            if tr.trade_dollars.abs() > 1e-6 && tr.trade_dollars.abs() < req.min_trade_dollars {
                to_freeze[i] = true;
                any_frozen = true;
            } else {
                unfrozen_count += 1;
            }
        }
        // Only run polish pass if at least one asset remains free to absorb incoming cash/rebalance.
        if any_frozen && unfrozen_count > 0 {
            if let Ok(polished) = solve_rebalance_qp(
                cov,
                req,
                &current_values,
                total_value,
                &min_w,
                &max_w,
                &to_freeze,
            ) {
                plan = polished;
            }
        }
    }

    Ok(plan)
}

#[allow(clippy::too_many_arguments)]
fn solve_rebalance_qp(
    cov: &CovarianceEstimate,
    req: &RebalanceRequest,
    current_values: &[f64],
    total_value: f64,
    min_w: &[f64],
    max_w: &[f64],
    frozen: &[bool],
) -> Result<RebalancePlan> {
    let n = cov.n_assets();
    let m = req.tax_lots.len();
    // Variables: [w_0..w_{n-1}, buy_frac_0..buy_frac_{n-1}, sell_lot_frac_0..sell_lot_frac_{m-1}]
    // Expressing buys and sells as fractions of `total_value` keeps all variable scales O(1)
    // for rock-solid interior-point conditioning in Clarabel!
    let n_vars = 2 * n + m;

    // Annualize covariance for O(0.01–0.25) Hessian scaling.
    let ann = cov.annualization_factor;
    let sigma_ann: Vec<Vec<f64>> = cov
        .matrix
        .iter()
        .map(|row| row.iter().map(|&v| v * ann).collect())
        .collect();

    // Build upper-triangular CSC for P (2 * Sigma_ann in top-left N x N block).
    let mut p_triplets: Vec<(usize, usize, f64)> = Vec::new();
    for (i, row_sigma) in sigma_ann.iter().enumerate() {
        for (j, &s_ij) in row_sigma.iter().enumerate().skip(i) {
            let val = 2.0 * s_ij;
            if val.abs() > 0.0 || i == j {
                p_triplets.push((i, j, val));
            }
        }
    }
    let p_mat = triplets_to_csc(n_vars, n_vars, &p_triplets);

    // Linear objective q: -2 * Sigma_ann * w_target for w, plus tiny turnover & gain tie-breaker
    // on buy/sell fractions so incoming cash is always preferred over wash trades and lower-gain
    // lots are naturally sold first.
    let mut q = vec![0.0; n_vars];
    for i in 0..n {
        let mut dot = 0.0;
        for j in 0..n {
            dot += sigma_ann[i][j] * req.target_weights[j];
        }
        q[i] = -2.0 * dot;
        q[n + i] = 1e-7; // tiny buy turnover preference
    }
    for (l, lot) in req.tax_lots.iter().enumerate() {
        let gain_ratio = if lot.market_value > 1e-12 {
            (lot.market_value - lot.cost_basis) / lot.market_value
        } else {
            0.0
        };
        let rate = if lot.is_long_term {
            req.long_term_tax_rate
        } else {
            req.short_term_tax_rate
        };
        // Tiny tax-aware tie-breaker (1e-6 scale so tracking error always dominates unless tied).
        q[2 * n + l] = 1e-7 + 1e-6 * rate * gain_ratio.max(-1.0);
    }

    // Build constraints A x + s = b.
    // Section 1: ZeroCone (equalities)
    let mut a_triplets: Vec<(usize, usize, f64)> = Vec::new();
    let mut b_vec: Vec<f64> = Vec::new();
    let mut row = 0usize;

    // Eq 0: sum(w_i) = 1.0
    for i in 0..n {
        a_triplets.push((row, i, 1.0));
    }
    b_vec.push(1.0);
    row += 1;

    // Eq 1..N: w_i - buy_frac_i + sum_{l in lots(i)} sell_frac_l = current_values[i] / total_value
    for (i, &cur_val) in current_values.iter().enumerate() {
        a_triplets.push((row, i, 1.0));
        a_triplets.push((row, n + i, -1.0));
        for (l, lot) in req.tax_lots.iter().enumerate() {
            if lot.asset_index == i {
                a_triplets.push((row, 2 * n + l, 1.0));
            }
        }
        b_vec.push(cur_val / total_value);
        row += 1;
    }

    // Optional frozen assets: buy_frac_i = 0 and sell_frac_l = 0 for frozen assets.
    for (i, &is_frozen) in frozen.iter().enumerate() {
        if is_frozen {
            a_triplets.push((row, n + i, 1.0));
            b_vec.push(0.0);
            row += 1;
            for (l, lot) in req.tax_lots.iter().enumerate() {
                if lot.asset_index == i {
                    a_triplets.push((row, 2 * n + l, 1.0));
                    b_vec.push(0.0);
                    row += 1;
                }
            }
        }
    }
    let n_eq = row;

    // Section 2: NonnegativeCone (inequalities A x <= b)
    // Weight lower & upper bounds: -w_i <= -min_w[i], w_i <= max_w[i]
    for i in 0..n {
        a_triplets.push((row, i, -1.0));
        b_vec.push(-min_w[i]);
        row += 1;

        a_triplets.push((row, i, 1.0));
        b_vec.push(max_w[i]);
        row += 1;
    }

    // Buy non-negativity: -buy_frac_i <= 0
    for i in 0..n {
        a_triplets.push((row, n + i, -1.0));
        b_vec.push(0.0);
        row += 1;
    }

    // Lot sell bounds: 0 <= sell_frac_l <= lot.market_value / total_value
    for (l, lot) in req.tax_lots.iter().enumerate() {
        a_triplets.push((row, 2 * n + l, -1.0));
        b_vec.push(0.0);
        row += 1;

        a_triplets.push((row, 2 * n + l, 1.0));
        b_vec.push(lot.market_value / total_value);
        row += 1;
    }

    // Optional short-term realized gain cap (scaled by total_value).
    if let Some(max_st) = req.max_short_term_gain {
        let mut has_st = false;
        for (l, lot) in req.tax_lots.iter().enumerate() {
            if !lot.is_long_term && lot.market_value > 1e-12 {
                let gain_ratio = (lot.market_value - lot.cost_basis) / lot.market_value;
                a_triplets.push((row, 2 * n + l, gain_ratio));
                has_st = true;
            }
        }
        if has_st {
            b_vec.push(max_st / total_value);
            row += 1;
        }
    }

    // Optional long-term realized gain cap (scaled by total_value).
    if let Some(max_lt) = req.max_long_term_gain {
        let mut has_lt = false;
        for (l, lot) in req.tax_lots.iter().enumerate() {
            if lot.is_long_term && lot.market_value > 1e-12 {
                let gain_ratio = (lot.market_value - lot.cost_basis) / lot.market_value;
                a_triplets.push((row, 2 * n + l, gain_ratio));
                has_lt = true;
            }
        }
        if has_lt {
            b_vec.push(max_lt / total_value);
            row += 1;
        }
    }

    // Optional total tax bill cap (scaled by total_value).
    if let Some(max_tax) = req.max_total_tax {
        let mut has_any = false;
        for (l, lot) in req.tax_lots.iter().enumerate() {
            if lot.market_value > 1e-12 {
                let gain_ratio = (lot.market_value - lot.cost_basis) / lot.market_value;
                let rate = if lot.is_long_term {
                    req.long_term_tax_rate
                } else {
                    req.short_term_tax_rate
                };
                a_triplets.push((row, 2 * n + l, rate * gain_ratio));
                has_any = true;
            }
        }
        if has_any {
            b_vec.push(max_tax / total_value);
            row += 1;
        }
    }

    let n_ineq = row - n_eq;
    let a_mat = triplets_to_csc(row, n_vars, &a_triplets);
    let cones = vec![
        SupportedConeT::ZeroConeT(n_eq),
        SupportedConeT::NonnegativeConeT(n_ineq),
    ];

    let settings = DefaultSettingsBuilder::default()
        .verbose(false)
        .build()
        .map_err(|e| KeelError::SolverError(format!("failed to build Clarabel settings: {e}")))?;

    let mut solver =
        DefaultSolver::new(&p_mat, &q, &a_mat, &b_vec, &cones, settings).map_err(|e| {
            KeelError::SolverError(format!("failed to initialize Clarabel solver: {e}"))
        })?;
    solver.solve();

    let status = solver.solution.status;
    match status {
        SolverStatus::Solved | SolverStatus::AlmostSolved => {}
        other => {
            return Err(KeelError::SolverError(format!(
                "tax-aware rebalancing QP did not converge: {other:?}"
            )));
        }
    }

    let x = &solver.solution.x;
    let optimal_weights: Vec<f64> = x[0..n].to_vec();

    // Extract lot sales and realized gains.
    let mut lot_sales = Vec::new();
    let mut realized_st = 0.0;
    let mut realized_lt = 0.0;
    for (l, lot) in req.tax_lots.iter().enumerate() {
        let sell_dollars = (x[2 * n + l] * total_value).max(0.0);
        if sell_dollars > 1e-4 && lot.market_value > 1e-12 {
            let gain_ratio = (lot.market_value - lot.cost_basis) / lot.market_value;
            let realized_gain = sell_dollars * gain_ratio;
            if lot.is_long_term {
                realized_lt += realized_gain;
            } else {
                realized_st += realized_gain;
            }
            lot_sales.push(LotSale {
                lot_id: lot.lot_id.clone(),
                asset_index: lot.asset_index,
                ticker: cov.tickers[lot.asset_index].clone(),
                sell_dollars,
                realized_gain,
                is_long_term: lot.is_long_term,
            });
        }
    }

    let estimated_tax =
        realized_st * req.short_term_tax_rate + realized_lt * req.long_term_tax_rate;

    // Extract per-asset net trades.
    let mut trades = Vec::with_capacity(n);
    for i in 0..n {
        let current_weight = current_values[i] / total_value;
        let trade_dollars = optimal_weights[i] * total_value - current_values[i];
        trades.push(AssetTrade {
            ticker: cov.tickers[i].clone(),
            current_weight,
            target_weight: req.target_weights[i],
            optimal_weight: optimal_weights[i],
            trade_dollars,
        });
    }

    // Tracking error: sqrt((w - w_target)^T Sigma_ann (w - w_target)).
    let diff: Vec<f64> = optimal_weights
        .iter()
        .zip(req.target_weights.iter())
        .map(|(w, wt)| w - wt)
        .collect();
    let tracking_error_annualized = quadratic_form(&sigma_ann, &diff).max(0.0).sqrt();

    Ok(RebalancePlan {
        total_portfolio_value: total_value,
        optimal_weights,
        trades,
        lot_sales,
        realized_short_term_gain: realized_st,
        realized_long_term_gain: realized_lt,
        estimated_tax,
        tracking_error_annualized,
        solver_status: format!("{status:?}"),
    })
}

/// Convert `(row, col, val)` triplets into a sorted Clarabel `CscMatrix`.
fn triplets_to_csc(nrows: usize, ncols: usize, triplets: &[(usize, usize, f64)]) -> CscMatrix<f64> {
    let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); ncols];
    for &(r, c, v) in triplets {
        cols[c].push((r, v));
    }

    let mut colptr = Vec::with_capacity(ncols + 1);
    let mut rowval = Vec::with_capacity(triplets.len());
    let mut nzval = Vec::with_capacity(triplets.len());
    colptr.push(0);

    for col in &mut cols {
        col.sort_by_key(|&(r, _)| r);
        // Merge duplicate `(row, col)` entries if any exist.
        let mut idx = 0;
        while idx < col.len() {
            let r = col[idx].0;
            let mut sum = col[idx].1;
            idx += 1;
            while idx < col.len() && col[idx].0 == r {
                sum += col[idx].1;
                idx += 1;
            }
            rowval.push(r);
            nzval.push(sum);
        }
        colptr.push(rowval.len());
    }

    CscMatrix::new(nrows, ncols, colptr, rowval, nzval)
}
