use std::collections::HashMap;

use clarabel::algebra::CscMatrix;
use clarabel::solver::{
    DefaultSettingsBuilder, DefaultSolver, IPSolver, SolverStatus, SupportedConeT,
};
use faer::{Mat, Side};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::advisor::AccountTaxStatus;
use crate::constraints::{InstrumentType, PortfolioConstraints};
use crate::correlation::mantegna_distance;
use crate::data::{column_means, covariance_to_correlation, CovarianceEstimate, ReturnMatrix};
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
/// For average-cost portfolios (e.g., Kanso holdings), pass one `TaxLot` per account holding
/// with its total `market_value`, `cost_basis`, `account_id`, and `tax_status`.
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
    /// Optional account identifier (e.g., `"taxable"`, `"roth_ira"`, `"401k"`).
    /// When multiple accounts are present, the solver enforces per-account cash conservation.
    #[serde(default)]
    pub account_id: Option<String>,
    /// Account tax wrapper (`Taxable` by default; `TaxDeferred`/`TaxExempt` incur `$0` cap gains).
    #[serde(default)]
    pub tax_status: Option<AccountTaxStatus>,
}

/// Per-account incoming cash contribution for multi-account rebalancing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AccountCashContribution {
    pub account_id: String,
    pub cash: f64,
    #[serde(default)]
    pub tax_status: Option<AccountTaxStatus>,
}

/// Input specification for Module 9: Tax-Aware Rebalancing Solver.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RebalanceRequest {
    /// Target portfolio weights (length `N`, sums to 1.0).
    pub target_weights: Vec<f64>,
    /// Current tax lots across holdings (empty lots allowed for cash-only initial investment).
    pub tax_lots: Vec<TaxLot>,
    /// New cash contribution (`>= 0`) to deploy before selling appreciated lots
    /// (used when `account_incoming_cash` is `None`).
    pub incoming_cash: f64,
    /// Optional per-account cash contributions for multi-account rebalancing.
    #[serde(default)]
    pub account_incoming_cash: Option<Vec<AccountCashContribution>>,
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
    /// Optional per-asset instrument types aligned with `cov.tickers` (defaults to `Etf`).
    #[serde(default)]
    pub instrument_types: Option<Vec<InstrumentType>>,
    /// Optional per-asset group/asset-class labels aligned with `cov.tickers` (for `allocation_bands`).
    #[serde(default)]
    pub asset_groups: Option<Vec<String>>,
    /// Optional compliance, risk-tolerance (SOCP vol cap), and allocation-band constraints.
    #[serde(default)]
    pub constraints: Option<PortfolioConstraints>,
}

/// Lot-level sell instruction emitted by the rebalancer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LotSale {
    pub lot_id: Option<String>,
    pub account_id: Option<String>,
    pub tax_status: AccountTaxStatus,
    pub asset_index: usize,
    pub ticker: String,
    pub sell_dollars: f64,
    /// Taxable realized capital gain (`0.0` for tax-sheltered 401k / IRA accounts).
    pub realized_gain: f64,
    pub is_long_term: bool,
}

/// Account-specific trade ticket emitted by multi-account rebalancing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AccountAssetTrade {
    pub account_id: String,
    pub tax_status: AccountTaxStatus,
    pub ticker: String,
    pub buy_dollars: f64,
    pub sell_dollars: f64,
    pub net_trade_dollars: f64,
}

/// Per-asset trade instruction emitted by the rebalancer (aggregated across accounts).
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
    /// Concrete account-by-account trade tickets (respecting per-account cash conservation).
    pub account_trades: Vec<AccountAssetTrade>,
    pub lot_sales: Vec<LotSale>,
    pub realized_short_term_gain: f64,
    pub realized_long_term_gain: f64,
    pub estimated_tax: f64,
    /// Annualized ex-ante tracking error `sqrt((w - w_target)^T Sigma (w - w_target) * ann)`.
    pub tracking_error_annualized: f64,
    /// Annualized ex-ante volatility of the post-rebalance portfolio `sqrt(w^T Sigma w * ann)`.
    pub portfolio_vol_annualized: f64,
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

    // Step 2: Agglomerative clustering with flat contiguous distance buffer and cached nearest neighbors.
    let mut nodes: Vec<DendroNode> = Vec::with_capacity(2 * n - 1);
    for _ in 0..n {
        nodes.push(DendroNode {
            left: None,
            right: None,
            size: 1,
        });
    }
    let mut active: Vec<usize> = (0..n).collect();
    let stride = 2 * n - 1;
    let mut cdist = vec![0.0; stride * stride];
    for i in 0..n {
        for j in (i + 1)..n {
            let d = mantegna_distance(corr[i][j]);
            cdist[i * stride + j] = d;
            cdist[j * stride + i] = d;
        }
    }

    while active.len() > 1 {
        let mut best_a = 0usize;
        let mut best_b = 1usize;
        let mut best_d = f64::INFINITY;
        let a_len = active.len();
        for ia in 0..a_len {
            let row_off = active[ia] * stride;
            for ib in (ia + 1)..a_len {
                let d = cdist[row_off + active[ib]];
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

        let ca_off = ca * stride;
        let cb_off = cb * stride;
        let new_off = new_id * stride;
        let d_ab = cdist[ca_off + cb];
        let d_ab_sq = d_ab * d_ab;

        // Update distances between `new_id` and every remaining active cluster `ck`.
        for &ck in &active {
            if ck == ca || ck == cb {
                continue;
            }
            let d_ak = cdist[ca_off + ck];
            let d_bk = cdist[cb_off + ck];
            let d_new = match linkage {
                LinkageMethod::Single => d_ak.min(d_bk),
                LinkageMethod::Ward => {
                    let nk = nodes[ck].size as f64;
                    let num = (na + nk) * d_ak * d_ak + (nb + nk) * d_bk * d_bk - nk * d_ab_sq;
                    (num / (na + nb + nk)).max(0.0).sqrt()
                }
            };
            cdist[new_off + ck] = d_new;
            cdist[ck * stride + new_id] = d_new;
        }

        // Remove `best_b` first (since `best_b > best_a`), then `best_a`, and push `new_id`.
        active.swap_remove(best_b);
        active.swap_remove(best_a);
        active.push(new_id);
    }

    // Step 3: Quasi-diagonalization (DFS leaf order).
    let root = active[0];
    let mut leaf_order = Vec::with_capacity(n);
    let mut stack = Vec::with_capacity(n);
    stack.push(root);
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

    // Step 4: Recursive bisection using index ranges into `leaf_order` (zero cluster clones).
    let mut weights = vec![1.0; n];
    let mut ivp_buf = Vec::with_capacity(n);
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(n);
    ranges.push((0, n));
    let mut head = 0;
    while head < ranges.len() {
        let (start, end) = ranges[head];
        head += 1;
        let len = end - start;
        if len <= 1 {
            continue;
        }
        let mid = start + len / 2;
        let left = &leaf_order[start..mid];
        let right = &leaf_order[mid..end];

        let var_l = cluster_variance(&cov.matrix, left, &mut ivp_buf);
        let var_r = cluster_variance(&cov.matrix, right, &mut ivp_buf);
        let alpha = if var_l + var_r <= 1e-18 {
            0.5
        } else {
            1.0 - var_l / (var_l + var_r)
        };

        for &idx in left {
            weights[idx] *= alpha;
        }
        for &idx in right {
            weights[idx] *= 1.0 - alpha;
        }

        if mid - start > 1 {
            ranges.push((start, mid));
        }
        if end - mid > 1 {
            ranges.push((mid, end));
        }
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

fn cluster_variance(cov: &[Vec<f64>], indices: &[usize], ivp: &mut Vec<f64>) -> f64 {
    ivp.clear();
    let mut sum = 0.0;
    for &i in indices {
        let v = cov[i][i];
        let inv = if v > 1e-18 { 1.0 / v } else { 1e18 };
        ivp.push(inv);
        sum += inv;
    }
    let inv_sum = 1.0 / sum;
    for w in ivp.iter_mut() {
        *w *= inv_sum;
    }
    let mut var = 0.0;
    for (a, &ia) in indices.iter().enumerate() {
        let wa = ivp[a];
        let row = &cov[ia];
        var += wa * wa * row[ia];
        for (b, &ib) in indices.iter().enumerate().skip(a + 1) {
            var += 2.0 * wa * row[ib] * ivp[b];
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
///
/// Precomputes the portfolio covariance block `S_PP` and cross-covariance block `S_PC` via
/// two batched `faer` SIMD GEMMs and evaluates exact `(N + 1)` Ledoit-Wolf shrinkage per
/// candidate in `O(T + N)` time without cloning or allocating `(N + 1) x (N + 1)` matrices.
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
    let n_cands = candidates.n_assets();
    if t < 2 {
        return Err(KeelError::InsufficientData {
            required: 2,
            actual: t,
            context: "marginal_hedge_scanner",
        });
    }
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

    let t_f = t as f64;
    let inv_t = 1.0 / t_f;
    let n_f = n as f64;

    // Center portfolio returns into contiguous Mat (T x N) and record per-day squared norms.
    let p_means = column_means(&portfolio_returns.returns, n);
    let base_mean_daily: f64 = p_means
        .iter()
        .zip(current_weights.iter())
        .map(|(m, w)| m * w)
        .sum();

    let mut x_p = Mat::<f64>::zeros(t, n);
    let mut p_row_norm2 = vec![0.0; t];
    let mut p_row_norm4_sum = 0.0;
    for (r, row) in portfolio_returns.returns.iter().enumerate() {
        let mut norm2 = 0.0;
        for (c, (&val, &m)) in row.iter().zip(p_means.iter()).enumerate() {
            let d = val - m;
            x_p.write(r, c, d);
            norm2 += d * d;
        }
        p_row_norm2[r] = norm2;
        p_row_norm4_sum += norm2 * norm2;
    }

    // Center candidate returns into contiguous Mat (T x C).
    let c_means = column_means(&candidates.returns, n_cands);
    let mut x_c = Mat::<f64>::zeros(t, n_cands);
    for (r, row) in candidates.returns.iter().enumerate() {
        for (c, (&val, &m)) in row.iter().zip(c_means.iter()).enumerate() {
            x_c.write(r, c, val - m);
        }
    }

    // Two batched SIMD GEMMs compute S_PP (N x N) and S_PC (N x C) for all candidates at once.
    let gram_pp = x_p.transpose() * &x_p;
    let gram_pc = x_p.transpose() * &x_c;

    // Extract invariant portfolio covariance statistics once.
    let mut diag_pp = vec![0.0; n];
    let mut trace_pp = 0.0;
    let mut off_diag_frob_sq_pp = 0.0;
    let mut diag_sq_pp = 0.0;
    let mut w_spp_w = 0.0;
    for i in 0..n {
        let d_ii = gram_pp.read(i, i) * inv_t;
        diag_pp[i] = d_ii;
        trace_pp += d_ii;
        diag_sq_pp += d_ii * d_ii;
        let wi = current_weights[i];
        w_spp_w += wi * wi * d_ii;
        for (j, &wj) in current_weights.iter().enumerate().skip(i + 1) {
            let s_ij = gram_pp.read(i, j) * inv_t;
            off_diag_frob_sq_pp += 2.0 * s_ij * s_ij;
            w_spp_w += 2.0 * wi * wj * s_ij;
        }
    }
    let frob_sq_pp = off_diag_frob_sq_pp + diag_sq_pp;
    let w_l2_sq: f64 = current_weights.iter().map(|w| w * w).sum();

    // Base Ledoit-Wolf shrunk portfolio variance.
    let mu_0 = trace_pp / n_f;
    let d2_0 = (off_diag_frob_sq_pp
        + diag_pp
            .iter()
            .map(|&d| (d - mu_0) * (d - mu_0))
            .sum::<f64>())
        / n_f;
    let b2_0 = ((p_row_norm4_sum - t_f * frob_sq_pp).max(0.0) / (t_f * t_f * n_f)).min(d2_0);
    let delta_0 = if d2_0 <= 1e-18 {
        0.0
    } else {
        (b2_0 / d2_0).clamp(0.0, 1.0)
    };
    let base_var_daily = ((1.0 - delta_0) * w_spp_w + delta_0 * mu_0 * w_l2_sq).max(1e-18);
    let base_var_ann = base_var_daily * annualization_factor;
    let base_vol_ann = base_var_ann.sqrt();
    let base_sharpe =
        (base_mean_daily * annualization_factor - risk_free_rate_annual) / base_vol_ann;

    let n1_f = (n + 1) as f64;
    let oma = 1.0 - slice_weight;
    let oma2 = oma * oma;
    let a2 = slice_weight * slice_weight;
    let two_a_oma = 2.0 * slice_weight * oma;
    let cand_indices: Vec<usize> = (0..n_cands).collect();

    let eval_candidate = |c_idx: usize| -> HedgeCandidateResult {
        // Compute candidate variance s_cc and augmented sum_t ||x_aug,t||_2^4 in one O(T) pass.
        let mut s_cc_sum = 0.0;
        let mut row_norm4_1 = 0.0;
        for (r, &p_n2) in p_row_norm2.iter().enumerate() {
            let xc = x_c.read(r, c_idx);
            let xc2 = xc * xc;
            s_cc_sum += xc2;
            let aug_n2 = p_n2 + xc2;
            row_norm4_1 += aug_n2 * aug_n2;
        }
        let s_cc = s_cc_sum * inv_t;

        // Compute w^T s_Pc and ||s_Pc||_2^2 in one O(N) pass from precomputed gram_pc.
        let mut w_s_pc = 0.0;
        let mut s_pc_norm2 = 0.0;
        for (i, &wi) in current_weights.iter().enumerate() {
            let s_ic = gram_pc.read(i, c_idx) * inv_t;
            w_s_pc += wi * s_ic;
            s_pc_norm2 += s_ic * s_ic;
        }

        // Exact (N + 1)-asset Ledoit-Wolf shrinkage scalars.
        let mu_1 = (trace_pp + s_cc) / n1_f;
        let frob_sq_1 = frob_sq_pp + 2.0 * s_pc_norm2 + s_cc * s_cc;
        let diag_diff_sum: f64 = diag_pp.iter().map(|&d| (d - mu_1) * (d - mu_1)).sum();
        let d2_1 = (off_diag_frob_sq_pp
            + diag_diff_sum
            + 2.0 * s_pc_norm2
            + (s_cc - mu_1) * (s_cc - mu_1))
            / n1_f;
        let b2_1 = ((row_norm4_1 - t_f * frob_sq_1).max(0.0) / (t_f * t_f * n1_f)).min(d2_1);
        let delta_1 = if d2_1 <= 1e-18 {
            0.0
        } else {
            (b2_1 / d2_1).clamp(0.0, 1.0)
        };

        // Exact quadratic form w'^T Sigma_aug w'.
        let quad_s = oma2 * w_spp_w + two_a_oma * w_s_pc + a2 * s_cc;
        let quad_i = mu_1 * (oma2 * w_l2_sq + a2);
        let new_var_daily = ((1.0 - delta_1) * quad_s + delta_1 * quad_i).max(1e-18);
        let new_var_ann = new_var_daily * annualization_factor;
        let new_vol_ann = new_var_ann.sqrt();

        let new_mean_daily = oma * base_mean_daily + slice_weight * c_means[c_idx];
        let new_sharpe =
            (new_mean_daily * annualization_factor - risk_free_rate_annual) / new_vol_ann;

        let corr_denom = (w_spp_w * s_cc).max(0.0).sqrt();
        let corr_to_port = if corr_denom <= 1e-18 {
            0.0
        } else {
            (w_s_pc / corr_denom).clamp(-1.0, 1.0)
        };

        HedgeCandidateResult {
            ticker: candidates.tickers[c_idx].clone(),
            correlation_to_portfolio: corr_to_port,
            base_vol_annualized: base_vol_ann,
            new_vol_annualized: new_vol_ann,
            vol_reduction: base_vol_ann - new_vol_ann,
            variance_reduction_per_dollar: (base_var_ann - new_var_ann) / slice_weight,
            sharpe_delta: new_sharpe - base_sharpe,
            base_sharpe,
            new_sharpe,
        }
    };

    #[cfg(feature = "parallel")]
    let mut results: Vec<HedgeCandidateResult> = cand_indices
        .par_iter()
        .map(|&idx| eval_candidate(idx))
        .collect();

    #[cfg(not(feature = "parallel"))]
    let mut results: Vec<HedgeCandidateResult> = cand_indices
        .iter()
        .map(|&idx| eval_candidate(idx))
        .collect();

    // Rank best hedges first (highest variance reduction per dollar added).
    results.sort_by(|a, b| {
        b.variance_reduction_per_dollar
            .partial_cmp(&a.variance_reduction_per_dollar)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    Ok(results)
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
    let mut max_w = match &req.max_weights {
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

    if let Some(inst) = &req.instrument_types {
        if inst.len() != n {
            return Err(KeelError::DimensionMismatch {
                expected: n,
                actual: inst.len(),
                context: "RebalanceRequest.instrument_types",
            });
        }
    }
    if let Some(groups) = &req.asset_groups {
        if groups.len() != n {
            return Err(KeelError::DimensionMismatch {
                expected: n,
                actual: groups.len(),
                context: "RebalanceRequest.asset_groups",
            });
        }
    }
    if let Some(c) = &req.constraints {
        if let Some(cap) = c.max_single_asset_weight {
            if cap <= 0.0 || !cap.is_finite() {
                return Err(KeelError::InvalidParameter(
                    "constraints.max_single_asset_weight must be positive".into(),
                ));
            }
            for w_cap in &mut max_w {
                *w_cap = w_cap.min(cap);
            }
        }
        if let Some(vol_cap) = c.effective_max_vol() {
            if vol_cap <= 0.0 || !vol_cap.is_finite() {
                return Err(KeelError::InvalidParameter(
                    "constraints max_portfolio_vol_annualized must be positive".into(),
                ));
            }
        }
    }

    // Aggregate current holdings per asset, build account table, and validate lots.
    let mut current_values = vec![0.0; n];
    let mut account_index_map: HashMap<String, usize> = HashMap::new();
    let mut accounts: Vec<AccountMeta> = Vec::new();
    let mut lot_account_idx: Vec<usize> = Vec::with_capacity(req.tax_lots.len());

    fn get_or_insert_account(
        map: &mut HashMap<String, usize>,
        accounts: &mut Vec<AccountMeta>,
        id: &str,
        status: AccountTaxStatus,
    ) -> usize {
        if let Some(&idx) = map.get(id) {
            idx
        } else {
            let idx = accounts.len();
            map.insert(id.to_string(), idx);
            accounts.push(AccountMeta {
                id: id.to_string(),
                tax_status: status,
                incoming_cash: 0.0,
            });
            idx
        }
    }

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
        let acc_id = lot.account_id.as_deref().unwrap_or("default");
        let acc_status = lot.tax_status.unwrap_or(AccountTaxStatus::Taxable);
        let acc_idx =
            get_or_insert_account(&mut account_index_map, &mut accounts, acc_id, acc_status);
        lot_account_idx.push(acc_idx);
        current_values[lot.asset_index] += lot.market_value;
    }

    if let Some(entries) = &req.account_incoming_cash {
        for (idx, entry) in entries.iter().enumerate() {
            if entry.cash < 0.0 || !entry.cash.is_finite() {
                return Err(KeelError::InvalidParameter(format!(
                    "account_incoming_cash[{idx}].cash must be non-negative and finite"
                )));
            }
            let status = entry.tax_status.unwrap_or(AccountTaxStatus::Taxable);
            let acc_idx = get_or_insert_account(
                &mut account_index_map,
                &mut accounts,
                &entry.account_id,
                status,
            );
            accounts[acc_idx].incoming_cash += entry.cash;
        }
    } else {
        if accounts.is_empty() {
            get_or_insert_account(
                &mut account_index_map,
                &mut accounts,
                "default",
                AccountTaxStatus::Taxable,
            );
        }
        // Route top-level `incoming_cash` into the first taxable account (or account 0 if all sheltered).
        let target_acc = accounts
            .iter()
            .position(|a| a.tax_status == AccountTaxStatus::Taxable)
            .unwrap_or(0);
        accounts[target_acc].incoming_cash += req.incoming_cash;
    }

    let total_existing: f64 = current_values.iter().sum();
    let total_incoming: f64 = accounts.iter().map(|a| a.incoming_cash).sum();
    let total_value = total_existing + total_incoming;
    if total_value <= 1e-9 {
        return Err(KeelError::InvalidParameter(
            "total portfolio value (holdings + incoming_cash) must be positive".into(),
        ));
    }

    // Pass 1: Solve full continuous QP/SOCP.
    let frozen = vec![false; n];
    let mut plan = solve_rebalance_qp(
        cov,
        req,
        &current_values,
        &accounts,
        &lot_account_idx,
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
                &accounts,
                &lot_account_idx,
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

#[derive(Debug, Clone)]
struct AccountMeta {
    id: String,
    tax_status: AccountTaxStatus,
    incoming_cash: f64,
}

#[allow(clippy::too_many_arguments)]
fn solve_rebalance_qp(
    cov: &CovarianceEstimate,
    req: &RebalanceRequest,
    current_values: &[f64],
    accounts: &[AccountMeta],
    lot_account_idx: &[usize],
    total_value: f64,
    min_w: &[f64],
    max_w: &[f64],
    frozen: &[bool],
) -> Result<RebalancePlan> {
    let n = cov.n_assets();
    let n_acct = accounts.len();
    let m = req.tax_lots.len();
    // Variables:
    //   [0..n)                        -> w_i (total post-rebalance portfolio weights)
    //   [n .. n + n_acct * n)         -> buy_{a, i} (buy fraction of total_value in account a)
    //   [sell_offset .. sell_offset+m)-> sell_l (lot sell fraction of total_value)
    let sell_offset = n + n_acct * n;
    let n_vars = sell_offset + m;
    let buy_var = |a: usize, i: usize| -> usize { n + a * n + i };

    // Annualize covariance for O(0.01–0.25) Hessian scaling.
    let ann = cov.annualization_factor;
    let sigma_ann: Vec<Vec<f64>> = cov
        .matrix
        .iter()
        .map(|row| row.iter().map(|&v| v * ann).collect())
        .collect();

    // Build upper-triangular CSC for P directly column-by-column (already sorted, zero sorting).
    let mut p_colptr = Vec::with_capacity(n_vars + 1);
    let mut p_rowval = Vec::with_capacity(n * (n + 1) / 2);
    let mut p_nzval = Vec::with_capacity(n * (n + 1) / 2);
    p_colptr.push(0);
    for j in 0..n {
        for (i, row_sigma) in sigma_ann.iter().enumerate().take(j + 1) {
            let val = 2.0 * row_sigma[j];
            if val.abs() > 0.0 || i == j {
                p_rowval.push(i);
                p_nzval.push(val);
            }
        }
        p_colptr.push(p_rowval.len());
    }
    for _ in n..n_vars {
        p_colptr.push(p_rowval.len());
    }
    let p_mat = CscMatrix::new(n_vars, n_vars, p_colptr, p_rowval, p_nzval);

    // Pre-group lot indices by asset and by account to avoid O(N * M) scans.
    let mut lots_by_asset: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut lots_by_account: Vec<Vec<usize>> = vec![Vec::new(); n_acct];
    for (l, lot) in req.tax_lots.iter().enumerate() {
        lots_by_asset[lot.asset_index].push(l);
        lots_by_account[lot_account_idx[l]].push(l);
    }

    // Linear objective q: -2 * Sigma_ann * w_target for w, plus tiny turnover & tax tie-breaker
    // so incoming cash & tax-sheltered 401k/IRA lots are strictly preferred over taxable gains.
    let mut q = vec![0.0; n_vars];
    for i in 0..n {
        let mut dot = 0.0;
        for j in 0..n {
            dot += sigma_ann[i][j] * req.target_weights[j];
        }
        q[i] = -2.0 * dot;
        for a in 0..n_acct {
            q[buy_var(a, i)] = 1e-7;
        }
    }
    for (l, lot) in req.tax_lots.iter().enumerate() {
        let tax_status = accounts[lot_account_idx[l]].tax_status;
        if tax_status.is_tax_sheltered() {
            // $0 tax inside 401k / IRA -> smaller tie-breaker than taxable gains.
            q[sell_offset + l] = 5e-8;
        } else {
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
            q[sell_offset + l] = 1e-7 + 1e-6 * rate * gain_ratio.max(-1.0);
        }
    }

    // Build constraints A x + s = b.
    // Section 1: ZeroCone (equalities)
    let mut a_triplets: Vec<(usize, usize, f64)> = Vec::with_capacity((4 + 2 * n_acct) * n + 5 * m);
    let mut b_vec: Vec<f64> = Vec::with_capacity((3 + n_acct) * n + 2 * m + n_acct + 4);
    let mut row = 0usize;

    // Eq 0: sum(w_i) = 1.0
    for i in 0..n {
        a_triplets.push((row, i, 1.0));
    }
    b_vec.push(1.0);
    row += 1;

    // Eq 1..N: w_i - sum_a buy_{a, i} + sum_{l in lots(i)} sell_l = current_values[i] / total_value
    for (i, &cur_val) in current_values.iter().enumerate() {
        a_triplets.push((row, i, 1.0));
        for a in 0..n_acct {
            a_triplets.push((row, buy_var(a, i), -1.0));
        }
        for &l in &lots_by_asset[i] {
            a_triplets.push((row, sell_offset + l, 1.0));
        }
        b_vec.push(cur_val / total_value);
        row += 1;
    }

    // Multi-account cash conservation (for a in 0..n_acct-1; the last account is linearly implied
    // by Eq 0 + Eq 1..N so the equality matrix stays strictly full row-rank).
    if n_acct >= 2 {
        for (a, acc) in accounts.iter().enumerate().take(n_acct - 1) {
            for i in 0..n {
                a_triplets.push((row, buy_var(a, i), 1.0));
            }
            for &l in &lots_by_account[a] {
                a_triplets.push((row, sell_offset + l, -1.0));
            }
            b_vec.push(acc.incoming_cash / total_value);
            row += 1;
        }
    }

    // Frozen assets & policy buy/sell compliance restrictions (e.g., ETF-only buys, restricted tickers).
    for i in 0..n {
        let ticker = &cov.tickers[i];
        let inst_type = req
            .instrument_types
            .as_ref()
            .map(|v| v[i])
            .unwrap_or(InstrumentType::Etf);
        let policy_no_buy = req
            .constraints
            .as_ref()
            .map(|c| !c.can_buy(ticker, inst_type))
            .unwrap_or(false);
        let policy_no_sell = req
            .constraints
            .as_ref()
            .map(|c| !c.can_sell(ticker))
            .unwrap_or(false);

        if frozen[i] || policy_no_buy {
            for a in 0..n_acct {
                a_triplets.push((row, buy_var(a, i), 1.0));
                b_vec.push(0.0);
                row += 1;
            }
        }
        if frozen[i] || policy_no_sell {
            for &l in &lots_by_asset[i] {
                a_triplets.push((row, sell_offset + l, 1.0));
                b_vec.push(0.0);
                row += 1;
            }
        }
    }
    let n_eq = row;

    // Section 2: NonnegativeCone (inequalities A x <= b)
    // Weight lower & upper bounds: -w_i <= -min_w[i], w_i <= max_w[i]
    for i in 0..n {
        let cur_w = current_values[i] / total_value;
        let policy_no_sell = req
            .constraints
            .as_ref()
            .map(|c| !c.can_sell(&cov.tickers[i]))
            .unwrap_or(false);
        let eff_max = if frozen[i] || policy_no_sell {
            max_w[i].max(cur_w)
        } else {
            max_w[i]
        };
        let eff_min = if frozen[i] {
            min_w[i].min(cur_w)
        } else {
            min_w[i]
        };
        a_triplets.push((row, i, -1.0));
        b_vec.push(-eff_min);
        row += 1;

        a_triplets.push((row, i, 1.0));
        b_vec.push(eff_max);
        row += 1;
    }

    // Group / asset-class allocation bands: min_weight <= sum_{i in group} w_i <= max_weight.
    if let (Some(c), Some(groups)) = (&req.constraints, &req.asset_groups) {
        for band in &c.allocation_bands {
            let idxs: Vec<usize> = groups
                .iter()
                .enumerate()
                .filter(|(_, g)| g.eq_ignore_ascii_case(&band.group))
                .map(|(i, _)| i)
                .collect();
            if idxs.is_empty() {
                continue;
            }
            for &i in &idxs {
                a_triplets.push((row, i, -1.0));
            }
            b_vec.push(-band.min_weight);
            row += 1;

            for &i in &idxs {
                a_triplets.push((row, i, 1.0));
            }
            b_vec.push(band.max_weight);
            row += 1;
        }
    }

    // Buy non-negativity: -buy_{a, i} <= 0
    for a in 0..n_acct {
        for i in 0..n {
            a_triplets.push((row, buy_var(a, i), -1.0));
            b_vec.push(0.0);
            row += 1;
        }
    }

    // Lot sell bounds: 0 <= sell_l <= lot.market_value / total_value
    for (l, lot) in req.tax_lots.iter().enumerate() {
        a_triplets.push((row, sell_offset + l, -1.0));
        b_vec.push(0.0);
        row += 1;

        a_triplets.push((row, sell_offset + l, 1.0));
        b_vec.push(lot.market_value / total_value);
        row += 1;
    }

    // Optional short-term realized gain cap (taxable accounts only!).
    if let Some(max_st) = req.max_short_term_gain {
        let mut has_st = false;
        for (l, lot) in req.tax_lots.iter().enumerate() {
            if !accounts[lot_account_idx[l]].tax_status.is_tax_sheltered()
                && !lot.is_long_term
                && lot.market_value > 1e-12
            {
                let gain_ratio = (lot.market_value - lot.cost_basis) / lot.market_value;
                a_triplets.push((row, sell_offset + l, gain_ratio));
                has_st = true;
            }
        }
        if has_st {
            b_vec.push(max_st / total_value);
            row += 1;
        }
    }

    // Optional long-term realized gain cap (taxable accounts only!).
    if let Some(max_lt) = req.max_long_term_gain {
        let mut has_lt = false;
        for (l, lot) in req.tax_lots.iter().enumerate() {
            if !accounts[lot_account_idx[l]].tax_status.is_tax_sheltered()
                && lot.is_long_term
                && lot.market_value > 1e-12
            {
                let gain_ratio = (lot.market_value - lot.cost_basis) / lot.market_value;
                a_triplets.push((row, sell_offset + l, gain_ratio));
                has_lt = true;
            }
        }
        if has_lt {
            b_vec.push(max_lt / total_value);
            row += 1;
        }
    }

    // Optional total tax bill cap (taxable accounts only!).
    if let Some(max_tax) = req.max_total_tax {
        let mut has_any = false;
        for (l, lot) in req.tax_lots.iter().enumerate() {
            if !accounts[lot_account_idx[l]].tax_status.is_tax_sheltered()
                && lot.market_value > 1e-12
            {
                let gain_ratio = (lot.market_value - lot.cost_basis) / lot.market_value;
                let rate = if lot.is_long_term {
                    req.long_term_tax_rate
                } else {
                    req.short_term_tax_rate
                };
                a_triplets.push((row, sell_offset + l, rate * gain_ratio));
                has_any = true;
            }
        }
        if has_any {
            b_vec.push(max_tax / total_value);
            row += 1;
        }
    }

    let n_ineq = row - n_eq;

    // Section 3 (optional): Second-Order Cone for hard annualized volatility ceiling
    // ||L^T w||_2 <= max_vol  <==>  [max_vol; L^T w] in SecondOrderConeT(n + 1).
    let mut cones = vec![
        SupportedConeT::ZeroConeT(n_eq),
        SupportedConeT::NonnegativeConeT(n_ineq),
    ];
    if let Some(max_vol) = req.constraints.as_ref().and_then(|c| c.effective_max_vol()) {
        let mut s_mat = Mat::from_fn(n, n, |r, c| sigma_ann[r][c]);
        let chol = match s_mat.cholesky(Side::Lower) {
            Ok(c) => c,
            Err(_) => {
                for i in 0..n {
                    let diag = s_mat.read(i, i);
                    s_mat.write(i, i, diag + 1e-12);
                }
                s_mat.cholesky(Side::Lower).map_err(|_| {
                    KeelError::NumericalError(
                        "annualized covariance matrix is not positive definite for SOCP vol cap"
                            .into(),
                    )
                })?
            }
        };
        let l_mat = chol.compute_l();
        b_vec.push(max_vol);
        row += 1;
        for k in 0..n {
            for j in k..n {
                let l_jk = l_mat.read(j, k);
                if l_jk.abs() > 0.0 {
                    a_triplets.push((row, j, -l_jk));
                }
            }
            b_vec.push(0.0);
            row += 1;
        }
        cones.push(SupportedConeT::SecondOrderConeT(n + 1));
    }

    let a_mat = triplets_to_csc(row, n_vars, &a_triplets);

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

    // Extract lot sales and taxable realized gains (sheltered accounts incur $0 taxable gain).
    let mut lot_sales = Vec::new();
    let mut realized_st = 0.0;
    let mut realized_lt = 0.0;
    let mut acct_asset_sells = vec![vec![0.0; n]; n_acct];
    for (l, lot) in req.tax_lots.iter().enumerate() {
        let sell_dollars = (x[sell_offset + l] * total_value).max(0.0);
        let acc_idx = lot_account_idx[l];
        let acc = &accounts[acc_idx];
        acct_asset_sells[acc_idx][lot.asset_index] += sell_dollars;
        if sell_dollars > 1e-4 && lot.market_value > 1e-12 {
            let realized_gain = if acc.tax_status.is_tax_sheltered() {
                0.0
            } else {
                let gain_ratio = (lot.market_value - lot.cost_basis) / lot.market_value;
                sell_dollars * gain_ratio
            };
            if !acc.tax_status.is_tax_sheltered() {
                if lot.is_long_term {
                    realized_lt += realized_gain;
                } else {
                    realized_st += realized_gain;
                }
            }
            lot_sales.push(LotSale {
                lot_id: lot.lot_id.clone(),
                account_id: lot.account_id.clone().or_else(|| Some(acc.id.clone())),
                tax_status: acc.tax_status,
                asset_index: lot.asset_index,
                ticker: cov.tickers[lot.asset_index].clone(),
                sell_dollars,
                realized_gain,
                is_long_term: lot.is_long_term,
            });
        }
    }

    // Extract concrete account-by-account trade tickets.
    let mut account_trades = Vec::new();
    for (a, acc) in accounts.iter().enumerate() {
        for i in 0..n {
            let buy_dollars = (x[buy_var(a, i)] * total_value).max(0.0);
            let sell_dollars = acct_asset_sells[a][i];
            if buy_dollars > 1e-2 || sell_dollars > 1e-2 {
                account_trades.push(AccountAssetTrade {
                    account_id: acc.id.clone(),
                    tax_status: acc.tax_status,
                    ticker: cov.tickers[i].clone(),
                    buy_dollars,
                    sell_dollars,
                    net_trade_dollars: buy_dollars - sell_dollars,
                });
            }
        }
    }

    let estimated_tax =
        realized_st * req.short_term_tax_rate + realized_lt * req.long_term_tax_rate;

    // Extract per-asset net trades (aggregated across accounts).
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

    // Tracking error & realized portfolio volatility.
    let diff: Vec<f64> = optimal_weights
        .iter()
        .zip(req.target_weights.iter())
        .map(|(w, wt)| w - wt)
        .collect();
    let tracking_error_annualized = quadratic_form(&sigma_ann, &diff).max(0.0).sqrt();
    let portfolio_vol_annualized = quadratic_form(&sigma_ann, &optimal_weights).max(0.0).sqrt();

    Ok(RebalancePlan {
        total_portfolio_value: total_value,
        optimal_weights,
        trades,
        account_trades,
        lot_sales,
        realized_short_term_gain: realized_st,
        realized_long_term_gain: realized_lt,
        estimated_tax,
        tracking_error_annualized,
        portfolio_vol_annualized,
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
