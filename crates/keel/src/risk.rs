use faer::prelude::SpSolverLstsq;
use faer::{Mat, Side};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rand_distr::{ChiSquared, StandardNormal};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::data::{CovarianceEstimate, ReturnMatrix, DEFAULT_ANNUALIZATION_FACTOR};
use crate::error::{KeelError, Result};

/// Per-holding Dollar Weight vs. Risk Contribution breakdown.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssetRiskContribution {
    pub ticker: String,
    /// Portfolio dollar weight `w_i`.
    pub dollar_weight: f64,
    /// Share of total portfolio volatility `RiskShare_i = (w_i * MCTR_i) / sigma_p`. Sums to 1.0.
    pub risk_share: f64,
    /// Annualized Marginal Contribution to Risk `MCTR_i`.
    pub mctr_annualized: f64,
    /// Annualized Component Risk `w_i * MCTR_i`. Sums to `portfolio_vol_annualized`.
    pub component_vol_annualized: f64,
    /// Standalone annualized volatility of asset `i`.
    pub standalone_vol_annualized: f64,
}

/// Output of Module 4: Dollar Weight vs. Risk Contribution.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RiskContributionReport {
    pub portfolio_vol_daily: f64,
    pub portfolio_vol_annualized: f64,
    /// Weighted average standalone vol divided by portfolio vol (`>= 1.0` for long-only).
    pub diversification_ratio: f64,
    pub contributions: Vec<AssetRiskContribution>,
}

/// Configuration for Multivariate Student-t Monte Carlo CVaR.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StudentTCvarConfig {
    /// Confidence level in `(0, 1)` (e.g., `0.95` for worst 5% tail).
    pub confidence: f64,
    /// Degrees of freedom `nu > 2.0` (lower = fatter tails; default `5.0`).
    pub degrees_of_freedom: f64,
    /// Number of Monte Carlo simulation paths (default `50_000`).
    pub n_simulations: usize,
    /// Holding horizon in trading periods (default `1` day).
    pub horizon_days: usize,
    /// Optional deterministic RNG seed for reproducible results.
    pub seed: Option<u64>,
}

impl Default for StudentTCvarConfig {
    fn default() -> Self {
        Self {
            confidence: 0.95,
            degrees_of_freedom: 5.0,
            n_simulations: 50_000,
            horizon_days: 1,
            seed: Some(42),
        }
    }
}

/// Output of Module 5: Tail Risk via Value-at-Risk (VaR) and Conditional VaR (Expected Shortfall).
///
/// Loss metrics (`var`, `cvar`, `worst_loss`, `max_drawdown`) are expressed as positive fractions
/// (e.g., `0.032` = 3.2% loss).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CvarReport {
    pub confidence: f64,
    /// Value-at-Risk (loss quantile at `confidence`).
    pub var: f64,
    /// Conditional Value-at-Risk / Expected Shortfall (mean loss in worst `1 - confidence` tail).
    pub cvar: f64,
    /// Worst observed or simulated period loss.
    pub worst_loss: f64,
    /// Mean period return.
    pub mean_return: f64,
    /// Maximum peak-to-trough drawdown (populated for historical mode; `None` for Monte Carlo).
    pub max_drawdown: Option<f64>,
    pub sample_size: usize,
}

/// Regression snapshot for a single window (or full sample) of Factor Exposure OLS.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FactorRegressionSnapshot {
    pub date: Option<i32>,
    /// Daily regression intercept (alpha).
    pub alpha_daily: f64,
    /// Annualized alpha (`alpha_daily * annualization_factor`).
    pub alpha_annualized: f64,
    /// Factor betas aligned with `factor_names`.
    pub betas: Vec<f64>,
    pub r_squared: f64,
    pub adj_r_squared: f64,
    /// Annualized volatility of regression residuals (idiosyncratic risk).
    pub idiosyncratic_vol_annualized: f64,
}

/// Output of Module 6: Factor Exposure Regression (full-sample + rolling OLS).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FactorExposureReport {
    pub factor_names: Vec<String>,
    pub full_sample: FactorRegressionSnapshot,
    pub rolling_window: usize,
    pub rolling: Vec<FactorRegressionSnapshot>,
}

/// Module 4: Dollar Weight vs. Risk Contribution (MCTR & Percentage Risk Share).
pub fn risk_contribution(
    cov: &CovarianceEstimate,
    weights: &[f64],
) -> Result<RiskContributionReport> {
    cov.validate()?;
    let n = cov.n_assets();
    if weights.len() != n {
        return Err(KeelError::DimensionMismatch {
            expected: n,
            actual: weights.len(),
            context: "risk_contribution weights",
        });
    }
    if weights.iter().any(|w| !w.is_finite()) {
        return Err(KeelError::InvalidParameter("weights must be finite".into()));
    }

    // Sigma * w
    let mut sigma_w = vec![0.0; n];
    for (i, row) in cov.matrix.iter().enumerate() {
        sigma_w[i] = row.iter().zip(weights.iter()).map(|(c, w)| c * w).sum();
    }

    let port_var_daily: f64 = weights
        .iter()
        .zip(sigma_w.iter())
        .map(|(w, sw)| w * sw)
        .sum();
    if port_var_daily <= 1e-18 || !port_var_daily.is_finite() {
        return Err(KeelError::NumericalError(
            "portfolio variance is non-positive or zero".into(),
        ));
    }

    let port_vol_daily = port_var_daily.sqrt();
    let ann_scale = cov.annualization_factor.sqrt();
    let port_vol_ann = port_vol_daily * ann_scale;

    let mut weighted_standalone_vol = 0.0;
    let mut contributions = Vec::with_capacity(n);

    for i in 0..n {
        let mctr_daily = sigma_w[i] / port_vol_daily;
        let mctr_ann = mctr_daily * ann_scale;
        let comp_vol_ann = weights[i] * mctr_ann;
        let risk_share = (weights[i] * mctr_daily) / port_vol_daily;
        let standalone_vol_ann = cov.matrix[i][i].max(0.0).sqrt() * ann_scale;
        weighted_standalone_vol += weights[i].abs() * standalone_vol_ann;

        contributions.push(AssetRiskContribution {
            ticker: cov.tickers[i].clone(),
            dollar_weight: weights[i],
            risk_share,
            mctr_annualized: mctr_ann,
            component_vol_annualized: comp_vol_ann,
            standalone_vol_annualized: standalone_vol_ann,
        });
    }

    let diversification_ratio = weighted_standalone_vol / port_vol_ann;

    Ok(RiskContributionReport {
        portfolio_vol_daily: port_vol_daily,
        portfolio_vol_annualized: port_vol_ann,
        diversification_ratio,
        contributions,
    })
}

/// Module 5A: Historical Simulation VaR & CVaR (Expected Shortfall).
///
/// Works seamlessly on either static-holdings backtested returns or Time-Weighted Returns (TWR).
pub fn historical_cvar(portfolio_returns: &[f64], confidence: f64) -> Result<CvarReport> {
    if portfolio_returns.len() < 2 {
        return Err(KeelError::InsufficientData {
            required: 2,
            actual: portfolio_returns.len(),
            context: "historical_cvar",
        });
    }
    if !(0.0..1.0).contains(&confidence) {
        return Err(KeelError::InvalidParameter(
            "confidence must be strictly between 0 and 1".into(),
        ));
    }
    if portfolio_returns.iter().any(|r| !r.is_finite()) {
        return Err(KeelError::NumericalError(
            "non-finite portfolio return in historical_cvar".into(),
        ));
    }

    // Compute peak-to-trough max drawdown on the chronological series.
    let mut wealth = 1.0_f64;
    let mut peak = 1.0_f64;
    let mut max_dd = 0.0_f64;
    for &r in portfolio_returns {
        wealth *= 1.0 + r;
        if wealth > peak {
            peak = wealth;
        }
        if peak > 0.0 {
            let dd = (peak - wealth) / peak;
            if dd > max_dd {
                max_dd = dd;
            }
        }
    }

    let mut report = summarize_tail_losses(portfolio_returns, confidence);
    report.max_drawdown = Some(max_dd);
    Ok(report)
}

/// Module 5B: Parametric / Monte Carlo Multivariate Student-t CVaR (Expected Shortfall).
///
/// Captures fat tails and joint crash dynamics better than a Gaussian model.
pub fn student_t_cvar(
    mean_returns: &[f64],
    cov: &CovarianceEstimate,
    weights: &[f64],
    config: &StudentTCvarConfig,
) -> Result<CvarReport> {
    cov.validate()?;
    let n = cov.n_assets();
    if mean_returns.len() != n {
        return Err(KeelError::DimensionMismatch {
            expected: n,
            actual: mean_returns.len(),
            context: "student_t_cvar mean_returns",
        });
    }
    if weights.len() != n {
        return Err(KeelError::DimensionMismatch {
            expected: n,
            actual: weights.len(),
            context: "student_t_cvar weights",
        });
    }
    if !(0.0..1.0).contains(&config.confidence) {
        return Err(KeelError::InvalidParameter(
            "confidence must be strictly between 0 and 1".into(),
        ));
    }
    if config.degrees_of_freedom <= 2.0 || !config.degrees_of_freedom.is_finite() {
        return Err(KeelError::InvalidParameter(
            "degrees_of_freedom must be > 2.0 for finite variance".into(),
        ));
    }
    if config.n_simulations < 100 {
        return Err(KeelError::InvalidParameter(
            "n_simulations must be at least 100".into(),
        ));
    }
    if config.horizon_days == 0 {
        return Err(KeelError::InvalidParameter(
            "horizon_days must be at least 1".into(),
        ));
    }

    // Scale matrix Psi = ((nu - 2) / nu) * Sigma so Cov(X) == Sigma.
    let nu = config.degrees_of_freedom;
    let scale = (nu - 2.0) / nu;
    let mut psi = Mat::from_fn(n, n, |r, c| cov.matrix[r][c] * scale);

    // Cholesky decomposition with small diagonal jitter fallback if nearly singular.
    let chol = match psi.cholesky(Side::Lower) {
        Ok(c) => c,
        Err(_) => {
            for i in 0..n {
                let diag = psi.read(i, i);
                psi.write(i, i, diag + 1e-12);
            }
            psi.cholesky(Side::Lower).map_err(|_| {
                KeelError::NumericalError(
                    "covariance matrix is not positive definite for Cholesky decomposition".into(),
                )
            })?
        }
    };

    let l_mat = chol.compute_l();
    // Precompute w_l = L^T * w so w^T L z = w_l^T z (exact linear projection of multivariate t).
    let mut w_l = vec![0.0; n];
    for (j, w_lj) in w_l.iter_mut().enumerate() {
        let mut acc = 0.0;
        for (i, &wi) in weights.iter().enumerate().skip(j) {
            acc += l_mat.read(i, j) * wi;
        }
        *w_lj = acc;
    }
    let port_mean: f64 = mean_returns
        .iter()
        .zip(weights.iter())
        .map(|(m, w)| m * w)
        .sum();

    let base_seed = config.seed.unwrap_or(0x5EED_CAFE_1234_5678);
    let horizon = config.horizon_days;
    let n_sims = config.n_simulations;

    // Partition into deterministic chunks for parallel or sequential execution.
    let chunk_size = 4_096usize;
    let n_chunks = n_sims.div_ceil(chunk_size);
    let chunk_indices: Vec<usize> = (0..n_chunks).collect();

    let run_chunk = |chunk_id: usize| -> Vec<f64> {
        let start = chunk_id * chunk_size;
        let count = (n_sims - start).min(chunk_size);
        let mut rng = SmallRng::seed_from_u64(
            base_seed.wrapping_add((chunk_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
        );
        let chi_sq = ChiSquared::new(nu).expect("nu > 2.0 validated");
        let mut out = Vec::with_capacity(count);

        for _ in 0..count {
            let mut wealth = 1.0;
            for _ in 0..horizon {
                let u: f64 = rng.sample(chi_sq);
                let t_scale = (nu / u).sqrt();
                let mut dot = 0.0;
                for &wlj in &w_l {
                    let z: f64 = rng.sample(StandardNormal);
                    dot += wlj * z;
                }
                let r_day = port_mean + t_scale * dot;
                wealth *= 1.0 + r_day;
            }
            out.push(wealth - 1.0);
        }
        out
    };

    #[cfg(feature = "parallel")]
    let sim_returns: Vec<f64> = chunk_indices
        .par_iter()
        .flat_map(|&cid| run_chunk(cid))
        .collect();

    #[cfg(not(feature = "parallel"))]
    let sim_returns: Vec<f64> = chunk_indices
        .iter()
        .flat_map(|&cid| run_chunk(cid))
        .collect();

    Ok(summarize_tail_losses(&sim_returns, config.confidence))
}

fn summarize_tail_losses(returns: &[f64], confidence: f64) -> CvarReport {
    let mut sorted = returns.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let t = sorted.len();
    let tail_count = (((1.0 - confidence) * (t as f64)).floor() as usize).clamp(1, t);
    let var = -sorted[tail_count - 1];
    let tail_mean: f64 = sorted[..tail_count].iter().sum::<f64>() / (tail_count as f64);
    let cvar = -tail_mean;
    let worst_loss = -sorted[0];
    let mean_return = sorted.iter().sum::<f64>() / (t as f64);

    CvarReport {
        confidence,
        var,
        cvar,
        worst_loss,
        mean_return,
        max_drawdown: None,
        sample_size: t,
    }
}

/// Module 6: Factor Exposure Regression (full-sample + rolling OLS via `faer` QR decomposition).
pub fn factor_exposure_regression(
    portfolio_returns: &[f64],
    factors: &ReturnMatrix,
    rolling_window: usize,
    annualization_factor: f64,
) -> Result<FactorExposureReport> {
    factors.validate()?;
    let t = factors.n_obs();
    let k = factors.n_assets();
    if portfolio_returns.len() != t {
        return Err(KeelError::DimensionMismatch {
            expected: t,
            actual: portfolio_returns.len(),
            context: "factor_exposure_regression portfolio_returns",
        });
    }
    if portfolio_returns.iter().any(|r| !r.is_finite()) {
        return Err(KeelError::NumericalError(
            "non-finite portfolio return in factor regression".into(),
        ));
    }
    let min_obs = k + 2;
    if t < min_obs {
        return Err(KeelError::InsufficientData {
            required: min_obs,
            actual: t,
            context: "factor_exposure_regression full sample",
        });
    }
    let ann = if annualization_factor > 0.0 && annualization_factor.is_finite() {
        annualization_factor
    } else {
        DEFAULT_ANNUALIZATION_FACTOR
    };

    let full_sample = fit_ols(portfolio_returns, &factors.returns, k, None, ann)?;

    let rolling = if rolling_window >= min_obs && rolling_window <= t {
        let ends: Vec<usize> = (rolling_window..=t).collect();

        #[cfg(feature = "parallel")]
        let snaps: Result<Vec<FactorRegressionSnapshot>> = ends
            .par_iter()
            .map(|&end| {
                let start = end - rolling_window;
                fit_ols(
                    &portfolio_returns[start..end],
                    &factors.returns[start..end],
                    k,
                    Some(factors.dates[end - 1]),
                    ann,
                )
            })
            .collect();

        #[cfg(not(feature = "parallel"))]
        let snaps: Result<Vec<FactorRegressionSnapshot>> = ends
            .iter()
            .map(|&end| {
                let start = end - rolling_window;
                fit_ols(
                    &portfolio_returns[start..end],
                    &factors.returns[start..end],
                    k,
                    Some(factors.dates[end - 1]),
                    ann,
                )
            })
            .collect();

        snaps?
    } else {
        Vec::new()
    };

    Ok(FactorExposureReport {
        factor_names: factors.tickers.clone(),
        full_sample,
        rolling_window,
        rolling,
    })
}

fn fit_ols(
    y: &[f64],
    x_rows: &[Vec<f64>],
    k: usize,
    date: Option<i32>,
    annualization_factor: f64,
) -> Result<FactorRegressionSnapshot> {
    let t = y.len();
    let cols = k + 1; // intercept + k factors

    let design = Mat::from_fn(t, cols, |r, c| if c == 0 { 1.0 } else { x_rows[r][c - 1] });
    let mut rhs = Mat::from_fn(t, 1, |r, _| y[r]);

    let qr = design.qr();
    qr.solve_lstsq_in_place(rhs.as_mut());

    let alpha_daily = rhs.read(0, 0);
    let betas: Vec<f64> = (1..cols).map(|c| rhs.read(c, 0)).collect();

    if !alpha_daily.is_finite() || betas.iter().any(|b| !b.is_finite()) {
        return Err(KeelError::NumericalError(
            "singular or ill-conditioned factor design matrix in OLS".into(),
        ));
    }

    let y_mean: f64 = y.iter().sum::<f64>() / (t as f64);
    let mut ss_res = 0.0;
    let mut ss_tot = 0.0;
    for (i, &yi) in y.iter().enumerate() {
        let mut y_hat = alpha_daily;
        for (j, &b) in betas.iter().enumerate() {
            y_hat += b * x_rows[i][j];
        }
        let res = yi - y_hat;
        ss_res += res * res;
        let dev = yi - y_mean;
        ss_tot += dev * dev;
    }

    let r_squared = if ss_tot <= 1e-18 {
        0.0
    } else {
        (1.0 - ss_res / ss_tot).clamp(0.0, 1.0)
    };
    let dof = (t - cols) as f64;
    let adj_r_squared = if t > cols {
        1.0 - (1.0 - r_squared) * ((t - 1) as f64) / dof
    } else {
        r_squared
    };
    let residual_var = if t > cols { ss_res / dof } else { 0.0 };
    let idio_vol_ann = residual_var.max(0.0).sqrt() * annualization_factor.sqrt();

    Ok(FactorRegressionSnapshot {
        date,
        alpha_daily,
        alpha_annualized: alpha_daily * annualization_factor,
        betas,
        r_squared,
        adj_r_squared,
        idiosyncratic_vol_annualized: idio_vol_ann,
    })
}
