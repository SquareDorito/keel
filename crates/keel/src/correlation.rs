use faer::Side;
use petgraph::algo::min_spanning_tree;
use petgraph::data::Element;
use petgraph::graph::UnGraph;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::data::{column_means, CovarianceEstimate, ReturnMatrix};
use crate::error::{KeelError, Result};

/// Configuration for rolling correlation and regime shift analysis.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RollingCorrelationConfig {
    /// Long-term baseline window in periods (default: 252 trading days).
    pub baseline_window: usize,
    /// Short-term rolling window in periods (default: 60 trading days).
    pub short_window: usize,
    /// Number of highest-drift pairs to return (default: 10).
    pub top_n_drifts: usize,
    /// Benchmark return threshold for downside correlation (default: 0.0).
    pub downside_threshold: f64,
}

impl Default for RollingCorrelationConfig {
    fn default() -> Self {
        Self {
            baseline_window: 252,
            short_window: 60,
            top_n_drifts: 10,
            downside_threshold: 0.0,
        }
    }
}

/// Pairwise correlation shift between long-term baseline and short-term regime.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorrelationDrift {
    pub ticker_a: String,
    pub ticker_b: String,
    pub baseline: f64,
    pub short_term: f64,
    /// `short_term - baseline` (positive = correlation spike).
    pub delta: f64,
}

/// Time-series point of average off-diagonal correlation over a rolling window.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RollingAvgCorrelationPoint {
    pub date: i32,
    pub avg_correlation: f64,
}

/// Full output of Module 1: Rolling Correlation & Regime Shifts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorrelationRegimeReport {
    pub tickers: Vec<String>,
    pub baseline_obs: usize,
    pub short_obs: usize,
    pub baseline_correlation: Vec<Vec<f64>>,
    pub short_term_correlation: Vec<Vec<f64>>,
    /// Pairs with the largest absolute correlation drift (`|short_term - baseline|`).
    pub top_drifts: Vec<CorrelationDrift>,
    /// Correlation matrix conditioned on benchmark downside days (`benchmark < downside_threshold`).
    pub downside_correlation: Option<Vec<Vec<f64>>>,
    pub downside_obs: usize,
    /// Rolling average pairwise correlation across the history (regime stress indicator).
    pub rolling_avg_correlation: Vec<RollingAvgCorrelationPoint>,
}

/// Output of Module 2: Effective Number of Bets (PCA).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EffectiveBetsReport {
    pub n_assets: usize,
    /// Primary Effective Number of Bets: Meucci portfolio-weighted ENB if weights were provided,
    /// otherwise eigenvalue-entropy ENB.
    pub effective_bets: f64,
    /// Eigenvalue-entropy ENB of the asset covariance matrix (weight-independent).
    pub eigenvalue_enb: f64,
    /// Fraction of total variance explained by each principal component (descending).
    pub explained_variance_ratios: Vec<f64>,
    /// Fraction of portfolio variance driven by each principal component (descending; empty if no weights).
    pub principal_risk_shares: Vec<f64>,
}

/// Node in the Correlation Minimum Spanning Tree.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MstNode {
    pub id: usize,
    pub ticker: String,
    /// Number of incident edges in the MST (high degree = central hub asset).
    pub degree: usize,
}

/// Edge in the Correlation Minimum Spanning Tree.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MstEdge {
    pub source: usize,
    pub target: usize,
    pub source_ticker: String,
    pub target_ticker: String,
    /// Mantegna metric distance `sqrt(2 * (1 - rho))`.
    pub distance: f64,
    /// Pairwise correlation `rho`.
    pub correlation: f64,
}

/// Output of Module 3: Correlation Minimum Spanning Tree (JSON-ready for force-directed UIs).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorrelationMst {
    pub nodes: Vec<MstNode>,
    pub edges: Vec<MstEdge>,
    pub total_distance: f64,
}

/// Compute Pearson correlation matrix over a slice of return rows (`T x N`).
pub(crate) fn correlation_from_rows(rows: &[Vec<f64>], n: usize) -> Vec<Vec<f64>> {
    let t = rows.len();
    if t < 2 || n == 0 {
        return vec![vec![0.0; n]; n];
    }
    let means = column_means(rows, n);
    let mut cov = vec![vec![0.0; n]; n];
    for row in rows {
        for i in 0..n {
            let di = row[i] - means[i];
            for j in i..n {
                cov[i][j] += di * (row[j] - means[j]);
            }
        }
    }
    let stds: Vec<f64> = (0..n).map(|i| cov[i][i].max(0.0).sqrt()).collect();
    let mut corr = vec![vec![0.0; n]; n];
    for i in 0..n {
        corr[i][i] = 1.0;
        for j in (i + 1)..n {
            let val = if stds[i] <= 1e-15 || stds[j] <= 1e-15 {
                0.0
            } else {
                (cov[i][j] / (stds[i] * stds[j])).clamp(-1.0, 1.0)
            };
            corr[i][j] = val;
            corr[j][i] = val;
        }
    }
    corr
}

fn mean_off_diagonal(corr: &[Vec<f64>]) -> f64 {
    let n = corr.len();
    if n < 2 {
        return 1.0;
    }
    let mut sum = 0.0;
    let mut count = 0usize;
    for (i, row) in corr.iter().enumerate() {
        for &val in row.iter().skip(i + 1) {
            sum += val;
            count += 1;
        }
    }
    sum / (count as f64)
}

/// Module 1: Rolling Correlation, Regime Drift & Downside Correlation.
pub fn rolling_correlation_regime(
    returns: &ReturnMatrix,
    benchmark_returns: Option<&[f64]>,
    config: &RollingCorrelationConfig,
) -> Result<CorrelationRegimeReport> {
    returns.validate()?;
    let t = returns.n_obs();
    let n = returns.n_assets();
    if config.short_window < 2 {
        return Err(KeelError::InvalidParameter(
            "short_window must be at least 2".into(),
        ));
    }
    if t < config.short_window {
        return Err(KeelError::InsufficientData {
            required: config.short_window,
            actual: t,
            context: "rolling_correlation_regime short_window",
        });
    }
    if let Some(bench) = benchmark_returns {
        if bench.len() != t {
            return Err(KeelError::DimensionMismatch {
                expected: t,
                actual: bench.len(),
                context: "benchmark_returns",
            });
        }
    }

    let baseline_obs = config.baseline_window.min(t).max(config.short_window);
    let baseline_slice = &returns.returns[(t - baseline_obs)..];
    let short_slice = &returns.returns[(t - config.short_window)..];

    let baseline_correlation = correlation_from_rows(baseline_slice, n);
    let short_term_correlation = correlation_from_rows(short_slice, n);

    // Pairwise drift ranking.
    let mut drifts = Vec::with_capacity(n * n.saturating_sub(1) / 2);
    for i in 0..n {
        for j in (i + 1)..n {
            let base = baseline_correlation[i][j];
            let short = short_term_correlation[i][j];
            drifts.push(CorrelationDrift {
                ticker_a: returns.tickers[i].clone(),
                ticker_b: returns.tickers[j].clone(),
                baseline: base,
                short_term: short,
                delta: short - base,
            });
        }
    }
    drifts.sort_by(|a, b| {
        b.delta
            .abs()
            .partial_cmp(&a.delta.abs())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    drifts.truncate(config.top_n_drifts);

    // Downside correlation (days when benchmark finished below downside_threshold).
    let (downside_correlation, downside_obs) = if let Some(bench) = benchmark_returns {
        let down_rows: Vec<Vec<f64>> = returns
            .returns
            .iter()
            .zip(bench.iter())
            .filter(|(_, &b)| b.is_finite() && b < config.downside_threshold)
            .map(|(row, _)| row.clone())
            .collect();
        let count = down_rows.len();
        if count >= 2 {
            (Some(correlation_from_rows(&down_rows, n)), count)
        } else {
            (None, count)
        }
    } else {
        (None, 0)
    };

    // Rolling average pairwise correlation across sliding short windows.
    let w = config.short_window;
    let window_ends: Vec<usize> = (w..=t).collect();

    #[cfg(feature = "parallel")]
    let rolling_avg_correlation: Vec<RollingAvgCorrelationPoint> = window_ends
        .par_iter()
        .map(|&end| {
            let corr = correlation_from_rows(&returns.returns[(end - w)..end], n);
            RollingAvgCorrelationPoint {
                date: returns.dates[end - 1],
                avg_correlation: mean_off_diagonal(&corr),
            }
        })
        .collect();

    #[cfg(not(feature = "parallel"))]
    let rolling_avg_correlation: Vec<RollingAvgCorrelationPoint> = window_ends
        .iter()
        .map(|&end| {
            let corr = correlation_from_rows(&returns.returns[(end - w)..end], n);
            RollingAvgCorrelationPoint {
                date: returns.dates[end - 1],
                avg_correlation: mean_off_diagonal(&corr),
            }
        })
        .collect();

    Ok(CorrelationRegimeReport {
        tickers: returns.tickers.clone(),
        baseline_obs,
        short_obs: w,
        baseline_correlation,
        short_term_correlation,
        top_drifts: drifts,
        downside_correlation,
        downside_obs,
        rolling_avg_correlation,
    })
}

fn shannon_exp_entropy(probs: &[f64]) -> f64 {
    let mut entropy = 0.0;
    for &p in probs {
        if p > 1e-15 {
            entropy -= p * p.ln();
        }
    }
    entropy.exp()
}

/// Module 2: Effective Number of Bets via PCA (symmetric eigendecomposition).
///
/// When `weights` is provided, computes Meucci's portfolio-weighted Effective Number of Bets
/// by projecting portfolio weights onto orthogonal principal portfolios.
pub fn effective_number_of_bets(
    cov: &CovarianceEstimate,
    weights: Option<&[f64]>,
) -> Result<EffectiveBetsReport> {
    cov.validate()?;
    let n = cov.n_assets();
    if let Some(w) = weights {
        if w.len() != n {
            return Err(KeelError::DimensionMismatch {
                expected: n,
                actual: w.len(),
                context: "effective_number_of_bets weights",
            });
        }
    }

    let mat = cov.to_faer();
    let eig = mat.selfadjoint_eigendecomposition(Side::Lower);
    let s = eig.s().column_vector();
    let u = eig.u();

    // Eigenvalues clamped >= 0 to protect against tiny negative numerical noise.
    let raw_eigs: Vec<f64> = (0..n).map(|k| s.read(k).max(0.0)).collect();
    let total_eig: f64 = raw_eigs.iter().sum();
    if total_eig <= 1e-18 {
        return Err(KeelError::NumericalError(
            "covariance matrix has zero total variance".into(),
        ));
    }

    let mut explained_variance_ratios: Vec<f64> = raw_eigs.iter().map(|&v| v / total_eig).collect();
    let eigenvalue_enb = shannon_exp_entropy(&explained_variance_ratios);
    explained_variance_ratios.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));

    let (effective_bets, principal_risk_shares) = if let Some(w) = weights {
        // Project weights onto eigenvectors: w_tilde_k = u_k^T w
        let mut var_contribs = Vec::with_capacity(n);
        for (k, &eig_k) in raw_eigs.iter().enumerate() {
            let mut proj = 0.0;
            for (i, &wi) in w.iter().enumerate() {
                proj += u.read(i, k) * wi;
            }
            var_contribs.push(proj * proj * eig_k);
        }
        let total_port_var: f64 = var_contribs.iter().sum();
        if total_port_var <= 1e-18 {
            return Err(KeelError::NumericalError(
                "portfolio variance is zero for provided weights".into(),
            ));
        }
        let mut shares: Vec<f64> = var_contribs.iter().map(|&v| v / total_port_var).collect();
        let enb = shannon_exp_entropy(&shares);
        shares.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        (enb, shares)
    } else {
        (eigenvalue_enb, Vec::new())
    };

    Ok(EffectiveBetsReport {
        n_assets: n,
        effective_bets,
        eigenvalue_enb,
        explained_variance_ratios,
        principal_risk_shares,
    })
}

/// Convert correlation `rho in [-1, 1]` to Mantegna metric distance `sqrt(2 * (1 - rho))`.
pub fn mantegna_distance(rho: f64) -> f64 {
    (2.0 * (1.0 - rho.clamp(-1.0, 1.0))).max(0.0).sqrt()
}

/// Module 3: Correlation Minimum Spanning Tree (Mantegna distance + Kruskal's algorithm).
pub fn correlation_mst(tickers: &[String], corr: &[Vec<f64>]) -> Result<CorrelationMst> {
    let n = tickers.len();
    if n == 0 {
        return Err(KeelError::EmptyInput("correlation_mst tickers"));
    }
    if corr.len() != n || corr.iter().any(|r| r.len() != n) {
        return Err(KeelError::DimensionMismatch {
            expected: n,
            actual: corr.len(),
            context: "correlation_mst matrix",
        });
    }

    let mut graph = UnGraph::<usize, f64>::with_capacity(n, n * n.saturating_sub(1) / 2);
    let node_indices: Vec<_> = (0..n).map(|i| graph.add_node(i)).collect();
    for i in 0..n {
        for j in (i + 1)..n {
            let d = mantegna_distance(corr[i][j]);
            graph.add_edge(node_indices[i], node_indices[j], d);
        }
    }

    let mut degrees = vec![0usize; n];
    let mut edges = Vec::with_capacity(n.saturating_sub(1));
    let mut total_distance = 0.0;

    for elem in min_spanning_tree(&graph) {
        if let Element::Edge {
            source,
            target,
            weight,
        } = elem
        {
            degrees[source] += 1;
            degrees[target] += 1;
            total_distance += weight;
            edges.push(MstEdge {
                source,
                target,
                source_ticker: tickers[source].clone(),
                target_ticker: tickers[target].clone(),
                distance: weight,
                correlation: corr[source][target],
            });
        }
    }

    let nodes = (0..n)
        .map(|i| MstNode {
            id: i,
            ticker: tickers[i].clone(),
            degree: degrees[i],
        })
        .collect();

    Ok(CorrelationMst {
        nodes,
        edges,
        total_distance,
    })
}
