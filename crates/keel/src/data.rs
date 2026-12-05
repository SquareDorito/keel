use std::collections::{BTreeMap, BTreeSet};

use faer::prelude::SpSolverLstsq;
use faer::Mat;
use serde::{Deserialize, Serialize};

use crate::error::{KeelError, Result};

/// Default trading days per year used for annualizing daily equity statistics.
pub const DEFAULT_ANNUALIZATION_FACTOR: f64 = 252.0;

/// Adjusted close price time series for a single ticker.
///
/// `dates` must be monotonically increasing integer day keys (e.g., Unix epoch days
/// produced by [`parse_iso_date`]).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PriceSeries {
    pub ticker: String,
    pub dates: Vec<i32>,
    pub prices: Vec<f64>,
}

/// Strategy for aligning multi-asset calendars (e.g., 252-day equities vs. 365-day crypto).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "mode", content = "dates", rename_all = "snake_case")]
pub enum CalendarMode {
    /// Keep only dates present in every series (inner join). Prevents stale carry-forward
    /// zeros from muting cross-asset correlations.
    Intersection,
    /// Align all series to a reference trading calendar (e.g., S&P 500 trading dates) using
    /// last-observed-price carry-forward with no lookahead.
    ReferenceCalendar(Vec<i32>),
}

/// Return calculation convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ReturnType {
    /// Simple arithmetic returns: `P_t / P_{t-1} - 1`. Additive across portfolio weights.
    #[default]
    Simple,
    /// Continuously compounded log returns: `ln(P_t / P_{t-1})`.
    Log,
}

/// Aligned `T x N` matrix of periodic asset returns.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReturnMatrix {
    pub tickers: Vec<String>,
    /// Dates corresponding to each return row (end-of-period dates), length `T`.
    pub dates: Vec<i32>,
    /// Row-major `T x N` return values (`returns[t][i]` is asset `i` at time `t`).
    pub returns: Vec<Vec<f64>>,
}

impl ReturnMatrix {
    /// Number of return observations `T`.
    pub fn n_obs(&self) -> usize {
        self.returns.len()
    }

    /// Number of assets `N`.
    pub fn n_assets(&self) -> usize {
        self.tickers.len()
    }

    /// Validate rectangular dimensions and finite values.
    pub fn validate(&self) -> Result<()> {
        let n = self.tickers.len();
        if n == 0 {
            return Err(KeelError::EmptyInput("tickers"));
        }
        let t = self.returns.len();
        if t == 0 {
            return Err(KeelError::EmptyInput("returns"));
        }
        if self.dates.len() != t {
            return Err(KeelError::DimensionMismatch {
                expected: t,
                actual: self.dates.len(),
                context: "ReturnMatrix.dates",
            });
        }
        for (row_idx, row) in self.returns.iter().enumerate() {
            if row.len() != n {
                return Err(KeelError::DimensionMismatch {
                    expected: n,
                    actual: row.len(),
                    context: "ReturnMatrix row width",
                });
            }
            for &val in row {
                if !val.is_finite() {
                    return Err(KeelError::NumericalError(format!(
                        "non-finite return at row {row_idx}"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Convert to a `faer::Mat<f64>` of shape `(T, N)`.
    pub fn to_faer(&self) -> Mat<f64> {
        let t = self.n_obs();
        let n = self.n_assets();
        Mat::from_fn(t, n, |r, c| self.returns[r][c])
    }

    /// Extract return column for asset index `j`.
    pub fn column(&self, j: usize) -> Vec<f64> {
        self.returns.iter().map(|row| row[j]).collect()
    }
}

/// Regularized or sample covariance matrix estimate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CovarianceEstimate {
    pub tickers: Vec<String>,
    /// Symmetric `N x N` periodic (e.g., daily) covariance matrix.
    pub matrix: Vec<Vec<f64>>,
    /// Ledoit-Wolf shrinkage intensity `delta in [0, 1]` (`0.0` for raw sample covariance).
    pub shrinkage_intensity: f64,
    /// Number of return observations used.
    pub sample_size: usize,
    /// Periods per year (e.g., `252.0`).
    pub annualization_factor: f64,
}

impl CovarianceEstimate {
    pub fn n_assets(&self) -> usize {
        self.tickers.len()
    }

    pub fn validate(&self) -> Result<()> {
        let n = self.tickers.len();
        if n == 0 {
            return Err(KeelError::EmptyInput("CovarianceEstimate.tickers"));
        }
        if self.matrix.len() != n {
            return Err(KeelError::DimensionMismatch {
                expected: n,
                actual: self.matrix.len(),
                context: "CovarianceEstimate rows",
            });
        }
        for row in &self.matrix {
            if row.len() != n {
                return Err(KeelError::DimensionMismatch {
                    expected: n,
                    actual: row.len(),
                    context: "CovarianceEstimate cols",
                });
            }
            if row.iter().any(|v| !v.is_finite()) {
                return Err(KeelError::NumericalError(
                    "non-finite entry in covariance matrix".into(),
                ));
            }
        }
        if self.annualization_factor <= 0.0 || !self.annualization_factor.is_finite() {
            return Err(KeelError::InvalidParameter(
                "annualization_factor must be positive and finite".into(),
            ));
        }
        Ok(())
    }

    pub fn to_faer(&self) -> Mat<f64> {
        let n = self.n_assets();
        Mat::from_fn(n, n, |r, c| self.matrix[r][c])
    }
}

/// Account valuation snapshot with external cash flows for Time-Weighted Return (TWR) calculation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValuationPoint {
    pub date: i32,
    /// Total portfolio market value at the end of `date`.
    pub ending_value: f64,
    /// Net external cash flow on `date` (positive = deposit, negative = withdrawal).
    pub external_cash_flow: f64,
}

/// Convention for when external cash flows occur within a valuation period.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum CashFlowTiming {
    /// Cash flow occurs at the start of the period: `r_t = V_t / (V_{t-1} + CF_t) - 1`.
    #[default]
    StartOfPeriod,
    /// Cash flow occurs at the end of the period: `r_t = (V_t - CF_t) / V_{t-1} - 1`.
    EndOfPeriod,
}

/// Time-Weighted Return (TWR) series immune to deposit/withdrawal distortions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TwrSeries {
    pub dates: Vec<i32>,
    pub returns: Vec<f64>,
    /// Cumulative growth of $1 invested (`prod(1 + r_t)`).
    pub cumulative_growth: Vec<f64>,
    /// Total compounded TWR over the full period.
    pub total_return: f64,
}

/// Parse an ISO-8601 date string (`YYYY-MM-DD`) into integer days since 1970-01-01.
pub fn parse_iso_date(s: &str) -> Result<i32> {
    let parts: Vec<&str> = s.trim().split('-').collect();
    if parts.len() != 3 {
        return Err(KeelError::InvalidParameter(format!(
            "invalid ISO date '{s}', expected YYYY-MM-DD"
        )));
    }
    let year: i32 = parts[0]
        .parse()
        .map_err(|_| KeelError::InvalidParameter(format!("invalid year in '{s}'")))?;
    let month: u32 = parts[1]
        .parse()
        .map_err(|_| KeelError::InvalidParameter(format!("invalid month in '{s}'")))?;
    let day: u32 = parts[2]
        .parse()
        .map_err(|_| KeelError::InvalidParameter(format!("invalid day in '{s}'")))?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return Err(KeelError::InvalidParameter(format!(
            "out-of-range calendar date '{s}'"
        )));
    }
    Ok(days_from_civil(year, month, day))
}

/// Format integer days since 1970-01-01 back to `YYYY-MM-DD`.
pub fn format_iso_date(days: i32) -> String {
    let (y, m, d) = civil_from_days(days);
    format!("{y:04}-{m:02}-{d:02}")
}

// Howard Hinnant's civil calendar algorithms (public domain).
fn days_from_civil(y: i32, m: u32, d: u32) -> i32 {
    let y = y - i32::from(m <= 2);
    let era = y.div_euclid(400);
    let yoe = (y - era * 400) as u32;
    let mp = if m > 2 { m - 3 } else { m + 9 };
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe as i32 - 719_468
}

fn civil_from_days(z: i32) -> (i32, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u32;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i32 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (y + i32::from(m <= 2), m, d)
}

/// Align multiple [`PriceSeries`] onto a common calendar and compute periodic returns.
pub fn align_prices_to_returns(
    series: &[PriceSeries],
    calendar: &CalendarMode,
    return_type: ReturnType,
) -> Result<ReturnMatrix> {
    if series.is_empty() {
        return Err(KeelError::EmptyInput("price series"));
    }

    // Build sorted date -> price maps per asset, validating inputs.
    let mut maps: Vec<BTreeMap<i32, f64>> = Vec::with_capacity(series.len());
    let mut tickers: Vec<String> = Vec::with_capacity(series.len());

    for s in series {
        if s.dates.len() != s.prices.len() {
            return Err(KeelError::DimensionMismatch {
                expected: s.dates.len(),
                actual: s.prices.len(),
                context: "PriceSeries dates vs prices",
            });
        }
        if s.dates.len() < 2 {
            return Err(KeelError::InsufficientData {
                required: 2,
                actual: s.dates.len(),
                context: "PriceSeries length",
            });
        }
        let mut map = BTreeMap::new();
        for (&d, &p) in s.dates.iter().zip(s.prices.iter()) {
            if !p.is_finite() || p <= 0.0 {
                return Err(KeelError::InvalidParameter(format!(
                    "price for '{}' on date {} must be positive and finite (got {})",
                    s.ticker, d, p
                )));
            }
            map.insert(d, p);
        }
        tickers.push(s.ticker.clone());
        maps.push(map);
    }

    // Determine aligned price dates and aligned price rows.
    let aligned_dates: Vec<i32> = match calendar {
        CalendarMode::Intersection => {
            let mut common: BTreeSet<i32> = maps[0].keys().copied().collect();
            for m in &maps[1..] {
                common.retain(|d| m.contains_key(d));
            }
            common.into_iter().collect()
        }
        CalendarMode::ReferenceCalendar(ref_dates) => {
            if ref_dates.len() < 2 {
                return Err(KeelError::InsufficientData {
                    required: 2,
                    actual: ref_dates.len(),
                    context: "ReferenceCalendar",
                });
            }
            let mut sorted: Vec<i32> = ref_dates.clone();
            sorted.sort_unstable();
            sorted.dedup();
            // Keep only reference dates where every asset has at least one price on or before `d`.
            let earliest_common = maps
                .iter()
                .filter_map(|m| m.keys().next().copied())
                .max()
                .unwrap_or(i32::MAX);
            sorted
                .into_iter()
                .filter(|&d| d >= earliest_common)
                .collect()
        }
    };

    if aligned_dates.len() < 2 {
        return Err(KeelError::InsufficientData {
            required: 2,
            actual: aligned_dates.len(),
            context: "aligned price dates",
        });
    }

    // Extract aligned prices (carry-forward for ReferenceCalendar, exact lookup for Intersection).
    let n = maps.len();
    let mut aligned_prices: Vec<Vec<f64>> = Vec::with_capacity(aligned_dates.len());
    for &d in &aligned_dates {
        let mut row = Vec::with_capacity(n);
        for m in &maps {
            let price = match calendar {
                CalendarMode::Intersection => *m
                    .get(&d)
                    .ok_or_else(|| KeelError::NumericalError("missing intersection date".into()))?,
                CalendarMode::ReferenceCalendar(_) => {
                    *m.range(..=d).next_back().map(|(_, p)| p).ok_or_else(|| {
                        KeelError::NumericalError("missing carry-forward price".into())
                    })?
                }
            };
            row.push(price);
        }
        aligned_prices.push(row);
    }

    // Compute periodic returns.
    let mut return_dates = Vec::with_capacity(aligned_dates.len() - 1);
    let mut returns = Vec::with_capacity(aligned_dates.len() - 1);
    for t in 1..aligned_prices.len() {
        return_dates.push(aligned_dates[t]);
        let mut row = Vec::with_capacity(n);
        for i in 0..n {
            let p_prev = aligned_prices[t - 1][i];
            let p_curr = aligned_prices[t][i];
            let r = match return_type {
                ReturnType::Simple => p_curr / p_prev - 1.0,
                ReturnType::Log => (p_curr / p_prev).ln(),
            };
            row.push(r);
        }
        returns.push(row);
    }

    Ok(ReturnMatrix {
        tickers,
        dates: return_dates,
        returns,
    })
}

/// Backtest static portfolio weights over historical aligned asset returns (`r_p[t] = sum_i w_i * r[t][i]`).
pub fn static_portfolio_returns(returns: &ReturnMatrix, weights: &[f64]) -> Result<Vec<f64>> {
    returns.validate()?;
    if weights.len() != returns.n_assets() {
        return Err(KeelError::DimensionMismatch {
            expected: returns.n_assets(),
            actual: weights.len(),
            context: "static_portfolio_returns weights",
        });
    }
    if weights.iter().any(|w| !w.is_finite()) {
        return Err(KeelError::InvalidParameter("weights must be finite".into()));
    }

    let out = returns
        .returns
        .iter()
        .map(|row| row.iter().zip(weights.iter()).map(|(r, w)| r * w).sum())
        .collect();
    Ok(out)
}

/// Compute cash-flow-adjusted Time-Weighted Returns (TWR) from historical account valuations.
pub fn compute_twr(points: &[ValuationPoint], timing: CashFlowTiming) -> Result<TwrSeries> {
    if points.len() < 2 {
        return Err(KeelError::InsufficientData {
            required: 2,
            actual: points.len(),
            context: "compute_twr valuation points",
        });
    }

    let mut sorted = points.to_vec();
    sorted.sort_by_key(|p| p.date);

    let mut dates = Vec::with_capacity(sorted.len() - 1);
    let mut returns = Vec::with_capacity(sorted.len() - 1);
    let mut cumulative_growth = Vec::with_capacity(sorted.len() - 1);
    let mut growth = 1.0;

    for t in 1..sorted.len() {
        let prev = &sorted[t - 1];
        let curr = &sorted[t];
        let r = match timing {
            CashFlowTiming::StartOfPeriod => {
                let denom = prev.ending_value + curr.external_cash_flow;
                if denom <= 0.0 || !denom.is_finite() {
                    return Err(KeelError::NumericalError(format!(
                        "non-positive denominator ({denom}) at date {}",
                        curr.date
                    )));
                }
                curr.ending_value / denom - 1.0
            }
            CashFlowTiming::EndOfPeriod => {
                if prev.ending_value <= 0.0 || !prev.ending_value.is_finite() {
                    return Err(KeelError::NumericalError(format!(
                        "non-positive prior valuation ({}) at date {}",
                        prev.ending_value, prev.date
                    )));
                }
                (curr.ending_value - curr.external_cash_flow) / prev.ending_value - 1.0
            }
        };
        if !r.is_finite() {
            return Err(KeelError::NumericalError(format!(
                "non-finite TWR at date {}",
                curr.date
            )));
        }
        growth *= 1.0 + r;
        dates.push(curr.date);
        returns.push(r);
        cumulative_growth.push(growth);
    }

    Ok(TwrSeries {
        dates,
        returns,
        cumulative_growth,
        total_return: growth - 1.0,
    })
}

/// Compute the unbiased (`T - 1`) sample covariance matrix using `faer` SIMD GEMM.
pub fn sample_covariance(
    returns: &ReturnMatrix,
    annualization_factor: f64,
) -> Result<CovarianceEstimate> {
    returns.validate()?;
    let t = returns.n_obs();
    let n = returns.n_assets();
    if t < 2 {
        return Err(KeelError::InsufficientData {
            required: 2,
            actual: t,
            context: "sample_covariance",
        });
    }

    let means = column_means(&returns.returns, n);
    let x_c = Mat::from_fn(t, n, |r, c| returns.returns[r][c] - means[c]);
    let gram = x_c.transpose() * &x_c;
    let inv_denom = 1.0 / ((t - 1) as f64);

    let mut cov = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in i..n {
            let val = gram.read(i, j) * inv_denom;
            cov[i][j] = val;
            cov[j][i] = val;
        }
    }

    Ok(CovarianceEstimate {
        tickers: returns.tickers.clone(),
        matrix: cov,
        shrinkage_intensity: 0.0,
        sample_size: t,
        annualization_factor,
    })
}

/// Compute the Ledoit-Wolf (2004) analytically shrunk covariance matrix toward a scaled identity target.
///
/// Uses `faer` SIMD GEMM for `S = (1/T) X_c^T X_c` and the exact Frobenius identity
/// `sum_t ||x_t x_t^T - S||_F^2 = sum_t ||x_t||_2^4 - T ||S||_F^2`, reducing the shrinkage
/// estimator from `O(T N^2)` scalar loops to `O(T N + N^2)` on top of SIMD GEMM.
pub fn ledoit_wolf_covariance(
    returns: &ReturnMatrix,
    annualization_factor: f64,
) -> Result<CovarianceEstimate> {
    returns.validate()?;
    let t = returns.n_obs();
    let n = returns.n_assets();
    if t < 2 {
        return Err(KeelError::InsufficientData {
            required: 2,
            actual: t,
            context: "ledoit_wolf_covariance",
        });
    }
    if annualization_factor <= 0.0 || !annualization_factor.is_finite() {
        return Err(KeelError::InvalidParameter(
            "annualization_factor must be positive and finite".into(),
        ));
    }

    let means = column_means(&returns.returns, n);
    let t_f = t as f64;
    let n_f = n as f64;

    // Build contiguous centered matrix X_c (T x N) and accumulate sum_t ||x_t||_2^4 in one pass.
    let mut x_c = Mat::<f64>::zeros(t, n);
    let mut row_norm4_sum = 0.0;
    for (r, row) in returns.returns.iter().enumerate() {
        let mut norm2 = 0.0;
        for (c, (&val, &m)) in row.iter().zip(means.iter()).enumerate() {
            let d = val - m;
            x_c.write(r, c, d);
            norm2 += d * d;
        }
        row_norm4_sum += norm2 * norm2;
    }

    // MLE sample covariance S = (1 / T) * X_c^T X_c via SIMD-accelerated GEMM.
    let gram = x_c.transpose() * &x_c;
    let inv_t = 1.0 / t_f;

    let mut trace = 0.0;
    let mut s_frob_sq = 0.0;
    for i in 0..n {
        let diag = gram.read(i, i) * inv_t;
        trace += diag;
        s_frob_sq += diag * diag;
        for j in (i + 1)..n {
            let v = gram.read(i, j) * inv_t;
            s_frob_sq += 2.0 * v * v;
        }
    }

    // Target F = mu * I where mu = tr(S) / N.
    let mu = trace / n_f;

    // d^2 = ||S - F||_F^2 / N computed with explicit diagonal differences to avoid cancellation.
    let mut d2_sum = 0.0;
    for i in 0..n {
        let diag_diff = gram.read(i, i) * inv_t - mu;
        d2_sum += diag_diff * diag_diff;
        for j in (i + 1)..n {
            let v = gram.read(i, j) * inv_t;
            d2_sum += 2.0 * v * v;
        }
    }
    let d2 = d2_sum / n_f;

    // Exact identity: sum_t ||x_t x_t^T - S||_F^2 = sum_t ||x_t||_2^4 - T ||S||_F^2.
    let b2_acc = (row_norm4_sum - t_f * s_frob_sq).max(0.0);
    let b2_bar = b2_acc / (t_f * t_f * n_f);
    let b2 = b2_bar.min(d2);

    let delta = if d2 <= 1e-18 {
        0.0
    } else {
        (b2 / d2).clamp(0.0, 1.0)
    };

    // Sigma = (1 - delta) * S + delta * mu * I.
    let keep = 1.0 - delta;
    let shift = delta * mu;
    let mut shrunk = vec![vec![0.0; n]; n];
    for i in 0..n {
        shrunk[i][i] = keep * (gram.read(i, i) * inv_t) + shift;
        for j in (i + 1)..n {
            let v = keep * (gram.read(i, j) * inv_t);
            shrunk[i][j] = v;
            shrunk[j][i] = v;
        }
    }

    Ok(CovarianceEstimate {
        tickers: returns.tickers.clone(),
        matrix: shrunk,
        shrinkage_intensity: delta,
        sample_size: t,
        annualization_factor,
    })
}

/// Convert a symmetric covariance matrix into a correlation matrix.
pub fn covariance_to_correlation(cov: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    let n = cov.len();
    if n == 0 {
        return Err(KeelError::EmptyInput("covariance matrix"));
    }
    let mut stds = Vec::with_capacity(n);
    for (i, row) in cov.iter().enumerate() {
        if row.len() != n {
            return Err(KeelError::DimensionMismatch {
                expected: n,
                actual: row.len(),
                context: "covariance_to_correlation",
            });
        }
        let var = row[i];
        if !var.is_finite() || var < 0.0 {
            return Err(KeelError::NumericalError(format!(
                "invalid variance at index {i}: {var}"
            )));
        }
        stds.push(var.sqrt());
    }

    let mut corr = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            if i == j {
                corr[i][j] = 1.0;
            } else if stds[i] == 0.0 || stds[j] == 0.0 {
                corr[i][j] = 0.0;
            } else {
                corr[i][j] = (cov[i][j] / (stds[i] * stds[j])).clamp(-1.0, 1.0);
            }
        }
    }
    Ok(corr)
}

pub(crate) fn column_means(rows: &[Vec<f64>], n: usize) -> Vec<f64> {
    let t = rows.len() as f64;
    let mut sums = vec![0.0; n];
    for row in rows {
        for (s, &v) in sums.iter_mut().zip(row.iter()) {
            *s += v;
        }
    }
    for s in &mut sums {
        *s /= t;
    }
    sums
}

/// Per-asset history completeness and factor-backfill diagnostics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssetBackfillStat {
    pub ticker: String,
    pub observed_days: usize,
    pub backfilled_days: usize,
    /// Factor regression R^2 on the observed overlap (`1.0` if no backfilling was needed).
    pub factor_r_squared: f64,
    /// Annualized residual idiosyncratic volatility added via Stambaugh variance correction.
    pub residual_vol_annualized: f64,
}

/// Output of `factor_backfilled_covariance` (Stambaugh / factor-model imputation for young ETFs).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackfilledCovarianceReport {
    /// Full-horizon Ledoit-Wolf shrunk covariance with Stambaugh idiosyncratic variance correction.
    pub covariance: CovarianceEstimate,
    /// Full-horizon return matrix with pre-IPO observations backfilled by factor-implied returns.
    pub backfilled_returns: ReturnMatrix,
    pub asset_history_stats: Vec<AssetBackfillStat>,
}

/// Estimate a full-horizon covariance matrix when some holdings (e.g., recently launched thematic ETFs)
/// have shorter price histories than established core holdings.
///
/// Aligns `factor_series` (e.g., `SPY`, `QQQ`, `TLT`, `GLD`) to their long-horizon intersection,
/// regresses each short-history asset onto the factors over its observed overlap, backfills pre-IPO
/// dates with factor-implied returns, runs Ledoit-Wolf shrinkage, and applies the Stambaugh
/// idiosyncratic variance correction `(T_missing / T_total) * sigma_eps^2` to the diagonal.
pub fn factor_backfilled_covariance(
    series: &[PriceSeries],
    factor_series: &[PriceSeries],
    return_type: ReturnType,
    annualization_factor: f64,
) -> Result<BackfilledCovarianceReport> {
    if series.is_empty() {
        return Err(KeelError::EmptyInput("factor_backfilled_covariance series"));
    }
    if factor_series.is_empty() {
        return Err(KeelError::EmptyInput(
            "factor_backfilled_covariance factor_series",
        ));
    }
    if annualization_factor <= 0.0 || !annualization_factor.is_finite() {
        return Err(KeelError::InvalidParameter(
            "annualization_factor must be positive and finite".into(),
        ));
    }

    // Build factor maps and extract their common intersection price calendar.
    let mut factor_maps: Vec<BTreeMap<i32, f64>> = Vec::with_capacity(factor_series.len());
    for fs in factor_series {
        if fs.dates.len() != fs.prices.len() {
            return Err(KeelError::DimensionMismatch {
                expected: fs.dates.len(),
                actual: fs.prices.len(),
                context: "factor_series dates vs prices",
            });
        }
        let mut map = BTreeMap::new();
        for (&d, &p) in fs.dates.iter().zip(fs.prices.iter()) {
            if !p.is_finite() || p <= 0.0 {
                return Err(KeelError::InvalidParameter(format!(
                    "non-positive factor price for '{}' on date {}",
                    fs.ticker, d
                )));
            }
            map.insert(d, p);
        }
        factor_maps.push(map);
    }

    let mut common_dates: BTreeSet<i32> = factor_maps[0].keys().copied().collect();
    for m in &factor_maps[1..] {
        common_dates.retain(|d| m.contains_key(d));
    }
    let price_dates: Vec<i32> = common_dates.into_iter().collect();
    if price_dates.len() < 10 {
        return Err(KeelError::InsufficientData {
            required: 10,
            actual: price_dates.len(),
            context: "factor_backfilled_covariance factor calendar",
        });
    }

    let t_long = price_dates.len() - 1;
    let k = factor_maps.len();
    let return_dates: Vec<i32> = price_dates[1..].to_vec();

    // Compute factor return rows (T_long x K).
    let mut factor_rows: Vec<Vec<f64>> = Vec::with_capacity(t_long);
    for t in 1..price_dates.len() {
        let d_prev = price_dates[t - 1];
        let d_curr = price_dates[t];
        let mut row = Vec::with_capacity(k);
        for m in &factor_maps {
            let p0 = m[&d_prev];
            let p1 = m[&d_curr];
            let r = match return_type {
                ReturnType::Simple => p1 / p0 - 1.0,
                ReturnType::Log => (p1 / p0).ln(),
            };
            row.push(r);
        }
        factor_rows.push(row);
    }

    // Complete each asset's return column over `price_dates`.
    let n = series.len();
    let mut tickers = Vec::with_capacity(n);
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(n);
    let mut var_adjustments = vec![0.0; n];
    let mut stats = Vec::with_capacity(n);

    for (asset_idx, s) in series.iter().enumerate() {
        if s.dates.len() != s.prices.len() {
            return Err(KeelError::DimensionMismatch {
                expected: s.dates.len(),
                actual: s.prices.len(),
                context: "series dates vs prices",
            });
        }
        let mut map = BTreeMap::new();
        for (&d, &p) in s.dates.iter().zip(s.prices.iter()) {
            if !p.is_finite() || p <= 0.0 {
                return Err(KeelError::InvalidParameter(format!(
                    "non-positive price for '{}' on date {}",
                    s.ticker, d
                )));
            }
            map.insert(d, p);
        }
        let Some(&first_date) = map.keys().next() else {
            return Err(KeelError::EmptyInput("asset price series"));
        };

        let mut raw_col: Vec<Option<f64>> = Vec::with_capacity(t_long);
        let mut obs_indices: Vec<usize> = Vec::new();
        for t in 1..price_dates.len() {
            let d_prev = price_dates[t - 1];
            let d_curr = price_dates[t];
            if d_prev >= first_date {
                let p0 = *map.range(..=d_prev).next_back().unwrap().1;
                let p1 = *map.range(..=d_curr).next_back().unwrap().1;
                let r = match return_type {
                    ReturnType::Simple => p1 / p0 - 1.0,
                    ReturnType::Log => (p1 / p0).ln(),
                };
                raw_col.push(Some(r));
                obs_indices.push(t - 1);
            } else {
                raw_col.push(None);
            }
        }

        let observed_days = obs_indices.len();
        let backfilled_days = t_long - observed_days;

        if backfilled_days == 0 {
            let full: Vec<f64> = raw_col.into_iter().map(|v| v.unwrap()).collect();
            cols.push(full);
            stats.push(AssetBackfillStat {
                ticker: s.ticker.clone(),
                observed_days,
                backfilled_days: 0,
                factor_r_squared: 1.0,
                residual_vol_annualized: 0.0,
            });
        } else {
            let min_obs = k + 5;
            if observed_days < min_obs {
                return Err(KeelError::InsufficientData {
                    required: min_obs,
                    actual: observed_days,
                    context: "factor_backfilled_covariance asset overlap",
                });
            }

            // Fit OLS: r_i = alpha + beta^T f on observed overlap via `faer` QR.
            let p_cols = k + 1;
            let design = Mat::from_fn(observed_days, p_cols, |r, c| {
                if c == 0 {
                    1.0
                } else {
                    factor_rows[obs_indices[r]][c - 1]
                }
            });
            let mut rhs = Mat::from_fn(observed_days, 1, |r, _| raw_col[obs_indices[r]].unwrap());
            let qr = design.qr();
            qr.solve_lstsq_in_place(rhs.as_mut());

            let alpha = rhs.read(0, 0);
            let betas: Vec<f64> = (1..p_cols).map(|c| rhs.read(c, 0)).collect();

            let y_mean: f64 = obs_indices
                .iter()
                .map(|&idx| raw_col[idx].unwrap())
                .sum::<f64>()
                / (observed_days as f64);
            let mut ss_res = 0.0;
            let mut ss_tot = 0.0;
            for &idx in &obs_indices {
                let yi = raw_col[idx].unwrap();
                let mut y_hat = alpha;
                for (j, &b) in betas.iter().enumerate() {
                    y_hat += b * factor_rows[idx][j];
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
            let residual_var = ss_res / ((observed_days - p_cols) as f64);
            let residual_vol_annualized =
                residual_var.max(0.0).sqrt() * annualization_factor.sqrt();

            // Stambaugh variance correction for the backfilled fraction of the horizon.
            var_adjustments[asset_idx] = (backfilled_days as f64 / t_long as f64) * residual_var;

            let mut full = Vec::with_capacity(t_long);
            for (t_idx, maybe_r) in raw_col.into_iter().enumerate() {
                if let Some(r) = maybe_r {
                    full.push(r);
                } else {
                    let mut imp = alpha;
                    for (j, &b) in betas.iter().enumerate() {
                        imp += b * factor_rows[t_idx][j];
                    }
                    full.push(imp);
                }
            }
            cols.push(full);
            stats.push(AssetBackfillStat {
                ticker: s.ticker.clone(),
                observed_days,
                backfilled_days,
                factor_r_squared: r_squared,
                residual_vol_annualized,
            });
        }
        tickers.push(s.ticker.clone());
    }

    // Transpose columns into row-major ReturnMatrix (T_long x N).
    let mut completed_rows = Vec::with_capacity(t_long);
    for t_idx in 0..t_long {
        let mut row = Vec::with_capacity(n);
        for col in &cols {
            row.push(col[t_idx]);
        }
        completed_rows.push(row);
    }

    let backfilled_returns = ReturnMatrix {
        tickers,
        dates: return_dates,
        returns: completed_rows,
    };

    let mut covariance = ledoit_wolf_covariance(&backfilled_returns, annualization_factor)?;
    for (i, &adj) in var_adjustments.iter().enumerate() {
        covariance.matrix[i][i] += adj;
    }

    Ok(BackfilledCovarianceReport {
        covariance,
        backfilled_returns,
        asset_history_stats: stats,
    })
}
