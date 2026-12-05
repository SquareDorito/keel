use serde::{Deserialize, Serialize};

use crate::correlation::{rolling_correlation_regime, RollingCorrelationConfig};
use crate::data::{ReturnMatrix, DEFAULT_ANNUALIZATION_FACTOR};
use crate::error::{KeelError, Result};

/// Discrete market regime classification derived from quantized market indicators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MarketRegime {
    /// Calm volatility, positive trend, tight credit spreads, healthy breadth.
    RiskOn,
    /// Mixed or transitioning quantitative indicators.
    Neutral,
    /// Rising volatility, narrowing breadth, or correlation drift warning.
    Cautious,
    /// Downtrend combined with volatility expansion, credit stress, or correlation spike.
    RiskOff,
}

/// Individual quantitative sentiment / regime signal component.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SentimentFactorSignal {
    /// Machine-readable signal identifier (e.g., `volatility_regime`, `trend_momentum`).
    pub name: String,
    /// Primary raw metric (e.g., `vol_ratio`, `dist_sma200`, `credit_spread_60d`).
    pub raw_value: f64,
    /// Normalized directional score in `[-1.0, +1.0]` (`-1` = max stress/risk-off, `+1` = strong risk-on).
    pub score: f64,
    /// Standardized z-score relative to the signal's trailing history (when applicable).
    pub z_score: f64,
    /// Weight assigned to this signal in the composite index.
    pub weight: f64,
    /// Concise deterministic explanation of the current reading.
    pub interpretation: String,
}

/// Pure quantitative inputs for Module 10: Market Sentiment & Regime Engine.
///
/// All series must be aligned chronologically (most recent observation last).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MarketSentimentInput {
    /// Daily return series for the primary equity benchmark (e.g., `SPY`), length `>= 40`.
    pub benchmark_returns: Vec<f64>,
    /// Optional daily returns for a risk-on credit/size proxy (e.g., `HYG` or `IWM`), same length.
    pub risk_on_proxy_returns: Option<Vec<f64>>,
    /// Optional daily returns for a defensive bond/quality proxy (e.g., `LQD` or `TLT`), same length.
    pub defensive_proxy_returns: Option<Vec<f64>>,
    /// Optional implied volatility index levels (e.g., `^VIX`), same length as `benchmark_returns`.
    pub vix_levels: Option<Vec<f64>>,
    /// Optional portfolio or broad-market universe returns for breadth & correlation-stress signals.
    pub universe_returns: Option<ReturnMatrix>,
    /// Periods per year (default `252.0`).
    pub annualization_factor: f64,
}

/// Output of Module 10: Quantized Market Sentiment & Regime Report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MarketRegimeReport {
    /// Composite quantized sentiment score in `[-100.0, +100.0]`.
    pub composite_score: f64,
    /// Intuitive 0–100 Fear & Greed quant gauge (`0` = extreme stress, `100` = strong risk-on).
    pub fear_greed_index: f64,
    /// Discrete regime bucket derived from `composite_score`.
    pub regime: MarketRegime,
    /// Bounded defensive tilt strength in `[0.0, 1.0]` (`0.0` in RiskOn, scaling up in Cautious/RiskOff).
    pub defensive_tilt_strength: f64,
    /// Benchmark 20-day annualized realized volatility.
    pub short_vol_annualized: f64,
    /// Benchmark long-term (up to 252d) annualized realized volatility.
    pub long_vol_annualized: f64,
    /// Benchmark current drawdown from trailing 252d high (positive fraction, e.g., `0.08` = -8%).
    pub benchmark_drawdown: f64,
    /// Breakdown of all evaluated quantitative sentiment signals.
    pub signals: Vec<SentimentFactorSignal>,
    /// Plain-English deterministic regime summary.
    pub summary: String,
}

/// Module 10: Quantized Market Sentiment & Regime Analysis.
///
/// Measures market sentiment purely from observable market prices, volatility term ratios,
/// multi-horizon trend/momentum, credit/risk-appetite spreads, cross-asset correlation stress,
/// and internal breadth — avoiding noisy NLP news heuristics.
pub fn analyze_market_regime(input: &MarketSentimentInput) -> Result<MarketRegimeReport> {
    let t = input.benchmark_returns.len();
    if t < 40 {
        return Err(KeelError::InsufficientData {
            required: 40,
            actual: t,
            context: "analyze_market_regime benchmark_returns",
        });
    }
    if input.benchmark_returns.iter().any(|r| !r.is_finite()) {
        return Err(KeelError::NumericalError(
            "non-finite benchmark return in analyze_market_regime".into(),
        ));
    }
    let ann = if input.annualization_factor > 0.0 && input.annualization_factor.is_finite() {
        input.annualization_factor
    } else {
        DEFAULT_ANNUALIZATION_FACTOR
    };

    // Reconstruct benchmark cumulative price path (starting at 1.0).
    let bench_prices = cumulative_prices(&input.benchmark_returns);

    let mut signals: Vec<SentimentFactorSignal> = Vec::with_capacity(5);

    // ------------------------------------------------------------------------
    // Signal 1: Volatility Regime (20d vs 252d realized vol ratio + optional VIX)
    // ------------------------------------------------------------------------
    let short_w = 20usize.min(t);
    let long_w = 252usize.min(t);
    let short_vol = sample_std(&input.benchmark_returns[(t - short_w)..]) * ann.sqrt();
    let long_vol = sample_std(&input.benchmark_returns[(t - long_w)..]) * ann.sqrt();
    let vol_ratio = if long_vol > 1e-12 {
        short_vol / long_vol
    } else {
        1.0
    };

    // Rolling 20d vol z-score across the history.
    let mut rolling_vols = Vec::with_capacity(t - short_w + 1);
    for end in short_w..=t {
        rolling_vols.push(sample_std(&input.benchmark_returns[(end - short_w)..end]) * ann.sqrt());
    }
    let vol_z = trailing_z_score(&rolling_vols);

    let mut vol_score = ((1.0 - vol_ratio) / 0.45).clamp(-1.0, 1.0);
    let mut vol_note = format!(
        "20d vol ({:.1}%) is {:.2}x its {}d baseline ({:.1}%)",
        short_vol * 100.0,
        vol_ratio,
        long_w,
        long_vol * 100.0
    );

    if let Some(vix) = &input.vix_levels {
        if vix.len() == t && vix.iter().all(|v| v.is_finite() && *v > 0.0) {
            let vix_last = *vix.last().unwrap();
            let pct = percentile_rank(&vix[(t - long_w)..], vix_last);
            // Blend absolute VIX level (20 neutral, <14 calm, >32 stressed) with mid-rank percentile.
            let vix_level_score = ((20.0 - vix_last) / 12.0).clamp(-1.0, 1.0);
            let vix_pct_score = (1.0 - 2.0 * pct).clamp(-1.0, 1.0);
            let vix_score = (0.6 * vix_level_score + 0.4 * vix_pct_score).clamp(-1.0, 1.0);
            vol_score = (0.55 * vol_score + 0.45 * vix_score).clamp(-1.0, 1.0);
            vol_note.push_str(&format!(
                "; VIX at {:.1} ({:.0}th pct)",
                vix_last,
                pct * 100.0
            ));
        }
    }

    signals.push(SentimentFactorSignal {
        name: "volatility_regime".into(),
        raw_value: vol_ratio,
        score: vol_score,
        z_score: -vol_z, // higher vol = negative risk-on z-score
        weight: 0.25,
        interpretation: vol_note,
    });

    // ------------------------------------------------------------------------
    // Signal 2: Trend & Multi-Horizon Momentum (Price vs SMA200 + 60d/126d TSMOM)
    // ------------------------------------------------------------------------
    let sma_w = 200usize.min(t);
    let sma_long = mean(&bench_prices[(t - sma_w)..]);
    let p_last = bench_prices[t - 1];
    let dist_sma = if sma_long > 1e-12 {
        p_last / sma_long - 1.0
    } else {
        0.0
    };
    let m60_w = 60usize.min(t - 1);
    let m126_w = 126usize.min(t - 1);
    let mom_60 = p_last / bench_prices[t - 1 - m60_w] - 1.0;
    let mom_126 = p_last / bench_prices[t - 1 - m126_w] - 1.0;

    let trend_score = (0.50 * (dist_sma / 0.10) + 0.30 * (mom_60 / 0.08) + 0.20 * (mom_126 / 0.14))
        .clamp(-1.0, 1.0);
    let trend_z = if long_vol > 1e-12 {
        (mom_60 / (long_vol * (m60_w as f64 / ann).sqrt())).clamp(-4.0, 4.0)
    } else {
        0.0
    };

    signals.push(SentimentFactorSignal {
        name: "trend_momentum".into(),
        raw_value: dist_sma,
        score: trend_score,
        z_score: trend_z,
        weight: 0.25,
        interpretation: format!(
            "Benchmark is {:+.1}% vs {}d SMA ({}d mom {:+.1}%, {}d mom {:+.1}%)",
            dist_sma * 100.0,
            sma_w,
            m60_w,
            mom_60 * 100.0,
            m126_w,
            mom_126 * 100.0
        ),
    });

    // ------------------------------------------------------------------------
    // Signal 3: Credit / Risk-Appetite Spread (e.g., HYG vs LQD or IWM vs TLT)
    // ------------------------------------------------------------------------
    if let (Some(risk_on), Some(defensive)) =
        (&input.risk_on_proxy_returns, &input.defensive_proxy_returns)
    {
        if risk_on.len() != t || defensive.len() != t {
            return Err(KeelError::DimensionMismatch {
                expected: t,
                actual: risk_on.len().min(defensive.len()),
                context: "analyze_market_regime credit/risk proxies",
            });
        }
        let spread_daily: Vec<f64> = risk_on
            .iter()
            .zip(defensive.iter())
            .map(|(a, b)| a - b)
            .collect();
        let spread_w = 20usize.min(t);
        let mut rolling_spread = Vec::with_capacity(t - spread_w + 1);
        for end in spread_w..=t {
            let cum: f64 = spread_daily[(end - spread_w)..end].iter().sum();
            rolling_spread.push(cum);
        }
        let spread_20 = *rolling_spread.last().unwrap_or(&0.0);
        let spread_60_w = 60usize.min(t);
        let spread_60: f64 = spread_daily[(t - spread_60_w)..].iter().sum();
        let spread_z = trailing_z_score(&rolling_spread);
        let credit_score = (0.5 * (spread_z / 2.0) + 0.5 * (spread_60 / 0.06)).clamp(-1.0, 1.0);

        signals.push(SentimentFactorSignal {
            name: "credit_risk_appetite".into(),
            raw_value: spread_60,
            score: credit_score,
            z_score: spread_z,
            weight: 0.20,
            interpretation: format!(
                "Risk-on vs defensive spread is {:+.1}% (20d) / {:+.1}% ({}d), z={:+.2}",
                spread_20 * 100.0,
                spread_60 * 100.0,
                spread_60_w,
                spread_z
            ),
        });
    }

    // ------------------------------------------------------------------------
    // Signal 4: Cross-Asset Correlation Stress (from universe rolling avg corr)
    // ------------------------------------------------------------------------
    if let Some(univ) = &input.universe_returns {
        if univ.n_assets() >= 3 && univ.n_obs() >= 30 {
            let sw = 30usize.min(univ.n_obs() / 2).max(15);
            let cfg = RollingCorrelationConfig {
                baseline_window: 252.min(univ.n_obs()),
                short_window: sw,
                top_n_drifts: 3,
                downside_threshold: 0.0,
            };
            if let Ok(corr_rep) = rolling_correlation_regime(univ, None, &cfg) {
                let series: Vec<f64> = corr_rep
                    .rolling_avg_correlation
                    .iter()
                    .map(|p| p.avg_correlation)
                    .collect();
                let current_avg_corr = *series.last().unwrap_or(&0.0);
                let corr_z = trailing_z_score(&series);
                // Spiking correlation (corr_z > 0) = diversification breakdown = stress (-1).
                let corr_score = (-corr_z / 2.0).clamp(-1.0, 1.0);

                signals.push(SentimentFactorSignal {
                    name: "correlation_stress".into(),
                    raw_value: current_avg_corr,
                    score: corr_score,
                    z_score: -corr_z,
                    weight: 0.15,
                    interpretation: format!(
                        "{}d average pairwise correlation is {:.2} (z={:+.2} vs baseline)",
                        sw, current_avg_corr, corr_z
                    ),
                });
            }
        }
    }

    // ------------------------------------------------------------------------
    // Signal 5: Benchmark Drawdown & Internal Universe Breadth
    // ------------------------------------------------------------------------
    let peak_252 = bench_prices[(t - long_w)..]
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);
    let benchmark_drawdown = if peak_252 > 1e-12 {
        ((peak_252 - p_last) / peak_252).max(0.0)
    } else {
        0.0
    };
    // 0% drawdown -> +0.8, 7.5% drawdown -> 0.0, >=18% drawdown -> -1.0.
    let dd_score = (0.8 - benchmark_drawdown / 0.10).clamp(-1.0, 1.0);

    let (breadth_score, breadth_raw, breadth_note) = if let Some(univ) = &input.universe_returns {
        let u_t = univ.n_obs();
        let u_n = univ.n_assets();
        if u_t >= 20 && u_n >= 2 {
            let bw = 50usize.min(u_t);
            let mut above = 0usize;
            for j in 0..u_n {
                let col: Vec<f64> = univ.returns.iter().map(|r| r[j]).collect();
                let prices = cumulative_prices(&col);
                let sma = mean(&prices[(u_t - bw)..]);
                if prices[u_t - 1] >= sma {
                    above += 1;
                }
            }
            let breadth = (above as f64) / (u_n as f64);
            let b_score = (2.0 * breadth - 1.0).clamp(-1.0, 1.0);
            let combined = (0.55 * b_score + 0.45 * dd_score).clamp(-1.0, 1.0);
            (
                combined,
                breadth,
                format!(
                    "{}/{} holdings ({:.0}%) above {}d SMA; benchmark {:.1}% off {}d peak",
                    above,
                    u_n,
                    breadth * 100.0,
                    bw,
                    benchmark_drawdown * 100.0,
                    long_w
                ),
            )
        } else {
            (
                dd_score,
                1.0 - benchmark_drawdown,
                format!(
                    "Benchmark is {:.1}% off its {}d high",
                    benchmark_drawdown * 100.0,
                    long_w
                ),
            )
        }
    } else {
        (
            dd_score,
            1.0 - benchmark_drawdown,
            format!(
                "Benchmark is {:.1}% off its {}d high",
                benchmark_drawdown * 100.0,
                long_w
            ),
        )
    };

    signals.push(SentimentFactorSignal {
        name: "breadth_and_drawdown".into(),
        raw_value: breadth_raw,
        score: breadth_score,
        z_score: breadth_score * 2.0,
        weight: 0.15,
        interpretation: breadth_note,
    });

    // Normalize weights across whichever optional signals were supplied.
    let total_w: f64 = signals.iter().map(|s| s.weight).sum();
    let weighted_score: f64 = signals.iter().map(|s| s.score * (s.weight / total_w)).sum();

    let composite_score = (weighted_score * 100.0).clamp(-100.0, 100.0);
    let fear_greed_index = ((composite_score + 100.0) * 0.5).clamp(0.0, 100.0);

    let regime = if composite_score >= 25.0 {
        MarketRegime::RiskOn
    } else if composite_score >= -15.0 {
        MarketRegime::Neutral
    } else if composite_score >= -45.0 {
        MarketRegime::Cautious
    } else {
        MarketRegime::RiskOff
    };

    // Bounded defensive tilt: 0 in RiskOn, smoothly ramps to 1.0 in deep RiskOff.
    let defensive_tilt_strength = ((-composite_score + 10.0) / 80.0).clamp(0.0, 1.0);

    let summary = format!(
        "Regime: {:?} (Quant Sentiment {:+.0} / Fear-Greed {:.0}/100). 20d realized vol {:.1}% ({:.2}x baseline), benchmark drawdown {:.1}%.",
        regime,
        composite_score,
        fear_greed_index,
        short_vol * 100.0,
        vol_ratio,
        benchmark_drawdown * 100.0
    );

    Ok(MarketRegimeReport {
        composite_score,
        fear_greed_index,
        regime,
        defensive_tilt_strength,
        short_vol_annualized: short_vol,
        long_vol_annualized: long_vol,
        benchmark_drawdown,
        signals,
        summary,
    })
}

fn cumulative_prices(returns: &[f64]) -> Vec<f64> {
    let mut prices = Vec::with_capacity(returns.len());
    let mut p = 1.0;
    for &r in returns {
        p *= 1.0 + r;
        prices.push(p);
    }
    prices
}

fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / (xs.len().max(1) as f64)
}

fn sample_std(xs: &[f64]) -> f64 {
    if xs.len() < 2 {
        return 0.0;
    }
    let m = mean(xs);
    let var: f64 = xs.iter().map(|&x| (x - m) * (x - m)).sum::<f64>() / ((xs.len() - 1) as f64);
    var.max(0.0).sqrt()
}

fn trailing_z_score(series: &[f64]) -> f64 {
    if series.len() < 3 {
        return 0.0;
    }
    let last = *series.last().unwrap();
    let m = mean(series);
    let sd = sample_std(series);
    if sd <= 1e-12 {
        0.0
    } else {
        ((last - m) / sd).clamp(-4.0, 4.0)
    }
}

fn percentile_rank(slice: &[f64], value: f64) -> f64 {
    if slice.is_empty() {
        return 0.5;
    }
    let less = slice.iter().filter(|&&x| x < value).count() as f64;
    let equal = slice
        .iter()
        .filter(|&&x| (x - value).abs() <= 1e-12)
        .count() as f64;
    (less + 0.5 * equal) / (slice.len() as f64)
}
