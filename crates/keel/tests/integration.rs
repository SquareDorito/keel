use keel::{
    align_prices_to_returns, analyze_market_regime, compute_twr, correlation_mst,
    covariance_to_correlation, effective_number_of_bets, factor_backfilled_covariance,
    factor_exposure_regression, format_iso_date, generate_portfolio_advice,
    hierarchical_risk_parity, historical_cvar, ledoit_wolf_covariance, marginal_hedge_scanner,
    parse_iso_date, risk_contribution, rolling_correlation_regime, static_portfolio_returns,
    student_t_cvar, tax_aware_rebalance, AccountCashContribution, AccountTaxStatus, ActionCategory,
    AdvisorConfig, AdvisorRequest, AllocationBand, CalendarMode, CashFlowTiming,
    CovarianceEstimate, HoldingProfile, InstrumentType, LinkageMethod, MarketRegime,
    MarketSentimentInput, PortfolioConstraints, PriceSeries, RebalanceRequest, ReturnMatrix,
    ReturnType, RiskTolerance, RollingCorrelationConfig, StudentTCvarConfig, TaxLot,
    ValuationPoint, DEFAULT_ANNUALIZATION_FACTOR,
};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;

fn synthetic_market_returns(t: usize) -> (ReturnMatrix, Vec<f64>) {
    // 4-asset universe:
    // 0: SPY (equity beta = 1.0, vol ~ 1%/day)
    // 1: QQQ (equity beta = 1.25, high correlation to SPY)
    // 2: BTC (high vol ~ 3.5%/day, regime shift in last 60 days where correlation spikes)
    // 3: TLT (negative equity beta = -0.35, hedge)
    let mut rng = SmallRng::seed_from_u64(1337);
    let mut rows = Vec::with_capacity(t);
    let mut bench = Vec::with_capacity(t);
    let mut dates = Vec::with_capacity(t);

    for day in 0..t {
        dates.push(19_000 + day as i32);
        let mkt: f64 = 0.0004 + 0.010 * rng.sample::<f64, _>(StandardNormal);
        let e1: f64 = 0.004 * rng.sample::<f64, _>(StandardNormal);
        let e2: f64 = 0.030 * rng.sample::<f64, _>(StandardNormal);
        let e3: f64 = 0.006 * rng.sample::<f64, _>(StandardNormal);

        // Regime shift in the final 60 days: BTC couples strongly with equities.
        let btc_beta = if day >= t.saturating_sub(60) {
            2.5
        } else {
            0.1
        };

        let spy = mkt;
        let qqq = 0.0001 + 1.25 * mkt + e1;
        let btc = 0.0008 + btc_beta * mkt + e2;
        let tlt = 0.0001 - 0.35 * mkt + e3;

        bench.push(spy);
        rows.push(vec![spy, qqq, btc, tlt]);
    }

    (
        ReturnMatrix {
            tickers: vec!["SPY".into(), "QQQ".into(), "BTC".into(), "TLT".into()],
            dates,
            returns: rows,
        },
        bench,
    )
}

#[test]
fn iso_date_roundtrip() {
    for s in ["1970-01-01", "2020-02-29", "2025-12-31", "2026-12-05"] {
        let d = parse_iso_date(s).unwrap();
        assert_eq!(format_iso_date(d), s);
    }
}

#[test]
fn calendar_alignment_equity_and_crypto() {
    // Equity trades Mon-Wed (days 1, 2, 3), Crypto trades 7 days (days 1..=5).
    let spy = PriceSeries {
        ticker: "SPY".into(),
        dates: vec![1, 2, 3, 5],
        prices: vec![100.0, 102.0, 101.0, 105.0],
    };
    let btc = PriceSeries {
        ticker: "BTC".into(),
        dates: vec![1, 2, 3, 4, 5],
        prices: vec![50_000.0, 51_000.0, 50_500.0, 52_000.0, 53_000.0],
    };

    let ret = align_prices_to_returns(&[spy, btc], &CalendarMode::Intersection, ReturnType::Simple)
        .unwrap();
    assert_eq!(ret.dates, vec![2, 3, 5]);
    assert_eq!(ret.n_obs(), 3);
    assert!((ret.returns[0][0] - 0.02).abs() < 1e-12);
    assert!((ret.returns[0][1] - 0.02).abs() < 1e-12);
}

#[test]
fn twr_ignores_large_external_deposit() {
    // Day 0: $10,000
    // Day 1: +$10,000 deposit at start of period -> $20,000 grows +5% to $21,000
    // Day 2: no cash flow, grows +10% to $23,100
    let points = vec![
        ValuationPoint {
            date: 1,
            ending_value: 10_000.0,
            external_cash_flow: 0.0,
        },
        ValuationPoint {
            date: 2,
            ending_value: 21_000.0,
            external_cash_flow: 10_000.0,
        },
        ValuationPoint {
            date: 3,
            ending_value: 23_100.0,
            external_cash_flow: 0.0,
        },
    ];
    let twr = compute_twr(&points, CashFlowTiming::StartOfPeriod).unwrap();
    assert!((twr.returns[0] - 0.05).abs() < 1e-12);
    assert!((twr.returns[1] - 0.10).abs() < 1e-12);
    assert!((twr.total_return - 0.155).abs() < 1e-12);
}

#[test]
fn ledoit_wolf_positive_definite_even_when_n_exceeds_t() {
    // 10 assets, only 6 observations -> sample covariance is rank-deficient, LW must be PD.
    let mut rng = SmallRng::seed_from_u64(7);
    let n: usize = 10;
    let t: usize = 6;
    let returns = ReturnMatrix {
        tickers: (0..n).map(|i| format!("A{i}")).collect(),
        dates: (0..t as i32).collect(),
        returns: (0..t)
            .map(|_| {
                (0..n)
                    .map(|_| 0.01 * rng.sample::<f64, _>(StandardNormal))
                    .collect()
            })
            .collect(),
    };

    let cov = ledoit_wolf_covariance(&returns, DEFAULT_ANNUALIZATION_FACTOR).unwrap();
    assert!(cov.shrinkage_intensity > 0.0 && cov.shrinkage_intensity <= 1.0);
    // All eigenvalues must be strictly positive (ENB succeeds and > 1).
    let enb = effective_number_of_bets(&cov, None).unwrap();
    assert!(enb.eigenvalue_enb > 1.0);
}

#[test]
fn module1_rolling_correlation_detects_regime_spike_and_downside() {
    let (returns, bench) = synthetic_market_returns(300);
    let cfg = RollingCorrelationConfig {
        baseline_window: 252,
        short_window: 60,
        top_n_drifts: 6,
        downside_threshold: 0.0,
    };
    let rep = rolling_correlation_regime(&returns, Some(&bench), &cfg).unwrap();
    assert_eq!(rep.rolling_avg_correlation.len(), 300 - 60 + 1);
    assert!(rep.downside_correlation.is_some());
    assert!(rep.downside_obs > 50);
    // BTC-SPY or BTC-QQQ should appear with a positive drift spike.
    let btc_drift = rep
        .top_drifts
        .iter()
        .find(|d| d.ticker_a == "BTC" || d.ticker_b == "BTC")
        .expect("expected BTC in top drifts");
    assert!(btc_drift.delta > 0.1);
}

#[test]
fn module2_effective_number_of_bets_analytical_bounds() {
    // 3 orthogonal equal-variance assets -> ENB == 3.0.
    let diag_cov = CovarianceEstimate {
        tickers: vec!["A".into(), "B".into(), "C".into()],
        matrix: vec![
            vec![0.04, 0.0, 0.0],
            vec![0.0, 0.04, 0.0],
            vec![0.0, 0.0, 0.04],
        ],
        shrinkage_intensity: 0.0,
        sample_size: 252,
        annualization_factor: 1.0,
    };
    let rep =
        effective_number_of_bets(&diag_cov, Some(&[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])).unwrap();
    assert!((rep.effective_bets - 3.0).abs() < 1e-9);
    assert!((rep.eigenvalue_enb - 3.0).abs() < 1e-9);

    // 100% concentrated in asset A -> portfolio ENB == 1.0.
    let conc = effective_number_of_bets(&diag_cov, Some(&[1.0, 0.0, 0.0])).unwrap();
    assert!((conc.effective_bets - 1.0).abs() < 1e-9);
}

#[test]
fn module3_correlation_mst_structure() {
    let (returns, _) = synthetic_market_returns(252);
    let cov = ledoit_wolf_covariance(&returns, DEFAULT_ANNUALIZATION_FACTOR).unwrap();
    let corr = covariance_to_correlation(&cov.matrix).unwrap();
    let mst = correlation_mst(&returns.tickers, &corr).unwrap();
    assert_eq!(mst.nodes.len(), 4);
    assert_eq!(mst.edges.len(), 3); // spanning tree has N - 1 edges
    assert!(mst.total_distance > 0.0);
    // SPY and QQQ are strongly correlated so they must be connected by a short edge.
    let spy_qqq = mst
        .edges
        .iter()
        .find(|e| {
            (e.source_ticker == "SPY" && e.target_ticker == "QQQ")
                || (e.source_ticker == "QQQ" && e.target_ticker == "SPY")
        })
        .expect("expected SPY-QQQ edge in MST");
    assert!(spy_qqq.correlation > 0.8);
}

#[test]
fn module4_risk_contribution_sums_to_one_and_exposes_crypto_risk() {
    let (returns, _) = synthetic_market_returns(300);
    let cov = ledoit_wolf_covariance(&returns, DEFAULT_ANNUALIZATION_FACTOR).unwrap();
    // 10% BTC position in an otherwise equity/bond portfolio should punch far above 10% risk share.
    let weights = [0.45, 0.25, 0.10, 0.20];
    let rc = risk_contribution(&cov, &weights).unwrap();

    let sum_share: f64 = rc.contributions.iter().map(|c| c.risk_share).sum();
    assert!((sum_share - 1.0).abs() < 1e-10);
    let sum_comp: f64 = rc
        .contributions
        .iter()
        .map(|c| c.component_vol_annualized)
        .sum();
    assert!((sum_comp - rc.portfolio_vol_annualized).abs() < 1e-10);
    assert!(rc.diversification_ratio > 1.0);

    let btc = rc.contributions.iter().find(|c| c.ticker == "BTC").unwrap();
    assert!(btc.risk_share > btc.dollar_weight);
}

#[test]
fn module5_historical_and_student_t_cvar_invariants() {
    let (returns, _) = synthetic_market_returns(300);
    let cov = ledoit_wolf_covariance(&returns, DEFAULT_ANNUALIZATION_FACTOR).unwrap();
    let weights = [0.5, 0.3, 0.1, 0.1];
    let port_rets = static_portfolio_returns(&returns, &weights).unwrap();

    let hist = historical_cvar(&port_rets, 0.95).unwrap();
    assert!(hist.cvar >= hist.var);
    assert!(hist.worst_loss >= hist.cvar);
    assert!(hist.max_drawdown.unwrap() >= 0.0);

    let means = vec![0.0004, 0.0005, 0.0008, 0.0001];
    let mc = student_t_cvar(
        &means,
        &cov,
        &weights,
        &StudentTCvarConfig {
            confidence: 0.95,
            degrees_of_freedom: 5.0,
            n_simulations: 20_000,
            horizon_days: 1,
            seed: Some(99),
        },
    )
    .unwrap();
    assert!(mc.cvar >= mc.var);
    assert!(mc.cvar > 0.0);
}

#[test]
fn module6_factor_exposure_recovers_true_betas() {
    // Construct portfolio y = 0.0002 + 1.1 * MKT - 0.4 * RATES + tiny noise.
    let mut rng = SmallRng::seed_from_u64(2026);
    let t = 200;
    let mut factor_rows = Vec::with_capacity(t);
    let mut port_rets = Vec::with_capacity(t);
    for _ in 0..t {
        let mkt: f64 = 0.01 * rng.sample::<f64, _>(StandardNormal);
        let rates: f64 = 0.008 * rng.sample::<f64, _>(StandardNormal);
        let noise: f64 = 0.0005 * rng.sample::<f64, _>(StandardNormal);
        factor_rows.push(vec![mkt, rates]);
        port_rets.push(0.0002 + 1.1 * mkt - 0.4 * rates + noise);
    }
    let factors = ReturnMatrix {
        tickers: vec!["MKT".into(), "RATES".into()],
        dates: (0..t as i32).collect(),
        returns: factor_rows,
    };

    let rep = factor_exposure_regression(&port_rets, &factors, 60, 252.0).unwrap();
    assert!((rep.full_sample.betas[0] - 1.1).abs() < 0.03);
    assert!((rep.full_sample.betas[1] - (-0.4)).abs() < 0.03);
    assert!(rep.full_sample.r_squared > 0.98);
    assert_eq!(rep.rolling.len(), t - 60 + 1);
}

#[test]
fn module7_hrp_allocates_more_to_lower_vol_uncorrelated_assets() {
    let (returns, _) = synthetic_market_returns(300);
    let cov = ledoit_wolf_covariance(&returns, DEFAULT_ANNUALIZATION_FACTOR).unwrap();

    for linkage in [LinkageMethod::Single, LinkageMethod::Ward] {
        let hrp = hierarchical_risk_parity(&cov, linkage).unwrap();
        let sum_w: f64 = hrp.weights.iter().sum();
        assert!((sum_w - 1.0).abs() < 1e-10);
        assert!(hrp.weights.iter().all(|&w| w > 0.0));
        // TLT (lowest vol & negatively correlated) should get much higher weight than BTC (highest vol).
        assert!(hrp.weights[3] > hrp.weights[2]);
    }
}

#[test]
fn module8_marginal_hedge_scanner_ranks_negative_beta_asset_first() {
    let (full, _) = synthetic_market_returns(300);
    // Current portfolio holds only SPY + QQQ.
    let port = ReturnMatrix {
        tickers: vec!["SPY".into(), "QQQ".into()],
        dates: full.dates.clone(),
        returns: full.returns.iter().map(|r| vec![r[0], r[1]]).collect(),
    };
    // Candidates: BTC (high vol, pro-cyclical) vs TLT (negative beta hedge).
    let candidates = ReturnMatrix {
        tickers: vec!["BTC".into(), "TLT".into()],
        dates: full.dates.clone(),
        returns: full.returns.iter().map(|r| vec![r[2], r[3]]).collect(),
    };

    let ranked =
        marginal_hedge_scanner(&port, &[0.6, 0.4], &candidates, 0.10, 0.04, 252.0).unwrap();
    assert_eq!(ranked[0].ticker, "TLT");
    assert!(ranked[0].vol_reduction > 0.0);
    assert!(ranked[0].variance_reduction_per_dollar > ranked[1].variance_reduction_per_dollar);
}

#[test]
fn module9_tax_aware_rebalancer_respects_capital_gains_cap_and_cash_priority() {
    let (returns, _) = synthetic_market_returns(300);
    let cov = ledoit_wolf_covariance(&returns, DEFAULT_ANNUALIZATION_FACTOR).unwrap();

    // Currently heavily overweight SPY with a large unrealized short-term gain + one underwater lot.
    let req = RebalanceRequest {
        target_weights: vec![0.25, 0.25, 0.10, 0.40],
        tax_lots: vec![
            TaxLot {
                lot_id: Some("SPY-ST-GAIN".into()),
                asset_index: 0,
                market_value: 60_000.0,
                cost_basis: 30_000.0, // 50% unrealized ST gain
                is_long_term: false,
                account_id: None,
                tax_status: None,
            },
            TaxLot {
                lot_id: Some("SPY-LT-GAIN".into()),
                asset_index: 0,
                market_value: 20_000.0,
                cost_basis: 16_000.0, // 20% unrealized LT gain
                is_long_term: true,
                account_id: None,
                tax_status: None,
            },
            TaxLot {
                lot_id: Some("QQQ-LOSS".into()),
                asset_index: 1,
                market_value: 10_000.0,
                cost_basis: 12_000.0,
                is_long_term: false,
                account_id: None,
                tax_status: None,
            },
            TaxLot {
                lot_id: Some("TLT-FLAT".into()),
                asset_index: 3,
                market_value: 10_000.0,
                cost_basis: 10_000.0,
                is_long_term: true,
                account_id: None,
                tax_status: None,
            },
        ],
        incoming_cash: 20_000.0,
        account_incoming_cash: None,
        max_short_term_gain: Some(1_000.0),
        max_long_term_gain: Some(5_000.0),
        max_total_tax: None,
        short_term_tax_rate: 0.35,
        long_term_tax_rate: 0.15,
        min_weights: None,
        max_weights: None,
        min_trade_dollars: 100.0,
        instrument_types: None,
        asset_groups: None,
        constraints: None,
    };

    let plan = tax_aware_rebalance(&cov, &req).unwrap();
    let w_sum: f64 = plan.optimal_weights.iter().sum();
    assert!((w_sum - 1.0).abs() < 1e-5);
    assert!(plan.optimal_weights.iter().all(|&w| w >= -1e-6));
    assert!(plan.realized_short_term_gain <= 1_000.0 + 1e-2);
    assert!(plan.realized_long_term_gain <= 5_000.0 + 1e-2);
    assert!((plan.total_portfolio_value - 120_000.0).abs() < 1e-6);
}

#[test]
fn parity_optimized_ledoit_wolf_matches_naive_formula() {
    let (returns, _) = synthetic_market_returns(200);
    let fast = ledoit_wolf_covariance(&returns, 252.0).unwrap();

    // Brute-force O(T N^2) reference Ledoit-Wolf.
    let t = returns.n_obs();
    let n = returns.n_assets();
    let mut means = vec![0.0; n];
    for row in &returns.returns {
        for i in 0..n {
            means[i] += row[i] / (t as f64);
        }
    }
    let centered: Vec<Vec<f64>> = returns
        .returns
        .iter()
        .map(|r| (0..n).map(|i| r[i] - means[i]).collect())
        .collect();
    let mut s = vec![vec![0.0; n]; n];
    for row in &centered {
        for i in 0..n {
            for j in 0..n {
                s[i][j] += row[i] * row[j] / (t as f64);
            }
        }
    }
    let mu: f64 = (0..n).map(|i| s[i][i]).sum::<f64>() / (n as f64);
    let mut d2 = 0.0;
    for (i, row) in s.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            let tgt = if i == j { mu } else { 0.0 };
            d2 += (v - tgt) * (v - tgt);
        }
    }
    d2 /= n as f64;
    let mut b2 = 0.0;
    for row in &centered {
        for i in 0..n {
            for j in 0..n {
                let diff = row[i] * row[j] - s[i][j];
                b2 += diff * diff;
            }
        }
    }
    b2 = (b2 / ((t * t * n) as f64)).min(d2);
    let delta = (b2 / d2).clamp(0.0, 1.0);

    assert!((fast.shrinkage_intensity - delta).abs() < 1e-12);
    for i in 0..n {
        for j in 0..n {
            let tgt = if i == j { mu } else { 0.0 };
            let expected = (1.0 - delta) * s[i][j] + delta * tgt;
            assert!((fast.matrix[i][j] - expected).abs() < 1e-12);
        }
    }
}

#[test]
fn parity_incremental_rolling_corr_and_hedge_scanner_exact() {
    let (returns, _) = synthetic_market_returns(400);
    // 1. Check rolling average correlation across 341 windows (crossing refresh interval 256).
    let cfg = RollingCorrelationConfig {
        baseline_window: 252,
        short_window: 60,
        top_n_drifts: 5,
        downside_threshold: 0.0,
    };
    let rep = rolling_correlation_regime(&returns, None, &cfg).unwrap();
    for check_idx in [0usize, 50, 255, 256, rep.rolling_avg_correlation.len() - 1] {
        let win = &returns.returns[check_idx..(check_idx + 60)];
        let sub = ReturnMatrix {
            tickers: returns.tickers.clone(),
            dates: returns.dates[check_idx..(check_idx + 60)].to_vec(),
            returns: win.to_vec(),
        };
        let cov = keel::sample_covariance(&sub, 252.0).unwrap();
        let corr = covariance_to_correlation(&cov.matrix).unwrap();
        let mut sum = 0.0;
        let mut cnt = 0;
        for (i, row) in corr.iter().enumerate() {
            for &v in row.iter().skip(i + 1) {
                sum += v;
                cnt += 1;
            }
        }
        let naive_avg = sum / (cnt as f64);
        assert!(
            (rep.rolling_avg_correlation[check_idx].avg_correlation - naive_avg).abs() < 1e-11,
            "mismatch at window {check_idx}"
        );
    }

    // 2. Check marginal hedge scanner matches explicit (N+1) Ledoit-Wolf quadratic form.
    let port = ReturnMatrix {
        tickers: vec!["SPY".into(), "QQQ".into()],
        dates: returns.dates.clone(),
        returns: returns.returns.iter().map(|r| vec![r[0], r[1]]).collect(),
    };
    let cands = ReturnMatrix {
        tickers: vec!["TLT".into()],
        dates: returns.dates.clone(),
        returns: returns.returns.iter().map(|r| vec![r[3]]).collect(),
    };
    let fast = marginal_hedge_scanner(&port, &[0.6, 0.4], &cands, 0.10, 0.04, 252.0).unwrap();

    let combined = ReturnMatrix {
        tickers: vec!["SPY".into(), "QQQ".into(), "TLT".into()],
        dates: returns.dates.clone(),
        returns: returns
            .returns
            .iter()
            .map(|r| vec![r[0], r[1], r[3]])
            .collect(),
    };
    let cov_aug = ledoit_wolf_covariance(&combined, 252.0).unwrap();
    let w_aug = [0.54, 0.36, 0.10];
    let rc_aug = risk_contribution(&cov_aug, &w_aug).unwrap();
    assert!((fast[0].new_vol_annualized - rc_aug.portfolio_vol_annualized).abs() < 1e-12);
}

#[test]
fn parity_incremental_rolling_ols_matches_qr() {
    let (returns, _) = synthetic_market_returns(260);
    let port_rets = static_portfolio_returns(&returns, &[0.5, 0.3, 0.1, 0.1]).unwrap();
    let factors = ReturnMatrix {
        tickers: vec!["SPY".into(), "TLT".into()],
        dates: returns.dates.clone(),
        returns: returns.returns.iter().map(|r| vec![r[0], r[3]]).collect(),
    };

    let rep = factor_exposure_regression(&port_rets, &factors, 60, 252.0).unwrap();
    // Cross-check multiple windows (including across refresh boundary 128) against full-sample QR.
    for idx in [0usize, 63, 127, 128, rep.rolling.len() - 1] {
        let sub_factors = ReturnMatrix {
            tickers: factors.tickers.clone(),
            dates: factors.dates[idx..(idx + 60)].to_vec(),
            returns: factors.returns[idx..(idx + 60)].to_vec(),
        };
        let qr_ref =
            factor_exposure_regression(&port_rets[idx..(idx + 60)], &sub_factors, 0, 252.0)
                .unwrap()
                .full_sample;
        let inc = &rep.rolling[idx];
        assert!((inc.alpha_daily - qr_ref.alpha_daily).abs() < 1e-10);
        for (a, b) in inc.betas.iter().zip(qr_ref.betas.iter()) {
            assert!((a - b).abs() < 1e-10);
        }
        assert!((inc.r_squared - qr_ref.r_squared).abs() < 1e-10);
        assert!(
            (inc.idiosyncratic_vol_annualized - qr_ref.idiosyncratic_vol_annualized).abs() < 1e-9
        );
    }
}

#[test]
fn module10_market_regime_distinguishes_risk_on_vs_risk_off() {
    let mut rng = SmallRng::seed_from_u64(5150);
    let t = 260;

    // 1. Calm steady bull market with tight credit spreads.
    let mut bull_bench = Vec::with_capacity(t);
    let mut bull_hyg = Vec::with_capacity(t);
    let mut bull_lqd = Vec::with_capacity(t);
    for _ in 0..t {
        let z: f64 = rng.sample(StandardNormal);
        bull_bench.push(0.0008 + 0.006 * z);
        bull_hyg.push(0.0005 + 0.003 * z);
        bull_lqd.push(0.0001 + 0.002 * z);
    }
    let risk_on = analyze_market_regime(&MarketSentimentInput {
        benchmark_returns: bull_bench,
        risk_on_proxy_returns: Some(bull_hyg),
        defensive_proxy_returns: Some(bull_lqd),
        vix_levels: Some(vec![13.5; t]),
        universe_returns: None,
        annualization_factor: 252.0,
    })
    .unwrap();
    assert_eq!(risk_on.regime, MarketRegime::RiskOn);
    assert!(risk_on.fear_greed_index > 60.0);
    assert!(risk_on.defensive_tilt_strength < 0.2);

    // 2. Late-window crash: high vol expansion, downtrend, credit widening, elevated VIX.
    let mut bear_bench = Vec::with_capacity(t);
    let mut bear_hyg = Vec::with_capacity(t);
    let mut bear_lqd = Vec::with_capacity(t);
    let mut bear_vix = Vec::with_capacity(t);
    for day in 0..t {
        let z: f64 = rng.sample(StandardNormal);
        if day < t - 40 {
            bear_bench.push(0.0004 + 0.008 * z);
            bear_hyg.push(0.0002 + 0.004 * z);
            bear_lqd.push(0.0001 + 0.003 * z);
            bear_vix.push(15.0 + (day % 5) as f64 * 0.4);
        } else {
            bear_bench.push(-0.0055 + 0.025 * z);
            bear_hyg.push(-0.0045 + 0.015 * z);
            bear_lqd.push(0.0012 + 0.004 * z);
            bear_vix.push(36.0);
        }
    }
    let risk_off = analyze_market_regime(&MarketSentimentInput {
        benchmark_returns: bear_bench,
        risk_on_proxy_returns: Some(bear_hyg),
        defensive_proxy_returns: Some(bear_lqd),
        vix_levels: Some(bear_vix),
        universe_returns: None,
        annualization_factor: 252.0,
    })
    .unwrap();
    assert_eq!(risk_off.regime, MarketRegime::RiskOff);
    assert!(risk_off.fear_greed_index < 30.0);
    assert!(risk_off.defensive_tilt_strength > 0.6);
    assert!(risk_off.benchmark_drawdown > 0.10);
}

#[test]
fn module11_advisor_separates_cash_sleeve_and_finds_tax_free_consolidation() {
    let mut rng = SmallRng::seed_from_u64(8080);
    let t = 252;
    let mut rows = Vec::with_capacity(t);
    let mut cand_rows = Vec::with_capacity(t);
    for _ in 0..t {
        let mkt: f64 = 0.0004 + 0.010 * rng.sample::<f64, _>(StandardNormal);
        let qqq_noise: f64 = 0.003 * rng.sample::<f64, _>(StandardNormal);
        let hack_noise: f64 = 0.002 * rng.sample::<f64, _>(StandardNormal);
        let btc_noise: f64 = 0.040 * rng.sample::<f64, _>(StandardNormal);
        let sgov: f64 = 0.00018 + 0.0001 * rng.sample::<f64, _>(StandardNormal);
        let tlt: f64 = 0.0001 - 0.35 * mkt + 0.006 * rng.sample::<f64, _>(StandardNormal);

        let voo = mkt;
        let qqqm = 1.2 * mkt + qqq_noise;
        let hack = 1.2 * mkt + qqq_noise + hack_noise; // ~0.98 correlated with QQQM, higher ER
        let btc = 1.5 * mkt + btc_noise;
        rows.push(vec![voo, qqqm, hack, btc, sgov]);
        cand_rows.push(vec![tlt]);
    }

    let returns = ReturnMatrix {
        tickers: vec![
            "VOO".into(),
            "QQQM".into(),
            "HACK".into(),
            "BTC".into(),
            "SGOV".into(),
        ],
        dates: (0..t as i32).collect(),
        returns: rows,
    };
    let candidates = ReturnMatrix {
        tickers: vec!["TLT".into()],
        dates: (0..t as i32).collect(),
        returns: cand_rows,
    };

    let holdings = vec![
        HoldingProfile {
            ticker: "VOO".into(),
            account_id: "taxable".into(),
            account_name: "Fidelity Brokerage".into(),
            tax_status: AccountTaxStatus::Taxable,
            market_value: 50_000.0,
            cost_basis: 40_000.0,
            expense_ratio: 0.0003,
            dividend_yield: 0.013,
            is_cash_equivalent: false,
            instrument_type: InstrumentType::Etf,
            asset_class: "US Equities".into(),
        },
        HoldingProfile {
            ticker: "QQQM".into(),
            account_id: "ira".into(),
            account_name: "Roth IRA".into(),
            tax_status: AccountTaxStatus::TaxExempt,
            market_value: 25_000.0,
            cost_basis: 20_000.0,
            expense_ratio: 0.0015,
            dividend_yield: 0.006,
            is_cash_equivalent: false,
            instrument_type: InstrumentType::Etf,
            asset_class: "US Equities".into(),
        },
        HoldingProfile {
            ticker: "HACK".into(),
            account_id: "ira".into(),
            account_name: "Roth IRA".into(),
            tax_status: AccountTaxStatus::TaxExempt,
            market_value: 15_000.0,
            cost_basis: 12_000.0,
            expense_ratio: 0.0060,
            dividend_yield: 0.002,
            is_cash_equivalent: false,
            instrument_type: InstrumentType::Etf,
            asset_class: "US Equities".into(),
        },
        HoldingProfile {
            ticker: "BTC".into(),
            account_id: "crypto".into(),
            account_name: "Coinbase".into(),
            tax_status: AccountTaxStatus::Taxable,
            market_value: 10_000.0,
            cost_basis: 6_000.0,
            expense_ratio: 0.0,
            dividend_yield: 0.0,
            is_cash_equivalent: false,
            instrument_type: InstrumentType::Crypto,
            asset_class: "Crypto".into(),
        },
        // Deliberately leave `is_cash_equivalent = false` to verify low-vol auto-detection!
        HoldingProfile {
            ticker: "SGOV".into(),
            account_id: "taxable".into(),
            account_name: "Fidelity Brokerage".into(),
            tax_status: AccountTaxStatus::Taxable,
            market_value: 20_000.0,
            cost_basis: 20_000.0,
            expense_ratio: 0.0009,
            dividend_yield: 0.045,
            is_cash_equivalent: false,
            instrument_type: InstrumentType::Etf,
            asset_class: "Cash".into(),
        },
    ];

    let report = generate_portfolio_advice(&AdvisorRequest {
        holdings,
        returns,
        candidate_hedges: Some(candidates),
        market_regime: None,
        constraints: None,
        config: AdvisorConfig {
            monthly_contribution: 2_500.0,
            ..AdvisorConfig::default()
        },
    })
    .unwrap();

    // 1. SGOV must be auto-separated into the Cash Sleeve so HRP doesn't dump 99% into SGOV.
    assert_eq!(report.cash_sleeve_tickers, vec!["SGOV"]);
    assert!((report.cash_sleeve_value - 20_000.0).abs() < 1e-6);
    assert!(!report.risky_sleeve_tickers.contains(&"SGOV".to_string()));
    assert_eq!(report.risky_sleeve_tickers.len(), 4);

    // 2. HACK -> QQQM (or VOO) inside Roth IRA must be flagged with $0 estimated tax.
    let hack_cons = report
        .consolidations
        .iter()
        .find(|c| c.from_ticker == "HACK")
        .expect("expected HACK consolidation opportunity");
    assert_eq!(hack_cons.estimated_tax_cost, 0.0);
    assert!(hack_cons.annual_fee_savings > 50.0);
    assert_eq!(hack_cons.tax_payback_years, 0.0);

    // 3. BTC high-risk concentration and TLT top hedge must be detected.
    assert!(report
        .actions
        .iter()
        .any(|a| a.category == ActionCategory::TrimRisk && a.headline.contains("BTC")));
    assert_eq!(report.top_hedges[0].ticker, "TLT");
    assert!(report.cash_flow_rebalance.is_some());
    assert!(report
        .llm_context_markdown
        .contains("Keel Quantitative Portfolio Brief"));
}

#[test]
fn constraints_etf_only_allocation_bands_and_socp_vol_cap() {
    // 4 assets: SPY (ETF, US Eq), AAPL (IndividualStock, US Eq), BTC (Crypto), TLT (ETF, Bonds)
    let (mut returns, _) = synthetic_market_returns(300);
    returns.tickers = vec!["SPY".into(), "AAPL".into(), "BTC".into(), "TLT".into()];
    let cov = ledoit_wolf_covariance(&returns, DEFAULT_ANNUALIZATION_FACTOR).unwrap();

    let mut policy = PortfolioConstraints::etf_only(RiskTolerance::Moderate); // max vol 13%
    policy.allocation_bands = vec![
        AllocationBand {
            group: "US Equities".into(),
            min_weight: 0.35,
            max_weight: 0.65,
            target_weight: Some(0.50),
        },
        AllocationBand {
            group: "Bonds".into(),
            min_weight: 0.25,
            max_weight: 0.55,
            target_weight: Some(0.40),
        },
        AllocationBand {
            group: "Crypto".into(),
            min_weight: 0.0,
            max_weight: 0.05,
            target_weight: Some(0.03),
        },
    ];

    // AAPL is deliberately underweight vs target (5% vs 30% target) to prove the solver
    // NEVER buys a single stock under ETF-only policy, even with $20k incoming cash!
    let req = RebalanceRequest {
        target_weights: vec![0.35, 0.30, 0.15, 0.20],
        tax_lots: vec![
            TaxLot {
                lot_id: Some("SPY-1".into()),
                asset_index: 0,
                market_value: 50_000.0,
                cost_basis: 45_000.0,
                is_long_term: true,
                account_id: None,
                tax_status: None,
            },
            TaxLot {
                lot_id: Some("AAPL-LEGACY".into()),
                asset_index: 1,
                market_value: 6_000.0,
                cost_basis: 4_000.0,
                is_long_term: true,
                account_id: None,
                tax_status: None,
            },
            TaxLot {
                lot_id: Some("BTC-1".into()),
                asset_index: 2,
                market_value: 14_000.0,
                cost_basis: 14_000.0,
                is_long_term: true,
                account_id: None,
                tax_status: None,
            },
            TaxLot {
                lot_id: Some("TLT-1".into()),
                asset_index: 3,
                market_value: 10_000.0,
                cost_basis: 10_000.0,
                is_long_term: true,
                account_id: None,
                tax_status: None,
            },
        ],
        incoming_cash: 20_000.0,
        account_incoming_cash: None,
        max_short_term_gain: None,
        max_long_term_gain: Some(10_000.0),
        max_total_tax: None,
        short_term_tax_rate: 0.35,
        long_term_tax_rate: 0.15,
        min_weights: None,
        max_weights: None,
        min_trade_dollars: 0.0,
        instrument_types: Some(vec![
            InstrumentType::Etf,
            InstrumentType::IndividualStock,
            InstrumentType::Crypto,
            InstrumentType::Etf,
        ]),
        asset_groups: Some(vec![
            "US Equities".into(),
            "US Equities".into(),
            "Crypto".into(),
            "Bonds".into(),
        ]),
        constraints: Some(policy.clone()),
    };

    let plan = tax_aware_rebalance(&cov, &req).unwrap();
    // 1. AAPL (IndividualStock) and BTC (Crypto) must NEVER have positive buy trades.
    let aapl_trade = plan.trades.iter().find(|t| t.ticker == "AAPL").unwrap();
    let btc_trade = plan.trades.iter().find(|t| t.ticker == "BTC").unwrap();
    assert!(
        aapl_trade.trade_dollars <= 1e-2,
        "ETF-only policy violated: bought ${} of AAPL",
        aapl_trade.trade_dollars
    );
    assert!(
        btc_trade.trade_dollars <= 1e-2,
        "ETF-only policy violated: bought ${} of BTC",
        btc_trade.trade_dollars
    );

    // 2. Asset-class allocation bands must hold.
    let us_eq_w = plan.optimal_weights[0] + plan.optimal_weights[1];
    let crypto_w = plan.optimal_weights[2];
    let bonds_w = plan.optimal_weights[3];
    assert!((0.35 - 1e-4..=0.65 + 1e-4).contains(&us_eq_w));
    assert!((0.25 - 1e-4..=0.55 + 1e-4).contains(&bonds_w));
    assert!(crypto_w <= 0.05 + 1e-4);

    // 3. Hard SOCP volatility cap (Moderate = 13.0%) must hold!
    assert!(
        plan.portfolio_vol_annualized <= 0.13 + 1e-4,
        "SOCP vol cap violated: {:.4}",
        plan.portfolio_vol_annualized
    );

    // 4. Advisor respects ETF-only in contribution plan & flags allocation drift / vol policy.
    let advice = generate_portfolio_advice(&AdvisorRequest {
        holdings: vec![
            HoldingProfile {
                ticker: "SPY".into(),
                account_id: "tax".into(),
                account_name: "Brokerage".into(),
                tax_status: AccountTaxStatus::Taxable,
                market_value: 50_000.0,
                cost_basis: 45_000.0,
                expense_ratio: 0.0009,
                dividend_yield: 0.013,
                is_cash_equivalent: false,
                instrument_type: InstrumentType::Etf,
                asset_class: "US Equities".into(),
            },
            HoldingProfile {
                ticker: "AAPL".into(),
                account_id: "ira".into(),
                account_name: "Roth IRA".into(),
                tax_status: AccountTaxStatus::TaxExempt,
                market_value: 6_000.0,
                cost_basis: 4_000.0,
                expense_ratio: 0.0,
                dividend_yield: 0.005,
                is_cash_equivalent: false,
                instrument_type: InstrumentType::IndividualStock,
                asset_class: "US Equities".into(),
            },
            HoldingProfile {
                ticker: "BTC".into(),
                account_id: "crypto".into(),
                account_name: "Coinbase".into(),
                tax_status: AccountTaxStatus::Taxable,
                market_value: 14_000.0,
                cost_basis: 14_000.0,
                expense_ratio: 0.0,
                dividend_yield: 0.0,
                is_cash_equivalent: false,
                instrument_type: InstrumentType::Crypto,
                asset_class: "Crypto".into(),
            },
            HoldingProfile {
                ticker: "TLT".into(),
                account_id: "ira".into(),
                account_name: "Roth IRA".into(),
                tax_status: AccountTaxStatus::TaxExempt,
                market_value: 10_000.0,
                cost_basis: 10_000.0,
                expense_ratio: 0.0015,
                dividend_yield: 0.041,
                is_cash_equivalent: false,
                instrument_type: InstrumentType::Etf,
                asset_class: "Bonds".into(),
            },
        ],
        returns,
        candidate_hedges: None,
        market_regime: None,
        constraints: Some(policy),
        config: AdvisorConfig::default(),
    })
    .unwrap();

    // Contribution plan must NEVER route new cash into AAPL or BTC.
    let cf = advice.cash_flow_rebalance.as_ref().unwrap();
    assert!(cf
        .next_contribution_plan
        .iter()
        .all(|a| a.ticker != "AAPL" && a.ticker != "BTC"));
    // Allocation drift actions must flag Bonds underweight and Crypto overweight.
    assert!(advice
        .actions
        .iter()
        .any(|a| a.category == ActionCategory::AllocationDrift && a.headline.contains("Bonds")));
    assert!(advice
        .actions
        .iter()
        .any(|a| a.category == ActionCategory::AllocationDrift && a.headline.contains("Crypto")));
    // LLM context must declare active policy constraints.
    assert!(advice.llm_context_markdown.contains("Policy Constraints:"));
}

#[test]
fn multi_account_rebalance_prefers_sheltered_and_conserves_account_cash() {
    let (returns, _) = synthetic_market_returns(260);
    let cov = ledoit_wolf_covariance(&returns, DEFAULT_ANNUALIZATION_FACTOR).unwrap();

    // Two accounts:
    // - Taxable Brokerage: $50k heavily appreciated SPY ($20k basis) + $2k incoming cash
    // - Roth IRA (TaxExempt): $50k SPY ($25k basis) + $0 incoming cash
    // Target: 60% SPY, 0% QQQ, 0% BTC, 40% TLT, with $0 realized LT gains cap!
    // Solver must sell $40k SPY inside Roth IRA ($0 tax), buy $40k TLT inside Roth IRA,
    // and deploy $2k incoming cash in Taxable without selling taxable SPY or teleporting cash.
    let req = RebalanceRequest {
        target_weights: vec![0.60, 0.0, 0.0, 0.40],
        tax_lots: vec![
            TaxLot {
                lot_id: Some("TAX-SPY".into()),
                asset_index: 0,
                market_value: 50_000.0,
                cost_basis: 20_000.0,
                is_long_term: true,
                account_id: Some("taxable".into()),
                tax_status: Some(AccountTaxStatus::Taxable),
            },
            TaxLot {
                lot_id: Some("ROTH-SPY".into()),
                asset_index: 0,
                market_value: 50_000.0,
                cost_basis: 25_000.0,
                is_long_term: true,
                account_id: Some("roth_ira".into()),
                tax_status: Some(AccountTaxStatus::TaxExempt),
            },
        ],
        incoming_cash: 0.0,
        account_incoming_cash: Some(vec![
            AccountCashContribution {
                account_id: "taxable".into(),
                cash: 2_000.0,
                tax_status: Some(AccountTaxStatus::Taxable),
            },
            AccountCashContribution {
                account_id: "roth_ira".into(),
                cash: 0.0,
                tax_status: Some(AccountTaxStatus::TaxExempt),
            },
        ]),
        max_short_term_gain: Some(0.0),
        max_long_term_gain: Some(0.0),
        max_total_tax: None,
        short_term_tax_rate: 0.35,
        long_term_tax_rate: 0.15,
        min_weights: None,
        max_weights: None,
        min_trade_dollars: 0.0,
        instrument_types: None,
        asset_groups: None,
        constraints: None,
    };

    let plan = tax_aware_rebalance(&cov, &req).unwrap();
    assert!((plan.total_portfolio_value - 102_000.0).abs() < 1e-4);
    assert!(plan.estimated_tax.abs() < 1e-3);
    assert!(plan.realized_long_term_gain <= 1e-2);
    assert!((plan.optimal_weights[3] - 0.40).abs() < 1e-3);

    // Check strict per-account cash conservation: sum(buys - sells) == account_incoming_cash!
    let tax_net: f64 = plan
        .account_trades
        .iter()
        .filter(|t| t.account_id == "taxable")
        .map(|t| t.net_trade_dollars)
        .sum();
    let roth_net: f64 = plan
        .account_trades
        .iter()
        .filter(|t| t.account_id == "roth_ira")
        .map(|t| t.net_trade_dollars)
        .sum();
    assert!(
        (tax_net - 2_000.0).abs() < 1.0,
        "taxable cash conservation violated: {tax_net}"
    );
    assert!(
        roth_net.abs() < 1.0,
        "roth_ira cash conservation violated: {roth_net}"
    );
    // Roth IRA must execute the SPY sell -> TLT buy internally.
    assert!(plan
        .account_trades
        .iter()
        .any(|t| t.account_id == "roth_ira" && t.ticker == "SPY" && t.sell_dollars > 30_000.0));
    assert!(plan
        .account_trades
        .iter()
        .any(|t| t.account_id == "roth_ira" && t.ticker == "TLT" && t.buy_dollars > 30_000.0));
}

#[test]
fn real_market_2021_2024_fixture_regime_backfill_and_risk_checks() {
    let raw = include_str!("fixtures/real_market_2021_2024.json");
    let series: Vec<PriceSeries> = serde_json::from_str(raw).unwrap();
    let by_ticker = |t: &str| -> PriceSeries {
        series
            .iter()
            .find(|s| s.ticker == t)
            .unwrap_or_else(|| panic!("missing ticker {t}"))
            .clone()
    };

    let spy = by_ticker("SPY");
    let qqq = by_ticker("QQQ");
    let tlt = by_ticker("TLT");
    let gld = by_ticker("GLD");
    let hyg = by_ticker("HYG");
    let lqd = by_ticker("LQD");
    let shy = by_ticker("SHY");
    let btc = by_ticker("BTC-USD");

    // 1. Calendar alignment across 252d equities (1005 days) and 365d BTC-USD (1462 days).
    let aligned = align_prices_to_returns(
        &[
            spy.clone(),
            qqq.clone(),
            tlt.clone(),
            gld.clone(),
            hyg.clone(),
            lqd.clone(),
            shy.clone(),
            btc.clone(),
        ],
        &CalendarMode::Intersection,
        ReturnType::Simple,
    )
    .unwrap();
    assert_eq!(aligned.n_obs(), 1004);

    // 2. Quantized market regime on real Oct 2022 bear market vs late 2024 bull rally.
    let oct_2022 = parse_iso_date("2022-10-14").unwrap();
    let oct_idx = aligned
        .dates
        .iter()
        .position(|&d| d >= oct_2022)
        .expect("Oct 2022 date present");
    let regime_oct_2022 = analyze_market_regime(&MarketSentimentInput {
        benchmark_returns: aligned.column(0)[..=oct_idx].to_vec(),
        risk_on_proxy_returns: Some(aligned.column(4)[..=oct_idx].to_vec()),
        defensive_proxy_returns: Some(aligned.column(5)[..=oct_idx].to_vec()),
        vix_levels: None,
        universe_returns: None,
        annualization_factor: 252.0,
    })
    .unwrap();
    assert!(
        matches!(
            regime_oct_2022.regime,
            MarketRegime::Cautious | MarketRegime::RiskOff
        ),
        "expected Oct 2022 bear market to be Cautious/RiskOff, got {:?} ({:.1})",
        regime_oct_2022.regime,
        regime_oct_2022.fear_greed_index
    );
    assert!(regime_oct_2022.benchmark_drawdown > 0.15);

    let dec_2024_idx = aligned.n_obs() - 10; // mid-Dec 2024 calm bull rally
    let regime_dec_2024 = analyze_market_regime(&MarketSentimentInput {
        benchmark_returns: aligned.column(0)[..=dec_2024_idx].to_vec(),
        risk_on_proxy_returns: Some(aligned.column(4)[..=dec_2024_idx].to_vec()),
        defensive_proxy_returns: Some(aligned.column(5)[..=dec_2024_idx].to_vec()),
        vix_levels: None,
        universe_returns: None,
        annualization_factor: 252.0,
    })
    .unwrap();
    assert_eq!(regime_dec_2024.regime, MarketRegime::RiskOn);
    assert!(regime_dec_2024.fear_greed_index > regime_oct_2022.fear_greed_index + 30.0);

    // 3. Real 10% BTC-USD drives >20% risk share; SHY is auto-separated as Cash Sleeve.
    let portfolio_4 = align_prices_to_returns(
        &[spy.clone(), tlt.clone(), gld.clone(), btc.clone()],
        &CalendarMode::Intersection,
        ReturnType::Simple,
    )
    .unwrap();
    let cov4 = ledoit_wolf_covariance(&portfolio_4, 252.0).unwrap();
    let rc4 = risk_contribution(&cov4, &[0.55, 0.20, 0.15, 0.10]).unwrap();
    let btc_rc = rc4
        .contributions
        .iter()
        .find(|c| c.ticker == "BTC-USD")
        .unwrap();
    assert!(
        btc_rc.risk_share > 0.20,
        "expected 10% real BTC to drive >20% risk share, got {:.1}%",
        btc_rc.risk_share * 100.0
    );

    // 4. Factor-backfilled covariance for a young ETF (QQQ truncated to last 120 days).
    let n_q = qqq.dates.len();
    let young_qqq = PriceSeries {
        ticker: "QQQ_YOUNG".into(),
        dates: qqq.dates[(n_q - 120)..].to_vec(),
        prices: qqq.prices[(n_q - 120)..].to_vec(),
    };
    let backfilled = factor_backfilled_covariance(
        &[spy.clone(), young_qqq, tlt.clone(), gld.clone()],
        &[spy.clone(), tlt.clone(), gld.clone()],
        ReturnType::Simple,
        252.0,
    )
    .unwrap();
    // Preserves full 1004-day horizon instead of truncating to 119 days!
    assert_eq!(backfilled.backfilled_returns.n_obs(), 1004);
    let q_stat = &backfilled.asset_history_stats[1];
    assert_eq!(q_stat.observed_days, 119);
    assert_eq!(q_stat.backfilled_days, 885);
    assert!(q_stat.factor_r_squared > 0.70);
    // Backfilled annualized volatility of young QQQ should sit realistically in 15%-35%.
    let q_backfilled_vol = (backfilled.covariance.matrix[1][1] * 252.0).sqrt();
    assert!(
        (0.15..=0.35).contains(&q_backfilled_vol),
        "unexpected backfilled QQQ vol: {:.3}",
        q_backfilled_vol
    );
}
