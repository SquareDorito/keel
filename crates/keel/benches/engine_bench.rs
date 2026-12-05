use std::time::Duration;

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use keel::{
    correlation_mst, covariance_to_correlation, effective_number_of_bets,
    factor_exposure_regression, hierarchical_risk_parity, historical_cvar, ledoit_wolf_covariance,
    marginal_hedge_scanner, risk_contribution, rolling_correlation_regime,
    static_portfolio_returns, student_t_cvar, tax_aware_rebalance, LinkageMethod, RebalanceRequest,
    ReturnMatrix, RollingCorrelationConfig, StudentTCvarConfig, TaxLot,
    DEFAULT_ANNUALIZATION_FACTOR,
};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;

fn gen_returns(n: usize, t: usize, seed: u64) -> (ReturnMatrix, Vec<f64>) {
    let mut rng = SmallRng::seed_from_u64(seed);
    let tickers: Vec<String> = (0..n).map(|i| format!("T{i:03}")).collect();
    let dates: Vec<i32> = (0..t as i32).map(|d| 19_000 + d).collect();
    let mut rows = Vec::with_capacity(t);
    let mut bench = Vec::with_capacity(t);

    // 3 common market/sector factors + idiosyncratic noise for realistic covariance structure.
    let betas: Vec<[f64; 3]> = (0..n)
        .map(|i| {
            let b0 = 0.6 + (i % 5) as f64 * 0.2;
            let b1 = if i % 3 == 0 { 0.4 } else { -0.15 };
            let b2 = if i % 4 == 0 { -0.3 } else { 0.2 };
            [b0, b1, b2]
        })
        .collect();

    for _ in 0..t {
        let f0: f64 = 0.0003 + 0.010 * rng.sample::<f64, _>(StandardNormal);
        let f1: f64 = 0.007 * rng.sample::<f64, _>(StandardNormal);
        let f2: f64 = 0.006 * rng.sample::<f64, _>(StandardNormal);
        bench.push(f0);

        let mut row = Vec::with_capacity(n);
        for b in &betas {
            let eps: f64 = 0.012 * rng.sample::<f64, _>(StandardNormal);
            row.push(b[0] * f0 + b[1] * f1 + b[2] * f2 + eps);
        }
        rows.push(row);
    }

    (
        ReturnMatrix {
            tickers,
            dates,
            returns: rows,
        },
        bench,
    )
}

fn gen_rebalance_request(n: usize, lots_per_asset: usize) -> RebalanceRequest {
    let mut tax_lots = Vec::with_capacity(n * lots_per_asset);
    let mut target_weights = Vec::with_capacity(n);
    let equal = 1.0 / (n as f64);

    for i in 0..n {
        // Skew current holdings vs equal-weight target so rebalancing has real work to do.
        let skew = if i % 2 == 0 { 1.5 } else { 0.5 };
        let asset_val = 10_000.0 * skew;
        for l in 0..lots_per_asset {
            let mv = asset_val / (lots_per_asset as f64);
            let gain_mult = if l % 3 == 0 {
                0.70 // +30% gain
            } else if l % 3 == 1 {
                1.10 // underwater loss lot
            } else {
                0.92 // modest gain
            };
            tax_lots.push(TaxLot {
                lot_id: Some(format!("L{i}_{l}")),
                asset_index: i,
                market_value: mv,
                cost_basis: mv * gain_mult,
                is_long_term: l % 2 == 0,
                account_id: None,
                tax_status: None,
            });
        }
        target_weights.push(equal);
    }

    RebalanceRequest {
        target_weights,
        tax_lots,
        incoming_cash: (n as f64) * 500.0,
        account_incoming_cash: None,
        max_short_term_gain: Some((n as f64) * 150.0),
        max_long_term_gain: Some((n as f64) * 500.0),
        max_total_tax: None,
        short_term_tax_rate: 0.35,
        long_term_tax_rate: 0.15,
        min_weights: None,
        max_weights: None,
        min_trade_dollars: 100.0,
        instrument_types: None,
        asset_groups: None,
        constraints: None,
    }
}

fn bench_keel(c: &mut Criterion) {
    let shapes = [
        (
            "retail_20x504",
            20usize,
            504usize,
            10usize,
            50_000usize,
            2usize,
        ),
        (
            "large_80x1260",
            80usize,
            1260usize,
            15usize,
            100_000usize,
            3usize,
        ),
    ];

    for (label, n, t, n_cands, n_sims, lots_per_asset) in shapes {
        let (returns, bench) = gen_returns(n, t, 42);
        let (factors, _) = gen_returns(5, t, 99);
        let (candidates, _) = gen_returns(n_cands, t, 777);
        let weights = vec![1.0 / (n as f64); n];
        let means = vec![0.0003; n];
        let cov = ledoit_wolf_covariance(&returns, DEFAULT_ANNUALIZATION_FACTOR).unwrap();
        let corr = covariance_to_correlation(&cov.matrix).unwrap();
        let port_rets = static_portfolio_returns(&returns, &weights).unwrap();
        let rebal_req = gen_rebalance_request(n, lots_per_asset);

        let mut group = c.benchmark_group(label);
        group.sample_size(20);
        group.warm_up_time(Duration::from_millis(400));
        group.measurement_time(Duration::from_secs(2));

        group.bench_function(BenchmarkId::new("0_ledoit_wolf", label), |b| {
            b.iter(|| {
                ledoit_wolf_covariance(black_box(&returns), DEFAULT_ANNUALIZATION_FACTOR).unwrap()
            })
        });

        let rc_cfg = RollingCorrelationConfig::default();
        group.bench_function(BenchmarkId::new("1_rolling_corr_regime", label), |b| {
            b.iter(|| {
                rolling_correlation_regime(
                    black_box(&returns),
                    black_box(Some(bench.as_slice())),
                    black_box(&rc_cfg),
                )
                .unwrap()
            })
        });

        group.bench_function(BenchmarkId::new("2_pca_enb", label), |b| {
            b.iter(|| {
                effective_number_of_bets(black_box(&cov), black_box(Some(weights.as_slice())))
                    .unwrap()
            })
        });

        group.bench_function(BenchmarkId::new("3_correlation_mst", label), |b| {
            b.iter(|| correlation_mst(black_box(&returns.tickers), black_box(&corr)).unwrap())
        });

        group.bench_function(BenchmarkId::new("4_risk_contribution", label), |b| {
            b.iter(|| risk_contribution(black_box(&cov), black_box(&weights)).unwrap())
        });

        group.bench_function(BenchmarkId::new("5a_historical_cvar", label), |b| {
            b.iter(|| historical_cvar(black_box(&port_rets), 0.95).unwrap())
        });

        let t_cfg = StudentTCvarConfig {
            confidence: 0.95,
            degrees_of_freedom: 5.0,
            n_simulations: n_sims,
            horizon_days: 1,
            seed: Some(42),
        };
        group.bench_function(BenchmarkId::new("5b_student_t_cvar", label), |b| {
            b.iter(|| {
                student_t_cvar(
                    black_box(&means),
                    black_box(&cov),
                    black_box(&weights),
                    black_box(&t_cfg),
                )
                .unwrap()
            })
        });

        group.bench_function(BenchmarkId::new("6_factor_ols_rolling", label), |b| {
            b.iter(|| {
                factor_exposure_regression(
                    black_box(&port_rets),
                    black_box(&factors),
                    60,
                    DEFAULT_ANNUALIZATION_FACTOR,
                )
                .unwrap()
            })
        });

        group.bench_function(BenchmarkId::new("7_hrp_ward", label), |b| {
            b.iter(|| hierarchical_risk_parity(black_box(&cov), LinkageMethod::Ward).unwrap())
        });

        group.bench_function(BenchmarkId::new("8_marginal_hedge_scanner", label), |b| {
            b.iter(|| {
                marginal_hedge_scanner(
                    black_box(&returns),
                    black_box(&weights),
                    black_box(&candidates),
                    0.10,
                    0.04,
                    DEFAULT_ANNUALIZATION_FACTOR,
                )
                .unwrap()
            })
        });

        group.bench_function(BenchmarkId::new("9_tax_aware_rebalance", label), |b| {
            b.iter(|| tax_aware_rebalance(black_box(&cov), black_box(&rebal_req)).unwrap())
        });

        group.finish();
    }
}

criterion_group!(benches, bench_keel);
criterion_main!(benches);
