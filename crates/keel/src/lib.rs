//! `keel` — Pure-Rust Quantitative Portfolio Risk Analytics & Optimization Engine.
//!
//! Organized into four cohesive modules covering all 9 analytics & optimization engines:
//! - [`data`]: Calendar alignment (252d equity vs. 365d crypto), simple/log returns,
//!   static-holdings backtesting, Time-Weighted Returns (TWR), and Ledoit-Wolf shrinkage.
//! - [`correlation`]: Rolling & downside correlation regime shifts, PCA Effective Number of Bets,
//!   and Mantegna Correlation Minimum Spanning Tree (MST).
//! - [`risk`]: Dollar Weight vs. Risk Contribution (MCTR), Historical & Multivariate Student-t CVaR,
//!   and rolling Factor Exposure OLS regression.
//! - [`optimize`]: Hierarchical Risk Parity (HRP), Marginal Hedge Scanner, and Tax-Aware
//!   Rebalancing Solver (`clarabel` QP).

pub mod advisor;
pub mod constraints;
pub mod correlation;
pub mod data;
pub mod error;
pub mod optimize;
pub mod regime;
pub mod risk;

pub use advisor::{
    generate_portfolio_advice, AccountTaxStatus, ActionCategory, ActionPriority, AdvisorConfig,
    AdvisorRequest, AdvisoryAction, CashFlowRebalanceSummary, ConsolidationOpportunity,
    ContributionAllocation, HoldingProfile, PortfolioAdvisoryReport,
};
pub use constraints::{AllocationBand, InstrumentType, PortfolioConstraints, RiskTolerance};
pub use correlation::{
    correlation_mst, effective_number_of_bets, mantegna_distance, rolling_correlation_regime,
    CorrelationDrift, CorrelationMst, CorrelationRegimeReport, EffectiveBetsReport, MstEdge,
    MstNode, RollingAvgCorrelationPoint, RollingCorrelationConfig,
};
pub use data::{
    align_prices_to_returns, compute_twr, covariance_to_correlation, factor_backfilled_covariance,
    format_iso_date, ledoit_wolf_covariance, parse_iso_date, sample_covariance,
    static_portfolio_returns, AssetBackfillStat, BackfilledCovarianceReport, CalendarMode,
    CashFlowTiming, CovarianceEstimate, PriceSeries, ReturnMatrix, ReturnType, TwrSeries,
    ValuationPoint, DEFAULT_ANNUALIZATION_FACTOR,
};
pub use error::{KeelError, Result};
pub use optimize::{
    hierarchical_risk_parity, marginal_hedge_scanner, tax_aware_rebalance, AccountAssetTrade,
    AccountCashContribution, AssetTrade, HedgeCandidateResult, HrpResult, LinkageMethod, LotSale,
    RebalancePlan, RebalanceRequest, TaxLot,
};
pub use regime::{
    analyze_market_regime, MarketRegime, MarketRegimeReport, MarketSentimentInput,
    SentimentFactorSignal,
};
pub use risk::{
    factor_exposure_regression, historical_cvar, risk_contribution, student_t_cvar,
    AssetRiskContribution, CvarReport, FactorExposureReport, FactorRegressionSnapshot,
    RiskContributionReport, StudentTCvarConfig,
};
