/**
 * Complete TypeScript definitions for `keel-wasm` (1:1 mirror of Rust `serde` structs).
 */

export type ReturnType = "simple" | "log";
export type CashFlowTiming = "start_of_period" | "end_of_period";
export type LinkageMethod = "single" | "ward";
export type AccountTaxStatus = "taxable" | "tax_deferred" | "tax_exempt";
export type MarketRegime = "risk_on" | "neutral" | "cautious" | "risk_off";
export type ActionPriority = "high" | "medium" | "low";
export type ActionCategory =
  | "consolidate"
  | "trim_risk"
  | "add_hedge"
  | "tax_location"
  | "cash_flow_rebalance"
  | "allocation_drift"
  | "regime_alert";

export type InstrumentType =
  | "etf"
  | "mutual_fund"
  | "individual_stock"
  | "crypto"
  | "bond"
  | "cash"
  | "other";

export type CalendarMode =
  | { mode: "intersection" }
  | { mode: "reference_calendar"; dates: number[] };

export type RiskTolerance =
  | { profile: "conservative" }
  | { profile: "moderate" }
  | { profile: "growth" }
  | { profile: "aggressive" }
  | {
      profile: "custom";
      max_portfolio_vol_annualized: number;
      target_cash_weight: number;
      max_single_asset_weight: number;
    };

export interface PriceSeries {
  ticker: string;
  /** Monotonically increasing epoch day integers (days since 1970-01-01). */
  dates: number[];
  prices: number[];
}

export interface ReturnMatrix {
  tickers: string[];
  dates: number[];
  /** Row-major T x N matrix (`returns[t][i]`). */
  returns: number[][];
}

export interface CovarianceEstimate {
  tickers: string[];
  matrix: number[][];
  shrinkage_intensity: number;
  sample_size: number;
  annualization_factor: number;
}

export interface AssetBackfillStat {
  ticker: string;
  observed_days: number;
  backfilled_days: number;
  factor_r_squared: number;
  residual_vol_annualized: number;
}

export interface BackfilledCovarianceReport {
  covariance: CovarianceEstimate;
  backfilled_returns: ReturnMatrix;
  asset_history_stats: AssetBackfillStat[];
}

export interface ValuationPoint {
  date: number;
  ending_value: number;
  external_cash_flow: number;
}

export interface TwrSeries {
  dates: number[];
  returns: number[];
  cumulative_growth: number[];
  total_return: number;
}

export interface RollingCorrelationConfig {
  baseline_window: number;
  short_window: number;
  top_n_drifts: number;
  downside_threshold: number;
}

export interface CorrelationDrift {
  ticker_a: string;
  ticker_b: string;
  baseline: number;
  short_term: number;
  delta: number;
}

export interface RollingAvgCorrelationPoint {
  date: number;
  avg_correlation: number;
}

export interface CorrelationRegimeReport {
  tickers: string[];
  baseline_obs: number;
  short_obs: number;
  baseline_correlation: number[][];
  short_term_correlation: number[][];
  top_drifts: CorrelationDrift[];
  downside_correlation: number[][] | null;
  downside_obs: number;
  rolling_avg_correlation: RollingAvgCorrelationPoint[];
}

export interface EffectiveBetsReport {
  n_assets: number;
  effective_bets: number;
  eigenvalue_enb: number;
  explained_variance_ratios: number[];
  principal_risk_shares: number[];
}

export interface MstNode {
  id: number;
  ticker: string;
  degree: number;
}

export interface MstEdge {
  source: number;
  target: number;
  source_ticker: string;
  target_ticker: string;
  distance: number;
  correlation: number;
}

export interface CorrelationMst {
  nodes: MstNode[];
  edges: MstEdge[];
  total_distance: number;
}

export interface AssetRiskContribution {
  ticker: string;
  dollar_weight: number;
  risk_share: number;
  mctr_annualized: number;
  component_vol_annualized: number;
  standalone_vol_annualized: number;
}

export interface RiskContributionReport {
  portfolio_vol_daily: number;
  portfolio_vol_annualized: number;
  diversification_ratio: number;
  contributions: AssetRiskContribution[];
}

export interface StudentTCvarConfig {
  confidence: number;
  degrees_of_freedom: number;
  n_simulations: number;
  horizon_days: number;
  seed?: number | null;
}

export interface CvarReport {
  confidence: number;
  var: number;
  cvar: number;
  worst_loss: number;
  mean_return: number;
  max_drawdown: number | null;
  sample_size: number;
}

export interface FactorRegressionSnapshot {
  date: number | null;
  alpha_daily: number;
  alpha_annualized: number;
  betas: number[];
  r_squared: number;
  adj_r_squared: number;
  idiosyncratic_vol_annualized: number;
}

export interface FactorExposureReport {
  factor_names: string[];
  full_sample: FactorRegressionSnapshot;
  rolling_window: number;
  rolling: FactorRegressionSnapshot[];
}

export interface HrpResult {
  tickers: string[];
  weights: number[];
  leaf_order: number[];
  portfolio_vol_annualized: number;
}

export interface HedgeCandidateResult {
  ticker: string;
  correlation_to_portfolio: number;
  base_vol_annualized: number;
  new_vol_annualized: number;
  vol_reduction: number;
  variance_reduction_per_dollar: number;
  sharpe_delta: number;
  base_sharpe: number;
  new_sharpe: number;
}

export interface AllocationBand {
  group: string;
  min_weight: number;
  max_weight: number;
  target_weight?: number | null;
}

export interface PortfolioConstraints {
  allowed_buy_instruments?: InstrumentType[] | null;
  blocked_buy_instruments?: InstrumentType[];
  no_buy_tickers?: string[];
  no_sell_tickers?: string[];
  risk_tolerance?: RiskTolerance | null;
  max_portfolio_vol_annualized?: number | null;
  max_single_asset_weight?: number | null;
  allocation_bands?: AllocationBand[];
}

export interface TaxLot {
  lot_id?: string | null;
  asset_index: number;
  market_value: number;
  cost_basis: number;
  is_long_term: boolean;
  account_id?: string | null;
  tax_status?: AccountTaxStatus | null;
}

export interface AccountCashContribution {
  account_id: string;
  cash: number;
  tax_status?: AccountTaxStatus | null;
}

export interface RebalanceRequest {
  target_weights: number[];
  tax_lots: TaxLot[];
  incoming_cash: number;
  account_incoming_cash?: AccountCashContribution[] | null;
  max_short_term_gain?: number | null;
  max_long_term_gain?: number | null;
  max_total_tax?: number | null;
  short_term_tax_rate: number;
  long_term_tax_rate: number;
  min_weights?: number[] | null;
  max_weights?: number[] | null;
  min_trade_dollars: number;
  instrument_types?: InstrumentType[] | null;
  asset_groups?: string[] | null;
  constraints?: PortfolioConstraints | null;
}

export interface LotSale {
  lot_id: string | null;
  account_id: string | null;
  tax_status: AccountTaxStatus;
  asset_index: number;
  ticker: string;
  sell_dollars: number;
  realized_gain: number;
  is_long_term: boolean;
}

export interface AccountAssetTrade {
  account_id: string;
  tax_status: AccountTaxStatus;
  ticker: string;
  buy_dollars: number;
  sell_dollars: number;
  net_trade_dollars: number;
}

export interface AssetTrade {
  ticker: string;
  current_weight: number;
  target_weight: number;
  optimal_weight: number;
  trade_dollars: number;
}

export interface RebalancePlan {
  total_portfolio_value: number;
  optimal_weights: number[];
  trades: AssetTrade[];
  account_trades: AccountAssetTrade[];
  lot_sales: LotSale[];
  realized_short_term_gain: number;
  realized_long_term_gain: number;
  estimated_tax: number;
  tracking_error_annualized: number;
  portfolio_vol_annualized: number;
  solver_status: string;
}

export interface SentimentFactorSignal {
  name: string;
  raw_value: number;
  score: number;
  z_score: number;
  weight: number;
  interpretation: string;
}

export interface MarketSentimentInput {
  benchmark_returns: number[];
  risk_on_proxy_returns?: number[] | null;
  defensive_proxy_returns?: number[] | null;
  vix_levels?: number[] | null;
  universe_returns?: ReturnMatrix | null;
  annualization_factor: number;
}

export interface MarketRegimeReport {
  composite_score: number;
  fear_greed_index: number;
  regime: MarketRegime;
  defensive_tilt_strength: number;
  short_vol_annualized: number;
  long_vol_annualized: number;
  benchmark_drawdown: number;
  signals: SentimentFactorSignal[];
  summary: string;
}

export interface HoldingProfile {
  ticker: string;
  account_id: string;
  account_name: string;
  tax_status: AccountTaxStatus;
  market_value: number;
  cost_basis: number;
  expense_ratio: number;
  dividend_yield: number;
  is_cash_equivalent: boolean;
  instrument_type?: InstrumentType;
  asset_class?: string;
}

export interface AdvisorConfig {
  monthly_contribution: number;
  overlap_correlation_threshold: number;
  risk_concentration_ratio: number;
  capital_gains_tax_rate: number;
  risk_free_rate_annual: number;
  annualization_factor: number;
}

export interface AdvisorRequest {
  holdings: HoldingProfile[];
  returns: ReturnMatrix;
  candidate_hedges?: ReturnMatrix | null;
  market_regime?: MarketRegimeReport | null;
  constraints?: PortfolioConstraints | null;
  config: AdvisorConfig;
}

export interface ConsolidationOpportunity {
  from_ticker: string;
  into_ticker: string;
  account_name: string;
  tax_status: AccountTaxStatus;
  correlation: number;
  pairwise_tracking_error_annualized: number;
  position_value: number;
  annual_fee_savings: number;
  estimated_tax_cost: number;
  tax_payback_years: number;
  summary: string;
}

export interface ContributionAllocation {
  ticker: string;
  dollars: number;
  share_of_contribution: number;
  current_risky_weight: number;
  target_risky_weight: number;
}

export interface CashFlowRebalanceSummary {
  monthly_contribution: number;
  underweight_gap_dollars: number;
  estimated_months_no_sell: number | null;
  next_contribution_plan: ContributionAllocation[];
}

export interface AdvisoryAction {
  priority: ActionPriority;
  category: ActionCategory;
  headline: string;
  rationale: string;
  estimated_impact: string;
}

export interface PortfolioAdvisoryReport {
  total_portfolio_value: number;
  cash_sleeve_value: number;
  cash_sleeve_weight: number;
  risky_sleeve_value: number;
  risky_sleeve_tickers: string[];
  cash_sleeve_tickers: string[];
  weighted_expense_ratio: number;
  estimated_annual_fees: number;
  risky_risk_contribution: RiskContributionReport | null;
  risky_effective_bets: EffectiveBetsReport | null;
  risky_hrp_targets: HrpResult | null;
  risky_historical_cvar_95: CvarReport | null;
  risky_student_t_cvar_95: CvarReport | null;
  top_hedges: HedgeCandidateResult[];
  consolidations: ConsolidationOpportunity[];
  cash_flow_rebalance: CashFlowRebalanceSummary | null;
  market_regime: MarketRegimeReport | null;
  actions: AdvisoryAction[];
  llm_context_markdown: string;
}

/**
 * Helper to create an ETF-only policy constraint (for employer single-stock restrictions).
 */
export function etfOnlyConstraints(
  risk_tolerance: RiskTolerance,
  allocation_bands: AllocationBand[] = []
): PortfolioConstraints {
  return {
    allowed_buy_instruments: ["etf"],
    blocked_buy_instruments: ["individual_stock"],
    no_buy_tickers: [],
    no_sell_tickers: [],
    risk_tolerance,
    allocation_bands,
  };
}
