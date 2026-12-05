use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::constraints::{InstrumentType, PortfolioConstraints};
use crate::correlation::{effective_number_of_bets, EffectiveBetsReport};
use crate::data::{
    covariance_to_correlation, ledoit_wolf_covariance, static_portfolio_returns, ReturnMatrix,
    DEFAULT_ANNUALIZATION_FACTOR,
};
use crate::error::{KeelError, Result};
use crate::optimize::{
    hierarchical_risk_parity, marginal_hedge_scanner, HedgeCandidateResult, HrpResult,
    LinkageMethod,
};
use crate::regime::{MarketRegime, MarketRegimeReport};
use crate::risk::{
    historical_cvar, risk_contribution, student_t_cvar, CvarReport, RiskContributionReport,
    StudentTCvarConfig,
};

/// Tax wrapper classification matching Kanso account subtypes (`brokerage`, `401k`, `ira`, `crypto`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AccountTaxStatus {
    /// Standard taxable brokerage or crypto account (realizing gains triggers tax).
    Taxable,
    /// Traditional 401(k) / Traditional IRA ($0 tax on internal rebalancing).
    TaxDeferred,
    /// Roth IRA / HSA ($0 tax on internal rebalancing & tax-free growth).
    TaxExempt,
}

impl AccountTaxStatus {
    pub fn is_tax_sheltered(self) -> bool {
        matches!(
            self,
            AccountTaxStatus::TaxDeferred | AccountTaxStatus::TaxExempt
        )
    }
}

/// Account-level holding metadata (mirrors Kanso's `Holding` + `Account` models).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HoldingProfile {
    pub ticker: String,
    pub account_id: String,
    pub account_name: String,
    pub tax_status: AccountTaxStatus,
    pub market_value: f64,
    pub cost_basis: f64,
    /// Annual expense ratio as a decimal (e.g., `0.0035` = 0.35%).
    pub expense_ratio: f64,
    /// Annual dividend/distribution yield as a decimal (e.g., `0.035` = 3.5%).
    pub dividend_yield: f64,
    /// Explicit cash/T-bill flag (e.g., `SGOV`, `SHV`, `BIL`, money market).
    /// Holdings with annualized realized volatility `< 2.5%` are also auto-classified as cash sleeve.
    pub is_cash_equivalent: bool,
    /// Security type used for compliance rules (e.g., ETF-only buys, single-stock hold-only).
    #[serde(default)]
    pub instrument_type: InstrumentType,
    /// Asset-class / sleeve label (e.g., `"US Equities"`, `"International Equities"`, `"Bonds"`, `"Crypto"`).
    #[serde(default)]
    pub asset_class: String,
}

/// Configuration for the Layer 2/3 Deterministic Reasoning & Consolidation Engine.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdvisorConfig {
    /// Expected monthly cash contribution in dollars (for "No-Sell" contribution rebalancing).
    pub monthly_contribution: f64,
    /// Minimum pairwise correlation to flag overlapping/redundant funds (default `0.88`).
    pub overlap_correlation_threshold: f64,
    /// Minimum `risk_share / dollar_weight` multiple to flag hidden risk concentration (default `1.75`).
    pub risk_concentration_ratio: f64,
    /// Marginal capital gains tax rate used for taxable consolidation estimates (default `0.15`).
    pub capital_gains_tax_rate: f64,
    /// Annual risk-free rate for hedge scanner Sharpe calculations (default `0.04`).
    pub risk_free_rate_annual: f64,
    /// Periods per year (default `252.0`).
    pub annualization_factor: f64,
}

impl Default for AdvisorConfig {
    fn default() -> Self {
        Self {
            monthly_contribution: 2_000.0,
            overlap_correlation_threshold: 0.88,
            risk_concentration_ratio: 1.75,
            capital_gains_tax_rate: 0.15,
            risk_free_rate_annual: 0.04,
            annualization_factor: DEFAULT_ANNUALIZATION_FACTOR,
        }
    }
}

/// Input bundle for Module 11: Deterministic Portfolio Advisory & Reasoning Layer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdvisorRequest {
    pub holdings: Vec<HoldingProfile>,
    /// Historical aligned return matrix covering all unique tickers in `holdings`
    /// (cash holdings without return columns are tolerated if `is_cash_equivalent == true`).
    pub returns: ReturnMatrix,
    /// Optional universe of outside hedge candidates (e.g., `TLT`, `GLD`, `TIP`, `VXUS`, `DBMF`).
    pub candidate_hedges: Option<ReturnMatrix>,
    /// Optional quantized market sentiment report from Module 10 (`analyze_market_regime`).
    pub market_regime: Option<MarketRegimeReport>,
    /// Optional compliance, risk-tolerance, and asset-class allocation-band constraints.
    #[serde(default)]
    pub constraints: Option<PortfolioConstraints>,
    pub config: AdvisorConfig,
}

/// Severity priority for an advisory action.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionPriority {
    High,
    Medium,
    Low,
}

/// Category of advisory recommendation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionCategory {
    Consolidate,
    TrimRisk,
    AddHedge,
    TaxLocation,
    CashFlowRebalance,
    AllocationDrift,
    RegimeAlert,
}

/// Concrete fee-vs-tax portfolio consolidation opportunity between two highly correlated holdings.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConsolidationOpportunity {
    pub from_ticker: String,
    pub into_ticker: String,
    pub account_name: String,
    pub tax_status: AccountTaxStatus,
    pub correlation: f64,
    /// Annualized return spread volatility between `from_ticker` and `into_ticker`.
    pub pairwise_tracking_error_annualized: f64,
    pub position_value: f64,
    pub annual_fee_savings: f64,
    pub estimated_tax_cost: f64,
    /// Years of fee savings needed to pay back capital gains tax (`0.0` in IRA/401k or loss lots).
    pub tax_payback_years: f64,
    pub summary: String,
}

/// Concrete next-month cash allocation for contribution-only ("no-sell") rebalancing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContributionAllocation {
    pub ticker: String,
    pub dollars: f64,
    pub share_of_contribution: f64,
    pub current_risky_weight: f64,
    pub target_risky_weight: f64,
}

/// Summary of how long cash contributions alone take to converge toward HRP target weights.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CashFlowRebalanceSummary {
    pub monthly_contribution: f64,
    /// Total buy dollars needed across underweight tickers to close current weight gaps without selling.
    pub underweight_gap_dollars: f64,
    /// Approximate months of contributions to close the gap with `$0` taxable sales.
    pub estimated_months_no_sell: Option<f64>,
    pub next_contribution_plan: Vec<ContributionAllocation>,
}

/// Prioritized, quantitatively grounded advisory recommendation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdvisoryAction {
    pub priority: ActionPriority,
    pub category: ActionCategory,
    pub headline: String,
    pub rationale: String,
    pub estimated_impact: String,
}

/// Complete output of Module 11: Deterministic Advisory, Consolidation & Reasoning Brief.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PortfolioAdvisoryReport {
    pub total_portfolio_value: f64,
    pub cash_sleeve_value: f64,
    pub cash_sleeve_weight: f64,
    pub risky_sleeve_value: f64,
    pub risky_sleeve_tickers: Vec<String>,
    pub cash_sleeve_tickers: Vec<String>,
    /// Weighted annual expense ratio across all holdings (decimal, e.g., `0.0018` = 0.18%).
    pub weighted_expense_ratio: f64,
    pub estimated_annual_fees: f64,
    /// Risk contribution computed strictly on the Risky Sleeve (unskewed by cash/T-bills).
    pub risky_risk_contribution: Option<RiskContributionReport>,
    /// Effective Number of Bets computed strictly on the Risky Sleeve.
    pub risky_effective_bets: Option<EffectiveBetsReport>,
    /// HRP (Ward) target weights computed strictly on the Risky Sleeve.
    pub risky_hrp_targets: Option<HrpResult>,
    /// Historical 95% CVaR of the Risky Sleeve.
    pub risky_historical_cvar_95: Option<CvarReport>,
    /// Student-t 95% CVaR of the Risky Sleeve.
    pub risky_student_t_cvar_95: Option<CvarReport>,
    /// Top ranked external hedges (when `candidate_hedges` were provided).
    pub top_hedges: Vec<HedgeCandidateResult>,
    /// Redundant high-correlation holdings ranked by fee savings and tax efficiency.
    pub consolidations: Vec<ConsolidationOpportunity>,
    /// Contribution-only ("no-sell") rebalancing estimate toward HRP target weights.
    pub cash_flow_rebalance: Option<CashFlowRebalanceSummary>,
    /// Quantized market regime context (echoed if provided).
    pub market_regime: Option<MarketRegimeReport>,
    /// Ranked list of concrete advisory actions.
    pub actions: Vec<AdvisoryAction>,
    /// Compact, grounded Markdown context block ready to pass directly into an LLM chat/reasoning layer.
    pub llm_context_markdown: String,
}

/// Module 11: Generate deterministic portfolio consolidation, risk, tax-location, and
/// regime-aware advisory recommendations + an LLM-ready structured reasoning brief.
pub fn generate_portfolio_advice(req: &AdvisorRequest) -> Result<PortfolioAdvisoryReport> {
    if req.holdings.is_empty() {
        return Err(KeelError::EmptyInput("AdvisorRequest.holdings"));
    }
    req.returns.validate()?;

    let ann =
        if req.config.annualization_factor > 0.0 && req.config.annualization_factor.is_finite() {
            req.config.annualization_factor
        } else {
            DEFAULT_ANNUALIZATION_FACTOR
        };

    // Map ticker -> column index in `req.returns`.
    let ticker_to_col: HashMap<&str, usize> = req
        .returns
        .tickers
        .iter()
        .enumerate()
        .map(|(idx, t)| (t.as_str(), idx))
        .collect();

    // Compute per-ticker standalone annualized vol from `req.returns` to auto-detect cash/T-bills.
    let n_ret = req.returns.n_assets();
    let t_obs = req.returns.n_obs() as f64;
    let mut col_means = vec![0.0; n_ret];
    for row in &req.returns.returns {
        for (m, &v) in col_means.iter_mut().zip(row.iter()) {
            *m += v;
        }
    }
    for m in &mut col_means {
        *m /= t_obs;
    }
    let mut col_ann_vol = vec![0.0; n_ret];
    for row in &req.returns.returns {
        for (j, &v) in row.iter().enumerate() {
            let d = v - col_means[j];
            col_ann_vol[j] += d * d;
        }
    }
    for v in &mut col_ann_vol {
        *v = (*v / (t_obs - 1.0).max(1.0)).sqrt() * ann.sqrt();
    }

    // Aggregate holdings into Cash Sleeve vs. Risky Sleeve.
    let mut total_value = 0.0;
    let mut weighted_er_num = 0.0;
    let mut cash_value = 0.0;
    let mut cash_tickers: Vec<String> = Vec::new();
    let mut risky_value_by_ticker: HashMap<String, f64> = HashMap::new();
    let mut ticker_er: HashMap<String, f64> = HashMap::new();
    let mut ticker_inst: HashMap<String, InstrumentType> = HashMap::new();
    let mut group_values: HashMap<String, f64> = HashMap::new();

    for h in &req.holdings {
        if h.market_value < 0.0 || !h.market_value.is_finite() {
            return Err(KeelError::InvalidParameter(format!(
                "holding '{}' market_value must be non-negative and finite",
                h.ticker
            )));
        }
        total_value += h.market_value;
        weighted_er_num += h.market_value * h.expense_ratio.max(0.0);
        ticker_er
            .entry(h.ticker.clone())
            .and_modify(|er| *er = er.min(h.expense_ratio.max(0.0)))
            .or_insert(h.expense_ratio.max(0.0));
        ticker_inst
            .entry(h.ticker.clone())
            .or_insert(h.instrument_type);
        if !h.asset_class.is_empty() {
            *group_values
                .entry(h.asset_class.to_ascii_lowercase())
                .or_insert(0.0) += h.market_value;
        }

        let is_low_vol_cash = ticker_to_col
            .get(h.ticker.as_str())
            .map(|&col| col_ann_vol[col] < 0.025)
            .unwrap_or(false);

        if h.is_cash_equivalent || is_low_vol_cash {
            cash_value += h.market_value;
            if !cash_tickers.contains(&h.ticker) {
                cash_tickers.push(h.ticker.clone());
            }
        } else {
            if !ticker_to_col.contains_key(h.ticker.as_str()) {
                return Err(KeelError::InvalidParameter(format!(
                    "risky holding '{}' not found in ReturnMatrix.tickers",
                    h.ticker
                )));
            }
            *risky_value_by_ticker.entry(h.ticker.clone()).or_insert(0.0) += h.market_value;
        }
    }

    if total_value <= 1e-9 {
        return Err(KeelError::InvalidParameter(
            "total portfolio market value must be positive".into(),
        ));
    }

    let weighted_expense_ratio = weighted_er_num / total_value;
    let estimated_annual_fees = weighted_er_num;
    let cash_sleeve_weight = cash_value / total_value;

    // Build deterministic sorted Risky Sleeve order (descending by market value).
    let mut risky_pairs: Vec<(String, f64)> = risky_value_by_ticker
        .into_iter()
        .filter(|(_, v)| *v > 1e-9)
        .collect();
    risky_pairs.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });

    let risky_sleeve_value: f64 = risky_pairs.iter().map(|(_, v)| *v).sum();
    let risky_sleeve_tickers: Vec<String> = risky_pairs.iter().map(|(t, _)| t.clone()).collect();
    let risky_weights: Vec<f64> = if risky_sleeve_value > 1e-9 {
        risky_pairs
            .iter()
            .map(|(_, v)| *v / risky_sleeve_value)
            .collect()
    } else {
        Vec::new()
    };

    let mut actions: Vec<AdvisoryAction> = Vec::new();
    let mut consolidations: Vec<ConsolidationOpportunity> = Vec::new();
    let mut top_hedges: Vec<HedgeCandidateResult> = Vec::new();
    let mut risky_risk_contribution = None;
    let mut risky_effective_bets = None;
    let mut risky_hrp_targets = None;
    let mut risky_historical_cvar_95 = None;
    let mut risky_student_t_cvar_95 = None;
    let mut cash_flow_rebalance = None;

    if !risky_sleeve_tickers.is_empty() {
        // Slice `req.returns` to Risky Sleeve columns only.
        let risky_cols: Vec<usize> = risky_sleeve_tickers
            .iter()
            .map(|t| ticker_to_col[t.as_str()])
            .collect();
        let risky_returns = ReturnMatrix {
            tickers: risky_sleeve_tickers.clone(),
            dates: req.returns.dates.clone(),
            returns: req
                .returns
                .returns
                .iter()
                .map(|row| risky_cols.iter().map(|&c| row[c]).collect())
                .collect(),
        };

        let cov = ledoit_wolf_covariance(&risky_returns, ann)?;
        let corr = covariance_to_correlation(&cov.matrix)?;

        let rc = risk_contribution(&cov, &risky_weights)?;
        let enb = effective_number_of_bets(&cov, Some(&risky_weights))?;
        let hrp = hierarchical_risk_parity(&cov, LinkageMethod::Ward)?;

        let port_rets = static_portfolio_returns(&risky_returns, &risky_weights)?;
        let hist_cvar = historical_cvar(&port_rets, 0.95)?;
        let risky_means: Vec<f64> = risky_cols.iter().map(|&c| col_means[c]).collect();
        let t_cvar = student_t_cvar(
            &risky_means,
            &cov,
            &risky_weights,
            &StudentTCvarConfig {
                confidence: 0.95,
                degrees_of_freedom: 5.0,
                n_simulations: 25_000,
                horizon_days: 1,
                seed: Some(42),
            },
        )?;

        // 1. Hidden Risk Concentration Alerts (Dollar Weight vs Risk Share).
        for c in &rc.contributions {
            if c.dollar_weight >= 0.03 {
                let ratio = c.risk_share / c.dollar_weight;
                if ratio >= req.config.risk_concentration_ratio || c.risk_share >= 0.30 {
                    let priority = if c.risk_share >= 0.35 || ratio >= 2.5 {
                        ActionPriority::High
                    } else {
                        ActionPriority::Medium
                    };
                    actions.push(AdvisoryAction {
                        priority,
                        category: ActionCategory::TrimRisk,
                        headline: format!(
                            "{} drives {:.1}% of risky-sleeve volatility on {:.1}% weight",
                            c.ticker,
                            c.risk_share * 100.0,
                            c.dollar_weight * 100.0
                        ),
                        rationale: format!(
                            "{} carries {:.1}% standalone annualized vol ({:.2}x risk-to-dollar ratio). Trimming or redirecting new cash reduces portfolio tail swings disproportionately.",
                            c.ticker,
                            c.standalone_vol_annualized * 100.0,
                            ratio
                        ),
                        estimated_impact: format!(
                            "Component vol: {:.1}% of {:.1}% total risky vol",
                            c.component_vol_annualized * 100.0,
                            rc.portfolio_vol_annualized * 100.0
                        ),
                    });
                }
            }
        }

        // 2. Diversification Deficit Alert (PCA ENB).
        let n_risky = risky_sleeve_tickers.len();
        if n_risky >= 4 && enb.effective_bets / (n_risky as f64) < 0.35 {
            actions.push(AdvisoryAction {
                priority: ActionPriority::Medium,
                category: ActionCategory::Consolidate,
                headline: format!(
                    "{} risky holdings behave like {:.1} independent bets",
                    n_risky, enb.effective_bets
                ),
                rationale: format!(
                    "Top principal factor explains {:.0}% of portfolio risk, indicating heavy overlap across holdings.",
                    enb.principal_risk_shares.first().copied().unwrap_or(0.0) * 100.0
                ),
                estimated_impact: "Consolidating overlapping funds simplifies tracking without sacrificing diversification".into(),
            });
        }

        // 3. Fee-vs-Tax Consolidation Finder (Per-Account Aware!).
        let risky_idx_map: HashMap<&str, usize> = risky_sleeve_tickers
            .iter()
            .enumerate()
            .map(|(i, t)| (t.as_str(), i))
            .collect();

        for h in &req.holdings {
            let Some(&idx_from) = risky_idx_map.get(h.ticker.as_str()) else {
                continue;
            };
            if h.market_value < 250.0 {
                continue;
            }
            // Skip holdings marked no-sell under policy constraints.
            if req
                .constraints
                .as_ref()
                .map(|c| !c.can_sell(&h.ticker))
                .unwrap_or(false)
            {
                continue;
            }
            let from_buy_restricted = req
                .constraints
                .as_ref()
                .map(|c| !c.can_buy(&h.ticker, h.instrument_type))
                .unwrap_or(false);
            // Find the best buy-permitted replacement with rho >= threshold.
            let mut best_target: Option<(usize, f64, f64, f64)> = None; // (idx_to, rho, te_ann, fee_diff)
            for (idx_to, target_ticker) in risky_sleeve_tickers.iter().enumerate() {
                if idx_to == idx_from {
                    continue;
                }
                let target_inst = ticker_inst
                    .get(target_ticker)
                    .copied()
                    .unwrap_or(InstrumentType::Etf);
                // NEVER recommend consolidating into a buy-restricted instrument (e.g., single stock).
                if req
                    .constraints
                    .as_ref()
                    .map(|c| !c.can_buy(target_ticker, target_inst))
                    .unwrap_or(false)
                {
                    continue;
                }
                let rho = corr[idx_from][idx_to];
                if rho < req.config.overlap_correlation_threshold {
                    continue;
                }
                let target_er = ticker_er.get(target_ticker).copied().unwrap_or(0.0);
                let fee_diff = h.expense_ratio - target_er;
                // Flag if target is meaningfully cheaper (>= 5 bps), equal fee & larger core holding,
                // OR source is a buy-restricted legacy instrument (e.g. single stock -> ETF consolidation).
                let is_better = fee_diff >= 0.0005
                    || (fee_diff >= -1e-6 && risky_pairs[idx_to].1 > risky_pairs[idx_from].1 * 1.5)
                    || from_buy_restricted;
                if !is_better {
                    continue;
                }
                // Annualized pairwise tracking error: sqrt((Var_a + Var_b - 2 Cov_ab) * ann).
                let diff_var = (cov.matrix[idx_from][idx_from] + cov.matrix[idx_to][idx_to]
                    - 2.0 * cov.matrix[idx_from][idx_to])
                    .max(0.0);
                let te_ann = diff_var.sqrt() * ann.sqrt();
                let replace = match best_target {
                    None => true,
                    Some((_, best_rho, _, best_fee_diff)) => {
                        fee_diff > best_fee_diff + 1e-5
                            || ((fee_diff - best_fee_diff).abs() <= 1e-5 && rho > best_rho)
                    }
                };
                if replace {
                    best_target = Some((idx_to, rho, te_ann, fee_diff.max(0.0)));
                }
            }

            if let Some((idx_to, rho, te_ann, fee_diff)) = best_target {
                let target_ticker = &risky_sleeve_tickers[idx_to];
                let annual_fee_savings = h.market_value * fee_diff;
                let unrealized_gain = (h.market_value - h.cost_basis).max(0.0);
                let estimated_tax_cost = if h.tax_status.is_tax_sheltered() {
                    0.0
                } else {
                    unrealized_gain * req.config.capital_gains_tax_rate
                };
                let tax_payback_years = if estimated_tax_cost <= 1e-6 {
                    0.0
                } else if annual_fee_savings > 1e-6 {
                    estimated_tax_cost / annual_fee_savings
                } else {
                    f64::INFINITY
                };

                let summary = if h.tax_status.is_tax_sheltered() {
                    format!(
                        "Consolidate {} -> {} inside {} ($0 tax): rho={:.2}, tracking error {:.1}%, saves ${:.0}/yr in fees",
                        h.ticker,
                        target_ticker,
                        h.account_name,
                        rho,
                        te_ann * 100.0,
                        annual_fee_savings
                    )
                } else if estimated_tax_cost <= 1e-6 {
                    format!(
                        "Consolidate {} -> {} in {} ($0 tax / loss lot): rho={:.2}, tracking error {:.1}%, saves ${:.0}/yr",
                        h.ticker,
                        target_ticker,
                        h.account_name,
                        rho,
                        te_ann * 100.0,
                        annual_fee_savings
                    )
                } else {
                    format!(
                        "Overlap {} <-> {} in {} (rho={:.2}): saves ${:.0}/yr vs ~${:.0} est. tax ({:.1}y payback) — consider redirecting new contributions instead of selling",
                        h.ticker,
                        target_ticker,
                        h.account_name,
                        rho,
                        annual_fee_savings,
                        estimated_tax_cost,
                        tax_payback_years.min(99.9)
                    )
                };

                consolidations.push(ConsolidationOpportunity {
                    from_ticker: h.ticker.clone(),
                    into_ticker: target_ticker.clone(),
                    account_name: h.account_name.clone(),
                    tax_status: h.tax_status,
                    correlation: rho,
                    pairwise_tracking_error_annualized: te_ann,
                    position_value: h.market_value,
                    annual_fee_savings,
                    estimated_tax_cost,
                    tax_payback_years: if tax_payback_years.is_finite() {
                        tax_payback_years
                    } else {
                        999.0
                    },
                    summary,
                });
            }
        }

        // Sort consolidations: tax-free / fastest payback first, then highest annual fee savings.
        consolidations.sort_by(|a, b| {
            a.tax_payback_years
                .partial_cmp(&b.tax_payback_years)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| {
                    b.annual_fee_savings
                        .partial_cmp(&a.annual_fee_savings)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
        });

        for cons in consolidations.iter().take(3) {
            let priority = if cons.estimated_tax_cost <= 1e-6 && cons.annual_fee_savings >= 25.0 {
                ActionPriority::High
            } else if cons.tax_payback_years <= 3.0 {
                ActionPriority::Medium
            } else {
                ActionPriority::Low
            };
            actions.push(AdvisoryAction {
                priority,
                category: ActionCategory::Consolidate,
                headline: format!(
                    "Consolidate {} into {} ({})",
                    cons.from_ticker, cons.into_ticker, cons.account_name
                ),
                rationale: cons.summary.clone(),
                estimated_impact: format!(
                    "Saves ${:.0}/yr fees | Est. tax ${:.0}",
                    cons.annual_fee_savings, cons.estimated_tax_cost
                ),
            });
        }

        // 4. Contribution-Only ("No-Sell") Rebalancing Plan toward HRP Target Weights
        //    (strictly respecting buy-compliance rules, e.g., ETF-only buys).
        let mut underweight_gaps: Vec<(usize, f64)> = Vec::new();
        let mut total_gap_dollars = 0.0;
        for (i, &w_tgt) in hrp.weights.iter().enumerate() {
            let ticker = &risky_sleeve_tickers[i];
            let inst_type = ticker_inst
                .get(ticker)
                .copied()
                .unwrap_or(InstrumentType::Etf);
            if req
                .constraints
                .as_ref()
                .map(|c| !c.can_buy(ticker, inst_type))
                .unwrap_or(false)
            {
                continue;
            }
            let w_cur = risky_weights[i];
            if w_tgt > w_cur + 0.005 {
                let gap = (w_tgt - w_cur) * risky_sleeve_value;
                underweight_gaps.push((i, gap));
                total_gap_dollars += gap;
            }
        }
        underweight_gaps.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let monthly = req.config.monthly_contribution.max(0.0);
        let estimated_months_no_sell = if monthly > 1e-6 && total_gap_dollars > 1e-6 {
            Some(total_gap_dollars / monthly)
        } else {
            None
        };

        let next_contribution_plan: Vec<ContributionAllocation> = if total_gap_dollars > 1e-6 {
            underweight_gaps
                .iter()
                .map(|&(idx, gap)| {
                    let share = gap / total_gap_dollars;
                    ContributionAllocation {
                        ticker: risky_sleeve_tickers[idx].clone(),
                        dollars: monthly * share,
                        share_of_contribution: share,
                        current_risky_weight: risky_weights[idx],
                        target_risky_weight: hrp.weights[idx],
                    }
                })
                .collect()
        } else {
            Vec::new()
        };

        if let Some(months) = estimated_months_no_sell {
            if let Some(top_buy) = next_contribution_plan.first() {
                actions.push(AdvisoryAction {
                    priority: ActionPriority::Medium,
                    category: ActionCategory::CashFlowRebalance,
                    headline: format!(
                        "Rebalance via new cash in ~{:.1} months with $0 taxable sales",
                        months
                    ),
                    rationale: format!(
                        "Directing ${:.0}/mo into underweight HRP targets (led by {} at {:.0}% of next deposit) closes the ${:.0} allocation gap without realizing gains.",
                        monthly,
                        top_buy.ticker,
                        top_buy.share_of_contribution * 100.0,
                        total_gap_dollars
                    ),
                    estimated_impact: format!("Next deposit top allocation: ${:.0} into {}", top_buy.dollars, top_buy.ticker),
                });
            }
        }

        cash_flow_rebalance = Some(CashFlowRebalanceSummary {
            monthly_contribution: monthly,
            underweight_gap_dollars: total_gap_dollars,
            estimated_months_no_sell,
            next_contribution_plan,
        });

        // 5. Marginal Hedge Scanner (if candidate diversifiers provided).
        if let Some(cands) = &req.candidate_hedges {
            if cands.n_obs() == risky_returns.n_obs() && cands.n_assets() > 0 {
                top_hedges = marginal_hedge_scanner(
                    &risky_returns,
                    &risky_weights,
                    cands,
                    0.10,
                    req.config.risk_free_rate_annual,
                    ann,
                )?;
                if let Some(best) = top_hedges.first() {
                    if best.vol_reduction > 0.002 {
                        let is_stressed = req
                            .market_regime
                            .as_ref()
                            .map(|r| {
                                matches!(r.regime, MarketRegime::Cautious | MarketRegime::RiskOff)
                            })
                            .unwrap_or(false);
                        actions.push(AdvisoryAction {
                            priority: if is_stressed {
                                ActionPriority::High
                            } else {
                                ActionPriority::Low
                            },
                            category: ActionCategory::AddHedge,
                            headline: format!(
                                "Top marginal diversifier: {} (corr {:+.2} to risky sleeve)",
                                best.ticker, best.correlation_to_portfolio
                            ),
                            rationale: format!(
                                "A 10% slice of {} cuts annualized risky-sleeve volatility from {:.1}% to {:.1}% ({:+.2} Sharpe delta).",
                                best.ticker,
                                best.base_vol_annualized * 100.0,
                                best.new_vol_annualized * 100.0,
                                best.sharpe_delta
                            ),
                            estimated_impact: format!(
                                "-{:.2}% annualized vol per 10% allocation",
                                best.vol_reduction * 100.0
                            ),
                        });
                    }
                }
            }
        }

        risky_risk_contribution = Some(rc);
        risky_effective_bets = Some(enb);
        risky_hrp_targets = Some(hrp);
        risky_historical_cvar_95 = Some(hist_cvar);
        risky_student_t_cvar_95 = Some(t_cvar);
    }

    // 6. Tax-Location Check (High-yield assets in Taxable while Sheltered space exists).
    let has_tax_sheltered = req
        .holdings
        .iter()
        .any(|h| h.tax_status.is_tax_sheltered() && h.market_value >= 1_000.0);
    if has_tax_sheltered {
        let taxable_high_yield: Vec<&HoldingProfile> = req
            .holdings
            .iter()
            .filter(|h| {
                h.tax_status == AccountTaxStatus::Taxable
                    && !h.is_cash_equivalent
                    && h.dividend_yield >= 0.03
                    && h.market_value >= 2_500.0
            })
            .collect();
        if let Some(top_hy) = taxable_high_yield
            .iter()
            .max_by(|a, b| a.market_value.total_cmp(&b.market_value))
        {
            let annual_div = top_hy.market_value * top_hy.dividend_yield;
            actions.push(AdvisoryAction {
                priority: ActionPriority::Low,
                category: ActionCategory::TaxLocation,
                headline: format!(
                    "Tax-location opportunity: {} ({:.1}% yield) sits in taxable {}",
                    top_hy.ticker,
                    top_hy.dividend_yield * 100.0,
                    top_hy.account_name
                ),
                rationale: format!(
                    "Generating ~${:.0}/yr in taxable distributions. Prefer holding high-yield/bond positions inside your 401k/IRA and keeping low-yield broad index ETFs in taxable.",
                    annual_div
                ),
                estimated_impact: format!("~${:.0}/yr taxable yield potentially shelterable", annual_div),
            });
        }
    }

    // 7. Policy Constraints: Risk Tolerance & Asset-Class Allocation Band Checks.
    if let Some(c) = &req.constraints {
        if let (Some(max_vol), Some(rc)) = (c.effective_max_vol(), risky_risk_contribution.as_ref())
        {
            // Effective total-portfolio volatility accounting for the low-vol cash sleeve.
            let est_total_vol = rc.portfolio_vol_annualized * (1.0 - cash_sleeve_weight);
            if est_total_vol > max_vol + 0.005 {
                actions.push(AdvisoryAction {
                    priority: ActionPriority::High,
                    category: ActionCategory::TrimRisk,
                    headline: format!(
                        "Portfolio vol ({:.1}%) exceeds risk-tolerance cap ({:.1}%)",
                        est_total_vol * 100.0,
                        max_vol * 100.0
                    ),
                    rationale: format!(
                        "Risky sleeve runs at {:.1}% annualized vol ({:.1}% total portfolio vol with {:.1}% cash/T-bills). Shift new contributions into defensive ETFs or T-bills to bring risk within budget.",
                        rc.portfolio_vol_annualized * 100.0,
                        est_total_vol * 100.0,
                        cash_sleeve_weight * 100.0
                    ),
                    estimated_impact: format!(
                        "Need -{:.1}% annualized vol reduction to meet policy ceiling",
                        (est_total_vol - max_vol) * 100.0
                    ),
                });
            }
        }

        if let Some(tgt_cash) = c.effective_target_cash_weight() {
            let diff = cash_sleeve_weight - tgt_cash;
            if diff.abs() >= 0.05 {
                let dir = if diff > 0.0 { "above" } else { "below" };
                actions.push(AdvisoryAction {
                    priority: ActionPriority::Low,
                    category: ActionCategory::AllocationDrift,
                    headline: format!(
                        "Cash/T-bill sleeve ({:.1}%) is {:.1}% {} target ({:.1}%)",
                        cash_sleeve_weight * 100.0,
                        diff.abs() * 100.0,
                        dir,
                        tgt_cash * 100.0
                    ),
                    rationale: "Adjusting cash-reserve deployment aligns liquidity with your configured risk tolerance.".into(),
                    estimated_impact: format!(
                        "~${:.0} difference vs target cash sleeve",
                        diff.abs() * total_value
                    ),
                });
            }
        }

        for band in &c.allocation_bands {
            let actual_val = group_values
                .get(&band.group.to_ascii_lowercase())
                .copied()
                .unwrap_or(0.0);
            let actual_w = actual_val / total_value;
            if actual_w < band.min_weight - 0.005 {
                let shortfall = (band.min_weight - actual_w) * total_value;
                actions.push(AdvisoryAction {
                    priority: ActionPriority::Medium,
                    category: ActionCategory::AllocationDrift,
                    headline: format!(
                        "{} is underweight ({:.1}% vs {:.0}%-{:.0}% band)",
                        band.group,
                        actual_w * 100.0,
                        band.min_weight * 100.0,
                        band.max_weight * 100.0
                    ),
                    rationale: format!(
                        "Route incoming cash or tax-sheltered rebalancing into compliant ETFs in {} to restore your target band.",
                        band.group
                    ),
                    estimated_impact: format!("~${:.0} below band floor", shortfall),
                });
            } else if actual_w > band.max_weight + 0.005 {
                let excess = (actual_w - band.max_weight) * total_value;
                actions.push(AdvisoryAction {
                    priority: ActionPriority::Medium,
                    category: ActionCategory::AllocationDrift,
                    headline: format!(
                        "{} is overweight ({:.1}% vs {:.0}%-{:.0}% band)",
                        band.group,
                        actual_w * 100.0,
                        band.min_weight * 100.0,
                        band.max_weight * 100.0
                    ),
                    rationale: format!(
                        "Avoid adding new capital to {} and rebalance inside tax-sheltered accounts if available.",
                        band.group
                    ),
                    estimated_impact: format!("~${:.0} above band ceiling", excess),
                });
            }
        }
    }

    // 8. Quantized Market Regime Overlay Alert.
    if let Some(regime) = &req.market_regime {
        if matches!(
            regime.regime,
            MarketRegime::Cautious | MarketRegime::RiskOff
        ) {
            actions.push(AdvisoryAction {
                priority: if regime.regime == MarketRegime::RiskOff {
                    ActionPriority::High
                } else {
                    ActionPriority::Medium
                },
                category: ActionCategory::RegimeAlert,
                headline: format!(
                    "Market Regime: {:?} (Quant Sentiment {:.0}/100)",
                    regime.regime, regime.fear_greed_index
                ),
                rationale: regime.summary.clone(),
                estimated_impact: format!(
                    "Suggested defensive tilt strength: {:.0}% (favor cash/hedges for new deposits)",
                    regime.defensive_tilt_strength * 100.0
                ),
            });
        }
    }

    // Sort actions by priority (High -> Medium -> Low).
    actions.sort_by_key(|a| a.priority);

    let llm_context_markdown = build_llm_context_markdown(
        total_value,
        cash_value,
        cash_sleeve_weight,
        weighted_expense_ratio,
        estimated_annual_fees,
        req.constraints.as_ref(),
        risky_risk_contribution.as_ref(),
        risky_effective_bets.as_ref(),
        risky_student_t_cvar_95.as_ref(),
        req.market_regime.as_ref(),
        &consolidations,
        &top_hedges,
        cash_flow_rebalance.as_ref(),
        &actions,
    );

    Ok(PortfolioAdvisoryReport {
        total_portfolio_value: total_value,
        cash_sleeve_value: cash_value,
        cash_sleeve_weight,
        risky_sleeve_value,
        risky_sleeve_tickers,
        cash_sleeve_tickers: cash_tickers,
        weighted_expense_ratio,
        estimated_annual_fees,
        risky_risk_contribution,
        risky_effective_bets,
        risky_hrp_targets,
        risky_historical_cvar_95,
        risky_student_t_cvar_95,
        top_hedges,
        consolidations,
        cash_flow_rebalance,
        market_regime: req.market_regime.clone(),
        actions,
        llm_context_markdown,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_llm_context_markdown(
    total_value: f64,
    cash_value: f64,
    cash_weight: f64,
    weighted_er: f64,
    annual_fees: f64,
    constraints: Option<&PortfolioConstraints>,
    rc: Option<&RiskContributionReport>,
    enb: Option<&EffectiveBetsReport>,
    cvar: Option<&CvarReport>,
    regime: Option<&MarketRegimeReport>,
    consolidations: &[ConsolidationOpportunity],
    hedges: &[HedgeCandidateResult],
    cf: Option<&CashFlowRebalanceSummary>,
    actions: &[AdvisoryAction],
) -> String {
    let mut md = String::with_capacity(1024);
    md.push_str("# Keel Quantitative Portfolio Brief\n");
    if let Some(c) = constraints {
        md.push_str(&format!("- Policy Constraints: {}\n", c.describe()));
    }
    md.push_str(&format!(
        "- Total Value: ${:.0} (Cash/T-Bill Sleeve: ${:.0} / {:.1}%, Risky Sleeve: ${:.0})\n",
        total_value,
        cash_value,
        cash_weight * 100.0,
        total_value - cash_value
    ));
    md.push_str(&format!(
        "- Fee Drag: {:.2}% weighted ER (~${:.0}/yr)\n",
        weighted_er * 100.0,
        annual_fees
    ));
    if let (Some(rc), Some(enb)) = (rc, enb) {
        md.push_str(&format!(
            "- Risky Sleeve Vol: {:.1}% ann | Diversification Ratio: {:.2} | Effective Bets: {:.2} / {} tickers\n",
            rc.portfolio_vol_annualized * 100.0,
            rc.diversification_ratio,
            enb.effective_bets,
            enb.n_assets
        ));
    }
    if let Some(cv) = cvar {
        md.push_str(&format!(
            "- 1-Day 95% Student-t Tail Risk: VaR -{:.2}%, CVaR (Expected Shortfall) -{:.2}%\n",
            cv.var * 100.0,
            cv.cvar * 100.0
        ));
    }
    if let Some(reg) = regime {
        md.push_str(&format!(
            "\n## Quantized Market Regime\n- {}\n",
            reg.summary
        ));
        for sig in &reg.signals {
            md.push_str(&format!(
                "  - {}: score {:+.2} (z={:+.2}) — {}\n",
                sig.name, sig.score, sig.z_score, sig.interpretation
            ));
        }
    }
    if !consolidations.is_empty() {
        md.push_str("\n## Consolidation Candidates\n");
        for c in consolidations.iter().take(5) {
            md.push_str(&format!("- {}\n", c.summary));
        }
    }
    if !hedges.is_empty() {
        md.push_str("\n## Top Marginal Hedges (10% Slice)\n");
        for h in hedges.iter().take(3) {
            md.push_str(&format!(
                "- {}: corr {:+.2}, vol {:.1}% -> {:.1}%, Sharpe delta {:+.2}\n",
                h.ticker,
                h.correlation_to_portfolio,
                h.base_vol_annualized * 100.0,
                h.new_vol_annualized * 100.0,
                h.sharpe_delta
            ));
        }
    }
    if let Some(cf) = cf {
        if let Some(m) = cf.estimated_months_no_sell {
            md.push_str(&format!(
                "\n## Cash-Flow Rebalancing (No-Sell)\n- ${:.0}/mo closes ${:.0} HRP gap in ~{:.1} months\n",
                cf.monthly_contribution, cf.underweight_gap_dollars, m
            ));
        }
    }
    if !actions.is_empty() {
        md.push_str("\n## Prioritized Actions\n");
        for a in actions.iter().take(6) {
            md.push_str(&format!(
                "- [{:?} / {:?}] {}: {}\n",
                a.priority, a.category, a.headline, a.estimated_impact
            ));
        }
    }
    md
}
