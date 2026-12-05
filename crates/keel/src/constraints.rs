use serde::{Deserialize, Serialize};

/// Financial instrument classification used for compliance and buy/sell policy rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum InstrumentType {
    /// Exchange-Traded Fund (default).
    #[default]
    Etf,
    /// Open-end mutual fund / index fund (e.g., `FXAIX`, `SWPPX`).
    MutualFund,
    /// Single-name corporate equity (commonly restricted by employer compliance rules).
    IndividualStock,
    /// Spot cryptocurrency or crypto trust.
    Crypto,
    /// Individual bond or Treasury bill.
    Bond,
    /// Cash or money-market sweep.
    Cash,
    /// Any other security type.
    Other,
}

/// High-level investor risk tolerance preset (or custom numerical targets).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "profile", rename_all = "snake_case")]
pub enum RiskTolerance {
    /// Capital preservation focus (~9% max ann. vol, ~20% target cash/T-bill sleeve).
    Conservative,
    /// Balanced growth & drawdown control (~13% max ann. vol, ~10% target cash sleeve).
    Moderate,
    /// Long-term equity growth (~18% max ann. vol, ~5% target cash sleeve).
    Growth,
    /// Maximum long-term compounding (~25% max ann. vol, ~0% target cash sleeve).
    Aggressive,
    /// Fully custom quantitative risk limits.
    Custom {
        max_portfolio_vol_annualized: f64,
        target_cash_weight: f64,
        max_single_asset_weight: f64,
    },
}

impl RiskTolerance {
    /// Target maximum annualized portfolio volatility (`sigma_max`).
    pub fn max_portfolio_vol_annualized(self) -> f64 {
        match self {
            RiskTolerance::Conservative => 0.09,
            RiskTolerance::Moderate => 0.13,
            RiskTolerance::Growth => 0.18,
            RiskTolerance::Aggressive => 0.25,
            RiskTolerance::Custom {
                max_portfolio_vol_annualized,
                ..
            } => max_portfolio_vol_annualized,
        }
    }

    /// Suggested cash / T-bill reserve sleeve weight.
    pub fn target_cash_weight(self) -> f64 {
        match self {
            RiskTolerance::Conservative => 0.20,
            RiskTolerance::Moderate => 0.10,
            RiskTolerance::Growth => 0.05,
            RiskTolerance::Aggressive => 0.0,
            RiskTolerance::Custom {
                target_cash_weight, ..
            } => target_cash_weight,
        }
    }

    /// Suggested maximum weight for any single non-broad holding.
    pub fn max_single_asset_weight(self) -> f64 {
        match self {
            RiskTolerance::Conservative => 0.25,
            RiskTolerance::Moderate => 0.30,
            RiskTolerance::Growth => 0.35,
            RiskTolerance::Aggressive => 0.45,
            RiskTolerance::Custom {
                max_single_asset_weight,
                ..
            } => max_single_asset_weight,
        }
    }
}

/// Approximate allocation range for an asset class or custom group (e.g., `"US Equities": 40%..60%`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AllocationBand {
    /// Group / asset-class label matching `HoldingProfile.asset_class` or `RebalanceRequest.asset_groups`.
    pub group: String,
    /// Minimum aggregate weight in `[0.0, 1.0]`.
    pub min_weight: f64,
    /// Maximum aggregate weight in `[0.0, 1.0]`.
    pub max_weight: f64,
    /// Optional center target weight inside `[min_weight, max_weight]`.
    pub target_weight: Option<f64>,
}

/// Policy, compliance, risk-tolerance, and allocation-band constraints shared across
/// `tax_aware_rebalance` and `generate_portfolio_advice`.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct PortfolioConstraints {
    /// Optional allowlist of instrument types permitted for **buys** (e.g., `[Etf]` or `[Etf, MutualFund]`).
    /// When `Some`, any instrument type not in this list is hold/sell-only (`buy = 0`).
    #[serde(default)]
    pub allowed_buy_instruments: Option<Vec<InstrumentType>>,
    /// Blocklist of instrument types forbidden from **buys** (e.g., `[IndividualStock]`).
    #[serde(default)]
    pub blocked_buy_instruments: Vec<InstrumentType>,
    /// Specific tickers forbidden from **buys** (e.g., employer stock / compliance restricted list).
    #[serde(default)]
    pub no_buy_tickers: Vec<String>,
    /// Specific tickers forbidden from **sells** (e.g., blackout lockup or legacy low-basis hold).
    #[serde(default)]
    pub no_sell_tickers: Vec<String>,
    /// High-level investor risk tolerance preset.
    #[serde(default)]
    pub risk_tolerance: Option<RiskTolerance>,
    /// Explicit hard ceiling on annualized portfolio volatility (`sigma_p <= max_vol`).
    /// Overrides `risk_tolerance.max_portfolio_vol_annualized()` when set.
    #[serde(default)]
    pub max_portfolio_vol_annualized: Option<f64>,
    /// Explicit per-asset maximum weight ceiling (e.g., `0.30`).
    #[serde(default)]
    pub max_single_asset_weight: Option<f64>,
    /// Asset-class / sleeve allocation bands (e.g., US Equities 45–60%, Intl 15–25%, Bonds 10–20%).
    #[serde(default)]
    pub allocation_bands: Vec<AllocationBand>,
}

impl PortfolioConstraints {
    /// Convenience preset for employer compliance where **only ETFs** may be purchased
    /// (existing individual stocks or other holdings are hold/sell-only).
    pub fn etf_only(risk_tolerance: RiskTolerance) -> Self {
        Self {
            allowed_buy_instruments: Some(vec![InstrumentType::Etf]),
            blocked_buy_instruments: vec![InstrumentType::IndividualStock],
            no_buy_tickers: Vec::new(),
            no_sell_tickers: Vec::new(),
            risk_tolerance: Some(risk_tolerance),
            max_portfolio_vol_annualized: None,
            max_single_asset_weight: None,
            allocation_bands: Vec::new(),
        }
    }

    /// Returns `true` if `ticker` of type `instrument_type` is permitted to be purchased.
    pub fn can_buy(&self, ticker: &str, instrument_type: InstrumentType) -> bool {
        if self
            .no_buy_tickers
            .iter()
            .any(|t| t.eq_ignore_ascii_case(ticker))
        {
            return false;
        }
        if self.blocked_buy_instruments.contains(&instrument_type) {
            return false;
        }
        if let Some(allowed) = &self.allowed_buy_instruments {
            if !allowed.contains(&instrument_type) {
                return false;
            }
        }
        true
    }

    /// Returns `true` if `ticker` is permitted to be sold.
    pub fn can_sell(&self, ticker: &str) -> bool {
        !self
            .no_sell_tickers
            .iter()
            .any(|t| t.eq_ignore_ascii_case(ticker))
    }

    /// Effective annualized portfolio volatility cap, if any.
    pub fn effective_max_vol(&self) -> Option<f64> {
        self.max_portfolio_vol_annualized.or_else(|| {
            self.risk_tolerance
                .map(|r| r.max_portfolio_vol_annualized())
        })
    }

    /// Effective target cash-sleeve weight from `risk_tolerance`, if configured.
    pub fn effective_target_cash_weight(&self) -> Option<f64> {
        self.risk_tolerance.map(|r| r.target_cash_weight())
    }

    /// Effective per-asset maximum weight cap, if configured.
    pub fn effective_max_single_weight(&self) -> Option<f64> {
        self.max_single_asset_weight
            .or_else(|| self.risk_tolerance.map(|r| r.max_single_asset_weight()))
    }

    /// Concise human-readable summary of active policy rules (useful for UI badges & LLM prompts).
    pub fn describe(&self) -> String {
        let mut parts = Vec::new();
        if let Some(allowed) = &self.allowed_buy_instruments {
            parts.push(format!("Allowed buys: {allowed:?}"));
        }
        if !self.blocked_buy_instruments.is_empty() {
            parts.push(format!("Blocked buys: {:?}", self.blocked_buy_instruments));
        }
        if !self.no_buy_tickers.is_empty() {
            parts.push(format!(
                "No-buy tickers: {}",
                self.no_buy_tickers.join(", ")
            ));
        }
        if !self.no_sell_tickers.is_empty() {
            parts.push(format!(
                "No-sell tickers: {}",
                self.no_sell_tickers.join(", ")
            ));
        }
        if let Some(rt) = self.risk_tolerance {
            parts.push(format!("Risk tolerance: {rt:?}"));
        }
        if let Some(vol) = self.effective_max_vol() {
            parts.push(format!("Max ann. vol: {:.1}%", vol * 100.0));
        }
        if !self.allocation_bands.is_empty() {
            let bands: Vec<String> = self
                .allocation_bands
                .iter()
                .map(|b| {
                    format!(
                        "{} {:.0}%-{:.0}%",
                        b.group,
                        b.min_weight * 100.0,
                        b.max_weight * 100.0
                    )
                })
                .collect();
            parts.push(format!("Allocation bands: {}", bands.join("; ")));
        }
        if parts.is_empty() {
            "No custom policy constraints".into()
        } else {
            parts.join(" | ")
        }
    }
}
