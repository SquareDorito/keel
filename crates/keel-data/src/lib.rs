//! Market data fetcher & local JSON file cache for `keel`.
//!
//! Keeps network I/O and disk caching decoupled from the pure-math `keel` core so
//! `keel` and `keel-wasm` remain lean and browser-compatible.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use keel::{parse_iso_date, PriceSeries};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Curated ETF proxies for macro factor exposure regression (Market, Size, Value, Momentum, Rates).
pub const DEFAULT_FACTOR_PROXIES: &[&str] = &["SPY", "IWM", "VLUE", "MTUM", "TLT"];

/// Curated diversifier universe for the Marginal Hedge Scanner.
pub const DEFAULT_HEDGE_UNIVERSE: &[&str] = &["TLT", "TIP", "GLD", "DBC", "DBMF", "VXUS"];

/// Curated liquid ETF proxies for quantized market sentiment & regime tracking
/// (Benchmark, High-Yield Credit, IG Credit, Long Treasuries, Small Caps, Gold).
pub const DEFAULT_REGIME_PROXIES: &[&str] = &["SPY", "HYG", "LQD", "TLT", "IWM", "GLD"];

#[derive(Debug, Error)]
pub enum DataError {
    #[error("HTTP request failed for {ticker}: {message}")]
    Http { ticker: String, message: String },

    #[error("failed to parse market data for {ticker}: {message}")]
    Parse { ticker: String, message: String },

    #[error("cache I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("cache serialization error: {0}")]
    Json(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, DataError>;

/// Supported free historical adjusted-close data providers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Provider {
    /// Yahoo Finance v8 chart JSON API (daily adjusted close).
    YahooFinance,
    /// Stooq daily CSV download endpoint.
    Stooq,
}

#[derive(Debug, Serialize, Deserialize)]
struct CachedSeries {
    fetched_unix_secs: u64,
    series: PriceSeries,
}

/// Local JSON file cache with TTL for `PriceSeries`.
#[derive(Debug, Clone)]
pub struct FileCache {
    dir: PathBuf,
    ttl: Duration,
}

impl FileCache {
    pub fn new(dir: impl AsRef<Path>, ttl: Duration) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;
        Ok(Self { dir, ttl })
    }

    fn path_for(&self, ticker: &str) -> PathBuf {
        let safe: String = ticker
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        self.dir.join(format!("{safe}.cache.json"))
    }

    /// Return cached `PriceSeries` if present and fresher than `ttl`.
    pub fn get(&self, ticker: &str) -> Result<Option<PriceSeries>> {
        let Some((series, age_secs)) = self.get_with_age(ticker)? else {
            return Ok(None);
        };
        if age_secs <= self.ttl.as_secs() {
            Ok(Some(series))
        } else {
            Ok(None)
        }
    }

    /// Return cached `PriceSeries` regardless of TTL expiration alongside its age in seconds
    /// (useful for stale-while-revalidate or offline fallback when upstream APIs rate-limit).
    pub fn get_with_age(&self, ticker: &str) -> Result<Option<(PriceSeries, u64)>> {
        let path = self.path_for(ticker);
        if !path.exists() {
            return Ok(None);
        }
        let raw = fs::read_to_string(&path)?;
        let cached: CachedSeries = serde_json::from_str(&raw)?;
        let age = unix_now_secs().saturating_sub(cached.fetched_unix_secs);
        Ok(Some((cached.series, age)))
    }

    /// Save a `PriceSeries` into the local cache.
    pub fn put(&self, series: &PriceSeries) -> Result<()> {
        let path = self.path_for(&series.ticker);
        let payload = CachedSeries {
            fetched_unix_secs: unix_now_secs(),
            series: series.clone(),
        };
        fs::write(path, serde_json::to_string_pretty(&payload)?)?;
        Ok(())
    }
}

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

/// Fetch daily adjusted-close history for `ticker` with optional local cache.
pub fn fetch_price_series(
    ticker: &str,
    provider: Provider,
    yahoo_range: &str,
    cache: Option<&FileCache>,
) -> Result<PriceSeries> {
    fetch_price_series_with_fallback(ticker, provider, yahoo_range, cache, true)
}

/// Fetch daily adjusted-close history for `ticker`, optionally falling back to stale cached
/// data if the upstream market data provider fails or rate-limits.
pub fn fetch_price_series_with_fallback(
    ticker: &str,
    provider: Provider,
    yahoo_range: &str,
    cache: Option<&FileCache>,
    stale_fallback: bool,
) -> Result<PriceSeries> {
    if let Some(c) = cache {
        if let Some(hit) = c.get(ticker)? {
            return Ok(hit);
        }
    }

    let fetched = match provider {
        Provider::YahooFinance => fetch_yahoo(ticker, yahoo_range),
        Provider::Stooq => fetch_stooq(ticker),
    };

    match fetched {
        Ok(series) => {
            if let Some(c) = cache {
                c.put(&series)?;
            }
            Ok(series)
        }
        Err(err) => {
            if stale_fallback {
                if let Some(c) = cache {
                    if let Some((stale, _)) = c.get_with_age(ticker)? {
                        return Ok(stale);
                    }
                }
            }
            Err(err)
        }
    }
}

/// Batch-fetch multiple tickers through `cache` (serving fresh cache hits immediately).
pub fn fetch_many_cached(
    tickers: &[&str],
    provider: Provider,
    yahoo_range: &str,
    cache: Option<&FileCache>,
    stale_fallback: bool,
) -> Result<Vec<PriceSeries>> {
    tickers
        .iter()
        .map(|&t| fetch_price_series_with_fallback(t, provider, yahoo_range, cache, stale_fallback))
        .collect()
}

fn fetch_yahoo(ticker: &str, range: &str) -> Result<PriceSeries> {
    let url = format!(
        "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range={range}&interval=1d"
    );
    let body = ureq::get(&url)
        .set("User-Agent", "keel-data/0.1")
        .call()
        .map_err(|e| DataError::Http {
            ticker: ticker.to_string(),
            message: e.to_string(),
        })?
        .into_string()
        .map_err(|e| DataError::Http {
            ticker: ticker.to_string(),
            message: e.to_string(),
        })?;
    parse_yahoo_chart_json(ticker, &body)
}

fn fetch_stooq(ticker: &str) -> Result<PriceSeries> {
    let sym = ticker.to_ascii_lowercase();
    let url = format!("https://stooq.com/q/d/l/?s={sym}&i=d");
    let body = ureq::get(&url)
        .set("User-Agent", "keel-data/0.1")
        .call()
        .map_err(|e| DataError::Http {
            ticker: ticker.to_string(),
            message: e.to_string(),
        })?
        .into_string()
        .map_err(|e| DataError::Http {
            ticker: ticker.to_string(),
            message: e.to_string(),
        })?;
    parse_stooq_csv(ticker, &body)
}

/// Parse Yahoo Finance v8 chart JSON payload into a [`PriceSeries`].
pub fn parse_yahoo_chart_json(ticker: &str, json_body: &str) -> Result<PriceSeries> {
    let root: serde_json::Value =
        serde_json::from_str(json_body).map_err(|e| DataError::Parse {
            ticker: ticker.to_string(),
            message: e.to_string(),
        })?;

    let result = root
        .pointer("/chart/result/0")
        .ok_or_else(|| DataError::Parse {
            ticker: ticker.to_string(),
            message: "missing chart.result[0]".into(),
        })?;

    let timestamps = result
        .get("timestamp")
        .and_then(|v| v.as_array())
        .ok_or_else(|| DataError::Parse {
            ticker: ticker.to_string(),
            message: "missing timestamp array".into(),
        })?;

    // Prefer adjusted close, fall back to close.
    let closes = result
        .pointer("/indicators/adjclose/0/adjclose")
        .or_else(|| result.pointer("/indicators/quote/0/close"))
        .and_then(|v| v.as_array())
        .ok_or_else(|| DataError::Parse {
            ticker: ticker.to_string(),
            message: "missing adjclose/close array".into(),
        })?;

    let mut dates = Vec::with_capacity(timestamps.len());
    let mut prices = Vec::with_capacity(timestamps.len());
    for (ts_val, p_val) in timestamps.iter().zip(closes.iter()) {
        if let (Some(ts), Some(price)) = (ts_val.as_i64(), p_val.as_f64()) {
            if price.is_finite() && price > 0.0 {
                let day = ts.div_euclid(86_400) as i32;
                if dates.last().copied() != Some(day) {
                    dates.push(day);
                    prices.push(price);
                }
            }
        }
    }

    if dates.len() < 2 {
        return Err(DataError::Parse {
            ticker: ticker.to_string(),
            message: format!("expected >= 2 valid price points, got {}", dates.len()),
        });
    }

    Ok(PriceSeries {
        ticker: ticker.to_string(),
        dates,
        prices,
    })
}

/// Parse Stooq daily CSV (`Date,Open,High,Low,Close,Volume`) into a [`PriceSeries`].
pub fn parse_stooq_csv(ticker: &str, csv_body: &str) -> Result<PriceSeries> {
    let mut dates = Vec::new();
    let mut prices = Vec::new();

    for (line_no, line) in csv_body.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || (line_no == 0 && trimmed.starts_with("Date")) {
            continue;
        }
        let cols: Vec<&str> = trimmed.split(',').collect();
        if cols.len() < 5 {
            continue;
        }
        let day = parse_iso_date(cols[0]).map_err(|e| DataError::Parse {
            ticker: ticker.to_string(),
            message: e.to_string(),
        })?;
        let close: f64 = cols[4].parse().map_err(|_| DataError::Parse {
            ticker: ticker.to_string(),
            message: format!("invalid close price '{}' on line {}", cols[4], line_no + 1),
        })?;
        if close.is_finite() && close > 0.0 {
            dates.push(day);
            prices.push(close);
        }
    }

    if dates.len() < 2 {
        return Err(DataError::Parse {
            ticker: ticker.to_string(),
            message: format!("expected >= 2 valid CSV rows, got {}", dates.len()),
        });
    }

    Ok(PriceSeries {
        ticker: ticker.to_string(),
        dates,
        prices,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_stooq_csv() {
        let csv = "Date,Open,High,Low,Close,Volume\n\
                   2025-01-02,100,102,99,101.5,1000\n\
                   2025-01-03,101.5,104,101,103.0,1200\n";
        let s = parse_stooq_csv("SPY", csv).unwrap();
        assert_eq!(s.ticker, "SPY");
        assert_eq!(s.prices, vec![101.5, 103.0]);
        assert_eq!(s.dates[1] - s.dates[0], 1);
    }

    #[test]
    fn parses_yahoo_chart_json() {
        let json = r#"{
            "chart": {
                "result": [{
                    "timestamp": [1735776000, 1735862400, 1735948800],
                    "indicators": {
                        "adjclose": [{ "adjclose": [500.0, null, 505.5] }]
                    }
                }]
            }
        }"#;
        let s = parse_yahoo_chart_json("SPY", json).unwrap();
        assert_eq!(s.prices, vec![500.0, 505.5]);
        assert_eq!(s.dates.len(), 2);
    }

    #[test]
    fn file_cache_roundtrip() {
        let tmp = std::env::temp_dir().join(format!("keel_cache_test_{}", std::process::id()));
        let cache = FileCache::new(&tmp, Duration::from_secs(3600)).unwrap();
        let series = PriceSeries {
            ticker: "BTC-USD".into(),
            dates: vec![20_000, 20_001],
            prices: vec![90_000.0, 91_500.0],
        };
        cache.put(&series).unwrap();
        let hit = cache.get("BTC-USD").unwrap().expect("expected cache hit");
        assert_eq!(hit.prices, series.prices);
        let _ = fs::remove_dir_all(&tmp);
    }
}
