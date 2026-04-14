"""
Data fetching and feature engineering for regime detection.

Provides:
    - fetch_prices / fetch_macro : download from Yahoo Finance
    - compute_features           : build 13-dim feature matrix
    - get_returns                : simple log-return helper

The 13-dimensional feature matrix captures cross-sectional return dynamics,
volatility structure, tail-risk moments, trend persistence (Hurst), and
macro conditions (VIX, yields) — all relevant for distinguishing market
regimes (bull / sideways / bear / crisis).
"""

import numpy as np
import pandas as pd
from typing import List

# ── Asset universe ──────────────────────────────────────────────────────────
TICKERS = [
    "SPY", "QQQ", "IWM",   # US equities (large-cap, tech, small-cap)
    "EFA", "EEM",           # International equities (developed, emerging)
    "TLT", "IEF",           # US Treasuries (20Y, 7Y) — flight-to-safety assets
    "GLD",                  # Gold — inflation hedge and crisis safe-haven
    "DBC",                  # Broad commodities
    "VNQ",                  # Real estate (REITs) — rate-sensitive
]

# Macro tickers downloaded separately; not used in direct portfolio allocation
MACRO_TICKERS = ["^VIX", "^TNX"]  # CBOE Volatility Index, 10Y Treasury yield


# ── Price fetching ──────────────────────────────────────────────────────────
def fetch_prices(
    tickers: List[str] | None = None,
    start: str = "2008-01-01",
    end: str = "2023-12-31",
) -> pd.DataFrame:
    """
    Download adjusted-close prices from Yahoo Finance.

    Returns a DataFrame with shape (T, N) where columns are ticker symbols.
    Rows with any NaN (e.g. early IPO dates) are dropped.
    """
    import yfinance as yf

    tickers = tickers or TICKERS
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True)

    # yfinance returns a MultiIndex when multiple tickers are requested
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"]
    else:
        # Single-ticker edge case: wrap in DataFrame to keep consistent shape
        prices = raw[["Close"]]
        prices.columns = tickers

    return prices.dropna()


def fetch_macro(start: str = "2008-01-01", end: str = "2023-12-31") -> pd.DataFrame:
    """
    Download VIX and 10-Year Treasury Yield from Yahoo Finance.

    Returns columns ["VIX", "TNX"] aligned to trading days.
    VIX measures implied equity market volatility (fear gauge).
    TNX is the 10Y yield, a proxy for monetary policy / growth expectations.
    """
    import yfinance as yf

    raw = yf.download(MACRO_TICKERS, start=start, end=end, auto_adjust=True)
    if isinstance(raw.columns, pd.MultiIndex):
        out = raw["Close"]
    else:
        out = raw[["Close"]]
    out.columns = ["VIX", "TNX"]
    return out.dropna()


# ── Feature engineering ─────────────────────────────────────────────────────
def _rolling_corr_dispersion(returns: pd.DataFrame, window: int = 63) -> pd.Series:
    """
    Compute the standard deviation of pairwise correlations over a rolling window.

    High dispersion → assets are decorrelating (typical in transition regimes).
    Low dispersion  → all correlations cluster near 1 (typical in crisis).
    This is O(T × N²) so it is the most expensive feature to compute.
    """
    out = pd.Series(np.nan, index=returns.index)
    for i in range(window, len(returns)):
        corr = returns.iloc[i - window : i].corr()
        # Extract upper triangle (k=1 excludes diagonal) to avoid duplicates
        upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
        out.iloc[i] = upper.stack().std()
    return out


def _hurst_rs(x: np.ndarray) -> float:
    """
    Estimate the Hurst exponent via the rescaled-range (R/S) method.

    H ≈ 0.5 → random walk (no memory)
    H > 0.5 → persistent / trending (bull/bear momentum)
    H < 0.5 → mean-reverting (choppy / sideways)

    Minimum 20 observations required; returns NaN for shorter windows.
    """
    n = len(x)
    if n < 20:
        return np.nan
    mean = x.mean()
    cumdev = np.cumsum(x - mean)   # cumulative deviation from mean
    R = cumdev.max() - cumdev.min()  # range of cumulative deviations
    S = x.std()                    # standard deviation of the series
    if S == 0:
        return np.nan
    # log(R/S) / log(n) is the log-log slope estimate of H
    return np.log(R / S) / np.log(n)


def compute_features(
    prices: pd.DataFrame,
    macro: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Build a 13-dimensional feature matrix for regime detection.

    All windows are in trading days.  The output is dropna()-cleaned so the
    shortest-window feature (126d Hurst) determines the first valid row.

    Features
    --------
    1  mean_return          cross-sectional mean log-return
    2  mean_vol_21d         average 21-day rolling volatility
    3  vol_dispersion       cross-sectional vol std
    4  mean_sharpe_63d      average 63-day rolling Sharpe
    5  mean_momentum_63d    average 63-day cumulative log-return
    6  corr_dispersion      pairwise-correlation dispersion (63d)
    7  realized_skew        rolling skewness (63d)
    8  realized_kurt        rolling kurtosis (63d)
    9  hurst_exponent       R/S Hurst estimate (126d)
    10 vix_level            VIX index level
    11 vix_change_5d        VIX 5-day pct change
    12 yield_10y            10-Year Treasury yield
    13 yield_change_21d     21-day yield change
    """
    log_ret = np.log(prices / prices.shift(1))   # daily log-returns (T × N)
    feat = pd.DataFrame(index=prices.index)

    # ── Cross-sectional aggregates (average across all N assets per day) ────
    vol_21 = log_ret.rolling(21).std()                           # rolling vol
    sharpe_63 = log_ret.rolling(63).mean() / log_ret.rolling(63).std()  # per-asset Sharpe
    mom_63 = log_ret.rolling(63).sum()                           # 63d cumulative return

    feat["mean_return"] = log_ret.mean(axis=1)            # today's avg log-return
    feat["mean_vol_21d"] = vol_21.mean(axis=1)            # avg short-term vol
    feat["vol_dispersion"] = vol_21.std(axis=1)           # vol spread across assets
    feat["mean_sharpe_63d"] = sharpe_63.mean(axis=1)      # avg risk-adjusted return
    feat["mean_momentum_63d"] = mom_63.mean(axis=1)       # avg medium-term momentum
    feat["corr_dispersion"] = _rolling_corr_dispersion(log_ret)  # correlation spread

    # ── Higher-order moments of the cross-sectional average return ───────────
    avg_ret = log_ret.mean(axis=1)   # scalar time series: avg return each day
    feat["realized_skew"] = avg_ret.rolling(63).apply(
        lambda s: pd.Series(s).skew(), raw=False   # negative skew → crash risk
    )
    feat["realized_kurt"] = avg_ret.rolling(63).apply(
        lambda s: pd.Series(s).kurtosis(), raw=False  # excess kurtosis → fat tails
    )

    # ── Trend persistence: Hurst exponent (126d window) ─────────────────────
    feat["hurst_exponent"] = avg_ret.rolling(126).apply(_hurst_rs, raw=True)

    # ── Macro overlay (optional; forward-filled to align with trading days) ──
    if macro is not None:
        m = macro.reindex(prices.index).ffill()   # macro may have different dates
        if "VIX" in m.columns:
            feat["vix_level"] = m["VIX"]                     # absolute fear level
            feat["vix_change_5d"] = m["VIX"].pct_change(5)  # short-term vol-of-vol
        if "TNX" in m.columns:
            feat["yield_10y"] = m["TNX"]                     # rate environment
            feat["yield_change_21d"] = m["TNX"].diff(21)     # rate direction trend

    # Drop all rows with any NaN (warm-up period for rolling windows)
    return feat.dropna()


# ── Utilities ───────────────────────────────────────────────────────────────
def get_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily log-returns from a price DataFrame.

    Log-returns are used throughout (vs. simple returns) because they are
    additive over time and more normally distributed — both beneficial for
    the Gaussian models (HMM, GMM) used in regime detection.
    """
    return np.log(prices / prices.shift(1)).dropna()
