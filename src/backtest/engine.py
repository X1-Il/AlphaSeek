"""
Walk-forward backtesting engine.

Rolls a training window, refits the regime model, optimises
the portfolio, and tracks performance — no look-ahead bias.

Design
------
- Training window  : 252 trading days (~1 year) of history seen before each
                     rebalance.  The model is refit from scratch on this window
                     to avoid parameter drift.
- Rebalance freq   : every 42 trading days (~2 months) new weights are computed.
- No look-ahead    : regime detection and optimisation only use data up to (but
                     not including) the current trading day.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Any

from src.models.hmm_model import HMMRegimeDetector
from src.models.gmm_model import GMMRegimeDetector
from src.models.spectral import SpectralRegimeDetector
from src.portfolio.optimizer import PortfolioOptimizer

# Maps model_name strings to detector classes for easy dispatch
_MODEL_CLS = {
    "hmm": HMMRegimeDetector,
    "gmm": GMMRegimeDetector,
    "spectral": SpectralRegimeDetector,
}


# ── Metrics ─────────────────────────────────────────────────────────────────
def compute_metrics(equity: pd.Series) -> dict[str, float]:
    """
    Compute standard risk/return metrics from a daily equity curve.

    Metrics
    -------
    ann_return   : CAGR  = (V_T / V_0)^(1/years) − 1
    ann_vol      : annualised daily return std × √252
    sharpe       : ann_return / ann_vol
    sortino      : ann_return / downside_vol  (downside_vol uses negative days only)
    calmar       : ann_return / |max_drawdown|
    max_drawdown : worst peak-to-trough decline (negative fraction)
    win_rate     : fraction of days with positive returns
    skewness     : daily return skewness (negative = fat left tail)
    kurtosis     : daily return excess kurtosis (>0 = fat tails)
    """
    dr = equity.pct_change().dropna()          # daily simple returns
    tr = equity.iloc[-1] / equity.iloc[0] - 1  # total return over period
    ny = len(equity) / 252                      # number of years
    ar = (1 + tr) ** (1 / ny) - 1              # CAGR (annualised return)
    av = dr.std() * np.sqrt(252)               # annualised volatility
    sh = ar / av if av > 0 else 0.0            # Sharpe (risk-free = 0)

    # Drawdown: at each day, decline from the running peak
    dd = (equity - equity.cummax()) / equity.cummax()
    mdd = dd.min()  # most negative value = max drawdown

    # Sortino: penalises only downside deviations
    neg = dr[dr < 0]
    dv = neg.std() * np.sqrt(252) if len(neg) > 0 else 1e-6

    return {
        "ann_return": float(ar),
        "ann_vol": float(av),
        "sharpe": float(sh),
        "sortino": float(ar / dv),
        "calmar": float(ar / abs(mdd)) if mdd != 0 else 0.0,
        "max_drawdown": float(mdd),
        "win_rate": float((dr > 0).mean()),
        "skewness": float(dr.skew()),
        "kurtosis": float(dr.kurtosis()),
    }


# ── Single backtest ─────────────────────────────────────────────────────────
def run_backtest(
    prices: pd.DataFrame,
    features: pd.DataFrame,
    returns: pd.DataFrame,
    model_name: str = "hmm",
    opt_method: str = "regime_markowitz",
    train_window: int = 252,
    rebalance_freq: int = 42,
    n_regimes: int = 4,
) -> tuple[pd.Series, list[dict[str, Any]]]:
    """
    Run a single walk-forward backtest for one (model, method) pair.

    Walk-forward procedure
    ----------------------
    For each rebalance date t:
      1. Take the train_window days ending at t-1 as the training set.
      2. Fit the regime detector on the training features.
      3. Predict the regime for the *last* day of the training window
         (the most recent information available without look-ahead).
      4. Optimise weights given the detected regime.
      5. Hold those weights for the next rebalance_freq days.

    Parameters
    ----------
    prices        : DataFrame of asset prices (T × N)
    features      : 13-dim feature matrix aligned to prices.index
    returns       : daily log-returns aligned to prices.index
    model_name    : "hmm" | "gmm" | "spectral"
    opt_method    : see PortfolioOptimizer.optimize docstring
    train_window  : number of days used to fit the regime model
    rebalance_freq: days between portfolio rebalances
    n_regimes     : number of regimes to detect

    Returns
    -------
    equity_curve   : Series of portfolio values normalised to 1.0 at start
    regime_history : list of {date, regime} dicts at each rebalance point
    """
    tickers = list(prices.columns)
    optimizer = PortfolioOptimizer(tickers, lookback=train_window)

    # Align all three DataFrames to their common date index to avoid NaN P&L
    idx = prices.index.intersection(features.index).intersection(returns.index)
    feat = features.loc[idx]
    ret = returns.loc[idx]

    # Portfolio state: equity starts at 1.0, initial weights are equal
    equity = [1.0]
    dates = [idx[train_window]]               # placeholder; sliced away in return
    weights = {t: 1.0 / len(tickers) for t in tickers}
    regime_hist: list[dict] = []

    for i in range(train_window, len(idx)):
        date = idx[i]

        # ── rebalance ───────────────────────────────────────────────────
        if (i - train_window) % rebalance_freq == 0:
            # Training slice: look-back window ending just before today
            train_f = feat.iloc[max(0, i - train_window) : i]
            train_r = ret.iloc[max(0, i - train_window) : i]

            if opt_method == "equal_weight":
                # No regime detection needed; weights are always 1/N
                weights = {t: 1.0 / len(tickers) for t in tickers}
                regime = "sideways"
            elif opt_method == "static_markowitz":
                # Regime-agnostic Markowitz with fixed λ=2
                weights = optimizer.optimize(train_r, "sideways", "static_markowitz")
                regime = "sideways"
            else:
                # Regime-conditional path: fit detector → detect regime → optimise
                cls = _MODEL_CLS.get(model_name, HMMRegimeDetector)
                model = cls(n_regimes=n_regimes)
                try:
                    model.fit(train_f)
                    # Predict on the last row of the training window (most recent)
                    regime = model.predict(train_f.iloc[[-1]]).values[0]
                except Exception:
                    # Soft fallback: treat as sideways on any model failure
                    # (e.g. insufficient data, singular covariance)
                    regime = "sideways"
                weights = optimizer.optimize(train_r, regime, opt_method)

            regime_hist.append({"date": date, "regime": regime})

        # ── daily P&L ───────────────────────────────────────────────────
        # Compute the portfolio log-return for today as the weighted sum of
        # individual asset log-returns.  Multiply into compounding equity.
        day_r = ret.loc[date]
        pnl = sum(weights.get(t, 0) * day_r.get(t, 0) for t in tickers)
        equity.append(equity[-1] * (1 + pnl))
        dates.append(date)

    # Strip the placeholder initialisation element (equity[0]=1.0, dates[0])
    return pd.Series(equity[1:], index=dates[1:]), regime_hist
