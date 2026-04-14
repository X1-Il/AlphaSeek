#!/usr/bin/env python3
"""
AlphaSeek — full pipeline runner.

Orchestrates five sequential stages:
  1. Load data      — synthetic (default) or live Yahoo Finance
  2. Fit models     — HMM, GMM, Spectral on the full sample (for analysis)
  3. Backtest       — walk-forward for 7 (model, method) strategy pairs
  4. Figures        — 6 charts saved to figures/
  5. Save           — structured metrics to results.json

Usage:
    python run_pipeline.py          # synthetic data (always works)
    python run_pipeline.py --live   # real Yahoo Finance data

Outputs:
    figures/*.png   6 charts
    results.json    structured backtest results
"""

from __future__ import annotations
import argparse
import json
import os
import sys
import warnings

# Suppress convergence / deprecation warnings from sklearn / hmmlearn / cvxpy
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")   # non-interactive backend — safe for headless execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Ensure the repo root is on sys.path so `src.*` imports resolve correctly
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from src.data.fetcher import compute_features, get_returns, TICKERS
from src.data.synthetic import generate_synthetic_data
from src.models.hmm_model import HMMRegimeDetector
from src.models.gmm_model import GMMRegimeDetector
from src.models.spectral import SpectralRegimeDetector
from src.backtest.engine import run_backtest, compute_metrics
from src.portfolio.optimizer import PortfolioOptimizer

# Output directory for all PNG figures; created if absent
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════
# 1. DATA
# ═══════════════════════════════════════════════════════════════════════════
def load_data(live: bool):
    """
    Load or generate the dataset.

    live=False  : fast, reproducible synthetic data (no network required)
    live=True   : downloads 2008-2023 from Yahoo Finance (requires internet)

    Returns prices, macro, returns, features, true_regimes.
    true_regimes is empty for live data (no ground truth available).
    """
    if live:
        from src.data.fetcher import fetch_prices, fetch_macro
        print("[data] Downloading from Yahoo Finance …")
        prices = fetch_prices()
        macro = fetch_macro()
        true_regimes = pd.Series(dtype=str)   # no ground truth for real data
    else:
        print("[data] Generating calibrated synthetic data …")
        prices, macro, true_regimes = generate_synthetic_data()

    returns = get_returns(prices)
    features = compute_features(prices, macro)
    print(f"       prices  {prices.shape}  |  features  {features.shape}")
    print(f"       {prices.index[0].date()} → {prices.index[-1].date()}")
    return prices, macro, returns, features, true_regimes


# ═══════════════════════════════════════════════════════════════════════════
# 2. REGIME MODELS  (full-sample fit for analysis only)
# ═══════════════════════════════════════════════════════════════════════════
def fit_models(features):
    """
    Fit HMM, GMM, and Spectral detectors on the full feature sample.

    Note: these full-sample fits are for analysis and visualisation only.
    The walk-forward backtest (Stage 3) refits models on rolling windows
    to avoid look-ahead bias.
    """
    print("\n[models] Fitting HMM / GMM / Spectral on full sample …")
    hmm = HMMRegimeDetector(n_regimes=4).fit(features)
    gmm = GMMRegimeDetector(n_regimes=4).fit(features)
    spec = SpectralRegimeDetector(n_regimes=4).fit(features)

    # Print regime distribution for each detector (sanity check on labelling)
    for name, m in [("HMM", hmm), ("GMM", gmm), ("Spectral", spec)]:
        dist = dict(m.predict(features).value_counts())
        print(f"         {name:10s} → {dist}")

    stats = hmm.get_regime_statistics(features)
    trans = hmm.get_transition_matrix()
    print(f"\n{stats}\n")
    return hmm, gmm, spec, stats, trans


# ═══════════════════════════════════════════════════════════════════════════
# 3. WALK-FORWARD BACKTESTS
# ═══════════════════════════════════════════════════════════════════════════
# Each entry: (display_label, model_name, opt_method)
# The first three strategies (Equal Weight, Static, Risk Parity) are model-
# agnostic baselines; the last four are regime-conditional.
STRATEGIES = [
    ("Equal Weight",       "hmm",      "equal_weight"),       # 1/N baseline
    ("Static Markowitz",   "hmm",      "static_markowitz"),   # MV, no regime
    ("Risk Parity",        "hmm",      "risk_parity"),        # ERC baseline
    ("CVaR Opt",           "hmm",      "cvar"),               # tail-risk focus
    ("GMM-Markowitz",      "gmm",      "regime_markowitz"),   # regime-conditional
    ("Spectral-Markowitz", "spectral", "regime_markowitz"),   # regime-conditional
    ("HMM-Markowitz",      "hmm",      "regime_markowitz"),   # primary strategy
]


def run_all_backtests(prices, features, returns):
    """Run walk-forward backtests for all STRATEGIES. Returns metrics, curves, regimes."""
    print("\n[backtest] Walk-forward (252-day window, 42-day rebalance) …")
    results, curves, regimes = {}, {}, {}
    for label, mdl, method in STRATEGIES:
        print(f"  {label:25s}", end="  ")
        eq, rh = run_backtest(prices, features, returns, mdl, method)
        m = compute_metrics(eq)
        results[label] = m
        curves[label] = eq
        if rh:
            # Convert regime history list to a Series indexed by date
            regimes[label] = pd.DataFrame(rh).set_index("date")["regime"]
        print(f"Sharpe {m['sharpe']:+.3f}  |  Ret {m['ann_return']:+.2%}  |  MDD {m['max_drawdown']:.2%}")
    return results, curves, regimes


# ═══════════════════════════════════════════════════════════════════════════
# 4. FIGURES
# ═══════════════════════════════════════════════════════════════════════════
# Fixed colour palette for consistent strategy identification across all charts
_COLORS = {
    "Equal Weight": "#95a5a6", "Static Markowitz": "#3498db",
    "Risk Parity": "#2ecc71",  "CVaR Opt": "#9b59b6",
    "GMM-Markowitz": "#e67e22", "Spectral-Markowitz": "#1abc9c",
    "HMM-Markowitz": "#e74c3c",
}
# Regime colour convention: red = danger, green = growth, yellow = neutral
_REGIME_COLORS = {"crisis": "#e74c3c", "bear": "#e67e22", "sideways": "#f1c40f", "bull": "#27ae60"}


def plot_equity(curves):
    """Plot normalised equity curves for all 7 strategies on one chart."""
    fig, ax = plt.subplots(figsize=(12, 6))
    # Reverse order so the primary strategy (HMM-Markowitz) renders on top
    for name in reversed(list(curves)):
        lw = 2.5 if name == "HMM-Markowitz" else 1.2
        ax.plot(curves[name], label=name, color=_COLORS.get(name, "#333"), linewidth=lw,
                alpha=1.0 if "HMM" in name else 0.7)
    ax.set(ylabel="Portfolio Value", title="Walk-Forward Equity Curves")
    ax.legend(fontsize=9, loc="upper left"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{FIG}/equity_curves.png", dpi=150); plt.close()


def plot_regimes(detected, true_reg):
    """Side-by-side band chart of HMM-detected vs. true (synthetic) regimes."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 4), sharex=True)
    for ax, (title, s) in zip(axes, [("HMM Detected", detected), ("True", true_reg)]):
        if s is None or len(s) == 0:
            ax.set_title(title); continue
        # Each regime gets a coloured horizontal band using fill_between
        for r, c in _REGIME_COLORS.items():
            m = s == r
            if m.any():
                ax.fill_between(s.index, 0, 1, where=m, color=c, alpha=0.7, label=r, step="post")
        ax.set_title(title, fontweight="bold"); ax.set_yticks([])
        ax.legend(loc="upper right", fontsize=8, ncol=4)
    fig.tight_layout(); fig.savefig(f"{FIG}/regime_timeline.png", dpi=150); plt.close()


def plot_transition(hmm):
    """Heatmap of the learnt HMM Markov transition matrix."""
    t = hmm.get_transition_matrix()
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(t, annot=True, fmt=".3f", cmap="YlOrRd", ax=ax)
    ax.set(title="HMM Transition Matrix", xlabel="To", ylabel="From")
    fig.tight_layout(); fig.savefig(f"{FIG}/transition_matrix.png", dpi=150); plt.close()


def plot_drawdowns(curves):
    """Peak-to-trough drawdown comparison for the three representative strategies."""
    fig, ax = plt.subplots(figsize=(12, 5))
    for name in ["Equal Weight", "Static Markowitz", "HMM-Markowitz"]:
        eq = curves[name]
        # Drawdown = (current - running peak) / running peak  (always ≤ 0)
        dd = (eq - eq.cummax()) / eq.cummax()
        ax.fill_between(dd.index, dd, 0, alpha=0.25, color=_COLORS[name])
        ax.plot(dd, lw=2 if "HMM" in name else 1, color=_COLORS[name], label=name)
    ax.set(ylabel="Drawdown", title="Drawdown Comparison")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{FIG}/drawdowns.png", dpi=150); plt.close()


def plot_feature_corr(features):
    """Pearson correlation heatmap of the 13-dim feature matrix."""
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(features.corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
    ax.set_title("Feature Correlation Matrix", fontweight="bold")
    fig.tight_layout(); fig.savefig(f"{FIG}/feature_correlation.png", dpi=150); plt.close()


def plot_regime_stats(hmm_stats):
    """Bar charts of annualised return and volatility per regime."""
    order = [r for r in ["crisis", "bear", "sideways", "bull"] if r in hmm_stats.index]
    cols = ["#e74c3c", "#e67e22", "#f1c40f", "#27ae60"][:len(order)]
    s = hmm_stats.loc[order]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    # Annualise daily mean return (×252) and vol (×√252)
    axes[0].bar(order, s["mean_return"] * 252 * 100, color=cols)
    axes[0].set(title="Ann. Return by Regime (%)", ylabel="%"); axes[0].axhline(0, color="k", lw=0.5)
    axes[1].bar(order, s["mean_vol"] * np.sqrt(252) * 100, color=cols)
    axes[1].set(title="Ann. Volatility by Regime (%)", ylabel="%")
    fig.tight_layout(); fig.savefig(f"{FIG}/regime_statistics.png", dpi=150); plt.close()


def generate_figures(curves, regimes, true_reg, hmm, hmm_stats, features):
    """Render and save all 6 output charts to figures/."""
    print("\n[figures]")
    plot_equity(curves);        print("  ✓ equity_curves.png")
    # Align true regimes to the backtest date index for side-by-side comparison
    det = regimes.get("HMM-Markowitz")
    tr = true_reg.reindex(det.index, method="ffill").dropna() if det is not None and len(true_reg) else pd.Series(dtype=str)
    plot_regimes(det, tr);      print("  ✓ regime_timeline.png")
    plot_transition(hmm);       print("  ✓ transition_matrix.png")
    plot_drawdowns(curves);     print("  ✓ drawdowns.png")
    plot_feature_corr(features);print("  ✓ feature_correlation.png")
    plot_regime_stats(hmm_stats);print("  ✓ regime_statistics.png")


# ═══════════════════════════════════════════════════════════════════════════
# 5. SAVE
# ═══════════════════════════════════════════════════════════════════════════
def save_results(results, hmm_stats, trans, features):
    """
    Serialise all backtest metrics and HMM model diagnostics to results.json.

    JSON structure:
        backtest          : {strategy → metric_dict}
        hmm_regime_stats  : {regime → {n_obs, pct_time, mean_return, mean_vol}}
        transition_matrix : {from_regime → {to_regime → probability}}
        features          : [list of 13 feature names]
    """
    out = {
        "backtest": results,
        # Convert DataFrame to nested dict; cast all values to float for JSON
        "hmm_regime_stats": {k: {kk: float(vv) for kk, vv in v.items()}
                             for k, v in hmm_stats.to_dict("index").items()},
        "transition_matrix": {k: {kk: float(vv) for kk, vv in v.items()}
                              for k, v in trans.to_dict("index").items()},
        "features": list(features.columns),
    }
    path = os.path.join(ROOT, "results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\n[save] results.json ({os.path.getsize(path)} bytes)")


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="AlphaSeek pipeline")
    parser.add_argument("--live", action="store_true", help="use Yahoo Finance")
    args = parser.parse_args()

    print("=" * 65)
    print("  AlphaSeek — Market Regime Intelligence")
    print("=" * 65)

    prices, macro, returns, features, true_reg = load_data(args.live)
    hmm, gmm, spec, hmm_stats, trans = fit_models(features)
    results, curves, regimes = run_all_backtests(prices, features, returns)
    generate_figures(curves, regimes, true_reg, hmm, hmm_stats, features)
    save_results(results, hmm_stats, trans, features)

    # Final leaderboard: all strategies ranked by Sharpe ratio
    df = pd.DataFrame(results).T
    cols = ["ann_return", "ann_vol", "sharpe", "sortino", "calmar", "max_drawdown", "win_rate"]
    df = df[cols].sort_values("sharpe", ascending=False)
    print("\n" + "=" * 85)
    print(df.to_string(float_format=lambda x: f"{x:.4f}"))
    print("=" * 85)


if __name__ == "__main__":
    main()
