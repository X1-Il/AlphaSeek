"""
Calibrated synthetic market-data generator.

Produces correlated multi-asset returns that reproduce the statistical
properties of 10 ETFs across four regimes (bull, sideways, bear, crisis).
Useful when Yahoo Finance is unreachable or for reproducible experiments.

The generator uses a first-order Markov chain to sequence regimes and draws
daily returns from a multivariate normal with regime-specific μ and Σ.
Correlations spike toward 1 in crisis (contagion effect).
"""

import numpy as np
import pandas as pd

TICKERS = [
    "SPY", "QQQ", "IWM", "EFA", "EEM",
    "TLT", "IEF", "GLD", "DBC", "VNQ",
]

# ── Regime parameters (annualised, calibrated 2008-2023) ────────────────────
# Each regime has 10 values — one per ticker in TICKERS order.
# mu  : annualised expected return (positive = risk-on, negative = risk-off)
# vol : annualised volatility (higher in stress regimes → reflects vol clustering)
_REGIMES = {
    "bull": {
        "mu":  [ 0.15,  0.20,  0.14,  0.10,  0.08, -0.02,  0.01,  0.02,  0.03,  0.12],
        "vol": [ 0.12,  0.16,  0.17,  0.13,  0.16,  0.14,  0.06,  0.13,  0.15,  0.16],
    },
    "sideways": {
        "mu":  [ 0.04,  0.05,  0.03,  0.03,  0.02,  0.03,  0.02,  0.05,  0.01,  0.04],
        "vol": [ 0.14,  0.17,  0.18,  0.14,  0.18,  0.12,  0.05,  0.14,  0.16,  0.17],
    },
    "bear": {
        "mu":  [-0.10, -0.15, -0.14, -0.12, -0.16,  0.08,  0.04,  0.06, -0.08, -0.12],
        "vol": [ 0.22,  0.28,  0.28,  0.22,  0.28,  0.18,  0.08,  0.18,  0.22,  0.26],
    },
    "crisis": {
        "mu":  [-0.30, -0.35, -0.38, -0.28, -0.35,  0.12,  0.06,  0.15, -0.20, -0.30],
        "vol": [ 0.40,  0.48,  0.50,  0.38,  0.48,  0.22,  0.10,  0.25,  0.35,  0.42],
    },
}

# Base cross-asset correlation matrix calibrated to 2008-2023.
# Structure: equities (rows/cols 0-4) are highly positively correlated;
# bonds (5-6) are negatively correlated with equities (flight-to-safety);
# gold (7) has near-zero correlation with equities; commodities (8) mild positive.
_BASE_CORR = np.array([
    [ 1.00, 0.90, 0.92, 0.85, 0.75,-0.40,-0.30, 0.05, 0.45, 0.75],
    [ 0.90, 1.00, 0.85, 0.80, 0.70,-0.45,-0.35, 0.00, 0.40, 0.68],
    [ 0.92, 0.85, 1.00, 0.82, 0.75,-0.35,-0.25, 0.05, 0.48, 0.78],
    [ 0.85, 0.80, 0.82, 1.00, 0.82,-0.30,-0.20, 0.10, 0.50, 0.70],
    [ 0.75, 0.70, 0.75, 0.82, 1.00,-0.25,-0.15, 0.15, 0.55, 0.60],
    [-0.40,-0.45,-0.35,-0.30,-0.25, 1.00, 0.90, 0.30,-0.10,-0.20],
    [-0.30,-0.35,-0.25,-0.20,-0.15, 0.90, 1.00, 0.25,-0.05,-0.15],
    [ 0.05, 0.00, 0.05, 0.10, 0.15, 0.30, 0.25, 1.00, 0.35, 0.10],
    [ 0.45, 0.40, 0.48, 0.50, 0.55,-0.10,-0.05, 0.35, 1.00, 0.40],
    [ 0.75, 0.68, 0.78, 0.70, 0.60,-0.20,-0.15, 0.10, 0.40, 1.00],
])

# First-order Markov transition matrix (rows sum to 1.0).
# High diagonal values reflect regime persistence: once in bull, likely to stay.
# Crisis has the highest self-persistence but exits faster than bear.
_TRANSITION = {
    "bull":     {"bull": 0.985, "sideways": 0.010, "bear": 0.004, "crisis": 0.001},
    "sideways": {"bull": 0.008, "sideways": 0.980, "bear": 0.010, "crisis": 0.002},
    "bear":     {"bull": 0.005, "sideways": 0.015, "bear": 0.970, "crisis": 0.010},
    "crisis":   {"bull": 0.002, "sideways": 0.008, "bear": 0.040, "crisis": 0.950},
}

_STATES = ["bull", "sideways", "bear", "crisis"]


# ── Generators ──────────────────────────────────────────────────────────────
def _generate_regime_sequence(n: int, rng: np.random.Generator) -> list[str]:
    """
    Draw a Markov chain of regime labels of length n.
    Starts in 'sideways' (neutral prior) and transitions each day.
    """
    seq = ["sideways"]
    for _ in range(n - 1):
        probs = [_TRANSITION[seq[-1]][s] for s in _STATES]
        seq.append(rng.choice(_STATES, p=probs))
    return seq


def _ensure_psd(cov: np.ndarray) -> np.ndarray:
    """
    Shift the covariance matrix to be positive semi-definite if needed.

    Floating-point errors in the outer product + correlation scaling can
    introduce tiny negative eigenvalues.  Adding a small identity shift
    restores PSD-ness without materially changing the covariance structure.
    """
    eigvals = np.linalg.eigvalsh(cov)
    if eigvals.min() < 0:
        # Shift by |min eigenvalue| + epsilon to make all eigenvalues ≥ 0
        cov += np.eye(cov.shape[0]) * (abs(eigvals.min()) + 1e-6)
    return cov


def generate_synthetic_data(
    start: str = "2008-01-01",
    end: str = "2023-12-31",
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """
    Generate a full synthetic dataset: prices, macro, and ground-truth regimes.

    Returns
    -------
    prices       : DataFrame (dates × 10 tickers) — cumulative from base 100
    macro        : DataFrame (dates × [VIX, TNX]) — regime-calibrated macro
    true_regimes : Series    (dates → regime label) — ground truth for evaluation
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, end=end)  # business days only
    n_days = len(dates)
    n_assets = len(TICKERS)

    regime_seq = _generate_regime_sequence(n_days, rng)
    log_ret = np.zeros((n_days, n_assets))

    for t in range(n_days):
        p = _REGIMES[regime_seq[t]]
        # Convert annualised params to daily (252 trading days per year)
        mu_d = np.array(p["mu"]) / 252
        vol_d = np.array(p["vol"]) / np.sqrt(252)

        # In crisis regimes, correlations spike (contagion / de-risking).
        # The blend 0.6 × base + 0.4 pushes all pair-correlations toward 1.
        # np.fill_diagonal restores exact 1.0 on the diagonal.
        corr = _BASE_CORR * 0.6 + 0.4 if regime_seq[t] == "crisis" else _BASE_CORR.copy()
        np.fill_diagonal(corr, 1.0)

        # Build covariance from outer product of daily vols × correlation
        cov = _ensure_psd(np.outer(vol_d, vol_d) * corr)
        log_ret[t] = rng.multivariate_normal(mu_d, cov)

    # Reconstruct price series via cumulative log-return exponentiation
    prices = pd.DataFrame(
        100 * np.exp(np.cumsum(log_ret, axis=0)),  # all assets start at 100
        index=dates,
        columns=TICKERS,
    )

    # ── Synthetic macro (VIX and 10Y yield calibrated per regime) ───────────
    # VIX is higher in stress regimes; yields compress during flight to safety
    vix_base = {"bull": 14, "sideways": 18, "bear": 28, "crisis": 45}
    tnx_base = {"bull": 2.8, "sideways": 2.2, "bear": 1.5, "crisis": 0.8}

    # Add Gaussian noise to avoid perfectly stepped macro series
    vix = np.array([max(9, vix_base[r] + rng.normal(0, 3)) for r in regime_seq])
    tnx = np.array([max(0.1, tnx_base[r] + rng.normal(0, 0.3)) for r in regime_seq])

    macro = pd.DataFrame({"VIX": vix, "TNX": tnx}, index=dates)
    true_regimes = pd.Series(regime_seq, index=dates, name="true_regime")

    return prices, macro, true_regimes
