"""
Portfolio optimisation conditioned on detected market regime.

Methods
-------
- regime_markowitz   : mean-variance with regime-specific λ and asset-class bounds
- static_markowitz   : mean-variance with fixed λ = 2 (no regime conditioning)
- cvar               : Conditional Value-at-Risk minimisation (α = 5 %)
- risk_parity        : equal risk-contribution (Spinu 2013 gradient)
- black_litterman    : Bayesian posterior with regime-based views
- equal_weight       : 1/N baseline

All convex solvers use CVXPY + SCS.  On solver failure each returns
equal-weight via _fallback() so the backtest always produces valid weights.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import cvxpy as cp

# ── Regime-specific constraints ─────────────────────────────────────────────
# lam    : risk-aversion coefficient in the mean-variance objective.
#          Higher lam → optimizer penalises variance more → more conservative.
# max_eq : upper bound on total equity weight (SPY + QQQ + IWM + EFA + EEM)
# min_bd : lower bound on total bond weight (TLT + IEF) — floor safety
# min_gd : lower bound on gold weight — hedge for tail risk
REGIME_PARAMS: dict[str, dict] = {
    "crisis":   {"lam": 10.0, "max_eq": 0.20, "min_bd": 0.40, "min_gd": 0.15},
    "bear":     {"lam":  5.0, "max_eq": 0.40, "min_bd": 0.25, "min_gd": 0.10},
    "sideways": {"lam":  2.0, "max_eq": 0.65, "min_bd": 0.15, "min_gd": 0.05},
    "bull":     {"lam":  1.0, "max_eq": 0.85, "min_bd": 0.05, "min_gd": 0.02},
}

# Asset-class membership used to apply regime-specific group constraints
ASSET_CLASS = {
    "SPY": "eq", "QQQ": "eq", "IWM": "eq", "EFA": "eq", "EEM": "eq",
    "TLT": "bd", "IEF": "bd",
    "GLD": "gd",
    "DBC": "cm",  # commodities — unconstrained (no regime bound)
    "VNQ": "re",  # real estate — unconstrained
}


# ── Low-level solvers ───────────────────────────────────────────────────────
def _fallback(n: int) -> np.ndarray:
    """Equal-weight fallback returned whenever a convex solver fails."""
    return np.ones(n) / n


def markowitz(
    mu: np.ndarray,
    cov: np.ndarray,
    lam: float = 2.0,
    max_w: float = 0.30,
) -> np.ndarray:
    """
    Classic mean-variance optimisation (long-only, single-asset cap).

    Objective (maximise):
        μᵀw  −  (λ/2) · wᵀΣw

    Constraints:
        Σwᵢ = 1   (fully invested)
        0 ≤ wᵢ ≤ max_w   (long-only + concentration limit)
    """
    n = len(mu)
    w = cp.Variable(n)
    obj = cp.Maximize(mu @ w - (lam / 2) * cp.quad_form(w, cov))
    cons = [cp.sum(w) == 1, w >= 0, w <= max_w]
    cp.Problem(obj, cons).solve(solver=cp.SCS, verbose=False)
    if w.value is None:
        return _fallback(n)
    # Clip tiny negatives introduced by numerical solver tolerance
    out = np.maximum(w.value, 0)
    return out / out.sum()


def regime_markowitz(
    mu: np.ndarray,
    cov: np.ndarray,
    regime: str,
    tickers: list[str],
    max_w: float = 0.30,
) -> np.ndarray:
    """
    Regime-conditional mean-variance optimisation.

    Extends static Markowitz with two regime-dependent modifications:
    1. Risk-aversion λ scales with regime danger (crisis=10 vs. bull=1).
    2. Asset-class group constraints tilt allocation toward safety assets in
       defensive regimes (bonds ↑, equities ↓) and growth assets in bull.

    Falls back to sideways parameters for any unrecognised regime label.
    """
    p = REGIME_PARAMS.get(regime, REGIME_PARAMS["sideways"])
    n = len(mu)
    w = cp.Variable(n)

    # Same mean-variance objective as static Markowitz but with regime λ
    obj = cp.Maximize(mu @ w - (p["lam"] / 2) * cp.quad_form(w, cov))
    cons = [cp.sum(w) == 1, w >= 0, w <= max_w]

    # Identify asset-class index sets for group constraints
    eq_idx = [i for i, t in enumerate(tickers) if ASSET_CLASS.get(t) == "eq"]
    bd_idx = [i for i, t in enumerate(tickers) if ASSET_CLASS.get(t) == "bd"]
    gd_idx = [i for i, t in enumerate(tickers) if ASSET_CLASS.get(t) == "gd"]
    if eq_idx:
        cons.append(cp.sum(w[eq_idx]) <= p["max_eq"])   # cap equity exposure
    if bd_idx:
        cons.append(cp.sum(w[bd_idx]) >= p["min_bd"])   # floor bond exposure
    if gd_idx:
        cons.append(cp.sum(w[gd_idx]) >= p["min_gd"])   # floor gold exposure

    cp.Problem(obj, cons).solve(solver=cp.SCS, verbose=False)
    if w.value is None:
        return _fallback(n)
    out = np.maximum(w.value, 0)
    return out / out.sum()


def cvar_optimize(
    returns: np.ndarray,
    alpha: float = 0.05,
    max_w: float = 0.30,
) -> np.ndarray:
    """
    Minimise Conditional Value-at-Risk (CVaR / Expected Shortfall) at α.

    Rockafellar-Uryasev (2000) LP reformulation:
        min  z + (1 / (T·α)) · Σᵢ uᵢ
        s.t. uᵢ ≥ 0
             uᵢ ≥ −rᵢᵀw − z     (captures losses beyond VaR threshold z)
             Σwᵢ = 1, 0 ≤ wᵢ ≤ max_w

    CVaR represents the expected loss in the worst α fraction of scenarios,
    making it more sensitive to extreme tail events than variance alone.
    """
    T, n = returns.shape
    w = cp.Variable(n)
    z = cp.Variable()        # VaR threshold (Value-at-Risk at level α)
    u = cp.Variable(T)       # loss exceedances: uᵢ = max(0, −rᵢᵀw − z)

    obj = cp.Minimize(z + (1 / (T * alpha)) * cp.sum(u))
    cons = [u >= 0, u >= -returns @ w - z, cp.sum(w) == 1, w >= 0, w <= max_w]
    cp.Problem(obj, cons).solve(solver=cp.SCS, verbose=False)
    if w.value is None:
        return _fallback(n)
    out = np.maximum(w.value, 0)
    return out / out.sum()


def risk_parity(cov: np.ndarray, max_iter: int = 1000, tol: float = 1e-8) -> np.ndarray:
    """
    Equal risk-contribution (ERC) portfolio via Spinu (2013) gradient descent.

    Risk contribution of asset i: RCᵢ = wᵢ · (Σw)ᵢ / σₚ
    ERC target: RCᵢ = 1/N for all i  (equal contribution to portfolio vol)

    Gradient update: w ← max(w − 0.01 · ∇f, 1e-6)  then normalise.
    The gradient ∇f = (Σw)/σₚ − (ΣRCᵢ) · target/w  drives weights toward
    equating all risk contributions.
    """
    n = cov.shape[0]
    w = np.ones(n) / n       # start from equal weight
    target = np.ones(n) / n  # equal risk-contribution target

    for _ in range(max_iter):
        sig_w = cov @ w                        # portfolio covariance vector
        port_vol = np.sqrt(w @ sig_w)          # total portfolio volatility
        rc = w * sig_w / port_vol              # per-asset risk contributions

        # Gradient of the ERC objective
        grad = sig_w / port_vol - rc.sum() * target / w
        w_new = np.maximum(w - 0.01 * grad, 1e-6)  # clip to stay positive
        w_new /= w_new.sum()

        if np.max(np.abs(w_new - w)) < tol:
            break  # converged
        w = w_new
    return w


def black_litterman(
    mu_mkt: np.ndarray,
    cov: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    omega: np.ndarray | None = None,
    tau: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Black-Litterman posterior mean and covariance (He & Litterman 1999).

    Blends the equilibrium (market-cap implied) returns μ_mkt with
    K analyst views expressed as: P · μ = Q + ε,  ε ~ N(0, Ω).

    Parameters
    ----------
    mu_mkt : (N,)   equilibrium/prior expected returns
    cov    : (N, N) asset return covariance
    P      : (K, N) pick matrix (which assets each view spans)
    Q      : (K,)   view returns
    omega  : (K, K) view uncertainty; defaults to proportional to τΣ
    tau    : float  scaling of prior uncertainty (typically 0.01–0.10)

    Returns
    -------
    post_mu  : (N,)   posterior expected returns
    post_cov : (N, N) posterior covariance
    """
    if omega is None:
        # Default: view uncertainty proportional to the prior covariance
        omega = np.diag(np.diag(P @ (tau * cov) @ P.T))

    # Bayesian update via matrix inversion lemma
    tau_cov_inv = np.linalg.inv(tau * cov)
    omega_inv = np.linalg.inv(omega)

    post_cov = np.linalg.inv(tau_cov_inv + P.T @ omega_inv @ P)
    post_mu = post_cov @ (tau_cov_inv @ mu_mkt + P.T @ omega_inv @ Q)
    return post_mu, post_cov


# ── Unified interface ───────────────────────────────────────────────────────
class PortfolioOptimizer:
    """
    Dispatch optimiser selection given a regime label and a method name.

    Annualises mu and cov from the most recent ``lookback`` daily returns
    before passing to solvers (mu × 252, cov × 252 for daily log-returns).
    """

    def __init__(self, tickers: list[str], lookback: int = 252) -> None:
        self.tickers = tickers
        self.lookback = lookback

    def optimize(
        self,
        returns: pd.DataFrame,
        regime: str,
        method: str = "regime_markowitz",
    ) -> dict[str, float]:
        """
        Compute portfolio weights for the given regime and method.

        Parameters
        ----------
        returns : daily log-return DataFrame (T × N)
        regime  : detected regime name ("crisis" / "bear" / "sideways" / "bull")
        method  : solver name (see module docstring for options)

        Returns
        -------
        dict mapping ticker → weight (weights sum to 1.0)
        """
        # Use only the most recent `lookback` days to estimate μ and Σ
        recent = returns.iloc[-self.lookback :]
        mu = recent.mean().values * 252    # annualised expected returns
        cov = recent.cov().values * 252    # annualised covariance matrix
        n = len(self.tickers)

        if method == "equal_weight":
            w = np.ones(n) / n
        elif method == "static_markowitz":
            w = markowitz(mu, cov)
        elif method == "regime_markowitz":
            w = regime_markowitz(mu, cov, regime, self.tickers)
        elif method == "cvar":
            # CVaR uses the raw return matrix (not annualised) for scenario set
            w = cvar_optimize(recent.values, alpha=0.05)
        elif method == "risk_parity":
            # Risk parity only needs Σ, not μ
            w = risk_parity(cov)
        else:
            w = np.ones(n) / n  # unknown method → equal weight

        return dict(zip(self.tickers, w))
