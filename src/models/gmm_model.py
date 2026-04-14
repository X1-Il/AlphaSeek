"""
Gaussian Mixture Model regime detector.

Unlike HMM, GMM treats each observation independently — no sequential
(Markovian) structure.  Serves as a baseline to quantify the value of
temporal dependence captured by HMM.
"""

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

# Semantic regime names ordered from most defensive to most offensive.
# The numeric GMM components are re-mapped to these labels by ascending
# mean return after fitting (see _assign_labels).
_LABELS = {
    2: ["risk_off", "risk_on"],
    3: ["bear", "sideways", "bull"],
    4: ["crisis", "bear", "sideways", "bull"],
}


class GMMRegimeDetector:
    """
    Gaussian Mixture Model for market-regime identification.

    Fits a full-covariance GMM to standardised feature observations and
    maps each numeric component to a semantic regime label (crisis / bear /
    sideways / bull) by sorting components on their mean ``mean_return``.

    Because GMM ignores the time-ordering of observations it acts as a
    static clustering baseline.  Compare its Sharpe ratio to HMM-Markowitz
    to assess how much the sequential Markov structure helps.

    Parameters
    ----------
    n_regimes : int
        Number of mixture components (= number of regimes).
    covariance_type : str
        GMM covariance structure passed to sklearn ("full" recommended).
    n_init : int
        Number of EM initialisations; highest log-likelihood is kept.
    random_state : int
        Seed for reproducibility.
    """

    def __init__(
        self,
        n_regimes: int = 4,
        covariance_type: str = "full",
        n_init: int = 10,
        random_state: int = 42,
    ) -> None:
        self.n_regimes = n_regimes
        self._gmm = GaussianMixture(
            n_components=n_regimes,
            covariance_type=covariance_type,
            n_init=n_init,          # multiple restarts to avoid local optima
            random_state=random_state,
            max_iter=300,
        )
        self._scaler = StandardScaler()
        # Populated by _assign_labels; maps raw int state → regime name
        self._label_map: dict[int, str] = {}

    def fit(self, features: pd.DataFrame) -> "GMMRegimeDetector":
        """Fit scaler + GMM, then assign semantic labels. Returns self."""
        X = self._scaler.fit_transform(features.values)
        self._gmm.fit(X)
        # Label components AFTER fitting so the map is always consistent
        self._assign_labels(features)
        return self

    def predict(self, features: pd.DataFrame) -> pd.Series:
        """Return a Series of regime names aligned to features.index."""
        raw = self._gmm.predict(self._scaler.transform(features.values))
        return pd.Series(
            [self._label_map[r] for r in raw],
            index=features.index,
            name="regime",
        )

    def predict_proba(self, features: pd.DataFrame) -> pd.DataFrame:
        """Return a DataFrame of soft membership probabilities per regime."""
        probs = self._gmm.predict_proba(self._scaler.transform(features.values))
        cols = [self._label_map[i] for i in range(self.n_regimes)]
        return pd.DataFrame(probs, index=features.index, columns=cols)

    def get_regime_statistics(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        Per-regime summary statistics.

        Returns a DataFrame indexed by regime name with columns:
        n_obs, pct_time, mean_return, mean_vol.
        """
        regimes = self.predict(features)
        rows = []
        for name in sorted(regimes.unique()):
            mask = regimes == name
            sub = features[mask]
            rows.append({
                "regime": name,
                "n_obs": int(mask.sum()),
                "pct_time": mask.mean() * 100,
                "mean_return": sub["mean_return"].mean() if "mean_return" in sub else np.nan,
                "mean_vol": sub["mean_vol_21d"].mean() if "mean_vol_21d" in sub else np.nan,
            })
        return pd.DataFrame(rows).set_index("regime")

    def _assign_labels(self, features: pd.DataFrame) -> None:
        """
        Map raw GMM component indices to semantic regime names.

        Strategy: sort components by their average ``mean_return`` in
        ascending order, then assign the _LABELS list left-to-right
        (crisis=lowest return … bull=highest return).
        """
        raw = self._gmm.predict(self._scaler.transform(features.values))
        # Use mean_return as the sorting key; fall back to the first feature
        ret = features["mean_return"].values if "mean_return" in features else features.iloc[:, 0].values
        avg = {k: ret[raw == k].mean() for k in range(self.n_regimes)}
        ordered = sorted(avg, key=avg.get)  # ascending: lowest return first
        labels = _LABELS.get(self.n_regimes, [f"regime_{i}" for i in range(self.n_regimes)])
        self._label_map = {s: labels[i] for i, s in enumerate(ordered)}
