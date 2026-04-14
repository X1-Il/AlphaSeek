"""
Spectral Clustering regime detector.

Builds an RBF affinity graph over the feature space and partitions
observations into regimes via the normalised graph Laplacian.
Out-of-sample assignment uses nearest-centroid in the scaled space.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import SpectralClustering
from sklearn.preprocessing import StandardScaler

# Semantic regime names ordered from most defensive to most offensive.
# Components are re-mapped to these labels by ascending mean return
# after fitting (see _assign_labels).
_LABELS = {
    2: ["risk_off", "risk_on"],
    3: ["bear", "sideways", "bull"],
    4: ["crisis", "bear", "sideways", "bull"],
}


class SpectralRegimeDetector:
    """
    Spectral Clustering regime detector.

    Workflow
    --------
    fit()    : StandardScale features → build RBF affinity graph →
               partition via normalised Laplacian → store cluster centroids.
    predict(): For out-of-sample points, assign to the nearest centroid
               (Euclidean) in the scaled feature space.

    Spectral methods capture non-convex cluster shapes that GMM/HMM may
    miss (e.g. curved manifolds in the feature space).  The trade-off is
    no probabilistic output and no Markov structure.

    Parameters
    ----------
    n_regimes : int
        Number of partitions (= regimes).
    gamma : float
        RBF kernel bandwidth parameter: affinity = exp(-gamma * ||x-y||²).
        Smaller gamma → wider affinity, more connected graph.
    random_state : int
        Seed for the k-means step inside spectral clustering.
    """

    def __init__(
        self,
        n_regimes: int = 4,
        gamma: float = 1.0,
        random_state: int = 42,
    ) -> None:
        self.n_regimes = n_regimes
        self._gamma = gamma
        self._rng = random_state
        self._scaler = StandardScaler()
        # Cluster centroids in scaled space; used for nearest-centroid predict
        self._centroids: np.ndarray | None = None
        # Maps raw int cluster id → semantic regime name
        self._label_map: dict[int, str] = {}

    def fit(self, features: pd.DataFrame) -> "SpectralRegimeDetector":
        """
        Fit scaler + spectral clustering, store centroids, assign labels.
        Returns self for method chaining.
        """
        X = self._scaler.fit_transform(features.values)
        sc = SpectralClustering(
            n_clusters=self.n_regimes,
            affinity="rbf",        # Gaussian kernel affinity matrix
            gamma=self._gamma,
            random_state=self._rng,
            n_init=10,             # multiple k-means restarts inside spectral
        )
        raw = sc.fit_predict(X)

        # Pre-compute per-cluster centroids in scaled space.
        # predict() uses these for nearest-neighbour assignment on new points
        # (SpectralClustering has no built-in transform / predict method).
        self._centroids = np.array(
            [X[raw == k].mean(axis=0) for k in range(self.n_regimes)]
        )
        self._assign_labels(features, raw)
        return self

    def predict(self, features: pd.DataFrame) -> pd.Series:
        """
        Assign each row to the nearest centroid in scaled feature space.

        Shape: (N, D) → argmin over centroids → regime label per row.
        Broadcasting trick: X[:, None, :] - centroids[None, :, :] gives
        an (N, K, D) difference tensor; norm over D gives (N, K) distances.
        """
        X = self._scaler.transform(features.values)
        # (N, K) pairwise Euclidean distances between points and centroids
        dists = np.linalg.norm(X[:, None, :] - self._centroids[None, :, :], axis=2)
        raw = dists.argmin(axis=1)  # nearest centroid index per observation
        return pd.Series(
            [self._label_map[r] for r in raw],
            index=features.index,
            name="regime",
        )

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

    def _assign_labels(self, features: pd.DataFrame, raw: np.ndarray) -> None:
        """
        Map raw cluster indices to semantic regime names.

        Sorts clusters by average ``mean_return`` in ascending order, then
        maps crisis (lowest) … bull (highest) left-to-right from _LABELS.
        """
        ret = features["mean_return"].values if "mean_return" in features else features.iloc[:, 0].values
        avg = {k: ret[raw == k].mean() for k in range(self.n_regimes)}
        ordered = sorted(avg, key=avg.get)  # ascending: crisis first
        labels = _LABELS.get(self.n_regimes, [f"regime_{i}" for i in range(self.n_regimes)])
        self._label_map = {s: labels[i] for i, s in enumerate(ordered)}
