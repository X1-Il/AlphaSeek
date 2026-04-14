"""
Hidden Markov Model regime detector.

Wraps hmmlearn.GaussianHMM with automatic regime labelling,
transition-matrix extraction, and per-regime statistics.

The HMM is the primary detector in AlphaSeek because it explicitly models
the temporal (Markovian) structure of regime persistence — e.g. bull markets
tend to remain bull markets. This gives it an edge over GMM (no memory) and
Spectral Clustering (no probabilistic output).
"""

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

# Semantic labels ordered from most defensive (index 0) to most offensive.
# After fitting, numeric HMM states are re-mapped to these names by sorting
# states on their average mean_return (ascending), ensuring consistent
# labelling across different random seeds and data windows.
_LABELS_MAP = {
    2: ["risk_off", "risk_on"],
    3: ["bear", "sideways", "bull"],
    4: ["crisis", "bear", "sideways", "bull"],
}


class HMMRegimeDetector:
    """
    Four-state Gaussian HMM for market-regime identification.

    Architecture
    ------------
    - Observation model : full-covariance Gaussian emission per state
    - State transitions : learnt Markov transition matrix (A[i,j] = P(t+1=j|t=i))
    - Decoding          : Viterbi for MAP state sequence, forward-backward for
                          posterior probabilities
    - Label assignment  : numeric states → semantic names by ascending mean return

    Parameters
    ----------
    n_regimes : int
        Number of hidden states (4 = crisis / bear / sideways / bull).
    covariance_type : str
        Emission covariance structure; "full" captures cross-feature correlations.
    n_iter : int
        Maximum Baum-Welch EM iterations.
    random_state : int
        Seed for reproducibility.
    """

    def __init__(
        self,
        n_regimes: int = 4,
        covariance_type: str = "full",
        n_iter: int = 200,
        random_state: int = 42,
    ) -> None:
        self.n_regimes = n_regimes
        self._hmm = GaussianHMM(
            n_components=n_regimes,
            covariance_type=covariance_type,
            n_iter=n_iter,
            random_state=random_state,
            tol=1e-4,              # stop EM when log-likelihood improves < tol
        )
        self._scaler = StandardScaler()
        # Populated by _assign_labels; maps raw int state → regime name
        self._label_map: dict[int, str] = {}

    # ── fit / predict ───────────────────────────────────────────────────
    def fit(self, features: pd.DataFrame) -> "HMMRegimeDetector":
        """Fit scaler + HMM via Baum-Welch EM, then assign semantic labels."""
        X = self._scaler.fit_transform(features.values)
        self._hmm.fit(X)
        # Re-label AFTER fitting so _label_map reflects the converged model
        self._assign_labels(features)
        return self

    def predict(self, features: pd.DataFrame) -> pd.Series:
        """
        Return the most likely state sequence (Viterbi / argmax posterior).

        hmmlearn.predict() uses the Viterbi algorithm for globally optimal
        MAP decoding rather than greedy per-step argmax.
        """
        raw = self._hmm.predict(self._scaler.transform(features.values))
        return pd.Series(
            [self._label_map[r] for r in raw],
            index=features.index,
            name="regime",
        )

    def predict_proba(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        Return forward-backward posterior probabilities for each state.

        Columns are labelled with semantic regime names.
        """
        probs = self._hmm.predict_proba(self._scaler.transform(features.values))
        cols = [self._label_map[i] for i in range(self.n_regimes)]
        return pd.DataFrame(probs, index=features.index, columns=cols)

    def decode(self, features: pd.DataFrame) -> tuple[float, pd.Series]:
        """
        Viterbi decoding returning (log-likelihood, state sequence).

        Use this instead of predict() when you need the sequence log-
        probability (e.g. to compare model fits across data windows).
        """
        logprob, states = self._hmm.decode(self._scaler.transform(features.values))
        labels = pd.Series(
            [self._label_map[s] for s in states],
            index=features.index,
            name="regime",
        )
        return logprob, labels

    # ── analysis helpers ────────────────────────────────────────────────
    def get_transition_matrix(self) -> pd.DataFrame:
        """
        Return the learnt Markov transition matrix as a labelled DataFrame.

        Entry [i, j] = P(regime_t+1 = j | regime_t = i).
        High diagonal values indicate regime persistence (as expected in markets).
        """
        names = [self._label_map[i] for i in range(self.n_regimes)]
        return pd.DataFrame(self._hmm.transmat_, index=names, columns=names)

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

    # ── internals ───────────────────────────────────────────────────────
    def _assign_labels(self, features: pd.DataFrame) -> None:
        """
        Map numeric HMM states to semantic regime names by ascending mean return.

        Why sort by mean_return?  The HMM numeric state IDs (0, 1, 2, 3) are
        arbitrary (depend on random init).  Sorting by average cross-sectional
        return gives a data-driven, consistent mapping that holds across any
        training window: state with lowest return → 'crisis', highest → 'bull'.
        """
        X = self._scaler.transform(features.values)
        raw = self._hmm.predict(X)
        ret = features["mean_return"].values if "mean_return" in features else features.iloc[:, 0].values

        # Average return per numeric state
        avg_ret = {k: ret[raw == k].mean() for k in range(self.n_regimes)}
        # Sort state IDs from lowest to highest average return
        ordered = sorted(avg_ret, key=avg_ret.get)
        labels = _LABELS_MAP.get(self.n_regimes, [f"regime_{i}" for i in range(self.n_regimes)])
        # Build the final int → name map
        self._label_map = {state: labels[i] for i, state in enumerate(ordered)}
