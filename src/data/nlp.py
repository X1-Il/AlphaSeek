"""
FinBERT-based financial sentiment analysis.

Provides:
    - FinBERTSentiment          : wrapper around ProsusAI/finbert
    - create_synthetic_sentiment: regime-correlated fake sentiments for testing
"""

import numpy as np
import pandas as pd
from typing import List, Optional

try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import torch
    _HAS_TRANSFORMERS = True
except ImportError:
    _HAS_TRANSFORMERS = False


class FinBERTSentiment:
    """Batch financial-text sentiment scorer (positive / negative / neutral)."""

    MODEL_NAME = "ProsusAI/finbert"

    def __init__(self) -> None:
        self._tokenizer = None
        self._model = None

    # ── lazy-load ───────────────────────────────────────────────────────
    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        if not _HAS_TRANSFORMERS:
            raise ImportError("pip install transformers torch")
        self._tokenizer = AutoTokenizer.from_pretrained(self.MODEL_NAME)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.MODEL_NAME)
        self._model.eval()

    # ── core API ────────────────────────────────────────────────────────
    def analyze(self, texts: List[str], batch_size: int = 16) -> list[dict]:
        """Return [{positive, negative, neutral, compound}, …]."""
        self._ensure_loaded()
        results: list[dict] = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = self._tokenizer(
                batch, return_tensors="pt",
                padding=True, truncation=True, max_length=512,
            )
            with torch.no_grad():
                probs = torch.softmax(self._model(**enc).logits, dim=-1)
            for p in probs:
                pos, neg, neu = p.tolist()
                results.append({
                    "positive": pos,
                    "negative": neg,
                    "neutral": neu,
                    "compound": pos - neg,
                })
        return results

    def aggregate_daily(
        self,
        texts: List[str],
        timestamps: Optional[List[pd.Timestamp]] = None,
    ) -> pd.DataFrame:
        """Average sentiment per calendar day."""
        df = pd.DataFrame(self.analyze(texts))
        if timestamps is not None:
            df["date"] = timestamps
            agg = df.groupby("date").agg(
                sentiment_mean=("compound", "mean"),
                sentiment_std=("compound", "std"),
                news_count=("compound", "count"),
                positive_ratio=("positive", "mean"),
                negative_ratio=("negative", "mean"),
            )
            return agg
        return pd.DataFrame([{
            "sentiment_mean": df["compound"].mean(),
            "sentiment_std": df["compound"].std(),
            "news_count": len(df),
            "positive_ratio": df["positive"].mean(),
            "negative_ratio": df["negative"].mean(),
        }])


# ── synthetic fallback ──────────────────────────────────────────────────────
def create_synthetic_sentiment(
    dates: pd.DatetimeIndex,
    regime_series: pd.Series,
    seed: int = 42,
) -> pd.DataFrame:
    """Regime-correlated synthetic sentiment for testing without FinBERT."""
    rng = np.random.default_rng(seed)
    params = {
        "bull":     (0.30, 0.15),
        "sideways": (0.00, 0.20),
        "bear":    (-0.25, 0.20),
        "crisis":  (-0.50, 0.25),
    }
    aligned = regime_series.reindex(dates, method="ffill").fillna("sideways")
    n = len(dates)

    mean = np.array([rng.normal(*params.get(r, (0, 0.2))) for r in aligned])
    return pd.DataFrame({
        "sentiment_mean": mean,
        "sentiment_std": np.abs(rng.normal(0.15, 0.05, n)),
        "news_count": np.maximum(1, rng.normal(50, 20, n).astype(int)),
        "positive_ratio": np.clip(0.5 + mean * 0.5, 0, 1),
        "negative_ratio": np.clip(0.5 - mean * 0.5, 0, 1),
    }, index=dates)
