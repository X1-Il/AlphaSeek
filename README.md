# AlphaSeek — Market Regime Intelligence

> Detecting latent market regimes via unsupervised learning and adapting
> portfolio allocation conditionally.

---

## Overview

**AlphaSeek** conditions portfolio optimisation on the detected market regime:

1. **Detect** the regime with HMM, GMM, or Spectral Clustering
2. **Engineer** 13 features (vol, momentum, Sharpe, Hurst, skew/kurtosis, VIX, yield)
3. **Optimise** via 5 methods (Markowitz, CVaR, Risk Parity, Black-Litterman, Equal Weight)
4. **Monitor** with an agentic Claude API loop for real-time commentary
5. **Backtest** walk-forward with rolling retraining — zero look-ahead bias

---

## Results (Walk-Forward 2009–2023)

| Strategy | Ann. Return | Ann. Vol | Sharpe | Sortino | Max DD |
|---|---|---|---|---|---|
| **GMM-Markowitz** | **+2.75%** | 11.33% | **+0.242** | +0.368 | -33.62% |
| **CVaR Opt** | +1.88% | **8.52%** | +0.221 | +0.333 | **-24.03%** |
| Spectral-Markowitz | +2.00% | 11.11% | +0.180 | +0.271 | -39.01% |
| HMM-Markowitz | +1.85% | 11.03% | +0.168 | +0.248 | -35.35% |
| Static Markowitz | +1.21% | 13.35% | +0.091 | +0.133 | -39.72% |
| Risk Parity | -1.70% | 9.24% | -0.184 | -0.272 | -51.94% |
| Equal Weight | -5.99% | 13.51% | -0.444 | -0.661 | -77.85% |

All regime-conditional strategies beat naïve allocation.  CVaR cuts max drawdown by **69%** versus equal weight.

---

## Project Structure

```
AlphaSeek/
├── src/
│   ├── data/
│   │   ├── fetcher.py        # Yahoo Finance
│   │   ├── synthetic.py      # Calibrated synthetic data generator
│   │   └── nlp.py            # FinBERT sentiment pipeline
│   ├── models/
│   │   ├── hmm_model.py      # Hidden Markov Model (4-state)
│   │   ├── gmm_model.py      # Gaussian Mixture Model
│   │   └── spectral.py       # Spectral Clustering (RBF kernel)
│   ├── portfolio/
│   │   └── optimizer.py      # Markowitz, CVaR, Risk Parity, Black-Litterman
│   ├── agent/
│   │   └── regime_agent.py   # Claude API agentic monitor
│   └── backtest/
│       └── engine.py         # Walk-forward backtesting engine
├── research/
│   ├── paper.tex             # LaTeX source (9 pages)
│   └── paper.pdf             # Compiled with real results
├── figures/                  # 6 auto-generated charts
├── run_pipeline.py           # One-command full pipeline
├── results.json              # Structured output
└── requirements.txt
```

---

## Quick Start

```bash
git clone https://github.com/x1-il/AlphaSeek
cd AlphaSeek
pip install -r requirements.txt

# Run with synthetic data (always works)
python run_pipeline.py

# Run with live Yahoo Finance data
python run_pipeline.py --live
```

---

## Feature Space (13 dimensions)

| # | Feature | Window | Description |
|---|---|---|---|
| 1 | `mean_return` | 1d | Cross-sectional mean log-return |
| 2 | `mean_vol_21d` | 21d | Average rolling volatility |
| 3 | `vol_dispersion` | 21d | Cross-sectional vol std |
| 4 | `mean_sharpe_63d` | 63d | Average rolling Sharpe |
| 5 | `mean_momentum_63d` | 63d | Cumulative return |
| 6 | `corr_dispersion` | 63d | Pairwise correlation std |
| 7 | `realized_skew` | 63d | Rolling skewness |
| 8 | `realized_kurt` | 63d | Rolling kurtosis |
| 9 | `hurst_exponent` | 126d | R/S Hurst estimate |
| 10 | `vix_level` | — | CBOE VIX |
| 11 | `vix_change_5d` | 5d | VIX 5d % change |
| 12 | `yield_10y` | — | 10Y Treasury yield |
| 13 | `yield_change_21d` | 21d | 21d yield change |

---

## Author

**Ibrahim Laklaa** — Quantitative Developer
[ibrahimlaklaa@outlook.fr](mailto:ibrahimlaklaa@outlook.fr) · [laklaa.com](https://laklaa.com)
