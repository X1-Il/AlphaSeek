"""
Agentic regime monitor — Claude API integration.

Watches for regime changes and generates natural-language
market commentary, risk narratives, and rebalancing guidance.

Usage
-----
    agent = RegimeAgent(api_key="sk-ant-...")
    text = agent.generate_commentary(regime, probs, trans, weights, delta_w, features)

If no API key is provided (or anthropic is not installed) the agent falls
back to a deterministic rule-based description so the pipeline never fails.
"""

from __future__ import annotations
import json
from datetime import datetime

try:
    import anthropic
except ImportError:
    # anthropic package is optional; rule-based fallback is used when absent
    anthropic = None  # type: ignore


class RegimeAgent:
    """
    Regime-aware commentary agent backed by the Claude API.

    Maintains a rolling history of regime observations so that the prompt
    can surface transition context (e.g. "just moved from bear → sideways").
    All calls are wrapped with a fallback so a missing or rate-limited API
    key never breaks the pipeline.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "claude-sonnet-4-6",  # latest Claude Sonnet
    ) -> None:
        self._model = model
        # Build Anthropic client only when both the library and a key are available
        self._client = anthropic.Anthropic(api_key=api_key) if anthropic and api_key else None
        # Track the most recent regime to detect transitions in the prompt
        self.previous_regime: str | None = None
        # Append-only log: {ts, regime, probs} — useful for auditing / replay
        self.history: list[dict] = []

    # ── prompt builder ──────────────────────────────────────────────────
    def _build_prompt(
        self,
        regime: str,
        probs: dict[str, float],
        trans: dict,
        weights: dict[str, float],
        delta_w: dict[str, float],
        features: dict[str, float],
    ) -> str:
        """
        Assemble the system + user prompt for Claude.

        Embeds the full quantitative context — regime, transition row,
        weights, weight delta, and feature snapshot — so the LLM can
        reason over numbers rather than vague qualitative descriptions.
        """
        return f"""You are a quantitative analyst interpreting AlphaSeek regime-detection output.

## Current regime: {regime}  (previous: {self.previous_regime or 'N/A'})
Regime change: {'YES' if regime != self.previous_regime else 'no'}

## Posterior probabilities
{json.dumps(probs, indent=2)}

## Transition row (from {regime})
{json.dumps(trans.get(regime, {}), indent=2)}

## Portfolio weights
{json.dumps(weights, indent=2)}

## Weight delta vs. last rebalance
{json.dumps(delta_w, indent=2)}

## Key feature snapshot
{json.dumps(features, indent=2)}

Provide:
1. **Regime Summary** (2-3 sentences)
2. **Risk Narrative** (2-3 sentences)
3. **Action** with conviction (Low / Medium / High)
4. **Watchlist**: 2-3 indicators to track for a potential transition.
Be concise and quantitative."""

    # ── commentary generation ───────────────────────────────────────────
    def generate_commentary(
        self,
        regime: str,
        probs: dict,
        trans: dict,
        weights: dict,
        delta_w: dict,
        features: dict,
    ) -> str:
        """
        Generate natural-language market commentary for the current regime.

        Tries the Claude API first; on any error (network, quota, invalid key)
        falls back to the deterministic rule-based summary so the caller
        always receives a usable string.

        Side effects
        ------------
        - Updates ``self.previous_regime`` after each call.
        - Appends a timestamped entry to ``self.history``.
        """
        prompt = self._build_prompt(regime, probs, trans, weights, delta_w, features)

        if self._client is not None:
            try:
                msg = self._client.messages.create(
                    model=self._model,
                    max_tokens=1024,
                    messages=[{"role": "user", "content": prompt}],
                )
                text = msg.content[0].text
            except Exception as exc:
                # Surface the API error inline so callers can log it,
                # but still return a useful commentary string
                text = self._fallback(regime, probs, weights) + f"\n[API error: {exc}]"
        else:
            # No client configured — use rule-based output
            text = self._fallback(regime, probs, weights)

        # Persist state for the next call's transition context
        self.previous_regime = regime
        self.history.append({"ts": datetime.now().isoformat(), "regime": regime, "probs": probs})
        return text

    # ── rule-based fallback ─────────────────────────────────────────────
    @staticmethod
    def _fallback(regime: str, probs: dict, weights: dict) -> str:
        """
        Deterministic commentary when the Claude API is unavailable.

        Conviction is derived from the maximum posterior probability:
          > 70% → High, > 50% → Medium, otherwise → Low.
        """
        desc = {
            "crisis":   "Markets in crisis — elevated vol, severe drawdowns. Defensive positioning critical.",
            "bear":     "Bear conditions — risk assets under pressure. Shift to safe havens.",
            "sideways": "Range-bound consolidation. Balanced allocation appropriate.",
            "bull":     "Bull regime — strong risk appetite. Lean into equities.",
        }
        # Top-3 holdings by weight for a quick allocation snapshot
        top3 = sorted(weights.items(), key=lambda x: x[1], reverse=True)[:3]
        top_str = ", ".join(f"{t} ({w:.1%})" for t, w in top3)
        conf = "High" if max(probs.values()) > 0.7 else "Medium" if max(probs.values()) > 0.5 else "Low"
        return (
            f"## Regime Summary\n{desc.get(regime, '—')}\n\n"
            f"## Top holdings\n{top_str}\n\n"
            f"## Conviction: {conf}\n\n"
            f"*(rule-based fallback — connect Claude API for enhanced output)*"
        )

    # ── helpers ─────────────────────────────────────────────────────────
    def regime_changed(self, new: str) -> bool:
        """Return True only after the first observation once a transition occurs."""
        return self.previous_regime is not None and new != self.previous_regime

    @staticmethod
    def alert_level(regime: str) -> str:
        """Map regime name to an operational alert severity string."""
        return {"crisis": "CRITICAL", "bear": "WARNING"}.get(regime, "INFO")
