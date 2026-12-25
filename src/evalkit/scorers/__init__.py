"""Scorer interfaces, built-in implementations, and registry."""

from __future__ import annotations

from evalkit.models.suite import ScorerConfig
from evalkit.scorers.base import Scorer
from evalkit.scorers.exact_match import ExactMatchScorer
from evalkit.scorers.regex import RegexScorer

_SCORER_REGISTRY: dict[str, type[Scorer]] = {
    ExactMatchScorer.name: ExactMatchScorer,
    RegexScorer.name: RegexScorer,
}


def get_scorer(config: ScorerConfig) -> Scorer:
    """Instantiate a scorer for the given ScorerConfig."""
    scorer_cls = _SCORER_REGISTRY.get(config.type)
    if scorer_cls is None:
        raise ValueError(f"Unknown scorer type: {config.type!r}")
    if scorer_cls is ExactMatchScorer:
        return ExactMatchScorer(config)
    if scorer_cls is RegexScorer:
        return RegexScorer(config)
    raise ValueError(f"Unsupported scorer class: {scorer_cls!r}")


__all__ = ["ExactMatchScorer", "RegexScorer", "Scorer", "get_scorer"]
