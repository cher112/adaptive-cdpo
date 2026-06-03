"""Per-comparison Bayes-error proxy eps_hat from UltraFeedback GPT-4 score gaps.

PROXY (honestly labeled as such, per an external review Q3): under a Bradley-Terry view of the
judge, P(chosen truly preferred) = sigmoid(delta_score / tau), so the per-pair
Bayes error is eps_i = 1 - p_i = sigmoid(-delta_score_i / tau). A small chosen-vs-
rejected score gap => eps near 1/2 (ambiguous), a large gap => eps near 0 (clean).
tau is a temperature (calibration knob); the calibration-aware estimator (Year-1
main line) replaces this proxy later.

This module only PREPARES the eps_hat column + dataset-mean eps_bar; the training
loop (train_cdpo) consumes them. Score columns are auto-detected because the exact
UltraFeedback variant's column names vary.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import datasets

from cdpo_dataset import EPS_COLUMN, attach_eps_hat

logger = logging.getLogger(__name__)

EPS_MIN = 1e-3
EPS_MAX = 0.49  # bounded away from 1/2 (theorem A2)

# Candidate (chosen, rejected) numeric-score column-name pairs, most-specific first.
_SCORE_COLUMN_CANDIDATES: list[tuple[str, str]] = [
    ("chosen_rating", "rejected_rating"),
    ("chosen-rating", "rejected-rating"),
    ("chosen_avg_rating", "rejected_avg_rating"),
    ("chosen_score", "rejected_score"),
    ("chosen_overall_score", "rejected_overall_score"),
    ("score_chosen", "score_rejected"),
]


@dataclass(frozen=True)
class EpsHatResult:
    dataset: "datasets.Dataset"   # original rows + an EPS_COLUMN column
    eps_bar: float                # dataset-mean eps_hat (uniform-cDPO alpha)
    tau: float
    chosen_col: str | None
    rejected_col: str | None
    source: str                   # "score_gap" or the fallback used


def detect_score_columns(dataset: "datasets.Dataset") -> tuple[str, str] | None:
    """Return (chosen_col, rejected_col) of numeric score columns, or None."""
    cols = set(dataset.column_names)
    for c, r in _SCORE_COLUMN_CANDIDATES:
        if c in cols and r in cols:
            return c, r
    return None


def score_gap_to_eps(delta_score: float, tau: float) -> float:
    """eps = sigmoid(-delta/tau), clipped to [EPS_MIN, EPS_MAX]. delta = chosen - rejected."""
    eps = 1.0 / (1.0 + math.exp(min(50.0, max(-50.0, delta_score / tau))))
    return min(EPS_MAX, max(EPS_MIN, eps))


def build_eps_hat(
    dataset: "datasets.Dataset",
    tau: float = 1.0,
    fallback_eps: float = 0.1,
) -> EpsHatResult:
    """Attach an eps_hat column derived from score gaps (or a constant fallback).

    Args:
        dataset: an UltraFeedback-style comparison dataset.
        tau: BT temperature for the score-gap -> eps map.
        fallback_eps: constant eps used if no score columns are found (smoke-safe;
            makes adaptive == uniform, which the run will flag as degenerate).
    """
    pair = detect_score_columns(dataset)
    if pair is None:
        logger.warning(
            "No score columns found in %s; falling back to constant eps=%.3f. "
            "Adaptive will equal uniform — only valid for a pipeline smoke.",
            dataset.column_names, fallback_eps,
        )
        eps = [fallback_eps] * len(dataset)
        ds = attach_eps_hat(dataset, eps)
        return EpsHatResult(ds, fallback_eps, tau, None, None, "constant_fallback")

    chosen_col, rejected_col = pair
    chosen = dataset[chosen_col]
    rejected = dataset[rejected_col]
    eps = [score_gap_to_eps(float(c) - float(r), tau) for c, r in zip(chosen, rejected)]
    eps_bar = sum(eps) / len(eps) if eps else fallback_eps
    ds = attach_eps_hat(dataset, eps)
    logger.info(
        "eps_hat from score gap (%s - %s), tau=%.2f: eps_bar=%.4f, min=%.4f, max=%.4f",
        chosen_col, rejected_col, tau, eps_bar, min(eps), max(eps),
    )
    return EpsHatResult(ds, eps_bar, tau, chosen_col, rejected_col, "score_gap")


def summarize_eps(eps: list[float]) -> dict[str, float]:
    """Mean and (population) variance of an eps_hat list — Var drives the phase transition."""
    n = len(eps)
    if n == 0:
        return {"mean": 0.0, "var": 0.0, "n": 0}
    mean = sum(eps) / n
    var = sum((e - mean) ** 2 for e in eps) / n
    return {"mean": mean, "var": var, "min": min(eps), "max": max(eps), "n": n}
