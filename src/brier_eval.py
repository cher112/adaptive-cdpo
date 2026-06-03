"""Held-out Brier preference risk — the cheap (forward-only) C1/C2/C3 theory core.

For a trained model, the implied preference probability on a held-out pair is
``q_i = sigmoid(beta * (s_chosen_i - s_rejected_i))`` where ``s = logpi_theta - logpi_ref``
is the DPO implicit reward. The Brier preference risk against a target ``t_i`` is
``L = mean((q_i - t_i)^2)``.

Targets:
- ``soft``  : ``t_i = 1 - eps_hat_i`` (score-gap-implied preference strength) — the
  real-data analog of the theorem's true ``p_i``. This is what we report on UltraFeedback.
- ``label`` : ``t_i = 1`` (chosen is the dataset's preferred side) — a hard-label check.
- ``true``  : only available in synthetic checks where the true ``p_i`` is known.

Theorem tie-in (verified in the test below, mirroring synthetic P1): with target = true
``p_i = 1 - eps_i``, uniform smoothing gives ``q = 1 - eps_bar`` and adaptive gives
``q = 1 - eps_hat``, so ``L(uniform) - L(adaptive) = Var(eps) - delta_N`` exactly, where
``delta_N = mean((eps_hat - eps)^2)``. This module computes the left side; the matrix
measures whether the real trained models reproduce it.

This file is pure numpy (no Tinker): the per-pair log-ratios are produced by the driver's
forward passes and handed in here. Fully unit-tested offline.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def preference_prob(
    chosen_logratio: Sequence[float],
    rejected_logratio: Sequence[float],
    beta: float,
) -> np.ndarray:
    """q_i = sigmoid(beta * (chosen_logratio_i - rejected_logratio_i)).

    ``*_logratio`` are per-pair ``logpi_theta - logpi_ref`` for the chosen / rejected
    completion (already token-summed). Returns probabilities the model prefers chosen.
    """
    c = np.asarray(chosen_logratio, dtype=float)
    r = np.asarray(rejected_logratio, dtype=float)
    return _sigmoid(beta * (c - r))


def brier_risk(q: Sequence[float], target: Sequence[float]) -> float:
    """Mean squared error between predicted prefs ``q`` and target ``t``."""
    q = np.asarray(q, dtype=float)
    t = np.asarray(target, dtype=float)
    return float(np.mean((q - t) ** 2))


def summarize_brier(
    q: Sequence[float],
    eps_hat: Sequence[float],
    true_p: Sequence[float] | None = None,
) -> dict[str, float]:
    """Brier risk against the soft target (1 - eps_hat) and the hard label (1)."""
    q = np.asarray(q, dtype=float)
    eps_hat = np.asarray(eps_hat, dtype=float)
    out = {
        "n": int(q.size),
        "mean_q": float(q.mean()),
        "brier_vs_soft": brier_risk(q, 1.0 - eps_hat),
        "brier_vs_label": brier_risk(q, np.ones_like(q)),
        "var_eps_hat": float(eps_hat.var()),
    }
    if true_p is not None:
        out["brier_vs_true"] = brier_risk(q, true_p)
    return out


def theorem_gap(
    q_uniform: Sequence[float],
    q_adaptive: Sequence[float],
    target: Sequence[float],
) -> dict[str, float]:
    """L(uniform) - L(adaptive) against a shared target.

    On synthetic data with target = true p this equals Var(eps) - delta_N (theorem).
    On real data with target = 1 - eps_hat it is the empirical adaptive advantage.
    """
    l_uniform = brier_risk(q_uniform, target)
    l_adaptive = brier_risk(q_adaptive, target)
    return {
        "L_uniform": l_uniform,
        "L_adaptive": l_adaptive,
        "gap": l_uniform - l_adaptive,
    }
