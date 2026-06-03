"""Estimator-noise sweep for claim C2 — the phase transition (theorem's falsifiable core).

The theorem predicts adaptive smoothing beats uniform iff ``Var(eps) > delta_N`` (data
heterogeneity exceeds estimator MSE). To test this on a real LLM we treat the score-gap
``eps_hat`` as the controlled reference signal and inject Gaussian noise of known scale
``sigma_est`` to manufacture progressively worse estimators:

    eps_hat_noisy = clip(eps_hat + N(0, sigma_est), [EPS_MIN, EPS_MAX])
    delta_N(sigma) = mean((eps_hat_noisy - eps_hat)^2)   # realised estimator MSE

As ``sigma_est`` grows, ``delta_N`` grows ~ ``sigma_est^2``; the predicted crossover where
adaptive stops winning is ``sigma_est* ~= sqrt(Var(eps_hat))``. The driver trains an
``adaptive`` run per sigma level and the Brier eval checks the advantage flips sign near
the predicted boundary (mirrors synthetic P1 on a real model).

Pure numpy; no Tinker.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EPS_MIN = 1e-3
EPS_MAX = 0.49  # bounded away from 1/2 (theorem A2), matches eps_hat.py


def noisy_eps_hat(
    eps_hat: list[float] | np.ndarray, sigma_est: float, seed: int = 0
) -> np.ndarray:
    """eps_hat corrupted by N(0, sigma_est), clipped to [EPS_MIN, EPS_MAX]."""
    eps = np.asarray(eps_hat, dtype=float)
    rng = np.random.default_rng(seed)
    return np.clip(eps + rng.normal(0.0, sigma_est, size=eps.size), EPS_MIN, EPS_MAX)


def delta_n(eps_hat: list[float] | np.ndarray, eps_hat_noisy: list[float] | np.ndarray) -> float:
    """Realised estimator MSE between the reference eps_hat and its noised version."""
    a = np.asarray(eps_hat, dtype=float)
    b = np.asarray(eps_hat_noisy, dtype=float)
    return float(np.mean((b - a) ** 2))


def predicted_transition_sigma(eps_hat: list[float] | np.ndarray) -> float:
    """sigma_est at which delta_N (~sigma^2) crosses Var(eps_hat): sqrt(Var)."""
    return float(np.sqrt(np.var(np.asarray(eps_hat, dtype=float))))


@dataclass(frozen=True)
class SigmaPoint:
    sigma_est: float
    delta_n: float
    var_eps_hat: float
    adaptive_should_win: bool  # theorem prediction: Var(eps_hat) > delta_N


def sigma_grid(
    eps_hat: list[float] | np.ndarray,
    sigmas: list[float],
    seed: int = 0,
) -> list[SigmaPoint]:
    """Per-sigma realised delta_N + the theorem's win/lose prediction.

    Use the returned ``eps_hat_noisy`` (via :func:`noisy_eps_hat`) to train each adaptive
    run; this grid is the *predicted* phase boundary the empirical Brier gap is checked against.
    """
    var = float(np.var(np.asarray(eps_hat, dtype=float)))
    points: list[SigmaPoint] = []
    for s in sigmas:
        dn = delta_n(eps_hat, noisy_eps_hat(eps_hat, s, seed=seed))
        points.append(SigmaPoint(sigma_est=s, delta_n=dn, var_eps_hat=var, adaptive_should_win=var > dn))
    return points
