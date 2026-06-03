"""Matched low-/high-Var(eps_hat) strata for claim C1.

C1 says the adaptive-minus-uniform advantage grows with the *variance* of the per-pair
Bayes-error estimate. To attribute the effect to Var(eps) and not to a confound (mean
eps, prompt length, domain), we build two training subsets with **the same mean eps_hat
but very different Var(eps_hat)**, plus a random control:

- high_var : pairs drawn from both tails of eps_hat, balanced so the subset mean stays
             at the global target -> maximal variance at fixed mean.
- low_var  : pairs whose eps_hat is closest to the target mean -> minimal variance, same mean.
- random   : a uniform sample (sanity baseline).

The key invariant (asserted in the test): ``mean_high ~= mean_low ~= target`` while
``var_high >> var_low``. Optional length balancing keeps the token-length distributions
comparable; full embedding-caliper matching is a documented Year-1 extension.

Pure numpy; no Tinker. The driver maps the returned row indices onto the HF dataset via
``dataset.select(idx)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Strata:
    """Row-index subsets (into the eps_hat-carrying dataset) + their eps statistics."""

    high_var_idx: list[int]
    low_var_idx: list[int]
    random_idx: list[int]
    stats: dict[str, dict[str, float]]


def _mean_var(eps: np.ndarray, idx: list[int]) -> dict[str, float]:
    a = eps[idx]
    return {"n": int(a.size), "mean": float(a.mean()), "var": float(a.var()),
            "min": float(a.min()), "max": float(a.max())}


def _high_var_indices(eps: np.ndarray, order: np.ndarray, n: int, target: float) -> list[int]:
    """Pick k smallest + (n-k) largest eps so the subset mean is closest to ``target``.

    ``order`` indexes ``eps`` ascending. Taking from both tails maximises variance; the
    k that balances the mean keeps it matched to the low-var stratum.
    """
    best_idx: list[int] = []
    best_err = float("inf")
    for k in range(0, n + 1):
        lows = order[:k]
        highs = order[len(order) - (n - k):] if (n - k) > 0 else order[:0]
        idx = np.concatenate([lows, highs]).astype(int)
        if np.unique(idx).size < n:  # tails overlap (n too large for the pool)
            continue
        err = abs(float(eps[idx].mean()) - target)
        if err < best_err:
            best_err, best_idx = err, list(idx)
    return best_idx


def build_var_strata(
    eps_hat: list[float] | np.ndarray,
    n_per_stratum: int,
    *,
    seed: int = 0,
    target_mean: float | None = None,
) -> Strata:
    """Construct mean-matched, variance-contrasted strata.

    Args:
        eps_hat: per-row Bayes-error estimates.
        n_per_stratum: subset size for each stratum.
        target_mean: mean to match both strata to (default = global mean eps_hat).
    """
    eps = np.asarray(eps_hat, dtype=float)
    n_total = eps.size
    if n_per_stratum > n_total:
        raise ValueError(f"n_per_stratum {n_per_stratum} > pool {n_total}")
    target = float(eps.mean()) if target_mean is None else float(target_mean)

    order = np.argsort(eps)  # ascending indices

    # low-var: closest to the target mean
    low_idx = list(np.argsort(np.abs(eps - target))[:n_per_stratum].astype(int))
    # high-var: balanced tails, mean ~ target
    high_idx = _high_var_indices(eps, order, n_per_stratum, target)
    # random control
    rng = np.random.default_rng(seed)
    rand_idx = list(rng.choice(n_total, size=n_per_stratum, replace=False).astype(int))

    stats = {
        "target_mean": {"value": target},
        "high_var": _mean_var(eps, high_idx),
        "low_var": _mean_var(eps, low_idx),
        "random": _mean_var(eps, rand_idx),
    }
    return Strata(high_var_idx=high_idx, low_var_idx=low_idx, random_idx=rand_idx, stats=stats)
