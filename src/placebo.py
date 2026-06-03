"""Placebo smoothing vectors for mechanism identification.

The headline claim is that ADAPTIVE cDPO wins because per-pair alpha_i = eps_hat_i assigns
MORE smoothing to genuinely ambiguous (high Bayes-error) pairs. Two placebos isolate that —
both reuse the matrix harness at ZERO extra training cost (same pairs, different alpha vector):

- shuffled : the EXACT same alpha values, randomly permuted across pairs. Preserves the marginal
             (mean, variance, every moment) but destroys the eps<->pair assignment. If adaptive
             beats shuffled, the *assignment* carries the signal — which is precisely the claim.
- confound : alpha rank-matched to a CONFOUND (total preference level c+r, a proxy for the
             length/difficulty that GPT-4 ratings correlate with) instead of the score GAP.
             Same marginal as eps_hat but driven by a non-Bayes signal. If adaptive beats
             confound, the signal is specifically the score-GAP information, not generic
             "down-weight hard/long pairs" (which rDPO/wDPO already do).

Pure numpy.
"""

from __future__ import annotations

import numpy as np


def shuffled_eps(eps_hat: list[float] | np.ndarray, seed: int = 0) -> np.ndarray:
    """Same eps_hat values, randomly permuted across pairs (marginal preserved, assignment destroyed)."""
    rng = np.random.default_rng(seed)
    return rng.permutation(np.asarray(eps_hat, dtype=float))


def rank_matched_placebo(
    eps_hat: list[float] | np.ndarray, confound: list[float] | np.ndarray
) -> np.ndarray:
    """Values with the EXACT marginal of eps_hat, re-ordered to follow ``confound``.

    Largest confound -> largest eps_hat value, etc. Mean/variance/full distribution are
    preserved (it is a permutation of eps_hat); only the *driver* of the ordering changes.
    """
    eps_sorted = np.sort(np.asarray(eps_hat, dtype=float))
    ranks = np.argsort(np.argsort(np.asarray(confound, dtype=float)))
    return eps_sorted[ranks]
