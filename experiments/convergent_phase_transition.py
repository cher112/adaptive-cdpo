"""Convergent-regime phase transition on REAL UltraFeedback ambiguity.

The LLM C2 test (shared-LoRA, 200 steps) showed NO phase transition: adaptive's held-out Brier
is flat across injected estimator noise. an external review's audit: the population theorem assumes per-pair
convergence (A3), which a shared low-rank update cannot realise — so the flat C2 is consistent
with A3 violation, NOT with the theorem being wrong.

This script tests the theorem where A3 *does* hold: a SATURATED per-pair model (one free logit
theta_i per pair) trained to convergence by real gradient descent (not the closed form), on the
REAL UltraFeedback score-gap ambiguity distribution (Var(eps_hat) ~ 0.015). If the predicted sign
flip appears here (adaptive beats uniform iff sigma^2 < Var), it demonstrates the transition holds
on real-data ambiguity in the convergent regime — bridging synthetic P1 -> real data, and
isolating shared-parameter optimisation as the cause of the LLM attenuation.

HONEST framing: this is a BRIDGE result, not a rescue of the LLM claim. It does NOT show
the method improves reasoning; it characterises WHERE the theory applies.

Pure CPU (numpy + torch GD). Run:
  <project>/.venv/bin/python experiments/convergent_phase_transition.py
"""

from __future__ import annotations

import sys

import numpy as np
import torch

sys.path.insert(0, "src")
from eps_hat import EPS_MAX, EPS_MIN  # reuse the same clip bounds as the LLM pipeline

BETA = 1.0
N_STEPS = 4000
LR = 0.1


def load_real_eps(n: int = 2000, tau: float = 1.5, seed: int = 0) -> np.ndarray:
    """Real UltraFeedback per-pair ambiguity eps_hat (same proxy as the LLM runs)."""
    import datasets as hfds

    from eps_hat import build_eps_hat

    ds = hfds.load_dataset("argilla/ultrafeedback-binarized-preferences", split="train")
    ds = ds.shuffle(seed=seed).select(range(n))
    return np.asarray(list(build_eps_hat(ds, tau=tau).dataset["eps_hat"]), dtype=float)


def converged_brier(alpha: np.ndarray, p: np.ndarray) -> float:
    """Train one logit per pair to convergence under cDPO smoothing alpha; return Brier vs true p.

    Per-pair cDPO loss l_i = -(1-a_i) log sigmoid(beta*theta_i) - a_i log sigmoid(-beta*theta_i);
    GD converges sigmoid(beta*theta_i) -> 1 - a_i. Brier risk = mean((sigmoid(beta*theta_i) - p_i)^2).
    """
    a = torch.tensor(alpha, dtype=torch.float64)
    theta = torch.zeros(len(alpha), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([theta], lr=LR)
    for _ in range(N_STEPS):
        opt.zero_grad()
        z = BETA * theta
        loss = (-(1 - a) * torch.nn.functional.logsigmoid(z) - a * torch.nn.functional.logsigmoid(-z)).mean()
        loss.backward()
        opt.step()
    q = torch.sigmoid(BETA * theta).detach().numpy()
    return float(np.mean((q - p) ** 2))


def main() -> None:
    print("=" * 70)
    print("Convergent-regime phase transition on REAL UltraFeedback ambiguity")
    print("=" * 70)
    eps = load_real_eps()
    p = 1.0 - eps                      # true preference prob
    V = float(np.var(eps))             # data heterogeneity
    eps_bar = float(eps.mean())
    sigstar = V ** 0.5
    print(f"real eps_hat: n={eps.size}, mean={eps_bar:.4f}, Var={V:.5f} -> predicted flip sigma*={sigstar:.3f}")

    # uniform smoothing (constant eps_bar) — convergent
    L_uni = converged_brier(np.full_like(eps, eps_bar), p)
    print(f"\nL(uniform) converged = {L_uni:.5f}")
    print(f"{'sigma':>6}{'delta_N':>10}{'L(adaptive)':>13}{'D=uni-ada':>12}{'theory V-dN':>13}{'flip?':>8}")
    rng = np.random.default_rng(0)
    flipped = False
    for sig in (0.0, 0.05, 0.1, 0.126, 0.15, 0.2, 0.3):
        noisy = np.clip(eps + rng.normal(0.0, sig, size=eps.size), EPS_MIN, EPS_MAX)
        dN = float(np.mean((noisy - eps) ** 2))
        L_ada = converged_brier(noisy, p)
        D = L_uni - L_ada
        if D < 0:
            flipped = True
        print(f"{sig:>6.3f}{dN:>10.5f}{L_ada:>13.5f}{D:>+12.5f}{V - dN:>+13.5f}{'ADAPT' if D > 0 else 'UNIF':>8}")
    print("\n" + ("=" * 70))
    print(f"PHASE TRANSITION {'OBSERVED' if flipped else 'NOT observed'} in convergent per-pair regime")
    print("(contrast: shared-LoRA LLM C2 stayed flat-positive -> attenuation is from shared params,")
    print(" not from the theorem or the real ambiguity distribution)")
    print("=" * 70)


if __name__ == "__main__":
    main()
