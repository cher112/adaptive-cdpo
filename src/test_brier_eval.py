"""Local zero-cost tests for brier_eval.py — reproduces the theorem identity offline.

Run:  <project>/.venv/bin/python src/test_brier_eval.py
"""

from __future__ import annotations

import math

import numpy as np

from brier_eval import brier_risk, preference_prob, summarize_brier, theorem_gap


def _ok(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}")
    if not cond:
        raise AssertionError(name)


def test_preference_prob_and_brier() -> None:
    print("T1  preference_prob + brier_risk hand calcs")
    q = preference_prob([1.0], [0.0], beta=1.0)
    _ok("q = sigmoid(1)", abs(q[0] - 1.0 / (1.0 + math.exp(-1.0))) < 1e-12, f"q={q[0]:.6f}")
    q2 = preference_prob([2.0, 0.0], [0.0, 0.0], beta=0.5)
    _ok("q = sigmoid(beta*delta)", abs(q2[0] - 1.0 / (1.0 + math.exp(-1.0))) < 1e-12)
    _ok("brier_risk mse", abs(brier_risk([0.8, 0.2], [1.0, 0.0]) - 0.04) < 1e-12)


def test_summarize_keys() -> None:
    print("T2  summarize_brier keys + var")
    eps_hat = np.array([0.1, 0.2, 0.3, 0.4])
    q = 1.0 - eps_hat
    s = summarize_brier(q, eps_hat)
    _ok("brier_vs_soft == 0 when q=1-eps_hat", abs(s["brier_vs_soft"]) < 1e-12)
    _ok("var_eps_hat matches numpy", abs(s["var_eps_hat"] - eps_hat.var()) < 1e-12)
    _ok("n", s["n"] == 4)


def test_theorem_identity_oracle() -> None:
    print("T3  oracle (eps_hat=eps): L(uniform)-L(adaptive) = Var(eps)")
    eps = np.array([0.05, 0.1, 0.2, 0.35, 0.45])
    p = 1.0 - eps
    eps_bar = float(eps.mean())
    q_unif = np.full_like(eps, 1.0 - eps_bar)
    q_adapt = 1.0 - eps  # oracle, delta_N = 0
    g = theorem_gap(q_unif, q_adapt, target=p)
    _ok("gap == Var(eps)", abs(g["gap"] - eps.var()) < 1e-12, f"gap={g['gap']:.8f}, Var={eps.var():.8f}")
    _ok("L_adaptive == 0 (oracle)", abs(g["L_adaptive"]) < 1e-12)


def test_theorem_identity_noisy() -> None:
    print("T4  noisy estimator: gap == Var(eps) - delta_N  (phase-transition core)")
    rng = np.random.default_rng(0)
    eps = np.clip(rng.uniform(0.02, 0.48, size=400), 0.02, 0.5)
    p = 1.0 - eps
    eps_bar = float(eps.mean())
    q_unif = np.full_like(eps, 1.0 - eps_bar)
    max_err = 0.0
    flipped = False
    for sigma in (0.0, 0.05, 0.1, 0.2):
        eps_hat = np.clip(eps + rng.normal(0.0, sigma, size=eps.size), 0.0, 0.5)
        q_adapt = 1.0 - eps_hat
        delta_N = float(np.mean((eps_hat - eps) ** 2))
        g = theorem_gap(q_unif, q_adapt, target=p)
        max_err = max(max_err, abs(g["gap"] - (eps.var() - delta_N)))
        if g["gap"] < 0:
            flipped = True  # adaptive becomes worse once delta_N > Var(eps)
    _ok("gap == Var(eps) - delta_N across sigma grid", max_err < 1e-12, f"max|err|={max_err:.2e}")
    _ok("adaptive flips to worse at large sigma (phase transition)", flipped)


def main() -> None:
    print("=" * 60)
    print("brier_eval.py local tests (theorem reproduction)")
    print("=" * 60)
    test_preference_prob_and_brier()
    test_summarize_keys()
    test_theorem_identity_oracle()
    test_theorem_identity_noisy()
    print("=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
