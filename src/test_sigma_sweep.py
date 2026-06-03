"""Local zero-cost tests for sigma_sweep.py (C2 phase-transition prediction).

Run:  <project>/.venv/bin/python src/test_sigma_sweep.py
"""

from __future__ import annotations

import numpy as np

from sigma_sweep import (
    EPS_MAX,
    EPS_MIN,
    delta_n,
    noisy_eps_hat,
    predicted_transition_sigma,
    sigma_grid,
)


def _ok(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}")
    if not cond:
        raise AssertionError(name)


def test_noise_and_delta() -> None:
    print("T1  noise injection + delta_N monotonicity")
    eps = np.clip(np.random.default_rng(0).uniform(0.05, 0.45, size=500), 0.05, 0.45)
    _ok("sigma=0 -> unchanged", float(np.max(np.abs(noisy_eps_hat(eps, 0.0) - eps))) < 1e-12)
    _ok("clipped into range", bool(
        (noisy_eps_hat(eps, 0.3).min() >= EPS_MIN) and (noisy_eps_hat(eps, 0.3).max() <= EPS_MAX)
    ))
    d_small = delta_n(eps, noisy_eps_hat(eps, 0.05, seed=1))
    d_large = delta_n(eps, noisy_eps_hat(eps, 0.2, seed=1))
    _ok("delta_N grows with sigma", d_large > d_small, f"d(0.05)={d_small:.5f} < d(0.2)={d_large:.5f}")
    _ok("delta_N(0) ~ 0", delta_n(eps, noisy_eps_hat(eps, 0.0)) < 1e-12)


def test_transition_prediction() -> None:
    print("T2  predicted transition sigma = sqrt(Var)")
    eps = np.array([0.1, 0.2, 0.3, 0.4] * 50)
    _ok("sqrt(Var)", abs(predicted_transition_sigma(eps) - float(np.sqrt(eps.var()))) < 1e-12)


def test_grid_flips() -> None:
    print("T3  sigma grid: adaptive wins at small sigma, loses past the boundary")
    eps = np.clip(np.random.default_rng(3).uniform(0.05, 0.45, size=800), 0.05, 0.45)
    sig_star = predicted_transition_sigma(eps)
    pts = sigma_grid(eps, [0.0, 0.25 * sig_star, sig_star, 2.0 * sig_star], seed=7)
    _ok("delta_N=0 at sigma=0 -> wins", pts[0].adaptive_should_win and pts[0].delta_n < 1e-12)
    _ok("wins well below boundary", pts[1].adaptive_should_win)
    _ok("loses well above boundary", not pts[-1].adaptive_should_win,
        f"var={pts[-1].var_eps_hat:.5f}, delta_N={pts[-1].delta_n:.5f}")
    _ok("var_eps_hat constant across grid", all(abs(p.var_eps_hat - pts[0].var_eps_hat) < 1e-12 for p in pts))


def main() -> None:
    print("=" * 60)
    print("sigma_sweep.py local tests (C2 phase transition)")
    print("=" * 60)
    test_noise_and_delta()
    test_transition_prediction()
    test_grid_flips()
    print("=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
