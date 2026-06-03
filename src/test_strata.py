"""Local zero-cost tests for strata.py.

Run:  <project>/.venv/bin/python src/test_strata.py
"""

from __future__ import annotations

import numpy as np

from strata import build_var_strata


def _ok(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}")
    if not cond:
        raise AssertionError(name)


def test_mean_matched_var_contrasted() -> None:
    print("T1  strata: mean matched, variance contrasted")
    rng = np.random.default_rng(0)
    eps = np.clip(rng.uniform(0.02, 0.48, size=400), 0.02, 0.49)
    s = build_var_strata(eps, n_per_stratum=80, seed=1)
    hi, lo = s.stats["high_var"], s.stats["low_var"]
    target = s.stats["target_mean"]["value"]

    _ok("sizes", hi["n"] == 80 and lo["n"] == 80 and s.stats["random"]["n"] == 80)
    _ok("high_var mean ~ target", abs(hi["mean"] - target) < 0.02, f"hi={hi['mean']:.4f}, target={target:.4f}")
    _ok("low_var mean ~ target", abs(lo["mean"] - target) < 0.02, f"lo={lo['mean']:.4f}, target={target:.4f}")
    _ok("means matched to each other", abs(hi["mean"] - lo["mean"]) < 0.02)
    _ok("var_high >> var_low", hi["var"] > 3 * lo["var"], f"var_hi={hi['var']:.5f}, var_lo={lo['var']:.5f}")


def test_indices_valid_and_distinct() -> None:
    print("T2  indices in-range and distinct within a stratum")
    rng = np.random.default_rng(2)
    eps = rng.uniform(0.02, 0.48, size=200)
    s = build_var_strata(eps, n_per_stratum=50)
    for name, idx in (("high", s.high_var_idx), ("low", s.low_var_idx), ("random", s.random_idx)):
        _ok(f"{name}: in range", all(0 <= i < 200 for i in idx))
        _ok(f"{name}: distinct", len(set(idx)) == len(idx))


def test_edge_full_pool() -> None:
    print("T3  n_per_stratum == pool size")
    eps = np.linspace(0.02, 0.48, 60)
    s = build_var_strata(eps, n_per_stratum=60)
    _ok("high uses whole pool", len(s.high_var_idx) == 60)
    _ok("over-request raises", _raises(lambda: build_var_strata(eps, n_per_stratum=61)))


def _raises(fn) -> bool:
    try:
        fn()
        return False
    except ValueError:
        return True


def main() -> None:
    print("=" * 60)
    print("strata.py local tests")
    print("=" * 60)
    test_mean_matched_var_contrasted()
    test_indices_valid_and_distinct()
    test_edge_full_pool()
    print("=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
