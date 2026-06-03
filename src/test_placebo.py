"""Local zero-cost tests for placebo.py. Run: <project>/.venv/bin/python src/test_placebo.py"""

from __future__ import annotations

import numpy as np

from placebo import rank_matched_placebo, shuffled_eps


def _ok(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}")
    if not cond:
        raise AssertionError(name)


def test_shuffled_preserves_marginal() -> None:
    print("T1  shuffled: exact marginal, broken assignment")
    eps = np.clip(np.random.default_rng(0).uniform(0.05, 0.45, size=300), 0.05, 0.45)
    sh = shuffled_eps(eps, seed=1)
    _ok("same multiset", np.allclose(np.sort(sh), np.sort(eps)))
    _ok("same mean/var", abs(sh.mean() - eps.mean()) < 1e-12 and abs(sh.var() - eps.var()) < 1e-12)
    _ok("order changed", not np.allclose(sh, eps))


def test_rank_matched_marginal_and_order() -> None:
    print("T2  confound placebo: exact marginal, ordered by confound")
    eps = np.array([0.1, 0.2, 0.3, 0.4, 0.45])
    confound = np.array([5.0, 1.0, 3.0, 2.0, 4.0])  # arbitrary distinct levels
    pl = rank_matched_placebo(eps, confound)
    _ok("exact marginal", np.allclose(np.sort(pl), np.sort(eps)))
    # largest confound (5.0 at idx0) -> largest eps (0.45); smallest confound (1.0 at idx1) -> smallest (0.1)
    _ok("largest confound -> largest value", pl[0] == 0.45)
    _ok("smallest confound -> smallest value", pl[1] == 0.10)
    # monotone: rank of confound == rank of placebo value
    _ok("monotone in confound",
        np.array_equal(np.argsort(np.argsort(confound)), np.argsort(np.argsort(pl))))
    _ok("mean/var preserved", abs(pl.mean() - eps.mean()) < 1e-12 and abs(pl.var() - eps.var()) < 1e-12)


def main() -> None:
    print("=" * 60)
    print("placebo.py local tests")
    print("=" * 60)
    test_shuffled_preserves_marginal()
    test_rank_matched_marginal_and_order()
    print("=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
