"""Local zero-cost tests for budget.py.

Run:  <project>/.venv/bin/python src/test_budget.py
"""

from __future__ import annotations

import os
import tempfile

from budget import (
    BudgetEntry,
    BudgetExceeded,
    BudgetState,
    gate_check,
    load,
    save,
)


def _ok(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}")
    if not cond:
        raise AssertionError(name)


def test_spent_remaining_and_estimate_fallback() -> None:
    print("T1  spent / remaining / effective_usd (actual overrides est)")
    s = BudgetState(cap_usd=150.0)
    s = s.with_entry(BudgetEntry(gate="g0", label="run1", tokens=10_000, est_usd=20.0))
    _ok("spent uses est when no actual", abs(s.spent_usd() - 20.0) < 1e-9)
    _ok("remaining", abs(s.remaining_usd() - 130.0) < 1e-9)
    s = s.with_entry(BudgetEntry(gate="g0", label="run2", tokens=5_000, est_usd=20.0, actual_usd=12.0))
    _ok("actual overrides est", abs(s.spent_usd() - 32.0) < 1e-9, f"spent={s.spent_usd()}")
    _ok("total_tokens", s.total_tokens() == 15_000)


def test_can_afford_and_gate_check() -> None:
    print("T2  can_afford + gate_check at the cap boundary")
    s = BudgetState(cap_usd=150.0).with_entry(
        BudgetEntry(gate="g1", label="x", est_usd=130.0)
    )
    _ok("afford up to cap", s.can_afford(20.0))
    _ok("reject over cap", not s.can_afford(20.01))
    gate_check(s, 20.0, "ok")  # should not raise
    raised = False
    try:
        gate_check(s, 25.0, "too much")
    except BudgetExceeded:
        raised = True
    _ok("gate_check raises when over cap", raised)


def test_rate_estimate() -> None:
    print("T3  estimate uses calibrated rate; None before calibration")
    s = BudgetState(cap_usd=150.0)
    _ok("uncalibrated -> None", s.estimate_usd(10_000) is None)
    s = s.with_rate(0.5)  # $0.50 per 1k tokens
    _ok("calibrated estimate", abs(s.estimate_usd(10_000) - 5.0) < 1e-9, f"={s.estimate_usd(10_000)}")
    _ok("immutability: with_rate returns new state", BudgetState().rate_usd_per_1k_tokens is None)


def test_save_load_roundtrip() -> None:
    print("T4  save/load JSON round-trip")
    s = (
        BudgetState(cap_usd=150.0)
        .with_rate(0.42)
        .with_entry(BudgetEntry(gate="g0", label="calib", tokens=12345, est_usd=8.0, actual_usd=7.3, note="8B"))
    )
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "data", "budget.json")
        save(p, s)
        s2 = load(p)
    _ok("cap preserved", s2.cap_usd == 150.0)
    _ok("rate preserved", s2.rate_usd_per_1k_tokens == 0.42)
    _ok("entry preserved", s2.entries[0].actual_usd == 7.3 and s2.entries[0].tokens == 12345)
    _ok("spent preserved", abs(s2.spent_usd() - 7.3) < 1e-9)
    _ok("load missing file -> fresh", load(os.path.join("/tmp", "definitely-absent-budget-xyz.json")).spent_usd() == 0.0)


def main() -> None:
    print("=" * 60)
    print("budget.py local tests")
    print("=" * 60)
    test_spent_remaining_and_estimate_fallback()
    test_can_afford_and_gate_check()
    test_rate_estimate()
    test_save_load_roundtrip()
    print("=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
