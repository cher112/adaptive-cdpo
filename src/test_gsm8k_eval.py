"""Local zero-cost API-wiring test for gsm8k_eval.py (no Tinker/network/spend).

Verifies the cookbook surface we rely on in the *paid* run actually exists and our
budget caps are valid — catches an API mismatch for free instead of mid-spend.

Run:  <project>/.venv/bin/python src/test_gsm8k_eval.py
"""

from __future__ import annotations

import inspect


def _ok(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}")
    if not cond:
        raise AssertionError(name)


def test_api_wiring() -> None:
    print("T1  cookbook GSM8K surface + our caps")
    from tinker_cookbook.eval.benchmarks import run_benchmark
    from tinker_cookbook.eval.benchmarks._types import BenchmarkConfig
    import tinker_cookbook.eval.benchmarks.gsm8k as gsm8k_mod

    import gsm8k_eval

    _ok("run_benchmark importable", callable(run_benchmark))

    builder = gsm8k_mod.GSM8KBenchmarkBuilder()
    _ok("gsm8k registered name", builder.name == "gsm8k")
    _ok("gsm8k recommends boxed prompt", "boxed" in (builder.recommended_system_prompt or ""))

    cfg = BenchmarkConfig(
        max_examples=200, max_tokens=512, temperature=0.0,
        context_window=32768, save_dir=None,
        system_prompt=gsm8k_eval.GSM8K_SYSTEM_PROMPT,
    )
    _ok("config accepts budget caps", cfg.max_tokens == 512 and cfg.max_examples == 200 and cfg.temperature == 0.0)

    raised = False
    try:
        BenchmarkConfig(max_tokens=0)
    except ValueError:
        raised = True
    _ok("config rejects max_tokens=0", raised)


def test_wrapper_defaults() -> None:
    print("T2  our wrapper is async with cost-safe defaults")
    import gsm8k_eval
    _ok("run_gsm8k is async", inspect.iscoroutinefunction(gsm8k_eval.run_gsm8k))
    _ok("default max_tokens capped at 512", gsm8k_eval.DEFAULT_MAX_TOKENS == 512)
    _ok("default greedy", gsm8k_eval.DEFAULT_TEMPERATURE == 0.0)
    _ok("default max_examples 200", gsm8k_eval.DEFAULT_MAX_EXAMPLES == 200)


def main() -> None:
    print("=" * 60)
    print("gsm8k_eval.py API-wiring tests")
    print("=" * 60)
    test_api_wiring()
    test_wrapper_defaults()
    print("=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
