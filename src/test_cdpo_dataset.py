"""Local, zero-cost alignment test for CDPOComparisonDataset (no Tinker/GPU/network).

Run:  <project>/.venv/bin/python src/test_cdpo_dataset.py

Verifies the one correctness risk that a paid smoke must not be wasted on:
per-pair alpha stays glued to the comparison that produced it, across set_epoch
shuffles and across invalid-row skips.
"""

from __future__ import annotations

import datasets
import tinker
import torch

from cdpo_dataset import CDPOComparisonDataset, attach_eps_hat
from tinker_cookbook.preference.types import Comparison, LabeledComparison


class _StubRenderer:
    """build_supervised_example -> a tiny valid (ModelInput, weights); content-agnostic."""

    def build_supervised_example(self, convo):  # noqa: ANN001
        # 3 tokens so datum_from_model_input_weights can right-shift (needs >= 2)
        mi = tinker.ModelInput(chunks=[tinker.types.EncodedTextChunk(tokens=[10, 11, 12])])
        weights = torch.tensor([0.0, 0.0, 1.0])
        return mi, weights


class _StubComparisonBuilder:
    """example_to_labeled_comparison -> LabeledComparison, or None for invalid rows."""

    def example_to_labeled_comparison(self, row):  # noqa: ANN001
        if not row["valid"]:
            return None
        cmp = Comparison(
            prompt_conversation=[{"role": "user", "content": row["prompt"]}],
            completion_A=[{"role": "assistant", "content": row["a"]}],
            completion_B=[{"role": "assistant", "content": row["b"]}],
        )
        return LabeledComparison(comparison=cmp, label=row["label"])


def _ok(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}")
    if not cond:
        raise AssertionError(name)


def _make_dataset(n: int = 8) -> datasets.Dataset:
    rows = {
        "prompt": [f"p{i}" for i in range(n)],
        "a": [f"a{i}" for i in range(n)],
        "b": [f"b{i}" for i in range(n)],
        "label": ["A" if i % 2 == 0 else "B" for i in range(n)],
        "valid": [True] * n,
    }
    ds = datasets.Dataset.from_dict(rows)
    eps = [round(0.01 * (i + 1), 4) for i in range(n)]  # distinct per row
    return attach_eps_hat(ds, eps), eps


def test_alpha_multiset_preserved() -> None:
    print("D1  every valid pair contributes exactly its row's eps_hat")
    ds, eps = _make_dataset(8)
    d = CDPOComparisonDataset(ds, _StubComparisonBuilder(), _StubRenderer(), max_length=128, batch_size=4)
    collected = []
    for b in range(len(d)):
        batch = d.get_batch(b)
        _ok(f"batch{b}: data==2*pairs", len(batch.data) == 2 * len(batch.alphas),
            f"data={len(batch.data)}, pairs={len(batch.alphas)}")
        collected += batch.alphas
    _ok("alpha multiset == eps_hat column", sorted(collected) == sorted(eps),
        f"n_collected={len(collected)}")


def test_shuffle_changes_order_keeps_multiset() -> None:
    print("D2  set_epoch shuffles rows but preserves the alpha multiset")
    ds, eps = _make_dataset(8)
    d = CDPOComparisonDataset(ds, _StubComparisonBuilder(), _StubRenderer(), max_length=128, batch_size=4)

    def collect():
        out = []
        for b in range(len(d)):
            out += d.get_batch(b).alphas
        return out

    d.set_epoch(0)
    e0 = collect()
    d.set_epoch(1)
    e1 = collect()
    _ok("epoch0/epoch1 same multiset", sorted(e0) == sorted(e1) == sorted(eps))
    _ok("epoch0 != epoch1 order (shuffled)", e0 != e1, f"e0[:3]={e0[:3]} e1[:3]={e1[:3]}")


def test_invalid_rows_skipped_without_misalignment() -> None:
    print("D3  invalid rows drop cleanly (no alpha/pair drift)")
    n = 6
    rows = {
        "prompt": [f"p{i}" for i in range(n)],
        "a": [f"a{i}" for i in range(n)],
        "b": [f"b{i}" for i in range(n)],
        "label": ["A"] * n,
        "valid": [True, False, True, True, False, True],  # 4 valid
    }
    ds = datasets.Dataset.from_dict(rows)
    eps = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    ds = attach_eps_hat(ds, eps)
    d = CDPOComparisonDataset(ds, _StubComparisonBuilder(), _StubRenderer(), max_length=128, batch_size=6)
    batch = d.get_batch(0)
    _ok("4 valid pairs -> 8 datums", len(batch.data) == 8 and len(batch.alphas) == 4)
    _ok("only valid rows' eps survive", sorted(batch.alphas) == [0.1, 0.3, 0.4, 0.6],
        f"alphas={sorted(batch.alphas)}")


def main() -> None:
    print("=" * 64)
    print("CDPOComparisonDataset alignment tests (no Tinker/GPU/network)")
    print("=" * 64)
    test_alpha_multiset_preserved()
    test_shuffle_changes_order_keeps_multiset()
    test_invalid_rows_skipped_without_misalignment()
    print("=" * 64)
    print("ALL DATASET TESTS PASSED")
    print("=" * 64)


if __name__ == "__main__":
    main()
