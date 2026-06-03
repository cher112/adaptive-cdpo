"""Preference dataset that carries a per-pair smoothing target alpha_i = eps_hat_i.

WHY THIS EXISTS (not the cookbook builder): tinker's ``forward_backward_custom``
validates that ``loss_fn_inputs`` keys are exactly ``{"target_tokens", "weights"}``
(tinker/lib/public_interfaces/training_client.py:_get_custom_loss_forward_data),
so per-pair eps_hat CANNOT ride inside the Datum. Instead this dataset returns
``(datums, alphas)`` from ``get_batch`` and the training loop threads ``alphas``
into the loss via a closure. The datums themselves stay clean (server-safe).

Shuffle safety: ``set_epoch`` shuffles the raw HF rows (an ``eps_hat`` column rides
with each row), then ``get_batch`` renders each row into a (chosen, rejected) datum
pair. Because alpha is read from the same shuffled row that produces the pair, the
per-pair alignment survives ``set_epoch`` exactly (same mechanism as the cookbook's
SupervisedDatasetFromHFDataset).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import datasets
import tinker

from tinker_cookbook.preference.types import LabeledComparison
from tinker_cookbook.preference.preference_datasets import ComparisonDatasetBuilder
from tinker_cookbook.renderers import Renderer
from tinker_cookbook.supervised.common import datum_from_model_input_weights

logger = logging.getLogger(__name__)

EPS_COLUMN = "eps_hat"


@dataclass
class CDPOBatch:
    """One training batch: interleaved chosen/rejected datums + per-pair smoothing."""

    data: list[tinker.Datum]        # len == 2 * num_pairs, [chosen0, rejected0, chosen1, ...]
    alphas: list[float]             # len == num_pairs, alpha_i for pair i


class CDPOComparisonDataset:
    """Renders labeled comparisons to (chosen, rejected) datum pairs + per-pair alpha.

    Mirrors ``DPODatasetBuilderFromComparisons`` rendering (same
    ``renderer.build_supervised_example`` + ``datum_from_model_input_weights(reduction="none")``)
    so tokenisation is identical to the stock recipe; the only addition is the
    per-pair ``alpha`` channel returned alongside the datums.
    """

    def __init__(
        self,
        hf_dataset: "datasets.Dataset",
        comparison_builder: ComparisonDatasetBuilder,
        renderer: Renderer,
        max_length: int,
        batch_size: int,
    ) -> None:
        if EPS_COLUMN not in hf_dataset.column_names:
            raise ValueError(
                f"hf_dataset must carry a per-row '{EPS_COLUMN}' column; "
                f"got columns {hf_dataset.column_names}"
            )
        self._base = hf_dataset
        self._shuffled = hf_dataset
        self._cmp = comparison_builder
        self._renderer = renderer
        self._max_length = max_length
        self._batch_size = batch_size

    def set_epoch(self, seed: int = 0) -> None:
        """Shuffle the raw rows (eps_hat rides with each row)."""
        self._shuffled = self._base.shuffle(seed=seed)

    def __len__(self) -> int:
        return len(self._base) // self._batch_size

    def _render_pair(self, labeled: LabeledComparison) -> list[tinker.Datum]:
        chosen_completion = (
            labeled.comparison.completion_A
            if labeled.label == "A"
            else labeled.comparison.completion_B
        )
        rejected_completion = (
            labeled.comparison.completion_B
            if labeled.label == "A"
            else labeled.comparison.completion_A
        )
        chosen_convo = [*labeled.comparison.prompt_conversation, *chosen_completion]
        rejected_convo = [*labeled.comparison.prompt_conversation, *rejected_completion]
        chosen_tokens, chosen_weights = self._renderer.build_supervised_example(chosen_convo)
        rejected_tokens, rejected_weights = self._renderer.build_supervised_example(rejected_convo)
        return [
            datum_from_model_input_weights(
                chosen_tokens, chosen_weights, self._max_length, reduction="none"
            ),
            datum_from_model_input_weights(
                rejected_tokens, rejected_weights, self._max_length, reduction="none"
            ),
        ]

    def get_batch(self, index: int) -> CDPOBatch:
        rows = self._shuffled.select(
            range(index * self._batch_size, (index + 1) * self._batch_size)
        ).to_list()
        data: list[tinker.Datum] = []
        alphas: list[float] = []
        for row in rows:
            labeled = self._cmp.example_to_labeled_comparison(row)
            if labeled is None:
                # skip invalid row (keeps pairs aligned: 0 datums, 0 alpha)
                continue
            pair = self._render_pair(labeled)
            data.extend(pair)
            alphas.append(float(row[EPS_COLUMN]))
        return CDPOBatch(data=data, alphas=alphas)


def attach_eps_hat(
    hf_dataset: "datasets.Dataset",
    eps_hat: list[float],
) -> "datasets.Dataset":
    """Add a per-row ``eps_hat`` column. ``len(eps_hat)`` must equal ``len(hf_dataset)``."""
    if len(eps_hat) != len(hf_dataset):
        raise ValueError(f"eps_hat length {len(eps_hat)} != dataset rows {len(hf_dataset)}")
    return hf_dataset.add_column(EPS_COLUMN, eps_hat)
