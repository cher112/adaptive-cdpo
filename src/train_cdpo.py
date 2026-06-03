"""Custom DPO/cDPO/rDPO training loop with per-pair smoothing alpha_i = eps_hat_i.

Reuses tinker_cookbook's client setup + reference-logprob computation, but
(1) draws batches from CDPOComparisonDataset (returns datums + per-pair alpha) and
(2) threads alpha into the loss via a closure, dispatching to the method matrix:

    method          loss                         smoothing source
    ------------    -------------------------    -----------------------------
    vanilla         cDPO                         alpha = 0
    uniform         cDPO                         alpha = eps_bar (dataset mean)
    adaptive        cDPO                         alpha_i = eps_hat_i (per pair)  [ours]
    rdpo            robust-DPO (Chowdhury)       eps_i = eps_hat_i (per pair)
    beta_matched    cDPO                         alpha = 0, separate dpo_beta    [control]

Datums sent to Tinker carry only {target_tokens, weights} (server-safe); alpha
never enters loss_fn_inputs (would raise ValueError in forward_backward_custom).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal

import tinker
import torch

from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_cookbook.utils.lr_scheduling import LRSchedule, compute_schedule_lr_multiplier

from cdpo_dataset import CDPOComparisonDataset
from cdpo_lib import compute_cdpo_loss, compute_rdpo_loss

logger = logging.getLogger(__name__)

Method = Literal["vanilla", "uniform", "adaptive", "rdpo", "beta_matched"]


@dataclass
class CDPOConfig:
    log_path: str
    model_name: str
    renderer_name: str
    method: Method
    dpo_beta: float = 0.1
    eps_bar: float = 0.0            # used only by method="uniform"
    learning_rate: float = 1e-5
    lr_schedule: LRSchedule = "linear"
    num_epochs: int = 1
    max_steps: int | None = None
    lora_rank: int = 32
    base_url: str | None = None
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_eps: float = 1e-8
    save_final: bool = False        # save sampler weights for downstream eval


def create_clients(
    cfg: CDPOConfig,
) -> tuple[tinker.TrainingClient, tinker.SamplingClient]:
    """LoRA training client + frozen reference sampling client (mirrors train_dpo)."""
    service_client = tinker.ServiceClient(base_url=cfg.base_url)
    training_client = service_client.create_lora_training_client(
        base_model=cfg.model_name, rank=cfg.lora_rank
    )
    reference_client = training_client.save_weights_and_get_sampling_client()
    return training_client, reference_client


def _weighted_logprob(seq: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return torch.dot(seq.float(), weights.float())


def weighted_logprobs_for_datums(
    client: tinker.SamplingClient, datums: list[tinker.Datum]
) -> list[float]:
    """Per-datum weighted sum of completion log-probs under ``client``.

    Mirrors ``do_update``'s reference reconstruction (append last target token,
    drop the prompt logprob, dot with the per-token weights). Used for held-out
    Brier preference risk: call once with the trained policy's sampling client and
    once with the frozen reference client, then take log-ratios per pair.
    """
    full_sequences = []
    for datum in datums:
        target_tokens = datum.loss_fn_inputs["target_tokens"].data
        if target_tokens:
            full_sequences.append(datum.model_input.append_int(int(target_tokens[-1])))
        else:
            full_sequences.append(datum.model_input)

    async def _gather():
        return await asyncio.gather(
            *[client.compute_logprobs_async(seq) for seq in full_sequences]
        )

    all_lp = asyncio.run(_gather())
    out: list[float] = []
    for datum, lp in zip(datums, all_lp):
        seq = torch.tensor(lp[1:])
        weights = torch.tensor(datum.loss_fn_inputs["weights"].data)
        out.append(float(_weighted_logprob(seq, weights)))
    return out


def do_update(
    step: int,
    total_steps: int,
    cfg: CDPOConfig,
    training_client: tinker.TrainingClient,
    reference_client: tinker.SamplingClient,
    dataset: CDPOComparisonDataset,
    batch_idx: int,
) -> dict[str, float | int | str] | None:
    """One training step with per-pair-smoothed loss. Returns the metrics dict, or
    None if the batch had zero valid pairs (all rows skipped) — caller should skip."""
    batch = dataset.get_batch(batch_idx)
    data = batch.data
    alphas = batch.alphas
    if len(data) == 0:
        logger.warning("step %d: empty batch (all rows invalid); skipping", step)
        return None
    assert len(data) % 2 == 0, f"odd datum count {len(data)}"
    assert len(alphas) == len(data) // 2, f"alpha/pair misalignment {len(alphas)} vs {len(data) // 2}"

    learning_rate = cfg.learning_rate * compute_schedule_lr_multiplier(
        lr_schedule=cfg.lr_schedule, step=step, total_steps=total_steps
    )
    adam_params = tinker.AdamParams(
        learning_rate=learning_rate,
        beta1=cfg.adam_beta1,
        beta2=cfg.adam_beta2,
        eps=cfg.adam_eps,
    )

    # Reference log-probs (identical reconstruction to train_dpo.do_update).
    full_sequences = []
    for datum in data:
        target_tokens = datum.loss_fn_inputs["target_tokens"].data
        if target_tokens:
            full_sequences.append(datum.model_input.append_int(int(target_tokens[-1])))
        else:
            full_sequences.append(datum.model_input)

    async def _all_ref_logprobs():
        return await asyncio.gather(
            *[reference_client.compute_logprobs_async(seq) for seq in full_sequences]
        )

    all_ref = asyncio.run(_all_ref_logprobs())
    all_ref_seqs = [torch.tensor(lp[1:]) for lp in all_ref]
    chosen_ref_seqs = [all_ref_seqs[i] for i in range(0, len(data), 2)]
    rejected_ref_seqs = [all_ref_seqs[i] for i in range(1, len(data), 2)]

    chosen_data = [data[i] for i in range(0, len(data), 2)]
    rejected_data = [data[i] for i in range(1, len(data), 2)]

    def loss_fn(
        loss_data: list[tinker.Datum], logprobs_list: list[torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, float]]:
        chosen_seqs = [logprobs_list[i] for i in range(0, len(loss_data), 2)]
        rejected_seqs = [logprobs_list[i] for i in range(1, len(loss_data), 2)]

        chosen_lp, chosen_ref_lp, rejected_lp, rejected_ref_lp = [], [], [], []
        for i in range(len(chosen_data)):
            cw = torch.tensor(chosen_data[i].loss_fn_inputs["weights"].data)
            rw = torch.tensor(rejected_data[i].loss_fn_inputs["weights"].data)
            chosen_lp.append(_weighted_logprob(chosen_seqs[i], cw))
            chosen_ref_lp.append(_weighted_logprob(chosen_ref_seqs[i], cw))
            rejected_lp.append(_weighted_logprob(rejected_seqs[i], rw))
            rejected_ref_lp.append(_weighted_logprob(rejected_ref_seqs[i], rw))

        if cfg.method == "rdpo":
            return compute_rdpo_loss(
                chosen_lp, rejected_lp, chosen_ref_lp, rejected_ref_lp, cfg.dpo_beta, eps=alphas
            )
        if cfg.method == "adaptive":
            alpha = alphas
        elif cfg.method == "uniform":
            alpha = cfg.eps_bar
        else:  # vanilla, beta_matched
            alpha = 0.0
        return compute_cdpo_loss(
            chosen_lp, rejected_lp, chosen_ref_lp, rejected_ref_lp, cfg.dpo_beta, alpha=alpha
        )

    backward_result = training_client.forward_backward_custom(data, loss_fn).result()
    training_client.optim_step(adam_params).result()

    metrics: dict[str, float | int | str] = {
        "step": step,
        "method": cfg.method,
        "num_pairs": len(chosen_data),
        "num_tokens": sum(d.model_input.length for d in data),
        "learning_rate": learning_rate,
        "dpo_beta": cfg.dpo_beta,
        "alpha_min": float(min(alphas)) if alphas else 0.0,
        "alpha_max": float(max(alphas)) if alphas else 0.0,
        **backward_result.metrics,
    }
    return metrics


def main(
    cfg: CDPOConfig,
    dataset: CDPOComparisonDataset,
    after_train: Callable[[tinker.TrainingClient, tinker.SamplingClient], dict] | None = None,
) -> dict:
    """Run training; append per-step metrics to ``{log_path}/metrics.jsonl``.

    ``after_train(training_client, reference_client)`` runs once after the loop with the
    live clients still in-process (for downstream eval — GSM8K, held-out Brier) and its
    JSON-safe return is attached as ``result["post"]``. Clients never cross the Modal
    return boundary (they are not serialised), so eval must happen inside this callback.
    """
    os.makedirs(cfg.log_path, exist_ok=True)
    metrics_path = os.path.join(cfg.log_path, "metrics.jsonl")
    _ = get_tokenizer(cfg.model_name)  # validates model/tokenizer early

    training_client, reference_client = create_clients(cfg)

    n_batches = len(dataset)
    total_steps = n_batches * cfg.num_epochs
    if cfg.max_steps is not None:
        total_steps = min(total_steps, cfg.max_steps)
    logger.info("method=%s steps=%s beta=%s", cfg.method, total_steps, cfg.dpo_beta)

    all_metrics: list[dict] = []
    with open(metrics_path, "w") as f:
        for epoch_idx in range(cfg.num_epochs):
            dataset.set_epoch(seed=epoch_idx)
            for batch_idx in range(n_batches):
                step = epoch_idx * n_batches + batch_idx
                if cfg.max_steps is not None and step >= cfg.max_steps:
                    break
                m = do_update(
                    step, total_steps, cfg, training_client, reference_client, dataset, batch_idx
                )
                if m is None:
                    continue
                all_metrics.append(m)
                f.write(json.dumps(m) + "\n")
                f.flush()
                logger.info(
                    "step %d  loss=%.4f acc=%.3f margin=%+.4f mean_alpha=%.4f",
                    step, m.get("dpo_loss", float("nan")), m.get("accuracy", float("nan")),
                    m.get("margin", float("nan")),
                    m.get("mean_alpha", m.get("mean_eps", 0.0)),
                )
            if cfg.max_steps is not None and step >= cfg.max_steps:
                break

    result: dict = {
        "ok": True,
        "method": cfg.method,
        "n_steps": len(all_metrics),
        "total_tokens": sum(int(m.get("num_tokens", 0)) for m in all_metrics),
        "last": all_metrics[-1] if all_metrics else None,
    }

    if cfg.save_final:
        sampling_client = training_client.save_weights_and_get_sampling_client()
        result["final_checkpoint"] = getattr(sampling_client, "model_path", None) or str(
            sampling_client
        )

    if after_train is not None:
        result["post"] = after_train(training_client, reference_client)

    return result
