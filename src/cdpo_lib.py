"""Smoothed / robust DPO loss functions for the TMI reasoning-stability study.

This module is the *method core*: per-pair label-smoothed (conservative) DPO and
the robust-DPO baseline. It is intentionally framework-light — it depends only on
``torch`` so it can be (a) unit-tested locally with no Tinker / GPU / network, and
(b) imported unchanged inside the Modal training driver.

Loss families (Delta_i = (logpi_chosen - logpi_ref_chosen) - (logpi_rejected - logpi_ref_rejected)):

* vanilla DPO (Rafailov 2023):   l = -log sigmoid(beta * Delta)
* cDPO / label-smoothed (Mitchell 2023):
      l = -(1 - a) * log sigmoid(beta*Delta) - a * log sigmoid(-beta*Delta)
  with smoothing a in [0, 1/2). Population minimiser: sigmoid(beta*Delta*) = 1 - a,
  i.e. q*(a) = 1 - a. This is exactly assumption A3 of the year-1 theorem, so the
  three methods in the matrix are:
      - vanilla         : a = 0
      - uniform cDPO    : a = eps_bar           (constant)
      - adaptive cDPO   : a_i = eps_hat_i        (per-pair, our method)
* rDPO / Provably-Robust-DPO (Chowdhury et al. 2024), de-biased estimator for a
  known per-pair flip rate eps:
      l = [ (1 - eps) * l_dpo(beta*Delta) - eps * l_dpo(-beta*Delta) ] / (1 - 2*eps)
  where l_dpo(z) = -log sigmoid(z). eps -> 0 recovers vanilla DPO.

NOTE (audit): the rDPO normalisation/sign is implemented from the Chowdhury 2024
formulation and is flagged for an external review review against the paper before any paid run.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F

# Smoothing / flip-rate is clipped into [EPS_MIN, 0.5 - EPS_MARGIN] for stability
# (matches theorem assumption A2: eps bounded away from the 0 and 1/2 boundaries).
EPS_MIN: float = 1e-3
EPS_MARGIN: float = 1e-2  # so eps <= 0.49; keeps rDPO's (1 - 2*eps) away from 0


def _as_tensor(
    value: float | Sequence[float] | torch.Tensor,
    *,
    n: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Broadcast a scalar / sequence smoothing value to a length-``n`` 1-D tensor."""
    if isinstance(value, torch.Tensor):
        out = value.to(device=device, dtype=dtype)
    elif isinstance(value, (int, float)):
        out = torch.full((n,), float(value), device=device, dtype=dtype)
    else:
        out = torch.tensor(list(value), device=device, dtype=dtype)
    if out.ndim == 0:
        out = out.expand(n).clone()
    if out.shape[0] != n:
        raise ValueError(f"smoothing length {out.shape[0]} != num_pairs {n}")
    return out


def clip_eps(eps: torch.Tensor) -> torch.Tensor:
    """Clip a smoothing / flip-rate tensor to the stable interval [EPS_MIN, 0.5 - EPS_MARGIN]."""
    return eps.clamp(min=EPS_MIN, max=0.5 - EPS_MARGIN)


# --------------------------------------------------------------------------- #
# Core loss-from-logits functions (logits = beta * Delta). Unit-testable.     #
# --------------------------------------------------------------------------- #
def smoothed_dpo_loss_from_logits(logits: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """Per-pair conservative-DPO (label-smoothed) loss.

    Args:
        logits: shape (N,), beta * Delta_i.
        alpha: shape (N,), per-pair smoothing in [0, 1/2). a=0 -> vanilla DPO.

    Returns:
        Per-pair loss, shape (N,). Numerically stable via ``logsigmoid`` on both tails.
    """
    return -(1.0 - alpha) * F.logsigmoid(logits) - alpha * F.logsigmoid(-logits)


def robust_dpo_loss_from_logits(logits: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
    """Per-pair robust-DPO (Chowdhury 2024) de-biased loss.

    l = [ (1 - eps) * l_dpo(z) - eps * l_dpo(-z) ] / (1 - 2*eps),  l_dpo(z) = -log sigmoid(z).

    Args:
        logits: shape (N,), beta * Delta_i.
        eps: shape (N,), per-pair flip rate, clipped to [EPS_MIN, 0.5 - EPS_MARGIN].

    Returns:
        Per-pair loss, shape (N,).
    """
    eps = clip_eps(eps)
    l_pos = -F.logsigmoid(logits)   # l_dpo(z)
    l_neg = -F.logsigmoid(-logits)  # l_dpo(-z)
    return ((1.0 - eps) * l_pos - eps * l_neg) / (1.0 - 2.0 * eps)


# --------------------------------------------------------------------------- #
# Wrappers matching tinker_cookbook.preference.train_dpo.compute_dpo_loss     #
# signature (four lists of per-example scalar log-prob tensors) + smoothing.  #
# --------------------------------------------------------------------------- #
def _log_ratios(
    chosen_logprobs: list[torch.Tensor],
    rejected_logprobs: list[torch.Tensor],
    chosen_ref_logprobs: list[torch.Tensor],
    rejected_ref_logprobs: list[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    chosen_log_ratio = torch.stack(
        [lp - rlp for lp, rlp in zip(chosen_logprobs, chosen_ref_logprobs, strict=True)]
    )
    rejected_log_ratio = torch.stack(
        [lp - rlp for lp, rlp in zip(rejected_logprobs, rejected_ref_logprobs, strict=True)]
    )
    return chosen_log_ratio, rejected_log_ratio


def _diagnostics(
    chosen_log_ratio: torch.Tensor,
    rejected_log_ratio: torch.Tensor,
    dpo_beta: float,
) -> dict[str, float]:
    """Method-agnostic diagnostics (comparable across all loss variants)."""
    accuracy = (chosen_log_ratio > rejected_log_ratio).float().mean().item()
    chosen_rewards = dpo_beta * chosen_log_ratio
    rejected_rewards = dpo_beta * rejected_log_ratio
    margin = (chosen_rewards - rejected_rewards).mean().item()
    return {
        "accuracy": accuracy,
        "margin": margin,
        "chosen_reward": chosen_rewards.mean().item(),
        "rejected_reward": rejected_rewards.mean().item(),
    }


def compute_cdpo_loss(
    chosen_logprobs: list[torch.Tensor],
    rejected_logprobs: list[torch.Tensor],
    chosen_ref_logprobs: list[torch.Tensor],
    rejected_ref_logprobs: list[torch.Tensor],
    dpo_beta: float,
    alpha: float | Sequence[float] | torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Conservative (label-smoothed) DPO loss. ``alpha`` may be scalar or per-pair.

    Returns ``(loss, metrics)`` like ``compute_dpo_loss``. ``dpo_loss`` in metrics is
    the training objective actually optimised; ``vanilla_dpo_loss`` is the a=0 value
    kept for cross-method comparability.
    """
    chosen_log_ratio, rejected_log_ratio = _log_ratios(
        chosen_logprobs, rejected_logprobs, chosen_ref_logprobs, rejected_ref_logprobs
    )
    logits = dpo_beta * (chosen_log_ratio - rejected_log_ratio)
    alpha_t = clip_eps(
        _as_tensor(alpha, n=logits.shape[0], device=logits.device, dtype=logits.dtype)
    ) if not _is_zero(alpha) else _as_tensor(
        0.0, n=logits.shape[0], device=logits.device, dtype=logits.dtype
    )
    losses = smoothed_dpo_loss_from_logits(logits, alpha_t)
    loss = losses.mean()

    metrics = _diagnostics(chosen_log_ratio, rejected_log_ratio, dpo_beta)
    metrics["dpo_loss"] = loss.item()
    metrics["vanilla_dpo_loss"] = (-F.logsigmoid(logits)).mean().item()
    metrics["mean_alpha"] = alpha_t.mean().item()
    return loss, metrics


def compute_rdpo_loss(
    chosen_logprobs: list[torch.Tensor],
    rejected_logprobs: list[torch.Tensor],
    chosen_ref_logprobs: list[torch.Tensor],
    rejected_ref_logprobs: list[torch.Tensor],
    dpo_beta: float,
    eps: float | Sequence[float] | torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Robust-DPO (Chowdhury 2024) loss. ``eps`` may be scalar or per-pair."""
    chosen_log_ratio, rejected_log_ratio = _log_ratios(
        chosen_logprobs, rejected_logprobs, chosen_ref_logprobs, rejected_ref_logprobs
    )
    logits = dpo_beta * (chosen_log_ratio - rejected_log_ratio)
    eps_t = _as_tensor(eps, n=logits.shape[0], device=logits.device, dtype=logits.dtype)
    losses = robust_dpo_loss_from_logits(logits, eps_t)
    loss = losses.mean()

    metrics = _diagnostics(chosen_log_ratio, rejected_log_ratio, dpo_beta)
    metrics["dpo_loss"] = loss.item()
    metrics["vanilla_dpo_loss"] = (-F.logsigmoid(logits)).mean().item()
    metrics["mean_eps"] = clip_eps(eps_t).mean().item()
    return loss, metrics


def _is_zero(alpha: float | Sequence[float] | torch.Tensor) -> bool:
    """True only for the exact scalar 0.0 (vanilla DPO), so a=0 is not clipped to EPS_MIN."""
    return isinstance(alpha, (int, float)) and float(alpha) == 0.0
