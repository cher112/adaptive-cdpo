"""Local, zero-cost correctness tests for cdpo_lib (pure torch; no Tinker/GPU/network).

Run:  <project>/.venv/bin/python src/test_cdpo_lib.py

Verifies the *math* of the method core before any paid Tinker/Modal run:
  T1  cDPO(alpha=0) is exactly vanilla DPO.
  T2  real gradient descent on cDPO converges to sigmoid(beta*Delta*) = 1 - alpha
      (theorem assumption A3), scalar and per-pair.
  T3  rDPO de-biasing identity:  E_flip[l_rDPO(observed)] = l_DPO(clean), exact.
  T4  numerical stability at extreme logits (no NaN/Inf).
  T5  shape / per-pair plumbing (mean_alpha, mean_eps) in the list-based wrappers.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from cdpo_lib import (
    compute_cdpo_loss,
    compute_rdpo_loss,
    robust_dpo_loss_from_logits,
    smoothed_dpo_loss_from_logits,
)

torch.manual_seed(0)
ATOL = 1e-4


def _ok(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}")
    if not cond:
        raise AssertionError(name)


def test_cdpo_alpha0_is_vanilla() -> None:
    print("T1  cDPO(alpha=0) == vanilla DPO")
    logits = torch.linspace(-8, 8, 33)
    smoothed = smoothed_dpo_loss_from_logits(logits, torch.zeros_like(logits))
    vanilla = -F.logsigmoid(logits)
    _ok("alpha=0 matches -logsigmoid", torch.allclose(smoothed, vanilla, atol=1e-7),
        f"max|diff|={ (smoothed - vanilla).abs().max().item():.2e}")


def test_cdpo_optimum_q_equals_1_minus_alpha() -> None:
    print("T2  GD optimum: sigmoid(beta*Delta*) = 1 - alpha  (theorem A3)")
    beta = 1.0
    # scalar case, finite optima (alpha > 0)
    for alpha in (0.1, 0.3, 0.45):
        delta = torch.zeros(1, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=0.05)
        for _ in range(4000):
            opt.zero_grad()
            loss = smoothed_dpo_loss_from_logits(beta * delta, torch.tensor([alpha])).mean()
            loss.backward()
            opt.step()
        q = torch.sigmoid(beta * delta).item()
        _ok(f"alpha={alpha}: q->1-alpha", abs(q - (1 - alpha)) < 1e-3, f"q={q:.4f}, target={1-alpha:.4f}")

    # per-pair case: each Delta_i must converge to its own 1 - alpha_i
    alphas = torch.tensor([0.05, 0.2, 0.4, 0.49])
    delta = torch.zeros(len(alphas), requires_grad=True)
    opt = torch.optim.Adam([delta], lr=0.05)
    for _ in range(6000):
        opt.zero_grad()
        smoothed_dpo_loss_from_logits(beta * delta, alphas).mean().backward()
        opt.step()
    q = torch.sigmoid(beta * delta)
    _ok("per-pair q->1-alpha_i", torch.allclose(q, 1 - alphas, atol=2e-3),
        f"q={[round(v,3) for v in q.tolist()]}, target={[round(v,3) for v in (1-alphas).tolist()]}")


def test_rdpo_debiasing_identity() -> None:
    print("T3  rDPO de-biasing: E_flip[l_rDPO(obs)] = l_DPO(clean), exact")
    z = torch.linspace(-6, 6, 25)
    max_err = 0.0
    for eps in (0.05, 0.1, 0.2, 0.3, 0.45):
        e = torch.full_like(z, eps)
        lhs = (1 - e) * robust_dpo_loss_from_logits(z, e) + e * robust_dpo_loss_from_logits(-z, e)
        rhs = -F.logsigmoid(z)  # clean DPO loss
        max_err = max(max_err, (lhs - rhs).abs().max().item())
    _ok("identity holds across eps grid", max_err < 1e-4, f"max|diff|={max_err:.2e}")


def test_numerical_stability() -> None:
    print("T4  numerical stability at extreme logits")
    logits = torch.tensor([-60.0, -30.0, 0.0, 30.0, 60.0])
    s = smoothed_dpo_loss_from_logits(logits, torch.full_like(logits, 0.3))
    r = robust_dpo_loss_from_logits(logits, torch.full_like(logits, 0.3))
    _ok("cDPO finite", torch.isfinite(s).all().item())
    _ok("rDPO finite", torch.isfinite(r).all().item())


def test_list_wrappers_and_per_pair_plumbing() -> None:
    print("T5  list-based wrappers + per-pair plumbing")
    n = 4
    # build per-pair scalar log-probs so chosen_log_ratio - rejected_log_ratio is known
    chosen_lp = [torch.tensor(1.0, requires_grad=True) for _ in range(n)]
    rejected_lp = [torch.tensor(0.0, requires_grad=True) for _ in range(n)]
    chosen_ref = [torch.tensor(0.0) for _ in range(n)]
    rejected_ref = [torch.tensor(0.0) for _ in range(n)]

    alpha = [0.05, 0.1, 0.2, 0.4]
    loss, m = compute_cdpo_loss(chosen_lp, rejected_lp, chosen_ref, rejected_ref, dpo_beta=0.1, alpha=alpha)
    _ok("cDPO loss is finite scalar", torch.isfinite(loss).all().item() and loss.ndim == 0)
    _ok("cDPO mean_alpha correct", abs(m["mean_alpha"] - sum(alpha) / n) < ATOL, f"mean_alpha={m['mean_alpha']:.4f}")
    _ok("cDPO accuracy=1 (chosen>rejected)", abs(m["accuracy"] - 1.0) < ATOL)
    loss.backward()  # gradient flows back to policy log-probs
    _ok("cDPO grad flows", chosen_lp[0].grad is not None)

    loss_r, mr = compute_rdpo_loss(chosen_lp, rejected_lp, chosen_ref, rejected_ref, dpo_beta=0.1, eps=0.1)
    _ok("rDPO loss is finite scalar", torch.isfinite(loss_r).all().item() and loss_r.ndim == 0)
    _ok("rDPO mean_eps correct", abs(mr["mean_eps"] - 0.1) < ATOL, f"mean_eps={mr['mean_eps']:.4f}")

    # uniform cDPO with alpha=eps_bar should differ from vanilla (alpha=0)
    l0, _ = compute_cdpo_loss(chosen_lp, rejected_lp, chosen_ref, rejected_ref, dpo_beta=0.1, alpha=0.0)
    lu, _ = compute_cdpo_loss(chosen_lp, rejected_lp, chosen_ref, rejected_ref, dpo_beta=0.1, alpha=0.25)
    _ok("uniform cDPO != vanilla", abs(l0.item() - lu.item()) > 1e-4, f"vanilla={l0.item():.5f}, uniform={lu.item():.5f}")


def main() -> None:
    print("=" * 64)
    print("cdpo_lib local correctness tests (pure torch, no Tinker/GPU)")
    print("=" * 64)
    test_cdpo_alpha0_is_vanilla()
    test_cdpo_optimum_q_equals_1_minus_alpha()
    test_rdpo_debiasing_identity()
    test_numerical_stability()
    test_list_wrappers_and_per_pair_plumbing()
    print("=" * 64)
    print("ALL TESTS PASSED")
    print("=" * 64)


if __name__ == "__main__":
    main()
