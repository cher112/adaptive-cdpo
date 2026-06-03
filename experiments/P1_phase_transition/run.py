#!/usr/bin/env python3
"""P1 — Phase-transition verification of the estimator-error-aware adaptive smoothing theorem (proof plan v3).

Theorem (Brier, binary-comparison population):
    L(uniform e_bar) - L(adaptive e_hat) = Var_i(eps_i) - delta_N,
    delta_N = mean_i (e_hat_i - eps_i)^2  (estimator MSE).
    => adaptive beats uniform  iff  Var(eps) > delta_N.

Pure stdlib (no numpy/scipy/torch/GPU/network). Modes: smoke | full.
"""
import math
import random
import statistics
import json
import sys


def sigmoid(x):
    # numerically stable
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def gen_eps(N, var_target, eps_min=0.02, eps_max=0.5, seed=0):
    """Two-point mixture {eps_min, eps_max} with proportion r chosen to hit Var target.
    mean = r*hi + (1-r)*lo ; Var = r(1-r)(hi-lo)^2. Solve r(1-r)=v/(hi-lo)^2."""
    rng = random.Random(seed)
    hi, lo = eps_max, eps_min
    span2 = (hi - lo) ** 2
    maxvar = 0.25 * span2
    v = min(var_target, maxvar * 0.999)
    disc = 1.0 - 4.0 * v / span2
    r = 0.5 * (1.0 - math.sqrt(max(disc, 0.0)))  # proportion of hi
    return [hi if rng.random() < r else lo for _ in range(N)]


def brier(qs, ps):
    return statistics.fmean((q - p) ** 2 for q, p in zip(qs, ps))


def train_cdpo_pair(alpha, lr=0.2, steps=400):
    """Real GD on a single binary-comparison cDPO loss (NOT plugging in the closed-form).
    cDPO loss(Delta) = -(1-a)*log sigma(Delta) - a*log sigma(-Delta);
    d/dDelta = sigma(Delta) - (1-a). Optimum: sigma(Delta*) = 1-a."""
    d = 0.0
    for _ in range(steps):
        d -= lr * (sigmoid(d) - (1.0 - alpha))
    return sigmoid(d)


def experiment(N, var_target, sigma_est, seed=0, trained=False, eps_min=0.02):
    rng = random.Random(seed * 100003 + 7)
    eps = gen_eps(N, var_target, eps_min=eps_min, seed=seed)
    ebar = statistics.fmean(eps)
    var = statistics.pvariance(eps)
    ps = [1.0 - e for e in eps]
    # estimator: e_hat = clip(eps + Normal(0, sigma_est), [eps_min, 0.5])
    ehat = [min(0.5, max(eps_min, e + rng.gauss(0.0, sigma_est))) for e in eps]
    delta_N = statistics.fmean((eh - e) ** 2 for eh, e in zip(ehat, eps))
    if trained:
        q_uni = [train_cdpo_pair(ebar)] * N
        q_ada = [train_cdpo_pair(eh) for eh in ehat]
    else:
        q_uni = [1.0 - ebar] * N
        q_ada = [1.0 - eh for eh in ehat]
    L_uni = brier(q_uni, ps)
    L_ada = brier(q_ada, ps)
    return {
        "N": N, "var_target": var_target, "sigma_est": sigma_est, "seed": seed,
        "var_eps": var, "delta_N": delta_N,
        "L_uniform": L_uni, "L_adaptive": L_ada,
        "gain_emp": L_uni - L_ada,            # empirical L(uniform)-L(adaptive)
        "gain_theory": var - delta_N,          # theorem prediction
        "adaptive_wins": L_ada < L_uni,
        "theory_predicts_win": var > delta_N,
    }


def smoke():
    print("=== SMOKE (N=100, trained GD) ===")
    out = []
    for vt in (0.005, 0.02):
        for se in (0.05, 0.15):
            out.append(experiment(100, vt, se, seed=0, trained=True))
    print(json.dumps(out, indent=2))
    print("\n=== population theorem check (closed-form, N=2000) ===")
    max_err = 0.0
    for vt in (0.005, 0.02):
        for se in (0.05, 0.15):
            r = experiment(2000, vt, se, seed=1, trained=False)
            err = abs(r["gain_emp"] - r["gain_theory"])
            max_err = max(max_err, err)
            print(f"  vt={vt:<6} se={se:<5} var={r['var_eps']:.4f} dN={r['delta_N']:.4f} "
                  f"|emp-theory|={err:.2e}")
    print(f"\n  GD convergence: train(alpha=0.3) -> q={train_cdpo_pair(0.3):.4f} (target 1-a=0.700)")
    print(f"  max |emp-theory| over grid = {max_err:.2e}  (PASS if < 1e-9)")


def full():
    """Phase-transition grid + multi-seed; verify sign(gain) flips at Var = delta_N (~ sigma_est^2)."""
    results = []
    var_grid = [0.0, 0.002, 0.005, 0.01, 0.02, 0.04]
    sigma_grid = [0.0, 0.05, 0.1, 0.15, 0.2]
    seeds = list(range(20))
    for vt in var_grid:
        for se in sigma_grid:
            wins = 0
            gains_emp, gains_th = [], []
            for s in seeds:
                r = experiment(4000, vt, se, seed=s, trained=False)
                wins += int(r["adaptive_wins"])
                gains_emp.append(r["gain_emp"])
                gains_th.append(r["gain_theory"])
            results.append({
                "var_target": vt, "sigma_est": se,
                "win_rate": wins / len(seeds),
                "mean_gain_emp": statistics.fmean(gains_emp),
                "mean_gain_theory": statistics.fmean(gains_th),
                "predict_win": (statistics.fmean([experiment(4000, vt, se, seed=s)["var_eps"] for s in seeds[:3]]) > se * se),
            })
    print(json.dumps(results, indent=2))
    # phase-transition summary: adaptive should win when var_eps > sigma_est^2
    print("\n=== phase transition (win_rate; expect ~1 above Var>sigma^2, ~0 below) ===")
    print("var_target \\ sigma_est:", sigma_grid)
    for vt in var_grid:
        row = [next(r["win_rate"] for r in results if r["var_target"] == vt and r["sigma_est"] == se) for se in sigma_grid]
        print(f"  {vt:<7}", ["%.2f" % x for x in row])
    # theorem fidelity
    max_err = max(abs(r["mean_gain_emp"] - r["mean_gain_theory"]) for r in results)
    print(f"\n  max |mean_gain_emp - mean_gain_theory| = {max_err:.2e} (PASS if < 1e-3)")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    {"smoke": smoke, "full": full}[mode]()
