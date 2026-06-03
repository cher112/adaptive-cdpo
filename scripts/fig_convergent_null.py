#!/usr/bin/env python3
"""Fig 3 — the theory-practice contrast on ONE axes (the pilot's central finding).
D = L(uniform) - L(adaptive) vs injected estimator noise sigma, two regimes overlaid:
  - convergent per-pair model on REAL UltraFeedback eps_hat (Var=0.0158): D = Var - delta_N(sigma)
    sweeps from positive through zero to negative -> the predicted phase transition is realized
    (the advantage flips sign at Var(eps)=delta_N).
  - shared-parameter LoRA (Llama-3.1-8B): D stays flat-positive (~+0.005) for every sigma -> the
    predicted flip never happens, because one low-rank update cannot realise many per-pair targets.
The contrast IS the result: the theorem holds where its convergence assumption holds and attenuates
under shared-parameter practice. Real pilot numbers (convergent table from real eps_hat; LoRA from the
c2 sigma-sweep summary.json, seed-averaged; uniform baseline brier_vs_soft = 0.0446)."""
import matplotlib as mpl
mpl.use("Agg")
import numpy as np
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "axes.linewidth": 0.9, "savefig.dpi": 300,
})
HEAD, BLUE, VERM, GREEN, GREY = "#1F3B66", "#0072B2", "#D55E00", "#2E8B57", "#555555"

# convergent regime: D = Var - delta_N(sigma), Var=0.0158 (real held-out eps_hat)
cs = np.array([0.00, 0.05, 0.10, 0.123, 0.15, 0.20, 0.30])
cD = np.array([0.0158, 0.0136, 0.0080, 0.0047, 0.0005, -0.0060, -0.0194])
# shared-parameter LoRA: D = 0.0446 - adaptive_c2(sigma)  (c2 sigma-sweep, seed-avg)
ls = np.array([0.00, 0.03, 0.06, 0.10, 0.15, 0.20, 0.30])
lD = np.array([0.0049, 0.0058, 0.0062, 0.0061, 0.0062, 0.0061, 0.0053])
sx = 0.154  # convergent zero-crossing (Var = delta_N)

fig, ax = plt.subplots(figsize=(6.0, 3.5))
ax.axhspan(0, 0.022, color=GREEN, alpha=0.05, lw=0)
ax.axhspan(-0.024, 0, color=VERM, alpha=0.05, lw=0)
ax.axhline(0, color="#888888", lw=0.8, zorder=1)

ax.plot(cs, cD, "o-", color=BLUE, lw=1.8, ms=5, zorder=4,
        label="convergent per-pair model (real $\\widehat{\\varepsilon}$)")
ax.plot(ls, lD, "s--", color=VERM, lw=1.8, ms=4.5, zorder=4,
        label="shared-parameter LoRA (Llama-3.1-8B)")
ax.scatter([sx], [0], s=42, facecolor="white", edgecolor=BLUE, linewidth=1.4, zorder=5)
ax.annotate(r"$\mathrm{Var}(\varepsilon)=\delta_N$", xy=(sx, 0), xytext=(sx - 0.012, 0.0042),
            fontsize=8.6, color=HEAD, ha="right")

# curve labels, kept clear of the lines (white bbox so no line cuts through the text)
_lbl = dict(fontsize=8.3, ha="center", va="center", weight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.9))
ax.text(0.252, -0.0188, "theorem holds:\nadvantage flips sign", color=BLUE, **_lbl)
ax.text(0.165, 0.0130, "no transition\n(A3 violated)", color=VERM, **_lbl)

ax.set_xlabel(r"injected estimator noise  $\sigma$", fontsize=10)
ax.set_ylabel(r"$D = L_{\mathrm{uniform}} - L_{\mathrm{adaptive}}$   ($D>0$: adaptive better)", fontsize=9.5)
ax.set_title("The phase transition holds in the convergent regime, but attenuates under shared-parameter LoRA",
             fontsize=9.2, color=HEAD, pad=7)
ax.set_xlim(-0.012, 0.31); ax.set_ylim(-0.0245, 0.020)
ax.set_xticks([0, 0.1, 0.2, 0.3]); ax.tick_params(labelsize=8.5)
ax.legend(frameon=False, fontsize=8.2, loc="lower left", handlelength=1.8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.savefig("fig_convergent_null.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.06)
fig.savefig("fig_convergent_null.pdf", facecolor="white", bbox_inches="tight", pad_inches=0.06)
print("wrote fig_convergent_null.png / .pdf")
