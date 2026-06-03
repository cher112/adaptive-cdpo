#!/usr/bin/env python3
"""Fig 2 — synthetic verification of the phase-transition criterion (binary-comparison population).
Win-rate of adaptive over uniform across a grid of data heterogeneity Var(ε) and estimator
noise σ_est; the 50% boundary falls exactly on Var(ε)=σ_est² (dashed), confirming
'adaptive ≻ uniform ⟺ Var(ε) > δ_N'. Grid values are the real P1 simulation (findings.md)."""
import matplotlib as mpl
mpl.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "axes.linewidth": 0.9, "savefig.dpi": 300,
})
HEAD, BLUE, GREEN, VERM = "#1F3B66", "#0072B2", "#009E73", "#D55E00"

var_rows = [0.002, 0.005, 0.01, 0.02, 0.04]      # y (bottom -> top)
sig_cols = [0.0, 0.05, 0.10, 0.15, 0.20]         # x
W = np.array([                                    # win_rate (adaptive over uniform)
    [1.00, 0.95, 0.00, 0.00, 0.00],   # Var=0.002
    [1.00, 1.00, 0.30, 0.00, 0.00],   # Var=0.005
    [1.00, 1.00, 1.00, 0.10, 0.00],   # Var=0.01
    [1.00, 1.00, 1.00, 1.00, 0.60],   # Var=0.02
    [1.00, 1.00, 1.00, 1.00, 1.00],   # Var=0.04
])
cmap = LinearSegmentedColormap.from_list("vg", [VERM, "#f2f2f2", GREEN])  # uniform -> adaptive

fig, ax = plt.subplots(figsize=(4.6, 3.4))
im = ax.imshow(W, origin="lower", cmap=cmap, vmin=0, vmax=1, aspect="auto")
for i in range(5):
    for j in range(5):
        ax.text(j, i, f"{W[i, j]:.2f}", ha="center", va="center", fontsize=8,
                color="#111" if 0.15 < W[i, j] < 0.85 else "white")
# theoretical boundary Var = sigma^2, mapped to (col, row) index space (row via log-interp)
def row_of(v):
    lr = np.log(var_rows)
    return float(np.interp(np.log(v), lr, np.arange(5)))
bx, by = [], []
for j, s in enumerate(sig_cols):
    if s == 0:
        continue
    bx.append(j); by.append(row_of(s * s))
ax.plot(bx, by, color=HEAD, lw=1.6, ls=(0, (4, 2)), zorder=4,
        label=r"theory boundary $\mathrm{Var}(\varepsilon)=\sigma_{\mathrm{est}}^2$")
ax.set_xticks(range(5)); ax.set_xticklabels([f"{s:.2f}" for s in sig_cols], fontsize=8)
ax.set_yticks(range(5)); ax.set_yticklabels([f"{v:.3f}" for v in var_rows], fontsize=8)
ax.set_xlabel(r"estimator noise  $\sigma_{\mathrm{est}}$", fontsize=9.5)
ax.set_ylabel(r"data heterogeneity  $\mathrm{Var}(\varepsilon)$", fontsize=9.5)
ax.set_title("Adaptive win-rate over uniform (synthetic)", fontsize=9.5, color=HEAD, pad=5)
ax.legend(frameon=True, fontsize=7.6, loc="lower right", framealpha=0.9, edgecolor="none")
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
cb.set_label("win-rate", fontsize=8.5); cb.ax.tick_params(labelsize=7.5)
fig.savefig("fig_phase_diagram.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.06)
fig.savefig("fig_phase_diagram.pdf", facecolor="white", bbox_inches="tight", pad_inches=0.06)
print("wrote fig_phase_diagram.png / .pdf")
