#!/usr/bin/env python3
"""Concept figure (graphical abstract) for the TMI research plan.
Academic style: Times + STIX math, Okabe-Ito muted palette, white background,
thin borders, no chart-junk. Panels: (a) method schematic, (b) phase-transition
result; a four-element strip (Background/Purpose/Methodology/Outcomes) below."""
import matplotlib as mpl
mpl.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.linewidth": 0.9,
    "savefig.dpi": 300,
})

HEAD = "#1F3B66"   # dark navy: titles, rules, headers
BLUE = "#0072B2"   # Okabe-Ito blue: the identity line
GREEN = "#009E73"  # adaptive-wins
VERM = "#D55E00"   # uniform-wins
GREY = "#555555"   # box edges / arrows

fig = plt.figure(figsize=(7.4, 7.4), facecolor="white")

# ---------------- title ----------------
fig.text(0.5, 0.962, "When Does Preference Optimization Distort LLM Reasoning, and Can We Predict It?",
         ha="center", va="center", fontsize=14.5, color=HEAD, weight="bold")
fig.text(0.5, 0.935, r"Per-pair, ambiguity-aware smoothing for DPO/RLHF  $\cdot$  adaptive conservative-DPO",
         ha="center", va="center", fontsize=10, color="#444444", style="italic")

# ================ panel (a): method schematic ================
axs = fig.add_axes([0.035, 0.475, 0.46, 0.40]); axs.set_xlim(0, 1); axs.set_ylim(0, 1); axs.axis("off")
fig.text(0.045, 0.885, "(a)", fontsize=11, weight="bold", color=HEAD)

def box(ax, cx, cy, w, h, text, edge=GREY, face="white", lw=1.0, fs=9.2, fw="normal"):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.006,rounding_size=0.018", linewidth=lw,
        edgecolor=edge, facecolor=face, mutation_aspect=0.6))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, color="#1a1a1a", weight=fw)

def arrow(ax, p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11,
        lw=1.0, color=GREY, shrinkA=2, shrinkB=2))

box(axs, 0.5, 0.86, 0.94, 0.19, "Preference data\npairs with per-pair ambiguity  $\\widehat{\\varepsilon}$")
box(axs, 0.265, 0.50, 0.46, 0.20, "Uniform smoothing\nsingle $\\alpha$ for every pair")
box(axs, 0.735, 0.50, 0.46, 0.20, "Adaptive cDPO\n$\\alpha_i=\\widehat{\\varepsilon}_i$  per pair",
    edge=GREEN, face=(0.0, 0.62, 0.45, 0.07), lw=1.5, fw="bold")
box(axs, 0.5, 0.13, 0.74, 0.165, "Brier preference risk  $L(\\cdot)$")
arrow(axs, (0.40, 0.765), (0.30, 0.605)); arrow(axs, (0.60, 0.765), (0.70, 0.605))
arrow(axs, (0.265, 0.395), (0.42, 0.215)); arrow(axs, (0.735, 0.395), (0.58, 0.215))

# ================ panel (b): phase-transition result ================
axp = fig.add_axes([0.605, 0.545, 0.36, 0.275])
fig.text(0.55, 0.885, "(b)", fontsize=11, weight="bold", color=HEAD)
var = 0.12; x = np.linspace(0, 0.25, 200); D = var - x
axp.axvspan(0, var, color=GREEN, alpha=0.10, lw=0)
axp.axvspan(var, 0.25, color=VERM, alpha=0.10, lw=0)
axp.axhline(0, color="#888888", lw=0.8, zorder=1)
axp.axvline(var, color="#888888", lw=0.9, ls=(0, (4, 3)), zorder=1)
axp.plot(x, D, color=BLUE, lw=2.0, zorder=3)
axp.scatter([var], [0], s=24, color=BLUE, zorder=4)
axp.annotate(r"$\mathrm{Var}(\varepsilon)=\delta_N$", xy=(var, 0), xytext=(var + 0.005, 0.082),
             fontsize=8.6, color="#222222")
axp.text(0.026, 0.045, "adaptive\nwins", color=GREEN, fontsize=8.8, weight="bold", va="center")
axp.text(0.205, -0.104, "uniform\nwins", color=VERM, fontsize=8.8, weight="bold", va="center", ha="center")
axp.set_xlabel(r"$\delta_N$   (estimator error)", fontsize=9.5)
axp.set_ylabel(r"$D = L_{\mathrm{uniform}} - L_{\mathrm{adaptive}}$", fontsize=9.5)
axp.set_title(r"adaptive $\succ$ uniform  $\Leftrightarrow$  $\mathrm{Var}(\varepsilon)>\delta_N$",
              fontsize=9.6, color=HEAD, pad=5)
axp.set_xlim(0, 0.25); axp.set_ylim(-0.145, 0.145)
axp.set_xticks([0, 0.12, 0.25]); axp.set_xticklabels(["0", r"$\mathrm{Var}(\varepsilon)$", ""])
axp.set_yticks([-0.1, 0, 0.1]); axp.tick_params(labelsize=8)
for s in ("top", "right"):
    axp.spines[s].set_visible(False)

# ================ four-element strip ================
cols = [
    ("BACKGROUND", "DPO/RLHF smooths every pair\nequally, yet pair quality varies\nfrom clean to coin-flip, and\nsuch training reshapes reasoning."),
    ("PURPOSE", "Predict, falsifiably, when per-\npair ambiguity-aware smoothing\nbeats uniform treatment of\nall preference pairs."),
    ("METHODOLOGY", "Adaptive cDPO; placebo controls\n(shuffled / level-matched);\nregime sweep: convergent model\nvs shared-parameter LoRA."),
    ("EXPECTED OUTCOMES", "Calibration-aware $\\delta_N$ estimator;\na transfer-boundary law; and\nreasoning evaluation at scale\n(benchmarks, seeds, CIs)."),
]
xc = [0.155, 0.385, 0.615, 0.845]; half = 0.105
y_rule, y_head, y_body = 0.430, 0.400, 0.358
for (head, body), cx in zip(cols, xc):
    fig.add_artist(plt.Line2D([cx - half, cx + half], [y_rule, y_rule],
                   color=HEAD, lw=1.4, solid_capstyle="butt"))
    fig.text(cx, y_head, head, ha="center", va="center", fontsize=9.6, weight="bold", color=HEAD)
    fig.text(cx, y_body, body, ha="center", va="top", fontsize=8.7, color="#1a1a1a", linespacing=1.45)

fig.savefig("concept_fig.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.08)
fig.savefig("concept_fig.pdf", facecolor="white", bbox_inches="tight", pad_inches=0.08)
print("wrote concept_fig.png / .pdf")
