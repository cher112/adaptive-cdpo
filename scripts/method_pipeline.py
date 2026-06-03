#!/usr/bin/env python3
"""Fig 1 — method pipeline: preference pairs -> per-pair ambiguity estimate ε̂_i ->
per-pair adaptive smoothing α_i=ε̂_i (vs one global α=ε̄) -> fine-tune -> held-out Brier risk.
Academic style: Times+STIX, Okabe-Ito, white bg, thin borders, no chart-junk."""
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "savefig.dpi": 300,
})
HEAD, BLUE, GREEN, GREY = "#1F3B66", "#0072B2", "#009E73", "#555555"

fig, ax = plt.subplots(figsize=(7.2, 1.85))
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

def box(cx, cy, w, h, text, edge=GREY, face="white", lw=1.0, fw="normal", fs=9.2):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.004,rounding_size=0.02", linewidth=lw, edgecolor=edge,
        facecolor=face, mutation_aspect=0.35))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, color="#111", weight=fw)

def arrow(x0, x1, y=0.55):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=11,
        lw=1.0, color=GREY, shrinkA=1, shrinkB=1))

xs = [0.105, 0.345, 0.625, 0.895]
box(xs[0], 0.55, 0.19, 0.42, "Preference\npairs $(x,a{\\succ}b)$")
box(xs[1], 0.55, 0.235, 0.42, "Per-pair ambiguity\n$\\widehat{\\varepsilon}_i$ estimator")
box(xs[2], 0.55, 0.245, 0.50, "Adaptive cDPO\n$\\alpha_i=\\widehat{\\varepsilon}_i$",
    edge=GREEN, face=(0.0, 0.62, 0.45, 0.07), lw=1.6, fw="bold")
box(xs[3], 0.55, 0.18, 0.42, "Held-out\nBrier risk $L(\\cdot)$")
for a, b in zip(xs[:-1], xs[1:]):
    arrow(a + 0.10, b - 0.10)
# baseline contrast note under the adaptive box
ax.text(xs[2], 0.14, "baseline — uniform cDPO: one global $\\alpha=\\bar\\varepsilon$",
        ha="center", va="center", fontsize=7.6, color=GREY, style="italic")

fig.savefig("method_pipeline.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.05)
fig.savefig("method_pipeline.pdf", facecolor="white", bbox_inches="tight", pad_inches=0.05)
print("wrote method_pipeline.png / .pdf")
