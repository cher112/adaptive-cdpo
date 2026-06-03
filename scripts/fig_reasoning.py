#!/usr/bin/env python3
"""Fig 4 — reasoning (GSM8K) lifts above baseline only under reasoning-relevant preferences.
Math-preference fine-tuning of Llama-3.1-8B (seed-averaged GSM8K): vanilla 0.878 / uniform 0.860 /
adaptive 0.865, all above the general-helpfulness baseline (0.845, identical across methods, shown as
a reference line rather than three redundant bars). Methods sit within sampling error of each other.
Restrained, cohesive palette; Times+STIX; white background."""
import matplotlib as mpl
mpl.use("Agg")
import numpy as np
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "axes.linewidth": 0.9, "savefig.dpi": 300,
})
HEAD, GREY = "#1F3B66", "#555555"
methods = ["vanilla", "uniform", "adaptive"]
vals = [0.878, 0.860, 0.865]
err = 0.025
BASE = 0.845
# cohesive, desaturated palette (steel / teal / sage) — distinct but harmonious
cols = ["#6E8CA0", "#3E7C8C", "#5B9A6B"]

fig, ax = plt.subplots(figsize=(5.0, 3.3))
x = np.arange(3)
ax.bar(x, vals, 0.62, color=cols, edgecolor="white", linewidth=0.8, zorder=3,
       yerr=err, capsize=4, error_kw=dict(lw=0.9, ecolor=GREY, zorder=4))
for xi, v in zip(x, vals):
    ax.text(xi, v + err + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, color="#222")

# general-helpfulness baseline as a reference line (replaces the 3 redundant identical bars)
ax.axhline(BASE, color=GREY, lw=1.0, ls=(0, (5, 3)), zorder=2)
ax.text(-0.62, BASE + 0.001, "0.845", ha="left", va="bottom", fontsize=7.5, color=GREY)

ax.set_xticks(x); ax.set_xticklabels(methods, fontsize=10)
ax.set_xlabel("math-preference fine-tuning", fontsize=10)
ax.set_ylabel("GSM8K accuracy", fontsize=10)
ax.set_ylim(0.82, 0.915); ax.set_xlim(-0.65, 2.55)
ax.set_yticks([0.82, 0.84, 0.86, 0.88, 0.90])
ax.set_title("Reasoning rises above baseline only under math preferences; methods within error",
             fontsize=9.2, color=HEAD, pad=7)
ax.tick_params(labelsize=8.5)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
# (caption detail moved to the docx Figure 4 caption to avoid overlapping the x-axis label)
fig.savefig("fig_reasoning.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.06)
fig.savefig("fig_reasoning.pdf", facecolor="white", bbox_inches="tight", pad_inches=0.06)
print("wrote fig_reasoning.png / .pdf")
