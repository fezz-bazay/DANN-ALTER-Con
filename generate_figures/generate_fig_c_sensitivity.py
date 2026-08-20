"""
Figure (c) — Hyperparameter sensitivity
AUC inter-site vs lambda_max (gamma=5 fixe)
Meme style que l'ancien papier
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

Path("figures").mkdir(exist_ok=True)

N_SEEDS = 5
def sem(std): return std / np.sqrt(N_SEEDS)

# lambda values avec gamma=5
lambdas = [0.01, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20, 0.30, 0.50]
aucs    = [73.25, 73.27, 72.55, 73.33, 73.52, 73.46, 74.14, 72.36, 72.72]

# Baseline ALTER pour reference
baseline_auc = 72.97

fig, ax = plt.subplots(figsize=(8, 5))
fig.patch.set_facecolor("white")
ax.set_facecolor("white")
ax.yaxis.grid(True, color="#E8E8E8", linewidth=0.8, zorder=0)
ax.set_axisbelow(True)

# Baseline ligne horizontale
ax.axhline(y=baseline_auc, color="#4472C4", linewidth=1.5,
           linestyle="--", label="ALTER baseline", zorder=2)

# Courbe sensitivity
ax.plot(lambdas, aucs,
        marker="s", color="#C0392B", linewidth=2.0,
        markersize=7, linestyle="-",
        label="DANN-ALTER-Con (ours)", zorder=4)
ax.fill_between(lambdas,
                [v - 0.5 for v in aucs],
                [v + 0.5 for v in aucs],
                color="#C0392B", alpha=0.10)

# Annotation lambda=0.2 optimal
ax.axvspan(0.18, 0.22, alpha=0.06, color="#555555", zorder=0)
best_idx = aucs.index(max(aucs))
ax.annotate(f"$\\lambda$=0.2\n(AUC={max(aucs):.2f}%)",
            xy=(0.20, max(aucs)),
            xytext=(0.32, 73.0),
            fontsize=13, color="#555555",
            ha="center", va="bottom",
            arrowprops=dict(arrowstyle="->",
                           color="#AAAAAA", lw=1.0))

ax.set_xlabel("Adversarial weight $\\lambda$", fontsize=20)
ax.set_ylabel("Inter-site AUC (%)", fontsize=20)
ax.set_xlim(-0.02, 0.55)
ax.set_ylim(71.0, 75.5)
ax.set_xticks(lambdas)
ax.set_xticklabels([str(l) for l in lambdas], rotation=30, ha="right")
ax.tick_params(axis="both", labelsize=13)
ax.legend(fontsize=14, loc="upper right",
          frameon=True, framealpha=1.0,
          edgecolor="#CCCCCC")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color("#CCCCCC")
ax.spines["bottom"].set_color("#CCCCCC")

plt.tight_layout()
plt.savefig("figures/fig_c_sensitivity.pdf", dpi=300, bbox_inches="tight")
plt.savefig("figures/fig_c_sensitivity.png", dpi=300, bbox_inches="tight")
print("Figure (c) sauvegardee!")
