"""
Figure (a) — Generalization gap v2
2 courbes : Intra-site AUC vs Inter-site AUC pour DANN-ALTER+Con
Sans fleche/annotation N=7, legende en haut a droite
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

Path("figures").mkdir(exist_ok=True)

N_SEEDS = 5
def sem(std): return std / np.sqrt(N_SEEDS)

N_values = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]

# Intra-site = Best Val AUC sur TRINITY pour DANN+Con
intra_auc = [80.18, 78.36, 82.55, 75.82, 76.91, 82.36, 83.82, 78.55, 76.91, 74.55, 82.00]
intra_std = [3.0] * len(N_values)
intra_sem = [sem(s) for s in intra_std]

# Inter-site = AUC moyen sur sites target pour DANN+Con
inter_auc = [70.23, 71.78, 71.34, 70.65, 70.83, 74.77, 73.40, 72.31, 71.19, 72.40, 75.17]
inter_std = [7.75, 8.72, 9.40, 9.91, 9.51, 8.03, 7.64, 8.11, 7.98, 10.02, 9.47]
inter_sem = [sem(s) for s in inter_std]

fig, ax = plt.subplots(figsize=(8, 5.5))
fig.patch.set_facecolor("white")
ax.set_facecolor("white")
ax.yaxis.grid(True, color="#E8E8E8", linewidth=0.8, zorder=0)
ax.set_axisbelow(True)

# Intra-site (rouge plein)
ax.errorbar(N_values, intra_auc, yerr=intra_sem,
            marker="o", color="#C0392B", linewidth=2.0,
            markersize=7, capsize=4, capthick=1.5, elinewidth=1.5,
            linestyle="-", label="Intra-site AUC (source sites)", zorder=4)
ax.fill_between(N_values,
                [v-e for v,e in zip(intra_auc, intra_sem)],
                [v+e for v,e in zip(intra_auc, intra_sem)],
                color="#C0392B", alpha=0.12)

# Inter-site (bleu pointille)
ax.errorbar(N_values, inter_auc, yerr=inter_sem,
            marker="s", color="#4472C4", linewidth=2.0,
            markersize=7, capsize=4, capthick=1.5, elinewidth=1.5,
            linestyle="--", label="Inter-site AUC (unseen sites)", zorder=3)
ax.fill_between(N_values,
                [v-e for v,e in zip(inter_auc, inter_sem)],
                [v+e for v,e in zip(inter_auc, inter_sem)],
                color="#4472C4", alpha=0.12)

ax.set_xlabel("Number of training sites (N)", fontsize=20)
ax.set_ylabel("AUC (%)", fontsize=20)
ax.set_xlim(1.5, 12)
ax.set_ylim(65, 92)
ax.set_xticks(N_values)
ax.tick_params(axis="both", labelsize=15)
ax.legend(fontsize=16, loc="upper right",
          frameon=True, framealpha=1.0,
          edgecolor="#CCCCCC")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color("#CCCCCC")
ax.spines["bottom"].set_color("#CCCCCC")

plt.tight_layout()
plt.savefig("figures/fig_a_generalization_gap.pdf", dpi=300, bbox_inches="tight")
plt.savefig("figures/fig_a_generalization_gap.png", dpi=300, bbox_inches="tight")
print("Figure (a) sauvegardee!")
