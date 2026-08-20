"""
Figure (b) — Scaling with training sites v2
2 courbes : ALTER baseline vs DANN-ALTER+Con
Sans fleche/annotation, legende en haut a droite
Label DANN-ALTER+Con sans lambda/alpha
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

Path("figures").mkdir(exist_ok=True)

N_SEEDS = 5
def sem(std): return std / np.sqrt(N_SEEDS)

# ALTER baseline N=2 a 11
N_alter = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
alter_auc = [71.24, 72.32, 72.04, 72.10, 72.79, 74.24, 74.07, 72.30, 72.19, 73.43, 75.79]
alter_std = [7.87, 8.44, 9.08, 9.65, 9.03, 8.28, 7.14, 8.76, 7.87, 8.15, 7.73]
alter_sem = [sem(s) for s in alter_std]

# DANN-ALTER+Con N=2 a 12
N_dann = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
dann_auc = [70.23, 71.78, 71.34, 70.65, 70.83, 74.77, 73.40, 72.31, 71.19, 72.40, 75.17]
dann_std = [7.75,  8.72,  9.40,  9.91,  9.51,  8.03,  7.64,  8.11,  7.98, 10.02,  9.47]
dann_sem = [sem(s) for s in dann_std]

fig, ax = plt.subplots(figsize=(8, 5))
fig.patch.set_facecolor("white")
ax.set_facecolor("white")
ax.yaxis.grid(True, color="#E8E8E8", linewidth=0.8, zorder=0)
ax.set_axisbelow(True)

# ALTER baseline (bleu pointille)
ax.errorbar(N_alter, alter_auc, yerr=alter_sem,
            marker="o", color="#4472C4", linewidth=2.0,
            markersize=6, capsize=3, capthick=1.2, elinewidth=1.0,
            linestyle="--", label="ALTER source-only", zorder=3)
ax.fill_between(N_alter,
                [v-e for v,e in zip(alter_auc, alter_sem)],
                [v+e for v,e in zip(alter_auc, alter_sem)],
                color="#4472C4", alpha=0.10)

# DANN-ALTER+Con (rouge plein) — label sans lambda/alpha, tiret au lieu de +
ax.errorbar(N_dann, dann_auc, yerr=dann_sem,
            marker="s", color="#C0392B", linewidth=2.0,
            markersize=6, capsize=3, capthick=1.2, elinewidth=1.0,
            linestyle="-", label="DANN-ALTER-Con (ours)", zorder=4)
ax.fill_between(N_dann,
                [v-e for v,e in zip(dann_auc, dann_sem)],
                [v+e for v,e in zip(dann_auc, dann_sem)],
                color="#C0392B", alpha=0.10)

ax.set_xlabel("Number of training sites (N)", fontsize=20)
ax.set_ylabel("Inter-site AUC (%)", fontsize=20)
ax.set_xlim(1.5, 13)
ax.set_ylim(66, 84)
ax.set_xticks([2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
ax.tick_params(axis="both", labelsize=15)
ax.legend(fontsize=16, loc="upper right",
          frameon=True, framealpha=1.0, edgecolor="#CCCCCC")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color("#CCCCCC")
ax.spines["bottom"].set_color("#CCCCCC")

plt.tight_layout()
plt.savefig("figures/fig_b_scaling_sites.pdf", dpi=300, bbox_inches="tight")
plt.savefig("figures/fig_b_scaling_sites.png", dpi=300, bbox_inches="tight")
print("Figure (b) sauvegardee!")
