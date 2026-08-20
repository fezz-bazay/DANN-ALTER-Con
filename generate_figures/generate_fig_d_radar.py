"""
Figure (d) — Ablation study visuelle
Bar chart montrant la progression A -> B -> C -> D -> E
Meme style que l'ancien papier
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

Path("figures").mkdir(exist_ok=True)

# Configs ablation
configs = ["A\nALTER\n(baseline)",
           "B\n+Disc\n(w/o GRL)",
           "D\n+ContrALTER\n(w/o DANN)",
           "C\nDANN-ALTER\n(w/o Con)",
           "E\nDANN-ALTER\n-Con (ours)"]

aucs = [72.97, 72.99, 72.51, 74.14, 74.77]
stds = [8.99,  9.49,  9.27,  7.99,  8.03]

N_SEEDS = 5
def sem(std): return std / np.sqrt(N_SEEDS)
sems = [sem(s) for s in stds]

# Couleurs : gris pour les configs intermediaires, rouge pour la notre
colors = ["#4472C4", "#888888", "#888888", "#E8A020", "#C0392B"]
alphas = [0.85, 0.70, 0.70, 0.85, 0.95]

x = np.arange(len(configs))

fig, ax = plt.subplots(figsize=(9, 5.5))
fig.patch.set_facecolor("white")
ax.set_facecolor("white")
ax.yaxis.grid(True, color="#E8E8E8", linewidth=0.8, zorder=0)
ax.set_axisbelow(True)

# Ligne baseline
baseline = aucs[0]
ax.axhline(y=baseline, color="#4472C4", linewidth=1.5,
           linestyle="--", alpha=0.6, zorder=2)

# Barres
bars = ax.bar(x, aucs, width=0.55,
              color=colors, alpha=0.85,
              zorder=3, yerr=sems, capsize=4,
              error_kw=dict(elinewidth=1.2, capthick=1.2,
                            ecolor="black"))

# Annotations delta vs baseline
for i, (auc, sem_v) in enumerate(zip(aucs, sems)):
    delta = auc - baseline
    if i == 0:
        ax.text(x[i], auc + sem_v + 0.25,
                f"{auc:.2f}%",
                ha="center", va="bottom",
                fontsize=10, color="#4472C4", fontweight="bold")
    else:
        sign  = "+" if delta >= 0 else ""
        color = "#1A7A3A" if delta > 0.05 else ("#AA0000" if delta < -0.05 else "#888888")
        ax.text(x[i], auc + sem_v + 0.25,
                f"{sign}{delta:.2f}%",
                ha="center", va="bottom",
                fontsize=10, color=color, fontweight="bold")

# Fleche A -> E pour montrer la progression
ax.annotate("",
            xy=(x[-1], aucs[-1] - 0.3),
            xytext=(x[0], aucs[0] + 0.3),
            arrowprops=dict(arrowstyle="-|>",
                           color="#555555", lw=1.2,
                           connectionstyle="arc3,rad=-0.2"))

ax.set_ylabel("Inter-site AUC (%)", fontsize=18)
ax.set_xticks(x)
ax.set_xticklabels(configs, fontsize=11)
ax.set_ylim(70.0, 77.0)
ax.tick_params(axis="y", labelsize=13)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color("#CCCCCC")
ax.spines["bottom"].set_color("#CCCCCC")

# Legend manuelle
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor="#4472C4", alpha=0.85, label="ALTER baseline"),
    Patch(facecolor="#888888", alpha=0.70, label="Intermediate configs"),
    Patch(facecolor="#E8A020", alpha=0.85, label="DANN-ALTER (w/o Con)"),
    Patch(facecolor="#C0392B", alpha=0.95, label="DANN-ALTER-Con (ours)"),
]
ax.legend(handles=legend_elements, fontsize=11,
          loc="lower right", frameon=True,
          framealpha=1.0, edgecolor="#CCCCCC")

plt.tight_layout()
plt.savefig("figures/fig_d_ablation.pdf", dpi=300, bbox_inches="tight")
plt.savefig("figures/fig_d_ablation.png", dpi=300, bbox_inches="tight")
print("Figure (d) ablation sauvegardee!")
