"""
Combined figure — 4 sous-figures en 2x2
(a) haut-gauche : Generalization gap
(b) haut-droite : Scaling with training sites
(c) bas-gauche  : Hyperparameter sensitivity
(d) bas-droite  : Radar chart ablation
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

Path("figures").mkdir(exist_ok=True)

N_SEEDS = 5
def sem(std): return std / np.sqrt(N_SEEDS)

fig = plt.figure(figsize=(16, 13))
fig.patch.set_facecolor("white")

# ================================================================
# (a) Generalization gap — haut gauche
# ================================================================
ax_a = fig.add_subplot(2, 2, 1)
ax_a.set_facecolor("white")
ax_a.yaxis.grid(True, color="#E8E8E8", linewidth=0.8, zorder=0)
ax_a.set_axisbelow(True)

N_values = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
intra_auc = [80.18, 78.36, 82.55, 75.82, 76.91, 82.36, 83.82, 78.55, 76.91, 74.55, 82.00]
intra_std = [3.0] * len(N_values)
intra_sem = [sem(s) for s in intra_std]
inter_auc = [70.23, 71.78, 71.34, 70.65, 70.83, 74.77, 73.40, 72.31, 71.19, 72.40, 75.17]
inter_std = [7.75, 8.72, 9.40, 9.91, 9.51, 8.03, 7.64, 8.11, 7.98, 10.02, 9.47]
inter_sem = [sem(s) for s in inter_std]

ax_a.errorbar(N_values, intra_auc, yerr=intra_sem,
              marker="o", color="#C0392B", linewidth=2.0,
              markersize=6, capsize=3, capthick=1.2, elinewidth=1.0,
              linestyle="-", label="Intra-site AUC (source sites)", zorder=4)
ax_a.fill_between(N_values,
                  [v-e for v,e in zip(intra_auc, intra_sem)],
                  [v+e for v,e in zip(intra_auc, intra_sem)],
                  color="#C0392B", alpha=0.10)
ax_a.errorbar(N_values, inter_auc, yerr=inter_sem,
              marker="s", color="#4472C4", linewidth=2.0,
              markersize=6, capsize=3, capthick=1.2, elinewidth=1.0,
              linestyle="--", label="Inter-site AUC (unseen sites)", zorder=3)
ax_a.fill_between(N_values,
                  [v-e for v,e in zip(inter_auc, inter_sem)],
                  [v+e for v,e in zip(inter_auc, inter_sem)],
                  color="#4472C4", alpha=0.10)
ax_a.set_xlabel("Number of training sites (N)", fontsize=13)
ax_a.set_ylabel("AUC (%)", fontsize=13)
ax_a.set_xlim(1.5, 13)
ax_a.set_ylim(65, 90)
ax_a.set_xticks(N_values)
ax_a.tick_params(axis="both", labelsize=11)
ax_a.legend(fontsize=10, loc="upper left", frameon=True,
            framealpha=1.0, edgecolor="#CCCCCC")
ax_a.spines["top"].set_visible(False)
ax_a.spines["right"].set_visible(False)
ax_a.spines["left"].set_color("#CCCCCC")
ax_a.spines["bottom"].set_color("#CCCCCC")
ax_a.set_title("(a) Generalization gap", fontsize=14, fontweight="500", pad=10)

# ================================================================
# (b) Scaling — haut droite
# ================================================================
ax_b = fig.add_subplot(2, 2, 2)
ax_b.set_facecolor("white")
ax_b.yaxis.grid(True, color="#E8E8E8", linewidth=0.8, zorder=0)
ax_b.set_axisbelow(True)

N_alter = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
alter_auc = [71.24, 72.32, 72.04, 72.10, 72.79, 74.24, 74.07, 72.30, 72.19, 73.43, 75.79]
alter_std = [7.87, 8.44, 9.08, 9.65, 9.03, 8.28, 7.14, 8.76, 7.87, 8.15, 7.73]
alter_sem = [sem(s) for s in alter_std]
N_dann = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
dann_auc = [70.23, 71.78, 71.34, 70.65, 70.83, 74.77, 73.40, 72.31, 71.19, 72.40, 75.17]
dann_std = [7.75, 8.72, 9.40, 9.91, 9.51, 8.03, 7.64, 8.11, 7.98, 10.02, 9.47]
dann_sem = [sem(s) for s in dann_std]

ax_b.errorbar(N_alter, alter_auc, yerr=alter_sem,
              marker="o", color="#4472C4", linewidth=2.0,
              markersize=6, capsize=3, capthick=1.2, elinewidth=1.0,
              linestyle="--", label="ALTER source-only", zorder=3)
ax_b.fill_between(N_alter,
                  [v-e for v,e in zip(alter_auc, alter_sem)],
                  [v+e for v,e in zip(alter_auc, alter_sem)],
                  color="#4472C4", alpha=0.10)
ax_b.errorbar(N_dann, dann_auc, yerr=dann_sem,
              marker="s", color="#C0392B", linewidth=2.0,
              markersize=6, capsize=3, capthick=1.2, elinewidth=1.0,
              linestyle="-", label="DANN-ALTER-Con (ours)", zorder=4)
ax_b.fill_between(N_dann,
                  [v-e for v,e in zip(dann_auc, dann_sem)],
                  [v+e for v,e in zip(dann_auc, dann_sem)],
                  color="#C0392B", alpha=0.10)
ax_b.set_xlabel("Number of training sites (N)", fontsize=13)
ax_b.set_ylabel("Inter-site AUC (%)", fontsize=13)
ax_b.set_xlim(1.5, 13)
ax_b.set_ylim(66, 82)
ax_b.set_xticks([2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
ax_b.tick_params(axis="both", labelsize=11)
ax_b.legend(fontsize=10, loc="upper left", frameon=True,
            framealpha=1.0, edgecolor="#CCCCCC")
ax_b.spines["top"].set_visible(False)
ax_b.spines["right"].set_visible(False)
ax_b.spines["left"].set_color("#CCCCCC")
ax_b.spines["bottom"].set_color("#CCCCCC")
ax_b.set_title("(b) Scaling with training sites", fontsize=14, fontweight="500", pad=10)

# ================================================================
# (c) Sensitivity — bas gauche
# ================================================================
ax_c = fig.add_subplot(2, 2, 3)
ax_c.set_facecolor("white")
ax_c.yaxis.grid(True, color="#E8E8E8", linewidth=0.8, zorder=0)
ax_c.set_axisbelow(True)

lambdas = [0.01, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20, 0.30, 0.50]
aucs_c  = [73.25, 73.27, 72.55, 73.33, 73.52, 73.46, 74.14, 72.36, 72.72]
baseline_auc_c = 72.97

ax_c.axhline(y=baseline_auc_c, color="#4472C4", linewidth=1.5,
             linestyle="--", label="ALTER baseline", zorder=2)
ax_c.plot(lambdas, aucs_c,
          marker="s", color="#C0392B", linewidth=2.0,
          markersize=6, linestyle="-",
          label="DANN-ALTER-Con (ours)", zorder=4)
ax_c.fill_between(lambdas,
                  [v - 0.4 for v in aucs_c],
                  [v + 0.4 for v in aucs_c],
                  color="#C0392B", alpha=0.10)
ax_c.axvspan(0.18, 0.22, alpha=0.06, color="#555555", zorder=0)
ax_c.annotate("$\\lambda$=0.2",
              xy=(0.20, 74.14),
              xytext=(0.32, 73.2),
              fontsize=11, color="#555555",
              ha="center", va="bottom",
              arrowprops=dict(arrowstyle="->", color="#AAAAAA", lw=1.0))
ax_c.set_xlabel("Adversarial weight $\\lambda$", fontsize=13)
ax_c.set_ylabel("Inter-site AUC (%)", fontsize=13)
ax_c.set_xlim(-0.02, 0.55)
ax_c.set_ylim(71.5, 75.5)
ax_c.set_xticks(lambdas)
ax_c.set_xticklabels([str(l) for l in lambdas], rotation=30, ha="right")
ax_c.tick_params(axis="both", labelsize=11)
ax_c.legend(fontsize=10, loc="upper right", frameon=True,
            framealpha=1.0, edgecolor="#CCCCCC")
ax_c.spines["top"].set_visible(False)
ax_c.spines["right"].set_visible(False)
ax_c.spines["left"].set_color("#CCCCCC")
ax_c.spines["bottom"].set_color("#CCCCCC")
ax_c.set_title("(c) Hyperparameter sensitivity", fontsize=14, fontweight="500", pad=10)

# ================================================================
# (d) Radar chart — bas droite
# ================================================================
ax_d = fig.add_subplot(2, 2, 4, polar=True)

categories_d = [
    'ALTER\n(baseline)',
    'ALTER+Disc\n(w/o GRL)',
    'ALTER+Con\n(w/o DANN)',
    'DANN-ALTER\n(w/o Con)',
    'DANN-ALTER\n-Con (ours)'
]
N_d = len(categories_d)
auc_d = [72.97, 72.99, 72.51, 74.14, 74.77]
acc_d = [65.70, 64.97, 60.10, 67.03, 63.43]
sen_d = [69.72, 63.43, 46.01, 70.13, 63.68]
spe_d = [60.82, 66.53, 75.52, 63.56, 62.92]

def close(lst): return lst + [lst[0]]

angles_d = [n / float(N_d) * 2 * np.pi for n in range(N_d)]
angles_d_closed = close(angles_d)

ax_d.set_theta_offset(np.pi / 2)
ax_d.set_theta_direction(-1)
ax_d.grid(color="#E8E8E8", linewidth=0.8)
ax_d.spines["polar"].set_color("#CCCCCC")
ax_d.set_ylim(44, 80)
ax_d.set_yticks([50, 60, 70])
ax_d.set_yticklabels(["50", "60", "70"], fontsize=9, color="#AAAAAA")
ax_d.set_xticks(angles_d)
ax_d.set_xticklabels(categories_d, fontsize=9, color="#333333")

metrics_d = [
    ("AUC", auc_d, "#C0392B", "-",  2.2),
    ("ACC", acc_d, "#4472C4", "--", 1.6),
    ("SEN", sen_d, "#1baf7a", "-.", 1.6),
    ("SPE", spe_d, "#E8A020", ":",  1.6),
]
for metric, vals, c, ls, lw in metrics_d:
    cv = close(vals)
    ax_d.plot(angles_d_closed, cv, color=c, linewidth=lw,
              linestyle=ls, zorder=3, label=metric)
    ax_d.fill(angles_d_closed, cv, color=c, alpha=0.04)
    ax_d.scatter(angles_d, vals, s=35, color=c, zorder=5,
                 edgecolors="white", linewidths=1.0)

ax_d.legend(fontsize=10, loc="upper right",
            bbox_to_anchor=(1.35, 1.15),
            frameon=True, framealpha=1.0,
            edgecolor="#CCCCCC",
            title="Metric", title_fontsize=10)
ax_d.set_title("(d) Ablation study", fontsize=14,
               fontweight="500", pad=20)

plt.tight_layout(pad=3.0)
plt.savefig("figures/fig_combined.pdf", dpi=300, bbox_inches="tight")
plt.savefig("figures/fig_combined.png", dpi=300, bbox_inches="tight")
print("Combined figure sauvegardee: figures/fig_combined.pdf/.png")
