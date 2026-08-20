# DANN-ALTER-Con

**Adversarial-Contrastive Domain Generalization for Cross-Site 
Autism Spectrum Disorder Classification from Resting-State fMRI**

Fatima Ez-Zahraa Bazay, Rachid Jennane, Martin Barry, 
Antoine Widmer, Ahmed Drissi El Maliani

*MWM Workshop, MICCAI 2026*

---

## Overview

DANN-ALTER-Con combines the Domain Adversarial Neural Network (DANN), 
the Long-range Brain Graph Transformer (ALTER) backbone, and 
Contrastive learning (Con) for cross-site ASD classification 
from rs-fMRI functional connectivity matrices.

The framework integrates two complementary modules:
- **GRL-Adv**: a site discriminator attached via a Gradient Reversal 
  Layer that forces site-invariant representations
- **SupCon-Align**: a supervised contrastive projection branch that 
  clusters same-diagnostic-label embeddings across acquisition sites

---

## Framework

![DANN-ALTER-Con Framework](figures/fig_framework.png)

---

## Analysis

![Analysis](figures/fig_combined.png)

*(a) Generalization gap between intra-site and inter-site AUC across N source sites. 
(b) Scaling: inter-site AUC vs. N for ALTER source-only and DANN-ALTER-Con. 
(c) Sensitivity to λ_max with γ=5 fixed. 
(d) Radar chart over AUC, ACC, SEN, SPE for ablation configs A–E.*

---

## Results

Evaluated on ABIDE-I under a strict site-disjoint protocol
(7 source sites, TRINITY for model selection, 11 fully 
unseen test sites). Results are Mean ± SD over 5 seeds.

### Inter-site ASD Classification

| Backbone | Method | AUC | ACC (%) | SEN | SPE | ΔAUC |
|----------|--------|-----|---------|-----|-----|------|
| MLP | Source-only | 0.7257 ± 0.0758 | 63.85 ± 7.38 | 0.8051 | 0.4556 | — |
| MLP | +DANN-Con | 0.7337 ± 0.0701 | 63.00 ± 7.48 | 0.8712 | 0.3629 | +0.80% |
| GraphTF | Source-only | 0.7237 ± 0.0812 | 63.49 ± 7.97 | 0.5428 | 0.7375 | — |
| GraphTF | +DANN-Con | 0.7024 ± 0.0882 | 63.02 ± 8.11 | 0.5519 | 0.7149 | -2.13% |
| BNT | Source-only | 0.7000 ± 0.0838 | 62.58 ± 7.23 | 0.7765 | 0.4585 | — |
| BNT | +DANN-Con | 0.6758 ± 0.0913 | 60.03 ± 8.02 | 0.6849 | 0.5058 | -2.42% |
| **ALTER** | **Source-only** | **0.7297 ± 0.0899** | **65.70 ± 8.33** | **0.6972** | **0.6082** | — |
| **ALTER** | **DANN-ALTER-Con (ours)** | **0.7477 ± 0.0803** | **63.43 ± 9.44** | **0.6368** | **0.6292** | **+1.80%** |

### Ablation Study

| Config | Disc | GRL | Con | AUC | ACC (%) | SEN | SPE |
|--------|------|-----|-----|-----|---------|-----|-----|
| A: ALTER (baseline) | ✗ | ✗ | ✗ | 0.7297 ± 0.0899 | 65.70 ± 8.33 | 0.6972 | 0.6082 |
| B: + Disc (w/o GRL) | ✓ | ✗ | ✗ | 0.7299 ± 0.0949 | 64.97 ± 9.86 | 0.6343 | 0.6653 |
| D: + SupCon-Align (w/o GRL-Adv) | ✗ | ✗ | ✓ | 0.7251 ± 0.0927 | 60.10 ± 9.78 | 0.4601 | 0.7552 |
| C: GRL-Adv only (w/o SupCon-Align) | ✓ | ✓ | ✗ | 0.7414 ± 0.0799 | 67.03 ± 8.62 | 0.7013 | 0.6356 |
| **E: DANN-ALTER-Con (ours)** | ✓ | ✓ | ✓ | **0.7477 ± 0.0803** | 63.43 ± 9.44 | 0.6368 | **0.6292** |

---

## Dataset

We use [ABIDE-I](http://fcon_1000.projects.nitrc.org/indi/abide/),
comprising 1,009 subjects (505 ASD, 504 TD) from 19 international 
acquisition sites, preprocessed with the CC200 atlas (R=200 ROIs).

After downloading, update the dataset path in the training scripts:

```python
data = np.load('/path/to/your/abide.npy', allow_pickle=True).item()
```

**Site partition:**
- Source (7 sites): NYU, UM_1, USM, UCLA_1, PITT, YALE, MAX_MUN (588 subjects)
- Validation: TRINITY (47 subjects)
- Target (11 sites): CALTECH, CMU, KKI, LEUVEN_1, LEUVEN_2, OLIN, SBL, SDSU, STANFORD, UCLA_2, UM_2 (374 subjects)

---

## Installation

```bash
conda create --name dann_alter_con python=3.9
conda activate dann_alter_con
pip install torch==2.5.1 torch-geometric numpy==1.24.4 scikit-learn wandb
```

---

## Usage

### Training DANN-ALTER-Con (our method)
```bash
python source/experiments/our_method/run_dann_alter_con.py \
    --lambda_max 0.2 \
    --gamma 5.0 \
    --alpha 0.5 \
    --source_sites NYU UM_1 USM UCLA_1 PITT YALE MAX_MUN \
    --val_site TRINITY \
    --lr 1e-4 \
    --epochs 200 \
    --output_dir results/our_method
```

### Running baselines
```bash
python source/experiments/baselines/run_baseline_A_alter.py \
    --source_sites NYU UM_1 USM UCLA_1 PITT YALE MAX_MUN \
    --val_site TRINITY \
    --lr 1e-4 --epochs 200 --output_dir results/baselines/alter

python source/experiments/baselines/run_mlp_baseline.py \
    --source_sites NYU UM_1 USM UCLA_1 PITT YALE MAX_MUN \
    --val_site TRINITY \
    --lr 1e-4 --epochs 200 --output_dir results/baselines/mlp
```

### Running ablation study
```bash
python source/experiments/ablation/run_ablation_B_nogrl.py \
    --lambda_max 0.2 --gamma 5.0 \
    --source_sites NYU UM_1 USM UCLA_1 PITT YALE MAX_MUN \
    --val_site TRINITY --lr 1e-4 --epochs 200

python source/experiments/ablation/run_ablation_C_dann.py \
    --lambda_max 0.2 --gamma 5.0 \
    --source_sites NYU UM_1 USM UCLA_1 PITT YALE MAX_MUN \
    --val_site TRINITY --lr 1e-4 --epochs 200

python source/experiments/ablation/run_ablation_D_supcon.py \
    --alpha 0.5 \
    --source_sites NYU UM_1 USM UCLA_1 PITT YALE MAX_MUN \
    --val_site TRINITY --lr 1e-4 --epochs 200
```

### Generating figures
```bash
python generate_figures/generate_fig_a_gap.py
python generate_figures/generate_fig_b_scaling.py
python generate_figures/generate_fig_c_sensitivity.py
python generate_figures/generate_fig_d_radar.py
python generate_figures/generate_combined_figures.py
```

### Using SLURM scripts
```bash
sbatch scripts/run_ablation_E_our.sh
sbatch scripts/run_sc_A_baseline.sh
sbatch scripts/run_sc_E_our_dann_con.sh
```

---

## Hyperparameters

| Parameter | Value |
|-----------|-------|
| Learning rate | 1e-4 |
| Weight decay | 1e-4 |
| Epochs | 200 |
| Batch size | 16 |
| λ_max | 0.2 |
| γ | 5.0 |
| α | 0.5 |
| τ | 0.1 |
| d_z | 128 |
| Seeds | 43, 44, 45, 46, 47 |

---

## Dependencies

```
python=3.9
pytorch=2.5.1
numpy=1.24.4
scikit-learn
wandb
```

---

## Acknowledgements

Our backbone implementation is based on 
[ALTER](https://github.com/Latent-Logic/ALTER).

---

## Citation

If you find this code useful for your work, please cite our paper:

```bibtex
@inproceedings{bazay2026dann,
  author    = {Bazay, Fatima Ez-Zahraa and 
               Jennane, Rachid and
               Barry, Martin and
               Widmer, Antoine and
               El Maliani, Ahmed Drissi},
  title     = {Adversarial-Contrastive Domain Generalization 
               for Cross-Site Autism Spectrum Disorder 
               Classification from Resting-State {fMRI}},
  booktitle = {MWM Workshop, MICCAI 2026},
  year      = {2026}
}
```

---

## License

This project is licensed under the MIT License.
