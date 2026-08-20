# DANN-ALTER-Con: Adversarial-Contrastive Domain Generalization for Cross-Site ASD Classification

This is the official implementation of the paper **"Adversarial-Contrastive Domain Generalization for Cross-Site Autism Spectrum Disorder Classification from Resting-State fMRI"**, accepted at MWM Workshop, MICCAI 2026.

## Overview

![Framework](fig/fig_framework.png)

We propose DANN-ALTER-Con, combining the Domain Adversarial Neural Network (DANN), the Long-range Brain Graph Transformer (ALTER) backbone, and Contrastive learning (Con) for cross-site ASD classification from rs-fMRI functional connectivity matrices.

![Analysis](fig/fig_combined.png)

## Dataset

Download the ABIDE-I dataset from [here](http://fcon_1000.projects.nitrc.org/indi/abide/).

After downloading, update the dataset path in the training scripts:
```python
data = np.load('/path/to/your/abide.npy', allow_pickle=True).item()
```

## Installation

```bash
conda create --name dann_alter_con python=3.9
conda activate dann_alter_con
pip install torch==2.5.1 torch-geometric numpy==1.24.4 scikit-learn wandb omegaconf
```

## Usage

### 1. Train our method (DANN-ALTER-Con)
```bash
sbatch scripts/run_ablation_E_our.sh
```

### 2. Run baselines
```bash
sbatch scripts/run_ablation_B_nogrl.sh
sbatch scripts/run_ablation_C_dann.sh
sbatch scripts/run_ablation_D_contraalter.sh
```

### 3. Run scaling experiments
```bash
sbatch scripts/run_sc_A_baseline.sh
sbatch scripts/run_sc_E_our_dann_con.sh
```

### 4. Generate figures
```bash
python generate_figures/generate_fig_a_gap.py
python generate_figures/generate_fig_b_scaling.py
python generate_figures/generate_fig_c_sensitivity.py
python generate_figures/generate_fig_d_radar.py
python generate_figures/generate_combined_figures.py
```

## Results

Inter-site ASD classification on ABIDE-I (Mean ± SD over 5 seeds):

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

## Dependencies

- python=3.9
- pytorch=2.5.1
- numpy=1.24.4
- scikit-learn
- wandb
- omegaconf

## Acknowledgements

Our backbone implementation is based on [ALTER](https://github.com/Latent-Logic/ALTER).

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