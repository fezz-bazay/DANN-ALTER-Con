"""
run_scaling_baseline.py
=======================
Scaling analysis — ALTER source-only baseline.
Evaluates inter-site AUC for N source sites, N in {2, ..., 12}.

Usage:
    python run_scaling_baseline.py \
        --val_site TRINITY \
        --lr 1e-4 \
        --epochs 200 \
        --output_dir results/scaling/baseline
"""

import argparse
import subprocess
from pathlib import Path

ALL_SITES = [
    "NYU", "UM_1", "USM", "UCLA_1", "PITT",
    "YALE", "MAX_MUN", "TRINITY", "CALTECH",
    "CMU", "KKI", "LEUVEN_1"
]

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--val_site", type=str, default="TRINITY")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--output_dir", type=str,
                        default="results/scaling/baseline")
    return parser.parse_args()

def main():
    args = parse_args()
    for N in range(2, 13):
        source_sites = ALL_SITES[:N]
        output_dir = Path(args.output_dir) / f"sc_baseline_N{N}"
        cmd = [
            "python", "source/experiments/baselines/run_baseline_A_alter.py",
            "--method", "baseline",
            "--source_sites", *source_sites,
            "--val_site", args.val_site,
            "--lr", str(args.lr),
            "--epochs", str(args.epochs),
            "--output_dir", str(output_dir)
        ]
        print(f"Running N={N}: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)

if __name__ == "__main__":
    main()