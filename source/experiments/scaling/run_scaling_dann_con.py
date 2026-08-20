"""
run_scaling_dann_con.py
=======================
Scaling analysis — DANN-ALTER-Con (Config E, our method).
Evaluates inter-site AUC for N source sites, N in {2, ..., 12}.

Usage:
    python run_scaling_dann_con.py \
        --lambda_max 0.2 \
        --gamma 5.0 \
        --alpha 0.5 \
        --val_site TRINITY \
        --lr 1e-4 \
        --epochs 200 \
        --output_dir results/scaling/dann_con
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
    parser.add_argument("--lambda_max", type=float, default=0.2)
    parser.add_argument("--gamma", type=float, default=5.0)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--val_site", type=str, default="TRINITY")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--output_dir", type=str,
                        default="results/scaling/dann_con")
    return parser.parse_args()

def main():
    args = parse_args()
    for N in range(2, 13):
        source_sites = ALL_SITES[:N]
        output_dir = Path(args.output_dir) / f"sc_danncon_N{N}"
        cmd = [
            "python", "source/experiments/our_method/run_dann_alter_con.py",
            "--lambda_max", str(args.lambda_max),
            "--gamma", str(args.gamma),
            "--alpha", str(args.alpha),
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