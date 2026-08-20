#!/bin/bash
#SBATCH --job-name=ablation_B_nogrl
#SBATCH --account=YOUR_PROJECT_ID
#SBATCH --partition=gpumedium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:gh200:1
#SBATCH --output=YOUR_PROJECT_PATH/logs/ablation_roihu/ablation_B_nogrl/ablation_B_nogrl_%j.out
#SBATCH --error=YOUR_PROJECT_PATH/logs/ablation_roihu/ablation_B_nogrl/ablation_B_nogrl_%j.err

module --force purge
# Load the appropriate Python module for your HPC cluster
# Replace with your cluster's module name
module load python-data/3.12-31.03
cd YOUR_PROJECT_PATH || exit 1
source YOUR_ENV/bin/activate
export PYTHONPATH=YOUR_PROJECT_PATH:
export WANDB_MODE=online
echo START ablation_B_nogrl $(date)
python source/experiments/ablation/run_ablation_B_nogrl.py --lambda_max 0.2 --gamma 5.0 --source_sites NYU UM_1 USM UCLA_1 PITT YALE MAX_MUN --val_site TRINITY --lr 1e-4 --epochs 200 --output_dir YOUR_PROJECT_PATH/results/ablation_roihu/B_nogrl
echo END $(date)

