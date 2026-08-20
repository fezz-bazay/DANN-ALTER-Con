#!/bin/bash
#SBATCH --job-name=sc_danncon_all
#SBATCH --account=YOUR_PROJECT_ID
#SBATCH --partition=gpumedium
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=64G
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:gh200:1
#SBATCH --output=YOUR_PROJECT_PATH/logs/scaling2/sc_danncon_all_%j.out
#SBATCH --error=YOUR_PROJECT_PATH/logs/scaling2/sc_danncon_all_%j.err

module --force purge
cd YOUR_PROJECT_PATH
source YOUR_ENV/bin/activate
export PYTHONPATH=YOUR_PROJECT_PATH:
export WANDB_MODE=online

ALL_SITES=(NYU UM_1 USM UCLA_1 PITT YALE MAX_MUN TRINITY CALTECH CMU KKI LEUVEN_1)

for N in 2 3 4 5 6 7 8 9 10 11 12; do
    SITES=("${ALL_SITES[@]:0:$N}")
    echo "START sc_danncon N=$N $(date)"
    python source/experiments/our_method/run_dann_alter_con.py \
        --lambda_max 0.2 \
        --gamma 5.0 \
        --alpha 0.5 \
        --source_sites "${SITES[@]}" \
        --val_site TRINITY \
        --lr 1e-4 \
        --epochs 200 \
        --output_dir YOUR_PROJECT_PATH/results/scaling2/sc_danncon_N${N}
    echo "END sc_danncon N=$N $(date)"
done

