#!/bin/bash
#SBATCH --partition=obiwan
#SBATCH --ntasks 1
#SBATCH --gres=gpu:1
#SBATCH --time=05:00:00

set -e  # propagate python/sbatch-step failures -- without this, a crashed
        # job falls through to cp -a below and SLURM reports false success

# Paired generation on held-out (test-split) WSIs, using the EMA weights
# and the Karras/Heun sampler (32 steps instead of 1000) -- see
# sample_rna_mc.py docstring. Lightweight relative to training (32-step
# sampler, small batches), so this runs on obiwan rather than anakin --
# keeps it off the anakin training chain and matches the cluster's
# resource etiquette (obiwan for lightweight jobs).
#
# Time limit raised from 1h to 5h: --max-samples 2000 fit comfortably in
# 1h, but larger evaluations (e.g. 25k for a FID50k-style run) need much
# longer. The script is resumable (skips existing .png files) either way.

source ~/miniconda3/etc/profile.d/conda.sh
conda activate sdg

HEST_DIR=/opt/storage/datasets/HEST
EXP_DIR=/opt/storage/users/${USER}/experiments/hest-rna-multicancer
OUT=${EXP_DIR}/samples
mkdir -p ${OUT}

python3 ~/git/MM-SDG/hpc_experiment_multicancer/sample_rna_mc.py \
    --hest-dir ${HEST_DIR} \
    --selected-wsis-csv ${HEST_DIR}/selected_wsis.csv \
    --vae-checkpoint /opt/storage/users/${USER}/experiments/hest-vae-multicancer/vae_multicancer_best.pt \
    --diffusion-checkpoint ${EXP_DIR}/checkpoint.pt \
    --output-dir ${OUT} \
    --max-samples 2000 \
    --batch-size 64 \
    "$@"
