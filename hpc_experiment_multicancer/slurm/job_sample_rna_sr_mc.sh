#!/bin/bash
#SBATCH --partition=obiwan
#SBATCH --ntasks 1
#SBATCH --gres=gpu:1
#SBATCH --time=05:00:00

set -e  # propagate python/sbatch-step failures -- without this, a crashed
        # job falls through to cp -a below and SLURM reports false success

# Full-cascade paired generation (stage 1 -> blur -> stage 2) on held-out
# (test-split) WSIs -- see sample_rna_sr_mc.py docstring. Heavier than
# stage-1-only sampling (two models, 256x256 output) but still much
# lighter than training, so obiwan rather than anakin.
#
# 2h was not enough -- a 5000-sample run (--max-samples 2000 default here
# is smaller, but we've been overriding it to 5000) only reached 1024/5000
# before TIMEOUT. 5h is obiwan's partition max (sinfo -p obiwan) -- an
# 8h attempt just sat PENDING forever (PartitionTimeLimit), never ran.
# Resumable regardless (skips existing .png files), so multiple resubmits
# finish a run that needs more than one 5h window.

source ~/miniconda3/etc/profile.d/conda.sh
conda activate sdg

HEST_DIR=/opt/storage/datasets/HEST
STAGE1_DIR=/opt/storage/users/${USER}/experiments/hest-rna-multicancer
STAGE2_DIR=/opt/storage/users/${USER}/experiments/hest-rna-sr-multicancer
OUT=${STAGE2_DIR}/samples
mkdir -p ${OUT}

python3 ~/git/MM-SDG/hpc_experiment_multicancer/sample_rna_sr_mc.py \
    --hest-dir ${HEST_DIR} \
    --selected-wsis-csv ${HEST_DIR}/selected_wsis.csv \
    --vae-checkpoint /opt/storage/users/${USER}/experiments/hest-vae-multicancer/vae_multicancer_best.pt \
    --stage1-checkpoint ${STAGE1_DIR}/checkpoint.pt \
    --stage2-checkpoint ${STAGE2_DIR}/checkpoint.pt \
    --output-dir ${OUT} \
    --max-samples 2000 \
    --batch-size 32 \
    "$@"
