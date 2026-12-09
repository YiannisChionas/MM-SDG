#!/bin/bash
#SBATCH --partition=obiwan
#SBATCH --ntasks 1
#SBATCH --gres=gpu:1
#SBATCH --time=05:00:00

set -e  # propagate python/sbatch-step failures

# Diagnostic: Stage-2-only, teacher-forced paired generation -- conditions
# on the REAL image's ground-truth-downsampled-and-blurred low-res input
# (what Stage 2 was trained on), never runs Stage 1. See
# sample_rna_sr_teacherforced_mc.py docstring. Isolates whether Stage 2
# itself is the bottleneck vs. train/inference distribution shift from
# Stage 1's imperfect real output (sample_rna_sr_mc.py measures that full
# cascade). No stage1-checkpoint needed. Lighter than the full cascade
# (one model instead of two) but still 256x256 generation, so obiwan with
# the same 5h time limit as the full-cascade job, just in case.

source ~/miniconda3/etc/profile.d/conda.sh
conda activate sdg

HEST_DIR=/opt/storage/datasets/HEST
STAGE2_DIR=/opt/storage/users/${USER}/experiments/hest-rna-sr-multicancer
OUT=${STAGE2_DIR}/samples_teacherforced

python3 ~/git/MM-SDG/hpc_experiment_multicancer/sample_rna_sr_teacherforced_mc.py \
    --hest-dir ${HEST_DIR} \
    --selected-wsis-csv ${HEST_DIR}/selected_wsis.csv \
    --vae-checkpoint /opt/storage/users/${USER}/experiments/hest-vae-multicancer/vae_multicancer_best.pt \
    --stage2-checkpoint ${STAGE2_DIR}/checkpoint.pt \
    --output-dir ${OUT} \
    --max-samples 2000 \
    --batch-size 32 \
    "$@"
