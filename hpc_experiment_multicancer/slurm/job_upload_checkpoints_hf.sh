#!/bin/bash
#SBATCH --partition=obiwan
#SBATCH --ntasks 1
#SBATCH --time=02:00:00

set -e  # propagate python failures

# Uploads the final stage-1 and stage-2 checkpoints to the Hugging Face
# Hub. No GPU needed -- this is just a network upload, so no --gres here
# (obiwan, CPU-only, per cluster resource etiquette). Relies on an
# existing `huggingface-cli login` session on this account (no token
# handled by this script).

source ~/miniconda3/etc/profile.d/conda.sh
conda activate sdg

STAGE1_DIR=/opt/storage/users/${USER}/experiments/hest-rna-multicancer
STAGE2_DIR=/opt/storage/users/${USER}/experiments/hest-rna-sr-multicancer

python3 ~/git/MM-SDG/hpc_experiment_multicancer/upload_checkpoints_hf.py \
    --repo-id YiannisChionas/hest-rna-cdm \
    --stage1-checkpoint ${STAGE1_DIR}/checkpoint.pt \
    --stage2-checkpoint ${STAGE2_DIR}/checkpoint.pt \
    "$@"
