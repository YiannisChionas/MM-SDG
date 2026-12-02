#!/bin/bash
#SBATCH --partition=obiwan
#SBATCH --ntasks 1
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00

set -e

source ~/miniconda3/etc/profile.d/conda.sh
conda activate sdg

cd ~/git/MM-SDG/hpc_experiment_multicancer
python3 _diagnose_shapes.py
