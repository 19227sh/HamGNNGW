#!/bin/bash
#SBATCH -J h2o_v3_train_smoke
#SBATCH -p debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/data/home/df_iopcas_shenwd/HamGNN/tot_code/datasets/H2O_w/validate_v3.%j.log
set -euo pipefail
ROOT=/data/home/df_iopcas_shenwd/HamGNN/tot_code
ENV=/data/home/df_iopcas_shenwd/miniconda3/envs/hamgnn_basis
export PATH=$ENV/bin:$PATH
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONHOME=$ENV
export PYTHONPATH=$ROOT:$ENV/lib/python3.9/site-packages_basis:/data/home/df_iopcas_shenwd/miniconda3/envs/hamgnn_norm_loss/lib/python3.9/site-packages
export LD_LIBRARY_PATH=$ENV/lib
export PYTHONDONTWRITEBYTECODE=1
cd "$ROOT"
python -S -u scripts/smoke_training_targets.py
