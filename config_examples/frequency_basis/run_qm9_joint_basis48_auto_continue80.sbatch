#!/bin/bash
#SBATCH -J joint48_resume80
#SBATCH -p v100g32
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --gres=gpu:1
# Adjust partition/resources for your cluster before submitting.
# Activate a compatible environment before sbatch; no environment is overwritten here.
set -euo pipefail
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
PROJECT_ROOT="${HAMGNNGW_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT_ROOT"
python -u -m HamGNN_v_2_1.main --config "config_examples/frequency_basis/config_qm9_joint_freqbasis_48_auto_continue80.yaml"
