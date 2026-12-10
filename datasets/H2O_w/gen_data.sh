#!/bin/bash
#SBATCH -o job.%j.out
#SBATCH -p 640
#SBATCH -J hamgnn
#SBATCH --nodes=1
#SBATCH --cpus-per-task=48
#SBATCH --ntasks-per-node=1

#module load gcc10.2
#module load intel20u4

export OMP_NUM_THREADS=48
source activate hamgnn
# HamGNN2.0 --config ./config.yaml > log1.out 2>&1
python test_se_w.py 