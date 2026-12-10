#!/bin/bash
#SBATCH -J h2ow_graph_ksvec
#SBATCH -p 9242
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --exclusive
#SBATCH --output=/data/home/df_iopcas_shenwd/HamGNN/test_H2O_w/gen_data/graph_regen_ksvec.%j.out
#SBATCH --error=/data/home/df_iopcas_shenwd/HamGNN/test_H2O_w/gen_data/graph_regen_ksvec.%j.err

set -euo pipefail

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1

GEN_DIR=/data/home/df_iopcas_shenwd/HamGNN/test_H2O_w/gen_data
PY=/data/home/df_iopcas_shenwd/miniconda3/envs/hamgnn_norm_loss/bin/python
TAG=$(date +%Y%m%d_%H%M%S)_${SLURM_JOB_ID:-manual}
STAGE_DIR=${GEN_DIR}/graph_regen_stage_${TAG}
BACKUP_DIR=${GEN_DIR}/graph_npz_backup_before_ks_eigenvectors_${TAG}
STAGE_CONFIG=${STAGE_DIR}/graph_data_gen_fhi_aims_stage.yaml

cd "${GEN_DIR}"
mkdir -p "${STAGE_DIR}"

cat > "${STAGE_CONFIG}" <<YAML
graph_data_save_path: "${STAGE_DIR}"
fhi_aims_out_path: "${GEN_DIR}/test_100/*"
aims_out_name: "aims.out"
geometry_in_name: "geometry.in"
basis_indices_name: "basis-indices.out"
nao_max: 14
soc_switch: false
max_SCF_skip: 100
doping_charge: 0.0
matrix_threshold: 1e-8
YAML

echo "[INFO] host=$(hostname)"
echo "[INFO] start=$(date +%F_%T)"
echo "[INFO] cpus=${SLURM_CPUS_PER_TASK:-96}"
echo "[INFO] python=${PY}"
echo "[INFO] stage=${STAGE_DIR}"
echo "[INFO] stage_config=${STAGE_CONFIG}"

"${PY}" -u generate_graph_data_parallel.py \
  --config "${STAGE_CONFIG}" \
  --workers "${SLURM_CPUS_PER_TASK:-96}" \
  --split-workers 1

mkdir -p "${BACKUP_DIR}"
for f in graph_data.npz graph_data_se_w_real.npz graph_data_se_w_imag.npz; do
  if [[ -f "${GEN_DIR}/${f}" ]]; then
    mv "${GEN_DIR}/${f}" "${BACKUP_DIR}/${f}"
    echo "[BACKUP] ${GEN_DIR}/${f} -> ${BACKUP_DIR}/${f}"
  fi
  mv "${STAGE_DIR}/${f}" "${GEN_DIR}/${f}"
  echo "[INSTALL] ${STAGE_DIR}/${f} -> ${GEN_DIR}/${f}"
done

echo "[INFO] backup=${BACKUP_DIR}"
ls -lh "${GEN_DIR}"/graph_data*.npz
ls -lh "${BACKUP_DIR}"

echo "[INFO] end=$(date +%F_%T)"
