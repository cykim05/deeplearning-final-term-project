#!/bin/bash
# 매니페스트의 줄 하나 = 실행 하나. slurm/submit.sh가 부른다 (직접 부를 때는 MANIFEST를 export).
#SBATCH --job-name=aes-sweep
#SBATCH --output=logs/slurm/%x_%A_%a.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -euo pipefail
export AES_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$AES_ROOT"; source slurm/env.sh; activate_env
export AES_BACKEND="${AES_BACKEND:-cupy}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
if [ -n "${AES_SHARE_GPUS:-}" ]; then export CUDA_VISIBLE_DEVICES=$((SLURM_ARRAY_TASK_ID % AES_SHARE_GPUS)); fi
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MANIFEST")
echo "[$(date '+%F %T')] $(hostname) ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} gpu=${CUDA_VISIBLE_DEVICES:-none} :: $LINE"
eval "python $LINE"
