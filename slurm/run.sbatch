#!/bin/bash
# 단일 실행.  sbatch slurm/run.sbatch train.py --config configs/bilstm_attn.yaml --set train.seed=1
#SBATCH --job-name=aes
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -euo pipefail
export AES_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$AES_ROOT"; source slurm/env.sh; activate_env
export AES_BACKEND="${AES_BACKEND:-cupy}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
echo "[$(date '+%F %T')] $(hostname) job=$SLURM_JOB_ID gpu=${CUDA_VISIBLE_DEVICES:-none} backend=$AES_BACKEND :: $*"
python "$@"
