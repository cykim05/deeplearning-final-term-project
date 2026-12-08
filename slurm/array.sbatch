#!/bin/bash
# 매니페스트의 줄 하나 = 실행 하나. slurm/submit.sh가 부른다 (직접 부를 때는 MANIFEST를 export).
# AES_PER_TASK=k면 배열 작업 하나가 연속한 k줄을 같은 GPU에서 동시에 돌린다 (submit.sh의 share 모드).
#SBATCH --job-name=aes-sweep
#SBATCH --output=logs/slurm/%x_%A_%a.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -euo pipefail
export AES_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$AES_ROOT"; source slurm/env.sh; activate_env
export AES_BACKEND="${AES_BACKEND:-cupy}"
K=${AES_PER_TASK:-1}
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-8} / K ))
for j in $(seq 0 $((K - 1))); do
  LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID * K + j + 1))p" "$MANIFEST")
  [ -z "$LINE" ] && continue
  echo "[$(date '+%F %T')] $(hostname) ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.$j gpu=${CUDA_VISIBLE_DEVICES:-none} :: $LINE"
  eval "python $LINE" &
done
wait
