#!/bin/bash
# 매니페스트를 배열 작업으로 제출한다.
#   bash slurm/submit.sh slurm/manifests/s2_unit.txt [동시 실행 수, 기본 32] [cpu]
# 세 번째 인자: gpu(기본, 작업마다 GPU 하나) | share(GPU를 작업 여러 개가 나눠 씀) | cpu(numpy, bow·특징 실험처럼 가벼운 것).
# numpy LSTM은 시간 축 python 루프라 GPU 하나를 다 쓰지 못한다. share는 --gres 없이 작업 번호로 GPU를 돌려 가며 고른다
# (hai-neurips: GPU 4개, CPU 32개 → AES_CPUS=4면 동시에 8개, GPU당 2개).
set -euo pipefail
MANIFEST=$1; PAR=${2:-32}; MODE=${3:-gpu}
export AES_ROOT=$(pwd); source slurm/env.sh
N=$(grep -cve '^\s*$' "$MANIFEST")
mkdir -p logs/slurm
ARGS=(--array=0-$((N - 1))%$PAR --partition="$AES_PARTITION" --cpus-per-task="$AES_CPUS" --mem="$AES_MEM" --time="$AES_TIME"
      --job-name="$(basename "$MANIFEST" .txt)" --export=ALL,MANIFEST="$MANIFEST")
[ -n "$AES_ACCOUNT" ] && ARGS+=(--account="$AES_ACCOUNT")
[ -n "$AES_QOS" ] && ARGS+=(--qos="$AES_QOS")
case "$MODE" in
  cpu) export AES_BACKEND=numpy ;;
  share) export AES_SHARE_GPUS="${AES_SHARE_GPUS:-4}" ;;
  *) ARGS+=(--gres="$AES_GRES") ;;
esac
sbatch "${ARGS[@]}" slurm/array.sbatch
echo "submitted $N runs from $MANIFEST"
