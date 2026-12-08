#!/bin/bash
# 매니페스트를 배열 작업으로 제출한다.
#   bash slurm/submit.sh slurm/manifests/s2_unit.txt [동시 실행 수, 기본 32] [cpu]
# 세 번째 인자: gpu(기본, 실행마다 GPU 하나) | share(GPU 하나에 실행 AES_PER_TASK개, 기본 3) | cpu(numpy, bow·특징 실험처럼 가벼운 것).
# numpy LSTM은 시간 축 python 루프라 GPU 하나를 다 쓰지 못한다. share면 배열 작업 하나가 매니페스트 k줄을 동시에 돌린다.
# 동시 실행 수(두 번째 인자)는 배열 작업 수, 즉 GPU 수 기준이다 (hai-neurips: GPU 4개, CPU 32개).
set -euo pipefail
MANIFEST=$1; PAR=${2:-32}; MODE=${3:-gpu}
export AES_ROOT=$(pwd); source slurm/env.sh
N=$(grep -cve '^\s*$' "$MANIFEST")
K=1; [ "$MODE" = share ] && K=${AES_PER_TASK:-3}
export AES_PER_TASK=$K
NT=$(( (N + K - 1) / K ))
mkdir -p logs/slurm
ARGS=(--array=0-$((NT - 1))%$PAR --partition="$AES_PARTITION" --cpus-per-task=$((AES_CPUS * K)) --mem=$(( ${AES_MEM%G} * K ))G --time="$AES_TIME"
      --job-name="$(basename "$MANIFEST" .txt)" --export=ALL,MANIFEST="$MANIFEST")
[ -n "$AES_ACCOUNT" ] && ARGS+=(--account="$AES_ACCOUNT")
[ -n "$AES_QOS" ] && ARGS+=(--qos="$AES_QOS")
case "$MODE" in
  cpu) export AES_BACKEND=numpy ;;
  *) ARGS+=(--gres="$AES_GRES") ;;
esac
sbatch "${ARGS[@]}" slurm/array.sbatch
echo "submitted $N runs from $MANIFEST"
