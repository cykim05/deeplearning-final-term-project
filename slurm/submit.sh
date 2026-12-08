#!/bin/bash
# 매니페스트를 배열 작업으로 제출한다.
#   bash slurm/submit.sh slurm/manifests/s2_unit.txt [동시 실행 수, 기본 32] [cpu]
# 세 번째 인자가 cpu면 GPU 없이 numpy로 돈다 (bow, 특징 실험처럼 가벼운 것).
set -euo pipefail
MANIFEST=$1; PAR=${2:-32}; MODE=${3:-gpu}
export AES_ROOT=$(pwd); source slurm/env.sh
N=$(grep -cve '^\s*$' "$MANIFEST")
mkdir -p logs/slurm
ARGS=(--array=0-$((N - 1))%$PAR --partition="$AES_PARTITION" --cpus-per-task="$AES_CPUS" --mem="$AES_MEM" --time="$AES_TIME"
      --job-name="$(basename "$MANIFEST" .txt)" --export=ALL,MANIFEST="$MANIFEST")
[ -n "$AES_ACCOUNT" ] && ARGS+=(--account="$AES_ACCOUNT")
[ -n "$AES_QOS" ] && ARGS+=(--qos="$AES_QOS")
if [ "$MODE" = cpu ]; then export AES_BACKEND=numpy; else ARGS+=(--gres="$AES_GRES"); fi
sbatch "${ARGS[@]}" slurm/array.sbatch
echo "submitted $N runs from $MANIFEST"
