# 클러스터 설정. 처음 한 번 `sinfo -s`, `sacctmgr show assoc user=$USER`로 확인하고 채운다.
# 모든 sbatch 스크립트가 이 파일을 source한다.
export AES_PARTITION="${AES_PARTITION:-normal}"      # GPU 파티션 (hai-neurips: RTX A5000 x4, 32 CPU)
export AES_ACCOUNT="${AES_ACCOUNT:-}"                # 필요할 때만
export AES_QOS="${AES_QOS:-}"                        # 필요할 때만
export AES_GRES="${AES_GRES:-gpu:1}"
export AES_CPUS="${AES_CPUS:-4}"
export AES_MEM="${AES_MEM:-14G}"
export AES_TIME="${AES_TIME:-08:00:00}"

# 파이썬 환경 (venv 또는 conda 중 하나)
activate_env() {
  if [ -f "$AES_ROOT/.venv/bin/activate" ]; then source "$AES_ROOT/.venv/bin/activate"
  elif command -v conda >/dev/null; then eval "$(conda shell.bash hook)"; conda activate aes
  fi
}
