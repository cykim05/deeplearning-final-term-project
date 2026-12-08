"""재현성: seed, 실행 메타데이터, 로그."""
from __future__ import annotations

import json
import platform
import random
import socket
import subprocess
import sys
import time
from pathlib import Path

import yaml

from .config import ROOT
from .np import BACKEND, GPU, np


def set_seed(seed: int):
    random.seed(seed)
    import numpy
    numpy.random.seed(seed)
    if GPU:
        np.random.seed(seed)


def git_state() -> dict:
    def run(*a):
        try:
            return subprocess.check_output(["git", *a], cwd=ROOT, stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            return None
    # dirty: 학습 결과에 영향을 주는 경로(코드·설정)에 커밋하지 않은 변경이 있는지. 보고서 초안 같은 파일은 보지 않는다.
    code = ["aes", "w2v", "configs", "train.py", "predict.py", "pretrain_w2v.py"]
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--", *code))}


def write_run_meta(out: Path, cfg: dict, **extra):
    """config.yaml(실제로 쓴 설정 전체)과 meta.json(코드 버전, 환경)을 남긴다."""
    import numpy
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    meta = {
        "name": cfg["name"], "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git": git_state(), "backend": BACKEND, "python": sys.version.split()[0],
        "numpy": numpy.__version__, "host": socket.gethostname(), "platform": platform.platform(),
        "slurm_job": _slurm_id(), "argv": sys.argv, **extra,
    }
    if GPU:
        meta["cupy"] = np.__version__
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return meta


def _slurm_id():
    import os
    j, t = os.environ.get("SLURM_ARRAY_JOB_ID"), os.environ.get("SLURM_ARRAY_TASK_ID")
    return f"{j}_{t}" if j else os.environ.get("SLURM_JOB_ID")


class Logger:
    def __init__(self, path: Path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, msg: str):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()
