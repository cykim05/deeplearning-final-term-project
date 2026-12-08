"""YAML 설정 + 명령줄 덮어쓰기. Part 1(korean_word2vec)의 w2v/config.py와 같은 방식이다.

    python train.py --config configs/bilstm_attn.yaml --set model.hidden=256 train.seed=1 --name bilstm_h256_s1

`base:` 키가 있으면 그 파일을 먼저 읽고 위에 덮어쓴다 (configs/_base.yaml 상속).
"""
from __future__ import annotations

import argparse
import copy
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def read_yaml(path) -> dict:
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if "base" in cfg:
        base = read_yaml((path.parent / cfg.pop("base")).resolve())
        cfg = _merge(base, cfg)
    return cfg


def apply_overrides(cfg: dict, items) -> dict:
    for item in items or []:
        key, val = item.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(val)
    return cfg


def load_config(argv=None, description="", extra_args=None):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", required=True, help="configs/*.yaml")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="설정 덮어쓰기, 예: --set model.hidden=256 train.seed=1")
    ap.add_argument("--name", default=None, help="실행 이름 (기본: 설정의 name)")
    for args, kw in (extra_args or []):
        ap.add_argument(*args, **kw)
    args = ap.parse_args(argv)
    cfg = apply_overrides(read_yaml(args.config), args.set)
    if args.name:
        cfg["name"] = args.name
    cfg["_cli"] = {"config": args.config, "set": args.set}
    return cfg, args


def limit_threads(n: int):
    """BLAS 스레드 수를 정한다. numpy를 import하기 전에 불러야 한다."""
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, str(n))


def data_dir(cfg) -> Path:
    return ROOT / cfg.get("data", {}).get("dir", "data")


def run_dir(cfg) -> Path:
    d = ROOT / "results" / "runs" / cfg["name"]
    d.mkdir(parents=True, exist_ok=True)
    return d
