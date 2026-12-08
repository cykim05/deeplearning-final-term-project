"""결과를 모아 표와 그림을 만든다.

    python report.py collect        # results/runs/*/ → results/runs.csv (실행마다 한 줄: 설정 + 최고 val 지표)

같은 접두사의 실행을 seed별로 묶어 평균 ± 표준편차를 내는 요약, 그림, 최종 test 표는 단계가 진행되며 여기에 더한다.
"""
import argparse
import json

import pandas as pd
import yaml

from aes.config import ROOT

RUNS = ROOT / "results" / "runs"


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        if k.startswith("_"):
            continue
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v
    return out


def collect():
    rows = []
    for d in sorted(RUNS.glob("*/")):
        m, c = d / "metrics_val.json", d / "config.yaml"
        if not (m.exists() and c.exists()):
            continue
        meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
        rows.append({"run": d.name, **json.loads(m.read_text()),
                     **flatten(yaml.safe_load(c.read_text(encoding="utf-8"))),
                     "n_params": meta.get("n_params"), "commit": ((meta.get("git") or {}).get("commit") or "")[:7],
                     "dirty": (meta.get("git") or {}).get("dirty")})
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "runs.csv"
    df.to_csv(out, index=False)
    print(f"{len(df)} runs -> {out}")
    if len(df):
        cols = [c for c in ("run", "val_qwk_expression_2", "val_qwk_content_2", "val_qwk_mean", "epoch") if c in df]
        print(df.sort_values("val_qwk_mean", ascending=False)[cols].head(20).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("collect")
    args = ap.parse_args()
    {"collect": collect}[args.cmd]()


if __name__ == "__main__":
    main()
