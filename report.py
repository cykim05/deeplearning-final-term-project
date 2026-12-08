"""결과를 모아 표와 그림을 만든다.

    python report.py collect        # results/runs/*/ → results/runs.csv (실행마다 한 줄: 설정 + 최고 val 지표)
    python report.py summarize --prefix s2_unit --by data.unit   # seed 묶음 평균 ± 표준편차

collect는 실행마다 임계값 보정 후 val QWK(val_cal_qwk_*)도 낸다: val을 반으로 나눠 한쪽에서 맞춘 경계를
다른 쪽에 적용한 값의 평균이라 val 과적합이 섞이지 않는다 (aes/decode.py cross_check). 결과는 실행 폴더의
metrics_cal.json에 저장해 두고 다시 쓴다.
"""
import argparse
import json

import numpy as np
import pandas as pd
import yaml

from aes import decode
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


TRAITS = ["expression_2", "content_2"]
_VAL = None


def val_gold():
    global _VAL
    if _VAL is None:
        _VAL = pd.read_json(ROOT / "data" / "val.jsonl", lines=True).set_index("id")
    return _VAL


def calibrated(pred: pd.DataFrame, cache=None) -> dict:
    """val 예측 → 반씩 나눈 교차 확인으로 잰 보정 후 QWK (특성별 + 평균)."""
    if cache is not None and cache.exists():
        return json.loads(cache.read_text())
    gold = val_gold().loc[pred.id]
    out = {}
    for t in TRAITS:
        if t in pred:
            r = np.array(gold[t + "_raters"].tolist(), float)
            out[f"val_cal_qwk_{t}"] = round(decode.cross_check(pred[t].to_numpy(float), r, n_splits=3)[1], 4)
    vals = list(out.values())
    out["val_cal_qwk_mean"] = round(float(np.mean(vals)), 4) if len(vals) == len(TRAITS) else None
    if cache is not None:
        cache.write_text(json.dumps(out))
    return out


def collect():
    rows = []
    for d in sorted(RUNS.glob("*/")):
        m, c = d / "metrics_val.json", d / "config.yaml"
        if not (m.exists() and c.exists()):
            continue
        meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
        cal = calibrated(pd.read_csv(d / "val_pred.csv"), d / "metrics_cal.json")
        rows.append({"run": d.name, **json.loads(m.read_text()), **cal,
                     **flatten(yaml.safe_load(c.read_text(encoding="utf-8"))),
                     "n_params": meta.get("n_params"), "commit": ((meta.get("git") or {}).get("commit") or "")[:7],
                     "dirty": (meta.get("git") or {}).get("dirty")})
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "runs.csv"
    df.to_csv(out, index=False)
    print(f"{len(df)} runs -> {out}")
    if len(df):
        cols = [c for c in ("run", "val_qwk_expression_2", "val_qwk_content_2", "val_qwk_mean", "val_cal_qwk_expression_2",
                            "val_cal_qwk_content_2", "val_cal_qwk_mean", "epoch") if c in df]
        print(df.sort_values("val_cal_qwk_mean", ascending=False)[cols].head(30).round(3).to_string(index=False))


def reference():
    """공식 기준선의 val 예측(baseline.py 출력 runs/baseline/*_val.csv)에도 같은 지표를 낸다 → results/tables/val_reference.csv"""
    from evaluate import score
    rows = []
    for name in ("constant", "surface", "tfidf"):
        pred = pd.read_csv(ROOT / "runs" / "baseline" / f"{name}_val.csv")
        sc = score(val_gold().loc[pred.id].reset_index(), pred)
        raw = {f"val_qwk_{t}": round(sc[t]["qwk"], 4) for t in TRAITS}
        raw["val_qwk_mean"] = round(float(np.mean(list(raw.values()))), 4)
        rows.append({"model": name, **raw, **calibrated(pred)})
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "tables" / "val_reference.csv", index=False)
    print(df.to_string(index=False))


def summarize(prefix: str, by: list[str]):
    """같은 구성(by 열이 같은)의 seed들을 묶어 평균 ± 표준편차 → results/tables/<prefix>.csv"""
    df = pd.read_csv(ROOT / "results" / "runs.csv")
    df = df[df.run.str.startswith(prefix + "__")]
    metrics = [c for c in df if c.startswith(("val_qwk_", "val_cal_qwk_", "val_mse_"))] + ["epoch"]
    g = df.groupby(by, dropna=False)[metrics]
    out = g.mean().round(4).add_suffix("_mean").join(g.std().round(4).add_suffix("_std")).join(g.size().rename("seeds"))
    out = out.sort_values("val_cal_qwk_mean_mean", ascending=False)
    path = ROOT / "results" / "tables" / f"{prefix}.csv"
    out.to_csv(path)
    show = [c for c in out if c.endswith("_mean") and "qwk" in c and "mse" not in c] + ["seeds"]
    print(out[show].to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("collect")
    sub.add_parser("reference")
    sp = sub.add_parser("summarize")
    sp.add_argument("--prefix", required=True)
    sp.add_argument("--by", nargs="+", required=True)
    args = ap.parse_args()
    if args.cmd == "summarize":
        summarize(args.prefix, args.by)
    else:
        {"collect": collect, "reference": reference}[args.cmd]()


if __name__ == "__main__":
    main()
