"""여러 실행의 예측을 특성별로 평균하고, val에서 맞춘 점수 경계로 보정한다 → results/ensembles/<name>/

    python ensemble.py --config configs/ensembles/final.yaml              # val: 평균, 경계 맞추기, 지표
    python ensemble.py --config configs/ensembles/final.yaml --split test # test: 같은 경계를 적용한 예측 (최종 평가 때만)

설정 (YAML):
    name: final
    members:                      # 특성마다 평균할 실행 (results/runs/ 아래 이름, glob 가능)
      expression_2: [s2_unit__unit-char__s*, ...]
      content_2: [...]
    baseline: tfidf               # (선택) runs/baseline/<이름>_<split>.csv를 실행 대신 쓴다

val 지표 두 가지:
- val_qwk_*      : 경계를 val 전체에서 맞추고 val에 적용 (낙관적; 참고용)
- val_cal_qwk_*  : val을 반씩 나눠 맞추고 다른 반에서 잰 값 (정직한 추정, report.py와 같은 방식)
test 예측은 각 실행 폴더의 pred_test.csv(predict.py 출력)를 평균하고 val에서 맞춘 경계를 그대로 적용한다
(test_pred.csv). 보정 전 평균(test_pred_raw.csv)도 같이 남긴다.
"""
import argparse
import glob
import json

import numpy as np
import pandas as pd
import yaml

from aes import decode
from aes.config import ROOT
from evaluate import TRAITS, score

RUNS = ROOT / "results" / "runs"


def member_dirs(patterns):
    dirs = sorted({d for p in patterns for d in glob.glob(str(RUNS / p))})
    if not dirs:
        raise FileNotFoundError(f"실행이 없습니다: {patterns}")
    return dirs


def load_pred(src, trait, split):
    if src.startswith("baseline:"):
        df = pd.read_csv(ROOT / "runs" / "baseline" / f"{src.split(':', 1)[1]}_{split}.csv")
    else:
        df = pd.read_csv(f"{src}/{'val_pred' if split == 'val' else 'pred_' + split}.csv")
    return df.set_index("id")[trait]


def average(sources, trait, split):
    preds = [load_pred(s, trait, split) for s in sources]
    return sum(preds) / len(preds)


def sources_for(cfg, trait):
    pats = cfg["members"][trait] if isinstance(cfg["members"], dict) else cfg["members"]
    out = [p for p in pats if p.startswith("baseline:")]
    rest = [p for p in pats if not p.startswith("baseline:")]
    return out + (member_dirs(rest) if rest else [])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    out = ROOT / "results" / "ensembles" / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    gold = pd.read_json(ROOT / "data" / "val.jsonl", lines=True).set_index("id")

    if args.split == "val":
        raw, cal, th_all, info = {}, {}, {}, {}
        for t in TRAITS:
            srcs = sources_for(cfg, t)
            p = average(srcs, t, "val")
            r = np.array(gold.loc[p.index, t + "_raters"].tolist(), float)
            th = decode.fit(p.to_numpy(float), r)
            raw[t], th_all[t] = p, th.tolist()
            cal[t] = pd.Series(decode.apply(p.to_numpy(float), th), index=p.index)
            info[f"val_cal_qwk_{t}"] = round(decode.cross_check(p.to_numpy(float), r, n_splits=5)[1], 4)
            info[f"members_{t}"] = [s.split("/")[-1] for s in srcs]
        ids = raw[TRAITS[0]].index
        pd.DataFrame({"id": ids, **{t: raw[t].loc[ids].values for t in TRAITS}}).to_csv(out / "val_pred_raw.csv", index=False)
        calp = pd.DataFrame({"id": ids, **{t: cal[t].loc[ids].values for t in TRAITS}})
        calp.to_csv(out / "val_pred.csv", index=False)
        sc = score(gold.loc[ids].reset_index(), calp)
        info.update({f"val_qwk_{t}": round(sc[t]["qwk"], 4) for t in TRAITS})
        info["val_cal_qwk_mean"] = round(float(np.mean([info[f"val_cal_qwk_{t}"] for t in TRAITS])), 4)
        (out / "thresholds.json").write_text(json.dumps(th_all, indent=1))
        (out / "metrics_val.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
        print(json.dumps({k: v for k, v in info.items() if not k.startswith("members")}, indent=1))
        print({t: len(info[f"members_{t}"]) for t in TRAITS}, "members")
    else:
        th = json.loads((out / "thresholds.json").read_text())
        cols, raw = {}, {}
        for t in TRAITS:
            p = average(sources_for(cfg, t), t, args.split)
            raw[t] = p.clip(1, 5)
            cols[t] = pd.Series(decode.apply(p.to_numpy(float), th[t]), index=p.index)
        ids = cols[TRAITS[0]].index
        pd.DataFrame({"id": ids, **{t: cols[t].loc[ids].values for t in TRAITS}}).to_csv(out / f"{args.split}_pred.csv", index=False)
        # 보정 전(공식 반올림 그대로) 평균 예측도 남긴다: 공식 기준선과 같은 조건의 비교용
        pd.DataFrame({"id": ids, **{t: raw[t].loc[ids].values for t in TRAITS}}).to_csv(out / f"{args.split}_pred_raw.csv", index=False)
        print(f"-> {out / (args.split + '_pred.csv')}")


if __name__ == "__main__":
    main()
