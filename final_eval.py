"""최종 test 평가 (results/selection.md에 동결한 구성만, 한 번).

    python final_eval.py --reason "results/selection.md 동결 뒤 최종 평가"

1. 비교 모델마다 test 예측을 모은다 → results/test/<이름>.csv
   - constant, surface, tfidf: 공식 baseline.py 출력 (runs/baseline/*_test.csv)
   - tfidf_cal, s1_bow_w2v, s2_char, s4_eojeol_feat, final: ensemble.py --split test (val에서 맞춘 경계 적용)
   - final_raw: final의 보정 전 평균 (공식 반올림)
2. 공식 evaluate.py의 score_subsets로 all/seen/unseen 지표와 부트스트랩 95% CI(1,000회) → results/test/<이름>.json
3. results/test_access.md에 시각, 커밋, 대상, 이유를 한 줄 더한다.
"""
import argparse
import json
import shutil
import subprocess
import time

import pandas as pd

from aes.config import ROOT
from evaluate import score_subsets

BASELINES = ["constant", "surface", "tfidf"]
ENSEMBLES = ["tfidf_cal", "s1_bow_w2v", "s2_char", "s4_eojeol_feat", "final"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--reason", required=True)
    ap.add_argument("--ci", type=int, default=1000)
    args = ap.parse_args()
    out = ROOT / "results" / "test"
    out.mkdir(parents=True, exist_ok=True)
    for b in BASELINES:
        shutil.copy(ROOT / "runs" / "baseline" / f"{b}_test.csv", out / f"{b}.csv")
    for e in ENSEMBLES:
        subprocess.run(["python", "ensemble.py", "--config", f"configs/ensembles/{e}.yaml", "--split", "test"], check=True, cwd=ROOT)
        shutil.copy(ROOT / "results" / "ensembles" / e / "test_pred.csv", out / f"{e}.csv")
    shutil.copy(ROOT / "results" / "ensembles" / "final" / "test_pred_raw.csv", out / "final_raw.csv")

    gold = pd.read_json(ROOT / "data" / "test.jsonl", lines=True)
    names = BASELINES + ENSEMBLES + ["final_raw"]
    for n in names:
        res = score_subsets(gold, pd.read_csv(out / f"{n}.csv"), n_boot=args.ci)
        (out / f"{n}.json").write_text(json.dumps(res, indent=1))
        print(n, {s: {t: round(m["qwk"], 3) for t, m in r.items()} for s, r in res.items()}, flush=True)

    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT).decode().strip()
    with open(ROOT / "results" / "test_access.md", "a", encoding="utf-8") as f:
        f.write(f"| {time.strftime('%Y-%m-%d %H:%M')} | {commit} | {', '.join(names)} | {args.reason} |\n")


if __name__ == "__main__":
    main()
