"""최종 앙상블 구성 고르기 (val만 사용).

후보 묶음 4개(S7: char / eojeol / morph / cngram, 각각 seed 5개 평균) 중 공집합이 아닌 부분집합 15개를
특성마다 따로 평가해(보정 후 val QWK, split-half 10회 반복) 가장 좋은 것을 고른다.
고를 수 있는 것이 15가지뿐이라 val 과적합 여지가 작다. 결과는 configs/ensembles/final.yaml과
results/tables/ensemble_selection.csv로 남기고, 이 커밋이 test 평가보다 먼저 온다.

    python analysis/select_ensemble.py
"""
import glob
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from aes import decode  # noqa: E402

GROUPS = {"char": "s7_char__s*", "eojeol": "s7_eojeol__s*", "morph": "s7_morph__s*", "cngram": "s7_cngram__s*"}
TRAITS = ["expression_2", "content_2"]


def group_pred(pattern, trait):
    fs = sorted(glob.glob(str(ROOT / "results" / "runs" / pattern / "val_pred.csv")))
    return sum(pd.read_csv(f).set_index("id")[trait] for f in fs) / len(fs), len(fs)


def main():
    gold = pd.read_json(ROOT / "data" / "val.jsonl", lines=True).set_index("id")
    rows, chosen = [], {}
    for t in TRAITS:
        preds = {g: group_pred(p, t) for g, p in GROUPS.items()}
        r = np.array(gold.loc[preds["char"][0].index, t + "_raters"].tolist(), float)
        for k in range(1, len(GROUPS) + 1):
            for combo in itertools.combinations(GROUPS, k):
                p = sum(preds[g][0] for g in combo) / k
                cal = decode.cross_check(p.to_numpy(float), r, n_splits=10)[1]
                rows.append({"trait": t, "groups": "+".join(combo), "n_groups": k, "val_cal_qwk": round(cal, 4)})
        best = max((x for x in rows if x["trait"] == t), key=lambda x: x["val_cal_qwk"])
        chosen[t] = best["groups"].split("+")
        print(t, "->", best)
    df = pd.DataFrame(rows).sort_values(["trait", "val_cal_qwk"], ascending=[True, False])
    df.to_csv(ROOT / "results" / "tables" / "ensemble_selection.csv", index=False)
    print(df.to_string(index=False))
    cfg = {"name": "final", "members": {t: [GROUPS[g] for g in chosen[t]] for t in TRAITS}}
    path = ROOT / "configs" / "ensembles" / "final.yaml"
    path.write_text("# analysis/select_ensemble.py가 val로 고른 최종 구성 (특성마다 후보 묶음의 부분집합)\n"
                    + yaml.safe_dump(cfg, sort_keys=False))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
