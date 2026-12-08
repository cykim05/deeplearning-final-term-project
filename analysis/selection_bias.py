"""앙상블 부분집합 선택의 낙관 편향 (val만 사용).

val을 무작위로 반씩 나눠, 한쪽(A)에서만 부분집합 15개를 비교해 고르고 경계도 A에서 맞춘 뒤,
고르는 데 쓰지 않은 다른 쪽(B)에서 잰다. '선택 점수(A)'와 '독립 점수(B)'의 차이가 선택의 낙관 편향이다.

    python analysis/selection_bias.py   → results/tables/selection_bias.csv
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from aes import decode  # noqa: E402
from analysis.select_ensemble import GROUPS, TRAITS, group_pred  # noqa: E402


def main(repeats=10):
    gold = pd.read_json(ROOT / "data" / "val.jsonl", lines=True).set_index("id")
    rows = []
    for t in TRAITS:
        preds = {g: group_pred(p, t)[0] for g, p in GROUPS.items()}
        ids = preds["char"].index
        r = np.rint(np.array(gold.loc[ids, t + "_raters"].tolist(), float))
        combos = [c for k in range(1, 5) for c in itertools.combinations(GROUPS, k)]
        P = {c: (sum(preds[g] for g in c) / len(c)).to_numpy(float) for c in combos}
        rng = np.random.default_rng(0)
        for rep in range(repeats):
            idx = rng.permutation(len(ids))
            A, B = idx[: len(idx) // 2], idx[len(idx) // 2:]
            score_A = {c: decode.cross_check(P[c][A], r[A], seed=rep, n_splits=2)[1] for c in combos}
            best = max(score_A, key=score_A.get)
            th = decode.fit(P[best][A], r[A])
            indep = decode._qwk_raters(decode._cut(P[best][B], th), r[B])
            rows.append({"trait": t, "repeat": rep, "chosen": "+".join(best), "selection_score": round(score_A[best], 4),
                         "independent_score": round(indep, 4)})
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "tables" / "selection_bias.csv", index=False)
    print(df.groupby("trait")[["selection_score", "independent_score"]].agg(["mean", "std"]).round(4))
    print(df.groupby(["trait", "chosen"]).size())


if __name__ == "__main__":
    main()
