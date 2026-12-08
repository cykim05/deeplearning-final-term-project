"""H1 검정: 입력 단위 × 특성 교차 상호작용 (S2, val만 사용).

단위마다 seed 3개의 val 예측을 평균하고, 특성마다 val 전체에서 맞춘 경계로 반올림한다(모든 단위에 같은 절차).
글을 1,000번 복원 추출해 다음 차이의 95% 구간을 낸다.
- 어법 차이   d_E = QWK_E(fine) − QWK_E(coarse)
- 구체성 차이 d_C = QWK_C(coarse) − QWK_C(fine)
- 상호작용    d_E + d_C   (= (fine − coarse)의 어법 이득 − 구체성 이득)

    python analysis/interaction.py   → results/tables/interaction.csv
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from aes import decode  # noqa: E402

# "word" = 단어 수준 단위(eojeol, morph_all)의 QWK 평균 (두 단위를 하나의 비교 대상으로)
WORD = ("eojeol", "morph_all")
PAIRS = [("char", "word"), ("char", "morph_all"), ("jamo", "morph_all"), ("char", "eojeol"), ("char", "morph_content")]
TRAITS = ["expression_2", "content_2"]


def unit_pred(unit, trait):
    fs = sorted(glob.glob(str(ROOT / "results" / "runs" / f"s2_unit__unit-{unit}__s*" / "val_pred.csv")))
    return sum(pd.read_csv(f).set_index("id")[trait] for f in fs) / len(fs)


def main(n_boot=1000):
    gold = pd.read_json(ROOT / "data" / "val.jsonl", lines=True).set_index("id")
    units = sorted({u for p in PAIRS for u in p if u != "word"} | set(WORD))
    ids = unit_pred("char", TRAITS[0]).index
    cut, R = {}, {}
    for t in TRAITS:
        R[t] = np.rint(np.array(gold.loc[ids, t + "_raters"].tolist(), float)).astype(int)
        for u in units:
            p = unit_pred(u, t).loc[ids].to_numpy(float)
            cut[u, t] = decode._cut(p, decode.fit(p, R[t]))
    def q(u, t, i):
        if u == "word":
            return float(np.mean([q(w, t, i) for w in WORD]))
        return decode._qwk_raters(cut[u, t][i], R[t][i])
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, len(ids), len(ids)) for _ in range(n_boot)]
    full = np.arange(len(ids))
    rows = []
    for fine, coarse in PAIRS:
        stat = lambda i: (q(fine, "expression_2", i) - q(coarse, "expression_2", i),  # noqa: E731
                          q(coarse, "content_2", i) - q(fine, "content_2", i))
        dE, dC = stat(full)
        bs = np.array([stat(i) for i in boots])
        inter = bs.sum(1)
        rows.append({"fine": fine, "coarse": coarse,
                     "d_expression": round(dE, 4), "d_expr_lo": round(np.percentile(bs[:, 0], 2.5), 4), "d_expr_hi": round(np.percentile(bs[:, 0], 97.5), 4),
                     "d_content": round(dC, 4), "d_cont_lo": round(np.percentile(bs[:, 1], 2.5), 4), "d_cont_hi": round(np.percentile(bs[:, 1], 97.5), 4),
                     "interaction": round(dE + dC, 4), "inter_lo": round(np.percentile(inter, 2.5), 4), "inter_hi": round(np.percentile(inter, 97.5), 4)})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "tables" / "interaction.csv", index=False)


if __name__ == "__main__":
    main()
