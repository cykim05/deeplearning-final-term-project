"""수작업 특징 하나(또는 묶음 하나)만으로 val QWK가 얼마나 나오나 (Ridge, train으로 학습). RQ1·RQ2, H4의 근거.

    python analysis/feature_probe.py   → results/tables/feature_probe.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aes import features as F  # noqa: E402
from evaluate import TRAITS, score  # noqa: E402

GROUPS = ["surface", "repetition", "keyword", "spelling", "specific"]


def names(g):
    if g in F.KIWI_COLUMNS:
        return F.KIWI_COLUMNS[g]
    return {"surface": ["log_chars", "log_sents", "chars_per_sent", "eojeol_ttr", "dup_sent", "n_digits"],
            "repetition": ["dup_trigram", "max_sent_overlap"], "keyword": ["keyword_cov", "prompt_bigram"]}[g]


def probe(Xtr, Xva, tr, va):
    s = StandardScaler().fit(Xtr)
    pred = pd.DataFrame({"id": va.id, **{t: np.clip(Ridge(1.0).fit(s.transform(Xtr), tr[t]).predict(s.transform(Xva)), 1, 5)
                                         for t in TRAITS}})
    sc = score(va, pred)
    out = {f"qwk_{t}": round(sc[t]["qwk"], 4) for t in TRAITS}
    if Xtr.shape[1] == 1:   # 특징 하나: 반올림한 QWK는 평균으로 몰려 0이 되기 쉬우므로 순위 상관도 같이 본다
        out.update({f"spearman_{t}": round(spearmanr(Xva[:, 0], va[t])[0], 4) for t in TRAITS})
    return out


def main():
    tr, va = pd.read_json("data/train.jsonl", lines=True), pd.read_json("data/val.jsonl", lines=True)
    rows = []
    for g in GROUPS:
        Xtr, Xva = F.compute(tr, [g]), F.compute(va, [g])
        rows.append({"group": g, "feature": "(all)", **probe(Xtr, Xva, tr, va)})
        for j, n in enumerate(names(g)):
            rows.append({"group": g, "feature": n, **probe(Xtr[:, [j]], Xva[:, [j]], tr, va)})
    rows.append({"group": "all", "feature": "(all)", **probe(F.compute(tr, GROUPS), F.compute(va, GROUPS), tr, va)})
    out = pd.DataFrame(rows)
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    out.to_csv("results/tables/feature_probe.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
