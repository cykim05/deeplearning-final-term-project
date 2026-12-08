"""paired bootstrap: 같은 재표본에서 모델 A와 B의 QWK 차이 (A − B)의 95% 구간 (RQ3: 차이가 노이즈보다 큰가).

    python analysis/paired_bootstrap.py --gold data/test.jsonl --pairs final:tfidf_cal final:s4_eojeol_feat ...
      (이름은 results/test/<이름>.csv 예측 파일)                → results/tables/paired_bootstrap.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluate import TRAITS, qwk, to_int  # noqa: E402


def two_rater_qwk(c, r, i):
    return np.mean([qwk(c[i], r[i, j]) for j in range(r.shape[1])])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gold", default="data/test.jsonl")
    ap.add_argument("--pairs", nargs="+", required=True, metavar="A:B")
    ap.add_argument("--n", type=int, default=1000)
    args = ap.parse_args()
    gold = pd.read_json(ROOT / args.gold, lines=True)
    subsets = {"all": np.ones(len(gold), bool)}
    if "unseen" in gold:
        subsets.update(seen=~gold.unseen.astype(bool).to_numpy(), unseen=gold.unseen.astype(bool).to_numpy())
    pred = lambda n: pd.read_csv(ROOT / "results" / "test" / f"{n}.csv").set_index("id").loc[gold.id]  # noqa: E731
    rows = []
    for pair in args.pairs:
        a, b = pair.split(":")
        pa, pb = pred(a), pred(b)
        for t in TRAITS:
            r = np.array(gold[t + "_raters"].tolist(), float)
            ca, cb = to_int(pa[t]), to_int(pb[t])
            for sub, mask in subsets.items():
                idx = np.flatnonzero(mask)
                rng = np.random.default_rng(0)
                d = []
                for _ in range(args.n):
                    i = rng.choice(idx, len(idx))
                    d.append(two_rater_qwk(ca, r, i) - two_rater_qwk(cb, r, i))
                lo, hi = np.percentile(d, [2.5, 97.5])
                rows.append({"a": a, "b": b, "trait": t, "subset": sub,
                             "diff": round(two_rater_qwk(ca, r, idx) - two_rater_qwk(cb, r, idx), 4),
                             "lo": round(lo, 4), "hi": round(hi, 4), "p_a_not_better": round(float(np.mean(np.array(d) <= 0)), 4)})
                print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "tables" / "paired_bootstrap.csv", index=False)


if __name__ == "__main__":
    main()
