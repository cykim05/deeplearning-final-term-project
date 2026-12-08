"""라벨 노이즈 (RQ3): 채점자가 일치한 글과 갈린 글에서 모델은 어떻게 하나.

- 일치(두 채점자 점수 같음) / 불일치 글로 나눠 각각 QWK와 '예측이 두 채점자 중 하나와 같은 비율'
- 불일치 글에서 반올림한 예측이 두 점수 사이(양끝 포함)에 오는 비율 — 모델이 사람의 판단 범위 안에 있는가
- 비교 기준: 채점자 1을 '예측'으로 놓고 채점자 2와 비교한 값(사람끼리)

    python analysis/noise.py --gold data/test.jsonl --models final tfidf_cal   → results/tables/noise.csv, report/figures/noise.pdf
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from analysis.plot import COLORS, save, setup  # noqa: E402
from evaluate import TRAITS, qwk, to_int  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gold", default="data/test.jsonl")
    ap.add_argument("--models", nargs="+", required=True)
    args = ap.parse_args()
    gold = pd.read_json(ROOT / args.gold, lines=True)
    rows = []
    for t in TRAITS:
        r = np.rint(np.array(gold[t + "_raters"].tolist(), float)).astype(int)
        agree = r[:, 0] == r[:, 1]
        lo, hi = r.min(1), r.max(1)
        for name in args.models:
            c = to_int(pd.read_csv(ROOT / "results" / "test" / f"{name}.csv").set_index("id").loc[gold.id, t])
            for grp, m in (("agree", agree), ("disagree", ~agree)):
                rows.append({"trait": t, "model": name, "group": grp, "n": int(m.sum()),
                             "qwk": round(float(np.mean([qwk(c[m], r[m, j]) for j in range(2)])), 4),
                             "hits_a_rater": round(float(np.mean((c[m] == r[m, 0]) | (c[m] == r[m, 1]))), 4),
                             "within_raters": round(float(np.mean((c[m] >= lo[m]) & (c[m] <= hi[m]))), 4)})
        # 사람 기준: 채점자 1 대 채점자 2 (불일치 글에서는 정의상 한쪽과만 같다)
        for grp, m in (("agree", agree), ("disagree", ~agree)):
            rows.append({"trait": t, "model": "rater1_vs_rater2", "group": grp, "n": int(m.sum()),
                         "qwk": round(float(qwk(r[m, 0], r[m, 1])), 4), "hits_a_rater": 1.0, "within_raters": 1.0})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "tables" / "noise.csv", index=False)
    print(out.to_string(index=False))

    plt = setup()
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.0), sharey=True)
    for ax, t in zip(axes, TRAITS):
        d = out[(out.trait == t) & (out.model != "rater1_vs_rater2")]
        x = np.arange(2)
        for k, (name, g) in enumerate(d.groupby("model", sort=False)):
            g = g.set_index("group").loc[["agree", "disagree"]]
            ax.bar(x + (k - 0.5 * (len(args.models) - 1)) * 0.35, g.within_raters, width=0.33, color=COLORS[k], label=name)
        n = d.drop_duplicates("group").set_index("group").loc[["agree", "disagree"], "n"]
        ax.set_xticks(x, [f"raters agree\n(n={n['agree']})", f"raters disagree\n(n={n['disagree']})"])
        ax.set_title({"expression_2": "Grammar", "content_2": "Specificity"}[t])
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("prediction within\nthe raters' range")
    axes[1].legend(frameon=False, fontsize=6.5)
    save(fig, "noise")


if __name__ == "__main__":
    main()
