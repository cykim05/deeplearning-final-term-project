"""데이터 탐색: 길이 분포, 점수 분포, 채점자 혼동 행렬, 길이-점수 상관, 지시문·과목별 평균, 분할 간 중복.

    python analysis/eda.py   → results/tables/eda_*.csv, report/figures/eda_scores.pdf
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from analysis.plot import COLORS, save, setup  # noqa: E402

TRAITS = ["expression_2", "content_2"]
UNITS = ["char", "jamo", "eojeol", "morph_all", "morph_content", "cngram"]
TAB = ROOT / "results" / "tables"


def main():
    sp = {s: pd.read_json(ROOT / "data" / f"{s}.jsonl", lines=True) for s in ("train", "val", "test")}
    tr = sp["train"]
    # 1. 단위별 토큰 길이 (train) → max_len 근거
    rows = []
    for u in UNITS:
        p = ROOT / "data" / "cache" / f"{u}_train.json"
        if p.exists():
            n = np.array([len(t) for t in json.loads(p.read_text(encoding="utf-8"))])
            rows.append({"unit": u, "mean": n.mean().round(1), "p50": int(np.percentile(n, 50)),
                         "p95": int(np.percentile(n, 95)), "p99": int(np.percentile(n, 99)), "max": int(n.max())})
    pd.DataFrame(rows).to_csv(TAB / "eda_lengths.csv", index=False)
    # 2. 채점자 혼동 행렬 (train)
    for t in TRAITS:
        r = np.rint(np.array(tr[t + "_raters"].tolist())).astype(int)
        cm = pd.crosstab(pd.Series(r[:, 0], name="rater1"), pd.Series(r[:, 1], name="rater2"))
        cm.to_csv(TAB / f"eda_rater_confusion_{t}.csv")
    # 3. 길이-점수 상관, 과목·학년·지시문별 평균
    tr = tr.assign(chars=tr.text.str.len())
    corr = {t: round(float(np.corrcoef(np.log1p(tr.chars), tr[t])[0, 1]), 3) for t in TRAITS}
    pd.DataFrame([corr]).to_csv(TAB / "eda_length_corr.csv", index=False)
    for key in ("subject", "grade"):
        tr.groupby(key)[TRAITS].agg(["mean", "count"]).round(3).to_csv(TAB / f"eda_by_{key}.csv")
    te = sp["test"]
    unseen = te[te.unseen.astype(bool)].groupby(["prompt_id", "subject", "grade"]).size().rename("n").reset_index()
    unseen.to_csv(TAB / "eda_unseen_prompts.csv", index=False)
    # 4. 분할 간 본문 중복
    texts = {s: set(df.text) for s, df in sp.items()}
    dup = {f"{a}&{b}": len(texts[a] & texts[b]) for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    pd.DataFrame([dup]).to_csv(TAB / "eda_overlap.csv", index=False)
    # 그림: 특성별 점수 분포 (두 채점자 평균, 0.5 단위)
    plt = setup()
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.9), sharey=True)
    for ax, t, c in zip(axes, TRAITS, COLORS):
        v = tr[t].value_counts().sort_index()
        ax.bar(v.index, v.values / len(tr) * 100, width=0.4, color=c)
        ax.set_title({"expression_2": "Grammar (expression_2)", "content_2": "Specificity (content_2)"}[t])
        ax.set_xlabel("score (mean of 2 raters)")
        ax.set_xticks([1, 2, 3, 4, 5])
    axes[0].set_ylabel("essays (%)")
    save(fig, "eda_scores")
    print(pd.DataFrame(rows).to_string(index=False), corr, dup, sep="\n")
    print(unseen.to_string(index=False))


if __name__ == "__main__":
    main()
