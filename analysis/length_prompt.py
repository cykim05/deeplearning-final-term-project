"""두 가지 교란 변수: 글 길이(P1-7)와 지시문(RQ4).

길이: 길이만으로 낸 보정 QWK, 그리고 최종 예측이 정답보다 길이에 더 기대는지(길이와의 상관, 정답을 통제한 편상관).
지시문: 점수 분산 중 지시문 간 몫(ICC(1)), 지시문 평균만으로 낸 val 보정 QWK, test 지시문별 QWK(최종 vs 보정 tfidf).
test는 동결·1회 평가 뒤에 저장된 예측 파일(results/test/*.csv)만 읽는다.

    python analysis/length_prompt.py   → results/tables/{length,prompt_variance,prompt_qwk}.csv, report/figures/prompt_qwk.pdf
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from aes import decode  # noqa: E402
from analysis.plot import save, setup  # noqa: E402

TRAITS = ["expression_2", "content_2"]


def raters(df, t):
    return np.array(df[t + "_raters"].tolist(), float)


def partial(x, y, z):
    """z를 통제한 x, y의 편상관 (선형 잔차끼리의 상관)."""
    rx = x - np.polyval(np.polyfit(z, x, 1), z)
    ry = y - np.polyval(np.polyfit(z, y, 1), z)
    return pearsonr(rx, ry)[0]


def length(tr, va):
    pred = pd.read_csv(ROOT / "results" / "ensembles" / "final" / "val_pred_raw.csv").set_index("id").loc[va.id]
    L = np.log(va.text.str.len().to_numpy(float))
    Ltr = np.log(tr.text.str.len().to_numpy(float))
    rows = []
    for t in TRAITS:
        gold, p = va[t].to_numpy(float), pred[t].to_numpy(float)
        rows.append({"trait": t,
                     # 길이를 train에서 맞춘 선형식으로 점수 척도에 옮긴 뒤 경계 보정
                     "length_only_cal_qwk": round(decode.cross_check(np.polyval(np.polyfit(Ltr, tr[t], 1), L), raters(va, t), n_splits=5)[1], 3),
                     "r_gold_length": round(pearsonr(gold, L)[0], 3), "r_pred_length": round(pearsonr(p, L)[0], 3),
                     "partial_r_pred_length_given_gold": round(partial(p, L, gold), 3),
                     "partial_r_pred_gold_given_length": round(partial(p, gold, L), 3)})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "tables" / "length.csv", index=False)
    print(out.to_string(index=False))


def prompt_variance(tr, va):
    rows = []
    for t in TRAITS:
        g = tr.groupby("prompt_id")[t]
        k = g.size().mean()
        msb = (g.mean().var() * k)
        msw = g.var().mean()
        icc = (msb - msw) / (msb + (k - 1) * msw)
        means = va.prompt_id.map(g.mean()).to_numpy(float)
        rows.append({"trait": t, "icc1": round(icc, 3), "prompt_mean_r2_val": round(pearsonr(means, va[t])[0] ** 2, 3),
                     "prompt_mean_cal_qwk_val": round(decode.cross_check(means, raters(va, t), n_splits=5)[1], 3)})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "tables" / "prompt_variance.csv", index=False)
    print(out.to_string(index=False))


def prompt_qwk(te):
    preds = {m: pd.read_csv(ROOT / "results" / "test" / f"{m}.csv").set_index("id").loc[te.id] for m in ("final", "tfidf_cal")}
    rows = []
    for pid, g in te.groupby("prompt_id"):
        for m, p in preds.items():
            for t in TRAITS:
                pi = np.clip(np.floor(p.loc[g.id, t].to_numpy(float) + 0.5), 1, 5).astype(int)
                rows.append({"prompt_id": pid, "unseen": bool(g.unseen.iloc[0]), "subject": g.subject.iloc[0], "n": len(g),
                             "model": m, "trait": t, "qwk": decode._qwk_raters(pi, raters(g, t))})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "tables" / "prompt_qwk.csv", index=False)
    print(out.groupby(["trait", "model", "unseen"]).qwk.describe()[["count", "mean", "50%", "min", "max"]].round(3).to_string())
    plot(out)


def plot(out):
    plt = setup()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.1), sharey=True)
    for ax, t, c in zip(axes, TRAITS, ("C0", "C1")):
        d = out[(out.model == "final") & (out.trait == t)].sort_values("qwk").reset_index(drop=True)
        ax.bar(d.index, d.qwk, color=[c if u else "0.75" for u in d.unseen], width=0.8)
        ref = out[(out.model == "tfidf_cal") & (out.trait == t)].set_index("prompt_id").qwk.loc[d.prompt_id]
        ax.scatter(d.index, ref.values, s=5, color="k", marker="_", lw=0.8, label="tf-idf + calibration", zorder=3)
        ax.axhline(0, color="0.5", lw=0.5)
        ax.set_xticks([])
        ax.set_xlabel("test prompts, sorted by QWK of the final model")
        ax.set_title({"expression_2": "Grammar", "content_2": "Specificity"}[t] + "  (colour: 6 unseen prompts, grey: 54 seen)")
    axes[0].set_ylabel("QWK within prompt")
    axes[0].legend(frameon=False, loc="upper left", fontsize=6)
    save(fig, "prompt_qwk")


def main():
    read = lambda s: pd.read_json(ROOT / "data" / f"{s}.jsonl", lines=True)  # noqa: E731
    tr, va, te = read("train"), read("val"), read("test")
    length(tr, va)
    prompt_variance(tr, va)
    prompt_qwk(te)


if __name__ == "__main__":
    main()
