"""test 그림 두 개 (동결·1회 평가 뒤 저장된 예측만 읽는다).

- forest  : 최종 − 비교 모델의 QWK 차이와 paired bootstrap 95% 구간 (analysis/paired_bootstrap.py의 출력)
- confusion: 최종 모델, 보정 tf-idf, 채점자1 vs 채점자2의 혼동 행렬 (행 = 채점자1 점수, 행 정규화)

    python analysis/test_figures.py   → report/figures/forest.pdf, report/figures/confusion.pdf
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from analysis.plot import save, setup  # noqa: E402

TRAITS = {"expression_2": ("Grammar", "C0"), "content_2": ("Specificity", "C1")}
NAMES = {"tfidf": "tf-idf (official)", "tfidf_cal": "tf-idf + calibration", "s1_bow_w2v": "S1 bag + word2vec",
         "s2_char": "S2 char BiLSTM", "s4_eojeol_feat": "S4 eojeol + features", "final_raw": "final, official rounding"}


def forest(plt):
    df = pd.read_csv(ROOT / "results" / "tables" / "paired_bootstrap.csv")
    df = df[(df.a == "final") & df.b.isin(NAMES)]
    order = [b for b in NAMES if b in set(df.b)]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.9), sharey=True)
    for ax, (t, (name, c)) in zip(axes, TRAITS.items()):
        for j, (subset, mk, off) in enumerate((("all", "o", 0.0), ("seen", "s", -0.2), ("unseen", "^", 0.2))):
            g = df[(df.trait == t) & (df.subset == subset)].set_index("b").loc[order]
            y = np.arange(len(order)) + off
            ax.errorbar(g["diff"], y, xerr=[g["diff"] - g.lo, g.hi - g["diff"]], fmt=mk, ms=3, color=c,
                        alpha=[1, 0.55, 0.55][j], lw=0.9, label=subset)
        ax.axvline(0, color="0.5", lw=0.6)
        ax.set_title(name)
        ax.set_xlabel("Δ test QWK: final − row (95% CI)")
    axes[0].set_yticks(range(len(order)), [NAMES[b] for b in order])
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False, fontsize=6, loc="lower right")
    save(fig, "forest")


def confusion(plt):
    te = pd.read_json(ROOT / "data" / "test.jsonl", lines=True)
    preds = {m: pd.read_csv(ROOT / "results" / "test" / f"{m}.csv").set_index("id").loc[te.id] for m in ("final", "tfidf_cal")}
    fig, axes = plt.subplots(2, 3, figsize=(5.6, 3.8))
    for r, (t, (name, _)) in enumerate(TRAITS.items()):
        r1 = np.array([x[0] for x in te[t + "_raters"]], int)
        cols = [("Final model", np.clip(np.floor(preds["final"][t].to_numpy() + 0.5), 1, 5).astype(int)),
                ("tf-idf + calibration", np.clip(np.floor(preds["tfidf_cal"][t].to_numpy() + 0.5), 1, 5).astype(int)),
                ("Rater 2", np.array([x[1] for x in te[t + "_raters"]], int))]
        for ax, (lab, p) in zip(axes[r], cols):
            m = np.zeros((5, 5))
            np.add.at(m, (r1 - 1, p - 1), 1)
            m = m / np.maximum(m.sum(1, keepdims=True), 1)
            ax.imshow(m, cmap="Blues", vmin=0, vmax=1)
            for i in range(5):
                for j in range(5):
                    ax.text(j, i, f"{m[i, j]:.2f}".lstrip("0") if m[i, j] >= 0.005 else "", ha="center", va="center",
                            fontsize=5, color="white" if m[i, j] > 0.55 else "black")
            ax.set_xticks(range(5), range(1, 6)); ax.set_yticks(range(5), range(1, 6))
            ax.set_title(f"{name}: {lab}", fontsize=7)
            ax.set_xlabel(lab.lower() if lab == "Rater 2" else "prediction (rounded)", fontsize=6)
            ax.spines[:].set_visible(False)
        axes[r][0].set_ylabel("rater 1 score")
    save(fig, "confusion")


def main():
    plt = setup()
    forest(plt)
    confusion(plt)


if __name__ == "__main__":
    main()
